# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Podman backend for the `.protocol` container runtime.

This is the concrete default runtime.  Every ``subprocess`` call that
ends in a ``podman`` invocation lives in this module — other layers
speak only through the protocol.

The public export is [`PodmanRuntime`][terok_sandbox.runtime.podman.PodmanRuntime] plus the argv helpers that
[`terok_sandbox.sandbox.Sandbox`][terok_sandbox.sandbox.Sandbox] uses to assemble ``podman run``
commands (which remain podman-specific for now; a krun backend will
replace ``Sandbox.run`` when Phase 3 lands).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import select
import socket
import subprocess  # nosec B404 - podman CLI orchestration
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, NoReturn

from terok_util import require_host_tool, sanitize_log_text

from .._util import log_debug, log_warning
from ._capture import run_captured
from .protocol import (
    EXEC_OUTPUT_LIMIT,
    Container,
    ContainerInspection,
    ContainerRemoveResult,
    ExecResult,
    Image,
    ImageInspection,
    LogStream,
    PortReservation,
    RuntimeContainer,
    RuntimeInspectionError,
)
from .storage_diagnostics import storage_permission_diagnostics

_SENSITIVE_KEY_RE = re.compile(r"(?i)(KEY|TOKEN|SECRET|API|PASSWORD|PRIVATE)")
_ALWAYS_REDACT_KEYS = frozenset({"CODE_REPO", "CLONE_FROM"})


def redact_env_args(cmd: list[str]) -> list[str]:
    """Return a copy of *cmd* with sensitive ``-e KEY=VALUE`` args redacted.

    Handles the two-arg form only (``-e KEY=VALUE``).  Callers passing
    sensitive values via single-arg forms (``--env=...``) must pre-redact.
    """
    out: list[str] = []
    redact_next = False
    for arg in cmd:
        if redact_next:
            key, _, _val = arg.partition("=")
            if _SENSITIVE_KEY_RE.search(key) or key in _ALWAYS_REDACT_KEYS:
                out.append(f"{key}=<redacted>")
            else:
                out.append(arg)
            redact_next = False
        elif arg == "-e":
            out.append(arg)
            redact_next = True
        else:
            out.append(arg)
    return out


_SLIRP_GATEWAY = "10.0.2.2"
_PASTA_HOST_LOOPBACK_MAP = "169.254.1.2"
_HOST_ALIASES = ("host.containers.internal", "host.docker.internal")


def unshielded_network_args(gate_port: int | None) -> list[str]:
    """Return podman network args for running without shield.

    Replicates shield's normal networking (reachable host aliases)
    without nftables rules.  **Dangerous fallback** — all egress is unfiltered.
    """
    if os.geteuid() == 0:
        return []
    if _detect_rootless_network_mode() == "slirp4netns":
        return [
            "--network",
            "slirp4netns:allow_host_loopback=true",
            *_host_alias_args(_SLIRP_GATEWAY),
        ]
    return [
        "--network",
        f"pasta:--map-host-loopback,{_PASTA_HOST_LOOPBACK_MAP}",
        *_host_alias_args(_PASTA_HOST_LOOPBACK_MAP),
    ]


def _host_alias_args(address: str) -> list[str]:
    """Return the ``--add-host`` flags that pin every name of the host to *address*."""
    return [arg for alias in _HOST_ALIASES for arg in ("--add-host", f"{alias}:{address}")]


def _detect_rootless_network_mode() -> str:
    """Return ``"pasta"`` or ``"slirp4netns"``; falls back to the latter."""
    try:
        out = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
            ["podman", "info", "-f", "{{.Host.RootlessNetworkCmd}}"],
            executable=require_host_tool("podman"),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            log_debug(f"podman info failed (rc={out.returncode}), defaulting to slirp4netns")
            return "slirp4netns"
        cmd = out.stdout.strip()
        return cmd if cmd in ("pasta", "slirp4netns") else "slirp4netns"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return "slirp4netns"


# ── Init binary (podman run --init) ───────────────────────────────────────

_INIT_LOOKUP_ERROR = (
    'Error: lookup init binary: exec: "catatonit": executable file not found in $PATH'
)


def init_binary_unavailable(exc: subprocess.CalledProcessError) -> bool:
    """Identify Podman's missing default helper before container creation.

    Explicit broken init paths and unrelated launch errors must not
    silently disable init. Unknown diagnostics remain failures.
    """
    stderr = exc.stderr or ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    lines = stderr.strip().splitlines()
    errors = [line for line in lines if line.lstrip().startswith("Error:")]
    return exc.returncode == 125 and errors == lines[-1:] == [_INIT_LOOKUP_ERROR]


# ── Timeouts / constants ──────────────────────────────────────────────────

_DEFAULT_LOGIN_COMMAND: tuple[str, ...] = ("tmux", "new-session", "-A", "-s", "main")
_START_TIMEOUT = 30
_PROBE_TIMEOUT = 30
"""Ceiling for read-only podman queries (inspect / ps).  They answer in
milliseconds from a healthy podman; only a wedged one (stale storage
lock, dead storage) blocks longer, and an unbounded probe then hangs
whatever thread asked — a TUI froze this way (terok#1181). Best-effort
properties degrade to their no-answer value; strict inspection raises."""
_STOP_POLL_INTERVAL = 0.5
_STOP_KILL_TIMEOUT = 15
_STOP_CLEANUP_TIMEOUT = 60
_STOP_PROBE_TIMEOUT = 5
_STATE_ABSENT = "absent"
"""Probe verdict for a container podman no longer knows — confirmed down,
distinct from both a live state string and a no-verdict ``None``."""
_CONTAINER_REMOVE_TIMEOUT = 120
_IMAGES_FORMAT = "{{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.Size}}\t{{.Created}}"


def default_seccomp_profile(*, runtime: str | None = None) -> Path:
    """Find the host profile for a runtime that can honor the seccomp grants.

    Probe with the launch override, or inherit Podman's configured runtime.
    Reject krun before writing a host policy that cannot control its guest.
    A missing profile cannot safely be replaced with a bundled default: that
    could discard host-specific restrictions. Fail before launching instead.
    """
    cmd = ["podman"]
    if runtime is not None:
        cmd += ["--runtime", runtime]
    # Go field names retain SECCOMP; the JSON key is seccompProfilePath.
    cmd += [
        "info",
        "--format",
        "{{.Host.OCIRuntime.Name}}\n{{.Host.Security.SECCOMPProfilePath}}",
    ]
    try:
        result = subprocess.run(  # nosec B603 - managed argv, executable resolved from trusted host paths
            cmd,
            executable=require_host_tool("podman"),
            capture_output=True,
            text=True,
            check=True,
            timeout=_PROBE_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            detail += f"\n{exc.stderr.strip()}"
        raise SystemExit(
            f"seccomp policy: cannot discover Podman's seccomp profile: {detail}"
        ) from exc
    runtime_name, separator, profile_path = result.stdout.partition("\n")
    if not separator or runtime_name.strip() in ("", "<no value>"):
        raise SystemExit("seccomp customization requires Podman's effective OCI runtime")
    if Path(runtime_name.strip()).name == "krun":
        raise SystemExit("run.perf and run.aslr_control are not supported with OCI runtime krun")
    path = Path(profile_path.strip())
    if not path.is_absolute() or not path.is_file():
        raise SystemExit("seccomp customization requires a readable host Podman seccomp profile")
    return path


# ── Size parsing (used by PodmanContainer.rw_size batch path) ─────────────

_SIZE_RE = re.compile(r"([\d.]+)\s*([a-zA-Z]+)")

_SIZE_UNITS: dict[str, int] = {
    "B": 1,
    "KB": 1_000,
    "MB": 1_000_000,
    "GB": 1_000_000_000,
    "TB": 1_000_000_000_000,
    "KIB": 1 << 10,
    "MIB": 1 << 20,
    "GIB": 1 << 30,
    "TIB": 1 << 40,
}


def _parse_human_size(text: str) -> int | None:
    """Best-effort parse of podman's ``12.5MB (virtual 1.23GB)`` size strings."""
    m = _SIZE_RE.search(text)
    if not m:
        return None
    try:
        value = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2).upper()
    multiplier = _SIZE_UNITS.get(unit)
    if multiplier is None:
        return None
    return int(value * multiplier)


# ── Container handle ──────────────────────────────────────────────────────


class PodmanContainer:
    """Podman implementation of [`Container`][terok_sandbox.runtime.podman.Container].

    Cheap to construct — does not verify existence.  Each property /
    method does a fresh ``podman inspect`` or equivalent.
    """

    def __init__(self, name: str, *, runtime: PodmanRuntime) -> None:
        self.name = name
        self._runtime = runtime

    def __repr__(self) -> str:
        """Render as ``PodmanContainer(name='...')``."""
        return f"PodmanContainer(name={self.name!r})"

    def __eq__(self, other: object) -> bool:
        """Equality by name (handles are stateless identifiers)."""
        return isinstance(other, PodmanContainer) and self.name == other.name

    def __hash__(self) -> int:
        """Hash by name."""
        return hash(("PodmanContainer", self.name))

    def inspect(self) -> ContainerInspection | None:
        """Read identity and creation inputs together; only confirmed absence returns ``None``."""
        record = _inspect_record("container", self.name)
        if record is None:
            return None
        try:
            identity = _inspection_identity(record["Id"])
            state = record["State"]["Status"]
            if not isinstance(state, str) or not state:
                raise ValueError("invalid state")
            image_id = record["Image"]
            image = self._runtime.image(_inspection_identity(image_id)) if image_id != "" else None
            env = _inspection_environment(record["Config"]["Env"])
            mounts = _inspection_mounts(record["Mounts"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeInspectionError(f"Invalid inspection of container {self.name!r}") from exc
        return ContainerInspection(identity, state, image, env, mounts)

    @property
    def state(self) -> str | None:
        """Lifecycle state (``"running"``, ``"exited"``, ...) or ``None``."""
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{.State.Status}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
            return out.lower() if out else None
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return None

    @property
    def running(self) -> bool:
        """Shortcut: ``state == "running"``."""
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{.State.Running}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return False
        return out.lower() == "true"

    @property
    def started_at(self) -> float | None:
        """Unix timestamp of the container's last start, or ``None``.

        ``{{.State.StartedAt.Unix}}`` sidesteps parsing podman's
        RFC 3339 output (whose sub-second precision varies by version).
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{.State.StartedAt.Unix}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return None
        try:
            return float(out)
        except ValueError:
            return None

    @property
    def image(self) -> Image | None:
        """Handle to the image this container was created from, or ``None``."""
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{.Image}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return None
        return self._runtime.image(out) if out else None

    @property
    def rw_size(self) -> int | None:
        """Writable-layer size in bytes, or ``None`` if unavailable.

        Uses ``podman container inspect --size`` — expect a brief pause
        for large containers while overlay diffs are computed.
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                [
                    "podman",
                    "container",
                    "inspect",
                    "--size",
                    "-f",
                    "{{.SizeRw}}",
                    self.name,
                ],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=60,
            ).strip()
            return int(out) if out else None
        except (
            subprocess.CalledProcessError,
            FileNotFoundError,
            subprocess.TimeoutExpired,
            ValueError,
        ):
            return None

    @property
    def id(self) -> str | None:
        """Full container ID (podman ``.Id``), or ``None`` when the container is absent."""
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{.Id}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
            return out or None
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return None

    @property
    def mounts(self) -> list[tuple[str, str]]:
        """Bind/volume mounts as ``(host_source, container_destination)`` pairs.

        Reads ``podman inspect`` ``.Mounts`` as JSON and projects each
        entry to its host source and in-container destination — the two
        fields an operator needs to answer "is my code mounted where I
        think it is?".  Empty list on an absent container, no mounts, or
        any inspect/parse failure (matching the absent-is-empty contract
        the other handle properties follow).
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{json .Mounts}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return []
        try:
            entries = json.loads(out) if out else []
        except json.JSONDecodeError:
            return []
        return [(m.get("Source", ""), m.get("Destination", "")) for m in entries or []]

    @property
    def env(self) -> dict[str, str]:
        """Environment recorded on the container when it was created.

        Reads the ``KEY=value`` list from ``podman inspect`` ``.Config.Env``,
        so a caller can compare what the container was told against what the
        host offers today.  Empty on an absent container or any inspect
        failure, matching the absent-is-empty contract the other handle
        properties follow.
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{json .Config.Env}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return {}
        try:
            entries = json.loads(out) if out else []
        except json.JSONDecodeError:
            return {}
        env: dict[str, str] = {}
        for entry in entries or []:
            key, sep, value = entry.partition("=")
            if sep:
                env[key] = value
        return env

    def start(self) -> None:
        """Start the container.

        Every lifecycle failure — missing podman, timeout, or non-zero
        exit — surfaces as [`RuntimeError`][RuntimeError] so callers have a
        single exception type to catch.  The original exception is
        preserved via ``__cause__`` when applicable.
        """
        log_debug(f"PodmanContainer.start({self.name})")
        try:
            proc = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "start", self.name],
                executable=require_host_tool("podman"),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=_START_TIMEOUT,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"podman start {self.name!r} failed: podman not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"podman start {self.name!r} timed out after {_START_TIMEOUT}s"
            ) from exc
        if proc.returncode != 0:
            raise RuntimeError(
                f"podman start {self.name!r} failed "
                f"(rc={proc.returncode}): {(proc.stderr or '').strip() or '<no output>'}"
                + storage_permission_diagnostics(proc.stderr or "")
            )

    def stop(self, *, timeout: int = 10) -> None:
        """Stop the container: SIGTERM, then SIGKILL after *timeout* seconds.

        The ``podman stop`` client gets no single wall-clock budget —
        how long a stop may take is decided by *watching the container*,
        not by guessing.  The grace period belongs to the container;
        once it expires the SIGKILL has been sent, so the container must
        leave ``running`` within ``_STOP_KILL_TIMEOUT``.  From the
        moment it is no longer running, what remains is podman-side
        teardown (unmounts, network, poststop hooks), which gets its own
        ``_STOP_CLEANUP_TIMEOUT`` — teardown time is unrelated to the
        grace period, so one must never eat into the other.

        Every lifecycle failure surfaces as [`RuntimeError`][RuntimeError]; see
        [`start`][terok_sandbox.runtime.podman.PodmanContainer.start] for the rationale.
        """
        log_debug(f"PodmanContainer.stop({self.name}, timeout={timeout})")
        try:
            proc = subprocess.Popen(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "stop", "--time", str(timeout), self.name],
                executable=require_host_tool("podman"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"podman stop {self.name!r} failed: podman not found") from exc
        stderr = self._watch_stop(proc, grace=timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"podman stop {self.name!r} failed "
                f"(rc={proc.returncode}): {stderr.strip() or '<no output>'}"
            )

    def _watch_stop(self, proc: subprocess.Popen[str], *, grace: int) -> str:
        """Babysit a running ``podman stop`` client; return its stderr.

        Polls the container state to tell which phase the stop is in and
        holds each phase to its own deadline: alive → the kill must land
        by grace + ``_STOP_KILL_TIMEOUT``; dead → the client must return
        within ``_STOP_CLEANUP_TIMEOUT``.  A probe that yields no verdict
        (inspect hung or errored) changes nothing — the current phase is
        kept — but a hard ceiling of both budgets combined still bounds
        the wait when the state stays unobservable.  A blown deadline
        kills the client and raises [`RuntimeError`][RuntimeError] naming
        the wedged phase.
        """
        kill_deadline = time.monotonic() + grace + _STOP_KILL_TIMEOUT
        hard_deadline = kill_deadline + _STOP_CLEANUP_TIMEOUT
        cleanup_deadline: float | None = None
        while True:
            try:
                _, stderr = proc.communicate(timeout=_STOP_POLL_INTERVAL)
                return stderr or ""
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            if now >= hard_deadline:
                self._abort_stop(
                    proc,
                    f"no stop verdict {_STOP_KILL_TIMEOUT + _STOP_CLEANUP_TIMEOUT}s "
                    f"past the {grace}s grace period",
                )
            if cleanup_deadline is not None:
                if now >= cleanup_deadline:
                    self._abort_stop(
                        proc,
                        f"container stopped, but podman cleanup did not finish "
                        f"within {_STOP_CLEANUP_TIMEOUT}s",
                    )
            elif (verdict := self._probe_stop_state()) is None:
                pass  # no verdict — keep the current phase and keep waiting
            elif verdict in ("running", "paused"):
                if now >= kill_deadline:
                    self._abort_stop(
                        proc,
                        f"container still running {_STOP_KILL_TIMEOUT}s "
                        f"past the {grace}s grace period",
                    )
            else:
                cleanup_deadline = now + _STOP_CLEANUP_TIMEOUT

    def _probe_stop_state(self) -> str | None:
        """Bounded state probe for the stop watch — never hangs, never guesses.

        Three-way verdict: a state string for a container podman can
        inspect, ``_STATE_ABSENT`` for one it no longer knows (confirmed
        down — e.g. an ``--rm`` container that already left), and
        ``None`` when there is *no verdict* (inspect timed out or podman
        is unreachable).  The unbounded [`state`][terok_sandbox.runtime.podman.PodmanContainer.state]
        property is deliberately not reused: an inspect that hangs while
        podman holds the container lock mid-stop would hang the whole
        watch, and its error-collapses-to-``None`` contract would count
        a failed probe as a stopped container.
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{.State.Status}}", self.name],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_STOP_PROBE_TIMEOUT,
            ).strip()
        except subprocess.CalledProcessError:
            return _STATE_ABSENT
        except (subprocess.TimeoutExpired, OSError):
            return None
        return out.lower() if out else None

    def _abort_stop(self, proc: subprocess.Popen[str], reason: str) -> NoReturn:
        """Kill a wedged ``podman stop`` client and raise the phase verdict."""
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=_STOP_POLL_INTERVAL)
        raise RuntimeError(f"podman stop {self.name!r} aborted: {reason}")

    def remove_stopped(self) -> None:
        """Let Podman refuse a concurrent start by never passing --force."""
        try:
            proc = subprocess.run(  # nosec B603 B607 - resolved podman with a single operand after --
                ["podman", "rm", "--", self.name],
                executable=require_host_tool("podman"),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=_CONTAINER_REMOVE_TIMEOUT,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"podman rm {self.name!r} failed: {exc}") from exc
        if proc.returncode:
            reason = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"podman rm {self.name!r} failed: {reason}")

    def wait(self, timeout: float | None = None) -> int:
        """Block until the container exits; return its exit code.

        Raises [`TimeoutError`][TimeoutError] on timeout, [`RuntimeError`][RuntimeError] on
        ``podman wait`` failures or non-numeric output.
        """
        try:
            proc = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "wait", self.name],
                executable=require_host_tool("podman"),
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"container {self.name!r} did not exit within {timeout}s") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or "<no output>"
            raise RuntimeError(f"podman wait {self.name!r} failed (rc={proc.returncode}): {detail}")

        stdout = (proc.stdout or "").strip()
        try:
            return int(stdout)
        except ValueError as exc:
            raise RuntimeError(
                f"podman wait {self.name!r} returned unexpected output: "
                f"stdout={proc.stdout!r}, stderr={proc.stderr!r}"
            ) from exc

    def copy_in(self, src: Path, dest: str) -> None:
        """Copy a host path into the (stopped) container at *dest*.

        Directories are copied *contents-first* (``src/.``) so existing
        container contents at *dest* are preserved and augmented.
        """
        src_arg = f"{src}/." if src.is_dir() else str(src)
        subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
            ["podman", "cp", src_arg, f"{self.name}:{dest}"],
            executable=require_host_tool("podman"),
            check=True,
            capture_output=True,
        )

    def login_command(
        self,
        *,
        command: tuple[str, ...] = _DEFAULT_LOGIN_COMMAND,
    ) -> list[str]:
        """Return an argv for [`os.execvp`][os.execvp] to attach interactively.

        Empty *command* uses the default tmux session.
        """
        return [
            require_host_tool("podman"),
            "exec",
            "-it",
            self.name,
            *(command or _DEFAULT_LOGIN_COMMAND),
        ]

    def logs(self, *, follow: bool = False, tail: int | None = None) -> LogStream:
        """Return a context-managed iterator over decoded log lines."""
        return PodmanLogStream(self.name, follow=follow, tail=tail)

    def stream_initial_logs(
        self,
        ready_check: Callable[[str], bool],
        timeout_sec: float | None,
    ) -> bool:
        """Stream logs until *ready_check* matches or *timeout_sec* elapses.

        Prints each line to stdout as it arrives.  Returns ``True`` when
        the ready marker is observed, ``False`` on timeout.
        """
        return _stream_initial_logs(self.name, timeout_sec, ready_check)


# ── Image handle ──────────────────────────────────────────────────────────


class PodmanImage:
    """Podman implementation of [`Image`][terok_sandbox.runtime.podman.Image].

    Values listed by ``podman images`` (``repository``, ``tag``, ``size``,
    ``created``) may be pre-populated at construction to avoid an extra
    inspect; when absent they fall back to empty strings.
    """

    def __init__(
        self,
        ref: str,
        *,
        repository: str = "",
        tag: str = "",
        size: str = "",
        created: str = "",
    ) -> None:
        self.ref = ref
        self._repository = repository
        self._tag = tag
        self._size = size
        self._created = created

    def __repr__(self) -> str:
        """Render as ``PodmanImage(ref='...')``."""
        return f"PodmanImage(ref={self.ref!r})"

    def __eq__(self, other: object) -> bool:
        """Equality by ref."""
        return isinstance(other, PodmanImage) and self.ref == other.ref

    def __hash__(self) -> int:
        """Hash by ref."""
        return hash(("PodmanImage", self.ref))

    def inspect(self) -> ImageInspection | None:
        """Read identity and labels together; missing labels are not an inspection fallback."""
        record = _inspect_record("image", self.ref)
        if record is None:
            return None
        try:
            identity = _inspection_identity(record["Id"])
            config = record["Config"]
            if not isinstance(config, dict):
                raise ValueError("invalid image config")
            # OCI ImageConfig omits empty Labels; the containing Config is still required.
            labels = config.get("Labels")
            if labels is None:
                labels = {}
            if not isinstance(labels, dict) or any(
                not isinstance(value, str) for value in labels.values()
            ):
                raise ValueError("invalid labels")
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeInspectionError(f"Invalid inspection of image {self.ref!r}") from exc
        return ImageInspection(identity, labels)

    @property
    def id(self) -> str | None:
        """Resolved image ID, or ``None`` when the image is absent."""
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "-f", "{{.Id}}", self.ref],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return None
        return out or None

    @property
    def repository(self) -> str:
        """Repository portion (pre-populated or ``""``)."""
        return self._repository

    @property
    def tag(self) -> str:
        """Tag portion (pre-populated or ``""``)."""
        return self._tag

    @property
    def size(self) -> str:
        """Podman-rendered size string (pre-populated or ``""``)."""
        return self._size

    @property
    def created(self) -> str:
        """Podman-rendered creation timestamp (pre-populated or ``""``)."""
        return self._created

    def exists(self) -> bool:
        """Return ``True`` if the image is present locally."""
        try:
            result = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "image", "exists", self.ref],
                executable=require_host_tool("podman"),
                capture_output=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0

    def labels(self) -> dict[str, str]:
        """Return the OCI ``Config.Labels`` as a flat string dict."""
        try:
            result = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "inspect", "--format", "{{json .Config.Labels}}", self.ref],
                executable=require_host_tool("podman"),
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return {}

        import json as _json

        try:
            parsed = _json.loads(result.stdout) or {}
        except _json.JSONDecodeError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        return {str(k): str(v) for k, v in parsed.items()}

    def history(self) -> list[str]:
        """Return the ``CreatedBy`` string of each layer, top to bottom."""
        try:
            result = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                [
                    "podman",
                    "image",
                    "history",
                    "--format",
                    "{{.CreatedBy}}",
                    self.ref,
                ],
                executable=require_host_tool("podman"),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        if result.returncode != 0:
            return []
        return [line for line in result.stdout.splitlines() if line]

    def remove(self) -> bool:
        """Remove the image; return ``True`` on success.

        No force flag — an image referenced by a running container stays,
        which matches cleanup semantics (sweeping safe garbage, not
        reaping live state).
        """
        try:
            result = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "image", "rm", self.ref],
                executable=require_host_tool("podman"),
                capture_output=True,
                timeout=30,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0


# ── Strict inspection ─────────────────────────────────────────────────────


def _inspect_record(kind: str, ref: str) -> dict | None:
    """Inspect once; confirm absence separately only when Podman rejects the inspection."""
    deadline = time.monotonic() + _PROBE_TIMEOUT
    try:
        executable = require_host_tool("podman")
        result = subprocess.run(  # nosec B603 B607 - fixed argv; trusted executable; reference after --
            ["podman", kind, "inspect", "--", ref],
            executable=executable,
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT,
        )
        if result.returncode:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Inspection deadline expired")
            present = subprocess.run(  # nosec B603 B607 - fixed argv; trusted executable; reference after --
                ["podman", kind, "exists", "--", ref],
                executable=executable,
                capture_output=True,
                text=True,
                timeout=remaining,
            )
            if present.returncode == 1:
                return None
            present.check_returncode()
            result.check_returncode()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeInspectionError(f"Cannot inspect {kind} {ref!r}: {exc}") from exc

    try:
        records = json.loads(result.stdout)
        if not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict):
            raise ValueError("expected exactly one inspection record")
    except (TypeError, ValueError) as exc:
        raise RuntimeInspectionError(f"Invalid inspection of {kind} {ref!r}") from exc
    return records[0]


def _inspection_identity(value: object) -> str:
    """Accept a full content-addressed Podman identity, never a mutable tag or short prefix."""
    if not isinstance(value, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value):
        raise ValueError("invalid immutable identity")
    return value


def _inspection_environment(entries: object) -> dict[str, str]:
    """Decode the complete creation environment; nil is empty, malformed entries are not."""
    if entries is None:
        return {}
    if not isinstance(entries, list):
        raise ValueError("invalid environment")
    env = {}
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError("invalid environment entry")
        key, separator, value = entry.partition("=")
        if not key or not separator:
            raise ValueError("invalid environment assignment")
        env[key] = value
    return env


def _inspection_mounts(entries: object) -> tuple[tuple[str, str], ...]:
    """Preserve every reported bind or volume mount, refusing partial mount evidence."""
    if entries is None:
        return ()
    if not isinstance(entries, list):
        raise ValueError("invalid mounts")
    mounts = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("invalid mount entry")
        source, destination = entry["Source"], entry["Destination"]
        if (
            not isinstance(source, str)
            or not isinstance(destination, str)
            or not source
            or not destination
        ):
            raise ValueError("invalid mount paths")
        mounts.append((source, destination))
    return tuple(mounts)


# ── LogStream ─────────────────────────────────────────────────────────────


class PodmanLogStream:
    """Iterator over podman log lines.

    Wraps ``podman logs [-f] [--tail N]`` in a ``subprocess.Popen`` and
    yields decoded lines.  ``__exit__`` terminates the child; calling
    ``close()`` mid-iteration has the same effect.
    """

    def __init__(self, container_name: str, *, follow: bool, tail: int | None) -> None:
        cmd = ["podman", "logs"]
        if follow:
            cmd.append("-f")
        if tail is not None:
            cmd.extend(["--tail", str(tail)])
        cmd.append(container_name)
        self._proc = subprocess.Popen(  # noqa: S603 - cmd built above  # nosec B603 - argv is a fixed list controlled by this module
            cmd,
            executable=require_host_tool("podman"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    @property
    def process(self) -> subprocess.Popen:
        """Underlying ``Popen`` handle — exposed for callers needing low-level access."""
        return self._proc

    def __iter__(self) -> PodmanLogStream:
        """Return ``self`` — iteration reads from the child's stdout."""
        return self

    def __next__(self) -> str:
        """Read the next decoded log line; raise ``StopIteration`` at EOF."""
        if self._proc.stdout is None:
            raise StopIteration
        line = self._proc.stdout.readline()
        if not line:
            raise StopIteration
        return line.decode("utf-8", errors="replace").rstrip("\n")

    def __enter__(self) -> PodmanLogStream:
        """Enter the context — the stream is already live."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the stream; terminate the child if still running."""
        self.close()

    def close(self) -> None:
        """Terminate the underlying ``podman logs`` process and release its pipes.

        Reaps the child (terminate → wait → kill fallback) and then
        closes both parent-side file descriptors so repeated
        ``container.logs()`` calls do not leak FDs.  Safe to call
        multiple times; second call is a no-op.
        """
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        for stream in (self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._proc.stdout = None
        self._proc.stderr = None


# ── EventStream ───────────────────────────────────────────────────────────

# Container lifecycle transitions worth waking a watcher for.  Deliberately
# excludes the noisy ``exec``/``attach`` pair that fires every time terok runs a
# command inside a container — those don't change what a task list renders.
_LIFECYCLE_STATUSES = frozenset(
    {"create", "init", "start", "died", "stop", "kill", "remove", "pause", "unpause"}
)


@dataclass(frozen=True)
class ContainerEvent:
    """A single podman container lifecycle event: a name and what happened."""

    name: str
    status: str


def _parse_event(line: str, prefix: str) -> ContainerEvent | None:
    """Decode one ``podman events --format '{{json .}}'`` line.

    Returns a [`ContainerEvent`][terok_sandbox.runtime.podman.ContainerEvent]
    for a lifecycle change on a container named ``<prefix>-…``, or ``None`` for
    everything else — other containers, ``exec``/``attach`` noise, or malformed
    JSON.  Field names are read case-insensitively because podman has shipped
    both ``Status`` and ``status`` spellings across versions.
    """
    try:
        raw = json.loads(line)
    except ValueError:  # JSONDecodeError is a ValueError subclass
        return None
    if (raw.get("Type") or raw.get("type")) != "container":
        return None
    name = raw.get("Name") or raw.get("name") or ""
    if not name.startswith(f"{prefix}-"):
        return None
    status = (raw.get("Status") or raw.get("status") or "").lower()
    if status not in _LIFECYCLE_STATUSES:
        return None
    return ContainerEvent(name=name, status=status)


class PodmanEventStream:
    """Iterator over podman container lifecycle events for a name prefix.

    The push-based companion to
    [`container_states`][terok_sandbox.runtime.podman.PodmanRuntime.container_states]:
    wraps ``podman events --filter type=container --format '{{json .}}'`` in a
    ``subprocess.Popen`` and yields
    [`ContainerEvent`][terok_sandbox.runtime.podman.ContainerEvent] records whose
    container name starts with ``<prefix>-``.  Iteration blocks between events;
    ``close()`` (or ``__exit__``) terminates the child, which unblocks a consumer
    thread parked in ``__next__``.
    """

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._proc = subprocess.Popen(  # noqa: S603  # nosec B603 B607 - fixed argv; podman PATH lookup is the cross-distro contract
            ["podman", "events", "--filter", "type=container", "--format", "{{json .}}"],
            executable=require_host_tool("podman"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    @property
    def process(self) -> subprocess.Popen:
        """Underlying ``Popen`` handle — exposed for callers needing the fd."""
        return self._proc

    def __iter__(self) -> PodmanEventStream:
        """Return ``self`` — iteration reads from the child's stdout."""
        return self

    def __next__(self) -> ContainerEvent:
        """Block until the next matching lifecycle event; stop at EOF."""
        if self._proc.stdout is None:
            raise StopIteration
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise StopIteration
            event = _parse_event(line.decode("utf-8", errors="replace"), self._prefix)
            if event is not None:
                return event

    def __enter__(self) -> PodmanEventStream:
        """Enter the context — the stream is already live."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the stream; terminate the child if still running."""
        self.close()

    def close(self) -> None:
        """Terminate the ``podman events`` child and release its pipe.

        Reaps the child (terminate → wait → kill fallback) and closes the
        parent-side fd so a long-running TUI doesn't leak one per project
        switch.  Safe to call multiple times; the second call is a no-op.
        """
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._proc.stdout is not None:
            try:
                self._proc.stdout.close()
            except OSError:
                pass
            self._proc.stdout = None


# ── PortReservation ───────────────────────────────────────────────────────


class PodmanPortReservation:
    """Holds a TCP port open until released.

    Bind on construction; the reserved port number is exposed via the
    ``port`` attribute.  Caller is responsible for closing (directly via
    [`close`][terok_sandbox.runtime.podman.PodmanPortReservation.close] or via ``with``).
    """

    def __init__(self, host: str = "127.0.0.1") -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, 0))
        except BaseException:
            s.close()
            raise
        self._socket: socket.socket | None = s
        self.port = s.getsockname()[1]

    def __enter__(self) -> PodmanPortReservation:
        """Enter the context — reservation is already held."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Release the port."""
        self.close()

    def close(self) -> None:
        """Release the port explicitly (idempotent)."""
        if self._socket is not None:
            self._socket.close()
            self._socket = None


# ── Runtime ───────────────────────────────────────────────────────────────


class PodmanRuntime:
    """The default [`ContainerRuntime`][terok_sandbox.ContainerRuntime] — talks to the podman CLI."""

    def inventory(self, *, timeout: float = 10) -> list[RuntimeContainer]:
        """Read daemon identities and annotations without consulting task-controlled files.

        Discovery has one deadline. A failed command, malformed result or
        missing record raises rather than presenting an incomplete inventory.
        """
        deadline = time.monotonic() + timeout
        executable = require_host_tool("podman")
        listed = subprocess.run(  # nosec B603 B607 - fixed argv; executable resolved from trusted host paths
            ["podman", "ps", "-aq", "--no-trunc"],
            executable=executable,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
        ids = listed.stdout.split()
        if not ids:
            return []
        if any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in ids):
            raise RuntimeError("Podman returned an invalid container ID")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Container inventory deadline expired")
        inspected = subprocess.run(  # nosec B603 B607 - validated full IDs; trusted host executable
            ["podman", "inspect", "--type", "container", *ids],
            executable=executable,
            capture_output=True,
            text=True,
            check=True,
            timeout=remaining,
        )
        try:
            records = json.loads(inspected.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Podman inventory is not valid JSON") from exc
        if not isinstance(records, list):
            raise RuntimeError("Podman inventory is not a list")
        result = [_inventory_container(record, ids) for record in records]
        if len(result) != len(ids) or {item.id for item in result} != set(ids):
            raise RuntimeError("Podman returned an incomplete container inventory")
        return result

    def force_stop(self, container_id: str, *, timeout: float = 10) -> None:
        """SIGKILL an exact container ID, including paused containers, within the deadline."""
        if not re.fullmatch(r"[0-9a-f]{64}", container_id):
            raise ValueError("force_stop requires a full container ID")
        subprocess.run(  # nosec B603 B607 - validated full ID; trusted host executable
            ["podman", "kill", "--signal", "KILL", container_id],
            executable=require_host_tool("podman"),
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )

    def container(self, name: str) -> Container:
        """Return a handle to the container named *name*."""
        return PodmanContainer(name, runtime=self)

    def containers_with_prefix(self, prefix: str) -> list[Container]:
        """Return handles for every container whose name starts with *prefix-*.

        Single ``podman ps -a`` call under the hood; the returned handles
        are lazy (fresh inspect on property access).
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                [
                    "podman",
                    "ps",
                    "-a",
                    "--filter",
                    f"name=^{prefix}-",
                    "--format",
                    "{{.Names}}",
                    "--no-trunc",
                ],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=_PROBE_TIMEOUT,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return []
        return [PodmanContainer(name, runtime=self) for name in out.strip().splitlines() if name]

    def image(self, ref: str) -> Image:
        """Return a handle to the image identified by tag or ID *ref*."""
        return PodmanImage(ref)

    def images(self, *, dangling_only: bool = False) -> list[Image]:
        """Enumerate local images.

        *dangling_only* narrows to untagged ``<none>:<none>`` entries.
        """
        cmd = ["podman", "images", "--format", _IMAGES_FORMAT, "--no-trunc"]
        if dangling_only:
            cmd[2:2] = ["--filter", "dangling=true"]
        try:
            result = subprocess.run(  # nosec B603 - argv is a fixed list controlled by this module
                cmd,
                executable=require_host_tool("podman"),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        if result.returncode != 0:
            return []

        images: list[Image] = []
        for line in result.stdout.strip().splitlines():
            parts = line.split("\t")
            if len(parts) == 5:
                repo, tag, image_id, size, created = parts
                images.append(
                    PodmanImage(
                        ref=image_id,
                        repository=repo,
                        tag=tag,
                        size=size,
                        created=created,
                    )
                )
        return images

    def exec(
        self,
        container: Container,
        cmd: list[str],
        *,
        timeout: float | None = None,
        max_output_bytes: int = EXEC_OUTPUT_LIMIT,
    ) -> ExecResult:
        """Run *cmd* inside *container* via ``podman exec``.

        Lets [`FileNotFoundError`][FileNotFoundError] (podman missing),
        [`subprocess.TimeoutExpired`][subprocess.TimeoutExpired] and
        [`ExecOutputLimitError`][terok_sandbox.runtime.protocol.ExecOutputLimitError]
        propagate unchanged.

        Raises [`ValueError`][ValueError] if *cmd* is empty — podman exec with
        no argv is never a valid request and catching it here avoids a
        later ``IndexError`` in the debug log.
        """
        if not cmd:
            raise ValueError("exec argv must not be empty")
        log_debug(
            f"PodmanRuntime.exec({container.name}, cmd[0]={cmd[0]!r}, "
            f"argc={len(cmd)}, timeout={timeout})"
        )
        return run_captured(
            ["podman", "exec", container.name, *cmd],
            executable=require_host_tool("podman"),
            timeout=timeout,
            max_output_bytes=max_output_bytes,
        )

    def exec_stdio(
        self,
        container: Container,
        cmd: list[str],
        *,
        stdin: BinaryIO,
        stdout: BinaryIO,
        stderr: BinaryIO | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> int:
        """Bridge byte streams to ``podman exec -i`` for *cmd* inside *container*.

        Synchronous: spawns the child, runs three daemon pump threads
        (one per direction) copying bytes until either side reaches
        EOF or the child exits, joins the pumps, returns the exit code.
        Async callers drive this via
        [`run_in_executor`][asyncio.loop.run_in_executor].

        Lets [`FileNotFoundError`][] (podman missing) propagate.  On
        timeout, terminates the child (terminate → 2 s wait → kill) and
        re-raises [`TimeoutExpired`][subprocess.TimeoutExpired].
        """
        if not cmd:
            raise ValueError("exec_stdio argv must not be empty")
        log_debug(
            f"PodmanRuntime.exec_stdio({container.name}, cmd[0]={cmd[0]!r}, "
            f"argc={len(cmd)}, timeout={timeout})"
        )
        argv = ["podman", "exec", "-i"]
        for k, v in (env or {}).items():
            argv += ["-e", f"{k}={v}"]
        argv += [container.name, *cmd]

        proc = subprocess.Popen(  # noqa: S603 - argv built above  # nosec B603 - argv is a fixed list controlled by this module
            argv,
            executable=require_host_tool("podman"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if stderr is not None else subprocess.DEVNULL,
        )

        pumps = _start_stdio_pumps(proc, stdin, stdout, stderr)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        finally:
            # Join pumps before closing parent-side pipes — the stdout
            # and stderr pumps drain whatever the child wrote before
            # exiting, and closing the read end first would chop off
            # tail bytes that are still in the kernel buffer.
            for t in pumps:
                t.join(timeout=1)
            _close_proc_streams(proc)

    def force_remove(self, containers: list[Container]) -> list[ContainerRemoveResult]:
        """Best-effort ``podman rm -f`` of each container.

        Continues through individual failures.  An already-absent
        container counts as *removed* — the post-condition holds.
        """
        results: list[ContainerRemoveResult] = []
        for container in containers:
            name = container.name
            try:
                log_debug(f"force_remove: podman rm -f {name} (start)")
                proc = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                    ["podman", "rm", "-f", name],
                    executable=require_host_tool("podman"),
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=_CONTAINER_REMOVE_TIMEOUT,
                )
                if proc.returncode == 0:
                    log_debug(f"force_remove: {name} (done)")
                    results.append(ContainerRemoveResult(name=name, removed=True))
                elif "no such container" in (proc.stderr or "").lower():
                    log_debug(f"force_remove: {name} already absent")
                    results.append(ContainerRemoveResult(name=name, removed=True))
                else:
                    reason = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
                    log_debug(f"force_remove: {name} failed: {reason}")
                    results.append(ContainerRemoveResult(name=name, removed=False, error=reason))
            except subprocess.TimeoutExpired:
                log_debug(f"force_remove: {name} timed out")
                results.append(
                    ContainerRemoveResult(
                        name=name,
                        removed=False,
                        error=f"timed out after {_CONTAINER_REMOVE_TIMEOUT}s",
                    )
                )
            except FileNotFoundError:
                log_debug(f"force_remove: podman not found for {name}")
                results.append(
                    ContainerRemoveResult(name=name, removed=False, error="podman not found")
                )
            except Exception as exc:  # noqa: BLE001
                log_debug(f"force_remove: {name} failed: {exc}")
                results.append(ContainerRemoveResult(name=name, removed=False, error=str(exc)))
        return results

    def reserve_port(self, host: str = "127.0.0.1") -> PortReservation:
        """Reserve a free TCP port; release on close."""
        return PodmanPortReservation(host)

    # -- Batch helpers (optimisations over repeated handle ops) -------------

    def container_states(self, prefix: str) -> dict[str, str] | None:
        """Return ``{container_name: state}`` for matching containers.

        Optimisation over ``[c.state for c in containers_with_prefix(prefix)]``
        — single ``podman ps -a`` instead of N inspects.  Backend-specific;
        not part of the [`ContainerRuntime`][terok_sandbox.ContainerRuntime] protocol.

        Reads ``--format json`` and the raw ``State`` field rather than the
        ``{{.State}}`` template: the template is presentation-layer and
        version-unstable (podman 3.4 renders a running container as
        ``Up 2 minutes ago``, so every task displayed as stopped there),
        while the JSON field carries the bare state on every podman version.

        Returns:
            ``{}`` when the query succeeded but no container matched, ``None``
            when the query itself failed (podman missing, or ``podman ps``
            erroring or hanging — e.g. on storage-lock contention with a
            concurrent build).  Callers must not read a failure as "no containers":
            a status display that does so degrades every task to "not found"
            for as long as the runtime is busy (terok#1134).
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                [
                    "podman",
                    "ps",
                    "-a",
                    "--filter",
                    f"name=^{prefix}-",
                    "--format",
                    "json",
                ],
                executable=require_host_tool("podman"),
                stderr=subprocess.PIPE,
                text=True,
                timeout=_PROBE_TIMEOUT,
            )
        except FileNotFoundError:
            print("podman not found on PATH", file=sys.stderr)
            return None
        except subprocess.TimeoutExpired:
            print(f"podman ps gave no answer within {_PROBE_TIMEOUT}s", file=sys.stderr)
            return None
        except subprocess.CalledProcessError as exc:
            # The reason must reach the operator: a DEVNULLed stderr once
            # reduced a storage-configuration error ("'overlay' is not
            # supported over overlayfs, a mount_program is required") to a
            # bare "runtime unavailable" that took an interactive session
            # inside the matrix slot to diagnose.
            detail = (exc.stderr or "").strip().splitlines()
            print(
                f"podman ps failed (exit {exc.returncode})" + (f": {detail[-1]}" if detail else ""),
                file=sys.stderr,
            )
            return None

        try:
            rows = json.loads(out) or []
        except ValueError:
            print("podman ps returned unparsable JSON", file=sys.stderr)
            return None

        result: dict[str, str] = {}
        for row in rows:
            names = row.get("Names") or []
            state = row.get("State")
            if names and isinstance(state, str):
                result[names[0]] = state.lower()
        return result

    def events(self, prefix: str) -> PodmanEventStream:
        """Stream container lifecycle events for containers named ``<prefix>-…``.

        The push-based companion to
        [`container_states`][terok_sandbox.runtime.podman.PodmanRuntime.container_states]:
        a long-lived ``podman events`` subscription so a watcher reacts to a
        container starting, dying or being removed instead of polling
        ``podman ps`` on a clock.  Returns a
        [`PodmanEventStream`][terok_sandbox.runtime.podman.PodmanEventStream] the
        caller iterates (typically on a worker thread) and ``close()``s when
        done.  Backend-specific; not part of the
        [`ContainerRuntime`][terok_sandbox.ContainerRuntime] protocol.
        """
        return PodmanEventStream(prefix)

    def container_rw_sizes(self, prefix: str) -> dict[str, int]:
        """Return ``{container_name: rw_bytes}`` for matching containers.

        Single ``podman ps --size`` call — ``--size`` is expensive (overlay
        diffs) but one bulk call beats N inspects.  Backend-specific; not
        part of the [`ContainerRuntime`][terok_sandbox.ContainerRuntime] protocol.
        """
        try:
            out = subprocess.check_output(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                [
                    "podman",
                    "ps",
                    "-a",
                    "--size",
                    "--filter",
                    f"name=^{prefix}-",
                    "--format",
                    "{{.Names}}\t{{.Size}}",
                    "--no-trunc",
                ],
                executable=require_host_tool("podman"),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=120,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return {}

        result: dict[str, int] = {}
        for line in out.strip().splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2:
                parsed = _parse_human_size(parts[1])
                if parsed is not None:
                    result[parts[0]] = parsed
        return result


def _inventory_container(record: dict, ids: list[str]) -> RuntimeContainer:
    """Validate one container's containment metadata against the daemon's listed IDs."""
    try:
        identity, name = record["Id"], record["Name"]
        state = record["State"]["Status"]
        config = record["Config"]
        if not isinstance(config, dict):
            raise ValueError("invalid Config")
        annotations = config.get("Annotations")
        if annotations is None:
            annotations = {}
        if (
            identity not in ids
            or not isinstance(name, str)
            or not name
            or not isinstance(state, str)
            or not state
            or not isinstance(annotations, dict)
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in annotations.items())
        ):
            raise ValueError("invalid fields")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Podman returned invalid containment metadata") from exc
    return RuntimeContainer(identity, name.lstrip("/"), state, annotations)


# ── exec_stdio internals ──────────────────────────────────────────────────


_STDIO_PUMP_CHUNK = 64 * 1024


_STDIN_PUMP_LABEL = "stdin→child"


def _pump_stream(src: BinaryIO, dst: BinaryIO, *, label: str) -> None:
    """Copy *src* → *dst* in chunks until EOF or write error.

    Both ends are byte-oriented file objects.  Errors are logged and
    silently end the pump — the partner pump (or the child's exit) is
    expected to terminate the overall call.

    The read uses ``read1`` when available so a small chunk arrives
    promptly: ``BufferedReader.read(n)`` blocks until ``n`` bytes
    *or* EOF and would stall this pump on JSON-RPC traffic where
    each frame is well under the 64 KB chunk size.  Raw / unbuffered
    streams (``os.fdopen(fd, "rb", buffering=0)``) lack ``read1``
    but their plain ``read`` already has "return whatever's
    available" semantics, so the fallback is correct.

    For the *stdin→child* pump specifically, ``dst`` is the host-side
    write-end of the child's stdin pipe.  When the source reaches EOF
    we close ``dst`` so the child sees EOF on its stdin promptly,
    rather than waiting for ``_close_proc_streams`` to run after
    ``proc.wait()`` (which would deadlock any child that exits on
    stdin EOF — most ACP wrappers do).
    """
    read = getattr(src, "read1", src.read)
    try:
        while True:
            chunk = read(_STDIO_PUMP_CHUNK)
            if not chunk:
                break
            dst.write(chunk)
            dst.flush()
    except (OSError, ValueError) as exc:  # closed pipe / detached fd
        log_debug(f"exec_stdio pump {label} ended: {exc}")
    except Exception as exc:  # noqa: BLE001
        log_warning(f"exec_stdio pump {label} unexpected error: {exc}")
    finally:
        with contextlib.suppress(OSError, ValueError):
            dst.flush()
        if label == _STDIN_PUMP_LABEL:
            with contextlib.suppress(OSError, ValueError):
                dst.close()


def _start_stdio_pumps(
    proc: subprocess.Popen,
    stdin: BinaryIO,
    stdout: BinaryIO,
    stderr: BinaryIO | None,
) -> list[threading.Thread]:
    """Spawn daemon pump threads bridging caller streams ↔ child stdio.

    Returns the spawned threads so the caller can ``join`` them after the
    child exits.  Threads are daemons so a wedged pump cannot keep the
    process alive past interpreter shutdown.
    """
    threads: list[threading.Thread] = []
    if proc.stdin is not None:
        threads.append(
            threading.Thread(
                target=_pump_stream,
                args=(stdin, proc.stdin),
                kwargs={"label": _STDIN_PUMP_LABEL},
                daemon=True,
            )
        )
    if proc.stdout is not None:
        threads.append(
            threading.Thread(
                target=_pump_stream,
                args=(proc.stdout, stdout),
                kwargs={"label": "child→stdout"},
                daemon=True,
            )
        )
    if proc.stderr is not None and stderr is not None:
        threads.append(
            threading.Thread(
                target=_pump_stream,
                args=(proc.stderr, stderr),
                kwargs={"label": "child→stderr"},
                daemon=True,
            )
        )
    for t in threads:
        t.start()
    return threads


def _close_proc_streams(proc: subprocess.Popen) -> None:
    """Close the child's stdio pipes once the call is done."""
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()


# ── stream_initial_logs internals ─────────────────────────────────────────


class _Reaper:
    """One-shot reap guard attached to a ``Popen`` via ``__dict__.setdefault``."""

    __slots__ = ("lock", "done")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = False


_REAPER_KEY = "_terok_reaper"


def _reap_logs_proc(proc: subprocess.Popen | None) -> None:
    """Terminate, wait, and close the ``podman logs`` child if still alive.

    Shared by every exit path of `_stream_initial_logs` so the
    podman child never leaks as a zombie and its stdout pipe never
    leaks as an open file descriptor.  Safe to call with ``None`` or
    with a child that has already exited.

    Idempotent and thread-safe under two callers racing through (reader
    thread's ``finally`` and the main thread's fallback): a per-process
    `_Reaper` guard claims ownership under a short lock, then
    releases it so the winner can run the terminate/wait/close sequence
    unsynchronised — a wedged reader mustn't stall the main thread's
    fallback.  Writing via ``__dict__`` (not ``setattr``) keeps
    MagicMock-typed procs in tests from auto-creating a truthy flag on
    the very first call.
    """
    if proc is None:
        return
    reaper: _Reaper = proc.__dict__.setdefault(_REAPER_KEY, _Reaper())
    with reaper.lock:
        if reaper.done:
            return
        reaper.done = True
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        else:
            # Already exited — still reap to release zombie slot.
            proc.wait()
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass


def _stream_initial_logs(
    container_name: str,
    timeout_sec: float | None,
    ready_check: Callable[[str], bool],
) -> bool:
    """Follow ``podman logs -f`` in a thread until the ready marker fires."""
    holder: list[bool] = [False]
    stop_event = threading.Event()
    proc_holder: list[subprocess.Popen | None] = [None]

    def _read_loop() -> None:
        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(  # nosec B603 B607 - argv built from fixed verbs + caller-controlled scope/container names - binary PATH lookup is the cross-distro contract
                ["podman", "logs", "-f", container_name],
                executable=require_host_tool("podman"),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if proc.stdout is None:  # stdout=PIPE above guarantees a pipe
                return
            proc_holder[0] = proc
            start_time = time.time()
            buf = b""

            while not stop_event.is_set():
                if timeout_sec is not None and time.time() - start_time >= timeout_sec:
                    break
                if proc.poll() is not None:
                    remaining = proc.stdout.read()
                    if remaining:
                        buf += remaining
                    break
                try:
                    ready, _, _ = select.select([proc.stdout], [], [], 0.2)
                    if not ready:
                        continue
                    chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else b""
                    if not chunk:
                        continue
                    buf += chunk
                except Exception as exc:  # noqa: BLE001
                    log_warning(f"stream_initial_logs read error: {exc}")
                    break

                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line:
                        print(sanitize_log_text(line, color=sys.stdout.isatty()), flush=True)
                        if ready_check(line):
                            holder[0] = True
                            return

            if buf:
                line = buf.decode("utf-8", errors="replace").strip()
                if line:
                    print(sanitize_log_text(line, color=sys.stdout.isatty()), flush=True)
                    if ready_check(line):
                        holder[0] = True
        except Exception as exc:  # noqa: BLE001
            log_warning(f"stream_initial_logs error: {exc}")
        finally:
            _reap_logs_proc(proc)

    stream_thread = threading.Thread(target=_read_loop)
    stream_thread.start()
    stream_thread.join(timeout_sec)

    if stream_thread.is_alive():
        stop_event.set()
        # Reap from the main thread too in case the reader is wedged in
        # select.select and hasn't reached its finally block yet — the
        # podman child still needs its fds closed before we return.
        _reap_logs_proc(proc_holder[0])
        stream_thread.join(timeout=5)

    return holder[0]
