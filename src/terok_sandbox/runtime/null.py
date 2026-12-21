# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Null backend for `.protocol.ContainerRuntime`.

Runs no subprocesses — useful for tests and dry-run modes.  Every handle
operation returns a safe default (``None``, ``False``, ``[]``, empty
strings).  [`NullRuntime.exec`][terok_sandbox.runtime.null.NullRuntime.exec] returns an empty success.

State fixtures can be injected via [`NullRuntime.set_container_state`][terok_sandbox.runtime.null.NullRuntime.set_container_state]
and [`NullRuntime.add_image`][terok_sandbox.runtime.null.NullRuntime.add_image] when tests need a specific shape.
"""

from __future__ import annotations

import socket
from collections.abc import Callable, Mapping
from pathlib import Path  # noqa: TC003 - used in a Protocol argument type
from typing import BinaryIO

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

# A scripted stdio interaction for [`exec_stdio`][terok_sandbox.runtime.null.NullRuntime.exec_stdio] — pairs of
# ``("read", expected_bytes)`` and ``("write", bytes_to_emit)`` operations.
# The reader half asserts what the caller pushes into ``stdin``; the writer
# half emits what the caller will see on ``stdout`` / ``stderr``.
ExecStdioStep = tuple[str, bytes]


class NullLogStream:
    """Empty log stream — yields no lines and closes cleanly."""

    def __iter__(self) -> NullLogStream:
        """Return self — iteration yields nothing."""
        return self

    def __next__(self) -> str:
        """Terminate iteration immediately."""
        raise StopIteration

    def __enter__(self) -> NullLogStream:
        """Enter no-op context."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit no-op context."""

    def close(self) -> None:
        """Nothing to close."""
        return None


class NullPortReservation:
    """Real port reservation (binds a socket) — useful even in null mode
    because callers usually need an actually-free port to hand off."""

    def __init__(self, host: str = "127.0.0.1") -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, 0))
        except BaseException:
            s.close()
            raise
        self._socket: socket.socket | None = s
        self.port = s.getsockname()[1]

    def __enter__(self) -> NullPortReservation:
        """Enter the context."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Release the port."""
        self.close()

    def close(self) -> None:
        """Release the port (idempotent)."""
        if self._socket is not None:
            self._socket.close()
            self._socket = None


class NullContainer:
    """Container handle that reads from a [`NullRuntime`][terok_sandbox.runtime.null.NullRuntime]'s fixtures."""

    def __init__(self, name: str, *, runtime: NullRuntime) -> None:
        self.name = name
        self._runtime = runtime

    def __repr__(self) -> str:
        """Render as ``NullContainer(name='...')``."""
        return f"NullContainer(name={self.name!r})"

    def __eq__(self, other: object) -> bool:
        """Equality by name."""
        return isinstance(other, NullContainer) and self.name == other.name

    def __hash__(self) -> int:
        """Hash by name."""
        return hash(("NullContainer", self.name))

    def inspect(self) -> ContainerInspection | None:
        """Snapshot the fixture, refusing an incomplete identity rather than inventing one."""
        if self.state is None:
            return None
        if not self.id:
            raise RuntimeInspectionError(f"Container fixture {self.name!r} has no ID")
        return ContainerInspection(self.id, self.state, self.image, self.env, tuple(self.mounts))

    @property
    def state(self) -> str | None:
        """Return the fixture state, or ``None`` when unset."""
        return self._runtime._container_states.get(self.name)

    @property
    def running(self) -> bool:
        """Return ``True`` when the fixture state is ``"running"``."""
        return self.state == "running"

    @property
    def started_at(self) -> float | None:
        """Return the fixture start timestamp, or ``None`` when unset."""
        return self._runtime._container_started_at.get(self.name)

    @property
    def image(self) -> Image | None:
        """Return the fixture image, or ``None`` when unset."""
        ref = self._runtime._container_images.get(self.name)
        return self._runtime.image(ref) if ref else None

    @property
    def rw_size(self) -> int | None:
        """Return the fixture rw_size, or ``None`` when unset."""
        return self._runtime._container_rw_sizes.get(self.name)

    @property
    def id(self) -> str | None:
        """Return the fixture container ID, or ``None`` when unset."""
        return self._runtime._container_ids.get(self.name)

    @property
    def mounts(self) -> list[tuple[str, str]]:
        """Return the fixture mounts, or ``[]`` when unset."""
        return list(self._runtime._container_mounts.get(self.name, ()))

    @property
    def env(self) -> dict[str, str]:
        """Fixture environment recorded for this container; ``{}`` when unset."""
        return dict(self._runtime._container_env.get(self.name, {}))

    def start(self) -> None:
        """Flip the fixture state to ``"running"``."""
        self._runtime._container_states[self.name] = "running"

    def stop(self, *, timeout: int = 10) -> None:
        """Flip the fixture state to ``"exited"``."""
        self._runtime._container_states[self.name] = "exited"

    def remove_stopped(self) -> None:
        """Discard the fixture only when it is inactive."""
        if self.state not in {"configured", "created", "exited", "stopped", "dead"}:
            raise RuntimeError(f"Cannot remove {self.name!r} in state {self.state!r}")
        self._runtime._forget_container(self.name)

    def wait(self, timeout: float | None = None) -> int:
        """Return the fixture exit code (default 0)."""
        return self._runtime._container_exit_codes.get(self.name, 0)

    def copy_in(self, src: Path, dest: str) -> None:
        """Record the copy_in call for test inspection."""
        self._runtime._copy_in_calls.append((self.name, src, dest))

    def login_command(self, *, command: tuple[str, ...] = ()) -> list[str]:
        """Return a placeholder login argv."""
        return ["null-exec", self.name, *command]

    def logs(self, *, follow: bool = False, tail: int | None = None) -> LogStream:
        """Return an empty [`NullLogStream`][terok_sandbox.runtime.null.NullLogStream]."""
        return NullLogStream()

    def stream_initial_logs(
        self,
        ready_check: Callable[[str], bool],
        timeout_sec: float | None,
    ) -> bool:
        """Return the fixture readiness result (default ``True``)."""
        return self._runtime._ready_results.get(self.name, True)


class NullImage:
    """Image handle backed by [`NullRuntime`][terok_sandbox.runtime.null.NullRuntime] fixtures."""

    def __init__(self, ref: str, *, runtime: NullRuntime) -> None:
        self.ref = ref
        self._runtime = runtime

    def __repr__(self) -> str:
        """Render as ``NullImage(ref='...')``."""
        return f"NullImage(ref={self.ref!r})"

    def __eq__(self, other: object) -> bool:
        """Equality by ref."""
        return isinstance(other, NullImage) and self.ref == other.ref

    def __hash__(self) -> int:
        """Hash by ref."""
        return hash(("NullImage", self.ref))

    def inspect(self) -> ImageInspection | None:
        """Snapshot a registered image fixture, or confirm that it is absent."""
        return ImageInspection(self.ref, self.labels()) if self.exists() else None

    @property
    def id(self) -> str | None:
        """Return the ref itself when the image exists, else ``None``."""
        return self.ref if self.exists() else None

    @property
    def repository(self) -> str:
        """Return the fixture repository, or ``""``."""
        return self._runtime._image_records.get(self.ref, {}).get("repository", "")

    @property
    def tag(self) -> str:
        """Return the fixture tag, or ``""``."""
        return self._runtime._image_records.get(self.ref, {}).get("tag", "")

    @property
    def size(self) -> str:
        """Return the fixture size, or ``""``."""
        return self._runtime._image_records.get(self.ref, {}).get("size", "")

    @property
    def created(self) -> str:
        """Return the fixture created timestamp, or ``""``."""
        return self._runtime._image_records.get(self.ref, {}).get("created", "")

    def exists(self) -> bool:
        """Return ``True`` when the fixture lists this ref."""
        return self.ref in self._runtime._image_records

    def labels(self) -> dict[str, str]:
        """Return the fixture labels, or ``{}``."""
        return dict(self._runtime._image_labels.get(self.ref, {}))

    def history(self) -> list[str]:
        """Return the fixture history, or ``[]``."""
        return list(self._runtime._image_history.get(self.ref, ()))

    def remove(self) -> bool:
        """Remove from the fixture; return ``True`` when actually removed."""
        had = self.ref in self._runtime._image_records
        self._runtime._image_records.pop(self.ref, None)
        self._runtime._image_labels.pop(self.ref, None)
        self._runtime._image_history.pop(self.ref, None)
        return had


class NullRuntime:
    """Stub [`ContainerRuntime`][terok_sandbox.ContainerRuntime] for tests and dry-run modes.

    All state lives in dictionaries on the runtime instance.  Tests
    pre-populate fixtures via the [`set_container_state`][terok_sandbox.runtime.null.NullRuntime.set_container_state],
    [`add_image`][terok_sandbox.runtime.null.NullRuntime.add_image], etc. helpers.
    """

    def __init__(self) -> None:
        self._container_states: dict[str, str] = {}
        self._container_started_at: dict[str, float] = {}
        self._container_images: dict[str, str] = {}
        self._container_rw_sizes: dict[str, int] = {}
        self._container_ids: dict[str, str] = {}
        self._container_annotations: dict[str, dict[str, str]] = {}
        self._container_mounts: dict[str, tuple[tuple[str, str], ...]] = {}
        self._container_env: dict[str, dict[str, str]] = {}
        self._container_exit_codes: dict[str, int] = {}
        self._ready_results: dict[str, bool] = {}
        self._image_records: dict[str, dict[str, str]] = {}
        self._image_labels: dict[str, dict[str, str]] = {}
        self._image_history: dict[str, tuple[str, ...]] = {}
        self._exec_results: dict[tuple[str, tuple[str, ...]], ExecResult] = {}
        self._exec_stdio_scripts: dict[
            tuple[str, tuple[str, ...]], tuple[tuple[ExecStdioStep, ...], int]
        ] = {}
        self._exec_stdio_calls: list[tuple[str, tuple[str, ...], dict[str, str]]] = []
        self._copy_in_calls: list[tuple[str, Path, str]] = []
        self._force_remove_calls: list[list[str]] = []

    # -- Fixture setters ----------------------------------------------------

    def set_container_state(self, name: str, state: str) -> None:
        """Record *state* (``"running"``, ``"exited"``, ...) for container *name*."""
        self._container_states[name] = state

    def set_container_started_at(self, name: str, timestamp: float) -> None:
        """Record the start timestamp of container *name*."""
        self._container_started_at[name] = timestamp

    def set_container_image(self, name: str, image_ref: str) -> None:
        """Record the image ref behind container *name*."""
        self._container_images[name] = image_ref

    def set_container_rw_size(self, name: str, bytes_: int) -> None:
        """Record the writable-layer size of container *name*."""
        self._container_rw_sizes[name] = bytes_

    def set_container_id(self, name: str, container_id: str) -> None:
        """Record the full container ID [`Container.id`][terok_sandbox.runtime.Container.id] returns for *name*."""
        self._container_ids[name] = container_id

    def set_container_annotations(self, name: str, annotations: dict[str, str]) -> None:
        """Record host-side annotations for containment inventory tests."""
        self._container_annotations[name] = dict(annotations)

    def inventory(
        self,
        *,
        timeout: float = 10,  # NOSONAR(S1172) - required protocol timeout
    ) -> list[RuntimeContainer]:
        """Return fixture identities and annotations without blocking; no timeout is needed."""
        return [
            RuntimeContainer(
                self._container_ids[name],
                name,
                state,
                dict(self._container_annotations.get(name, {})),
            )
            for name, state in self._container_states.items()
        ]

    def force_stop(
        self,
        container_id: str,
        *,
        timeout: float = 10,  # NOSONAR(S1172) - required protocol timeout
    ) -> None:
        """Stop the fixture by exact ID without blocking, or raise when it is absent."""
        for name, identity in self._container_ids.items():
            if identity == container_id:
                self._container_states[name] = "exited"
                return
        raise RuntimeError("Container ID not found")

    def set_container_env(self, name: str, env: dict[str, str]) -> None:
        """Fixture hook: record the environment *name* was created with."""
        self._container_env[name] = dict(env)

    def set_container_mounts(self, name: str, mounts: tuple[tuple[str, str], ...]) -> None:
        """Record the ``(source, destination)`` mounts for container *name*."""
        self._container_mounts[name] = mounts

    def set_exit_code(self, name: str, code: int) -> None:
        """Record the exit code [`Container.wait`][terok_sandbox.runtime.Container.wait] will return for *name*."""
        self._container_exit_codes[name] = code

    def set_ready_result(self, name: str, ready: bool) -> None:
        """Record the outcome [`Container.stream_initial_logs`][terok_sandbox.runtime.Container.stream_initial_logs] returns."""
        self._ready_results[name] = ready

    def add_image(
        self,
        ref: str,
        *,
        repository: str = "",
        tag: str = "",
        size: str = "",
        created: str = "",
        labels: dict[str, str] | None = None,
        history: tuple[str, ...] = (),
    ) -> None:
        """Register an image fixture."""
        self._image_records[ref] = {
            "repository": repository,
            "tag": tag,
            "size": size,
            "created": created,
        }
        if labels:
            self._image_labels[ref] = dict(labels)
        if history:
            self._image_history[ref] = tuple(history)

    def set_exec_result(
        self,
        container_name: str,
        cmd: tuple[str, ...],
        result: ExecResult,
    ) -> None:
        """Pre-register the result [`exec`][exec] returns for exact *cmd*."""
        self._exec_results[(container_name, cmd)] = result

    def set_exec_stdio_script(
        self,
        container_name: str,
        cmd: tuple[str, ...],
        script: tuple[ExecStdioStep, ...],
        *,
        exit_code: int = 0,
    ) -> None:
        """Pre-register a stdio interaction for [`exec_stdio`][terok_sandbox.runtime.null.NullRuntime.exec_stdio].

        *script* is a sequence of ``("read", bytes)`` / ``("write", bytes)``
        steps replayed in order: ``read`` consumes the matching prefix from
        the caller-supplied *stdin*; ``write`` emits the bytes to *stdout*.
        Use this to drive deterministic ACP-handshake tests without spinning
        up a real container.
        """
        self._exec_stdio_scripts[(container_name, cmd)] = (tuple(script), exit_code)

    # -- Protocol surface ---------------------------------------------------

    def container(self, name: str) -> Container:
        """Return a [`NullContainer`][terok_sandbox.runtime.null.NullContainer] handle."""
        return NullContainer(name, runtime=self)

    def containers_with_prefix(self, prefix: str) -> list[Container]:
        """Return fixtures whose name starts with ``prefix-``."""
        return [
            NullContainer(name, runtime=self)
            for name in self._container_states
            if name.startswith(f"{prefix}-")
        ]

    def image(self, ref: str) -> Image:
        """Return a [`NullImage`][terok_sandbox.runtime.null.NullImage] handle."""
        return NullImage(ref, runtime=self)

    def images(self, *, dangling_only: bool = False) -> list[Image]:
        """Return fixture images; *dangling_only* filters by ``tag == "<none>"``."""
        images: list[Image] = []
        for ref, rec in self._image_records.items():
            if dangling_only and rec.get("tag") != "<none>":
                continue
            images.append(NullImage(ref, runtime=self))
        return images

    def exec(
        self,
        container: Container,
        cmd: list[str],
        *,
        timeout: float | None = None,
        max_output_bytes: int = EXEC_OUTPUT_LIMIT,
    ) -> ExecResult:
        """Return a pre-registered result, or a default empty success."""
        del timeout, max_output_bytes  # protocol shape; nothing to bound in a scripted reply
        key = (container.name, tuple(cmd))
        return self._exec_results.get(key, ExecResult(exit_code=0, stdout="", stderr=""))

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
        """Replay a pre-registered stdio script, or no-op with exit code 0.

        Records every call (with env) for test inspection.  When a script is
        registered for ``(container, cmd)``, replays it in order: ``read``
        consumes from *stdin* and asserts a match; ``write`` pushes bytes to
        *stdout*.  Without a script, returns immediately with exit code 0
        — matches the empty-success default of [`exec`][terok_sandbox.runtime.null.NullRuntime.exec].
        """
        key = (container.name, tuple(cmd))
        self._exec_stdio_calls.append((container.name, tuple(cmd), dict(env or {})))
        script_entry = self._exec_stdio_scripts.get(key)
        if script_entry is None:
            return 0
        script, exit_code = script_entry
        for direction, payload in script:
            if direction == "read":
                got = stdin.read(len(payload))
                if got != payload:
                    raise AssertionError(
                        f"NullRuntime.exec_stdio script mismatch for {cmd!r}: "
                        f"expected {payload!r}, got {got!r}"
                    )
            elif direction == "write":
                stdout.write(payload)
                stdout.flush()
            else:
                raise ValueError(f"unknown exec_stdio script direction: {direction!r}")
        return exit_code

    def force_remove(self, containers: list[Container]) -> list[ContainerRemoveResult]:
        """Record the call and clear every fixture for each container."""
        names = [c.name for c in containers]
        self._force_remove_calls.append(names)
        for name in names:
            self._forget_container(name)
        return [ContainerRemoveResult(name=n, removed=True) for n in names]

    def _forget_container(self, name: str) -> None:
        """Clear all fixtures for a removed container."""
        self._container_states.pop(name, None)
        self._container_started_at.pop(name, None)
        self._container_images.pop(name, None)
        self._container_rw_sizes.pop(name, None)
        self._container_ids.pop(name, None)
        self._container_mounts.pop(name, None)
        self._container_env.pop(name, None)
        self._container_annotations.pop(name, None)
        self._container_exit_codes.pop(name, None)
        self._ready_results.pop(name, None)
        self._exec_results = {
            key: result for key, result in self._exec_results.items() if key[0] != name
        }

    def reserve_port(self, host: str = "127.0.0.1") -> PortReservation:
        """Reserve a real host port (even null backend callers want a live port)."""
        return NullPortReservation(host)
