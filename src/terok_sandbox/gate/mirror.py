# SPDX-FileCopyrightText: 2025 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Host-side git gate (mirror) management and upstream comparison.

The git gate is a bare git repository stored on the host.  Its role varies
with how the caller configures it:

- **Upstream set, gatekeeping mode** — the gate is a mirror of upstream
  and is the *only* repository the container can access, enforcing human
  review before changes reach upstream.
- **Upstream set, online mode** — the gate mirrors upstream and serves as
  a read-only clone accelerator (faster than cloning over the network).
- **No upstream** — ``sync()`` initialises the gate as a remoteless bare
  repo that the container can still push to.  Nothing is fetched because
  there is no remote.  When an upstream is configured later, the next
  sync adopts it: the branches the gate already holds stay gate-only
  until upstream has them.

[`GitGate`][terok_sandbox.gate.mirror.GitGate] is the main service class — wraps git CLI operations for
syncing, comparing, and querying the gate.

All constructor parameters are plain values (strings, paths) — no
terok-specific types like ``ProjectConfig``.

Ref model
---------

The gate keeps these ref namespaces, and the split is what makes sync safe:

- ``refs/heads/*`` — the container-facing view.  Sync on its own only ever
  *creates* branches or *fast-forwards* them; every other change (delete,
  non-fast-forward move) is returned as a pending op and applied only via
  [`apply_pending_ops`][terok_sandbox.gate.mirror.GitGate.apply_pending_ops]
  after the operator confirmed it.  Agent work pushed to the gate but not
  yet upstream therefore survives any number of syncs, and a branch that
  the gate holds ahead of upstream proposes nothing at all — only an
  upstream rewrite, or a gate tip that no longer holds upstream's (both
  sides moved, or the gate branch was force-pushed), puts a branch up for
  a confirmed force-update.
- ``refs/terok/upstream/*`` — a private snapshot of upstream's heads.  It
  is the "what did upstream have last time" memory that classifies each
  branch: a gate head equal to its snapshot entry has no gate-local work
  (a destructive op on it is *lossless*), anything else diverged locally
  (*lossy*).
- ``refs/terok/incoming/*`` — where a fetch puts upstream's heads.  The
  snapshot moves to them only once the attic holds every tip that the move
  erases, and the move empties this namespace again.  Incoming refs that
  are left over mark a move that did not finish.
- ``refs/terok/backup/<branch>/<stamp>-<sha12>`` — the old tip of every
  destructively changed branch, written before the change so nothing ever
  becomes unreachable.  Sync writes these before applying a confirmed
  destructive op; the gate's ``post-receive`` hook (see
  [`terok_sandbox.gate.hooks`][]) writes the same refs when an *agent*
  force-pushes or deletes a branch, so both sides of the gate share one
  backup trail.  Expired per the retention policy by
  [`prune_backups`][terok_sandbox.gate.mirror.GitGate.prune_backups];
  behind the named backups, ``logAllRefUpdates=always`` keeps the reflog
  as the unnamed last resort (``gc.reflogExpire``, 90 days by default) —
  for branches that still exist: a deleted branch takes its reflog along.
- ``refs/terok/attic/<branch>`` — the last upstream tip a branch had
  before upstream stopped holding the gate head (deleted or rewritten
  upstream, or work pushed to the gate).  The snapshot forgets that tip
  at its next move, but it is exactly what proves a pending op lossless,
  and what tells an upstream rewrite from work not yet published — so the
  attic keeps it until the branch is resolved (op applied, or gate and
  upstream agree again — the snapshot move that records the agreement
  drops the entry in the same ref transaction).  First writer wins: across
  repeated upstream rewrites the attic still names the last tip the gate
  was actually in sync with.

The whole ``refs/terok`` namespace is hidden (``transfer.hideRefs``), so
containers can neither see nor overwrite the snapshot, attic, or backups —
a container that could push the snapshot could forge "lossless".

Value types returned by ``GitGate`` methods:

- [`GateSyncResult`][terok_sandbox.gate.mirror.GateSyncResult] — full sync outcome: applied ops, pending
  destructive ops, kept gate-only branches (``upstream_url`` is ``None``
  for remoteless gates)
- [`AppliedOp`][terok_sandbox.gate.mirror.AppliedOp] / [`PendingOp`][terok_sandbox.gate.mirror.PendingOp] — one branch-level ref change,
  performed or awaiting confirmation
- [`ApplyPendingResult`][terok_sandbox.gate.mirror.ApplyPendingResult] — outcome of applying confirmed pending ops
- [`BackupRef`][terok_sandbox.gate.mirror.BackupRef] — one parsed backup ref
- [`CommitInfo`][terok_sandbox.gate.mirror.CommitInfo] — single commit metadata (hash, date, author, message)
- [`GateStalenessInfo`][terok_sandbox.gate.mirror.GateStalenessInfo] — frozen comparison of gate HEAD vs upstream HEAD
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import logging
import os
import re
import shlex
import shutil
import subprocess  # nosec B404 - driving git for upstream mirror operations
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from terok_util import require_host_tool

if TYPE_CHECKING:
    from ..config import SandboxConfig


class GateAuthNotConfigured(RuntimeError):
    """Raised when a scope has no vault key and personal-SSH fallback is not opted in.

    Callers (the ``gate-sync`` CLI dispatch) turn this into a two-door
    remediation hint:

    - generate a terok-managed key with ``terok ssh-init <project>`` and
      register it upstream, or
    - opt in to the user's own ``~/.ssh`` keys with ``--use-personal-ssh``
      (or ``ssh.use_personal: true`` in the project YAML).
    """

    def __init__(self, scope: str) -> None:
        self.scope = scope
        super().__init__(
            f"No SSH key is assigned to scope {scope!r} and personal-SSH "
            "fallback is not enabled.  Either run `terok ssh-init` to "
            "generate one, or pass --use-personal-ssh."
        )


logger = logging.getLogger(__name__)

# ---------- Vocabulary ----------


OpKind = Literal["create", "fast_forward", "force_update", "delete"]
"""Branch-level ref change kinds.  ``create``/``fast_forward`` are the only
kinds sync applies on its own; ``force_update``/``delete`` only ever appear
as pending ops."""

PendingReason = Literal["upstream_rewrite", "diverged", "upstream_delete", "unknown_provenance"]
"""Why a destructive op is proposed.  ``upstream_rewrite`` marks a branch
whose upstream tip no longer holds the tip the gate was last in sync with:
a force-push rewrote or rewound it.  ``diverged`` marks a branch whose gate
tip no longer holds upstream's tip although upstream did not rewrite it:
both sides gained commits, or the gate branch itself was force-pushed.
``unknown_provenance`` marks branches found during migration from a
pre-snapshot mirror gate — upstream doesn't have them *now*, but whether it
ever did is unknowable, so they are surfaced once and otherwise left alone."""


class AppliedOp(TypedDict):
    """One branch-level ref change sync (or an approved apply) performed."""

    branch: str
    kind: OpKind
    old_sha: str | None  # None for create
    new_sha: str | None  # None for delete


class PendingOp(TypedDict):
    """A destructive branch change awaiting operator confirmation.

    ``lossless`` is the heart of the safety story: ``True`` means the gate
    tip equals what upstream last advertised for this branch — no agent
    commits would be discarded.  ``gate_only_commits`` quantifies the lossy
    case (``None`` when provenance is unknown and the count would be
    meaningless).  ``gate_sha`` doubles as the compare-and-swap guard in
    [`apply_pending_ops`][terok_sandbox.gate.mirror.GitGate.apply_pending_ops]:
    an op is refused if the branch moved since it was proposed.
    """

    branch: str
    kind: Literal["force_update", "delete"]
    reason: PendingReason
    gate_sha: str
    upstream_sha: str | None  # None for delete
    old_snapshot_sha: str | None  # None when provenance is unknown
    lossless: bool
    gate_only_commits: int | None


class GateSyncResult(TypedDict):
    """Result of a gate sync operation.

    ``upstream_url`` is ``None`` when the gate is initialised without a
    remote — a local-only mirror that the container can push to but that
    never fetches external commits.

    ``pending`` ops are *proposals*, not failures — a sync that fetched
    cleanly and applied its safe ops reports ``success: True`` regardless
    of how much destructive work awaits confirmation.  ``notes`` carries
    non-fatal observations (moved tags, expired backups, foreign refs).

    The clone-cache refresh is best-effort: ``cache_error`` carries the
    failure description when the refresh was attempted and failed, so
    callers can report it instead of silently claiming a clean sync.
    ``cache_refreshed`` stays ``False`` both on failure and when no
    cache is configured; ``cache_error`` distinguishes the two.
    """

    path: str
    upstream_url: str | None
    created: bool
    migrated: bool
    success: bool
    errors: list[str]
    notes: list[str]
    applied: list[AppliedOp]
    pending: list[PendingOp]
    gate_only_branches: list[str]
    cache_refreshed: bool
    cache_error: str | None


class ApplyPendingResult(TypedDict):
    """Result of applying operator-confirmed pending ops.

    Ops whose branch moved between proposal and apply land in ``errors``
    and leave the branch untouched — the rest are still applied, so a
    single race never voids a whole confirmation.  ``backups`` maps each
    changed branch to the backup ref holding its previous tip (empty when
    backups are disabled).
    """

    success: bool
    applied: list[AppliedOp]
    backups: dict[str, str]
    errors: list[str]


class BackupRef(TypedDict):
    """One parsed ``refs/terok/backup/…`` entry."""

    ref: str
    branch: str
    saved_at: str  # ISO timestamp parsed from the ref name
    sha: str  # the backed-up tip (full sha the ref points at)


class RestoreBackupResult(TypedDict):
    """Outcome of restoring a branch from a backup ref."""

    branch: str
    restored_sha: str | None  # tip the branch points at after the restore
    previous_backup_ref: str | None  # backup taken of the tip the restore replaced
    error: str | None


class CommitInfo(TypedDict):
    """Information about a single git commit."""

    commit_hash: str
    commit_date: str
    commit_message: str
    commit_author: str


@dataclass(frozen=True)
class GateStalenessInfo:
    """Result of comparing gate vs upstream."""

    branch: str | None
    gate_head: str | None
    upstream_head: str | None
    is_stale: bool
    commits_behind: int | None  # None if couldn't determine
    commits_ahead: int | None  # None if couldn't determine
    last_checked: str  # ISO timestamp
    error: str | None


# ---------- Ref-model constants ----------

#: Hidden namespace root — everything terok-private lives under it, and
#: ``transfer.hideRefs`` keeps containers away from all of it at once.
_TEROK_NAMESPACE = "refs/terok"
_SNAPSHOT_PREFIX = "refs/terok/upstream/"
_BACKUP_PREFIX = "refs/terok/backup/"
_ATTIC_PREFIX = "refs/terok/attic/"
_INCOMING_PREFIX = "refs/terok/incoming/"
_HEADS_PREFIX = "refs/heads/"
_FETCH_REFSPEC = f"+{_HEADS_PREFIX}*:{_SNAPSHOT_PREFIX}*"
_MIRROR_REFSPEC = "+refs/*:refs/*"  # what ``git clone --mirror`` configures
_UNCONFIGURED_DEFAULT_BRANCH = "main"  # where a gate without an upstream starts
_LS_REMOTE_NO_MATCH = 2  # ``git ls-remote --exit-code``: answered, but no such ref
_INCOMING_REFSPEC = f"+{_HEADS_PREFIX}*:{_INCOMING_PREFIX}*"
#: Gate config key naming the upstream that the snapshot holds in full.
_SNAPSHOT_ORIGIN_KEY = "terok.snapshotOrigin"
#: git's "ref must not exist yet" / "delete unconditionally" CAS sentinel.
_ZERO_SHA = "0" * 40
#: Timestamp format baked into backup ref names — sortable, filesystem- and
#: refname-safe, and the retention clock (commit dates would lie about when
#: the *backup* was taken).
_BACKUP_STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
_BACKUP_STAMP_RE = re.compile(r"^(\d{8}T\d{6}Z)-([0-9a-f]{12})$")


def _git(
    gate_dir: Path | str,
    *args: str,
    env: dict | None = None,
    timeout: float = 30,
    check: bool = False,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a git subcommand inside *gate_dir* with captured text output; *input_text* is its stdin."""
    return subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
        ["git", "-C", str(gate_dir), *args],
        executable=require_host_tool("git"),
        input=input_text,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=check,
    )


# ---------- GitGate class (Repository + Gateway pattern) ----------


class GitGate:
    """Repository + Gateway for a host-side git gate mirror.

    Manages the bare git mirror that containers clone from.  Provides
    operations for initial creation, incremental sync from upstream,
    selective branch fetching, and staleness detection.

    Constructor takes plain parameters — no terok-specific types.
    """

    def __init__(
        self,
        *,
        scope: str,
        gate_path: Path | str,
        upstream_url: str | None = None,
        default_branch: str | None = None,
        use_personal_ssh: bool = False,
        validate_gate_fn: Callable[[str], None] | None = None,
        clone_cache_base: Path | str | None = None,
        backups_enabled: bool = True,
        backup_retention_days: int = 30,
    ) -> None:
        """Initialise with plain parameters.

        Parameters
        ----------
        scope:
            Credential scope for this gate's owner.  Used to locate the
            per-scope vault SSH-agent socket.
        gate_path:
            Path to the bare git mirror on the host.
        upstream_url:
            Git upstream URL to sync from.
        default_branch:
            Branch name used for staleness comparisons, and the branch a
            gate without an upstream starts on (``main`` when unset).
        use_personal_ssh:
            When ``True``, skip the vault socket entirely and let git fall
            through to the user's ``~/.ssh`` keys / loaded agent.  Default
            ``False`` — "terok never touches your real keys" is the advertised
            property.  Opt in per-invocation (``--use-personal-ssh``) or
            per-project (``ssh.use_personal: true`` in project YAML).
        validate_gate_fn:
            Optional callback ``(scope) -> None`` that validates no other
            scope uses the same gate with a different upstream.  Injected by
            the orchestration layer; omitted for standalone use.
        clone_cache_base:
            Base directory for non-bare clone caches.  When set,
            [`sync`][terok_sandbox.gate.mirror.GitGate.sync] refreshes a working-tree cache at
            ``clone_cache_base / scope`` after updating the bare mirror.
            The cache accelerates task startup by enabling a host-side
            file copy instead of a full ``git clone``.
        backups_enabled:
            When ``True`` (default), every destructive branch change applied
            via [`apply_pending_ops`][terok_sandbox.gate.mirror.GitGate.apply_pending_ops]
            saves the old tip under ``refs/terok/backup/`` in the same ref
            transaction.  Opt out per project when the reflog alone is
            protection enough: it keeps the old tips of a force-updated
            branch, but a deleted branch takes its reflog along.
        backup_retention_days:
            Backups older than this are expired by
            [`prune_backups`][terok_sandbox.gate.mirror.GitGate.prune_backups]
            (which a successful sync runs automatically).  ``0`` keeps
            backups forever.
        """
        self._scope = scope
        self._gate_path = Path(gate_path)
        self._upstream_url = upstream_url
        self._default_branch = default_branch
        self._use_personal_ssh = use_personal_ssh
        self._validate_gate_fn = validate_gate_fn
        self._clone_cache_base = Path(clone_cache_base) if clone_cache_base else None
        self._backups_enabled = backups_enabled
        self._backup_retention_days = backup_retention_days
        self._signer: _EphemeralSigner | None = None

    @property
    def cache_path(self) -> Path | None:
        """Clone cache directory for this scope, or ``None`` if caching is disabled."""
        return (self._clone_cache_base / self._scope) if self._clone_cache_base else None

    def _ssh_env(self) -> dict:
        """Return a subprocess env dict, injecting SSH config only for SSH upstreams.

        HTTPS upstreams don't use SSH at all, so we hand git an unmodified
        env in that case — fetching `GateAuthNotConfigured` on an HTTPS
        project would be absurd.  For SSH upstreams the ephemeral signer
        is lazy-started on first call and reused for the gate's lifetime.
        """
        if not is_ssh_url(self._upstream_url):
            return os.environ.copy()
        if self._use_personal_ssh:
            return os.environ.copy()  # let the user's ambient SSH handle it
        if self._signer is None:
            self._signer = _EphemeralSigner.start(self._scope)
        env = os.environ.copy()
        env["SSH_AUTH_SOCK"] = str(self._signer.socket_path)
        # Trust-on-first-use against a persistent known_hosts file rather
        # than disabling host-key verification: the first sync of a given
        # upstream pins the host key, and every subsequent sync verifies
        # against the pin.  The file lives beside the bare mirrors (one
        # per gate base path) so it survives across syncs and repos.
        known_hosts = self._known_hosts_path()
        env["GIT_SSH_COMMAND"] = shlex.join(
            [
                require_host_tool("ssh"),
                "-F",
                "/dev/null",
                "-o",
                f"IdentityAgent={self._signer.socket_path}",
                "-o",
                "IdentityFile=none",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                f"UserKnownHostsFile={known_hosts}",
            ]
        )
        return env

    def _known_hosts_path(self) -> Path:
        """Return the persistent known_hosts file for this gate's mirrors.

        Lives at ``<gate base>/.known_hosts`` (the gate base is the parent
        of the per-repo bare mirror).  Created empty 0600 on first use so
        ``StrictHostKeyChecking=accept-new`` can append the pinned key.
        """
        path = self._gate_path.parent / ".known_hosts"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o600, exist_ok=True)
        return path

    def close(self) -> None:
        """Stop the ephemeral signer this gate started, if any.

        Idempotent.  Long-lived processes (the TUI) should call this
        explicitly so the signer thread and temp socket don't outlive
        the gate's last use.
        """
        if self._signer is not None:
            self._signer.stop()
            self._signer = None

    def __del__(self) -> None:
        """Best-effort signer teardown on GC."""
        with contextlib.suppress(Exception):  # __del__ never raises
            self.close()

    def _validate_gate(self) -> None:
        """Run the injected gate validation callback, if any."""
        if self._validate_gate_fn:
            self._validate_gate_fn(self._scope)

    @property
    def _lock_path(self) -> Path:
        """The file whose lock serialises the operations that change this gate.

        It lives beside the gate, not inside it: a sync may create the
        gate directory, or remove it and create it again.
        """
        return self._gate_path.with_name(f".{self._gate_path.name}.lock")

    @contextlib.contextmanager
    def _one_operation_at_a_time(self) -> Iterator[None]:
        """Hold this gate's lock; any other operation that changes the gate waits here.

        A sync reads the snapshot, replaces it, and plans from the
        difference.  Two syncs that interleave those steps plan from each
        other's snapshot, and one of them may fetch from another upstream.
        A confirmed op or a restore that runs in the middle of a sync moves
        a branch under the plan, and its attic clean-up races the attic
        writes.  So every operation that changes the gate holds this lock:
        sync, applying pending ops, and restoring, deleting or expiring
        backups.  Pushes from containers do not take it; the
        compare-and-swap on every ref move covers them.

        The lock is an advisory ``flock``, so it also holds between
        processes (the TUI poller and a CLI sync) and between threads.
        Closing the file releases it: a holder that dies cannot strand it.
        It does not nest: a holder that calls a locking method of the same
        gate waits for itself.
        """
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def sync(
        self,
        branches: list[str] | None = None,
        force_reinit: bool = False,
    ) -> GateSyncResult:
        """Sync the host-side git gate from upstream, destroying nothing.

        With an upstream configured, clones (or fetches) from it using the
        project's SSH setup.  Without one, initialises a bare repo in place
        and returns a no-op sync — the gate then serves as a local-only
        remote that the container can push to, giving the agent somewhere
        to stage commits even when there is nothing external to mirror.

        A remoteless gate that already exists is a proper no-op: nothing
        re-initialises, and the returned op lists are empty.

        The configured upstream is the one the gate fetches from.  An
        existing gate whose origin differs — or that has none, because it
        started remoteless — fetches everything from it directly, and
        records it as its origin once that fetch succeeded.  A switch that
        fails before its recording changes no gate branch and no snapshot
        entry, and the next sync tries it again.  The branches of a
        formerly remoteless gate have no upstream history, so they come
        back as ``gate_only_branches``, never as pending deletes.

        Only safe branch changes are applied here — creates and
        fast-forwards.  Deletes and non-fast-forward moves come back as
        ``pending`` proposals for
        [`apply_pending_ops`][terok_sandbox.gate.mirror.GitGate.apply_pending_ops];
        branches that exist only on the gate (agent work not yet upstream)
        are listed in ``gate_only_branches`` and never touched.  A branch
        that the gate holds ahead of upstream is not touched either, and
        proposes nothing unless upstream rewrites it.

        *branches* restricts the sync to the named branches (the auto-sync
        allowlist); the default full sync covers everything upstream has.
        A sync fetches everything until the snapshot holds the configured
        upstream in full: after a switch, all of the snapshot describes the
        former upstream.  *branches* still limits which gate branches such
        a sync touches.

        ``force_reinit`` recreates the whole local footprint — the bare
        mirror *and* the clone cache — so a hopeless state can always be
        recovered with one flag.  Deletion failures propagate: rebuilding
        over stale or partial data would silently defeat the point of a
        from-scratch recovery.  This is the one path that still discards
        gate-local work, which is exactly why it hides behind an explicit
        operator flag and never runs implicitly.

        One operation that changes the gate runs at a time.  A second sync,
        from any process or thread, waits until the first is done.
        """
        self._validate_gate()
        with self._one_operation_at_a_time():
            return self._sync(branches, force_reinit)

    def _sync(self, branches: list[str] | None, force_reinit: bool) -> GateSyncResult:
        """Do the work of [`sync`][terok_sandbox.gate.mirror.GitGate.sync] under the gate's lock."""
        gate_dir = self._gate_path
        gate_exists = gate_dir.exists()
        gate_dir.parent.mkdir(parents=True, exist_ok=True)

        env = self._ssh_env()
        created = False
        if force_reinit:
            if gate_exists:
                shutil.rmtree(gate_dir)
                gate_exists = False
            if self.cache_path is not None and self.cache_path.exists():
                shutil.rmtree(self.cache_path)

        if not gate_exists:
            if self._upstream_url:
                _clone_gate_mirror(self._upstream_url, gate_dir, env)
                _normalise_fresh_gate(gate_dir)
            else:
                _init_remoteless_gate(gate_dir, self._default_branch)
            created = True

        # A remoteless gate has nothing to fetch — skip the upstream fetch
        # (which would fail on a repo with no origin) and the clone-cache
        # refresh (there is no upstream state to track).  Every sync still
        # asserts the protection, so a gate created without it gains it.
        if not self._upstream_url:
            error = None
            try:
                _ensure_gate_protection(gate_dir)
            except subprocess.CalledProcessError as exc:
                error = f"gate protection failed: {_describe_git_failure(exc)}"
            return _empty_sync_result(str(gate_dir), created=created, error=error)

        migrated, errors, notes, applied, pending, gate_only = self._sync_from_upstream(
            self._upstream_url, env, branches, freshly_created=created
        )
        success = not errors

        # A dangling gate HEAD breaks every fresh clone of the gate, so a
        # failed heal is a sync failure, not a footnote.
        if success and (head_error := self._align_gate_head(env)):
            errors.append(head_error)
            success = False

        if success and (expired := self._prune_backups(self._backup_retention_days)):
            notes.append(f"expired {len(expired)} backup ref(s) past retention")

        # Refresh the non-bare clone cache from the bare mirror (best-effort).
        cache_error: str | None = None
        cache_refreshed = False
        if success and self._clone_cache_base:
            cache_error = self._refresh_clone_cache()
            cache_refreshed = cache_error is None

        return {
            "path": str(gate_dir),
            "upstream_url": self._upstream_url,
            "created": created,
            "migrated": migrated,
            "success": success,
            "errors": errors,
            "notes": notes,
            "applied": applied,
            "pending": pending,
            "gate_only_branches": gate_only,
            "cache_refreshed": cache_refreshed,
            "cache_error": cache_error,
        }

    def _sync_from_upstream(
        self, upstream_url: str, env: dict, branches: list[str] | None, *, freshly_created: bool
    ) -> tuple[bool, list[str], list[str], list[AppliedOp], list[PendingOp], list[str]]:
        """Normalise config, fetch, classify, apply safe ops — the sync core.

        Returns ``(migrated, errors, notes, applied, pending,
        gate_only_branches)``.  A pre-existing gate may still carry the
        destructive mirror configuration (``+refs/*:refs/*`` + prune);
        that is normalised exactly once here, and a migration sync whose
        gate holds no snapshot memory yet classifies differently.

        The fetch puts upstream's heads into ``refs/terok/incoming/``.  The
        snapshot moves to them only after the attic holds every tip that
        the move erases, so a failure at any step loses no tip that a
        pending op needs.  The same move drops the attic entries of the
        branches whose sampled head upstream holds again, so neither a push
        that follows the move nor a sync that stops after it leaves an
        entry from before that agreement.  The move empties the incoming
        namespace, and
        incoming refs that are left over make the next sync fetch in full.
        So does a snapshot that does not hold the configured upstream in
        full (``terok.snapshotOrigin`` names the upstream that it holds):
        a selection would refresh only part of it.

        A pre-existing gate whose origin is not *upstream_url* is
        switching upstream.  It fetches everything from the new upstream
        directly.  Once that fetch succeeded and the attic is ready, it
        records the new origin, and then the snapshot moves.  Between the
        two, [`pending_ops`][terok_sandbox.gate.mirror.GitGate.pending_ops]
        proposes nothing.  A switch that fails before its recording
        changes no gate branch and no snapshot entry; it keeps the
        recorded origin, and the next sync tries it again.  A gate without
        an origin started remoteless and has no mirror configuration to
        normalise.

        Any exception collapses into ``errors``: sync is a boundary the
        TUI poller and CLI call in loops, and a transient git hiccup must
        degrade into a reportable failed sync, not a crash.
        """
        migrated = False
        errors: list[str] = []
        notes: list[str] = []
        applied: list[AppliedOp] = []
        pending: list[PendingOp] = []
        gate_only: list[str] = []
        gate_dir = self._gate_path
        origin = _as_origin_url(upstream_url)
        recorded = [origin]  # a gate that this sync created was cloned from it
        try:
            if not freshly_created:
                urls = _git(gate_dir, "config", "--get-all", "remote.origin.url")
                recorded = urls.stdout.splitlines()
                if recorded:
                    migrated = _ensure_gate_config(gate_dir)
                else:
                    _ensure_gate_protection(gate_dir)
            switching = recorded != [origin]
            held = _git(gate_dir, "config", "--get", _SNAPSHOT_ORIGIN_KEY).stdout.strip()
            unfinished = bool(_read_refs(gate_dir, _INCOMING_PREFIX))
            selection = None if switching or held != origin or unfinished else branches or None
            old_snapshot = _read_refs(gate_dir, _SNAPSHOT_PREFIX)
            if fetch_error := self._fetch_upstream(
                env, selection, notes, source=origin if switching else "origin"
            ):
                errors.append(fetch_error)
            else:
                incoming = _read_refs(gate_dir, _INCOMING_PREFIX)
                new_snapshot = (
                    incoming
                    if selection is None
                    else {b: sha for b, sha in old_snapshot.items() if b not in selection}
                    | incoming
                )
                heads = _read_refs(gate_dir, _HEADS_PREFIX)
                errors += self._remember_pending(old_snapshot, new_snapshot, heads)
                if not errors:
                    if switching:
                        notes.append(_record_origin(gate_dir, origin, adopted=not recorded))
                    resolved = self._resolved_attic(new_snapshot, heads)
                    _move_snapshot(gate_dir, old_snapshot, new_snapshot, resolved)
                    if held != origin:
                        _git(gate_dir, "config", _SNAPSHOT_ORIGIN_KEY, origin, check=True)
                    applied, pending, gate_only = self._plan_and_apply_safe_ops(
                        old_snapshot,
                        heads,
                        branches,
                        first_sync=migrated and not old_snapshot,
                        notes=notes,
                    )
        except subprocess.TimeoutExpired:
            errors.append("Sync timed out")
        except Exception as e:  # noqa: BLE001 - boundary: report; don't crash callers
            errors.append(str(e))
        return migrated, errors, notes, applied, pending, gate_only

    def _fetch_upstream(
        self,
        env: dict,
        branches: list[str] | None,
        notes: list[str],
        *,
        source: str = "origin",
    ) -> str | None:
        """Fetch upstream's heads into ``refs/terok/incoming/``; the snapshot stays.

        Full mode fetches every head from *source* — the recorded origin
        by default, or the URL of an upstream the gate is switching to —
        with ``--prune`` (scoped to the incoming namespace, so it also
        clears what an unfinished sync left there) and ``--tags`` (without
        ``--prune-tags`` — tags an agent created on the gate are not sync's
        to delete).

        Selective mode fetches one explicit refspec per requested branch.
        A branch upstream no longer advertises is detected via
        ``ls-remote`` and left out: its missing incoming ref *is* the
        deletion signal in this mode.

        ``--refmap=`` keeps git from also writing the snapshot through the
        origin's configured refspec.  Returns an error description, or
        ``None`` on success.  A fetch whose only complaint is force-moved
        upstream tags is a success with a note: git rejects clobbering
        existing tags (rc 1) on every subsequent fetch, and one moved tag
        must not wedge sync forever.
        """
        gate_dir = self._gate_path
        if branches:
            present = self._upstream_has(env, branches)
            if not present:
                return None
            refspecs = [f"+{_HEADS_PREFIX}{b}:{_INCOMING_PREFIX}{b}" for b in present]
            result = _git(gate_dir, "fetch", "--refmap=", "origin", *refspecs, env=env, timeout=120)
        else:
            result = _git(
                gate_dir,
                "fetch",
                "--prune",
                "--tags",
                "--refmap=",
                source,
                _INCOMING_REFSPEC,
                env=env,
                timeout=120,
            )

        if result.returncode == 0:
            return None
        if _only_tag_clobbers(result.stderr):
            moved = ", ".join(sorted(_rejected_tags(result.stderr))) or "unknown"
            notes.append(f"upstream moved existing tag(s) not updated: {moved}")
            return None
        return f"fetch failed: {result.stderr.strip()}"

    def _upstream_has(self, env: dict, branches: list[str]) -> list[str]:
        """Return the requested *branches* that upstream still has.

        One batched ``ls-remote --heads`` roundtrip answers it — fetching a
        deleted ref would otherwise fail the whole selective fetch.
        """
        listed = _git(
            self._gate_path,
            "ls-remote",
            "--heads",
            "origin",
            *(f"{_HEADS_PREFIX}{b}" for b in branches),
            env=env,
            timeout=60,
            check=True,
        ).stdout
        alive = {line.split("\t")[1].removeprefix(_HEADS_PREFIX) for line in listed.splitlines()}
        return [b for b in branches if b in alive]

    def _plan_and_apply_safe_ops(
        self,
        old_snapshot: dict[str, str],
        heads: dict[str, str],
        branches: list[str] | None,
        *,
        first_sync: bool,
        notes: list[str],
    ) -> tuple[list[AppliedOp], list[PendingOp], list[str]]:
        """Classify every branch and apply the safe subset of the plan.

        The three-way comparison — snapshot before the fetch, snapshot
        after it, current gate heads — decides each branch's fate exactly
        as documented in the module docstring.  Creates and fast-forwards
        are applied immediately through compare-and-swap ``update-ref``
        (a concurrent container push makes the op fail into a note rather
        than clobbering the push).  Everything destructive is returned as
        pending.

        *heads* is the sample of the gate heads that the attic was brought
        up to date from, so every proposal of this sync has the attic
        entry that
        [`pending_ops`][terok_sandbox.gate.mirror.GitGate.pending_ops]
        needs to make it again.  A head that an agent creates after the
        sample waits for the next sync.

        *first_sync* marks the one sync right after migrating a mirror
        gate that holds no snapshot memory: heads absent upstream are
        surfaced once as ``unknown_provenance`` pending deletes so stale
        squash-merge residue gets a cleanup offer; declining leaves them
        as ordinary gate-only branches from the next sync on.  A migrated
        gate that holds snapshot memory — a mirror refspec added beside
        the snapshot refspec, say — classifies its branches by it.
        """
        gate_dir = self._gate_path
        new_snapshot = _read_refs(gate_dir, _SNAPSHOT_PREFIX)
        attic = _read_refs(gate_dir, _ATTIC_PREFIX)
        restrict = set(branches) if branches else None

        applied: list[AppliedOp] = []
        pending: list[PendingOp] = []
        gate_only: list[str] = []

        for branch in sorted(heads | new_snapshot | attic):
            if restrict is not None and branch not in restrict:
                continue
            # Attic first: it names the last tip the gate was in sync with,
            # which survives repeated upstream rewrites; the pre-fetch
            # snapshot only covers the most recent one.
            op = self._classify_branch(
                branch,
                gate_sha=heads.get(branch),
                upstream_sha=new_snapshot.get(branch),
                old_sha=attic.get(branch) or old_snapshot.get(branch),
                first_sync=first_sync,
            )
            if op is None:
                continue
            if op == "gate-only":
                gate_only.append(branch)
            elif op["kind"] in ("create", "fast_forward"):
                if error := self._apply_ref_cas(op):
                    notes.append(error)
                else:
                    applied.append(op)
            else:
                pending.append(cast("PendingOp", op))

        return applied, pending, gate_only

    def _classify_branch(
        self,
        branch: str,
        *,
        gate_sha: str | None,
        upstream_sha: str | None,
        old_sha: str | None,
        first_sync: bool,
    ) -> AppliedOp | PendingOp | Literal["gate-only"] | None:
        """Decide one branch's fate from the three-way ref comparison.

        Returns a safe [`AppliedOp`][terok_sandbox.gate.mirror.AppliedOp]
        (not yet performed), a destructive
        [`PendingOp`][terok_sandbox.gate.mirror.PendingOp] proposal,
        ``"gate-only"`` for agent branches upstream never had, or ``None``
        when there is nothing to do.  A branch both sides hold is
        [`_classify_held_branch`][terok_sandbox.gate.mirror.GitGate._classify_held_branch]'s
        to decide.
        """
        if gate_sha is None:
            if upstream_sha is None:
                return None  # attic residue only — the attic drops it
            return {"branch": branch, "kind": "create", "old_sha": None, "new_sha": upstream_sha}

        if upstream_sha is not None:
            return self._classify_held_branch(branch, gate_sha, upstream_sha, old_sha)

        # Upstream doesn't have the branch.  With provenance (snapshot or
        # attic memory) that's an upstream deletion; without it, it is an
        # agent branch — except on the first post-migration sync, where
        # history is unknowable and we offer the cleanup exactly once.
        if old_sha is not None:
            return self._pending(
                branch,
                "delete",
                "upstream_delete",
                gate_sha=gate_sha,
                upstream_sha=None,
                old_sha=old_sha,
            )
        if first_sync:
            return self._pending(
                branch,
                "delete",
                "unknown_provenance",
                gate_sha=gate_sha,
                upstream_sha=None,
                old_sha=None,
            )
        return "gate-only"

    def _classify_held_branch(
        self, branch: str, gate_sha: str, upstream_sha: str, old_sha: str | None
    ) -> AppliedOp | PendingOp | None:
        """Decide the fate of a branch that both the gate and upstream hold.

        A gate head behind upstream fast-forwards.  A gate head ahead of
        upstream is work that nobody published yet — the normal state of
        a gate — so it proposes nothing, however many syncs run.  It goes
        pending only when upstream rewrote the branch: upstream's tip no
        longer holds *old_sha*, the tip the gate was last in sync with.  A
        gate tip that does not hold upstream's tip either, when upstream
        did not rewrite, is ``diverged``: both sides gained commits, or
        the gate branch was force-pushed.
        """
        if gate_sha == upstream_sha:
            return None
        if self._is_ancestor(gate_sha, upstream_sha):
            return {
                "branch": branch,
                "kind": "fast_forward",
                "old_sha": gate_sha,
                "new_sha": upstream_sha,
            }
        rewritten = old_sha is not None and not self._upstream_contains(old_sha, upstream_sha)
        if not rewritten and self._is_ancestor(upstream_sha, gate_sha):
            return None
        return self._pending(
            branch,
            "force_update",
            "upstream_rewrite" if rewritten else "diverged",
            gate_sha=gate_sha,
            upstream_sha=upstream_sha,
            old_sha=old_sha,
        )

    def _pending(
        self,
        branch: str,
        kind: Literal["force_update", "delete"],
        reason: PendingReason,
        *,
        gate_sha: str,
        upstream_sha: str | None,
        old_sha: str | None,
    ) -> PendingOp:
        """Build a pending op with its lossless/lossy classification."""
        lossless = old_sha is not None and gate_sha == old_sha
        base = old_sha or upstream_sha
        gate_only_commits: int | None = None
        if lossless:
            gate_only_commits = 0
        elif base is not None:
            gate_only_commits = _count_commits_range(self._gate_path, base, gate_sha, None)
        return {
            "branch": branch,
            "kind": kind,
            "reason": reason,
            "gate_sha": gate_sha,
            "upstream_sha": upstream_sha,
            "old_snapshot_sha": old_sha,
            "lossless": lossless,
            "gate_only_commits": gate_only_commits,
        }

    def _apply_ref_cas(self, op: AppliedOp) -> str | None:
        """Apply a safe op via compare-and-swap; return an error note on race.

        ``git update-ref <ref> <new> <old>`` refuses to move a ref that
        isn't exactly at ``<old>`` — the all-zeros form means "must not
        exist yet".  A concurrent container push therefore fails the op
        cleanly instead of being clobbered; the next sync re-plans against
        the pushed state.
        """
        ref = f"{_HEADS_PREFIX}{op['branch']}"
        new_sha = op["new_sha"] or _ZERO_SHA
        old_sha = op["old_sha"] or _ZERO_SHA
        result = _git(self._gate_path, "update-ref", ref, new_sha, old_sha)
        if result.returncode != 0:
            return f"skipped {op['kind']} of {op['branch']}: ref moved during sync"
        return None

    def _remember_pending(
        self, old_snapshot: dict[str, str], new_snapshot: dict[str, str], heads: dict[str, str]
    ) -> list[str]:
        """Record in the attic the tips that the snapshot's next move erases.

        Moving the snapshot from *old_snapshot* to *new_snapshot* erases
        the entry that proves a pending op lossless (for deletes, that the
        branch ever came from upstream at all; for a gate head ahead of
        upstream, that upstream did not rewrite the branch since), so the
        *next* sync — and any offline
        [`pending_ops`][terok_sandbox.gate.mirror.GitGate.pending_ops]
        call — would be unable to classify it.  The attic records the tip
        of the snapshot in place the first time upstream stops holding a
        gate head (first writer wins).  That tip is right whether the move
        then happens or not: any later move away from the same snapshot
        would record the same one.

        *heads* is the sample of the gate heads that the plan reads too.
        Entries of gate heads that are gone go first: such an entry is
        never read again, and its name (``feature/x``) may block the entry
        of a new one (``feature``).  Returns the writes that git refused;
        the snapshot then stays where it was, and the next sync tries
        again.
        """
        gate_dir = self._gate_path
        attic = _read_refs(gate_dir, _ATTIC_PREFIX)
        refused: list[str] = []
        for branch in sorted(attic.keys() - heads.keys()):
            refused += _write_attic(gate_dir, "-d", f"{_ATTIC_PREFIX}{branch}")
        for branch, gate_sha in sorted(heads.items()):
            old_sha = old_snapshot.get(branch)
            if branch in attic or old_sha is None:
                continue
            if not self._upstream_contains(gate_sha, new_snapshot.get(branch)):
                refused += _write_attic(gate_dir, f"{_ATTIC_PREFIX}{branch}", old_sha)
        return refused

    def _resolved_attic(
        self, new_snapshot: dict[str, str], heads: dict[str, str]
    ) -> dict[str, str]:
        """Return the attic entries that moving the snapshot to *new_snapshot* resolves.

        A branch is resolved once gate and upstream agree again: upstream
        holds the gate's tip, at its head or behind it.  The answer judges
        the gate by *heads*, the sample that the attic writes and the plan
        read too, so one sync acts on one view of the gate.  The entries
        leave in the move's own transaction: neither a push that follows
        the move nor a sync that stops after it can leave an entry from
        before the agreement, which would let a later upstream rewind pass
        for gate work not yet published.
        """
        return {
            branch: sha
            for branch, sha in _read_refs(self._gate_path, _ATTIC_PREFIX).items()
            if branch in heads and self._upstream_contains(heads[branch], new_snapshot.get(branch))
        }

    def _upstream_contains(self, gate_sha: str, upstream_sha: str | None) -> bool:
        """Return whether upstream's tip is the gate's tip or a descendant of it."""
        return upstream_sha is not None and (
            gate_sha == upstream_sha or self._is_ancestor(gate_sha, upstream_sha)
        )

    def pending_ops(self) -> list[PendingOp]:
        """Recompute the pending destructive ops without touching the network.

        Compares the current gate heads against the snapshot and attic —
        state the last sync left behind — with the rules sync classifies
        by, so TUI badges and confirmation dialogs can refresh cheaply (no
        fetch, no SSH signer).  The one thing this cannot see is the
        one-shot ``unknown_provenance`` batch a migration sync reports.

        It proposes nothing between a switch and the sync that completes
        the move of the snapshot to the new upstream: the switch records
        the new origin before the snapshot moves, so until then the
        snapshot holds entries of the former upstream.
        """
        if not self._gate_path.exists() or not _snapshot_settled(self._gate_path):
            return []
        snapshot = _read_refs(self._gate_path, _SNAPSHOT_PREFIX)
        attic = _read_refs(self._gate_path, _ATTIC_PREFIX)
        heads = _read_refs(self._gate_path, _HEADS_PREFIX)

        pending: list[PendingOp] = []
        for branch, gate_sha in sorted(heads.items()):
            op = self._classify_branch(
                branch,
                gate_sha=gate_sha,
                upstream_sha=snapshot.get(branch),
                old_sha=attic.get(branch),
                first_sync=False,
            )
            if isinstance(op, dict) and op["kind"] in ("force_update", "delete"):
                pending.append(cast("PendingOp", op))
        return pending

    def apply_pending_ops(self, ops: list[PendingOp]) -> ApplyPendingResult:
        """Apply operator-confirmed destructive ops, backing up every old tip.

        Each op is one ref transaction: unless backups are disabled, the
        old tip is saved under ``refs/terok/backup/`` in the same
        transaction that changes the branch and drops its attic entry, so
        the three happen together or not at all.  Even an approved mistake
        is therefore one ``update-ref`` away from recovery, and an op whose
        backup git refuses is refused with it.  The branch change is
        compare-and-swap on the ``gate_sha`` the op was proposed against: a
        branch that moved since (an agent pushed) fails *that op only* and
        stays untouched — confirmations never apply to state the operator
        didn't see.

        Applies nothing while the snapshot holds entries of a former
        upstream (see
        [`pending_ops`][terok_sandbox.gate.mirror.GitGate.pending_ops]):
        an op proposed from them may point at that upstream's tips.

        Finishes with the same HEAD-alignment and clone-cache refresh a
        sync performs — deleting the branch HEAD points at is precisely
        when healing matters.  Holds the gate's lock throughout, so no
        sync runs in between.
        """
        with self._one_operation_at_a_time():
            return self._apply_pending_ops(ops)

    def _apply_pending_ops(self, ops: list[PendingOp]) -> ApplyPendingResult:
        """Do the work of [`apply_pending_ops`][terok_sandbox.gate.mirror.GitGate.apply_pending_ops] under the gate's lock."""
        if ops and not _snapshot_settled(self._gate_path):
            incomplete = "the gate's upstream snapshot is incomplete; sync the gate first"
            return {"success": False, "applied": [], "backups": {}, "errors": [incomplete]}

        applied: list[AppliedOp] = []
        backups: dict[str, str] = {}
        errors: list[str] = []

        for op in ops:
            backup_ref, error = self._apply_one_pending_op(op)
            if error is not None:
                errors.append(error)
                continue
            if backup_ref is not None:
                backups[op["branch"]] = backup_ref
            applied.append(
                {
                    "branch": op["branch"],
                    "kind": op["kind"],
                    "old_sha": op["gate_sha"],
                    "new_sha": op["upstream_sha"],
                }
            )

        if applied:
            env = self._ssh_env()
            if head_error := self._align_gate_head(env):
                errors.append(head_error)
            elif self._clone_cache_base and (cache_error := self._refresh_clone_cache()):
                errors.append(f"clone cache refresh failed: {cache_error}")

        return {"success": not errors, "applied": applied, "backups": backups, "errors": errors}

    def _apply_one_pending_op(self, op: PendingOp) -> tuple[str | None, str | None]:
        """Perform one confirmed op in one ref transaction; return ``(backup_ref, error)``.

        Exactly one of the two is meaningful: an error means nothing
        changed — the op was malformed, the branch moved since the
        proposal, or git refused another ref of the transaction (the
        backup, say).
        """
        branch, gate_sha, new_sha = op["branch"], op["gate_sha"], op["upstream_sha"]
        if op["kind"] != "delete" and new_sha is None:
            return None, f"{branch}: force_update op carries no upstream sha"
        backup_ref = _backup_ref(branch, gate_sha) if self._backups_enabled else None
        commands = [f"update {backup_ref} {gate_sha}"] if backup_ref else []
        commands.append(
            f"delete {_HEADS_PREFIX}{branch} {gate_sha}"
            if op["kind"] == "delete"
            else f"update {_HEADS_PREFIX}{branch} {new_sha} {gate_sha}"
        )
        # The op resolves the branch either way, so its attic memory goes with
        # it.  Only an entry that exists is deleted: with a stale entry below
        # the branch's name (``topic/x`` for ``topic``), git refuses to delete
        # a missing ``topic``, and with it the whole transaction.
        if (attic_sha := _read_refs(self._gate_path, _ATTIC_PREFIX).get(branch)) is not None:
            commands.append(f"delete {_ATTIC_PREFIX}{branch} {attic_sha}")
        if (complaint := _update_refs(self._gate_path, commands)) is None:
            return backup_ref, None
        if self.branch_heads().get(branch) != gate_sha:
            return None, f"{branch}: branch moved since the op was proposed — not applied"
        return None, f"{branch}: not applied — {complaint}"

    def branch_heads(self) -> dict[str, str]:
        """Return ``{branch: sha}`` for every ``refs/heads/*`` in the gate.

        The gate's heads are the complete record of what agents have
        published — tasks create and switch branches freely, so callers
        wanting "everything the agent pushed" enumerate here, never from
        task metadata.
        """
        return _read_refs(self._gate_path, _HEADS_PREFIX)

    def list_backups(self) -> list[BackupRef]:
        """Return all backup refs, newest first, parsed from their names."""
        entries: list[BackupRef] = []
        for path, sha in _read_refs(self._gate_path, _BACKUP_PREFIX).items():
            branch, _, leaf = path.rpartition("/")
            if not branch or not (m := _BACKUP_STAMP_RE.match(leaf)):
                continue
            saved_at = datetime.strptime(m.group(1), _BACKUP_STAMP_FORMAT).replace(tzinfo=UTC)
            entries.append(
                {
                    "ref": f"{_BACKUP_PREFIX}{path}",
                    "branch": branch,
                    "saved_at": saved_at.isoformat(),
                    "sha": sha,
                }
            )
        return sorted(entries, key=lambda e: e["saved_at"], reverse=True)

    def prune_backups(self, older_than_days: int | None = None) -> list[str]:
        """Delete backup refs older than the retention window; return them.

        Age is the ref-name timestamp — when the backup was *taken*, the
        only clock that matters for "have I had a chance to notice".  With
        retention ``0`` (or a nonexistent gate) nothing is ever expired.
        Holds the gate's lock.
        """
        days = self._backup_retention_days if older_than_days is None else older_than_days
        with self._one_operation_at_a_time():
            return self._prune_backups(days)

    def _prune_backups(self, days: int) -> list[str]:
        """Expire the backups older than *days*; the caller holds the gate's lock."""
        if days <= 0 or not self._gate_path.exists():
            return []
        cutoff = datetime.now(UTC) - timedelta(days=days)
        expired = [
            entry["ref"]
            for entry in self.list_backups()
            if datetime.fromisoformat(entry["saved_at"]) < cutoff
        ]
        for ref in expired:
            _git(self._gate_path, "update-ref", "-d", ref)
        return expired

    def delete_backup(self, ref: str) -> str | None:
        """Delete one backup ref ahead of its retention expiry.

        Returns an error message, or ``None`` on success.  Only refs
        under the backup namespace are deletable through here — this is
        an operator-facing op and must not become a generic ref eraser.
        Holds the gate's lock.
        """
        if not ref.startswith(_BACKUP_PREFIX):
            return f"not a backup ref: {ref}"
        with self._one_operation_at_a_time():
            # ``update-ref -d`` deletes a missing ref "successfully" — verify
            # first so the caller learns the ref was already gone.
            if _git(self._gate_path, "show-ref", "--verify", "--quiet", ref).returncode != 0:
                return f"no such backup: {ref}"
            result = _git(self._gate_path, "update-ref", "-d", ref)
        if result.returncode != 0:
            return f"could not delete {ref}: {result.stderr.strip() or 'unknown error'}"
        return None

    def restore_backup(self, ref: str) -> RestoreBackupResult:
        """Move a branch back to the tip a backup ref pinned.

        Restoring is itself a destructive op, so it plays by the gate's
        own rules: the tip being replaced is backed up in the same ref
        transaction that moves the branch (a restore can always be
        un-restored, and a restore whose backup git refuses does not
        happen — unlike the push hook, an operator-invoked op *can* fail
        loud before acting), and the move is compare-and-swap against the
        tip observed here (a branch that moved mid-restore is an error,
        not a silent clobber).  A branch the backup outlived (deleted
        since) is simply recreated.  Holds the gate's lock, so no sync
        runs in between.
        """
        branch, _, leaf = ref.removeprefix(_BACKUP_PREFIX).rpartition("/")
        if not ref.startswith(_BACKUP_PREFIX) or not branch or not _BACKUP_STAMP_RE.match(leaf):
            return _restore_error(ref, "not a backup ref")
        with self._one_operation_at_a_time():
            return self._restore_backup(branch, leaf)

    def _restore_backup(self, branch: str, leaf: str) -> RestoreBackupResult:
        """Restore *branch* from its backup *leaf*; the caller holds the gate's lock."""
        target_sha = _read_refs(self._gate_path, _BACKUP_PREFIX).get(f"{branch}/{leaf}")
        if target_sha is None:
            return _restore_error(branch, "backup ref no longer exists")

        current_tip = self.branch_heads().get(branch)
        if current_tip == target_sha:
            return RestoreBackupResult(
                branch=branch, restored_sha=target_sha, previous_backup_ref=None, error=None
            )
        previous_backup = _backup_ref(branch, current_tip) if current_tip is not None else None
        commands = [f"update {previous_backup} {current_tip}"] if previous_backup else []
        commands.append(f"update {_HEADS_PREFIX}{branch} {target_sha} {current_tip or _ZERO_SHA}")
        if (complaint := _update_refs(self._gate_path, commands)) is not None:
            if self.branch_heads().get(branch) != current_tip:
                return _restore_error(branch, "branch moved during the restore — not applied")
            return _restore_error(branch, f"restore refused — {complaint}")
        return RestoreBackupResult(
            branch=branch,
            restored_sha=target_sha,
            previous_backup_ref=previous_backup,
            error=None,
        )

    def _is_ancestor(self, ancestor: str, descendant: str) -> bool:
        """Return ``True`` iff *ancestor* is reachable from *descendant*."""
        result = _git(self._gate_path, "merge-base", "--is-ancestor", ancestor, descendant)
        return result.returncode == 0

    def compare_vs_upstream(self, branch: str | None = None) -> GateStalenessInfo:
        """Compare gate HEAD vs upstream HEAD for a branch.

        Args:
            branch: Branch to compare (default: configured default_branch)

        Returns:
            GateStalenessInfo with comparison results
        """
        branch = branch or self._default_branch
        now = datetime.now().isoformat()

        if not branch:
            return GateStalenessInfo(
                branch=None,
                gate_head=None,
                upstream_head=None,
                is_stale=False,
                commits_behind=None,
                commits_ahead=None,
                last_checked=now,
                error="No branch configured",
            )

        env = self._ssh_env()

        # Get gate HEAD
        gate_head = _get_gate_branch_head(self._gate_path, branch, env)
        if gate_head is None:
            return GateStalenessInfo(
                branch=branch,
                gate_head=None,
                upstream_head=None,
                is_stale=False,
                commits_behind=None,
                commits_ahead=None,
                last_checked=now,
                error="Gate not initialized",
            )

        # Get upstream HEAD
        if not self._upstream_url:
            return GateStalenessInfo(
                branch=branch,
                gate_head=gate_head,
                upstream_head=None,
                is_stale=False,
                commits_behind=None,
                commits_ahead=None,
                last_checked=now,
                error="No upstream URL configured",
            )

        upstream_info = _get_upstream_head(self._upstream_url, branch, env)
        if upstream_info is None or upstream_info["commit_hash"] is None:
            return GateStalenessInfo(
                branch=branch,
                gate_head=gate_head,
                upstream_head=None,
                is_stale=False,
                commits_behind=None,
                commits_ahead=None,
                last_checked=now,
                error=(
                    "Could not reach upstream"
                    if upstream_info is None
                    else f"Branch {branch!r} is not on upstream"
                ),
            )

        upstream_head = upstream_info["commit_hash"]
        is_stale = gate_head != upstream_head

        commits_behind = None
        commits_ahead = None
        if is_stale:
            commits_behind = _count_commits_range(self._gate_path, gate_head, upstream_head, env)
            commits_ahead = _count_commits_range(self._gate_path, upstream_head, gate_head, env)

        return GateStalenessInfo(
            branch=branch,
            gate_head=gate_head,
            upstream_head=upstream_head,
            is_stale=is_stale,
            commits_behind=commits_behind if is_stale else 0,
            commits_ahead=commits_ahead if is_stale else 0,
            last_checked=now,
            error=None,
        )

    def last_commit(self) -> CommitInfo | None:
        """Get information about the last commit on the configured branch.

        Returns ``None`` if the gate doesn't exist or is not accessible.
        """
        try:
            gate_dir = self._gate_path

            if not gate_dir.exists() or not gate_dir.is_dir():
                return None

            env = self._ssh_env()

            rev = f"refs/heads/{self._default_branch}" if self._default_branch else "HEAD"
            cmd = [
                "git",
                "-C",
                str(gate_dir),
                "log",
                "-1",
                rev,
                "--pretty=format:%H%x00%ad%x00%an%x00%s",
                "--date=iso",
            ]

            result = subprocess.run(  # nosec B603 - resolved host git, internally assembled argv
                cmd, executable=require_host_tool("git"), capture_output=True, text=True, env=env
            )
            if result.returncode != 0 and self._default_branch:
                cmd[5] = "HEAD"
                result = subprocess.run(  # nosec B603 - resolved host git, internally assembled argv
                    cmd,
                    executable=require_host_tool("git"),
                    capture_output=True,
                    text=True,
                    env=env,
                )
            if result.returncode != 0:
                return None

            parts = result.stdout.strip().split("\x00", 3)
            if len(parts) == 4:
                return {
                    "commit_hash": parts[0],
                    "commit_date": parts[1],
                    "commit_author": parts[2],
                    "commit_message": parts[3],
                }
            return None

        except Exception:
            return None

    def _align_gate_head(self, env: dict) -> str | None:
        """Keep the gate's ``HEAD`` symref pointing at upstream's default branch.

        Sync moves branch refs but never the ``HEAD`` symref, so an
        upstream default-branch change leaves the gate advertising the old
        default — and once the old branch's (always-gated) deletion is
        approved, a dangling HEAD that breaks every fresh clone.  Aligning
        eagerly, not just when dangling, keeps fresh clones and the clone
        cache's ``remote set-head --auto`` on the branch upstream actually
        develops on; the old branch itself is untouched (its deletion
        remains a pending op like any other).

        Re-pointing HEAD is deliberately conservative: only at a branch
        that exists in the gate.  A detached or dangling HEAD is
        normalised the same way — a bare gate's HEAD must be a valid
        symref for ``git clone`` to work at all.

        A dangling HEAD that upstream cannot settle — upstream is empty
        or unreachable, or its default branch is not in the gate — falls
        back to the configured default branch when the gate has it.  The
        fallback only heals: a healthy HEAD never moves to the configured
        branch, so an unreachable upstream cannot make HEAD flap.

        Returns ``None`` when HEAD is healthy (or was aligned), or a
        failure description — a gate whose HEAD stays dangling breaks
        every fresh clone, so ``sync()`` reports it as a sync failure
        rather than pressing on quietly.  One exception: an empty gate
        with an empty (or unreachable) upstream keeps its unborn HEAD and
        is healthy — there is simply nothing to point at yet.
        """
        gate_dir = self._gate_path
        configured = f"{_HEADS_PREFIX}{self._default_branch}" if self._default_branch else None
        try:
            target = _git(gate_dir, "symbolic-ref", "--quiet", "HEAD", timeout=10).stdout.strip()
            healthy = bool(target) and _ref_exists(gate_dir, target)

            upstream_head = _query_upstream_head_ref(str(gate_dir), env)
            if upstream_head == target and healthy:
                return None
            # The new target must exist in the gate before HEAD is re-pointed —
            # otherwise this would swap one dangling symref for another and
            # report success (possible when upstream's HEAD moved between
            # our fetch and the ls-remote, or the new default's creation is
            # itself still pending).
            if upstream_head and _ref_exists(gate_dir, upstream_head):
                new_target = upstream_head
            elif healthy or not _read_refs(gate_dir, _HEADS_PREFIX):
                # Keep the old, valid default until the new one lands; the
                # unborn HEAD of an empty gate is correct as it is.
                return None
            elif configured and _ref_exists(gate_dir, configured):
                new_target = configured
            else:
                unsettled = (
                    f"default branch {upstream_head!r} is not present in the gate"
                    if upstream_head
                    else "default branch could not be determined"
                )
                return f"gate HEAD {target or '(unset)'!r} is dangling and upstream's {unsettled}"
            _git(gate_dir, "symbolic-ref", "HEAD", new_target, timeout=10, check=True)
            logger.info("Gate HEAD aligned: %s -> %s", target or "(unset)", new_target)
            return None
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            return f"gate HEAD alignment failed: {_describe_git_failure(exc)}"

    def _refresh_clone_cache(self) -> str | None:
        """Refresh the non-bare clone cache from the local bare mirror.

        The cache exists purely to make task startup fast, so it is never
        worth preserving in a broken state: the happy path is a cheap
        in-place update, and *any* failure there discards the cache and
        rebuilds it from the gate (a local ``file://`` clone).  Returns
        ``None`` on success, or a failure description (including git's
        stderr) only when the rebuild itself failed too.
        """
        cache_dir = self.cache_path
        if cache_dir is None:
            return "no clone cache configured"

        gate_file_url = self._gate_path.resolve().as_uri()
        if cache_dir.exists():
            try:
                self._update_cache_in_place(cache_dir, gate_file_url)
                return None
            except (
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                OSError,
                RuntimeError,
            ) as exc:
                logger.warning(
                    "Clone cache update failed; rebuilding from scratch: %s",
                    _describe_git_failure(exc),
                )
        return self._rebuild_cache(cache_dir, gate_file_url)

    def _update_cache_in_place(self, cache_dir: Path, gate_file_url: str) -> None:
        """Fast-forward an existing cache working tree to the gate's default branch.

        Raises on any git failure, and ``RuntimeError`` if the cache ends
        up on a branch other than the gate's default — the caller answers
        every failure the same way (discard and rebuild), so no per-step
        handling here.
        """
        # Ensure origin points to current bare mirror
        subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "-C", str(cache_dir), "remote", "set-url", "origin", gate_file_url],
            executable=require_host_tool("git"),
            check=True,
            capture_output=True,
            timeout=10,
        )
        subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "-C", str(cache_dir), "fetch", "--all", "--prune"],
            executable=require_host_tool("git"),
            check=True,
            capture_output=True,
            timeout=120,
        )
        # ``fetch`` never touches ``refs/remotes/origin/HEAD`` — only
        # ``clone`` creates it, and the mirror's default branch can
        # move after the cache was cloned.  Re-resolve it explicitly
        # or the branch alignment below targets a stale default.
        subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "-C", str(cache_dir), "remote", "set-head", "origin", "--auto"],
            executable=require_host_tool("git"),
            check=True,
            capture_output=True,
            timeout=30,
        )
        branch = _resolve_origin_default_branch(cache_dir)
        # The cache is copied as-is into task workspaces, so the checked-out
        # branch *name* matters, not just the tree: after a default-branch
        # rename, hard-resetting the old branch would hand tasks the right
        # files under a branch that no longer exists upstream.  ``-B``
        # resets the branch to the remote tip and ``-f`` discards local
        # edits — together, the hard reset this refresh always performed.
        subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "-C", str(cache_dir), "checkout", "-q", "-f", "-B", branch, f"origin/{branch}"],
            executable=require_host_tool("git"),
            check=True,
            capture_output=True,
            timeout=30,
        )
        # Remove untracked/ignored files so the cache stays pristine.
        subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "-C", str(cache_dir), "clean", "-ffdx"],
            executable=require_host_tool("git"),
            check=True,
            capture_output=True,
            timeout=30,
        )
        current = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "-C", str(cache_dir), "symbolic-ref", "--short", "HEAD"],
            executable=require_host_tool("git"),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        if current != branch:
            raise RuntimeError(f"clone cache is on {current!r} after refresh, expected {branch!r}")

    def _rebuild_cache(self, cache_dir: Path, gate_file_url: str) -> str | None:
        """Build the cache from scratch with a fresh clone of the gate.

        A cache that cannot be built whole must not exist at all: a fresh
        ``git clone`` exits 0 even when the remote's HEAD is unresolvable,
        leaving an *empty* working tree that would seed empty task
        workspaces.  The post-clone ``rev-parse`` catches that, and any
        failure removes the half-built cache so task startup falls back
        to a full clone instead of copying garbage.
        """
        try:
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            cache_dir.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Creating clone cache at %s", cache_dir)
            subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
                ["git", "clone", gate_file_url, str(cache_dir)],
                executable=require_host_tool("git"),
                check=True,
                capture_output=True,
                timeout=300,
            )
            subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
                ["git", "-C", str(cache_dir), "rev-parse", "--verify", "HEAD"],
                executable=require_host_tool("git"),
                check=True,
                capture_output=True,
                timeout=10,
            )
            return None
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            error = _describe_git_failure(exc)
            logger.warning("Clone cache rebuild failed (non-fatal): %s", error)
            shutil.rmtree(cache_dir, ignore_errors=True)
            return error


# ---------- Public predicates ----------


# scp-style SSH URL: optional ``user@`` prefix, then ``host:path``.  Host
# must be ≥2 chars so Windows ``C:\…`` paths (1-char "host") stay out.
# Any other URL scheme is ruled out before we consult this pattern.
_SCP_SSH_RE = re.compile(r"^(?:[^@/\s:]+@)?[^:/\s]{2,}:.+")


def is_ssh_url(url: str | None) -> bool:
    """Return ``True`` for SSH-scheme git URLs.

    Accepts every form git itself drives over SSH:

    - ``ssh://[user@]host[:port]/path`` — explicit URL scheme, and its
      ``git+ssh://`` and ``ssh+git://`` aliases.
    - ``[user@]host:path`` — scp-style shorthand.  The user part is
      optional (``git@github.com:foo.git``, ``deploy@host:repo.git``,
      bare ``github.com:foo.git``).

    The gate decides on this answer whether git runs with the operator's
    ambient SSH identities or the ephemeral signer, so every SSH spelling
    has to land on the restricted side.

    Shared with terok-main: both the gate's env builder and callers that
    branch on "does this project use SSH?" (e.g. deploy-key prompts,
    gate-sync fallback hints) must agree on one definition.
    """
    if not url:
        return False
    candidate = url.strip()
    lowered = candidate.lower()
    if lowered.startswith(("ssh://", "git+ssh://", "ssh+git://")):
        return True
    if "://" in candidate:
        return False
    return bool(_SCP_SSH_RE.match(candidate))


# ---------- Private helpers ----------


# Guards only the unix-socket bind on the signer thread; passphrase
# resolution runs on the caller (see ``_EphemeralSigner.start``).
_SIGNER_BIND_TIMEOUT_S = 5.0
_SIGNER_STOP_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class _EphemeralSigner:
    """A host-local SSH-agent signer bound for a single ``GitGate`` lifetime.

    An asyncio loop running on a daemon background thread hosts
    [`start_ssh_signer_local`][terok_sandbox.vault.ssh.signer.start_ssh_signer_local];
    the caller reads ``socket_path`` and points OpenSSH at it via
    ``IdentityAgent``.
    """

    socket_path: Path
    _tmpdir: tempfile.TemporaryDirectory
    _thread: threading.Thread
    _loop: asyncio.AbstractEventLoop
    _server: asyncio.Server

    @classmethod
    def start(cls, scope: str) -> _EphemeralSigner:
        """Bind a fresh signer for *scope*; raise ``GateAuthNotConfigured`` if no keys."""
        from ..config import SandboxConfig
        from ..vault.ssh.signer import start_ssh_signer_local

        cfg = SandboxConfig()
        # Resolve once on the calling thread, where waiting is free: the
        # bind timeout below must not wrap a slow keystore tier (TPM2
        # unseal, secret-manager CLI), and the key pre-check reuses it.
        passphrase = cfg.resolve_passphrase(prompt_on_tty=False)
        if passphrase is None or not _db_has_keys_for_scope(cfg, scope, passphrase):
            raise GateAuthNotConfigured(scope)

        tmpdir = tempfile.TemporaryDirectory(prefix="terok-gate-signer-")
        socket_path = Path(tmpdir.name) / "agent.sock"
        loop = asyncio.new_event_loop()
        ready = threading.Event()
        server_box: list[asyncio.Server] = []
        start_error: list[BaseException] = []

        async def _start() -> None:
            """Bind the signer; serve forever until the loop is stopped."""
            try:
                server = await start_ssh_signer_local(
                    scope=scope,
                    socket_path=socket_path,
                    db_path=str(cfg.db_path),
                    passphrase=passphrase,
                )
            except Exception as exc:  # noqa: BLE001 - surface bind failure
                start_error.append(exc)
                ready.set()
                return
            server_box.append(server)
            ready.set()
            async with server:
                with contextlib.suppress(asyncio.CancelledError):
                    await server.serve_forever()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_start())
            finally:
                loop.close()

        thread = threading.Thread(target=_run_loop, daemon=True, name=f"terok-signer-{scope}")
        thread.start()
        if not ready.wait(timeout=_SIGNER_BIND_TIMEOUT_S):
            # A timed-out bind leaves the loop running on the background
            # thread; stop it and join before cleanup so we don't leak a
            # live loop/thread (``call_soon_threadsafe`` is the only safe
            # cross-thread way to reach into the signer's own loop).
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=_SIGNER_STOP_TIMEOUT_S)
            tmpdir.cleanup()
            raise RuntimeError(
                f"ephemeral SSH signer for scope {scope!r} did not bind within "
                f"{_SIGNER_BIND_TIMEOUT_S}s"
            )
        if start_error:
            thread.join(timeout=_SIGNER_STOP_TIMEOUT_S)
            tmpdir.cleanup()
            raise RuntimeError(
                f"ephemeral SSH signer for scope {scope!r} failed to bind: {start_error[0]}"
            ) from start_error[0]
        return cls(
            socket_path=socket_path,
            _tmpdir=tmpdir,
            _thread=thread,
            _loop=loop,
            _server=server_box[0],
        )

    def stop(self) -> None:
        """Close the server, drain the asyncio loop, remove the temp dir."""
        if not self._thread.is_alive():
            self._tmpdir.cleanup()
            return
        # call_soon_threadsafe schedules ``server.close()`` on the
        # server's own loop — calling it directly across threads is UB.
        self._loop.call_soon_threadsafe(self._server.close)
        self._thread.join(timeout=_SIGNER_STOP_TIMEOUT_S)
        self._tmpdir.cleanup()


def _db_has_keys_for_scope(cfg: SandboxConfig, scope: str, passphrase: str) -> bool:
    """Return ``True`` iff *scope* has at least one assigned SSH key.

    Opens the credentials DB with the caller's pre-resolved *passphrase*.
    Any exception (wrong passphrase, no DB file, schema not yet
    bootstrapped) collapses to ``False`` so the caller surfaces
    [`GateAuthNotConfigured`][terok_sandbox.gate.mirror.GateAuthNotConfigured]
    with its actionable two-door hint instead of leaking a stack trace.
    """
    from ..vault.store.db import CredentialDB

    try:
        db = CredentialDB(cfg.db_path, passphrase=passphrase)
    except Exception:  # noqa: BLE001 - fail-soft to the friendly GateAuthNotConfigured
        return False
    try:
        return bool(db.list_ssh_keys_for_scope(scope))
    except Exception:  # noqa: BLE001 - same rationale (e.g. schema not bootstrapped)
        return False
    finally:
        db.close()


def _describe_git_failure(exc: Exception) -> str:
    """Render a git subprocess failure with its captured stderr.

    ``CalledProcessError``'s own ``str()`` names only the argv and exit
    status; the actionable part — git's complaint — sits in ``stderr``,
    which ``capture_output=True`` collected but nobody would otherwise
    show.  ``TimeoutExpired`` / ``OSError`` carry no stderr and fall
    through to their plain ``str()``.
    """
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    detail = (stderr or "").strip()
    return f"{exc}: {detail}" if detail else str(exc)


def _query_upstream_head_ref(gate_dir: str, env: dict) -> str | None:
    """Ask upstream which ref its HEAD points at (e.g. ``refs/heads/main``).

    Runs ``git ls-remote --symref origin HEAD`` inside the gate so the
    mirror's own origin URL and the caller's SSH env do the routing.
    Returns ``None`` when upstream is unreachable, does not answer in
    time, or advertises no symref (very old servers) — callers treat
    that as "cannot heal".
    """
    try:
        result = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "-C", gate_dir, "ls-remote", "--symref", "origin", "HEAD"],
            executable=require_host_tool("git"),
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        if line.startswith("ref:"):
            # "ref: refs/heads/main\tHEAD"
            return line.split()[1]
    return None


def _resolve_origin_default_branch(cache_dir: Path) -> str:
    """Return the branch name ``refs/remotes/origin/HEAD`` points at.

    Reads the local symref (no network) that ``remote set-head --auto``
    just resolved, e.g. ``refs/remotes/origin/main`` → ``main``.  The
    prefix strip keeps slashed branch names (``release/1.0``) intact.
    """
    head_ref = subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
        ["git", "-C", str(cache_dir), "symbolic-ref", "refs/remotes/origin/HEAD"],
        executable=require_host_tool("git"),
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()
    return head_ref.removeprefix("refs/remotes/origin/")


def _read_refs(gate_dir: Path | str, prefix: str) -> dict[str, str]:
    """Return ``{name-under-prefix: sha}`` for every ref below *prefix*."""
    result = _git(gate_dir, "for-each-ref", "--format=%(objectname) %(refname)", prefix.rstrip("/"))
    refs: dict[str, str] = {}
    for line in result.stdout.splitlines():
        sha, _, refname = line.partition(" ")
        refs[refname.removeprefix(prefix)] = sha
    return refs


def _ref_exists(gate_dir: Path | str, ref: str) -> bool:
    """Return whether the fully qualified *ref* resolves in the gate."""
    return _git(gate_dir, "show-ref", "--verify", "--quiet", ref, timeout=10).returncode == 0


def _record_origin(gate_dir: Path | str, origin: str, *, adopted: bool) -> str:
    """Record *origin* as the gate's upstream; return the note that reports it.

    Sync calls this once a fetch of everything from *origin* succeeded,
    before the snapshot moves to what it brought.  The origin ends up as
    a fresh clone records it: one URL.

    An *adopted* gate started remoteless.  It gets the snapshot fetch
    refspec of a fresh gate, and it held no snapshot of any upstream, so
    sync keeps all its branches as gate-only work.  The refspec is
    written before the URL: a recording that stops between the two
    writes is taken up again by the next sync, never read as a legacy
    mirror.  A gate whose origin moved keeps its snapshot memory: a
    branch the new upstream lacks is proposed for deletion like any
    branch deleted upstream.
    """
    if adopted:
        _git(gate_dir, "config", "--replace-all", "remote.origin.fetch", _FETCH_REFSPEC, check=True)
    _git(gate_dir, "config", "--replace-all", "remote.origin.url", origin, check=True)
    if adopted:
        return (
            "gate adopted the configured upstream; "
            "its branches stay gate-only until upstream has them"
        )
    return "gate origin re-pointed to the configured upstream"


def _move_snapshot(
    gate_dir: Path | str, old: dict[str, str], new: dict[str, str], resolved: dict[str, str]
) -> None:
    """Turn the snapshot from *old* into *new*, drop the *resolved* attic entries, empty incoming.

    Git cannot remove ``feature/x`` and create ``feature`` in one
    transaction, so the entries that leave go first, in a transaction of
    their own.  The second transaction writes the rest, drops the attic
    entries that the move resolves, and removes the incoming refs: until
    it succeeded, they make the next sync fetch in full.  Raises
    ``RuntimeError`` with git's complaint if git refuses either
    transaction.
    """
    leaving = [f"delete {_SNAPSHOT_PREFIX}{branch}" for branch in sorted(old.keys() - new.keys())]
    arriving = [
        f"update {_SNAPSHOT_PREFIX}{branch} {sha}"
        for branch, sha in sorted(new.items())
        if old.get(branch) != sha
    ]
    arriving += [
        f"delete {_ATTIC_PREFIX}{branch} {sha}" for branch, sha in sorted(resolved.items())
    ]
    arriving += [
        f"delete {_INCOMING_PREFIX}{name}" for name in _read_refs(gate_dir, _INCOMING_PREFIX)
    ]
    for commands in (leaving, arriving):
        if commands and (complaint := _update_refs(gate_dir, commands)) is not None:
            raise RuntimeError(f"snapshot update failed: {complaint}")


def _update_refs(gate_dir: Path | str, commands: list[str]) -> str | None:
    """Run *commands* as one ``update-ref --stdin`` transaction; return git's complaint, if any.

    Git performs every command or none, so a refused command — a
    compare-and-swap that finds its ref moved, a name that clashes —
    leaves every ref of the transaction as it was.
    """
    result = _git(gate_dir, "update-ref", "--stdin", input_text="\n".join(commands) + "\n")
    if result.returncode == 0:
        return None
    return result.stderr.strip() or f"git update-ref exited with {result.returncode}"


def _backup_ref(branch: str, sha: str) -> str:
    """Name the backup of *sha* for *branch*: ``refs/terok/backup/<branch>/<stamp>-<sha12>``.

    The name carries the wall-clock stamp retention runs on and the
    abbreviated tip for human eyes; the ref itself pins the full sha.
    """
    stamp = datetime.now(UTC).strftime(_BACKUP_STAMP_FORMAT)
    return f"{_BACKUP_PREFIX}{branch}/{stamp}-{sha[:12]}"


def _snapshot_settled(gate_dir: Path | str) -> bool:
    """Return whether every snapshot entry comes from the recorded origin.

    ``terok.snapshotOrigin`` names the origin that the snapshot last
    moved to in full.  A switch records the new origin before the
    snapshot moves to it, so until the move completes the key names the
    former origin.  A gate last synced before the key existed has none:
    its snapshot comes from its recorded origin, unless a move did not
    finish and left incoming refs behind.
    """
    if not (held := _git(gate_dir, "config", "--get", _SNAPSHOT_ORIGIN_KEY).stdout.strip()):
        return not _read_refs(gate_dir, _INCOMING_PREFIX)
    return _git(gate_dir, "config", "--get-all", "remote.origin.url").stdout.splitlines() == [held]


def _write_attic(gate_dir: Path | str, *entry: str) -> list[str]:
    """Run one ``update-ref`` on the attic; return git's complaint if it refuses."""
    result = _git(gate_dir, "update-ref", *entry)
    return [] if result.returncode == 0 else [f"attic update failed: {result.stderr.strip()}"]


def _as_origin_url(upstream_url: str) -> str:
    """Return *upstream_url* in the form the gate's origin holds it.

    A fetch runs inside the gate, where a relative local path resolves
    from the wrong directory.  ``git clone`` therefore records such a
    path in absolute form, and so does this; every other URL is kept as
    given.  Git's own rule tells the two apart: a local path has no
    colon, or a slash before its first colon.
    """
    colon, slash = upstream_url.find(":"), upstream_url.find("/")
    is_local_path = colon < 0 or 0 <= slash < colon
    return os.path.join(os.getcwd(), upstream_url) if is_local_path else upstream_url


def _ensure_gate_config(gate_dir: Path | str) -> bool:
    """Normalise the gate's git config; return whether this was a migration.

    Idempotently establishes the config facts the ref model rests on: the
    snapshot fetch refspec as the origin's only one, replacing whatever
    fetch configuration it had, and the protection of
    [`_ensure_gate_protection`][terok_sandbox.gate.mirror._ensure_gate_protection].
    ``True`` means the destructive mirror configuration (``mirror = true``,
    ``+refs/*:refs/*``, which force-overwrote and pruned agent branches)
    was actually present — the caller reports that one-time migration, and
    classifies the sync accordingly when the gate holds no snapshot memory
    yet.  Every gate made before the snapshot model was such a mirror clone.
    Any other fetch configuration — an origin added by hand, say — is
    replaced without being taken for one.

    A migration write that fails raises: a fetch with the mirror
    configuration still in place would overwrite and prune agent
    branches.
    """
    had_mirror = _git(gate_dir, "config", "--get", "remote.origin.mirror").stdout.strip() == "true"
    refspecs = _git(gate_dir, "config", "--get-all", "remote.origin.fetch").stdout.split()

    if had_mirror or refspecs != [_FETCH_REFSPEC]:
        if had_mirror:
            _git(gate_dir, "config", "--unset-all", "remote.origin.mirror", check=True)
        _git(gate_dir, "config", "--replace-all", "remote.origin.fetch", _FETCH_REFSPEC, check=True)
    _ensure_gate_protection(gate_dir)
    return had_mirror or _MIRROR_REFSPEC in refspecs


def _ensure_gate_protection(gate_dir: Path | str) -> None:
    """Protect the gate's private refs and its history; needs no upstream.

    Idempotently establishes the hidden ``refs/terok`` namespace
    (containers must not see or forge the snapshot/attic/backups) and
    always-on reflogs as the last-resort recovery trail of the branches
    that still exist.

    Only a missing setting is written, and a write that git refuses
    raises: a gate must not count as protected when it is not.
    """
    hidden = _git(gate_dir, "config", "--get-all", "transfer.hideRefs").stdout.split()
    if _TEROK_NAMESPACE not in hidden:
        _git(gate_dir, "config", "--add", "transfer.hideRefs", _TEROK_NAMESPACE, check=True)
    if _git(gate_dir, "config", "--get", "core.logAllRefUpdates").stdout.strip() != "always":
        _git(gate_dir, "config", "core.logAllRefUpdates", "always", check=True)


def _normalise_fresh_gate(gate_dir: Path | str) -> None:
    """Turn a just-cloned mirror into a snapshot-model gate.

    ``git clone --mirror`` is kept for the initial copy (one efficient,
    atomic transfer), but its configuration and ref layout are destructive
    to keep: the config is rewritten, the snapshot namespace is seeded
    from the heads that just arrived (trivially identical to upstream —
    nothing local can exist yet), and foreign namespaces a mirror drags
    along (``refs/pull/*``, ``refs/notes/*``, …) are dropped while they
    are provably nothing but upstream residue.
    """
    _ensure_gate_config(gate_dir)
    commands = [
        f"create {_SNAPSHOT_PREFIX}{branch} {sha}"
        for branch, sha in _read_refs(gate_dir, _HEADS_PREFIX).items()
    ]
    keep = (_HEADS_PREFIX, "refs/tags/", _TEROK_NAMESPACE + "/")
    commands += [
        f"delete refs/{ref}"
        for ref in _read_refs(gate_dir, "refs/")
        if not f"refs/{ref}".startswith(keep)
    ]
    if commands:
        _git(
            gate_dir,
            "update-ref",
            "--stdin",
            input_text="\n".join(commands) + "\n",
            timeout=60,
            check=True,
        )


def _restore_error(branch: str, message: str) -> RestoreBackupResult:
    """A failed [`RestoreBackupResult`][terok_sandbox.gate.mirror.RestoreBackupResult] — nothing moved."""
    return RestoreBackupResult(
        branch=branch, restored_sha=None, previous_backup_ref=None, error=message
    )


def _empty_sync_result(path: str, *, created: bool, error: str | None = None) -> GateSyncResult:
    """The sync result a remoteless gate reports: nothing fetched, at most one *error*."""
    return {
        "path": path,
        "upstream_url": None,
        "created": created,
        "migrated": False,
        "success": error is None,
        "errors": [error] if error else [],
        "notes": [],
        "applied": [],
        "pending": [],
        "gate_only_branches": [],
        "cache_refreshed": False,
        "cache_error": None,
    }


_TAG_CLOBBER_MARKER = "would clobber existing tag"
_REJECTED_TAG_RE = re.compile(r"!\s+\[rejected\]\s+(\S+)\s+->\s+\S+\s+\(would clobber")


def _only_tag_clobbers(stderr: str) -> bool:
    """True when a failed fetch complained about nothing but moved tags.

    git refuses to move an existing tag without ``--force`` and exits
    non-zero — on *every* fetch, forever, until the tag is resolved by
    hand.  That refusal is correct (a gate tag is not sync's to rewrite)
    but must not read as a sync failure, or one moved upstream tag wedges
    the gate permanently.

    Every other complaint makes the fetch a failure: the ``!`` status
    line of any other ref, such as a snapshot entry that git could not
    update, and every ``error:`` or ``fatal:`` line.
    """
    complaints = [
        line for line in stderr.splitlines() if line.startswith((" !", "error:", "fatal:"))
    ]
    return bool(complaints) and all(_TAG_CLOBBER_MARKER in line for line in complaints)


def _rejected_tags(stderr: str) -> set[str]:
    """Extract the tag names a fetch refused to clobber."""
    return set(_REJECTED_TAG_RE.findall(stderr))


def _clone_gate_mirror(upstream_url: str, gate_dir: Path, env: dict) -> None:
    """Clone the upstream repository as a bare mirror into *gate_dir*."""
    cmd = ["git", "clone", "--mirror", upstream_url, str(gate_dir)]
    try:
        subprocess.run(cmd, executable=require_host_tool("git"), check=True, env=env)  # nosec B603 - argv is a fixed list controlled by this module
    except FileNotFoundError:
        raise SystemExit("git not found on host; please install git")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"git clone --mirror failed: {e}")


def _init_remoteless_gate(gate_dir: Path, default_branch: str | None = None) -> None:
    """Initialise an empty bare repo at *gate_dir* with no configured remote.

    Used for projects without an upstream: the container can still push to
    the gate (it behaves like any other bare repo), but there is nothing
    for the host to fetch.  ``HEAD`` starts on *default_branch*, or on
    ``main`` when none is given, so a clone of the gate checks out the
    branch the project works on, whatever git's own default is on this
    host.

    ``git init`` creates the repo beside *gate_dir*, and the repo moves
    into place once the init succeeded.  A failed init (an invalid branch
    name, say) leaves nothing that the next sync would take for an
    existing gate.
    """
    initial_branch = f"--initial-branch={default_branch or _UNCONFIGURED_DEFAULT_BRANCH}"
    gate_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = gate_dir.with_name(f".{gate_dir.name}.init")
    shutil.rmtree(staging, ignore_errors=True)  # left behind by an init that died
    try:
        subprocess.run(  # nosec B603 B607 - argv built from fixed verbs + repo-relative paths - binary PATH lookup is the cross-distro contract
            ["git", "init", "--bare", initial_branch, str(staging)],
            executable=require_host_tool("git"),
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        staging.rename(gate_dir)
    except FileNotFoundError:
        raise SystemExit("git not found on host; please install git")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"git init --bare failed: {e.stderr or e}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)  # a failed init's leftovers


def _get_upstream_head(upstream_url: str, branch: str, env: dict) -> dict | None:
    """Query upstream HEAD ref using git ls-remote (cheap, no object download).

    Returns:
        Dict with keys: commit_hash, ref_name, upstream_url — commit_hash
        is ``None`` when upstream answered but has no such branch (an empty
        repository, say) — or None if the query fails.
    """
    try:
        cmd = ["git", "ls-remote", "--exit-code", upstream_url, f"refs/heads/{branch}"]
        result = subprocess.run(  # nosec B603 - resolved host git, internally assembled argv
            cmd,
            executable=require_host_tool("git"),
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

        if result.returncode == _LS_REMOTE_NO_MATCH:
            return {
                "commit_hash": None,
                "ref_name": f"refs/heads/{branch}",
                "upstream_url": upstream_url,
            }
        if result.returncode != 0:
            return None

        line = result.stdout.strip()
        if not line:
            return None

        parts = line.split("\t")
        if len(parts) >= 2:
            return {
                "commit_hash": parts[0],
                "ref_name": parts[1],
                "upstream_url": upstream_url,
            }
        return None
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        OSError,
    ) as exc:
        logger.debug(f"_get_upstream_head({branch}) failed: {exc}")
        return None


def _get_gate_branch_head(gate_dir: Path, branch: str, env: dict) -> str | None:
    """Get the commit hash for a specific branch in the gate.

    Returns:
        Commit hash string or None if not found.
    """
    try:
        if not gate_dir.exists():
            return None

        cmd = ["git", "-C", str(gate_dir), "rev-parse", f"refs/heads/{branch}"]
        result = subprocess.run(  # nosec B603 - resolved host git, internally assembled argv
            cmd, executable=require_host_tool("git"), capture_output=True, text=True, env=env
        )

        if result.returncode == 0:
            return result.stdout.strip()
        return None
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        OSError,
    ) as exc:
        logger.debug(f"_get_gate_branch_head({branch}) failed: {exc}")
        return None


def _count_commits_range(
    gate_dir: Path, from_ref: str, to_ref: str, env: dict | None
) -> int | None:
    """Count commits reachable from *to_ref* but not from *from_ref*.

    Uses ``git rev-list --count from..to``.  Returns ``None`` when the
    count cannot be determined (e.g. refs not yet fetched).
    """
    try:
        cmd = [
            "git",
            "-C",
            str(gate_dir),
            "rev-list",
            "--count",
            f"{from_ref}..{to_ref}",
        ]
        result = subprocess.run(  # nosec B603 - resolved host git, internally assembled argv
            cmd, executable=require_host_tool("git"), capture_output=True, text=True, env=env
        )
        if result.returncode == 0:
            return int(result.stdout.strip())
        return None
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
        OSError,
    ) as exc:
        logger.debug(f"_count_commits_range({from_ref}..{to_ref}) failed: {exc}")
        return None
