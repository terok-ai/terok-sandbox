# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for the gate's safe sync model: snapshot, pending ops, attic, backups.

Everything here runs against real (tiny) git repositories: the properties
under test are git-level ref semantics — what survives a sync, what gets
proposed instead of destroyed — and mocks would just restate the
implementation.  The scenario driving the whole design: an agent pushes a
branch to the gate that upstream has never seen, and no amount of syncing
may delete or overwrite it without the operator saying so.
"""

from __future__ import annotations

import fcntl
import stat
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from terok_sandbox.gate import mirror
from terok_sandbox.gate.mirror import (
    _ATTIC_PREFIX,
    _BACKUP_PREFIX,
    _BACKUP_STAMP_FORMAT,
    _FETCH_REFSPEC,
    _INCOMING_PREFIX,
    _SNAPSHOT_ORIGIN_KEY,
    _SNAPSHOT_PREFIX,
    GitGate,
    PendingOp,
    _read_refs,
)

# ---------------------------------------------------------------------------
# Real-repo helpers
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    """Run git in *cwd* with a fixed identity; return stripped stdout."""
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repo: Path, name: str, content: str) -> str:
    """Commit one file change in *repo*; return the new tip sha."""
    (repo / name).write_text(content)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", f"{name}={content!r}")
    return _git(repo, "rev-parse", "HEAD")


def _make_upstream(tmp_path: Path) -> Path:
    """Create a one-commit upstream repo on ``master``."""
    upstream = tmp_path / "upstream"
    subprocess.run(["git", "init", "-b", "master", str(upstream)], check=True, capture_output=True)
    _commit(upstream, "file.txt", "v1\n")
    return upstream


def _make_gate(tmp_path: Path, upstream: Path, **kwargs: object) -> GitGate:
    """Build a GitGate for *upstream* under tmp (no cache unless asked)."""
    return GitGate(
        scope="proj",
        gate_path=tmp_path / "gate" / "proj.git",
        upstream_url=str(upstream),
        **kwargs,  # type: ignore[arg-type]
    )


def _agent_push(tmp_path: Path, gate_dir: Path, branch: str, *, start: str = "master") -> str:
    """Push one agent commit to *branch* on the gate; return its sha.

    Clones the gate the way a container would, so the push exercises the
    same receive path (minus HTTP) that real agent work uses.
    """
    name = branch.removeprefix("refs/heads/")
    work = tmp_path / f"work-{name.replace('/', '-')}-{len(list(tmp_path.iterdir()))}"
    subprocess.run(
        ["git", "clone", "-q", str(gate_dir), str(work)], check=True, capture_output=True
    )
    _git(work, "checkout", "-q", start)
    if name != start:
        _git(work, "checkout", "-q", "-b", name)
    sha = _commit(work, "agent.txt", f"work on {branch} in {work.name}\n")
    _git(work, "push", "-q", "origin", f"HEAD:refs/heads/{name}")
    return sha


def _heads(gate_dir: Path) -> dict[str, str]:
    return _read_refs(gate_dir, "refs/heads/")


def _make_empty_upstream(tmp_path: Path) -> Path:
    """Create a bare upstream with no commits — a freshly created forge repo."""
    upstream = tmp_path / "empty-upstream.git"
    subprocess.run(
        ["git", "init", "--bare", "-b", "main", str(upstream)], check=True, capture_output=True
    )
    return upstream


def _refuse_checked_config_writes(monkeypatch: pytest.MonkeyPatch, *refused: bool) -> None:
    """Make git refuse the checked ``config`` writes that *refused* marks, in order.

    The writes after the marked ones go through.
    """
    real_git = mirror._git
    verdicts = iter(refused)

    def refusing(
        cwd: Path, *args: str, check: bool = False, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if check and args[0] == "config" and next(verdicts, False):
            raise subprocess.CalledProcessError(255, ["git", *args])
        return real_git(cwd, *args, check=check, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mirror, "_git", refusing)


def _make_remoteless_gate(tmp_path: Path, *branches: str) -> Path:
    """Sync a gate without an upstream into existence; push one agent commit per branch."""
    gate_dir = tmp_path / "gate" / "proj.git"
    GitGate(scope="proj", gate_path=gate_dir, default_branch="main").sync()
    work = tmp_path / "agent-work"
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True, capture_output=True)
    _commit(work, "file.txt", "v1\n")
    for branch in branches:
        _git(work, "checkout", "-q", "-B", branch, "main")
        _commit(work, "agent.txt", f"work on {branch}\n")
        _git(work, "push", "-q", str(gate_dir), f"HEAD:refs/heads/{branch}")
    return gate_dir


# ---------------------------------------------------------------------------
# The regression that started all this
# ---------------------------------------------------------------------------


class TestGateOnlyWorkSurvives:
    """Branches that exist only on the gate are never deleted or moved."""

    def test_gate_only_branch_survives_syncs(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        assert gate.sync()["success"] is True

        wip_sha = _agent_push(tmp_path, gate._gate_path, "feat/agent-wip")
        _commit(upstream, "file.txt", "v2\n")

        result = gate.sync()

        assert result["success"] is True
        assert "feat/agent-wip" in result["gate_only_branches"]
        assert result["pending"] == []
        assert _heads(gate._gate_path)["feat/agent-wip"] == wip_sha
        # master still followed upstream — safety is not staleness
        assert [op["kind"] for op in result["applied"]] == ["fast_forward"]

    def test_repeated_syncs_stay_quiet(self, tmp_path: Path) -> None:
        """A gate-only branch is reported, not re-proposed, sync after sync."""
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _agent_push(tmp_path, gate._gate_path, "feat/agent-wip")

        for _ in range(3):
            result = gate.sync()
            assert result["pending"] == []
            assert "feat/agent-wip" in result["gate_only_branches"]
        assert "feat/agent-wip" in _heads(gate._gate_path)


class TestSafeOpsApplied:
    """Creates and fast-forwards happen automatically, with real shas reported."""

    def test_create_and_fast_forward(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()

        old_master = _git(upstream, "rev-parse", "master")
        new_master = _commit(upstream, "file.txt", "v2\n")
        _git(upstream, "branch", "feature")
        result = gate.sync()

        assert result["success"] is True
        by_branch = {op["branch"]: op for op in result["applied"]}
        assert by_branch["feature"]["kind"] == "create"
        assert by_branch["feature"]["old_sha"] is None
        assert by_branch["master"] == {
            "branch": "master",
            "kind": "fast_forward",
            "old_sha": old_master,
            "new_sha": new_master,
        }
        assert _heads(gate._gate_path)["master"] == new_master

    def test_up_to_date_sync_reports_nothing(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()

        result = gate.sync()

        assert result["applied"] == [] and result["pending"] == []


class TestPendingDeletes:
    """Upstream deletions become confirmable proposals, never silent removals."""

    @pytest.fixture()
    def synced(self, tmp_path: Path) -> tuple[Path, GitGate]:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        return upstream, gate

    def test_squash_merge_cleanup_is_lossless_pending(self, synced: tuple[Path, GitGate]) -> None:
        upstream, gate = synced
        feature_sha = _heads(gate._gate_path)["feature"]
        _git(upstream, "branch", "-D", "feature")

        result = gate.sync()

        assert result["success"] is True
        (op,) = result["pending"]
        assert op["kind"] == "delete" and op["reason"] == "upstream_delete"
        assert op["lossless"] is True and op["gate_only_commits"] == 0
        assert op["gate_sha"] == feature_sha
        assert _heads(gate._gate_path)["feature"] == feature_sha  # still there

    def test_delete_with_agent_commits_is_lossy(
        self, tmp_path: Path, synced: tuple[Path, GitGate]
    ) -> None:
        upstream, gate = synced
        _agent_push(tmp_path, gate._gate_path, "feature", start="feature")
        _git(upstream, "branch", "-D", "feature")

        (op,) = gate.sync()["pending"]

        assert op["kind"] == "delete"
        assert op["lossless"] is False
        assert op["gate_only_commits"] == 1

    def test_pending_delete_survives_further_syncs(self, synced: tuple[Path, GitGate]) -> None:
        """The attic keeps provenance across syncs — the proposal never degrades."""
        upstream, gate = synced
        _git(upstream, "branch", "-D", "feature")
        gate.sync()

        result = gate.sync()  # snapshot no longer has 'feature'; attic must

        (op,) = result["pending"]
        assert op["reason"] == "upstream_delete" and op["lossless"] is True
        assert "feature" not in result["gate_only_branches"]

    def test_branch_reappearing_upstream_clears_the_proposal(
        self, synced: tuple[Path, GitGate]
    ) -> None:
        upstream, gate = synced
        _git(upstream, "branch", "-D", "feature")
        gate.sync()
        _git(upstream, "branch", "feature", "master")

        result = gate.sync()

        assert result["pending"] == []
        assert _read_refs(gate._gate_path, _ATTIC_PREFIX) == {}

    def test_half_finished_fetch_keeps_the_proposal(self, synced: tuple[Path, GitGate]) -> None:
        """A fetch that fails half-way moves no snapshot entry, so the tip waits for the retry."""
        upstream, gate = synced
        _git(upstream, "branch", "-D", "feature")
        _commit(upstream, "file.txt", "v2\n")
        before = _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)
        stale_lock = gate._gate_path / _INCOMING_PREFIX / "master.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()  # git cannot write this incoming ref

        failed = gate.sync()

        assert failed["success"] is False
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX) == before

        stale_lock.unlink()
        (op,) = gate.sync()["pending"]

        assert op["branch"] == "feature" and op["reason"] == "upstream_delete"
        assert op["lossless"] is True

    def test_branch_replaced_by_one_below_its_name_keeps_its_record(
        self, synced: tuple[Path, GitGate]
    ) -> None:
        """``feature`` stays in the snapshot until the attic holds it, even when ``feature/x`` arrives."""
        upstream, gate = synced
        feature_sha = _heads(gate._gate_path)["feature"]
        _git(upstream, "branch", "-D", "feature")
        _git(upstream, "branch", "feature/x")
        stale_lock = gate._gate_path / _ATTIC_PREFIX / "feature.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()

        assert gate.sync()["success"] is False
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)["feature"] == feature_sha

        stale_lock.unlink()
        retried = gate.sync()

        assert retried["success"] is True
        (op,) = retried["pending"]
        assert op["branch"] == "feature" and op["reason"] == "upstream_delete"
        assert op["lossless"] is True
        assert set(_read_refs(gate._gate_path, _SNAPSHOT_PREFIX)) == {"master", "feature/x"}

    def test_push_during_sync_waits_for_the_next_sync(
        self, synced: tuple[Path, GitGate], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The attic and the plan read one sample of the gate heads: the report matches pending_ops."""
        upstream, gate = synced
        old_tip = _heads(gate._gate_path)["feature"]
        _git(gate._gate_path, "update-ref", "-d", "refs/heads/feature")
        _git(upstream, "branch", "-D", "feature")
        real_move = mirror._move_snapshot

        def push_then_move(
            gate_dir: Path | str, old: dict[str, str], new: dict[str, str], resolved: dict[str, str]
        ) -> None:
            _git(gate._gate_path, "update-ref", "refs/heads/feature", old_tip)  # an agent push
            real_move(gate_dir, old, new, resolved)

        monkeypatch.setattr(mirror, "_move_snapshot", push_then_move)

        result = gate.sync()

        assert result["success"] is True
        assert result["pending"] == gate.pending_ops()

    def test_refused_attic_write_fails_the_sync_and_is_retried(
        self, synced: tuple[Path, GitGate]
    ) -> None:
        """A tip that cannot enter the attic stays in the snapshot for the next sync."""
        upstream, gate = synced
        feature_sha = _heads(gate._gate_path)["feature"]
        _git(upstream, "branch", "-D", "feature")
        stale_lock = gate._gate_path / _ATTIC_PREFIX / "feature.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()

        failed = gate.sync()

        assert failed["success"] is False and "feature" in failed["errors"][0]
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)["feature"] == feature_sha

        stale_lock.unlink()
        retried = gate.sync()

        assert retried["success"] is True
        (op,) = retried["pending"]
        assert op["branch"] == "feature" and op["reason"] == "upstream_delete"


class TestPendingForces:
    """Upstream rewrites become confirmable proposals with honest loss labels."""

    @pytest.fixture()
    def rewritten(self, tmp_path: Path) -> tuple[Path, GitGate, str]:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "checkout", "-q", "-b", "dev")
        _commit(upstream, "dev.txt", "d1\n")
        _git(upstream, "checkout", "-q", "master")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        synced_dev = _heads(gate._gate_path)["dev"]
        _git(upstream, "checkout", "-q", "dev")
        _git(upstream, "commit", "--amend", "-m", "rewritten")
        _git(upstream, "checkout", "-q", "master")
        return upstream, gate, synced_dev

    def test_clean_gate_copy_is_lossless_pending_force(
        self, rewritten: tuple[Path, GitGate, str]
    ) -> None:
        upstream, gate, synced_dev = rewritten

        result = gate.sync()

        (op,) = result["pending"]
        assert op["kind"] == "force_update" and op["reason"] == "upstream_rewrite"
        assert op["lossless"] is True and op["gate_only_commits"] == 0
        assert op["upstream_sha"] == _git(upstream, "rev-parse", "dev")
        assert _heads(gate._gate_path)["dev"] == synced_dev  # untouched

    def test_lossless_survives_a_second_upstream_rewrite(
        self, rewritten: tuple[Path, GitGate, str]
    ) -> None:
        """First-writer-wins attic: still lossless after upstream rewrites again."""
        upstream, gate, _ = rewritten
        gate.sync()
        _git(upstream, "checkout", "-q", "dev")
        _git(upstream, "commit", "--amend", "-m", "rewritten again")
        _git(upstream, "checkout", "-q", "master")

        (op,) = gate.sync()["pending"]

        assert op["lossless"] is True

    def test_agent_commits_make_it_lossy(
        self, tmp_path: Path, rewritten: tuple[Path, GitGate, str]
    ) -> None:
        _, gate, _ = rewritten
        _agent_push(tmp_path, gate._gate_path, "dev", start="dev")

        (op,) = gate.sync()["pending"]

        assert op["lossless"] is False
        assert op["gate_only_commits"] == 1

    def test_refused_attic_write_moves_no_branch(self, tmp_path: Path) -> None:
        """No plan runs while a tip waits for the attic."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "checkout", "-q", "-b", "dev")
        behind = _commit(upstream, "dev.txt", "d1\n")
        _commit(upstream, "dev.txt", "d2\n")
        _git(upstream, "checkout", "-q", "master")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(gate._gate_path, "update-ref", "refs/heads/dev", behind)  # the gate trails upstream
        _git(upstream, "checkout", "-q", "-B", "dev", "master")
        rewritten = _commit(upstream, "dev.txt", "d3\n")  # past the gate's tip, not from it
        _git(upstream, "checkout", "-q", "master")
        stale_lock = gate._gate_path / _ATTIC_PREFIX / "dev.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()

        failed = gate.sync()

        assert failed["success"] is False and failed["applied"] == []
        assert _heads(gate._gate_path)["dev"] == behind

        stale_lock.unlink()
        (op,) = gate.sync()["pending"]

        assert op["branch"] == "dev" and op["kind"] == "force_update"
        assert op["upstream_sha"] == rewritten
        assert _heads(gate._gate_path)["dev"] == behind

    def test_selective_sync_keeps_the_tip_until_the_attic_holds_it(
        self, rewritten: tuple[Path, GitGate, str]
    ) -> None:
        """A selective fetch writes no snapshot entry either."""
        _, gate, synced_dev = rewritten
        stale_lock = gate._gate_path / _ATTIC_PREFIX / "dev.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()

        assert gate.sync(branches=["dev"])["success"] is False
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)["dev"] == synced_dev

        stale_lock.unlink()
        (op,) = gate.sync(branches=["dev"])["pending"]

        assert op["branch"] == "dev" and op["lossless"] is True

    def test_entry_of_a_vanished_head_does_not_block_a_new_one(
        self, rewritten: tuple[Path, GitGate, str]
    ) -> None:
        """An attic entry under ``dev/x`` whose head is gone leaves the name ``dev`` free."""
        _, gate, synced_dev = rewritten
        _git(gate._gate_path, "update-ref", f"{_ATTIC_PREFIX}dev/x", synced_dev)

        result = gate.sync()

        assert result["success"] is True
        (op,) = result["pending"]
        assert op["branch"] == "dev" and op["lossless"] is True
        assert _read_refs(gate._gate_path, _ATTIC_PREFIX) == {"dev": synced_dev}


class TestGateAheadOfUpstream:
    """Work the gate holds ahead of upstream proposes nothing until upstream rewrites."""

    def test_branch_ahead_of_upstream_proposes_nothing(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        pushed = _agent_push(tmp_path, gate._gate_path, "master")

        result = gate.sync()

        assert result["success"] is True
        assert result["pending"] == []
        assert _heads(gate._gate_path)["master"] == pushed
        assert gate.pending_ops() == []

    def test_partly_published_branch_proposes_nothing(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        published = _agent_push(tmp_path, gate._gate_path, "master")
        gate.sync()
        _git(upstream, "pull", "-q", "--ff-only", str(gate._gate_path), "master")
        pushed = _agent_push(tmp_path, gate._gate_path, "master")

        result = gate.sync()

        assert _git(upstream, "rev-parse", "master") == published
        assert result["pending"] == []
        assert gate.pending_ops() == []
        assert _heads(gate._gate_path)["master"] == pushed

    def test_both_sides_moving_is_labelled_diverged(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _agent_push(tmp_path, gate._gate_path, "master")
        _commit(upstream, "file.txt", "v2\n")

        result = gate.sync()

        (op,) = result["pending"]
        assert op["kind"] == "force_update"
        assert op["reason"] == "diverged"
        assert op["lossless"] is False
        assert op["gate_only_commits"] == 1
        assert gate.pending_ops() == result["pending"]

    def test_force_pushed_gate_branch_is_labelled_diverged(self, tmp_path: Path) -> None:
        """Upstream did not move, yet the gate tip no longer holds upstream's tip."""
        upstream = _make_upstream(tmp_path)
        _commit(upstream, "file.txt", "v2\n")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        work = tmp_path / "force-pusher"
        subprocess.run(
            ["git", "clone", "-q", str(gate._gate_path), str(work)], check=True, capture_output=True
        )
        _git(work, "reset", "-q", "--hard", "HEAD~1")
        rewritten = _commit(work, "agent.txt", "rewritten\n")
        _git(work, "push", "-q", "--force", "origin", "HEAD:refs/heads/master")

        (op,) = gate.sync()["pending"]

        assert op["reason"] == "diverged"
        assert op["gate_sha"] == rewritten
        assert op["lossless"] is False
        assert op["gate_only_commits"] == 1

    def test_upstream_rewind_is_proposed_losslessly(self, tmp_path: Path) -> None:
        """Upstream dropping commits is a rewrite, even though the gate is now ahead."""
        upstream = _make_upstream(tmp_path)
        _commit(upstream, "file.txt", "v2\n")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "reset", "-q", "--hard", "HEAD~1")

        result = gate.sync()

        (op,) = result["pending"]
        assert op["kind"] == "force_update"
        assert op["reason"] == "upstream_rewrite"
        assert op["lossless"] is True
        assert op["gate_only_commits"] == 0
        assert op["upstream_sha"] == _git(upstream, "rev-parse", "master")
        assert gate.pending_ops() == result["pending"]

    def test_rewind_under_agent_work_is_lossy(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _commit(upstream, "file.txt", "v2\n")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _agent_push(tmp_path, gate._gate_path, "master")
        _git(upstream, "reset", "-q", "--hard", "HEAD~1")

        (op,) = gate.sync()["pending"]

        assert op["reason"] == "upstream_rewrite"
        assert op["lossless"] is False
        assert op["gate_only_commits"] == 1

    @pytest.mark.parametrize("interference", ["agent push", "interruption"])
    def test_alignment_survives_what_follows_the_fast_forward(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interference: str
    ) -> None:
        """A sync that aligned the branch with upstream is the reference for later rewinds.

        An agent push right after the fast-forward, or a sync that stops
        right after it, must not leave the older attic entry in charge.
        """
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        published = _agent_push(tmp_path, gate._gate_path, "master")
        gate.sync()  # the gate is ahead, so the attic remembers upstream's tip
        _git(upstream, "pull", "-q", "--ff-only", str(gate._gate_path), "master")
        _commit(upstream, "file.txt", "v2\n")
        plan = gate._plan_and_apply_safe_ops

        def plan_then_interfere(*args: object, **kwargs: object) -> object:
            outcome = plan(*args, **kwargs)
            if interference == "interruption":
                raise RuntimeError("sync stopped")
            _agent_push(tmp_path, gate._gate_path, "master")
            return outcome

        monkeypatch.setattr(gate, "_plan_and_apply_safe_ops", plan_then_interfere)
        gate.sync()  # fast-forwards the gate to upstream's new tip
        monkeypatch.undo()
        if interference == "interruption":
            _agent_push(tmp_path, gate._gate_path, "master")
        _git(upstream, "reset", "-q", "--hard", published)

        (op,) = gate.sync()["pending"]

        assert op["reason"] == "upstream_rewrite"
        assert gate.pending_ops() == [op]

    def test_refused_attic_drop_keeps_the_snapshot_in_place(self, tmp_path: Path) -> None:
        """The snapshot and the attic change together: a refused drop moves neither."""
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        published = _agent_push(tmp_path, gate._gate_path, "master")
        gate.sync()  # the gate is ahead, so the attic remembers upstream's tip
        _git(upstream, "pull", "-q", "--ff-only", str(gate._gate_path), "master")
        stale_lock = gate._gate_path / _ATTIC_PREFIX / "master.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()

        failed = gate.sync()

        assert failed["success"] is False
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)["master"] != published
        assert "master" in _read_refs(gate._gate_path, _ATTIC_PREFIX)

        stale_lock.unlink()
        retried = gate.sync()

        assert retried["success"] is True
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)["master"] == published
        assert "master" not in _read_refs(gate._gate_path, _ATTIC_PREFIX)


class TestApplyPendingOps:
    """Confirmed ops apply exactly as proposed — CAS-guarded and backed up."""

    def _pending_after_delete(self, tmp_path: Path) -> tuple[GitGate, PendingOp]:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        (op,) = gate.sync()["pending"]
        return gate, op

    def test_delete_applies_with_backup(self, tmp_path: Path) -> None:
        gate, op = self._pending_after_delete(tmp_path)

        result = gate.apply_pending_ops([op])

        assert result["success"] is True
        assert "feature" not in _heads(gate._gate_path)
        backup_ref = result["backups"]["feature"]
        assert _git(gate._gate_path, "rev-parse", backup_ref) == op["gate_sha"]
        (entry,) = gate.list_backups()
        assert entry["branch"] == "feature" and entry["sha"] == op["gate_sha"]
        # applying resolved the question — nothing pending, attic clean
        assert gate.pending_ops() == []
        assert _read_refs(gate._gate_path, _ATTIC_PREFIX) == {}

    def test_force_update_applies_with_backup(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "checkout", "-q", "-b", "dev")
        _commit(upstream, "dev.txt", "d1\n")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        old_dev = _heads(gate._gate_path)["dev"]
        _git(upstream, "commit", "--amend", "-m", "rewritten")
        (op,) = gate.sync()["pending"]

        result = gate.apply_pending_ops([op])

        assert result["success"] is True
        assert _heads(gate._gate_path)["dev"] == op["upstream_sha"]
        assert _git(gate._gate_path, "rev-parse", result["backups"]["dev"]) == old_dev
        assert gate.pending_ops() == []

    def test_moved_branch_refuses_that_op_only(self, tmp_path: Path) -> None:
        """An agent push between proposal and apply wins; the op fails alone."""
        gate, op = self._pending_after_delete(tmp_path)
        pushed = _agent_push(tmp_path, gate._gate_path, "feature", start="feature")

        result = gate.apply_pending_ops([op])

        assert result["success"] is False
        assert "moved since" in result["errors"][0]
        assert _heads(gate._gate_path)["feature"] == pushed
        assert result["backups"] == {} and gate.list_backups() == []

    def test_refused_backup_refuses_the_op(self, tmp_path: Path) -> None:
        """The backup, the branch change and the attic entry move together or not at all."""
        gate, op = self._pending_after_delete(tmp_path)
        attic = _read_refs(gate._gate_path, _ATTIC_PREFIX)
        # A ref named like the branch's backup directory clashes with every backup of it.
        _git(gate._gate_path, "update-ref", f"{_BACKUP_PREFIX}feature", op["gate_sha"])

        result = gate.apply_pending_ops([op])

        assert result["success"] is False
        assert result["errors"][0].startswith("feature: not applied — ")
        assert _heads(gate._gate_path)["feature"] == op["gate_sha"]
        assert attic
        assert _read_refs(gate._gate_path, _ATTIC_PREFIX) == attic
        assert gate.list_backups() == []

    def test_stale_attic_entry_below_the_branch_does_not_block_the_op(self, tmp_path: Path) -> None:
        """An attic entry left for ``topic/x`` is no reason to refuse an op on ``topic``."""
        upstream = _make_upstream(tmp_path)
        _commit(upstream, "file.txt", "v2\n")
        _git(upstream, "branch", "topic")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(
            gate._gate_path,
            "update-ref",
            f"{_ATTIC_PREFIX}topic/x",
            _heads(gate._gate_path)["topic"],
        )
        work = tmp_path / "force-pusher"
        subprocess.run(
            ["git", "clone", "-q", str(gate._gate_path), str(work)], check=True, capture_output=True
        )
        _git(work, "checkout", "-q", "topic")
        _git(work, "reset", "-q", "--hard", "HEAD~1")
        _commit(work, "agent.txt", "rewritten\n")
        _git(work, "push", "-q", "--force", "origin", "HEAD:refs/heads/topic")
        (op,) = gate.pending_ops()

        result = gate.apply_pending_ops([op])

        assert result["errors"] == []
        assert _heads(gate._gate_path)["topic"] == op["upstream_sha"]

    def test_backups_can_be_opted_out(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream, backups_enabled=False)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        (op,) = gate.sync()["pending"]

        result = gate.apply_pending_ops([op])

        assert result["success"] is True
        assert result["backups"] == {} and gate.list_backups() == []
        assert "feature" not in _heads(gate._gate_path)


class TestApplyEdgeCases:
    """Malformed ops and post-apply plumbing failures degrade into errors."""

    def test_force_op_without_upstream_sha_is_refused(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        bogus: PendingOp = {
            "branch": "master",
            "kind": "force_update",
            "reason": "upstream_rewrite",
            "gate_sha": _heads(gate._gate_path)["master"],
            "upstream_sha": None,
            "old_snapshot_sha": None,
            "lossless": False,
            "gate_only_commits": None,
        }

        result = gate.apply_pending_ops([bogus])

        assert result["success"] is False
        assert "carries no upstream sha" in result["errors"][0]
        assert gate.list_backups() == []

    def test_head_alignment_failure_is_reported(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        (op,) = gate.sync()["pending"]

        with patch.object(gate, "_align_gate_head", return_value="HEAD broke"):
            result = gate.apply_pending_ops([op])

        assert result["applied"] and result["errors"] == ["HEAD broke"]
        assert result["success"] is False

    def test_cache_refresh_failure_after_apply_is_reported(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream, clone_cache_base=tmp_path / "cache")
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        (op,) = gate.sync()["pending"]

        with patch.object(gate, "_refresh_clone_cache", return_value="disk full"):
            result = gate.apply_pending_ops([op])

        assert result["applied"]
        assert result["errors"] == ["clone cache refresh failed: disk full"]

    def test_empty_gate_keeps_unborn_head_for_advertised_default(self, tmp_path: Path) -> None:
        """An empty gate whose upstream already advertises a default stays unborn."""
        from unittest.mock import patch

        upstream = tmp_path / "empty-upstream"
        subprocess.run(
            ["git", "init", "--bare", "-b", "master", str(upstream)],
            check=True,
            capture_output=True,
        )
        gate = _make_gate(tmp_path, upstream)
        gate.sync()

        with patch(
            "terok_sandbox.gate.mirror._query_upstream_head_ref",
            return_value="refs/heads/master",
        ):
            assert gate._align_gate_head(env={}) is None

    def test_safe_op_cas_race_becomes_a_note(self, tmp_path: Path) -> None:
        """A stale CAS guard fails a safe op into a note, not a clobber."""
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        real_master = _heads(gate._gate_path)["master"]

        error = gate._apply_ref_cas(
            {"branch": "master", "kind": "fast_forward", "old_sha": "1" * 40, "new_sha": "2" * 40}
        )

        assert error is not None and "ref moved during sync" in error
        assert _heads(gate._gate_path)["master"] == real_master

    def test_hand_deleted_branch_clears_its_attic_entry(self, tmp_path: Path) -> None:
        """Attic residue for a branch with no head left is swept by the next sync."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        gate.sync()  # pending delete + attic entry
        _git(gate._gate_path, "update-ref", "-d", "refs/heads/feature")

        result = gate.sync()

        assert result["pending"] == []
        assert _read_refs(gate._gate_path, _ATTIC_PREFIX) == {}

    def test_malformed_backup_ref_names_are_ignored(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        sha = _heads(gate._gate_path)["master"]
        _git(gate._gate_path, "update-ref", "refs/terok/backup/oddball", sha)

        assert gate.list_backups() == []
        assert gate.prune_backups(older_than_days=1) == []


class TestBackupRetention:
    """Backups expire on the ref-name clock, and only there."""

    def _gate_with_backup(self, tmp_path: Path, **kwargs: object) -> GitGate:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream, **kwargs)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        (op,) = gate.sync()["pending"]
        gate.apply_pending_ops([op])
        return gate

    def _age_backup(self, gate: GitGate, days: int) -> None:
        """Rewrite the backup ref name as if it were taken *days* ago."""
        (entry,) = gate.list_backups()
        stamp = (datetime.now(UTC) - timedelta(days=days)).strftime(_BACKUP_STAMP_FORMAT)
        old_leaf = entry["ref"].rsplit("/", 1)[-1]
        aged = entry["ref"].replace(old_leaf, f"{stamp}-{entry['sha'][:12]}")
        _git(gate._gate_path, "update-ref", aged, entry["sha"])
        _git(gate._gate_path, "update-ref", "-d", entry["ref"])

    def test_fresh_backups_survive_prune(self, tmp_path: Path) -> None:
        gate = self._gate_with_backup(tmp_path)
        assert gate.prune_backups() == []
        assert len(gate.list_backups()) == 1

    def test_expired_backups_are_pruned_by_sync(self, tmp_path: Path) -> None:
        gate = self._gate_with_backup(tmp_path)
        self._age_backup(gate, days=45)

        result = gate.sync()

        assert result["success"] is True
        assert any("backup" in note for note in result["notes"])
        assert gate.list_backups() == []

    def test_retention_zero_keeps_forever(self, tmp_path: Path) -> None:
        gate = self._gate_with_backup(tmp_path, backup_retention_days=0)
        self._age_backup(gate, days=3650)
        assert gate.prune_backups() == []
        assert len(gate.list_backups()) == 1


class TestPendingOpsOffline:
    """pending_ops() reproduces the sync's proposals without any fetch."""

    def test_matches_sync_report(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        _git(upstream, "checkout", "-q", "-b", "dev")
        _commit(upstream, "dev.txt", "d1\n")
        _git(upstream, "checkout", "-q", "master")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        _git(upstream, "checkout", "-q", "dev")
        _git(upstream, "commit", "--amend", "-m", "rewritten")
        _git(upstream, "checkout", "-q", "master")

        synced = gate.sync()["pending"]
        offline = gate.pending_ops()

        assert offline == synced
        assert {op["kind"] for op in offline} == {"delete", "force_update"}

    def test_missing_gate_is_empty(self, tmp_path: Path) -> None:
        gate = GitGate(scope="p", gate_path=tmp_path / "missing.git")
        assert gate.pending_ops() == []


class TestSelectiveSync:
    """A branch allowlist syncs those branches and blinds sync to the rest."""

    def test_only_requested_branch_moves(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "other")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        stale_other = _heads(gate._gate_path)["other"]
        _commit(upstream, "file.txt", "v2\n")
        _git(upstream, "branch", "-f", "other", "master")

        result = gate.sync(branches=["master"])

        assert result["success"] is True
        assert [op["branch"] for op in result["applied"]] == ["master"]
        assert _heads(gate._gate_path)["other"] == stale_other

    def test_deleted_branch_in_selection_goes_pending(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")

        result = gate.sync(branches=["feature", "master"])

        (op,) = result["pending"]
        assert op["branch"] == "feature" and op["kind"] == "delete"
        assert op["lossless"] is True
        assert "feature" in _heads(gate._gate_path)

    def test_selection_of_only_deleted_branches_skips_the_fetch(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")

        result = gate.sync(branches=["feature"])

        assert result["success"] is True
        (op,) = result["pending"]
        assert op["branch"] == "feature" and op["kind"] == "delete"

    def test_deletion_outside_selection_is_invisible(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")

        result = gate.sync(branches=["master"])

        assert result["pending"] == []
        assert "feature" in _heads(gate._gate_path)
        assert "feature" in _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)

    def test_deletion_stays_pending_when_the_fetch_then_times_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A selective sync whose fetch times out moves nothing; the retry still sees the deletion."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        real_git = mirror._git

        def fetch_times_out(
            cwd: Path, *args: str, **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if args[0] == "fetch":
                raise subprocess.TimeoutExpired(["git", *args], 120)
            return real_git(cwd, *args, **kwargs)  # type: ignore[arg-type]

        with monkeypatch.context() as stalled:
            stalled.setattr(mirror, "_git", fetch_times_out)
            failed = gate.sync(branches=["feature", "master"])

        assert failed["success"] is False and failed["errors"] == ["Sync timed out"]

        (op,) = gate.sync(branches=["feature", "master"])["pending"]

        assert op["branch"] == "feature" and op["reason"] == "upstream_delete"

    def test_unfinished_move_makes_the_next_sync_full(self, tmp_path: Path) -> None:
        """Incoming refs left over make a selective sync fetch and move everything."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        tip = _commit(upstream, "file.txt", "v2\n")
        _git(upstream, "branch", "extra")  # outside the selection of the retry
        stale_lock = gate._gate_path / _SNAPSHOT_PREFIX / "feature.lock"
        stale_lock.touch()  # the move cannot remove 'feature', so nothing moves

        failed = gate.sync()

        assert failed["success"] is False
        assert _read_refs(gate._gate_path, _INCOMING_PREFIX) != {}

        stale_lock.unlink()
        retried = gate.sync(branches=["master"])

        assert retried["success"] is True
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX) == {"master": tip, "extra": tip}
        assert _read_refs(gate._gate_path, _INCOMING_PREFIX) == {}
        (op,) = gate.pending_ops()
        assert op["branch"] == "feature" and op["lossless"] is True


class TestMovedTags:
    """A force-moved upstream tag must not wedge sync into permanent failure."""

    def test_moved_tag_is_a_note_not_a_failure(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "tag", "v1")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _commit(upstream, "file.txt", "v2\n")
        _git(upstream, "tag", "-f", "v1")

        for _ in range(2):  # the rejection repeats on every fetch — so must success
            result = gate.sync()
            assert result["success"] is True
            assert any("v1" in note for note in result["notes"])

    def test_moved_tag_does_not_hide_a_failed_branch_update(self, tmp_path: Path) -> None:
        """Only a fetch whose every complaint is a moved tag counts as a success."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "tag", "v1")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _commit(upstream, "file.txt", "v2\n")
        _git(upstream, "tag", "-f", "v1")
        stale_lock = gate._gate_path / _INCOMING_PREFIX / "master.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()  # git cannot write this incoming ref

        result = gate.sync()

        assert result["success"] is False
        assert "unable to update local ref" in result["errors"][0]

    def test_deleted_upstream_tag_is_kept(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "tag", "v1")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "tag", "-d", "v1")

        assert gate.sync()["success"] is True
        assert "v1" in _read_refs(gate._gate_path, "refs/tags/")


class TestMigration:
    """Old mirror-configured gates are normalised once, destroying nothing."""

    def _mirror_gate(self, tmp_path: Path) -> tuple[Path, Path]:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate_dir = tmp_path / "gate" / "proj.git"
        subprocess.run(
            ["git", "clone", "--mirror", str(upstream), str(gate_dir)],
            check=True,
            capture_output=True,
        )
        return upstream, gate_dir

    def test_first_sync_migrates_config_and_keeps_branches(self, tmp_path: Path) -> None:
        upstream, gate_dir = self._mirror_gate(tmp_path)
        _git(upstream, "branch", "-D", "feature")  # squash-merge style cleanup
        gate = GitGate(scope="proj", gate_path=gate_dir, upstream_url=str(upstream))

        result = gate.sync()

        assert result["success"] is True and result["migrated"] is True
        assert "feature" in _heads(gate_dir)  # the old code deleted it here
        (op,) = result["pending"]
        assert op["branch"] == "feature" and op["reason"] == "unknown_provenance"
        assert op["lossless"] is False and op["gate_only_commits"] is None
        assert _git(gate_dir, "config", "--get-all", "remote.origin.fetch") == _FETCH_REFSPEC
        assert _git(gate_dir, "config", "--get-all", "transfer.hideRefs") == "refs/terok"
        assert _git(gate_dir, "config", "core.logAllRefUpdates") == "always"
        assert (
            subprocess.run(
                ["git", "-C", str(gate_dir), "config", "--get", "remote.origin.mirror"],
                capture_output=True,
            ).returncode
            != 0
        )

    def test_hand_added_origin_is_no_migration(self, tmp_path: Path) -> None:
        """Only a mirror clone's configuration counts; any other is merely normalised."""
        gate_dir = _make_remoteless_gate(tmp_path, "feat/x")
        upstream = _make_upstream(tmp_path)
        _git(gate_dir, "remote", "add", "origin", str(upstream))
        gate = GitGate(scope="proj", gate_path=gate_dir, upstream_url=str(upstream))

        result = gate.sync()

        assert result["success"] is True
        assert result["migrated"] is False
        assert result["pending"] == []
        assert result["gate_only_branches"] == ["feat/x"]
        assert _git(gate_dir, "config", "--get-all", "remote.origin.fetch") == _FETCH_REFSPEC

    def test_mirror_refspec_beside_the_snapshot_refspec_migrates_once(self, tmp_path: Path) -> None:
        """A mirror refspec added next to the snapshot one is removed, so it is reported once."""
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(gate._gate_path, "config", "--add", "remote.origin.fetch", "+refs/*:refs/*")

        first, second = gate.sync(), gate.sync()

        assert first["migrated"] is True
        assert second["migrated"] is False
        assert _git(gate._gate_path, "config", "--get-all", "remote.origin.fetch") == _FETCH_REFSPEC

    def test_gate_with_snapshot_memory_offers_no_cleanup_when_it_migrates(
        self, tmp_path: Path
    ) -> None:
        """The snapshot memory classifies the branches: gate-only work is not offered for deletion."""
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _agent_push(tmp_path, gate._gate_path, "feature")
        _git(gate._gate_path, "config", "--add", "remote.origin.fetch", "+refs/*:refs/*")

        result = gate.sync()

        assert result["migrated"] is True
        assert result["pending"] == []
        assert result["gate_only_branches"] == ["feature"]

    def test_second_sync_treats_unknowns_as_gate_only(self, tmp_path: Path) -> None:
        upstream, gate_dir = self._mirror_gate(tmp_path)
        _git(upstream, "branch", "-D", "feature")
        gate = GitGate(scope="proj", gate_path=gate_dir, upstream_url=str(upstream))
        gate.sync()

        result = gate.sync()

        assert result["migrated"] is False and result["pending"] == []
        assert result["gate_only_branches"] == ["feature"]

    def test_failed_migration_stops_the_sync_before_the_fetch(self, tmp_path: Path) -> None:
        """A fetch with the mirror configuration left in place would prune the branch."""
        upstream, gate_dir = self._mirror_gate(tmp_path)
        _git(upstream, "branch", "-D", "feature")
        (gate_dir / "config.lock").touch()  # git refuses every config write
        gate = GitGate(scope="proj", gate_path=gate_dir, upstream_url=str(upstream))

        result = gate.sync()

        assert result["success"] is False
        assert "feature" in _heads(gate_dir)

    def test_fresh_gate_seeds_snapshot_and_strips_foreign_refs(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        sha = _git(upstream, "rev-parse", "master")
        _git(upstream, "update-ref", "refs/pull/1/head", sha)
        gate = _make_gate(tmp_path, upstream)

        result = gate.sync()

        assert result["created"] is True and result["migrated"] is False
        gate_dir = gate._gate_path
        assert _read_refs(gate_dir, _SNAPSHOT_PREFIX) == _heads(gate_dir)
        assert _read_refs(gate_dir, "refs/pull/") == {}
        assert result["pending"] == []


class TestRemotelessGate:
    """A gate without an upstream is protected exactly like a mirrored one."""

    @staticmethod
    def _assert_protected(gate_dir: Path) -> None:
        assert _git(gate_dir, "config", "--get-all", "transfer.hideRefs") == "refs/terok"
        assert _git(gate_dir, "config", "core.logAllRefUpdates") == "always"

    def test_new_gate_is_protected(self, tmp_path: Path) -> None:
        gate_dir = tmp_path / "gate" / "proj.git"

        GitGate(scope="proj", gate_path=gate_dir).sync()

        self._assert_protected(gate_dir)

    def test_existing_unprotected_gate_gains_protection_on_sync(self, tmp_path: Path) -> None:
        gate_dir = tmp_path / "gate" / "proj.git"
        subprocess.run(["git", "init", "--bare", str(gate_dir)], check=True, capture_output=True)

        GitGate(scope="proj", gate_path=gate_dir).sync()

        self._assert_protected(gate_dir)

    def test_refused_protection_write_fails_the_sync(self, tmp_path: Path) -> None:
        gate_dir = tmp_path / "gate" / "proj.git"
        subprocess.run(["git", "init", "--bare", str(gate_dir)], check=True, capture_output=True)
        (gate_dir / "config.lock").touch()  # git refuses every config write

        result = GitGate(scope="proj", gate_path=gate_dir).sync()

        assert result["success"] is False
        assert "gate protection failed" in result["errors"][0]

    def test_protected_gate_needs_no_config_write(self, tmp_path: Path) -> None:
        gate_dir = _make_remoteless_gate(tmp_path)
        (gate_dir / "config.lock").touch()

        assert GitGate(scope="proj", gate_path=gate_dir).sync()["success"] is True

    def test_agent_rewrite_stays_recoverable_and_private_refs_stay_hidden(
        self, tmp_path: Path
    ) -> None:
        gate_dir = _make_remoteless_gate(tmp_path, "main")
        first_tip = _heads(gate_dir)["main"]
        work = tmp_path / "agent-work"
        _git(work, "commit", "-q", "--amend", "-m", "rewritten")

        _git(work, "push", "-q", "--force", str(gate_dir), "HEAD:refs/heads/main")
        hidden_push = subprocess.run(
            ["git", "-C", str(work), "push", str(gate_dir), "HEAD:refs/terok/backup/forged"],
            capture_output=True,
            text=True,
        )

        assert first_tip in _git(gate_dir, "reflog", "show", "--format=%H", "refs/heads/main")
        assert hidden_push.returncode != 0 and "hidden ref" in hidden_push.stderr

    def test_head_starts_on_the_configured_default_branch(self, tmp_path: Path) -> None:
        gate_dir = tmp_path / "gate" / "proj.git"

        GitGate(scope="proj", gate_path=gate_dir, default_branch="trunk").sync()

        assert _git(gate_dir, "symbolic-ref", "HEAD") == "refs/heads/trunk"

    def test_head_starts_on_main_without_a_configured_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Whatever git's own default is on this host."""
        for key, value in {"COUNT": "1", "KEY_0": "init.defaultBranch", "VALUE_0": "trunk"}.items():
            monkeypatch.setenv(f"GIT_CONFIG_{key}", value)
        gate_dir = tmp_path / "gate" / "proj.git"

        GitGate(scope="proj", gate_path=gate_dir).sync()

        assert _git(gate_dir, "symbolic-ref", "HEAD") == "refs/heads/main"

    def test_gate_directory_gets_the_usual_permissions(self, tmp_path: Path) -> None:
        gate_dir = tmp_path / "gate" / "proj.git"
        usual = tmp_path / "usual"
        usual.mkdir()

        GitGate(scope="proj", gate_path=gate_dir).sync()

        assert stat.S_IMODE(gate_dir.stat().st_mode) == stat.S_IMODE(usual.stat().st_mode)

    def test_failed_init_leaves_nothing_behind(self, tmp_path: Path) -> None:
        """A corrected default branch then initialises the gate."""
        gate_dir = tmp_path / "gate" / "proj.git"

        with pytest.raises(SystemExit):
            GitGate(scope="proj", gate_path=gate_dir, default_branch="bad..name").sync()

        assert [entry for entry in gate_dir.parent.iterdir() if entry.is_dir()] == []

        GitGate(scope="proj", gate_path=gate_dir, default_branch="trunk").sync()

        assert _git(gate_dir, "symbolic-ref", "HEAD") == "refs/heads/trunk"


class TestUpstreamConfiguredLater:
    """A gate that started without an upstream adopts one configured afterwards."""

    @staticmethod
    def _adopting_gate(gate_dir: Path, upstream: Path) -> GitGate:
        return GitGate(
            scope="proj", gate_path=gate_dir, upstream_url=str(upstream), default_branch="main"
        )

    def test_adoption_keeps_every_branch_gate_only(self, tmp_path: Path) -> None:
        gate_dir = _make_remoteless_gate(tmp_path, "main", "feat/x")
        before = _heads(gate_dir)
        upstream = _make_empty_upstream(tmp_path)

        result = self._adopting_gate(gate_dir, upstream).sync()

        assert result["success"] is True and result["migrated"] is False
        assert result["applied"] == [] and result["pending"] == []
        assert result["gate_only_branches"] == ["feat/x", "main"]
        assert _heads(gate_dir) == before
        assert any("adopted" in note for note in result["notes"])
        assert _git(gate_dir, "config", "remote.origin.url") == str(upstream)
        assert _git(gate_dir, "config", "--get-all", "remote.origin.fetch") == _FETCH_REFSPEC

    def test_adoption_is_reported_once(self, tmp_path: Path) -> None:
        gate_dir = _make_remoteless_gate(tmp_path, "main")
        gate = self._adopting_gate(gate_dir, _make_empty_upstream(tmp_path))
        gate.sync()

        result = gate.sync()

        assert result["success"] is True and result["notes"] == []
        assert result["gate_only_branches"] == ["main"]

    def test_interrupted_adoption_is_taken_up_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An adoption that fails between its two config writes is not read as a legacy mirror."""
        gate_dir = _make_remoteless_gate(tmp_path, "main")
        gate = self._adopting_gate(gate_dir, _make_empty_upstream(tmp_path))
        _refuse_checked_config_writes(monkeypatch, False, True)  # the adoption's second write

        assert gate.sync()["success"] is False
        result = gate.sync()

        assert result["success"] is True and result["migrated"] is False
        assert result["pending"] == [] and result["gate_only_branches"] == ["main"]

    def test_published_branch_then_follows_upstream(self, tmp_path: Path) -> None:
        gate_dir = _make_remoteless_gate(tmp_path, "main", "feat/x")
        upstream = _make_empty_upstream(tmp_path)
        gate = self._adopting_gate(gate_dir, upstream)
        gate.sync()
        _git(gate_dir, "push", "-q", str(upstream), "main")  # the operator publishes main

        published = gate.sync()

        assert published["pending"] == [] and published["gate_only_branches"] == ["feat/x"]

        work = tmp_path / "upstream-work"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(work)], check=True, capture_output=True
        )
        tip = _commit(work, "file.txt", "v2\n")
        _git(work, "push", "-q", "origin", "main")

        advanced = gate.sync()

        assert [op["kind"] for op in advanced["applied"]] == ["fast_forward"]
        assert _heads(gate_dir)["main"] == tip

    def test_dangling_head_heals_to_the_configured_default(self, tmp_path: Path) -> None:
        """An empty upstream names no default, so the configured one settles HEAD."""
        gate_dir = _make_remoteless_gate(tmp_path, "main")
        _git(gate_dir, "symbolic-ref", "HEAD", "refs/heads/master")

        result = self._adopting_gate(gate_dir, _make_empty_upstream(tmp_path)).sync()

        assert result["success"] is True
        assert _git(gate_dir, "symbolic-ref", "HEAD") == "refs/heads/main"

    def test_dangling_head_without_a_usable_default_fails_the_sync(self, tmp_path: Path) -> None:
        gate_dir = _make_remoteless_gate(tmp_path, "main")
        _git(gate_dir, "symbolic-ref", "HEAD", "refs/heads/master")
        gate = GitGate(
            scope="proj", gate_path=gate_dir, upstream_url=str(_make_empty_upstream(tmp_path))
        )

        result = gate.sync()

        assert result["success"] is False
        assert "could not be determined" in result["errors"][0]

    def test_staleness_tells_a_branch_upstream_lacks_from_an_unreachable_upstream(
        self, tmp_path: Path
    ) -> None:
        gate_dir = _make_remoteless_gate(tmp_path, "main")
        empty, nowhere = _make_empty_upstream(tmp_path), tmp_path / "nowhere.git"

        def staleness_error(upstream: Path) -> str | None:
            gate = GitGate(
                scope="proj", gate_path=gate_dir, upstream_url=str(upstream), default_branch="main"
            )
            return gate.compare_vs_upstream().error

        assert staleness_error(empty) == "Branch 'main' is not on upstream"
        assert staleness_error(nowhere) == "Could not reach upstream"


class TestUpstreamUrlChanged:
    """The gate's origin follows the configured upstream URL."""

    def test_sync_fetches_from_the_new_url(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        tip = _commit(moved, "file.txt", "v2\n")
        gate = _make_gate(tmp_path, moved)

        result = gate.sync()

        assert result["success"] is True and result["migrated"] is False
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(moved)
        assert any("re-pointed" in note for note in result["notes"])
        assert [op["kind"] for op in result["applied"]] == ["fast_forward"]
        assert _heads(gate._gate_path)["master"] == tip
        # a branch the new upstream lacks is proposed, never deleted
        (op,) = result["pending"]
        assert op["branch"] == "feature" and op["reason"] == "upstream_delete"
        assert op["lossless"] is True and "feature" in _heads(gate._gate_path)

    def test_selective_switch_refreshes_the_whole_snapshot(self, tmp_path: Path) -> None:
        """No snapshot entry of the former upstream outlives the switch."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        gate = _make_gate(tmp_path, moved)

        result = gate.sync(branches=["master"])

        assert result["success"] is True and result["pending"] == []  # the selection holds
        assert set(_read_refs(gate._gate_path, _SNAPSHOT_PREFIX)) == {"master"}
        assert [op["branch"] for op in gate.pending_ops()] == ["feature"]

    def test_failed_switch_changes_nothing_and_is_retried(self, tmp_path: Path) -> None:
        """The origin moves only once a fetch from the new upstream succeeded."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved"  # not there yet
        gate = _make_gate(tmp_path, moved)

        failed = gate.sync()

        assert failed["success"] is False
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(upstream)

        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        retried = gate.sync(branches=["master"])

        assert retried["success"] is True
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(moved)
        assert set(_read_refs(gate._gate_path, _SNAPSHOT_PREFIX)) == {"master"}

    def test_refused_origin_recording_keeps_the_branch_memory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A refused recording loses no tip: the snapshot keeps it until it moves."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        gate = _make_gate(tmp_path, moved)
        _refuse_checked_config_writes(monkeypatch, True)  # the write that records the origin

        assert gate.sync()["success"] is False
        (op,) = gate.sync()["pending"]

        assert op["branch"] == "feature" and op["reason"] == "upstream_delete"

    def test_refused_origin_recording_moves_no_branch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A switch that fails changes no gate branch; the next sync completes it."""
        upstream = _make_upstream(tmp_path)
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        tip = _commit(moved, "file.txt", "v2\n")
        gate = _make_gate(tmp_path, moved)
        before = _heads(gate._gate_path)
        _refuse_checked_config_writes(monkeypatch, True)  # the write that records the origin

        failed = gate.sync()

        assert failed["success"] is False and failed["applied"] == []
        assert _heads(gate._gate_path) == before

        retried = gate.sync()

        assert retried["success"] is True
        assert [op["kind"] for op in retried["applied"]] == ["fast_forward"]
        assert _heads(gate._gate_path)["master"] == tip

    def test_refused_attic_write_stops_the_switch(self, tmp_path: Path) -> None:
        """The origin moves only once the attic holds what the new upstream lacks."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        gate = _make_gate(tmp_path, moved)
        stale_lock = gate._gate_path / _ATTIC_PREFIX / "feature.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()

        assert gate.sync()["success"] is False
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(upstream)

        stale_lock.unlink()
        retried = gate.sync()

        assert retried["success"] is True
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(moved)
        assert [op["branch"] for op in retried["pending"]] == ["feature"]

    def test_half_finished_switch_fetch_changes_nothing(self, tmp_path: Path) -> None:
        """A fetch that fails half-way changes no snapshot entry and records nothing."""
        upstream = _make_upstream(tmp_path)
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        _git(moved, "branch", "extra")
        _commit(moved, "file.txt", "v2\n")
        gate = _make_gate(tmp_path, moved)
        before = _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)
        stale_lock = gate._gate_path / _INCOMING_PREFIX / "master.lock"
        stale_lock.parent.mkdir(parents=True, exist_ok=True)
        stale_lock.touch()  # git cannot write this incoming ref; it still writes 'extra'

        failed = gate.sync()

        assert failed["success"] is False
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX) == before
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(upstream)

        stale_lock.unlink()

        assert gate.sync()["success"] is True
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(moved)

    def test_refused_recording_keeps_a_branch_that_the_new_upstream_has_below_its_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``feature`` of the former upstream survives a failed switch to one with ``feature/x``."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        moved = tmp_path / "moved"
        subprocess.run(
            ["git", "clone", "-q", str(upstream), str(moved)], check=True, capture_output=True
        )
        _git(moved, "branch", "feature/x")  # a clone has no local 'feature'
        before = _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)
        with monkeypatch.context() as refusing:
            _refuse_checked_config_writes(refusing, True)  # the write that records the origin
            assert _make_gate(tmp_path, moved).sync()["success"] is False

        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX) == before

        switched = _make_gate(tmp_path, moved).sync()

        assert switched["success"] is True
        assert set(_read_refs(gate._gate_path, _SNAPSHOT_PREFIX)) == {"master", "feature/x"}
        (op,) = switched["pending"]
        assert op["branch"] == "feature" and op["reason"] == "upstream_delete"

    def test_failed_switch_leaves_no_history_for_the_former_upstream(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A gate-only branch stays gate-only when the operator returns to the former URL."""
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _agent_push(tmp_path, gate._gate_path, "feat/x")
        moved = tmp_path / "moved.git"  # holds the gate's own branch tips
        subprocess.run(
            ["git", "clone", "-q", "--bare", str(gate._gate_path), str(moved)],
            check=True,
            capture_output=True,
        )
        before = _read_refs(gate._gate_path, _SNAPSHOT_PREFIX)
        with monkeypatch.context() as refusing:
            _refuse_checked_config_writes(refusing, True)  # the write that records the origin
            assert _make_gate(tmp_path, moved).sync()["success"] is False

        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX) == before

        returned = gate.sync()

        assert returned["success"] is True and returned["pending"] == []
        assert returned["gate_only_branches"] == ["feat/x"]

    def test_failed_switch_keeps_the_attic_as_it_was(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pending rewrite stays lossless when a switch to an upstream that agrees with the gate fails."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "checkout", "-q", "-b", "dev")
        _commit(upstream, "dev.txt", "d1\n")
        _git(upstream, "checkout", "-q", "master")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "checkout", "-q", "dev")
        _git(upstream, "commit", "--amend", "-m", "rewritten")
        _git(upstream, "checkout", "-q", "master")
        assert [op["lossless"] for op in gate.sync()["pending"]] == [True]
        moved = tmp_path / "moved.git"  # agrees with the gate on 'dev'
        subprocess.run(
            ["git", "clone", "-q", "--bare", str(gate._gate_path), str(moved)],
            check=True,
            capture_output=True,
        )
        before = _read_refs(gate._gate_path, _ATTIC_PREFIX)
        with monkeypatch.context() as refusing:
            _refuse_checked_config_writes(refusing, True)  # the write that records the origin
            assert _make_gate(tmp_path, moved).sync()["success"] is False

        assert _read_refs(gate._gate_path, _ATTIC_PREFIX) == before
        (op,) = gate.pending_ops()
        assert op["branch"] == "dev" and op["lossless"] is True

    def test_switch_to_an_empty_upstream_is_finished_by_a_selective_sync(
        self, tmp_path: Path
    ) -> None:
        """A recorded switch whose snapshot did not move makes the next sync fetch in full."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        _make_gate(tmp_path, upstream).sync()
        moved = tmp_path / "moved.git"
        subprocess.run(["git", "init", "-q", "--bare", str(moved)], check=True)
        gate = _make_gate(tmp_path, moved)
        stale_lock = gate._gate_path / _SNAPSHOT_PREFIX / "feature.lock"
        stale_lock.touch()  # git cannot remove the snapshot entries

        assert gate.sync()["success"] is False
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(moved)

        stale_lock.unlink()
        retried = gate.sync(branches=["master"])

        assert retried["success"] is True
        assert _read_refs(gate._gate_path, _SNAPSHOT_PREFIX) == {}
        assert {op["branch"] for op in gate.pending_ops()} == {"master", "feature"}

    @pytest.mark.parametrize("synced_before_the_key", [False, True])
    def test_unsettled_switch_offers_and_applies_nothing(
        self, tmp_path: Path, synced_before_the_key: bool
    ) -> None:
        """No proposal of the former upstream stands between the recording and the move.

        A gate last synced before ``terok.snapshotOrigin`` existed keeps its
        proposals until a switch starts.
        """
        upstream = _make_upstream(tmp_path)
        _git(upstream, "checkout", "-q", "-b", "dev")
        _commit(upstream, "dev.txt", "d1\n")
        _git(upstream, "checkout", "-q", "master")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "checkout", "-q", "dev")
        _git(upstream, "commit", "--amend", "-m", "rewritten")
        _git(upstream, "checkout", "-q", "master")
        stale = gate.sync()["pending"]
        assert [op["kind"] for op in stale] == ["force_update"]
        if synced_before_the_key:
            _git(gate._gate_path, "config", "--unset", _SNAPSHOT_ORIGIN_KEY)
        assert gate.pending_ops() == stale
        moved = tmp_path / "moved.git"  # agrees with the gate on 'dev'
        subprocess.run(
            ["git", "clone", "-q", "--bare", str(gate._gate_path), str(moved)],
            check=True,
            capture_output=True,
        )
        switched = _make_gate(tmp_path, moved)
        stale_lock = gate._gate_path / _SNAPSHOT_PREFIX / "dev.lock"
        stale_lock.touch()  # the snapshot cannot move to the new upstream's 'dev'

        assert switched.sync()["success"] is False
        assert _git(gate._gate_path, "config", "remote.origin.url") == str(moved)
        assert switched.pending_ops() == []
        refused = switched.apply_pending_ops(stale)
        assert refused["success"] is False and refused["applied"] == []

        stale_lock.unlink()

        assert switched.sync()["success"] is True
        assert switched.pending_ops() == []

    def test_unchanged_url_is_left_alone(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()

        assert gate.sync()["notes"] == []

    def test_second_origin_url_is_replaced_by_the_configured_one(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(gate._gate_path, "config", "--add", "remote.origin.url", str(tmp_path / "elsewhere"))

        result = gate.sync()

        assert result["success"] is True
        assert _git(gate._gate_path, "config", "--get-all", "remote.origin.url") == str(upstream)

    @pytest.mark.parametrize("name", ["upstream", "up:stream"])
    def test_relative_local_path_keeps_resolving(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """The origin holds a relative path in absolute form, as the first clone stored it."""
        upstream = _make_upstream(tmp_path).rename(tmp_path / name)
        monkeypatch.chdir(tmp_path)
        gate = GitGate(
            scope="proj", gate_path=tmp_path / "gate" / "proj.git", upstream_url=f"./{name}"
        )
        gate.sync()
        tip = _commit(upstream, "file.txt", "v2\n")

        result = gate.sync()

        assert result["success"] is True and result["notes"] == []
        assert _heads(gate._gate_path)["master"] == tip


def _another_operation_would_wait(gate: GitGate) -> bool:
    """Return whether the gate's lock is held right now, as a second operation sees it."""
    with gate._lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


class TestOverlappingSyncs:
    """One operation that changes the gate runs at a time."""

    def test_sync_holds_the_gate_lock_until_it_is_done(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream, clone_cache_base=tmp_path / "cache")

        phases = ("_sync_from_upstream", "_align_gate_head", "_refresh_clone_cache")
        locked: list[str] = []

        def watch(phase: str) -> None:
            real = getattr(GitGate, phase)

            def watched(self: GitGate, *args: object, **kwargs: object) -> object:
                if _another_operation_would_wait(gate):
                    locked.append(phase)
                return real(self, *args, **kwargs)

            monkeypatch.setattr(GitGate, phase, watched)

        for phase in phases:
            watch(phase)

        assert gate.sync()["success"] is True
        assert locked == list(phases)
        assert _another_operation_would_wait(gate) is False

    @pytest.mark.parametrize("operation", ["apply", "restore", "delete", "prune"])
    def test_every_ref_change_happens_under_the_gate_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
    ) -> None:
        """Confirmed ops and backup upkeep change refs only while they hold the lock."""
        upstream = _make_upstream(tmp_path)
        _git(upstream, "branch", "feature")
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-D", "feature")
        (op,) = gate.sync()["pending"]
        backup = "" if operation == "apply" else gate.apply_pending_ops([op])["backups"]["feature"]
        expired = f"{_BACKUP_PREFIX}feature/20200101T000000Z-{op['gate_sha'][:12]}"
        _git(gate._gate_path, "update-ref", expired, op["gate_sha"])
        run = {
            "apply": lambda: gate.apply_pending_ops([op])["success"],
            "restore": lambda: gate.restore_backup(backup)["error"] is None,
            "delete": lambda: gate.delete_backup(backup) is None,
            "prune": lambda: gate.prune_backups(older_than_days=1) == [expired],
        }[operation]
        real_git = mirror._git
        locked: list[bool] = []

        def watched(cwd: Path, *args: str, **kwargs: object) -> subprocess.CompletedProcess[str]:
            if args[0] == "update-ref":
                locked.append(_another_operation_would_wait(gate))
            return real_git(cwd, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(mirror, "_git", watched)

        assert run() is True
        assert locked
        assert all(locked)
        assert _another_operation_would_wait(gate) is False


class TestHiddenNamespace:
    """Containers can neither see nor write the terok-private refs."""

    def test_push_to_snapshot_namespace_is_rejected(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        work = tmp_path / "work"
        subprocess.run(
            ["git", "clone", "-q", str(gate._gate_path), str(work)],
            check=True,
            capture_output=True,
        )
        push = subprocess.run(
            ["git", "-C", str(work), "push", "origin", f"master:{_SNAPSHOT_PREFIX}master"],
            capture_output=True,
            text=True,
        )
        assert push.returncode != 0
        assert "hidden ref" in push.stderr

    def test_terok_refs_are_not_advertised(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        listed = subprocess.run(
            ["git", "ls-remote", str(gate._gate_path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert "refs/terok" not in listed
        assert "refs/heads/master" in listed


class TestHeadAlignment:
    """The gate's HEAD follows upstream's default branch without destruction."""

    def test_rename_repoints_head_and_keeps_old_branch(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-m", "master", "trunk")

        result = gate.sync()

        assert result["success"] is True
        assert _git(gate._gate_path, "symbolic-ref", "HEAD") == "refs/heads/trunk"
        # the old default is a pending delete like any other branch
        (op,) = result["pending"]
        assert op["branch"] == "master" and op["lossless"] is True
        assert "master" in _heads(gate._gate_path)

    def test_head_stays_healthy_after_approving_old_default_delete(self, tmp_path: Path) -> None:
        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()
        _git(upstream, "branch", "-m", "master", "trunk")
        (op,) = gate.sync()["pending"]

        assert gate.apply_pending_ops([op])["success"] is True

        assert _git(gate._gate_path, "symbolic-ref", "HEAD") == "refs/heads/trunk"
        assert "master" not in _heads(gate._gate_path)

    def test_healthy_head_kept_until_new_default_lands(self, tmp_path: Path) -> None:
        """A valid HEAD is not swapped for a default the gate doesn't have yet."""
        from unittest.mock import patch

        upstream = _make_upstream(tmp_path)
        gate = _make_gate(tmp_path, upstream)
        gate.sync()

        with patch(
            "terok_sandbox.gate.mirror._query_upstream_head_ref",
            return_value="refs/heads/ghost",
        ):
            assert gate._align_gate_head(env={}) is None

        assert _git(gate._gate_path, "symbolic-ref", "HEAD") == "refs/heads/master"

    def test_empty_upstream_syncs_cleanly(self, tmp_path: Path) -> None:
        upstream = tmp_path / "empty-upstream"
        subprocess.run(
            ["git", "init", "--bare", "-b", "master", str(upstream)],
            check=True,
            capture_output=True,
        )
        gate = _make_gate(tmp_path, upstream)

        for _ in range(2):
            result = gate.sync()
            assert result["success"] is True
            assert result["applied"] == [] and result["pending"] == []
