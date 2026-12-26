# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Tests for token broker: refresh-loop error handling, ``_TokenDB`` chain logging,
edge cases in handler + OAuth refresh.

The standalone-daemon entry point (``main()`` + ``_run_multi``) was
removed in the per-container-supervisor refactor (May 2026); the
remaining tests cover the embeddable pieces (`_TokenDB`, `_handle_request`,
`_refresh_loop`, `_do_oauth_refresh`) that the supervisor mounts via
[`VaultProxy`][terok_sandbox.vault.daemon.token_broker.VaultProxy].
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from terok_sandbox.vault.context import BrokerContext
from terok_sandbox.vault.daemon.token_broker import (
    _KEY_LOCK_DIR,  # noqa: PLC2701
    _KEY_OAUTH_CLIENT,
    _KEY_PROXY_CLIENT,
    _KEY_REFRESH_TASK,  # noqa: PLC2701
    _KEY_ROUTES,  # noqa: PLC2701
    _KEY_TOKEN_DB,  # noqa: PLC2701
    _build_app,  # noqa: PLC2701
    _do_oauth_refresh,  # noqa: PLC2701
    _refresh_all,  # noqa: PLC2701
    _refresh_loop,  # noqa: PLC2701
    _TokenDB,  # noqa: PLC2701
)
from terok_sandbox.vault.store.db import CredentialDB

# ---------------------------------------------------------------------------
# _TokenDB.__del__ exception swallow
# ---------------------------------------------------------------------------


class TestTokenDBDel:
    """The destructor must never propagate exceptions."""

    def test_del_swallows_close_error(self, tmp_path: Path) -> None:
        db_path = tmp_path / "creds.db"
        CredentialDB(db_path, passphrase="test").close()
        db = _TokenDB(str(db_path))
        # sqlite3.Connection.close is read-only — swap the whole _conn
        # for a stand-in whose close() raises.
        bad = MagicMock()
        bad.close.side_effect = RuntimeError("boom")
        db._conn = bad  # noqa: SLF001
        db.__del__()  # must not raise


# ---------------------------------------------------------------------------
# _do_oauth_refresh: client_secret + scope branches
# ---------------------------------------------------------------------------


class _FakeJsonResponse:
    """Minimal aiohttp-like response stand-in for OAuth refresh tests."""

    def __init__(self, *, status: int, payload: dict | None = None, text: str = "") -> None:
        self.status = status
        self._payload = payload or {}
        self._text = text

    async def __aenter__(self) -> _FakeJsonResponse:
        return self

    async def __aexit__(self, *_exc) -> None:
        return None

    async def json(self) -> dict:
        return self._payload

    async def text(self) -> str:
        return self._text


@pytest.mark.asyncio
class TestDoOAuthRefreshExtras:
    """Cover client_secret + scope inclusion and HTTP error branches."""

    async def test_includes_scope_and_client_secret_when_provided(self) -> None:
        captured: dict = {}

        def post(url, json=None, timeout=None):  # noqa: A002
            captured["url"] = url
            captured["json"] = json
            return _FakeJsonResponse(
                status=200,
                payload={"access_token": "new-tok", "expires_in": 3600},
            )

        session = MagicMock()
        session.post = post
        cred = {"refresh_token": "rt"}
        oauth_cfg = {
            "token_url": "https://oauth.example/token",
            "client_id": "cid",
            "client_secret": "csec",
            "scope": "read write",
        }
        new = await _do_oauth_refresh(session, "p", oauth_cfg, cred)
        assert new["access_token"] == "new-tok"
        assert captured["url"] == "https://oauth.example/token"
        # Both scope and client_secret were included in the payload
        assert captured["json"]["client_secret"] == "csec"
        assert captured["json"]["scope"] == "read write"

    async def test_non_200_response_raises(self) -> None:
        def post(url, json=None, timeout=None):  # noqa: A002
            return _FakeJsonResponse(status=400, text="bad request")

        session = MagicMock()
        session.post = post
        oauth_cfg = {"token_url": "u", "client_id": "c"}
        with pytest.raises(RuntimeError, match="status=400") as exc:
            await _do_oauth_refresh(session, "p", oauth_cfg, {"refresh_token": "rt"})
        # The body must NOT leak into the exception (could contain secrets).
        assert "bad request" not in str(exc.value)

    async def test_preserves_old_refresh_token_when_response_omits_it(self) -> None:
        def post(url, json=None, timeout=None):  # noqa: A002
            return _FakeJsonResponse(
                status=200,
                payload={"access_token": "new-tok"},  # no refresh_token in response
            )

        session = MagicMock()
        session.post = post
        cred = {"refresh_token": "old-rt", "extra": "preserved"}
        new = await _do_oauth_refresh(session, "p", {"token_url": "u", "client_id": "c"}, cred)
        assert new["refresh_token"] == "old-rt"
        # Pre-existing fields are preserved (spread of cred)
        assert new["extra"] == "preserved"


# ---------------------------------------------------------------------------
# _refresh_loop: errors are swallowed; cancellation propagates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRefreshLoop:
    """The refresh loop must never crash on errors but must respect cancellation."""

    async def test_cancellation_propagates(self, tmp_path: Path) -> None:
        # Build a minimal app with a short refresh interval; cancel after one iteration.
        app = web.Application()
        with patch(
            "terok_sandbox.vault.daemon.token_broker._refresh_all", side_effect=asyncio.sleep
        ):
            task = asyncio.create_task(_refresh_loop(app))
            await asyncio.sleep(0.01)  # let it start
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    async def test_exception_in_refresh_does_not_crash_loop(self) -> None:
        """If _refresh_all raises, the loop logs and continues to the next sleep."""
        app = web.Application()
        # First call raises, then we cancel.
        call_count = {"n": 0}

        async def faulty(*_args, **_kwargs) -> None:
            call_count["n"] += 1
            raise RuntimeError("simulated failure")

        with (
            patch("terok_sandbox.vault.daemon.token_broker._refresh_all", side_effect=faulty),
            patch("terok_sandbox.vault.daemon.token_broker._REFRESH_INTERVAL", 0.01),
        ):
            task = asyncio.create_task(_refresh_loop(app))
            await asyncio.sleep(0.05)  # a few iterations should attempt
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert call_count["n"] >= 1  # we kept trying despite the exception


class TestRefreshAll:
    """``_refresh_all`` iterates refreshable rows under a cross-supervisor lock."""

    def _app_with(self, *, cred: dict, fresh: dict, tmp_path: Path) -> web.Application:
        """Build a minimal app whose DB + routes drive one refreshable row."""
        token_db = MagicMock()
        token_db.list_refreshable.return_value = [("default", "claude", cred)]
        token_db.load_credential.return_value = fresh
        routes = MagicMock()
        routes.get.return_value = {"oauth_refresh": {"url": "https://example/token"}}
        app = web.Application()
        app[_KEY_TOKEN_DB] = token_db
        app[_KEY_ROUTES] = routes
        app[_KEY_OAUTH_CLIENT] = MagicMock()
        app[_KEY_LOCK_DIR] = tmp_path / "locks"
        return app

    async def test_skips_when_peer_already_refreshed(self, tmp_path: Path) -> None:
        """Re-reading the row inside the lock shows a still-valid token (a
        peer supervisor refreshed it) ⇒ skip without calling the endpoint."""
        import time

        # Stale on the first read (forces lock acquisition) but fresh on the
        # in-lock re-read, so the refresh is skipped.
        cred = {"expires_at": time.time() - 100}
        fresh = {"expires_at": time.time() + 100_000}
        app = self._app_with(cred=cred, fresh=fresh, tmp_path=tmp_path)

        with patch("terok_sandbox.vault.daemon.token_broker._do_oauth_refresh") as do_refresh:
            await _refresh_all(app)

        do_refresh.assert_not_called()
        app[_KEY_TOKEN_DB].update_credential.assert_not_called()

    async def test_logs_and_continues_when_refresh_raises(self, tmp_path: Path) -> None:
        """A failed ``_do_oauth_refresh`` is logged and swallowed — the
        lock is still released and the loop is not aborted."""
        import time

        cred = {"expires_at": time.time() - 100}
        fresh = {"expires_at": time.time() - 100}  # still stale in-lock → attempt refresh
        app = self._app_with(cred=cred, fresh=fresh, tmp_path=tmp_path)

        with patch(
            "terok_sandbox.vault.daemon.token_broker._do_oauth_refresh",
            side_effect=RuntimeError("token endpoint 500"),
        ):
            await _refresh_all(app)  # must not raise

        # The endpoint was attempted but the row was never updated.
        app[_KEY_TOKEN_DB].update_credential.assert_not_called()


# ---------------------------------------------------------------------------
# _TokenDB: passphrase-chain logging on construction
# ---------------------------------------------------------------------------


class TestTokenDBPassphraseChainLogging:
    """``_TokenDB.__init__`` logs the resolved tier and bails on an empty chain."""

    def test_logs_resolved_passphrase_tier(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """_TokenDB emits the resolved tier name once the DB opens.

        Single chain walk per startup: the source-aware resolve happens
        inside ``_TokenDB.__init__`` and the connection is built from
        its result, so a slow ``passphrase_command`` helper isn't
        spawned a second time just to log its name.
        """
        import logging

        from terok_sandbox.vault.daemon.token_broker import _TokenDB
        from terok_sandbox.vault.store.db import CredentialDB

        passphrase = "tok-db-pw"
        db_path = tmp_path / "creds.db"
        CredentialDB(db_path, passphrase=passphrase).close()

        caplog.set_level(logging.INFO, logger="terok-vault")
        with patch(
            "terok_sandbox.vault.store.encryption.resolve_passphrase_with_source",
            lambda **_kw: (passphrase, "systemd-creds"),
        ):
            db = _TokenDB(str(db_path))
        try:
            assert any(
                "resolved via systemd-creds tier" in rec.getMessage() for rec in caplog.records
            )
        finally:
            db.close()

    def test_no_tier_resolved_raises_with_log(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An empty chain logs the no-tier line and then raises NoPassphraseError."""
        import logging

        from terok_sandbox.vault.daemon.token_broker import _TokenDB
        from terok_sandbox.vault.store.encryption import NoPassphraseError

        caplog.set_level(logging.INFO, logger="terok-vault")
        with patch(
            "terok_sandbox.vault.store.encryption.resolve_passphrase_with_source",
            lambda **_kw: (None, None),
        ):
            with pytest.raises(NoPassphraseError):
                _TokenDB(str(tmp_path / "absent.db"))
        assert any("no tier resolved" in rec.getMessage() for rec in caplog.records)


# ---------------------------------------------------------------------------
# _handle_request: API-key edge cases not covered elsewhere
# ---------------------------------------------------------------------------


def _populate_db_and_routes(
    tmp_path: Path,
    *,
    cred: dict,
    route: dict | None = None,
) -> tuple[Path, Path, str]:
    """Write a credentials DB + routes file and return (db_path, routes_path, phantom)."""
    db_path = tmp_path / "creds.db"
    db = CredentialDB(db_path, passphrase="test")
    db.store_credential("default", "myprovider", cred)
    phantom = db.create_token("myproj", "task-1", "default", "myprovider")
    db.close()

    routes_path = tmp_path / "routes.json"
    routes_path.write_text(
        json.dumps(
            {
                "myprovider": route
                or {"upstream": "https://upstream.example", "auth_header": "Authorization"}
            }
        )
    )
    return db_path, routes_path, phantom


@pytest.mark.needs_loopback  # drives an aiohttp handler over loopback; krun TSI refuses it
@pytest.mark.asyncio
class TestHandleRequestApiKeyEdges:
    """Cover dynamic auth_header and missing-token-field branches."""

    async def test_dynamic_auth_header_uses_x_api_key(self, tmp_path: Path) -> None:
        """auth_header = 'dynamic' for an API-key credential becomes 'x-api-key'."""
        db_path, routes_path, token = _populate_db_and_routes(
            tmp_path,
            cred={"type": "api_key", "key": "real-key"},
            route={"upstream": "http://localhost:1", "auth_header": "dynamic"},
        )
        app = _build_app(
            str(db_path),
            str(routes_path),
            broker_context=BrokerContext("myproj", "task-1", "default"),
        )
        # Replace the on-startup-created session with one that captures the request.
        captured: dict = {}

        class _Session:
            def request(self, method, url, *, headers, **_kwargs):
                captured["headers"] = headers

                # Return a context manager mimicking aiohttp's session.request().
                async def _aenter():
                    raise RuntimeError("forced — we only care about headers")

                class _Ctx:
                    async def __aenter__(self):
                        await _aenter()

                    async def __aexit__(self, *_exc):
                        return False

                return _Ctx()

            async def close(self) -> None:
                return None

        # Skip the on_startup handler so we can inject our fake session.
        app.on_startup.clear()
        app[_KEY_PROXY_CLIENT] = _Session()
        app[_KEY_REFRESH_TASK] = asyncio.create_task(asyncio.sleep(0))

        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/path", headers={"Authorization": f"Bearer {token}"})
            # The forced exception is caught and returns 502
            assert resp.status == 502
        # Verify dynamic resolution → x-api-key
        assert captured["headers"].get("x-api-key") == "real-key"
        assert "Authorization" not in captured["headers"]

    async def test_google_api_key_header_swaps_the_phantom(self, tmp_path: Path) -> None:
        """Google's clients send the (phantom) key in ``x-goog-api-key``; the real one replaces it."""
        db_path, routes_path, token = _populate_db_and_routes(
            tmp_path,
            cred={"type": "api_key", "key": "real-key"},
            route={
                "upstream": "http://localhost:1",
                "auth_header": "x-goog-api-key",
                "auth_prefix": "",
            },
        )
        app = _build_app(
            str(db_path),
            str(routes_path),
            broker_context=BrokerContext("myproj", "task-1", "default"),
        )
        captured: dict = {}

        class _Session:
            def request(self, method, url, *, headers, **_kwargs):
                captured["headers"] = headers

                class _Ctx:
                    async def __aenter__(self):
                        raise RuntimeError("forced — we only care about headers")

                    async def __aexit__(self, *_exc):
                        return False

                return _Ctx()

            async def close(self) -> None:
                return None

        app.on_startup.clear()
        app[_KEY_PROXY_CLIENT] = _Session()
        app[_KEY_REFRESH_TASK] = asyncio.create_task(asyncio.sleep(0))

        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/v1beta/models", headers={"X-Goog-Api-Key": token})
            assert resp.status == 502
        auth = [(k, v) for k, v in captured["headers"].items() if k.lower() == "x-goog-api-key"]
        assert auth == [("x-goog-api-key", "real-key")]

    async def test_api_key_missing_token_field_returns_502(self, tmp_path: Path) -> None:
        """API-key credential with neither 'token' nor 'key' → 502."""
        db_path, routes_path, token = _populate_db_and_routes(
            tmp_path, cred={"type": "api_key", "irrelevant": "x"}
        )
        app = _build_app(
            str(db_path),
            str(routes_path),
            broker_context=BrokerContext("myproj", "task-1", "default"),
        )
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/p", headers={"Authorization": f"Bearer {token}"})
            assert resp.status == 502
            text = await resp.text()
            assert "misconfigured" in text.lower()

    async def test_oauth_credential_missing_access_token_returns_502(self, tmp_path: Path) -> None:
        """OAuth credential without access_token → 502."""
        db_path, routes_path, token = _populate_db_and_routes(
            tmp_path, cred={"type": "oauth", "refresh_token": "r"}
        )
        app = _build_app(
            str(db_path),
            str(routes_path),
            broker_context=BrokerContext("myproj", "task-1", "default"),
        )
        async with TestClient(TestServer(app)) as client:
            resp = await client.get("/p", headers={"Authorization": f"Bearer {token}"})
            assert resp.status == 502


class TestClassifyUpstreamFailure:
    """The 502 body names the failure class the agent cannot otherwise see."""

    @staticmethod
    def _classify(exc: BaseException) -> tuple[str, str]:
        from terok_sandbox.vault.daemon.token_broker import _classify_upstream_failure

        return _classify_upstream_failure(exc)

    def test_dns_failure(self) -> None:
        import aiohttp

        exc = aiohttp.ClientConnectorDNSError(mock.Mock(), OSError("no host"))
        assert self._classify(exc) == (":dns", ": name resolution")

    def test_certificate_failure(self) -> None:
        import ssl

        import aiohttp

        exc = aiohttp.ClientConnectorCertificateError(
            mock.Mock(), ssl.SSLCertVerificationError("bad chain")
        )
        assert self._classify(exc) == (":tls", ": TLS verification")

    def test_timeout(self) -> None:
        assert self._classify(TimeoutError()) == (":timeout", ": timeout")

    def test_connection_refused_carries_the_os_strerror(self) -> None:
        import errno
        import os

        import aiohttp

        os_error = OSError(errno.ECONNREFUSED, os.strerror(errno.ECONNREFUSED))
        exc = aiohttp.ClientConnectorError(mock.Mock(), os_error)
        tag, cause = self._classify(exc)
        assert tag == ":connect"
        assert "refused" in cause.lower()

    def test_unrecognized_exception_keeps_the_bare_text(self) -> None:
        assert self._classify(RuntimeError("boom")) == ("", "")
