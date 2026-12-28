# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Sandbox errors a caller acts on report as API errors: a name, parameters, an exit code."""

from __future__ import annotations

from pathlib import Path

from terok_util import ApiError

from terok_sandbox import CredentialsConfigError, NoPassphraseError, ShieldSetupError

#: Exit status of the configuration and vault errors, as terok's CLI has always used.
_CONFIGURATION_EXIT = 2


def test_a_locked_vault_reports_as_vault_locked() -> None:
    error = NoPassphraseError("no SQLCipher passphrase available for vault.db")
    assert isinstance(error, ApiError)
    assert isinstance(error, RuntimeError)
    assert error.to_json() == {
        "error": "VaultLocked",
        "message": "no SQLCipher passphrase available for vault.db",
        "parameters": {},
    }
    assert error.exit_code == _CONFIGURATION_EXIT


def test_a_credentials_configuration_error_names_its_files(tmp_path: Path) -> None:
    error = CredentialsConfigError((tmp_path / "config.yml",))
    assert error.error_name == "CredentialsConfig"
    assert error.parameters == {"config_paths": [str(tmp_path / "config.yml")]}
    assert error.exit_code == _CONFIGURATION_EXIT


def test_a_shield_setup_failure_names_the_container() -> None:
    error = ShieldSetupError("proj-cli-abc", OSError("nft missing"))
    assert error.error_name == "ShieldSetup"
    assert error.parameters == {"container": "proj-cli-abc"}
    assert error.exit_code == _CONFIGURATION_EXIT
    assert "Refusing to launch with unfiltered egress." in str(error)
