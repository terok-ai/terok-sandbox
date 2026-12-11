<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://terok-ai.github.io/terok/terok-logo-w.svg">
    <img src="https://terok-ai.github.io/terok/terok-logo-b.svg" alt="terok-sandbox" width="120">
  </picture>
</p>

# terok-sandbox

[![PyPI](https://img.shields.io/pypi/v/terok-sandbox)](https://pypi.org/project/terok-sandbox/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![REUSE status](https://api.reuse.software/badge/github.com/terok-ai/terok-sandbox)](https://api.reuse.software/info/github.com/terok-ai/terok-sandbox)
[![Quality Gate Status](https://sonarcloud.io/api/project_badges/measure?project=terok-ai_terok-sandbox&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=terok-ai_terok-sandbox)

The hardened-Podman runtime — terok-sandbox launches per-task containers with a credential vault,
a gated git server, and an egress firewall.

<p align="center">
  <img src="https://terok-ai.github.io/terok/img/architecture.svg" alt="terok ecosystem — terok-sandbox sits between the per-task launcher and the firewall it installs">
</p>

## What it provides

- **Hardened container lifecycle** — rootless Podman containers.
- **Credential vault** — long-lived secrets stay in an encrypted database on the host.
  The container receives short-lived phantom tokens and never sees the real credentials.
- **Per-task git gate** — a token-authenticated HTTP mirror of an arbitrary
  upstream *git* repository. Tasks clone from the gate, and push to it when
  the operator reviews their work before publishing it upstream. The gate
  itself never pushes to upstream, and it is no network barrier: a task
  that holds credentials for the upstream can still reach it.
- **Shield firewall** — installs the [terok-shield](https://github.com/terok-ai/terok-shield) OCI hooks at setup time and drives the firewall at runtime.
- **Clearance in-supervisor** — each container's supervisor hosts the
  [terok-clearance](https://github.com/terok-ai/terok-clearance) hub, verdict server, and desktop notifier, so the operator can authorise blocked outbound connections live.
  `services.clearance: mute` starts each task with those prompts silenced, and `off` leaves the clearance arm out entirely; either way the shield still refuses every blocked connection, and records the refused destinations in its audit log while `shield.audit` is on (the default).
  A change applies at the next start of the task: create, recreate, or a terok restart.
- **Setup as one call** — idempotent `terok-sandbox setup` installs the shield +
  supervisor OCI hooks and provisions the encrypted credentials DB;
  `terok-sandbox uninstall` reverses it.

## Where it sits in the stack

terok-sandbox is the boundary layer.  Above it, single-task callers
([terok-executor](https://github.com/terok-ai/terok-executor)) and
multi-task orchestrators
([terok](https://github.com/terok-ai/terok)) treat the sandbox as a
black-box "give me a hardened container."  Below it, it composes
[terok-shield](https://github.com/terok-ai/terok-shield) for egress
filtering and [terok-clearance](https://github.com/terok-ai/terok-clearance)
for the operator-in-the-loop verdict path.

## Public API

```python
from terok_sandbox import (
    # Lifecycle
    Sandbox,
    SandboxConfig,
    RunSpec,
    VolumeSpec,
    Sharing,
    # Runtime backends
    PodmanRuntime,
    KrunRuntime,
    NullRuntime,
    ContainerRuntime,
    # Vault + credentials
    CredentialDB,
    SSHManager,
    NoPassphraseError,
    WrongPassphraseError,
    # Gate
    GateServer,
    GitGate,
    mint_gate_token,
    # Shield adapter
    ShieldManager,
    ShieldHooks,
    check_environment,
    # Per-container wiring / setup state
    write_sidecar,
    remove_container_state,
    sandbox_uninstall,
    check_setup,
)
```

The full export list lives in
[`src/terok_sandbox/__init__.py`](src/terok_sandbox/__init__.py).

## CLI

| Command | Purpose |
|---------|---------|
| `terok-sandbox setup` | Install shield + supervisor OCI hooks, provision the credentials DB; idempotent |
| `terok-sandbox uninstall` | Reverse of setup |
| `terok-sandbox prepare` / `run` / `cleanup` | Wire a user-owned container into the sandbox services |
| `terok-sandbox doctor` | Run host-side sandbox health checks |
| `terok-sandbox vault …` | Vault status / unlock / lock / passphrase-tier management |
| `terok-sandbox gate …` | Git gate inspection (`gate path <project>`) |
| `terok-sandbox shield …` | Shield hooks install / status / direct control |
| `terok-sandbox ssh …` | Per-scope SSH key management in the credentials DB |
| `terok-sandbox credentials encrypt-db` | Encrypt (migrate) a plaintext credentials DB |

### SSH keys

```bash
terok-sandbox ssh add myscope
terok-sandbox ssh add myscope -c gitlab-deploy
terok-sandbox ssh list --scope myscope
terok-sandbox ssh pub myscope
terok-sandbox ssh default myscope 2
terok-sandbox ssh pub myscope --key-id 2
```

`ssh add` always creates another key. Without `-c` / `--comment`, its name is
the next unused `myscope-N`; an interactive terminal prompts to accept or
override that suggestion. Imports preserve their original comment unless
`-c` / `--comment` overrides it.

The first assigned key becomes the scope's default. Adding or renaming keys
does not change it. `ssh list` marks the default with `*`; `ssh default`
selects another assigned key to offer first through the SSH agent socket.
`ssh pub` prints every assigned public key, one per line with the default
first, or just the key selected by `--key-id`. `ssh add --force` replaces
the scope's existing keys with a fresh default.

### Host applications sharing the vault

Editable scopes beginning with `@` belong to external applications; `%` remains
reserved for sandbox infrastructure. Dots can name subscopes of either a project
or an application, but do not imply inheritance. Link existing keys without
copying their private material:

```bash
terok-sandbox ssh link @application --key-id 1
terok-sandbox ssh link @application.target --key-id 2
```

One foreground signer can serve several ordinary SSH-agent sockets:

```bash
terok-sandbox ssh serve \
  --listen "@application=$XDG_RUNTIME_DIR/application/default.sock" \
  --listen "@application.target=$XDG_RUNTIME_DIR/application/target.sock" \
  --fallback-scope @application
```

Every socket is owner-only (`0600`); the application must run as the same host
user. No phantom token or handshake bridge is needed. The signer shares one
vault connection and never sends private keys to clients. A target with assigned
keys uses only those keys; otherwise it uses the optional fallback scope. A
broken key, unavailable vault, or authentication failure never triggers fallback.
Removing the last target assignment restores the fallback. Without either set
of keys, no signing is available.

Run the foreground command under one application-owned systemd **user** unit,
not one unit per socket. Use `Type=notify` (readiness follows vault unlock and
all socket binds), `RuntimeDirectory=` with `RuntimeDirectoryMode=0700`, and
`Slice=terok-vault.slice` so emergency shutdown can discover host secret holders.
Use the normal vault unlock workflow before starting the unit; the signer never
prompts for a passphrase. SIGTERM/SIGINT close active clients, remove sockets and
release the DB. The host signer never takes over an existing socket, even one
that is not listening yet. Outside a systemd-managed runtime directory, remove
a stale socket after confirming its owner has stopped. Stop the service before
changing the vault passphrase.

Key assignment changes apply to the next agent request without restart. Listener
changes require restarting the single service. Already-authenticated remote SSH
connections are unaffected by key removal; close them in the consuming
application when immediate access revocation is intended.

## Requirements

- Linux with **Podman** (rootless, ≥ 5.6 recommended)
- **systemd ≥ 257** — optional; backs the `systemd-creds` vault passphrase tier (gate / vault / clearance run inside the per-container supervisor, no systemd units)
- **nftables** (`nft` binary) — provided by terok-shield's runtime
- **D-Bus** session bus — for the clearance notifier path; the system
  degrades gracefully when D-Bus is absent
- Python 3.12+

## Installation

```bash
pip install terok-sandbox
```

For most users this dependency is pulled in transitively by
`terok-executor` or `terok`.  Install it directly only when building
a custom orchestrator on top of the sandbox API.

## License

Apache-2.0 — see [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
