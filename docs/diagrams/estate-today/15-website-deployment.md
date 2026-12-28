---
id: ET-15
title: How the DreamLab website and forum are deployed
area: estate-today
aliases:
  ES-16.7: ET-15.1
  DW-13.3: ET-15.5
  DW-13.1: ET-15.5
  DW-12.2: ET-15.5
  DW-12.1: ET-15.5
  DW-10.2: ET-15.5
  DW-10.1: ET-15.5
  DW-08.1: ET-15.4
  DW-07.5: ET-15.4
  DW-07.3: ET-15.4
  DW-06.7: ET-15.2
  DW-06.6: ET-15.2
  DW-05.9: ET-15.1
  DW-05.4: ET-15.3
  DW-05.3: ET-15.3
  DW-05.1: ET-15.1
  DW-03.14: ET-15.1
  DW-03.13: ET-15.1
  DW-03.10: ET-15.1
  DW-03.8: ET-15.1
  DW-03.4: ET-15.2
  DW-03.3: ET-15.2
  DW-01.6: ET-15.1
governing:
  - docs/engineering/gates.md
adrs: []
sources:
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../dreamlab-ai-website/forum-config/src/deploy_config.rs
  - ../dreamlab-ai-website/forum-config/deploy/relay-worker.wrangler.toml
  - ../dreamlab-ai-website/docs/IDENTITY-zones.md
  - ../dreamlab-ai-website/forum-config/README.md
  - ../dreamlab-ai-website/.github/workflows/kit-pin-guard.yml
  - ../dreamlab-ai-website/scripts/check-kit-crate-parity.mjs
  - ../dreamlab-ai-website/scripts/backup/forum-backup.sh
  - ../dreamlab-ai-website/scripts/seo-watch/run.mjs
  - ../dreamlab-ai-website/scripts/seed/provision-junkiejarvis-relay.mjs
  - ../dreamlab-ai-website/docs/deployment/README.md
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs
  - ../dreamlab-ai-website/forum-config/dreamlab.toml
verified_commit: {visionflow: 37c338a, dreamlab-ai-website: 275c02bf, nostr-rust-forum: 6ca6ce7b}
---

These panels replace older website panels that said the relay was deployed by hand and that operator scripts defaulted to Agentbox paths. They describe the default branch.

## ET-15.1 Workers are deployed on request, the relay separately

Replaces DW-01.6, DW-03.10, DW-03.14, DW-05.9, ES-16.7.

```mermaid
flowchart TD
    D["Manual dispatch,<br/>default branch only"] --> G["Test gate"]
    G --> T{"target"}
    T -->|"workers, the default"| W["Auth, pod and link-preview workers"]
    T -->|"relay"| R["Relay worker"]
    T -->|"all"| W
    T -->|"all"| R
    W --> S1{"Required auth secrets<br/>present by name?"}
    R --> S2{"VAPID_PRIVATE_KEY and<br/>TYPESAFE_API_KEY present?"}
    S1 -->|"yes"| H1["Deploy, then probe<br/>three /health addresses"]
    S2 -->|"yes"| H2["Deploy, then probe<br/>its own /health"]
    S1 -->|"no"| X["Stop"]
    S2 -->|"no"| X
```

The check reads secret names, never values.

| Element | Where | Symbol |
|---|---|---|
| Jobs | `dreamlab-ai-website:.github/workflows/workers-deploy.yml` | `deploy-relay`, `health-check`, `target` |
| Secret lists | `dreamlab-ai-website:forum-config/src/deploy_config.rs` | `REQUIRED_AUTH_SECRETS`, `REQUIRED_RELAY_SECRETS` |
| Relay overlay | `dreamlab-ai-website:forum-config/deploy/relay-worker.wrangler.toml` | `workers-deploy.yml` |

## ET-15.2 Administrators and zones, as the records now state them

Replaces DW-03.3, DW-06.6, DW-06.7.

```mermaid
flowchart LR
    AD["One static administrator key,<br/>held by the operator"] --> FO["Forum administration"]
    VC["VisionClaw's server key"] -.->|"no longer an administrator"| FO
    Z1["zone1, Welcome"] --> PL["Not encrypted"]
    ZO["Every other zone"] --> EN["Encrypted"]
    AG["Agents"] -->|"hold keys for zone4<br/>and chat-with-agents only"| EN
```

The split of the administrator key from VisionClaw's server key is recorded as done in the identity document. The runbook for it still reads as pending.

| Element | Where | Symbol |
|---|---|---|
| Roster and zones | `dreamlab-ai-website:docs/IDENTITY-zones.md` | `chat-with-agents`, `Admin & agent roster` |
| Trust domains | `dreamlab-ai-website:forum-config/README.md` | `Identity roster` |

## ET-15.3 The two pin checks do not check the same thing

Replaces DW-05.3, DW-05.4.

```mermaid
flowchart LR
    KIT["KIT_REF, one forum commit"] --> A["Pin check: every file<br/>names the same commit"]
    KIT --> B["Crate parity: published crates equal<br/>the source at that commit"]
    A --> CI["CI and the deploy gate"]
    A --> GU["kit-pin-guard"]
    B --> GU
    B -.->|"not part of the deploy gate"| CI
```

By reading, the parity job would fail today, because the pinned commit changes a crate without a new version. It has not been run here.

| Element | Where | Symbol |
|---|---|---|
| Parity job | `dreamlab-ai-website:.github/workflows/kit-pin-guard.yml` | `kit-crate-parity` |
| Its script | `dreamlab-ai-website:scripts/check-kit-crate-parity.mjs` | `parity` |

## ET-15.4 Operator jobs have no default home

Replaces DW-07.3, DW-07.5, DW-08.1.

```mermaid
flowchart TD
    B["Forum backup"] --> Q{"Its location settings given?"}
    S["Search-traffic watch"] --> Q
    I["Inbox watch"] --> Q
    P["Relay account provisioning"] --> Q
    Q -->|"no"| E["Exits with an error"]
    Q -->|"yes"| RUN["Runs"]
    H["LIMIT: the shipped crontabs still point at<br/>directories left by Agentbox. Their future<br/>home is recorded as undecided"] -.-> Q
    classDef limit fill:#fcf8e3,stroke:#8a6d3b,color:#1b1b1b
    class H limit
```

About a dozen older probe and seed scripts still have an Agentbox file path written into them.

| Element | Where | Symbol |
|---|---|---|
| Backup | `dreamlab-ai-website:scripts/backup/forum-backup.sh` | `FORUM_BACKUP_ENV`, `FORUM_BACKUP_LOCK` |
| Search watch | `dreamlab-ai-website:scripts/seo-watch/run.mjs` | `SEO_WATCH_STATE_DIR` |
| Provisioning | `dreamlab-ai-website:scripts/seed/provision-junkiejarvis-relay.mjs` | `AGENTBOX_ENV` |
| Undecided home | `dreamlab-ai-website:docs/deployment/README.md` | `Operator-host jobs` |

## ET-15.5 The poker house seat

Replaces DW-10.2, DW-12.2, DW-13.3.

```mermaid
flowchart LR
    CL["Paid claim"] --> H{"Table id and transaction id<br/>both 64 hex characters?"}
    H -->|"no"| IG["Ignored"]
    H -->|"yes"| RC["Recorded, a repeat does not<br/>restart the grace period"]
    HS["House seat: ran inside Agentbox"] -.->|"new home undecided"| ND["Not known to be running"]
```

The check is on the forum's default branch. The website still pins an older forum commit, so it takes effect when that pin moves.

| Element | Where | Symbol |
|---|---|---|
| Check | `nostr-rust-forum:crates/nostr-bbs-poker-citizen/src/table.rs` | `is_hex64`, `a_claim_with_a_non_hex_txid_is_ignored` |
| House seat | `dreamlab-ai-website:forum-config/dreamlab.toml` | `[poker]` |
