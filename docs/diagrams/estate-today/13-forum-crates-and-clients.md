---
id: ET-13
title: The forum's crates, client session checks, and gates without Agentbox
area: estate-today
aliases:
  NF-32.4: ET-13.4
  NF-21.2: ET-13.3
  NF-19.9: ET-13.2
  NF-19.7: ET-13.2
  NF-19.4: ET-13.2
  NF-19.1: ET-13.2
  NF-12.12: ET-13.1
  NF-12.11: ET-13.1
  NF-12.3: ET-13.3
  NF-12.1: ET-13.1
  NF-11.10: ET-13.5
  NF-10.15: ET-13.4
  NF-10.7: ET-13.3
  NF-10.1: ET-13.1
  NF-09.3: ET-13.3
  NF-09.1: ET-13.3
  NF-07.4: ET-13.4
  NF-06.21: ET-13.5
  NF-04.8: ET-13.4
  NF-01.7: ET-13.1
  NF-01.6: ET-13.4
  NF-01.4: ET-13.1
  NF-01.1: ET-13.1
governing:
  - docs/architecture/compatibility-matrix.md
adrs: []
sources:
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-sealed-original/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip07.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs
  - ../nostr-rust-forum/scripts/identity-vector-parity.mjs
  - ../nostr-rust-forum/.github/workflows/ci.yml
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/docs/consumer-surface-map.md
  - ../nostr-rust-forum/docs/security/known-findings.md
  - ../nostr-rust-forum/contracts/governance/v1/README.md
  - ../nostr-rust-forum/docs/adr/ADR-2024-escalation-panels-are-bound-to-agents-by-the-operator.md
verified_commit: {visionflow: 37c338a, nostr-rust-forum: 6ca6ce7b}
---

These panels replace older forum panels on versions, the client's sign-in checks, and a continuous-integration job that needed the Agentbox repository.

## ET-13.1 Published and private crates

Replaces NF-01.4, NF-01.7, NF-10.1, NF-12.1, NF-12.12.

```mermaid
flowchart LR
    subgraph PUB["Published crates, 1.0.0-beta.24 prepared, beta.23 released"]
        CO["nostr-bbs-core"]
        CF["nostr-bbs-config"]
        ME["nostr-bbs-mesh"]
        RL["nostr-bbs-rate-limit"]
    end
    SE["nostr-bbs-sealed-original<br/>never published"]
    SE --> RW["relay worker"]
    SE --> CC["client core"]
    SE --> FC["forum client and BBS client"]
    SE --> ZT["zone migrate and search build"]
    SP["solid-pod-rs 0.5.0-alpha.27"] --> PW["pod worker"]
```

The workspace has 28 crates. The sealed envelope used to sit in the published core crate; it is project-specific, so it now sits in a private one.

| Element | Where | Symbol |
|---|---|---|
| Workspace and versions | `nostr-rust-forum:Cargo.toml` | `nostr-bbs-sealed-original`, `1.0.0-beta.24`, `0.5.0-alpha.27` |
| Never published | `nostr-rust-forum:crates/nostr-bbs-sealed-original/Cargo.toml` | `publish = false` |

## ET-13.2 The client checks what the browser extension returns

Replaces NF-19.7, NF-19.9.

```mermaid
flowchart TD
    ASK["Client asks the extension<br/>to sign an event"] --> BACK["Extension returns an event"]
    BACK --> S{"Signature valid?"}
    S -->|"no"| X["Refused"]
    S -->|"yes"| K{"Signed by this session's key?"}
    K -->|"no"| X
    K -->|"yes"| C{"Kind, tags and content<br/>as asked?"}
    C -->|"no"| X
    C -->|"yes"| USE["Used"]
    RES["Restored session"] --> D{"Stored secret derives<br/>the stored public key?"}
    D -->|"no"| CLR["Session cleared"]
    D -->|"yes"| IN["Signed in"]
```

The event's date is not compared.

| Element | Where | Symbol |
|---|---|---|
| Extension | `nostr-rust-forum:crates/nostr-bbs-client-core/src/auth/nip07.rs` | `check_extension_event` |
| Session | `nostr-rust-forum:crates/nostr-bbs-client-core/src/auth/session.rs` | `restored_keypair` |

## ET-13.3 Identity vectors: an independent second implementation

Replaces NF-09.1, NF-09.3, NF-10.7, NF-12.3, NF-21.2.

```mermaid
flowchart LR
    FX["Shared fixture"] --> RS["Rust tests"]
    FX --> JS["Node script<br/>independent implementation"]
    JS --> G["drift-gates job"]
    G -.->|"LIMIT: not required by<br/>the overall pass job"| CI["ci-pass"]
```

The script reads no Agentbox source, and the job checks out no other repository. It still runs no production consumer.

| Element | Where | Symbol |
|---|---|---|
| Script | `nostr-rust-forum:scripts/identity-vector-parity.mjs` | `independent` |
| Job | `nostr-rust-forum:.github/workflows/ci.yml` | `drift-gates`, `ci-pass` |

## ET-13.4 Pods and search, as the forum's own documents now describe them

Replaces NF-01.6, NF-04.8, NF-07.4, NF-32.4.

```mermaid
flowchart TB
    subgraph POD["Pods"]
        W["Workers pod: no git"]
        N["Private storage: a Stratum node reached<br/>directly by the browser, when configured"]
        GP["Git panel: hidden on a kit deployment"]
    end
    subgraph SRCH["Search"]
        Z["Encrypted zones: on the device,<br/>from sealed indexes"]
        PL["Plain zones: relay search"]
        AD["Search worker: administrators only"]
    end
    W -->|"git probe does not answer"| GP
```

The known-findings register marks KF-22, KF-31 and KF-37 fixed on this branch, and names the current location of KF-28. KF-32 and KF-33 stay open.

| Element | Where | Symbol |
|---|---|---|
| Pods and search | `nostr-rust-forum:README.md` | `Stratum` |
| Git panel | `nostr-rust-forum:docs/consumer-surface-map.md` | `probe` |
| Findings | `nostr-rust-forum:docs/security/known-findings.md` | `KF-22`, `KF-28`, `KF-31`, `KF-37` |

## ET-13.5 Who consumes the governance contract

Replaces NF-06.21, NF-11.10.

```mermaid
flowchart LR
    C["contracts/governance/v1"] --> F["Forum core tests"]
    C -->|"copied golden events"| V["VisionClaw"]
    C -.->|"planned in design documents only"| S["Stratum"]
    C -.->|"history: copied it until<br/>its retirement"| A["Agentbox"]
    B["ADR-2024: a panel is bound to<br/>its agent by the operator"] --> C
```

| Element | Where | Symbol |
|---|---|---|
| Consumers | `nostr-rust-forum:contracts/governance/v1/README.md` | `Who consumes it` |
| Panel record | `nostr-rust-forum:docs/adr/ADR-2024-escalation-panels-are-bound-to-agents-by-the-operator.md` | `operator` |
