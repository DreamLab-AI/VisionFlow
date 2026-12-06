---
id: FLOW-09
title: LAN federation delivery and hardware telemetry
area: stratum
governing: [../stratum/docs/design/ADR.md, ../stratum/docs/evidence/step-4/step-4a-lan-federation-trial.md]
adrs: [D07, D14]
sources:
  - ../stratum/crates/stratum-controller/src/api/federation.rs
  - ../stratum/crates/stratum-controller/src/federation.rs
  - ../stratum/crates/stratum-federation/src/tls.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/deploy/stratum-telemetry-sync.sh
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
verified_commit: 1896c39af701d94a1366c6fd16da5b468eb32be0
---

## For developers

The sender queues the signed envelope and records relay acknowledgement separately from the receiving node's durable inbox commit (`api/federation.rs:266-300`, `src/federation.rs:93-108`, `src/federation.rs:275-299`).

## For the business

An operator can exchange messages with trusted peers on the LAN. A host can project hardware readings into the Federation tab using the same message path (`api/federation.rs:242-262`, `stratum-telemetry-sync.sh:35-48`, `stratum-workspace-attach.sh:215-223`).

## FLOW-09.1 Relay receipt and inbox commit

```mermaid
sequenceDiagram
    participant A as Sending controller
    participant K as Sending signer
    participant R as LAN relay
    participant B as Receiving controller
    participant S as Receiving signer
    A->>K: Wrap for trusted peer (api/federation.rs:255-279)
    A->>A: Queue envelope (api/federation.rs:293-300)
    A->>R: Publish due envelope via TLS 1.3 (src/federation.rs:93, tls.rs:99)
    R-->>A: Acknowledge or reject event (src/federation.rs:93-124)
    R-->>B: Deliver subscription event (src/federation.rs:150-244)
    B->>S: Unwrap and verify (src/federation.rs:255-264)
    B->>B: Commit or deduplicate inbox message (src/federation.rs:275-299)
```

**What it shows** Relay acceptance and receiver persistence are separate events.

**Why it is this way** The outbox can retry relay failures and the receiver deduplicates by rumor identity (`src/federation.rs:113-144`, `src/federation.rs:275-299`).

## FLOW-09.2 Project telemetry into the workspace

```mermaid
flowchart TB
    Probe["Probe local host<br/>stratum-telemetry-sync.sh:27-33"]
    Send["Send frame to the configured peer<br/>stratum-telemetry-sync.sh:35-42"]
    Read["Read inbox JSON and validate frame<br/>stratum-telemetry-sync.sh:45-72"]
    Write["Replace peer frame atomically<br/>stratum-telemetry-sync.sh:73-79"]
    Tab["Federation tab reads the mounted directory<br/>profile.rs:346-351<br/>stratum-workspace-attach.sh:215-223"]
    Probe --> Send --> Read --> Write --> Tab
```

**What it shows** Host scripts exchange and project frames. The workspace consumes the resulting files through a read-only mount.

**Why it is this way** The host gathers hardware readings and the workspace can display them without gaining write access to the telemetry directory (`stratum-telemetry-sync.sh:27-33`, `profile.rs:346-351`).
