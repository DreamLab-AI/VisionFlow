---
id: ET-07
title: The Stratum topology that replaced Agentbox
area: estate-today
governing:
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - docs/diagrams/agentbox-to-stratum.md
adrs: [visionflow:ADR-2026]
sources:
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/compose.memory.yml
  - ../stratum/deploy/compose.provider.yml
  - ../stratum/deploy/compose.egress.yml
  - ../stratum/deploy/compose.federation.yml
  - ../stratum/deploy/tenant-compose.workspace.yml
  - ../stratum/crates/stratum-hub/src/lib.rs
  - ../stratum/crates/stratum-gateway/src/lib.rs
  - ../stratum/crates/stratum-skills/src/main.rs
  - ../stratum/crates/stratum-runner/src/lib.rs
  - ../stratum/crates/stratum-memory/src/team.rs
  - ../stratum/crates/stratum-controller/src/api/installations/sidecar.rs
  - ../stratum/docs/guides/team-memory.md
  - ../stratum/docs/design/agentbox-retirement.md
verified_commit: {visionflow: 2b912db, stratum: e4a13e0}
---

Agentbox was one container that held the agents, their credentials, the tools and the data. Stratum divides that authority: no single process holds the keys, the network and the agent's shell together. Stratum is pre-release software (0.1.0-alpha.30). Its repository says what has been run on a host and what has not. Which Agentbox part went where, and which has no successor, is in [Agentbox to Stratum](../agentbox-to-stratum.md).

## ET-07.1 The node: five services and the sockets between them

```mermaid
flowchart LR
    MEM["Member or agent<br/>signed requests"] --> GATE["gate<br/>checks signatures, holds no key"]
    ADM["Administrator<br/>host loopback only"] --> NODE["node, the controller<br/>state, grants, audit log"]
    GATE -->|"Unix sockets"| NODE
    GATE --> POD["pod<br/>solid-pod-rs server"]
    NODE -->|"provisioning, health"| POD
    NODE -->|"admin socket"| SIG["signer<br/>every node-held key, no network"]
    PROXY["proxy<br/>pod access for jobs"] -->|"app socket: sign this request"| SIG
    PROXY -->|"signed request"| GATE
    PROXY -->|"lease socket"| JOB
    NODE -->|"runner socket"| RUN["runner<br/>separate rootless container daemon"]
    RUN --> JOB["Jobs and sidecars<br/>no network"]
    RUN --> SLOT["Workspaces, one slot each<br/>no network"]
```

| Element | Where | Symbol |
|---|---|---|
| Five services, their networks and who may reach whom | `stratum:deploy/compose.yml` | `signer:`, `proxy-gate`, `node-pod`, `gate-pod` |
| Signer without a network, two sockets | `stratum:deploy/compose.yml` | `network_mode: none`, `signer-admin.sock`, `signer-app.sock` |
| Runner and slots | `stratum:deploy/tenant-compose.workspace.yml` | `STRATUM_SLOTS`, `--workspace-root` |
| The runner alone reaches the container daemon | `stratum:crates/stratum-runner/src/lib.rs` | `runner.sock` |

## ET-07.2 The workspace: everything arrives through a mounted socket

```mermaid
flowchart TB
    subgraph WS["Workspace container: no network, no node key"]
        AG["Agents: Claude Code, Codex<br/>and other harnesses"]
        SK["stratum-skills serve<br/>search and load skills"]
        AG --> SK
    end
    subgraph HOST["Host services, each on its own socket"]
        GW["stratum-gateway<br/>model keys, consent, budgets"]
        HUB["stratum-hub<br/>MCP servers and their credentials"]
        PM["stratum-memory<br/>the member's own store"]
        EG["stratum-egress<br/>allowlisted destinations"]
    end
    STORE["Skill store<br/>read-only, built from a reviewed catalogue"]
    AG -->|"model calls"| GW
    AG -->|"tool calls"| HUB
    AG -->|"notes"| PM
    AG -->|"approved hosts only"| EG
    STORE --> SK
    LIM["LIMIT: hub servers with file credentials<br/>are an interim. A node may not admit a second<br/>member while a node-scoped one holds a credential"]
    HUB -.-> LIM
    classDef limit fill:#fcf8e3,stroke:#8a6d3b,color:#1b1b1b
    class LIM limit
```

| Element | Where | Symbol |
|---|---|---|
| Gateway | `stratum:crates/stratum-gateway/src/lib.rs` | `gateway.sock`, `consent` |
| Hub | `stratum:crates/stratum-hub/src/lib.rs` | `resident`, `per_connection`, `env_file` |
| Skill tools | `stratum:crates/stratum-skills/src/main.rs` | `skills_search`, `skills_load` |
| Member's memory | `stratum:crates/stratum-recall/src/main.rs` | `memory.sock` |
| Egress | `stratum:crates/stratum-egress/src/lib.rs` | `CONNECT` |
| Second-member rule | `stratum:docs/design/agentbox-retirement.md` | `second member` |

## ET-07.3 Team memory: the store checks the controller, not the broker

```mermaid
sequenceDiagram
    autonumber
    participant M as Member
    participant C as Gate and controller
    participant B as Provider broker<br/>the operator's own
    participant T as Team store

    M->>C: signed request to use the shared memory tool
    C->>C: verify the member's signature, check the installation
    C->>C: sign an attestation of member, generation, call and digest
    C->>B: request with the attestation, over the provider socket
    B->>B: apply its own policy, role and expiry
    B->>T: the call, attestation unchanged
    T->>T: accept only its own account on the socket
    T->>T: verify the attestation, fresh and not seen before
    T->>T: narrow the role to the member's grant in the operator's file
    T-->>M: answer, back through broker and controller
    Note over C,T: LIMIT: opt-in on both sides.<br/>Set both before relying on it
```

The attestation is on Stratum's `main` after 0.1.0-alpha.30 and is not in a release yet. No broker ships with Stratum. DreamLab's own is in a private repository; forwarding the attestation is on a review branch there and must be in place before the store is told to require it.

| Element | Where | Symbol |
|---|---|---|
| Controller signs | `stratum:crates/stratum-controller/src/api/installations/sidecar.rs` | `attested`, `call_digest` |
| Provider socket | `stratum:deploy/compose.provider.yml` | `STRATUM_PROVIDER_SOCKET` |
| Store checks the socket's caller | `stratum:crates/stratum-memory/src/team.rs` | `admit`, `peer_cred` |
| Store checks attestation and grant | `stratum:crates/stratum-memory/src/team.rs` | `Verifier`, `--team-controller`, `--team-grants` |
| No broker ships | `stratum:docs/guides/team-memory.md` | `No broker ships with Stratum` |

## ET-07.4 The credential broker: a provider call never carries a key into a workspace

```mermaid
flowchart LR
    A["Agent in a workspace"] --> C["Controller<br/>authenticates the member"]
    C -->|"provider socket"| P["Provider broker<br/>membership, quota, replay, policy"]
    P -->|"private socket"| K["Credential broker<br/>decrypts one credential for one request"]
    K -->|"one fixed destination"| X["Model or service"]
    subgraph PRIV["DreamLab's deployment, private repository"]
        P
        K
    end
    LIM["LIMIT: the broker relies on<br/>who may open its socket"]
    K -.-> LIM
    classDef limit fill:#fcf8e3,stroke:#8a6d3b,color:#1b1b1b
    class LIM limit
```

| Element | Where | Symbol |
|---|---|---|
| Controller to provider socket | `stratum:deploy/compose.provider.yml` | `/run/provider/broker.sock` |
| Provider broker, credential broker | DreamLab's Stratum deployment (private); read, not cited | |
