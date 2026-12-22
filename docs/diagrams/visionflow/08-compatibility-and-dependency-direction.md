---
id: VF-08
title: Compatibility matrix and dependency direction across the estate
area: visionflow
governing:
  - docs/architecture/compatibility-matrix.md
  - docs/architecture/repository-map.md
  - docs/BASELINE-visionflow.md
adrs: [ADR-2006, ADR-2007]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/mesh.rs
  - ../project/src/utils/nip98.rs
  - ../project/src/domain/broker/mod.rs
  - ../project/agentbox/management-api/lib/agent-identity.js
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/flake.nix
  - ../project/agentbox/lib/ontomark.nix
  - ../project/agentbox/management-api/lib/ontology-apply.js
  - scripts/diagram-index-gen.cjs
  - ../project/crates/vault/src/main.rs
  - ../project/AGENTS.md
  - docs/estate-review/2026-09-07-imported-adr-scope.md
  - docs/estate-review/2026-09-07-visionclaw-audit.md
  - docs/estate-review/2026-09-07-federation-audit.md
  - docs/estate-review/2026-09-07-agentbox-audit.md
  - docs/estate-review/2026-09-07-estate-audit.md
  - docs/architecture/compatibility-matrix.md
  - docs/architecture/repository-map.md
  - docs/architecture/pod-tier-matrix.md
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - docs/architecture/status-reconciliation.md
  - docs/adr/ADR-2006-canon-owns-crossrepo-view-not-implementation.md
  - docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md
  - docs/BASELINE-visionflow.md
  - ./README.md
verified_commit: {visionflow: b192b4d170df1405b4a8b96c80dc0786ef125f0c, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Source reconciliation: 2026-09-07. These panels follow the current sections of the compatibility matrix and status reconciliation, plus the source audits named in frontmatter. Historical metrics and register cuts remain historical. This review did not certify a live federation, image, hardware session or replica-wide authentication contract.

## VF-08.1 Dependency direction without a fictional complete mesh

> **Superseded** by VF-08.12 at b192b4d (frozen at e2ba627).

```mermaid
flowchart TB
    VF["VisionFlow: canon and evidence"] -.-> VC["VisionClaw: graph, GPU, XR, broker kernel"]
    VF -.-> AB["Agentbox: agent runtime"]
    SPR["solid-pod-rs source and selected packages"] --> VC
    SPR --> AB
    NRF["Forum kit: relay, auth, governance"] --> DLW["DreamLab deployment overlay"]
    AB -->|agent-event producer to ingest| VC
    AB <-->|broker REST and ACSP integration| VC
    VC <-->|configured governance paths| NRF
    AB <-->|configured relay and inbox paths| NRF
    LOOM["Loom: ontology facade, HTTP only"] -->|configured retrieval| AB
    RV["RuVector: selected core or image"] --> LOOM
    RV -->|MCP and Postgres boundary| AB
    CLI["Ontomark corpus operations, pin 0.9.0<br/>lib/ontomark.nix:48<br/>ontology-apply.js:157"] --> AB
    VAULT["vault governance transport: propose and panel<br/>ontology-apply.js:154"] --> AB
    GATE["Both packages share vaultCliActive<br/>flake.nix:1062 and flake.nix:1080"] --> CLI
    GATE --> VAULT
    SCOPE["Arrows identify implemented source seams, not a verified complete mesh"]
    VF -.-> SCOPE
    ST["Stratum: operator-run nodes for agent workspaces and member-owned Solid pods,<br/>now the agent runtime in place of Agentbox<br/>docs/architecture/repository-map.md:29"]
    VF -.-> ST
    FROZEN["FROZEN: every Agentbox node and citation in this topic, VF-08.1 to VF-08.7, is read at the agentbox stamp 59b1aca and is not re-verified.<br/>Agentbox is now a private repository and Stratum is the runtime, so these Agentbox seams are history, not current wiring"]
    AB -.- FROZEN
    D1["DOC-DRIFT: the repository map now lists Stratum, docs/architecture/repository-map.md:29, but still describes agentbox<br/>as the sovereign agent runtime, docs/architecture/repository-map.md:12, and its map draws agentbox as the agent runtime<br/>with no Stratum node, docs/architecture/repository-map.md:52"]
    ST -.- D1
```

**Agentbox corpus dispatch, 2026-10-31 (frozen at agentbox 59b1aca; Stratum has since replaced Agentbox as the runtime):** `binFor` routes `propose` and `panel` through `vault`, and other corpus verbs through `ontomark` (`../project/agentbox/management-api/lib/ontology-apply.js:154-158`). Both are selected under the same Nix gate (`../project/agentbox/flake.nix:1062`, `../project/agentbox/flake.nix:1080`). The old vault-only statement did not describe the migrated consumer. This source trace is not a universal absence claim about every estate MCP adapter.

**INVARIANT: `verified_commit` is a `{repo: sha}` map, not one sha, for any topic whose `sources:` span more than one repo (`scripts/diagram-index-gen.cjs:245-255`).** A missing repository pin can fall back to working-tree bytes, but the current checker reports that as unverified (`scripts/diagram-index-gen.cjs:619`) and strict mode rejects warnings (`scripts/diagram-index-gen.cjs:1010`). Such a fallback must not be presented as revision-backed verification.

Evidence: `repository-map.md`, the Agentbox audit and imported-scope review. This interaction view is not an exhaustive repository count.

## VF-08.2 Identity representation and replay boundaries

```mermaid
flowchart LR
    KEY["BIP-340 x-only public key"] --> DID["Agentbox canonical did:nostr:64-hex<br/>agent-identity.js:22"]
    KEY --> MULTI["Multikey verification material offered ALONGSIDE,<br/>never as a replacement DID string<br/>agent-identity.js:22-25"]
    REQ["Signed NIP-98 request"] --> VC["VisionClaw process-local single-use cache —<br/>the event id is recorded atomically after validation<br/>nip98.rs:164"]
    REQ --> POD["Native Solid replay-store seam"]
    REQ --> EDGE["Forum and Worker-specific verifier contracts"]
    REQ --> AB["Agentbox proxy identity boundary"]
    VC --> LIMIT["Restart, replicas, URL semantics and caller wiring require separate proof.<br/>EXTERNAL: the cache is declared single-process by invariant in VisionClaw itself<br/>nip98.rs:210 — see VC-03"]
    POD --> LIMIT
    EDGE --> LIMIT
    AB --> LIMIT
```

Evidence: VisionClaw `src/utils/nip98.rs`, Agentbox `agent-identity.js`, and the federation audit. A canonical identity representation does not unify every verifier. VisionClaw NIP-26 delegation remains deferred; that is narrower than saying no upstream delegation implementation exists anywhere.

## VF-08.4 Mesh and governance are partly connected

```mermaid
flowchart LR
    CORE["Forum mesh core and transport types"] --> PLAN["Relay configuration and fan-out planner<br/>mesh.rs:185 plan_fanout, gated by MESH_FEDERATED_KINDS<br/>mesh.rs:59"]
    PLAN -.-> JOIN["Deferred outbound connector and accept-path joins"]
    KERNEL["VisionClaw broker kernel — broker_case, broker_decision,<br/>precedent_registry<br/>broker/mod.rs:31"] --> ACSP["ACSP and inbox/decide REST surfaces"]
    TASK["Agentbox task spawn"] --> JOURNAL["Journalled local fast path"]
    ACSP --> STAGES["Signed / accepted / projected / received / applied"]
    STAGES -.-> E2E["Complete correlated applied-decision proof remains open"]
    JOURNAL -.-> LIMIT["Does not mediate all tools or nightly egress"]
```

Source: forum `mesh.rs`, VisionClaw `src/domain/broker/mod.rs`, Agentbox `action-plane.js`, and the federation audit. BrokerActor/Neo4j was deliberately left out; the current broker is not merely an unmerged branch. Relay acknowledgement does not prove external application.

## VF-08.7 Pod compatibility is a consumer contract

```mermaid
flowchart TB
    LIB["solid-pod-rs library and server capabilities"] --> VC["VisionClaw embedded library selection"]
    LIB --> AB["Agentbox supervised native server selection"]
    LIB --> CF["Forum Worker tier and feature selection"]
    VC --> CHECK["Verify selected version, features and caller wiring"]
    AB --> CHECK
    CF --> CHECK
    CHECK --> AUTH["WAC, OIDC and replay semantics"]
    CHECK --> DATA["Storage policy, cache, notifications and git capability"]
    AUTH --> TEST["Consumer-level fixtures and deployment evidence"]
    DATA --> TEST
```

The federation audit qualifies native OIDC, process-local replay and Worker caching. The historical pod-tier matrix is a capability guide, not proof that every tier implements the full library surface or shares its replay store. Agentbox's supervised native server must not be relabelled as an in-process embedded library.

## VF-08.8 Reconciliation preserves evidence dates

```mermaid
sequenceDiagram
    participant OLD as Historical claim
    participant CODE as Selected source and tests
    participant NOW as Current compatibility section
    participant HISTORY as Dated snapshots and registers
    OLD->>CODE: Check mechanism, revision and scope
    CODE-->>NOW: Source-supported correction with limitations
    OLD->>HISTORY: Preserve dated original
    NOW->>NOW: Separate implementation from deployed acceptance
    Note over NOW,HISTORY: New prose never fires a pending-live canary
```

`status-reconciliation.md` now separates September findings from the May notes. The matrix separates its current source comparison from the July compatibility and harness snapshots. Completion percentages and stale version strings in those snapshots are not live status.

## VF-08.10 Canon claims require bounded evidence

```mermaid
flowchart TB
    CLAIM["Cross-estate claim"] --> ID["Name repository, path, revision and consumer"]
    ID --> SOURCE["Describe implemented mechanism"]
    SOURCE --> TEST["Attach actual test or measurement"]
    TEST --> LIMIT["State missing runtime, replica, hardware or integration proof"]
    LIMIT --> VIEW["Update current canon view under the ACCEPTED evidence rule:<br/>an item closes only on evidence naming its repository,<br/>the revision it was checked at, its evidence class and its<br/>acceptance boundary — ADR-2007-estate-closeout-evidence-roadmap.md:26"]
    PROPOSAL["Proposed ADR or imported design"] -.-> SCOPE["Explicit proposal/adoption disposition"]
    SCOPE --> VIEW
    VIEW --> BOUNDARY["No blanket completion from diagrams, hashes or passing helper tests"]
```

VisionFlow owns the cross-repository view and evidence vocabulary. Source audits can correct that view, while implementation changes belong to the owning repository. Source hashes bind observations; they do not turn a planned feature or a helper assertion into a running end-to-end system. ADR-2007 was accepted on 2026-10-02, narrowed to exactly this evidence rule (`docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md:26`); the estate closeout roadmap it originally proposed is recorded there as overtaken, not accepted, so this panel states the accepted rule rather than the abandoned coordinating contract.

## VF-08.11 Supporting repositories sit beside the substrates, not inside the mesh

```mermaid
flowchart TB
    CS["Codescape: code graph, layout, agent activity, voice collaboration<br/>its own repository, mounted into VisionClaw as the codescape/ submodule<br/>../project/AGENTS.md:15 and docs/architecture/repository-map.md:47"]
    VCWIRE["VisionClaw coupling is three things only: the published visionclaw-wire crate (crates.io),<br/>the runtime CUDA PTX and the host compose contract<br/>docs/architecture/compatibility-matrix.md:32"]
    ISO["a build-graph isolation test forbids any other VisionClaw dependency, and the root workspace<br/>may never list Codescape as a member or depend on it by path<br/>../project/AGENTS.md:15"]
    VT["visiontouch-rs: private haptic study, no runtime coupling to the substrates,<br/>node-grab input into VisionClaw is intended and not built<br/>docs/architecture/compatibility-matrix.md:32 and docs/architecture/repository-map.md:56"]
    CS --> VCWIRE
    VCWIRE --> ISO
    N1["INVARIANT: the agent-activity hook (agentbox ADR-2144) is on a branch, not agentbox main<br/>docs/architecture/compatibility-matrix.md:32 — the repository map once drew it as a dashed edge labelled branch only and now leaves the Agentbox edges out<br/>docs/architecture/repository-map.md:114"]
    N2["OPEN: neither supporting repository carries hardware or headset acceptance, so neither is a federated substrate<br/>docs/architecture/compatibility-matrix.md:32"]
    CS --- N1
    VT --- N2
```

**What it shows.** Two repositories admitted since the earlier stamp are drawn at the edge of the dependency picture: Codescape reaches VisionClaw only through a published wire crate, a runtime PTX file and a compose contract, and visiontouch-rs reaches nothing.
**Why it is this way.** The matrix row says to read neither as a federated substrate; the isolation rule in VisionClaw's agent instructions makes the Codescape boundary a build-graph property rather than a convention.


**Review boundary, 2026-10-31:** the Agentbox corpus-dispatch slice and the checker-fallback wording were refreshed then. The session at that time exposed Ontomark 0.7.0 and vault 0.1.0, recorded with binary hashes in the [consumer audit](../../estate-review/2026-10-31-corpus-consumer.md). No full mesh or universal deployment claim follows from those local versions.

**Restamp, 2026-11-02:** all four repository pins moved to the audit wave 2 revisions: VisionFlow `5f8b1da`, VisionClaw `86cdd76`, Agentbox `c57d9c0` and nostr-rust-forum `c39f41f`. Every citation was re-read at those revisions. The cross-repository lines were byte-identical to the earlier pins. Two VisionFlow lines moved, and are now `ADR-2007-estate-closeout-evidence-roadmap.md:26` and the checker lines in VF-08.1. ADR-2007 is now `complete` and `live` (`docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md:6-7`), with the evidence gate in all five ledgers, so the rule VF-08.10 states is also mechanically enforced at closing transitions. That is source tracing; no hosted run was checked.

**Drift (anchors, corrected 2026-11-02; line numbers below are those of the 5f8b1da stamp):**
- VF-08.1's map invariant cited a matrix sentence that says nothing about `verified_commit`. It now cites the checker that enforces the form (`scripts/diagram-index-gen.cjs:215-225`).
- VF-08.2's Multikey node cited the key-handling line. It now cites the lines that say the Multikey is offered alongside the unchanged DID (`../project/agentbox/management-api/lib/agent-identity.js:22-25`).

## VF-08.12 Dependency direction at b192b4d — Stratum is the runtime, Agentbox is history

> **Superseded** by ET-16.7 at 2b912db (frozen at b192b4d170df).

```mermaid
flowchart TB
    VF["VisionFlow: canon and evidence<br/>docs/architecture/repository-map.md:69"]
    SPR["solid-pod-rs: Solid foundation library and server<br/>repository-map.md:74"]
    ST["Stratum: operator-run nodes, agent workspaces and member pods, the agent runtime<br/>repository-map.md:71 and ADR-2026-agentbox-to-stratum.md:34"]
    DS["dreamlab-stratum: DreamLab's own deployment, private<br/>repository-map.md:72, no repository key in the generator"]
    AB["Agentbox: retired runtime, private, history only<br/>repository-map.md:73 and ADR-2026-agentbox-to-stratum.md:36"]
    NRF["nostr-rust-forum: forum kit<br/>repository-map.md:75"]
    DLW["dreamlab-ai-website: branded deployment<br/>repository-map.md:76"]
    VC["VisionClaw: knowledge engineering<br/>repository-map.md:70"]
    SRS["sidestr-rs: chain libraries"]
    SE["sidestr-estate: chain operations, private<br/>repository-map.md:83"]
    SPR -->|"pod server, crates.io release<br/>repository-map.md:86"| ST
    SPR -->|"library<br/>repository-map.md:87"| VC
    SPR -->|"library<br/>repository-map.md:88"| NRF
    ST -->|"published node crates<br/>repository-map.md:89"| NRF
    ST --> DS
    NRF --> DLW
    SRS --> SE
    NRF -.->|"governance event contract, application acceptance partial<br/>repository-map.md:97"| VC
    AB -.->|"replaced by<br/>repository-map.md:98"| ST
    VF -.->|"canon view only, never substrate truth<br/>repository-map.md:100-111"| ST
    GAP["GAP: the Agentbox edges the earlier map drew, agent-event ingestion into VisionClaw, broker REST and ACSP, relay and pod seams with the forum,<br/>are not redrawn onto Stratum. Whether Stratum takes each over is not recorded<br/>repository-map.md:114 and README.md:61"]
    AB -.- GAP
    OPEN["OPEN: no record states which of Agentbox's grounding, proposal, activity and pod-access paths Stratum takes over,<br/>and the compatibility matrix has not graded Stratum, so no seam to Stratum is drawn as implemented<br/>README.md:61 and compatibility-matrix.md:12"]
    ST -.- OPEN
    SCOPE["Arrows identify implemented source seams, not a verified complete mesh"]
    VF -.-> SCOPE
```

**Drift cleared since VF-08.1:** the frozen panel recorded that the repository map listed Stratum yet still drew agentbox as the sovereign agent runtime with no Stratum node; the map reviewed on 2026-12-20 now draws Stratum as the runtime and Agentbox as retired (`docs/architecture/repository-map.md:36`, `docs/architecture/repository-map.md:98`). The Agentbox seams in VF-08.2 to VF-08.11 stay read at agentbox `59b1aca` and are history, not current wiring.

**INVARIANT: `verified_commit` is a `{repo: sha}` map, not one sha, for any topic whose `sources:` span more than one repo (`scripts/diagram-index-gen.cjs:270-280`).** A missing repository pin falls back to working-tree bytes, which the checker counts as unverified (`scripts/diagram-index-gen.cjs:695`) and strict mode rejects as a warning (`scripts/diagram-index-gen.cjs:1097`). Since b192b4d the generator also resolves each sibling repository through its locator and reports absent ones by name (VF-06.8), so a topic read on a machine without Agentbox or the forum now says so rather than silently reading less.
