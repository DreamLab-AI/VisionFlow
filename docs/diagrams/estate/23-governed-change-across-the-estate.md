---
id: ES-23
title: Governed change across the estate — the human-signed decision, where it binds and where it does not
area: estate
aliases:
  ES-05.16: ES-23.9
  ES-05.14: ES-23.6
  ES-05.12: ES-23.6
  ES-05.11: ES-23.9
  ES-05.9: ES-23.9
  ES-05.7: ES-23.9
  ES-05.6: ES-23.9
governing:
  - README.md
  - docs/current-focus.md
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md
adrs: [visionflow:ADR-2010, visionflow:ADR-2011, visionflow:ADR-2026, nostr-rust-forum:ADR-2010, nostr-rust-forum:ADR-2011, nostr-rust-forum:ADR-2013, visionclaw:ADR-2110, visionclaw:ADR-2006]
sources:
  - README.md
  - docs/current-focus.md
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md
  - docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md
  - docs/diagrams/agentbox-to-stratum.md
  - docs/open-work/register.jsonl
  - ../project/src/main.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/services/role_store.rs
  - ../project/src/models/rbac.rs
  - ../project/src/services/acsp/client.rs
  - ../project/src/services/acsp/events.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/Cargo.toml
  - ../project/docker-compose.unified.yml
  - ../project/docs/adr/ADR-2110-augmentation-conditions-visionclaw-substrate.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/ontology_governance.rs
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md
  - ../stratum/docs/design/knowledge-and-history.md
  - ../stratum/docs/design/PRD.md
verified_commit: {visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, stratum: 1cef32058feffe5a6c69add38b68809b861247d9}
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66), [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959), [visionflow](https://github.com/DreamLab-AI/VisionFlow/compare/3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab...88772e4da4ac)** Stratum runs the workspace. Forum report access depends on the administrator’s current standing.

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## ES-23.6 The augmentation conditions — where the canon decision lands now

```mermaid
flowchart TB
    CANON["VisionFlow ADR-2010: the six conditions are the canon's audit lens,<br/>accepted, complete, staged, ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:5-7"]
    BOUND["VisionFlow ADR-2011: operator task properties set the boundary,<br/>accepted, complete, staged, ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:5-7"]
    CANON --> BOUND
    VC["VisionClaw ADR-2110, accepted, complete, staged<br/>ADR-2110-augmentation-conditions-visionclaw-substrate.md:5-7"]
    FRM["forum ADR-2011, accepted, partial, LIVE<br/>ADR-2011-operator-task-properties-set-the-escalation-boundary.md:5-7"]
    REC["forum ADR-2010 durable receipts, proposed, partial, staged<br/>ADR-2010-durable-governance-outcome-receipts.md:5-7"]
    REL["relay: effective tier from the merged triple, governance.rs:564,<br/>rationale enforced before storage, nip_handlers.rs:1488"]
    CANON --> VC
    BOUND --> FRM --> REL
    FRM --> REC
    AB["the Agentbox landing, authority_class and the receipt ladder:<br/>no Stratum successor, ADR-2026-agentbox-to-stratum.md:76"]
    BOUND -.->|"carrier retired"| AB
```

**Drift (VisionFlow ADR-2011 vs the estate):** ADR-2011 still records `implementation_status: complete` (`docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:6`) and derives its default triple from Agentbox's `authority_class` (`docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:31`), a carrier ADR-2026 records as gone with no successor (`docs/adr/ADR-2026-agentbox-to-stratum.md:76`).

## ES-23.9 The Agentbox parts of the old loop, and what replaced each

```mermaid
flowchart TB
    subgraph NONE["no successor"]
        direction TB
        N1["action pipeline, execution journal, approvals, mutation-owner<br/>acknowledgement and replay refusal, agentbox-to-stratum.md:24"]
        N2["agent events and the provenance bridge, agentbox-to-stratum.md:27"]
        N3["approval and elevation flow deliberately not carried by Stratum<br/>ADR-2026-agentbox-to-stratum.md:47"]
    end
    subgraph ELSE["moved out of the runtime, to dreamlab-stratum"]
        direction TB
        M1["governed ontology writes and the 31403 consumer:<br/>sidecars ontology-tools, agentbox-to-stratum.md:33"]
        M2["dream nights and their forum decisions, reconciled offline:<br/>jobs dream-roster, scripts dream-inbox, agentbox-to-stratum.md:31, :52"]
    end
    PLAN["Stratum Step 5: consume the forum contract, pin patch_digest and<br/>base_revision in 31402 fields before enabling mutation<br/>knowledge-and-history.md:30, PRD.md:63"]
    NONE -.->|"nearest planned successor"| PLAN
    LIVE["what remains live: the forum relay and VisionClaw, ES-23.2 to ES-23.8"]
    ELSE -.-> LIVE
```

**Open:** no successor exists for Agentbox's action pipeline, journal and approvals (`docs/diagrams/agentbox-to-stratum.md:24`) or for its agent-event bridge into VisionClaw (`docs/diagrams/agentbox-to-stratum.md:27`); the nearest planned work is Stratum's Step 5 (`../stratum/docs/design/knowledge-and-history.md:30`), unbuilt at this stamp.
