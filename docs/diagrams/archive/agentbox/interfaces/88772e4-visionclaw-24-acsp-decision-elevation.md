---
id: VC-24
title: ACSP — governed decision/elevation pipeline
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2006, ADR-2093, ADR-2101, ADR-2110, ADR-2148]
sources:
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/services/kpi_compute.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/adapters/decision_elevation_store.rs
  - ../project/src/services/decision_elevation.rs
  - ../project/src/services/decision_service.rs
  - ../project/src/services/broker_events.rs
  - ../project/src/services/proposal_spine.rs
  - ../project/src/services/nostr_bead_publisher.rs
  - ../project/src/services/nostr_bridge.rs
  - ../project/src/services/acsp/client.rs
  - ../project/src/services/acsp/events.rs
  - ../project/src/services/acsp/mod.rs
  - ../project/src/services/acsp/key_file.rs
  - ../project/src/services/ontology_enrichment_service.rs
  - ../project/src/adapters/sqlite_enrichment_repository.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/utils/agent_key.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/docs/reference/configuration.md
  - ../project/docker-compose.unified.yml
  - ../project/scripts/launch.sh
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/adr/ADR-2148-enable-local-typed-decisions.md
  - ../project/crates/visionclaw-jev/src/proposal_triage.rs
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/agentbox/agentbox.toml
  - ../project/client/src/features/control-center/governance/brokerCaseQueue.ts
  - ../project/src/web_contract/ledger.rs
  - ../project/src/web_contract/reducer.rs
  - ../project/src/web_contract/ritual.rs
  - ../project/src/web_contract/state.rs
  - ../project/src/web_contract/trail.rs
  - ../project/src/app_state.rs
  - ../project/src/services/ontology_mutation_service.rs
  - ../project/src/services/voice_intent_client.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, agentbox: ca07b59603137ca76159634cf664a622c34ab9ec}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox ca07b59) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## VC-24.13 GET /api/broker/inbox — opt-in Jev proposal triage (VC-24-S1-01)
> **Superseded** by VC-24.14 at bc6ac309e (frozen at 4900ec60b).

```mermaid
sequenceDiagram
    autonumber
    participant BR as agentbox broker-bridge
    participant H as inbox<br/>handlers/broker_inbox_handler.rs:228
    participant ST as store::all projection over SqliteEnrichmentRepository<br/>handlers/enrichment_proposals_handler.rs:820
    participant TR as assemble_inbox<br/>handlers/broker_inbox_handler.rs:197
    participant JV as visionclaw_jev proposal_triage<br/>broker_inbox_handler.rs:44

    BR->>H: GET /api/broker/inbox - scope wrapped in RequireAuth::power_user, service credential accepted<br/>broker_inbox_handler.rs:259-263
    H->>ST: store::all - up to 500 proposals via repo.list, the bridge filters category and status itself<br/>broker_inbox_handler.rs:229 handlers/enrichment_proposals_handler.rs:820-831
    H->>TR: assemble_inbox(proposals, jev_triage())<br/>broker_inbox_handler.rs:230
    alt Jev unconfigured, item off or no endpoint - library default off, Compose sets VISIONCLAW_JEV=1 at docker-compose.unified.yml:24 (jev_triage resolves to None once via OnceLock)
        TR-->>H: plain projection, same cases, same order, no jev key<br/>broker_inbox_handler.rs:151-172, :202-205
    else triage state present
        TR->>JV: triage_queue over facts for pending or claimed cases only<br/>broker_inbox_handler.rs:174-177, :206-208
        JV-->>TR: ordered proposals plus per-case annotation, a fallback leaves the case unannotated
        TR-->>H: cases ordered by triage priority within the slots annotated cases already occupy<br/>broker_inbox_handler.rs:193-196, :209-217
    end
    H-->>BR: 200 {cases, total} - total is the unfiltered proposal count<br/>broker_inbox_handler.rs:218, :235
    Note over JV,H: INVARIANT: Jev annotates and orders only - it never approves, rejects or promotes, and the decide route (VC-24.3), signed decisions and receipts are untouched.<br/>crates/visionclaw-jev/src/proposal_triage.rs:8-10
    Note over TR,JV: CHANGED 2026-11-16 (routing, owner ruling): ALLOW_CLOUD now defaults to 0<br/>(docker-compose.unified.yml:25, docs/adr/ADR-2148-enable-local-typed-decisions.md:114)<br/>and BACKEND_LOCAL stays 0 (docker-compose.unified.yml:11), so PROPOSAL_TRIAGE, local-only in code<br/>(Item::local_only crates/visionclaw-jev/src/config.rs:155-160), is not declared local<br/>(config.rs:316-318) and resolves no endpoint (refusal :340-342). By default the inbox<br/>takes the plain projection and the private proposal text does not leave.<br/>The agentbox proxy backend is now laya, local (agentbox.toml:914), but VisionClaw is not told so.<br/>DRIFT: docs/reference/configuration.md:424-428 still describes ALLOW_CLOUD=1<br/>as the shared route for the local-only items.<br/>Resolved 2026-10-30 (activation): VisionClaw ADR-2148 is accepted / complete / live<br/>(docs/adr/ADR-2148-enable-local-typed-decisions.md:5-7), the agentbox rebuild and the host recreate<br/>both happened (docs/adr/ADR-2148-enable-local-typed-decisions.md:81-91).<br/>docs/BASELINE-architecture.md:56-58 agrees, live since the host recreate,<br/>but it too still names ALLOW_CLOUD=1 as the cloud path
    Note over H,ST: DEBT: total is proposals.len() after store::all, which is capped at ALL_LIMIT 500 rows newest-updated first, so total is not the table size once more than 500 proposals exist<br/>handlers/enrichment_proposals_handler.rs:816-823, handlers/broker_inbox_handler.rs:201
```
