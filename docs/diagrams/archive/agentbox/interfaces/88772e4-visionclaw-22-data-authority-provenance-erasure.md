---
id: VC-22
title: Data authority, provenance and erasure
area: visionclaw
governing:
  - ../project/docs/DATA-authority-erasure.md
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2004, ADR-2015, ADR-2016, ADR-2017, ADR-2069, ADR-2070, ADR-2219]
sources:
  - ../project/docs/DATA-authority-erasure.md
  - ../project/Cargo.toml
  - ../project/src/services/nostr_service.rs
  - ../project/src/handlers/nostr_handler.rs
  - ../project/src/adapters/sqlite_settings_repository.rs
  - ../project/src/adapters/sqlite_canary_repository.rs
  - ../project/src/adapters/sqlite_kpi_repository.rs
  - ../project/src/adapters/sqlite_enrichment_repository.rs
  - ../project/src/adapters/oxigraph_graph_repository.rs
  - ../project/crates/visionclaw-adapters/src/oxigraph_ontology_repository.rs
  - ../project/crates/visionclaw-adapters/src/provenance_emitter.rs
  - ../project/src/services/provenance_writer.rs
  - ../project/src/services/provenance_trace.rs
  - ../project/src/services/intent_match.rs
  - ../project/migrations/sqlite/0006_kpi_agent_event_intent.sql
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/trace_handler.rs
  - ../project/src/services/github_sync_service.rs
  - ../project/src/services/corpus_source/mod.rs
  - ../project/src/services/corpus_source/local.rs
  - ../project/src/services/role_store.rs
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/main.rs
  - ../project/src/handlers/socket_flow_handler/position_updates.rs
  - ../project/crates/visionclaw-domain/src/utils/visibility_filter.rs
  - ../project/src/handlers/graph_access.rs
  - ../project/src/handlers/socket_flow_handler/types.rs
  - ../project/src/handlers/api_handler/graph/mod.rs
  - ../project/src/services/corpus_history.rs
  - ../project/crates/visionclaw-adapters/src/corpus_history.rs
  - ../project/crates/visionclaw-adapters/src/provenance_writer.rs
  - ../project/client/src/services/solidPod/agentMemory.ts
  - ../project/client/src/services/solidPod/ldpClient.ts
  - ../project/client/src/services/SolidPodService.ts
  - ../project/scripts/backup-sqlite.sh
  - ../project/src/services/ontology_checkpoint.rs
  - ../project/src/adapters/sqlite_share_repository.rs
  - ../project/src/handlers/graph_export_handler.rs
  - ../project/agentbox/management-api/routes/git-bridge.js
  - ../project/docker-compose.unified.yml
  - ../project/src/app_state.rs
  - ../project/src/actors/graph_state_actor.rs
  - ../project/src/services/ontology_mutation_service.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox integration at VisionFlow 88772e4.

## VC-22.3 Derived-writeback fence (`POST /api/ingest/writeback`, ADR-2015)

> **Superseded** by ET-10.2 at 57e2960 (frozen at 3105227a63aa).

```mermaid
sequenceDiagram
    autonumber
    participant GB as GitBridge<br/>agentbox management-api/routes/git-bridge.js:773
    participant WBH as writeback handler<br/>src/handlers/ingest_writeback_handler.rs:75
    participant APD as apply_decision<br/>src/handlers/enrichment_proposals_handler.rs:546
    participant REPO as SqliteEnrichmentRepository::record_decision<br/>src/adapters/sqlite_enrichment_repository.rs:608
    participant ONTO as append_derived_quads<br/>oxigraph_ontology_repository.rs:741

    Note over GB: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime
    GB->>WBH: POST /api/ingest/writeback decision block, approve actions only (git-bridge.js:750), route at ingest_writeback_handler.rs:103
    WBH->>WBH: attribution_pubkey approvedBy did:nostr or hex (ingest_writeback_handler.rs:62-70)
    WBH->>APD: apply_decision(case_id, BrokerDecisionRequest, effective_tier None) (ingest_writeback_handler.rs:88-99)
    APD->>APD: forum_gate first, 503 in production without an ACSP client unless ALLOW_DECIDE_WITHOUT_FORUM is set (enrichment_proposals_handler.rs:554, :524)
    APD->>APD: gate_tier(declared tier, effective_tier) stricter wins, then check_rationale 422 when refused (enrichment_proposals_handler.rs:586-588, gate_tier :396)
    APD->>REPO: record_decision INSERT decision + UPDATE proposal.status (sqlite_enrichment_repository.rs:608-680)
    alt writeback_triggered AND attributed (enrichment_proposals_handler.rs:651)
        APD->>ONTO: append_derived_summary(owner_did, activity_urn, triples) (enrichment_proposals_handler.rs:654)
        alt graph in DERIVED_FENCE assert or inferred
            ONTO--xAPD: rejected fenced graph not writable via derived path (oxigraph_ontology_repository.rs:755-758)
        else graph is summary or observed
            ONTO->>ONTO: INSERT DATA GRAPH GRAPH_ONTOLOGY_SUMMARY/OBSERVED (oxigraph_ontology_repository.rs:793-802)
            ONTO-->>APD: Ok(quad count)
            APD->>REPO: mark_writeback_committed case_id activity_urn (enrichment_proposals_handler.rs:666-668)
        end
    else unattributed or no writeback trigger
        Note over APD: decision recorded, no KG write - unattributed approval writes no fact (ingest_writeback_handler.rs:21-23)
    end
    APD-->>WBH: HttpResponse (broker:case_decided broadcast)
    Note over ONTO: INVARIANT: only summary/observed writable, assert/inferred rejected in the repo method itself (ADR-2015, oxigraph_ontology_repository.rs:70 DERIVED_FENCE)
```
