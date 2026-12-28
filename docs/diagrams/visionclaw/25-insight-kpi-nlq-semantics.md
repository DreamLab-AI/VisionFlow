---
id: VC-25
title: Insight loop, KPI, NLQ and semantic classification
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2014, ADR-2040, ADR-2004, ADR-2063, ADR-2065]
sources:
  - ../project/docs/BASELINE-architecture.md
  - ../project/src/services/insight_loop.rs
  - ../project/src/handlers/insight_loop_handler.rs
  - ../project/src/adapters/sqlite_enrichment_repository.rs
  - ../project/src/services/kpi_compute.rs
  - ../project/src/adapters/sqlite_kpi_repository.rs
  - ../project/src/handlers/kpi_handler.rs
  - ../project/src/services/briefing_service.rs
  - ../project/src/handlers/briefing_handler.rs
  - ../project/src/services/natural_language_query_service.rs
  - ../project/src/services/jev_nlq.rs
  - ../project/src/handlers/natural_language_query_handler.rs
  - ../project/src/services/perplexity_service.rs
  - ../project/src/services/semantic_analyzer.rs
  - ../project/src/services/semantic_type_registry.rs
  - ../project/crates/visionclaw-domain/src/relations.rs
  - ../project/src/services/edge_classifier.rs
  - ../project/src/actors/semantic_processor_actor.rs
  - ../project/src/actors/messages/physics_messages.rs
  - ../project/src/actors/messages/analytics_messages.rs
  - ../project/crates/visionclaw-actors/src/messages/analytics_messages.rs
  - ../project/src/actors/metadata_actor.rs
  - ../project/crates/visionclaw-actors/src/messages/graph_messages.rs
  - ../project/src/services/file_service.rs
  - ../project/src/services/graph_serialization.rs
  - ../project/src/app_state.rs
  - ../project/data/metadata/metadata.json
  - ../project/src/handlers/ontology_handler.rs
  - ../project/src/ports/knowledge_graph_repository.rs
  - ../project/src/services/github_sync_service.rs
  - ../project/src/services/liveness_harness.rs
  - ../project/src/services/management_api_client.rs
  - ../project/src/services/nostr_bead_publisher.rs
  - ../project/src/services/ontology_enrichment_service.rs
  - ../project/src/main.rs
  - ../project/src/test_helpers.rs
  - ../project/src/adapters/actix_semantic_adapter.rs
  - ../project/src/handlers/semantic_handler.rs
  - ../project/src/handlers/graph_access.rs
  - ../project/src/services/schema_service.rs
  - ../project/src/handlers/api_handler/analytics/visible_analytics.rs
  - ../project/src/services/pathfinding.rs
  - ../project/src/handlers/graph_export_handler.rs
  - ../project/docs/SECURITY-profiles.md
  - ../project/src/utils/response_macros.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959)** Semantic routes compute real answers over the caller view or return HTTP 501 for unsupported operations. The idle processor and empty-result adapter are gone. See VC-19.4.

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

This topic covers the read-side analytics: the insight loop trace, KPI compute and lineage, natural-language queries to SPARQL, and the semantic processor and edge classifier. At ec785afa9 the `/api/semantic` routes filter their answers per caller. At 809a859aa a gated caller's communities and shortest paths are computed over that caller's view instead; centrality is still filtered after a whole-graph run, which is sound only while the analyser returns empty results, as a tripwire test enforces (VC-25.14). Re-read at a33927b16 (local `main`): citations re-anchored. `RelationSchema` now builds its committed JSON projection with sorted keys whatever the serde_json feature set, and the corpus sync stops on a vocabulary that will not load, neither of which changes the typing drawn in VC-25.9.

## For the business

These features turn the graph into answers: health indicators and plain-English questions. The community and importance views on the semantic routes return nothing yet, so they are safe to expose but not yet useful.

## VC-25.1 Insight loop trace assembly (REC-10, compute-on-read)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as insight_loop_handler<br/>src/handlers/insight_loop_handler.rs:53
    participant R as SqliteEnrichmentRepository<br/>src/adapters/sqlite_enrichment_repository.rs:899
    participant L as insight_loop::summarise<br/>src/services/insight_loop.rs:209
    participant B as insight_loop::build_trace<br/>src/services/insight_loop.rs:103
    participant LH as LivenessHarness<br/>src/services/liveness_harness.rs

    Note over H,B: DIVERGENCE: no tokio::time::interval scheduler exists for this loop -<br/>every stage is computed fresh on each GET (compute-on-read), not a periodic job
    C->>H: GET /api/insight-loop/trace?limit=
    H->>R: loop_traces(limit) - SELECT p JOIN d ON MAX(decided_at_ms)<br/>src/adapters/sqlite_enrichment_repository.rs:899-916
    R-->>H: Vec~LoopTraceRow~<br/>src/adapters/sqlite_enrichment_repository.rs:288
    H->>L: summarise(rows)
    loop for each LoopTraceRow in rows
        L->>B: build_trace(row)
        B->>B: stage_instants(row) - propose/queued from body or created_at*1000<br/>src/services/insight_loop.rs:88
        Note over B: INVARIANT: stage order propose(35)->queued(36)->broker_decision(37)->merged_enrichment(38)->amplification(39)
        alt writeback_committed_at_ms Some
            B->>B: merged status = complete, loop_closed = true
        else decided_at_ms Some and writeback_triggered Some(true)
            B->>B: merged status = pending
        else decided_at_ms Some
            B->>B: merged status = not_applicable (rejection/unattributed - never fabricated pending)
        else decided_at_ms None
            B->>B: merged status = pending (still queued)
        end
        B->>B: amplification stage = planned, at_ms=None always<br/>src/services/insight_loop.rs:159-165
        B->>B: monotonic = windows(2).all(w[0]<=w[1])<br/>src/services/insight_loop.rs:177
        B-->>L: InsightLoopTrace
    end
    L->>L: mesh_velocity_mean_ms = mean over closed loops only, None if none closed<br/>src/services/insight_loop.rs:213-217
    L-->>H: InsightLoopSummary
    opt a closed and monotonic trace is present
        H->>LH: observe(CANARY_REC10_LOOP, evidence)<br/>src/handlers/insight_loop_handler.rs:35-50
    end
    H-->>C: 200 InsightLoopSummary
```

## VC-25.2 insight_loop_handler routes

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant Cfg as configure_routes<br/>src/handlers/insight_loop_handler.rs:89
    participant T as traces<br/>src/handlers/insight_loop_handler.rs:53
    participant TC as trace_by_case<br/>src/handlers/insight_loop_handler.rs:68
    participant R as SqliteEnrichmentRepository<br/>src/adapters/sqlite_enrichment_repository.rs:934

    Note over Cfg: scope /insight-loop mounted under /api - src/handlers/insight_loop_handler.rs:89-94
    C->>T: GET /insight-loop/trace?limit=N
    Note right of T: limit.clamp(1, MAX_LIMIT=1000), default DEFAULT_LIMIT=100<br/>src/handlers/insight_loop_handler.rs:25-26,54
    T-->>C: 200 InsightLoopSummary
    C->>TC: GET /insight-loop/trace/{case_id}
    TC->>R: loop_trace_for(case_id)<br/>src/adapters/sqlite_enrichment_repository.rs:934
    alt Ok(Some(row))
        R-->>TC: LoopTraceRow
        TC-->>C: 200 InsightLoopTrace
    else Ok(None)
        TC-->>C: 404 not-found
    else Err(e)
        TC-->>C: 500 loop-trace read failed
    end
```

## VC-25.3 KPI compute and persist (kpi_snapshots / kpi_lineage / kpi_agent_events)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant K as compute_and_persist<br/>src/services/kpi_compute.rs:387
    participant KR as SqliteKpiRepository<br/>src/adapters/sqlite_kpi_repository.rs:274
    participant ER as SqliteEnrichmentRepository<br/>src/adapters/sqlite_enrichment_repository.rs
    participant LH as LivenessHarness<br/>src/services/liveness_harness.rs

    Note over K: KPI_WINDOW_MS = 30 days rolling window (ADR-043 legacy ref, not in docs/adr/)<br/>src/services/kpi_compute.rs:45
    C->>K: compute_and_persist()
    K->>KR: count_agent_events_since(window_start) - kpi_agent_events<br/>src/adapters/sqlite_kpi_repository.rs:404
    KR-->>K: agent_volume
    K->>ER: decisions_since(window_start) - enrichment_decisions<br/>src/adapters/sqlite_enrichment_repository.rs:728
    ER-->>K: decisions (outcome, activity_urn)
    K->>ER: decided_cases_since(window_start)<br/>src/adapters/sqlite_enrichment_repository.rs:761
    ER-->>K: decided-case rows (case, outcome, decided_by)
    K->>K: augmentation_ratio(agent_volume, escalation_volume)<br/>src/services/kpi_compute.rs:82, called at :423
    alt escalation_volume == 0
        K->>K: (value=0.0, confidence=0.0) - undefined ratio, never Inf/NaN
    else escalation_volume > 0
        K->>K: value = agent_volume/escalation_volume, confidence = sample_confidence(sum)
    end
    critical persist augmentation_ratio snapshot + lineage in one transaction
        K->>KR: insert_snapshot_with_lineage(ar_snapshot, ar_lineage)<br/>src/adapters/sqlite_kpi_repository.rs:427
        KR->>KR: tx = c.transaction() then INSERT kpi_snapshots then INSERT kpi_lineage per row then tx.commit()<br/>src/adapters/sqlite_kpi_repository.rs:436, :440, :461
        KR-->>K: ar_id
    end
    K->>K: trust_variance(outcomes) - Gini-Simpson 1-sum(p^2) normalised<br/>src/services/kpi_compute.rs:98, called at :458
    Note over K: ADR-2110 INVARIANT: an outcome decided by the reserved non-DID actor<br/>system:whelk-gate is excluded from the Trust Variance human-outcome<br/>series and from BOTH terms of HITL Precision, so a reasoner verdict<br/>cannot read as a human override.<br/>src/services/kpi_compute.rs:140, :143
    critical persist trust_variance snapshot + lineage in one transaction
        K->>KR: insert_snapshot_with_lineage(tv_snapshot, tv_lineage)
        KR-->>K: tv_id
    end
    K->>K: decided_cases_with_intent then hitl_precision<br/>src/services/kpi_compute.rs:270, :213, called at :419, :420
    K->>LH: observe(CANARY_REC4_KPI, evidence)<br/>src/services/kpi_compute.rs:510
    K-->>C: KpiSummary with ar_tile, tv_tile, mesh_tile, hitl_tile<br/>src/services/kpi_compute.rs:622
    Note over K: ADR-2110 FR5.3: hitl_tile is no longer a stub. It is computed as<br/>warranted over decided across human-decided cases, and at a zero<br/>denominator it reports status no_decided_cases with value None and<br/>the denominator still stated - never a number.<br/>src/services/kpi_compute.rs:554, :556, :559
    Note over K: mesh_tile alone still reports status awaiting_data_source with no value -<br/>never fabricated. src/services/kpi_compute.rs:330, :545

    Note over KR: separate passive tap task (not this request path):
    loop rx.recv().await on /wss/agent-events hub - run_agent_event_tap src/services/kpi_compute.rs:646, :650
        KR->>KR: record_agent_trajectory - INSERT kpi_agent_events with event_id,<br/>source_agent_id, action_type, agent_did, handoff_id and the<br/>ADR-2110 intent column<br/>src/adapters/sqlite_kpi_repository.rs:334, :245
    end
```

## VC-25.4 kpi_handler read routes

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant Cfg as configure_routes<br/>src/handlers/kpi_handler.rs:47
    participant S as summary handler<br/>src/handlers/kpi_handler.rs:25
    participant Lin as lineage handler<br/>src/handlers/kpi_handler.rs:33
    participant K as KpiComputeService<br/>src/services/kpi_compute.rs:359

    Note over Cfg: scope /kpi mounted under /api - src/handlers/kpi_handler.rs:47-52
    C->>S: GET /kpi/summary
    S->>K: compute_and_persist() (see VC-25.3)
    alt Ok(summary)
        S-->>C: 200 KpiSummary
    else Err(e)
        S-->>C: 500 {error: e}
    end
    C->>Lin: GET /kpi/lineage/{snapshot_id}
    Lin->>K: lineage_for(snapshot_id)<br/>src/services/kpi_compute.rs:630
    K->>K: kpi_repo.lineage_for(snapshot_id) - SELECT kpi_lineage WHERE snapshot_id<br/>src/adapters/sqlite_kpi_repository.rs:505
    alt Ok(rows)
        Lin-->>C: 200 {snapshot_id, lineage: Vec~KpiLineageRow~}
    else Err(e)
        Lin-->>C: 500 {error: e}
    end
```

## VC-25.7 Natural language query: parse -> plan -> execute

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as translate_query<br/>src/handlers/natural_language_query_handler.rs:92
    participant S as NaturalLanguageQueryService<br/>src/services/natural_language_query_service.rs:36
    participant SC as SchemaService<br/>src/services/schema_service.rs
    participant P as PerplexityService::chat_completion<br/>src/services/perplexity_service.rs:77

    Note over S,P: config-driven, not an env flag - api_url/api_key/model read from<br/>AppFullSettings.perplexity at call time (src/services/perplexity_service.rs:103-113)
    C->>H: POST /nl-query/translate {query, suggestAlternatives}
    H->>S: translate_to_sparql(query) or suggest_queries(query)<br/>src/services/natural_language_query_service.rs:71,100
    Note over S: Jev option, opt-in and off unless VISIONCLAW_JEV is set (src/main.rs:518-523): translate_to_sparql first calls try_jev_plan,<br/>an enumerated read-only template chosen by Jev with a code-extracted entity, accepted only above<br/>VISIONCLAW_JEV_AUTO_MIN_CONFIDENCE and re-checked by validate_read_only_sparql, else the generative route below runs unchanged<br/>src/services/natural_language_query_service.rs:65,75-77 src/services/jev_nlq.rs:179, :252 - suggest_queries has no Jev path (src/services/natural_language_query_service.rs:100)
    S->>SC: get_llm_context() - schema for the prompt
    SC-->>S: schema_context
    S->>S: get_system_prompt() then build_translation_prompt(query, schema_context)<br/>src/services/natural_language_query_service.rs:162,224
    Note over S: RESOLVED ADR-2063 - the prompt now describes the real Oxigraph named graphs and vocabulary<br/>and asks for read-only SPARQL. It previously claimed to be a SPARQL generator while instructing and<br/>validating for Cypher GraphNode/EDGE labels, so every generated query was unrunnable against the store.
    S->>P: chat_completion([(system,...), (user, prompt)])
    alt perplexity_config missing (api_url/api_key/model None)
        P-->>S: Err("Perplexity API URL/Key/model not configured")
        S-->>H: Err("LLM service error: ...")
        H-->>C: 500 {error: "Translation failed", message} via error_json<br/>src/handlers/natural_language_query_handler.rs:119, src/utils/response_macros.rs:82
    else config present
        P-->>S: response text
        S->>S: extract_sparql_block(response) - find fenced sparql block or fallback fence<br/>src/services/natural_language_query_service.rs:299
        alt no fenced block found
            S-->>H: Err - no SPARQL query found in response
            H-->>C: 500 {error: "Translation failed", message}
        else block found
            S->>S: validate_sparql(sparql) - delegates to the shared read-only validator<br/>src/services/natural_language_query_service.rs:128
            S->>S: validate_read_only_sparql - SELECT/ASK/CONSTRUCT/DESCRIBE only<br/>src/handlers/ontology_handler.rs:887
            alt mutating form (INSERT/DELETE/DROP/CLEAR/LOAD)
                S-->>H: Err - rejected, not a read-only query
                H-->>C: 500 {error: "Translation failed", message}
            else valid read-only SPARQL
                S-->>H: QueryTranslation{sparql_query, explanation, confidence, warnings}
                H-->>C: 200 {translations: [...]}
            end
        end
    end
    Note over S,H: INVARIANT one validator - the NLQ path reuses ontology_handler::validate_read_only_sparql<br/>rather than defining a second read-only policy (ADR-2063)
    C->>H: POST /nl-query/validate {sparql}
    H->>S: validate_sparql(sparql)<br/>src/handlers/natural_language_query_handler.rs:212
    H-->>C: 200 {valid, errors}
    C->>H: POST /nl-query/explain {sparql}
    H->>S: validate_sparql then explain_sparql(sparql)<br/>src/handlers/natural_language_query_handler.rs:170
    alt rejected by the read-only validator
        H-->>C: 500 {error: "Invalid SPARQL syntax", message}<br/>src/handlers/natural_language_query_handler.rs:178
    else valid
        S->>P: chat_completion - explain prompt<br/>src/services/natural_language_query_service.rs:133
        H-->>C: 200 {sparql, explanation}
    end
    C->>H: GET /nl-query/examples
    H-->>C: 200 {examples: QueryPatterns::examples()}
    Note over H: routes registered by configure_nl_query_routes - translate, examples, explain, validate<br/>src/handlers/natural_language_query_handler.rs:236-244
```

**Tension:** every refusal on the NLQ routes is reported as a server fault. `translate_query` and `explain_sparql` answer a failed translation, an LLM reply with no SPARQL block, a mutating query and an invalid query through `error_json!` (`../project/src/handlers/natural_language_query_handler.rs:119`, `:178`), which builds `HttpResponse::InternalServerError` (`../project/src/utils/response_macros.rs:82`). A caller cannot tell "your query was refused" from "the service broke" by status; only `/nl-query/validate` answers 200 with `{valid, errors}`. Earlier stamps of this panel showed these as 200.

## VC-25.9 Relation-schema classification

**Source update.** [79e92f375](https://github.com/DreamLab-AI/VisionClaw/commit/79e92f375) (`semantic_processor_actor.rs`) — Semantic queries run over the caller’s graph on the CPU. Unsupported algorithms return HTTP 501.

ADR-2114 unified corpus reads (local vault + GitHub via one `CorpusSource`) so `relation_edges` now
takes a `ParsedPage` and vault-core `Vocabulary`; since ADR-2204 D1 it types edges from the relation
schema, not the registry.

```mermaid
sequenceDiagram
    autonumber
    participant GS as GitHubSyncService::relation_edges<br/>src/services/github_sync_service.rs:2119
    participant RS as RelationSchema (relations.yaml)<br/>crates/visionclaw-domain/src/relations.rs:252
    participant REG as SemanticTypeRegistry<br/>src/services/semantic_type_registry.rs:90

    Note over GS: one typed edge per vocab.relations key whose ParsedPage frontmatter has<br/>a wikilink target - src/services/github_sync_service.rs:2130-2135
    GS->>RS: RelationSchema::builtin().classify(predicate)<br/>crates/visionclaw-domain/src/relations.rs:413,src/services/github_sync_service.rs:2136
    alt PredicateClass::Relation
        RS-->>GS: relation - edge_type = relation.label, weight = relation.legacy_weight<br/>src/services/github_sync_service.rs:2155-2158
    else PredicateClass::Ignored
        RS-->>GS: counted, no edge (src/services/github_sync_service.rs:2138-2140)
    else PredicateClass::Unknown
        GS->>RS: Quarantine::global().record(predicate, n) - warn once, no edge, no default<br/>crates/visionclaw-domain/src/relations.rs:547,src/services/github_sync_service.rs:2145
    end
    Note over GS,REG: REMOVED since 010e110 (ADR-2204 D1): relation_edges no longer calls get_or_register_id or<br/>get_config - an unknown predicate is quarantined, never auto-registered with a default config<br/>src/services/semantic_type_registry.rs:379. The registry still feeds the GPU kernel (:867)
    Note over REG: version() = next_id atomic counter, used for hot-reload detection<br/>src/services/semantic_type_registry.rs:706
```

## VC-25.13 file_service + graph_serialization + empty-graph guard

```mermaid
sequenceDiagram
    autonumber
    participant Boot as AppState::new (startup)
    participant FS as FileService::load_graph_from_files<br/>src/services/file_service.rs:1097
    participant Repo as KnowledgeGraphRepository (Oxigraph)<br/>src/ports/knowledge_graph_repository.rs
    participant GSS as GraphSerializationService::export_graph<br/>src/services/graph_serialization.rs:29

    Boot->>FS: load_graph_from_files(graph_repo)
    FS->>Repo: load_graph() - idempotency guard (ADR-2004, not in docs/adr/ ledger)<br/>src/services/file_service.rs:1103
    alt existing.nodes not empty
        Repo-->>FS: existing graph populated
        FS-->>Boot: Ok(()) - skip local-file seed, GitHub sync is authoritative<br/>src/services/file_service.rs:1104-1110
    else store empty or query failed
        FS->>FS: load_or_create_metadata()<br/>src/services/file_service.rs:1123
        alt metadata.is_empty()
            FS-->>Boot: Ok(()) - warn "no data to load", nothing seeded<br/>src/services/file_service.rs:1124-1126
        else metadata present
            FS->>FS: Phase 1 - build AppNode per file, classify ontology_node vs page via owl_class_iri<br/>src/services/file_service.rs:1131-1186
            FS->>FS: Phase 2 - wikilink regex extracts AppEdge set, dedup via seen_edges<br/>src/services/file_service.rs:1191-1202 - weight and edge_type from the schema's Wikilink producer :1203-1209
            FS->>Repo: save_graph(&graph_data)<br/>src/services/file_service.rs:1229
            FS-->>Boot: Ok(())
        end
    end

    Note over FS: the legacy GitHub-to-markdown mirror initialize_local_storage now returns LocalStorageSync and is skipped outright for a local corpus (ADR-2114)<br/>src/services/file_service.rs:302-317
    Note over FS: RESOLVED ADR-2065: src/services/empty_graph_check.rs (check_empty_graph) had zero call sites<br/>and has been deleted - the only live empty-graph guard is the idempotency check at file_service.rs:1103

    Note over GSS: distinct empty-graph handling path - export_graph has no explicit empty check,<br/>writes whatever GraphData it is given, through write_export (src/services/graph_serialization.rs:29-36, :41)
    Boot->>GSS: export_graph(graph, request)
    GSS->>GSS: serialize_to_json/gexf/graphml/csv/dot per ExportFormat<br/>src/services/graph_serialization.rs:59-65
    opt request.compress
        GSS->>GSS: compress_data via GzEncoder (compression_level=6)<br/>src/services/graph_serialization.rs:67-70
    end
    alt file_size > max_file_size (100 MiB)
        GSS-->>Boot: Err("Export file size exceeds limit")<br/>src/services/graph_serialization.rs:76-81
    else within limit
        GSS->>GSS: fs::write(file_path, final_data)
        GSS-->>Boot: ExportResponse{export_id, download_url, expires_at: now+24h}<br/>src/services/graph_serialization.rs:83-88
    end
    Note over GSS: DEBT: download_url is /api/graph/download/id (graph_serialization.rs:85), a route nothing mounts -<br/>the export scope has no download route (src/handlers/graph_export_handler.rs:351-363)
```

## VC-25.14 /api/semantic routes: gated callers computed over their own view

**Source update.** [79e92f375](https://github.com/DreamLab-AI/VisionClaw/commit/79e92f375) (`actix_semantic_adapter.rs`) — Semantic queries run over the caller’s graph on the CPU. Unsupported algorithms return HTTP 501.

<!-- 2026-11-06 restamp ec785afa9: new. 84ccd9aaa gates the semantic routes per caller, 14c429baf adds the M2 tripwire test -->
<!-- 2026-11-06 restamp 809a859aa: redrawn. 405edcfe1 - communities and shortest paths for a gated caller are computed over the caller's view on the CPU, never a filtered whole-graph run -->
```mermaid
flowchart TB
    R["routes communities, centrality, shortest-path, constraints/generate, statistics, cache/invalidate<br/>src/handlers/semantic_handler.rs:401-413"]
    R --> CG{"caller_gate: None when the view hides nothing<br/>src/handlers/semantic_handler.rs:252-260, graph_access.rs:120"}
    CG -->|"gated, communities"| VC["visible_communities over the view: numbering, sizes, modularity<br/>src/handlers/semantic_handler.rs:89-90, :269-274, visible_analytics.rs:331"]
    CG -->|"gated, shortest-path"| VS["Dijkstra over the view from the source slot<br/>src/handlers/semantic_handler.rs:191-192, :314-321, pathfinding.rs:180"]
    CG -->|"gated, centrality"| CF["full-graph analysis, no top-k cut, then gate_centrality filters<br/>src/handlers/semantic_handler.rs:132, :158, :163, :294"]
    CG -->|"ungated"| SS["SemanticService.initialize(full graph) then the adapter<br/>src/handlers/semantic_handler.rs:92, :200, src/main.rs:849-854"]
    CF --> SS
    SS --> AD["ActixSemanticAdapter port handlers return empty data, modularity 0.0<br/>src/adapters/actix_semantic_adapter.rs:264, :267-273"]
    AD --> EMPTY["shortest paths, SSSP and importance also empty<br/>src/adapters/actix_semantic_adapter.rs:290-297, :309, :371"]
    GEN["constraints/generate takes no caller and runs on the full graph<br/>src/handlers/semantic_handler.rs:220-229"] --> SS
    AD -.-> INV["INVARIANT: centrality filtering is sound only while the analyser is empty,<br/>tripwire actix_semantic_adapter.rs:460, :482-497"]
```

**Invariant:** filtering per caller after the analysis is sound only while the analyser returns nothing. `semantic_analyses_still_return_nothing_so_response_filtering_is_sound` (`src/adapters/actix_semantic_adapter.rs:460`) fails as soon as communities, centrality, shortest paths or SSSP distances return data (`src/adapters/actix_semantic_adapter.rs:482-497`). Communities and shortest paths no longer depend on it for gated callers (`src/handlers/semantic_handler.rs:89-90`, `:191-192`); centrality still does (`src/handlers/semantic_handler.rs:163`).

**Debt (loose end):** the port handlers return empty results for communities, shortest paths, SSSP and importance (`src/adapters/actix_semantic_adapter.rs:267-273`, `:290-297`, `:309`, `:371`). The shortest-path stub builds a `ComputeShortestPaths` message and drops it (`src/adapters/actix_semantic_adapter.rs:285-288`). The GPU-backed `ComputeShortestPaths` handler (`src/actors/semantic_processor_actor.rs:1564`) is never reached from `/api/semantic`, so an ungated caller gets 200 with empty data while a gated caller gets real CPU results.

**Tension (parallel):** centrality is the one gated semantic route still filtered after a whole-graph run (`src/handlers/semantic_handler.rs:132`, `:163`), while the analytics PageRank already has a view-local `visible_pagerank` (`src/handlers/api_handler/analytics/visible_analytics.rs:408`). The day the adapter returns scores, a gated caller's visible scores will have been shaped by hidden nodes.

**Open (risk):** the NLQ prompt context lists up to ten `owl_class_iri` values and a total drawn from the whole graph (`src/services/schema_service.rs:145-146`, `:83-89`), sent to the LLM for every translation (`src/services/natural_language_query_service.rs:80`), and Jev templates query the ontology graph directly (`src/services/jev_nlq.rs:56`). SECURITY-profiles 0.1.6 names `jev_nlq` and `natural_language_query_service` as outside the ontology deny-list (`../project/docs/SECURITY-profiles.md:111`).
