---
id: VC-65
title: Graph reads, file access, export, validation and lineage
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2003, ADR-2005, ADR-2007, ADR-2011, ADR-2111, ADR-2140, ADR-2184, ADR-2205]
sources:
  - ../project/src/handlers/api_handler/graph/mod.rs
  - ../project/src/handlers/api_handler/graph/fold.rs
  - ../project/src/actors/graph_readiness.rs
  - ../project/src/actors/gpu/force_compute_actor.rs
  - ../project/src/handlers/api_handler/files/mod.rs
  - ../project/src/handlers/api_handler/bots/mod.rs
  - ../project/src/handlers/api_handler/analytics/mod.rs
  - ../project/src/handlers/api_handler/ontology_physics/mod.rs
  - ../project/src/handlers/ragflow_handler.rs
  - ../project/src/handlers/graph_export_handler.rs
  - ../project/src/adapters/sqlite_share_repository.rs
  - ../project/src/services/graph_serialization.rs
  - ../project/scripts/backup-sqlite.sh
  - ../project/docs/DATA-authority-erasure.md
  - ../project/src/app_state.rs
  - ../project/src/handlers/kpi_handler.rs
  - ../project/src/services/kpi_compute.rs
  - ../project/src/adapters/sqlite_kpi_repository.rs
  - ../project/src/services/file_service.rs
  - ../project/src/services/provenance_trace.rs
  - ../project/src/services/intent_match.rs
  - ../project/src/handlers/trace_handler.rs
  - ../project/src/handlers/validation_handler.rs
  - ../project/src/handlers/schema_handler.rs
  - ../project/src/handlers/mod.rs
  - ../project/src/handlers/api_handler/mod.rs
  - ../project/src/main.rs
  - ../project/src/utils/binary_protocol.rs
  - ../project/src/utils/validation/sanitization.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
aliases:
  VC-04.1: VC-65.1
  VC-04.2: VC-65.2
  VC-04.4: VC-65.3
  VC-04.11: VC-65.4
  VC-04.29: VC-65.5
  VC-04.14: VC-65.6
  VC-04.18: VC-65.7
  VC-04.19: VC-65.8
  VC-04.20: VC-65.9
---

## VC-65.1 api_handler graph — read path (data, paginated, positions, fold, relations, expand, pattern)
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as get_graph_data<br/>src/handlers/api_handler/graph/mod.rs:245
    participant QH as graph_query_handlers<br/>AppState CQRS handler set
    participant GPU as ForceComputeActor<br/>fetch_settlement, graph/mod.rs:159
    participant PRJ as graph_data_projection<br/>graph/mod.rs:372
    participant POP as PopulationFilter::parse<br/>graph/mod.rs:127

    C->>H: GET /api/graph/data?graph_type=&exclude_linked_pages= (caller as OptionalAuth, graph/mod.rs:248)
    H->>H: boot gate, graph_readiness.wait(REST_GRAPH_WAIT) before any query (graph/mod.rs:257-260), a bounded 8 s wait (graph_readiness.rs:17)
    alt the stored graph is still loading after the wait, or its first load failed
        H-->>C: 503 {error: graph_loading or graph_load_failed}, Retry-After 5 — never an empty graph as if real (graph/mod.rs:261-263, graph_not_ready_response :226)
    end
    par CQRS queries via execute_in_thread
        H->>QH: get_graph_data.handle(GetGraphData)
    and
        H->>QH: get_node_map.handle(GetNodeMap)
    and
        H->>QH: get_physics_state.handle(GetPhysicsState)
    and
        H->>GPU: fetch_settlement — get_gpu_compute_addr().send(GetSettlementState)
        alt GPU actor absent or no tick yet
            GPU-->>H: None — fall back to run-state (is_settled = not running)
        else telemetry present
            GPU-->>H: Some(SettlementSnapshot)
        end
    end
    H->>PRJ: graph_data_projection(graph, query, caller_pubkey, filter_enabled(), removal from the node_filter snapshot, a bad snapshot is a 400) (graph/mod.rs:296-313, defn :372, see VC-61)
    PRJ->>PRJ: visible_subgraph(graph, caller, filter_on) FIRST, the visibility gate and metadata scrub, see VC-19 (graph/mod.rs:383-387)
    PRJ->>POP: PopulationFilter::parse(graph_type) — Agent / Knowledge / Ontology bit-mirrors (graph/mod.rs:410)
    alt query.graph_type set
        PRJ->>PRJ: filter nodes by population.matches(node_type, metadata) (graph/mod.rs:417-420)
    else absent
        PRJ->>PRJ: no population filtering
    end
    opt exclude_linked_pages=true
        PRJ->>PRJ: drop nodes whose origin resolves to linked_page (graph/mod.rs:421-432)
    end
    PRJ-->>H: nodes, edges with both ends kept, the gated metadata map (graph/mod.rs:458-468)
    alt all three CQRS queries Ok
        H-->>C: 200 GraphResponseWithPositions{nodes,edges,metadata,settlement_state} (graph/mod.rs:315-328)
    else any thread execution error
        H-->>C: 500 Internal server error
    else any handler Err
        H-->>C: 500 Failed to retrieve graph data
    end
    Note over H: INVARIANT: REST /data and the /wss initialGraphLoad give one caller the same nodes, edges and scrubbed metadata,<br/>pinned by visibility_parity_tests over three callers, the ADR-2184 D1 precondition (graph/mod.rs:2431-2434, :2562-2565)
    Note over H: GET /api/graph/data/paginated (graph/mod.rs:471) is the SAME CQRS GetGraphData read, gated by caller_view BEFORE<br/>offset/limit slicing so total_items counts only what the caller sees (graph/mod.rs:493-495)
    Note over H: settlement_state now takes its running flag from the GPU snapshot (snap.physics_running, graph/mod.rs:319-327), not from the CQRS GetPhysicsState result,<br/>and GET /api/graph/settlement (route graph/mod.rs:1726, get_physics_state_summary graph/mod.rs:217) returns the compact {settlementState, telemetryLive, physicsRunning} view<br/>telemetryLive false means the numbers are run-state fallbacks, not measurements (graph/mod.rs:195-213)
    Note over H: GET /api/graph/positions (graph/mod.rs:821) skips CQRS — ForceComputeActor.send(GetCurrentPositions), 503 if gpu_addr is None (graph/mod.rs:826-834)<br/>with the filter on it reads the caller's snapshot for the visible ids, 503 when that read fails (graph/mod.rs:843-858)<br/>positions_reply keeps visible ids and recomputes the bounding box over them only (graph/mod.rs:748-787), numNodes is the kept count (graph/mod.rs:797)
    Note over H: GET /api/graph/fold -> fold::get_fold_plan (graph/mod.rs:1733) reads fetch_graph_view and memoises only a whole-graph plan (fold.rs:580, :597-621)
    Note over H: GET /api/graph/auto-balance-notifications (graph/mod.rs:710) — CQRS<br/>GetAutoBalanceNotifications{since_timestamp} via execute_in_thread, same Ok/Err split
```

**What it shows.** The public `/api/graph` reads at `809a859aa`: every graph-shaped answer now passes through the caller's view before any filter or page cut. **Why it is this way.** ADR-2184 D1 required REST and `/wss` to expose the same nodes to the same caller before the overview could be trusted; the policy itself is drawn in VC-19.

**Open (risk):** under the gate `/positions` still returns the snapshot's `kineticEnergy` and `settled` unchanged (`src/handlers/api_handler/graph/mod.rs:798-800`), and the mean is taken over every mapped slot, hidden nodes included (`src/actors/gpu/force_compute_actor.rs:3567-3575`); the bounding box no longer leaks (test `src/handlers/api_handler/graph/mod.rs:2730`), the energy is kept as global telemetry.

## VC-65.2 api_handler graph — node/{id} relations, expand, pattern-query (RateLimit 120/min)
```mermaid
sequenceDiagram
    autonumber
    participant C as XR client (visual query builder)
    participant GR as get_node_relations<br/>src/handlers/api_handler/graph/mod.rs:1219
    participant EX as expand_node<br/>graph/mod.rs:1251
    participant QP as query_pattern<br/>graph/mod.rs:1689
    participant SNAP as fetch_graph_snapshot<br/>graph/mod.rs:1174 — fetch_graph_view, actor read GetGraphStateActor then GetGraphData, NOT the CQRS handler,<br/>then caller_view (graph/mod.rs:1186, :1203), see VC-19

    C->>GR: GET /api/graph/node/{id}/relations
    GR->>GR: node_id = path & NODE_ID_MASK (src/utils/binary_protocol.rs)
    GR->>SNAP: fetch_graph_snapshot(&state, &caller) (graph/mod.rs:1226)
    alt snapshot fetch fails
        SNAP-->>GR: Err
        GR-->>C: 500 Failed to retrieve graph data
    else node_id not in the caller's view, hidden or missing alike
        GR-->>C: 404 Node {id} not found
    else found
        GR->>GR: aggregate_relations(&edges, node_id)
        GR-->>C: 200 relations response
    end
    C->>EX: POST /api/graph/node/{id}/expand {limit, edge_type, direction}
    EX->>EX: node_id = path & NODE_ID_MASK — limit = clamp_expand_limit(req.limit)
    EX->>SNAP: fetch_graph_snapshot(&state, &caller) (graph/mod.rs:1261)
    alt node not found
        EX-->>C: 404 Node {id} not found
    else found
        EX->>EX: expand_neighbours(edges, node_id, edge_type, direction, limit, node_index lookup)
        EX-->>C: 200 neighbours, heaviest-weight first, capped
    end
    C->>QP: POST /api/graph/query/pattern {triples:[{src,edgeType,tgt}]}
    Note over QP: pattern variables are JSON strings by convention #quot;?vN#quot —<br/>concrete ids are JSON numbers, masked with NODE_ID_MASK (graph/mod.rs:1313-1319)
    QP->>SNAP: fetch_graph_snapshot(&state, &caller) — SAME gated in-memory graph as /relations and /expand (graph/mod.rs:1697)
    Note over SNAP: it skips the CQRS GetGraphData query handler on purpose: that sync handler spins a fresh<br/>Tokio runtime per call, a DoS lever on a public route (graph/mod.rs:1165-1173)
    Note over QP: deliberately NOT translated to SPARQL/Oxigraph — that store holds only<br/>the OWL ontology, not graph node/edge instances (graph/mod.rs:1308-1311)
    alt match_pattern Ok
        QP-->>C: 200 pattern bindings over the visible graph
    else empty pattern or empty variable name
        QP-->>C: 400 {error} (graph/mod.rs:1708-1710)
    end
    Note over GR,QP: all three sit UNDER RateLimit::per_minute(120) resource wraps<br/>(graph/mod.rs:1745-1761), stacked under the scope-wide 600/min limiter
```

## VC-65.3 `files` scope — process/get_content/refresh_graph/update_graph
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant FP as fetch_and_process_files<br/>src/handlers/api_handler/files/mod.rs:13
    participant FS as FileService<br/>src/services/file_service.rs
    participant GS as GraphServiceSupervisor<br/>AddNodesFromMetadata
    participant GPU as GPU compute actor<br/>GetNodeData (feature gpu)
    participant GC as get_file_content<br/>files/mod.rs:141

    C->>FP: POST /api/files/process
    FP->>FP: FileService::load_or_create_metadata()
    alt load fails
        FP-->>C: 500 Failed to initialize metadata
    end
    FP->>FP: settings_addr.send(GetSettings)
    alt settings fetch fails
        FP-->>C: 500 Failed to retrieve application settings
    end
    FP->>FS: fetch_and_process_files(content_api, settings, &mut metadata_store)
    alt Err
        FP-->>C: 500 Error processing files
    else Ok(processed_files)
        FP->>FP: FileService::save_metadata(&metadata_store)
        alt save fails
            FP-->>C: 500 Failed to save metadata
        end
        FP->>GS: graph_service_addr.send(AddNodesFromMetadata{metadata_store})
        alt Ok(Ok(()))
            opt cfg(feature = "gpu")
                FP->>GPU: gpu_addr.send(GetNodeData) — best-effort, errors only logged
            end
            FP-->>C: 200 {status:success, processed_files}
        else Ok(Err(e)) or mailbox Err
            FP-->>C: 500 Failed to build graph
        end
    end
    C->>GC: GET /api/files/get_content/{filename} (caller as OptionalAuth, files/mod.rs:144)
    GC->>GC: serve_file_content(MARKDOWN_DIR, name, caller, filter_enabled()) (files/mod.rs:146-151, :168)
    GC->>GC: reject filename containing ".." or leading "/" or NUL byte (files/mod.rs:175)
    alt traversal detected
        GC-->>C: 400 Invalid file name
    end
    GC->>GC: canonicalize the base dir, then join(filename) and canonicalize again (files/mod.rs:186, :201)
    alt canonical path escapes MARKDOWN_DIR
        GC-->>C: 400 Invalid file name (files/mod.rs:204-212, second traversal check post-canonicalize)
    end
    GC->>GC: read the file, None when missing or unreadable (files/mod.rs:214-221)
    GC->>GC: visible = filter off, or page_is_visible on what was read, run for a missing page too (files/mod.rs:223-224, :233)
    alt content read and visible
        GC-->>C: 200 body: file contents (plain text, not JSON) (files/mod.rs:226)
    else missing, unreadable or hidden, see VC-19
        GC-->>C: 404 file_not_found, the one shared reply (files/mod.rs:227, :156-161)
    end
    Note over GC: INVARIANT: a missing page and a hidden one take the same steps, resolve, read, decide, so neither answers faster (files/mod.rs:197-200)
    Note over C: POST /api/files/refresh_graph (files/mod.rs:250) and POST /api/files/update_graph (files/mod.rs:297)<br/>are a DIFFERENT pair from /api/graph/refresh and /api/graph/update (VC-04.3) — same names,<br/>same GraphServiceSupervisor messages (GetGraphData / AddNodesFromMetadata), no RequireAuth<br/>wrap here (only the scope-wide RbacGate mutating classification applies)
    Note over GS: DOC-DRIFT — files::update_graph (files/mod.rs:297) calls AddNodesFromMetadata with metadata<br/>freshly loaded from disk via load_or_create_metadata, NOT the request body — the route accepts<br/>no JSON payload despite being a POST that #quot;updates#quot the graph
    Note over C: files::refresh_graph answers the caller view's nodes_count and edges_count through graph_access::visible_counts (files/mod.rs:261-278)
```

**What it shows.** The `files` scope: processing, the file reader and the second refresh/update pair. **Why it is this way.** The reader answers a hidden page exactly as a missing one, in the same steps, so neither the body nor the timing says a hidden page exists (ADR-060); `refresh_graph` reports the caller's own counts.

## VC-65.4 `graph-export` scope — rate limit, serialization, shared-link lifecycle
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant EX as export_graph<br/>src/handlers/graph_export_handler.rs:119
    participant SH as share_graph<br/>graph_export_handler.rs:165
    participant GET as get_shared_graph<br/>graph_export_handler.rs:217
    participant DEL as delete_shared_graph<br/>graph_export_handler.rs:298
    participant H as GraphExportHandler<br/>graph_export_handler.rs:30 — rate limiter, share store, serialization_service
    participant ST as SqliteShareRepository<br/>src/adapters/sqlite_share_repository.rs:89

    Note over C,H: the whole /graph-export scope is wrapped in RequireAuth::authenticated(), the handler is app data built once in main (graph_export_handler.rs:351-357)
    C->>EX: POST /api/graph-export {} (ExportRequest)
    EX->>H: check_rate_limit(client_ip), 429 at zero remaining, 500 when the check fails (graph_export_handler.rs:132-140)
    EX->>EX: 401 when there is no caller, the share-creator check (graph_export_handler.rs:142-146)
    EX->>H: get_current_graph(&app_state, &caller), the caller's view only, see VC-19 (graph_export_handler.rs:102-112)
    EX->>H: serialization_service.export_graph(&graph, &request)
    alt Ok
        EX-->>C: 200 export_response, download_url points at /api/graph/download/{id} (src/services/graph_serialization.rs:85)
    else Err
        EX-->>C: 500 Export failed
    end
    C->>SH: POST /api/graph-export/share {} (ShareRequest)
    SH->>H: check_rate_limit then get_current_graph (graph_export_handler.rs:178-193)
    SH->>H: create_shared_graph(&graph, &request, creator pubkey as an Option) (graph_export_handler.rs:195-201)
    SH->>ST: insert(&shared_graph), NoCreator when creator_id is None (sqlite_share_repository.rs:110-113)
    alt recorded
        SH-->>C: 200 share_response, share_url /api/graph-export/shared/{id} (graph_serialization.rs:152)
    else store refuses
        SH->>SH: remove the unrecorded file (graph_export_handler.rs:207-209)
        SH-->>C: 500 Failed to record shared graph (graph_export_handler.rs:210)
    end
    C->>GET: GET /api/graph-export/shared/{id}?password=
    GET->>GET: Uuid::parse_str(id), 400 Invalid share ID format (graph_export_handler.rs:222-227)
    GET->>ST: get(share_id), 404 when absent (graph_export_handler.rs:229-233)
    alt is_expired()
        GET-->>C: 410 Gone (graph_export_handler.rs:235-239)
    else access_limit_reached() or password missing or wrong
        GET-->>C: 403 or 401 (graph_export_handler.rs:241-251)
    else ok
        GET->>ST: claim_access, one UPDATE so two workers cannot both take the last access (sqlite_share_repository.rs:164-171)
        GET->>GET: std::fs::read(file_path), gzip Content-Encoding when compressed (graph_export_handler.rs:262-280)
        GET-->>C: 200 body, content-type by ExportFormat
    end
    C->>DEL: DELETE /api/graph-export/shared/{id}
    DEL->>ST: delete_owned(id, caller), DELETE WHERE creator_id = caller (graph_export_handler.rs:315, sqlite_share_repository.rs:193-216)
    opt nothing deleted and the caller is a power user
        DEL->>ST: delete_unowned(id), only a legacy row with creator_id NULL (graph_export_handler.rs:320, sqlite_share_repository.rs:223-238)
    end
    alt removed
        DEL->>DEL: remove_file(file_path), failure only warn-logged (graph_export_handler.rs:330-332)
        DEL-->>C: 200 {message, deleted_id}
    else missing, not the creator, or anonymous alike
        DEL-->>C: 404 Shared graph not found (graph_export_handler.rs:339)
    end
    Note over C,DEL: POST /publish and GET /stats are stubs answering 501 unconditionally (graph_export_handler.rs:288-296, :343-347)
```

**Debt (loose end):** the "every share has a creator" check sits in `export_graph` (`src/handlers/graph_export_handler.rs:142-146`), whose export creates no share, while `share_graph` passes the creator as an `Option` (`src/handlers/graph_export_handler.rs:200`) and relies on the store refusing it (`src/adapters/sqlite_share_repository.rs:111-113`), so an anonymous share answers 500 rather than the 401 the comment promises; the scope's `RequireAuth::authenticated()` (`src/handlers/graph_export_handler.rs:357`) is what keeps it unreachable.

**Debt (loose end):** `/api/graph-export` has no in-repo caller (the client's `exportApi.ts` was deleted in `90f1bb1c0`), and the export reply's `download_url` names `/api/graph/download/{id}` (`src/services/graph_serialization.rs:85`), a route the `/graph` scope does not register (`src/handlers/api_handler/graph/mod.rs:1723`).

## VC-65.5 The share store — one SQLite file for every worker, swept at start-up, backed up without its files
```mermaid
flowchart TB
    AS["AppState::new opens data/shares.sqlite3<br/>src/app_state.rs:492-499"] --> RM["main: remove_expired(now) before the first request,<br/>then remove each returned file<br/>src/main.rs:965-982"]
    RM --> GH["GraphExportHandler::new(data_dir, share_repository)<br/>built once outside HttpServer::new<br/>src/main.rs:984-987"]
    GH --> W["each worker clones the same web::Data<br/>src/main.rs:1215"]
    subgraph Store["SqliteShareRepository"]
        SC["shared_graphs: id, creator_id, expires_at_ms,<br/>access_count, max_access_count, record<br/>src/adapters/sqlite_share_repository.rs:41-48"]
        EXP["remove_expired: SELECT then DELETE in one transaction<br/>src/adapters/sqlite_share_repository.rs:243-263"]
    end
    W --> SC
    RM --> EXP
    BK["backup-sqlite.sh REQUIRED_DBS includes shares.sqlite3<br/>scripts/backup-sqlite.sh:75"] --> SC
    FILES["share files under data/shared, named in record.file_path"] -.-x BK
    N1["OPEN: a share with no expiry is kept until its creator deletes it,<br/>and no per-user erasure path reaches shares<br/>docs/DATA-authority-erasure.md:138-146"]
    SC --- N1
```

**What it shows.** The share store's lifecycle: opened once, swept for expired rows at start-up, shared by every worker, and backed up as a database but not as files. **Why it is this way.** The per-worker `HashMap` lost a share on the next worker and on restart; one SQLite store with single-statement claims and deletes fixes both (cx-server lane, 2026-11-06).

**Open (risk):** `scripts/backup-sqlite.sh` backs up `shares.sqlite3` (`scripts/backup-sqlite.sh:75`) but not the share files the rows point at, so a restore yields rows whose `GET /shared/{id}` answers 500 at the file read (`src/handlers/graph_export_handler.rs:284`); and per-user erasure does not reach a share its creator made (`docs/DATA-authority-erasure.md:144-146`).

**Drift:** `docs/DATA-authority-erasure.md:135` places the store's opening at lines 475-482 of `app_state.rs`, but at this commit lines 475-482 are the liveness-canary seeding that precedes the KPI store opening (`src/app_state.rs:486`), and the share store is opened at `src/app_state.rs:492-499`, and `docs/DATA-authority-erasure.md:139` says only the recorded creator may delete, whereas a power user may delete a creator-less legacy share (`src/handlers/graph_export_handler.rs:320`).

## VC-65.6 `kpi` scope — compute-on-read, agent-event volume tap, SQLite lineage
```mermaid
sequenceDiagram
    autonumber
    participant C as Client (KPI dashboard)
    participant SU as summary<br/>src/handlers/kpi_handler.rs:25
    participant KC as KpiComputeService::compute_and_persist<br/>src/services/kpi_compute.rs:387
    participant KR as SqliteKpiRepository<br/>src/adapters/sqlite_kpi_repository.rs:274
    participant EN as enrichment_repo<br/>decisions_since
    participant LH as LivenessHarness<br/>observe(CANARY-VC-REC4-KPI)
    participant TAP as run_agent_event_tap<br/>kpi_compute.rs:646
    participant HUB as agent_events::hub<br/>subscribe()

    C->>SU: GET /api/kpi/summary
    SU->>KC: compute_and_persist()
    rect rgb(232,240,232)
    Note over KC,KR: process boundary — SQLite (kpi_agent_events, kpi_snapshots, kpi_lineage tables)
    KC->>KR: count_agent_events_since(window_start) — KPI_WINDOW_MS lookback
    KC->>EN: enrichment_repo.decisions_since(window_start), then decided_cases_since (kpi_compute.rs:399-413)
    KC->>KR: trajectories_since(window_start) (kpi_compute.rs:414-418)
    KC->>KC: decided_cases_with_intent(decided_rows, trajectories) (kpi_compute.rs:270), then hitl_precision(cases) — warranted divided by decided (kpi_compute.rs:213, call :419-420)
    KC->>KC: augmentation_ratio(agent_volume, escalation_volume) -> (value, confidence)
    KC->>KR: insert_snapshot_with_lineage(ar_snapshot, ar_lineage) -> ar_id
    KC->>KC: trust_variance(outcomes) — Gini-Simpson dispersion, 30-day rolling
    KC->>KR: insert_snapshot_with_lineage(tv_snapshot, tv_lineage) -> tv_id
    end
    KC->>LH: harness.observe(CANARY_REC4_KPI, evidence) — best-effort, warn on failure (kpi_compute.rs:504-513)
    KC->>KR: insert_snapshot_with_lineage(hitl_snapshot, hitl_lineage) — only when decided is above zero (kpi_compute.rs:554)
    KC->>KC: assemble four tiles (kpi_compute.rs:622) — Augmentation Ratio, Trust Variance and<br/>HITL Precision computed, Mesh Velocity still KpiTile::awaiting (kpi_compute.rs:545)
    Note over KC: INVARIANT (DDD invariant 8, ADR-2110) — a case resolved by the reserved system<br/>identity system:whelk-gate is excluded from BOTH terms of HITL Precision, so a window of<br/>gate rejections reports no value rather than a precision no human earned<br/>is_system_actor kpi_compute.rs:143, SYSTEM_WHELK_GATE kpi_compute.rs:140
    Note over KC: INVARIANT (ADR-2110 auditor counter-example, b2baa2d16) — a case id must occupy<br/>WHOLE delimited URN segments before a trajectory is correlated to a case, because the URNs<br/>come off an agent-controlled envelope, so a substring match would let one agent attach a<br/>mismatched intent to another agent's case — urn_names_case kpi_compute.rs:244 shares<br/>urn_names_segment with the trace verdict, intent_match.rs:163
    alt Ok(summary)
        SU-->>C: 200 KpiSummary (four tiles)
    else Err(e)
        SU-->>C: 500 {error}
    end
    C->>SU: GET /api/kpi/lineage/{snapshot_id}
    SU->>KC: lineage_for(snapshot_id)
    KC->>KR: lineage_for(snapshot_id) — DERIVED_FROM trail (WP-8 AC3)
    SU-->>C: 200 {snapshot_id, lineage}
    par background volume tap — src/main.rs:1320 tokio::spawn(run_agent_event_tap(kpi_repo))
        TAP->>HUB: subscribe() — same seam the render actor uses
        loop rx.recv().await — never returns, fail-open on lagged/closed channel
            HUB-->>TAP: AgentEventEnvelope
            TAP->>TAP: derive agent_did — did:nostr from pubkey (x-only hex) or source_urn fallback
            TAP->>KR: record_agent_trajectory(NewAgentTrajectory{...}) — one row per envelope
        end
    end
    Note over KC: REC-4 ADR-130 D5 — numerator is wss/agent-events window count, denominator<br/>is ACSP escalation volume (enrichment_decisions) — see VC-24, VC-25 for the elevation<br/>and insight-loop producers of these source events
```

## VC-65.7 `GET /api/trace` — REC-11 unified provenance join (did:nostr key)
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant UT as unified_trace<br/>src/handlers/trace_handler.rs:35
    participant PTS as ProvenanceTraceService<br/>src/services/provenance_trace.rs
    participant KR as sqlite_kpi_repository<br/>state.sqlite_kpi_repository
    participant ER as sqlite_enrichment_repository<br/>state.sqlite_enrichment_repository
    participant LH as liveness_harness<br/>observe(CANARY_REC11_TRACE)

    C->>UT: GET /api/trace?agent=did:nostr:...&window_ms=
    UT->>PTS: ProvenanceTraceService::new(sqlite_enrichment_repository, sqlite_kpi_repository)
    Note over PTS,ER: read-time JOIN over stores that already exist — NOT a new store (ADR-130)
    UT->>UT: window = window_ms or TRACE_WINDOW_MS (30-day default)
    UT->>PTS: service.query(window, agent)
    PTS->>KR: agent-events / hook-trajectory rows (kpi_agent_events)
    PTS->>ER: broker decision rows (enrichment_decisions)
    Note over PTS: pod git-marks (solid-pod-rs) source is default-off — reported under<br/>sources_absent, incorporated only when a --features git pod supplies them
    alt Ok(trace)
        opt trace.joins_multiple_source_kinds()
            UT->>LH: liveness_harness.observe(CANARY_REC11_TRACE, evidence) — best-effort, debug-logged on skip
            Note over LH: INVARIANT (REC-11 acceptance) — fires ONLY on observed live traffic that<br/>genuinely joins >= 2 live source kinds under one did:nostr, never synthetic
        end
        UT-->>C: 200 ProvenanceTrace{sourcesPresent,sourcesAbsent,totalRecords,joins,maxJoinSpan}
        Note over PTS: FR5.2 (EXP-AC-005) — each agent-event record now carries the agent's<br/>DECLARED intent verbatim and an intent_match verdict (provenance_trace.rs:203-211).<br/>Decision and git-mark records carry neither. A null verdict means NO CLAIM WAS MADE,<br/>which is not the same as a claim that failed — intent_match.rs:214
    else Err(e)
        UT-->>C: 500 {error}
    end
```

## VC-65.8 `validation` scope — schema dry-run test and static capability stats
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant VP as validate_payload<br/>src/handlers/validation_handler.rs:344
    participant VS as ValidationService<br/>validation_handler.rs:11 — settings/physics/ragflow/bots/swarm schemas
    participant SAN as Sanitizer::sanitize_json<br/>src/utils/validation/sanitization.rs
    participant GS as get_validation_stats<br/>validation_handler.rs:382

    C->>VP: POST /api/validation/test/{type} {payload}
    VP->>VP: validation_type = path {type}, extract_client_id(req)
    alt type not in settings|physics|ragflow|bots|swarm
        VP-->>C: 400 invalid_validation_type
    else recognised
        VP->>VS: validate_{type}(&payload)
        VS->>SAN: Sanitizer::sanitize_json(&mut sanitized_payload)
        VS->>VS: schema.validate(&sanitized_payload, &mut ValidationContext)
        VS->>VS: validate_{type}_custom(&sanitized_payload) — type-specific extra rules
        alt Ok(sanitized_payload)
            VP-->>C: 200 {status:valid, sanitized_payload, validation_type}
        else Err(error)
            VP-->>C: error.to_http_response() (DetailedValidationError)
        end
    end
    C->>GS: GET /api/validation/stats
    GS-->>C: 200 static capability descriptor — supported_endpoints, security_features<br/>(input_sanitization, schema_validation, rate_limiting, xss/sql-injection/path-traversal prevention)
    Note over VS: ValidationService is registered as app data once (src/main.rs:833, :1104), and it also runs on a real request path:<br/>EnhancedRagFlowHandler builds its own instance and validates every /ragflow/chat payload (src/handlers/ragflow_handler.rs:203, :304)
    Note over VS: no free-function validators module (validate_iri, check_sql_injection) exists under src/ at this revision, so it is not what this service calls
```

**Drift (corrected):** this panel used to say `ValidationService` is the consumer of a free-function `validators::{validate_iri, check_sql_injection, …}` module and is reachable only through the dry-run test route. Neither holds at `86cdd7635`: no such functions exist under `src/`, and `EnhancedRagFlowHandler` runs `validate_ragflow_chat` on the live `/ragflow/chat` path (`src/handlers/ragflow_handler.rs:203`, `:304`).

## VC-65.9 `schema` scope — GraphServiceSupervisor read, SchemaService cache refresh
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant GS as get_schema<br/>src/handlers/schema_handler.rs:71
    participant GSA as GraphServiceSupervisor<br/>web::Data~Addr~GraphServiceSupervisor~~ (schema_handler.rs:74)
    participant SS as SchemaService<br/>web::Data~Arc~SchemaService~~
    participant LC as get_llm_context<br/>schema_handler.rs:139
    participant NT as get_node_types / get_edge_types<br/>schema_handler.rs:162,190

    C->>GS: GET /api/schema (AuthenticatedUser)
    GS->>GSA: graph_state_actor.send(GetGraphData)
    alt Ok(Ok(graph_data))
        GS->>GS: schema_views(graph, caller), the caller's view and the anonymous view, see VC-19 (schema_handler.rs:87, :111-119)
        GS->>SS: schema_service.update_schema(&public), the shared cache only ever holds the anonymous view (schema_handler.rs:88)
        GS->>SS: extract_schema(&view) then to_llm_context(), this caller's answer from this caller's view (schema_handler.rs:89-90)
        GS-->>C: 200 SchemaResponse{schema, llm_context}
    else Ok(Err(e))
        GS-->>C: 500 Failed to retrieve graph data
    else mailbox Err
        GS-->>C: 500 Actor communication error
    end
    C->>LC: GET /api/schema/llm-context (AuthenticatedUser)
    LC->>SS: schema_service.get_llm_context() — cached, no actor round-trip
    LC-->>C: 200 text/plain — human-readable schema description for LLM consumption
    C->>NT: GET /api/schema/node-types (and /edge-types) (AuthenticatedUser)
    NT->>SS: read cached type/count table
    NT-->>C: 200 {node_types:[{node_type,count},...]}
    Note over LC,NT: the cached reads answer from the anonymous view, so an owner's private types appear in GET /api/schema but not in /llm-context or /node-types (schema_handler.rs:88-89)
    Note over GSA: DIVERGENCE — another graph-data read path beside api_handler::graph's graph_query_handlers CQRS read (VC-04.1)<br/>and its GraphStateActor snapshot read (VC-04.2) — schema_handler reads via a directly-injected Addr~GraphServiceSupervisor~<br/>(the parameter is still named graph_state_actor, schema_handler.rs:74)
    Note over C,NT: GET /schema/node-types/{type} and /edge-types/{type} (schema_handler.rs:216,252) are the SAME<br/>cached-lookup shape narrowed to one type name, an unknown type answers error_json (500), not 404 (schema_handler.rs:233-238)
```

**Tension:** one owner gets two schemas: `GET /api/schema` is built from their own view, while `/llm-context`, `/node-types` and `/edge-types` read the cache that holds only the anonymous view (`src/handlers/schema_handler.rs:87-90`, `:145`), so types that exist only on that owner's private pages appear in the first and not the others.
