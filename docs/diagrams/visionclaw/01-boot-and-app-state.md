---
id: VC-01
title: Server boot, AppState construction and the full route table
area: visionclaw
aliases:
  VC-01.2: VC-01.16
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2004, ADR-2005, ADR-2007, ADR-2008, ADR-2026, ADR-2037, ADR-2038, ADR-2045, ADR-2053, ADR-2091, ADR-2142, ADR-2148, ADR-2170, ADR-2103, ADR-2204]
sources:
  - ../project/src/main.rs
  - ../project/src/app_state.rs
  - ../project/src/handlers/mod.rs
  - ../project/src/handlers/memory_cloud_handler.rs
  - ../project/src/handlers/jev_handler.rs
  - ../project/docker-compose.unified.yml
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/adr/ADR-2148-enable-local-typed-decisions.md
  - ../project/src/handlers/consolidated_health_handler.rs
  - ../project/src/handlers/api_handler/mod.rs
  - ../project/src/handlers/api_handler/dev_layout_experiment.rs
  - ../project/src/handlers/api_handler/graph/mod.rs
  - ../project/src/handlers/api_handler/files/mod.rs
  - ../project/src/handlers/api_handler/bots/mod.rs
  - ../project/src/handlers/api_handler/analytics/mod.rs
  - ../project/src/handlers/api_handler/ontology/mod.rs
  - ../project/src/handlers/api_handler/ontology_physics/mod.rs
  - ../project/src/handlers/api_handler/semantic_forces.rs
  - ../project/src/handlers/graph_export_handler.rs
  - ../project/src/handlers/layout_handler.rs
  - ../project/src/handlers/physics_handler.rs
  - ../project/src/handlers/schema_handler.rs
  - ../project/src/handlers/semantic_handler.rs
  - ../project/src/handlers/natural_language_query_handler.rs
  - ../project/src/handlers/semantic_pathfinding_handler.rs
  - ../project/src/handlers/constraints_handler.rs
  - ../project/src/handlers/validation_handler.rs
  - ../project/src/handlers/workspace_handler.rs
  - ../project/src/handlers/pages_handler.rs
  - ../project/src/handlers/kpi_handler.rs
  - ../project/src/handlers/trace_handler.rs
  - ../project/src/handlers/insight_loop_handler.rs
  - ../project/src/handlers/liveness_harness_handler.rs
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/src/handlers/metrics_handler.rs
  - ../project/src/handlers/multi_mcp_websocket_handler.rs
  - ../project/src/handlers/bots_visualization_handler.rs
  - ../project/src/handlers/ontology_derived_handler.rs
  - ../project/src/handlers/ontology_class_count_handler.rs
  - ../project/src/handlers/ontology_agent_handler.rs
  - ../project/src/handlers/admin_rbac_handler.rs
  - ../project/src/handlers/admin_sync_handler.rs
  - ../project/src/handlers/nostr_handler.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/src/handlers/decision_handler.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/briefing_handler.rs
  - ../project/src/handlers/memory_flash_handler.rs
  - ../project/src/handlers/image_gen_handler.rs
  - ../project/src/handlers/splat_handler.rs
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/src/handlers/ragflow_handler.rs
  - ../project/src/settings/api/settings_routes.rs
  - ../project/src/services/liveness_harness.rs
  - ../project/src/services/canary_nostr_tap.rs
  - ../project/src/config/security_profile.rs
  - ../project/src/services/github/config.rs
  - ../project/src/services/github_sync_service.rs
  - ../project/src/services/corpus_source/mod.rs
  - ../project/src/services/corpus_source/local.rs
  - ../project/src/services/corpus_source/github.rs
  - ../project/src/services/kpi_compute.rs
  - ../project/src/services/role_store.rs
  - ../project/src/utils/auth.rs
  - ../project/tests/resd_class_count_route.rs
  - ../project/src/services/ontology_pull.rs
  - ../project/Cargo.toml
  - ../project/src/adapters/mod.rs
  - ../project/scripts/launch.sh
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** Startup passes the coordinator into the graph supervisor. The route table mounts as a unit. VC-64.1 shows actor ownership and VC-63.2 shows route order.

## For developers

`main()` boots in a fixed order: release-env refusal, settings, stores, `AppState::new` and its actors (VC-01.5), the pre-server services, and the ADR-2038 profile assertion, all before a socket is bound (VC-01.1, VC-01.2). It then builds four actix workers with one middleware stack (VC-01.3) and registers the route table in an order that matters to actix's prefix matching (VC-01.10 to VC-01.14). The restamp at 809a859aa records the 2026-11-06 consolidation: `AppState::new` opens the durable share store (`data/shares.sqlite3`) and `main()` builds one share handler for every worker; `ProtectedSettingsActor` and the `node_sssp` map are gone; semantic communities and shortest paths are computed over the caller's view (VC-19); and the ontology pull compares the source SHA as well as the build SHA (VC-01.15). The restamp at 4900ec60 adds the periodic Oxigraph checkpoint task (VC-01.8), the `GraphReadiness` boot gate handed to the supervisor (VC-01.5), the local `file://` ontology source (VC-01.15), the `communities/labels` and dev-only layout-experiment routes, the deleted `settings_handler` module (VC-01.11), and `VISIONCLAW_JEV_ALLOW_CLOUD` now defaulting to 0 (VC-01.2). The restamp at a33927b16 (local `main`) adds the ADR-2219 boot guard that keeps corpus history off while the provenance graph is in an earlier temporal form (VC-01.5), and records that the System One default still names the retired agentbox proxy while the launcher's Stratum route is opt-in (VC-01.16).

**Open (risk):** boot awaits a full re-hash of every cached splat variant before the server binds (`src/main.rs:891-898`), so a large splat cache delays readiness, and a panic in that blocking task aborts boot through its `expect` (`src/main.rs:897`).

## For the business

This is what happens between "start the server" and "the site answers". The server refuses to start in an unsafe configuration, for example a release build carrying development switches or no owner account, instead of starting open. It then lists every web address the product serves and which ones need a signed-in user. Graph data, path finding and graph analysis now answer only with what the asking viewer is allowed to see.

## VC-01.1 main() phase 1 — hygiene, logging, settings, stores
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:172
    participant EH as enforce_release_env_hygiene<br/>src/main.rs:118 real / :169 stub
    participant VE as validate_required_env_vars<br/>src/main.rs:61
    participant TL as telemetry logger<br/>src/main.rs:282
    participant DB as dev-mode banner<br/>src/main.rs:294-304
    participant CF as AppFullSettings::new<br/>src/main.rs:306
    participant ST as stores<br/>Oxigraph + SQLite

    rect rgb(240,232,232)
    Note over M,EH: refusal band — nothing has bound a socket yet
    M->>EH: enforce_release_env_hygiene() (src/main.rs:209)
    alt release build and a dev env var or --allow-skip-auth is present
        EH-->>M: eprintln FATAL then exit(1) argv / exit(2) env
        Note over EH: ADR-2026 + ADR-2037 — detail see VC-09.3
    end
    end
    M->>VE: validate_required_env_vars()
    alt APP_ENV == "production" and SYSTEM_NETWORK_PORT missing
        VE-->>M: Err — hard fail
    else
        VE-->>M: Ok (warns on MANAGEMENT_API_KEY / JWT_SECRET / CORS_ALLOWED_ORIGINS)
    end
    M->>TL: init logger, dir from TELEMETRY_LOG_DIR (src/main.rs:280, init_telemetry_logger :282)
    opt cfg any(debug_assertions, feature="dev-auth") and dev_full_bypass_active()
        M->>DB: warn banner x5 — VISIONCLAW_DEV_MODE=1 LAN-LOCAL AUTH BYPASS ACTIVE
        Note over DB: src/utils/auth.rs:116 dev_full_bypass_active, prints DEV_MODE_PUBKEY<br/>ADR-2039 — every request is granted dev-admin, no NIP-98/token/peer check
    end
    M->>CF: AppFullSettings::new()
    CF->>CF: SETTINGS_FILE_PATH, default "/app/settings.yaml" (src/main.rs:310)
    Note over CF: YAML in snake_case, JSON out camelCase — serde alias confirmed by boot log lines, not an assert, src/main.rs:316-326
    alt load fails
        CF-->>M: Err — boot aborts
    end
    M->>ST: DATA_DIR (src/main.rs:370) — Oxigraph store plus per-domain SQLite files
    Note over ST: INVARIANT (BASELINE Invariants) — persistence is Oxigraph (data/oxigraph)<br/>plus per-domain SQLite under DATA_DIR. One Oxigraph store is shared by the<br/>ontology and graph repositories. No networked graph DB. ADR-2004.
    Note over ST: DIVERGENCE (BASELINE 2026-09-04 persistence closeout) — shared Oxigraph ownership<br/>establishes no cross-store transaction, no actor reload consistency, no restore correctness
```

## VC-01.4 app_data registry — what each worker gets injected
```mermaid
flowchart TB
    subgraph CORE["core state — src/main.rs:1074"]
        C1["settings_data"]
        C2["GitHub client"]
        C3["ContentAPI"]
        C4["app_state_data (AppState)"]
        C5["LivenessHarness<br/>web::Data::from(app_state_data.liveness_harness)<br/>backs /api/canary/*"]
        C6["KpiComputeService<br/>backs /api/kpi/{summary,lineage}"]
        C8["metrics_handler::ProcessStartTime<br/>src/main.rs:1082"]
    end
    subgraph ADDRS["actor addresses — src/main.rs:1084-1088"]
        A1["graph_service_addr"]
        A2["settings_addr"]
        A4["client_manager_addr"]
    end
    subgraph SERVICES["domain services — src/main.rs:1089-1108"]
        S1["schema_service"]
        S2["nl_query_service"]
        S3["pathfinding_service"]
        S4["NostrService (or NostrService::default)"]
        S5["feature_access"]
        S6["github_sync_service"]
        S7["ontology_query_service"]
        S8["ontology_mutation_service"]
        S9["decision_service"]
        S10["settings_repo_data"]
        S12["nostr_publisher"]
        S13["validation_service"]
        S15["presence_handler_state (PRD-008)"]
        S17["semantic_service (Arc~SemanticService~) — src/main.rs:849-857, app_data :1106<br/>never registered before, so every /api/semantic/* handler 500d at the extractor (ER-25)"]
        S18["jev_client (visionclaw_jev hub) — src/main.rs:519, app_data :1092<br/>opt-in: library default off, Compose default VISIONCLAW_JEV=1 (docker-compose.unified.yml:24), endpoint agentbox:8094 via the shared block (:7-11),<br/>ALLOW_CLOUD default 0 (:25), irrelevant to NLQ, not local-only (crates/visionclaw-jev/src/config.rs:155-160)"]
        S19["splat_store (SplatStore, ADR-2170) — opened at src/main.rs:892, app_data :1096"]
        S16["memory_cloud_data (MemoryCloudService, shared snapshot cache) — src/main.rs:1109"]
    end
    subgraph FEAT["feature solid-pod-embed — src/main.rs:1112-1123"]
        F1["solid_state"]
        F2["pay_config_data"]
        F3["pay_ledger_data"]
        F4["pay_exchange_data"]
    end
    CORE --> ADDRS --> SERVICES --> FEAT
    N["handlers extract each as web::Data of that type<br/>handler families see VC-04 and VC-05"]
    SERVICES --- N
```

## VC-01.5 AppState::new — startup dependencies and coordinator ownership
```mermaid
sequenceDiagram
    autonumber
    participant AS as AppState::new<br/>src/app_state.rs:363
    participant CC as ClientCoordinatorActor<br/>src/app_state.rs:673
    participant AB as AgentBeamActor<br/>src/app_state.rs:688
    participant GS as GraphServiceSupervisor<br/>src/app_state.rs:814
    participant AD as AgentDemoDirector<br/>src/app_state.rs:850
    participant GPU as GPU actor group<br/>src/app_state.rs:943-963
    participant SE as settings_actor<br/>src/app_state.rs:1096
    participant PEERS as peer actors

    Note over AS: pub struct AppState src/app_state.rs:237
    AS->>AS: corpus_history::legacy_forms(&oxigraph_store) (src/app_state.rs:415-424), the ADR-2219 read-only boot guard: a provenance graph still in a v1 or v2<br/>temporal form is logged as an error, nothing is written, and corpus history stays off until the temporal-refit tool has rewritten the store (see VC-22)
    AS->>CC: ClientCoordinatorActor.start() → client_manager_addr
    AS->>AB: let agent_beam_addr = AgentBeamActor::new(client_manager_addr.clone()).start() (src/app_state.rs:688) — the Addr is now kept
    AS->>AS: SqliteShareRepository::open(data_dir/shares.sqlite3), one share store for every worker (src/app_state.rs:492-498, field :280)
    AS->>GS: Supply the coordinator when constructing the supervisor, see VC-64.1
    AS->>GS: SetAgentBeamAddr { addr: agent_beam_addr } (src/app_state.rs:830) — ADR-2142 amendment 2026-11-01: swarm rosters,<br/>/bots/data and the S5 payment projection now go to AgentBeamActor, not GraphStateActor (see VC-02.3, VC-02.20)
    AS->>AD: AgentDemoDirector::new(graph_actor_addr, client_manager_addr).start() → agent_demo_addr (src/app_state.rs:850-854, ADR-2142) — one server-side producer of 0x23 demo action frames, writes to the client coordinator only
    Note over CC,GS: Forward positions to the same coordinator that owns client registrations, see VC-64.2
    rect rgb(236,236,244)
    Note over GPU: GPU actor group — GPUManagerActor only. RESOLVED ADR-2053: the standalone<br/>ShortestPathActor and ConnectedComponentsActor spawns were removed. They were never sent<br/>a SharedGPUContext (ResourceSupervisor distributes it only to the subsystem supervisors),<br/>so every /api/analytics pathfinding route addressed a GPU-blind pair.
    AS->>GPU: GPUManagerActor::new().start()
    AS->>GPU: gpu_manager.do_send(SetNodeAnalytics { node_analytics }) (src/app_state.rs:949-951), ADR-014 DL4, to ClusteringActor and AnomalyDetectionActor<br/>the SetNodeSSSP send and its node_sssp map are deleted (7a0674e79), slot 28 is encoded elsewhere, see VC-14
    Note over GPU: DOC-DRIFT — this block carries NO #[cfg(feature = "gpu")] gate. app_state.rs itself<br/>carries no solid-pod-embed cfg gates either — the only cfg(feature) sites for that flag are in<br/>main.rs:903 (init_solid_state), main.rs:910 (ADR-2106 ontology_pull::spawn_boot_pull), main.rs:916 (pay state),<br/>main.rs:1112 (solid_state app_data), main.rs:1118 (pay app_data). It works<br/>because gpu is in the DEFAULT feature set (Cargo.toml:275 default = gpu, ontology,<br/>persistence-oxigraph, solid-pod-embed, shared-corpus-layout) while the adapter layer IS gated (src/adapters/mod.rs:19,<br/>:37) — so the actor start and its adapters are gated inconsistently. GPU internals see VC-10.
    end
    AS->>SE: settings_actor.start() → settings_addr
    par peer actors
        AS->>PEERS: AgentMonitorActor::new(claude_flow_client, graph_service_addr).start() (:1119)
    and
        AS->>PEERS: WorkspaceActor::new().start() → workspace_addr (:1131)
    and
        AS->>PEERS: OntologyActor.start() (:1144)
    and
        AS->>PEERS: BotsClient::with_graph_service (:1148), then MultiMcpAgentDiscovery::new() (:1150) and initialize_default_servers().await (:1152) - stored as AppState.multi_mcp_discovery (field :342, struct literal :1373)
    and
        AS->>PEERS: TaskOrchestratorActor::new(mgmt_client).start() (:1198)
    end
    alt ElevationActor::new(...) returns Some (src/app_state.rs:1206-1224)
        AS->>PEERS: let _ = actor.start() — ACSP knowledge-elevation panel live
        Note over PEERS: GOV-7 ADR-130 — Some(ontology_repository) is passed so the EL++ consistency<br/>gate is armed. A None here would fail the gate CLOSED, blocking approvals.
    else None
        AS->>AS: log disabled — needs ELEVATION_ACTOR_ENABLED plus FORUM_RELAY_URL plus ACSP_PANEL_NOSTR_PRIVKEY
    end
    alt VoiceInterfaceActor::new(task_orchestrator_addr, speech_service) returns Some (:1229-1240)
        AS->>PEERS: let _ = actor.start() — ADR-110 voice to settings-assistant bridge
    else None
        AS->>AS: log disabled (no speech service)
    end
    Note over AS,PEERS: Added with project 6a1a74b8b/4f4345503 (2026-10-12) - AppState now holds the multi-MCP discovery handle: built and given its default servers at boot<br/>(src/app_state.rs:1150-1152) and handed to every /multi-mcp/ws socket (VC-05.13, which records the drift this closed). Boot does NOT start its poll loop: the first connected socket attaches and starts it (src/handlers/multi_mcp_websocket_handler.rs:419)
    Note over AS,PEERS: full supervision tree and per-actor message surfaces see VC-02
```

## VC-01.8 Post-bind background tasks and graceful shutdown
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:172
    participant SH as server_handle<br/>src/main.rs:1291
    participant WD as run_kg_watchdog<br/>src/services/liveness_harness.rs
    participant TAP as run_agent_event_tap<br/>src/services/kpi_compute.rs
    participant CT as CanaryNostrTap<br/>src/services/canary_nostr_tap.rs
    participant SIG as signal handlers<br/>src/main.rs:1337-1338

    M->>M: checkpoint_task = ontology_checkpoint::spawn(store, data_dir, CheckpointConfig::from_env()) before bind (src/main.rs:755-759)<br/>ADR-2103: the server checkpoints its own Oxigraph store every ONTOLOGY_CHECKPOINT_INTERVAL_SECS, first run at start,<br/>never blocks start-up or fails the server, a failure is a logged warning (comment src/main.rs:751-754)
    M->>SH: let server_handle = server.handle()
    par detached background tasks
        M->>WD: tokio::spawn(run_kg_watchdog(harness, self_url, interval))
        Note over WD: VISIONCLAW_SELF_URL default http://127.0.0.1:{port} (src/main.rs:1298)<br/>VISIONCLAW_KG_WATCHDOG_SECS default 30 (src/main.rs:1300)
        loop every VISIONCLAW_KG_WATCHDOG_SECS (default 30s)
            WD->>M: GET /api/health on itself — this server IS the KG backend
            WD->>WD: drive kg_backend_up gauge, fire CANARY-VC-RESA-KG on every transition
        end
    and
        M->>TAP: tokio::spawn(run_agent_event_tap(kpi_repo)) (src/main.rs:1320)
        Note over TAP: REC-4 ADR-130 D5 — subscribes to the process-global /wss/agent-events hub,<br/>one volume row per envelope. Augmentation-Ratio numerator. Fail-open on lagged/closed.
    and
        alt CANARY_TAP_RELAY_URL is set
            M->>CT: CanaryNostrTap::from_env(harness) then tokio::spawn(tap.run())
            Note over CT: RES-a / ADR-130 D3 — lets Nostr-only repos fire canaries they cannot POST over HTTP<br/>feeds the SAME LivenessHarness.observe path, fail-open
        else unset
            M->>M: log "canary Nostr tap not started"
        end
    end
    M->>SIG: signal(SignalKind::terminate) and signal(SignalKind::interrupt)
    SIG->>SIG: tokio::select! on SIGTERM or SIGINT
    SIG->>SH: server_handle.stop(true) — graceful
    M->>M: server.await, then checkpoint_task.shutdown().await (src/main.rs:1356-1357), then "HTTP server stopped"
```

## VC-01.11 Route table 3 — api_handler::config fan-out
```mermaid
flowchart LR
    C["api_handler::config<br/>src/handlers/api_handler/mod.rs:112"]
    C --> A1["GET /api/health → health_check (:113)"]
    C --> A2["GET /api/config → get_app_config (:114) — CQRS LoadAllSettings via hexser"]
    C --> F["files::config<br/>scope /files — src/handlers/api_handler/files/mod.rs:366<br/>POST /process, GET /get_content/{filename}<br/>POST /refresh_graph, POST /update_graph"]
    C --> G["graph::config — see VC-01.14"]
    C -.-> GX["RESOLVED Drift — graph_state_handler::config, a second web::scope /graph with nine routes,<br/>was removed in project commit 061d8cbf8 — graph::config is registered first (src/handlers/api_handler/mod.rs:116)<br/>and actix answered 404 for every route of the later same-prefix scope — see VC-04.3"]
    C --> B["bots::config<br/>scope /bots — src/handlers/api_handler/bots/mod.rs:11<br/>GET|POST /data, POST /update, POST /initialize-swarm, GET /status<br/>GET /agents, POST /spawn-agent-hybrid, POST /submit-task, POST /interrupt<br/>GET /task-status/{id}, DELETE /remove-task/{id}"]
    C --> AN["analytics::config<br/>scope /analytics — src/handlers/api_handler/analytics/mod.rs:197<br/>POST clustering/{focus,cancel,dbscan}, community/detect, anomaly/{detect,toggle}<br/>sssp/{compute,toggle}, feature-flags (POST sssp/params removed, ADR-2140; sssp/toggle carries RateLimit 60/min, :217-219)<br/>GET params, constraints, stats, gpu-{metrics,status,features}<br/>clustering/status, anomaly/{current,config}, insights, insights/realtime<br/>sssp/status, dashboard-status, health-check, feature-flags, communities/labels (:288-291)"]
    C --> NO["nostr_handler::config<br/>scope /auth/nostr — src/handlers/nostr_handler.rs:54 — see VC-05"]
    C --> RF["ragflow_handler::config<br/>scope /ragflow — src/handlers/ragflow_handler.rs:623<br/>POST /session, /message, /chat, /session/enhanced<br/>GET /history/{session_id}, /history/enhanced/{session_id}"]
    C --> CO["constraints_handler::config<br/>scope /constraints — src/handlers/constraints_handler.rs:13<br/>POST /define, /apply, /remove, /validate — GET /list"]
    C --> ON["ontology::config<br/>scope /ontology — src/handlers/api_handler/ontology/mod.rs:1742 — see VC-20"]
    C --> OP["ontology_physics::configure_routes<br/>scope /ontology-physics — src/handlers/api_handler/ontology_physics/mod.rs:327<br/>POST /enable, /disable — GET /constraints, /trust-status — PUT /weights"]
    C --> DL["dev_layout_experiment::config — dev and dev-auth builds only, ADR-2204 D5<br/>GET|POST /dev/layout-experiment — src/handlers/api_handler/mod.rs:134-136,<br/>src/handlers/api_handler/dev_layout_experiment.rs:92-96"]
    C --> SF["semantic_forces::config<br/>scope /semantic-forces — src/handlers/api_handler/semantic_forces.rs:438<br/>GET /hierarchy-levels, /config (:439-440) — POST /hierarchy/recalculate<br/>GET|POST /relationship-types, POST /relationship-types/reload, GET|PUT /relationship-types/{uri} (:441-466)<br/>hierarchy-levels answers the caller's view, see VC-04.7"]
    N["WS-0 — the duplicate /ontology scope in ontology_handler::config was collapsed<br/>into api_handler::ontology::config (src/handlers/api_handler/mod.rs:117-120)<br/>the legacy settings_handler module is deleted (commit 688775d17, SETTINGS-HANDLER-DEAD),<br/>so the settings routes come only from settings::api"]
    C --- N
```

## VC-01.12 Route table 4 — hexagonal, health and MCP groups
```mermaid
flowchart LR
    S["/api scope — src/main.rs:1189-1209"]
    S --> SC["configure_schema_routes<br/>scope /schema — src/handlers/schema_handler.rs:281<br/>GET '', /llm-context, /node-types, /edge-types<br/>GET /node-types/{type}, /edge-types/{type}"]
    S --> NL["configure_nl_query_routes<br/>scope /nl-query — src/handlers/natural_language_query_handler.rs:236<br/>POST /translate, /explain, /validate — GET /examples"]
    S --> PF["configure_pathfinding_routes<br/>scope /pathfinding — src/handlers/semantic_pathfinding_handler.rs:153<br/>POST /semantic-path, /query-traversal, /chunk-traversal<br/>each runs over caller_view, the caller's visible graph (:46, :76, :108), see VC-19"]
    S --> SM["configure_semantic_routes<br/>scope /semantic — src/handlers/semantic_handler.rs:403<br/>POST /communities, /centrality, /shortest-path, generate-constraints, /cache/invalidate<br/>GET /statistics<br/>for a gated caller communities and shortest paths are computed over the view (:89, :191),<br/>centrality is cut to visible positions (:132-133), see VC-19"]
    S --> IN["REMOVED ADR-2066 — configure_inference_routes<br/>the /api/inference scope was deleted, comment block at src/main.rs:1196-1200<br/>every handler extracted an InferenceService that was never<br/>registered as app data, so each route 500'd at the extractor<br/>live reasoning path is GitHubSyncService::run_post_sync_reasoning"]
    S --> JV["configure_jev_routes<br/>scope /jev — src/handlers/jev_handler.rs:118<br/>GET /status, POST /command, POST /palette, POST /edge (review-only, authority none, writes nothing: src/handlers/jev_handler.rs:64-75, route :122) — authenticated, bounded and fail-open:<br/>any failure answers 200 used:false, and with VISIONCLAW_JEV off the routes answer used:false without a request (the Compose deployment opts in)<br/>registered at src/main.rs:1193"]
    S --> HE["consolidated_health_handler::configure_routes<br/>scope /health — src/handlers/consolidated_health_handler.rs:506<br/>GET /physics • current dispatch in VC-63.3<br/>plus a second /healthz and /readyz at :520-521"]
    S --> ME["metrics_handler::configure_routes<br/>GET /api/metrics — src/handlers/metrics_handler.rs:48"]
    S --> MM["configure_multi_mcp_routes<br/>scope /multi-mcp — src/handlers/multi_mcp_websocket_handler.rs:867<br/>GET /ws only (the /status and /refresh stubs were deleted under ADR-2091)<br/>the upgrade hands the socket AppState.multi_mcp_discovery (src/handlers/multi_mcp_websocket_handler.rs:861)"]
    N["port and adapter hops behind these routes see VC-07 — GPU internals see VC-10"]
    S --- N
```

## VC-01.14 Route table 6 — /api/graph mixed-auth scope and /api/settings
```mermaid
flowchart TB
    G["web::scope('/graph') — src/handlers/api_handler/graph/mod.rs:1723"]
    G --> RL["wrap RateLimit::per_minute(600) — scope default, public reads (:1724)"]
    RL --> P0["GET /api/graph/settlement → get_physics_state_summary (:1726) — compact physics state, telemetry_live false when no snapshot answered"]
    RL --> P1["GET /api/graph/data → get_graph_data (:1727)"]
    RL --> P2["GET /api/graph/data/paginated → get_paginated_graph_data (:1728)"]
    RL --> P3["GET /api/graph/positions → get_graph_positions (:1729)"]
    RL --> P4["GET /api/graph/fold → fold::get_fold_plan (:1733) — Wave 3, read-only plan"]
    RL --> P5["GET /api/graph/auto-balance-notifications → get_auto_balance_notifications (:1734-1737)"]
    RL --> T1["resource /node/{id}/relations + wrap RateLimit::per_minute(120)<br/>GET → get_node_relations (:1745-1748)"]
    RL --> T2["resource /node/{id}/expand + wrap RateLimit::per_minute(120)<br/>POST → expand_node (:1750-1753)"]
    RL --> T3["resource /query/pattern + wrap RateLimit::per_minute(120)<br/>POST → query_pattern (:1758-1761)"]
    RL --> A1["resource /update + wrap RequireAuth::power_user()<br/>POST → update_graph (:1769-1772)"]
    RL --> A2["resource /refresh + wrap RequireAuth::authenticated()<br/>POST → refresh_graph (:1776-1779)"]
    N1["S2 escalation — /update triggers a full bulk reload (re-fetch, re-process, rebuild from<br/>AddNodesFromMetadata). Destructive and expensive, so power_user (Admin), not Authenticated.<br/>/refresh only reads back GetGraphData, so any authenticated user may call it. Comments :1763-1775"]
    A1 --- N1
    N3["every graph read answers the caller's view: get_graph_data and the paginated read<br/>pass the graph through graph_access::caller_view (src/handlers/api_handler/graph/mod.rs:495, :585, :1203, imported at :1208)<br/>the shared visibility policy is drawn in VC-19"]
    P1 --- N3
    N2["the Graph2VR reads scan every edge, so their 120/min per-resource ceiling stacks UNDER<br/>the 600/min scope limiter and is the stricter gate. Comment :1738-1744"]
    T1 --- N2
    SET["web::scope('/settings') + RateLimit::per_minute(60) — src/main.rs:1161-1164<br/>settings::api::configure_routes src/settings/api/settings_routes.rs:2056<br/>GET|PUT physics, constraints, rendering, node-filter, quality-gates, visual<br/>POST physics/reset-layout — GET all — POST|GET profiles — GET|DELETE profiles/{id}<br/>nested scope /user GET|PUT /filter (:2079-2082)"]
    SET2["settings round-trip and the settings actor see VC-06, ProtectedSettingsActor is deleted"]
    SET --- SET2
```

## VC-01.15 ADR-2106 — the embedded pod pulls the published ontology at boot
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:911
    participant SB as spawn_boot_pull<br/>src/services/ontology_pull.rs:446
    participant PO as pull_once<br/>src/services/ontology_pull.rs:346
    participant GH as release directory<br/>file:// local build or GitHub ontology-latest
    participant ST as Storage (embedded pod)

    Note over M,SB: feature solid-pod-embed only — spawned right after init_solid_state,<br/>BEFORE pay state construction (src/main.rs:904-917)
    M->>SB: ontology_pull::spawn_boot_pull(Arc::clone(&solid_state.storage))
    SB->>SB: OntologyPullConfig::from_env (src/services/ontology_pull.rs:88)<br/>ONTOLOGY_PULL_URL, _ENABLED (default true), _TIMEOUT_SECS (default 120), _INTERVAL_SECS (default 3600)
    alt ONTOLOGY_PULL_ENABLED=false|0
        SB-->>M: return — logs "ontology pull disabled" (src/services/ontology_pull.rs:452), nothing spawned
    else enabled
        SB->>SB: tokio::spawn(async move { loop { ... } }) (src/services/ontology_pull.rs:455)
        SB->>SB: fetcher_for(&cfg) (src/services/ontology_pull.rs:456, fn :184-191) — file:// reads the local directory (FileFetch :158),<br/>anything else goes over HTTP. Code default is the GitHub release (:49-50), the dev Compose service<br/>defaults to file:///vault/.ontology-release/current (docker-compose.unified.yml:141, ADR-2106 amendment 2026-11-16)
        loop every ONTOLOGY_PULL_INTERVAL_SECS (0 disables re-checks, one-shot)
            SB->>PO: pull_once(&fetch, storage, &cfg)
            PO->>GH: GET index.jsonld (MANIFEST, src/services/ontology_pull.rs:56)
            alt fetch fails or manifest missing visionflow:buildSha
                PO-->>SB: Err — fail-open, pod keeps what it held (src/services/ontology_pull.rs:19-23, :250-253)
            else buildSha AND sourceSha both match the pod's stored manifest, and the generation is atomic
                PO-->>SB: Ok(UpToDate) — one small GET, nothing else fetched (src/services/ontology_pull.rs:363-374)
                Note over PO: since VisionClaw 6b811f7a1 a same-build release with a new visionflow:sourceSha (:274)<br/>is no longer taken as current, so a source-only change now re-pulls
            else build moved
                PO->>GH: GET SHA256SUMS (SUMS, src/services/ontology_pull.rs:57)
                PO->>GH: GET each of the five pod resources
                PO->>PO: verify each file's digest against SHA256SUMS
                alt any digest mismatch or missing sum entry
                    PO-->>SB: Err — write nothing (src/services/ontology_pull.rs:138-141)
                else all verified
                    PO->>ST: ensure containers, write a public-read WAC ACL at<br/>/public/ontology/.acl ONLY IF ABSENT (operator edits survive, containers :408-416, ACL :418-423)
                    PO->>ST: write content, then the manifest LAST
                    PO-->>SB: Ok(Updated { build_sha, classes, triples })
                end
            end
        end
    end
    Note over PO,ST: fail-open throughout — any error is logged (log_outcome, src/services/ontology_pull.rs:479)<br/>and the pod keeps whatever it already held. Sixteen unit tests (mod tests, src/services/ontology_pull.rs:501)<br/>cover the sequence against MemoryBackend, a map-backed fetcher and a file:// release directory.
    Note over M,GH: rationale — deploy-jss PUTs to the in-process pod, unreachable from a hosted<br/>GitHub Actions runner (no self-hosted runner exists). Delivery is inverted — ontology-publish.yml's<br/>publish-release job attaches the five pod resources + SHA256SUMS to the rolling release<br/>ontology-latest, and the server now PULLS from it instead. The GitHub release is parked as network-expensive,<br/>the local directory is the default delivery (src/services/ontology_pull.rs:3-10). See ES-09.13 (EXTERNAL) for the release job.
```


## VC-01.16 main() phase 2 — the Jev client wiring, and the baseline now agrees on activation and the cloud default
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:172
    participant NLQ as NaturalLanguageQueryService
    participant CFG as Item::local_only<br/>crates/visionclaw-jev/src/config.rs:155
    participant DC as x-system-one-environment<br/>docker-compose.unified.yml:7

    M->>NLQ: with_jev(jev_client), the shared typed-decision client, opt-in, library default off (src/main.rs:518-523)
    Note over DC: every item routes through the agentbox proxy by default (docker-compose.unified.yml:7-11),<br/>VISIONCLAW_JEV defaults to 1 for dev and production (:24), VISIONCLAW_JEV_ALLOW_CLOUD to 0 (:25)
    Note over DC: EXTERNAL: the agentbox proxy this default names belongs to Agentbox, which is retired, and Stratum is now the agent runtime.<br/>The launcher overlays the Stratum decision provider only when STRATUM_DECISIONS is local or openjev (scripts/launch.sh:414-423),<br/>external, which keeps this default, is the launcher's default (scripts/launch.sh:108)
    NLQ->>CFG: NLQ_PLAN is not a local-only item, so ALLOW_CLOUD does not gate it (crates/visionclaw-jev/src/config.rs:155-160)
    Note over M,CFG: LIVE: VisionClaw ADR-2148 is accepted / complete / live (docs/adr/ADR-2148-enable-local-typed-decisions.md:5-7).<br/>docs/BASELINE-architecture.md:57-63 now agrees on both points: live since the 2026-10-30 host recreate,<br/>and VISIONCLAW_JEV_ALLOW_CLOUD defaulting to 0 since the 2026-11-16 owner ruling
```

**What it shows.** Successor to the former VC-01.2 for the part that changed, re-read at visionclaw bc6ac309e: the baseline no longer says activation came "with the cloud path enabled by `VISIONCLAW_JEV_ALLOW_CLOUD=1`" (corrected in its 0.4.7). The rest of phase 2 (GitHub client, CorpusSource, RBAC owner bootstrap, service construction, profile assertion) is unchanged at bc6ac309e: of the lines VC-01.2 cites, only the baseline passage moved between 4900ec60b and bc6ac309e, so VC-01.2 still describes the rest at its frozen revision.

**Debt:** the Compose default still sends every System One item to `http://agentbox:8094/v1/systemone` (`docker-compose.unified.yml:9`), and the launcher keeps that default unless `STRATUM_DECISIONS` is `local` or `openjev` (`scripts/launch.sh:414-423`). Agentbox is retired, so on a default launch no proxy answers at that address. VisionClaw ADR-2148 still records the route as live through the agentbox proxy (`docs/adr/ADR-2148-enable-local-typed-decisions.md:5-7`), and the baseline still names it as the selected backend (`docs/BASELINE-architecture.md:52`). Model errors keep the previous behaviour (`docs/BASELINE-architecture.md:55`), so the expected effect is that every item takes its non-judge fallback; that is inferred, not run. Close it by making the Stratum route the default or by recording the external route as inactive.
