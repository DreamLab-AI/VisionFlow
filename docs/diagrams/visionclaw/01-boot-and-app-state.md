---
id: VC-01
title: Server boot, AppState construction and the full route table
area: visionclaw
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

## VC-01.2 main() phase 2 — service graph, CorpusSource selection and RBAC owner bootstrap
> **Superseded** by VC-01.16 at bc6ac309e (frozen at 4900ec60b).
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:172
    participant AS as AppState::new<br/>src/app_state.rs:363
    participant GH as GitHub client + ContentAPI<br/>src/services/github/config.rs
    participant CS as source_from_env_with_github<br/>src/services/corpus_source/mod.rs:167
    participant SY as GithubSyncService<br/>src/services/github_sync_service.rs:257
    participant RS as RoleStore<br/>src/services/role_store.rs
    participant SV as domain services
    participant PR as assert_effective_profile_or_exit<br/>src/config/security_profile.rs:624

    M->>AS: AppState::new(...) — see VC-01.5 for actor start order
    AS-->>M: AppState (liveness_harness, kpi_compute_service, sqlite_kpi_repository, addrs)
    M->>GH: build client — GitHubConfig::from_env() (src/main.rs:397) — Err falls back to GitHubConfig::disabled() (src/main.rs:404)
    Note over GH: ADR-2115 — GitHub ingest is optional, off by default. Boot never depends on<br/>GITHUB_OWNER/GITHUB_REPO — the disabled() placeholder itself validates.<br/>token const GITHUB_TOKEN_ENV = PRIVATE_REPO_GITHUB_PAT (src/services/github/config.rs:23, read :28)<br/>the LOGSEQ_PRIVATE_REPO_GITHUB legacy alias was deleted (no longer read anywhere)
    M->>CS: source_from_env_with_github(enhanced_content_api) (src/main.rs:483)
    Note over CS: ADR-2114 — the CorpusSource port replaces a direct GitHub read. corpus_source_kind()<br/>(src/services/corpus_source/mod.rs:203) resolves CORPUS_SOURCE=local|github, default Local when<br/>VAULT_ROOT is set and non-empty (src/services/corpus_source/mod.rs:233), else GitHub.<br/>Local walks VAULT_ROOT on disk (LocalDirectorySource::from_env, local.rs:55) — a misconfigured<br/>local source logs an error and falls back to GitHubSource rather than failing boot<br/>(src/services/corpus_source/mod.rs:167-181).
    M->>CS: FileService::initialize_local_storage(settings, corpus_source_kind()) — Synced, or SkippedLocalCorpus when the corpus is local so no GitHub markdown mirror is pulled (src/main.rs:609-629)
    M->>SV: NaturalLanguageQueryService.with_jev(jev_client) — Jev typed-decision client, opt-in: the library default is off,<br/>the shared Compose environment sets VISIONCLAW_JEV default 1 for dev and production (docker-compose.unified.yml:24)<br/>and routes it through the shared agentbox proxy by default (x-system-one-environment, docker-compose.unified.yml:7-11,<br/>VISIONCLAW_JEV_ALLOW_CLOUD now defaults to 0 at :25, which only gates the local-only items, and NLQ is not one,<br/>crates/visionclaw-jev/src/config.rs:155-160). CONFIGURED: effective when the new agentbox image is activated<br/>and the container recreated (VisionClaw ADR-2148 accepted / complete / live, ADR-2148-enable-local-typed-decisions.md:5-7, matching docs/BASELINE-architecture.md:56-58) (src/main.rs:518-523)
    M->>SY: GithubSyncService::new(corpus_source, ...) (src/main.rs:486) — corpus ingest over CorpusSource, see VC-21
    RS->>RS: bootstrap_owner_from_env — RBAC_OWNER_PUBKEY_ENV (src/services/role_store.rs:643)
    alt no Owner assigned and RBAC_ALLOW_OWNERLESS unset
        RS-->>M: boot FAILS — "RBAC: no Owner assigned and RBAC_ALLOW_OWNERLESS not set" (src/main.rs:796-805)
        Note over RS: fail-closed, ADR-2026 — const RBAC_ALLOW_OWNERLESS_ENV src/services/role_store.rs:33
    else RBAC_ALLOW_OWNERLESS=1
        RS-->>M: warn and continue with no Owner (src/main.rs:789-794)
    end
    M->>RS: set_global_role_store(RoleStore) (src/main.rs:814)
    par pre-server service construction
        M->>SV: SchemaService, NaturalLanguageQueryService, PathfindingService
    and
        M->>SV: OntologyQueryService, OntologyMutationService, DecisionService
    and
        M->>SV: BriefingService, NostrPublisher, ValidationService, PhysicsService
    and
        M->>SV: presence_handler_state (PRD-008 XR), KpiComputeService, LivenessHarness
    end
    M->>SV: splat_store = open_store_from_env on spawn_blocking, awaited before bind (src/main.rs:891-898)
    Note over SV: ADR-2170 — every cached splat variant is re-hashed once at boot and a mismatch is left out of the listing.<br/>Fail-open: a missing or corrupt manifest serves an empty listing (src/handlers/splat_handler.rs:24, :37-50)
    opt feature solid-pod-embed
        M->>SV: init_solid_state (src/main.rs:904)
        M->>SV: ontology_pull::spawn_boot_pull(Arc::clone(&solid_state.storage)) (src/main.rs:911)
        Note over SV: ADR-2106 — pulls the published ontology release (a local file:// build under the dev Compose default,<br/>else the GitHub ontology-latest release) INTO the embedded pod at<br/>boot and re-checks on ONTOLOGY_PULL_INTERVAL_SECS (default 3600s). Fail-open: any error is<br/>logged and the pod keeps what it held. Detail see VC-01.15.
        M->>SV: pay config/ledger/exchange (src/main.rs:917)
        Note over SV: async init hoisted out of the worker factory so worker threads never block
    end
    M->>PR: assert_effective_profile_or_exit(EnvSnapshot::from_process(), BuildIdentity::current(), today) (src/main.rs:946)
    Note over PR: ADR-2038 boot-time profile assertion — runs BEFORE bind. Detail see VC-09.4
    PR-->>M: EffectiveProfile logged as summary + observed_flags (src/main.rs:952-955)
```

**Tension (VisionClaw ADR-2148 vs BASELINE):** resolved, re-read at ec785afa9 — the ADR frontmatter records activation live (ADR-2148-enable-local-typed-decisions.md:7) after the 2026-10-30 host dev deployment, and docs/BASELINE-architecture.md:56-58 now says the same: live since the 2026-10-30 host recreate, dev profile, cloud path enabled. The baseline was the stale side; its own exit condition (the recreate) had been met.

## VC-01.3 HttpServer worker factory and middleware stack order

> **Superseded** by ET-11.5 at 57e2960 (frozen at a33927b16f6c).

```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:172
    participant W as worker closure<br/>src/main.rs:989-1283
    participant A as App::new<br/>src/main.rs:1064
    participant REQ as inbound request

    Note over M,W: HttpServer::new(move || ...) runs the closure once per worker — .workers(4) (src/main.rs:1288)
    M->>W: spawn 4 workers
    W->>W: build Cors — CORS_ALLOWED_ORIGINS (src/main.rs:998), ALLOW_INSECURE_DEFAULTS (src/main.rs:1002) compile-time gated
    Note over W: ADR-06 D1 — a release binary cannot widen CORS via env, it must set CORS_ALLOWED_ORIGINS
    W->>A: App::new()
    A->>A: .wrap(Logger::default()) (src/main.rs:1065)
    A->>A: .wrap(cors) (src/main.rs:1066)
    A->>A: .wrap(Compress::default()) (src/main.rs:1067)
    A->>A: .wrap(TimeoutMiddleware::with_config(30s, override /api/admin/sync 600s)) (src/main.rs:1068)
    Note over A: actix applies .wrap in REVERSE registration order — the LAST wrap is OUTERMOST.<br/>So an inbound request meets TimeoutMiddleware first and Logger last.
    rect rgb(232,240,232)
    Note over A: /api scope only — src/main.rs:1144
    A->>A: .wrap(PublicDemoGuard::from_env()) (src/main.rs:1148)
    A->>A: .wrap(RbacGate::from_env()) (src/main.rs:1155)
    end
    rect rgb(232,236,244)
    Note over A: /api/settings scope only — src/main.rs:1161-1164
    A->>A: .wrap(RateLimit::per_minute(60)) (src/main.rs:1162)
    end
    Note over A: /api/graph carries its own scope limiter RateLimit::per_minute(600) plus<br/>tighter 120/min per-resource wraps — src/handlers/api_handler/graph/mod.rs:1724 and :1745-1761
    M->>M: .on_connect(socket_flow_handler::transport::capture_transport) keeps a dup of each connection fd so a /wss client that never reads can be closed from outside its session actor (src/main.rs:1284-1286)
    M->>M: .bind(&bind_address) (src/main.rs:1287) then .run() (src/main.rs:1289)
    REQ->>A: request order = Timeout → Compress → Cors → Logger → [PublicDemoGuard → RbacGate] → extractor → handler
    Note over REQ,A: request-time behaviour of each middleware see VC-03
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
        A3["metadata_addr"]
        A4["client_manager_addr"]
        A5["workspace_addr"]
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
        S11["briefing_service"]
        S12["nostr_publisher"]
        S13["validation_service"]
        S14["physics_service"]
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

## VC-01.5 AppState::new — actor start order and the coordinator re-bind
```mermaid
sequenceDiagram
    autonumber
    participant AS as AppState::new<br/>src/app_state.rs:363
    participant CC as ClientCoordinatorActor<br/>src/app_state.rs:673
    participant AB as AgentBeamActor<br/>src/app_state.rs:688
    participant MD as MetadataActor<br/>src/app_state.rs:808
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
    AS->>MD: MetadataActor::new(MetadataStore::new()).start() → metadata_addr
    AS->>GS: GraphServiceSupervisor::new(graph_adapter.clone()).with_readiness(graph_readiness).start() → graph_service_addr<br/>the GraphReadiness boot gate is built at src/app_state.rs:813, handed over :816, kept as AppState.graph_readiness (field :303)
    AS->>GS: SetClientCoordinatorAddr { ... } (src/app_state.rs:826)
    AS->>GS: SetAgentBeamAddr { addr: agent_beam_addr } (src/app_state.rs:830) — ADR-2142 amendment 2026-11-01: swarm rosters,<br/>/bots/data and the S5 payment projection now go to AgentBeamActor, not GraphStateActor (see VC-02.3, VC-02.20)
    AS->>AD: AgentDemoDirector::new(graph_actor_addr, client_manager_addr).start() → agent_demo_addr (src/app_state.rs:850-854, ADR-2142) — one server-side producer of 0x23 demo action frames, writes to the client coordinator only
    Note over CC,GS: INVARIANT (BASELINE Invariants) — the live ClientCoordinatorActor must be the one<br/>clients register with (registry not empty). The re-bind at src/app_state.rs:826 is what enforces it.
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

## VC-01.7 Health and readiness composition
```mermaid
sequenceDiagram
    autonumber
    participant K as k8s or Docker probe
    participant R as actix router
    participant L as liveness_probe<br/>src/handlers/consolidated_health_handler.rs
    participant D as readiness_probe<br/>src/handlers/consolidated_health_handler.rs
    participant U as unified_health_check<br/>src/handlers/consolidated_health_handler.rs
    participant P as check_physics_simulation

    Note over K,R: root probes are registered OUTSIDE the /api scope, so no RbacGate and no PublicDemoGuard
    K->>R: GET /healthz (src/main.rs:1127)
    R->>L: liveness_probe
    K->>R: GET /readyz (src/main.rs:1128)
    R->>D: readiness_probe
    Note over R: configure_routes (src/handlers/consolidated_health_handler.rs:506-521) ALSO registers<br/>/healthz and /readyz a second time inside /api, plus the /health scope
    K->>R: GET /api/health
    R->>U: unified_health_check (consolidated_health_handler.rs:509)
    K->>R: GET /api/health/physics
    R->>P: check_physics_simulation (consolidated_health_handler.rs:510)
    K->>R: POST /api/health/mcp/start → start_mcp_relay (consolidated_health_handler.rs:513)
    K->>R: GET /api/health/mcp/logs → get_mcp_logs (consolidated_health_handler.rs:514)
    Note over R: /api/health also collides with api_handler::config's own /health route<br/>(src/handlers/api_handler/mod.rs:113) — first registration wins, see VC-01.10
    Note over K,P: INVARIANT (BASELINE Invariants) — backend 4000, nginx 3001, Vite 5173,<br/>all inside visionclaw_container
    Note over R: also root-scope, also outside /api — GET /swagger-ui/{_:.*} via SwaggerUi (src/main.rs:1140)<br/>and GET /api-docs/openapi.json via openapi::ApiDoc::openapi (src/main.rs:1141)
```

**Open (wave 3, 2026-11-02):** which handler answers `GET /api/health` is settled by actix route matching at runtime, not by source. Source order suggests `api_handler::config` registers its `/health` resource first (`src/main.rs:1181`, `src/handlers/api_handler/mod.rs:113`), ahead of the consolidated `/health` scope (`src/main.rs:1203`), so the `unified_health_check` arrow in this panel is unconfirmed until a probe shows which body comes back.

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

## VC-01.10 Route table 2 — /api scope registration ORDER
```mermaid
flowchart TB
    S["web::scope('/api') — src/main.rs:1144"]
    S --> G1["wrap PublicDemoGuard::from_env — src/main.rs:1148"]
    G1 --> G2["wrap RbacGate::from_env — src/main.rs:1155"]
    G2 --> R1["1. POST /api/client-logs → client_log_handler::handle_client_logs<br/>src/main.rs:1157 — registered early to avoid scope conflicts, RBAC-allowlisted"]
    R1 --> R2["2. admin_rbac_handler::configure_routes<br/>src/main.rs:1159"]
    R2 --> R3["3. scope /settings + RateLimit::per_minute(60)<br/>settings::api::configure_routes — src/main.rs:1160-1164"]
    R3 --> R4["4. configure_ontology_derived_routes<br/>src/main.rs:1171"]
    R4 --> R5["5. configure_ontology_class_count_routes<br/>src/main.rs:1180"]
    R5 --> R6["6. api_handler::config — src/main.rs:1181"]
    R6 --> R7["7. workspace_handler::config — src/main.rs:1182"]
    R7 --> R8["8. admin_sync_handler::configure_routes — src/main.rs:1183"]
    R8 --> R9["9. validation_handler::config — src/main.rs:1184"]
    R9 --> R10["10. hexagonal group — see VC-01.12"]
    R10 --> R11["11. content group — see VC-01.13"]
    ORD["INVARIANT registration order — actix matches scopes in registration order by path segment<br/>and does NOT fall through a matched scope prefix. The broad /ontology scope inside<br/>api_handler::ontology::config would shadow /ontology/derived and /ontology/class-count to 404,<br/>so both MUST register before api_handler::config. Comments src/main.rs:1165-1179.<br/>Guarded by tests/resd_class_count_route.rs"]
    R4 --- ORD
    R5 --- ORD
    ORD2["same hazard inside /graph — actix claims the prefix for the FIRST web::scope('/graph'),<br/>so mixed-auth must live in ONE scope with per-resource .wrap()<br/>src/handlers/api_handler/graph/mod.rs:1719-1722"]
    R6 --- ORD2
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
    S --> P["configure_physics_routes<br/>scope /physics — src/handlers/physics_handler.rs:431<br/>POST start, stop, optimize, step, forces/apply, nodes/pin, nodes/unpin<br/>POST parameters, reset, settle-mode — GET status, settle-mode"]
    S --> SC["configure_schema_routes<br/>scope /schema — src/handlers/schema_handler.rs:281<br/>GET '', /llm-context, /node-types, /edge-types<br/>GET /node-types/{type}, /edge-types/{type}"]
    S --> NL["configure_nl_query_routes<br/>scope /nl-query — src/handlers/natural_language_query_handler.rs:236<br/>POST /translate, /explain, /validate — GET /examples"]
    S --> PF["configure_pathfinding_routes<br/>scope /pathfinding — src/handlers/semantic_pathfinding_handler.rs:153<br/>POST /semantic-path, /query-traversal, /chunk-traversal<br/>each runs over caller_view, the caller's visible graph (:46, :76, :108), see VC-19"]
    S --> SM["configure_semantic_routes<br/>scope /semantic — src/handlers/semantic_handler.rs:403<br/>POST /communities, /centrality, /shortest-path, generate-constraints, /cache/invalidate<br/>GET /statistics<br/>for a gated caller communities and shortest paths are computed over the view (:89, :191),<br/>centrality is cut to visible positions (:132-133), see VC-19"]
    S --> IN["REMOVED ADR-2066 — configure_inference_routes<br/>the /api/inference scope was deleted, comment block at src/main.rs:1196-1200<br/>every handler extracted an InferenceService that was never<br/>registered as app data, so each route 500'd at the extractor<br/>live reasoning path is GitHubSyncService::run_post_sync_reasoning"]
    S --> JV["configure_jev_routes<br/>scope /jev — src/handlers/jev_handler.rs:118<br/>GET /status, POST /command, POST /palette, POST /edge (review-only, authority none, writes nothing: src/handlers/jev_handler.rs:64-75, route :122) — authenticated, bounded and fail-open:<br/>any failure answers 200 used:false, and with VISIONCLAW_JEV off the routes answer used:false without a request (the Compose deployment opts in)<br/>registered at src/main.rs:1193"]
    S --> HE["consolidated_health_handler::configure_routes<br/>scope /health — src/handlers/consolidated_health_handler.rs:506<br/>GET '', /physics — scope /mcp POST /start, GET /logs<br/>plus a second /healthz and /readyz at :520-521"]
    S --> ME["metrics_handler::configure_routes<br/>GET /api/metrics — src/handlers/metrics_handler.rs:48"]
    S --> MM["configure_multi_mcp_routes<br/>scope /multi-mcp — src/handlers/multi_mcp_websocket_handler.rs:867<br/>GET /ws only (the /status and /refresh stubs were deleted under ADR-2091)<br/>the upgrade hands the socket AppState.multi_mcp_discovery (src/handlers/multi_mcp_websocket_handler.rs:861)"]
    N["port and adapter hops behind these routes see VC-07 — GPU internals see VC-10"]
    S --- N
```

## VC-01.13 Route table 5 — content, governance and observability groups

> **Superseded** by ET-11.5 at 57e2960 (frozen at a33927b16f6c).

```mermaid
flowchart LR
    S["/api scope — src/main.rs:1144-1282"]
    S --> PG["scope /pages + pages_handler::config<br/>src/main.rs:1211, src/handlers/pages_handler.rs:188 — GET ''"]
    S --> BO["scope /bots + api_handler::bots::config<br/>src/main.rs:1212"]
    S --> BV["bots_visualization_handler::configure_routes<br/>scope /visualization — src/handlers/bots_visualization_handler.rs:472<br/>GET /agents/ws, GET snapshot, POST initialize<br/>plus POST /bots/mock-agents at :487"]
    S --> GE["configure_graph_export_routes<br/>scope /graph-export — src/handlers/graph_export_handler.rs:355<br/>POST '', /share, /publish — GET /shared/{id}, /stats — DELETE /shared/{id}<br/>one handler over the share store, built before HttpServer::new (src/main.rs:984-987), mounted at :1215"]
    S --> OA["configure_ontology_agent_routes<br/>scope /ontology-agent — src/handlers/ontology_agent_handler.rs:468<br/>POST /discover, /read, /query, /traverse, /validate, /check — GET /status (:471-477)<br/>POST /propose — RETIRED (ADR-2116): always 410 Gone, no auth or rate-limit,<br/>names vault propose as the replacement"]
    S --> DE["configure_decision_routes<br/>scope /decisions — src/handlers/decision_handler.rs:323<br/>GET /{urn}/trace — nested scope /record POST '' — PRD-022 W-B / ADR-048"]
    S --> SO["configure_solid_routes<br/>src/handlers/solid_proxy_handler.rs:1787 (registers nothing without solid-pod-embed, :1835, ADR-2067)<br/>re-exported at src/handlers/mod.rs:117 — see VC-05"]
    S --> SPL["configure_splat_routes, mounted at src/main.rs:1229 (ADR-2170)<br/>scope /splats — src/handlers/splat_handler.rs:105-109<br/>GET '' lists admitted assets, GET /blob/{address} serves one content-addressed variant<br/>no RequireAuth wrap, the /api scope RbacGate only"]
    S --> IG["configure_image_gen_routes<br/>scope /image-gen — src/handlers/image_gen_handler.rs:903<br/>GET /health, /status/{job_id} — POST /submit, /agent-submit<br/>graph chosen by IMAGE_GEN_MODEL :82 — MiniMax H3 default, FLUX 2 opt-in"]
    S --> BR["configure_briefing_routes<br/>scope /briefs — src/handlers/briefing_handler.rs:118<br/>POST '' submit_brief, POST /{brief_id}/debrief"]
    S --> MF["configure_memory_flash_routes<br/>POST /api/memory-flash and the batch route<br/>src/handlers/memory_flash_handler.rs:145-148"]
    S --> EP["configure_enrichment_proposals_routes<br/>POST /api/enrichment-proposals/{id}/decide<br/>src/handlers/enrichment_proposals_handler.rs:782"]
    S --> MC["configure_memory_cloud_routes<br/>src/main.rs:1242, src/handlers/memory_cloud_handler.rs:261<br/>GET /api/memory-cloud, /memory-cloud/vectors, /memory-cloud/health — POST /memory-cloud/query<br/>behind admit_power_user and a per-pubkey RateLimit, one shared MemoryCloudService — see VC-38"]
    S --> BI["configure_broker_inbox_routes<br/>scope /broker — src/handlers/broker_inbox_handler.rs:261<br/>GET /inbox, GET /cases/{id}, POST decide_as_operator — WS-12"]
    S --> IW["configure_ingest_writeback_routes<br/>POST /api/ingest/writeback — src/handlers/ingest_writeback_handler.rs:104 — GOV-4"]
    S --> LV["configure_liveness_routes<br/>scope /canary — src/handlers/liveness_harness_handler.rs:263<br/>POST /register, POST /observe/{canary_id}, GET /status — RES-a"]
    S --> KP["configure_kpi_routes<br/>scope /kpi — src/handlers/kpi_handler.rs:49<br/>GET /summary, GET /lineage/{snapshot_id} — REC-4 ADR-043"]
    S --> IL["configure_insight_loop_routes<br/>scope /insight-loop — src/handlers/insight_loop_handler.rs:91<br/>GET /trace, GET /trace/{case_id} — REC-10 PRD-023 WP-12"]
    S --> TR["configure_trace_routes<br/>GET /api/trace — src/handlers/trace_handler.rs:76<br/>REC-11 joins agent-events and broker decisions on did:nostr"]
    S --> LA["configure_layout_routes<br/>scope /layout — src/handlers/layout_handler.rs:363<br/>GET /modes, /status, /zones — POST /mode, /radial, /zones, /reset — ADR-031<br/>POST /mode carries RateLimit::per_minute(60), a full physics write (ADR-2140, :367-371)"]
    N["handler internals for this group see VC-04 and VC-05"]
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

**What it shows.** Successor to the frozen VC-01.2 for the part that changed, re-read at visionclaw bc6ac309e: the baseline no longer says activation came "with the cloud path enabled by `VISIONCLAW_JEV_ALLOW_CLOUD=1`" (corrected in its 0.4.7). The rest of phase 2 (GitHub client, CorpusSource, RBAC owner bootstrap, service construction, profile assertion) is unchanged at bc6ac309e: of the lines VC-01.2 cites, only the baseline passage moved between 4900ec60b and bc6ac309e, so VC-01.2 still describes the rest at its frozen revision.

**Debt:** the Compose default still sends every System One item to `http://agentbox:8094/v1/systemone` (`docker-compose.unified.yml:9`), and the launcher keeps that default unless `STRATUM_DECISIONS` is `local` or `openjev` (`scripts/launch.sh:414-423`). Agentbox is retired, so on a default launch no proxy answers at that address. VisionClaw ADR-2148 still records the route as live through the agentbox proxy (`docs/adr/ADR-2148-enable-local-typed-decisions.md:5-7`), and the baseline still names it as the selected backend (`docs/BASELINE-architecture.md:52`). Model errors keep the previous behaviour (`docs/BASELINE-architecture.md:55`), so the expected effect is that every item takes its non-judge fallback; that is inferred, not run. Close it by making the Stratum route the default or by recording the external route as inactive.
