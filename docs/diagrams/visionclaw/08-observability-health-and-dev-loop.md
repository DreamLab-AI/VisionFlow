---
id: VC-08
title: Observability, liveness canaries, health composition and the dev/production build loop
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/SECURITY-profiles.md
adrs: [ADR-2008, ADR-2026, ADR-2037, ADR-2038, ADR-2049, ADR-2093]
sources:
  - ../project/docs/BASELINE-architecture.md
  - ../project/src/main.rs
  - ../project/src/telemetry/agent_telemetry.rs
  - ../project/src/handlers/metrics_handler.rs
  - ../project/src/handlers/consolidated_health_handler.rs
  - ../project/src/handlers/liveness_harness_handler.rs
  - ../project/src/services/liveness_harness.rs
  - ../project/src/services/canary_nostr_tap.rs
  - ../project/src/adapters/sqlite_canary_repository.rs
  - ../project/src/app_state.rs
  - ../project/scripts/rust-backend-wrapper.sh
  - ../project/Cargo.toml
  - ../project/scripts/lib/build-inputs.sh
  - ../project/scripts/lib/dev-inputs.sh
  - ../project/scripts/dev-entrypoint.sh
  - ../project/src/utils/agent_key.rs
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/supervisord.dev.conf
  - ../project/supervisord.production.conf
  - ../project/Dockerfile.unified
  - ../project/Dockerfile.production
  - ../project/src/config/security_profile.rs
  - ../project/crates/visionclaw-gpu/build.rs
  - ../project/build.rs
  - ../project/docker-compose.unified.yml
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

## For developers

How the server reports on itself: what `/healthz` and `/readyz` actually check (VC-08.1), the knowledge-graph watchdog that drives the `kg_backend_up` gauge (VC-08.2), the liveness canary register and its Nostr tap (VC-08.3 to VC-08.5), and the ADR-2008 development restart loop with its build-input inventory (VC-08.9, VC-08.10). Image builds and the ADR-2037 dev-auth exclusion are in VC-08.11. At 809a859aa `/api/health` and `/api/health/physics` state the caller's view counts rather than the whole graph's (VC-08.1); nothing else in this topic changed mechanism. At 4900ec60 `/api/metrics` loses its event-bus counters with the deleted bus (VC-08.3). Re-read at a33927b16 (local `main`): citations re-anchored. The build-input globs now also count `federation-kinds.json`, the frozen copy the URI translator embeds now that neither the image nor the dev mounts carry `agentbox/schema` (VC-08.10).

## For the business

This is how operators know the server is alive and its knowledge graph reachable, and how each part of the estate proves it still works end to end. It also covers how a developer's code change reaches the running development server, and where that loop can miss a change and leave stale code running.

## VC-08.1 Health and readiness — what each probe actually asserts
```mermaid
sequenceDiagram
    autonumber
    participant K as probe caller
    participant L as liveness_probe<br/>src/handlers/consolidated_health_handler.rs
    participant R as readiness_probe<br/>src/handlers/consolidated_health_handler.rs
    participant AS as AppState::get_degraded_reason<br/>src/app_state.rs
    participant U as unified_health_check<br/>src/handlers/consolidated_health_handler.rs:81

    K->>L: GET /healthz
    L-->>K: 200 {"status":"alive"} — unconditional, no state read
    Note over L: liveness answers even while every subsystem is down — it proves only that the process runs
    K->>R: GET /readyz
    R->>AS: get_degraded_reason()
    alt Some(reason)
        AS-->>R: degraded
        R-->>K: 503 {"status":"not_ready","reason":reason}
        Note over R,AS: doc comment — 503 if critical subsystems (e.g. the Oxigraph store) are unavailable
    else None
        AS-->>R: healthy
        R-->>K: 200 {"status":"ready"}
    end
    K->>U: GET /api/health, OptionalAuth caller (consolidated_health_handler.rs:83-85)
    U->>U: check_service_metrics, nodes, edges and metadata through caller_graph_counts (consolidated_health_handler.rs:200-210)
    Note over U: ADR-060: a caller whose view hides nodes gets the counts of that view, a full-access caller the<br/>whole-graph numbers and the store's row count (consolidated_health_handler.rs:65-79). GET /health/physics does the same (:353)
    U-->>K: composed health JSON with a `status` field, which the counts never change (consolidated_health_handler.rs:111-124)
    Note over U: DEBT: caller_graph_counts builds the caller's view twice, once in gate_for_graph_with<br/>and again in visible_counts (consolidated_health_handler.rs:74-77)
    Note over U: this is the endpoint the KG watchdog self-polls — see VC-08.2
    Note over K,U: registration — root /healthz and /readyz at src/main.rs:1127-1128 (outside /api, so no<br/>RbacGate and no PublicDemoGuard) — a second /api/healthz and /api/readyz pair for back-compat<br/>at src/handlers/consolidated_health_handler.rs:520-521. See VC-01.7
```

## VC-08.2 KG watchdog — the self-poll that drives kg_backend_up
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:1296-1311
    participant W as run_kg_watchdog<br/>src/services/liveness_harness.rs:444
    participant P as probe_once
    participant V as health_verdict<br/>src/services/liveness_harness.rs:505-507
    participant H as LivenessHarness::record_kg_state<br/>src/services/liveness_harness.rs:422

    M->>W: tokio::spawn(run_kg_watchdog(harness, self_url, period))
    Note over M,W: VISIONCLAW_SELF_URL default http 127.0.0.1 port (src/main.rs:1298-1299)<br/>VISIONCLAW_KG_WATCHDOG_SECS default 30 (src/main.rs:1300-1303)
    loop every period (default 30s)
        W->>P: GET {self_url}/api/health
        Note over P: this server IS the KG backend — the watchdog polls itself
        P->>V: health_verdict(is_success, json)
        alt transport failed (is_success false)
            V-->>W: DOWN
            Note over V: a non-2xx or transport error is backend loss so an outage cannot latch the gauge UP
        else 2xx with status == "unhealthy"
            V-->>W: DOWN
        else 2xx with an unparseable body
            V-->>W: DOWN (src/services/liveness_harness.rs:517)
        else 2xx with status present and not "unhealthy"
            V-->>W: UP
        else 2xx, valid JSON, no status field
            V-->>W: UP
            Note over V: a terse healthy response counts as UP (:500-503)
        end
        W->>H: record_kg_state(up)
        alt state CHANGED since the last poll
            H->>H: log "kg_backend_up: X -> Y (watchdog self-poll /api/health)" (:429)
            H->>H: observe(CANARY_KG, evidence) (:433)
            Note over H: CANARY-VC-RESA-KG (src/services/liveness_harness.rs:32)<br/>fires on observed CHANGE, not on every tick (:421)
        else unchanged
            H-->>W: no canary fired
        end
    end
    Note over H: the gauge is tri-state — KG_UNKNOWN 0, KG_UP 1, KG_DOWN 2 (:263-265)<br/>kg_backend_up() returns None until the first poll (:408-410)
```

## VC-08.3 LivenessHarness — the canary registry and observation surface
```mermaid
sequenceDiagram
    autonumber
    participant B as boot
    participant LH as LivenessHarness<br/>src/services/liveness_harness.rs:293
    participant DB as SqliteCanaryRepository<br/>src/adapters/sqlite_canary_repository.rs
    participant API as /api/canary routes<br/>src/handlers/liveness_harness_handler.rs:263

    B->>LH: LivenessHarness::new(repo) (src/services/liveness_harness.rs:300)
    par seeding by priority band
        B->>LH: seed_p0_canaries() (src/services/liveness_harness.rs:329) — P0_CANARIES (:46)
    and
        B->>LH: seed_p1_canaries() (src/services/liveness_harness.rs:355) — P1_CANARIES (:161)
    and
        B->>LH: seed_p2_canaries() (src/services/liveness_harness.rs:385) — P2_CANARIES (:222)
    end
    LH->>DB: register(CanaryRegistration)
    Note over LH,DB: each entry is a 4-tuple (id, description, kind, priority) — kind "standing" for the wire probes
    API->>LH: POST /api/canary/register (:264) → register (liveness_harness_handler.rs:102)
    API->>LH: POST /api/canary/observe/{canary_id} (:265) → observe (:140)
    API->>LH: GET /api/canary/status (:266) → status (:244), body built by status_body (:213)
    LH->>DB: append fire-log row
    Note over LH: FRESHNESS_WINDOW_MS = 30 * 24 * 60 * 60 * 1000 (:41) — a 30-day staleness horizon
    Note over LH: current_sha() (:278) stamps each observation, from VISIONCLAW_GIT_SHA (:279)
    Note over API: VISIONCLAW_AGENT_KEY is read by the handler at src/handlers/liveness_harness_handler.rs:41 and checked by<br/>crate::utils::agent_key::check_agent_key (handler :46, src/utils/agent_key.rs:13) — fail closed, subtle::ConstantTimeEq (ADR-2093).<br/>The handler's former local constant_time_eq fold is gone. Env register see VC-09.10
    Note over API: OPT-IN — when the Jev health-triage item is on (VISIONCLAW_JEV_HEALTH_TRIAGE, crates/visionclaw-jev/src/config.rs:134) and the state<br/>is degraded and Jev answers confidently, status_body (src/handlers/liveness_harness_handler.rs:213) adds a jev_triage field beside the unchanged probe fields.<br/>It is labelled a hypothesis for an operator, never a verdict (jev_health in liveness_harness_handler.rs:175, off in the library, on under Compose via docker-compose.unified.yml:24 and routed through the shared agentbox proxy (docker-compose.unified.yml:7-11), ADR-2148)
    Note over B: sibling boot-time singleton — AgentTelemetryLogger (src/telemetry/agent_telemetry.rs:20) lives<br/>in a OnceCell (:303), init_telemetry_logger(log_dir, 100) called once from main.rs:282 (returns early without creating<br/>a sink when TELEMETRY_ENABLED is set to anything but 1 or true, src/telemetry/agent_telemetry.rs:309-311, telemetry_enabled :326), and every<br/>caller reaches it via src/telemetry/agent_telemetry.rs:335-336 get_telemetry_logger() Option —<br/>client_coordinator_actor.rs, gpu/gpu_manager_actor.rs, gpu/force_compute_actor.rs,<br/>services/mcp_relay_manager.rs and handlers/client_log_handler.rs all silently no-op if it is never initialised or telemetry is disabled
    Note over API: GET /api/metrics (handlers/metrics_handler.rs:26) composes uptime and active_connections (:30-31)<br/>plus a circuit_breakers field that is HARDCODED EMPTY (:33-36) — no global breaker registry is wired<br/>into AppState yet, so that part of the response can never be non-empty today. REMOVED (VisionClaw 745a46f12):<br/>the event_bus counters and collect_event_bus_metrics went with the deleted event bus (MetricsResponse, :16-20)
```

## VC-08.4 Canary identifier register
```mermaid
flowchart TB
    P0["P0_CANARIES — src/services/liveness_harness.rs:46"]
    P0 --> P0A["CANARY-VC-COM14-DID — selected node addressable by a verified did:nostr<br/>Schnorr challenge at selection, kind standing"]
    P0 --> P0B["CANARY_REC2_CASE = CANARY-VC-REC2-CASE (:37)<br/>broker new_case then case_decided on the multiplexed graph socket"]
    P0 --> P0C["CANARY_KG = CANARY-VC-RESA-KG (:32) — driven by the watchdog, see VC-08.2"]
    P1["P1_CANARIES — src/services/liveness_harness.rs:161"]
    P1 --> P1A["CANARY_COM15_PTT :89 · CANARY_D2_STEER :95 · CANARY_D8_OBS :100<br/>CANARY_D1_BEAM :106 · CANARY_REC3_CTC :112 · CANARY_REC4_KPI :117"]
    P2["P2_CANARIES — src/services/liveness_harness.rs:222"]
    P2 --> P2A["CANARY_RESD_COUNT :122 · CANARY_V3_REPAIR :129 · CANARY_REC10_LOOP :136<br/>CANARY_REC11_TRACE :143 · CANARY_M4_RAY :149 · CANARY_COM18_INTERV :155"]
    G["kg_backend_up gauge states — KG_UNKNOWN 0, KG_UP 1, KG_DOWN 2 (:263-265)"]
    P0C --- G
    N["each constant maps to a subsystem canary in the estate review — the wire crossings<br/>are recorded via observe() on the standing wire rather than at seed time (:354, :381)"]
    P1 --- N
```

## VC-08.5 Canary Nostr tap — the relay-side observation path
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:1328-1335
    participant T as CanaryNostrTap::from_env<br/>src/services/canary_nostr_tap.rs:245
    participant R as Nostr relay
    participant E as TapEvent::from_value<br/>src/services/canary_nostr_tap.rs:88
    participant D as map_event_to_observation<br/>src/services/canary_nostr_tap.rs:155
    participant LH as LivenessHarness.observe

    alt CANARY_TAP_RELAY_URL is set (canary_nostr_tap.rs:246)
        M->>T: from_env(harness)
        T-->>M: Some(tap)
        M->>T: tokio::spawn(tap.run()) (main.rs:1331)
    else unset
        M->>M: log "canary Nostr tap not started"
    end
    loop reconnect with exponential backoff
        T->>R: subscribe, SUBSCRIPTION_ID = "canary-tap" (:64)
        Note over T,R: INITIAL_BACKOFF 1s (:62) to MAX_BACKOFF 60s (:63)
        R-->>T: event, kind LIVENESS_CANARY_KIND = 1 (:58), tag "liveness-canary" (:60)
        T->>E: TapEvent::from_value(obj, sig_verified)
        alt not a well-formed tap event
            E-->>T: None — dropped
        end
        T->>D: map_event_to_observation(ev, allowed_pubkeys)
        Note over D: allowed set from CANARY_TAP_ALLOWED_PUBKEYS (:256)
        alt pubkey not allowed or signature unverified
            D-->>T: rejected TapDecision
        else accepted
            D-->>T: observation
            T->>LH: observe — the SAME path the HTTP route uses
        end
    end
    Note over M,LH: RES-a / WP-11 AC3 / ADR-130 D3 — this lets Nostr-only repositories (nostr-rust-forum,<br/>solid-pod-rs) fire canaries they cannot POST over HTTP. Detached task, fail-open.
```

## VC-08.9 ADR-2008 dev restart loop — the timestamp-gated wrapper
```mermaid
sequenceDiagram
    autonumber
    participant SV as supervisord<br/>supervisord.dev.conf:33-46
    participant WR as rust-backend-wrapper.sh<br/>scripts/rust-backend-wrapper.sh
    participant NV as nvidia-smi
    participant DI as dev-inputs.sh<br/>scripts/lib/dev-inputs.sh
    participant BI as build-inputs.sh<br/>scripts/lib/build-inputs.sh
    participant CG as cargo
    participant BIN as visionclaw-server

    Note over SV: program rust-backend — command /app/scripts/rust-backend-wrapper.sh<br/>autostart, autorestart, startretries 3, startsecs 10, stopwaitsecs 30
    Note over SV: env RUST_LOG, RUST_BACKTRACE=1, SYSTEM_NETWORK_PORT=4000, MCP_TCP_PORT=9500,<br/>MCP_TRANSPORT=tcp, CLAUDE_FLOW_HOST=multi-agent-container, DOCKER_ENV=1
    SV->>WR: exec
    WR->>NV: nvidia-smi --query-gpu=compute_cap
    alt detected
        NV-->>WR: e.g. 89
        WR->>WR: export CUDA_ARCH=89 — ALWAYS prefer runtime detection over .env
        opt .env CUDA_ARCH differs
            WR->>WR: warn "WARNING: .env CUDA_ARCH=X != GPU sm_Y. Overriding."
        end
    else nvidia-smi failed
        WR->>WR: export CUDA_ARCH=${CUDA_ARCH:-75} with a warning
    end
    WR->>WR: BUILD_FEATURES default "gpu,ontology,dev-auth" (scripts/rust-backend-wrapper.sh:42)
    Note over WR: the feature set is part of the binary's identity — a change must rebuild<br/>even when no file changed, so it feeds the stamp signature
    WR->>WR: RUST_BINARY = $APP_ROOT/target/dev-runtime/visionclaw-server (scripts/rust-backend-wrapper.sh:39)
    WR->>WR: export CARGO_PROFILE_DEV_RUNTIME_DEBUG_ASSERTIONS=true (scripts/rust-backend-wrapper.sh:45)
    WR->>WR: BUILD_STAMP = $APP_ROOT/target/.visionclaw-dev-runtime-build-stamp (scripts/rust-backend-wrapper.sh:46)
    Note over WR: INVARIANT (2026-09-07, ADR-2038) — the dev launcher builds profile dev-runtime<br/>(Cargo.toml:327-330, inherits release but keeps debug-assertions and overflow-checks, ADR-2156 also sets lto off, codegen-units 256 and incremental, Cargo.toml:331-333),<br/>NOT --release. Optimisation without letting a dev-auth artefact present itself as a<br/>production build to the boot-time profile assertion. The assertion override is exported<br/>so the identity is pinned rather than inherited
    alt SKIP_RUST_REBUILD != true
        WR->>DI: dev_inputs_install (scripts/rust-backend-wrapper.sh:91)
        Note over WR,DI: ADR-2008 2026-10-07 amendment — Cargo.toml, Cargo.lock, build.rs and the Vite root files reach /app by COPY<br/>from the read-only /app/.dev-inputs mount that the host publishes and stamps with launch.sh (scripts/lib/dev-inputs.sh:12-17),<br/>never by a single-file bind mount that pins a stale inode after a git operation. A missing or mismatched stamp makes the wrapper<br/>log FATAL and exit 1 (scripts/rust-backend-wrapper.sh:91-94) rather than build something stale. The stamp's source_sha is logged (scripts/rust-backend-wrapper.sh:95)
        WR->>BI: needs_rebuild(RUST_BINARY, /app, BUILD_STAMP, BUILD_FEATURES)
        BI-->>WR: 0 build / 1 skip, plus a one-line reason
        alt skip
            WR->>WR: log "Skipping cargo: binary is up to date"
        else build
            WR->>CG: cargo_build, which runs cargo build --locked --profile dev-runtime --features "$BUILD_FEATURES" (scripts/rust-backend-wrapper.sh:111, body :66)
            Note over WR,CG: the container builds --locked against the host's committed Cargo.lock and never resolves dependencies itself,<br/>a stale lock logs FATAL with the remedy and exits 1 without wiping the target cache (scripts/rust-backend-wrapper.sh:69-73)
            alt success
                CG-->>WR: ok
                WR->>BI: write_build_stamp(BUILD_STAMP, BUILD_FEATURES)
            else failure
                WR->>WR: rm -f BUILD_STAMP — a failed build leaves a stamp describing an environment no binary exists for
                WR->>CG: cargo clean --profile dev-runtime -p visionclaw-server (root package only, never a full cargo clean, ADR-2156, scripts/rust-backend-wrapper.sh:119-124) then retry cargo_build (:125)
                alt retry fails
                    WR-->>SV: log FATAL then exit 1
                end
            end
        end
    else SKIP_RUST_REBUILD=true
        WR->>WR: RUST_BINARY=$APP_ROOT/visionclaw-server (scripts/rust-backend-wrapper.sh:136)
    end
    alt binary missing
        WR-->>SV: ERROR then exit 1
    end
    WR->>BIN: exec "${RUST_BINARY}" (scripts/rust-backend-wrapper.sh:145)
    Note over SV,BIN: sibling programs — nginx (supervisord.dev.conf:8), dev-inputs-sync (:19-31, runs dev-inputs.sh --watch, the same<br/>copy-from-.dev-inputs loop, so Vite stays live) and vite-dev (:48). dev-entrypoint.sh runs dev-inputs.sh --once before supervisord starts (scripts/dev-entrypoint.sh:156)<br/>vite env NODE_ENV=development, VITE_DEV_SERVER_PORT=5173, VITE_API_PORT=4000,<br/>VITE_HMR_PORT=24678, VITE_DEV_MODE_AUTH=true
```

## VC-08.10 ADR-2008 build-input inventory — what counts as a build input
```mermaid
flowchart TB
    NR["needs_rebuild(binary, root, stamp, features)<br/>scripts/lib/build-inputs.sh:123 — rebuild is the SAFE DEFAULT"]
    NR --> C1{"binary file exists?"}
    C1 -->|no| B1["BUILD — 'no binary at PATH'"]
    C1 -->|yes| C2["latest_build_input_mtime(root) :81"]
    C2 --> C3{"latest == 0?"}
    C3 -->|yes| B2["BUILD — 'no build inputs found (refusing to trust the binary)'"]
    C3 -->|no| C4{"bin_mtime <= latest?"}
    C4 -->|yes| B3["BUILD — 'build input newer than binary'"]
    C4 -->|no| C5{"stamp file exists?"}
    C5 -->|no| B4["BUILD — 'no build stamp (build environment unverifiable)'"]
    C5 -->|yes| C6{"stamp == build_env_signature(features)?"}
    C6 -->|no| B5["BUILD — 'build environment changed (was X, now Y)'"]
    C6 -->|yes| SK["SKIP — 'binary is up to date, environment unchanged'"]
    GLOB["BUILD_INPUT_NAME_GLOBS :45<br/>*.rs (incl. every crate build.rs) · *.cu *.cuh *.ptx<br/>federation-kinds.json (embedded by the URI translator, :41) · Cargo.toml (root AND crate manifests) · Cargo.lock<br/>rust-toolchain · rust-toolchain.toml · config.toml"]
    PRUNE["BUILD_INPUT_PRUNE_DIRS :35 — target node_modules .git .venv dist .dev-inputs<br/>(the published copies are installed into /app, so walking the directory would double-count them)"]
    ENVV["BUILD_INPUT_ENV_VARS :49 — CUDA_ARCH CUDA_PATH DOCKER_ENV CARGO_BUILD_FEATURES<br/>plus CARGO_PROFILE_DEV_RUNTIME_DEBUG_ASSERTIONS, added 2026-09-07 so a flipped<br/>assertion override invalidates the binary with no file touched.<br/>DRIFT — the comment (:47-48) says the build scripts declare all of these, they do not — see the Drift note below"]
    C2 --- GLOB
    C2 --- PRUNE
    C6 --- ENVV
    SIG["build_env_signature :95 renders an UNSET variable explicitly as &lt;unset&gt;<br/>so unset and empty stay distinguishable — this is what makes a GPU swap<br/>(CUDA_ARCH 75 to 89) or a feature-set edit visible with no file touched"]
    ENVV --- SIG
    HOLES["the two holes this file closed (:9-13) — the original heuristic globbed only the ROOT<br/>Cargo.toml/Cargo.lock/build.rs so a CRATE manifest edit left a stale binary running,<br/>and globbed *.cu under /app/src only so a crate CUDA kernel edit was missed"]
    GLOB --- HOLES
    DIV["DIVERGENCE (BASELINE 2026-09-04 development acceptance, BASELINE-architecture.md:491) — ADR-2008 is PARTIAL.<br/>Normal development startup uses this timestamp-gated wrapper, with demonstrated<br/>misses for crate CUDA and manifest edits. The 2026-09-04 text predates the .dev-inputs<br/>publish-and-verify path (VC-08.9), which the doc does not mention."]
    NR --- DIV
```

**Drift:** `BUILD_INPUT_ENV_VARS` is introduced as the variables "the build scripts declare as `rerun-if-env-changed`" (`../project/scripts/lib/build-inputs.sh:47-49`), and the header says both build scripts declare `CUDA_ARCH`, `DOCKER_ENV` and `CARGO_FEATURE_GPU` (`:15-17`). At this revision the root `build.rs` declares `CARGO_FEATURE_GPU`, `CUDA_ARCH` and `DOCKER_ENV` (`../project/build.rs:43-45`). `crates/visionclaw-gpu/build.rs` declares `CUDA_ARCH`, `CUDA_PATH`, `NVCC_CCBIN`, `CUDAHOSTCXX` and `DOCKER_ENV` (`../project/crates/visionclaw-gpu/build.rs:50-54`), so the GPU crate does not declare `CARGO_FEATURE_GPU`. No build script declares `CARGO_BUILD_FEATURES` or `CARGO_PROFILE_DEV_RUNTIME_DEBUG_ASSERTIONS`. Those two are the wrapper's own identity inputs, and putting them in the stamp is still correct.

## VC-08.11 Image builds and the dev-auth exclusion (ADR-2037)
```mermaid
sequenceDiagram
    autonumber
    participant DU as Dockerfile.unified
    participant DP as Dockerfile.production
    participant SD as supervisord.dev.conf
    participant SP as supervisord.production.conf
    participant WR as rust-backend-wrapper.sh
    participant RT as running binary

    rect rgb(232,240,232)
    Note over DU,SD: development image
    DU->>DU: cargo build --release --features gpu (Dockerfile.unified:184 and :207)
    DU->>SD: COPY supervisord.dev.conf ./supervisord.dev.conf (Dockerfile.unified:302)
    SD->>WR: program rust-backend runs the wrapper at container start
    WR->>RT: cargo build --profile dev-runtime --features "gpu,ontology,dev-auth" then exec (scripts/rust-backend-wrapper.sh:66)
    Note over WR,RT: dev-auth is added at CONTAINER START by the wrapper's BUILD_FEATURES default,<br/>not at image-build time. The image layer itself carries no dev-auth binary.
    Note over WR,RT: INVARIANT (ADR-2037 CI gate, 2026-09-09) — the positive control now greps either<br/>scripts/dev-entrypoint.sh OR scripts/rust-backend-wrapper.sh for dev-auth, because the<br/>rebuild moved into the wrapper and dev-entrypoint.sh no longer names the feature. The gate<br/>also fails if prod-entrypoint.sh or Dockerfile.production ever invokes the wrapper, whose<br/>default BUILD_FEATURES carry dev-auth — scripts/rust-backend-wrapper.sh:42
    end
    rect rgb(244,236,236)
    Note over DP,SP: production image
    DP->>DP: cargo build --release (Dockerfile.production:164) — NO --features, so no dev-auth
    DU->>SP: COPY supervisord.production.conf in the unified file's production stage (Dockerfile.unified:408) — Dockerfile.production copies no supervisord config
    DP->>RT: the shipped binary is a production artefact
    Note over RT: ADR-2037 — with dev-auth absent, every bypass codepath is #[cfg]-stripped.<br/>enforce_release_env_hygiene becomes the real impl (src/main.rs:118) rather than the stub (:169)
    end
    RT->>RT: enforce_release_env_hygiene() at src/main.rs:209 — see VC-09.3
    RT->>RT: assert_effective_profile_or_exit() at src/main.rs:946 — see VC-09.4
    Note over RT: ADR-2038 — BuildIdentity::current() reports dev_auth true for a dev-auth artefact, which is<br/>itself the finding DevAuthFeatureInArtefact (src/config/security_profile.rs:275) when the artefact is NOT a debug build<br/>(src/config/security_profile.rs:519-520). A release dev-auth binary promoted to production refuses to bind at all.
    Note over DP,RT: PARTLY RESOLVED ADR-2049 — the production warm-up stage used to run cargo build --release || true twice,<br/>so a broken lockfile or an uncompilable dependency produced a green layer. It now gates on<br/>cargo fetch --locked (Dockerfile.production:100, must succeed). The stub-stage build pipes into tail with no pipefail<br/>(Dockerfile.production:101-102), so it still cannot fail, whether the crate or a DEPENDENCY breaks.<br/>The comment at Dockerfile.production:89-93 says the dependency build must succeed
```

## VC-08.12 Degraded-state and boot-receipt observability
```mermaid
sequenceDiagram
    autonumber
    participant B as boot
    participant P as assert_effective_profile_or_exit<br/>src/config/security_profile.rs:624
    participant L as log
    participant R as readiness_probe<br/>src/handlers/consolidated_health_handler.rs
    participant O as operator

    B->>P: evaluate the effective security profile
    P->>L: info "security profile OK — build=X declared=Y classified=Z findings=N"
    Note over P,L: EffectiveProfile::summary() src/config/security_profile.rs:393<br/>main logs it with observed_flags at src/main.rs:952-956 — the boot receipt
    alt production artefact with findings
        P->>O: eprintln FATAL per finding then "refusing to bind a listener (ADR-2038)" then exit(2)
        Note over P,O: the remediation line names the three options — remove the offending variables,<br/>rebuild without --features dev-auth, or set VISIONCLAW_SECURITY_PROFILE to what this really is
    else development build with findings
        P->>L: warn per finding then "N finding(s) but this is a development build — continuing"
    end
    B->>B: serve
    O->>R: GET /readyz
    alt AppState reports a degraded reason
        R-->>O: 503 not_ready with the reason string
    else
        R-->>O: 200 ready
    end
    Note over B,O: the boot receipt is one-shot at start — the degraded reason is the only continuous<br/>readiness signal. There is no endpoint that re-reports the effective profile after boot.
```

**Tension:** ADR-2049's stated intent, written into `../project/Dockerfile.production:89-93`, is that the stub stage fails when a dependency fails to compile. The command that implements it is `cargo build --release 2>&1 | tail -40 || echo ...` (`../project/Dockerfile.production:101-102`). The file sets no `SHELL` with `pipefail`, so the pipeline's status is `tail`'s and the stage passes for any compile result. Only `cargo fetch --locked` (`:100`) gates the layer.

**Debt:** `NVCC_CCBIN` and `CUDAHOSTCXX` are declared `rerun-if-env-changed` by `../project/crates/visionclaw-gpu/build.rs:52-53` but are missing from `BUILD_INPUT_ENV_VARS` (`../project/scripts/lib/build-inputs.sh:49`). A change to either one does not invalidate the wrapper's stamp, so the timestamp gate can skip cargo when cargo itself would have rebuilt.
