---
id: VC-09
title: Configuration loading, boot-time profile assertion and the environment-flag register
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/SECURITY-profiles.md
adrs: [ADR-2012, ADR-2026, ADR-2037, ADR-2038, ADR-2039, ADR-2041, ADR-2043, ADR-2046, ADR-2094, ADR-2114, ADR-2115, ADR-2119, ADR-2170, ADR-2189]
sources:
  - ../project/src/main.rs
  - ../project/src/app_state.rs
  - ../project/src/config/mod.rs
  - ../project/src/config/security_profile.rs
  - ../project/scripts/rust-backend-wrapper.sh
  - ../project/Cargo.toml
  - ../project/src/config/path_accessible_impls.rs
  - ../project/src/config/feature_access.rs
  - ../project/src/services/role_store.rs
  - ../project/src/services/github/config.rs
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/middleware/public_demo.rs
  - ../project/crates/visionclaw-domain/src/utils/visibility_filter.rs
  - ../project/src/utils/auth.rs
  - ../project/crates/visionclaw-domain/src/config/visualisation.rs
  - ../project/data/settings.yaml
  - ../project/src/actors/agent_monitor_actor.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/optimized_settings_actor.rs
  - ../project/src/actors/presence_actor.rs
  - ../project/src/actors/task_orchestrator_actor.rs
  - ../project/src/actors/voice_interface_actor.rs
  - ../project/src/agent_events/ingest.rs
  - ../project/src/bin/sync_corpus.rs
  - ../project/crates/visionclaw-domain/src/config/graph_type.rs
  - ../project/src/config/dev_config.rs
  - ../project/src/config/path_access.rs
  - ../project/src/handlers/bots_handler.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/docs/reference/configuration.md
  - ../project/src/handlers/image_gen_handler.rs
  - ../project/src/handlers/liveness_harness_handler.rs
  - ../project/src/handlers/mcp_relay_handler.rs
  - ../project/src/handlers/nostr_handler.rs
  - ../project/src/handlers/pay_handler.rs
  - ../project/src/handlers/socket_flow_handler/http_handler.rs
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/src/services/bots_client.rs
  - ../project/src/services/canary_nostr_tap.rs
  - ../project/src/services/github_pr_service.rs
  - ../project/src/services/github_sync_service.rs
  - ../project/crates/visionclaw-domain/src/relations.rs
  - ../project/crates/visionclaw-domain/data/relations.yaml
  - ../project/src/services/liveness_harness.rs
  - ../project/src/services/corpus_source/mod.rs
  - ../project/src/services/corpus_source/local.rs
  - ../project/client/src/store/settings/settingsHelpers.ts
  - ../project/src/services/multi_mcp_agent_discovery.rs
  - ../project/src/services/nostr_bead_publisher.rs
  - ../project/src/services/nostr_bridge.rs
  - ../project/src/services/nostr_service.rs
  - ../project/src/services/ontology_checkpoint.rs
  - ../project/src/services/ontology_class_index.rs
  - ../project/src/services/proposal_spine.rs
  - ../project/src/services/ragflow_service.rs
  - ../project/src/services/speech_service.rs
  - ../project/src/services/voice_intent_client.rs
  - ../project/src/utils/advanced_logging.rs
  - ../project/src/telemetry/agent_telemetry.rs
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/docker-compose.unified.yml
  - ../project/crates/visionclaw-jev/src/lib.rs
  - ../project/src/utils/gpu_diagnostics.rs
  - ../project/src/utils/unified_gpu_compute/execution.rs
  - ../project/src/handlers/api_handler/analytics/anomaly_handlers.rs
  - ../project/src/handlers/api_handler/analytics/clustering_handlers.rs
  - ../project/scripts/launch.sh
  - ../project/src/services/acsp/key_file.rs
  - ../project/src/services/corpus_history.rs
  - ../project/crates/visionclaw-adapters/src/corpus_history.rs
  - ../project/src/handlers/splat_handler.rs
  - ../project/crates/visionclaw-splat/src/licence.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

## For developers

This topic lists every environment variable and config file the server reads, the order `main()` reads them at boot, the release-build refusals (ADR-2026, ADR-2037) and the effective-profile assertion that rejects unsafe pairs (ADR-2038, ADR-2043). It also covers the ADR-2115 retirement of the `logseq` settings key. The register is grouped by concern, and every entry cites the line that reads the variable. This restamp adds the ADR-2170 splat-store variables and the corpus-history kill switch. It also notes the operator-accepted dev-token loopback weakness (ADR-2012, drawn in VC-03.11). Re-read at a33927b16 (local `main`): citations re-anchored. The `VISIONCLAW_CORPUS_HISTORY` switch moved with the corpus-history writer into `visionclaw-adapters` and is re-exported to the server (VC-09.11), and the System One default in VC-09.16 now carries a note that the agentbox proxy it names is retired and that the launcher routes to Stratum only on request.

## For the business

How the server is switched between development, demo and production is set by a small number of named switches, and the production build refuses to start if a development switch is present. Privacy filtering of private pages is on unless someone turns it off explicitly. A risky combination, such as anonymous reads with privacy filtering off, stops the server at start-up.

## VC-09.1 Config load precedence — main() boot order
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:172
    participant V as validate_required_env_vars<br/>src/main.rs:61
    participant H as enforce_release_env_hygiene<br/>src/main.rs:118 real / :169 stub
    participant T as telemetry logger<br/>src/main.rs:280
    participant S as AppFullSettings::new<br/>src/main.rs:306
    participant P as assert_effective_profile_or_exit<br/>src/config/security_profile.rs:624
    participant B as HttpServer::new/bind<br/>src/main.rs:989

    Note over M,B: INVARIANT ordering — every refusal runs BEFORE the listener binds
    M->>V: validate_required_env_vars()
    V->>V: required = ["SYSTEM_NETWORK_PORT"] (src/main.rs:63)
    V->>V: recommended = ["MANAGEMENT_API_KEY", "JWT_SECRET", "CORS_ALLOWED_ORIGINS"] (src/main.rs:70) — warn only
    V->>V: is_production = env APP_ENV == "production" (src/main.rs:85, exact match)
    alt missing required AND is_production
        V-->>M: Err("Missing required env vars: ...") — hard fail
    else missing required AND NOT production
        V-->>M: Ok — log::warn per var, continue on defaults
    end
    Note over V: DOC-DRIFT-GUARD src/main.rs:76-84 — is_production is NOT a security toggle<br/>the old case-sensitive APP_ENV security guard was removed as a T2 anti-pattern<br/>(APP_ENV=Production defeated it). Security now lives at the binary level.
    M->>H: enforce_release_env_hygiene() (called src/main.rs:209)
    Note over H: ADR-2026 / ADR-2037 — see VC-09.3
    M->>T: init logger, dir from TELEMETRY_LOG_DIR (src/main.rs:280)
    Note over T: init_telemetry_logger returns without creating a sink unless TELEMETRY_ENABLED is unset, 1 or true (src/telemetry/agent_telemetry.rs:309-311)
    M->>S: AppFullSettings::new()
    S->>S: file path from SETTINGS_FILE_PATH, default "/app/settings.yaml" (src/main.rs:310)
    Note over S: YAML is snake_case on the wire in, camelCase on the JSON way out<br/>(serde camelCase output checked and LOGGED, non-fatal, src/main.rs:314-346)
    alt load fails
        S-->>M: Err — main returns an io::Error, boot aborts (src/main.rs:351-357)
    end
    M->>M: DATA_DIR (src/main.rs:370, src/app_state.rs:401)
    M->>M: BIND_ADDRESS (src/main.rs:856), SYSTEM_NETWORK_PORT (src/main.rs:857)
    M->>P: assert_effective_profile_or_exit(EnvSnapshot::from_process(), BuildIdentity::current(), today) (src/main.rs:946)
    Note over P: ADR-2038 — see VC-09.4. Pure fn over a snapshot plus the UTC date.
    P-->>M: EffectiveProfile — logged as summary + observed_flags (src/main.rs:952-956)
    M->>B: HttpServer::new(...).bind(&bind_address).workers(4)
```

## VC-09.2 src/config module surface — shims into visionclaw-domain, orphans removed
```mermaid
flowchart LR
    subgraph DECL["declared in src/config/mod.rs:1-5 and :56"]
        D1["dev_config<br/>src/config/dev_config.rs"]
        D2["feature_access<br/>src/config/feature_access.rs"]
        D3["path_access<br/>src/config/path_access.rs<br/>a write to a retired key (ADR-2189) is accepted and ignored<br/>src/config/path_access.rs:146, src/config/path_access.rs:306-309"]
        D4["security_profile<br/>src/config/security_profile.rs"]
        D5["path_accessible_impls (private)<br/>src/config/path_accessible_impls.rs"]
        D6["inline pub mod physics<br/>src/config/mod.rs:56"]
    end
    subgraph REEXPORT["re-export shims — src/config/mod.rs:21-52"]
        R1["graph_type<br/>normalise_graph_type, knowledge_graph_value"]
        R2["validation<br/>validate_hex_color, validate_port, ..."]
        R3["visualisation<br/>GraphsSettings, NodeSettings, ..."]
        R4["system<br/>SystemSettings, NetworkSettings, ..."]
        R5["xr<br/>XRSettings, MovementAxes"]
        R6["services<br/>AuthSettings, RagFlowSettings, ..."]
        R7["AppFullSettings, DeveloperConfig<br/>FeatureFlags, UserPreferences"]
    end
    DOM["crates/visionclaw-domain/src/config/*"]
    subgraph ORPHAN["REMOVED ADR-2046 — were on disk but never declared as modules"]
        O1["src/config/field_mappings.rs"]
        O2["src/config/physics.rs"]
        O3["src/config/services.rs"]
        O4["src/config/system.rs"]
        O5["src/config/validation.rs"]
        O6["src/config/xr.rs"]
    end
    DECL --> DOM
    REEXPORT --> DOM
    D6 -->|"shadows"| O2
    ORPHAN -.->|"were unreachable — no mod declaration"| DECL
    N1["RESOLVED ADR-2046 — src/config/mod.rs declares only the five modules above plus the<br/>inline physics module, so the six files in ORPHAN were unreachable dead copies of types<br/>canonical in visionclaw-domain. ADR-2041 Context said the same. All six are now deleted.<br/>Note the inline pub mod physics at :56 SHADOWED physics.rs — that is why deleting the<br/>file changed nothing. Evidence src/config/mod.rs:1-5 and :56"]
    ORPHAN --- N1
```

## VC-09.3 enforce_release_env_hygiene — argv and env refusal (ADR-2026, ADR-2037)
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:209
    participant H as enforce_release_env_hygiene<br/>src/main.rs:118
    participant OS as process env + argv

    Note over H: cfg not(any(debug_assertions, feature="dev-auth")) — dev builds get the no-op stub at src/main.rs:169
    M->>H: enforce_release_env_hygiene()
    H->>OS: std::env::args()
    alt argv contains "--allow-skip-auth" (src/main.rs:120)
        H-->>OS: eprintln FATAL then std::process::exit(1)
        Note over H: ADR-2026 argv refusal — exit code 1
    end
    H->>OS: read SUSPECT_ENVS (src/main.rs:130-134)
    Note over H,OS: SUSPECT_ENVS = SETTINGS_AUTH_BYPASS, ALLOW_INSECURE_DEFAULTS, VISIONCLAW_DEV_MODE
    loop for each SUSPECT_ENV
        alt var is present (any value)
            H->>H: offending.push(var)
        end
    end
    H->>OS: NODE_ENV (src/main.rs:141, eq_ignore_ascii_case "development")
    H->>OS: DOCKER_ENV is_ok (src/main.rs:144)
    alt NODE_ENV=development AND DOCKER_ENV set
        H->>H: offending.push("NODE_ENV=development+DOCKER_ENV")
    end
    alt offending non-empty
        H-->>OS: eprintln FATAL per var then std::process::exit(2) (src/main.rs:156)
        Note over H: presence is the signal, not truthiness — a release binary has no bypass<br/>codepath at all, so the var can only mean a dev config was promoted
    else clean
        H-->>M: return
    end
```

## VC-09.4 Boot-time effective-profile assertion (ADR-2038) — the pure evaluator
```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>src/main.rs:941
    participant E as EnvSnapshot::from_process<br/>src/config/security_profile.rs:173-174
    participant BI as BuildIdentity::current<br/>src/config/security_profile.rs:240
    participant A as assert_effective_profile_or_exit<br/>src/config/security_profile.rs:624
    participant V as evaluate_effective_profile<br/>src/config/security_profile.rs:485

    Note over M,V: ADR-2038 closes ADR-2012 / ADR-2026 / ADR-2027 / ADR-2037<br/>runs BEFORE HttpServer::bind at src/main.rs:1287
    M->>E: from_process() — vars + argv snapshot taken once
    M->>BI: current() — debug_assertions, dev_auth
    M->>M: today = chrono::Utc::now().format("%Y-%m-%d") (src/main.rs:945)
    M->>A: assert_effective_profile_or_exit(env, build, today)
    A->>V: evaluate_effective_profile(env, build, today)
    Note over V: pure — reads no process env and no clock of its own
    V->>V: 1. FORBIDDEN_DEV_VARS presence scan (src/config/security_profile.rs:59-64, loop :493-500)
    Note over V: SETTINGS_AUTH_BYPASS, ALLOW_INSECURE_DEFAULTS, VISIONCLAW_DEV_MODE, DEV_AUTH_LOOPBACK<br/>presence not truthiness — SETTINGS_AUTH_BYPASS=0 is still a finding
    Note over M,V: INVARIANT (ADR-2119, 2026-10-02) — launch.sh up prod refuses the same four names before docker starts<br/>(scripts/launch.sh:205), so the launcher list and FORBIDDEN_DEV_VARS must move together.<br/>VISIONCLAW_INGRESS=lan or tunnel is a launcher declaration only (scripts/launch.sh:177-186),<br/>the server never reads it, and the boot assertion is the same for both ingress modes
    V->>V: 2. NODE_ENV=development + DOCKER_ENV → DevelopmentNodeEnvInContainer
    V->>V: 3. argv --allow-skip-auth → AllowSkipAuthArgv
    V->>V: 4. dev-auth in a NON-debug artefact → DevAuthFeatureInArtefact (src/config/security_profile.rs:519-520, ADR-2037)
    Note over M,BI: INVARIANT (2026-09-07) — the dev launcher builds profile dev-runtime, which inherits<br/>release but keeps debug-assertions and overflow-checks (Cargo.toml:327-330, ADR-2156 also sets lto off, codegen-units 256 and incremental, :331-333), and exports<br/>CARGO_PROFILE_DEV_RUNTIME_DEBUG_ASSERTIONS=true (scripts/rust-backend-wrapper.sh:45). That is<br/>what keeps BuildIdentity::current() reporting a DEBUG artefact for a dev-auth binary, so this<br/>assertion warns and continues instead of refusing to bind. See VC-08.9.
    V->>V: 5. report_mode_requested(env) (src/config/security_profile.rs:525)
    alt public_reads_enabled_in(env) AND NOT visibility_filter_enabled_in(env)
        V->>V: 5b. findings.push(FullDisclosureFlagPair) — ADR-2043
        Note over V: RESOLVED ADR-2043 — the ADR-2003 illegal pair, rejected unconditionally.<br/>public_reads_enabled_in mirrors rbac_gate::public_reads_enabled (only 1/true enable)<br/>visibility_filter_enabled_in mirrors visionclaw_domain::utils::visibility_filter::parse_visibility_flag (default ON,<br/>only 0/false/off/no disable). Duplicated against the snapshot, not called live, because<br/>the gate reads the process env while the assertion reads the boot snapshot.
    end
    V->>V: 6. classify observed PROFILE_FLAGS vs declared VISIONCLAW_SECURITY_PROFILE
    V->>V: missing declaration adds MissingDeclaredProfile, no supported match adds UnnamedEffectiveProfile
    V-->>A: EffectiveProfile { build, declared, classified, observed_flags, findings }
    alt findings empty
        A-->>M: log::info "security profile OK" then return
    else non-debug artefact including release dev-auth
        A-->>M: eprintln FATAL per finding then "refusing to bind a listener" then std::process::exit(2)
        Note over A: ADR-2038 — a mis-promoted image never accepts a single request
    else debug build
        A-->>M: log::warn per finding then continue
        Note over A: may_bind_listener() src/config/security_profile.rs:388 — debug builds may continue
    end
```

## VC-09.5 ProfileFinding and EffectiveProfile — the rejection vocabulary
```mermaid
classDiagram
    class EffectiveProfile {
      +BuildIdentity build
      +Option~DeploymentProfile~ declared
      +Option~DeploymentProfile~ classified
      +BTreeMap~String_OptionString~ observed_flags
      +Vec~ProfileFinding~ findings
      +may_bind_listener() bool
      +summary() String
    }
    class BuildIdentity {
      +bool debug_assertions
      +bool dev_auth
      +label() str
      +is_production_artefact() bool
    }
    class EnvSnapshot {
      -BTreeMap~String_String~ vars
      -Vec~String~ argv
      +from_process() EnvSnapshot
      +from_pairs() EnvSnapshot
      +with_argv() EnvSnapshot
      +get(name) Option~str~
      +is_present(name) bool
    }
    class ProfileFinding {
      <<enum>>
      ForbiddenDevVariable
      DevelopmentNodeEnvInContainer
      AllowSkipAuthArgv
      DevAuthFeatureInArtefact
      ReportModeRequested
      ProfileDrift
      UnknownDeclaredProfile
      MissingDeclaredProfile
      UnnamedEffectiveProfile
      FullDisclosureFlagPair
    }
    class ForbiddenDevVariable {
      +String name
      +String value
    }
    class ReportModeRequested {
      +bool acknowledged
      +Option~String~ ack_value
      +String today
    }
    class ProfileDrift {
      +DeploymentProfile profile
      +String flag
      +String expected
      +Option~String~ observed
    }
    class UnknownDeclaredProfile {
      +String declared
    }
    class FullDisclosureFlagPair {
      +String public_reads
      +String visibility_filter
    }
    class DeploymentProfile {
      <<enum>>
      DemoOpen
      SingleTenant
      MultiUserLocked
      +as_str() str
      +parse(s) Option
      +expected_flags() BTreeMap
    }
    class FlagExpectation {
      <<enum>>
      Unset
      AnyNonEmpty
      Exactly
    }
    EffectiveProfile *-- BuildIdentity
    EffectiveProfile *-- ProfileFinding
    EffectiveProfile ..> DeploymentProfile
    ProfileFinding <|-- ForbiddenDevVariable
    ProfileFinding <|-- ReportModeRequested
    ProfileFinding <|-- ProfileDrift
    ProfileFinding <|-- UnknownDeclaredProfile
    ProfileFinding <|-- FullDisclosureFlagPair
    DeploymentProfile ..> FlagExpectation
    EnvSnapshot ..> EffectiveProfile
```

## VC-09.6 DeploymentProfile expected-flag matrix (ADR-2027 as coded)
```mermaid
flowchart TB
    subgraph DO["demo-open — src/config/security_profile.rs:126"]
        DO1["RBAC_PUBLIC_READS = Exactly 1"]
        DO2["RBAC_ALLOW_OWNERLESS = Exactly 1"]
        DO3["RBAC_OWNER_PUBKEY = Unset"]
        DO4["RBAC_DEFAULT_ROLE = Exactly editor"]
    end
    subgraph ST["single-tenant — src/config/security_profile.rs:127"]
        ST1["RBAC_PUBLIC_READS = Exactly 0"]
        ST2["RBAC_ALLOW_OWNERLESS = Exactly 1"]
        ST3["RBAC_OWNER_PUBKEY = AnyNonEmpty"]
        ST4["RBAC_DEFAULT_ROLE = Exactly editor"]
    end
    subgraph ML["multi-user-locked — src/config/security_profile.rs:128-130"]
        ML1["RBAC_PUBLIC_READS = Exactly 0"]
        ML2["RBAC_ALLOW_OWNERLESS = Exactly 0"]
        ML3["RBAC_OWNER_PUBKEY = AnyNonEmpty"]
        ML4["RBAC_DEFAULT_ROLE = Exactly viewer"]
    end
    COMMON["required by ALL three — src/config/security_profile.rs:137-138<br/>PUBKEY_VISIBILITY_FILTER = Exactly 1<br/>RBAC_GATE_MODE = Exactly enforce (unset also satisfies enforce, the code default, flag_satisfied :411-412)"]
    SEL["VISIONCLAW_SECURITY_PROFILE<br/>src/config/security_profile.rs:54<br/>parse tolerates case and _ vs - (:111)"]
    SEL --> DO
    SEL --> ST
    SEL --> ML
    DO --> COMMON
    ST --> COMMON
    ML --> COMMON
    DRIFT["declared but a flag mismatches: ProfileDrift<br/>unknown declaration: UnknownDeclaredProfile<br/>missing declaration: MissingDeclaredProfile<br/>no supported match: UnnamedEffectiveProfile<br/>2026-09-07: all findings prevent non-debug artefacts binding<br/>including release builds carrying dev-auth; debug builds report and continue"]
    COMMON --> DRIFT
    NOTE["RESOLVED ADR-2043 — the comment above PROFILE_FLAGS said four composable flags<br/>over a [&str; 6] array. Traced with the estate lead to a stale count in ADR-2027,<br/>corrected at the root there and in the code comment. The array was always six."]
    COMMON --- NOTE
```

## VC-09.7 RBAC report mode — the dated acknowledgement (ADR-2012)
```mermaid
sequenceDiagram
    autonumber
    participant C as evaluate_effective_profile step 5<br/>src/config/security_profile.rs:525-531
    participant R as report_mode_requested<br/>src/config/security_profile.rs:459
    participant K as report_mode_acknowledged<br/>src/config/security_profile.rs:473
    participant G as RbacGate::from_env<br/>src/middleware/rbac_gate.rs:201-216

    Note over C,G: single implementation shared with the gate so the two cannot drift
    C->>R: report_mode_requested(env)
    R->>R: RBAC_GATE_MODE trimmed, eq_ignore_ascii_case "report"
    alt not requested
        R-->>C: false — mode is enforce (the code default)
    else requested
        R-->>C: true
        C->>K: report_mode_acknowledged(env, build, today)
        alt build.debug_assertions
            K-->>C: true — a debug build acknowledges implicitly
        else RBAC_REPORT_MODE_ACK trimmed == today exactly
            K-->>C: true
            Note over K: the acknowledgement expires at the UTC date rollover
        else
            K-->>C: false
        end
        C->>C: findings.push(ReportModeRequested { acknowledged, ack_value, today })
        Note over C: ADR-2012 gap closed — a dated ack makes report mode AUDITABLE,<br/>never ACCEPTABLE in production. Fatal either way in a production artefact.
    end
    Note over G: the gate reads the same pair at construction — see VC-03 for the request-time behaviour
```

## VC-09.8 Env register — boot, process identity and storage
```mermaid
flowchart TB
    subgraph REQ["required — hard-fail in production"]
        E1["SYSTEM_NETWORK_PORT<br/>required list src/main.rs:63 · read :857"]
    end
    subgraph RECO["recommended — warn only, src/main.rs:70"]
        E2["MANAGEMENT_API_KEY<br/>src/app_state.rs:83 · src/main.rs:732"] --> E3["JWT_SECRET<br/>src/app_state.rs:118"] --> E4["CORS_ALLOWED_ORIGINS<br/>src/main.rs:998"]
    end
    subgraph IDENT["process identity — gates the release refusal"]
        E5["APP_ENV<br/>unset = non-production<br/>src/main.rs:85 and :1024"] --> E6["NODE_ENV<br/>src/main.rs:141"] --> E7["DOCKER_ENV<br/>src/main.rs:144"] --> E8["VISIONCLAW_GIT_SHA<br/>src/services/liveness_harness.rs:279"]
    end
    subgraph PATHS["paths, stores and logging"]
        E9["DATA_DIR<br/>src/main.rs:370 · src/app_state.rs:401"] --> E10["SETTINGS_FILE_PATH<br/>default /app/settings.yaml<br/>src/main.rs:310"] --> E11["EVENT_STORE_PATH — REMOVED: no reader at this revision,<br/>the file-backed EventStore left AppState, whose slot now holds<br/>graph_readiness src/app_state.rs:303"] --> E11b["ONTOLOGY_CHECKPOINT_DIR, falling back to ONTOLOGY_BACKUP_DIR<br/>ONTOLOGY_CHECKPOINT_INTERVAL_SECS default 21600, 0 disables<br/>src/services/ontology_checkpoint.rs:45-50, spawned at src/main.rs:755-759"] --> E12["LOG_DIR<br/>src/utils/advanced_logging.rs:561"] --> E13["TELEMETRY_LOG_DIR<br/>src/main.rs:280"] --> E13b["TELEMETRY_ENABLED<br/>unset = on, only 1 or true enable<br/>src/telemetry/agent_telemetry.rs:309, :326"] --> E14["DEBUG_ENABLED<br/>src/utils/advanced_logging.rs:634"]
    end
    subgraph BIND["listener"]
        E15["BIND_ADDRESS<br/>src/main.rs:856"] --> E16["DEBT: ALLOWED_WS_ORIGINS has no reader since the fastwebsockets handler was deleted (7a0674e79),<br/>yet docs/reference/configuration.md:109 still documents it. The /wss upgrade checks CORS_ALLOWED_ORIGINS,<br/>src/handlers/socket_flow_handler/http_handler.rs:69-88"]
    end
    REQ --> RECO --> IDENT --> PATHS --> BIND
    N["branch effects — APP_ENV=production makes a missing required var fatal<br/>src/main.rs:85-97. NODE_ENV=development plus DOCKER_ENV is a<br/>release-build boot refusal, src/main.rs:141-148"]
    IDENT --- N
```


## VC-09.9 Env register — security and authorisation

> **Superseded** by ET-11.2 at 57e2960 (frozen at a33927b16f6c).

```mermaid
flowchart TB
    subgraph RBAC["RBAC lattice — request-time behaviour see VC-03"]
        S1["RBAC_PUBLIC_READS<br/>default OFF, fail-closed unwrap_or(false)<br/>src/middleware/rbac_gate.rs:135-142, doc :130-134"] --> S2["RBAC_ALLOW_OWNERLESS<br/>const src/services/role_store.rs:33<br/>read src/main.rs:784 — absence refuses boot"] --> S3["RBAC_OWNER_PUBKEY<br/>const src/services/role_store.rs:27, read :644"] --> S4["RBAC_DEFAULT_ROLE<br/>const src/services/role_store.rs:41, read :218<br/>default Editor, fail-closed to viewer"] --> S5["RBAC_GATE_MODE<br/>default enforce<br/>src/middleware/rbac_gate.rs:89-122"] --> S6["RBAC_REPORT_MODE_ACK<br/>must equal today exactly<br/>src/config/security_profile.rs:473"] --> S7["POWER_USER_PUBKEYS<br/>src/services/nostr_service.rs:251<br/>maps to Admin when unassigned"]
    end
    subgraph BYPASS["dev bypass — presence refused in release"]
        S8["VISIONCLAW_DEV_MODE<br/>src/utils/auth.rs:117 dev_full_bypass_active"] --> S9["DEV_AUTH_LOOPBACK<br/>src/utils/auth.rs:140"] --> S10["SETTINGS_AUTH_BYPASS<br/>presence only — src/main.rs:130-134"] --> S11["ALLOW_INSECURE_DEFAULTS<br/>src/main.rs:1002 · src/agent_events/ingest.rs:61<br/>src/handlers/socket_flow_handler/http_handler.rs:23"]
    end
    subgraph POSTURE["posture selectors"]
        S12["VISIONCLAW_SECURITY_PROFILE<br/>src/config/security_profile.rs:54"] --> S13["PUBLIC_DEMO<br/>const src/middleware/public_demo.rs:24, read :28"] --> S14["PUBKEY_VISIBILITY_FILTER<br/>default ON, read ONCE and cached<br/>crates/visionclaw-domain/src/utils/visibility_filter.rs:31, parse :34-42, read once :46-51"]
    end
    subgraph SESS["session realm"]
        S15["AUTH_TOKEN_EXPIRY<br/>src/handlers/nostr_handler.rs:234 :334<br/>src/services/nostr_service.rs:257"] --> S16["REDIS_URL<br/>src/services/nostr_service.rs:266<br/>src/actors/optimized_settings_actor.rs:138"] --> S17["SESSION_KEY_MAX_TTL_SECS<br/>browser session-key ceiling, ADR-2205<br/>src/services/nostr_service.rs:292"]
    end
    RBAC --> BYPASS --> POSTURE --> SESS
    N2["FORBIDDEN_DEV_VARS src/config/security_profile.rs:59-64 = the four in BYPASS<br/>PROFILE_FLAGS src/config/security_profile.rs:72-79 = S1 S2 S3 S4 S14 S5"]
    POSTURE --- N2
    N3["a release build refuses to boot on the mere PRESENCE of a BYPASS var — exit(2)<br/>see VC-09.3 and VC-09.4"]
    BYPASS --- N3
    N4["DEV_AUTH_LOOPBACK checks the TCP peer is loopback (src/utils/auth.rs:147). CHANGED: dev_bypass_permitted<br/>(src/utils/auth.rs:164) also requires every X-Real-IP and X-Forwarded-For hop to be loopback,<br/>an unparsable hop fails closed (:168-180), so a same-host reverse proxy no longer passes every client. See VC-03.11"]
    S9 --- N4
```


## VC-09.10 Env register — Nostr, ACSP and canary taps

> **Superseded** by ET-11.5 at 57e2960 (frozen at a33927b16f6c).

```mermaid
flowchart TB
    subgraph KEYS["signing keys — panel secret resolved by services::acsp::key_file::load_panel_secret"]
        K0["KEY-FILE VARS tried first<br/>ACSP_PANEL_NOSTR_KEY_FILE, VISIONCLAW_NOSTR_KEY_FILE<br/>src/services/acsp/key_file.rs:39-40<br/>loader src/services/acsp/key_file.rs:310<br/>mint-nostr-key CLI dispatched before dotenv loads<br/>src/main.rs:198-201"] --> K1["VISIONCLAW_NOSTR_PRIVKEY<br/>inline hex fallback — src/services/acsp/key_file.rs:43<br/>bridge reads it directly: src/services/nostr_bridge.rs:37<br/>src/services/nostr_bead_publisher.rs:40"] --> K2["ACSP_PANEL_NOSTR_PRIVKEY<br/>inline hex fallback — src/services/acsp/key_file.rs:43<br/>read via load_panel_secret: src/app_state.rs:1286<br/>src/actors/elevation_actor.rs:199<br/>src/actors/decision_elevation_actor.rs:183<br/>src/services/voice_intent_client.rs:154"] --> K3["VISIONCLAW_AGENT_KEY<br/>src/handlers/enrichment_proposals_handler.rs:147<br/>src/handlers/image_gen_handler.rs:52<br/>src/handlers/liveness_harness_handler.rs:41"]
    end
    subgraph RELAYS["relays and taps"]
        R1["FORUM_RELAY_URL<br/>src/services/nostr_bridge.rs:40 · src/app_state.rs:1285<br/>src/actors/elevation_actor.rs:198<br/>src/actors/decision_elevation_actor.rs:182"] --> R2["NOSTR_RELAY_URL<br/>src/services/nostr_bridge.rs:44<br/>src/services/nostr_bead_publisher.rs:44"] --> R3["CANARY_TAP_RELAY_URL<br/>unset = tap not started<br/>src/services/canary_nostr_tap.rs:246"] --> R4["CANARY_TAP_ALLOWED_PUBKEYS<br/>src/services/canary_nostr_tap.rs:256"]
    end
    subgraph GATES["actor and envelope gates"]
        G1["ELEVATION_ACTOR_ENABLED<br/>src/actors/elevation_actor.rs:191"] --> G2["DECISION_ELEVATION_ENABLED<br/>src/actors/decision_elevation_actor.rs:175"] --> G3["ONTOLOGY_REQUIRE_SIGNED_ENVELOPE<br/>src/services/proposal_spine.rs:411"] --> G4["ALLOW_DECIDE_WITHOUT_FORUM<br/>a production decide with no forum client answers 503 unless set<br/>src/handlers/enrichment_proposals_handler.rs:485, read :525-530"]
    end
    KEYS --> RELAYS --> GATES
    N3["DIVERGENCE — NIP-26 delegation is not wired. nostr_bridge.rs re-signs under<br/>the bridge key (src/services/nostr_bridge.rs:29 field, :65 Keys::new,<br/>:169 sign_with_keys) — service-signing, not delegation. See VC-03."]
    KEYS --- N3
```


## VC-09.11 Env register — corpus source selection and GitHub sync (ADR-2114, ADR-2115)
```mermaid
flowchart TB
    subgraph SEL["source selection — CorpusSource port, read before any GitHub var"]
        C1["CORPUS_SOURCE<br/>const src/services/corpus_source/mod.rs:196<br/>read :205-206"] --> C2["VAULT_ROOT<br/>const src/services/corpus_source/local.rs:14<br/>read :56 and :63 — local is the default source when set and non-empty"] --> C3["VAULT_BASE_PATHS<br/>const src/services/corpus_source/local.rs:17<br/>read :73, default knowledge,working (:21, flat vault layout — the pages/ sub-folders are gone)"]
    end
    subgraph TOK["GitHub token — read only when CORPUS_SOURCE=github"]
        T1["PRIVATE_REPO_GITHUB_PAT<br/>const GITHUB_TOKEN_ENV src/services/github/config.rs:23<br/>read src/services/github/config.rs:28"]
    end
    subgraph LOC["repository coordinates"]
        L1["GITHUB_OWNER<br/>src/services/github/config.rs:72-73<br/>src/services/github_pr_service.rs:130"] --> L2["GITHUB_REPO<br/>src/services/github/config.rs:75-76<br/>src/services/github_pr_service.rs:136"] --> L3["GITHUB_BRANCH<br/>src/services/github/config.rs:97<br/>src/services/github_pr_service.rs:142"] --> L4["GITHUB_BASE_PATHS preferred, GITHUB_BASE_PATH legacy singular<br/>src/services/github/config.rs:82-84"] --> L5["GITHUB_REPO_OWNER src/services/github_pr_service.rs:131<br/>GITHUB_REPO_NAME src/services/github_pr_service.rs:137<br/>GITHUB_BASE_BRANCH src/services/github_pr_service.rs:143"]
    end
    subgraph BEHAV["sync behaviour"]
        B1["FORCE_FULL_SYNC — bypasses the incremental filter<br/>src/services/github_sync_service.rs:432"] --> B2["FANOUT_NODE_THRESHOLD — read via RelationSchema::fanout_threshold<br/>crates/visionclaw-domain/src/relations.rs:433-435, key and default 3, min 1<br/>crates/visionclaw-domain/data/relations.yaml:44-46; both sync sites<br/>src/services/github_sync_service.rs:532 and :810"] --> B3["GITHUB_RATE_LIMIT<br/>src/services/github/config.rs:99"] --> B4["GITHUB_API_VERSION<br/>src/services/github/config.rs:103"] --> B5["SYNC_GRAPH_REPORT_PATH — optional JSON receipt of the persisted graph<br/>src/bin/sync_corpus.rs:115; any sync error now exits non-zero :120"] --> B6["VISIONCLAW_CORPUS_HISTORY — kill switch, default on; 0, false, off or no stops recording<br/>const crates/visionclaw-adapters/src/corpus_history.rs:84, read :90-98,<br/>re-exported to the server by src/services/corpus_history.rs:9 and checked first in resolve_corpus_agent :14"]
    end
    SEL --> TOK --> LOC --> BEHAV
    N4["DIVERGENCE — GITHUB_REPO_OWNER, GITHUB_REPO_NAME and GITHUB_BASE_BRANCH are read<br/>only by github_pr_service.rs and duplicate GITHUB_OWNER, GITHUB_REPO and GITHUB_BRANCH<br/>read elsewhere — two naming grammars for the same coordinates, unreconciled"]
    LOC --- N4
    N5["RESOLVED ADR-2115 — sync_corpus builds the GitHub client only inside the GitHub arm,<br/>so src/bin/sync_corpus.rs:56-57 boots with CORPUS_SOURCE=local and no GitHub variable read at all.<br/>GitHubConfig::disabled() src/services/github/config.rs:53 is the SERVER's fallback, src/main.rs:397-405; GITHUB_TOKEN_ENV_LEGACY and src/services/local_file_sync_service.rs<br/>are both deleted. CorpusSource port and the sync binary's source-selection<br/>match see VC-21."]
    SEL --- N5
```


## VC-09.12 Env register — MCP, agents and the management plane

> **Superseded** by ET-11.3 at 57e2960 (frozen at a33927b16f6c).

```mermaid
flowchart TB
    subgraph MCP["MCP transport"]
        M1["MCP_HOST<br/>src/app_state.rs:1106 · src/services/bots_client.rs:121<br/>src/services/speech_service.rs:1067<br/>src/services/ontology_class_index.rs:88<br/>analytics/anomaly_handlers.rs:101<br/>analytics/clustering_handlers.rs:421"] --> M2["MCP_TCP_PORT<br/>src/app_state.rs:1107 · src/services/bots_client.rs:123<br/>src/services/multi_mcp_agent_discovery.rs:221<br/>src/services/speech_service.rs:1068<br/>src/services/ontology_class_index.rs:89<br/>plus the two analytics handlers above"] --> M3["CLAUDE_FLOW_HOST<br/>src/services/bots_client.rs:120<br/>src/services/multi_mcp_agent_discovery.rs:220 via claude_flow_host :143"]
    end
    subgraph MGMT["management API"]
        G1["MANAGEMENT_API_HOST<br/>src/main.rs:727 · src/app_state.rs:1188<br/>src/actors/agent_monitor_actor.rs:285"] --> G2["MANAGEMENT_API_PORT<br/>src/main.rs:728 · src/app_state.rs:1190<br/>src/actors/agent_monitor_actor.rs:287"] --> G3["MANAGEMENT_API_KEY<br/>src/main.rs:732 · src/app_state.rs:83<br/>decide_management_api_credential() src/actors/agent_monitor_actor.rs:267<br/>called at :299, fail-closed panic at :319-321 (ADR-2094)"]
    end
    subgraph DISC["swarm discovery"]
        D1["DAA_HOST multi_mcp_agent_discovery.rs:254 · DAA_PORT multi_mcp_agent_discovery.rs:255<br/>either non-empty also ENABLES the daa server, multi_mcp_agent_discovery.rs:259"] --> D2["RUV_SWARM_HOST multi_mcp_agent_discovery.rs:237 · RUV_SWARM_PORT multi_mcp_agent_discovery.rs:238<br/>either non-empty also ENABLES ruv-swarm, multi_mcp_agent_discovery.rs:242"] --> D3["ORCHESTRATOR_WS_URL<br/>src/handlers/mcp_relay_handler.rs:78"]
    end
    subgraph AGENTS["agent behaviour and agentbox bridge"]
        A1["MAX_CONCURRENT_TASKS<br/>src/actors/task_orchestrator_actor.rs:68"] --> A2["MOCK_AGENTS<br/>src/actors/agent_monitor_actor.rs:634"] --> A3["AGENTBOX_MANAGEMENT_URL voice_intent_client.rs:149<br/>AGENTBOX_VOICE_INTENT_URL voice_intent_client.rs:145<br/>VISIONCLAW_VOICE_ACTOR_LABEL voice_intent_client.rs:174"]
    end
    MCP --> MGMT --> DISC --> AGENTS
    NR["DOC-DRIFT (Resolved 2026-10-12, project 6a1a74b8b/4f4345503): CLAUDE_FLOW_HOST, MCP_TCP_PORT, RUV_SWARM_* and DAA_* were read only by a service that nothing constructed.<br/>They are now read by the MultiMcpAgentDiscovery built at boot (src/app_state.rs:1150-1152, initialize_default_servers multi_mcp_agent_discovery.rs:212).<br/>Only claude-flow is enabled unconditionally (multi_mcp_agent_discovery.rs:225), the others need a non-empty variable (env_configured multi_mcp_agent_discovery.rs:134).<br/>Resolved (project 9f98e3787): discovery resolves the claude-flow host as BotsClient does (CLAUDE_FLOW_HOST, then MCP_HOST, then multi-agent-container), through claude_flow_host (multi_mcp_agent_discovery.rs:143-147, called at :220) against bots_client.rs:120-122. It had fallen back to localhost before that fix.<br/>OPEN: ruv-swarm and daa have no confirmed endpoint in this estate, and nothing was observed against a live hub"]
    DISC --- NR
    N["agent integration and the MCP relay see VC-27 — the agentbox side is the agentbox area"]
    AGENTS --- N
    ABFROZEN2["EXTERNAL: the hosts these variables default to (agentic-workstation, multi-agent-container) and the AGENTBOX_* endpoints<br/>were Agentbox services. Agentbox is retired, Stratum is now the agent runtime, see the debt in VC-27"]
    MGMT -.- ABFROZEN2
```


## VC-09.13 Env register — external services, payment and Solid
```mermaid
flowchart TB
    subgraph EXT["external inference and RAG"]
        X1["RAGFLOW_API_KEY ragflow_service.rs:140 · RAGFLOW_API_BASE_URL ragflow_service.rs:141<br/>RAGFLOW_AGENT_ID ragflow_service.rs:142 — optional: no key is NotConfigured,<br/>a key without the other two is a ParseError (config_from ragflow_service.rs:115-134)"] --> X2["COMFYUI_URL src/handlers/image_gen_handler.rs:38<br/>IMAGE_GEN_MODEL src/handlers/image_gen_handler.rs:82 — minimax-h3 default,<br/>flux2 or flux-2 opt-in :74-79; COMFYUI_SALAD_URL deleted in b39b1a626"] --> X3["PRIMARY_PROVIDER<br/>src/actors/voice_interface_actor.rs:161<br/>src/handlers/bots_handler.rs:213 :300 :433 :616"]
    end
    subgraph PAY["HTTP 402 payment — feature solid-pod-embed"]
        P1["PAY_ENABLED<br/>src/handlers/pay_handler.rs:99 and doc :903<br/>routes inert until true"] --> P2["PAY_COST_SATS :102 :980 · PAY_INFERENCE_COST_SATS :110<br/>PAY_IMAGE_GEN_COST_SATS :114 · PAY_ANALYTICS_COST_SATS :118<br/>all in src/handlers/pay_handler.rs"] --> P3["PAY_LEDGER_DIR<br/>src/handlers/pay_handler.rs:106 and :981"]
    end
    subgraph SOLID["Solid pod proxy"]
        O1["SOLID_DATA_ROOT src/handlers/solid_proxy_handler.rs:130<br/>SOLID_PROXY_SECRET_KEY src/handlers/solid_proxy_handler.rs:133<br/>SOLID_ALLOW_ANONYMOUS src/handlers/solid_proxy_handler.rs:137"] --> O2["SOLID_INTERNAL_URL<br/>src/handlers/image_gen_handler.rs:43"]
    end
    subgraph SELF["self-reference and liveness"]
        F1["VISIONCLAW_SELF_URL<br/>default http 127.0.0.1 port<br/>src/main.rs:1298"] --> F2["VISIONCLAW_KG_WATCHDOG_SECS<br/>default 30 · src/main.rs:1300"] --> F3["VISIONCLAW_INTERNAL_URL<br/>src/actors/voice_interface_actor.rs:159<br/>src/handlers/bots_handler.rs:414"]
    end
    EXT --> PAY --> SOLID --> SELF
    N5["PAY routes are mounted UNCONDITIONALLY under feature solid-pod-embed<br/>at src/main.rs:1115-1123 and stay inert until PAY_ENABLED=true —<br/>.info reports disabled, gated routes 403. See VC-04."]
    PAY --- N5
```


## VC-09.14 Env register — GPU, ontology index and XR presence
```mermaid
flowchart LR
    subgraph GPU["GPU runtime"]
        U1["CUDA_VISIBLE_DEVICES<br/>src/utils/gpu_diagnostics.rs:316"]
        U2["VISIONCLAW_PTX_PATH<br/>src/utils/gpu_diagnostics.rs:86"]
        U3["VISIONCLAW_BLOCK_SIZE<br/>src/utils/unified_gpu_compute/execution.rs:122"]
    end
    subgraph ONT["ontology class index"]
        C1["ONTOLOGY_CLASS_INDEX_ENABLED<br/>src/services/ontology_class_index.rs:75"]
        C2["ONTOLOGY_CLASS_INDEX_NAMESPACE<br/>src/services/ontology_class_index.rs:82"]
        C3["ONTOLOGY_CLASS_INDEX_CANARY_QUERY<br/>src/services/ontology_class_index.rs:94"]
    end
    subgraph XR["XR presence"]
        Y1["PRESENCE_HAND_REACH_M<br/>src/actors/presence_actor.rs:46, :1063"]
    end
    subgraph SPL["splat store (ADR-2170)"]
        S1["SPLAT_MANIFEST, default data/splats/manifest.json<br/>src/handlers/splat_handler.rs:19, read :26"]
        S2["SPLAT_CACHE_DIR, default data/splat-cache<br/>src/handlers/splat_handler.rs:20, read :28"]
        S3["SPLAT_CACHE_MODE, private-dev or else public<br/>read src/handlers/splat_handler.rs:30, parsed crates/visionclaw-splat/src/licence.rs:25-30"]
    end
    subgraph DYN["dynamic reads — name not a literal"]
        Z1["src/config/feature_access.rs:30<br/>env::var(var_name) — feature-gate name resolved at runtime"]
        Z2["src/main.rs:65 and :72<br/>env::var(var) over the required and recommended lists"]
        Z3["src/utils/gpu_diagnostics.rs:129<br/>env::var(var) over a diagnostic list"]
    end
    GPU --> ONT --> XR --> SPL
    DYN -.->|"invisible to a literal grep"| GPU
    N6["GPU internals see VC-10. The register above lists only the env surface."]
    GPU --- N6
```

## VC-09.15 ADR-2115 (supersedes ADR-2041) — the knowledge graph-settings key, logseq fully retired server-side
```mermaid
sequenceDiagram
    autonumber
    participant Y as data/settings.yaml
    participant D as GraphsSettings<br/>crates/visionclaw-domain/src/config/visualisation.rs:509-514
    participant GT as normalise_graph_type<br/>crates/visionclaw-domain/src/config/graph_type.rs:14-20
    participant P as path_accessible_impls<br/>src/config/path_accessible_impls.rs:159
    participant M as migrateGraphSettingsKey<br/>client/src/store/settings/settingsHelpers.ts:385

    Note over Y,M: ADR-2115 accepted, implementation_status complete, activation_status live — supersedes ADR-2041's one-release logseq alias
    Y->>D: deserialise graphs.knowledge — no serde alias, "logseq" is an unrecognised field
    alt persisted document still keys graphs on "logseq"
        Y-->>D: deserialisation fails — explicit missing-field error on knowledge
    end
    D->>GT: normalise_graph_type("logseq") passes the value through unchanged, never redirected to knowledge
    P->>P: match segments[0] — "knowledge" and "visionclaw" only (:159 and :183)<br/>a "logseq" segment falls to the Unknown-graph-type Err arm
    Note over P: RESOLVED ADR-2115 — the dual "knowledge" | "logseq" match arm is gone,<br/>along with GraphsSettings::knowledge's #[serde(alias = "logseq")]
    M->>M: receive-side only — a persisted visualisation.graphs.logseq object still<br/>migrates onto graphs.knowledge on load (:389 and :394-395), dropping the legacy key
    Note over M: client never SENDS logseq (graphDataManager.ts, graph.worker.ts) — this is<br/>a one-way localStorage upgrade path, not a live protocol alias. Settings round trip see VC-06.
```

## VC-09.16 Env register — the opt-in Jev option (typed-decision client)
```mermaid
flowchart TB
    subgraph ON["switches — off by default"]
        J1["VISIONCLAW_JEV master flag<br/>crates/visionclaw-jev/src/config.rs:221<br/>turns on every item not explicitly set to 0 (crates/visionclaw-jev/src/lib.rs:9-10)"] --> J2["VISIONCLAW_JEV_ITEM flag per item<br/>crates/visionclaw-jev/src/config.rs:130-141<br/>MEMORY_RERANK, PATCH_RANK, INGEST_SUGGEST, PROPOSAL_TRIAGE, HEALTH_TRIAGE,<br/>SETTINGS_PATCH, ACTION_CLASS, COMMAND_INTENT, PALETTE_SEARCH, EDGE_MEANING,<br/>NLQ_PLAN, VOICE_INTENT"]
    end
    subgraph EP["endpoint resolution — first match wins"]
        E1["VISIONCLAW_JEV_ENDPOINT with MODEL<br/>key read from the variable NAMED by VISIONCLAW_JEV_KEY_ENV<br/>crates/visionclaw-jev/src/config.rs:321-338"] --> E2["AGENTBOX_SYSTEM_ONE_PROXY=1<br/>with AGENTBOX_SYSTEM_ONE_ENDPOINT and AGENTBOX_SYSTEM_ONE_MODEL<br/>(each falling back to AGENTBOX_SKILL_ROUTE_API and AGENTBOX_SKILL_ROUTE_MODEL)<br/>crates/visionclaw-jev/src/config.rs:344-349<br/>Compose supplies agentbox:8094 and jev-latest here (docker-compose.unified.yml:7-11), no JEV_ENDPOINT"] --> E3["TYPESAFE_API_KEY<br/>public TypeSafe API, only if the key is set<br/>crates/visionclaw-jev/src/config.rs:361"]
    end
    subgraph LIM["limits and locality"]
        L1["VISIONCLAW_JEV_MIN_CONFIDENCE crates/visionclaw-jev/src/config.rs:242-247<br/>VISIONCLAW_JEV_AUTO_MIN_CONFIDENCE crates/visionclaw-jev/src/config.rs:254<br/>VISIONCLAW_JEV_TIMEOUT_MS crates/visionclaw-jev/src/config.rs:273"] --> L2["AGENTBOX_SYSTEM_ONE_BACKEND_LOCAL or VISIONCLAW_JEV_LOCAL declare a local backend,<br/>VISIONCLAW_JEV_ALLOW_CLOUD accepts a non-local one for local-only items<br/>crates/visionclaw-jev/src/config.rs:316-318<br/>Compose defaults VISIONCLAW_JEV=1, ALLOW_CLOUD=0 and BACKEND_LOCAL=0 (docker-compose.unified.yml:24-25, :11),<br/>CHANGED (owner ruling 2026-11-16, docker-compose.unified.yml:19-23): with no local backend declared the private-content items take their non-judge fallback"]
    end
    ON --> EP --> LIM
    ABFROZEN["EXTERNAL: agentbox:8094 was the Agentbox System One proxy. Agentbox is retired, Stratum is now the agent runtime.<br/>The launcher keeps this Compose default unless STRATUM_DECISIONS is local or openjev,<br/>which overlays the Stratum decision provider (scripts/launch.sh:414-423), see VC-01.16"]
    E2 -.- ABFROZEN
    N["INVARIANT — with the flag off no request is built and nothing leaves the process, every failure maps to a Fallback<br/>and the caller keeps its existing result (crates/visionclaw-jev/src/lib.rs:9-18). Consumer in this area: the degraded-state<br/>triage on GET /api/canary/status, see VC-08.3. Per-item threshold variables (HEALTH, INGEST, PATCH, RERANK, TRIAGE) are read beside each item module, not listed here"]
    ON --- N
```
