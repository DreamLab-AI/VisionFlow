---
id: VC-63
title: API routes, health probes, application ports and settings reads
area: visionclaw
aliases:
  VC-07.1: VC-63.4
  VC-07.6: VC-63.4
  VC-07.7: VC-63.5
  VC-01.7: VC-63.3
  VC-04.16: VC-63.3
  VC-08.1: VC-63.3
  VC-01.10: VC-63.2
governing:
  - ../project/docs/adr/ADR-2247-withdraw-features-no-screen-offers.md
adrs: [ADR-2238, ADR-2247]
sources:
  - ../project/src/ports/mod.rs
  - ../project/src/adapters/mod.rs
  - ../project/src/application/mod.rs
  - ../project/src/adapters/sqlite_settings_repository.rs
  - ../project/Cargo.toml
  - ../project/src/handlers/consolidated_health_handler.rs
  - ../project/src/handlers/api_handler/mod.rs
  - ../project/src/api_routes.rs
  - ../project/src/handlers/retired_handler.rs
  - ../project/src/handlers/api_handler/analytics/mod.rs
  - ../project/docs/adr/ADR-2247-withdraw-features-no-screen-offers.md
verified_commit: {visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201}
---

## For developers

These addresses still have handlers. After access checks they return a stable error and a migration hint.

## For the business

Existing workspace files stay on the server. The layout and pathfinding controls use separate routes.

## VC-63.1 Which callers see Gone and where to send live requests
```mermaid
flowchart TB
    API["/api role gate still applies to writes<br/>retired_handler.rs:3-6"] -->|admitted| S["Default services • api_routes.rs:137<br/>retired_handler.rs:34-44"]
    API -->|admitted| A["Analytics routes • analytics/mod.rs:206-207<br/>analytics/mod.rs:242-243"]
    S --> W["/workspace/* • saved files untouched<br/>retired_handler.rs:10-11"]
    S --> P["/physics/* • settings at /api/settings/physics<br/>move and pin over /wss • retired_handler.rs:13-14"]
    A --> L["/analytics/stress-majorization/* • choose /api/layout<br/>retired_handler.rs:16-18"]
    A --> D["/analytics/sssp/compute • distances via POST<br/>/api/analytics/pathfinding/sssp<br/>retired_handler.rs:20-25 and analytics/mod.rs:226"]
    W --> G
    P --> G
    L --> G
    D --> G["Log method and path, return HTTP 410<br/>success=false, code=feature_withdrawn, error=message<br/>retired_handler.rs:48-54"]
    G -.-> T["Handler test checks status and code across methods<br/>retired_handler.rs:72-95 • stored formats retained<br/>ADR-2247-withdraw-features-no-screen-offers.md:33-36"]
```

## VC-63.2 Root and API mount order, including prefix shadowing
```mermaid
flowchart TB
    M["mount • listed_sockets_only wraps root then API<br/>api_routes.rs:27-45"] --> R["Root outside API RBAC • feature-gated pay checks its own caller<br/>healthz, readyz, /wss, /wss/agent-events, /ws/speech<br/>/ws/mcp-relay, /ws/client-messages, /ws/presence and Swagger<br/>api_routes.rs:48-94"]
    M --> A["/api • RBAC, read-only demo guard, ontology consistency<br/>mutating demo requests 403, overlapping class sync 503<br/>api_routes.rs:32-39"]
    A --> C["POST client-logs, admin RBAC, settings at 60/min<br/>api_routes.rs:106-115"]
    C --> O["Register ontology/derived and ontology/class-count before<br/>broad ontology scope or Actix takes the prefix and returns 404<br/>api_routes.rs:117-132"]
    O --> G["Export download, api_handler::config, withdrawn addresses,<br/>admin sync, validation • api_routes.rs:135-139"]
    G --> H["Schema, natural language, Jev, pathfinding, semantic<br/>health, metrics, multi-MCP, bots, visualisation, graph export<br/>api_routes.rs:143-161"]
    H --> P["Ontology agent, decisions, Solid, splat, image generation<br/>memory flash and cloud, enrichment proposals, broker inbox<br/>api_routes.rs:163-185"]
    P --> L["Ingest writeback, liveness, KPI, insight loop, trace, layout<br/>api_routes.rs:189-205"]
```

## VC-63.3 Probe responses and the caller's graph view
```mermaid
flowchart TB
    R["Root probes outside API RBAC • api_routes.rs:48-63<br/>API aliases • consolidated_health_handler.rs:204-208"] --> L["/healthz • 200 alive, no subsystem check<br/>consolidated_health_handler.rs:180-182"]
    R --> D{" /readyz • AppState degraded reason?<br/>consolidated_health_handler.rs:186-195"}
    D -->|yes| N["503 not_ready and reason"]
    D -->|no| Y["200 ready"]
    API["/api • api_routes.rs:136 and api_routes.rs:154"] --> H["GET /health • status ok, version, UTC timestamp<br/>api_handler/mod.rs:30-37 and api_handler/mod.rs:103"]
    API --> P["GET /health/physics • read-only, optional identity<br/>consolidated_health_handler.rs:197-203"]
    P --> G{"GetGraphData within 3 s?<br/>consolidated_health_handler.rs:46-81"}
    G -->|yes| V["Count caller-visible nodes and edges<br/>zero nodes → warning even if hidden data exists"]
    G -->|timeout or service failure| E["error in diagnostic status"]
    V --> GPU
    E --> GPU["GPU build • 2 s status timeout, failures downgrade healthy only<br/>no actor → CPU fallback note, omit global node count<br/>consolidated_health_handler.rs:84-122"]
    GPU --> O["Append physics parameters, return status, details and time<br/>consolidated_health_handler.rs:19-44"]
```

## VC-63.4 Which calls use CQRS and where the ports live
```mermaid
flowchart TB
    H["Handlers • application/mod.rs:2-10"] --> G["Graph queries • data, node map, physics state<br/>and auto-balance notifications • application/mod.rs:25-29"]
    H --> O["Ontology • classes, properties, axioms, graph load/save<br/>query, inference results, metrics and validation<br/>application/mod.rs:13-23"]
    H --> D["Settings, physics parameters and knowledge-graph edits<br/>use repository or actor directly • application/mod.rs:5-7"]
    G --> P["GraphRepository, KnowledgeGraphRepository and SettingsRepository<br/>ports/mod.rs:8-20"]
    D --> P
    O --> Q["InferenceEngine and OntologyRepository<br/>visionclaw-domain owns types, old module aliases retained<br/>ports/mod.rs:21-30"]
    Q --> W["Whelk and Oxigraph ontology re-export visionclaw-adapters<br/>adapters/mod.rs:15-23"]
    P --> A["ActorGraphRepository, OxigraphGraphRepository and SQLite settings<br/>adapters/mod.rs:13 and adapters/mod.rs:25-29"]
    A --- S["Other SQLite stores • enrichment with decision facade,<br/>liveness, KPI lineage and shares common to all workers<br/>adapters/mod.rs:30-41"]
    W --- X["Workspace also includes splat and backup • Cargo.toml:20-21"]
```

## VC-63.5 GET /api/config and settings precedence
```mermaid
sequenceDiagram
    participant C as Caller
    participant H as get_app_config
    participant R as SqliteSettingsRepository
    C->>H: GET /api/config (api_handler/mod.rs:104)
    H->>R: Await state.settings_repository.load_all_settings directly (api_handler/mod.rs:39-42)
    R->>R: Select current owner plus global rows, owner first<br/>sqlite_settings_repository.rs:1050-1075
    alt rows exist and decode
        R->>R: Fold typed JSON leaves by key, never overwrite user value with global<br/>sqlite_settings_repository.rs:1081-1105
        R-->>H: Some settings
    else empty
        R-->>H: None (sqlite_settings_repository.rs:1077-1079)
        H->>H: Warn and use AppFullSettings defaults (api_handler/mod.rs:65-71)
    else repository error
        R-->>H: Error
        H-->>C: Configuration retrieval failed (api_handler/mod.rs:92-95)
    end
    opt successful read or defaults
        H-->>C: Version, provider presence, rendering options and XR fields<br/>api_handler/mod.rs:45-90
    end
```
