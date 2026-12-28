---
id: VC-64
title: Graph actor ownership, message delivery and readiness after child loss
area: visionclaw
aliases:
  VC-02.1: VC-64.1
  VC-02.2: VC-64.1
  VC-02.3: VC-64.2
  VC-02.4: VC-64.3
  VC-02.5: VC-64.3
  VC-02.6: VC-64.3
  VC-02.7: VC-64.3
  VC-02.10: VC-64.2
  VC-02.15: VC-64.1
governing: []
adrs: [ADR-2045, ADR-2141, ADR-2142]
sources:
  - ../project/src/app_state.rs
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/src/handlers/consolidated_health_handler.rs
verified_commit: 955f9744d9598780c24da77488fbbe5e2079f201
---

## For developers

AppState hands one coordinator to the supervisor. Follow ownership in VC-64.1, delivery in VC-64.2 and the health signal in VC-64.3.

## For the business

A process can still answer a liveness probe after a component stops. Readiness tells the operator when to take the server out of service.

## VC-64.1 Who starts each actor and owns each address

```mermaid
flowchart TB
    A["AppState creates the client coordinator<br/>app_state.rs:672-696"] --> C["ClientCoordinatorActor"]
    A --> S["GraphServiceSupervisor receives the graph adapter and coordinator<br/>app_state.rs:699-711"]
    C --> S
    S --> G["GraphStateActor receives readiness, node numbers and analytics<br/>graph_service_supervisor.rs:506-517"]
    S --> P["PhysicsOrchestratorActor holds the supervisor address<br/>graph_service_supervisor.rs:519-524"]
    G --> W["Push type arrays for classification and visibility<br/>graph_service_supervisor.rs:526-531"]
    W --> C
    S --> T["Schedule communities, PageRank, anomalies and connected components<br/>graph_service_supervisor.rs:765-800"]
    A --> B["Register the beam separately<br/>app_state.rs:713-715"]
    B --> S
    A --> O["Optimized settings receives the graph service address<br/>app_state.rs:935-946"]
    A --> E["Elevation and voice start only when their constructors return an actor<br/>app_state.rs:1071-1108"]
```

## VC-64.2 Delivery semantics and the two position consumers

```mermaid
flowchart LR
    S["GraphServiceSupervisor"] --> G["Graph reads, reload, update and add from metadata<br/>graph_service_supervisor.rs:840-875,908-929,1023-1086"]
    S --> P["Physics commands"]
    P --> D["StartSimulation queues work and returns OK when an address exists<br/>Missing actor returns an error<br/>graph_service_supervisor.rs:1087-1102"]
    P --> R["SimulationStep awaits a reply and reports mailbox failure<br/>graph_service_supervisor.rs:1104-1129"]
    P --> I["Node interaction and release holder<br/>graph_service_supervisor.rs:1383-1422"]
    S --> B{"Agent beam registered?<br/>graph_service_supervisor.rs:1336-1370"}
    B -->|yes| U["Forward bot graph or payment projection"]
    B -->|no| L["Warn and drop"]
    S --> X["UpdateNodePositions<br/>graph_service_supervisor.rs:1374-1382"]
    X --> C["PublishPositions to coordinator<br/>node ID, position and velocity for streaming<br/>graph_service_supervisor.rs:484-500"]
    X --> H["If graph state exists, send original message for REST polling<br/>graph_service_supervisor.rs:501-504"]
```

## VC-64.3 Lost mailbox, readiness and recovery boundary

```mermaid
sequenceDiagram
    participant S as GraphServiceSupervisor
    participant D as Shared degraded reason
    participant H as Health probes
    loop Every 30 seconds, graph_service_supervisor.rs:314,533
        S->>S: Check graph state, physics and client coordinator addresses<br/>graph_service_supervisor.rs:539-551
        alt connected or already recorded
            S->>S: Skip duplicate report
        else newly absent or disconnected
            S->>S: Record child name and log restart requirement
            S->>D: Add reason, graph_service_supervisor.rs:552-558
        end
    end
    Note over S,D: Other actors retain addresses. A replacement would leave stale senders.<br/>Recovery requires a server restart, graph_service_supervisor.rs:11-13
    H->>D: Read shared reason, consolidated_health_handler.rs:186-187
    alt reason present
        H->>H: Readiness 503 with reason, consolidated_health_handler.rs:188-191
    else no reason
        H->>H: Readiness 200, consolidated_health_handler.rs:192-194
    end
    Note over H: Liveness answers 200 separately, consolidated_health_handler.rs:181
```
