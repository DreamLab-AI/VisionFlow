---
id: VC-02
title: Graph messages, position delivery and peer actor surfaces
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2005, ADR-2007, ADR-2045, ADR-2141, ADR-2142]
sources:
  - ../project/docs/BASELINE-architecture.md
  - ../project/src/app_state.rs
  - ../project/src/main.rs
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/src/actors/graph_state_actor.rs
  - ../project/src/actors/physics_orchestrator_actor.rs
  - ../project/src/actors/client_coordinator_actor.rs
  - ../project/src/actors/ontology_actor.rs
  - ../project/src/actors/semantic_processor_actor.rs
  - ../project/src/actors/optimized_settings_actor.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/elevation_voice.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/actors/voice_interface_actor.rs
  - ../project/src/actors/voice_commands.rs
  - ../project/src/actors/multi_mcp_visualization_actor.rs
  - ../project/src/actors/agent_monitor_actor.rs
  - ../project/src/actors/agent_beam_actor.rs
  - ../project/crates/visionclaw-actors/src/supervisor.rs
  - ../project/tests/orchestration_improvements_test.rs
  - ../project/src/actors/mod.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** A lost graph child degrades readiness until restart. Voice tasks require confirmation. See VC-64.3 and VC-35.16.

## For developers

See [VC-64](64-graph-supervisor.md) for actor ownership, graph message delivery and the response to a lost mailbox. The catalogue below covers payloads and peer actors at the declared revision.

## For the business

Graph updates, position streaming, elevation and voice use different channels. A healthy socket alone cannot confirm that a graph request succeeded.

## VC-02.9 Message catalogue — client_messages, graph_messages, broadcast_messages
```mermaid
classDiagram
    class ClientCoordinatorActor {
      <<actor>>
      src/actors/client_coordinator_actor.rs
    }
    class RegisterClient {
      +ClientRecipients recipients
      result() Result~usize,String~
    }
    class ClientRecipients {
      +Recipient~SendToClientBinary~ binary
      +Recipient~SendToClientText~ text
      +Recipient~SendInitialGraphLoad~ initial_load
    }
    class UnregisterClient {
      +usize client_id
    }
    class BroadcastMessage {
      +String message
    }
    class GraphServiceSupervisor {
      <<actor>>
    }
    class GetGraphData {
      result() Result~Arc,String~
    }
    class UpdateGraphData {
      +Arc~ServiceGraphData~ graph_data
      result() Result~(),String~
    }
    class UpdateNodePositions {
      +List~u32,BinaryNodeData~ positions
      +Option~MessageId~ correlation_id
      result() Result~(),String~
    }
    class AddNodesFromMetadata {
      +MetadataStore metadata
      result() Result~(),String~
    }
    class AddEdge {
      +Edge edge
      result() Result~(),String~
    }
    class NodeInteractionMessage {
      +u32 node_id
      +u64 holder
      +NodeInteractionType interaction_type
      +Option~List~f32~~ position
      result() Result~(),VisionClawError~
    }
    RegisterClient *-- ClientRecipients
    ClientCoordinatorActor ..> RegisterClient
    ClientCoordinatorActor ..> UnregisterClient
    ClientCoordinatorActor ..> BroadcastMessage
    GraphServiceSupervisor ..> GetGraphData
    GraphServiceSupervisor ..> UpdateGraphData
    GraphServiceSupervisor ..> UpdateNodePositions
    GraphServiceSupervisor ..> AddNodesFromMetadata
    GraphServiceSupervisor ..> AddEdge
    GraphServiceSupervisor ..> NodeInteractionMessage
    note for GetGraphData "src/actors/messages/ — RegisterClient/UnregisterClient/BroadcastMessage\nowned by client_coordinator_actor.rs consumer; Result types confirmed from\nHandler impls at graph_service_supervisor.rs:1504,1729,2072,1759,2217,2081"
```

## VC-02.12 PhysicsOrchestratorActor — handled messages and the position path (ADR-2141)
```mermaid
sequenceDiagram
    autonumber
    participant GSS as GraphServiceSupervisor<br/>src/actors/graph_service_supervisor.rs:777
    participant PO as PhysicsOrchestratorActor<br/>src/actors/physics_orchestrator_actor.rs
    participant GPU as GPU boundary<br/>see VC-10
    participant CC as ClientCoordinatorActor<br/>src/actors/client_coordinator_actor.rs:1472

    GSS->>PO: StartSimulation (src/actors/graph_service_supervisor.rs:1785)
    GSS->>PO: SimulationStep (:1802)
    GSS->>PO: UpdateSimulationParams (:1854, now boxed Box~UpdateSimulationParams~ in SupervisorMessage and BufferedMessage)
    GSS->>PO: ForceResumePhysics (:1882)
    GSS->>PO: NodeInteractionMessage (:2081), now carrying the holder connection id
    PO->>PO: track_hold_owner, Dragged records node to holder, Released clears only the same holder's hold (physics_orchestrator_actor.rs:1190-1201, :1208)
    Note over PO: any hold zeroes the step interval and blocks the equilibrium auto-pause (physics_orchestrator_actor.rs:313-318, :680-683),<br/>so a stale release from a previous holder can no longer put the orchestrator to sleep mid-drag (drag holds see VC-52)
    GSS->>PO: StoreGPUComputeAddress (:1911 handler, do_send at :1945, from the GPUManagerActor GetForceComputeActor reply)
    GSS->>PO: ForceComputeActorReplaced (subscribed by wire_force_compute_subscribers :610, so a restarted ForceComputeActor gets the graph again)
    GPU->>GSS: UpdateNodePositions from ForceComputeActor (handler :2072)
    GSS->>CC: PublishPositions via publish_positions (:624)
    CC->>CC: update_position_cache then pump, each client streamed its next chunk until acknowledged (client_coordinator_actor.rs:1472-1479)
    Note over PO,CC: INVARIANT (ADR-2141) — PhysicsOrchestratorActor has no UpdateNodePositions handler and<br/>no client_coordinator_addr: the position path is GPU to ForceComputeActor to GraphServiceSupervisor<br/>to ClientCoordinatorActor to WebSocket (physics_orchestrator_actor.rs:585-588)
    Note over GSS,CC: DRIFT: docs/BASELINE-architecture.md:448-450 still routes the position broadcast<br/>through PhysicsOrchestratorActor, and its :174-176 reads the same way
```

**Drift (BASELINE-architecture.md vs code):** `docs/BASELINE-architecture.md:448-450` and `:174-176` name `PhysicsOrchestratorActor` as the hop between `ForceComputeActor` and `ClientCoordinatorActor`; `src/actors/graph_service_supervisor.rs:2072-2078` hands `UpdateNodePositions` to `publish_positions` (`:624`), which sends `PublishPositions` straight to the coordinator, and the orchestrator has no handler for it (`src/actors/physics_orchestrator_actor.rs:585-588`).

## VC-02.18 ElevationActor (+ elevation_voice.rs) and DecisionElevationActor
```mermaid
sequenceDiagram
    autonumber
    participant APP as AppState::new<br/>src/app_state.rs:1206-1224
    participant EL as ElevationActor<br/>src/actors/elevation_actor.rs:191
    participant EV as elevation_voice<br/>src/actors/elevation_voice.rs
    participant MAIN as main<br/>src/main.rs:576
    participant DE as DecisionElevationActor<br/>src/actors/decision_elevation_actor.rs:175

    alt ELEVATION_ACTOR_ENABLED gate passes (src/actors/elevation_actor.rs:191)
        APP->>EL: ElevationActor::new(graph_adapter, sqlite_enrichment_repository, speech_service, Some(ontology_repository)).start() (:1206)
        Note over EL,EV: voice-guided path when local speech stack (Whisper STT, PocketTts TTS) is up (app_state.rs:1201-1203) — elevation_voice.rs
    else gate closed
        APP->>APP: log "ElevationActor disabled" (src/app_state.rs:1222)
    end
    Note over MAIN,DE: DecisionElevationActor is started in main() src/main.rs:576, NOT in AppState::new —<br/>a second, separately-gated ACSP actor family alongside ElevationActor
    alt DECISION_ELEVATION_ENABLED gate passes (src/actors/decision_elevation_actor.rs:175)
        MAIN->>DE: DecisionElevationActor::new() then actix::Actor::start(actor) (src/main.rs:576-578)
        MAIN->>MAIN: wrap in ActorElevationSink (src/main.rs:581), fed to DecisionService.with_elevation_sink (src/main.rs:598)
    else gate closed
        MAIN->>MAIN: log "DecisionElevationActor disabled" (src/main.rs:585)
    end
```

## VC-02.19 VoiceInterfaceActor (+ voice_commands.rs) and MultiMcpVisualizationActor
```mermaid
sequenceDiagram
    autonumber
    participant APP as AppState::new<br/>src/app_state.rs:1229-1240
    participant VI as VoiceInterfaceActor<br/>src/actors/voice_interface_actor.rs
    participant VC as voice_commands<br/>src/actors/voice_commands.rs
    participant MMV as MultiMcpVisualizationActor<br/>src/actors/multi_mcp_visualization_actor.rs

    alt speech_service Some
        APP->>VI: VoiceInterfaceActor::new(task_orchestrator_addr.clone(), speech_service.clone()).start() (:1229)
        VI->>VC: dispatch parsed spoken command to settings-assistant path
    else speech_service None
        APP->>APP: log "VoiceInterfaceActor disabled (no speech service)" (:1239)
    end
    Note over MMV: MultiMcpVisualizationActor has no start() call found in src/app_state.rs or src/main.rs —<br/>coverage gap, reported not diagrammed further (see report)
```
