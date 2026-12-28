---
id: VC-27
title: Agent estate integration — MCP relay, discovery, monitoring, ingest
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/IDENTIFIER-taxonomy.md
adrs: [ADR-2025, ADR-2058, ADR-2090, ADR-2091, ADR-2094, ADR-2142]
sources:
  - ../project/src/services/bots_client.rs
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/src/utils/mcp_tcp_client.rs
  - ../project/src/client/mod.rs
  - ../project/src/client/mcp_tcp_client.rs
  - ../project/src/services/mcp_relay_manager.rs
  - ../project/src/handlers/mcp_relay_handler.rs
  - ../project/src/handlers/consolidated_health_handler.rs
  - ../project/src/actors/client_coordinator_actor.rs
  - ../project/src/services/multi_mcp_agent_discovery.rs
  - ../project/src/handlers/multi_mcp_websocket_handler.rs
  - ../project/src/actors/multi_mcp_visualization_actor.rs
  - ../project/src/actors/mod.rs
  - ../project/src/actors/agent_monitor_actor.rs
  - ../project/src/actors/task_orchestrator_actor.rs
  - ../project/src/services/management_api_client.rs
  - ../project/src/app_state.rs
  - ../project/src/services/agent_visualization_protocol.rs
  - ../project/src/services/agent_visualization_processor.rs
  - ../project/src/handlers/bots_visualization_handler.rs
  - ../project/xr-client/rust/src/render_store.rs
  - ../project/src/agent_events/ingest.rs
  - ../project/src/agent_events/hub.rs
  - ../project/src/agent_events/schema.rs
  - ../project/src/agent_events/provenance.rs
  - ../project/src/actors/agent_demo_director.rs
  - ../project/src/handlers/api_handler/agents_demo.rs
  - ../project/src/main.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959)** One admission check serves the sockets. The interface reports when agent evidence stops arriving. The retired container relay is unavailable.

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

This topic maps how VisionClaw reaches the agent estate: the legacy MCP-TCP poller, the MCP relay and multi-MCP discovery sockets, the Management API monitor, the task orchestrator, the agent visualisation streams, and the `/wss/agent-events` ingest with its provenance. At ec785afa9 `inject_mock_agents` picks its edge targets from the caller's own view of the graph. Otherwise only cited line positions moved. Re-read at a33927b16 (local `main`): citations re-anchored and no VisionClaw behaviour drawn here changed. Agentbox, whose services every peer on this page was, is retired and Stratum is now the agent runtime, so each panel that reaches one now carries an `EXTERNAL` note, and a debt records the defaults that still name Agentbox hosts.

## For the business

Agents working in the background show up in the graph as live participants, with what they touch and when. The topic also records which older integration routes are superseded.

## VC-27.3 MCPRelayActor — `/ws/mcp-relay` session lifecycle (connect/retry/teardown)

```mermaid
sequenceDiagram
    autonumber
    participant Client as WS client
    participant H as mcp_relay_handler()<br/>src/handlers/mcp_relay_handler.rs:438
    participant A as MCPRelayActor<br/>mcp_relay_handler.rs:39, Actor impl :200
    participant O as Orchestrator WS<br/>ORCHESTRATOR_WS_URL default ws://multi-agent-container:3002/ws (:78-79)

    Client->>H: GET /ws/mcp-relay (upgrade) - main.rs:1133
    H->>H: header_token = Authorization Bearer - :475-480 (the ?token= carrier is dev-only :482-494, a release build drops it :496-505)
    alt no token
        H-->>Client: 401 "Authentication required" via the unauthorised closure - :459-467, :507-510
    else NostrService absent or get_session finds no live session
        H-->>Client: 401 fail-closed - :514-516, :518-520
        Note over H: RESOLVED ADR-2090 - the old note here said the token check was logged but not enforced.<br/>The upgrade now resolves the token through NostrService::get_session before ws::start (:445-452), see VC-05.12
    else token names a live session
        H->>A: ws::start(MCPRelayActor::new()) - :523
        A->>A: started() - register the orchestrator health endpoint :209-219, run_interval 30s ping+check (:221-232)
        A->>A: run_interval 60s circuit-breaker stats log (:234-250)
        A->>O: connect_to_orchestrator() - circuit_breaker.execute(connect_async, timeout) (:94-113)
        alt connect ok
            O-->>A: ws_stream split into tx/rx - :121-125
            A->>A: do_send(SetOrchestratorTx(tx)) - :125
            loop forward orchestrator->client (rx.next())
                O-->>A: Text/Binary/Ping/Close - :133-173
                A->>Client: ctx.text(msg) or ctx.binary(msg) - :279,289
            end
        else connect fails or times out
            A->>A: retry_delay = min(5s * 2^(attempts-1), 60s) - :186-189
            A->>A: sleep(retry_delay) then do_send("retry") - :192-193
            A->>A: connect_to_orchestrator() again - :275-276
        end
    end
    Client->>A: ws::Message::Text (JSON)
    alt type == "ping"
        A-->>Client: {"type":"pong", timestamp} - :320-326
    else forward to orchestrator
        alt orchestrator_tx set and healthy
            A->>O: send Text (:350-370) or Binary (:399-419), 5s timeout
        else unhealthy or absent
            A-->>Client: {"type":"error", message} - :333-342,373-380
        end
    end
    Client->>A: ws::Message::Close
    A->>A: ctx.stop() - :424
    A->>A: stopped() logs - :255-257
    Note over A,O: DEBT: is_orchestrator_healthy is only ever set true (mcp_relay_handler.rs:73,302), so the "unhealthy" branches<br/>(:333,390) are unreachable. When the orchestrator stream closes or errors (:141-143, :167-171) the loop ends<br/>without clearing orchestrator_tx or scheduling a retry: later client sends go to a dead sink and only log the failure (:361-368).
    Note over Client: EXTERNAL: the agent services this path reaches were Agentbox services, drawn here at their Agentbox-era defaults.<br/>Agentbox is retired, Stratum is now the agent runtime, and the default hosts named here are not part of it (not re-read)
```

## VC-27.5 MultiMcpVisualizationWs — `/multi-mcp/ws` session and opcodes

```mermaid
sequenceDiagram
    autonumber
    participant Client as WS client
    participant H as multi_mcp_visualization_ws()<br/>src/handlers/multi_mcp_websocket_handler.rs:776
    participant Ws as MultiMcpVisualizationWs<br/>multi_mcp_websocket_handler.rs:410 (Actor::started)
    participant DS as MultiMcpAgentDiscovery<br/>src/services/multi_mcp_agent_discovery.rs:101

    Client->>H: GET /multi-mcp/ws (upgrade) - configure_multi_mcp_routes :867-878
    H->>H: require Authorization Bearer and a live session or 401 - :783-858
    H->>Ws: ws::start(MultiMcpVisualizationWs::new(app_state.multi_mcp_discovery.clone())) - :860-864
    Ws->>Ws: started() - start_heartbeat :413, discovery.attach() :419, spawn sync_running :421, start_health_monitor :422 (ADR-2094), start_position_updates :439 - :410-439
    Note over Ws: started() snapshots discovery.cycle_count() into last_frame_cycle (multi_mcp_websocket_handler.rs:426), so only a cycle that completes after this socket attached can produce a frame -<br/>a stale or empty cache is never replayed as the first frame
    Ws->>DS: attach() moves the subscriber count, sync_running starts the poll loop - multi_mcp_agent_discovery.rs:170, :184-193 (VC-27.4)
    Ws->>Ws: run_interval 1s - cycle_count() above last_frame_cycle triggers send_discovery_data - :431-437
    Ws->>Ws: run_interval 60s recovery-if-idle-300s + circuit stats log - :441-463
    Note over Ws: DOC-DRIFT (RESOLVED 2026-10-12, project 6a1a74b8b/4f4345503) - started() used to register MONITORED_SERVICES health endpoints and call send_discovery_data(ctx) on connect.<br/>Both are gone: the localhost port 8080+i registration no longer exists and nothing is sent at connect, because an empty cache would read as no agents (comment :428-430)
    loop position updates (PerformanceMode: HighFreq=16ms/Normal=100ms/Low=1000ms, OnDemand=none) - multi_mcp_websocket_handler.rs:107-116, :146-155
        Ws->>Ws: do_send(RequestAgentUpdate)
    end
    loop heartbeat every 5s (start_heartbeat) - multi_mcp_websocket_handler.rs:158-171
        alt no pong for >30s
            Ws-->>Client: ctx.close(None) - :165
        else
            Ws-->>Client: ctx.ping(b"ping") - :169
        end
    end
    Client->>Ws: Text "ping" (plain)
    Ws-->>Client: "pong" - :486-489
    Client->>Ws: Text JSON {action, data} - ClientRequest :617-620
    alt action == configure
        Ws->>Ws: handle_client_config(ClientConfig{subscription_filters,performance_mode}) - :311-333
    else action == request_discovery
        Ws->>Ws: handle_discovery_request(ctx) - :335-348, rate-limited to 1 per second :338-344
        Ws->>Ws: send_discovery_data - :249-309
        alt cached verdict or fresh get_server_statuses() says no server connected
            Ws-->>Client: {type:error, message:"No connected MCP servers"} - :257-264, :282-290
        else at least one connected
            Ws-->>Client: {type:discovery_data, servers, agents, topology, stats} filtered by SubscriptionFilters - build_discovery_frame :357-405
        end
    else action == request_agents
        Ws->>Ws: reads CircuitBreaker stats then do_send(RequestAgentUpdate) in both arms - :507-543
    else action == request_performance
        alt has_healthy_services() true
            Ws->>Ws: do_send(RequestPerformanceUpdate) - :559
        else degraded
            Ws-->>Client: cached "performance_data" status=degraded - :546-557
        end
    else action == request_topology
        Ws->>Ws: do_send(RequestTopologyUpdate{swarm_id}) - :562-572
    else unknown action
        Ws-->>Client: send_error_response("Unknown action: ...") - :573-579
    end
    Client->>Ws: ws::Message::Close
    Ws->>Ws: log final circuit-breaker stats, ctx.close(reason) - :586-603
    Ws->>DS: stopped() - detach() :468, spawn sync_running :470, the loop stops when the last socket leaves and its caches are cleared (multi_mcp_agent_discovery.rs:437-450)
    Note over Ws: RESOLVED ADR-2094 (2026-09-05): has_healthy_services (:226) is a pure atomic read of a cached verdict<br/>one monitor task started at connection init publishes it and stops when the client drops (start_health_monitor :180) - no per-call spawn
    Note over Ws: DOC-DRIFT (RESOLVED 2026-10-12, project 6a1a74b8b/4f4345503) - the monitor used to probe localhost port 8080+i through a HealthCheckManager, services that were not the ones discovery polls.<br/>It now folds the discovery service's own per-server is_connected (get_server_statuses :202, fold_service_health :208), one task per connection as before
    Note over H,Ws: RESOLVED ADR-2091 (supersedes an earlier DOC-DRIFT finding that they merely returned<br/>fiction): GET /multi-mcp/status and POST /multi-mcp/refresh are DELETED, not just hardcoded -<br/>configure_multi_mcp_routes only registers /ws now (:867-878). /status served a hardcoded<br/>two-server JSON literal (claude-flow is_connected:true agent_count:4, never queried) and<br/>/refresh echoed "initiated"
    rect rgb(255,235,235)
    Note over Ws,DS: DEBT: request_agents, request_performance and request_topology never reach the discovery service - the RequestAgentUpdate, RequestPerformanceUpdate and<br/>RequestTopologyUpdate handlers only log at debug (multi_mcp_websocket_handler.rs:669-671, :694-699, :705-710). The ADR-2091 addendum names the request_agents circuit-breaker path as a simulation left unchanged
    Note over Ws,DS: OPEN: no client in client/src or xr-client consumes the discovery_data frame, so its shape is provisional and defined only by build_discovery_frame (multi_mcp_websocket_handler.rs:357-405).<br/>Nothing was observed against a live hub, and ruv-swarm and daa have no confirmed endpoint (VC-27.4)
    end
```

## VC-27.11 AgentVisualizationProcessor — `/api/visualization/agents/ws` init/refresh

```mermaid
sequenceDiagram
    autonumber
    participant Client as WS client
    participant H as agent_visualization_ws()<br/>src/handlers/bots_visualization_handler.rs:204
    participant Ws as AgentVisualizationWs<br/>bots_visualization_handler.rs:18, Actor :93
    participant Proto as AgentVisualizationProtocol<br/>services/agent_visualization_protocol.rs:429, new() :451
    participant Proc as AgentVisualizationProcessor<br/>services/agent_visualization_processor.rs:162, new() :168

    Client->>H: GET /api/visualization/agents/ws - configure_routes :472-488
    H->>Ws: ws::start(AgentVisualizationWs::new) - :209
    Ws->>Ws: started() - do_send(InitConnection), start_heartbeat, start_position_updates - :96-104
    Ws->>Ws: handle(InitConnection) -> send_init_state(ctx) - :132-134
    Ws->>Proto: create_init_message("swarm-001","hierarchical", agents=Vec::new()) - :58-59
    Proto->>Proc: create_visualization_packet(agents, swarm_id, topology) - agent_visualization_protocol.rs:535 calling agent_visualization_processor.rs:308
    Proc->>Proc: process_agents() - color/shape/animation via get_visual_properties, spherical fallback position, glow_intensity - :175-257
    Proc->>Proc: create_connections(), create_clusters() - :365-389,391-420
    Proc-->>Proto: AgentVisualizationData{swarm,agents,connections,physics_config,...}
    Proto-->>Ws: init_json (AgentInit list mapped from VisualizedAgent) - agent_visualization_protocol.rs:541-577
    Ws-->>Client: ctx.text(init_json) - :62
    loop position updates every 16ms (bots_visualization_handler.rs:69-78)
        Ws->>Proto: create_position_update() - :74
        opt buffered updates present
            Ws-->>Client: ctx.text(update_json)
        end
    end
    loop heartbeat every 5s (bots_visualization_handler.rs:80-90)
        alt no pong for >10s
            Ws-->>Client: ctx.stop() - :82-85
        else
            Ws-->>Client: ctx.ping(b"ping") - :88
        end
    end
    Client->>Ws: Text {action} - :166-185
    alt action == refresh
        Ws->>Ws: send_init_state(ctx) again - :169-171
    else action == pause_updates or resume_updates
        Ws->>Ws: sets self.paused (ADR-2066 addendum), then debug log - :172-179
    else unknown action
        Ws->>Ws: warn "Unknown client action" - :180-182
    end
    Note over Ws,Proto: PROPOSED ADR-2066 addendum: send_init_state still reports an empty roster, now explicit rather than<br/>disguised - the fake get_real_agent_data() helper is deleted. A real source exists (bots_client.get_agents_snapshot,<br/>bots_client.rs:233) but Agent lacks the profile, task counts, success_rate and timestamp AgentStatus requires, so the<br/>mapping needs a decided contract rather than invented defaults.
    Note over Client,H: OPEN: the upgrade carries no token check of its own (bots_visualization_handler.rs:204-210), unlike /ws/mcp-relay<br/>and /multi-mcp/ws - the /api RbacGate passes public reads through (src/main.rs:1149-1155), so any client can open it.<br/>Today it only ever streams an empty roster, so nothing is exposed - it matters once a real source is wired.
    Note over Ws: RESOLVED ADR-2066 addendum: the actor now carries a paused flag - pause_updates and resume_updates<br/>set it and the 16ms run_interval returns early while it is set, so the opcodes do what they advertise.
    Note over Proto: agent_visualization_protocol::AgentVisualizationMessage is internally tagged<br/>(serde(tag="type"), agent_visualization_protocol.rs:6-23) - the wire "type" field is the serde rename, not the<br/>Rust variant name: Initialize->"init", PositionUpdate->"positions", StateUpdate->"state",<br/>ConnectionUpdate->"connections", MetricsUpdate->"metrics". AgentStateUpdate (agent_visualization_protocol.rs:107-123)<br/>is a partial differential update - every field but id is Option~T~, and its status string's recognised values<br/>(idle/busy/active/initializing/terminating/offline/error, plus XR-swarm blocked/done) map to the XR client's<br/>status halo via render_store::agent_status_code (xr-client/rust/src/render_store.rs:415-423: busy/active/working/running->working,<br/>blocked/error->blocked, done/terminating/offline->done, else idle)
```

## VC-27.13 `/wss/agent-events` ingest — schema validation, hub fan-out, provenance

```mermaid
sequenceDiagram
    autonumber
    participant AB as agentbox management-api<br/>Note: see ES-02
    participant H as agent_events_ws()<br/>src/agent_events/ingest.rs:297-318
    participant Ws as AgentEventsIngestWs<br/>ingest.rs:155, Actor :193
    participant Sch as AgentActionNotification<br/>agent_events/schema.rs
    participant Prov as provenance::record<br/>agent_events/provenance.rs:96
    participant Hub as agent_events::hub<br/>agent_events/hub.rs:22 (HUB_CAPACITY=256)

    rect rgb(240,230,255)
    Note over AB,H: TRUST BOUNDARY - server-to-server ingest (agentbox pushes notifications/agent_action)
    AB->>H: GET /wss/agent-events (upgrade), subprotocol vc-agent-events.v1 - ingest.rs:54,297-318
    H->>H: authenticate() - Bearer or ?token= via NostrService::get_session - :257-294
    alt token valid
        H->>H: session_pubkey = Some(user.pubkey) - :275
    else token invalid and ALLOW_INSECURE_DEFAULTS unset
        H-->>AB: 401 Invalid or expired authentication token - :283-285
    else token invalid and ALLOW_INSECURE_DEFAULTS set (debug/dev-auth builds only)
        H-->>H: warn, accept unauthenticated (session_pubkey=None) - :276-282
    else no token or no NostrService, and ALLOW_INSECURE_DEFAULTS set
        H-->>H: warn, accept unauthenticated - :287-290
    else no token or no NostrService, insecure defaults disallowed
        H-->>AB: 401 Authentication required - :291-293
    end
    end
    H->>Ws: WsResponseBuilder::new(AgentEventsIngestWs, harness).start() - :311-317
    AB->>Ws: Text frame (JSON-RPC notifications/agent_action) - :207
    Ws->>Sch: process_frame(text) - serde_json::from_str + is_canonical() - :100-102
    alt parse fails (Err(_))
        Ws-->>AB: {"error":"malformed_json"} - :229-232
    else parses but not canonical (Ok(_), wrong method or version<3)
        Ws-->>AB: {"error":"non_canonical_envelope"} - :225-228
    else canonical - process_frame itself calls provenance+hub before returning IngestOutcome::Published
        Ws->>Prov: provenance::record(&event) - classify() + record_crossings() - ingest.rs:113, provenance.rs:96-103
        Prov->>Prov: classify by pubkey: 64-hex Attributed, malformed hex Malformed, absent Anonymous - provenance.rs:66-72
        Prov->>Prov: record_crossings: cross_from_agentbox(source_urn), cross_from_agentbox(target_urn) - ADR-2025 closed kind-map (uri.rs), provenance.rs:90-93
        Ws->>Hub: hub::publish(event) - broadcast::Sender, drops oldest under backpressure - ingest.rs:138, hub.rs:32-34
        opt event.has_ctc() true (typed CTC field populated)
            Ws->>Ws: fire_ctc_canary() - one-shot CANARY-VC-REC3-CTC via LivenessHarness - ingest.rs:173-190,221-223
        end
        Ws-->>AB: no ack frame - debug log only, always published regardless of provenance status - :216-220
    end
    Ws->>Ws: Ping/Pong/Close handled - pong echo, ctx.close+stop - :239-246
    Note over Ws,Hub: RESOLVED ADR-2084: ingest.rs module doc (ingest.rs:16-20) once carried stale framing about<br/>this socket relationship to the legacy port-9500 bots_client snapshot path (VC-27.1) - the doc now correctly<br/>states that path is untouched by design (state snapshots, polled every 2s) while this socket carries the<br/>disjoint agent_action payload - no replacement for the port-9500 path exists yet
    Note over AB,H: TENSION: the ?token= query carrier is accepted here in every build (ingest.rs:267-271), while /ws/mcp-relay<br/>compiles it out of release builds under ADR-2058 (mcp_relay_handler.rs:496-505, VC-27.3). The insecure-default<br/>escape is compiled out of release (ingest.rs:64-68), so this is a log-leak exposure, not an auth bypass.
    Note over Prov: SECURITY: ProvenanceStatus::Attributed means a well-formed pubkey was asserted,<br/>NOT that a signature was verified - the wire carries no sig field (provenance.rs:29-38)
    Note over AB: EXTERNAL: the agent services this path reaches were Agentbox services, drawn here at their Agentbox-era defaults.<br/>Agentbox is retired, Stratum is now the agent runtime, and the default hosts named here are not part of it (not re-read)
```

## VC-27.14 AgentDemoDirector — one server-side synthetic producer (ADR-2142)

```mermaid
sequenceDiagram
    autonumber
    participant C as web or XR client
    participant H as set_demo<br/>src/handlers/api_handler/agents_demo.rs:30
    participant D as AgentDemoDirector<br/>src/actors/agent_demo_director.rs:386
    participant G as GraphStateActor
    participant CC as ClientCoordinatorActor
    participant HUB as agent event hub and KPI tap

    C->>H: POST /api/agents/demo {running: true} - authenticated, route agents_demo.rs:51-57
    H->>D: StartAgentDemo - agents_demo.rs:36
    D->>G: GetGraphData - agent_demo_director.rs:468
    G-->>D: graph, reduced by demo_graph_from to public non-agent nodes - agent_demo_director.rs:495-518
    alt no usable node
        D-->>H: Err - the graph has no nodes the demo agents can work on - agent_demo_director.rs:476-478
        H-->>C: 409 Conflict - agents_demo.rs:38
    else director built
        D-->>H: DemoStatus running with the six reserved agent ids - agent_demo_director.rs:409-414
        H-->>C: 200 - agents_demo.rs:37
    end
    loop every 250 ms TICK while a director exists - agent_demo_director.rs:394, :427
        D->>D: DemoDirector.tick advances stagger, work, follow-an-edge and rest per agent - agent_demo_director.rs:212, :432
        D->>CC: BroadcastAgentActionFrame of the raw action events - agent_demo_director.rs:434
        CC->>CC: broadcast_agent_actions encodes one 0x23 frame per pubkey, dropping events whose target is hidden from it,<br/>and sends nothing while the filter is on and node types are not loaded - src/actors/client_coordinator_actor.rs:518, :525, :533, :538, :548
    end
    Note over D,HUB: INVARIANT: the demo never enters the agent event hub - a synthetic event there would be persisted by the KPI tap.<br/>Frames go to the client coordinator only, the same door real agent actions leave through<br/>src/actors/agent_demo_director.rs:3-6
    Note over D: the six agents carry reserved ids 0x80000000 | 0xD001..0xD006 and nothing in a frame says demo, so provenance lives in code alone<br/>src/actors/agent_demo_director.rs:35, :47, :205-207
    C->>H: POST /api/agents/demo {running: false} - agents_demo.rs:43
    H->>D: StopAgentDemo drops the director, frames stop and clients' evidence expiry retires the agents - agent_demo_director.rs:450-453
    Note over C,H: GET /api/agents/demo takes no AuthenticatedUser extractor at handler level and returns the director's state, so either client's button reflects a demo the other started<br/>src/handlers/api_handler/agents_demo.rs:20-27
```

**What it shows:** the shared agents demo as a server-side producer of agent-action frames that is started and stopped through one authenticated endpoint and fans out through the client coordinator, bypassing the agent-event hub that VC-27.13 describes.

**Why it is this way:** ADR-2142 (2026-10-14) replaced two client-side demo producers, each feeding only its own screen, with one director both clients control; it stays out of the hub so synthetic events never reach durable records. The decision is accepted and implemented, with activation staged.
