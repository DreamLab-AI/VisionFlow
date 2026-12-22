---
id: ES-14
title: Agent-event path now — VisionClaw ingest with no producer, beams, legacy MCP paths and the management API with no counterpart
area: estate
governing:
  - ../project/docs/PROTOCOL-registry.md
  - ../project/docs/GPU-wire-abi.md
adrs: [visionclaw:ADR-2142, visionclaw:ADR-2020, visionclaw:ADR-2083, visionclaw:ADR-2084, visionclaw:ADR-2085, visionclaw:ADR-2088, visionclaw:ADR-2089, visionclaw:ADR-2090, visionclaw:ADR-2091]
sources:
  - ../project/agentbox/management-api/utils/agent-event-publisher.js
  - ../project/src/agent_events/ingest.rs
  - ../project/src/agent_events/schema.rs
  - ../project/src/agent_events/hub.rs
  - ../project/src/agent_events/provenance.rs
  - ../project/src/agent_events/mod.rs
  - ../project/src/actors/agent_beam_actor.rs
  - ../project/src/actors/agent_demo_director.rs
  - ../project/src/handlers/api_handler/agents_demo.rs
  - ../project/src/actors/client_coordinator_actor.rs
  - ../project/src/utils/binary_protocol.rs
  - ../project/src/utils/unified_gpu_compute/construction.rs
  - ../project/src/utils/unified_gpu_compute/buffers.rs
  - ../project/src/utils/unified_gpu_compute/memory.rs
  - ../project/src/utils/unified_gpu_compute/execution.rs
  - ../project/client/src/features/visualisation/components/TransientBeamsLayer.tsx
  - ../project/client/src/store/transientBeamStore.ts
  - ../project/client/src/store/websocket/binaryProtocol.ts
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/src/app_state.rs
  - ../project/src/handlers/mcp_relay_handler.rs
  - ../project/src/handlers/multi_mcp_websocket_handler.rs
  - ../project/src/main.rs
  - ../project/src/services/bots_client.rs
  - ../project/src/services/management_api_client.rs
  - ../project/src/services/mcp_relay_manager.rs
  - ../project/src/services/multi_mcp_agent_discovery.rs
  - ../project/src/utils/mcp_tcp_client.rs
  - ../project/docs/explanation/visionflow-coordination-platform.md
  - ../project/src/services/kpi_compute.rs
  - ../project/src/actors/task_orchestrator_actor.rs
  - ../project/src/actors/agent_monitor_actor.rs
  - ../project/src/services/briefing_service.rs
  - docs/diagrams/agentbox-to-stratum.md
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## ES-14.1 Ingest with no producer — /wss/agent-events auth, envelope validation and hub publish
```mermaid
sequenceDiagram
    autonumber
    participant NOP as producer side<br/>Agentbox retired, Stratum has none
    participant VCW as agent_events_ws<br/>src/agent_events/ingest.rs:296-297
    participant NS as NostrService.get_session<br/>src/agent_events/ingest.rs:274
    participant PF as process_frame<br/>src/agent_events/ingest.rs:100
    participant PROV as provenance::record<br/>src/agent_events/provenance.rs:96
    participant HUB as AGENT_EVENT_HUB<br/>src/agent_events/hub.rs:24
    participant BA as AgentBeamActor<br/>src/actors/agent_beam_actor.rs:303
    participant KPI as run_agent_event_tap<br/>src/services/kpi_compute.rs:647

    Note over NOP: GAP: no emit route, no forwarder and no bearer for the socket.<br/>agentbox-to-stratum.md:27 records AB-17 as None
    rect rgb(245,230,230)
    Note over NOP,VCW: TRUST BOUNDARY (server to server), subprotocol vc-agent-events.v1
    NOP--xVCW: no GET /wss/agent-events upgrade arrives
    VCW->>NS: authenticate(req, app_state)<br/>src/agent_events/ingest.rs:257,302
    alt token present, session valid
        NS-->>VCW: Some(user.pubkey)
    else token invalid or expired, ALLOW_INSECURE_DEFAULTS set (debug or dev-auth only)
        NS-->>VCW: None (warn, dev bypass)
    else token invalid or expired, insecure defaults off
        VCW-->>NOP: 401 Unauthorized "Invalid or expired authentication token"
    else no token, insecure defaults off
        VCW-->>NOP: 401 Unauthorized "Authentication required for the agent-events socket"
    end
    VCW->>VCW: WsResponseBuilder.protocols(&[SUBPROTOCOL]).start()<br/>src/agent_events/ingest.rs:311,316
    end
    VCW->>PF: process_frame(&text) per inbound text frame
    alt jsonrpc is 2.0, method matches, kind is agent_action, event.version at least 3
        PF->>PROV: record(&event)
        PROV-->>PF: IngestProvenance{status,source_crossing,target_crossing}
        PF->>HUB: hub::publish(event)<br/>src/agent_events/hub.rs:32
        HUB-->>PF: receivers count
        opt ctc_present
            VCW->>VCW: fire_ctc_canary CANARY-VC-REC3-CTC, one-shot<br/>src/agent_events/ingest.rs:173-190
        end
    else valid JSON-RPC, wrong method or version below 3
        PF-->>VCW: IngestOutcome::NonCanonical, reply error non_canonical_envelope
    else not parseable JSON
        PF-->>VCW: IngestOutcome::Malformed, reply error malformed_json
    end
    BA->>HUB: hub::subscribe() at agent_beam_actor.rs:303
    KPI->>HUB: hub::subscribe() at kpi_compute.rs:647, one volume row per envelope
    Note over HUB: INVARIANT: HUB_CAPACITY=256 tokio broadcast channel, a lagged receiver observes<br/>RecvError::Lagged(skipped) and resyncs on the next frame, drop-oldest, no crash.<br/>hub::publish at ingest.rs:138 is the only publisher in src/, so with no producer the hub stays empty
```

**Open:** the producer half of the agent-event stream has no successor: `agentbox-to-stratum.md:27` records AB-17 as None, so `/wss/agent-events` (`src/agent_events/ingest.rs:296-297`) and both hub subscribers (`src/actors/agent_beam_actor.rs:303`, `src/services/kpi_compute.rs:647`) wait on a stream that nothing now sends. Beams still reach clients only from the demo director (`src/actors/agent_demo_director.rs:394`, which never enters the hub) and the roster poll of ES-14.7. Whether to retire the ingest or define a Stratum producer is undecided in source.

**Tension:** this ingest socket still reads `?token=` in every build (`src/agent_events/ingest.rs:267-271`), while ADR-2090's amendment compiles the query carrier out of release on `/ws/mcp-relay` and `/multi-mcp/ws` (`src/handlers/mcp_relay_handler.rs:482,496`).

**Drift:** `src/agent_events/mod.rs:13` and `src/agent_events/ingest.rs:11,24` still send the reader to `agent_beam_actor.rs:327` for the packed-CSR reason, but the `gluon_deferral_note` block was deleted by 4a3452c91. At this stamp `src/actors/agent_beam_actor.rs:331` is the `BeamCoalescer` construction and the comment at `src/actors/agent_beam_actor.rs:406` still names the deleted note; `src/agent_events/hub.rs:4-7` still calls the render actor future and latent although it ships.

## ES-14.2 Canonical wire envelope — AgentActionNotification / AgentActionEnvelope
```mermaid
classDiagram
    class AgentActionNotification {
      +String jsonrpc
      +String method
      +AgentActionParams params
      +is_canonical() bool
    }
    class AgentActionParams {
      +String kind
      +AgentActionEnvelope event
      +u8 message_type
      +u8 protocol_version
      +String timestamp
    }
    class AgentActionEnvelope {
      +u8 version
      +u64 id
      +u32 source_agent_id
      +u32 target_node_id
      +u8 action_type
      +String action_type_name
      +u64 timestamp
      +u32 duration_ms
      +Option~String~ source_urn
      +Option~String~ target_urn
      +Option~String~ pubkey
      +Option~u64~ token_count
      +Option~String~ handoff_id
      +Option~String~ verification
      +Option~String~ intent
      +Value metadata
      +action_type() AgentActionType
      +has_ctc() bool
      +declared_intent() Option~str~
      +to_binary_event() AgentActionEvent
    }
    AgentActionNotification --> AgentActionParams : params
    AgentActionParams --> AgentActionEnvelope : event
    note for AgentActionEnvelope "src/agent_events/schema.rs:61-147 - is_canonical requires jsonrpc==2.0,<br/>method==notifications/agent_action, kind==agent_action, version>=3<br/>(src/agent_events/schema.rs:36-41)"
    note for AgentActionEnvelope "token_count aliases token_burden, handoff_id aliases handoff_count, verification aliases<br/>verification_outcome (serde alias, both spellings parse) -<br/>src/agent_events/schema.rs:116-121"
```

**Open:** agentbox puts `failure_mode` (REC-5) and `authority_class` (REC-6) on the wire envelope (`agentbox/management-api/utils/agent-event-publisher.js:326,335`), but the Rust mirror declares neither field and does not deny unknown fields (`src/agent_events/schema.rs:60-147`), so both are parsed away at ingest. Whether VisionClaw should carry the MAST tag and the authority class through to the hub is undecided in source. The Agentbox emitter is retired with no successor (`agentbox-to-stratum.md:27`), so the question now concerns only a future producer.

## ES-14.3 Hub fan-out and beam coalescing — backpressure to ClientCoordinatorActor
```mermaid
sequenceDiagram
    autonumber
    participant HUB as AGENT_EVENT_HUB<br/>src/agent_events/hub.rs:24
    participant BA as AgentBeamActor<br/>src/actors/agent_beam_actor.rs:203
    participant BC as BeamCoalescer<br/>src/actors/agent_beam_actor.rs:124
    participant CC as ClientCoordinatorActor<br/>src/actors/client_coordinator_actor.rs:776
    participant DEMO as AgentDemoDirector<br/>src/actors/agent_demo_director.rs:386

    BA->>HUB: agent_events::hub::subscribe()<br/>src/actors/agent_beam_actor.rs:303
    loop forwarding task, empty backlog blocks on rx.recv()
        HUB->>BA: rx.recv().await
        alt Ok(envelope)
            BA->>BA: project_joined: project_action (to_binary_event + stamp_agent_flag 0x80000000)<br/>then join to the roster agent its metadata taskId names<br/>src/actors/agent_beam_actor.rs:180-184,189-198
            BA->>BC: push(event) [drop-oldest past MAX_PENDING_ACTIONS=256]
        else RecvError::Lagged(skipped)
            BA->>BA: warn hub lagged, skipped frame(s) - resyncing, continue loop
        else RecvError::Closed
            break hub sender dropped, forwarding task exits
                BA->>BA: info hub closed - forwarding task exiting
            end
        end
    end
    loop absorb queued burst, non-blocking, cap MAX_COALESCE_PER_FLUSH=256
        BA->>BC: try_recv -> push(event)
    end
    BA->>BC: encode_pending()
    alt backlog non-empty
        BC-->>BA: Some(0x23 multi-action frame)
        BA->>CC: coordinator.try_send(BroadcastAgentActionFrame(frame))
        alt mailbox has room
            CC-->>BA: Ok(())
            BA->>BC: clear()
        else SendError::Full(mailbox full)
            CC-->>BA: Err(Full)
            BA->>BA: rate-limited warn every BACKPRESSURE_WARN_INTERVAL=10s, backlog HELD (not cleared)
            Note over BA,BC: INVARIANT: held backlog is retried at FLUSH_RETRY_INTERVAL=20ms so the burst tail is never stranded
        else SendError::Closed
            CC-->>BA: Err(Closed)
            BA->>BA: error coordinator closed - forwarding task exiting, break
        end
    else backlog empty
        BC-->>BA: None
    end
    opt swarm roster arrives (UpdateBotsGraph, forwarded by GraphServiceSupervisor)
        BA->>CC: roster presence and state frames via try_send, plus a keep-alive on ROSTER_TICK 1 s<br/>src/actors/agent_beam_actor.rs:222-236,248,250-268,307-313
    end
    opt shared agents demo running (ADR-2142, POST /api/agents/demo, src/handlers/api_handler/agents_demo.rs:30)
        DEMO->>CC: every 250 ms tick: coordinator.do_send(BroadcastAgentActionFrame(encode_agent_actions(events))), reserved ids 0x8000D001 to 0x8000D006, never enters the hub<br/>src/actors/agent_demo_director.rs:394,433-435
    end
    CC->>CC: client_manager.read().broadcast_agent_actions(events, node_type_arrays): one 0x23 frame per client, holding only the actions whose KG target that client may see (ADR-060), fail closed until classified<br/>src/actors/client_coordinator_actor.rs:1389-1401, fn :518
    CC->>CC: settle_broadcast_result(&broadcast_result, "agent-action frame") (ADR-031 item 5)<br/>src/actors/client_coordinator_actor.rs:1403, fn :831
    opt closed or congested clients
        CC->>CC: closed clients are evicted via manager.unregister_client(id) :842-847 - congested clients only skip this frame and are tracked by record_congestion :840 and evict_stalled :841
    end
    Note over CC: Changed by d90064950 (fix(ws), after the previous stamp) - the inline slow-client eviction loop right after broadcast_to_all became settle_broadcast_result,<br/>which evicts closed clients at once, only skips a frame for a congested one, and calls evict_stalled on every broadcast (src/actors/client_coordinator_actor.rs:831-850, evict_stalled :452)<br/>to unregister a client that has stayed congested for its stall timeout
    Note over BC: INVARIANT: past MAX_PENDING_ACTIONS=256 the OLDEST buffered action is evicted and<br/>dropped_total incremented - never a silent drop-and-spam
```

**Drift:** since the previous stamp `AgentBeamActor` is no longer only the hub's beam forwarder. It also owns the real-agent roster: `GraphServiceSupervisor` forwards every `UpdateBotsGraph` to it (`src/actors/graph_service_supervisor.rs:2045-2051`), and it emits presence and state `0x23` frames from that roster on a 1 s tick (`src/actors/agent_beam_actor.rs:248,307-313`). Those roster frames go through `broadcast`, a plain `try_send` that logs and drops on a full mailbox (`src/actors/agent_beam_actor.rs:222-236`), so the held-backlog invariant below covers hub actions only. The comment at `src/actors/agent_beam_actor.rs:306` says the keep-alive fires every 5 s while the tick constant is 1 s; the 5 s cadence may live inside `RosterFeed::tick`, which this topic did not trace.

## ES-14.4 Binary wire 0x23 AGENT_ACTION — single event and batch layout
```mermaid
classDiagram
    class MessageType {
      <<enum>>
      AgentAction = 0x23
    }
    class AgentActionEvent {
      +u32 source_agent_id
      +u32 target_node_id
      +u8 action_type
      +u32 timestamp
      +u16 duration_ms
      +List~u8~ payload
      +encode() List~u8~
      +decode(data) AgentActionEvent
      +get_action_type() AgentActionType
    }
    class AgentActionType {
      <<enum>>
      Query = 0
      Update = 1
      Create = 2
      Delete = 3
      Link = 4
      Transform = 5
    }
    AgentActionEvent --> AgentActionType : action_type
    note for AgentActionEvent "single frame src/utils/binary_protocol.rs:1561-1571: byte0=0x23 tag, then<br/>AGENT_ACTION_HEADER_SIZE=15 bytes: [0-3]source_agent_id [4-7]target_node_id [8]action_type<br/>[9-12]timestamp [13-14]duration_ms, then variable payload - all multi-byte fields<br/>little-endian"
    note for AgentActionEvent "batch frame src/utils/binary_protocol.rs:1652-1672: [0]0x23 tag [1-2]u16 event_count, then<br/>per-event: [u16 event_len][event bytes minus its own tag byte] repeated event_count times"
    note for AgentActionEvent "decode_agent_actions src/utils/binary_protocol.rs:1675 rejects<br/>data.len()>MAX_PAYLOAD_SIZE at :1680, the 10MB const at :63, before parsing any event"
```

## ES-14.5 Client render — decode, beam store, DIVERGENCE beam+gluon vs class_charge
```mermaid
sequenceDiagram
    autonumber
    participant WS as processBinaryData<br/>client/src/store/websocket/binaryProtocol.ts:464
    participant DEC as decodeAgentActions<br/>client/src/services/binaryProtocol
    participant DISP as dispatchAgentActions<br/>client/src/store/websocket/binaryProtocol.ts:442
    participant STORE as transientBeamStore<br/>client/src/store/transientBeamStore.ts:65
    participant LAYER as TransientBeamsLayer<br/>client/src/features/visualisation/components/TransientBeamsLayer.tsx:69

    WS->>WS: firstByte = DataView(data).getUint8(0)
    alt firstByte == MessageType.AGENT_ACTION (0x23)
        WS->>WS: handleAgentActionTagged(data): decodeAgentActions(data.slice(1)) if byteLength>=18<br/>client/src/store/websocket/binaryProtocol.ts:435-439
        Note over WS: Fixed by ADR-2099 (2026-09-05): the 0x23 frame is a bare [tag][count]... layout, never the<br/>6-byte framed header. The unreachable handleAgentAction parseHeader branch is DELETED, not kept<br/>as a fallback - parseHeader reads type from offset 0, the same first byte processBinaryData tests at<br/>binaryProtocol.ts:475,484 before returning. Tests assert extractPayload is never reached for 0x23 - binaryProtocolAgentAction.test.ts
    else firstByte in {PROTOCOL_V3, PROTOCOL_V5}
        WS->>WS: handleLegacyBinaryData(data)
    else any other lead byte
        WS->>WS: parseHeader then switch on header.type - GRAPH_UPDATE / VOICE / POSITION<br/>default falls through to handleLegacyBinaryData. No AGENT_ACTION case exists here (ADR-2099)
    end
    WS->>DEC: decodeAgentActions(payload)
    DEC-->>WS: AgentActionEvent[]
    WS->>DISP: dispatchAgentActions(actions)
    DISP->>DISP: drop ADR-2142 state frames from the work set, binaryProtocol.ts:446
    DISP->>DISP: emit('agent-action', work) [live transcript + attention heat]
    DISP->>STORE: pushTransientBeams(work)
    DISP->>DISP: every action, state frames included, to the agent registry, binaryProtocol.ts:455
    STORE->>STORE: pushBeams: clampDuration (MIN_BEAM_DURATION_MS=400, DEFAULT=1500), FIFO cap MAX_TRANSIENT_BEAMS=256, state frames filtered again<br/>client/src/store/transientBeamStore.ts:58-63,26,71
    LAYER->>STORE: useTransientBeams() reads beams, calls pruneExpired() every frame
    LAYER->>LAYER: render coloured cylinder agent-node -> KG-node, opacity fade-in/hold/fade-out over durationMs, shape by action_type
    Note over LAYER: DIVERGENCE: render is a beam coloured cylinder only, no attractive gluon edge is wired.<br/>archived draft ADR docs/archive/adr/ADR-059-bidirectional-agent-channel-server.md rationale<br/>only specified a class_charge-modulation gluon, retracted because class_charge is bulk<br/>ontology-clustering metadata uploaded whole-array at construction<br/>src/utils/unified_gpu_compute/construction.rs:65, buffers.rs:147 (default charge 1.0, allocated by the registered table at construction.rs:444) memory.rs:100 upload_class_metadata<br/>execution.rs:992 with no per-node update path
    Note over LAYER: DIVERGENCE: the transient-attractive-edge gluon is still DEFERRED and only the beam ships today. DOC-DRIFT: the rationale block this note used to cite<br/>(agent_beam_actor.rs gluon_deferral_note, four reasons including no incremental CSR insert) was deleted by 4a3452c91, so only the comment at agent_beam_actor.rs:406<br/>and the module docs (ingest.rs:11, mod.rs:13) assert the deferral. Still true in code: no UpsertTransientEdge message exists in src/, and edges reach the GPU<br/>as a wholesale packed CSR upload (memory.rs:220 upload_edges_csr, :899 initialize_graph, reallocation :527 resize_buffers)
```

## ES-14.6 LEGACY — :9500 MCP-TCP relay lifecycle (docker-exec supervision)
```mermaid
sequenceDiagram
    autonumber
    participant CALL as ensure_mcp_ready<br/>src/services/mcp_relay_manager.rs:280
    participant MGR as McpRelayManager<br/>src/services/mcp_relay_manager.rs:13
    participant CB as CircuitBreaker<br/>src/services/mcp_relay_manager.rs:14
    participant DOCKER as docker exec multi-agent-container

    rect rgb(250,242,225)
    Note over CALL,DOCKER: DIVERGENCE (LEGACY): docker-exec supervision path, separate from the /wss/agent-events WS<br/>transport (ES-14.1)
    CALL->>MGR: check_mcp_container() -> docker ps -q -f name=multi-agent-container
    alt container not running
        MGR-->>CALL: Err "multi-agent-container is not running"
    end
    CALL->>MGR: ensure_relay_running()
    MGR->>CB: circuit_breaker.execute(check_relay_status_internal)<br/>failure_threshold:3 failure_rate_threshold:0.5 time_window:60s recovery_timeout:30s success_threshold:2 half_open_max_requests:3
    MGR->>DOCKER: docker exec multi-agent-container pgrep -f mcp-server
    alt pgrep succeeds (relay running)
        DOCKER-->>MGR: exit 0
        MGR-->>CALL: Ok(()) - already running, no action needed
    else pgrep fails (relay stopped)
        DOCKER-->>MGR: exit non-zero
        MGR->>DOCKER: docker exec -d multi-agent-container bash -c cd /app && npm run mcp:start
        MGR->>MGR: std::thread::sleep(2s) then re-check status
        alt restart confirmed running
            MGR-->>CALL: Ok(())
        else still not running
            MGR-->>CALL: Err "MCP relay started but not running"
        end
    else circuit breaker open (failure_rate_threshold exceeded within 60s window)
        CB-->>MGR: HealthCheckFailed
        MGR-->>CALL: Err (circuit open)
    end
    loop start_health_monitoring, interval 30s
        MGR->>DOCKER: health_manager.check_service_now("mcp-relay")
    end
    Note over MGR: INVARIANT: RetryableError classifies DockerCommandFailed/HealthCheckFailed/Timeout as<br/>retryable, ContainerNotFound as terminal
    Note over MGR: Fixed by ADR-2090 — the /ws/mcp-relay upgrade (mcp_relay_handler.rs, route<br/>src/main.rs:1133) and /multi-mcp/ws (multi_mcp_websocket_handler.rs) previously accepted<br/>ANY non-empty string as a credential: neither referenced NostrService at all, and the sole<br/>gate was .is_empty(), so ?token=x opened the socket. Both now resolve the token through<br/>NostrService::get_session and fail closed on absent token, absent service, or a token that<br/>names no live unexpired session. Found by vc-core, fixed here as owner. see ADR-2044
    Note over MGR: Fixed by ADR-2090 amendment / ADR-2058 — the ?token= query carrier is now<br/>DEV-ONLY on both sockets: compiled out of release behind cfg(any(debug_assertions,<br/>feature="dev-auth")), with a SECURITY warning on the dev arm and a SECURITY rejection<br/>warning on the release arm. The Authorization header is the only release carrier, so the<br/>bearer stops reaching access logs, proxy logs and Referer. Clients that cannot set headers<br/>use the post-connect NIP-98 authenticate envelope (kind 27235). Both cfg arms type-checked
    Note over MGR: Fixed by ADR-2091 — the /multi-mcp scope also served two REST routes that<br/>returned FICTION: GET /status (get_mcp_server_status) emitted a hardcoded server list<br/>claiming claude-flow is_connected:true with agent_count:4, never querying anything, and<br/>POST /refresh (refresh_mcp_discovery) reported "Discovery refresh initiated" while doing<br/>nothing. Both took _app_state unused. Both REMOVED with their registrations — zero callers<br/>in src/, client/ or xr-client/. Real state lives in multi_mcp_agent_discovery.rs (ES-14.8)
    end
```

## ES-14.7 LEGACY — bots_client :9500 state-snapshot poll (JSON-RPC over raw TCP)

> **Superseded** by ET-11.3 at 57e2960 (frozen at 3eb8575c485e).

```mermaid
sequenceDiagram
    autonumber
    participant BC as BotsClient<br/>src/services/bots_client.rs:108
    participant TCP as McpTcpClient<br/>src/utils/mcp_tcp_client.rs:24
    participant SRV as MCP server<br/>multi-agent-container:9500 (env MCP_TCP_PORT, default 9500)
    participant GSS as GraphServiceSupervisor<br/>src/actors/graph_service_supervisor.rs

    BC->>BC: new(): host=env CLAUDE_FLOW_HOST or MCP_HOST or multi-agent-container, port=env MCP_TCP_PORT or 9500<br/>src/services/bots_client.rs:119-126
    Note over BC: Fixed by ADR-2088 — get_status() previously returned THREE literals<br/>(connected: true, host: agentic-workstation, port: 9090) that contradicted these<br/>resolved values. It now reports self.mcp_client.host/.port and a real<br/>AtomicBool connection state set by connect(). Routed from vc-knowledge (VC-27.1)
    BC->>TCP: connect(): test_connection() then initialize_session()
    alt server reachable
        TCP-->>BC: Ok(true)
        BC->>BC: start_polling()
    else server unreachable
        TCP-->>BC: Ok(false)
        BC-->>BC: Err "MCP server is not reachable"
    end
    loop tokio interval 2s (Duration::from_secs(2))<br/>src/services/bots_client.rs:187
        BC->>TCP: query_agent_list()
        TCP->>TCP: try_send_request(method:"agent_list", params:{filter:"all",include_metadata:true})<br/>src/utils/mcp_tcp_client.rs:293-301
        TCP->>SRV: TcpStream write_all JSON-RPC 2.0 request + newline<br/>src/utils/mcp_tcp_client.rs:244-248
        TCP->>SRV: BufReader.read_line() with self.timeout (10s)
        alt response line received before timeout
            SRV-->>TCP: {"jsonrpc":"2.0","result":[...],"id":N}
            TCP-->>BC: Ok(Vec~MultiMcpAgentStatus~)
            BC->>BC: Agent::from(mcp_agent) per entry incl did_nostr validate_did_nostr round-trip<br/>src/services/bots_client.rs:55-65,80-104
            opt graph_service_addr set
                BC->>GSS: do_send(UpdateBotsGraph{source Mcp, agents, targets empty})<br/>src/services/bots_client.rs:205-215
                GSS->>GSS: forward to AgentBeamActor, the roster producer of ES-14.3<br/>src/actors/graph_service_supervisor.rs:2045-2051
            end
        else read timeout elapses
            SRV--xTCP: (no response)
            TCP-->>BC: Err "Read timeout"
            BC->>BC: debug log, agents_lock left unchanged if not empty
        else connection closed with 0 bytes
            SRV--xTCP: EOF
            TCP-->>BC: Err "Connection closed without response"
        end
        alt MCP server returns empty agent list
            BC->>BC: clear stored agents (agents_lock.clear())
        end
    end
    Note over TCP: Fixed by ADR-2084: ingest.rs no longer calls this deprecated. It is documented as legacy<br/>but LOAD-BEARING - the sole source of agent state snapshots (query_agent_list), constructed at<br/>app_state.rs:1148 with a boot poll at :1159-1185, no replacement built. ADR-2084 stages the WS cutover with an<br/>acceptance test rather than implying one already exists
```

## ES-14.8 LEGACY — multi-MCP agent discovery, concurrent fan-out poll, run only while a /multi-mcp/ws socket is attached

> **Superseded** by ET-11.3 at 57e2960 (frozen at 3eb8575c485e).

```mermaid
sequenceDiagram
    autonumber
    participant CALLER as sync_running<br/>src/services/multi_mcp_agent_discovery.rs:184
    participant DISC as MultiMcpAgentDiscovery<br/>src/services/multi_mcp_agent_discovery.rs:101
    participant CF as claude-flow server<br/>host from claude_flow_host src/services/multi_mcp_agent_discovery.rs:143-147, MCP_TCP_PORT default 9500 :221-224
    participant RS as ruv-swarm server<br/>RUV_SWARM_PORT default 9501, enabled only when set
    participant DAA as DAA server<br/>src/services/multi_mcp_agent_discovery.rs:254-259, enabled only when set

    Note over CALLER,DISC: DOC-DRIFT (fixed 2026-10-12, project 6a1a74b8b/4f4345503) - this diagram used to open with an unnamed start_discovery caller because nothing constructed the service.<br/>AppState::new now builds it and initialises the default servers (src/app_state.rs:1150-1152), and each /multi-mcp/ws socket attaches and calls sync_running (VC-05.13)
    CALLER->>DISC: attach() then sync_running() which calls start_discovery()<br/>src/services/multi_mcp_agent_discovery.rs:170-172, :184-193, :298
    alt discovery_running already true
        DISC-->>CALLER: warn Discovery already running, return<br/>src/services/multi_mcp_agent_discovery.rs:300-303
    end
    loop while discovery_running and this loop's own epoch is current :327, sleep derived per ADR-2083 by<br/>select_discovery_interval_ms :46, called at src/services/multi_mcp_agent_discovery.rs:333
        par concurrent per enabled server (futures::future::join_all)
            DISC->>CF: discover_claude_flow_agents(config)
            CF-->>DISC: Ok((server_info, agents, topology)) or Err
        and
            DISC->>RS: discover_ruv_swarm_agents(config)
            RS-->>DISC: Ok(...) or Err
        and
            DISC->>DAA: discover_daa_agents(config)
            DAA-->>DISC: Ok(...) or Err
        end
        alt server discovery Ok
            DISC->>DISC: insert into discovered_agents/server_statuses/topology_data, stats.successful_discoveries+=1 :367,<br/>average_discovery_time_ms rolling avg src/services/multi_mcp_agent_discovery.rs:369-371
        else server discovery Err
            DISC->>DISC: stats.failed_discoveries+=1 :383, server_info.is_connected=false :403,<br/>entry inserted when absent so a first-cycle failure is visible src/services/multi_mcp_agent_discovery.rs:386-402
        end
    end
    Note over DISC: Fixed by ADR-2083: discovery_interval_ms is now READ. select_discovery_interval_ms<br/>(:46) takes the MINIMUM across ENABLED servers so each is polled at least as often as it<br/>asked, floored at MIN_DISCOVERY_INTERVAL_MS 250 so a misconfigured 0 cannot busy-poll, with<br/>DEFAULT_DISCOVERY_INTERVAL_MS 5000 when no server is enabled. The hardcoded 1000ms sleep is<br/>gone - the loop now sleeps sleep_ms (:333 derived, :425-428 applied). Routed from vc-knowledge
    rect rgb(255,235,235)
    Note over DISC: OPEN: ruv-swarm and daa are enabled only when RUV_SWARM_HOST or RUV_SWARM_PORT, DAA_HOST or DAA_PORT is non-empty (src/services/multi_mcp_agent_discovery.rs:242, :259).<br/>They have no confirmed endpoint in this estate, and nothing was observed against a live claude-flow hub
    Note over DISC: Fixed: discovery resolves the claude-flow host as BotsClient does (CLAUDE_FLOW_HOST, then MCP_HOST, then multi-agent-container, see multi_mcp_agent_discovery.rs:143-147 and :220), so both pollers target the same host on port 9500 (bots_client.rs:119-126). At the earlier stamp the discovery fallback was localhost.
    end
```

## ES-14.9 VisionClaw still calls a management API that Stratum does not offer

> **Superseded** by ET-11.3 at 57e2960 (frozen at 3eb8575c485e).

```mermaid
sequenceDiagram
    autonumber
    participant MAIN as main.rs briefing wiring<br/>src/main.rs:726
    participant APP as AppState boot<br/>src/app_state.rs:1197
    participant MON as AgentMonitorActor<br/>src/actors/agent_monitor_actor.rs:298
    participant VC as ManagementApiClient<br/>src/services/management_api_client.rs:27
    participant TGT as agentic-workstation port 9090<br/>Agentbox management-api, no Stratum counterpart

    MAIN->>VC: ManagementApiClient::new(MANAGEMENT_API_HOST default agentic-workstation, port default 9090)<br/>src/main.rs:726-732
    MAIN->>VC: BriefingService::new(client) at main.rs:734, src/services/briefing_service.rs:16
    APP->>VC: ManagementApiClient::new for TaskOrchestratorActor, app_state.rs:1189-1197<br/>src/actors/task_orchestrator_actor.rs:66
    MON->>VC: ManagementApiClient::new when the credential validates, agent_monitor_actor.rs:298-300
    VC->>TGT: POST /v1/tasks, GET and DELETE /v1/tasks/:id, GET /v1/status<br/>src/services/management_api_client.rs:265,337,436,463
    VC->>TGT: POST /v1/briefs, /execute and /debrief<br/>src/services/management_api_client.rs:502,557,605
    Note over TGT: GAP: Stratum's controller API is a different surface (agentbox-to-stratum.md:13).<br/>No tasks or briefs routes appear in it, and the action pipeline has no successor (agentbox-to-stratum.md:24)
    Note over VC: the Agentbox request side, auth and route handlers stay frozen in ES-02.10 and ES-02.11
```

**Drift:** VisionClaw's task, briefing and monitor paths still default to the Agentbox management API (`src/main.rs:726-732`, `src/app_state.rs:1189-1197`, `src/actors/agent_monitor_actor.rs:298-300`), while `agentbox-to-stratum.md:13` records that surface as replaced by the Stratum controller API without the same routes. Whether an Agentbox instance still answers port 9090 is not observable from source.

**Open:** VisionClaw has no configured replacement for `POST /v1/tasks` or `POST /v1/briefs` (`src/services/management_api_client.rs:265,502`); `agentbox-to-stratum.md:24` records AB-14, the pipeline those routes fed, as None.

## ES-14.10 colloquy kinds 38410-38415 in the host's own table
```mermaid
flowchart TB
    HOST["HOST TABLE — VisionClaw still lists 38410-38415 as Agentbox colloquy,<br/>agentbox and forum only, deliberately not federated to VisionClaw<br/>docs/explanation/visionflow-coordination-platform.md:167"]
    GAP["GAP — the Agentbox registry rows and federation-kinds.json that the<br/>table points at are frozen in ES-02.12. Stratum has no colloquy bridge<br/>(agentbox-to-stratum.md:30 records the colloquy bridges as having no counterpart)"]
    HOST --> GAP
    LIVE["STILL LIVE — the host row for 38000-38099 (Agentbox agents) is unchanged<br/>docs/explanation/visionflow-coordination-platform.md:166"]
    HOST --> LIVE
```

**Open:** the host table attributes `38000`-`38099` and `38410`-`38415` to Agentbox (`docs/explanation/visionflow-coordination-platform.md:166-167`), a producer that `agentbox-to-stratum.md:30` records as having no colloquy successor. No record names who now emits these kinds, if anyone.
