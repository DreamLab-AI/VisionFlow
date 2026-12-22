---
id: ES-02
title: Agent-event path — agentbox action to rendered beam, plus legacy paths
area: estate
governing:
  - ../project/docs/PROTOCOL-registry.md
  - ../project/docs/GPU-wire-abi.md
  - ../project/agentbox/docs/PROTOCOL-registry.md
adrs: [agentbox:ADR-2042, visionclaw:ADR-2142, agentbox:ADR-2085, agentbox:ADR-2086, agentbox:ADR-2061, visionclaw:ADR-2020, visionclaw:ADR-2083, visionclaw:ADR-2084, visionclaw:ADR-2085, visionclaw:ADR-2088, visionclaw:ADR-2089, visionclaw:ADR-2090, visionclaw:ADR-2091]
sources:
  - ../project/agentbox/management-api/utils/agent-event-publisher.js
  - ../project/agentbox/management-api/lib/agent-event-auth.js
  - ../project/agentbox/management-api/routes/agent-events.js
  - ../project/agentbox/management-api/utils/agent-event-ws-subscriber.js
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
  - ../project/agentbox/management-api/middleware/auth.js
  - ../project/agentbox/management-api/routes/briefing.js
  - ../project/agentbox/management-api/routes/status.js
  - ../project/agentbox/management-api/routes/tasks.js
  - ../project/agentbox/management-api/server.js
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
  - ../project/agentbox/docs/PROTOCOL-registry.md
  - ../project/agentbox/schema/federation-kinds.json
  - ../project/docs/explanation/visionflow-coordination-platform.md
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum replaced it and has no agent-event stream or provenance bridge. This topic records the Agentbox producer and forwarder, and the VisionClaw ingest as they stood at the stamped commits, and is no longer maintained or re-stamped. Current equivalent: ES-14 (estate/14-agent-events-visionclaw-ingest-no-producer.md)."
---
## ES-02.1 Producer — POST /v1/agent-events/emit, NIP-98 gate, local publish

> **Superseded** by ES-14.1 at a33927b (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant CF as emit caller (agent, proxied session or task)<br/>agentbox/management-api/routes/agent-events.js:320
    participant RT as agentEventsRoutes<br/>agentbox/management-api/routes/agent-events.js:23
    participant AUTH as verifyAgentEventRequest<br/>agentbox/management-api/lib/agent-event-auth.js:135
    participant PUB as agentEventPublisher<br/>agentbox/management-api/utils/agent-event-publisher.js:347
    participant WS as wsConnections<br/>agentbox/management-api/routes/agent-events.js:27

    rect rgb(230,235,245)
    Note over CF,RT: TRUST BOUNDARY: agentbox management-api process
    CF->>RT: POST /v1/agent-events/emit {source_agent_id,target_node_id,action_type}
    RT->>AUTH: verifyAgentEventRequest(request)
    alt request.auth.mode is task-token (per-task action token, ADR-2164), honoured under every policy
        AUTH-->>RT: {ok:true, did:null, taskId} (agent-event-auth.js:143-145)
        RT->>RT: reconcileTaskScope refuses another taskId or any asserted source_urn/pubkey with 403<br/>agent-events.js:385, agent-event-auth.js:224-236
    else AGENTBOX_AGENT_EVENT_AUTH=off (explicit opt-out only, default is nip98 since ADR-2044)
        AUTH-->>RT: {ok:true, did:null}
    else policy=nip98, header present, verifyNip98 valid
        AUTH-->>RT: {ok:true, did:"did:nostr:<pubkey>"}
    else policy=nip98, no Nostr header, X-Agentbox-Pubkey is 64 lowercase hex AND the TCP peer is loopback (or listed in AGENTBOX_PROXY_PEERS)
        AUTH-->>RT: {ok:true, did:"did:nostr:<header pubkey>"} (agent-event-auth.js:192-195)
    else policy=nip98, no Nostr header and no trusted proxy header
        AUTH-->>RT: {ok:false, status:401, error:"NIP-98 Authorization header required"}
        RT-->>CF: 401 {success:false, error, ...taxonomy.tagFailure}
    else policy=nip98, verify throws/invalid
        AUTH-->>RT: {ok:false, status:401, error:"invalid NIP-98 auth"}
        RT-->>CF: 401 {success:false, error, ...taxonomy.tagFailure}
    else unknown policy value
        AUTH-->>RT: {ok:false, status:500, error:"unknown AGENTBOX_AGENT_EVENT_AUTH policy"}
        RT-->>CF: 500 {success:false, error}
    end
    opt claimed source_urn present
        RT->>RT: reconcileSourceUrn(claimed, verifiedDid)<br/>agentbox/management-api/lib/agent-event-auth.js:204
        alt claimed != verified did
            RT-->>CF: 403 FM-1.2 identity-attribution failure
        end
    end
    RT->>PUB: emitAgentAction(emitPayload)
    PUB->>PUB: classify failure_mode (top-level wins, else metadata.failure_mode promoted)<br/>agent-event-publisher.js:107-136
    PUB->>PUB: eventBuffer.push, archive append, then shift past maxBufferSize 1000<br/>agent-event-publisher.js:154,157-159
    PUB->>PUB: subscribers.forEach(callback) + emit('agent_action'/'event')
    PUB-->>RT: fullEvent {id, version:3, ...}
    RT-->>CF: 200 {success:true, event_id, broadcast_count: wsConnections.size}
    PUB->>WS: subscribed callback: createMcpNotification(event) -> JSON.stringify
    WS->>WS: socket.binaryMode (agent-events.js:37,62) selects<br/>createBinaryPayload agent-event-publisher.js:267 with a 19-byte header,<br/>else the JSON message
    Note over WS: INVARIANT: binary header 19 bytes =<br/>version(1)+type(1)+source(4)+target(4)+action(1)+ts(4)+dur(2)+len(2), version=0x02 type=0x23
    end
```

**Drift (resolved at this stamp):** the `did` that `verifyAgentEventRequest` hands to `reconcileSourceUrn` comes from a signature on path 1 and from the proxy-stamped `X-Agentbox-Pubkey` on path 2 (`agentbox/management-api/lib/agent-event-auth.js:184,192-195`). At the earlier stamp (3f05ae9e7) the header was trusted from any TCP peer, so a `MANAGEMENT_API_KEY` holder on the docker network could emit events under another `did:nostr` that VisionClaw then ingested as attributed. At this stamp `proxyVerifiedPubkey` returns null unless `peerIsProxy` holds, that is the socket's remote address is loopback or one of `AGENTBOX_PROXY_PEERS`, and a request with no socket information fails closed (`agentbox/management-api/lib/agent-event-auth.js:98-106,117`).

**Debt:** a process inside the agentbox container can still stamp any pubkey over loopback (TODO-unified X-1), so attribution on the session and break-glass hop is bounded by the same-UID boundary (`agentbox/management-api/lib/agent-event-auth.js:36-39`).

**Debt:** the binary branch of the stream socket cannot carry a current event. `emitAgentAction` stamps `timestamp: Date.now()`, epoch milliseconds (`agentbox/management-api/utils/agent-event-publisher.js:54`), and `createBinaryPayload` writes it with `writeUInt32LE` (`agentbox/management-api/utils/agent-event-publisher.js:281`). A present-day millisecond value exceeds the u32 range, so Node's range check throws and the per-socket `try` logs a send error instead of sending (`agentbox/management-api/routes/agent-events.js:37-47`). The VisionClaw encoder truncates the same field modulo `u32::MAX` (`../project/src/utils/binary_protocol.rs:1587`). Source tracing only; no socket was opened.

**Drift:** the task-token branch (ADR-2164) is new since the previous stamp. A per-task action token proves a task, not a Nostr identity, so the emit carries no `did` and its source agent id is derived from the task id rather than the posted value (`agentbox/management-api/routes/agent-events.js:400-406`).

## ES-02.2 Cross-container forward — agentbox WS subscriber to VisionClaw ingest, auth + envelope validation

> **Superseded** by ES-14.1 at a33927b (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant PUB as agentEventPublisher<br/>agentbox/management-api/utils/agent-event-publisher.js:347
    participant SUB as AgentEventWsSubscriber<br/>agentbox/management-api/utils/agent-event-ws-subscriber.js:43
    participant VCW as agent_events_ws<br/>src/agent_events/ingest.rs:296-297
    participant NS as NostrService.get_session<br/>src/agent_events/ingest.rs:274
    participant PF as process_frame<br/>src/agent_events/ingest.rs:100
    participant PROV as provenance::record<br/>src/agent_events/provenance.rs:96
    participant HUB as AGENT_EVENT_HUB<br/>src/agent_events/hub.rs:24

    rect rgb(245,230,230)
    Note over SUB,VCW: TRUST BOUNDARY: agentbox container -> VisionClaw container, subprotocol vc-agent-events.v1
    PUB->>SUB: subscribe callback, direction != 'inbound'<br/>agent-event-ws-subscriber.js:61-64
    SUB->>SUB: start() refuses to run without AGENTBOX_HOST_WS_TOKEN<br/>agent-event-ws-subscriber.js:75-81
    SUB->>SUB: new WebSocket(url,[SUBPROTOCOL]) with an Authorization header<br/>agent-event-ws-subscriber.js:116-118
    SUB->>VCW: GET /wss/agent-events upgrade, Authorization: Bearer from AGENTBOX_HOST_WS_TOKEN, never in the URL
    VCW->>NS: authenticate(req, app_state)<br/>src/agent_events/ingest.rs:257,302
    alt token present, session valid
        NS-->>VCW: Some(user.pubkey)
    else token invalid/expired, ALLOW_INSECURE_DEFAULTS set (debug/dev-auth only)
        NS-->>VCW: None (warn, dev bypass)
    else token invalid/expired, insecure defaults off
        VCW-->>SUB: 401 Unauthorized "Invalid or expired authentication token"
    else no token, insecure defaults off
        VCW-->>SUB: 401 Unauthorized "Authentication required for the agent-events socket"
    end
    VCW->>VCW: WsResponseBuilder.protocols(&[SUBPROTOCOL]).start()<br/>src/agent_events/ingest.rs:311,316
    VCW-->>SUB: 101 Switching Protocols
    loop reconnect backoff on close/error
        SUB->>SUB: delay = min(30000, 1000*2^attempt)<br/>agent-event-ws-subscriber.js:40-41,157-160
    end
    PUB->>SUB: _forwardOutbound(event), drops any type other than agent_action<br/>agent-event-ws-subscriber.js:168-178
    SUB->>VCW: Text frame: the createMcpNotification envelope, jsonrpc/method/params<br/>agent-event-ws-subscriber.js:174, agent-event-publisher.js:305
    VCW->>PF: process_frame(&text)
    alt jsonrpc=="2.0" && method matches && kind=="agent_action" && event.version>=3
        PF->>PROV: record(&event)
        PROV-->>PF: IngestProvenance{status,source_crossing,target_crossing}
        PF->>HUB: hub::publish(event)<br/>src/agent_events/hub.rs:32
        HUB-->>PF: receivers: usize (0 until AgentBeamActor subscribes)
        PF-->>VCW: IngestOutcome::Published{action,attributed,provenance_status,crossings_recorded,ctc_present,receivers}
        opt ctc_present
            VCW->>VCW: fire_ctc_canary CANARY-VC-REC3-CTC (one-shot, AtomicBool)<br/>src/agent_events/ingest.rs:173-190
        end
    else valid JSON-RPC, wrong method or version<3
        PF-->>VCW: IngestOutcome::NonCanonical
        VCW-->>SUB: ctx.text {"error":"non_canonical_envelope"}
    else not parseable JSON
        PF-->>VCW: IngestOutcome::Malformed
        VCW-->>SUB: ctx.text {"error":"malformed_json"}
    end
    Note over HUB: INVARIANT: HUB_CAPACITY=256 tokio broadcast channel, a lagged receiver observes<br/>RecvError::Lagged(skipped) and resyncs on next frame drop-oldest no crash
    Note over VCW: resolved ADR-2084: src/agent_events/mod.rs and ingest.rs now state that the beam render<br/>actor is SHIPPED and subscribes to this hub, and that the attractive gluon transient edge is a<br/>separate deferred sub-feature. DOC-DRIFT: mod.rs:13 and ingest.rs:11, :24 still send the reader to<br/>agent_beam_actor.rs:331 for the packed-CSR reason, but the gluon_deferral_note block was deleted by 4a3452c91.<br/>At this stamp :331 is the BeamCoalescer construction inside the forwarding task, and the comment at<br/>agent_beam_actor.rs:406 still names the deleted note. hub.rs:4-7 still calls the render actor future and latent
    end
```

**Drift (resolved at agentbox 59b1aca):** the cross-container forward now carries the canonical shape. `_forwardOutbound` drops any event whose type is not `agent_action` and sends `createMcpNotification(event)` (`agentbox/management-api/utils/agent-event-ws-subscriber.js:168-178`), the `jsonrpc`/`method`/`params` envelope `AgentActionNotification` requires with no serde default (`src/agent_events/schema.rs:26-29`). VisionClaw pins the accepted frame in a shared fixture that agentbox is told to test its emitter against (`src/agent_events/ingest.rs:348-374`), but no agentbox file references that fixture at this stamp, so the contract test is one-sided. Source tracing only.

**Drift (resolved at agentbox 59b1aca):** the forwarder now presents a credential. `start()` throws when `AGENTBOX_HOST_WS_TOKEN` is unset (`agentbox/management-api/utils/agent-event-ws-subscriber.js:75-81`) and every upgrade carries it as `Authorization: Bearer` (`agentbox/management-api/utils/agent-event-ws-subscriber.js:116-118`). The URL derived from `visionclaw_api_url` still holds no token (`agentbox/management-api/server.js:383`), so with the variable unset the forwarder logs a fail-open start failure (`agentbox/management-api/server.js:391-393`) rather than meeting the host's 401 (`src/agent_events/ingest.rs:291-292`).

**Tension:** this ingest socket still reads `?token=` in every build (`src/agent_events/ingest.rs:267-271`), while ADR-2090's amendment compiles the query carrier out of release on `/ws/mcp-relay` and `/multi-mcp/ws` (`src/handlers/mcp_relay_handler.rs:482,496`). The agent-events socket is the one server-to-server door that keeps the bearer in the URL.

## ES-02.3 Canonical wire envelope — AgentActionNotification / AgentActionEnvelope

> **Superseded** by ES-14.2 at a33927b (frozen at 4900ec6).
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

**Open:** agentbox puts `failure_mode` (REC-5) and `authority_class` (REC-6) on the wire envelope (`agentbox/management-api/utils/agent-event-publisher.js:326,335`), but the Rust mirror declares neither field and does not deny unknown fields (`src/agent_events/schema.rs:60-147`), so both are parsed away at ingest. Whether VisionClaw should carry the MAST tag and the authority class through to the hub is undecided in source.

## ES-02.4 Hub fan-out and beam coalescing — backpressure to ClientCoordinatorActor

> **Superseded** by ES-14.3 at a33927b (frozen at 4900ec6).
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

## ES-02.5 Binary wire 0x23 AGENT_ACTION — single event and batch layout

> **Superseded** by ES-14.4 at a33927b (frozen at 4900ec6).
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

## ES-02.6 Client render — decode, beam store, DIVERGENCE beam+gluon vs class_charge

> **Superseded** by ES-14.5 at a33927b (frozen at 4900ec6).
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
        Note over WS: resolved ADR-2099 (2026-09-05): the 0x23 frame is a bare [tag][count]... layout, never the<br/>6-byte framed header. The unreachable handleAgentAction parseHeader branch is DELETED, not kept<br/>as a fallback - parseHeader reads type from offset 0, the same first byte processBinaryData tests at<br/>binaryProtocol.ts:475,484 before returning. Tests assert extractPayload is never reached for 0x23 - binaryProtocolAgentAction.test.ts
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

## ES-02.7 LEGACY — :9500 MCP-TCP relay lifecycle (docker-exec supervision)

> **Superseded** by ES-14.6 at a33927b (frozen at 4900ec6).
```mermaid
sequenceDiagram
    autonumber
    participant CALL as ensure_mcp_ready<br/>src/services/mcp_relay_manager.rs:280
    participant MGR as McpRelayManager<br/>src/services/mcp_relay_manager.rs:13
    participant CB as CircuitBreaker<br/>src/services/mcp_relay_manager.rs:14
    participant DOCKER as docker exec multi-agent-container

    rect rgb(250,242,225)
    Note over CALL,DOCKER: DIVERGENCE (LEGACY): docker-exec supervision path, separate from the /wss/agent-events WS<br/>transport (ES-02.2)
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
    Note over MGR: resolved ADR-2090 — the /ws/mcp-relay upgrade (mcp_relay_handler.rs, route<br/>src/main.rs:1133) and /multi-mcp/ws (multi_mcp_websocket_handler.rs) previously accepted<br/>ANY non-empty string as a credential: neither referenced NostrService at all, and the sole<br/>gate was .is_empty(), so ?token=x opened the socket. Both now resolve the token through<br/>NostrService::get_session and fail closed on absent token, absent service, or a token that<br/>names no live unexpired session. Found by vc-core, fixed here as owner. see ADR-2044
    Note over MGR: resolved ADR-2090 amendment / ADR-2058 — the ?token= query carrier is now<br/>DEV-ONLY on both sockets: compiled out of release behind cfg(any(debug_assertions,<br/>feature="dev-auth")), with a SECURITY warning on the dev arm and a SECURITY rejection<br/>warning on the release arm. The Authorization header is the only release carrier, so the<br/>bearer stops reaching access logs, proxy logs and Referer. Clients that cannot set headers<br/>use the post-connect NIP-98 authenticate envelope (kind 27235). Both cfg arms type-checked
    Note over MGR: resolved ADR-2091 — the /multi-mcp scope also served two REST routes that<br/>returned FICTION: GET /status (get_mcp_server_status) emitted a hardcoded server list<br/>claiming claude-flow is_connected:true with agent_count:4, never querying anything, and<br/>POST /refresh (refresh_mcp_discovery) reported "Discovery refresh initiated" while doing<br/>nothing. Both took _app_state unused. Both REMOVED with their registrations — zero callers<br/>in src/, client/ or xr-client/. Real state lives in multi_mcp_agent_discovery.rs (ES-02.9)
    end
```

## ES-02.8 LEGACY — bots_client :9500 state-snapshot poll (JSON-RPC over raw TCP)

> **Superseded** by ES-14.7 at a33927b (frozen at 4900ec6).
```mermaid
sequenceDiagram
    autonumber
    participant BC as BotsClient<br/>src/services/bots_client.rs:108
    participant TCP as McpTcpClient<br/>src/utils/mcp_tcp_client.rs:24
    participant SRV as MCP server<br/>multi-agent-container:9500 (env MCP_TCP_PORT, default 9500)
    participant GSS as GraphServiceSupervisor<br/>src/actors/graph_service_supervisor.rs

    BC->>BC: new(): host=env CLAUDE_FLOW_HOST or MCP_HOST or multi-agent-container, port=env MCP_TCP_PORT or 9500<br/>src/services/bots_client.rs:119-126
    Note over BC: resolved ADR-2088 — get_status() previously returned THREE literals<br/>(connected: true, host: agentic-workstation, port: 9090) that contradicted these<br/>resolved values. It now reports self.mcp_client.host/.port and a real<br/>AtomicBool connection state set by connect(). Routed from vc-knowledge (VC-27.1)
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
                GSS->>GSS: forward to AgentBeamActor, the roster producer of ES-02.4<br/>src/actors/graph_service_supervisor.rs:2045-2051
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
    Note over TCP: resolved ADR-2084: ingest.rs no longer calls this deprecated. It is documented as legacy<br/>but LOAD-BEARING - the sole source of agent state snapshots (query_agent_list), constructed at<br/>app_state.rs:1132 with a boot poll at :1143-1168, no replacement built. ADR-2084 stages the WS cutover with an<br/>acceptance test rather than implying one already exists
```

## ES-02.9 LEGACY — multi-MCP agent discovery, concurrent fan-out poll, run only while a /multi-mcp/ws socket is attached

> **Superseded** by ES-14.8 at a33927b (frozen at 4900ec6).
```mermaid
sequenceDiagram
    autonumber
    participant CALLER as sync_running<br/>src/services/multi_mcp_agent_discovery.rs:184
    participant DISC as MultiMcpAgentDiscovery<br/>src/services/multi_mcp_agent_discovery.rs:101
    participant CF as claude-flow server<br/>host from claude_flow_host src/services/multi_mcp_agent_discovery.rs:143-147, MCP_TCP_PORT default 9500 :221-224
    participant RS as ruv-swarm server<br/>RUV_SWARM_PORT default 9501, enabled only when set
    participant DAA as DAA server<br/>src/services/multi_mcp_agent_discovery.rs:254-259, enabled only when set

    Note over CALLER,DISC: DOC-DRIFT (resolved 2026-10-12, project 6a1a74b8b/4f4345503) - this diagram used to open with an unnamed start_discovery caller because nothing constructed the service.<br/>AppState::new now builds it and initialises the default servers (src/app_state.rs:1134-1136), and each /multi-mcp/ws socket attaches and calls sync_running (VC-05.13)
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
    Note over DISC: resolved ADR-2083: discovery_interval_ms is now READ. select_discovery_interval_ms<br/>(:46) takes the MINIMUM across ENABLED servers so each is polled at least as often as it<br/>asked, floored at MIN_DISCOVERY_INTERVAL_MS 250 so a misconfigured 0 cannot busy-poll, with<br/>DEFAULT_DISCOVERY_INTERVAL_MS 5000 when no server is enabled. The hardcoded 1000ms sleep is<br/>gone - the loop now sleeps sleep_ms (:333 derived, :425-428 applied). Routed from vc-knowledge
    rect rgb(255,235,235)
    Note over DISC: OPEN: ruv-swarm and daa are enabled only when RUV_SWARM_HOST or RUV_SWARM_PORT, DAA_HOST or DAA_PORT is non-empty (src/services/multi_mcp_agent_discovery.rs:242, :259).<br/>They have no confirmed endpoint in this estate, and nothing was observed against a live claude-flow hub
    Note over DISC: resolved at this stamp: discovery resolves the claude-flow host as BotsClient does (CLAUDE_FLOW_HOST, then MCP_HOST, then multi-agent-container, see multi_mcp_agent_discovery.rs:143-147 and :220), so both pollers target the same host on port 9500 (bots_client.rs:119-126). At the earlier stamp the discovery fallback was localhost.
    end
```

## ES-02.10 REVERSE — VisionClaw calling agentbox: task lifecycle family

> **Superseded** by ES-14.9 at a33927b (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant VC as ManagementApiClient<br/>src/services/management_api_client.rs:27
    participant AUTH as authMiddleware (hybrid)<br/>agentbox/management-api/middleware/auth.js:188
    participant TASKS as tasks route handlers<br/>agentbox/management-api/routes/tasks.js

    rect rgb(230,245,232)
    Note over VC,TASKS: TRUST BOUNDARY: VisionClaw container -> agentbox management-api, http://agentic-workstation:9090
    VC->>TASKS: POST /v1/tasks {agent,task,provider,claude_flow_agent_id?,user_context?,with_beads?,parent_bead_id?}<br/>Authorization: Bearer api_key<br/>src/services/management_api_client.rs:221-334 -> agentbox/management-api/routes/tasks.js:16
    TASKS->>AUTH: authMiddleware(request)
    alt Bearer token matches API_KEY (authMode allows bearer)
        AUTH-->>TASKS: request.auth = bearerResult
        TASKS-->>VC: 202/200 TaskResponse{task_id,status,message,task_dir?,log_file?,start_time?}
    else Bearer token wrong, no NIP-98 header, authMode=hybrid
        AUTH-->>TASKS: 401 {error:Unauthorized, message:"Expected Bearer token or Nostr NIP-98 authorization header"}
        TASKS-->>VC: ManagementApiError::ApiError(text,401)
    else authMode=strict-nip98, Bearer present, no Nostr header
        AUTH-->>TASKS: 401 {message:"Auth mode is strict-nip98 - Bearer tokens are not accepted. Use Nostr NIP-98 HTTP Auth."}<br/>agentbox/management-api/middleware/auth.js:227-231
    else Bearer is a per-task action token, not the API key
        AUTH-->>TASKS: 403 "Task action tokens may only post agent actions"<br/>agentbox/management-api/middleware/auth.js:207-216
    end
    VC->>TASKS: GET /v1/tasks/:taskId<br/>src/services/management_api_client.rs:336-364 -> agentbox/management-api/routes/tasks.js:107
    TASKS-->>VC: 200 TaskStatus{status:TaskState(Running|Completed|Failed|Stopped),exit_code?,claude_flow_agent_id?} or 4xx ApiError<br/>TaskStatus src/services/management_api_client.rs:46-51, TaskState gains Stopped, terminal, not a failure, src/services/management_api_client.rs:70-75
    VC->>TASKS: GET /v1/tasks<br/>src/services/management_api_client.rs:366-394 -> agentbox/management-api/routes/tasks.js:166
    TASKS-->>VC: 200 TaskListResponse{active_tasks:List~TaskInfo~,count}
    VC->>TASKS: DELETE /v1/tasks/:taskId<br/>src/services/management_api_client.rs:435-460 -> agentbox/management-api/routes/tasks.js:211
    TASKS-->>VC: 200 (stopped) or ApiError
    Note over VC: family: create_task/create_task_with_context, get_task_status, list_tasks, stop_task all<br/>share identical Bearer-header + StatusCode-match + ApiError(text,status) shape -<br/>src/services/management_api_client.rs:221-460
    end
```

## ES-02.11 REVERSE — VisionClaw calling agentbox: briefing workflow + status/health family

> **Superseded** by ES-14.9 at a33927b (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant VC as ManagementApiClient<br/>src/services/management_api_client.rs:27
    participant BRF as briefs handlers<br/>agentbox/management-api/routes/briefing.js:207
    participant STA as status route<br/>agentbox/management-api/routes/status.js:12
    participant HLT as GET /health<br/>agentbox/management-api/server.js:601

    VC->>BRF: POST /v1/briefs {content,roles,user_context}<br/>src/services/management_api_client.rs:493-548
    BRF-->>VC: 201/200 BriefResponse{brief_id,brief_path,bead_id?} or ApiError
    VC->>BRF: POST /v1/briefs/:brief_id/execute {brief_path,roles,user_context,epic_bead_id?}<br/>src/services/management_api_client.rs:549-598
    BRF-->>VC: 202/200 ExecuteBriefResponse.role_tasks:List~RoleTask~ or ApiError
    VC->>BRF: POST /v1/briefs/:brief_id/debrief {role_responses,user_context}<br/>src/services/management_api_client.rs:599-644
    BRF-->>VC: 201/200 DebriefResponse{debrief_path} or ApiError
    VC->>STA: GET /v1/status (Bearer auth)<br/>src/services/management_api_client.rs:462-492
    STA-->>VC: 200 SystemStatus{api,tasks,gpu?,providers,system} or ApiError
    VC->>HLT: GET /health (no Authorization header sent)<br/>src/services/management_api_client.rs:646-657
    alt Fastify preValidation hook exempts /health from auth<br/>agentbox/management-api/server.js:235-245
        HLT-->>VC: 200 -> health_check() Ok(true)
    else non-200
        HLT-->>VC: Ok(false)
    end
    Note over VC,BRF: family: create_brief/execute_brief/create_debrief share identical Bearer + StatusCode-match<br/>+ ApiError(text,status) shape - src/services/management_api_client.rs:493-644
    Note over BRF: resolved ADR-2085/2072 (2026-09-05): all three routes now exist in<br/>agentbox/management-api/routes/briefing.js, registered at management-api/server.js:1311.<br/>Brief documents and the durable brief record go through the pods adapter slot, the epic and<br/>role child beads through the beads slot, and every identifier is minted via lib/uris.js.<br/>The execute step is gated by the same ADR-2041 action pipeline as POST /v1/tasks and fails<br/>closed with 503 when the execution journal has no live events adapter.<br/>Activation is staged - the routes go live at the next image rebuild.
```

## ES-02.12 Colloquy kinds 38410-38415 — rebalanced out of the agent-response band, registered in both registries

> **Superseded** by ES-14.10 at a33927b (frozen at 59b1aca).
```mermaid
flowchart TB
    BAND["BAND TABLE (ADR-2105) — every agentbox kind allocation cites the<br/>registry row it occupies. 38000-38099 agent intent, 38100-38199<br/>agent response, 38200-38299 job/payment, 38300-38399 LLM<br/>marketplace are all reserved; within 38400-38499 the row<br/>38400-38409 is free and 38410-38415 is already SPENT by colloquy.<br/>agentbox/docs/PROTOCOL-registry.md:85-90"]

    ALLOC["ALLOCATION (ADR-2085, kinds moved by ADR-2105) — six kinds<br/>minted at 38100-38105 inside the ADR-009 agent-response<br/>reservation on 2026-09-13, moved to 38410-38415 in the agentbox<br/>38400-38499 band on 2026-09-21. Nothing outside the agentbox<br/>repo moves to accommodate them.<br/>agentbox/docs/PROTOCOL-registry.md:103-107"]
    BAND --> ALLOC

    subgraph KINDS["The six kinds — agentbox/docs/PROTOCOL-registry.md:112-117"]
        K0["38410 KnowledgeUnit, addressable NIP-33, d tag is the unit id"]
        K1["38411 Confirmation and 38412 Flag, regular and append-only"]
        K3["38413 Supersession by the proposer, 38414 Graduation by a<br/>human principal"]
        K5["38415 ToolGapSignal, addressable, d tag is the cluster"]
    end
    ALLOC --> KINDS

    HOST["HOST REGISTRY — the same range is written into the host's own<br/>kind table, marked agentbox and forum only<br/>docs/explanation/visionflow-coordination-platform.md:167"]
    SCHEMA["federation-kinds.json records the URN refusal rather than<br/>omitting it: kind knowledge, refusal_class not-federated<br/>agentbox/schema/federation-kinds.json:279,282"]
    KINDS --> HOST
    HOST --> SCHEMA

    INV1["INVARIANT — the replaceable/append-only split is load-bearing.<br/>38410 is replaceable so a proposer may correct their own wording<br/>without forking the unit identity; 38411, 38412 and 38414 are<br/>regular so evidence accretes and the proposer cannot rewrite what<br/>others said. agentbox/docs/PROTOCOL-registry.md:119-121"]
    INV2["INVARIANT — content is authoritative and tags are only an index.<br/>A d tag that disagrees with the content id is a decode error, and<br/>a unit whose content does not hash to the id it claims is refused.<br/>agentbox/docs/PROTOCOL-registry.md:127-131"]
    INV3["INVARIANT — a 38414 Graduation cites the event id of the signed<br/>31403 that authorised it, so a human approved this is checkable<br/>against the relay rather than asserted in a string, and promotion<br/>to the public tier is refused without it.<br/>agentbox/docs/PROTOCOL-registry.md:139-143"]
    K0 --> INV1
    K0 --> INV2
    K3 --> INV3

    FIX["resolved 2026-10-31 — the allocation is now fixture-backed. The six kinds are<br/>rows in the event_kinds section of schema/federation-kinds.json (artefact 1.1.0),<br/>every row crosses false, and federation-identity.v1.json stays frozen.<br/>agentbox/docs/PROTOCOL-registry.md:145-151,<br/>agentbox/schema/federation-kinds.json:302-304,337"]
    SCHEMA --> FIX

    RETIRE["RETIRED — colloquy replaced the precedent system estate-wide.<br/>No precedent-service.js or precedent-bridge.js survives in the<br/>agentbox tree at this revision. The host keeps its own broker<br/>precedent registry, which is a different thing and is drawn in<br/>ES-05."]
    KINDS --> RETIRE
```

**Drift:** the host's kind table says `38000`-`38099` carries "agent intent, job estimates, settlements" (`docs/explanation/visionflow-coordination-platform.md:166`). The agentbox registry puts estimate `38200` and settlement `38201` in the separate `38200`-`38299` job-and-payment band (`agentbox/docs/PROTOCOL-registry.md:85,87`). The colloquy row beside it is correct.
