---
id: VC-13
title: Position broadcast pipeline and WebSocket
area: visionclaw
governing:
  - ../project/docs/PROTOCOL-registry.md
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2003, ADR-2018, ADR-2009, ADR-2002, ADR-2139, ADR-2141, ADR-2183]
sources:
  - ../project/src/actors/gpu/force_compute_actor.rs
  - ../project/src/actors/position_stream.rs
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/src/actors/physics_orchestrator_actor.rs
  - ../project/src/actors/client_coordinator_actor.rs
  - ../project/src/actors/graph_state_actor.rs
  - ../project/src/handlers/socket_flow_handler/mod.rs
  - ../project/src/handlers/socket_flow_handler/http_handler.rs
  - ../project/src/handlers/socket_flow_handler/types.rs
  - ../project/src/handlers/socket_flow_handler/message_routing.rs
  - ../project/src/handlers/socket_flow_handler/position_updates.rs
  - ../project/src/handlers/socket_flow_handler/filter_auth.rs
  - ../project/src/handlers/socket_flow_handler/heartbeat.rs
  - ../project/src/handlers/socket_flow_handler/session_relay.rs
  - ../project/src/handlers/socket_flow_handler/binary_protocol.rs
  - ../project/src/utils/nip98.rs
  - ../project/src/utils/socket_flow_constants.rs
  - ../project/client/src/store/websocket/binaryFrameDispatcher.ts
  - ../project/client/src/store/websocket/binaryProtocol.ts
  - ../project/client/src/features/graph/managers/graphDataManager.ts
  - ../project/client/src/features/graph/managers/dataManager/wsClient.ts
  - ../project/client/src/features/graph/managers/graphWorkerProxy.ts
  - ../project/client/src/features/graph/workers/graph.worker.ts
  - ../project/src/handlers/socket_flow_handler/actor_messages.rs
  - ../project/src/utils/auth.rs
  - ../project/nginx.production.conf
  - ../project/docs/PROTOCOL-registry.md
  - ../project/docs/BASELINE-architecture.md
  - ../project/crates/visionclaw-domain/src/config/system.rs
  - ../project/crates/visionclaw-domain/src/types/physics_config.rs
  - ../project/src/settings/api/settings_routes.rs
  - ../project/docs/adr/ADR-2141-positions-are-streamed-per-client-until-acknowledged.md
  - ../project/src/actors/client_filter.rs
  - ../project/crates/visionclaw-domain/src/utils/visibility_filter.rs
  - ../project/src/handlers/graph_access.rs
  - ../project/src/settings/models.rs
  - ../project/client/src/features/graph/explore/nodeFilter.ts
  - ../project/docs/adr/ADR-2183-interactive-filters-grey-out-through-a-highlight-mask.md
  - ../project/docs/KNOWN_ISSUES.md
  - ../project/client/src/features/graph/explore/__tests__/nodeFilter.test.ts
  - ../project/tests/node-filter-parity.json
  - ../project/xr-client/rust/src/settings_sync.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** A connection streams only nodes in its computed scope. Slow clients can be evicted independently. Browser frames and the 21-byte ACK are detailed in VC-32.5 and VC-32.8.

## For developers

Positions are streamed per client and paced by acknowledgements (ADR-2141). ForceComputeActor publishes every step, and ClientCoordinatorActor sends each client the nodes it has not acknowledged, after the entitlement drop-set and the client's node filter. At 809a859aa the initial graph load and the `filter_update` reply both use the same visible_subgraph gate as the REST reads, the per-client node filter removes nodes only on an explicit server_remove opt-in, and every copy of the filter defaults is pinned to one fixture. Re-read at a33927b16 (local `main`): citations re-anchored. The protocol registry gained only a proposed ADR-2232 section and the baseline two unrelated notes, so nothing drawn here changed and the broadcast-path drift in VC-13.3 still holds.

## For the business

Every viewer sees the graph move live, but only nodes it may see. A private node reaches only its owner, including when a viewer changes its node filter, which once re-sent the whole graph without that check.

## VC-13.3 Position stream end to end: GPU step to per-client chunk
```mermaid
sequenceDiagram
    autonumber
    participant PO as PhysicsOrchestratorActor<br/>src/actors/physics_orchestrator_actor.rs:36
    participant FC as ForceComputeActor<br/>src/actors/gpu/force_compute_actor.rs:82
    participant GSS as GraphServiceSupervisor<br/>src/actors/graph_service_supervisor.rs:421
    participant GSA as GraphStateActor<br/>src/actors/graph_state_actor.rs:67
    participant CC as ClientCoordinatorActor<br/>src/actors/client_coordinator_actor.rs:776
    participant WS as SocketFlowServer<br/>src/handlers/socket_flow_handler/types.rs:31

    rect rgb(225,228,245)
    PO->>FC: ComputeForces each physics step, 16ms target in Continuous mode, 0ms in FastSettle,<br/>0ms while any node is held (effective_interval, src/actors/physics_orchestrator_actor.rs:314-319)<br/>src/actors/physics_orchestrator_actor.rs:268-281, :593-596
    Note over FC: one GPU step per ComputeForces, nothing in this actor paces, throttles or caps a broadcast<br/>src/actors/gpu/force_compute_actor.rs:1972,2528-2531
    alt frame is bad (NaN/Inf, coordinate beyond MAX_COORD, speed beyond 1000, or KE beyond 1e9)<br/>src/actors/gpu/force_compute_actor.rs:2387-2417
        FC->>GSS: UpdateNodePositions with the last-known-good layout, display-projected the same way<br/>src/actors/gpu/force_compute_actor.rs:2432-2455
        Note right of FC: MAX_CONSECUTIVE_BAD_FRAMES=5 trips the circuit breaker and halts stepping<br/>src/actors/gpu/force_compute_actor.rs:60,2458-2464
    else healthy frame
        Note over FC: snapshot last_good_positions, then project_display (ADR-2135) rewrites the<br/>broadcast buffer for DISPLAY ONLY, pinned nodes are shown at their pin<br/>src/actors/gpu/force_compute_actor.rs:2490-2515
        FC->>FC: complete_snapshot, one entry per node in node order, a non-finite row is omitted and logged as a physics fault<br/>src/actors/gpu/force_compute_actor.rs:2531-2537, :5110-5135
        FC->>GSS: do_send UpdateNodePositions{positions, correlation_id}, every finite node, every step<br/>src/actors/gpu/force_compute_actor.rs:2538-2543
        Note right of FC: the physics buffer is restored from last_good_positions so the integrator never sees the projection<br/>src/actors/gpu/force_compute_actor.rs:2545-2557
        GSS->>CC: do_send PublishPositions{positions} built from the same set<br/>src/actors/graph_service_supervisor.rs:624-642
        GSS->>GSA: do_send UpdateNodePositions, the same message<br/>src/actors/graph_service_supervisor.rs:643-645
        GSA-->>GSA: mutate graph_data.nodes in place, so REST and the connect-time topology read GPU positions<br/>src/actors/graph_state_actor.rs:788-801
        CC->>CC: update_position_cache replaces the cached position of each node, then pump(None)<br/>src/actors/client_coordinator_actor.rs:1472-1479, :1002-1032
        Note over CC: nothing is sent until the visibility policy has loaded, the node classification arrives<br/>from GraphStateActor through push_node_type_arrays and UpdateNodeTypeArrays<br/>src/actors/client_coordinator_actor.rs:564-572, :1512-1517, which also refreshes each client's filter and counts, src/actors/graph_service_supervisor.rs:1556-1569
        loop for each registered client, no subscribe gate<br/>src/actors/client_coordinator_actor.rs:573-577
            CC->>CC: pump_one: skip while a chunk is in flight and inside its effective timeout<br/>src/actors/client_coordinator_actor.rs:613
            CC->>CC: entitlement, compute_private_opaque_ids for this pubkey, once per distinct identity per pump<br/>src/actors/client_coordinator_actor.rs:619-630
            CC->>CC: ClientStream.plan picks the nodes this client has not acknowledged, see VC-13.4<br/>src/actors/client_coordinator_actor.rs:655-662
            alt nothing to send, the client is current
                Note right of CC: no frame at all, an idle graph costs a current client nothing<br/>src/actors/client_coordinator_actor.rs:660-662
            else a chunk is due
                CC->>CC: broadcast_sequence takes the next number, serialize_positions builds a V5 frame (0x05, u64 seq LE, V3 52B per node)<br/>src/actors/client_coordinator_actor.rs:667-668, :691-722
                CC->>WS: try_send SendToClientBinary(chunk), one frame per client, each built for that client<br/>src/actors/client_coordinator_actor.rs:670,341-358
                CC->>CC: record_sent only when the mailbox took the frame, otherwise the same nodes are planned again<br/>src/actors/client_coordinator_actor.rs:669-679
                WS->>WS: ctx.binary(payload) over the WebSocket<br/>src/handlers/socket_flow_handler/actor_messages.rs:37-43
            end
        end
        Note over CC,WS: INVARIANT the per-client entitlement drop-set is applied to every chunk, the private-node rule of ADR-2003<br/>is no longer a separate mechanism from the broadcast, and fails closed until the policy has loaded<br/>src/actors/client_coordinator_actor.rs:564-572, :619-631,src/handlers/socket_flow_handler/position_updates.rs:10-12
        Note over CC,WS: a full mailbox (SendError Full) only SKIPS that frame and the client stays registered, SendError Closed<br/>reports it for eviction. A client congested for its whole stall timeout (the heartbeat timeout) is evicted<br/>and its transport shut, other clients are never blocked<br/>src/actors/client_coordinator_actor.rs:348-358, :438-478, :831-850,src/handlers/socket_flow_handler/types.rs:368-370
        CC->>CC: broadcast_count and bytes_sent count the chunks and bytes actually handed to mailboxes<br/>src/actors/client_coordinator_actor.rs:1030-1032
    end
    end
    Note over PO: DRIFT the orchestrator comment still routes positions through BroadcastPositions, which ADR-2141 removed,<br/>the live path is UpdateNodePositions then PublishPositions<br/>src/actors/physics_orchestrator_actor.rs:584-588
    Note over PO,CC: DRIFT docs/BASELINE-architecture.md draws the position path as ForceComputeActor, PhysicsOrchestratorActor, ClientCoordinatorActor<br/>and says ForceComputeActor drives the periodic full-position broadcast, in the code the orchestrator only sends ComputeForces and takes no part in<br/>delivery, ForceComputeActor publishes every step through GraphServiceSupervisor and the coordinator paces each client<br/>docs/BASELINE-architecture.md:173-176, :249-250, :255-256, :448,src/actors/graph_service_supervisor.rs:624-645,src/actors/client_coordinator_actor.rs:1472-1479
    Note over WS,CC: acknowledgements close the loop, see VC-13.4 and VC-14.10
```

**Drift (KNOWN_ISSUES vs code):** BROADCAST-001 itself now describes the ADR-2141 per-client stream (`docs/KNOWN_ISSUES.md:77-81`), but the resolved-issues row for the delta filter still says Continuous mode "always sends full snapshots at 10fps" (`docs/KNOWN_ISSUES.md:117`). The coordinator streams each client only the nodes it has not acknowledged (`src/actors/client_coordinator_actor.rs:659-662`).


**Tension (parallel):** the disconnect path releases the GPU by holder, because its authors note that releasing by list misses a hold that arrives late (`src/handlers/socket_flow_handler/types.rs:471-473`). The orchestrator is still released by that list (`src/handlers/socket_flow_handler/types.rs:474`, `:481`). Whether a `Dragged` can reach it after its node left `dragged_nodes` is not shown: drag start inserts the node before it spawns the send (`src/handlers/socket_flow_handler/position_updates.rs:229`, `:232-233`). A stale entry would keep the 0 ms step and block the auto-pause (`src/actors/physics_orchestrator_actor.rs:314-315`, `:680`).

## VC-13.7 Client decode: ordered chunk to SharedArrayBuffer and acknowledgement
```mermaid
sequenceDiagram
    autonumber
    participant WS as WebSocket.onmessage<br/>client/src/store/websocket/binaryFrameDispatcher.ts:101
    participant BFD as BinaryFrameDispatcher<br/>client/src/store/websocket/binaryFrameDispatcher.ts:47
    participant BP as processBinaryData<br/>client/src/store/websocket/binaryProtocol.ts:464
    participant GDM as graphDataManager<br/>client/src/features/graph/managers/graphDataManager.ts:496
    participant WSC as handleBinaryFrame<br/>client/src/features/graph/managers/dataManager/wsClient.ts:19
    participant GWP as graphWorkerProxy<br/>client/src/features/graph/managers/graphWorkerProxy.ts:232
    participant WRK as graph.worker.ts<br/>client/src/features/graph/workers/graph.worker.ts:216

    rect rgb(222,236,250)
    WS->>WS: validateBinaryData, lead byte in {3,5,AGENT_ACTION}<br/>client/src/store/websocket/binaryProtocol.ts:201-208
    WS->>BFD: dispatcher.handle(buffer)<br/>client/src/store/websocket/binaryFrameDispatcher.ts:157
    Note over BFD: a chunk is NOT a snapshot a newer frame could replace, so frames queue in arrival<br/>order and none is coalesced,<br/>one is processed at a time across the Comlink await, a backstop of 256 queued frames<br/>drops the oldest, which the server<br/>rebuilds after its ack timeout<br/>client/src/store/websocket/binaryFrameDispatcher.ts:1-10, :27-28, :55-81
    BFD->>BP: processBinaryData(buffer, get, set)<br/>client/src/store/websocket/binaryFrameDispatcher.ts:60
    BP->>BP: read lead byte, V3 and V5 route to handleLegacyBinaryData (V2 is no longer accepted,<br/>ADR-2057)<br/>client/src/store/websocket/binaryProtocol.ts:474-481
    BP->>BP: parseBinaryFrameData(data), every frame carries absolute positions, there is no delta<br/>frame type (VC-14.6)<br/>client/src/store/websocket/binaryProtocol.ts:360-371
    BP->>BP: nodeAnalyticsStore.ingest(parsedNodes) for V3 and V5 frames<br/>client/src/store/websocket/binaryProtocol.ts:378-381
    BP->>GDM: await graphDataManager.updateNodePositions(data)<br/>client/src/store/websocket/binaryProtocol.ts:401-402
    GDM->>GDM: every 120th frame, sample for node ids the topology does not hold and refetch<br/>topology on a 30s cooldown<br/>client/src/features/graph/managers/graphDataManager.ts:514-539
    GDM->>WSC: handleBinaryFrame(positionData, lastUpdateTime, onUpdateTime)<br/>client/src/features/graph/managers/graphDataManager.ts:499-503
    Note over WSC: no throttle, every chunk goes to the worker, a worker error is rethrown so the chunk is not acknowledged<br/>client/src/features/graph/managers/dataManager/wsClient.ts:39-42, :78
    rect rgb(232,240,252)
        WSC->>GWP: processBinaryFrame(frame: Uint8Array)<br/>client/src/features/graph/managers/dataManager/wsClient.ts:41-42
        GWP->>GWP: queue the frame in arrival order, none replaced, a 256-frame backstop rejects the<br/>oldest<br/>client/src/features/graph/managers/graphWorkerProxy.ts:237-244
        GWP->>GWP: _drain dispatches one at a time and yields a microtask between frames<br/>client/src/features/graph/managers/graphWorkerProxy.ts:248-268
        GWP->>GWP: transfer(frame.buffer), zero-copy neuter<br/>client/src/features/graph/managers/graphWorkerProxy.ts:275
        alt SAB mode (SharedArrayBuffer available, cross-origin isolated)<br/>client/src/features/graph/managers/graphWorkerProxy.ts:191-207
            GWP->>WRK: workerApi.processBinaryFrame(transferable)<br/>client/src/features/graph/managers/graphWorkerProxy.ts:277-282
            WRK->>WRK: parse the chunk and write its node updates into targetPositions, not<br/>currentPositions, a frame before setGraphData is queued<br/>client/src/features/graph/workers/graph.worker.ts:273-311
            WRK->>WRK: with tweening on, ensureTweenLoop interpolates currentPositions toward the targets at<br/>16ms<br/>client/src/features/graph/workers/graph.worker.ts:329-331, :344-372
            WRK->>WRK: syncToSharedBuffer on every tween tick writes positionView (the SharedArrayBuffer), a short buffer is logged once<br/>client/src/features/graph/workers/graph.worker.ts:230-238, :364
            Note right of WRK: with tweening disabled the chunk snaps currentPositions to the targets and syncs at<br/>once<br/>client/src/features/graph/workers/graph.worker.ts:324-328
            Note right of WRK: SAB write complete, the renderer reads positionView directly, no return value needed<br/>client/src/features/graph/workers/graph.worker.ts:216-220
        else Comlink transfer mode (SAB unavailable)
            WRK-->>GWP: transferred ArrayBuffer of stride-3 positions<br/>client/src/features/graph/workers/graph.worker.ts:221-225
            GWP->>GWP: lastTransferredView = new Float32Array(returned)<br/>client/src/features/graph/managers/graphWorkerProxy.ts:286-291
        end
    end
    BP->>BP: updateNodePositions resolved, so acknowledge THIS chunk by the sequence it carried, a<br/>thrown error returns without an ack<br/>client/src/store/websocket/binaryProtocol.ts:401-417
    Note over BP,WSC: RESOLVED the 16ms gate that dropped a chunk and still acknowledged it is removed, ADR-2141 decision 5 now holds,<br/>an applied chunk is acknowledged and a failed one is not<br/>docs/adr/ADR-2141-positions-are-streamed-per-client-until-acknowledged.md:42,client/src/features/graph/managers/dataManager/wsClient.ts:39-42,client/src/store/websocket/binaryProtocol.ts:401-417
    end
    Note over WRK: render side beyond SAB see VC-31/VC-32
```

## VC-13.4 Per-client chunk lifecycle: plan, in flight, acknowledge, time out
```mermaid
sequenceDiagram
    autonumber
    participant TRG as pump triggers<br/>src/actors/client_coordinator_actor.rs:1002
    participant CC as ClientManager pump_one<br/>src/actors/client_coordinator_actor.rs:601
    participant CS as ClientStream<br/>src/actors/position_stream.rs:79
    participant WS as SocketFlowServer
    participant CL as Client

    rect rgb(225,228,245)
    Note over TRG: five triggers call pump, new positions (PublishPositions), a client's acknowledgement (that client only),<br/>RegisterClient (the new client only), ConfigureStream, and a 50ms safety tick for a timed-out chunk or a visible set that just changed<br/>src/actors/client_coordinator_actor.rs:1472-1479, :1540-1571, :1267-1269, :1483-1499, :1163-1165
    TRG->>CC: pump_all or pump_client
    CC->>CS: is_waiting(now, ack_timeout), true while the newest chunk is inside its effective timeout<br/>src/actors/position_stream.rs:104-109
    alt a chunk is in flight and not timed out
        CS-->>CC: waiting, build nothing for this client
    else free to send
        CC->>CS: retain_nodes, forget what left the graph or the client's entitlement<br/>src/actors/position_stream.rs:244-246,src/actors/client_coordinator_actor.rs:653-655
        CC->>CS: plan(cache, visible, analytics_key, settings)<br/>src/actors/position_stream.rs:125-182
        Note right of CS: a node is a candidate when never acknowledged (infinite displacement), or its distance from the<br/>ACKNOWLEDGED position exceeds streamMoveThreshold, or only its analytics key differs (displacement 0)<br/>src/actors/position_stream.rs:137-159
        Note right of CS: more candidates than streamChunkNodes, a quarter of the chunk goes to the longest-waiting<br/>(FAIR_SHARE_DIVISOR=4), the rest to the largest movers, then sorted by displacement<br/>src/actors/position_stream.rs:66,162-181
        CS-->>CC: ids, empty when the client already holds the latest positions
        CC->>WS: V5 chunk with the next sequence, try_send<br/>src/actors/client_coordinator_actor.rs:667-670
        CC->>CS: record_sent(seq, now, positions): a still-unacknowledged earlier chunk counts one more consecutive timeout<br/>src/actors/position_stream.rs:185-216
        Note right of CS: the last IN_FLIGHT_HISTORY=8 chunks stay on the list so a slow client still makes progress<br/>src/actors/position_stream.rs:64,195-197
    end
    WS->>CL: binary frame
    CL->>CL: apply the chunk, then send [0x34][u64 seq][u32 nodes][u64 ms], see VC-14.10
    CL->>WS: acknowledgement frame
    WS->>CC: ClientBroadcastAck{sequence_id, client_id}<br/>src/handlers/socket_flow_handler/binary_protocol.rs:67-86
    CC->>CS: acknowledge(seq)<br/>src/actors/client_coordinator_actor.rs:682-684
    alt seq is on the in-flight list
        CS->>CS: commit that chunk's nodes as held, never move a node to older state, drop older in-flight chunks, reset the timeout backoff<br/>src/actors/position_stream.rs:225-240
        CC->>CC: pump(Some(client_id)), the next chunk is built at once, so delivery runs at the client's own round trip<br/>src/actors/client_coordinator_actor.rs:1559-1567
    else unknown or aged-out sequence
        CC->>CC: trace_stale_ack, changes nothing<br/>src/actors/client_coordinator_actor.rs:1568-1578
    end
    Note over CS: no acknowledgement within effective_timeout = ack_timeout times 2 to the consecutive timeouts, capped at 8x,<br/>so the safety tick rebuilds a fresh chunk from current state under a new sequence, a never-acknowledging client costs a bounded trickle<br/>src/actors/position_stream.rs:68,99-102,src/actors/client_coordinator_actor.rs:1163-1165
    Note over CC,CS: INVARIANT absolute positions, no deltas, a chunk is always rebuilt from current state and never resent as old bytes, ADR-2139 and ADR-2141<br/>docs/PROTOCOL-registry.md:340
    Note over CC: stored settings physics.streamChunkNodes, streamMoveThreshold and streamAckTimeoutMs default to 2500, 0.05 and 500 ms,<br/>loaded from the saved physics row at start and re-applied by the physics PUT<br/>crates/visionclaw-domain/src/types/physics_config.rs:26,39,48,src/actors/client_coordinator_actor.rs:1144-1159,src/settings/api/settings_routes.rs:515
    Note over CC,WS: TENSION ADR-2141 decision 6 says clients drop no chunk, the web dispatcher bounds its queue at 256 frames and discards the oldest,<br/>which is safe only because the server rebuilds an unacknowledged chunk after the timeout<br/>docs/adr/ADR-2141-positions-are-streamed-per-client-until-acknowledged.md:43,client/src/store/websocket/binaryFrameDispatcher.ts:27-28, :71-77
    end
```

## VC-13.9 Same-user session relay: beatClock and memoryRoute
```mermaid
sequenceDiagram
    autonumber
    participant C as Desktop client
    participant WSS as handle_text_message<br/>src/handlers/socket_flow_handler/message_routing.rs:18
    participant SR as session_relay handle_relay<br/>src/handlers/socket_flow_handler/session_relay.rs:331
    participant TH as RelayThrottle<br/>src/handlers/socket_flow_handler/session_relay.rs:263
    participant CC as ClientCoordinatorActor<br/>src/actors/client_coordinator_actor.rs:1625
    participant CM as ClientManager relay_text_to_pubkey<br/>src/actors/client_coordinator_actor.rs:743
    participant SIB as sibling session actor<br/>src/handlers/socket_flow_handler/actor_messages.rs:66

    rect rgb(222,236,250)
    C->>WSS: text beatClock or memoryRoute (ADR-2134)<br/>src/handlers/socket_flow_handler/message_routing.rs:66-70
    WSS->>SR: handle_relay(kind, text.len(), msg, ctx)<br/>src/handlers/socket_flow_handler/session_relay.rs:331-337
    alt act.pubkey is none
        SR-->>C: one error frame per session, every later frame dropped silently<br/>src/handlers/socket_flow_handler/session_relay.rs:338-347
    else authenticated
        SR->>SR: validate size at most 16 KiB, then per-kind fields (bpm 40 to 220, route limits, see VC-38)<br/>src/handlers/socket_flow_handler/session_relay.rs:233-245, :32, :42-43
        alt rejected
            SR-->>C: error frame naming the reject reason<br/>src/handlers/socket_flow_handler/session_relay.rs:352-358
        else accepted, re-serialised from validated fields only
            SR->>TH: offer(now, frame), at most one frame per kind per 250ms<br/>src/handlers/socket_flow_handler/session_relay.rs:361-365, :270-287
            alt Send
                SR->>CC: RelayToUserSessions{pubkey, exclude_client_id, message}<br/>src/handlers/socket_flow_handler/session_relay.rs:311-326
            else Schedule
                SR->>SR: run_later(delay), the flush sends the newest pending frame so the last state lands<br/>src/handlers/socket_flow_handler/session_relay.rs:368-380, :290-297
            else Coalesced
                Note right of TH: replaces the pending frame, a flush is already scheduled<br/>src/handlers/socket_flow_handler/session_relay.rs:280-282
            end
            CC->>CM: relay_text_to_pubkey(pubkey, exclude, message)<br/>src/actors/client_coordinator_actor.rs:1628-1632
            loop each client whose ClientState.pubkey equals the sender and id is not the sender<br/>src/actors/client_coordinator_actor.rs:753-756
                CM->>SIB: try_send(SendToClientText(message))<br/>src/actors/client_coordinator_actor.rs:757-764
                SIB->>SIB: ctx.text(msg.0)<br/>src/handlers/socket_flow_handler/actor_messages.rs:66-71
            end
        end
    end
    Note over CM: INVARIANT the match is on the coordinator's ClientState.pubkey, which only AuthenticateClient sets,<br/>so SetClientId forwarding an upgrade-time pubkey (VC-13.1) is what lets a header or subprotocol<br/>session receive a relayed frame without sending an authenticate message first<br/>src/actors/client_coordinator_actor.rs:1654-1657,src/handlers/socket_flow_handler/actor_messages.rs:22-30
    end
```

## VC-13.6 Connect-time sync: topology over JSON, positions from the stream
```mermaid
sequenceDiagram
    autonumber
    participant WSS as SocketFlowServer started<br/>src/handlers/socket_flow_handler/types.rs:362
    participant SYNC as send_full_state_sync<br/>src/handlers/socket_flow_handler/types.rs:177
    participant GSS as GraphServiceSupervisor<br/>src/actors/graph_service_supervisor.rs:421
    participant CC as ClientCoordinatorActor<br/>src/actors/client_coordinator_actor.rs:776

    rect rgb(225,228,245)
    WSS->>CC: RegisterClient{recipients} with the stall timeout taken from the heartbeat timeout<br/>src/handlers/socket_flow_handler/types.rs:368-386
    CC->>CC: register_client gives the session a fresh ClientStream, nothing acknowledged<br/>src/actors/client_coordinator_actor.rs:398-416, :1239
    CC->>CC: pump(Some(client_id)), every entitled node is a candidate, so the initial position sync is chunks through the ordinary path<br/>src/actors/client_coordinator_actor.rs:1267-1269
    Note right of CC: there is no connect-time position frame, the 3,000-node quality-top-N binary frame the old sync sent is deleted<br/>src/handlers/socket_flow_handler/types.rs:175-177
    WSS->>SYNC: self.send_full_state_sync(ctx), then connection_established{protocol supported 3 and 5}<br/>src/handlers/socket_flow_handler/types.rs:441-458
    SYNC->>SYNC: bump the sync generation, a newer sync supersedes an older one<br/>src/handlers/socket_flow_handler/types.rs:193-197
    SYNC->>SYNC: NEW boot gate - wait until the stored graph is loaded, while loading send graph_loading once and keep waiting,<br/>on a failed load send graph_load_failed and stop<br/>src/handlers/socket_flow_handler/types.rs:199-236, :217, :230
    SYNC->>GSS: send GetGraphData, then GetSettings<br/>src/handlers/socket_flow_handler/types.rs:238-247
    GSS-->>SYNC: shared GraphData snapshot, GPU-computed positions<br/>src/actors/graph_service_supervisor.rs:1504-1519
    SYNC->>WSS: GenGatedText state_sync{nodes_count, edges_count, settings version}, the counts are this session's view, visible_counts<br/>src/handlers/socket_flow_handler/types.rs:248-260, :254-287
    SYNC->>SYNC: initial_graph_load_projection, first visible_subgraph, the same call the REST graph reads use, drops private nodes not owned<br/>by this pubkey (anonymous sees public-only, fail-closed), drops their metadata rows and scrubs hidden page names from visible nodes<br/>src/handlers/socket_flow_handler/types.rs:310-315, :531-552,crates/visionclaw-domain/src/utils/visibility_filter.rs:171-183,src/handlers/graph_access.rs:23-42
    SYNC->>SYNC: then the top initial_node_limit nodes by quality score, default 3000, and only edges with both ends kept<br/>src/handlers/socket_flow_handler/types.rs:299-306, :559-576, :600-605
    SYNC->>WSS: GenGatedInitialGraphLoad{nodes, edges both inside the cap}, JSON, positions inside are advisory<br/>src/handlers/socket_flow_handler/types.rs:317-324
    WSS->>WSS: ctx.text(json), a superseded generation is dropped at the socket write<br/>src/handlers/socket_flow_handler/actor_messages.rs:121-130
    CC->>WSS: V5 chunks follow the acknowledgements, see VC-13.4<br/>src/actors/client_coordinator_actor.rs:1559-1567
    Note over WSS,CC: a client that asks again gets the JSON topology only, at most once per 30 seconds per connection<br/>src/handlers/socket_flow_handler/position_updates.rs:40-75,src/handlers/socket_flow_handler/message_routing.rs:33-35
    Note over SYNC,CC: after an authenticate frame the sync is re-pushed for the new identity, and AuthenticateClient sets the coordinator's pubkey,<br/>so the next pump recomputes the drop-set and sends the newly entitled nodes as never-acknowledged candidates<br/>src/handlers/socket_flow_handler/filter_auth.rs:136-167,src/actors/client_coordinator_actor.rs:1654-1657, :1163-1165
    Note over SYNC,CC: OPEN the stream carries every entitled node while the JSON initial load stops at initialNodeLimit, so a client sees position<br/>records for ids its topology does not hold, the web client counts them and refetches topology on a 30 second cooldown<br/>src/handlers/socket_flow_handler/types.rs:575-576,client/src/features/graph/managers/graphDataManager.ts:514-539
    end
```

## VC-13.10 Per-client node filter: population scope, opt-in removal and the gated filter reply
```mermaid
flowchart TB
    subgraph IN["filter_update text frame, any connected session"]
        FU["handle_filter_update builds UpdateClientFilter<br/>src/handlers/socket_flow_handler/filter_auth.rs:324<br/>the only guard is a registered client_id, not a pubkey, src/handlers/socket_flow_handler/filter_auth.rs:331"]
        FB["filter_update_from_wire: a missing key takes NodeFilterSettings default,<br/>quality 0.4, include_linked_pages false, server_remove false<br/>src/handlers/socket_flow_handler/filter_auth.rs:12-17, :45-49"]
        FU --> FB
    end
    subgraph CC["ClientCoordinatorActor"]
        UH["Handler UpdateClientFilter copies the fields, server_remove and max_nodes included, through apply_filter_update<br/>src/actors/client_coordinator_actor.rs:1716, :1729, src/actors/client_filter.rs:94-115"]
        REP["filter_update_reply: visible_subgraph for the client's pubkey first,<br/>then recompute_filtered_nodes over that view, nodes and edges of the view only<br/>src/actors/client_coordinator_actor.rs:58-73, :1747-1772"]
        RC["recompute_filtered_nodes: linked_page stubs out unless include_linked_pages,<br/>predicates and the max_nodes cap remove only when enabled AND server_remove, see VC-61<br/>src/actors/client_filter.rs:24-28, :35-39, :71-78"]
        PR["passes_predicates: only enabled predicates combine, an unscored node is neutral<br/>src/actors/client_filter.rs:176-195"]
        PUMP["pump_one: a node is sent when (filter off OR in filtered_node_ids) AND not in the entitlement drop-set<br/>src/actors/client_coordinator_actor.rs:631-635"]
        UH --> REP --> RC --> PR
        RC --> PUMP
    end
    subgraph DEF["four written copies of the shipped defaults, plus the derived fallbacks, all pinned"]
        D1["ClientFilter default: off, 0.4, stubs out, server_remove false<br/>src/actors/client_coordinator_actor.rs:187-205"]
        D2["NodeFilterSettings default, the same values plus min_connections and min_maturity<br/>src/settings/models.rs:192-212"]
        D3["NODE_FILTER_DEFAULTS, the same values plus minConnections and minMaturity<br/>client/src/features/graph/explore/nodeFilter.ts:57-68"]
        D5["XR NodeFilter default, the shared fields only, no server_remove<br/>xr-client/rust/src/settings_sync.rs:44-55"]
        D4["the filter_update fallbacks, taken from D2<br/>src/handlers/socket_flow_handler/filter_auth.rs:17"]
        FIX["tests/node-filter-parity.json default case :72<br/>pinned by src/actors/client_filter.rs:574, src/handlers/socket_flow_handler/filter_auth.rs:588<br/>xr-client/rust/src/settings_sync.rs:669-670<br/>and client/src/features/graph/explore/__tests__/nodeFilter.test.ts:14"]
        D1 --> FIX
        D2 --> FIX
        D3 --> FIX
        D4 --> FIX
        D5 --> FIX
    end
    FB --> UH
    REP --> I1["INVARIANT the filter reply passes the same ADR-2003 visibility gate as initialGraphLoad and REST<br/>src/actors/client_coordinator_actor.rs:54-57, :68-72"]
    PUMP --> T2["TENSION ADR-2183 says the stream always applies the population scope, but with enabled false<br/>filtered_node_ids is skipped, so linked_page stubs stream to a default client, and initialGraphLoad applies no stub scope either<br/>docs/adr/ADR-2183-interactive-filters-grey-out-through-a-highlight-mask.md:64, src/actors/client_filter.rs:3-5, src/handlers/socket_flow_handler/types.rs:531-576"]
```

**Invariant:** every copy of the node-filter defaults, the `filter_update` fallbacks included, is pinned to the `default` case of `tests/node-filter-parity.json` (`tests/node-filter-parity.json:72`), by `shipped_defaults_match_the_fixture_default_case` (`src/actors/client_filter.rs:574`), `an_empty_filter_update_takes_the_shipped_defaults` (`src/handlers/socket_flow_handler/filter_auth.rs:588`), the XR fixture test (`xr-client/rust/src/settings_sync.rs:669-670`) and the client suite (`client/src/features/graph/explore/__tests__/nodeFilter.test.ts:14`).

**Debt (parallel):** the defaults are still written four times and pinned by tests rather than shared (`src/actors/client_coordinator_actor.rs:187-205`, `src/settings/models.rs:192-212`, `client/src/features/graph/explore/nodeFilter.ts:57-68`, `xr-client/rust/src/settings_sync.rs:44-55`), and only two of them carry the degree and maturity floors (`src/settings/models.rs:207-208`, `client/src/features/graph/explore/nodeFilter.ts:66-67`); and `filtered_node_ids` is recomputed over the whole graph on register and authenticate (`src/actors/client_coordinator_actor.rs:1301-1304`, `:1692-1695`) but over the caller's view on `filter_update` (`src/actors/client_coordinator_actor.rs:73`), so the same client's set has two bases.
