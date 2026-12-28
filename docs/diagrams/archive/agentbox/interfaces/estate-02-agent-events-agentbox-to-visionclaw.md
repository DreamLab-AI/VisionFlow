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
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-02.1 Producer — POST /v1/agent-events/emit, NIP-98 gate, local publish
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

## ES-02.7 LEGACY — :9500 MCP-TCP relay lifecycle (docker-exec supervision)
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
    Note over MGR: RESOLVED ADR-2090 — the /ws/mcp-relay upgrade (mcp_relay_handler.rs, route<br/>src/main.rs:1133) and /multi-mcp/ws (multi_mcp_websocket_handler.rs) previously accepted<br/>ANY non-empty string as a credential: neither referenced NostrService at all, and the sole<br/>gate was .is_empty(), so ?token=x opened the socket. Both now resolve the token through<br/>NostrService::get_session and fail closed on absent token, absent service, or a token that<br/>names no live unexpired session. Found by vc-core, fixed here as owner. see ADR-2044
    Note over MGR: RESOLVED ADR-2090 amendment / ADR-2058 — the ?token= query carrier is now<br/>DEV-ONLY on both sockets: compiled out of release behind cfg(any(debug_assertions,<br/>feature="dev-auth")), with a SECURITY warning on the dev arm and a SECURITY rejection<br/>warning on the release arm. The Authorization header is the only release carrier, so the<br/>bearer stops reaching access logs, proxy logs and Referer. Clients that cannot set headers<br/>use the post-connect NIP-98 authenticate envelope (kind 27235). Both cfg arms type-checked
    Note over MGR: RESOLVED ADR-2091 — the /multi-mcp scope also served two REST routes that<br/>returned FICTION: GET /status (get_mcp_server_status) emitted a hardcoded server list<br/>claiming claude-flow is_connected:true with agent_count:4, never querying anything, and<br/>POST /refresh (refresh_mcp_discovery) reported "Discovery refresh initiated" while doing<br/>nothing. Both took _app_state unused. Both REMOVED with their registrations — zero callers<br/>in src/, client/ or xr-client/. Real state lives in multi_mcp_agent_discovery.rs (ES-02.9)
    end
```

## ES-02.10 REVERSE — VisionClaw calling agentbox: task lifecycle family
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
    Note over BRF: RESOLVED ADR-2085/2072 (2026-09-05): all three routes now exist in<br/>agentbox/management-api/routes/briefing.js, registered at management-api/server.js:1311.<br/>Brief documents and the durable brief record go through the pods adapter slot, the epic and<br/>role child beads through the beads slot, and every identifier is minted via lib/uris.js.<br/>The execute step is gated by the same ADR-2041 action pipeline as POST /v1/tasks and fails<br/>closed with 503 when the execution journal has no live events adapter.<br/>Activation is staged - the routes go live at the next image rebuild.
```
