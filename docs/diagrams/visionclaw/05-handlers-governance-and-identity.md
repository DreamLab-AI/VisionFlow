---
id: VC-05
title: Governance and identity handler families
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/docs/SECURITY-profiles.md
adrs: [ADR-2006, ADR-2010, ADR-2011, ADR-2013, ADR-2016, ADR-2020, ADR-2058, ADR-2067, ADR-2075, ADR-2090, ADR-2091, ADR-2093, ADR-2094, ADR-2116, ADR-2205]
sources:
  - ../project/docs/SECURITY-profiles.md
  - ../project/src/handlers/admin_rbac_handler.rs
  - ../project/src/services/role_store.rs
  - ../project/src/handlers/nostr_handler.rs
  - ../project/src/services/nostr_service.rs
  - ../project/src/handlers/presence_handler.rs
  - ../project/src/actors/presence_actor.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/src/handlers/decision_handler.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/briefing_handler.rs
  - ../project/src/services/briefing_service.rs
  - ../project/src/handlers/insight_loop_handler.rs
  - ../project/src/services/insight_loop.rs
  - ../project/src/handlers/mcp_relay_handler.rs
  - ../project/src/services/mcp_relay_manager.rs
  - ../project/src/handlers/multi_mcp_websocket_handler.rs
  - ../project/src/actors/multi_mcp_visualization_actor.rs
  - ../project/src/services/multi_mcp_agent_discovery.rs
  - ../project/src/app_state.rs
  - ../project/src/services/bots_client.rs
  - ../project/src/services/proposal_spine.rs
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/src/handlers/speech_socket_handler.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/domain/broker/mod.rs
  - ../project/src/domain/broker/broker_case.rs
  - ../project/src/domain/broker/broker_decision.rs
  - ../project/src/domain/broker/precedent_registry.rs
  - ../project/src/services/acsp/mod.rs
  - ../project/src/services/acsp/client.rs
  - ../project/src/services/nostr_bridge.rs
  - ../project/src/services/decision_service.rs
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/src/services/ontology_mutation_service.rs
  - ../project/src/uri/mod.rs
  - ../project/src/utils/auth.rs
  - ../project/src/utils/nip98.rs
  - ../project/src/main.rs
  - ../project/docs/adr/ADR-2006-acsp-human-approval.md
  - ../project/agentbox/management-api/routes/broker-bridge.js
  - ../project/src/config/feature_access.rs
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/services/management_api_client.rs
  - ../project/src/services/nostr_bead_publisher.rs
  - ../project/src/handlers/ontology_handler.rs
  - ../project/docs/BASELINE-architecture.md
  - ../project/docker-compose.unified.yml
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/src/handlers/ontology_agent_handler.rs
  - ../project/src/middleware/auth.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

## For developers

The handler families that decide who someone is and what they may change: RBAC administration (ADR-2010), Nostr sessions and per-user API keys, the XR presence socket, decision records, the shared enrichment-decide path, the broker inbox, briefings, the MCP relay, the Solid pod proxy and the speech socket. Each panel cites the route registration, the auth gate and the store it writes. At ec785afa9 the API-key read path is fixed: `GET /auth/nostr/api-keys` reads the same `NostrService` record that `POST` writes and is sent `no-store` (VC-05.3). At 4900ec60 the scope gains the ADR-2205 session-key bind and revoke routes, the power-user and feature reads answer for a verified principal when a token is sent, the API-key read returns presence only (VC-05.3), a production decide is refused without a forum client (VC-05.7), and the Solid proxy refuses session-key tokens (VC-05.15). At a33927b16 the cited handlers are unchanged and citations into the shifted spine, elevation, app-state, Compose and baseline sources were re-anchored; VC-05.7 now records that all three decide callers take the decider from the request body, and VC-05.9 that the Management API default still names the retired Agentbox host.

## For the business

This is where accounts, roles, sign-in sessions and approvals live on the server. An owner or admin assigns roles. A signed-in user saves their own model API keys and can now read them back. Headset users join a shared room through the presence connection. Decisions taken by people and agents are recorded so they can be traced afterwards.

## VC-05.1 `admin_rbac_handler` — whoami / list / assign / revoke (ADR-2010)
```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant H as admin_rbac_handler<br/>src/handlers/admin_rbac_handler.rs:285 scope /admin/rbac (registration see VC-01.13)
    participant VA as verify_access/verify_admin<br/>src/utils/auth.rs
    participant RS as RoleStore<br/>src/services/role_store.rs:408 assign_checked, :500 remove_checked

    Note over H: routes — GET /whoami :286, GET /users :287,<br/>PUT /users/{pubkey}/role :288, DELETE /users/{pubkey}/role :289
    Note over H: RbacGate now classes GET /api/admin/rbac/whoami as Authenticated (src/middleware/rbac_gate.rs:164-166, ER-26),<br/>so any signed-in user reaches this handler, while every other /api/admin path stays Admin (rbac_gate.rs:168-169)<br/>INVARIANT: only the exact GET whoami path is opened, POST to it and sub-paths of it stay Admin, rbac_gate.rs:164
    C->>H: GET /whoami
    H->>VA: verify_access(Authenticated) :82
    alt Err
        VA-->>C: deny response
    else Ok(pubkey)
        H->>RS: effective_role(pubkey, is_power_user) :88
        RS-->>C: 200 {pubkey, role, is_power_user}
    end
    C->>H: GET /users
    H->>VA: verify_admin(req, nostr) :102
    alt not Admin/Owner
        VA-->>C: 403
    else Ok
        H->>RS: list() :109
        RS-->>C: 200 {users: [UserRoleView]}
    end
    C->>H: PUT /users/{pubkey}/role {role} :124
    H->>VA: verify_admin :130
    alt not Admin/Owner
        VA-->>C: 403
    else Ok(caller)
        H->>H: UserRole::parse(body.role) :135
        alt unknown role string
            H-->>C: 400 "unknown role '{r}'"
        else parsed
            critical RS::assign_checked single tx — role_store.rs:423-478 (full sequence VC-03.8)
                H->>RS: assign_checked(target, new_role, CallerAuthority) :158
                RS-->>H: Ok(role) or RoleStoreError
            end
            alt Ok
                H-->>C: 200 {pubkey, role, assigned_by:caller}
            else Forbidden/LastOwner/CallerAuthorityChanged/InvalidPubkey
                H-->>C: role_error_response :241 — 403/409/400/500
            end
        end
    end
    C->>H: DELETE /users/{pubkey}/role
    H->>VA: verify_admin :182
    H->>RS: remove_checked(target, target_is_power, authority) :198
    RS-->>H: RemovalOutcome{had_explicit_role, previous_role, effective_after, authority_reduced}
    Note over H: ADR-2010 — removal is NOT revocation (:203) — response carries<br/>"note" warning the target may still hold effective_after by ambient default
    H-->>C: 200 {reverted_to, access_revoked:authority_reduced, note}
```

## VC-05.3 `nostr_handler` — session lifecycle routes (scope `/auth/nostr`)
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as nostr_handler::config<br/>src/handlers/nostr_handler.rs:52 scope /auth/nostr :54
    participant RA as RequireAuth::authenticated<br/>wraps the /api-keys resource :61
    participant NS as NostrService<br/>src/services/nostr_service.rs
    participant FA as FeatureAccess<br/>src/config/feature_access.rs

    Note over H: this scope is on the public allowlist (api/auth prefix, RbacGate<br/>src/middleware/rbac_gate.rs:55-61 PUBLIC_SEGMENT_PREFIXES) — no RbacGate check runs<br/>before these handlers, so login, logout, verify and refresh each do their own session check<br/>and only the /api-keys resource carries its own RequireAuth wrap
    C->>H: POST empty-path login :55 -> login :225
    H->>NS: verify_auth_event(AuthEvent) :230
    alt Err(InvalidSignature)
        NS-->>C: 401 "Invalid signature" (nostr_handler.rs:254-256)
    else Err(other)
        NS-->>C: 500 "Authentication error: {e}" (nostr_handler.rs:257)
    else Ok(user)
        H->>H: expires_at = user.last_seen + AUTH_TOKEN_EXPIRY (env, :233-237, default 3600)
        H->>FA: get_available_features(pubkey) :239
        H-->>C: 200 AuthResponse{user,token:session_token,expires_at,features}
    end
    C->>H: DELETE empty-path logout :56 -> logout :261
    H->>NS: validate_session(pubkey,token) :265
    alt invalid
        NS-->>C: 401 "Invalid session" (nostr_handler.rs:269-271)
    else valid
        H->>NS: logout(pubkey) :274
        NS-->>C: 200 "Logged out successfully"
    end
    C->>H: POST /verify :57 -> verify :282
    H->>NS: validate_session(pubkey,token) :287
    H-->>C: 200 VerifyResponse{valid, user?, features} (nostr_handler.rs:309)
    C->>H: POST /refresh :58 -> refresh :316
    H->>NS: validate_session :321 then refresh_session(pubkey) :330
    alt invalid session
        NS-->>C: 401 "Invalid session" (nostr_handler.rs:325-327)
    else Ok(new_token)
        H-->>C: 200 AuthResponse{token:new_token, expires_at (AUTH_TOKEN_EXPIRY, :333-337), features}
    else Err
        H-->>C: 500 "Session refresh error: {e}" (nostr_handler.rs:355)
    end
    C->>H: POST /session-key :67 -> bind_session_key :78 (ADR-2205, public but self-verifying)
    H->>NS: bind_session_key(auth, url, body), NIP-98 with the body hash required (nostr_service.rs:880)
    alt no Nostr Authorization header
        H-->>C: 401 "NIP-98 authorization required" (nostr_handler.rs:89)
    else bound
        H-->>C: 200 {sessionPubkey, principal, expiresAt}
    else a session key tries to bind, not admitted, rate-limited, or a bad body or proof
        H-->>C: 403 session_key_scope or session_key_not_admitted, 429, or 400 (nostr_handler.rs:97-107)
    end
    C->>H: DELETE /session-key :68 -> revoke_session_key :115, signed by the key (drops it) or the principal (drops all of its keys)
    H->>NS: revoke_session_key (nostr_service.rs:1028)
    H-->>C: 200 {revoked} (nostr_handler.rs:129), or 401 session_key_expired
    C->>H: GET /power-user-status :69 -> check_power_user_status :175
    H->>H: request_identity :142 — a NIP-98 token yields the verified principal (:146-162),<br/>otherwise the unauthenticated X-Nostr-Pubkey header (:164-170)
    alt neither present
        H-->>C: 400 "Missing Nostr pubkey" (nostr_handler.rs:171)
    else NIP-98 token fails
        H-->>C: 401, or 401 session_key_expired
    end
    H-->>C: 200 (feature_access power-user check)
    C->>H: GET /features :70 / GET /features/{feature} :71, same request_identity (:196, :214)
    H->>FA: get_available_features(pubkey) / has_feature_access(pubkey,feature)
    H-->>C: 200 {features} / {has_access}
    C->>RA: POST /api-keys (nostr_handler.rs:59-63) -> update_api_keys nostr_handler.rs:372 / GET /api-keys -> get_api_keys nostr_handler.rs:405
    RA->>RA: NIP-98 identity, or a legacy session when VISIONCLAW_LEGACY_SESSIONS is on
    RA->>H: handler runs with the verified identity in request extensions
    H->>H: caller_pubkey(req) :362 reads get_authenticated_user — never the URL or body, so a caller acts only on their own record
    H->>NS: POST writes update_user_api_keys(caller, keys) :388, a power user gets 403 (:398-400)
    H->>NS: GET reads get_user(caller) from the SAME NostrService store (:414), 404 when no user (:433)
    H-->>C: GET body is presence only, {perplexity, openai, ragflow} booleans, never a stored key (:419-426), sent with Cache-Control no-store (:427-430)
    Note over H,NS: FIXED by VisionClaw 6b811f7a1 — GET used to read AppState::get_api_keys, which asked ProtectedSettingsActor<br/>(GetApiKeys), a store the POST never wrote, so saved keys never came back. RESOLVED (VisionClaw 7a0674e79):<br/>ProtectedSettingsActor, AppState::get_api_keys and get_nostr_user are deleted, so NostrService (:414) is the only key store
    Note over H: RESOLVED ER-24 (VisionClaw cefd9d1d7) — the route used to be "/api-keys" with no {pubkey} segment<br/>while both handlers extracted web::Path~String~, so the extractor failed and the routes could not succeed<br/>they now take the pubkey from RequireAuth, and get_api_keys no longer does its own Bearer check
    Note over H: INVARIANT: the pubkey an api-keys handler acts on comes from the authenticated request, nostr_handler.rs:362-370
```

**Tension (narrowed):** `GET /power-user-status`, `/features` and `/features/{feature}` now answer for the verified principal when a NIP-98 token is sent, but still fall back to an unauthenticated `X-Nostr-Pubkey` header when none is (`src/handlers/nostr_handler.rs:164-170`) on a prefix the RbacGate leaves public (`src/middleware/rbac_gate.rs:55-61`). Anyone can still ask whether any pubkey is a power user and which features it holds. Source tracing only.

## VC-05.4 `presence_handler` — PRD-008 `/ws/presence` handshake (T-WS-1)
```mermaid
sequenceDiagram
    autonumber
    participant C as XR client<br/>Godot
    participant WS as PresenceSession<br/>src/handlers/presence_handler.rs:135 ws_presence :501 (route src/main.rs:1137)
    participant NC as SeenNonces LRU<br/>presence_handler.rs:51 cap 4096
    participant IV as IdentityVerifier<br/>visionclaw_xr_presence::ports
    participant REG as PresenceRoomRegistry<br/>presence_handler.rs:41 Arc~DashMap~String,Addr~PresenceActor~~~
    participant PA as PresenceActor<br/>src/actors/presence_actor.rs:247

    WS->>WS: Actor::started :436 — send_challenge :163 {type:challenge,nonce,ts}<br/>run_interval HEARTBEAT_INTERVAL=15s (:35) :438-441
    C->>WS: text {type:auth, did, signature, room_id, metadata, ts?}
    WS->>WS: handle_auth :191 — must be in SessionPhase::Challenged
    alt wrong phase
        WS-->>C: close 4400 "auth in wrong phase"
    end
    opt client ts present
        WS->>WS: skew = |now_us - client_ts|
        alt skew > MAX_HANDSHAKE_SKEW_US=30_000_000us (presence_handler.rs:61, checked :224)
            WS-->>C: close 4401 "stale handshake timestamp"
        end
    end
    WS->>IV: verify_signed_challenge(SignedChallenge{nonce,timestamp_us,claimed_pubkey_hex,signature_hex})
    alt Err or verified.as_str() != did
        IV-->>WS: error / mismatch
        WS-->>C: close 4401 "auth: {e}" / "did/signature mismatch"
    else Ok(verified)
        WS->>NC: seen.put(nonce,()) :266
        alt nonce already present
            NC-->>WS: Some (replay)
            WS-->>C: close 4401 "replayed challenge"
        end
        WS->>WS: RoomId::parse(room_id)
        alt invalid room_id
            WS-->>C: close 4400 "room_id: {e}"
        end
        WS->>REG: entry(room).or_insert_with(PresenceActor::new(room).start())
        Note over REG: dead-Addr guard :286-291 — if entry.connected()==false<br/>(room previously emptied), replace with a fresh actor before join
        WS->>PA: JoinRoom{did,metadata,frame_recipient,event_recipient}
        alt Ok(Err(JoinRejection::DuplicateMember)) or other rejection
            PA-->>WS: JoinRejection
            WS-->>C: close 4400 duplicate member / rejection.to_string()
        else Ok(Ok(JoinAck{avatar_id,members}))
            PA-->>WS: JoinAck
            WS-->>C: text {type:joined, room_id, avatar_id, members:[MemberDescriptor]}
            WS->>WS: phase = SessionPhase::Joined{avatar_id, room_addr}
        end
    end
    loop every 15s heartbeat
        WS->>C: ws ping
        alt no pong/ping for > 30s (2x interval)
            WS->>WS: ctx.stop()
        end
        WS->>WS: enforce_handshake_deadline :395 — Challenged for >10s HANDSHAKE_TIMEOUT (:34)
        alt still Challenged after 10s
            WS-->>C: close 4401 "handshake timeout"
        end
    end
    Note over WS: Actor::stopping :444 — if Joined, room_addr.do_send(LeaveRoom{avatar_id})
```

**Open:** the 10 s handshake deadline is checked only on the 15 s heartbeat tick (`src/handlers/presence_handler.rs:438-441`, `:395-400`), so a socket that never authenticates is closed at the first tick after 10 s, about 15 s after connect, not at 10 s. Source tracing only; the exact close time was not measured.

## VC-05.5 `presence_handler`/`PresenceActor` — binary pose frame ingest and broadcast
```mermaid
sequenceDiagram
    autonumber
    participant C as XR client (Joined)
    participant WS as PresenceSession::handle_pose_frame<br/>presence_handler.rs:355
    participant PA as PresenceActor::handle_ingest<br/>src/actors/presence_actor.rs:751
    participant HR as configured_hand_reach_m<br/>presence_actor.rs:45 env PRESENCE_HAND_REACH_M :46

    Note over WS: opcode 0x43 OPCODE_AVATAR_POSE — presence_handler.rs:5 doc,<br/>const PREAMBLE_OPCODE = wire::OPCODE_AVATAR_POSE at presence_actor.rs:54<br/>envelope [opcode u8][len u16][room_hash 16B][avatar_id_len u8][avatar_id][payload] :800-802
    C->>WS: binary frame (0x43 sibling envelope)
    alt phase not Joined
        WS-->>C: close 4400 "binary before auth"
    end
    WS->>WS: check_rate_limit :175-188 — sliding 1s window, RATE_LIMIT_FRAMES_PER_SEC=120 (:32)
    alt over limit
        WS-->>C: close 4429 "rate limit exceeded"
    else within limit
        WS->>PA: IngestPose{avatar_id, frame_bytes}
        PA->>PA: not a room member? -> ValidationFailed
        PA->>PA: wire::decode(frame_bytes)
        alt decode error
            PA->>PA: record_violation — VIOLATION_KICK_THRESHOLD=10 within VIOLATION_WINDOW=1s
            alt threshold exceeded
                PA-->>WS: IngestOutcome::Kick("decode-violations exceeded: {e}")
                WS-->>C: close 4400
            else
                PA-->>WS: IngestOutcome::Decode(e)
            end
        else decoded
            alt decoded.avatar_id != msg.avatar_id
                PA-->>WS: Kick("avatar-id spoofing") after violation threshold
            else decoded.room_hash != room_id.wire_hash()
                PA-->>WS: ValidationFailed("room_hash mismatch")
            else run_validators fails (HR: hand_reach_m gate, joint_anatomy, velocity_gate)
                PA-->>WS: ValidationFailed(e) or Kick after threshold
            else Ok
                PA->>PA: room.update_pose(avatar_id, frame)
                PA->>PA: strip envelope, pending_poses.insert(avatar_id, payload)
                PA->>PA: dispatch_broadcast(avatar_id)
                PA-->>WS: IngestOutcome::Accepted
                PA->>C: BroadcastFrame{bytes} to every OTHER subscriber, the sender skipped (presence_actor.rs:562-565)<br/>a full or closed recipient is dropped from the room (presence_actor.rs:566-586)
            end
        end
    end
    Note over PA: RoomEventEnvelope :216 (JSON channel, not 0x43) — AvatarJoined :217,<br/>AvatarLeft :600, AgentPresenceExpired :234 (ADR-2020 co-presence retirement,<br/>SweepStaleAgentPresence handler :822-828) — distinct from IngestAgentPresence :814 0x44 deltas
```

## VC-05.6 `decision_handler` — record (authed, append-only) / trace (anon, bounded)
```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant SC as scope /decisions<br/>src/handlers/decision_handler.rs:321-331
    participant RA as RequireAuth::authenticated<br/>wraps nested scope /record only :326
    participant H as decision_handler<br/>src/handlers/decision_handler.rs:145 record_decision, :231 trace_decision
    participant DS as DecisionService::record_decision<br/>src/services/decision_service.rs:546
    participant SP as proposal_spine::governed_commit<br/>src/services/proposal_spine.rs:577 (Stage3 commit_quads :522)

    C->>SC: POST /decisions/record {summary,rationale,caused,precedent_for,...}
    SC->>RA: nested scope wrap (PRD-022 W-B / ADR-048)
    alt not authenticated
        RA-->>C: 401 (RequireAuth deny)
    else Ok(AuthenticatedUser)
        Note over H: INVARIANT ADR-048 Attribution — deciding principal is auth.pubkey,<br/>NEVER a body field, a caller cannot self-assert another agent's decision
        H->>DS: record_decision(&auth.pubkey, DecisionInput, idempotency_key, signature)
        DS->>DS: conflict gate and Whelk consistency gate run here, before the spine (proposal_spine.rs:542-546)
        DS->>SP: governed_commit — idempotency, write-ahead intent, provenance append, single tx (call decision_service.rs:676)
        critical commit_quads — ONE oxigraph store.transaction, proposal_spine.rs:528-538
            SP->>SP: for q in provenance_quads: tx.insert(q) — INSERT-ONLY, no DELETE/DROP/CLEAR
            SP->>SP: for q in asserted_quads: tx.insert(q)
        end
        Note over SP: ADR-2016 — GRAPH_PROVENANCE append-only holds on this path too,<br/>governed_commit funnels through commit_quads which issues only tx.insert
        alt Ok(success)
            DS-->>H: DecisionSuccess{decision_urn, replayed, quads_written, receipt, gates}
            H-->>C: 200 {success:true, decision_urn, quads_written, replayed, receipt, gates}
        else Err CONFLICT_BLOCKED_PREFIX
            H-->>C: 409 {error:conflict_blocked, blockingConflicts, preExisting, conflictReport}
        else Err IDEMPOTENCY_CONFLICT_PREFIX
            H-->>C: 409 {error:idempotency_conflict, message}
        else Err ENVELOPE_REJECTED_PREFIX
            H-->>C: 403 {error:envelope_rejected, message}
        else Err other
            H-->>C: 500 "Decision write failed"
        end
    end
    C->>H: GET /decisions/{urn}/trace?direction&max_depth (anon, no RequireAuth)
    H->>H: max_depth = min(query.max_depth, MAX_DEPTH_CAP=64) decision_handler.rs:120 cap, :238 clamp
    loop up to max_depth SPARQL frontier expansions
        H->>H: direct_links_query(frontier, direction) — DIRECT dl:caused/dl:precedentFor only
        H->>H: store.query(sparql) — never a transitive property path
    end
    H->>H: bounded_bfs(root, max_depth, adjacency)
    H-->>C: 200 TraceResponse{derived:true, root, direction, max_depth, hops}
    Note over H: response is stamped derived:true — reachability, never a materialised<br/>or Whelk-classified transitive edge (ADR-048 Graph placement)
    Note over DS: ADR-2116 — POST /ontology-agent/propose is retired to 410 Gone (handler src/handlers/ontology_agent_handler.rs:305,<br/>route src/handlers/ontology_agent_handler.rs:481), but OntologyMutationService and its three<br/>error-prefix consts are NOT removed: decision_service.rs:408-411 imports CONFLICT_BLOCKED_PREFIX,<br/>IDEMPOTENCY_CONFLICT_PREFIX, ENVELOPE_REJECTED_PREFIX from it directly (used above)
    Note over DS: the 410 body names `vault propose` as the replacement (src/handlers/ontology_agent_handler.rs:306-319),<br/>and the doc comment names the callers still holding that URL — agentbox's ontology-propose.js,<br/>the ontology-augment and podcast-knowledge-ingest skills, the ontology-curator agent<br/>(src/handlers/ontology_agent_handler.rs:289-304)
```

The anonymous `/ontology-agent/*` reads now scrub through a per-caller deny-list (`src/handlers/ontology_agent_handler.rs:135`, routes `:468-481`), but SECURITY-profiles 0.1.6 lists what it does not filter faithfully: inferences computed over the whole store on routes outside per-view reasoning and ontology nodes stored under a slug-derived IRI the deny-list cannot match (`../project/docs/SECURITY-profiles.md:111`); the 0.1.8 per-view reasoning has since closed the stored-run reads (`../project/docs/SECURITY-profiles.md:112`). The deny-list and its residuals are drawn in VC-19.7.

## VC-05.7 shared enrichment-decide core (ADR-2006 / ADR-130 Decision 2) — three callers, one path

> **Superseded** by ET-10.2 at 57e2960 (frozen at a33927b16f6c).

```mermaid
sequenceDiagram
    autonumber
    participant AB as agentbox broker-bridge<br/>X-Agent-Key service caller
    participant OP as power-user operator<br/>via broker_inbox_handler scope
    participant GB as git-bridge write-back<br/>agentbox management-api
    participant D as decide / decide_as_operator<br/>src/handlers/enrichment_proposals_handler.rs:438<br/>decide_as_operator :468
    participant WB as ingest_writeback_handler::writeback<br/>src/handlers/ingest_writeback_handler.rs:75
    participant AD as apply_decision (shared core)<br/>enrichment_proposals_handler.rs:546
    participant OK as DecisionOrchestrator<br/>src/domain/broker/broker_decision.rs (ADR-130 Decision 2 kernel)
    participant OX as OntologyRepository::append_derived_summary
    participant FR as AcspClient::publish<br/>src/services/acsp/mod.rs kind 31403
    Note over AB,GB: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime

    AB->>D: POST /api/enrichment-proposals/{id}/decide (X-Agent-Key)
    D->>D: require_agent_key :141 — header must equal VISIONCLAW_AGENT_KEY (env read :147, ADR-2093)
    alt key invalid/missing
        D-->>AB: 401 {success:false, error:"Invalid or missing X-Agent-Key header"}
    end
    OP->>D: POST /api/broker/cases/{id}/decide (decide_as_operator, power_user() scope)
    D->>D: if body has no broker_pubkey and user.pubkey is canonical hex -> attribute to operator (HITL)
    GB->>WB: POST /api/ingest/writeback {decision:{caseId,decision,...}} (no X-Agent-Key required, GOV-4)
    WB->>AD: apply_decision(case_id, BrokerDecisionRequest, state, client_coordinator)
    D->>AD: apply_decision(case_id, body, state, client_coordinator) (both agent + operator routes)
    rect rgb(225,245,225)
    Note over AD: single decision core — validate, gate, mint provenance, persist, write-back, broadcast, project
    AD->>AD: forum_gate(state.acsp_client.is_some()) :554, rule forum_gate_refusal :504
    alt production profile (release artefact, or APP_ENV/NODE_ENV production, enrichment_proposals_handler.rs:491), no forum client, ALLOW_DECIDE_WITHOUT_FORUM unset (:485)
        AD-->>D: 503 {code:"forum_not_configured"} (enrichment_proposals_handler.rs:533-537), before anything is minted or persisted
    end
    AD->>AD: record_decision(case_id, req) :557 — trim outcome, classify(outcome)
    alt empty case_id or empty outcome
        AD-->>D: Err "empty case id"/"empty decision outcome" -> 400
    end
    AD->>AD: existing = repo.get(case_id) read ONCE :572 — supplies both the new-case round trip and the tier
    AD->>AD: declared_tier_of(proposal_json) :383, then gate_tier(declared, body.effective_tier) :396 (call :586), then check_rationale(tier, outcome, reasoning) :410
    alt tier is high or critical, outcome is a human verdict, rationale under 20 trimmed chars
        AD-->>D: 422 RationaleRejection{code:"rationale_required", tier, min_chars, received_chars} :594
    end
    Note over AD: ADR-2110 FR2.2 (EXP-AC-002) — the case queue's client-side gate is a courtesy,<br/>so the SAME rule runs here on the one shared core both routes funnel through, BEFORE<br/>anything is minted or persisted. check_rationale is a predicate, never a transformer:<br/>it refuses and names what is missing, it never authors the rationale, because a<br/>server-written rationale is the fabricated judgement DDD invariant 1 forbids :406-410
    Note over AD: INVARIANT — MIN_RATIONALE_CHARS :334 and the client's MIN_RATIONALE_CHARS in<br/>brokerCaseQueue.ts are one rule enforced in two places, not two rules :324-326
    Note over AD: ER-7 landed - gate_tier takes the STRICTER of the tier recorded on the case and the forum effective_tier the bridge forwards<br/>(request field :70, gate_tier :396-406, broker-bridge.js:488-497), so a forwarded tier can only tighten the gate<br/>A case with no row and no forwarded tier still carries no tier and the gate does not fire
    Note over AD: DRIFT: the scope comment at enrichment_proposals_handler.rs:322-328 still says effective_tier has not landed<br/>while the request field and gate_tier at enrichment_proposals_handler.rs:70 and :396 read it
    AD->>AD: attribution — 64-hex broker_pubkey -> did_nostr+kg URN, else unattributed
    AD->>AD: activity_urn = uri::execution(content-addressed over case_id,outcome,pubkey) — idempotent
    opt repo.get(case_id) is None
        AD->>AD: is_new_case=true, create pending StoredProposal stub
    end
    AD->>AD: repo.record_decision(StoredDecision) :639 — atomic INSERT decision + UPDATE proposal.status
    Note over AD: ADR-2006 — REST decisions carry decision_event_id:None (:636, in the<br/>StoredDecision built at :621-638) — no signed kind-31403 correlation is stored
    alt persist Err
        AD-->>D: 500 "failed to persist decision: {e}"
    end
    alt writeback_triggered AND attributed
        AD->>OX: append_derived_summary(owner_did, activity_urn, summary_triples_for(record))
        alt Ok
            AD->>AD: repo.mark_writeback_committed(case_id, activity_urn, now_ms)
        else Err
            AD->>AD: writeback_committed=false, warn DEGRADED
        end
    end
    AD->>D: BroadcastMessage{enrichment_decision} to client_coordinator (all WS clients)
    AD->>OK: derive_kernel_decision — DecisionOrchestrator::decide(case, activity_urn, outcome, broker, reasoning)
    alt kernel invariant note (e.g. no-self-review)
        OK-->>AD: Err(e) -> degrade to raw outcome string, warn (record-don't-reject)
    else Ok(report)
        OK-->>AD: kernel_action, share_plan
    end
    opt is_new_case
        AD->>AD: broker_events::broadcast_new_case(client_coordinator, case_id, case_id, knowledge_enrichment)
    end
    AD->>AD: broker_events::broadcast_case_decided(client_coordinator, case_id, activity_urn, kernel_action, share_plan)
    alt state.acsp_client Some
        AD->>FR: publish(build_action_response(case_id, kernel_action, reasoning)) kind 31403
        alt Ok(event_id)
            FR-->>AD: forum_projection="published"
        else Err
            FR-->>AD: forum_projection="failed" (DEGRADED, warn)
        end
    else None configured
        AD->>AD: forum_projection="skipped" (DEGRADED — needs FORUM_RELAY_URL and a panel key via acsp key_file)
    end
    AD->>AD: state.liveness_harness.observe(CANARY_REC2_CASE, evidence) — REC-2 canary, real traffic only
    end
    AD-->>D: DecideResponse{success:true, decision, attributed, writeback_triggered, writeback_committed, activity_urn, proposal_urn}
    D-->>AB: 200 DecideResponse
    D-->>OP: 200 DecideResponse
    AD-->>WB: 200 DecideResponse
```

**Tension (X-Agent-Key callers behind the RbacGate):** both service routes in this panel sit inside the `/api` scope (`src/main.rs:1144`, `:1155`, decide mounted `:1247`, write-back `:1258`), so the RbacGate runs before either handler. A POST there needs `WriteGraph` (`src/middleware/rbac_gate.rs:179-189`), resolved through `verify_access`, which knows only the dev bypasses, NIP-98 and the legacy `X-Nostr-Pubkey`/`X-Nostr-Token` pair (`src/utils/auth.rs:280-287`, `:328-334`, `:418-442`). The agentbox bridge sends `X-Agent-Key` and no `Authorization` header (`../project/agentbox/management-api/routes/broker-bridge.js:105-115`, decide call `:576-579`), and the git-bridge write-back sends no credential at all (`src/handlers/ingest_writeback_handler.rs:19-23`). In a release build with the gate enforcing, both are refused with 401 before `require_agent_key` or `apply_decision` runs. The production Compose service requires `VISIONCLAW_AGENT_KEY` (`docker-compose.unified.yml:300`) for exactly these callers, while the dev service now defaults `VISIONCLAW_DEV_MODE` to 0 (`docker-compose.unified.yml:126`, reversed by the 2026-11-15 estate review), so the gap shows in development too unless an operator sets it to 1, whose full bypass grants every request (`src/utils/auth.rs:280-287`) and hides it. Source tracing only; not exercised against a release build. Close it by allowlisting the two service routes in the gate and keeping their handler checks, or by giving the bridge a NIP-98 signer.

**Open:** how a decision is attributed on these routes is being changed; [ET-10.2](../estate-today/10-visionclaw-decisions.md) draws the rule on the review branch.

## VC-05.8 `broker_inbox_handler` — dedicated privileged read scope (WS-12)
```mermaid
sequenceDiagram
    autonumber
    participant C as agentbox broker-bridge<br/>management-api/routes/broker-bridge.js
    participant SC as scope /broker<br/>src/handlers/broker_inbox_handler.rs:261 wrap RequireAuth::power_user() :262
    participant H as broker_inbox_handler<br/>inbox :228, case_by_id :241
    participant ST as enrichment_proposals_handler::store<br/>same durable store as WS-9, no second store
    Note over C: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime

    Note over SC: doc comment :254-258 — "Mounted as a dedicated web::scope(broker) so the<br/>privileged RequireAuth::power_user() middleware wraps exactly these read routes<br/>and nothing else, mirroring the isolated privileged scope at ontology_handler.rs lines 913-918"
    Note over SC: DOC-DRIFT — that cross-reference is itself stale: WS-0 removed ontology_handler.rs<br/>own web::scope entirely (ontology_handler.rs:1367-1377), re-using its handlers from the single<br/>canonical scope in api_handler::ontology::config instead, see VC-20. No isolated privileged<br/>scope exists there any more — /broker is the odd one out now, not a mirror of it.
    C->>SC: GET /api/broker/inbox (the bridge sends X-Agent-Key only, broker-bridge.js:345, :105-115)
    SC->>SC: RequireAuth::power_user()
    alt not power user
        SC-->>C: 401/403 deny
    else Ok
        SC->>H: inbox() :263
        H->>ST: store::all()
        ST-->>H: Vec~EnrichmentProposal~
        H->>H: assemble_inbox (broker_inbox_handler.rs:197) projects each into BrokerCase{id,category:"knowledge_enrichment",status,metadata}
        opt VISIONCLAW_JEV_PROPOSAL_TRIAGE=1 (Jev option: library default off, the Compose master flag docker-compose.unified.yml:24 turns it on, but this item is local-only, and with ALLOW_CLOUD default 0 at :25 and BACKEND_LOCAL default 0 at :11 it resolves no endpoint and takes the fallback unless an operator declares the backend local (crates/visionclaw-jev/src/config.rs:316-318, :340-341) or sets an explicit VISIONCLAW_JEV_ENDPOINT, which is returned before the local-only check (config.rs:321-339) - see the tension below, VisionClaw ADR-2148, accepted / complete / live - see VC-24.13)
            H->>H: pending and claimed cases may gain an advisory jev annotation and be reordered by triage priority within annotated slots (broker_inbox_handler.rs:197-219, jev field broker_inbox_handler.rs:80)
        end
        Note over H: INVARIANT: the Jev triage is advisory, decide routes and signed decisions never read it, broker_inbox_handler.rs:80
        H-->>C: 200 {cases:[BrokerCase], total} — the bridge re-shapes it as total plus filtered_total (broker-bridge.js:385-386)
    end
    C->>SC: GET /api/broker/cases/{id} (bridge route broker-bridge.js:394)
    SC->>H: case_by_id(id) :241
    H->>ST: store::get(id)
    alt Some(p)
        ST-->>C: 200 BrokerCase::from(&p)
    else None
        ST-->>C: 404 {error:"not-found", message:"no broker case with id {id}"}
    end
    C->>SC: POST /api/broker/cases/{id}/decide (the bridge route broker-bridge.js:435 instead proxies its decision to /api/enrichment-proposals/{id}/decide at broker-bridge.js:576)
    SC->>H: delegates to enrichment_proposals_handler::decide_as_operator (see VC-05.7)
    Note over H: REC-2 / D3 (PRD-023 WP-4) — power-user-gated by the surrounding scope,<br/>funnels through the SAME decision core as the agentbox X-Agent-Key route
    Note over SC: RequireAuth::power_user() delegates to verify_access (src/middleware/auth.rs:158-160), which has no X-Agent-Key path<br/>(src/utils/auth.rs:328-334, :418-442), so a bridge request carrying only X-Agent-Key is refused here even when public reads are on
```

**Tension (an explicit endpoint skips the local-only gate):** `resolve` returns an explicit `VISIONCLAW_JEV_ENDPOINT` at step 1 (`crates/visionclaw-jev/src/config.rs:321-339`), before the local-only check at `:340-342`, so a local-only item such as ProposalTriage (`config.rs:155-160`) uses that endpoint whether or not it is local and whether or not `ALLOW_CLOUD` or a local declaration is set. The Compose header advertises exactly this per-service `<PREFIX>_JEV_ENDPOINT` override in `.env` (`docker-compose.unified.yml:6`), which both services load (`docker-compose.unified.yml:90-91`, `:276-277`). Private proposal content can therefore reach a cloud backend with no local declaration, against the 2026-11-16 ruling that local-only items stay off cloud by default (`docker-compose.unified.yml:19-23`). Source tracing only. Close it by applying the `declared_local` test to the explicit endpoint too, or by documenting the explicit endpoint as an operator acceptance alongside `ALLOW_CLOUD`.

**Drift:** the module doc and the scope comment in `broker_inbox_handler.rs` say the bridge "authenticates through the same middleware via its `X-Agent-Key` service credential" (`src/handlers/broker_inbox_handler.rs:27-33`, `:257-258`). `RequireAuth` delegates to `verify_access` (`src/middleware/auth.rs:158-160`), which has no `X-Agent-Key` path (`src/utils/auth.rs:260-264`, `:328-334`, `:418-442`), and the bridge sends only that header (`../project/agentbox/management-api/routes/broker-bridge.js:105-115`, inbox call `:345`). Outside the dev bypass, the bridge's inbox and case reads are refused with 401. Source tracing only. Close it by accepting the service credential in `RequireAuth` for this scope, or by correcting the comments and giving the bridge a NIP-98 identity.

## VC-05.9 `briefing_handler` — brief submit / debrief, Management API bridge

> **Superseded** by ET-11.3 at 57e2960 (frozen at a33927b16f6c).

```mermaid
sequenceDiagram
    autonumber
    participant C as Client (voice/UI)
    participant H as briefing_handler<br/>src/handlers/briefing_handler.rs:118 scope /briefs
    participant BS as BriefingService<br/>src/services/briefing_service.rs:11 submit_brief :24, request_debrief :80
    participant MA as ManagementApiClient<br/>src/services/management_api_client.rs
    participant NB as NostrBeadPublisher<br/>src/services/nostr_bead_publisher.rs (optional)
    Note over MA: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime

    rect rgb(225,225,245)
    Note over H,MA: process boundary — Management API runs in the agentbox agent container
    C->>H: POST "" {briefing:BriefingRequest, user_context} :119 -> submit_brief :22
    H->>BS: submit_brief(request, user_context) :34
    BS->>MA: create_brief(content, roles, user_context, version?, brief_type?, slug?) :37
    alt Err
        MA-->>C: 502 BadGateway {error:"Brief submission failed", message}
    else Ok(brief_result)
        MA-->>BS: {brief_id, brief_path, bead_id}
        BS->>MA: execute_brief(brief_id, brief_path, roles, user_context, bead_id) :55
        alt Err
            MA-->>C: 502 BadGateway "Failed to execute brief"
        else Ok(role_tasks)
            MA-->>BS: Vec~RoleTask~ (spawned role agents)
            BS-->>H: BriefingResponse{brief_id,brief_path,bead_id,role_tasks}
            H-->>C: 201 Created BriefingResponse
        end
    end
    end
    C->>H: POST /{brief_id}/debrief {user_context,role_tasks} :120 -> request_debrief :54
    H->>H: bead_id = first role_task.bead_id or brief_id :69-74
    H->>BS: request_debrief(brief_id, role_tasks, user_context) :77
    BS->>MA: create_debrief(brief_id, role_tasks, user_context) :93
    alt Err
        MA-->>C: 502 BadGateway "Debrief creation failed"
    else Ok(debrief_path)
        opt nostr_publisher configured
            H->>NB: tokio::spawn publish_bead_complete(bead_id, brief_id, user_pubkey, debrief_path) :88-97
            Note over NB: fire-and-forget — does not affect the HTTP response
        end
        H-->>C: 201 Created {brief_id, debrief_path}
    end
```

**Tension:** neither briefing handler takes an authenticated identity: `submit_brief` and `request_debrief` read `user_context` from the request body (`src/handlers/briefing_handler.rs:22-27`, `:54-61`), and the debrief's bead event is published with `user_context.pubkey` as the user (`src/handlers/briefing_handler.rs:86-95`). The `/api` RbacGate does require a `WriteGraph` caller for these POSTs (`src/middleware/rbac_gate.rs:179-189`), but nothing ties the body's pubkey to that caller, so any authenticated writer can file a brief or publish a bead completion in another user's name. Source tracing only. Close it by taking the pubkey from the request's authenticated user, as `nostr_handler::caller_pubkey` does (`src/handlers/nostr_handler.rs:362-370`).

**Debt:** the Management API client still defaults to the retired Agentbox host. With `MANAGEMENT_API_HOST` unset, both clients are built for `agentic-workstation:9090` (`src/main.rs:726-733` for the briefing service, `src/app_state.rs:1188-1197` for the task orchestrator), a service that no longer exists now that Agentbox is retired, so `create_brief` errors and the briefing routes answer 502. Source tracing only. Close it by pointing the default at the Stratum equivalent, or by refusing to start the briefing routes without an explicit host.

## VC-05.10 `insight_loop_handler` — REC-10 Mesh Velocity trace reads
```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant H as insight_loop_handler<br/>src/handlers/insight_loop_handler.rs:91 scope /insight-loop
    participant IL as insight_loop::summarise / build_trace<br/>src/services/insight_loop.rs:209 / :103
    participant DB as sqlite_enrichment_repository<br/>loop_traces(limit) / loop_trace_for(case_id)
    participant LH as liveness_harness.observe<br/>CANARY_REC10_LOOP

    Note over H: assembled from the governed write-back queue's persisted stage timestamps —<br/>propose/queued (proposal row), broker_decision/merged_enrichment (decision row).<br/>amplification stage is labelled "planned" (v1 scope, insight_loop_handler.rs:9-13)
    C->>H: GET /trace?limit= :92 -> traces :53
    H->>H: limit = query.limit.unwrap_or(DEFAULT_LIMIT=100).clamp(1,MAX_LIMIT=1000)
    H->>DB: loop_traces(limit)
    alt Err
        DB-->>C: 500 {error:"loop-trace read failed: {e}"}
    else Ok(rows)
        H->>IL: summarise(rows)
        IL-->>H: InsightLoopSummary{traces, mesh_velocity aggregate}
        opt any trace loop_closed AND monotonic
            H->>LH: observe(CANARY_REC10_LOOP, evidence) — REC-10, observed live traffic only
        end
        H-->>C: 200 InsightLoopSummary
    end
    C->>H: GET /trace/{case_id} :93 -> trace_by_case :68
    H->>DB: loop_trace_for(case_id)
    alt Ok(Some(row))
        H->>IL: build_trace(row)
        IL-->>H: InsightLoopTrace
        opt loop_closed AND monotonic
            H->>LH: observe(CANARY_REC10_LOOP, evidence)
        end
        H-->>C: 200 InsightLoopTrace
    else Ok(None)
        H-->>C: 404 {error:"not-found", message:"no insight-loop trace for case {id}"}
    else Err
        H-->>C: 500 {error:"loop-trace read failed: {e}"}
    end
```

## VC-05.12 `mcp_relay_handler` — `/ws/mcp-relay` bidirectional bridge to the orchestrator
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as mcp_relay_handler<br/>src/handlers/mcp_relay_handler.rs:438 (route src/main.rs:1133)
    participant A as MCPRelayActor<br/>src/handlers/mcp_relay_handler.rs:39
    participant O as orchestrator WS<br/>ORCHESTRATOR_WS_URL env mcp_relay_handler.rs:78 in connect_to_orchestrator :77

    C->>H: GET /ws/mcp-relay (Authorization: Bearer)
    H->>H: header_token = Authorization Bearer :475-480 — ADR-2058/ADR-2090 comment :469-474
    Note over H: ADR-2058 — the ?token= query carrier is compiled out of release: it survives<br/>only under cfg(debug_assertions, feature dev-auth) :482-494, and a release build that<br/>sees token= logs a SECURITY warning and ignores it :496-505
    alt no token at all
        H-->>C: 401 {error:"Authentication required"} :507-509 (unauthorised closure :459-467)
    else app_state.nostr_service is None
        H-->>C: 401 fail-closed — no session store to validate against :513-516
    else token does not name a live session
        H->>H: nostr_service.get_session(token).await.is_none() :518
        H-->>C: 401 "token does not name a live, unexpired session" :519
    else Ok — live, unexpired session
        Note over H: ADR-2090 (:445-452) — this upgrade previously accepted ANY non-empty string<br/>(presence-only). It now resolves the token through NostrService::get_session, which<br/>per ADR-2044 also enforces the AUTH_TOKEN_EXPIRY window. The old DOC-DRIFT is CLOSED.
        H->>A: ws::start(MCPRelayActor::new(), req, stream) :523
        A->>A: connect_to_orchestrator — CircuitBreaker::execute, connect_async(url), timeout=connect_timeout
        alt Ok(ws_stream)
            A->>O: split into tx/rx, do_send(SetOrchestratorTx(tx))
            A->>A: health_manager.check_service_now("orchestrator")
            A->>C: {type:orchestrator_connected} — the in-band text connected is mapped by Handler~OrchestratorText~ (mcp_relay_handler.rs:265-273)
            par client -> orchestrator
                C->>A: ws::Message::Text(json)
                alt json.type == "ping"
                    A-->>C: {type:pong, timestamp}
                else orchestrator_tx set AND healthy
                    A->>O: tokio::time::timeout(5s, tx.send(Text))
                    alt timeout or Err
                        A->>A: health_manager.check_service_now (mark degraded)
                    end
                else unhealthy
                    A-->>C: {type:error, message:"Orchestrator unhealthy"}
                else not connected
                    A-->>C: {type:error, message:"Orchestrator not connected"}
                end
                C->>A: ws::Message::Binary(bin)
                A->>O: tokio::time::timeout(5s, tx.send(Binary)) (same health/degrade branches)
            and orchestrator -> client
                O->>A: TungsteniteMessage::Text/Binary via rx.next()
                A->>A: do_send(OrchestratorText/OrchestratorBinary)
                A->>C: ctx.text(text) / ctx.binary(bin) (Handler~OrchestratorText~ :261, Handler~OrchestratorBinary~ :285)
            end
        else Err/timeout
            A->>A: circuit_breaker records failure, sleep 5 s doubling per attempt, capped at 60 s (mcp_relay_handler.rs:186-192)
            A->>A: in-band OrchestratorText retry re-runs connect_to_orchestrator (mcp_relay_handler.rs:193, :275-277)
        end
    end
    C->>A: ws::Message::Close
    A->>A: ctx.stop()
```

**Tension:** orchestrator frames and the actor's own control signals share one message type. The reader loop forwards every orchestrator text frame as `OrchestratorText(text)` (`src/handlers/mcp_relay_handler.rs:133-136`), and the handler treats the exact strings `connected` and `retry` as control: `retry` re-runs `connect_to_orchestrator` (`src/handlers/mcp_relay_handler.rs:265-277`). An orchestrator text frame whose whole body is `retry` therefore opens a second orchestrator connection instead of reaching the client. Source tracing only. Close it with a separate control message type.

## VC-05.13 `multi_mcp_websocket_handler` — `/multi-mcp/ws` only, `/status` + `/refresh` deleted (ADR-2091), discovery wired (ADR-2091 addendum 2026-10-12)

> **Superseded** by ET-11.3 at 57e2960 (frozen at a33927b16f6c).

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as configure_multi_mcp_routes<br/>src/handlers/multi_mcp_websocket_handler.rs:867 scope /multi-mcp :869<br/>mounted inside /api, src/main.rs:1209
    participant U as multi_mcp_visualization_ws<br/>multi_mcp_websocket_handler.rs:776 upgrade guard
    participant WS as MultiMcpVisualizationWs<br/>multi_mcp_websocket_handler.rs:50 new :119, Actor::started :410
    participant DS as MultiMcpAgentDiscovery<br/>src/services/multi_mcp_agent_discovery.rs:101
    Note over DS: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime

    Note over H: Resolved - the /status and /refresh dead stubs this diagram used to<br/>document<br/>were DELETED in ac3e12dd1 under ADR-2091 (removal comment :870-875).<br/>The scope now<br/>registers exactly one route, /ws :876 - get_mcp_server_status and<br/>refresh_mcp_discovery<br/>no longer exist anywhere in src/
    C->>U: GET /api/multi-mcp/ws (Authorization: Bearer)
    Note over U: the /api RbacGate runs first: a GET passes anonymously only with RBAC_PUBLIC_READS=1, and verify_access does not accept a Bearer<br/>session token (src/utils/auth.rs:328-334, :418-442), so with public reads off this upgrade is refused before the guard below
    U->>U: header_token = Authorization Bearer :812-817 (ADR-2058/ADR-2090 comment :806-811)
    Note over U: ADR-2058 - the ?token= carrier survives only under<br/>cfg(debug_assertions, feature dev-auth) :819-831 - a release build<br/>that sees<br/>token= logs a SECURITY warning and drops it :833-842
    alt no token
        U-->>C: 401 {error:"Authentication required"} :844-846 (unauthorised closure :797-804)
    else no NostrService configured
        U-->>C: 401 fail-closed :851-853
    else get_session finds no live session
        U->>U: nostr_service.get_session(token).await.is_none() :855
        U-->>C: 401 "token does not name a live, unexpired session" :856
    else Ok
        Note over U: ADR-2090 (:783-790) - this upgrade previously accepted ANY non-empty<br/>string. It now resolves the token through NostrService::get_session,<br/>which per<br/>ADR-2044 enforces AUTH_TOKEN_EXPIRY. Same fix as /ws/mcp-relay, see<br/>VC-05.12
        U->>WS: ws::start(MultiMcpVisualizationWs::new(app_state.multi_mcp_discovery.clone())) :861
        Note over U,DS: DOC-DRIFT (Resolved 2026-10-12, project 6a1a74b8b/4f4345503) - new()<br/>used to take (app_state, None) and never touch<br/>the discovery service. It now takes the shared<br/>Arc<MultiMcpAgentDiscovery> built at boot<br/>(src/handlers/multi_mcp_websocket_handler.rs:119, AppState field<br/>src/app_state.rs:342-343, construction src/app_state.rs:1150-1152)
        WS->>WS: started :410 - start_heartbeat :413 (5s ping :159-169)
        WS->>DS: discovery.attach() :419 - subscriber count +1 SYNCHRONOUSLY (multi_mcp_agent_discovery.rs:170)
        WS->>DS: actix::spawn sync_running() :421 - idempotent, serialised by a mutex (multi_mcp_agent_discovery.rs:184-193)
        DS->>DS: sync_running calls start_discovery when the count is above zero and<br/>the loop is not running :186-189, which re-checks :298-305, bumps<br/>epoch :307 and wakes the loop :308
        Note over DS: INVARIANT: a poll loop lives only while its own epoch is current<br/>(multi_mcp_agent_discovery.rs:327) and a stop or restart<br/>bumps the epoch and notifies the sleeping loop (:441-442, :425-428),<br/>so a quick reconnect leaves exactly one loop.<br/>Mutation-checked by a_quick_reconnect_leaves_exactly_one_loop (:991)
        WS->>WS: start_health_monitor :422 - ADR-2094 one health task per connection (fn :180, comment :173-179)
        WS->>WS: last_frame_cycle = discovery.cycle_count() :426 - only a cycle completed after connect may produce a frame
        WS->>WS: run_interval 1s tick :431-437 - cycle_count() above last_frame_cycle triggers send_discovery_data :435
        WS->>WS: start_position_updates :439, then run_interval 60s recovery probe :441-463
        Note over WS: Nothing is sent at connect (comment :428-430). The first frame arrives<br/>only after a discovery cycle has completed
        loop every discovery cycle (min enabled interval, floor 250 ms)
            DS->>DS: discover enabled servers concurrently :326-403, cycles += 1 :413, epoch recheck :417
            Note over DS: DOC-DRIFT (Resolved 2026-10-12, project 6a1a74b8b/4f4345503) -<br/>initialize_default_servers :212 enables claude-flow only (:225).<br/>ruv-swarm is enabled only when RUV_SWARM_HOST or RUV_SWARM_PORT is<br/>non-empty (:242) and daa only for DAA_HOST or DAA_PORT (:259),<br/>via env_configured :134. CLAUDE_FLOW_HOST/MCP_TCP_PORT :220-224,<br/>RUV_SWARM_HOST/PORT :237-241, DAA_HOST/PORT :254-258 are now read by a<br/>CONSTRUCTED service (the earlier DIVERGENCE said the server list was<br/>dead configuration on the live path)
            DS->>DS: a failed first cycle now inserts a disconnected McpServerInfo<br/>(or_insert_with :390-402, is_connected=false :403)
        end
    end
    C->>WS: text "ping" (plain, pre-JSON) -> "pong" :486-489
    C->>WS: text {action:"configure", data:ClientConfig} :495 -> handle_client_config :311
    C->>WS: text {action:"request_discovery"} :504 -> handle_discovery_request :335
    WS->>WS: rate-limited to 1 per second :338-344
    WS->>WS: send_discovery_data :249 - has_healthy_services gate :252
    alt cached verdict says no connected server
        WS-->>C: {type:error, message:"No connected MCP servers"} :257-264
    else cached verdict usable
        WS->>DS: actix::spawn :272 get_server_statuses() :273 - re-judged on the state<br/>just read (not the verdict cached up to 30 s ago) :275-281
        alt fold_service_health false on fresh state
            WS-->>C: {type:error, message:"No connected MCP servers"} via DiscoveryFrame :282-290, handler :686-688
        else at least one server connected
            WS->>DS: get_all_agents :293, get_topology_data :294, get_discovery_stats :295
            WS-->>C: build_discovery_frame :297 (fn :357) - type discovery_data with<br/>servers, agents, topology, stats, filtered by SubscriptionFilters<br/>:366-383
            WS->>WS: DiscoverySuccess :307 -> record_success :713-722
        end
    end
    Note over WS: DOC-DRIFT (Resolved 2026-10-12, project 6a1a74b8b/4f4345503) - the<br/>earlier DIVERGENCE said this path never reached the discovery service:<br/>a fastrand 20 per-cent synthetic ConnectionRefused and a 100 ms sleep<br/>inside retry_with_backoff over CircuitBreaker::execute, then Ok,<br/>and a Handler for RequestDiscoveryData that only logged. All of that<br/>is gone. Handler for RequestDiscoveryData now calls<br/>send_discovery_data (:674-680)
    Note over WS: DOC-DRIFT (Resolved 2026-10-12, project 6a1a74b8b/4f4345503) -<br/>MONITORED_SERVICES (claude-flow, ruv-swarm, flow-nexus) and the<br/>localhost port 8080+i<br/>HealthCheckManager registration are gone. The ADR-2094 monitor (30 s<br/>interval :26, sleep :187) now reads discovery.get_server_statuses()<br/>:202,<br/>maps each server_id and is_connected :203-206, folds with<br/>fold_service_health :208 (pure, an empty result set is usable :38-40)<br/>and stores :215
    Note over WS: The cached verdict starts true (:138) and the monitor sleeps 30 s<br/>before its first verdict (:187), so on a new connection it is the<br/>fresh re-judge below (:273-281) that produces the error frame, not the<br/>cached gate
    C->>WS: text {action:"request_agents"} :507 - wrapped in catch_unwind :508
    WS->>WS: reads CircuitBreaker stats then do_send(RequestAgentUpdate) in both the Open and the other arm :515-528
    Note over WS: DEBT: request_agents never reaches the discovery service. Handler for<br/>RequestAgentUpdate only logs at debug (:669-671)<br/>and so do the RequestPerformanceUpdate (:694-699) and<br/>RequestTopologyUpdate (:705-710) handlers, though the 100 ms position<br/>tick<br/>posts RequestAgentUpdate (:153-155). ADR-2091 addendum calls this<br/>circuit-breaker path a simulation left unchanged
    C->>WS: close frame or heartbeat timeout (30 s :160-166)
    WS->>DS: stopped :466 - detach() :468, then sync_running() :470 - the decrement<br/>saturates at zero (multi_mcp_agent_discovery.rs:175-178)
    DS->>DS: stop_discovery when count is zero :437-450 - running=false, epoch bumped :441, caches cleared :446-448
    rect rgb(255,235,235)
    Note over WS,DS: Resolved (corrected in this restamp): cycles is never reset by stop_discovery<br/>(multi_mcp_agent_discovery.rs:437-450, counter :413), and new() starts<br/>last_frame_cycle at 0 (multi_mcp_websocket_handler.rs:137), but started()<br/>overwrites it with the current cycle_count() before the 1 s tick is<br/>armed (multi_mcp_websocket_handler.rs:424-426), so a reconnect after an<br/>idle gap does not push a frame from cleared caches
    Note over WS,DS: OPEN: a stale in-flight cycle can still bump cycles once after<br/>stop_discovery (multi_mcp_agent_discovery.rs:413, epoch check :417, comment :443-445),<br/>so a socket that attaches in that window may see one frame built<br/>from the stale cycle's writes
    Note over WS,DS: OPEN: no client in client/src or xr-client consumes the discovery_data<br/>frame (ADR-2091 addendum) - its shape is defined only by<br/>build_discovery_frame :357-403 and is provisional
    Note over WS,DS: OPEN: not observed against a live claude-flow hub. The ruv-swarm and<br/>daa servers have no confirmed endpoint in this estate<br/>(agentbox lists ruflo-daa as purpose unknown), so they stay disabled<br/>unless configured
    Note over WS,DS: Resolved 2026-10-12 (project 9f98e3787): discovery now resolves the<br/>claude-flow host as BotsClient does (CLAUDE_FLOW_HOST, then MCP_HOST,<br/>then multi-agent-container), so both pollers target the same host on<br/>port 9500. The helper is claude_flow_host<br/>(multi_mcp_agent_discovery.rs:143, call :220), mirroring<br/>bots_client.rs:120-122.
    Note over WS,DS: DEBT: DiscoveryStats fields total_discoveries,<br/>total_agents_discovered, servers_online and servers_offline are<br/>declared (multi_mcp_agent_discovery.rs:91, :94, :97, :98)<br/>but never written by the poll loop (only successful_discoveries :367,<br/>failed_discoveries :383 and last_discovery_time :368 are), so<br/>build_discovery_frame now derives the four values from the frame<br/>itself, total_discoveries as successful plus failed and the rest from<br/>the filtered servers and agents<br/>(multi_mcp_websocket_handler.rs:393-402), and the stored fields stay<br/>dead
    end
```

## VC-05.15 `solid_proxy_handler` — pod lifecycle, DID resolution, double-auth DIVERGENCE
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant SC as scope /solid<br/>src/handlers/solid_proxy_handler.rs:1787 configure_routes (feature solid-pod-embed), scope :1795
    participant H as solid_proxy_handler<br/>solid_proxy_handler.rs:319 handle_solid_proxy, :1339 init_pod_nip98
    participant RG as RbacGate<br/>/api scope wrap src/main.rs:1155 (scope :1144, solid mounted :1226)
    participant SD as SolidPodState::extract_user_identity<br/>solid_proxy_handler.rs:188 own NIP-98 verification

    Note over SC: env SOLID_DATA_ROOT :130, SOLID_PROXY_SECRET_KEY :133, SOLID_ALLOW_ANONYMOUS :137
    Note over SC: ADR-2067 — WITHOUT solid-pod-embed the twin configure_routes :1835 registers<br/>NOTHING (doc :1824-1833): /solid/*, /.well-known/did.json and /did/* all 404. The<br/>503-stub route tree this diagram used to show is gone, and so are the individual<br/>stub twins — each leaves a removal note (handle_solid_proxy :390, solid_health_check :1644,<br/>init_pod_nip98 :1334-1335, SolidPodState::new :180-183)
    C->>SC: GET /health :1797 -> solid_health_check :1628
    SC-->>C: 200 {status:healthy, backend:solid-pod-rs, data_root}
    C->>SC: GET /.notifications :1799-1802 -> handle_solid_notifications_ws :1602 (solid-0.1 WS protocol)
    C->>SC: POST /pods :1804 -> create_pod :1194
    C->>SC: GET /pods/check :1805 -> check_pod_exists :1252
    C->>SC: POST /pods/init :1806 -> init_pod :1293
    rect rgb(255,235,235)
    Note over C,SD: DIVERGENCE — /api/solid/pods/init-nip98 sits inside the /api scope<br/>(main.rs:1226 configure_solid_routes, under scope :1144), so it is DOUBLE-authenticated (see VC-03.15)
    C->>RG: POST /api/solid/pods/init-nip98 solid_proxy_handler.rs:1807 (Authorization: Nostr event)
    RG->>RG: RbacGate verify_access(WriteGraph) — mutating method under /api
    alt RbacGate denies
        RG-->>C: 401/403
    else Ok
        RG->>H: init_pod_nip98(req, state) solid_proxy_handler.rs:1339
        H->>SD: extract_user_identity(req) :1340 — SECOND, fully independent NIP-98 re-verification<br/>through validate_nip98_token (solid_proxy_handler.rs:225), which claims the event id again
        Note over SD: ADR-2205 — a token signed by a bound session key is refused here (solid_proxy_handler.rs:226-233),<br/>the pod acts only for the account's own signer, and pod management refuses one too (:1440-1446)
        alt SD returns None (bad/missing token, or a session-key token)
            SD-->>C: 401 {error:"NIP-98 authentication required"} :1343-1346
        else Some(identity)
            H->>H: PublicKey::from_hex(identity.pubkey).to_bech32() -> npub :1351-1369
            H->>H: ensure_pod_exists(state, npub, pubkey, pod_base_url) :1156 (call :1374)
            H-->>C: 200 {pod_url, webid:structure.profile, created, structure, npub} :1377-1383
        end
    end
    end
    C->>SC: any method /{tail:.*} :1809-1813 plus PATCH :1814-1817 -> handle_solid_proxy :319 (LDP CRUD)
    Note over H: handle_solid_proxy auth flow doc :314-317 — NIP-98 header -> WAC, else<br/>SOLID_ALLOW_ANONYMOUS -> public ACL check, else 401
    C->>SC: GET /.well-known/did.json :1820 -> handle_did_wellknown :1653
    C->>SC: GET /did/{tail:.*} :1821 -> handle_did_proxy :1691 -> solid_pod_rs::interop::did_nostr::did_nostr_document
    Note over H: full pod/LDP internals (storage backend, ACL, containers) — see VC-26
```

**Tension (the second NIP-98 check meets the single-use replay cache):** every successful NIP-98 validation claims the event id in a process-wide cache and a second claim of the same id fails with `TokenReplayed` (`src/utils/nip98.rs:164-168`, claim `:578`). For `POST /api/solid/pods/init-nip98` the RbacGate verifies the token first through `NostrService::verify_nip98_identity` (`src/utils/auth.rs:368-370`, `src/services/nostr_service.rs:811-825`), then the handler calls `extract_user_identity`, which runs `validate_nip98_token` on the same header (`src/handlers/solid_proxy_handler.rs:188`, `:225`). The second call is a replay, returns `None`, and the handler answers 401 (`src/handlers/solid_proxy_handler.rs:1340-1346`), so a genuine caller cannot initialise a pod through this route. `verify_access` already avoids the same trap for nested `RequireAuth` by reusing the identity the gate left in the request extensions (`src/utils/auth.rs:335-354`); `extract_user_identity` does not. The same applies to every `/api/solid/*` request the gate verifies (all mutations, and reads when public reads are off), which reach `handle_solid_proxy` without an identity. The `/pay` routes are not affected: they mount at the App root and verify once (`src/main.rs:1123`). A dev build with `VISIONCLAW_DEV_MODE=1` hides this, because `verify_access` returns before any NIP-98 verification (`src/utils/auth.rs:280-287`) and the gate claims no event id. Source tracing only; not exercised at runtime. Close it by having `extract_user_identity` read `get_authenticated_user` first.

## VC-05.16 `speech_socket_handler` — `/ws/speech`, ADR-2075 post-upgrade NIP-98
```mermaid
sequenceDiagram
    autonumber
    participant C as Client (browser voice / XR)
    participant H as speech_socket_handler<br/>src/handlers/speech_socket_handler.rs:989 (route src/main.rs:1132)
    participant SS as SpeechSocket actor<br/>speech_socket_handler.rs:82 struct, new() :103, Actor::started :479
    participant NS as NostrService::verify_nip98_auth<br/>src/services/nostr_service.rs

    Note over H: RESOLVED — this upgrade no longer authenticates. ADR-2075 (doc :994-1001)<br/>moved the check AFTER the upgrade because browsers cannot set WebSocket headers,<br/>so the old presence-only Bearer/?token= gate rejected the browser voice client<br/>outright. There is no 401 on this path any more
    C->>H: GET /ws/speech (no credential required at upgrade)
    H->>H: connection_url = utils::auth::nip98_request_url(req) :1002 — the NIP-98 `u` tag
    H->>H: dev_bypass_ok = dev_bypass_permitted(req) under cfg(debug_assertions, dev-auth) :1004-1005, with no cfg(not) fallback binding any more
    H->>SS: SpeechSocket::new(socket_id "speech_{uuid}", app_state, connection_url, dev_bypass_ok) :1008-1014 - the unused hybrid_manager None argument is gone and dev_bypass_ok is passed only under the same cfg :1012-1013
    H->>SS: ws::start(socket, req, stream) :1016
    alt Err
        SS-->>C: start failure logged, propagated as actix_web::Error :1021-1024
    else Ok
        SS-->>C: 101 Switching Protocols :1017-1020
    end
    SS->>SS: Actor::started :479 — start_heartbeat, then run_later(AUTH_DEADLINE) :486
    Note over SS: ADR-2075 — AUTH_DEADLINE = 30s (:22, doc :19-21). A socket still carrying<br/>pubkey:None at the deadline is told "authentication deadline exceeded" and stopped<br/>(:487-500), so an unauthenticated peer cannot hold a broadcast subscription open
    C->>SS: text {"type":"authenticate","event":"<base64 NIP-98>"} -> handle_authenticate :155
    alt VISIONCLAW_DEV_MODE full bypass (dev builds only, :165-174)
        SS-->>C: {type:authenticate_success, pubkey} :172
    else dev-session-token without DEV_AUTH_LOOPBACK
        SS-->>C: {type:authenticate_error, "dev-session-token not permitted"} :182-190
    else no `event` field
        SS-->>C: {type:authenticate_error, "authenticate requires an `event` field"} :203-210
    else event present
        SS->>NS: verify_nip98_auth("Nostr {event_b64}", connection_url, "GET", None) :221-223
        alt Ok(user)
            NS-->>SS: pubkey
            SS->>SS: self.pubkey = Some(pubkey) :236
            SS-->>C: {type:authenticate_success, pubkey} :237
        else Err or no NostrService configured
            NS-->>SS: None :226-231
            SS-->>C: {type:authenticate_error, ...} :239-246
        end
    end
    C->>SS: any other typed frame before authenticate
    SS->>SS: reject_unauthenticated :133 (gate call :631) — pubkey.is_some() short-circuits :134
    SS-->>C: {type:error, "authentication required: send {type:authenticate,...} first"} :142-149
    Note over SS: voice internals (governed-voice command dispatch, clarification turns,<br/>ElevationActor VoiceTranscript hookup) — see VC-35
```

## VC-05.17 ADR-2006 human-approval journey — handler side, two disconnected producers, one store

> **Superseded** by ET-10.2 at 57e2960 (frozen at a33927b16f6c).

```mermaid
sequenceDiagram
    autonumber
    participant V as voice/RunCycle trigger<br/>src/actors/elevation_actor.rs:1207 Handler~RunCycle~ (VC-02 internals)
    participant EA as ElevationActor/DecisionElevationActor<br/>src/actors/elevation_actor.rs:116, decision_elevation_actor.rs:128 (VC-02)
    participant FR as forum kind-31403<br/>src/services/acsp/client.rs:25 CaseDecision{event_id,created_at}
    participant DB as SqliteEnrichmentRepository::record_decision<br/>StoredDecision table — SHARED sink
    participant D as decide/decide_as_operator -> apply_decision<br/>src/handlers/enrichment_proposals_handler.rs:438 decide, :468 decide_as_operator, :546 apply_decision
    participant BI as broker_inbox_handler::inbox<br/>src/handlers/broker_inbox_handler.rs:228

    Note over V,FR: no HTTP handler (decision_handler, enrichment_proposals_handler,<br/>broker_inbox_handler or any other) sends a message to ElevationActor or DecisionElevationActor —<br/>the only mention under src/handlers is a doc comment (src/handlers/ingest_writeback_handler.rs:17)
    V->>EA: RunCycle / VoiceTranscript (actor-internal, see VC-02)
    EA->>FR: publish ActionRequest kind-31402, poll PollPrs for the signed kind-31403 reply
    Note over FR: ADR-2013 — AcspClient signs with its OWN Keys (field acsp/client.rs:70,<br/>let keys = Keys::new(secret_key) :81, publish :119, sign_with_keys :129 — mirrors nostr_bridge.rs:65)<br/>— the panel event carries the PANEL's authority, never the admin's key
    FR-->>EA: CaseDecision{case_id,action,responder_pubkey,event_id,created_at}
    EA->>EA: decision_record(&CaseDecision) :1695 — correlation on event_id when present
    EA->>DB: repo.record_decision(StoredDecision{decision_event_id:Some(event_id), decision_created_at_s:Some(...)}) :1444, :1517, :1524
    Note over EA,DB: this producer DOES retain signed-event correlation — decision_event_id is<br/>set from the signed event id (elevation_actor.rs:1750), rationale :1711-1720
    D->>DB: repo.record_decision(StoredDecision{decision_event_id:None,...}) :621-638 built, :639 written — REST path, no forum event to correlate
    Note over D,DB: DIVERGENCE — the agentbox/operator/git-bridge REST path (VC-05.7) writes<br/>decision_event_id:None every time, since it never carries a signed 31403 event
    BI->>DB: store::all() / store::get(id) — reads the SAME table both producers wrote to
    BI-->>BI: projects EITHER kind of row into the SAME BrokerCase shape, indistinguishable to the bridge
    Note over V,BI: DIVERGENCE (ADR-2006 closeout, docs/BASELINE-architecture.md:483) —<br/>"the retained domain kernel's presence does not prove integration into the elevation<br/>actor or inbox DTO. Current source review does not certify a complete human-approval journey."<br/>Verified precisely: the two producers only converge at the SQLite table, no handler route<br/>calls into either actor, and case authority/failure/restart receipts are not modelled here
```

## VC-05.18 `src/domain/broker/` verification — BrokerActor never merged (BASELINE-architecture.md:421)
```mermaid
flowchart TB
    KERNEL["src/domain/broker/ — storage-agnostic kernel (ADR-130 Decision 2)<br/>broker/mod.rs:1-43, broker_case.rs 490L, broker_decision.rs 437L, precedent_registry.rs 101L"]
    BC["BrokerCase aggregate<br/>CaseCategory, SubjectKind, ShareState (Private to Team to Mesh)"]
    BD["DecisionOrchestrator + DecisionOutcome<br/>six canonical outcomes, ShareTransitionPlan"]
    PR["PrecedentRegistry"]
    KERNEL --> BC
    KERNEL --> BD
    KERNEL --> PR
    ACSP["stateless ACSP producer<br/>src/services/acsp/mod.rs — kinds 31400-31405, AcspClient::publish"]
    ABSENT["src/actors/broker_actor.rs — VERIFIED ABSENT<br/>grep -r finds no file, no Neo4j adapter under src/adapters/ (listed: sqlite_*, oxigraph_*, actix_*)"]
    KERNEL -.->|"used by derive_kernel_decision (VC-05.7)"| CALLER["enrichment_proposals_handler::apply_decision"]
    KERNEL -.->|"used by decision_record (VC-05.17)"| CALLER2["elevation_actor.rs"]
    N1["DIVERGENCE (docs/BASELINE-architecture.md:421) — BrokerActor never merged, main uses<br/>a stateless ACSP producer + this cherry-picked storage-agnostic domain broker kernel.<br/>Confirmed against source: broker/mod.rs:11-18 states the crashbug BrokerActor + its Neo4j<br/>transport were deliberately left behind"]
    ABSENT --- N1
    ACSP --- N1
    N2["DOC-DRIFT — BASELINE-architecture.md:422 sizes the kernel at ~936 LOC, but the four files<br/>measure 1,071 lines today (490 + 437 + 101 + 43). ADR-2006 Verification (accepted) otherwise<br/>matches: src/services/acsp/mod.rs documents the producer, src/domain/broker/ holds the four<br/>listed files, broker_actor.rs and the neo4j adapters are absent"]
    KERNEL --- N2
```
