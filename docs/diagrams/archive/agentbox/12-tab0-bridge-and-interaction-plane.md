---
id: AB-12
title: tab0-bridge and the interaction plane
area: agentbox
governing:
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/agentbox/docs/GOVERNANCE-capabilities.md
adrs: [ADR-2009, ADR-2010, ADR-2011, ADR-2047, ADR-2088, ADR-2151, ADR-2153]
sources:
  - ../project/agentbox/config/tab0-bridge/server.mjs
  - ../project/agentbox/config/tab0-bridge/turn-sink.cjs
  - ../project/agentbox/config/tab0-bridge/start.sh
  - ../project/agentbox/config/tab0-bridge/deploy.sh
  - ../project/agentbox/config/tab0-bridge/package.json
  - ../project/agentbox/config/tab0-bridge/README.md
  - ../project/agentbox/management-api/lib/voice-intent.js
  - ../project/agentbox/management-api/routes/voice-intent.js
  - ../project/agentbox/management-api/lib/junkiejarvis-agent.js
  - ../project/agentbox/management-api/lib/agent-control-surface.js
  - ../project/agentbox/management-api/routes/approvals.js
  - ../project/agentbox/config/nip98-proxy/proxy.mjs
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/voice/README.md
  - ../project/agentbox/scripts/ci/check-ports-loopback.mjs
  - ../project/agentbox/docker-compose.voice.yml
  - ../project/agentbox/voice/console/Caddyfile
  - ../project/agentbox/flake.nix
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/management-api/server.js
  - ../project/agentbox/config/nostr-gateway/nostr-send.cjs
  - ../project/agentbox/config/nostr-gateway/gateway.cjs
  - ../project/agentbox/management-api/lib/zone-keys.js
  - ../project/agentbox/management-api/lib/voice-intent-jev.js
  - ../project/agentbox/management-api/lib/approval-review-jev.js
  - ../project/agentbox/config/session-plane/client.cjs
  - ../project/agentbox/scripts/session-control.cjs
  - ../project/agentbox/services/agentbox-sessions/src/api.rs
  - ../project/agentbox/services/agentbox-sessions/src/plane.rs
  - ../project/agentbox/services/agentbox-sessions/src/reconcile.rs
  - ../project/agentbox/services/agentbox-sessions/src/status.rs
  - ../project/agentbox/services/agentbox-sessions/src/pick.rs
  - ../project/agentbox/services/agentbox-sessions/src/tmux.rs
  - ../project/agentbox/services/agentbox-sessions/src/trust.rs
  - ../project/agentbox/services/agentbox-sessions/src/worktree.rs
  - ../project/agentbox/services/agentbox-sessions/README.md
  - ../project/agentbox/config/hooks/trust-seed.cjs
  - ../project/agentbox/config/tmux-autostart.sh
  - ../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md
  - ../project/agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md
verified_commit: 59b1aca1cc3541b767872ecbc161c89e65d6ebca
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (Stratum): attach and declared tabs in `crates/stratum-sessions`; Stratum diagram `docs/diagrams/workspace/03-the-session-plane.md` (WS-03). tab0-bridge and voice intent have no counterpart; speech engines moved to `dreamlab-stratum` `providers/speech`."
---

## AB-12.2 Bridge boot — reconcile, listen, coordinator resolve
```mermaid
sequenceDiagram
    autonumber
    participant Sup as Supervisor<br/>agentbox/flake.nix:3196
    participant Dep as deploy.sh<br/>agentbox/config/tab0-bridge/deploy.sh:1
    participant Node as server.mjs<br/>agentbox/config/tab0-bridge/server.mjs:46
    participant Sock as agentbox-sessions socket<br/>agentbox/config/session-plane/client.cjs:4

    Sup->>Dep: bash deploy.sh reconcile, one supervisor command line (flake.nix:3197)
    Dep->>Dep: copy server.mjs, turn-sink.cjs, start.sh, package.json via md5 compare (deploy.sh:27-35)
    opt node_modules/ws missing
        Dep->>Dep: npm install --omit=dev (deploy.sh:37-39)
    end
    Dep-->>Sup: exit 0, reconcile-only mode, no launch (deploy.sh:44-46)
    Sup->>Node: exec node server.mjs, foreground, autorestart, same command line (flake.nix:3197)
    Node->>Node: read BRIDGE_PORT, default 8971 (server.mjs:46)
    Node->>Node: read BRIDGE_TMUX_SESSION, default agentbox (server.mjs:48)
    Node->>Node: read BRIDGE_TOKEN, default empty string (server.mjs:50)
    Node->>Node: read BRIDGE_BIND, default 0.0.0.0 (server.mjs:56)
    Node->>Node: BIND_IS_LOOPBACK check, 127.0.0.1, ::1, localhost (server.mjs:57)
    alt TOKEN empty and BIND not loopback
        Node->>Node: console.error, refusing to start (server.mjs:61-66)
        Node->>Node: process.exit(1)
        Note over Node: INVARIANT — a non-loopback bind with no BRIDGE_TOKEN is refused at startup, server.mjs:61-67
    end
    Node->>Node: delete CHILD_ENV.ANTHROPIC_API_KEY, empty key poisons OAuth chain (server.mjs:76-79)
    Node->>Node: set CHILD_ENV.MAX_THINKING_TOKENS 0 and CLAUDE_CODE_DISABLE_CLAUDE_MDS 1 for lean headless turns, read BRIDGE_EFFORT default low (server.mjs:84-86)
    Node->>Node: http.createServer, WebSocketServer path /feed (server.mjs:605,689-693)
    Node->>Node: server.listen(PORT, BIND) (server.mjs:702)
    Node->>Sock: op list over the unix socket, resolveCoordinatorSession (server.mjs:138-142, client.cjs:4-24)
    alt socket answers and a session with slug tab0 is present
        Sock-->>Node: ok true, sessions array (plane.rs:421-424)
        Node->>Node: coordinatorReady = true, no session id is pinned any more (server.mjs:141)
    else socket unreachable, refused, or tab0 absent
        Sock-->>Node: error or no match
        Node->>Node: coordinatorReady = false (server.mjs:142), sends still try the socket then fall back to tmux (server.mjs:168-175)
    end
    loop every SESSION_PROBE_MS, default 30000 ms, ready or not
        Node->>Sock: op list, re-probe (server.mjs:712-713)
    end
```

## AB-12.3 Global HTTP auth gate
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant B as tab0-bridge<br/>server.mjs:605

    C->>B: HTTP request, any path (server.mjs:605-607)
    alt path is /health
        B-->>C: 200, ok true plus coordinator = coordinatorReady, no auth check (server.mjs:609-612)
    else path requires auth
        B->>B: authorised(req) (server.mjs:591)
        alt TOKEN is empty
            B->>B: return true, open gate, loopback dev only (server.mjs:592)
        else Authorization header equals Bearer TOKEN
            B->>B: return true (server.mjs:594)
        else Authorization starts with Nostr, verifyNip98Credential succeeds
            B->>B: return true, see AB-10.3 for NIP-98 verify internals (server.mjs:595,576-589)
        else query token equals TOKEN
            B->>B: return true (server.mjs:598)
        else query auth verifies as a Nostr credential
            B->>B: return true (server.mjs:599-600)
        else none of the above
            B->>B: return false (server.mjs:602)
        end
        alt authorised false
            B-->>C: 401, error unauthorised (server.mjs:615)
        else authorised true
            B->>B: dispatch to route table (server.mjs:616-675)
        end
    end
Note over B: INVARIANT — every surface except /health requires valid bearer or NIP-98 credentials when BRIDGE_TOKEN is<br/>set, including /v1/chat/completions, /v1/models, /feed, /tab0/send, /nostr/*, /turns, /tabs*,<br/>/sessions — ADR-044 finding 1, server.mjs:591-615
Note over B: the /feed WebSocket upgrade reuses this identical gate — verifyClient(info) calls<br/>authorised(info.req) (server.mjs:689-693) — but browser WS clients cannot set an Authorization<br/>header, so ?token= or ?auth= is the only carrier there (server.mjs:596-600) — on accept the<br/>connection handler sends a snapshot of the last 50 turns (server.mjs:698-700)
```

## AB-12.5 Inject into tmux window 0 — sendToTab0
```mermaid
sequenceDiagram
    autonumber
    participant Cl as Client
    participant B as tab0-bridge<br/>server.mjs:639, POST /tab0/send
    participant S as sendToTab0()<br/>server.mjs:163
    participant A as sessionSend()<br/>server.mjs:144
    participant Sock as agentbox-sessions socket<br/>api.rs:67
    participant T as tmux CLI

    Cl->>B: POST /tab0/send, body text, source (server.mjs:639-641)
    B->>S: sendToTab0(text, source) (server.mjs:641)
    S->>S: clean = strip control chars, trim (server.mjs:164)
    alt clean is empty
        S-->>B: throw Error, empty text (server.mjs:165)
    end
    S->>A: sessionSend(clean) (server.mjs:168)
    A->>Sock: client.call op send, slug COORDINATOR default tab0, text (server.mjs:146, client.cjs:4-11)
    Sock->>Sock: socket_peercred then ACL check, uid 1000 or 961 only (api.rs:70-76)
    alt slug is the external coordinator
        Sock->>T: send-keys -l text, sleep the send pause, send-keys Enter, then mark busy (plane.rs:434-437, tmux.rs:275-279), text over 8 KiB goes through a private paste buffer, tmux.rs:33, tmux.rs:121-131
        Sock-->>A: ok true (api.rs:103)
    else socket refused, unreachable or timed out
        Sock-->>A: error or transport failure (client.cjs:9,client.cjs:18,client.cjs:22)
        A-->>S: coordinatorReady = false, then rethrow (server.mjs:147-152)
    end
    alt sessionSend succeeded
        S->>S: via = session-plane (server.mjs:166)
    else sessionSend threw
        S->>S: via = tmux, console.error, session plane unreachable falling back (server.mjs:173-174)
        S->>T: tmux send-keys -t agentbox:0 -l clean (server.mjs:175)
        S->>S: await 1500 ms so the Enter is not read as part of a paste (server.mjs:178)
        S->>T: tmux send-keys -t agentbox:0 Enter (server.mjs:179)
        Note over S: FAIL-OPEN — degrade to the legacy tmux send-keys path, ADR-044 D3 (server.mjs:170-174)<br/>the daemon does the same keystrokes itself for the coordinator, with its own 400 ms default pause, and never refuses a dead pane for it (plane.rs:434-437, services/agentbox-sessions/README.md:45)<br/>nostr-gateway sendKeys keeps a scheduled, non-blocking Enter after 1500 ms, and a failed send is logged and returns false so the gateway replies that nothing was typed (config/nostr-gateway/gateway.cjs:291-298)
    end
    S->>S: pushTurn(voice-inject or nostr-inject, clean, via) (server.mjs:181)
    S-->>B: return clean text
    B-->>Cl: 200, ok true, sent clean (server.mjs:641)
```

## AB-12.6 Coordinator readiness probe and the 30 s retry
```mermaid
sequenceDiagram
    autonumber
    participant Ti as SESSION_PROBE_MS interval, default 30s<br/>server.mjs:713
    participant R as resolveCoordinatorSession()<br/>server.mjs:138
    participant Cl as client.call<br/>config/session-plane/client.cjs:4
    participant Sock as dispatch<br/>services/agentbox-sessions/src/api.rs:83

    Ti->>R: invoke on every tick, ready or not, so a daemon that dies is noticed (server.mjs:710-713)
    R->>Cl: call op list (server.mjs:140)
    Cl->>Sock: one JSON line, one JSON reply, 12 s timeout (client.cjs:4-11,client.cjs:15-19)
    alt reply not ok, transport error or timeout
        Sock-->>Cl: ok false, uid not authorised, or no socket (api.rs:74-76, client.cjs:9,client.cjs:18,client.cjs:22)
        Cl-->>R: throws
        R->>R: catch, coordinatorReady = false (server.mjs:142)
    else ok true
        Sock-->>Cl: sessions including the external coordinator, present is tmux target_alive (plane.rs:421-424)
        Cl-->>R: reply
        R->>R: coordinatorReady = a session with slug COORDINATOR is present (server.mjs:141)
    end
Note over R: INVARIANT — tab0-bridge targets exactly ONE coordinator slug (server.mjs:73,146). POST /tab0/send<br/>carries no per-request session id, so an arbitrary-session inject surface does not exist here — contrast<br/>the socket's own send, which accepts any slug but only from uid 1000 or 961 (plane.rs:432-440, api.rs:74-76)
```

**Debt (resolved 2026-10-30, in source):** `coordinatorReady` used to be cleared only inside a probe that stopped once it was true, so after the daemon died the voice prompt kept telling the controller to run `session-control.cjs`, which has no tmux fallback; the interval now probes on every tick (`config/tab0-bridge/server.mjs:710-713`), a failed send clears readiness at once (`config/tab0-bridge/server.mjs:147-152`), the prompt branches on it (`config/tab0-bridge/server.mjs:275-281`, `scripts/session-control.cjs:9-15`) and `/health` reports it (`config/tab0-bridge/server.mjs:611`).

## AB-12.7 Unmute voice loop through tab0-bridge
```mermaid
sequenceDiagram
    autonumber
    participant Mic as Browser mic, port 8444 cockpit
    participant Cad as Caddy port 8444<br/>voice/console/Caddyfile
    participant UFE as Unmute frontend port 3000
    participant UBE as Unmute backend port 80
    participant B as tab0-bridge<br/>server.mjs:619, POST /v1/chat/completions
    participant Cc as claude -p child<br/>server.mjs:191

    rect rgb(255,240,240)
    Note over Mic,UBE: trust boundary — LAN door 1, port 8444 published 0.0.0.0
    Note over Mic,Cad: TENSION resolved in the manifest's own terms — [voice].enabled is now TRUE<br/>(agentbox.toml:2319), descriptive sidecar state for /v1/system. The gate stays apply-class<br/>sidecar, so the voice compose overlay still has its own lifecycle and `agentbox up`<br/>never consults the flag (docker-compose.voice.yml:1-5) - the manifest describes the<br/>surface, the overlay governs it
    Mic->>Cad: HTTPS, mic audio via /embed and /api/* (Caddyfile handle /embed*, handle_path /api/*)
    Cad->>UFE: reverse_proxy frontend:3000 (Caddyfile handle /embed*)
    Cad->>UBE: reverse_proxy backend:80, /v1/realtime (Caddyfile handle_path /api/*)
    end
    UBE->>B: POST /v1/chat/completions, Authorization Bearer BRIDGE_TOKEN aka KYUTAI_LLM_API_KEY, stream true (server.mjs:619-622, voice/README.md:91)
    B->>B: authorised(req), global gate, see AB-12.3
    alt userText equals the silence marker or is empty
        B-->>UBE: SSE, empty content, finish_reason stop, no LLM call (server.mjs:381-394)
    else userText has content
        B->>B: pushTurn(voice-user, text), a cut over 500 chars is marked with how many chars went, never silent (server.mjs:399, server.mjs:37-45)
        B->>B: metaSystemPrompt(), recent turns, tmux windows, session-plane-or-tmux job instructions, branch on coordinatorReady (server.mjs:269-291)
        B->>B: metaAllowedTools(), Bash allowlist, tmux and session-control.cjs list and send patterns (server.mjs:331-340)
        B->>Cc: spawn claude -p --model haiku --effort BRIDGE_EFFORT --strict-mcp-config<br/>--mcp-config empty --settings disableAllHooks --disable-slash-commands --tools Bash?, stream-json (server.mjs:198-211)
        loop stream_event, content_block_delta, text_delta
            Cc-->>B: partial text chunk (server.mjs:225-232)
            B-->>UBE: SSE data chunk, delta content (server.mjs:406,423)
        end
        Cc-->>B: result event, final text or exit code (server.mjs:234-248)
        B->>B: pushTurn(voice-reply, full text), cut and marked over 1000 chars (server.mjs:432)
        B-->>UBE: SSE data DONE (server.mjs:436)
    end
    UBE-->>UFE: synthesised speech, TTS
Note over B: EXPOSURE — voice ports 8443 and 8444 are sanctioned alongside identity ingress 9096<br/>by the tuple-based publish gate (scripts/ci/check-ports-loopback.mjs:100-104). The Unmute voice loop itself reaches tab0-bridge only<br/>over the internal visionclaw_network hostname agentbox:8971, which is never host-published<br/>(docker-compose.yml:34,154-156)
Note over Cad,B: RESOLVED ADR-2047 — voice/README.md now routes /feed and /bridge/* to<br/>agentbox:9096 in both its route table and its ASCII map, naming the ADR-069 server-side<br/>BRIDGE_TOKEN credential exchange (voice/README.md:30,119-120). The remaining 8971 reference<br/>above is correct — it is this Unmute backend calling the bridge container-to-container, not a<br/>browser path through Caddy (voice/README.md:40)
Note over Cc: lean headless surface (measured 2.1.280/haiku: 38.4k-token/9.3s prefix → 6.8k/2.7s<br/>with MCP, hooks, skills and CLAUDE.md stripped) — CHILD_ENV.MAX_THINKING_TOKENS=0 and<br/>CLAUDE_CODE_DISABLE_CLAUDE_MDS=1 set once at boot, see AB-12.2 (server.mjs:84-86)
```

## AB-12.8 mgmt-api voice-intent — mandate-gated ACSP dispatch
```mermaid
sequenceDiagram
    autonumber
    participant Ca as REST caller
    participant M as management-api<br/>routes/voice-intent.js:85
    participant VI as lib/voice-intent.js<br/>parseIntent:112
    participant Ma as lib/mandate.js<br/>see AB-11.7 to AB-11.9
    participant ACS as agent-control-surface.js<br/>buildActionRequest:176
    participant D as dispatchActionRequest<br/>server.js:929

Note over Ca,M: SCOPE — this route is not reached from the tab0-bridge cockpit or the Unmute<br/>voice loop, grep confirmed no reference to voice-intent.js under config/tab0-bridge. It is an<br/>independent management-api REST surface, included because the brief named it as an entry point.
    Ca->>M: POST /v1/voice-intent, transcript, actor_did, mandate (routes/voice-intent.js:85-112)
    M->>M: verifyAgentEventRequest(request), see AB-11.14 (routes/voice-intent.js:155)
    alt speaker auth not ok
        M-->>Ca: reply auth.status, error (routes/voice-intent.js:156-158)
    end
    alt mandate missing or not an object
        M-->>Ca: 403, mandate-required (routes/voice-intent.js:164-169)
    end
    M->>Ma: recordFromSignedMandate(mandate), see AB-11.9 (routes/voice-intent.js:172)
    alt recordFromSignedMandate throws
        M-->>Ca: 403, mandate-invalid (routes/voice-intent.js:174)
    end
    M->>M: verifyMandateEvent(mandate), Schnorr verifyEvent (routes/voice-intent.js:64-71,176)
    alt signature does not verify
        M-->>Ca: 403, mandate-unverified (routes/voice-intent.js:176-181)
    end
    M->>Ma: isMandateActive(mandateRecord) (routes/voice-intent.js:182)
    alt mandate revoked or expired
        M-->>Ca: 403, mandate-inactive (routes/voice-intent.js:183-186)
    end
    opt auth.did is present
        M->>M: reconcileSourceUrn(mandateRecord.agent, auth.did), the agent-event-auth helper (routes/voice-intent.js:192)
        alt grantee does not match verified speaker
            M-->>Ca: 403, mandate-speaker-mismatch (routes/voice-intent.js:193-198)
        end
    end
    M->>Ma: normalisePubkey(actor_did), validate target principal (routes/voice-intent.js:205)
    alt actor_did invalid
        M-->>Ca: 400, actor_did-invalid (routes/voice-intent.js:206-211)
    end
    M->>VI: transcriptToAction(transcript, actorRef, duration_ms) (routes/voice-intent.js:217)
    VI->>VI: parseIntent matches RULES — link, transform, delete, update, create, query, in order (lib/voice-intent.js:52-141)
    Note over VI: unrecognised utterance falls back to a read-only query, action_type QUERY, B3 fail-safe (lib/voice-intent.js:132-141)
    VI-->>M: intent — verb, action_type, subject, object, recognised
    M->>M: interpret(intent), the Jev option, resolves null unless AGENTBOX_JEV_VOICE_INTENT=1 (routes/voice-intent.js:223-227)
    alt interpretation.clarify is set
        M-->>Ca: 422, clarification-needed, nothing dispatched (routes/voice-intent.js:228-233)
    end
    M->>ACS: buildActionRequest(panelId, priority high, category voice-intent) (agent-control-surface.js:176-196, routes/voice-intent.js:244-265)
    ACS-->>M: unsigned kind-31402 event, d-tag panelId, p-tag actorPubkey
    alt no dispatchActionRequest wired
        M-->>Ca: 503, dispatch-unavailable (routes/voice-intent.js:237-242)
    end
    M->>D: dispatchActionRequest(unsigned), see AB-11.10 for the authority gate (routes/voice-intent.js:269)
    alt dispatch throws
        M-->>Ca: 503, dispatch-failed (routes/voice-intent.js:270-276)
    end
    alt signedRequest has no id
        M-->>Ca: 503, dispatch-unsigned (routes/voice-intent.js:277-282)
    end
    D-->>M: signedRequest with id
    M->>M: emitAgentAction, beam-parity notification (routes/voice-intent.js:286-297)
    M-->>Ca: 200, dispatched true, speaker_did, actor_did, event_id, intent, dispatch, plus interpretation when the Jev option answered (routes/voice-intent.js:305-329)
    Note over M,VI: INVARIANT — the Jev option runs only after the speaker, mandate and target checks, and its sole power<br/>over the outcome is to abstain: it never picks a verb, subject or target, never signs or dispatches<br/>(routes/voice-intent.js:223-226, lib/voice-intent-jev.js:17-23). It is local-only only when<br/>AGENTBOX_JEV_VOICE_LOCAL_ONLY=1 (default 0 in code, projected 1 because the manifest lists voice_intent<br/>in [system_one].local_only, agentbox.toml:927, live with the new image) and fails to null,<br/>so a miss leaves the route behaving as before (lib/voice-intent-jev.js:25-28)
Note over ACS: SCOPE — agent-control-surface.js mints unsigned NIP-33 events (kinds 31400-31405)<br/>consumed by the EXTERNAL nostr-rust-forum forum-client's GovernancePage, which<br/>dreamlab-ai-website shallow-clones at build time (agent-control-surface.js:4-19) — it is not an<br/>agentbox-native operator dashboard. PANEL_SCHEMAS, LAYOUT_HINTS and ACTION_PRIORITIES are frozen<br/>module constants (agent-control-surface.js:43,46,48) — publishPanelEvent is a thin delegate over<br/>an ALREADY-CONNECTED NostrBridge, no in-request relay I/O (agent-control-surface.js:238)
```

## AB-12.9 Inline NIP-98 approval decision
```mermaid
sequenceDiagram
    autonumber
    participant Op as Operator, port 8444 cockpit
    participant Cad as Caddy port 8444
    participant Pr as nip98-proxy port 9096<br/>see AB-10.1
    participant M as management-api<br/>routes/approvals.js:55
    participant Az as lib/authz.js<br/>isApprover
    participant Cs as authority consumer<br/>signAndPublishDecision

Op->>Cad: GET /approvals/*, NIP-98 kind-27235 via window.nostr, or<br/>break-glass bearer (Caddyfile handle /approvals/*,<br/>voice/README.md:99-106)
Cad->>Pr: reverse_proxy agentbox:9096, Authorization forwarded<br/>(Caddyfile handle /approvals/*)
    Pr->>Pr: verify NIP-98 or session cookie, see AB-10.3, AB-10.8
    Note over Pr: ADR-2210 - while the proxy boot config is pending, or the signed key is off a non-empty allowlist, the door refuses it with reason pubkey_not_allowed, 401 or 302<br/>and the cockpit reaches nothing - fail closed. See AB-10.2 (proxy.mjs:183-185, proxy.mjs:610-611)
Pr->>M: GET /v1/approvals, strip prefix, route table<br/>(routes/approvals.js:55)
    alt authority consumer not wired
M-->>Op: 200, approvals empty, wired false, note<br/>(routes/approvals.js:88-90)
    end
    M->>M: annotateApprovals(c.listPending()), Jev option adds an advisory review_aid only when AGENTBOX_JEV_APPROVAL_REVIEW=1 (routes/approvals.js:47,91-94)
    Note over M: INVARIANT — the review aid never reorders or hides a request and the decide route does not consult it<br/>(routes/approvals.js:91-93, lib/approval-review-jev.js:16-18), local-only only when AGENTBOX_JEV_APPROVAL_LOCAL_ONLY=1, default 0 in code (lib/approval-review-jev.js:20-24),<br/>projected 1 at boot because the manifest lists approval_review in [system_one].local_only (agentbox.toml:928)
M-->>Op: 200, approvals array, count, wired true<br/>(routes/approvals.js:95)
Op->>Op: operator reviews the list, signs a kind-27235 NIP-98 header via<br/>window.nostr for the decide POST
Op->>Cad: POST /approvals/:id/decide, body outcome or decision,<br/>reasoning
    Cad->>Pr: reverse_proxy agentbox:9096, Authorization forwarded
    Pr->>M: POST /v1/approvals/:id/decide (routes/approvals.js:99)
    alt request.auth.mode is not nip98
        M-->>Op: 401, nip98_required (routes/approvals.js:139-144)
    end
M->>Az: isApprover(request.auth.pubkey, manifest)<br/>(routes/approvals.js:150)
    alt pubkey not on the approval allowlist
        M-->>Op: 403, forbidden_not_approver (routes/approvals.js:155-159)
    end
    alt authority consumer unwired
        M-->>Op: 503, authority_consumer_unwired (routes/approvals.js:162-166)
    end
    M->>Cs: isDecided(id) (routes/approvals.js:174)
    alt already decided
        Cs-->>M: true, plus prior outcome
M-->>Op: 409, already_decided, request_event_id, outcome,<br/>response_event_id (routes/approvals.js:175-182)
    end
    M->>Cs: getPending(id) (routes/approvals.js:184)
    alt no pending request with that id
        M-->>Op: 404, unknown_request (routes/approvals.js:185-189)
    end
M->>M: normalise outcome, deny maps to reject<br/>(routes/approvals.js:193-200)
M->>Cs: signAndPublishDecision(requestId, outcome, reasoning)<br/>(routes/approvals.js:205)
    Cs-->>M: signed kind-31403 event id
M-->>Op: 200, success true, request_event_id, response_event_id,<br/>outcome, decided_by (routes/approvals.js:230-236)
Note over M: INVARIANT — the decision record is ALWAYS a Schnorr-signed<br/>kind-31403 event, never an unsigned approval, ADR-043 D4.7<br/>(routes/approvals.js:16-22)
Note over M,Cs: see AB-14.x for the governance approvals pipeline<br/>internals, signAndPublishDecision and the authority gate itself — not<br/>drawn here
```

## AB-12.10 Session list — the bridge's /sessions passthrough and the retired cockpit board
```mermaid
sequenceDiagram
    autonumber
    participant Op as Operator console
    participant Cad as Caddy port 8444
    participant B as tab0-bridge<br/>server.mjs:663
    participant Cl as client.call<br/>config/session-plane/client.cjs:4
    participant Sock as Plane.status<br/>services/agentbox-sessions/src/plane.rs:394

    rect rgb(235,245,255)
    Note over Op,Cad: Part 1 — RETIRED. The cockpit session board rode GET /aoe/* through the NIP-98 proxy to the AoE daemon, see AB-10.6
    Op->>Cad: GET /aoe/*, the console has no such handle now (voice/console/Caddyfile:106-109)
    Cad-->>Op: static console site, no session board (voice/console/Caddyfile:106-109)
    end
    rect rgb(255,245,235)
    Note over B,Sock: Part 2 — tab0-bridge's own passthrough, behind the global gate, independent of any proxy path
    Op->>B: GET /sessions, Bearer BRIDGE_TOKEN or NIP-98, see AB-12.3 (server.mjs:663)
    B->>Cl: call op list (server.mjs:665)
    Cl->>Sock: one JSON line on the socket, peer uid checked first (client.cjs:4-11, api.rs:70-76)
    Sock-->>Cl: seeds, api-created sessions, then the external coordinator, sorted by slug (plane.rs:394-426)
    alt socket unreachable or refuses
        Cl-->>B: throws
        B-->>Op: 502, error session plane unreachable, detail (server.mjs:667-668)
    end
    Cl-->>B: reply with sessions
    B-->>Op: 200, sessions array, coordinator slug (server.mjs:666)
    end
```

**Residual comment drift:** the compose overlay still calls this the "AoE operator console" (`docker-compose.voice.yml:1`, `docker-compose.voice.yml:9`). The Caddy header and voice README now describe the surviving voice, transcript and governance surfaces (`voice/console/Caddyfile:5-18`, `voice/README.md:1-4`, `voice/README.md:99-106`). The README's `/approvals` and `/mgmt` table still skips the proxy hop (`voice/README.md:121-122`); the actual Caddy handles forward both through port 9096 (`voice/console/Caddyfile:54-62`).

## AB-12.11 junkiejarvis-agent.js listen, zone-key grants and reply flow
```mermaid
sequenceDiagram
    autonumber
    participant R as Nostr relay pool, via NostrBridge
    participant Ag as JunkieJarvisAgent<br/>lib/junkiejarvis-agent.js:713
    participant Llm as callLlm()<br/>lib/junkiejarvis-agent.js:444

Note over R,Ag: SCOPE — junkiejarvis-agent.js has no reference to tab0-bridge, tmux, AoE or<br/>port 8971, grep confirmed. An independent forum bot riding management-api's shared NostrBridge,<br/>included because the brief named it as an entry point.
    Ag->>R: bridge.subscribe, kinds 1059, filter p equals pubkey plus the optional zone-inbox pubkey from zoneKeys.loadInboxSk — carries gift-wrapped DMs, zone-key grants and epoch tickets (lib/junkiejarvis-agent.js:775-784)
    Ag->>R: bridge.subscribe, kinds 42, filter p equals pubkey, channel mentions (lib/junkiejarvis-agent.js:790-795)
    Ag->>Ag: _scheduleProfilePublish, setTimeout 2000 ms, then publish kind-0 profile (lib/junkiejarvis-agent.js:805)
    R-->>Ag: inbound event, kind 1059 or kind 42 (lib/junkiejarvis-agent.js:847-852)
    Ag->>Ag: _dedup(event.id), in-memory set capped at DEFAULT_DEDUP_CAP (lib/junkiejarvis-agent.js:758-767)
    alt already seen
        Ag->>Ag: drop event (lib/junkiejarvis-agent.js:850)
    end
    alt kind is 1059, gift wrap
        Ag->>Ag: signer.unwrapAny(wrap) when the signer provides one, else zoneKeys.unwrapAny(wrap, signer.skBytes), recover rumor — zoneKeys.unwrapAny authenticates the seal author, unlike nip59.unwrapEvent (lib/junkiejarvis-agent.js:867-868)
        alt rumor.kind is KIND_ZONE_KEY_GRANT (21453) or KIND_EPOCH_TICKET (kind 1014, NIP-171)
            Ag->>Ag: _handleGrant(wrap) — key material, no dedup/backlog floor, a grant sent while down is still valid (lib/junkiejarvis-agent.js:878-879,916-929)
            Ag->>Ag: signer.unwrapAny(wrap), else zoneKeys.unwrapAny(wrap, skBytes), re-opens the seal, so the sealer is known (lib/junkiejarvis-agent.js:921-923)
            Ag->>Ag: _acceptGrantWithRetry(opened, 0) — acceptGrant: a kind-21453 grant needs isAdmin(sealer), a kind-1014 ticket is validated against the one bound group pubkey with no admin check (lib/junkiejarvis-agent.js:936-940, lib/zone-keys.js:343,360,500-501)
            alt granted
                Ag->>Ag: store zone key, log zone+epoch only, never the secret
            else rejected
                Ag->>Ag: refuse, log res.error
            else retry, admin status unresolved (relay unreachable)
                Ag->>Ag: setTimeout per GRANT_RETRY_DELAYS_MS at this attempt, re-attempt, give up after the last delay
            end
            Note over Ag: never falls through to _handleDm — a grant is never treated as a DM message
        else rumor.kind is KIND_DM_RUMOR
            Ag->>Ag: _shouldIgnore(rumor.pubkey), _dedup(rumor.id), backlog floor (lib/junkiejarvis-agent.js:881-891)
            Ag->>Llm: _think(userText) calls this.llm, callLlm by default, with SYSTEM_PROMPT and the requester and request id as context (lib/junkiejarvis-agent.js:895-896,1107-1111)
            Llm-->>Ag: reply text, or null when the brain is down
            alt reply is null
                Ag->>R: one canned apology per asker per APOLOGY_COOLDOWN_MS, else silence (lib/junkiejarvis-agent.js:897-905)
            else reply
                Ag->>R: _sendDm → sendGiftWrappedDm, nip59, to the asker (lib/junkiejarvis-agent.js:907,990-1002)
            end
        end
    else kind is 42, channel message
        Ag->>Ag: _shouldIgnore(pubkey), backlog floor (lib/junkiejarvis-agent.js:1010-1011)
        alt zoneKeys.hasZkTag(tags)
            Ag->>Ag: zoneKeys.readOutcome(event, _lookupZoneKey) (lib/junkiejarvis-agent.js:1013-1014,951-952)
            alt not decrypted, key missing or wrong
                Ag->>Ag: log outcome, skip — ciphertext never reaches the LLM (lib/junkiejarvis-agent.js:1015-1022)
            else decrypted
                Ag->>Ag: sealed original present — attribute to inner author, id, tags, not the migrator (lib/junkiejarvis-agent.js:1024-1032)
            end
        end
        Ag->>Ag: isChannelMention, p-tag or at-junkiejarvis text (lib/junkiejarvis-agent.js:148,1035)
        Ag->>Llm: _think(userText, zone) calls callLlm (lib/junkiejarvis-agent.js:1043,1107-1111)
        Llm-->>Ag: reply text, or null — a null reply stays SILENT in the channel, no apology (lib/junkiejarvis-agent.js:1044-1047)
        Ag->>Ag: _replyZone(srcEvent, channelId) — zk tag first, else cached kind-40 section lookup (lib/junkiejarvis-agent.js:1077,971-987)
        Ag->>R: _sendChannelReply — e-tag root preserved, p-tag asker, zoneKeys.writePlan encrypts when the target zone is set, through signer.sealChannel when the signer has one (lib/junkiejarvis-agent.js:1048,1051-1098)
    end
    Note over Ag: inside _think, before either send — truncateReply to maxReply, default 280 chars, or at least 1000 when the member asks for detail (lib/junkiejarvis-agent.js:269,736,1154-1155)
Note over Ag,R: INVARIANT ADR-2088 — sendGiftWrappedDm is the ONE gift-wrap site in the repo<br/>(lib/junkiejarvis-agent.js:656). _sendDm delegates to it so the nightly forum-suggestions<br/>tenant, which has a bridge and a signer but no agent instance, sends through the identical<br/>envelope instead of hand-rolling a second one
Note over Ag: hasSchedulingIntent may buildCalendarEvent, kind-31923 NIP-52, on behalf of forum members (lib/junkiejarvis-agent.js:373,1135)
```

## AB-12.13 turn-sink capture
```mermaid
sequenceDiagram
    autonumber
    participant Cc as Claude Code hook, Stop or UserPromptSubmit
    participant Sk as turn-sink.cjs<br/>agentbox/config/tab0-bridge/turn-sink.cjs:1
    participant B as tab0-bridge<br/>server.mjs:623, POST /hook/turn
    participant Su as summarise()<br/>server.mjs:252
    participant Fe as WebSocket /feed clients

    Cc->>Sk: hook invocation, argv[2] equals Stop or UserPromptSubmit, JSON on stdin (turn-sink.cjs:21,48-51)
    Sk->>Sk: cwd check, payload.cwd must start with /home/devuser/workspace/project (turn-sink.cjs:55-56)
    alt cwd does not match, tab0-bridge's own headless sessions excluded
        Sk-->>Cc: finish, no post (turn-sink.cjs:56,23-26)
    end
    alt event is UserPromptSubmit
        Sk->>Sk: text = payload.prompt (turn-sink.cjs:58)
    else event is Stop
        Sk->>Sk: text = lastAssistantText(transcript_path), scan transcript backwards for the last assistant text block (turn-sink.cjs:28-44,60)
    end
    alt text is null or empty
        Sk-->>Cc: finish, no post (turn-sink.cjs:64)
    end
    Sk->>B: POST /hook/turn, body event, text cut and marked over 20000 chars, timeout 1500 ms (turn-sink.cjs:66-71, turn-sink.cjs:11-18)
    B->>B: pushTurn(kind, text cut and marked over 20000), kind from event name (server.mjs:626-627)
    B->>Fe: broadcast, type turn (server.mjs:107,111)
    alt kind is assistant and text length over 350 chars
        B->>Su: summarise(turn.text, kind), claude -p, one to three sentences (server.mjs:252-265,629)
        Su-->>B: summary text, or null on error, fail open
        B->>Fe: broadcast, type turn-update, turn with summary (server.mjs:630)
    end
    B-->>Sk: 200, ok true, id turn.id (server.mjs:633)
    Sk-->>Cc: Stop prints ok true json, UserPromptSubmit prints nothing, stdout would inject into context (turn-sink.cjs:2-3,23-26)
    Note over Sk: fail-open by design, any error still exits 0, 3000 ms safety timeout, unref'd (turn-sink.cjs:76)
    Note over B,Fe: boundary — the mobile bridge digests this same turn feed into a kind-30840 summary event, see AB-13.5, not drawn here
```

## AB-12.14 Read-only and outbound route family
```mermaid
sequenceDiagram
    autonumber
    participant Cl as Client
    participant B as tab0-bridge<br/>server.mjs:605
    participant T as tmux CLI
    participant Nf as ~/.claude/nostr-inbox files
    participant Sc as nostr-send.cjs

    Note over Cl,B: family of read-only and outbound surfaces sharing the global auth gate, see AB-12.3 — one sequence covers all members
    Cl->>B: GET /turns?n=50 (server.mjs:635-638)
    B-->>Cl: turns array, sliced to n, capped at MAX_TURNS 300 (server.mjs:636-637,58)
    Cl->>B: GET /tabs (server.mjs:660-661)
    B->>T: tmux list-windows -t agentbox -F index name active (server.mjs:123-129)
    T-->>B: window list
    B-->>Cl: tabs array
    Cl->>B: GET /tabs/:n?lines=60 (server.mjs:671-674)
    B->>T: tmux capture-pane -p -t agentbox:n -S -lines, capped at 200 (server.mjs:131-134,673)
    T-->>B: pane text, trailing whitespace stripped
    B-->>Cl: index, output
    Cl->>B: GET /nostr/status (server.mjs:643-644)
    B->>Nf: read gateway.lock pid, check pidAlive, check mirror-key.txt exists (server.mjs:454-466)
    B-->>Cl: gateway armed, stale-lock or off, mirrorKey bool, sendReady bool
    Cl->>B: GET /nostr/events?n=20 (server.mjs:646-649)
    B->>Nf: read commands.jsonl, tail n lines, capped at 100 (server.mjs:468-475,647)
    B-->>Cl: events array
    Cl->>B: POST /nostr/send, body text (server.mjs:650-659)
    alt text empty after trim, the cap being a marked cut at 20000, six numbered DMs of 3500
        B-->>Cl: 400, error empty text (server.mjs:654-655)
    end
    B->>Sc: spawn node nostr-send.cjs text, 12000 ms kill timer (server.mjs:479-488)
    Sc-->>B: exit code 0, success, or non-zero
    B->>B: pushTurn(nostr-out, clean) when ok (server.mjs:657)
    B-->>Cl: ok boolean
    Note over Sc: nostr-send.cjs is fail-open, exit 0 even on delivery failure — ok true means handed to the relay path, not delivered (server.mjs:477-478)
```

## AB-12.15 Native session plane and its lifecycle boundaries
```mermaid
flowchart TD
    MAN["Loaded manifest seeds and launch contract<br/>plane.rs:184,185"] --> REC["Reconcile stored seeds<br/>plane.rs:345"]
    REC --> DEC["Owned-pane planner: create, recreate, keep or hold<br/>reconcile.rs:65-92"]
    DEC -.->|conditional dirty check| GATE["Desired worktree only: inspect plan.dir<br/>Git errors become zero changes<br/>plane.rs:361"]
    DEC -->|create or recreate| ADOPT["Try legacy worktree adoption first<br/>foreign live session defers the start<br/>plane.rs:271-294,303"]
    ADOPT --> START["Ensure worktree, seed trust, replace pane<br/>plane.rs:304,306,309,313"]
    BACK["Three starts per hour per slug;<br/>process-local history<br/>reconcile.rs:17-18,97"] -.-> DEC
    SOCK["Unix socket: peer-credential ACL<br/>api.rs:45-49,70-76"] --> OPS["List, send, create, close, mark, reconcile<br/>api.rs:89-98"]
    OPS -->|create| ADOPT
    OPS -->|reconcile| REC
    OPS -->|send| INPUT["Send text before busy-hook write<br/>plane.rs:447,451"]
    TB["tab0-bridge send<br/>server.mjs:168"] --> SOCK
    GW["nostr-gateway create<br/>gateway.cjs:467-473"] --> SOCK
    TB -.->|send error| FALL["tmux fallback; prior submission may be unknown<br/>server.mjs:173-179"]
    PICK["Picker chooses most active client<br/>in inherited pane's session<br/>pick.rs:17,24-26"] --> TARGET["Switch selected client explicitly<br/>pick.rs:71"]
```

**What it shows.** Native `agentbox-sessions` replaces the retired Agent of Empires service. Ownership, sign-in holds and ordinary dirty-worktree holds exist, but the [lifecycle audit](../../estate-review/2026-11-01-agentbox-session-lifecycle.md) identifies narrower guarantees: the dirty gate uses the desired directory and fails open on Git errors; send can return failure after submission; and the picker chooses a client by activity rather than proving invoking-client identity. The graph's start edge describes create/recreate paths, not every listed socket operation. Adoption now preserves registered legacy worktrees and repairs their submodule back-pointers before the ordinary ensure step (`services/agentbox-sessions/src/worktree.rs:107-134`); AB-39.6 covers that path in detail.

**Why it is this way.** ADR-2153 records the replacement as accepted, partial and live. Historical provider and boundary failures remain separate from source implementation and current daemon liveness. An idle status row is not a successful round trip.

**Trust boundary.** Trust seeding visits the root and existing wrapper profile stores. Missing profile files are not created (`services/agentbox-sessions/src/trust.rs:34-43`). The old root-only comment is stale relative to `config/hooks/trust-seed.cjs:78-86`.

**Review scope.** The 15 November source review updates this topic to `e458b308`, including legacy adoption and the retired voice-board references. AB-39 details the lifecycle probes; no new live provider round trip is claimed here.

**Acceptance boundary (ADR-2151 vs manifest):** ADR-2151 records the VoiceLink edge voice slot as proposed, implementation partial, inactive (`docs/adr/ADR-2151-voicelink-edge-voice.md:5-7`), while the live manifest sets `[voicelink] enabled = true` and `record_events = true` (`agentbox.toml:2335,2342`); that path reaches the container by `voice-paned --stdio` over ssh and bypasses tab0-bridge and the Unmute loop (`agentbox.toml:2325-2329`).
