---
id: ES-04
title: did:nostr identity mesh — signing, verification, custody
area: estate
governing:
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/docs/SECURITY-profiles.md
adrs: [agentbox:ADR-2153, agentbox:ADR-2042, agentbox:ADR-2098, agentbox:ADR-2101, agentbox:ADR-2033, agentbox:ADR-2002, agentbox:ADR-2009, agentbox:ADR-2010, agentbox:ADR-2011, agentbox:ADR-2013, agentbox:ADR-2026]
sources:
  - ../project/agentbox/config/nip98-proxy/proxy.mjs
  - ../project/agentbox/config/lib/nip98-config.sh
  - ../project/agentbox/management-api/lib/pod-signer.js
  - ../project/agentbox/management-api/lib/agent-identity.js
  - ../project/agentbox/management-api/lib/agent-event-auth.js
  - ../project/agentbox/management-api/lib/action-plane.js
  - ../project/agentbox/management-api/lib/zone-keys.js
  - ../project/agentbox/management-api/adapters/index.js
  - ../project/agentbox/management-api/adapters/pods/_solid-http-base.js
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md
  - ../project/agentbox/services/agentbox-sessions/src/api.rs
  - ../project/agentbox/services/agentbox-sessions/src/boundary.rs
  - ../project/agentbox/config/custody/session-plane-acl.json
  - ../project/agentbox/mcp/servers/nostr-bridge.js
  - ../project/agentbox/config/hooks/nostr-live-mirror.cjs
  - ../project/agentbox/config/nostr-gateway/gateway.cjs
  - ../project/agentbox/flake.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/docs/SECURITY-profiles.md
  - ../project/src/utils/nip98.rs
  - ../project/src/services/nostr_service.rs
  - ../project/src/services/nostr_identity_verifier.rs
  - ../project/src/services/nostr_bridge.rs
  - ../project/src/services/management_api_client.rs
  - ../project/src/settings/auth_extractor.rs
  - ../project/client/src/services/nostrAuthService.ts
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/src/services/acsp/key_file.rs
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/docs/IDENTITY-authority-chain.md
  - docs/diagrams/agentbox-to-stratum.md
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-gate/src/replay.rs
  - ../stratum/crates/stratum-node-core/src/request.rs
  - ../stratum/crates/stratum-controller/src/api/context.rs
  - ../stratum/crates/stratum-controller/src/federation.rs
  - ../stratum/crates/stratum-signer/src/custody.rs
  - ../stratum/crates/stratum-signer/src/server.rs
  - ../stratum/crates/stratum-signer/src/client.rs
  - ../stratum/crates/stratum-signer/src/nip44.rs
  - ../stratum/crates/stratum-signer/src/keys.rs
  - ../stratum/crates/stratum-signer/src/keystore.rs
  - ../stratum/crates/stratum-signer/src/main.rs
  - ../stratum/crates/stratum-pod-proxy/src/lib.rs
  - ../stratum/crates/stratum-pod-proxy/src/handler.rs
  - ../stratum/crates/stratum-pod-launch/src/lib.rs
  - ../stratum/docs/crates/stratum-gate.md
  - ../stratum/docs/crates/stratum-signer.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs
  - ../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/replay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/crypto.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/webauthn.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/auth.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, visionflow: b192b4d170df1405b4a8b96c80dc0786ef125f0c}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## ES-04.1 verification mesh — who signs, who verifies whom

> **Superseded** by ES-04.8 at a33927b (frozen at 59b1aca).
```mermaid
flowchart TB
    subgraph browser["Browser (untrusted)<br/>trust boundary"]
        BX["window.nostr<br/>NIP-07 extension"]
        SK["ADR-2205 bound session key, browser memory only<br/>bound once by a real NIP-07 signature, nostrAuthService.ts:373<br/>then signs each request with a session tag, nostrAuthService.ts:490-494"]
    end
    subgraph vc["VisionClaw process<br/>src/"]
        AE["AuthenticatedUser extractor<br/>src/settings/auth_extractor.rs:89"]
        NS["NostrService::verify_nip98_auth<br/>src/services/nostr_service.rs:789"]
        N98["validate_nip98_token<br/>src/utils/nip98.rs:431"]
        NIV["NostrIdentityVerifier<br/>src/services/nostr_identity_verifier.rs:34"]
        NB["NostrBridge (re-sign)<br/>src/services/nostr_bridge.rs:28"]
        MAC["ManagementApiClient<br/>src/services/management_api_client.rs:27"]
    end
    subgraph agentbox["agentbox host processes"]
        PROXY["nip98-proxy  port 9096<br/>agentbox/config/nip98-proxy/proxy.mjs:19"]
        NBB["NostrBridge.verifyNip98<br/>agentbox/mcp/servers/nostr-bridge.js:505"]
        PS["pod-signer buildPodNip98<br/>agentbox/management-api/lib/pod-signer.js:70"]
        AGID["agent-identity loadOrMint<br/>agentbox/management-api/lib/agent-identity.js:128"]
        AEA["agent-event-auth verifyAgentEventRequest<br/>agentbox/management-api/lib/agent-event-auth.js:135"]
        GW["nostr-gateway SESSION_CLIENT<br/>agentbox/config/nostr-gateway/gateway.cjs:128"]
        MGMT["management-api /mgmt/ upstream<br/>agentbox/config/nip98-proxy/proxy.mjs:324"]
    end
    subgraph sessions["agentbox-sessions (ADR-2153)<br/>unix socket only, no TCP listener"]
        SESS["daemon: socket 0660 in ab-sessions, uid from SO_PEERCRED<br/>checked against the ACL before any request is read<br/>agentbox/services/agentbox-sessions/src/api.rs:74"]
    end
    subgraph solid["EXTERNAL: solid-pod-rs<br/>default-deny pod"]
        POD["Solid pod HTTP endpoint"]
    end
    subgraph nonsign["Non-signing (VisionClaw canon)"]
        VF["VisionFlow canon<br/>read-only KG consumer"]
    end

    BX -- "NIP-07 signEvent() per request: the real-signer list, nostrAuthService.ts:214,<br/>or no bind held, nostrAuthService.ts:514" --> AE
    BX -. "binds via POST session-key<br/>nostr_service.rs:880" .-> SK
    SK -- "NIP-98 kind-27235 with session tag, resolved to the principal<br/>nostr_service.rs:837-854" --> AE
    AE -- "NIP-98 kind-27235" --> NS --> N98
    NS -- "Bearer + X-Nostr-Pubkey<br/>explicit migration flag; default off" --> AE
    NIV -. "XR presence Schnorr(nonce||ts)<br/>NOT NIP-98" .-> NB
    MAC -- "Authorization: Bearer api_key<br/>management_api_client.rs:307" --> PROXY
    PROXY -- "NIP-98 kind-27235<br/>proxy-verified" --> NBB
    PROXY -- "X-Agentbox-Pubkey<br/>injected, never trusted inbound<br/>proxy.mjs:898" --> MGMT
    DOORN["INVARIANT ADR-2210 fail closed: the door refuses every identity while its boot config is absent or unreadable,<br/>and a signed key off a non-empty allowlist, pubkey_not_allowed - proxy.mjs:183-185<br/>DEBT the previous boot allow-list is served from proxy start until the config is re-projected,<br/>and indefinitely if projection fails - agentbox/config/lib/nip98-config.sh:26-27, see AB-10.2"]
    PROXY -.- DOORN
    GW -- "op create / send as uid 961 (ab-gateway)<br/>gateway.cjs:472" --> SESS
    SESS -- "POST /v1/sessions/boundary<br/>boundary.rs:86" --> MGMT
    PS -- "NIP-98 kind-27235<br/>buildNip98Header" --> POD
    AEA -- "NIP-98 kind-27235<br/>AGENTBOX_AGENT_EVENT_AUTH=nip98" --> NBB
    AGID -. "did:nostr:&lt;hex&gt; mint<br/>consumed by" .-> PS
    NB -. "DIVERGENCE NIP-26 delegation NOT wired —<br/>nostr_bridge.rs re-signs under the BRIDGE key<br/>(service-signed, not delegation), so no request<br/>can be attributed to a user THROUGH an agent" .-> VF

    Note1["EXTERNAL: nostr-rust-forum, dreamlab-ai-website,<br/>code-as-harness sign their own events;<br/>not on disk in this repo — asserted only where cited"]
```

**Drift (resolved by agentbox 6500582, still holds at c57d9c0):** the edge from `AEA` to `NBB` is path 1 only. Path 2 of `verifyAgentEventRequest` accepts the proxy-stamped `X-Agentbox-Pubkey` without a signature (`agentbox/management-api/lib/agent-event-auth.js:192-194`). Before the fix any `MANAGEMENT_API_KEY` holder on the docker network could forge it, because management-api binds `0.0.0.0`. Now the header is honoured only from a loopback TCP peer (`peerIsProxy`, `AGENTBOX_PROXY_PEERS` overrides) in both `agent-event-auth` and `action-plane` `resolveAgentDid` (`agentbox/management-api/lib/agent-event-auth.js:98-106,117`, `agentbox/management-api/lib/action-plane.js:228-232`), so the `did:nostr` carried into agent-events and the task journal cannot be asserted from another container.

**Drift (new at agentbox c57d9c0, ADR-2164):** a third credential now reaches `verifyAgentEventRequest` ahead of both paths: a per-task action token, already checked by the global auth gate, is accepted under every policy and returns `did: null` with the task id, so a task's own agent-action posts carry no `did:nostr` at all (`agentbox/management-api/lib/agent-event-auth.js:143-145`, `agentbox/docs/INGRESS-identity.md:338-344`). The mesh above draws only the two identity-bearing paths.

**Debt:** the stamp's strength is the same-UID boundary of the agentbox container, because any process inside it reaches management-api over loopback (TODO-unified X-1; `agentbox/management-api/lib/agent-event-auth.js:36-39`).

**Drift (resolved at this stamp):** ADR-2153 is live (`decision_status: accepted`, `implementation_status: partial`, `activation_status: live`; `../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md:5-7`). Agent of Empires, its port 9095 listener, its bearer token and the proxy hop to it are gone; session control is a 0660 `ab-sessions` unix socket authorised by `SO_PEERCRED` against uids 1000 and 961 (`../project/agentbox/services/agentbox-sessions/src/api.rs:74`, `../project/agentbox/config/custody/session-plane-acl.json:8-11`), and port 9096 forwards named routes only (`../project/agentbox/docs/INGRESS-identity.md:69-71,244-247`). The 2026-10-30 close-out re-checks the running image and leaves the axes unchanged: `command -v aoe` finds nothing and nothing listens on port 9095 (`../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md:358`); `partial` stays because the all-seed acceptance gap remains open (`../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md:361`).

**Open (PROPOSED 2026-10-30, not implemented):** VisionClaw's identity-authority record now carries a Proposed room-admission section (ADR-2157, ADR-2160, ADR-2161): a `RoomAdmission` port after the presence handshake, fed by the home relay's signed NIP-29 39002 member list, and a single agentbox-held node federation key that VisionClaw never holds (`docs/IDENTITY-authority-chain.md`, section "Proposed"). Today the handshake alone admits a DID to any room, and the diagrams here describe only that shipped path.

## ES-04.3 validate_nip98_token — the fixed check order, replay claimed LAST
```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant V as validate_nip98_token<br/>src/utils/nip98.rs:431
    participant R as claim_signed_id<br/>src/utils/nip98.rs:227
    participant CACHE as REPLAY_CACHE<br/>Mutex-guarded, src/utils/nip98.rs:221

    C->>V: base64 token, expected url, expected method, body
    alt decode fails
        V-->>C: Err InvalidBase64 / InvalidUtf8 / InvalidJson
    else decoded
        V->>V: kind check
        alt kind is not 27235
            V-->>C: Err InvalidKind — utils/nip98.rs:466
        else kind ok
            V->>V: FRESHNESS — compare created_at to now
            alt age exceeds TOKEN_MAX_AGE_SECONDS 60
                V-->>C: Err TokenExpired — utils/nip98.rs:481
            else created_at is in the future
                V-->>C: Err TokenFromFuture — utils/nip98.rs:486
            else fresh
                V->>V: TAG MATCH — u tag through urls_match, utils/nip98.rs:515
                alt url differs
                    V-->>C: Err UrlMismatch{expected, actual} — utils/nip98.rs:516
                else method differs
                    V-->>C: Err MethodMismatch{expected, actual} — utils/nip98.rs:524
                else the route body binding refuses (ADR-2002)
                    V-->>C: Err PayloadHashMismatch :542, PayloadHashMissing :546 or UnexpectedPayloadHash :535 — utils/nip98.rs
                else tags match
                    V->>V: SIGNATURE verification
                    alt signature invalid
                        V-->>C: Err InvalidSignature / VerificationFailed
                    else signature valid
                        V->>R: claim_signed_id(event.id, pubkey, Instant::now())
                        Note over R,CACHE: Check-and-insert is ATOMIC under the Mutex —<br/>no TOCTOU (utils/nip98.rs:200-203). Instant is MONOTONIC, so a<br/>backward wall-clock step cannot un-spend an id (utils/nip98.rs:205-208).
                        alt a still-live entry exists
                            R-->>V: Err TokenReplayed — utils/nip98.rs:307
                            V-->>C: rejected
                        else the pubkey is at REPLAY_CACHE_MAX_PER_PUBKEY
            R-->>V: Err PubkeyAdmissionExceeded — utils/nip98.rs:259
            V-->>C: rejected, one signer cannot fill the cache
        else live set is at REPLAY_CACHE_MAX_ENTRIES
                            R-->>V: Err ReplayCacheFull
                            V-->>C: rejected, fail-closed under flood
                        else recorded
                            R-->>V: Ok
                            V-->>C: Ok Nip98ValidationResult
                        end
                    end
                end
            end
        end
    end
    Note over C,CACHE: INVARIANT — the replay CLAIM is the LAST step<br/>(utils/nip98.rs:578). It must never precede signature verification,<br/>or a forged token would burn a legitimate event id.
    Note over V,CACHE: INVARIANT — REPLAY_CACHE_TTL must stay at 2x the freshness<br/>window (utils/nip98.rs:178). A token created at now+60 stays valid<br/>until now+120, so a shorter TTL would let it replay after<br/>its entry prunes.
    Note over R,CACHE: REPLAY_CACHE_PRUNE_THRESHOLD = 4096 triggers an opportunistic<br/>O(n) sweep on insert (utils/nip98.rs:183). INVARIANT — on a FULL cache the code<br/>REFUSES new auth (ReplayCacheFull) and must NOT evict the oldest live<br/>entry — evicting would let a flooder purge a genuine still-valid id and<br/>re-enable the very replay this layer prevents (utils/nip98.rs:189-197).<br/>Bounded memory beats availability.
```

**Tension (u tag match):** `urls_match` compares hosts only when both URLs are absolute, and otherwise falls through to a path comparison that also strips an `/api` prefix (`../project/src/utils/nip98.rs:689`, `:704`, `:714`), so a token signed for a relative path binds no host. `validate_nip98_token` also keeps `RequiredWhenTagged` body binding, which tolerates a body with no payload tag (`../project/src/utils/nip98.rs:442`, `:561`); mutating routes are meant to call the bound form.

## ES-04.4 agentbox pod-signer — an agent signing a write to a Solid pod

> **Superseded** by ES-04.10 at 1cef320 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant CALLER as management-api caller
    participant B as buildPodNip98<br/>agentbox/management-api/lib/pod-signer.js:70
    participant S as signer (lazy-loaded, cached)
    participant H as buildNip98Header<br/>deps injection, pod-signer.js:92
    participant POD as Solid pod

    CALLER->>B: buildPodNip98(manifest, deps)
    alt sign_requests on (agentbox.toml:589) and no identity port selected
        B-->>CALLER: async (method, url, body) => header<br/>pod-signer.js:124
        CALLER->>H: nip98(method, url, body)
        H->>S: resolve signer (loaded lazily on first use, then cached)
        alt signer available
            S-->>H: signer
            H->>H: buildNip98Header(s, method, url, {body})<br/>pod-signer.js:127
            H-->>CALLER: Authorization header carrying the kind-27235 event
            CALLER->>POD: LDP write with the signed header
            POD-->>CALLER: 2xx
        else signer unavailable or the key will not decrypt
            S-->>H: none
            H-->>CALLER: null header
            Note over CALLER,POD: FAIL-CLOSED (ADR-2064) — with sign_requests on, the adapter<br/>carries requireSigned (adapters/index.js:74) and a null header<br/>throws SigningUnavailable before any byte is sent<br/>(_solid-http-base.js:105). No unsigned fallback exists.
            CALLER--xPOD: no request sent
        end
    else sign_requests off
        B-->>CALLER: null — pods adapter goes out unsigned, the pre-signing baseline<br/>pod-signer.js:73
    end
    Note over CALLER,POD: The signer lifecycle MIRRORS lib/elevation-publisher —<br/>owned here, loaded lazily on first use, cached. No<br/>in-request connect or disconnect. see ES-05.7
    Note over B,S: Under role_isolation, or sign_source = identity-port, the header comes<br/>from the identity port instead and no key is read (pod-signer.js:76-77)
```

**Drift (corrected at agentbox c57d9c0):** this panel used to show a degraded signer falling back to an UNSIGNED write and a boot that could keep the `did:nostr:local` placeholder. Neither holds at the pin, and neither held at 6500582 either (pod-signer.js is byte-identical between the two, and the entrypoint already aborted on a failed mint there): `buildPodNip98` returns `null` only when `sign_requests` is off (`../project/agentbox/management-api/lib/pod-signer.js:73`); when it is on, the adapter is built with `requireSigned` (`../project/agentbox/management-api/adapters/index.js:74`) and a null header throws `SigningUnavailable` (`../project/agentbox/management-api/adapters/pods/_solid-http-base.js:105`); and the entrypoint now aborts boot when the mint fails (`../project/agentbox/config/entrypoint-unified.sh:1424-1433`).

**Drift (source comment):** `agent-identity.js` still says the entrypoint's `did:nostr:local` fallback "runs unconditionally" (`../project/agentbox/management-api/lib/agent-identity.js:41-43`); the entrypoint it describes now exits 1 on a failed or inconsistent mint (`../project/agentbox/config/entrypoint-unified.sh:1424-1433`). The comment is stale, not the code.

## ES-04.5 Key custody — where every signing key actually lives

> **Superseded** by ES-04.11 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    subgraph live["Live signing keys"]
        K1["Bridge identity / unwrap key<br/>AGENTBOX_BRIDGE_SK_FILE, default /run/secrets/nostr.key<br/>legacy environment fallback REMAINS"]
        K2["Shared server publisher identity<br/>relay key list is build-projected"]
        K3["Session-plane socket ACL: no token, no key<br/>authorisation is the peer uid, 1000 devuser and 961 ab-gateway<br/>agentbox/config/custody/session-plane-acl.json:8-11"]
        K4["nip98-proxy session secret<br/>NIP98_PROXY_SESSION_SECRET or per-boot crypto.randomBytes"]
        K5["Session-mirror child key<br/>~/.claude/nostr-mirror/mirror-key.txt<br/>DERIVED, re-derivable, deleted after import"]
    end
    subgraph fixtures["NOT live keys"]
        F1["test-data-idp-accounts/ at the repo root<br/>FIXTURES ONLY — test IdP accounts, never live custody"]
    end
    subgraph boundary["Egress boundary"]
        REL["cloud Nostr relay worker<br/>dreamlab-nostr-relay.solitary-paper-764d.workers.dev<br/>EXTERNAL — this worker is dreamlab-ai-website's<br/>relay-worker, not an agentbox service. see DW-01, DW-04"]
    end

    K5 -->|"NIP-59 gift wrap, kind 1059"| REL

    D1["PARTIALLY resolved (Q15, 2026-10-03) — agentbox.toml:160 now records<br/>the separation: the operator NIP-07 signer signs the 31403 governance<br/>decisions and is NOT visionclaw-server, which signs 31402 under a<br/>different key. The earlier revision of this node cited the roster row<br/>that still marked the governance publisher key-split PENDING (ADR-040 D3)."]
    D2["DIVERGENCE — NIP98_PROXY_SESSION_SECRET defaults to<br/>crypto.randomBytes (proxy.mjs:167), so NIP-07 sessions do<br/>NOT survive a proxy restart. Intentional, but every restart<br/>forces re-authentication."]
    D3["DIVERGENCE — the ACL authorises a UID, not a process: any devuser<br/>(uid 1000) process may call the session socket, so same-user peers<br/>are not isolated. Per-process isolation is future work.<br/>session-plane-acl.json:6, api.rs:32"]
    D5["DIVERGENCE — every custodian, deployed location, rotation<br/>cadence and incident-response window in the agentbox custody<br/>register is UNCONFIRMED (proposed governing surface)."]

    K2 --> D1
    K4 --> D2
    K3 --> D3
    live --> D5
    F1 -.-> live
```

## ES-04.6 Session mirror — derive, gift-wrap, publish, fail open

> **Superseded** by ES-04.12 at 1cef320 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant T as turn end
    participant HK as nostr-live-mirror.cjs<br/>agentbox/config/hooks/nostr-live-mirror.cjs
    participant MK as mirror child key<br/>~/.claude/nostr-mirror/mirror-key.txt
    participant W as NIP-59 gift wrap
    participant REL as cloud relay worker
    participant AM as Amethyst on mobile

    T->>HK: per-turn hook fires (event = SessionStart|UserPromptSubmit|Stop|SessionEnd)
    HK->>HK: EARLY EXIT — egressDecision('live-mirror',{}) then recipientAllowlist(),<br/>checked BEFORE key derivation or stdin read<br/>nostr-live-mirror.cjs:406-415
    alt AGENTBOX_LIVE_MIRROR=0 or no valid recipient allowlist
        HK-->>T: return 0 — ~170ms/event saved vs deriving keys first
    else no recipient pubkey configured
        HK-->>T: silent no-op
    else armed
        HK->>HK: mirroredEvents() gate — default {Stop} only,<br/>widened by AGENTBOX_LIVE_MIRROR_EVENTS<br/>nostr-live-mirror.cjs:279-285
        alt event not in mirroredEvents()
            HK-->>T: bodyForEvent() returns null — skip, nostr-live-mirror.cjs:291-292
        else event mirrored
            HK->>MK: load derived mirror child key
            HK->>HK: build kind-14 DM rumor
            Note over HK: A urn:agentbox:activity reference is placed INSIDE the<br/>already gift-wrap-sealed rumor (mintActivityUrn, nostr-live-mirror.cjs:167),<br/>so the URN never appears in cleartext on the wire.
            HK->>W: seal sender identity, wrap as KIND_GIFT_WRAP 1059<br/>nostr-live-mirror.cjs:62, rumor kind 14 at :63
            W-->>HK: signed gift wrap
            HK->>REL: publish ONE pre-signed gift wrap, await the relay OK<br/>publishWrap nostr-live-mirror.cjs:333
            alt relay accepts
                REL-->>HK: ok
                REL->>AM: readable with the derived mirror child key
            else relay rejects or is unreachable
                REL--xHK: error
                HK-->>T: FAIL-OPEN — the turn is never blocked
            end
        end
    end
    Note over HK,REL: INVARIANT ADR-2026 — the ONLY network egress is the<br/>ENCRYPTED gift wrap. The relay accepts a kind-1059 iff its<br/>FIRST ["p"] recipient is whitelisted (nostr-live-mirror.cjs:19).
    Note over T,AM: Digest sibling — ONE curated kind-30840 summary at SessionEnd<br/>(nostr-live-mirror.cjs:8), via [sovereign_mesh.mobile_bridge].
    Note over HK: DOC-DRIFT agentbox/docs/SECURITY-profiles.md:11 still asserts the live<br/>hook composes UNREDACTED text —<br/>SECURITY-profiles.md:68-69 and the code<br/>(redactForEgress before compose, nostr-live-mirror.cjs:456) say this<br/>closed 2026-09-05 on both paths. Doc line 11 is stale prose, not code.
```

Encrypted forum zones (ADR-2016, INGRESS-identity.md item 10): zone-key grants (rumor kind 21453) and signed NIP-171 epoch tickets (kind 1014, `../project/agentbox/management-api/lib/zone-keys.js:54-56`, `../project/agentbox/docs/INGRESS-identity.md:295-299`), gating and
admin-relay retry live in AB-12.11 and AB-13.5 (`zone-keys.js`, `../project/agentbox/config/nostr-gateway/gateway.cjs:725`), not here.

The 2026-09-07 source closeout makes opaque session issuance, lookup and refresh
conditional on `VISIONCLAW_LEGACY_SESSIONS=1/true`, default off. Browser REST signs
per request; graph WebSocket upgrades now carry a fresh signed NIP-98 event in a
base64url subprotocol and negotiate only a public protocol. Missing/declined signers
fail before connection. These changes do not prove remaining MCP clients or the
actual proxy/reconnect deployment have migrated. See VC-03.17 and the
[execution report](../../estate-review/closeout/2026-09-07-execution-visionclaw.md).

## ES-04.7 PROPOSED key separation — one identity key, two derived families, a second Multikey

> **Superseded** by ES-04.13 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    KID["k_id — the sovereign identity key, minted by the identity binary<br/>agentbox/docs/INGRESS-identity.md:506<br/>PROPOSED rule: it never spends and never seals a block"]

    SPEND["k_spend(chain) = derive_subkey(k_id, sidestr/spend/ chain_id)<br/>used on the wallet path, spends UTXOs on exactly that chain<br/>agentbox/docs/INGRESS-identity.md:507"]
    SIGN["k_sign(chain) = derive_subkey(k_id, sidestr/sign/ chain_id)<br/>federated instance operators only, seals blocks on that chain<br/>agentbox/docs/INGRESS-identity.md:508"]

    KID -->|"HMAC-SHA256 domain-separated child derivation,<br/>a tool the estate already owns<br/>agentbox/docs/INGRESS-identity.md:501-502"| SPEND
    KID -->|"same derivation, different domain string"| SIGN

    BIND["PROPOSED kind 38420 sidestr-account-binding (ADR-2105, band<br/>38400-38499), addressable, d tag is chain id plus did hex,<br/>content is the derived spend pubkey, signed by k_id<br/>agentbox/docs/INGRESS-identity.md:519-521"]
    SPEND --> BIND

    MK["PROPOSED — a SECOND Multikey entry in the DID document for the<br/>per-chain spend key. This AMENDS legacy ADR-033, whose<br/>single-Multikey form is what build_did_document emits today.<br/>agentbox/docs/INGRESS-identity.md:522-524"]
    BIND --> MK

    LIVE["LIVE today — one Multikey, publicKeyMultibase is the<br/>MULTIKEY_PREFIX followed by the x-only hex, and the private key<br/>never leaves the function<br/>agentbox/docs/INGRESS-identity.md:148-152"]
    MK -.->|"amends"| LIVE

    SCOPE["PROPOSED scope note — Invariant 6 is narrowed to IDENTITY<br/>ingress; chain ingress is authenticated by consensus rather than<br/>by the relay allowlist.<br/>agentbox/docs/INGRESS-identity.md:254-255"]
    KID --> SCOPE

    INV["INVARIANT — the whole of this diagram sits in a clearly marked<br/>PROPOSED section and the live compliance surface above it is<br/>unchanged apart from that one scope note.<br/>agentbox/docs/INGRESS-identity.md:18,492-495. see ES-03.11"]
    SCOPE --> INV
```

## ES-04.8 verification mesh now — who signs, who verifies whom (VisionClaw, Stratum, forum)

> **Superseded** by ET-11.3 at 57e2960 (frozen at b192b4d170df).

```mermaid
flowchart TB
    subgraph clients["Client side (untrusted)"]
        BX["VisionClaw browser: NIP-07 signEvent, or a bound session key<br/>nostrAuthService.ts:373, :490-494"]
        SC["stratum client and the gate web page sign every request<br/>NIP-98 kind 27235, request.rs:13"]
        FC["forum client signs NIP-98<br/>EXTERNAL client, not read here"]
    end
    subgraph vc["VisionClaw process at a33927b"]
        AE["AuthenticatedUser extractor<br/>auth_extractor.rs:89"]
        NS["NostrService::verify_nip98_auth<br/>nostr_service.rs:789"]
        N98["validate_nip98_token, replay claimed last<br/>utils/nip98.rs:431, :578"]
        NB["NostrBridge re-signs under the bridge key<br/>nostr_bridge.rs:37"]
        MAC["ManagementApiClient, Bearer api_key<br/>management_api_client.rs:307"]
    end
    subgraph stratum["Stratum node at 1cef320"]
        GATE["stratum-gate: tenant route :1158, pod route :1441<br/>stratum-gate/src/handler.rs:1158"]
        VER["node-core verifier, signature first<br/>request.rs:517, :541"]
        CTRL["controller verifies again with the body<br/>context.rs:67-71"]
        PP["pod proxy holds no key and asks the signer<br/>stratum-pod-proxy/src/lib.rs:33"]
        SIG["stratum-signer app socket, POST /v1/nip98<br/>server.rs:450"]
        POD["pod server, started by stratum-pod-launch<br/>stratum-pod-launch/src/lib.rs:1-8"]
    end
    subgraph forum["Forum workers at 9b551c1"]
        FA["auth worker verify_nip98_replay<br/>nostr-bbs-auth-worker/src/auth.rs:15"]
        FP["pod worker verify at the arrival clock<br/>nostr-bbs-pod-worker/src/auth.rs:17"]
        RL["nostr-bbs-rate-limit verify_nip98 and verify_nip98_at<br/>nostr-bbs-rate-limit/src/replay.rs:148, :252"]
        D1["D1 INSERT OR IGNORE replay store<br/>nostr-bbs-rate-limit/src/replay.rs:12"]
    end
    FREL["EXTERNAL forum relay"]
    RET["RETIRED: nip98-proxy, pod-signer, session mirror, agentbox key custody<br/>frozen in ES-04.1, ES-04.4, ES-04.5, ES-04.6<br/>docs/diagrams/agentbox-to-stratum.md:20-21, :23, :26, :44-45"]
    GAP["GAP: VisionClaw has no Stratum-facing client; the management API client<br/>still sends a Bearer api_key to the retired runtime<br/>management_api_client.rs:307, docs/diagrams/agentbox-to-stratum.md:13"]

    BX -- "NIP-98 per request, or session-tag token" --> AE --> NS --> N98
    SC -- "NIP-98, URL is canonical origin plus target" --> GATE
    GATE -- "verify_without_body, then payload digest on tenant routes<br/>stratum-gate/src/handler.rs:1219, :1233" --> VER
    GATE -- "tenant request forwarded with its Authorization" --> CTRL
    CTRL -- "verify_request with the body" --> VER
    PP -- "sign method, URL, payload hash<br/>stratum-pod-proxy/src/handler.rs:527" --> SIG
    SIG -. "Authorization Nostr token as the installation key<br/>custody.rs:814" .-> PP
    PP -- "request to the gate proxy listener<br/>stratum-pod-proxy/src/handler.rs:324" --> GATE
    GATE -- "app key admitted on the proxy listener only<br/>stratum-gate/src/handler.rs:1499, :1512" --> POD
    FC -- "NIP-98" --> FA --> RL
    FC -- "NIP-98" --> FP --> RL
    RL --> D1
    NB -- "kind 9 re-signed under the bridge key" --> FREL
    MAC -.- GAP
    RET -.- GATE
```

**Drift (record against code):** the gate's crate page says the gate does not verify the signature on tenant routes (`../stratum/docs/crates/stratum-gate.md:49`); the code verifies it before any token is taken and checks the payload digest against the body (`../stratum/crates/stratum-gate/src/handler.rs:1219`, `:1230-1236`). On the pod route the gate verifies without the body and never reads the payload tag (`../stratum/crates/stratum-gate/src/handler.rs:1532`; `claimed_payload` is read only at `:1230` and `:2043`), so body binding on pod writes rests on the pod server, which is not on disk here.

**Tension:** VisionClaw's `u` tag match is path-only when either side is relative and strips an `/api` prefix (`../project/src/utils/nip98.rs:689`, host compared only when both are absolute at `:704`); Stratum compares the whole URL byte for byte (`../stratum/crates/stratum-node-core/src/request.rs:548`), and the forum compares the method case-insensitively where Stratum compares it exactly (`../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs:483`, `../stratum/crates/stratum-node-core/src/request.rs:551`).

## ES-04.9 Stratum pod route — the fixed order, replay reserved last
```mermaid
sequenceDiagram
    autonumber
    participant C as signing client
    participant G as gate pod route<br/>stratum-gate/src/handler.rs:1441
    participant V as node-core verifier<br/>request.rs:517
    participant R as gate replay cache<br/>stratum-gate/src/replay.rs:80
    participant P as pod server

    C->>G: GET, HEAD, PUT or DELETE with Authorization Nostr token
    G->>G: lease current stratum-gate/src/handler.rs:1452, method :1457
    alt no Authorization or not a well-formed event
        G-->>C: 401 unsigned or malformed_event, stratum-gate/src/handler.rs:1486, :1490
    else well-formed
        G->>G: CLAIMED author checked before any signature work: app key on the proxy listener only, member standing on the member listener, stratum-gate/src/handler.rs:1493-1528
        alt author not admitted
            G-->>C: 403 app_forbidden, suspended or not_member
        else admitted
            G->>V: verify_without_body(method, canonical origin plus target, now)
            Note over G,V: ORDER INSIDE THE VERIFIER, request.rs:541-555 then :525 —<br/>event id and signature, kind 27235, tags, u tag byte equal,<br/>method byte equal, payload tag shape, then a 60 second window
            alt invalid
                V-->>G: Err
                G-->>C: 401 bad_signature, stratum-gate/src/handler.rs:1533
            else valid
                G->>G: owner standing :1533, head rate pre-check :1548, start guard :1565, body read under the budget :1572
                G->>G: write permit with the signed-pod rate limits under one lock, :1628-1630
                G->>R: reserve(event id, created_at, now) — LAST, stratum-gate/src/handler.rs:1635-1649
                alt duplicate
                    R-->>G: Duplicate
                    G-->>C: 401 replay, stratum-gate/src/handler.rs:1655
                else outside the window while the body arrived
                    G-->>C: 401 stale, stratum-gate/src/handler.rs:1661
                else cache full
                    G-->>C: 503 replay_full, stratum-gate/src/handler.rs:1667
                else reserved
                    G->>P: Authorization and request forwarded once, stratum-gate/src/handler.rs:1671
                    P-->>G: answer, only allow-listed fields relayed
                    G-->>C: answer
                end
            end
        end
    end
    Note over G,R: INVARIANT — replay is reserved after every other check, as in ES-04.3.<br/>The gate cache is in memory and keeps an event 60 seconds, so after a restart the<br/>gate refuses events dated before its start, stratum-gate/src/replay.rs:16, :26.
    Note over C,P: CONTROLLER MUTATIONS DIFFER — a replayed event is answered with the stored response,<br/>not refused: context.rs:106-121 looks up stored_response by event id after authorising.<br/>FORUM ORDER — kind, pubkey spelling, window, signature, u, method, payload, then replay,<br/>nostr-bbs-core/src/nip98.rs:444-499, :590. VISIONCLAW — ES-04.3.
```

**Tension:** three verifiers, three orders and three replay answers: VisionClaw checks freshness before the signature and rejects a replay (ES-04.3), the forum checks the window before the signature and records the id in D1 (`../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs:458`, `:467`, `:590`), Stratum verifies the signature first and the controller answers a replayed mutation from its store (`../stratum/crates/stratum-node-core/src/request.rs:541`, `../stratum/crates/stratum-controller/src/api/context.rs:106`). Each is internally consistent; no shared test pins them to one profile.

## ES-04.10 pod write by a job — the signer, not the proxy, holds the key
```mermaid
sequenceDiagram
    autonumber
    participant J as job container
    participant PP as pod proxy<br/>stratum-pod-proxy/src/lib.rs:1
    participant S as signer app socket<br/>server.rs:449
    participant G as gate proxy listener<br/>stratum-gate/src/handler.rs:1499
    participant POD as pod server

    J->>PP: PUT on the lease socket, lease secret as Authorization Bearer
    PP->>PP: grammar, lease secret, grant, limits — every refusal BEFORE the signer is asked<br/>stratum-pod-proxy/src/handler.rs:3-21
    PP->>S: sign(app key, lease, method, URL, payload hash)<br/>stratum-pod-proxy/src/handler.rs:527-545
    S->>S: method in GET HEAD PUT DELETE, payload hash exactly for PUT<br/>custody.rs:814-826
    S->>S: node key refused — custody.rs:827
    S->>S: URL is the key origin plus a non-ACL path in the owner pod — custody.rs:1162
    S->>S: key enabled and a window open for this lease by the signer clock<br/>custody.rs:833-850
    alt any check fails
        S-->>PP: key_disabled, no_window or outside_pod
        PP-->>J: mapped refusal, never an unsigned request<br/>stratum-pod-proxy/src/handler.rs:558-570
    else signed
        S->>S: kind 27235 built here, random nonce, signer clock — custody.rs:853
        S-->>PP: Authorization Nostr token
        PP->>G: request built from parsed parts, sent once<br/>stratum-pod-proxy/src/handler.rs:322-324
        G->>POD: after membership, signature, quotas and replay reservation (ES-04.9)
        alt pod server answers 401
            POD-->>PP: 401
            PP-->>J: retryable 503 pod_auth_refused — stratum-pod-proxy/src/handler.rs:330-332
        else accepted
            POD-->>J: answer relayed
        end
    end
    Note over PP,S: INVARIANT — fail closed by construction: the proxy holds no key<br/>(stratum-pod-proxy/src/lib.rs:33), so there is no unsigned fallback to disable,<br/>which agentbox needed requireSigned for (ES-04.4).
    Note over S,G: INVARIANT — the signer window lives in memory, custody.rs:125, so a signer restart<br/>closes every window and the proxy answers lease_starting until the controller reopens them,<br/>stratum-pod-proxy/src/handler.rs:561.
```

## ES-04.11 Key custody now — where every signing key lives

> **Superseded** by ET-11.5 at 57e2960 (frozen at b192b4d170df).

```mermaid
flowchart TB
    subgraph st["Stratum node at 1cef320"]
        NK["node key, secp256k1 BIP-340, keystore version 2 in the keys volume<br/>keys.rs:51, main.rs:21 (signer)<br/>signs node purposes, custody.rs:878, and NIP-59 seals, custody.rs:1024"]
        AK["one application key per installation, same keystore, generated by the signer<br/>custody.rs:442, files must be mode 0600, keys.rs:428"]
        SO["signer-admin.sock and signer-app.sock, mode 0600, disjoint routes<br/>server.rs:41, :449, :458"]
        EX["export only to the signer own post-quantum age recipients<br/>refused with no_recipients, custody.rs:966-975"]
        PK["pod admin key: a control file read by stratum-pod-launch, passed to the pod server only<br/>stratum-pod-launch/src/lib.rs:6-8, :20"]
    end
    subgraph vcs["VisionClaw at a33927b"]
        PAN["governance panel key: 0600 file first, environment fallback<br/>acsp/key_file.rs:310"]
        BRK["bridge bot key read straight from the environment<br/>nostr_bridge.rs:37"]
        SPK["embedded pod proxy server key, SOLID_PROXY_SECRET_KEY from the environment<br/>solid_proxy_handler.rs:133"]
        BRW["NIP-07 extension or in-memory session key<br/>nostrAuthService.ts:373"]
    end
    subgraph fo["Forum workers at 9b551c1"]
        WB["welcome bot nsec encrypted at rest under WELCOME_MASTER_KEY<br/>nostr-bbs-auth-worker/src/crypto.rs:62"]
        PRF["PRF_SERVER_SECRET keys the WebAuthn salt fallback, not a signing key<br/>nostr-bbs-auth-worker/src/webauthn.rs:79"]
    end
    D1["DRIFT: docs/crates/stratum-signer.md:49 says no route signs an arbitrary event, but<br/>POST /v1/federation/wrap seals a caller-chosen kind, tags and content under the node key<br/>server.rs:525, custody.rs:1024-1056. Its caller is the controller."]
    D2["DEBT: the NIP-44 v2 protocol layer is local code over RustCrypto parts,<br/>tested against the official vectors, nip44.rs:1-3, :194-199"]
    D3["DRIFT: VisionClaw record names an agentbox mesh service as holder of the node federation key<br/>docs/IDENTITY-authority-chain.md:281. The mesh signer was never built,<br/>docs/diagrams/agentbox-to-stratum.md:45, the node key is in stratum-signer"]
    D4["The panel key has one loader, key_file.rs:12-17.<br/>ET-11.5 draws how both keys are loaded on the review branch"]

    SO --> NK
    SO --> AK
    NK --> D1
    NK --> D3
    NK --> D2
    BRK --> D4
    PAN --> D4
    AK --> D5
```

## ES-04.12 Session mirror — no successor, federation wraps remain
```mermaid
flowchart LR
    MIR["per-turn session mirror to a phone, hook ES-04.6<br/>no Stratum counterpart<br/>docs/diagrams/agentbox-to-stratum.md:23"]
    GAP["GAP: nothing mirrors a session turn to a recipient"]
    CTRL["controller federation message"]
    WRAP["signer wrap: rumor, seal kind 13 under the node key,<br/>gift wrap 1059 under a fresh ephemeral key<br/>custody.rs:1012-1085"]
    CLI["AdminClient wrap_federation<br/>client.rs:330"]
    REL["federation relay<br/>EXTERNAL here"]
    UNW["inbound: signer unwrap, then the controller commits<br/>federation.rs:782, custody.rs:1094"]

    MIR -.-> GAP
    CTRL --> CLI --> WRAP --> REL --> UNW
```

**Open:** the session mirror has no successor in Stratum (`docs/diagrams/agentbox-to-stratum.md:23`); only node-to-node federation wraps remain, and they carry federation messages, not session turns.

## ES-04.13 Key separation — independent keys in Stratum, derived families not built
```mermaid
flowchart TB
    NODE["node key, one per node<br/>custody.rs:878"]
    APP["application keys, each generated independently by KeyMaterial::generate<br/>custody.rs:442, not derived from the node key"]
    SUITE["one key suite only: secp256k1-bip340<br/>keystore.rs:26"]
    HELD["INVARIANT: the node key never signs a NIP-98 request, custody.rs:827"]
    GAP["GAP: derived k_spend and k_sign families, kind 38420 account binding and a second Multikey<br/>have no Stratum counterpart: the sidestr work moved to sidestr-estate<br/>docs/diagrams/agentbox-to-stratum.md:39, :45"]
    NODE --> HELD
    APP --> HELD
    NODE --> SUITE
    APP --> SUITE
    SUITE -.- GAP
```

**Open:** the proposed derivation in ES-04.7 is neither built in Stratum nor tracked here; its home is the private `sidestr-estate` repository (`docs/diagrams/agentbox-to-stratum.md:39`), and Stratum separates keys only by independence and purpose, not by derivation.
