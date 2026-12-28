---
id: ES-04
title: did:nostr identity mesh — signing, verification, custody
area: estate
aliases:
  ES-04.7: ES-04.13
  ES-04.6: ES-04.12
  ES-04.4: ES-04.10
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
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959)** Event identity uses the computed event ID and parsed public key. A speech task requires its own signed confirmation.

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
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
