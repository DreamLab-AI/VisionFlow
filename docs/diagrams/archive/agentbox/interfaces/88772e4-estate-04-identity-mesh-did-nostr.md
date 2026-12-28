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
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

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
