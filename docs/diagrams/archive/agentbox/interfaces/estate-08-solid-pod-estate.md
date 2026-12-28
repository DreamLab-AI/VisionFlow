---
id: ES-08
title: Solid-pod estate — four deployments, write identity, access control
area: estate
governing:
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/docs/DATA-authority-erasure.md
  - ../project/agentbox/docs/INGRESS-identity.md
adrs: [agentbox:ADR-2139, solid-pod-rs:ADR-2008, agentbox:ADR-2145, visionflow:ADR-2019, nostr-rust-forum:ADR-2012, agentbox:ADR-2096, agentbox:ADR-2099, agentbox:ADR-2102, visionclaw:ADR-2111, visionclaw:ADR-2015, visionclaw:ADR-2016, visionclaw:ADR-2017, visionclaw:ADR-2064, visionclaw:ADR-2068, visionclaw:ADR-2106, agentbox:ADR-2064]
sources:
  - ../project/Cargo.toml
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/src/services/ontology_generation.rs
  - ../project/src/services/data_reconciliation.rs
  - ../project/src/services/ontology_pull.rs
  - ../project/src/main.rs
  - ../project/docker-compose.unified.yml
  - ../project/src/handlers/mod.rs
  - ../project/agentbox/flake.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/docker-compose.solid-pods.yml
  - ../project/agentbox/docs/user/solid-pod.md
  - ../project/agentbox/lib/solid-pod-rs.nix
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs
  - ../project/agentbox/services/agentbox-manifest/src/system_one.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/ldp.rs
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md
  - docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md
  - ../project/agentbox/docs/user/multi-user-pods.md
  - ../project/agentbox/management-api/lib/pod-signer.js
  - ../project/agentbox/management-api/lib/elevation-publisher.js
  - ../project/agentbox/management-api/lib/agent-identity.js
  - ../project/agentbox/management-api/adapters/index.js
  - ../project/agentbox/management-api/adapters/pods/_solid-http-base.js
  - ../project/agentbox/management-api/adapters/pods/local-solid-rs.js
  - ../project/agentbox/management-api/routes/admin-users.js
  - ../project/client/src/services/SolidPodService.ts
  - ../project/client/src/services/solidPod/ldpClient.ts
  - ../project/client/src/services/api/authInterceptor.ts
  - ../project/client/src/services/solidPod/agentMemory.ts
  - ../project/client/src/services/solidPod/wacManager.ts
  - ../project/client/src/services/solidPod/typeIndex.ts
  - ../project/scripts/backup-sqlite.sh
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md
  - ../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md
  - ../project/agentbox/docs/adr/ADR-2099-the-chain-is-the-ledger-of-record.md
  - ../project/agentbox/docs/proposals/sovereign-settlement.md
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, solid-pod-rs: a28a74832dd0a6e47a531e34e4adc46a3946dfd3, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-08.2 Agent pod write — NIP-98 signing via pod-signer (with unsigned fallback)

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent<br/>internal caller
    participant ADP as slotConfig<br/>adapters/index.js:38, pods case :62-100
    participant PS as pod-signer<br/>buildPodNip98:70
    participant BR as nostr-bridge or identity port<br/>pod-signer.js:76-78, :92-102
    participant BASE as SolidHttpPodsAdapter<br/>_solid-http-base.js:32
    participant SRV as solid-pod-rs-server<br/>port 8484

    Note over ADP,PS: INVARIANT: nip98 is null unless integrations.solid_pod_rs.sign_requests=true<br/>(pod-signer.js:73) — off keeps prior unsigned behaviour byte-identical (pod-signer.js:33-35).<br/>The SHIPPED manifest turns it on: sign_requests = true, agentbox.toml:589

    ADP->>PS: buildPodNip98(manifest, opts) pod-signer.js:70, called at adapters/index.js:75
    alt sign_requests off or no stack resolved
        PS-->>ADP: return null (pod-signer.js:73)
        Note over ADP,BASE: RESOLVED ADR-2064 (2026-09-05): sign_requests now sets requireSigned on the adapter<br/>even when no signer could be built, so a falsy nip98 fails closed instead of going out unsigned
    else sign_requests on
        PS-->>ADP: nip98 fn method,url,body returning string or null
        ADP->>BASE: withSigner(cfg) attaches opts.nip98 AND opts.requireSigned adapters/index.js:85-88
    end

    AG->>BASE: write(uri, body) _solid-http-base.js:119
    BASE->>BASE: this._fetch = (this._nip98 || this._requireSigned) ? _signedFetch : _rawFetch (line 62-64)
    alt signer configured (this._nip98 set)
        BASE->>PS: nip98(method,url,body) _signedFetch:78,95
        Note over PS,BR: ADR-2122: under role_isolation or sign_source = identity-port the header comes<br/>ONLY from the identity port, no key is read here (pod-signer.js:76-78, :132-136)
        PS->>PS: getSigner() lazy-load, cached (pod-signer.js:106-116), the default source is the<br/>sovereign identity, a named stack only via AGENTBOX_STACK or sign_stack (pod-signer.js:79, :95-101)
        alt key load fails
            PS-->>BASE: null (loadFailed=true, cached — never retried)
            Note over BASE,SRV: RESOLVED ADR-2064 (2026-09-05): _signedFetch throws typed SigningUnavailable<br/>when requireSigned and no header can be built — no request is emitted
            BASE-->>AG: throw SigningUnavailable (_solid-http-base.js:103-106)
        else key loads
            PS->>BR: buildNip98Header(signer,method,url,body) pod-signer.js:127
            BR-->>PS: base64 kind-27235 event
            PS-->>BASE: Authorization header, Nostr token
            BASE->>SRV: PUT/POST with Authorization Nostr token
        end
    else no signer and requireSigned (sign_requests on, signer unbuildable)
        BASE-->>AG: throw SigningUnavailable — no bytes emitted (_solid-http-base.js:84-91)
    else no signer and flag off
        BASE->>SRV: PUT/POST (unsigned, this._rawFetch — the pre-signing baseline)
    end
    SRV-->>BASE: 2xx / 401 / 403 (WAC — see ES-08.4)

    Note over PS: Lifecycle mirrors lib/elevation-publisher.js bridge+signer built ONCE,<br/>loaded lazily on first use, cached — a load failure is cached and never retried
    Note over AG,SRV: RESOLVED ADR-2064: the degraded-boot hole is closed with sign_requests on -<br/>a did:nostr:local placeholder boot (agent-identity.js:42-43, catch at :181) can no longer write<br/>unsigned to a default-deny pod - the slot throws instead. It remains reachable only<br/>with the flag off, where unsigned is the declared baseline
```

## ES-08.8 Supervised solid-pod service lifecycle

```mermaid
stateDiagram-v2
    [*] --> STOPPED : block emitted only when gated flake.nix:2918, solid-pod block flake.nix:2920-2929, https-bridge block flake.nix:2935-2946
    STOPPED --> STARTING : autostart true, flake.nix:2925
    STARTING --> RUNNING : solidPodRsLauncher exec succeeds
    STARTING --> BACKOFF : exec fails within startsecs, supervisord default, none set flake.nix:2920-2929
    BACKOFF --> STARTING : autorestart true, retry
    BACKOFF --> FATAL : retries exceed startretries
    RUNNING --> EXITED : process exits zero or signal
    RUNNING --> STOPPING : supervisorctl stop solid-pod
    EXITED --> STARTING : autorestart true, respawn
    STOPPING --> STOPPED
    FATAL --> [*]

    note right of STARTING : priority 30, user devuser<br/>environment SOLID_POD_PUBLIC_URL, SOLID_ADMIN_KEY<br/>AGENTBOX_REQUIRED_FOR_READINESS true<br/>only when sovereign_mesh is enabled and pods is local-solid-rs
    note right of RUNNING : https-bridge TLS-terminates to this port when<br/>sovereignCfg.https_bridge true
    note right of FATAL : DIVERGENCE, no point-in-time backup for the pod<br/>store, scripts backup-sqlite.sh covers SQLite only<br/>docs/DATA-authority-erasure.md Known divergences,<br/>no cross-store consistent restore, no declared RPO or RTO
```

## ES-08.10 JavaScriptSolidServer — legacy JS implementation, REMOVED from the repo

```mermaid
flowchart LR
    subgraph JSS["JavaScriptSolidServer/ — DELETED by ADR-2068"]
        PKG["was a 63 MB VENDORED COPY of the third-party<br/>github.com/JavaScriptSolidServer/JavaScriptSolidServer<br/>name javascript-solid-server, port 3000 default"]
        FEAT["had implemented LDP CRUD, N3 Patch, SPARQL Update,<br/>WAC dot acl, Solid-OIDC, NIP-98 Nostr auth,<br/>Git HTTP backend — all superseded by solid-pod-rs"]
    end

    subgraph RUST["solid-pod-rs (deployments 1 and 2)"]
        EMB2["VisionClaw embedded handler<br/>src/handlers/solid_proxy_handler.rs"]
        SRV2["agentbox supervised service port 8484"]
    end

    JSS -.->|"retired from the agentbox runtime 2026-04-25,<br/>then DELETED from the repo by ADR-2068"| RUST

    NOTE1["_solid-http-base.js:11-12, this client base class was<br/>previously named local-jss.js after the legacy JSS stub,<br/>retired 2026-04-25, renamed since the wire contract is<br/>protocol-level Solid not JSS-specific"]
    NOTE2["agentbox/docs/user/solid-pod.md:73-75, the 2026-04-25<br/>cleanup removed the Python local-jss stub entirely,<br/>either local-solid-rs, external, or off - no second<br/>pod implementation ships in agentbox"]
    NOTE3["RESOLVED ADR-2068 (vc-knowledge, 2026-09-05) — the directory is<br/>GONE from the working tree, not archived. It was a vendored copy of a<br/>third-party project, wired into no supervised process in either repo,<br/>and superseded by solid-pod-rs on both deployment paths. This diagram<br/>is retained as the record of what was removed and why."]
```
