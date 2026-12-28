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
  - docs/diagrams/agentbox-to-stratum.md
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-pod-launch/src/lib.rs
  - ../stratum/crates/stratum-pod-launch/src/server_env.rs
  - ../stratum/crates/stratum-pod-proxy/src/lib.rs
  - ../stratum/crates/stratum-controller/src/pod.rs
  - ../stratum/crates/stratum-controller/src/reconcile.rs
  - ../stratum/crates/stratum-controller/src/control.rs
  - ../stratum/crates/stratum-store/src/membership.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/wrangler.toml
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, solid-pod-rs: abfe2a257976f80015d944931f31dd3cd3136942, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab, stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## ES-08.1 Four coexisting Solid-pod deployments — topology contrast

> **Superseded** by ES-08.14 at a33927b (frozen at 59b1aca).

```mermaid
flowchart TB
    subgraph VC["VisionClaw process — single binary"]
        FLAG{{"cargo feature #quot;solid-pod-embed#quot;<br/>in default at Cargo.toml:276, declared at Cargo.toml:309 (default ON)"}}
        EMB["solid_proxy_handler.rs<br/>handle_solid_proxy:311"]
        STUB["no routes registered at all<br/>configure_routes twin, solid_proxy_handler.rs:1834-1838"]
        FLAG -->|"feature ON"| EMB
        FLAG -->|"feature OFF"| STUB
    end

    subgraph AB["agentbox container — supervised service"]
        SUP["supervisord [program:solid-pod]<br/>agentbox/flake.nix:2920"]
        SRV["solid-pod-rs-server  port 8484<br/>agentbox/agentbox.toml:538-539"]
        HTTPS["[program:https-bridge]<br/>agentbox/flake.nix:2937"]
        SUP -->|"exec solidPodRsLauncher"| SRV
        HTTPS -->|"TLS terminate to  port 8484"| SRV
    end

    subgraph CF["Cloudflare Tunnel overlay"]
        CFD["cloudflared-pod<br/>agentbox/docker-compose.solid-pods.yml:26-33"]
    end
    CFD -->|"pods-native.dreamlab-ai.com to agentbox port 8484"| SRV

    subgraph LEGACY["JavaScriptSolidServer — DELETED by ADR-2068"]
        JSS["was bin/jss.js  port 3000 at the repo root —<br/>a vendored third-party copy, now removed.<br/>see ES-08.10"]
    end

    MGMT["management-api adapters/pods/local-solid-rs.js<br/>DEFAULT_BASE is loopback port 8484, local-solid-rs.js:25"] -->|"HTTP LDP"| SRV
    CLIENTB["client SolidPodService.ts<br/>SOLID_POD_BASE_URL defaults to /solid, ldpClient.ts:19"] -->|"proxied #quot;/solid/*#quot;"| EMB

    NOTE1["DIVERGENCE: docker-compose.solid-pods.yml is only the Cloudflare<br/>Tunnel sidecar for THIS SAME port 8484 server (deployment 2) - docker-compose.solid-pods.yml:1-7.<br/>It is not a separate multi-user pods deployment. Multi-user pods<br/>(agentbox/docs/user/multi-user-pods.md) is a design scaffold, defaults<br/>off, targets this same server via admin-users.js - see ES-08.5"]
    NOTE2["DIVERGENCE: sources-of-truth conflict (legacy) - Pod claims<br/>write-master for some agent state while Oxigraph, GitHub public::true<br/>and RuVector claim primacy elsewhere per docs/DATA-authority-erasure.md<br/>Known divergences and open items; legacy prose unreconciled, not authority"]
    NOTE3["_solid-http-base.js:11-12 — this base class was renamed from<br/>local-jss.js after the Python/JSS stub was retired 2026-04-25;<br/>wire contract is protocol-level Solid, not JSS-specific"]
```

## ES-08.2 Agent pod write — NIP-98 signing via pod-signer (with unsigned fallback)

> **Superseded** by ES-08.15 at 1cef320 (frozen at 59b1aca).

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
        Note over ADP,BASE: resolved ADR-2064 (2026-09-05): sign_requests now sets requireSigned on the adapter<br/>even when no signer could be built, so a falsy nip98 fails closed instead of going out unsigned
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
            Note over BASE,SRV: resolved ADR-2064 (2026-09-05): _signedFetch throws typed SigningUnavailable<br/>when requireSigned and no header can be built — no request is emitted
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
    Note over AG,SRV: resolved ADR-2064: the degraded-boot hole is closed with sign_requests on -<br/>a did:nostr:local placeholder boot (agent-identity.js:42-43, catch at :181) can no longer write<br/>unsigned to a default-deny pod - the slot throws instead. It remains reachable only<br/>with the flag off, where unsigned is the declared baseline
```

## ES-08.12 PROPOSED — the pod ledger becomes a chain view, and the hand-rolled crypto goes

> **Superseded** by ES-08.18 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    CRYPTO["WHAT D1 REMOVED, as the record states the pre-port crate — it owned the estate's whole<br/>Bitcoin transaction construction and HAND-ROLLED it: BIP-341 scripts,<br/>the TapSighash and key-path Schnorr on raw k256, with big-endian mod-n<br/>scalar arithmetic written out by hand<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:36-40;<br/>the rust-bitcoin port that retires this posture is recorded as landed on main,<br/>unreleased (ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:133-172)"]

    PORT["PROPOSED D1 — bitcoin_tx.rs and mrc20.rs port to rust-bitcoin<br/>plus secp256k1; the hand-rolled scalar helpers are DELETED<br/>rather than kept beside the library ones. Highest priority in<br/>the programme because it is the only item that removes<br/>hand-rolled crypto.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:51-56"]
    CRYPTO --> PORT

    GATE["PROPOSED D2 — the acceptance gate is three cross-implementation<br/>golden tests that must pass BYTE-IDENTICAL before and after the<br/>port. The fixtures are not regenerated to fit the new code.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:57-63"]
    PORT --> GATE

    VIEW["PROPOSED D4 — WebLedger becomes a derived, height-stamped view.<br/>get_balance reads through the sidestr-node HTTP surface and folds<br/>the UTXOs for that did:nostr, with a bounded cache; a staleness<br/>bound is an ERROR, never a slightly old number.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:69-73"]
    API["PROPOSED D5 — credit and debit LEAVE the public API. The one<br/>deliberately breaking change in the estate, because leaving the<br/>pair in place leaves a path by which a balance can exist that<br/>the chain does not know about.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:74-80"]
    VIEW --> API

    TXO["PROPOSED D6 — the TXO stand-in deposit is DELETED, not left<br/>default-off: it credits sats for any parseable TXO URI guarded<br/>only by a replay key. A chain-settled estate must not keep a<br/>reachable free-money oracle.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:81-85"]
    API --> TXO

    FORUM["PROPOSED, the forum half — the pod-worker D1 ledger is demoted<br/>to a derived view in lockstep, and solid-pod-rs moves with the<br/>host. ADR-2012-d1-ledger-becomes-a-chain-view.md:48-51"]
    VIEW --> FORUM

    PRE["INVARIANT the record sets on itself — non-atomic payment state<br/>is fixed FIRST. The crate's own README reproduces a critical<br/>finding saying not to carry value through the payment routes<br/>until it is fixed, and that is a precondition rather than a<br/>follow-up.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:86-89"]
    TXO --> PRE

    NOTLIVE["STATUS — decision_status proposed, implementation_status PARTIAL<br/>on both records: owner decision Q17 (2026-10-02) ordered the crypto items<br/>done under D2's pinned golden fixtures; D1 and D6 landed, D4, D5, D7, D8 not built<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:5-7, ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:133-172,<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:5-7. The crate record says staged<br/>and unreleased, the forum record inactive. see ES-03.11"]
    DRIFT["DRIFT — D1 and D6 are released and included in both consumer source pins:<br/>VisionClaw alpha.22 (crate, Cargo.toml:243) and Agentbox alpha.24 (Nix rev).<br/>Release ancestry corrects the record's unreleased wording.<br/>It does not establish running-image activation.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:7,135<br/>agentbox/lib/solid-pod-rs.nix:66,72"]
    NOTLIVE --> DRIFT
    PORT --> NOTLIVE

    THREE["DIVERGENCE — this is one of THREE unsynced did:nostr-keyed sats<br/>ledgers, and the pod's is the one the chain-view work starts<br/>from. agentbox/docs/proposals/sovereign-settlement.md:61. see ES-03.12"]
    CRYPTO --> THREE
```

**Drift (ADR-2008 release status):** the record says D1 and D6 landed on `main` unreleased and keeps `activation_status: staged` (`../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:7`, `../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:135`). Its repair commits `0befa5b` and `e62d028` are ancestors of the alpha.22 release VisionClaw pins as a crates.io version (`../project/Cargo.toml:243`), and so of the alpha.24 release Agentbox pins as a Nix rev (`../project/agentbox/lib/solid-pod-rs.nix:66,72`). The unreleased wording is stale. Release ancestry alone does not settle the recorded activation status or prove which image is running.

## ES-08.13 Forge and mirror in the native pod — compiled in, inert until named (ADR-2145)

> **Superseded** by ES-08.19 at 1cef320 (frozen at 59b1aca).

```mermaid
flowchart TB
    PIN["native pod built from a pinned source revision,<br/>forge-full unless the forge block sets enable false<br/>agentbox/flake.nix:1726, agentbox/lib/solid-pod-rs.nix:66,72"]
    SRV["solid-pod-rs-server under supervisord, port 8484<br/>--public-base-url from SOLID_POD_PUBLIC_URL, --trust-proxy by default<br/>agentbox/flake.nix:1806-1807"]
    FORGE["git forge under /forge, NIP-34 publisher,<br/>forge-held anchoring, started at boot; the kind-30618 mirror is compiled in<br/>but needs a non-empty follow list, which the source manifest does not supply<br/>agentbox/agentbox.toml:602-607"]
    OFF["defaults: allow_mainnet false, open_edit false, private_repos false,<br/>mirror_follow empty, announce_relays empty<br/>agentbox/agentbox.toml:608-621"]
    JEV["System One consumer solid_pod_advisories = true agentbox/agentbox.toml:974: adds the jev Cargo feature agentbox/flake.nix:1716-1717.<br/>CHANGED: [system_one].local_only now names it, agentbox/agentbox.toml:940, so SOLID_POD_JEV is 1 only with a local backend<br/>and SOLID_POD_JEV_ALLOW_CLOUD is 0<br/>agentbox/services/agentbox-manifest/src/system_one.rs:554-558, agentbox/services/agentbox-manifest/src/system_one.rs:594-618;<br/>the server reranks the forge's already-authorised repo and issue listings through the proxy, falling back to the forge's own bytes<br/>solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6592-6611, solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs:153-181"]
    ENV["extra relays and follow entries belong in the root .env,<br/>not the tracked manifest<br/>agentbox/agentbox.toml:622-624"]
    PIN --> SRV --> FORGE
    FORGE --> OFF
    SRV -.->|"jev feature, local-only unless ALLOW_CLOUD=1"| JEV
    ENV -.->|"names what the mirror follows"| FORGE
    NOANCHOR["INVARIANT: the forge never broadcasts or spends<br/>agentbox/agentbox.toml:607"]
    FORGE --> NOANCHOR
```

**What it shows:** the native pod build enables the forge and compiles the mirror. The source manifest leaves the follow list empty: `mirror_config` returns `None` unless at least one relay and one follow entry survive (`../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6357-6378`), and only `Some` builds the mirror (`../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6445-6446`). Agentbox now pins alpha.24 at `eb22d21` (`../project/agentbox/lib/solid-pod-rs.nix:66,72`); the cited server, Jev and LDP files are read at solid-pod-rs `a28a748`, one dependency commit past that tag, and are byte-identical to alpha.24. VisionClaw still requires alpha.22 (`../project/Cargo.toml:243`), whose server and LDP files differ. This source comparison does not re-establish a running pod's configuration.

**Why it is this way:** VisionFlow ADR-2019 decided that shipped pods run the forge and mirror with open edit, mainnet and any follow list opt-in, and agentbox ADR-2145 compiled it in behind the manifest block rather than a separate service.

**Tension (agentbox ADR-2145 vs BASELINE-container):** ADR-2145 retains `implementation_status: complete` and `activation_status: live` for its existing capability boundary (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:6-7`), while the baseline still names alpha.17 and says staged until rebuild (`../project/agentbox/docs/BASELINE-container.md:291`, `../project/agentbox/docs/BASELINE-container.md:296-297`). The ADR's alpha.22 source check leaves that pin's runtime acceptance to a rebuild (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:45-51`), and its alpha.23 and alpha.24 notes say no image was built (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:273,277`). The alpha.23 note also records that a compiled-in forge that cannot start now stops the whole pod at boot (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:273`). VisionFlow ADR-2019 remains accepted, partial and live (`docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:5-7`). These records do not establish a fresh alpha.24 deployment.

**Open (ADR-2019 stays partial):** the 2026-10-30 close-out found `FORGE_MIRROR_FOLLOW` empty in the running pod, so no `mirror on kind-30618` line (`../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6415`) is logged and the shipped follow list (the operator's own key) is not wired. Closing it is an agentbox change to the pod launcher, and the record's `review_trigger` names it as the event that completes ADR-2019 (`docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:13`). The running-pod observation is the close-out's; this audit did not inspect the pod.

**Drift:** Agentbox's pod guide still names alpha.13 (`../project/agentbox/docs/user/solid-pod.md:37`) and its baseline alpha.17 (`../project/agentbox/docs/BASELINE-container.md:291`), while its Nix source pin is alpha.24 at `eb22d21` (`../project/agentbox/lib/solid-pod-rs.nix:66,72`). VisionClaw's embedded dependency stays at alpha.22 (`../project/Cargo.toml:243`). The two consumers therefore select different releases, by different routes, registry crate and Nix rev: the cited server and LDP files changed between alpha.22 and alpha.24. The server's local-only default (`../solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs:24-33`) now matches the Agentbox configuration, which names `solid_pod_advisories` in `local_only` (`../project/agentbox/agentbox.toml:940`).
