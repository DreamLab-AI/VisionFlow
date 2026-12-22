---
id: NF-01
title: Cargo workspace, the five Workers, entry points and the upstream-absorption canary
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: [ADR-2002, ADR-2007, ADR-2045]
sources:
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/rust-toolchain.toml
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/docs/consumer-surface-map.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-jev/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/Cargo.toml
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/adr/ADR-2007-kit-exact-pin-beta-channel.md
  - ../nostr-rust-forum/crates/nostr-bbs-ascii/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-upstream-canary/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-sealed-search/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-search-build/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-sealed-search-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-bulk-import/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-preview-fetcher/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-upstream-canary/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/schema.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/profile_stats.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/wrangler.toml
  - ../nostr-rust-forum/.github/workflows/ci.yml
  - ../nostr-rust-forum/SECURITY.md
  - ../nostr-rust-forum/docs/adr/ADR-2045-stratum-node-replaces-native-pod-tier.md
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

## NF-01.1 Twenty crates in four layers
> **Superseded** by NF-01.7 at de31aaa (frozen at 4a73a7a).

```mermaid
flowchart TB
    subgraph found["Foundation"]
        CORE["nostr-bbs-core<br/>nostr-rust-forum/Cargo.toml:5 - protocol, keys, signer, NIP-04/19/44/59/98, governance"]
    end
    subgraph libs["Config, federation and shared utilities"]
        CFG["nostr-bbs-config nostr-rust-forum/Cargo.toml:8"]
        MESH["nostr-bbs-mesh nostr-rust-forum/Cargo.toml:9"]
        SKILL["nostr-bbs-setup-skill nostr-rust-forum/Cargo.toml:12"]
        RATE["nostr-bbs-rate-limit nostr-rust-forum/Cargo.toml:15"]
        JEV["nostr-bbs-jev nostr-rust-forum/Cargo.toml:18 - opt-in Jev typed-decision adapter, publish = false nostr-bbs-jev/Cargo.toml:4"]
        ASCII["nostr-bbs-ascii nostr-rust-forum/Cargo.toml:22"]
    end
    subgraph workers["Cloudflare Worker reference implementations"]
        AUTH["nostr-bbs-auth-worker nostr-rust-forum/Cargo.toml:25"]
        POD["nostr-bbs-pod-worker nostr-rust-forum/Cargo.toml:26"]
        PREV["nostr-bbs-preview-worker nostr-rust-forum/Cargo.toml:27"]
        RELAY["nostr-bbs-relay-worker nostr-rust-forum/Cargo.toml:28"]
        SEARCH["nostr-bbs-search-worker nostr-rust-forum/Cargo.toml:29"]
    end
    subgraph clients["Leptos CSR browser clients"]
        FC["nostr-bbs-forum-client nostr-rust-forum/Cargo.toml:43"]
        BBS["nostr-bbs-bbs-client nostr-rust-forum/Cargo.toml:46 - served at /community/bbs/"]
    end
    ZM["nostr-bbs-zone-migrate nostr-rust-forum/Cargo.toml:51 - operator CLI, native-only binary, ADR-2017 sealed-original migration"]
    PK["heads-up poker - pure engine + native house seat<br/>nostr-bbs-poker nostr-rust-forum/Cargo.toml:33<br/>nostr-bbs-poker-citizen nostr-rust-forum/Cargo.toml:36"]
    SA["nostr-bbs-sidestr-admin nostr-rust-forum/Cargo.toml:40 - operator CLI for the pinned sidestr chains"]
    GP["nostr-bbs-governance-probe nostr-rust-forum/Cargo.toml:55 - ADR-2011 M4 probe suite, one receipt per probe"]
    CANARY["nostr-bbs-upstream-canary nostr-rust-forum/Cargo.toml:60 - validation only, linked into no binary"]

    AUTH --> CORE
    POD --> CORE
    RELAY --> CORE
    SEARCH --> CORE
    FC --> CORE
    BBS --> CORE
    ZM --> CORE
    PK --> CORE
    SA --> CORE
    GP --> CORE
    RATE --> CORE
    MESH --> CORE
    CFG --> RELAY
    CFG --> BBS
    CFG --> MESH
    JEV --> AUTH
    JEV --> RELAY
    JEV --> SEARCH
    RATE --> AUTH
    RATE --> POD
    RATE --> RELAY
    RATE --> SEARCH
    RATE --> PREV
    ASCII --> PREV
    ASCII --> POD
    PK --> FC
    MESH -.->|"README.md:60 dotted, configured peer routing<br/>relay-worker depends on it nostr-bbs-relay-worker/Cargo.toml:27"| RELAY

    N1["resolver 2, edition 2021, rust-version 1.85 nostr-rust-forum/Cargo.toml:2 nostr-rust-forum/Cargo.toml:67"]
    N2["DIVERGENCE: the kit publishes on one beta channel but its path-dep versions are not one set - core, config, mesh and rate-limit beta.20<br/>released together nostr-rust-forum/Cargo.toml:191-194, jev beta.16 nostr-rust-forum/Cargo.toml:195,<br/>poker beta.15 nostr-rust-forum/Cargo.toml:197, ascii still beta.10 nostr-rust-forum/Cargo.toml:196;<br/>core declares beta.20 crates/nostr-bbs-core/Cargo.toml:3 and ascii beta.10 crates/nostr-bbs-ascii/Cargo.toml:3"]
    N3["DOC-DRIFT ADR-2007 / BASELINE known-divergence: the Cargo.toml comment above the path deps still<br/>says published to crates.io as 1.0.0-beta.3 while the tree is on beta.20 nostr-rust-forum/Cargo.toml:190"]
    N5["Edges are direct Cargo path dependencies: preview-worker links rate-limit and ascii but NOT core<br/>crates/nostr-bbs-preview-worker/Cargo.toml:24-25; forum-client links core and poker but NOT config<br/>crates/nostr-bbs-forum-client/Cargo.toml:24 crates/nostr-bbs-forum-client/Cargo.toml:30; bbs-client links config and core<br/>but NOT ascii crates/nostr-bbs-bbs-client/Cargo.toml:26 crates/nostr-bbs-bbs-client/Cargo.toml:31, although the workspace comment<br/>says its HTML emit is consumed by the BBS client nostr-rust-forum/Cargo.toml:20-21; pod-worker links ascii<br/>crates/nostr-bbs-pod-worker/Cargo.toml:34; jev is linked by auth, relay and search crates/nostr-bbs-auth-worker/Cargo.toml:29<br/>crates/nostr-bbs-search-worker/Cargo.toml:28; mesh links core and config crates/nostr-bbs-mesh/Cargo.toml:16-17;<br/>PK reaches core through poker-citizen crates/nostr-bbs-poker-citizen/Cargo.toml:34. setup-skill edges omitted for width."]
    N4["nostr-bbs-zone-migrate is library-plus-native-binary only, so it still passes the wasm32 workspace<br/>check nostr-rust-forum/Cargo.toml:49-51; seals plaintext channel history into sealed-original<br/>envelopes, verifies, then purges the plaintext crates/nostr-bbs-zone-migrate/Cargo.toml:5"]
```

**Drift:** the README draws the mesh as a dotted "configured peer routing" edge into the relay (`../nostr-rust-forum/README.md:60`), yet the relay-worker declares a normal path dependency on `nostr-bbs-mesh` with a `src/mesh.rs` wiring note (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/Cargo.toml:27`).

**Open:** does the "room" deployment profile (ADR-2029, proposed, no implementation) change the crate set? `docs/BASELINE-architecture.md` records it as "proposed, not implemented" (`../nostr-rust-forum/docs/BASELINE-architecture.md:388`). The NIP-17/NIP-171 interop work did not: `feat/upgrade-phase-0-1` merged into main at a80c572 and added no workspace member, only forum-client dependencies (`nostr`, and `bip39`, `hkdf`, `getrandom`, `unicode-normalization` for the NIP-171 recovery master: `../nostr-rust-forum/Cargo.toml:131-133`).

**Resolved (README, 4a73a7a):** the README now says the NIP-17 and NIP-171 work is on main, switched off: the upgrade branch merged at `a80c572`, its features dormant behind `RECIPIENT_KEYS_ENABLED` and `ZONE_GROUPS_ENABLED`, both off unless set to `"true"` (`../nostr-rust-forum/README.md:126`, NF-08.8). It still does not mention the relay-URL fail-closed change that came with phase 4 (NF-08.8, NF-12).

## NF-01.2 Build matrix — one target, one release profile

```mermaid
flowchart LR
    TC["rust-toolchain.toml:2 channel stable<br/>rust-toolchain.toml:3 targets wasm32-unknown-unknown"]
    PROF["release profile nostr-rust-forum/Cargo.toml:237<br/>opt-level z nostr-rust-forum/Cargo.toml:238<br/>panic abort nostr-rust-forum/Cargo.toml:242"]
    WB["worker-build --release<br/>nostr-bbs-auth-worker/wrangler.toml:6<br/>nostr-bbs-relay-worker/wrangler.toml:6<br/>nostr-bbs-pod-worker/wrangler.toml:6<br/>nostr-bbs-preview-worker/wrangler.toml:6<br/>nostr-bbs-search-worker/wrangler.toml:6"]
    SHIM["build/worker/shim.mjs entrypoint<br/>nostr-bbs-relay-worker/wrangler.toml:2"]
    CIW["declared wasm-check set is three crates, jev joined it<br/>nostr-rust-forum/Cargo.toml:92"]
    CIJOB["actual CI wasm job checks the whole workspace except the native preview-fetcher<br/>.github/workflows/ci.yml:194"]

    TC --> PROF --> WB --> SHIM
    TC --> CIW
    TC --> CIJOB

    N1["panic = abort is not a tuning choice - workers and WASM cannot unwind, so the unwinding tables are<br/>dead weight nostr-rust-forum/Cargo.toml:232-235"]
    N2["DOC-DRIFT: workspace.metadata.ci.wasm-check-packages names three crates (config, preview-worker, jev) nostr-rust-forum/Cargo.toml:92<br/>with a comment saying to expand it as the secp256k1-sys cross-compile resolves nostr-rust-forum/Cargo.toml:90-91,<br/>but no workflow or script reads that key - the wasm job runs cargo check --workspace --exclude nostr-bbs-preview-fetcher<br/>.github/workflows/ci.yml:194, made possible by installing libc6-dev-i386 .github/workflows/ci.yml:191.<br/>The fetcher is excluded because it uses native TCP and DNS .github/workflows/ci.yml:173. The metadata is inert."]
    N4["The same job then runs the pod worker serde_json key-order check, so legacy bytes cannot move .github/workflows/ci.yml:196-197"]
    N3["compatibility_date 2025-09-01 is identical across all five templates, e.g. nostr-bbs-search-worker/wrangler.toml:3"]
```

## NF-01.3 Worker entry points and their triggers

> **Superseded** by ET-12.1 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    subgraph fetchentry["#[event(fetch)] handlers"]
        A["auth-worker<br/>nostr-bbs-auth-worker/src/lib.rs:145"]
        R["relay-worker<br/>nostr-bbs-relay-worker/src/lib.rs:270"]
        P["pod-worker<br/>nostr-bbs-pod-worker/src/lib.rs:717"]
    end
    subgraph cronentry["#[event(scheduled)] handlers"]
        AC["auth-worker scheduled<br/>nostr-bbs-auth-worker/src/lib.rs:763"]
        RC["relay-worker scheduled - every 5 min<br/>nostr-bbs-relay-worker/src/lib.rs:1835<br/>trigger nostr-bbs-relay-worker/wrangler.toml:163"]
        PC["pod-worker scheduled - hourly at minute 17, sweeps zone videos<br/>14 days after upload and returns the bytes to the owner's quota<br/>nostr-bbs-pod-worker/src/lib.rs:795<br/>trigger nostr-bbs-pod-worker/wrangler.toml:53"]
        SC["search-worker cron - every 5 min<br/>nostr-bbs-search-worker/wrangler.toml:44"]
    end
    WSUP["WebSocket upgrade to the Durable Object<br/>nostr-bbs-relay-worker/src/lib.rs:288"]
    NIP11["NIP-11 relay info on Accept application/nostr+json<br/>nostr-bbs-relay-worker/src/lib.rs:296"]
    HTTPR["HTTP route table<br/>nostr-bbs-relay-worker/src/lib.rs:345"]
    ADMDEL["ADR-2017 POST /api/admin/events/delete - silent kind-42 delete, no kind-5<br/>nostr-bbs-relay-worker/src/admin_events.rs:5"]
    SUCC["GET /api/profiles/successors - admin-set pubkey aliases for DM routing<br/>nostr-bbs-relay-worker/src/profile_stats.rs:6"]
    PSTATS["GET /api/profile-stats - viewer-scoped user-card activity stats<br/>nostr-bbs-relay-worker/src/profile_stats.rs:5"]

    R --> WSUP
    R --> NIP11
    R --> HTTPR
    HTTPR --> ADMDEL
    HTTPR --> SUCC
    HTTPR --> PSTATS

    N1["Both fetch entries bootstrap their schema and the shared replay table once per isolate and latch only on success.<br/>The relay adds a per-deploy gate after the CORS preflight and before the WebSocket branch: a new isolate reads<br/>the stored schema fingerprint and runs the full pass only when this build's differs nostr-bbs-relay-worker/src/lib.rs:283,<br/>nostr-bbs-relay-worker/src/lib.rs:221-235, nostr-bbs-relay-worker/src/lib.rs:261-264. The auth worker calls ensure_schema<br/>on every request nostr-bbs-auth-worker/src/lib.rs:168, which returns at once after its first success nostr-bbs-auth-worker/src/schema.rs:18-27"]
    N2["The relay binds its replay schema to REPLAY_DB, the auth worker to its own DB - the same physical<br/>database either way nostr-bbs-relay-worker/src/lib.rs:237, nostr-bbs-auth-worker/src/schema.rs:26"]
    N3["ADR-2017: deleting the kind-42 row outright, with no kind-5, is deliberate - a kind-5 would tombstone<br/>the id that a sealed-original envelope restores on every forum client. Since db6ddfc the route does record<br/>a relay-side D1 tombstone, never served to clients nostr-bbs-relay-worker/src/lib.rs:430-433 - see NF-08.10"]
```

## NF-01.4 Pinned dependency spine

> **Superseded** by ET-13.1 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
classDiagram
    class Workspace {
        nostr 0.44.7 nip04 nip44 nip59 nip98 : nostr-rust-forum/Cargo.toml:105
        worker 0.8 : nostr-rust-forum/Cargo.toml:118
        leptos 0.7 csr : nostr-rust-forum/Cargo.toml:108
        k256 0.14.0 schnorr ecdh : nostr-rust-forum/Cargo.toml:124
        p256 0.14.0 ecdsa : nostr-rust-forum/Cargo.toml:125
        passkey-types 0.3 : nostr-rust-forum/Cargo.toml:121
        comrak 0.38 : nostr-rust-forum/Cargo.toml:159
        image 0.24 pure-Rust decoders only : nostr-rust-forum/Cargo.toml:229
        rusqlite 0.41 bundled, test-only for the shared whitelist SQL : nostr-rust-forum/Cargo.toml:98
        solid-pod-rs caret 0.5.0-alpha.27 core : nostr-rust-forum/Cargo.toml:211
    }
    class SolidPodRs {
        wac : pod-worker acl
        webid : pod-worker webid
        payments : pod-worker payments
        did_nostr_types : core did
    }
    Workspace --> SolidPodRs

    note for Workspace "TENSION ADR-2007 vs Cargo.toml: ADR-2007 and BASELINE invariant 6 say solid-pod-rs stays an EXACT (=) pin docs/adr/ADR-2007-kit-exact-pin-beta-channel.md:30, docs/BASELINE-architecture.md:245 (which carries a note that it does not hold, docs/BASELINE-architecture.md:247), but the manifest declares a caret range under estate register ER-35 nostr-rust-forum/Cargo.toml:207-211; Cargo.lock still fixes what a build resolves. DOC-DRIFT: BASELINE still names alpha.24 docs/BASELINE-architecture.md:131 while the manifest is on alpha.27"
    note for SolidPodRs "EXTERNAL: the consumer surface is enumerated in docs/consumer-surface-map.md:14 - see the solid-pod-rs area (SP-*) and NF-04"
```

**Drift:** the RUSTSEC-2026-0387 dependency bump is fixed on main (`1b27f79`): k256 and p256 are `0.14.0` (`../nostr-rust-forum/Cargo.toml:124-125`), solid-pod-rs is `0.5.0-alpha.27` (`../nostr-rust-forum/Cargo.toml:211`, from c086ab9) and nostr-bbs-core is `1.0.0-beta.23` (`../nostr-rust-forum/Cargo.toml:216`, the b716936 release); `Cargo.lock` at 9b551c1 resolves crypto-bigint `0.7.10`, k256 `0.14.0` and solid-pod-rs `0.5.0-alpha.27`. Whether production is fixed is a deployment fact this source tracing cannot check; the earlier record that the edge still runs kit `9c36b60` (crypto-bigint `0.5.5`, k256 `0.13.4`) is carried, not re-verified. The 0.14 line also needs a wasm32-only `getrandom` 0.4 dependency with the `wasm_js` feature (`../nostr-rust-forum/crates/nostr-bbs-core/Cargo.toml:60`).

## NF-01.5 Upstream `nostr` absorption — canary-first, nothing deleted

```mermaid
stateDiagram-v2
    [*] --> DependencyEnabled: nostr 0.44.7 with four NIP flags on<br/>nostr-rust-forum/Cargo.toml:105
    DependencyEnabled --> CanaryBuilt: nostr-bbs-upstream-canary compiles for wasm32<br/>crates/nostr-bbs-upstream-canary/Cargo.toml:2
    CanaryBuilt --> ShapeA: PASS - proceed to per-module absorption<br/>nostr-bbs-upstream-canary/src/lib.rs:17
    CanaryBuilt --> ShapeC: FAIL - patch-in-place fallback, file an upstream PR<br/>nostr-bbs-upstream-canary/src/lib.rs:19
    ShapeA --> [*]
    ShapeC --> [*]

    note right of CanaryBuilt
        Three smokes only:
        keypair round-trip nostr-bbs-upstream-canary/src/lib.rs:35
        NIP-44 v2 conversation key vs the paulmillr vector nostr-bbs-upstream-canary/src/lib.rs:56
        NIP-19 npub round-trip nostr-bbs-upstream-canary/src/lib.rs:89
        aggregated by run_all_smokes nostr-bbs-upstream-canary/src/lib.rs:106
    end note
    note right of DependencyEnabled
        INVARIANT ADR-2002: nostr-bbs-core owns on-wasm32 Schnorr until the canary
        records Shape A and a module is DELIBERATELY deleted. Enabling the upstream
        NIP flags retires nothing by itself.
    end note
    note right of ShapeC
        DOC-DRIFT: the canary's own module doc names a five-feature matrix
        nip04 nip19 nip44 nip59 nip98 (nostr-bbs-upstream-canary/src/lib.rs:10) but no smoke exercises
        nip04, nip59 or nip98 - a PASS therefore evidences three of the five.
        The same doc calls the crate nostr-upstream-canary (nostr-bbs-upstream-canary/src/lib.rs:14) while the
        package is nostr-bbs-upstream-canary (crates/nostr-bbs-upstream-canary/Cargo.toml:2).
    end note
```

## NF-01.6 Where each Worker sits in a request

> **Superseded** by ET-13.4 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart LR
    BROWSER["Browser - forum-client or bbs-client"]
    AGENT["Agent (agentbox or any signer)"]
    RELAYW["relay-worker<br/>WebSocket NIP-01 + REST admin<br/>nostr-bbs-relay-worker/src/lib.rs:270"]
    AUTHW["auth-worker<br/>passkey + NIP-98 REST<br/>nostr-bbs-auth-worker/src/lib.rs:145"]
    PODW["pod-worker<br/>Solid LDP + WAC"]
    SEARCHW["search-worker<br/>Workers AI embeddings"]
    PREVW["preview-worker<br/>link unfurl, SSRF-guarded"]
    FETCH["preview-fetcher on an operator VPS<br/>native bin, outbound only nostr-bbs-preview-fetcher/Cargo.toml:5"]

    BROWSER -->|"WebSocket + NIP-42 AUTH"| RELAYW
    BROWSER -->|"passkey register/login, NIP-98 REST"| AUTHW
    BROWSER -->|"pod reads/writes"| PODW
    BROWSER -->|"query"| SEARCHW
    BROWSER -->|"unfurl"| PREVW
    AGENT -->|"kinds 31400-31402, 31404, 31405"| RELAYW
    AUTHW -->|"agent_registry + whitelist writes into the relay D1"| RELAYW
    PREVW -.->|"host not on the allow-list and PREVIEW_FETCHER_PUBKEY set:<br/>NIP-59 request and reply over the public relay<br/>nostr-bbs-preview-worker/src/lib.rs:287-288"| FETCH

    N1["The relay is the ONLY access boundary that matters - the client renders what the config describes,<br/>the relay enforces access, and TOML, bindings and injected config must agree - a contract to check, not a guarantee README.md:72. See NF-03 (deny-by-default) and NF-08.2"]
    N2["EXTERNAL: agentbox publishes control panels into this relay and reads back the signed decision -<br/>see AB-13 and AB-14; the estate view is ES-05"]
    N3["EXTERNAL: the README names VisionClaw's ontology-review workflow as the documented estate consumer of the<br/>governance surface and says universal production use is not established README.md:122 - see VC-24"]
    N4["DOC-DRIFT ADR-2045: the README still draws an optional native pod server feeding the auth worker README.md:63<br/>and says native git needs the native pod integration README.md:82, but ADR-2045 (proposed, partial) removed the<br/>auth-worker provision route and its bindings docs/adr/ADR-2045-stratum-node-replaces-native-pod-tier.md:33-34. Private<br/>member storage moves to a Stratum node that only the browser calls, no Worker ADR-2045-stratum-node-replaces-native-pod-tier.md:48"]
```

## NF-01.7 Twenty-seven crates in five layers, with the shared client engine and the sealed-search crates

> **Superseded** by ET-13.1 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    subgraph found["Foundation"]
        CORE["nostr-bbs-core<br/>nostr-rust-forum/Cargo.toml:5 - protocol, keys, signer, NIP-04/19/44/59/98, governance"]
    end
    subgraph libs["Config, federation and shared utilities"]
        CFG["nostr-bbs-config nostr-rust-forum/Cargo.toml:8"]
        MESH["nostr-bbs-mesh nostr-rust-forum/Cargo.toml:9"]
        SKILL["nostr-bbs-setup-skill nostr-rust-forum/Cargo.toml:12"]
        RATE["nostr-bbs-rate-limit nostr-rust-forum/Cargo.toml:15"]
        JEV["nostr-bbs-jev nostr-rust-forum/Cargo.toml:18 - opt-in Jev typed-decision adapter, publish = false nostr-bbs-jev/Cargo.toml:4"]
        ASCII["nostr-bbs-ascii nostr-rust-forum/Cargo.toml:22"]
    end
    subgraph workers["Cloudflare Worker reference implementations"]
        AUTH["nostr-bbs-auth-worker nostr-rust-forum/Cargo.toml:25"]
        POD["nostr-bbs-pod-worker nostr-rust-forum/Cargo.toml:26"]
        PREV["nostr-bbs-preview-worker nostr-rust-forum/Cargo.toml:27"]
        RELAY["nostr-bbs-relay-worker nostr-rust-forum/Cargo.toml:28"]
        SEARCH["nostr-bbs-search-worker nostr-rust-forum/Cargo.toml:29"]
    end
    subgraph clients["Browser: shared engine, Leptos CSR clients, sealed search"]
        CC["nostr-bbs-client-core nostr-rust-forum/Cargo.toml:44 - ADR-2036 headless engine,<br/>publish = false nostr-bbs-client-core/Cargo.toml:4"]
        FC["nostr-bbs-forum-client nostr-rust-forum/Cargo.toml:51"]
        BBS["nostr-bbs-bbs-client nostr-rust-forum/Cargo.toml:54 - served at /community/bbs/"]
        SS["nostr-bbs-sealed-search nostr-rust-forum/Cargo.toml:65 - format, age sealing, quantised bge-small"]
        SSW["nostr-bbs-sealed-search-worker nostr-rust-forum/Cargo.toml:67 - browser Web Worker, not a Cloudflare Worker<br/>nostr-bbs-sealed-search-worker/Cargo.toml:4"]
    end
    subgraph tools["Operator and maintainer tools, native binaries"]
        ZM["nostr-bbs-zone-migrate nostr-rust-forum/Cargo.toml:59 - ADR-2017 sealed-original migration"]
        BI["nostr-bbs-bulk-import nostr-rust-forum/Cargo.toml:63 - offline import of external chat archives"]
        SB["nostr-bbs-search-build nostr-rust-forum/Cargo.toml:66 - builds and uploads a zone's sealed index"]
        SA["nostr-bbs-sidestr-admin nostr-rust-forum/Cargo.toml:40 - pinned sidestr chains"]
        GP["nostr-bbs-governance-probe nostr-rust-forum/Cargo.toml:71 - ADR-2011 M4 probe suite"]
        PF["nostr-bbs-preview-fetcher nostr-rust-forum/Cargo.toml:75 - isolated VPS link-preview fetcher"]
        EG["nostr-bbs-emoji-gen nostr-rust-forum/Cargo.toml:48 - emoji catalogue generator"]
    end
    PK["heads-up poker - pure engine + native house seat<br/>nostr-bbs-poker nostr-rust-forum/Cargo.toml:33<br/>nostr-bbs-poker-citizen nostr-rust-forum/Cargo.toml:36"]
    CANARY["nostr-bbs-upstream-canary nostr-rust-forum/Cargo.toml:80 - validation only, linked into no binary"]

    AUTH --> CORE
    POD --> CORE
    RELAY --> CORE
    SEARCH --> CORE
    CC --> CORE
    FC --> CORE
    BBS --> CORE
    SS --> CORE
    ZM --> CORE
    BI --> CORE
    SB --> CORE
    PF --> CORE
    PK --> CORE
    SA --> CORE
    GP --> CORE
    RATE --> CORE
    MESH --> CORE
    CFG --> CC
    CFG --> RELAY
    CFG --> BBS
    CFG --> MESH
    CC --> FC
    CC --> BBS
    SS --> CC
    SS --> FC
    SS --> SSW
    SS --> SB
    ZM --> SB
    ZM --> BI
    JEV --> AUTH
    JEV --> RELAY
    RATE --> AUTH
    RATE --> POD
    RATE --> RELAY
    RATE --> SEARCH
    RATE --> PREV
    ASCII --> PREV
    ASCII --> POD
    PK --> CC
    PK --> FC
    PK --> BBS
    MESH -.->|"README.md:60 dotted, configured peer routing<br/>relay-worker depends on it nostr-bbs-relay-worker/Cargo.toml:27"| RELAY

    N1["resolver 2, edition 2021, rust-version 1.85 nostr-rust-forum/Cargo.toml:2 nostr-rust-forum/Cargo.toml:87"]
    N2["DIVERGENCE: the kit publishes on one beta channel but its path-dep versions are not one set - core, config, mesh and rate-limit beta.23<br/>released together nostr-rust-forum/Cargo.toml:216-219, jev beta.16 nostr-rust-forum/Cargo.toml:220,<br/>ascii beta.12 nostr-rust-forum/Cargo.toml:221, poker beta.15 nostr-rust-forum/Cargo.toml:222, client-core beta.10 nostr-rust-forum/Cargo.toml:223;<br/>core declares beta.23 crates/nostr-bbs-core/Cargo.toml:3 and ascii beta.12 crates/nostr-bbs-ascii/Cargo.toml:3"]
    N3["The Cargo.toml comment above the path deps says core, config, mesh and rate-limit are published together at beta.23,<br/>ascii too, each version its own manifest's nostr-rust-forum/Cargo.toml:213-215. DOC-DRIFT: the BASELINE known-divergence<br/>note still says beta.20 docs/BASELINE-architecture.md:199-200, and BASELINE still counts 20 member crates<br/>docs/BASELINE-architecture.md:44 where the workspace lists 27 nostr-rust-forum/Cargo.toml:3-81"]
    N5["Edges are direct Cargo path dependencies (dev-dependencies omitted). preview-worker links rate-limit and ascii but NOT core<br/>crates/nostr-bbs-preview-worker/Cargo.toml:24-25; forum-client links client-core, core, sealed-search and poker but NOT config<br/>crates/nostr-bbs-forum-client/Cargo.toml:26-36; client-core links core, config, sealed-search and poker crates/nostr-bbs-client-core/Cargo.toml:19-29;<br/>bbs-client links client-core, config, core and poker but NOT ascii crates/nostr-bbs-bbs-client/Cargo.toml:26-32, although the workspace comment<br/>says its HTML emit is consumed by the retro BBS client nostr-rust-forum/Cargo.toml:20-21; pod-worker links ascii crates/nostr-bbs-pod-worker/Cargo.toml:37;<br/>jev is linked by auth and relay only crates/nostr-bbs-auth-worker/Cargo.toml:29 crates/nostr-bbs-relay-worker/Cargo.toml:24 - search-worker dropped it;<br/>mesh links core and config crates/nostr-bbs-mesh/Cargo.toml:16-17; PK reaches core through poker-citizen crates/nostr-bbs-poker-citizen/Cargo.toml:34.<br/>setup-skill edges omitted for width."]
    N4["zone-migrate and bulk-import are library plus native binary, so the wasm32 workspace check still covers their libraries<br/>nostr-rust-forum/Cargo.toml:56-63; zone-migrate seals plaintext channel history into sealed-original envelopes, verifies, then purges the plaintext<br/>crates/nostr-bbs-zone-migrate/Cargo.toml:5; search-build reuses it with sealed-search crates/nostr-bbs-search-build/Cargo.toml:21-23,<br/>bulk-import with core crates/nostr-bbs-bulk-import/Cargo.toml:26 crates/nostr-bbs-bulk-import/Cargo.toml:48;<br/>sealed-search-worker links only sealed-search crates/nostr-bbs-sealed-search-worker/Cargo.toml:16, sealed-search links core crates/nostr-bbs-sealed-search/Cargo.toml:32;<br/>preview-fetcher links core crates/nostr-bbs-preview-fetcher/Cargo.toml:14 and is the one crate the wasm job excludes (NF-01.2)"]
```

**What it shows.** The crate set and edges at 9b551c1: seven members joined after de31aaa (client-core under ADR-2036, emoji-gen, bulk-import, the three sealed-search crates, preview-fetcher), and search-worker no longer links jev. The four library crates' shared version is what `SECURITY.md` lists as supported (`../nostr-rust-forum/SECURITY.md:19`); NF-27 and this topic agree that NIP-171 is merged at `a80c572` and dormant (`../nostr-rust-forum/README.md:126`, `../nostr-rust-forum/README.md:146`).
