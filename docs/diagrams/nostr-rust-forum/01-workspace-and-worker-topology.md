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
