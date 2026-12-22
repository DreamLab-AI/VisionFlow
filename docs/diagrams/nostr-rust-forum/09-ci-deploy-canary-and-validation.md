---
id: NF-09
title: CI gates, wrangler deploy, fixtures, benchmarks, e2e and the setup-skill scaffold
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: [ADR-2002, ADR-2003, ADR-2007, ADR-2016, ADR-2022, ADR-2028, ADR-2037, ADR-2040, ADR-2045]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/identity_subkey_vectors.rs
  - ../nostr-rust-forum/.github/workflows/ci.yml
  - ../nostr-rust-forum/.github/workflows/audit.yml
  - ../nostr-rust-forum/deny.toml
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/rust-toolchain.toml
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/SETUP.md
  - ../nostr-rust-forum/scripts/adr-index-gen.js
  - ../nostr-rust-forum/scripts/anti-drift-lint.sh
  - ../nostr-rust-forum/scripts/ci/dep-watchlist.sh
  - ../nostr-rust-forum/scripts/ci/dep-watchlist.txt
  - ../nostr-rust-forum/scripts/identity-vector-parity.mjs
  - ../nostr-rust-forum/scripts/package-repo.sh
  - ../nostr-rust-forum/scripts/security-audit.sh
  - ../nostr-rust-forum/scripts/sync-fixtures.sh
  - ../nostr-rust-forum/scripts/validate-forum-config.sh
  - ../nostr-rust-forum/e2e-forum-test.mjs
  - ../nostr-rust-forum/e2e-smoke-test.mjs
  - ../nostr-rust-forum/benchmarks/js-vs-wasm/bench.mjs
  - ../nostr-rust-forum/crates/nostr-bbs-setup-skill/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/transport.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/mock.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/mesh.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-upstream-canary/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-config/src/validate.rs
  - ../nostr-rust-forum/crates/nostr-bbs-config/src/ingress.rs
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/CHANGELOG.md
  - ../nostr-rust-forum/forum.example.toml
  - ../nostr-rust-forum/crates/nostr-bbs-config/src/schema.rs
  - ../nostr-rust-forum/benchmarks/js-vs-wasm/package.json
  - ../nostr-rust-forum/docs/security/advisory-exceptions.md
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

## NF-09.1 The CI gate graph

> **Superseded** by ET-13.3 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    subgraph gates["Eight required jobs"]
        FMT["fmt - cargo fmt --all --check<br/>.github/workflows/ci.yml:74 .github/workflows/ci.yml:84"]
        CLIP["clippy - workspace, all targets, all features, -D warnings<br/>.github/workflows/ci.yml:90 .github/workflows/ci.yml:102"]
        TEST["test - cargo test --workspace --all-targets --all-features<br/>.github/workflows/ci.yml:108 .github/workflows/ci.yml:118"]
        SEC["test-security - six security-critical crates re-run alone<br/>.github/workflows/ci.yml:146 .github/workflows/ci.yml:158"]
        WASM["wasm32 check - cargo check --workspace, excluding the native preview fetcher,<br/>--target wasm32-unknown-unknown .github/workflows/ci.yml:177 .github/workflows/ci.yml:194"]
        DOC["doc - cargo doc --workspace --no-deps<br/>.github/workflows/ci.yml:203 .github/workflows/ci.yml:217"]
        COV["coverage - cargo llvm-cov lcov artefact<br/>.github/workflows/ci.yml:220 .github/workflows/ci.yml:236"]
        DENY["deny - cargo deny check<br/>.github/workflows/ci.yml:248 .github/workflows/ci.yml:267"]
    end
    DG["drift-gates - ninth job, deliberately NOT a required gate<br/>.github/workflows/ci.yml:285, runs identity-vector parity .github/workflows/ci.yml:302<br/>and the anti-drift lint .github/workflows/ci.yml:305"]
    PASS["ci-pass - the single branch-protection target named CI required<br/>.github/workflows/ci.yml:312 .github/workflows/ci.yml:315"]

    FMT & CLIP & TEST & SEC & WASM & DOC & COV & DENY --> PASS
    DG -.->|"absent from the ci-pass needs list .github/workflows/ci.yml:315-323"| PASS

    N1["The test job also validates the shipped configuration contract by running the kit's own validator<br/>over forum.example.toml .github/workflows/ci.yml:131. DEBT: forum.example.toml is not in the push or PR<br/>path filters .github/workflows/ci.yml:23-38 .github/workflows/ci.yml:41-56, so an edit to it alone triggers no validation"]
    N2["The security crates re-run is nostr-bbs-core, relay-worker, pod-worker, auth-worker, preview-worker<br/>and config .github/workflows/ci.yml:160 through .github/workflows/ci.yml:165"]
    N3["The wasm32 job installs libc6-dev-i386 so the secp256k1-sys cross-compile succeeds<br/>.github/workflows/ci.yml:191 - which is why it can check the whole workspace, not the three crates<br/>workspace.metadata.ci.wasm-check-packages names nostr-rust-forum/Cargo.toml:92. The one exclusion is the VPS preview fetcher,<br/>which uses native TCP and DNS and is covered by the Linux test and clippy jobs .github/workflows/ci.yml:173-174. See NF-01.2."]
    N4["ci-pass iterates every job result and fails the aggregate unless all succeeded<br/>.github/workflows/ci.yml:338"]
    N6["The drift job needs no Rust toolchain and checks out agentbox read-only into _agentbox so the JS derivation is pinned to the real call sites<br/>.github/workflows/ci.yml:290-293. DRIFT: the comment says it runs only when its scripts or fixtures change<br/>.github/workflows/ci.yml:281-282, but the job has no if: and the path filters are workflow-wide and include every .rs file<br/>.github/workflows/ci.yml:26 .github/workflows/ci.yml:284-287, so it runs on every CI run, still outside ci-pass"]
    N5["INVARIANT: no toolchain pin, by owner decision 2026-10-02 R8 - the forum floats on stable rust-toolchain.toml:2<br/>under -D warnings so every release is taken the day it ships BASELINE-architecture.md:361-363. Recovery when a new<br/>lint fires on code we do not own: a scoped per-item allow(clippy::lint) naming the cause, as rustc 1.99 needed on<br/>every async_trait trait - nostr-bbs-mesh/src/transport.rs:236 transport.rs:249 nostr-bbs-setup-skill/src/lib.rs:71<br/>nostr-bbs-relay-worker/src/mesh.rs:141 - never a crate-wide allow, never a pin"]
    N7["DIVERGENCE: Agentbox is now a private repository, so the drift job's second checkout of DreamLab-AI/agentbox<br/>.github/workflows/ci.yml:290-293 cannot be read with the default token, fails before either script runs, and the CI<br/>workflow has been red on main since 19 December (found on 2026-12-20). ci-pass still succeeds, because the job is<br/>outside its needs .github/workflows/ci.yml:315-323, so branch protection does not see the failure. The header comment calls<br/>both drift scripts hard gates .github/workflows/ci.yml:13"]
    N8["Since de31aaa the test job also checks the Stratum client boundaries .github/workflows/ci.yml:120-121 and runs the forum<br/>client's Node tests .github/workflows/ci.yml:126-127, and the wasm32 job checks the pod worker's serde_json key order<br/>.github/workflows/ci.yml:196-197 - all inside required jobs"]
    CLIP -.- N5
    DG -.- N6
    DG -.- N7
    TEST -.- N8
```

**Drift:** the drift-gates comment says it runs only on script or fixture changes (`../nostr-rust-forum/.github/workflows/ci.yml:281-282`); the workflow-wide filters include every `.rs` file (N6).
**Debt:** an edit to `forum.example.toml` alone triggers no CI, though the test job validates it (N1).
**Drift:** the drift job checks out a repository that is now private, so the CI workflow fails on main while the required `CI required` check passes (N7, `../nostr-rust-forum/.github/workflows/ci.yml:292`).

## NF-09.2 Supply-chain policy

```mermaid
flowchart LR
    DENYJ["deny job .github/workflows/ci.yml:248"]
    AUD["Security Audit workflow<br/>.github/workflows/audit.yml:9<br/>weekly Monday 06:17 UTC audit.yml:14<br/>plus Cargo.lock changes audit.yml:18"]
    AUDD["weekly cargo deny check advisories, same check as ci.yml<br/>.github/workflows/audit.yml:62 installed at .github/workflows/audit.yml:59"]
    DEPW["informational dependency watch list, continue-on-error<br/>.github/workflows/audit.yml:66 scripts/ci/dep-watchlist.sh:2-3 reading scripts/ci/dep-watchlist.txt:3"]
    SH["scripts/security-audit.sh:6 - cargo audit --deny warnings with a curated ignore list"]
    POL["deny.toml policy<br/>advisory ignores deny.toml:12<br/>licence allowlist deny.toml:40 incl. AGPL-3.0-only deny.toml:44 and MITNFA deny.toml:58<br/>ring clarification deny.toml:63"]
    HARD["wildcards = deny deny.toml:81<br/>unknown-registry = deny deny.toml:90<br/>allow-registry crates.io only deny.toml:92<br/>allow-git = [] deny.toml:93"]
    SOFT["multiple-versions = warn deny.toml:79"]

    DENYJ --> POL --> HARD
    POL --> SOFT
    AUD --> SH
    AUD --> AUDD --> POL
    AUD --> DEPW
    SH -.->|"meant to mirror, no shared config format"| POL

    N1["INVARIANT: no git dependencies. allow-git is empty deny.toml:93, so every crate, solid-pod-rs included,<br/>comes from crates.io. It does not fix the version: solid-pod-rs is now a caret range nostr-rust-forum/Cargo.toml:211 -<br/>see NF-10.1 I6, NF-01.4 and ADR-2007"]
    N2["DRIFT: the advisory ignore list is duplicated by hand between deny.toml and security-audit.sh because<br/>cargo-audit has no shared config format scripts/security-audit.sh:5, and the copies now differ. The script also ignores<br/>RUSTSEC-2026-0097, RUSTSEC-2026-0221 and, since 6ce6264, RUSTSEC-2026-0543 (chrono via solid-pod-rs)<br/>scripts/security-audit.sh:10 scripts/security-audit.sh:12 scripts/security-audit.sh:13, which deny.toml:12-34<br/>omits, though all three are reviewed exceptions docs/security/advisory-exceptions.md:13-15"]
    N3["MITNFA (MIT plus a no-false-attribution clause) was added for hex_lit, a rust-bitcoin 0.32<br/>dependency reached through the member wallet - ADR-2015 deny.toml:56"]
```

**Drift:** `../nostr-rust-forum/scripts/security-audit.sh:10`, `:12` and `:13` ignore three advisories that `../nostr-rust-forum/deny.toml:12-34` does not (N2); the chrono exception added at 6ce6264 went into the script and the exceptions record but not into `deny.toml`, so the weekly `cargo deny check advisories` job and the script still disagree.

## NF-09.3 Repository scripts

> **Superseded** by ET-13.3 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    ADR["adr-index-gen.js:5 - walk the ADR tree, validate frontmatter, regenerate README index"]
    DRIFT["anti-drift-lint.sh:2 - ADR-077 P3: reject SUPERSEDED Schnorr verification-key identifiers<br/>after the ADR-125 did:nostr Multikey convergence anti-drift-lint.sh:5"]
    PARITY["identity-vector-parity.mjs:3 - the JavaScript half of the ADR-2003 parity proof,<br/>loading the SAME versioned fixture as the Rust suite identity-vector-parity.mjs:6"]
    PKG["package-repo.sh:2 - package code + metadata into one review blob, ~800K tokens package-repo.sh:4"]
    SEC["security-audit.sh:6 - cargo audit with the curated ignore list"]
    SYNC["sync-fixtures.sh:4 - ADR-082 D5: clone VisionClaw, copy tests/fixtures, write a CHECKSUM"]
    VAL["validate-forum-config.sh:7 - run the kit's own nostr-bbs-config validator binary"]

    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/tests/identity_subkey_vectors.rs:153
    %% Source: ../nostr-rust-forum/scripts/identity-vector-parity.mjs:106
    %% Source: ../nostr-rust-forum/scripts/identity-vector-parity.mjs:200
    %% Source: ../nostr-rust-forum/scripts/identity-vector-parity.mjs:204
    %% Source: ../nostr-rust-forum/scripts/identity-vector-parity.mjs:205
    N1["Shared vectors test raw HMAC compatibility.<br/>JS mirrors the primitive.<br/>Missing sources pass; recorded hashes and<br/>substring checks do not execute consumers.<br/>See NF-21 for tested limits."]
    N2["Both anti-drift-lint.sh and identity-vector-parity.mjs are now wired into CI by the drift-gates job<br/>.github/workflows/ci.yml:302 .github/workflows/ci.yml:305, but outside the required ci-pass set .github/workflows/ci.yml:315-323.<br/>validate-forum-config.sh runs inside the required test job .github/workflows/ci.yml:131"]
    N3["Fixtures come FROM VisionClaw, so a fixture-suite change there is an unversioned input here -<br/>EXTERNAL: see the VisionClaw area (VC-*)"]
```

## NF-09.4 Config validation rules the kit enforces

```mermaid
flowchart LR
    V["validate_config<br/>nostr-bbs-config/src/validate.rs:6"]
    H["hostname must be https:// or localhost validate.rs:8"]
    R["relay.url must be wss:// or ws://localhost validate.rs:39"]
    I["ingress_policy in {allowlist, open} validate.rs:56"]
    A["admin.mode in {static, d1} validate.rs:64"]
    ING["[[ingress]] recipients well-formed and unique, ADR-2022 validate.rs:226 to nostr-bbs-config/src/ingress.rs:97"]
    Z1["zone ids unique validate.rs:241"]
    ENC["ADR-2016: encrypted && visibility = public is rejected - anonymous readers<br/>can never hold a zone key validate.rs:278"]
    Z2["slug must be lowercase a-z 0-9 hyphen validate.rs:341 validate.rs:667"]
    Z3["slug unique validate.rs:348"]
    Z4["a slug must not collide with a DIFFERENT zone's id validate.rs:353"]
    GP["ADR-2028: group_pubkey nostr-bbs-config/src/schema.rs:325 must be 64-char lowercase hex validate.rs:299<br/>and is rejected on a zone that is not encrypted validate.rs:310"]

    SRCH["zone search mode: server on an encrypted zone, sealed on a plaintext zone<br/>and any search on a public zone are rejected validate.rs:252-276"]
    ROT["ADR-2040: rotate_on_removal = freeze needs an encrypted zone validate.rs:321,<br/>grace period bounded validate.rs:328"]
    PIN["ADR-2037: channel pins checked across all zones validate.rs:362 validate.rs:623"]
    PRV["preview.allowed_hosts entries must be bare public hostnames validate.rs:365 validate.rs:428"]
    STR["ADR-2045: an optional [stratum] section validates itself validate.rs:371-372"]

    V --> H & R & I & A & ING & Z1 & ENC & Z2 & Z3 & Z4 & GP
    V --> SRCH & ROT & PIN & PRV & STR

    N1["This is what makes forum.example.toml's zeroed placeholder pubkeys fail by design - see NF-08.1"]
    N2["The slug-versus-id collision rule is what keeps the client's zone-slug route aliases unambiguous -<br/>see NF-05.2"]
    N3["ADR-2016 gate; the sealed-history migration CLI it authorises (nostr-bbs-zone-migrate, ADR-2017)<br/>is a config/zones concern - see NF-08"]
```

**Open:** `forum.example.toml` sets `[deployment] profile = "forum"` and documents `room` as proposed under ADR-2029 (`../nostr-rust-forum/forum.example.toml:31`, `../nostr-rust-forum/forum.example.toml:52`), but the `Deployment` struct has no `profile` field (`../nostr-rust-forum/crates/nostr-bbs-config/src/schema.rs:156`) and the validator checks none (`../nostr-rust-forum/crates/nostr-bbs-config/src/validate.rs:6`), so serde drops the key.
**Drift:** the example file and SETUP say the profile is projected to the relay as `CHANNEL_DIALECT` (`../nostr-rust-forum/forum.example.toml:45`, `../nostr-rust-forum/SETUP.md:53-54`); no crate source names that variable.

## NF-09.5 Deploy — the wrangler sequence

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator
    participant CF as Cloudflare

    OP->>OP: rustup target add wasm32-unknown-unknown SETUP.md:9
    OP->>OP: cargo install trunk SETUP.md:14
    OP->>OP: cargo install worker-build --version 0.8.4 --locked SETUP.md:29
    OP->>CF: wrangler d1 create nostr-bbs-auth SETUP.md:67
    OP->>CF: wrangler d1 create nostr-bbs-relay SETUP.md:68
    OP->>CF: hand-run the auth schema SQL SETUP.md:75
    OP->>CF: apply the events migration, optional because the relay creates it itself SETUP.md:100 - whitelist is a checked-in migration SETUP.md:108 SETUP.md:114
    OP->>CF: apply the governance migration SETUP.md:120
    OP->>CF: create four KV namespaces SETUP.md:130
    OP->>CF: create two R2 buckets SETUP.md:139
    OP->>OP: paste resource ids into each wrangler.toml SETUP.md:145
    OP->>CF: wrangler secret put WELCOME_MASTER_KEY, the one secret left once the native pod key went (ADR-2045) SETUP.md:155
    OP->>CF: wrangler deploy, one crate at a time SETUP.md:183
    OP->>CF: DNS - CNAME or Workers Routes per subdomain SETUP.md:194
    OP->>OP: FORUM_BASE=/community trunk build --release --public-url /community/ SETUP.md:317

    Note over OP: worker-build is pinned to 0.8.4 because 0.8.5 breaks the abort-handler codegen SETUP.md:29
    Note over OP: SETUP.md step 0 asks the operator to choose a deployment profile before creating any resource, but marks it proposed (ADR-2029), only forum deploys SETUP.md:32
    Note over OP: RELAY_URL must be set in nip42 mode - since 4a73a7a the guide says a blank value fails CLOSED, refusing every NIP-42 AUTH and so every write and protected-kind read, and logs an error on every AUTH SETUP.md:158-166 - CALIBRATION_SELECTION_KEY is a relay secret SETUP.md:169
    Note over OP: optional step 10, content-free Web Push (ADR-2023): VAPID keys, PUSH_ENABLED, VAPID_PRIVATE_KEY secret SETUP.md:414
    Note over OP: The client build is where FORUM_BASE is baked in - it is a COMPILE-TIME constant, so a base change is a rebuild, not a config flip. See NF-05.1.
    Note over CF: DIVERGENCE (narrowed at 66ca8d8): the auth schema step is still hand-run SQL pasted from the guide, two of the auth tables, though the auth worker bootstraps all of them itself - the relay tables are migration files the relay also creates at startup - see NF-08.6
```

## NF-09.6 End-to-end journeys — against production, not a fixture

> **Superseded** by NF-09.10 at 9b551c1 (frozen at de31aaa).

```mermaid
flowchart TB
    subgraph forum["e2e-forum-test.mjs - BASE https://dreamlab-ai.com/community e2e-forum-test.mjs:3"]
        F1["1 forum homepage e2e-forum-test.mjs:52"]
        F2["2 WASM module loads e2e-forum-test.mjs:66"]
        F3["3 relay WebSocket from forum context e2e-forum-test.mjs:84"]
        F4["4 auth API e2e-forum-test.mjs:141"]
        F5["5 pod API e2e-forum-test.mjs:171"]
        F6["6 search API e2e-forum-test.mjs:201"]
        F7["7 forum navigation e2e-forum-test.mjs:235"]
        F8["8 UI elements e2e-forum-test.mjs:254"]
        F9["9 console and network audit e2e-forum-test.mjs:277"]
    end
    subgraph smoke["e2e-smoke-test.mjs - BASE https://dreamlab-ai.com e2e-smoke-test.mjs:3"]
        S1["1 homepage :43 | 2 UI :56 | 3 nav :65"]
        S2["4 WebSocket relay :72 | 5 auth CORS :101 | 6 pod health :139"]
        S3["7 search :157 | 8 route nav :196 | 9 WASM :220 | 10 console errors :235"]
    end

    N1["DIVERGENCE: both suites drive a REAL deployment over the public internet with a Nix-pinned Chromium<br/>path baked in e2e-forum-test.mjs:19. They are operator smoke tests, not CI gates - ci.yml runs neither."]
    N2["The journeys exercise four of the five workers - relay, auth, pod and search e2e-forum-test.mjs:4-7 - from a browser<br/>context, the only place the CORS and ALLOWED_ORIGIN envelopes are exercised; the preview worker is never called -<br/>see NF-07.5 and NF-08.8"]
    N3["EXTERNAL: dreamlab-ai.com is a thin CONSUMER of this kit, not part of it - see the dreamlab-ai-website<br/>area (DW-*)"]
```

## NF-09.7 Benchmarks — JS versus WASM on the seven core operations

```mermaid
flowchart LR
    B["benchmarks/js-vs-wasm/bench.mjs:2"]
    SCOPE["noble / nostr-tools versus Rust-compiled WASM on 7 core ops bench.mjs:4"]
    RUN["node --experimental-wasm-modules bench.mjs bench.mjs:8"]
    OPS["1 HKDF-PRF derivation bench.mjs:183<br/>2 Schnorr sign bench.mjs:205<br/>3 NIP-44 encrypt 1KB bench.mjs:230<br/>4 NIP-44 encrypt 10KB bench.mjs:253<br/>5 NIP-44 decrypt 1KB bench.mjs:278<br/>6 event id computation bench.mjs:304<br/>7 NIP-98 token creation bench.mjs:366"]
    WARM["warmup is 10 percent of iterations, minimum 10 bench.mjs:77 bench.mjs:92"]

    B --> SCOPE --> RUN --> OPS
    B --> WARM

    N1["The benchmarked set is exactly the surface the upstream-nostr absorption would replace - so the<br/>bench is the performance half of the ADR-2002 decision the canary makes the correctness half.<br/>See NF-01.5."]
    N2["DEBT: the bench cannot resolve its WASM module as committed. It imports @dreamlab/nostr-core-wasm<br/>bench.mjs:39, but package.json declares @nostr-bbs/nostr-core-wasm at file:../../crates/nostr-core/pkg<br/>benchmarks/js-vs-wasm/package.json:12, and no crates/nostr-core directory exists - the crate is now nostr-bbs-core"]
    B --> N2
```

**Debt:** the bench imports a package name and path that its `package.json` does not provide, so it cannot run as committed (N2).

## NF-09.8 Canary and mesh — the two crates that prove rather than serve

```mermaid
flowchart TB
    CAN["nostr-bbs-upstream-canary<br/>not linked into any binary nostr-bbs-upstream-canary/src/lib.rs:13"]
    SHAPE["PASS to Shape A full absorption nostr-bbs-upstream-canary/src/lib.rs:17<br/>FAIL to Shape C patch-in-place nostr-bbs-upstream-canary/src/lib.rs:19"]
    MESH["nostr-bbs-mesh"]
    TRAITS["MeshSocket nostr-bbs-mesh/src/transport.rs:238<br/>MeshTransport nostr-bbs-mesh/src/transport.rs:251<br/>RelayTransport generic over any socket nostr-bbs-mesh/src/transport.rs:325"]
    ONLYIMPL["The ONLY MeshSocket impl in the tree is the test-only MockSocket<br/>nostr-bbs-mesh/src/mock.rs:249"]
    DEP["relay-worker DOES depend on the crate<br/>nostr-bbs-relay-worker/Cargo.toml:27"]
    DEAD["but its own mesh wiring is allow(dead_code)<br/>nostr-bbs-relay-worker/src/mesh.rs:48"]

    CAN --> SHAPE
    MESH --> TRAITS --> ONLYIMPL
    MESH --> DEP --> DEAD

    N1["ANOMALY O9 re-verified and REFINED: the register calls nostr-bbs-mesh a trait scaffold with no impl<br/>AND no relay import. The no-impl half holds - only MockSocket implements the socket trait. The<br/>no-import half does NOT: the relay declares the dependency at nostr-bbs-relay-worker/Cargo.toml:27 and<br/>carries a documented-but-dead PeerConnector seam. The README no longer repeats the stale claim and now<br/>draws mesh as a dotted configured-routing edge README.md:60 - see NF-03.13."]
    N2["The canary is the gate on ADR-2002: nostr-bbs-core keeps on-wasm32 Schnorr until a Shape A verdict<br/>lands AND a module is deliberately deleted - see NF-01.5"]
    N3["Both crates are DELIBERATELY inert. Neither is dead code to delete; each is a decision held open<br/>in compilable form."]
```

## NF-09.9 The setup-skill provider scaffold

```mermaid
classDiagram
    class Provider {
        tier : nostr-bbs-setup-skill/src/lib.rs:75
        provision : nostr-bbs-setup-skill/src/lib.rs:78
        render_wrangler : nostr-bbs-setup-skill/src/lib.rs:82
    }
    class SelfHostProvider {
        nostr-bbs-setup-skill/src/lib.rs:90 - only provision with real logic
    }
    class CloudflareWorkersProvider {
        nostr-bbs-setup-skill/src/lib.rs:119
    }
    class FlyDotIoProvider {
        nostr-bbs-setup-skill/src/lib.rs:149
    }
    class TurnkeyProvider {
        nostr-bbs-setup-skill/src/lib.rs:177
    }
    class KubernetesProvider {
        nostr-bbs-setup-skill/src/lib.rs:204
    }
    Provider <|.. SelfHostProvider
    Provider <|.. CloudflareWorkersProvider
    Provider <|.. FlyDotIoProvider
    Provider <|.. TurnkeyProvider
    Provider <|.. KubernetesProvider

    note for Provider "DIVERGENCE, self-declared: scaffold only - each impl returns SetupError::NotYetImplemented for unfinished methods nostr-bbs-setup-skill/src/lib.rs:11, e.g. nostr-bbs-setup-skill/src/lib.rs:111 and nostr-bbs-setup-skill/src/lib.rs:130"
    note for TurnkeyProvider "TurnkeyProvider::render_wrangler returns Unsupported by DESIGN, not by omission - a custody-tier provider never writes a wrangler.toml (variant at nostr-bbs-setup-skill/src/lib.rs:48)"
    note for SelfHostProvider "The provider abstraction is a CUSTODY ladder, not a hosting menu - each tier is a different answer to who holds the keys. Tiers are named at nostr-bbs-setup-skill/src/lib.rs:94"
```

## NF-09.10 End-to-end journeys removed — no deployment smoke test remains

```mermaid
flowchart TB
    GONE["e2e-forum-test.mjs and e2e-smoke-test.mjs deleted at f7b6864 -<br/>unreferenced since May and hard-coded to one deployment's retired workers CHANGELOG.md:329-330"]
    CI["What CI runs instead, all in-repository: cargo test --workspace .github/workflows/ci.yml:118,<br/>the 3D poker table check :124 and the forum client's Node tests :127"]
    GONE --> CI
    N1["No suite in the repository now drives a deployed worker from a browser, so the CORS and<br/>ALLOWED_ORIGIN envelopes the old journeys touched are exercised by nothing here - see NF-07 and NF-08.8"]
    N2["EXTERNAL: dreamlab-ai.com, the deployment the suites targeted, is a consumer of this kit - see the<br/>dreamlab-ai-website area (DW-*)"]
    CI -.- N1
```
