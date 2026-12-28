---
id: SP-09
title: CI gates, the release pipeline, versioning and the consumer pin matrix
area: solid-pod-rs
governing: [../solid-pod-rs/README.md, ../solid-pod-rs/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md, ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md]
adrs: [ADR-2001, ADR-2008, ADR-2010]
sources:
  - ../solid-pod-rs/.github/workflows/ci.yml
  - ../solid-pod-rs/README.md
  - ../solid-pod-rs/.github/workflows/release.yml
  - ../solid-pod-rs/.github/dependabot.yml
  - ../solid-pod-rs/.github/CODEOWNERS
  - ../solid-pod-rs/deny.toml
  - ../solid-pod-rs/.cargo/audit.toml
  - ../solid-pod-rs/Cargo.toml
  - ../solid-pod-rs/CHANGELOG.md
  - ../solid-pod-rs/scripts/parity-check.sh
  - ../solid-pod-rs/scripts/test-all.sh
  - ../solid-pod-rs/scripts/sync-fixtures.sh
  - ../solid-pod-rs/crates/solid-pod-rs/Cargo.toml
  - ../solid-pod-rs/crates/solid-pod-rs/clippy.toml
  - ../solid-pod-rs/crates/solid-pod-rs/PARITY-CHECKLIST.md
  - ../solid-pod-rs/crates/solid-pod-rs-server/Cargo.toml
  - ../solid-pod-rs/crates/solid-pod-rs-git/Cargo.toml
  - ../solid-pod-rs/crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs
  - ../solid-pod-rs/crates/solid-pod-rs/benches/storage_backend_bench.rs
  - ../solid-pod-rs/crates/solid-pod-rs/benches/wac_eval_bench.rs
  - ../solid-pod-rs/crates/solid-pod-rs/benches/ldp_content_negotiation_bench.rs
  - ../solid-pod-rs/crates/solid-pod-rs/benches/nip98_verify_bench.rs
  - ../solid-pod-rs/crates/solid-pod-rs/benches/dpop_replay_bench.rs
  - ../solid-pod-rs/crates/solid-pod-rs/docs/benchmarks.md
  - ../solid-pod-rs/crates/solid-pod-rs/src/ldp.rs
  - ../project/Cargo.toml
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/Cargo.lock
  - ../nostr-rust-forum/CHANGELOG.md
  - ../dreamlab-ai-website/forum-config/Cargo.toml
  - ../dreamlab-ai-website/forum-config/Cargo.lock
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs
  - ../project/agentbox/lib/solid-pod-rs.nix
  - ../project/agentbox/flake.nix
  - ../project/agentbox/management-api/routes/payments.js
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2010-forge-and-mirror-are-on-in-shipped-builds.md
verified_commit: {solid-pod-rs: b91de60caaa6a97524c287acd4b89da3696b4fc8, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af, dreamlab-ai-website: e255b2b113ee47d58a0c872c6b4702afc62a46e5}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-28. Agentbox is fully retired. Its pinned interfaces explain historical dependencies."
---

**28 Dec 2026 · [dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website/compare/e255b2b113ee47d58a0c872c6b4702afc62a46e5...2ddf2e7598da), [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/4a73a7a94bfb4d92fea03f04926cccd38c14e9af...3edb99551e66), [solid-pod-rs](https://github.com/DreamLab-AI/solid-pod-rs/compare/b91de60caaa6a97524c287acd4b89da3696b4fc8...09c9c47ad910), [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/4900ec60bc1ba9075343fe848c62e64434126c7e...955f9744d959)** The forum consumer and the server package have separate pins. New pods include a JSON-LD profile card.

## SP-09.2 The CI jobs and the required-check aggregator

```mermaid
flowchart TD
    BT["build-test — the OS x toolchain x feature matrix<br/>../solid-pod-rs/.github/workflows/ci.yml:44"]
    MSRV["msrv — cargo check on 1.89, plus a forge mirror-feature check<br/>../solid-pod-rs/.github/workflows/ci.yml:107"]
    WASM["wasm-check — wasm32 core surface<br/>../solid-pod-rs/.github/workflows/ci.yml:136"]
    DENY["cargo-deny<br/>../solid-pod-rs/.github/workflows/ci.yml:163"]
    AUDIT["cargo-audit<br/>../solid-pod-rs/.github/workflows/ci.yml:182"]
    COV["coverage — tarpaulin<br/>../solid-pod-rs/.github/workflows/ci.yml:203"]
    WS["workspace — every member, default features<br/>../solid-pod-rs/.github/workflows/ci.yml:255"]
    FZ["fuzz-and-bench — scheduled or dispatched only, NOT required<br/>../solid-pod-rs/.github/workflows/ci.yml:279"]
    REQ["ci-required — the single branch-protection check<br/>../solid-pod-rs/.github/workflows/ci.yml:304"]

    BT --> REQ
    MSRV --> REQ
    WASM --> REQ
    DENY --> REQ
    AUDIT --> REQ
    COV --> REQ
    WS --> REQ
    FZ -.-> REQ

    N["ci-required runs with if: always() (../solid-pod-rs/.github/workflows/ci.yml:315) and then<br/>ASSERTS each dependency's result explicitly (../solid-pod-rs/.github/workflows/ci.yml:326) —<br/>a skipped or cancelled job is not silently treated as success, which a plain needs: would do."]
    REQ -.-> N
    N2["INVARIANT: branch protection points at ONE check. Adding a job without adding<br/>it to the needs list and the assertion block makes it advisory, not required."]
    REQ -.-> N2
    N2B["coverage runs only outside pull requests — main pushes, the weekly schedule and dispatch<br/>(../solid-pod-rs/.github/workflows/ci.yml:205); ci-required accepts a skipped coverage<br/>result for that job alone (../solid-pod-rs/.github/workflows/ci.yml:332), so a<br/>pull-request run reaches green without the 60 percent gate having run."]
    COV -.-> N2B
    N3["RUSTFLAGS and RUSTDOCFLAGS are both set to -D warnings at the workflow-level<br/>env block, so a broken intra-doc link fails CI the same way a compiler warning<br/>does — applies to every job below, not just clippy.<br/>../solid-pod-rs/.github/workflows/ci.yml:31-32"]
    BT -.-> N3
    N4["There was an eighth required job, diagrams, the RES-c staleness guard over the repo's OWN<br/>crates/solid-pod-rs/docs/diagrams set (nine .mmd sources and their SVG and PNG renders). It was removed by<br/>solid-pod-rs PR #18, 52aa126 (2026-11-23), with the set, puppeteer.config.json and scripts/check-diagram-staleness.sh,<br/>in favour of this corpus, and ci-required no longer waits for it (../solid-pod-rs/CHANGELOG.md:86-92).<br/>The old sources map to sections of SP-01 to SP-08 and SP-12, among them SP-03.15, SP-05.23 and SP-16.7."]
    REQ -.-> N4
    N5["PATH FILTER: push and pull_request fire only for crates/**, Cargo.toml, Cargo.lock and<br/>ci.yml (../solid-pod-rs/.github/workflows/ci.yml:6-17). A change to deny.toml, .cargo/audit.toml<br/>or scripts/ alone starts no run until the weekly schedule or a dispatch."]
    REQ -.-> N5
```

- **Drift:** the workspace job's comment counts "the six sibling crates (server, idp, activitypub, nostr, git, didkey)" (../solid-pod-rs/.github/workflows/ci.yml:248-251), and the audit comment says "all 7 members" (../solid-pod-rs/.github/workflows/ci.yml:192). The workspace has eight members, with `solid-pod-rs-forge` as the seventh sibling (../solid-pod-rs/Cargo.toml:2-11). The commands are workspace-wide, so the gates themselves are unaffected.
- **Open:** if branch protection requires `ci-required`, a pull request that touches only files outside the path filter never gets that check reported. Whether such a PR is then blocked, or the rule is configured to allow it, is repository configuration that source cannot show.

## SP-09.3 The build matrix

```mermaid
flowchart LR
    OS["os: ubuntu-latest, macos-latest<br/>../solid-pod-rs/.github/workflows/ci.yml:51"]
    TC["toolchain: stable, beta<br/>../solid-pod-rs/.github/workflows/ci.yml:52"]
    F1["label default, no flags<br/>../solid-pod-rs/.github/workflows/ci.yml:54"]
    F2["label oidc — memory-backend, fs-backend, oidc only<br/>../solid-pod-rs/.github/workflows/ci.yml:57"]
    F3["label all-features<br/>../solid-pod-rs/.github/workflows/ci.yml:59"]
    STEPS["fmt, check, clippy -D warnings, test, test --doc, doc<br/>../solid-pod-rs/.github/workflows/ci.yml:81"]
    BETA["continue-on-error when toolchain == beta<br/>../solid-pod-rs/.github/workflows/ci.yml:47"]

    OS --> STEPS
    TC --> STEPS
    F1 --> STEPS
    F2 --> STEPS
    F3 --> STEPS
    TC --> BETA

    N["The matrix runs in crates/solid-pod-rs<br/>(../solid-pod-rs/.github/workflows/ci.yml:62), so it exercises CORE-CRATE<br/>feature combinations. The separate workspace job covers the other seven members<br/>at default features — the two jobs together are the coverage, neither alone."]
    STEPS -.-> N
    N2["beta is informational: a beta-channel regression reports without blocking the<br/>pipeline, so an upstream compiler change cannot wedge every PR."]
    BETA -.-> N2
    N3["The oidc row exists because --no-default-features plus a narrow feature set is<br/>the combination most likely to break — it catches a missing cfg guard that both<br/>default and all-features would hide."]
    F2 -.-> N3
```

- **Open:** "beta does not block" depends on how GitHub reports a failed `continue-on-error` matrix leg to `needs.build-test.result`, which ci-required compares with `success` (../solid-pod-rs/.github/workflows/ci.yml:326). That is runner behaviour, not something the workflow source settles.

## SP-09.4 Supply-chain and quality gates

```mermaid
flowchart TD
    MSRV["cargo check --all-targets on toolchain 1.89<br/>../solid-pod-rs/.github/workflows/ci.yml:123"]
    MSRVF["cargo check --locked -p solid-pod-rs-forge --features mirror --all-targets<br/>../solid-pod-rs/.github/workflows/ci.yml:127"]
    WASM["cargo check --target wasm32-unknown-unknown<br/>--no-default-features --features core<br/>../solid-pod-rs/.github/workflows/ci.yml:152"]
    DENY["cargo-deny-action against the root deny.toml<br/>../solid-pod-rs/.github/workflows/ci.yml:171"]
    AUD["cargo audit --deny warnings, at the REPO ROOT<br/>../solid-pod-rs/.github/workflows/ci.yml:195"]
    COV["cargo tarpaulin --engine llvm --all-features --workspace --fail-under 60<br/>../solid-pod-rs/.github/workflows/ci.yml:227"]
    CC["Codecov upload, fail_ci_if_error false<br/>../solid-pod-rs/.github/workflows/ci.yml:235"]
    WSJ["cargo clippy --workspace and cargo test --workspace<br/>(both --all-targets, plus an explicit --doc run)<br/>../solid-pod-rs/.github/workflows/ci.yml:255"]

    MSRV --> GATE["ci-required"]
    MSRVF --> GATE
    WASM --> GATE
    DENY --> GATE
    AUD --> GATE
    COV --> GATE
    WSJ --> GATE

    N["INVARIANT: the wasm job is the ONLY thing keeping the core feature genuinely<br/>no-IO. A stray tokio import behind core compiles fine on the host and fails only<br/>here — which is what protects the edge consumer in SP-01.4."]
    WASM -.-> N
    N1["MSRV 1.89 is held in three places in lockstep: the workspace rust-version<br/>(../solid-pod-rs/Cargo.toml:22), clippy.toml (crates/solid-pod-rs/clippy.toml:9) and this job.<br/>The forge mirror's std::fs::File::lock is the 1.89 user, so the job also checks that crate."]
    MSRVF -.-> N1
    N2["cargo audit runs at the REPO ROOT deliberately, so the whole-workspace<br/>Cargo.lock is audited rather than the core crate's slice.<br/>../solid-pod-rs/.github/workflows/ci.yml:192-193"]
    AUD -.-> N2
    N3["The coverage GATE is tarpaulin's --fail-under; the Codecov upload is reporting<br/>only, so a missing CODECOV_TOKEN cannot mask a passing gate.<br/>../solid-pod-rs/.github/workflows/ci.yml:240-244"]
    CC -.-> N3
    N4["Five dated, justified advisory exceptions — RUSTSEC-2026-0258<br/>(h2 0.3 via actix-http, no HTTP/2 listener enabled, re-verified on actix-http 3.22.0), RUSTSEC-2023-0071 (rsa 0.9<br/>Marvin, verification-only), since alpha.18 RUSTSEC-2026-0387 (crypto-bigint 0.5.5 via openidconnect, whose premise<br/>the lock no longer bears out, see SP-01.11), SQLite RUSTSEC-2026-0459 via ActivityPub and, since alpha.24,<br/>RUSTSEC-2026-0543 (chrono unmaintained: public API, a breaking release to time is the exit), reviewed by 2026-12-20<br/>— are ignored in lockstep by deny.toml:48,58,65,75,92 and<br/>.cargo/audit.toml:11,16,23,33,50. The README no longer states the gate PASSES: it says its refresh<br/>did not establish current dependency-advisory status<br/>(../solid-pod-rs/README.md:175) and that historical green checks are no claim for<br/>today (../solid-pod-rs/README.md:178)."]
    AUD -.-> N4
    N5["The audit job also runs on the weekly schedule (SP-09.2), not just push/PR, so<br/>cargo-audit re-checks against a moving advisory database even when nothing in<br/>the repo changed — a dependency becomes vulnerable without a commit.<br/>../solid-pod-rs/.github/workflows/ci.yml:19"]
    AUD -.-> N5
    N6["The licence check carries one crate-scoped exception, MITNFA for hex_lit,<br/>which rust-bitcoin 0.32 pulls in since the ADR-2008 port. It is allowed for<br/>that crate only, never workspace-wide.<br/>../solid-pod-rs/deny.toml:138"]
    DENY -.-> N6
    N7["The mrc20 feature now enables rust-bitcoin, which links the C libsecp256k1.<br/>It stays outside the core feature the wasm job checks, so this gate does not<br/>cover it; a wasm32 build with mrc20 needs a C toolchain for the target.<br/>crates/solid-pod-rs/Cargo.toml:226-227"]
    WASM -.-> N7
```

- **Drift:** deny.toml says its exceptions are mirrored in `../../.cargo/audit.toml` (../solid-pod-rs/deny.toml:38). The file sits at the repository root beside deny.toml, so the path is `.cargo/audit.toml`. The two lists do agree.

## SP-09.6 The release pipeline

```mermaid
sequenceDiagram
    autonumber
    participant T as a v* tag, or workflow_dispatch
    participant V as verify-tag<br/>../solid-pod-rs/.github/workflows/release.yml:26
    participant D as publish-dry-run<br/>../solid-pod-rs/.github/workflows/release.yml:70
    participant CL as changelog<br/>../solid-pod-rs/.github/workflows/release.yml:92
    participant P as cargo-publish, all eight crates<br/>../solid-pod-rs/.github/workflows/release.yml:186
    participant G as github-release<br/>../solid-pod-rs/.github/workflows/release.yml:143

    T->>V: on push tags v*<br/>../solid-pod-rs/.github/workflows/release.yml:5
    V->>V: strip the leading v, read the crate version<br/>../solid-pod-rs/.github/workflows/release.yml:48
    V->>V: fall back to the WORKSPACE version when the crate inherits it<br/>../solid-pod-rs/.github/workflows/release.yml:55
    alt tag does not match
        V-->>T: hard error, release refused<br/>../solid-pod-rs/.github/workflows/release.yml:63
    end
    V->>D: cargo publish --dry-run --all-features, core crate only<br/>../solid-pod-rs/.github/workflows/release.yml:87
    V->>CL: git log since the previous tag, scoped to crates/solid-pod-rs<br/>../solid-pod-rs/.github/workflows/release.yml:117
    D->>P: MANUAL APPROVAL — the crates-io-publish environment<br/>../solid-pod-rs/.github/workflows/release.yml:190
    P->>P: preflight — CARGO_REGISTRY_TOKEN must be non-empty<br/>../solid-pod-rs/.github/workflows/release.yml:205
    P->>P: for each crate in dependency order, skip it when its version is already on the sparse index<br/>../solid-pod-rs/.github/workflows/release.yml:247
    P->>P: cargo publish -p crate --all-features<br/>../solid-pod-rs/.github/workflows/release.yml:251
    P->>P: wait up to 30 polls for the crate to be visible before the next<br/>../solid-pod-rs/.github/workflows/release.yml:254
    P->>G: only AFTER the registry upload succeeds<br/>../solid-pod-rs/.github/workflows/release.yml:150
    G->>G: prerelease auto-detected from an -alpha, -beta or -rc suffix<br/>../solid-pod-rs/.github/workflows/release.yml:165

    Note over G: The GitHub release runs LAST on purpose: it is the cheap, updatable artifact<br/>and the registry upload is the irreversible one. The old ordering left a GitHub<br/>release with no crate behind it when publish failed.
    Note over P: The per-crate index check (../solid-pod-rs/.github/workflows/release.yml:240) makes a<br/>re-dispatched tag idempotent — a re-run after a partially failed release stays green<br/>instead of erroring on "already published". The order is core, git, nostr, idp, didkey,<br/>activitypub, forge, server (../solid-pod-rs/.github/workflows/release.yml:244-246).
```

- **Tension:** the dry run packages only the core crate. It runs in `crates/solid-pod-rs` with no `-p` (../solid-pod-rs/.github/workflows/release.yml:76, :87). A packaging error in any of the seven siblings first shows after manual approval, part-way through the publish loop. The idempotent skip makes the re-run safe, but crates already uploaded stay published.
- **Drift:** the release body comes from `git log` over `crates/solid-pod-rs` only (../solid-pod-rs/.github/workflows/release.yml:117), not from CHANGELOG.md. Sibling-crate commits, including forge and server fixes, are left out of the GitHub release text.
- **Open:** the "manual approval" step is real only if the `crates-io-publish` environment has required reviewers. The workflow comment says it must (../solid-pod-rs/.github/workflows/release.yml:183-184), but that is repository configuration that source cannot show.

## SP-09.7 Version alignment and the release line

```mermaid
flowchart TD
    WSV["workspace.package.version 0.5.0-alpha.24<br/>../solid-pod-rs/Cargo.toml:15"]
    UNREL["Unreleased at 52aa126 (PRs 17 and 18, no version bump, no publish): the in-repo diagram set,<br/>its staleness script and the diagrams CI job removed (../solid-pod-rs/CHANGELOG.md:84-92); url floor 2.5.9<br/>in every crate that declares it for RUSTSEC-2026-0592, chrono ignore re-assessed, sqlx's chrono now said<br/>to be opt-in (../solid-pod-rs/CHANGELOG.md:94-101)"]
    REL24["0.5.0-alpha.24, 2026-11-22 — actix-http 3.22.0 and quinn-udp 0.5.16 advisories,<br/>chrono ignore, first-use lock NotFound retry, wall-clock NIP-98 test helpers<br/>../solid-pod-rs/CHANGELOG.md:103"]
    REL23["0.5.0-alpha.23, 2026-11-21 — ActivityPub, remoteStorage and WebRTC mounts and their review fixes,<br/>Nostr relay and /.notifications mounts, JSON-LD ACLs and pod-origin IRI resolution,<br/>SPARQL WHERE evaluation, cross-process storage lock, container ACL layouts<br/>../solid-pod-rs/CHANGELOG.md:124"]
    INH["every crate inherits it — version.workspace = true<br/>crates/solid-pod-rs/Cargo.toml:3"]
    REL22["0.5.0-alpha.22, 2026-11-11 — cap-primitives and rustix fixes,<br/>dated SQLite exception, hermetic Jev fixtures<br/>../solid-pod-rs/CHANGELOG.md:490-512"]
    REL21["0.5.0-alpha.21, 2026-11-08 — RUSTSEC-2026-0387 cleared from the OIDC path, the actix advisories,<br/>the NIP-98 GitLenient path-segment boundary, in-memory backend path refusal<br/>../solid-pod-rs/CHANGELOG.md:514"]
    REL20["0.5.0-alpha.20, 2026-11-03 — pod creation writes an owner ACL tree under the pod root lock,<br/>full N3 Patch grammar, repeated ACL predicates kept<br/>../solid-pod-rs/CHANGELOG.md:539"]
    REL19["0.5.0-alpha.19, 2026-11-03 — the SP-GIT-02 mirror and fork migrations, MSRV 1.89<br/>../solid-pod-rs/CHANGELOG.md:644"]
    REL18["0.5.0-alpha.18, 2026-10-29 — RustCrypto 0.14 (k256 and p256), the RUSTSEC clearances,<br/>RUSTSEC-2026-0387 ignored for the openidconnect path<br/>../solid-pod-rs/CHANGELOG.md:998"]
    REL17["0.5.0-alpha.17, 2026-10-20 — the rest of the forge feature set, mirror hardening,<br/>security-review fixes<br/>../solid-pod-rs/CHANGELOG.md:1027"]
    REL16["0.5.0-alpha.16, 2026-10-19 — tracks JSS 0.0.221, repo-held git-mark trails<br/>../solid-pod-rs/CHANGELOG.md:1073"]
    REL15["0.5.0-alpha.15, 2026-10-19 — the server stops serving git push (403)<br/>../solid-pod-rs/CHANGELOG.md:1110"]
    REL14["0.5.0-alpha.14, 2026-10-18 — MCP skill reads are charged, dependency advisories<br/>../solid-pod-rs/CHANGELOG.md:1124"]
    REL13["0.5.0-alpha.13, 2026-10-14 — the security release: COPY authorises its source;<br/>every server release from 0.4.0-alpha.3 to 0.5.0-alpha.12 yanked<br/>../solid-pod-rs/CHANGELOG.md:1170"]
    REL12["0.5.0-alpha.12, 2026-10-03 — the whole-trail verification release:<br/>blocktrail module, git-mark anchors, verify_mrc20_anchor walks every link<br/>../solid-pod-rs/CHANGELOG.md:1246"]
    REL11["0.5.0-alpha.11, 2026-10-02 — the deposit-binding release:<br/>rust-bitcoin anchor validation, the TXO stand-in deleted,<br/>WebLedger receipts<br/>../solid-pod-rs/CHANGELOG.md:1311"]
    REL10["0.5.0-alpha.10, 2026-10-01 — the did:nostr parity release,<br/>re-pinned all eight crates<br/>../solid-pod-rs/CHANGELOG.md:1463, :1470-1471"]
    REL["0.5.0-alpha.9 re-pins ALL EIGHT crates and yanks the superseded versions<br/>../solid-pod-rs/CHANGELOG.md:1535-1536"]
    DRIFT["the drift it fixed: siblings sat at alpha.7 on crates.io while the root<br/>crate moved to alpha.8<br/>../solid-pod-rs/CHANGELOG.md:1533-1534"]

    WSV --> INH --> REL24
    REL22 --> REL23 --> REL24 -.-> UNREL
    UNREL2["Also Unreleased at b91de60 (PRs 19 to 22 and two direct commits, still no bump, no publish):<br/>MRC20 deposit credit bound to the verified trail (../solid-pod-rs/CHANGELOG.md:11), anchor proofs name the head<br/>outpoint (../solid-pod-rs/CHANGELOG.md:24), cookie dropped with the actix-web dev-dependency's default features<br/>(../solid-pod-rs/CHANGELOG.md:39), EINVAL lock-setup retry (../solid-pod-rs/CHANGELOG.md:47) and the lock kept<br/>exclusive when its directory is deleted (../solid-pod-rs/CHANGELOG.md:58), see SP-06.13"]
    JWT["DOC-DRIFT: jsonwebtoken moved 9 to 10.3 with the rust_crypto backend (c160c39)<br/>crates/solid-pod-rs/Cargo.toml:81, but the Unreleased section has no entry for it"]
    UNREL --> UNREL2 -.-> JWT
    REL19 --> REL20 --> REL21 --> REL22
    REL18 --> REL19
    REL17 --> REL18
    REL16 --> REL17
    REL15 --> REL16
    REL14 --> REL15
    REL13 --> REL14
    REL12 --> REL13
    REL11 --> REL12
    REL10 --> REL11
    REL --> REL10
    DRIFT --> REL

    N2["The source-compatibility notes since alpha.9: ReplayError gained<br/>CapacityExhausted and is non_exhaustive (nip98-replay is not in core, so no<br/>in-estate consumer was affected); alpha.11 makes WebLedger::credit/debit<br/>pub(crate) receipt-only (../solid-pod-rs/CHANGELOG.md:1400-1403) and restricts the<br/>paying routes to did:nostr<br/>accounts (../solid-pod-rs/CHANGELOG.md:1435-1439) — the core wasm surface is<br/>untouched. See SP-05.5."]
    REL11 -.-> N2
    N3["A registry-alignment bump like alpha.9 has happened before: alpha.3 was also a<br/>whole-workspace re-publish after a per-crate publish left the siblings on<br/>alpha.1 while the core crate alone moved to alpha.2<br/>(../solid-pod-rs/CHANGELOG.md:1816-1821, :1840). Publishing the workspace as a<br/>set is what the release job's version check (SP-09.6) now enforces."]
    REL -.-> N3
    N4["0.5.0-alpha.6 is absent from CHANGELOG.md — the release line skips from<br/>alpha.5 (../solid-pod-rs/CHANGELOG.md:1712) straight to alpha.7<br/>(../solid-pod-rs/CHANGELOG.md:1635)."]
    REL -.-> N4
```

## SP-09.8 The consumer pin matrix

```mermaid
flowchart TD
    P["solid-pod-rs workspace 0.5.0-alpha.24, the release line in SP-09.7<br/>../solid-pod-rs/Cargo.toml:15"]
    P --> AB
    P --> VC
    P --> NF
    AB["EXTERNAL: agentbox builds a PINNED solid-pod-rs-server binary through Nix for<br/>the native pod tier — version 0.5.0-alpha.24 at rev eb22d21, the v0.5.0-alpha.24 release commit<br/>(../project/agentbox/lib/solid-pod-rs.nix:66-72), with forge-full added unless the manifest's<br/>forge.enable is false (../project/agentbox/flake.nix:1726). The pin carries the alpha.23 and alpha.24 fixes and these earlier repairs: SP-GIT-02 commits A, B1 and B2, the hidden-object fetch<br/>refusal, the NIP-98 empty-body binding, the OIDC redirect check and the ACL-control fix.<br/>The server's Jev option stays local-only unless SOLID_POD_JEV_ALLOW_CLOUD=1 admits the proxy and the<br/>TypeSafe step (../solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs:153). See AB-08, AB-06 and ES-08."]
    VC["EXTERNAL: VisionClaw requires solid-pod-rs, -nostr, -idp and -server at 0.5.0-alpha.22,<br/>optional, superseding the former 0.4.0-alpha.15 pin<br/>(../project/Cargo.toml:222-223 and :243-246). See VC-26."]
    NF["EXTERNAL: nostr-rust-forum requires solid-pod-rs 0.5.0-alpha.24 as a CARET range on main,<br/>default-features = false, features = core (../nostr-rust-forum/Cargo.toml:188), locked at alpha.24<br/>(../nostr-rust-forum/Cargo.lock:4249-4250); the exact pin was dropped by owner decision 2026-10-18<br/>(../nostr-rust-forum/Cargo.toml:184-187). Its PR 85 records a differential over every ACL document<br/>the pod worker writes: no changed access decision in 744 cases (../nostr-rust-forum/CHANGELOG.md:152-153).<br/>See the nostr-rust-forum area."]
    DW["EXTERNAL: dreamlab-ai-website has no direct dependency. Its operator overlay pins<br/>nostr-bbs-core =1.0.0-beta.20 (../dreamlab-ai-website/forum-config/Cargo.toml:50), and its lock<br/>resolves that crate (../dreamlab-ai-website/forum-config/Cargo.lock:959-960) and solid-pod-rs<br/>0.5.0-alpha.24 (../dreamlab-ai-website/forum-config/Cargo.lock:1548-1549). See the dreamlab-ai-website area."]
    LAG["Read at agentbox 59b1aca and VisionClaw 4900ec6: agentbox is level with this workspace's<br/>alpha.24 (two commits behind 52aa126, one dependency-only, one docs-only); VisionClaw still requires alpha.22,<br/>two releases behind. The forum and the website overlay are level."]
    AB -.-> LAG
    VC -.-> LAG

    NF --> DW

    N["The forum's alpha.7 lag is long closed: it moved to alpha.10 for the<br/>full-key Multikey encoder and decoder (../solid-pod-rs/CHANGELOG.md:1475-1478)<br/>and is now required at 0.5.0-alpha.24 as a caret range on main. Every type intended for the edge tier<br/>compiles under core. A dependency bump alone does not change caller<br/>behaviour — wiring the edge ACL, audience and replay seams is separate work."]
    NF -.-> N
```
- **Open (ADR-2008, proposed):** the record makes closing the host/forum skew an exit criterion rather than a follow-up, with both consumers adopting one post-port version in lockstep (adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:90-93). D8 is still listed as not built after the 2026-10-02 port (adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:161-162), and nothing states which version the lockstep bump adopts, or who publishes it first.
- The record no longer contradicts the pins it lists: its D8 text still quotes the forum at `=0.5.0-alpha.7` (adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:90-93), but its 2026-10-02 Disposition names those pins as overtaken and restates them as workspace `0.5.0-alpha.10`, forum `=0.5.0-alpha.10`, host `0.4.0-alpha.15` (adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:130). agentbox's Nix build — now pinned at `0.5.0-alpha.24` (`../project/agentbox/lib/solid-pod-rs.nix:66`) — and the host's `0.5.0-alpha.22` requirement (`../project/Cargo.toml:243`) are versions the record does not mention.
- **Debt (resolved by the pins, kept for the record):** the rust-bitcoin port, the TXO stand-in deletion and the WebLedger receipt rework all shipped in 0.5.0-alpha.11 (../solid-pod-rs/CHANGELOG.md:1311). The deletion removes the public `AppState` field and the `--deposit-txo-standin` CLI flag (../solid-pod-rs/CHANGELOG.md:1372-1373), and `credit`/`debit` are now `pub(crate)` receipt-only (../solid-pod-rs/CHANGELOG.md:1400-1403), so a consumer pinned at alpha.10 or older would not run the current surface; none of the three in the matrix now is (agentbox `0.5.0-alpha.24`, host `0.5.0-alpha.22`, forum `0.5.0-alpha.24` locked at alpha.24 on main).
- **Debt (agentbox source pin, resolved):** At agentbox 59b1aca, the Nix pin is `eb22d21` (../project/agentbox/lib/solid-pod-rs.nix:72), the alpha.24 release this topic reads, so the earlier two-release lag is closed. A native pod built from it carries the SP-GIT-02 publication isolation and boot migrations recorded in SP-14, and the alpha.22 security lockfile changes (../solid-pod-rs/CHANGELOG.md:494-502). This source pin does not establish a rebuilt or activated image. agentbox still compiles `forge-full`, and therefore the mirror, by default (../project/agentbox/flake.nix:1726). ADR-2010 still says compiling `forge-full` does not prove held objects cannot be served (adr/ADR-2010-forge-and-mirror-are-on-in-shipped-builds.md:76-86).
- **Drift (ADR-2008 vs agentbox):** the record says agentbox's payments route proxies `{txo_uri, amount_sats}` to this server's `/pay/.deposit` and will surface the 501 (adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:165-166); `POST /v1/pay/deposit` now answers 501 `deposit-not-served` itself and points callers at the pod's own `/pay/.deposit` (../project/agentbox/management-api/routes/payments.js:278-304).
- **Tension (forum pin comment vs pin), partly resolved at the 2026-10-30 pins:** the forum manifest's note still says the build requires alpha.12 to be published (../nostr-rust-forum/Cargo.toml:181-183) while the requirement beneath it is `0.5.0-alpha.24` as a caret range (../nostr-rust-forum/Cargo.toml:188). The k256 half is resolved on main: alpha.18 puts `k256` 0.14 types in the public API of `did_nostr_types` (../solid-pod-rs/CHANGELOG.md:1005-1008) and the forum workspace now pins `k256` 0.14.0 (../nostr-rust-forum/Cargo.toml:104), so the bump and the range agree. Still open: the host manifest says its alpha.17 pin is "in lockstep with nostr-rust-forum" (../project/Cargo.toml:222-223) while the requirement beneath it is now alpha.22 and the forum main is on alpha.24.
- **Open (deployment, not source):** earlier revisions of this panel recorded that the running agentbox container was still on an older pin, and that the forum's production edge ran kit `9c36b60` with `k256` 0.13.4. Neither claim can be checked from source at these revisions, and this topic certifies no deployment.
- **Drift:** the VisionClaw manifest's comment still says the pod crates are a published dependency "at =0.5.0-alpha.17" in lockstep with the forum (../project/Cargo.toml:222-223), while the four requirements beneath it are `0.5.0-alpha.22` (../project/Cargo.toml:243-246).
- **Open (ADR-2010, accepted / complete / staged):** the record states agentbox and the host consume the forge only by their own decision and that VisionClaw needs a `/forge` adapter (adr/ADR-2010-forge-and-mirror-are-on-in-shipped-builds.md:55); the host manifest lists `solid-pod-rs-server` as an optional dependency (../project/Cargo.toml:246), and nothing records whether it ever enables a forge feature.
- Packaging hygiene since alpha.10: the core crate's manifest excludes `.claude-flow` agent runtime state from the published package (`crates/solid-pod-rs/Cargo.toml:15`, `f5a191e`, 2026-10-01).
- **Debt (resolved in alpha.11):** removing `credit` and `debit` from the public API was named in the record as the one deliberately breaking change in the estate and a semver-major event for this crate (adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:74-80, :100). It has now happened: both are `pub(crate)` receipt-only in 0.5.0-alpha.11 (../solid-pod-rs/CHANGELOG.md:1400-1403), so the pin matrix above is the surface that absorbed it. D5 remains not built (adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:161).

## SP-09.9 Repository governance and maintenance automation

```mermaid
flowchart LR
    CO["CODEOWNERS<br/>../solid-pod-rs/.github/CODEOWNERS:1"]
    DEP["dependabot<br/>../solid-pod-rs/.github/dependabot.yml:1"]
    DENYF["deny.toml — licences, advisories, bans, sources<br/>../solid-pod-rs/deny.toml:28"]
    TA["scripts/test-all.sh<br/>../solid-pod-rs/scripts/test-all.sh:1"]
    PC["scripts/parity-check.sh — strict parity must be >= 95%<br/>../solid-pod-rs/scripts/parity-check.sh:7"]
    SF["scripts/sync-fixtures.sh<br/>../solid-pod-rs/scripts/sync-fixtures.sh:1"]

    CO --> REVIEW["review routing"]
    DEP --> BUMP["dependency PRs"]
    DENYF --> CI["the cargo-deny job — SP-09.4"]
    TA --> LOCAL["local pre-PR loop"]
    PC --> LOCAL
    SF --> LOCAL

    N["parity-check counts rows in PARITY-CHECKLIST.md and computes strict parity:<br/>every table row starting with a number is a feature row, status is the 6th<br/>pipe-delimited field, and Shipped covers present, net-new, semantic-difference,<br/>present-by-absence, shared-gap, present (both absent) and test/conformance meta<br/>(../solid-pod-rs/scripts/parity-check.sh:10-13).<br/>DOC-DRIFT: the checklist now reports at most 97.9% strict, 280/286 in-scope rows, and calls that<br/>below the script's 95% threshold (crates/solid-pod-rs/PARITY-CHECKLIST.md:52), while the README<br/>says at most 91.4% over 300 rows (../solid-pod-rs/README.md:171): the two figures disagree."]
    PC -.-> N
```

- **Debt:** the CODEOWNERS "security-sensitive" rules name `/src/auth/`, `/src/oidc.rs` and `/src/wac.rs` from the repository root (../solid-pod-rs/.github/CODEOWNERS:18-20). Those paths do not exist; the code is under `crates/solid-pod-rs/src/`. The catch-all `*` rule routes the same team anyway (../solid-pod-rs/.github/CODEOWNERS:7), so review routing is unchanged, but the rules protect nothing of their own.
- **Debt:** both dependabot entries use `directory: "/crates/solid-pod-rs"` (../solid-pod-rs/.github/dependabot.yml:6, :44). The workflows live at the repository root's `.github/workflows`, so the github-actions entry probably scans nothing. The cargo entry names only the core crate's manifest. What Dependabot actually opens for this layout is service behaviour, not source.
- **Drift:** an older SP-10 R6 quoted 99.2% strict over 264 rows. The README now says at most 91.4% over 300 rows, rows closed through 2026-11-20 (../solid-pod-rs/README.md:171); the checklist's own figure differs (SP-09.9). This panel records the figures, not the repair.

## SP-09.10 What CI does NOT gate

```mermaid
flowchart TD
    GATED["gated by ci-required"]
    NG1["the server's forge feature — the core-crate matrix cannot enable it, and the workspace job<br/>runs siblings at DEFAULT features (every sibling default is empty, SP-01.9). Since the MSRV raise<br/>the forge CRATE is cargo-checked with its mirror feature on every run<br/>(../solid-pod-rs/.github/workflows/ci.yml:127), but not linted, tested or wired into the server."]
    NG2["the git feature end-to-end on pull requests — the CGI integration tests sit behind<br/>with-git-binary<br/>crates/solid-pod-rs-git/Cargo.toml:48"]
    NG3["the tls feature on pull requests — no matrix row builds it<br/>crates/solid-pod-rs-server/Cargo.toml:140"]
    NG4["deployed behaviour: no job starts the binary, exercises a real cache, or<br/>crosses a restart"]
    NG5["any out-of-repo consumer's conformance — the edge ACL resolver lives in<br/>nostr-rust-forum"]

    GATED -.-> NG1
    GATED -.-> NG2
    GATED -.-> NG3
    GATED -.-> NG4
    GATED -.-> NG5

    N["DIVERGENCE (baseline, 2026-09-05): the repo's evidence is IN-PROCESS test<br/>evidence at the working tree, produced with no network access. It does not<br/>establish deployed activation, behaviour observed through a real cache or<br/>across a restart, or conformance of any out-of-repo consumer."]
    NG4 -.-> N
    N2["The core crate has no forge, git or tls feature, so the core-crate all-features rows<br/>compile none of them. Only coverage runs every member with every feature<br/>(../solid-pod-rs/.github/workflows/ci.yml:227-230), and coverage is skipped on pull requests<br/>(../solid-pod-rs/.github/workflows/ci.yml:205). Forge, git with-git-binary and tls are therefore<br/>compiled and tested only after merge, on main pushes, the schedule or dispatch."]
    NG1 -.-> N2
```

## SP-09.11 Benches and the fuzz target — what each PR runs, and what only the scheduled job runs

```mermaid
flowchart TD
    subgraph BENCH["5 criterion benches, harness = false"]
        B1["storage_backend_bench — sequential PUT, random GET, list 10k<br/>crates/solid-pod-rs/benches/storage_backend_bench.rs:48"]
        B2["wac_eval_bench — simple, inherited, group membership<br/>crates/solid-pod-rs/benches/wac_eval_bench.rs:77"]
        B3["ldp_content_negotiation_bench — negotiate, parse, transcode<br/>crates/solid-pod-rs/benches/ldp_content_negotiation_bench.rs:33"]
        B4["nip98_verify_bench — valid and tampered tokens<br/>crates/solid-pod-rs/benches/nip98_verify_bench.rs:100"]
        B5["dpop_replay_bench — single-threaded and concurrent, needs dpop-replay-cache<br/>crates/solid-pod-rs/benches/dpop_replay_bench.rs:49"]
    end
    DECL["[[bench]] declarations<br/>crates/solid-pod-rs/Cargo.toml:378"]
    PR["build-test: cargo test --all-targets runs every bench target once in test mode<br/>../solid-pod-rs/.github/workflows/ci.yml:90"]
    FUZZ["fuzz_target over apply_sparql_patch<br/>crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs:6"]
    CI["ci-required — see SP-09.2"]
    SCH["fuzz-and-bench job, schedule or dispatch only<br/>../solid-pod-rs/.github/workflows/ci.yml:279"]

    DECL --> BENCH
    BENCH -- "every run, inside ci-required" --> PR
    PR --> CI
    BENCH -- "bench smoke at default features, each runs once<br/>../solid-pod-rs/.github/workflows/ci.yml:299" --> SCH
    FUZZ -- "60 s libFuzzer run<br/>../solid-pod-rs/.github/workflows/ci.yml:296" --> SCH
    SCH -. "not in the needs list" .-> CI

    N["Each bench guards a hot path a diagram elsewhere describes: B1 the Storage seam<br/>(SP-06.1), B2 the WAC evaluator (SP-04.7), B3 conneg (SP-03.10), B4 the NIP-98<br/>verifier (SP-05.2), B5 the DPoP replay cache (SP-05.7). dpop_replay_bench states<br/>the contract it defends — under 1 microsecond at 10k steady-state entries<br/>(crates/solid-pod-rs/benches/dpop_replay_bench.rs:4)."]
    BENCH -.-> N
    N2["Benches are not schedule-only. cargo test --all-targets includes bench targets, and<br/>criterion 0.5 runs each once when no --bench flag is passed. The four default-feature benches<br/>run on every build-test row, and dpop_replay_bench runs only in the all-features rows, because it<br/>requires dpop-replay-cache (crates/solid-pod-rs/Cargo.toml:397). The scheduled smoke passes no<br/>features, so it skips dpop_replay_bench. Neither run checks the 1 microsecond contract. The fuzz<br/>target is the surface only the schedule runs: outside ci-required, a panic can reach main before<br/>the next Monday run."]
    CI -.-> N2
```

## SP-09.12 The SPARQL-Update fuzz contract

```mermaid
flowchart TD
    IN["fuzz_target!(|data: &[u8]|)<br/>crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs:6"]
    UTF{"valid UTF-8?<br/>crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs:11"}
    SKIP["return — not an interesting input"]
    CAP{"len > SPARQL_UPDATE_MAX_BYTES?<br/>crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs:16"}
    ASSERT["ASSERT the library returns Err, never panics<br/>crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs:20"]
    PARSE["exercise the spargebra parser below the cap<br/>crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs:26"]
    LIM["SPARQL_UPDATE_MAX_BYTES = 1 MiB<br/>solid-pod-rs/src/ldp.rs:1286"]

    IN --> UTF
    UTF -- no --> SKIP
    UTF -- yes --> CAP
    CAP -- yes --> ASSERT
    CAP -- no --> PARSE
    LIM --> CAP

    N["The target encodes TWO properties, not one: oversized input must be REJECTED<br/>(a positive assertion), and in-cap input must either succeed or error — never<br/>panic. A panic in a PATCH parser is reachable from an authenticated write<br/>(SP-03.5), so this is a security surface rather than a robustness nicety."]
    ASSERT -.-> N
    N2["The size cap is the first line of defence and the fuzzer deliberately spends<br/>most of its budget BELOW it<br/>(crates/solid-pod-rs/fuzz/fuzz_targets/sparql_update.rs:9) — fuzzing above the<br/>cap would only re-test the guard."]
    PARSE -.-> N2
    N3["DOC-DRIFT: docs/benchmarks.md opens 'Four criterion-based benches'<br/>(crates/solid-pod-rs/docs/benchmarks.md:3) and its Running section lists four<br/>(:11 to :14). There are FIVE bench files and five [[bench]] declarations —<br/>dpop_replay_bench (crates/solid-pod-rs/Cargo.toml:394) is in neither."]
    IN -.-> N3
```

- **Open:** the scheduled run passes only `-max_total_time=60` (../solid-pod-rs/.github/workflows/ci.yml:296), and the fuzz crate ships no seed corpus. libFuzzer's documented default input length in that case is a few kilobytes, so the over-cap ASSERT branch is probably never reached by this job. Whether it is reached is runtime behaviour this source review did not observe.
