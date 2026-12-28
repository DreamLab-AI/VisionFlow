---
id: DW-05
title: CI gates — rust-ci, KIT_REF pin guard, playwright, config mirrors
area: dreamlab-ai-website
aliases:
  DW-05.11: DW-05.12
  DW-05.10: DW-05.12
  DW-05.8: DW-05.12
governing:
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
adrs: [ADR-2004, ADR-2005]
sources:
  - ../dreamlab-ai-website/.github/workflows/ci.yml
  - ../dreamlab-ai-website/.github/workflows/test-and-lint.yml
  - ../dreamlab-ai-website/.github/workflows/rust-ci.yml
  - ../dreamlab-ai-website/.github/workflows/kit-pin-guard.yml
  - ../dreamlab-ai-website/.github/workflows/set-worker-secrets.yml
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../dreamlab-ai-website/.github/workflows/docs-update.yml
  - ../dreamlab-ai-website/tests/forum-smoke.spec.ts
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
  - ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md
  - ../dreamlab-ai-website/scripts/dream-kit-pin-guard.sh
  - ../dreamlab-ai-website/scripts/lib/pin-parity.mjs
  - ../dreamlab-ai-website/scripts/pin-parity.mjs
  - ../dreamlab-ai-website/scripts/__tests__/pin-parity.test.mjs
  - ../dreamlab-ai-website/scripts/__tests__/dream-kit-pin-guard.test.mjs
  - ../dreamlab-ai-website/scripts/__tests__/deploy-subset-of-ci.test.mjs
  - ../dreamlab-ai-website/scripts/__tests__/helpers/fixture-repo.mjs
  - ../dreamlab-ai-website/scripts/__tests__/kit-ref-sites.test.mjs
  - ../dreamlab-ai-website/CLAUDE.md
  - ../dreamlab-ai-website/docs/adr/ADR-2004-kit-pin-version-and-sha-lockstep.md
  - ../dreamlab-ai-website/forum-config/Cargo.toml
  - ../dreamlab-ai-website/scripts/check-no-v1-endpoints.mjs
  - ../dreamlab-ai-website/package.json
verified_commit: 46730393c543b832f7b379ab4dc3cb4144b266e2
---

**28 Dec 2026 · [dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website/compare/46730393c543b832f7b379ab4dc3cb4144b266e2...2ddf2e7598da)** Deployment checks out forum kit a853cfe4 (beta.29). The website also mirrors to thedreamlab.uk. Earlier kit hashes in the diagrams identify prior releases.

## DW-05.2 `rust-ci.yml` — manual-only gate against the upstream kit
```mermaid
flowchart LR
    TRIG["workflow_dispatch only<br/>rust-ci.yml:9<br/>kit source lives in a separate repo"] --> CLONE["clone nostr-rust-forum at KIT_REF<br/>rust-ci.yml:20"]
    CLONE --> FMT["fmt: cargo fmt kit --check"]
    CLONE --> CLIPPY["clippy (advisory): warnings reported, not enforced<br/>rust-ci.yml:39-62"]
    CLONE --> TN["test-native: 5 kit crates<br/>-p nostr-bbs-{core,auth-worker,pod-worker,preview-worker,search-worker}<br/>+ relay-worker --features test-exports<br/>rust-ci.yml:84-93"]
    CLONE --> TW["test-wasm: cargo test --target wasm32-unknown-unknown<br/>-p nostr-bbs-core --no-run<br/>rust-ci.yml:118"]
    CLONE --> CWC["check-wasm-client: cargo check<br/>-p nostr-bbs-forum-client, wasm32 target<br/>rust-ci.yml:142"]
```
- `rust-ci.yml:4-6` states the division of labour explicitly: "Triggered by workflow_dispatch (manual) since kit source lives in a separate repo. The test-and-lint.yml workflow covers forum-config/ on every push/PR automatically" — `forum-config/` gets automatic gating (DW-05.3); the kit itself only gets this manual, advisory-clippy check. **Drift:** "on every push/PR" is no longer literal: `test-and-lint.yml` has no `push` trigger (`test-and-lint.yml:20-21,23-30`), so it runs on pull requests (`test-and-lint.yml:29-30`) and, for main, only as the `workflow_call` gate inside `deploy.yml` and `workers-deploy.yml` (`deploy.yml:142-145`), whose own path filters decide whether it runs at all.

## DW-05.12 The kit pin at 4673039 — 9b551c1 and the beta.23 crates
```mermaid
flowchart TB
    SITES["KIT_REF is 9b551c1d4419 at the three pin sites<br/>.github/workflows/deploy.yml:139<br/>.github/workflows/workers-deploy.yml:42<br/>.github/workflows/rust-ci.yml:20"]
    REC["CANONICAL_KIT_SHA in the compatibility record is the same commit<br/>docs/architecture/kit-compatibility-record.md:30"]
    VER["CANONICAL_KIT_VERSION is 1.0.0-beta.23, the four exact crate pins match<br/>docs/architecture/kit-compatibility-record.md:31<br/>forum-config/Cargo.toml:52-55"]
    CHK["checkKitPins: three sites identical, then equal to the record<br/>scripts/lib/pin-parity.mjs:207<br/>scripts/lib/pin-parity.mjs:223"]
    SWEEP["every workflow that defines a KIT_REF must agree and be 40-hex<br/>scripts/__tests__/kit-ref-sites.test.mjs:28"]
    ROW["row text: kit #202 to #204, then the earlier pins back to 8cd5701 as history - the row is not compared<br/>docs/architecture/kit-compatibility-record.md:26"]
    PARA["9b551c1 has a dated paragraph that names the revert target<br/>docs/architecture/kit-compatibility-record.md:40"]
    SITES --> CHK
    REC --> CHK
    SITES --> SWEEP
    REC --> VER
    CHK -.-> ROW
    ROW --> PARA
    DOCS["DOC-DRIFT: BASELINE-architecture and ADR-2004 still name 3307b8d and beta.22, outside the gate, see DW-06.13<br/>docs/BASELINE-architecture.md:118<br/>docs/adr/ADR-2004-kit-pin-version-and-sha-lockstep.md:134"]
    CHK -.-> DOCS
```
- **What it shows:** successor to the frozen DW-05.11. Since 5dc4c64 the three workflow sites and the record moved together through the beta.21, beta.22 and beta.23 release pins to kit `9b551c1` (kit #202 to #204, the delegated Stratum workspace panel); the dated paragraph is `docs/architecture/kit-compatibility-record.md:40-46`, and the crate pins moved from beta.20 to beta.23 (`forum-config/Cargo.toml:52-55`).
- **Tension:** `git diff 8cd5701 9b551c1` in the kit repository changes four files under `crates/nostr-bbs-config` (stricter `[stratum]` session-target validation) at the same manifest version, so the crates.io beta.23 `nostr-bbs-config` that `forum-config`'s tests link differs in source from the kit-source copy that `deploy.yml` runs as `forum-env` (`deploy.yml:350`), while the record says the four libraries stay at beta.23 (`docs/architecture/kit-compatibility-record.md:40-46`).
- **Drift:** `docs/adr/ADR-2004-kit-pin-version-and-sha-lockstep.md:130-135` and `docs/BASELINE-architecture.md:110,118` record the beta.22 pin state, and `pin-parity` compares neither (`scripts/lib/pin-parity.mjs:194-225`).

## DW-05.13 The endpoint job also rejects retired v1 worker hosts
```mermaid
flowchart TB
    JOB["ci.yml endpoint-check job, two steps<br/>.github/workflows/ci.yml:232<br/>.github/workflows/ci.yml:241"]
    EFF["check-effective-endpoints.mjs --github<br/>.github/workflows/ci.yml:242"]
    V1["check-no-v1-endpoints.mjs, new step<br/>.github/workflows/ci.yml:243<br/>.github/workflows/ci.yml:244"]
    RX["V1_HOST: a v1 worker name followed by .solitary-paper-764d<br/>scripts/check-no-v1-endpoints.mjs:22"]
    TRK["scans every git-tracked file<br/>scripts/check-no-v1-endpoints.mjs:61"]
    ALW["allow-list: archive, sprint, estate-closeout, prd, audit packs, the guard and its tests<br/>scripts/check-no-v1-endpoints.mjs:24<br/>scripts/check-no-v1-endpoints.mjs:32"]
    EXIT["any hit exits 1, otherwise prints ok<br/>scripts/check-no-v1-endpoints.mjs:72<br/>scripts/check-no-v1-endpoints.mjs:78"]
    PKG["npm run check:endpoints<br/>package.json:32"]
    GATE["test-and-lint.yml endpoints step runs only the effective-endpoint check<br/>.github/workflows/test-and-lint.yml:75<br/>.github/workflows/test-and-lint.yml:78"]
    JOB --> EFF
    JOB --> V1
    V1 --> RX
    V1 --> TRK
    V1 --> ALW
    V1 --> EXIT
    PKG --> V1
    GATE -.-> EFF
```
- **What it shows:** after the v1 workers were retired from live code (`6150ae70`), the CI endpoint job gained a guard that fails on any tracked file naming a v1 host, because the v1 hosts still accept writes that do nothing visible (`scripts/check-no-v1-endpoints.mjs:2-6`); `ci-pass` requires the job (`.github/workflows/ci.yml:278`).
- **Debt:** the reusable pre-deploy gate does not run this guard (`.github/workflows/test-and-lint.yml:75-83`), so a v1 host reaching `main` is rejected by the pull-request `ci.yml` run but not by the deploy gate.
