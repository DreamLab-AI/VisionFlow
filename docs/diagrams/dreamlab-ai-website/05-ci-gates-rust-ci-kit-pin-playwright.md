---
id: DW-05
title: CI gates — rust-ci, KIT_REF pin guard, playwright, config mirrors
area: dreamlab-ai-website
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

## DW-05.1 `ci.yml` — the ten-job PR/push gate and its aggregator

> **Superseded** by DW-05.9 at 389a644 (frozen at e255b2b).

```mermaid
flowchart TB
    TRIG["push/PR to main, paths: src/**, forum-config/**,<br/>.github/workflows/**, scripts/**, dream.config.json<br/>ci.yml:11-63 — deliberately broad, see note"] --> NL["node-lint: eslint"]
    TRIG --> NT["node-test: vitest run"]
    TRIG --> NB["node-build: npm run build, stub Nostr VITE_* env, no Supabase stubs"]
    TRIG --> NA["node-audit: npm audit high, continue-on-error"]
    TRIG --> PC["pin-check: scripts/pin-parity.mjs --github"]
    TRIG --> EC["endpoint-check: scripts/check-effective-endpoints.mjs --github"]
    TRIG --> CM["config-mirrors: scripts/check-config-mirrors.mjs --github, see DW-03.5"]
    TRIG --> RF["rust-fmt: cargo fmt forum-config --check"]
    TRIG --> RC["rust-clippy: cargo clippy forum-config -D warnings"]
    TRIG --> RT["rust-test: cargo test forum-config"]
    NL & NT & NB & NA & PC & EC & CM & RF & RC & RT --> PASS["ci-pass aggregator<br/>ci.yml:266-310 — single required status check"]
    PASS -->|any != success| BLOCK["::error:: one or more required jobs did not succeed"]
```
- `ci.yml:14-37` (push) and its mirror `ci.yml:40-62` (pull_request) deliberately enumerate `.github/workflows/**` and `scripts/**` as trigger paths, not just the three `KIT_REF` pin sites: pin-check sweeps ALL workflow files for tag-pinned actions, so any workflow edit can break it — narrower path filters previously let `kit-pin-guard.yml` carry an unpinned `actions/checkout@v4` without re-running the gate that rejects it (2026-09-06 incident, `ci.yml:26-30` comment).
- `rust-clippy` here is `-D warnings` (blocking, `ci.yml:169-186`) — unlike `rust-ci.yml`'s clippy job against the kit, which is explicitly advisory (DW-05.2).
- Playwright/E2E specs (`playwright.config.ts`, `tests/forum-smoke.spec.ts`) are deliberately NOT wired into `ci.yml`, `test-and-lint.yml` or any gate job in this tree — `CLAUDE.md:63-64` documents `npx playwright test` as a manual command requiring a running deployment; `forum-smoke.spec.ts:404-410` is the only spec asserting workers return scoped CORS, cited by `BASELINE-architecture.md:100`.
- `set-worker-secrets.yml` (`workflow_dispatch` only, `set-worker-secrets.yml:12-13`) is a one-shot operator push of secrets via the CF Workers Secrets API: `NATIVE_POD_URL`, `NATIVE_POD_ADMIN_KEY`, `PRF_SERVER_SECRET` and `ADMIN_PUBKEYS` to `dreamlab-auth-api` (`set-worker-secrets.yml:3-10`), in a second job `VAPID_PRIVATE_KEY` to `dreamlab-nostr-relay` for content-free Web Push (`set-worker-secrets.yml:119-144`), and, in a third job added since this topic's previous stamp, `TYPESAFE_API_KEY` (the SubQ key it replaced is gone) to `dreamlab-search-api`, `dreamlab-nostr-relay` and, since 2026-10-30, `dreamlab-auth-api` through a three-entry matrix (`set-worker-secrets.yml:154-157`) that waits for the other two secret jobs and does not fail fast (`set-worker-secrets.yml:147-155`), failing the job when the GH secret is empty (`set-worker-secrets.yml:167-170`), reading the value from the environment rather than argv and retrying a Cloudflare 409 up to five times (`set-worker-secrets.yml:171-184`); the pipeline never generates these values and the `PUT` is idempotent. Of the auth-worker four, the deploy-time step "Validate required auth-worker secrets are set" (`workers-deploy.yml:302`) requires only `PRF_SERVER_SECRET` and `ADMIN_PUBKEYS` (`workers-deploy.yml:320-331`) and only warns on the two `NATIVE_POD_*` secrets (`workers-deploy.yml:332-337`) — **Drift:** the workflow header says "All four are validated by the workers-deploy.yml pre-deploy gate" (`set-worker-secrets.yml:8`); the new System One credential has its own presence-only step, "Validate public System One credential", which runs for the `search-worker` and `relay-worker` matrix entries only (`workers-deploy.yml:288-289`) and fails the deploy when `wrangler secret list` does not name `TYPESAFE_API_KEY` (`workers-deploy.yml:297-300`), so the auth worker, which now needs the same secret for its rationale check, is provisioned but not checked at deploy time (**Debt:** a missing key there degrades silently to an unavailable result). **Drift:** the `set-worker-secrets.yml` header still describes the whole workflow as writing four secrets to the `dreamlab-auth-api` Worker (`set-worker-secrets.yml:3-10`), while the file now provisions a different secret to three Workers (`set-worker-secrets.yml:146-184`); the VAPID job already outgrew that header, and the System One job widens the gap.
- `docs-update.yml` is the one workflow with `contents: write` in this tree: a Sunday 22:00 UTC cron (`docs-update.yml:4-6`) that only ever proposes changes — `update-timestamps` opens a PR on `docs/auto-update-timestamps` rather than committing to `main` (`docs-update.yml:59-72`), and a second `check-outdated` job flags docs with `last_updated` >90 days old into a deduplicated rolling issue rather than spamming new ones (`docs-update.yml:126-128` names prior duplicate issues #35/#37/#39/#40 as the reason).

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

## DW-05.3 `test-and-lint.yml` — the reusable pre-deploy gate, fixed 2026-09-05

> **Superseded** by ET-15.3 at 275c02b (frozen at 46730393c543).

```mermaid
sequenceDiagram
    autonumber
    participant CALLER as deploy.yml / workers-deploy.yml<br/>uses: workflow_call
    participant GATE as gate job<br/>test-and-lint.yml:40
    participant STEPS as pins, endpoints, mirrors,<br/>vitest, react_build, rust_fmt, rust_test<br/>each `if: always()`, id-tracked
    participant SUM as Summary step<br/>test-and-lint.yml:142-177
    CALLER->>GATE: workflow_call
    GATE->>STEPS: run every gate step regardless of prior failure
    STEPS-->>SUM: steps.<id>.outcome for each
    SUM->>SUM: FAILED = any outcome != success<br/>test-and-lint.yml:165-170
    SUM-->>CALLER: passed=true only if FAILED is empty<br/>test-and-lint.yml:171,176 (171 is the false branch)
    CALLER->>CALLER: needs.gate.outputs.passed == 'true'<br/>required in addition to needs:[gate]
    Note over STEPS: DOC-DRIFT: the Rust gates comment says the kit crates are published as nostr-bbs-* v3.0.0-rc4,<br/>test-and-lint.yml:106-108, while the overlay links =1.0.0-beta.23, forum-config/Cargo.toml:52-55
```
- INVARIANT: `test-and-lint.yml:1-17` documents two closed defects (ADR-2002/2003 closeout, 2026-09-05): (1) it previously ran no unit tests at all — Vitest lived only in the separate `ci.yml`, which `deploy.yml` does not depend on, so a red suite never blocked a deploy; (2) the final step wrote `passed=true` unconditionally under `if: always()`, so the output was true even when an earlier step had failed.
- `deploy.yml:156-158` and `workers-deploy.yml:55-57` (the `deploy-rust` job; the old `provision-kv` job no longer exists) both check `needs.gate.outputs.passed == 'true'` explicitly, not merely `needs: [gate]` — the comment notes this is deliberate: requiring the gate's own verdict means a future change that makes a gate step non-blocking cannot quietly re-open the publication path.
- DOC-DRIFT: `docs/BASELINE-architecture.md:208` (estate closeout, dated 2026-09-04) claims "CI has a Vitest/pin/admin aggregator, while deployment uses a separate reusable gate without Vitest" — that description predates the fix `test-and-lint.yml`'s own header documents as landing 2026-09-05 (one day later); as of this verified commit, `test-and-lint.yml` DOES run Vitest (`id: vitest`, `test-and-lint.yml:88-91`) and its `passed` output is a real aggregation, not a constant.

## DW-05.4 `kit-pin-guard.yml` — pin-parity as its own gate

> **Superseded** by ET-15.3 at 275c02b (frozen at 46730393c543).

```mermaid
sequenceDiagram
    autonumber
    participant T as trigger: PR, push to main, workflow_dispatch<br/>kit-pin-guard.yml:3-7
    participant J as pin-parity job<br/>kit-pin-guard.yml:13
    participant S as scripts/dream-kit-pin-guard.sh
    T->>J: checkout, setup-node 20
    J->>S: bash scripts/dream-kit-pin-guard.sh
    S-->>J: stdout containing PIN-DRIFT or PIN-PARITY-OK
    alt output contains PIN-DRIFT
        J->>J: ::error:: align KIT_REF in deploy.yml/workers-deploy.yml/rust-ci.yml,<br/>crate versions in forum-config/Cargo.toml,<br/>CANONICAL_* in kit-compatibility-record.md<br/>exit 1
    else no PIN-PARITY-OK token found
        J->>J: ::error:: pin-parity emitted no verdict token, exit 1
    end
```
- **Drift (corrected):** this bullet once called the guard narrower than `ci.yml`'s `pin-check` job. The wrapper now just runs `node scripts/pin-parity.mjs` (`scripts/dream-kit-pin-guard.sh:27-28`), the same evaluator `pin-check` runs with `--github` (`ci.yml:225`), and without `--skip-actions` that evaluator also sweeps workflow Action SHA pins (`scripts/pin-parity.mjs:57-60`). The two gates differ in trigger set and annotation style, not in what they check. Node 20 is pinned because the guard "delegates to scripts/pin-parity.mjs" (`kit-pin-guard.yml:18-19`).

## DW-05.8 Pin-parity fixtures derive the pin from the live record

> **Superseded** by DW-05.10 at 389a644 (frozen at e255b2b).

```mermaid
sequenceDiagram
    autonumber
    participant REC as kit-compatibility-record<br/>docs/architecture/kit-compatibility-record.md:31
    participant PP as pin-parity tests<br/>scripts/__tests__/pin-parity.test.mjs:24
    participant FX as makeFixtureRepo<br/>scripts/__tests__/helpers/fixture-repo.mjs:43
    participant CK as checkKitPins<br/>scripts/lib/pin-parity.mjs:190
    PP->>REC: read the record at REPO_ROOT, scripts/__tests__/pin-parity.test.mjs:24
    REC-->>PP: CANONICAL_KIT_VERSION and the four resolved-checksum lines
    PP->>PP: LIVE_VERSION, LIVE_CORE_CHECKSUM, LIVE_MESH_CHECKSUM, scripts/__tests__/pin-parity.test.mjs:25-27
    PP->>FX: copy the live tree, corrupt one derived fact, scripts/__tests__/pin-parity.test.mjs:190-199
    FX-->>PP: fixture root, scripts/__tests__/helpers/fixture-repo.mjs:54
    PP->>CK: check the fixture, scripts/lib/pin-parity.mjs:190
    CK->>CK: also fail any nostr-bbs- crate in the lockfile that is not on KIT_CRATES, scripts/lib/pin-parity.mjs:284-293
    CK-->>PP: not ok, an error naming the corrupted fact
    Note over PP,FX: INVARIANT: no fixture hard-codes a kit version or<br/>checksum, so a kit bump cannot make a drift test<br/>stop failing, scripts/__tests__/pin-parity.test.mjs:24-27
```
- `checkKitPins` also counts `[[package]]` blocks per kit crate (`countKitPackageBlocks`, `scripts/lib/pin-parity.mjs:118`; the error `is resolved N times`, `scripts/lib/pin-parity.mjs:299-307`), because `parseLockfileResolved` keeps only the last block per name (`scripts/lib/pin-parity.mjs:103`) and a stale transitive requirement can resolve a second, older beta beside the pin; a fixture appends a `beta.8` block and expects drift (`scripts/__tests__/pin-parity.test.mjs:270-277`). The record side has the same twin: `countRecordResolvedLines` (`scripts/lib/pin-parity.mjs:174`) makes `checkKitPins` reject a record that carries two resolved-checksum lines for one crate (`scripts/lib/pin-parity.mjs:370-378`), because `parseRecord` keeps only the last (`scripts/lib/pin-parity.mjs:161-163`; fixture `scripts/__tests__/pin-parity.test.mjs:306-315`). `scripts/__tests__/deploy-subset-of-ci.test.mjs:1-8` adds a static guard that every `deploy.yml` path filter is covered by a `ci.yml` filter.
- New since the previous stamp, a third sweep covers what both counts miss: `findKitFamilyPackages` (`scripts/lib/pin-parity.mjs:138`) collects every lockfile `[[package]]` whose name starts with `nostr-bbs-` (`scripts/lib/pin-parity.mjs:47,144`), and `checkKitPins` fails any such crate that is not on `KIT_CRATES` (`scripts/lib/pin-parity.mjs:284-293`). It is needed because `parseLockfileResolved` and `countKitPackageBlocks` both skip names outside `KIT_CRATES` (`scripts/lib/pin-parity.mjs:99,124`), so a kit crate arriving only transitively, never named in the manifest, was invisible to every exact-pin, checksum and record comparison. The sweep reads package blocks, not text, so a name that only appears in another package's `dependencies` list is not family drift (`scripts/__tests__/pin-parity.test.mjs:129-155`); the fixture inserts a `nostr-bbs-agent-tools` block and expects `kit-family crate nostr-bbs-agent-tools` (`scripts/__tests__/pin-parity.test.mjs:337-355`). The kit pin moved nine times from 2026-11-21 to 2026-11-22 (website PRs #89 to #96 and #99): `KIT_REF` is now `fd31193090a29471972bd408e07a7e5b8654f087` in all three pin sites (`.github/workflows/deploy.yml:131`, `.github/workflows/workers-deploy.yml:45`, `.github/workflows/rust-ci.yml:20`) and `CANONICAL_KIT_SHA` matches it (`docs/architecture/kit-compatibility-record.md:30`), while `CANONICAL_KIT_VERSION` is `1.0.0-beta.20` (`docs/architecture/kit-compatibility-record.md:31`). The SHA is tagged `v1.0.0-beta.21-rc.3`, so it runs ahead of the published crates; the record says the library crates are unchanged since the beta.20 release (`docs/architecture/kit-compatibility-record.md:26,40,44`), and no file under the four library crate directories differs between the release commit `d423833` and `fd31193`. Each repin has its own dated paragraph with a rollback (`docs/architecture/kit-compatibility-record.md:40-56`); the 2026-10-30 note that a pin update "is not a deployment receipt" still stands (`docs/architecture/kit-compatibility-record.md:62-68`). pin-parity still compares only `CANONICAL_KIT_SHA`, not the row's branch/tag column (`docs/architecture/kit-compatibility-record.md:26`), so that column could drift unseen.
- The wrapper suite derives the same two facts independently (`scripts/__tests__/dream-kit-pin-guard.test.mjs:23-24`) and drives them through `scripts/dream-kit-pin-guard.sh`, so the thin wrapper and the gate it delegates to are both exercised against the live record rather than against a snapshot of it. **Drift (closed):** the pin rule used to credit `kit-ref-sites.test.mjs` with checking `CANONICAL_KIT_SHA`; it now gives the record comparison to `pin-parity.mjs` and the three-site agreement to the test (`CLAUDE.md:254-257`). The comparison with `KIT_REF` is in `checkKitPins` (`scripts/lib/pin-parity.mjs:223-225`); `kit-ref-sites.test.mjs` never reads the record. It binds every workflow that defines a `KIT_REF`, enumerated pin site or not, to one full 40-hex SHA (`scripts/__tests__/kit-ref-sites.test.mjs:1-7,27-47`).
- **Debt:** `scripts/dream-kit-pin-guard.sh:9-18` records the cost already paid for the previous shape — a verbatim shell transcription of the evaluator reported `PIN-DRIFT-RECORD-VER` against a correctly pinned repository once the manifest moved to exact `=` pins, and never opened `forum-config/Cargo.lock` at all.
- **Invariant:** the guard prints `PIN-PARITY-OK` or `PIN-DRIFT` and always exits 0 (`scripts/dream-kit-pin-guard.sh:20-22`); enforcement lives in `kit-pin-guard.yml`, so changing the exit code here silently disarms the gate.

## DW-05.9 The deploy-time System One credential check covers the auth worker

> **Superseded** by ET-15.1 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    SET["set-worker-secrets.yml writes TYPESAFE_API_KEY to the relay and auth Workers, a two-entry matrix<br/>set-worker-secrets.yml:122<br/>set-worker-secrets.yml:139"]
    EMPTY["an empty GH secret fails the job<br/>set-worker-secrets.yml:132"]
    GATE["workers-deploy.yml step 'Validate public System One credential'<br/>workers-deploy.yml:179"]
    COND["runs for the auth-worker matrix entry only<br/>workers-deploy.yml:180"]
    LIST["wrangler secret list, then jq looks for the name<br/>workers-deploy.yml:187<br/>workers-deploy.yml:188"]
    FAIL["missing: ::error:: and exit 1, deploy blocked<br/>workers-deploy.yml:189"]
    AUTH["auth-worker also needs PRF_SERVER_SECRET and ADMIN_PUBKEYS<br/>workers-deploy.yml:208"]
    HAND["the relay is deployed by hand, so its copy of the key is not checked here<br/>workers-deploy.yml:9"]
    SET --> EMPTY
    SET --> GATE
    GATE --> COND --> LIST --> FAIL
    COND --> AUTH
    GATE -.-> HAND
    CMT["DOC-DRIFT: the comment above the System One step describes the PRF check that follows it<br/>workers-deploy.yml:174<br/>workers-deploy.yml:178"]
    GATE -.-> CMT
```
- **What it shows:** the auth worker, which needs the Typesafe key for its rationale check, is checked at deploy time as well as provisioned; the step's `if:` is `matrix.config == 'auth-worker'` (`workers-deploy.yml:180`) because the deploy matrix holds only auth, pod and preview (`workers-deploy.yml:66-75`), with the relay deployed by hand and search not provisioned (`workers-deploy.yml:9-14`). The check no longer runs for a search-worker or relay-worker entry because neither is in the matrix; the v1 hosts are guarded separately, see DW-05.13.
- **Why it is this way:** a missing key degrades a Worker silently at request time, so ADR-2005's fail-closed rule puts the presence check before `wrangler deploy` (`workers-deploy.yml:222`). The check reads names only (`workers-deploy.yml:187`), never values. The `set-worker-secrets.yml` header now lists each Worker's secrets and what it leaves out (VAPID, media-ticket and native-pod keys), so the old header drift is gone (`set-worker-secrets.yml:3-25`), and the required-secret loop checks the two auth names it provisions, with no native-pod warning left (`workers-deploy.yml:204-212`).

## DW-05.10 The kit pin after the 2026-11-23 repin
> **Superseded** by DW-05.11 at 5dc4c64 (frozen at 389a644).

```mermaid
flowchart TB
    SITES["KIT_REF is 8a0ca418b9f1 at the three pin sites<br/>.github/workflows/deploy.yml:131<br/>.github/workflows/workers-deploy.yml:45<br/>.github/workflows/rust-ci.yml:20"]
    REC["CANONICAL_KIT_SHA in the compatibility record is the same commit<br/>docs/architecture/kit-compatibility-record.md:30"]
    VER["CANONICAL_KIT_VERSION stays 1.0.0-beta.20<br/>docs/architecture/kit-compatibility-record.md:31"]
    CHK["checkKitPins: three sites identical, then equal to the record<br/>scripts/lib/pin-parity.mjs:207<br/>scripts/lib/pin-parity.mjs:223"]
    SWEEP["every workflow that defines a KIT_REF must agree and be 40-hex<br/>scripts/__tests__/kit-ref-sites.test.mjs:28"]
    ROW["the row's branch or tag text is not compared<br/>docs/architecture/kit-compatibility-record.md:26"]
    SITES --> CHK
    REC --> CHK
    SITES --> SWEEP
    REC --> VER
    CHK -.-> ROW
    DOCS["DRIFT: BASELINE-architecture and ADR-2004 still name fd31193,<br/>and no gate reads them, see DW-06.11<br/>docs/BASELINE-architecture.md:118<br/>docs/adr/ADR-2004-kit-pin-version-and-sha-lockstep.md:134"]
    CHK -.-> DOCS
```
- **What it shows:** the repin of 2026-11-23 moved the workflows and the record together (`docs/architecture/kit-compatibility-record.md:40` is its dated paragraph). The commit is kit `main` four commits after `v1.0.0-beta.21-rc.3`, and no file under the four library crate directories differs between the beta.20 release commit `d423833` and `8a0ca41` (checked with `git diff` in the kit repository), so the exact crate pins did not move.
- **Why it is this way:** ADR-2004 keeps the version pin and the SHA pin in lockstep and gates the three workflow sites plus the record (`scripts/lib/pin-parity.mjs:194-225`). The 2026-10-30 note that a pin update "is not a deployment receipt" still stands (`docs/architecture/kit-compatibility-record.md:64-70`). **Drift:** the two prose records of the pin are outside the gate.

## DW-05.11 The kit pin after the 2026-11-24 repin to de31aaa
> **Superseded** by DW-05.12 at 4673039 (frozen at 5dc4c64).

```mermaid
flowchart TB
    SITES["KIT_REF is de31aaa6e6c6 at the three pin sites<br/>.github/workflows/deploy.yml:131<br/>.github/workflows/workers-deploy.yml:45<br/>.github/workflows/rust-ci.yml:20"]
    REC["CANONICAL_KIT_SHA in the compatibility record is the same commit<br/>docs/architecture/kit-compatibility-record.md:30"]
    VER["CANONICAL_KIT_VERSION stays 1.0.0-beta.20<br/>docs/architecture/kit-compatibility-record.md:31"]
    CHK["checkKitPins: three sites identical, then equal to the record<br/>scripts/lib/pin-parity.mjs:207<br/>scripts/lib/pin-parity.mjs:223"]
    SWEEP["every workflow that defines a KIT_REF must agree and be 40-hex<br/>scripts/__tests__/kit-ref-sites.test.mjs:28"]
    ROW["row text: main at de31aaa, kit 95 grant paging plus kit 102 actor tag,<br/>before that c8b8c4e then 8a0ca41 - the row is not compared<br/>docs/architecture/kit-compatibility-record.md:26"]
    PARA["c8b8c4e has a dated paragraph with a rollback<br/>docs/architecture/kit-compatibility-record.md:40"]
    NOPARA["DRIFT: de31aaa has no dated paragraph and no rollback line,<br/>unlike c8b8c4e, 8a0ca41 and fd31193 before it<br/>docs/architecture/kit-compatibility-record.md:40-42"]
    SITES --> CHK
    REC --> CHK
    SITES --> SWEEP
    REC --> VER
    CHK -.-> ROW
    ROW --> PARA
    ROW -.-> NOPARA
    DOCS["DRIFT: BASELINE-architecture and ADR-2004 still name fd31193, outside the gate, see DW-06.12<br/>docs/BASELINE-architecture.md:118<br/>docs/adr/ADR-2004-kit-pin-version-and-sha-lockstep.md:134"]
    CHK -.-> DOCS
```
- **What it shows:** website PR #101 (`5dc4c64`) moved the three workflow sites and the record together from `c8b8c4e` (pinned at `39d7043f`) to kit `de31aaa`, the forum client's grant-backlog paging (kit #95) plus the kind-38000 actor tag (kit #102). The row says library crates are unchanged at 1.0.0-beta.20 (`docs/architecture/kit-compatibility-record.md:26`).
- **Tension:** unlike the earlier repins, `git diff d423833 de31aaa` in the kit repository is no longer empty under the library crates: `nostr-bbs-core` gains `MAX_CREATED_AT_DRIFT_SECS` and the kanban actor tag at the same manifest version, so the crates.io beta.20 the overlay links and the core the workers and client build from kit source now differ in source (see DW-05.10 for the empty-diff reading at `8a0ca41`).
- **Why it is this way:** ADR-2004 gates only the three workflow sites and `CANONICAL_KIT_SHA` (`scripts/lib/pin-parity.mjs:194-225`), so the missing dated paragraph and the stale prose records pass `pin-parity`; a pin update is still not a deployment receipt (`docs/architecture/kit-compatibility-record.md:72`).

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
