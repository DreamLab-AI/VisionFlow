---
id: DE-01
title: The extracted dream-engine repository — crate DAG, licence boundary and estate status
area: dream-engine
governing:
  - docs/architecture/repository-map.md
adrs: [ADR-DE-001, ADR-DE-002, ADR-DE-005, ADR-DE-006, ADR-DE-007, ADR-DE-008, ADR-DE-009, ADR-2141]
sources:
  - ../dream-engine/Cargo.toml
  - ../dream-engine/deny.toml
  - ../dream-engine/README.md
  - ../dream-engine/crates/dream-core/Cargo.toml
  - ../dream-engine/crates/dream-gate/Cargo.toml
  - ../dream-engine/crates/dream-cli/Cargo.toml
  - ../dream-engine/crates/dream-core/src/readiness.rs
  - ../dream-engine/crates/dream-core/src/seams.rs
  - ../dream-engine/crates/pairwise-gate/Cargo.toml
  - ../dream-engine/crates/failure-fingerprint/Cargo.toml
  - ../dream-engine/docs/adr/ADR-DE-001-standalone-rust-engine.md
  - ../dream-engine/docs/adr/ADR-DE-002-licence-and-provenance.md
  - ../dream-engine/docs/adr/ADR-DE-006-automerge-is-an-option.md
  - ../dream-engine/docs/adr/ADR-DE-007-a-night-is-identified-by-its-directory.md
  - ../dream-engine/docs/adr/ADR-DE-008-requested-sources-are-honoured-first.md
  - ../dream-engine/docs/adr/ADR-DE-009-candidates-are-formatted-before-the-gate.md
  - ../dream-engine/crates/dream-core/src/screen.rs
  - ../dream-engine/crates/dream-core/src/lib.rs
  - ../dream-engine/CHANGELOG.md
  - ../project/agentbox/services/dream-engine/Cargo.toml
  - ../project/agentbox/services/dream-engine/src/engine.rs
  - ../project/agentbox/docs/adr/ADR-2141-extract-the-dream-engine-core-into-a-standalone-permissive-repo.md
  - scripts/estate-health/roster.json
  - scripts/generate-release-manifest.sh
  - tests/gates/release-manifest.test.sh
  - scripts/estate-browser-journeys.mjs
verified_commit: {dream-engine: f438e031fbb5792274fb5f0dd73075ff771c0123, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb}
frozen: "2026-12-20. The repository behind this topic, `DreamLab-AI/dream-engine`, is not available in this workspace; on GitHub it is public, not archived and not renamed (last push 17 December 2026). This topic records it at its stamped commit and is no longer maintained or re-stamped here."
---

Historical Agentbox integration at VisionFlow 88772e4.

## DE-01.2 What is open, and where the estate still says otherwise

> **Superseded** by DE-01.3 at f438e03 (frozen at 8810753).

```mermaid
flowchart TB
    LOCAL["Workspace 0.4.0, edition 2021<br/>../dream-engine/Cargo.toml:6-11"] --> PIN["Agentbox pins core 0.4.1 and gate 0.3.0<br/>services/dream-engine/Cargo.toml:26-27"]
    PIN --> HIST["Historical activation recorded for 16 October<br/>See ADR-2141 evidence discussed below"]
    HIST --> LIVE["Current running version not requalified here"]
    ROSTER["DRIFT: roster still labels extracted repo imported<br/>scripts/estate-health/roster.json:21"] --> MANIFEST["Release generator still selects dream-machine<br/>scripts/generate-release-manifest.sh:102"]
    MANIFEST --> TEST["Gate expects two imported repositories<br/>tests/gates/release-manifest.test.sh:68-69"]
    TEST --> BROWSER["Browser journey still selects old Pages URL<br/>scripts/estate-browser-journeys.mjs:24"]
    PIN --> LIMITS["Open: host driver, TrainDev and rollback<br/>../dream-engine/README.md:130-135"]
    LIMITS --> DRAFT["Agentbox publishes drafts directly<br/>services/dream-engine/src/engine.rs:1869"]
    DRAFT --> ADMIT["Darwin sandbox-flag admission check<br/>crates/dream-core/src/readiness.rs:228-232"]
```

**Tension (roster vs rename):** after the rename the slug names a first-party repository, so the next collection would measure it under a provenance label that no longer describes it (`scripts/estate-health/roster.json:21`), and the gate asserting two imported rows fails the day the row is corrected (`tests/gates/release-manifest.test.sh:68-69`), so row, generator and test must move in one change.

**Resolved (PR 28):** the adapter pin merged on agentbox `main` (merge commit aa9b094c3, `gh pr view 28` reads `MERGED`). **Historical activation:** the ADR records a rebuild and activation of the registry-pinned image on 2026-10-16 (`../project/agentbox/docs/adr/ADR-2141-extract-the-dream-engine-core-into-a-standalone-permissive-repo.md:84`); the later releases (0.2.0 to 0.4.1) are adopted in `Cargo.toml` and their image activation is not recorded in the ADR (`../project/agentbox/services/dream-engine/Cargo.toml:26-27`). **Resolved (CI):** the agentbox GitHub Actions run again, with the CI, ShellCheck and Secret Scan workflows green on 2026-10-29 (`gh run list`).

**Drift (ADR-2141 vs the manifest):** the record's Pinning bullet names `dream-core` and `dream-gate` `=0.2.0` (`../project/agentbox/docs/adr/ADR-2141-extract-the-dream-engine-core-into-a-standalone-permissive-repo.md:68`) and its last re-verification adopts `=0.3.0` for both (`../project/agentbox/docs/adr/ADR-2141-extract-the-dream-engine-core-into-a-standalone-permissive-repo.md:92`), while the adapter pins `dream-core =0.4.1` and `dream-gate =0.3.0` (`../project/agentbox/services/dream-engine/Cargo.toml:26-27`).

**Drift (autoMerge inert):** the permissive repository's option exists but the adapter publishes through `Forge::publish_draft` (`../project/agentbox/services/dream-engine/src/engine.rs:1869`), and the dream-engine README and ADR-DE-006 now say that path never merges, whatever `autoMerge` says (`../dream-engine/README.md:130-135`, `../dream-engine/docs/adr/ADR-DE-006-automerge-is-an-option.md:44-48`). See ES-05 and AB-23.6. **Invariant (darwin):** darwin entrypoints without the declared sandbox flag are refused by evaluator readiness as a safety check. `assess` only appends an `Unusable::DarwinSandboxMissing` problem for the report and changes nothing (`../dream-engine/crates/dream-core/src/readiness.rs:228-232`). **Open (candidate and evidence boundaries):** source-level checks do not establish formatter confinement or evidence integrity. DE-02 records an out-of-worktree formatter write, duplicate test-name collapse, receipt filename collisions and manifest archive replacement, reproduced against the same production source.

**Tension (source vs pinned version):** dream-engine `main` adds a required `head_sha` field to `DraftPr` and a third parameter to `Forge::enable_automerge` (`../dream-engine/crates/dream-core/src/seams.rs:355`, `../dream-engine/crates/dream-core/src/seams.rs:406`) while `dream-core` still declares 0.4.1 (`../dream-engine/crates/dream-core/Cargo.toml:3`), the exact version the adapter pins (`../project/agentbox/services/dream-engine/Cargo.toml:26`). The adapter's `DraftPr` literal has no `head_sha` (`../project/agentbox/services/dream-engine/src/engine.rs:1869`), so it does not compile against `main`'s source; whether the registry's 0.4.1 carries the change is not checked here.
