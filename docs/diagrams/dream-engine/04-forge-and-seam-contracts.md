---
id: DE-04
title: Host seam contracts and publication policy
area: dream-engine
governing:
  - ../dream-engine/docs/adr/ADR-DE-005-seams.md
  - ../dream-engine/docs/adr/ADR-DE-006-automerge-is-an-option.md
adrs: [dream-engine:ADR-DE-005, dream-engine:ADR-DE-006]
sources:
  - ../dream-engine/crates/dream-core/src/seams.rs
  - ../dream-engine/crates/dream-core/src/runner.rs
  - ../dream-engine/crates/dream-core/src/automerge.rs
  - ../dream-engine/crates/dream-core/src/persist.rs
  - ../dream-engine/crates/dream-gate/src/receipts.rs
  - ../dream-engine/crates/dream-core/Cargo.toml
  - ../project/agentbox/services/dream-engine/Cargo.toml
  - ../project/agentbox/services/dream-engine/src/engine.rs
verified_commit: {dream-engine: f438e031fbb5792274fb5f0dd73075ff771c0123, agentbox: 1ea5494a1a9eca5e8da62a3f7db7354970b1c0f2}
frozen: "2026-12-20. The repository behind this topic, `DreamLab-AI/dream-engine`, is not available in this workspace; on GitHub it is public, not archived and not renamed (last push 17 December 2026). This topic records it at its stamped commit and is no longer maintained or re-stamped here."
---

## For developers

Five interfaces let a host supply models, execution, memory, notifications and publication. Their failure contracts differ: three use futures, two are synchronous, and a publication outcome is not an error-bearing Result. The [dated audit](../../estate-review/2026-11-01-dream-forge-and-seam-contracts.md) distinguishes these APIs from the consumer's orchestration and verifies the GhForge command boundary offline.

## For the business

An accepted experiment, a pushed branch, an opened draft and an enabled merge are distinct outcomes. Default behaviour requests a draft for human review. The optional merge path can leave a ready-for-review PR when enabling the merge fails; its result does not prove that a merge happened. The merge request is pinned to the head commit the caller names, but the engine does not check that commit against the evaluated change.

## DE-04.1 Five seams, different error contracts

```mermaid
flowchart TB
    HOST["Host supplies and drives implementations"] --> LLM["Llm: future of Result<br/>seams.rs:96"]
    HOST --> MEM["MemorySink: future of Result<br/>caller chooses best-effort handling<br/>seams.rs:148"]
    HOST --> NOTE["Notifier: future of unit<br/>implementation absorbs errors<br/>seams.rs:320"]
    HOST --> RUN["EvaluatorRunner: synchronous ExecOutcome<br/>runner.rs:30"]
    HOST --> FORGE["Forge: synchronous partial outcome<br/>query and merge methods return Result<br/>seams.rs:371"]
```

**What it shows.** Llm, MemorySink and Notifier return boxed futures. Forge and EvaluatorRunner are synchronous. LocalRunner uses a shell timeout but always sets timed_out to false; the receipt classifier separately recognises exit 124 and 137 (`runner.rs:69`, `receipts.rs:239`).

**Why it is this way.** The host owns sequencing and error policy. Returning unit from Notifier excludes a returned error; it does not enforce a deadline or prevent an implementation from panicking. No seam automatically records errors in a run journal.

## DE-04.2 Publication precedes the optional merge decision

```mermaid
flowchart TB
    PUBLISH["Publish draft first<br/>persist.rs:298"] --> FACTS["If enabled and pushed with URL,<br/>query actual base and required checks<br/>persist.rs:304"]
    FACTS --> DECIDE["Decide from supplied facts<br/>automerge.rs:110"]
    DECIDE -->|"disabled or refused"| KEEP["Return publication outcome<br/>persist.rs:330"]
    DECIDE -->|"allowed"| ARGS["Build merge arguments first:<br/>empty or non-hex head_sha refused<br/>seams.rs:478<br/>seams.rs:508"]
    ARGS -->|"refused"| ERROR
    ARGS -->|"valid"| READY["Mark PR ready<br/>seams.rs:480"]
    READY -->|"success"| MERGE["Request auto squash merge<br/>pinned to head_sha<br/>seams.rs:489"]
    READY -->|"failure"| ERROR["Record enable error<br/>persist.rs:327"]
    MERGE -->|"failure"| ERROR
    MERGE -->|"success"| ENABLED["Enable command succeeded<br/>persist.rs:326"]
    ERROR --> STATE["No draft-restoration or outcome query<br/>seams.rs:477-500"]
```

**What it shows.** A rejected verdict or self-referential target prevents merge enablement but does not prevent this helper from first publishing a draft. The adapter separately gates publication before calling the lower-level forge. With the option off, only draft publication is attempted.

**Why it is this way.** ADR-DE-006 governs merging, while callers own publication eligibility. A successful ready command followed by a failed merge command leaves a partial transition; the offline command fixture reproduces that sequence and absence of an undo command. A missing or malformed head commit is refused before the ready command runs, so that failure leaves the draft untouched (`seams.rs:478`).

## DE-04.3 Identity checks are narrower than a verified remote change

> **Superseded** by DE-04.4 at f438e03 (frozen at 8810753).

```mermaid
flowchart TB
    REQUEST["DraftPr names checkout, slug, branch<br/>and caller-supplied head_sha<br/>seams.rs:341<br/>seams.rs:355"] --> PUSH["Push branch to origin<br/>seams.rs:434"]
    PUSH --> CREATE["Create draft in supplied repo slug<br/>success stdout becomes Some URL<br/>seams.rs:547"]
    CREATE --> CLEAN["Clean means pushed and Some URL<br/>persist.rs:299"]
    CLEAN --> SELF["Self-reference: known slug,<br/>protected paths or three fixed directories<br/>automerge.rs:114<br/>automerge.rs:144"]
    SELF --> HEAD["Merge pinned with --match-head-commit<br/>to the supplied head_sha, which the engine<br/>does not compare with the evaluated commit<br/>seams.rs:521"]
```

**What it shows.** Empty successful stdout qualifies as Some URL. A tracked crate named dream-gate under a different directory is not recognised by the fixed-path check. The request carries a `head_sha` the caller supplies (`seams.rs:352-355`) and the merge command pins to it (`seams.rs:521-522`); nothing in the forge checks that hash against the evaluated candidate or the pushed branch tip.

**Why it is this way.** The API assumes the caller supplies the correct checkout and branch and that those identities stay suitable. The [audit](../../estate-review/2026-11-01-dream-forge-and-seam-contracts.md) records these limits; it does not claim that a live unverified commit was merged.

**Tension (6b45ad4, partial fix for audit DE-F2):** `GhForge` now passes `--match-head-commit` with the caller's `head_sha` and refuses an empty or non-hex value (`seams.rs:401-403`, `seams.rs:506-508`, `seams.rs:521`), so a push that moves the PR head away from that hash cancels the merge. The audit counts this as only one part of DE-F2. Still open: `head_sha` is a caller-supplied string (`seams.rs:352-355`) that nothing ties to the evaluated commit, origin, target and PR identity are not compared, and the returned PR head and merge outcome are not recorded (DE-04.3). The fix is not live in the estate either: the agentbox adapter pins `dream-core =0.4.1` and publishes only through `publish_draft` with a `DraftPr` that has no `head_sha`, so no consumer sends a pinned head (DE-01, Tension: source vs pinned version). The audit predates 6b45ad4.

**Drift (draft after enable failure):** Published's error-field documentation says the PR stays a draft (`persist.rs:278`), but successful ready followed by failed merge does not restore draft status.

## DE-04.4 The head pin reaches the estate: 0.5.0 published and adopted

```mermaid
flowchart TB
    REL["dream-core 0.5.0 carries head_sha<br/>../dream-engine/crates/dream-core/Cargo.toml:3<br/>seams.rs:355"] --> PIN["Adapter pins dream-core =0.5.0 and dream-gate =0.3.0<br/>../project/agentbox/services/dream-engine/Cargo.toml:26-27"]
    PIN --> TIP{"branch_tip: git rev-parse --verify refs/heads/branch, a 40 or 64 hex commit<br/>../project/agentbox/services/dream-engine/src/engine.rs:2232"}
    TIP -->|"tip read"| DRAFT["publish_draft with DraftPr.head_sha set to that tip<br/>../project/agentbox/services/dream-engine/src/engine.rs:1876<br/>../project/agentbox/services/dream-engine/src/engine.rs:1882"]
    TIP -->|"unreadable"| NOPUB["nothing published, git.rev-parse journalled as failed, lost-PR alert<br/>../project/agentbox/services/dream-engine/src/engine.rs:1895"]
    DRAFT --> NOMERGE["publish_draft pushes and opens a draft only, it never reads head_sha<br/>seams.rs:433"]
    NOMERGE -.-> OPEN["OPEN: the merge pin seams.rs:521 is still unused by the estate adapter"]
```

**What it shows.** The frozen DE-04.3 Tension said no consumer sent a pinned head because the adapter pinned 0.4.1 and its `DraftPr` had no `head_sha`. At agentbox `1ea5494` the adapter pins 0.5.0 and sets `head_sha` to the pushed branch tip, not the candidate tree hash, and publishes nothing when that tip cannot be read.

**Why it is this way.** dream-engine `f438e03` released the break as 0.5.0 and agentbox `e31fe2f85` (PR 53) adopted it the same day. The still-open parts of DE-F2 in DE-04.3 stand. The tip is read from the local branch, origin and PR identity are still not compared, and the adapter still calls only `publish_draft`, so the pinned merge path is not exercised in the estate.
