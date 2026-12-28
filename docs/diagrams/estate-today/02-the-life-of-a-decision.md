---
id: ET-02
title: The life of a decision in VisionClaw, from its transition table
area: estate-today
aliases:
  ES-13.2: ET-02.3
  VC-24.1: ET-02.1
  ES-23.8: ET-02.3
governing:
  - README.md
adrs: [visionclaw:ADR-2110]
sources:
  - ../project/src/adapters/sqlite_enrichment_repository/lifecycle.rs
  - ../project/src/actors/case_application.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/services/acsp/client.rs
verified_commit: {visionflow: 37c338a, visionclaw: 57e2960d6}
---

The table drawn here is `TRANSITIONS` in VisionClaw's enrichment store. Every write of a case's state goes through it, and a move that is not in the table is refused. It is on the review branch `fix/golden-thread-2026-12-20`, not on VisionClaw's default branch, and has been exercised by tests only.

## ET-02.1 The twelve states and the moves between them

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> approved: signed decision
    pending --> rejected: signed decision
    pending --> reviewed: signed decision
    pending --> expired: 14 days unanswered
    pending --> publish_failed: relay refused the request
    approved --> applying: claim, one process
    approved --> superseded: later decision in force
    applying --> elevating: change written or pull request opened
    applying --> failed: application failed
    applying --> superseded: later decision in force
    elevating --> elevated: merged or receipt sent
    elevating --> abandoned: pull request closed
    failed --> approved: deliberate retry
    failed --> superseded: later decision in force
    rejected --> [*]
    reviewed --> [*]
    expired --> [*]
    publish_failed --> [*]
    superseded --> [*]
    elevated --> [*]
    abandoned --> [*]
```

Four further moves exist only to settle rows written by older versions at start-up: approved to expired, approved to elevating, applying to expired, and elevating to failed.

| Element | Where | Symbol |
|---|---|---|
| The twelve states | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `CaseState` |
| Every arrow | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `TRANSITIONS` |
| Claim, granted only while a signed approval is in force | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `claim_application` |
| Which decision is in force | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `OUTCOME_IN_FORCE_SQL` |
| Failure recorded with its reason | `visionclaw:src/actors/case_application.rs` | `Claimed`, `fail` |
| 14 days unanswered | `visionclaw:src/actors/elevation_actor.rs` | `OPEN_CASE_TTL` |

## ET-02.2 A closed case is never reopened

```mermaid
flowchart LR
    C1["case-id<br/>rejected, expired, abandoned,<br/>superseded or failed"] -->|"proposed again"| C2["case-id--2<br/>pending, a new signed request"]
    C2 -->|"proposed again"| C3["case-id--3"]
    DONE["case-id<br/>elevated"] -->|"proposed again"| NO["refused: the change is already in force"]
    OLD["stored word: published"] -->|"read as"| DONE
```

| Element | Where | Symbol |
|---|---|---|
| Next generation of a case id | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `generation_of` |
| The old word `published` | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `published` |

## ET-02.3 What a restart does

```mermaid
sequenceDiagram
    autonumber
    participant DB as Case store
    participant IN as Decision intake
    participant RL as Forum relay
    participant AC as Elevation actor
    participant API as Forum decisions API

    Note over IN,RL: a decision was signed while VisionClaw was down
    IN->>DB: read the stored cursor
    IN->>RL: subscribe from the cursor, less an overlap
    RL-->>IN: the decision signed while it was down
    IN->>DB: record it once, a repeat changes nothing
    AC->>DB: fail any application another process left half done
    AC->>DB: expire pending cases past 14 days
    loop every 60 seconds, and on each approval
        AC->>DB: claim each approved case
        AC->>API: confirm the decision in force
        AC->>AC: apply, or mark failed with the reason
    end
```

This replaces ES-23.8, which showed VisionClaw subscribing from the moment it started and so missing a decision made while it was down.

| Element | Where | Symbol |
|---|---|---|
| Resume from the cursor | `visionclaw:src/services/acsp/client.rs` | `subscription_since`, `DecisionCursor` |
| Test for a decision signed while down | `visionclaw:src/services/acsp/client.rs` | `a_decision_signed_while_down_is_processed_and_an_old_one_is_not_reapplied` |
| Half-done applications, expiry | `visionclaw:src/actors/elevation_actor.rs` | `Reconcile` |
| The 60-second drive | `visionclaw:src/actors/elevation_actor.rs` | `DRIVE_INTERVAL` |
| Confirmation before applying | `visionclaw:src/actors/case_application.rs` | `confirm_at_point_of_use` |
