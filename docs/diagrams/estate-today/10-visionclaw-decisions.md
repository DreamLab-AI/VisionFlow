---
id: ET-10
title: VisionClaw decisions, from an opened case to a pull request
area: estate-today
aliases:
  VC-34.7: ET-10.2
  VC-28.6: ET-10.3
  VC-24.11: ET-10.2
  VC-24.9: ET-10.2
  VC-24.6: ET-10.3
  VC-24.5: ET-10.3
  VC-24.4: ET-10.3
  VC-24.3: ET-10.2
  VC-24.2: ET-10.1
  VC-22.8: ET-10.4
  VC-22.3: ET-10.2
  VC-22.2: ET-10.4
  VC-20.7: ET-10.4
  VC-05.17: ET-10.2
  VC-05.7: ET-10.2
governing:
  - docs/engineering/gates.md
adrs: []
sources:
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/adapters/sqlite_enrichment_repository/lifecycle.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/services/signed_decision.rs
  - ../project/src/services/acsp/client.rs
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/client/src/features/control-center/governance/signedDecision.ts
  - ../project/src/actors/case_application.rs
  - ../project/src/services/acsp/forum_confirmation.rs
  - ../project/src/services/github_pr_service.rs
  - ../project/src/adapters/sqlite_enrichment_repository.rs
  - ../project/src/services/role_store.rs
  - ../project/src/handlers/ontology_derived_handler.rs
verified_commit: {visionflow: 37c338a, visionclaw: 57e2960d6}
---

These panels replace the older VisionClaw decision and elevation panels. They describe the review branch, which is not merged. The states themselves are in [the life of a decision](02-the-life-of-a-decision.md).

## ET-10.1 Opening a case: the row first, then the request

Replaces VC-24.2, VC-35.10.

```mermaid
sequenceDiagram
    autonumber
    participant P as Proposer<br/>graph run, broker inbox or voice
    participant A as Elevation actor
    participant S as Case store
    participant R as Forum relay

    P->>A: something worth a decision
    A->>S: insert the pending case
    alt the case id exists
        S-->>A: refused, nothing is published
    else new
        A->>R: publish the signed 31402 request
        alt relay accepts
            A->>S: stamp the case with the request event
        else publish fails
            A->>S: mark publish_failed, the row is kept
        end
    end
    Note over P,S: A closed case is never reopened. A new proposal<br/>for the same subject opens the next generation
```

A decide call for a case the store does not hold answers 404. It used to create a stub.

| Element | Where | Symbol |
|---|---|---|
| Ontology elevation, voice included | `visionclaw:src/actors/elevation_actor.rs` | `open_case_durably`, `VoiceTranscript` |
| Decision elevation | `visionclaw:src/actors/decision_elevation_actor.rs` | `ElevateDecision` |
| Row, stamp, failure state | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `open_case`, `stamp_request`, `publish_failed` |

## ET-10.2 Who may close a case

Replaces VC-24.3, VC-24.9, VC-24.11, VC-05.7, VC-05.17, VC-34.7, VC-22.3.

```mermaid
flowchart TD
    IN["Decision arrives by<br/>relay, web page or headset"] --> SIG{"Carries a signed<br/>31403 event?"}
    SIG -->|"no"| REC["Recorded as a recommendation<br/>the case stays pending"]
    SIG -->|"yes"| ADM{"Signer is on the approver roster,<br/>event cites the stored request,<br/>date is not in the future?"}
    ADM -->|"no"| REF["Refused"]
    ADM -->|"yes"| CASE{"Case still open?"}
    CASE -->|"no"| R409["409, or a no-op for<br/>the same event again"]
    CASE -->|"yes"| CLOSE["Attributed to the signer, case closed"]
    CLOSE --> FWD["The same event is forwarded<br/>to the relay unchanged"]
    CLOSE --> BELL["Both elevation actors are woken"]
    WB["Corpus write-back route<br/>Admin or Owner only"] --> ADMIN["Applied and labelled<br/>unsigned-administrative"]
    ADMIN -.->|"refused for elevation cases"| REF
```

VisionClaw signs no 31403 of its own. The decider is always the signer of the event. The unsigned write-back route is the one way a change is applied without a signed decision; it names no approver, and each use is logged.

| Element | Where | Symbol |
|---|---|---|
| One admission for every route | `visionclaw:src/handlers/enrichment_proposals_handler.rs` | `admit_signed_decision`, `decide_core`, `finish_decision` |
| Roster | `visionclaw:src/services/signed_decision.rs` | `VISIONCLAW_DECISION_APPROVERS` |
| Forwarding unchanged | `visionclaw:src/services/acsp/client.rs` | `publish_signed` |
| Waking the actors | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `approvals` |
| Write-back route | `visionclaw:src/handlers/ingest_writeback_handler.rs` | `writeback_admission`, `DECIDE_LEVEL` |
| Web page signs first | `visionclaw:client/src/features/control-center/governance/signedDecision.ts` | `signDecision` |

## ET-10.3 Applying an approved case

Replaces VC-24.4, VC-24.5, VC-24.6, VC-28.6.

```mermaid
sequenceDiagram
    autonumber
    participant A as Elevation actor
    participant S as Case store
    participant F as Forum decisions API
    participant G as GitHub

    A->>S: claim an approved case
    A->>A: check the stored signed event and the draft digest again
    opt ontology class
        A->>A: consistency check with the reasoner
    end
    A->>F: is this decision still in force?
    alt forum address not set, no answer, or no longer in force
        A->>S: not applied, may be retried
    else in force
        A->>G: open the pull request on the case's own branch
        A->>S: store its address, state elevating
    end
    loop every two minutes
        A->>S: read the elevating cases
        A->>G: is the pull request merged or closed?
        A->>S: elevated, or abandoned
    end
    Note over S: The address is stored, so a restart loses nothing
```

A branch that already exists is used only if its commit carries this case's own marker. It is never force-pushed.

| Element | Where | Symbol |
|---|---|---|
| Claim, check again, ask the forum | `visionclaw:src/actors/case_application.rs` | `confirm_at_point_of_use` |
| Forum question | `visionclaw:src/services/acsp/forum_confirmation.rs` | `FORUM_API_URL` |
| Own branch | `visionclaw:src/services/github_pr_service.rs` | `open_owned_pull_request`, `verify_own_commit` |
| Stored address, final state | `visionclaw:src/adapters/sqlite_enrichment_repository/lifecycle.rs` | `mark_elevating`, `resolve_pull_request` |
| Polling | `visionclaw:src/actors/elevation_actor.rs`, `visionclaw:src/actors/decision_elevation_actor.rs` | `PollPrs` |

## ET-10.4 What the store keeps, and what a graph rebuild replays

Replaces VC-22.2, VC-22.8, VC-20.7.

```mermaid
flowchart LR
    subgraph DB["SQLite"]
        C["Cases and their transitions"]
        D["Decisions: event id, signer label,<br/>no-human flag"]
        U["Supersessions and their inbox"]
        CU["Relay read cursor"]
        AU["Role changes and unsigned writes"]
    end
    D -->|"signed, and verified again"| SUM["Decision summary<br/>in the graph store"]
    D -->|"unsigned-administrative"| SUM
    D -.->|"recommendation or unverified: not written"| SUM
    REB["Rebuild derived facts"] -->|"clears, then replays"| SUM
```

The two databases do not share a transaction, so a failure between them can leave the summary behind the decision until the next rebuild.

| Element | Where | Symbol |
|---|---|---|
| Tables | `visionclaw:src/adapters/sqlite_enrichment_repository.rs` | `acsp_decision_cursor`, `enrichment_supersessions`, `enrichment_case_transitions` |
| Audit tables | `visionclaw:src/services/role_store.rs` | `role_audit`, `unsigned_write_audit` |
| Summary | `visionclaw:src/handlers/enrichment_proposals_handler.rs` | `summary_triples`, `should_write_back` |
| Rebuild | `visionclaw:src/handlers/ontology_derived_handler.rs` | `regenerate_derived` |
