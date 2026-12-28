---
id: ET-03
title: How the forum relay admits a governance event, and when one has taken effect
area: estate-today
aliases:
  ES-13.1: ET-03.1
  ES-05.13: ET-03.1
  NF-11.9: ET-03.2
  NF-11.1: ET-03.2
  NF-10.8: ET-03.2
  NF-06.13: ET-03.1
  NF-06.11: ET-03.2
  NF-06.6: ET-03.2
  NF-06.4: ET-03.1
  NF-06.3: ET-03.2
  NF-03.10: ET-03.2
  NF-03.4: ET-03.1
  ES-23.7: ET-03.1
  ES-23.4: ET-03.1
governing:
  - README.md
adrs: [nostr-rust-forum:ADR-2010, nostr-rust-forum:ADR-2011]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/decision_binding.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/decision_gate.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/supersession_gate.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/appeal_gate.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/case_holding.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/case_namespace.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/projection_schema.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/governance_deletion.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/governance_evidence.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/moderation.rs
verified_commit: {visionflow: 37c338a, nostr-rust-forum: 6ca6ce7b}
---

On the forum's default branch the relay checks a governance event completely before it stores it, and its `OK true` means stored and projected into the case tables. The deployed relay still has the older order (store, answer, project afterwards), because the workers have not been deployed since the merge. The new order has been tested against a local SQLite harness; it has not run on Cloudflare D1.

## ET-03.1 Validate before store

```mermaid
flowchart TD
    EV["Signed governance event<br/>id and signature already verified"] --> REG{"Signer allowed<br/>for this kind?"}
    REG -->|"no"| REF["OK false, nothing stored"]
    REG -->|"yes"| SCH{"Case tables ready<br/>and case prefix allowed?"}
    SCH -->|"no"| REF
    SCH -->|"yes"| KIND{"Which kind?"}
    KIND -->|"31402 request"| HOLD{"Case free, or held<br/>by this same request?"}
    HOLD -->|"no"| REF
    KIND -->|"31403 decision"| ADM{"Admin, or a reviewer<br/>delegated this case?"}
    ADM -->|"no"| REF
    ADM -->|"yes"| BIND{"Names the request<br/>that holds the case?"}
    BIND -->|"no"| REF
    BIND -->|"yes"| RAT{"Reasoning given where<br/>the tier needs it?"}
    RAT -->|"no"| REF
    RAT -->|"yes"| WHICH{"First decision,<br/>supersession or appeal?"}
    WHICH -->|"slot already taken"| REF
    KIND -->|"5 deletion"| DEL{"Targets an event that<br/>has taken effect?"}
    DEL -->|"yes"| REF
    HOLD -->|"yes"| ST["Store and project as one outcome"]
    WHICH -->|"slot free"| ST
    DEL -->|"no"| ST
    ST -->|"both done"| OK["OK true, then broadcast"]
    ST -->|"either failed, undone"| REF
```

| Check | Where | Symbol |
|---|---|---|
| Agent registry for every governance kind but 31403 | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `agent_registry` |
| Case tables ready | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/projection_schema.rs` | `projection_schema_refusal` |
| Case prefix, warns by default | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/case_namespace.rs` | `GOVERNANCE_CASE_NAMESPACE`, `case_namespace_refusal` |
| Case held by one request | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/case_holding.rs` | `request_ingest_refusal` |
| Who may decide | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `response_admission` |
| Decision names the holding request | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/decision_binding.rs` | `response_binding_refusal` |
| Reasoning by effective tier | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `case_effective_tier` |
| First decision, supersession, appeal | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/decision_gate.rs`, `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/supersession_gate.rs`, `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/appeal_gate.rs` | `removed_decision_refusal`, `SUPERSESSION_CLAIM_SQL`, `admit` |
| Deletion of a protected event | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/governance_deletion.rs` | `governance_event_protected` |

## ET-03.2 The order of storing and projecting, by event

```mermaid
sequenceDiagram
    autonumber
    participant H as Relay handler
    participant P as Case tables
    participant E as Event store

    rect rgb(232,245,233)
    Note over H,E: request, kind 31402
    H->>E: store the event
    H->>P: project it as the case's holder, then read back
    alt another request holds the case
        H->>E: withdraw the event, answer OK false
    end
    end
    rect rgb(227,242,253)
    Note over H,E: first decision or appeal
    H->>P: project the decision first
    H->>E: store the event
    alt the store fails
        H->>P: undo the projection, answer OK false
    end
    end
    rect rgb(255,243,224)
    Note over H,E: superseding decision
    H->>P: claim the one successor slot
    H->>E: store the event
    H->>P: project it
    alt either step fails
        H->>P: withdraw the claim, answer OK false
    end
    end
```

| Element | Where | Symbol |
|---|---|---|
| Request | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `project_action_request` |
| First decision and appeal | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/decision_gate.rs`, `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `project_and_store` |
| Superseding decision | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/supersession_gate.rs`, `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `SUPERSESSION_CLAIM_SQL`, `store_and_project` |

## ET-03.3 One rule for "taken effect", used in four places

```mermaid
flowchart LR
    subgraph RULE["Has this event taken effect?"]
        T1["A request that holds a case"]
        T2["A decision with a row in the decision table"]
        T3["A receipt that was projected"]
        T4["A request cited by a projected decision"]
        T5["A kanban approval that was spent"]
    end
    RULE --> D["Deletion request<br/>refused: the event is protected"]
    RULE --> X["Expiry sweep<br/>an expired event is kept"]
    RULE --> R["Reads<br/>an expired event is still served"]
    RULE --> U["Removal of a user's data<br/>evidence of a decision is kept"]
    MOD["Moderator removal of content"] -->|"needs a signed attestation"| RED["A redacted record remains"]
```

A signer can still replace their own decision envelope with a newer one, because the kind is replaceable by NIP-01. The decision row keeps the signed event that took effect, so the evidence survives the replacement.

| Element | Where | Symbol |
|---|---|---|
| The rule itself, one definition | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/lib.rs` | `governance_taken_effect`, `governance_projected` |
| Deletion | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/governance_deletion.rs` | `PROTECTED_BY_ID_SQL` |
| Expiry sweep | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/cron.rs` | `EXPIRY_CANDIDATES_SQL`, `SWEEP_DELETE_SQL` |
| Reads | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/storage.rs` | `nip40_expired`, `governance_projected` |
| Removal of a user's data | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/governance_evidence.rs` | `governance_taken_effect` |
| Moderator attestation | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/moderation.rs` | `30914` |
