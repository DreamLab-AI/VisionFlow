---
id: ET-12
title: The forum relay's schema, deletion, retention and zone key rules
area: estate-today
aliases:
  NF-30.9: ET-12.3
  NF-30.8: ET-12.3
  NF-28.8: ET-12.4
  NF-28.7: ET-12.4
  NF-25.5: ET-12.2
  NF-13.3: ET-12.3
  NF-11.19: ET-12.2
  NF-11.18: ET-12.2
  NF-11.13: ET-12.3
  NF-11.4: ET-12.3
  NF-10.14: ET-12.2
  NF-08.15: ET-12.1
  NF-08.12: ET-12.5
  NF-08.11: ET-12.1
  NF-08.10: ET-12.2
  NF-08.9: ET-12.4
  NF-08.8: ET-12.1
  NF-08.6: ET-12.1
  NF-08.5: ET-12.1
  NF-06.22: ET-12.6
  NF-06.9: ET-12.5
  NF-03.15: ET-12.2
  NF-03.1: ET-12.1
  NF-01.3: ET-12.1
governing:
  - docs/engineering/gates.md
adrs: []
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/schema.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/governance_deletion.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/moderation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/governance_evidence.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/decision_gate.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/decision_records.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/kanban.rs
verified_commit: {visionflow: 37c338a, nostr-rust-forum: 6ca6ce7b}
---

These panels replace older relay panels. The governance checks themselves are in [the forum's governance ingress](03-forum-governance-ingress.md). They describe the forum's default branch, which is not deployed.

## ET-12.1 The schema pass runs once per build and flag set, and retries

Replaces NF-01.3, NF-03.1, NF-08.6, NF-08.8, NF-08.11, NF-08.15.

```mermaid
flowchart TD
    REQ["First request in an isolate"] --> ST{"Stored stamp equals this build<br/>plus its three flags?"}
    ST -->|"yes"| GO["Serve"]
    ST -->|"no"| PASS["Run the schema pass"]
    PASS --> OK{"Every statement applied?<br/>duplicate column is not a failure"}
    OK -->|"yes"| W["Write the stamp"] --> GO
    OK -->|"no"| BACK["Try again, 30 s doubling to 10 min,<br/>at most five times per isolate"]
    BACK --> PASS
    FL["Flags: PUSH_ENABLED, RECIPIENT_KEYS_ENABLED,<br/>ZONE_GROUPS_ENABLED"] --> ST
```

Switching a flag on now creates its tables without a code change.

| Element | Where | Symbol |
|---|---|---|
| Stamp and flags | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/lib.rs` | `schema_stamp`, `SchemaFlags` |
| Gate and retry | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/lib.rs` | `SchemaGateState`, `schema_gate` |
| Flags off by default | `nostr-rust-forum:crates/nostr-bbs-relay-worker/wrangler.toml` | `RECIPIENT_KEYS_ENABLED`, `ZONE_GROUPS_ENABLED` |
| Auth worker's own tables | `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/schema.rs` | `registration_salts` |

## ET-12.2 Deletion: what each route may remove

Replaces NF-03.15, NF-08.10, NF-10.14, NF-11.18, NF-11.19, NF-25.5.

```mermaid
flowchart TD
    K5["Kind 5 from anyone,<br/>administrators included"] --> T{"Names a governance event<br/>that has taken effect?"}
    T -->|"yes"| REF["Refused"]
    T -->|"no"| DEL["Tombstone, then delete"]
    REP["Moderator resolves a report<br/>against a decision"] --> ATT{"Signed moderator attestation?"}
    ATT -->|"no"| REF
    ATT -->|"yes"| B["One batch: redact the record,<br/>tombstone, delete"]
    B -->|"batch fails"| KEEP["503, nothing removed,<br/>report stays open"]
    PUR["Removal of a user's data"] --> EX["Deletes by key, keeps governance<br/>evidence and reports how much"]
    EXP["Expiry and retention sweep"] --> SK["Skips governance evidence"]
    RST["Development reset"] --> KC["Keeps governance cases and decisions"]
```

For ordinary events a tombstone that fails to write still does not stop the deletion.

| Element | Where | Symbol |
|---|---|---|
| Kind 5 gate | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/governance_deletion.rs` | `governance_deletion_refusal`, `KIND5_TOMBSTONE_ID_SQL` |
| Report route | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/moderation.rs` | `handle_resolve_report`, `remove_decision` |
| User data | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/user_admin.rs`, `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/governance_evidence.rs` | `handle_delete_user`, `PURGE_AUTHOR_EVENTS_SQL` |
| Sweep | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/cron.rs` | `EXPIRY_CANDIDATES_SQL`, `SWEEP_DELETE_SQL` |
| Reset | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/whitelist.rs` | `handle_reset_db` |

## ET-12.3 Replaceable events, reads and the timer

Replaces NF-11.4, NF-11.13, NF-13.3, NF-30.9.

```mermaid
flowchart LR
    NEW["Newer replaceable event"] --> K{"Kind 31402?"}
    K -->|"no"| PR["Removes the version it beats"]
    K -->|"yes"| PK["Removes it only if it<br/>was never projected"]
    RD["Read of an expired event"] --> E{"Governance event<br/>that took effect?"}
    E -->|"yes"| SH["Still served"]
    E -->|"no"| HI["Hidden"]
    Q["Read that fails in storage"] --> NE["No end-of-stored-events message,<br/>the client keeps waiting"]
    CR["Timer"] --> C1["Fill in stored signed events"] --> C2["Repair decision envelopes"] --> C3["Age and expire cases"]
```

| Element | Where | Symbol |
|---|---|---|
| Pruning and hidden reads | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/storage.rs` | `REQUEST_PRUNE_SQL`, `hidden_at_read` |
| Failed read | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/storage.rs` | `query_events_checked` |
| Timer | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/lib.rs` | `scheduled` |

## ET-12.4 Zone key epochs are bound to the owner's register

Replaces NF-08.9, NF-28.7, NF-28.8.

```mermaid
flowchart TD
    G["Key for a zone and epoch"] --> R{"Epoch in the owner's register?"}
    R -->|"yes"| M{"Same key as registered?"}
    M -->|"yes"| OK["Accepted"]
    M -->|"no"| NO["Refused"]
    R -->|"no"| N{"More than one epoch<br/>ahead of the current one?"}
    N -->|"yes"| NO
    N -->|"no"| F["First key stored wins"]
```

`ZONE_GROUPS_ENABLED` stays off in the shipped template. ADR-2028 still lists the owner binding as an open blocker, though the code now has it. Whether the live register holds the existing epochs is not known.

| Element | Where | Symbol |
|---|---|---|
| Register | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/zone_groups.rs` | `registry_verdict` |
| Gate | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `zone_group_gate` |

## ET-12.5 Who writes the governance tables

Replaces NF-06.9, NF-08.12.

```mermaid
flowchart LR
    ADM["Administrator, NIP-98"] -->|"register agent, panel address,<br/>case prefix"| AR["agent_registry"]
    RW["Relay gates"] -->|"open, decide, reopen, supersede"| BC["broker_cases"]
    RW -->|"with the signed event"| BD["broker_decisions"]
    RW -->|"undo, when storing fails"| BC
    RW -->|"undo, when storing fails"| BD
    MOD["Moderator removal"] -->|"redact"| BD
    TM["Timer"] -->|"expire"| BC
    TM -->|"fill in signed events"| BD
    BD --> API["Decisions API, read by VisionClaw<br/>before it applies anything"]
```

Registering an agent again keeps its panel address and case prefix. Case prefixes and panel binding are in `warn` mode by default: a breach is logged and let through.

| Element | Where | Symbol |
|---|---|---|
| Agent register | `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/governance_api.rs` | `REGISTER_AGENT_SQL`, `handle_assign_case_prefix` |
| Undo | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/decision_gate.rs` | `DELETE FROM broker_decisions` |
| Modes | `nostr-rust-forum:crates/nostr-bbs-relay-worker/wrangler.toml` | `GOVERNANCE_PANEL_BINDING`, `GOVERNANCE_CASE_NAMESPACE` |
| Decisions API | `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/decision_records.rs` | `signed_event` |

## ET-12.6 A kanban approval joins its case

Replaces NF-06.22.

```mermaid
sequenceDiagram
    autonumber
    participant M as Member
    participant R as Relay
    participant A as Administrator

    M->>R: 31402 request, case id begins kanban-approval
    R->>R: any other prefix is refused
    A->>R: 31403 decision copying the request's case id
    R->>R: same gates as every decision, project, store
    A->>R: move the card
    R->>R: card gate reads the raw events
    Note over M,A: The decision used to carry a random id,<br/>so its case stayed open for ever
```

Fixed on the default branch, not deployed.

| Element | Where | Symbol |
|---|---|---|
| Case id copied | `nostr-rust-forum:crates/nostr-bbs-core/src/kanban.rs` | `create_card_approval_response_with_reasoning_signer` |
| Prefix | `nostr-rust-forum:crates/nostr-bbs-core/src/kanban.rs` | `kanban_namespace_refusal` |
