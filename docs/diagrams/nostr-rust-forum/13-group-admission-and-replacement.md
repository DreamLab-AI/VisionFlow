---
id: NF-13
title: Current group admission and replacement gaps
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: [ADR-2030, ADR-2031, ADR-2032]
sources:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/groups.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/nip11.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip42.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/filter.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/docs/security/known-findings.md
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** The relay passes the additional policy context to event authorisation. Report access depends on the administrator’s standing.

## For developers

The [forum audit](../../estate-review/2026-11-01-forum-spaces-and-replication.md) tests unchanged pure read/filter modules, real signed builders and extracted production SQL in SQLite. Full Worker admission and live sockets were not executed.

## For the business

An advertised protocol and signed events do not establish private group membership. The proposed engine must add authority checks and reliable replacement before spaces depend on it.

## NF-13.1 Neither metadata builder is used, and NIP-11 no longer advertises 29

```mermaid
flowchart TD
    ADV["NIP-11 drops 29: the relay gates NIP-29 admin kinds<br/>but implements no group semantics<br/>nip11.rs:16,212"]
    OLD["create_group_metadata emits h, no d<br/>deprecated, no caller<br/>groups.rs:138,139,148"] --> GATE["Current group management gate<br/>requires h and admin<br/>nip_handlers.rs:1412,1416,1420"]
    NEW["build_group_metadata emits d, no h<br/>no caller elsewhere in crates/<br/>groups.rs:262,271"] --> DENY["Current gate rejects missing h<br/>nip_handlers.rs:1417"]
    GATE --> TODO["Relay-key-generated metadata remains TODO<br/>nip_handlers.rs:1413,1414"]
```

**What it shows.** Both builders sign valid events, but only the legacy tag shape satisfies the current group-tag check, and the legacy builders are now deprecated as callerless. **Why it is this way.** The admin gate predates the proposed relay-signed engine; the relay stopped advertising NIP-29 because the ADR-2029 room dialect is a-scoped (commit 75e48b4, merged by a80c572).

## NF-13.2 Current read protection does not include NIP-29 group membership

```mermaid
flowchart TD
    REQ["Query matching stored events, a failed read sends no EOSE<br/>nip_handlers.rs:2366,2369"] --> EACH["Authorise each event before delivery<br/>nip_handlers.rs:2394,2396"]
    EACH --> PROTECTED["Protected-kind predicate, inbox keys only widen 1059<br/>nip42.rs:99,107, applied first nip_handlers.rs:3772"]
    PROTECTED --> OTHER["Calendar, kanban and reference kinds have their own gates<br/>nip_handlers.rs:3791,3812,3832"]
    OTHER --> ZONE["Channel-zone extraction handles 40, 41, 42<br/>filter.rs:640,642,643,644"]
    ZONE --> DELIVER["No matching gate ends in Deliver<br/>nip_handlers.rs:3863"]
```

**What it shows.** Anonymous group kinds pass the tested pure predicates; correspondence remains protected. Reactions, comments and reports now follow their target's zone (commit 8482ddb9), but no gate names a NIP-29 group kind.

**Drift:** known finding KF-31 still records a failed stored read answered with an empty result and EOSE, and proposes a `CLOSED` reply (`docs/security/known-findings.md:108`); the REQ path now logs the failure and sends nothing, leaving the client's REQ watchdog to re-send (`nip_handlers.rs:2361-2371`), so the finding's text and disposition no longer match the code. **Why it is this way.** Current gates cover other protocols. The proposed on-to-off rollback must preserve protection for any private group data stored after activation.
