---
id: NF-17
title: Relay read caches — authority, cost and activity persistence
area: nostr-rust-forum
aliases:
  NF-17.3: NF-17.9
  NF-17.2: NF-17.8
  NF-17.1: NF-17.7
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2018-relay-read-caches-and-activity-throttle.md
adrs: [ADR-2018]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/broadcast.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/session.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** Supersession and storage now operate on the target’s successor chain. A failed standing lookup cannot supply a cached permission.

## For developers

The [ADR-2018 section audit](../../estate-review/2026-11-01-forum-read-cache-and-activity.md) separates native counterexamples from source-only failure paths. NF-17.1 to NF-17.3 are frozen at de31aaa; NF-17.7 to NF-17.9 describe the zone memo, fail-closed lookup and live kind-41 gate at 9b551c1.

## For the business

The optimisation saves repeated successful lookups. Privacy, activity credit and operating cost still need explicit failure and restart rules; the present code does not establish the ADR's universal cost or five-minute persistence guarantees.

## NF-17.4 Activity flush is triggered by another call

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2423
    A["Authenticated REQ with delivered events"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs:391
    B["Add delivered count to pending reads"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs:399
    C["First call, elapsed 300 seconds<br/>or at least 50 pending reads?"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs:402
    D["No: retain count in memory<br/>no deadline timer in this ledger"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs:424
    E["Yes: remove count and advance last_flush"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3744
    F["Attempt read increment, last-active update<br/>then promotion check"]
    A --> B --> C
    C -->|no| D
    C -->|yes| E --> F
    D -. next activity .-> C
```

Native tests retain 49 pending reads through a day of other-user activity. A consumed but unpersisted Flush is not retried; repeated 50-read calls can flush every time at one timestamp.

## NF-17.5 Reconstruction restores different kinds of state

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod.rs:197
    A["New Durable Object constructor"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod.rs:225
    B["New empty caches and activity ledger"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/session.rs:115
    C["Recover socket session and persisted subscriptions"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs:378
    D["Old pending activity is not restored"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod.rs:546
    E["Idle alarm clears rate and connection maps<br/>does not flush activity"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs:326
    F["Expired lookup-cache entries miss but remain allocated<br/>only the count cache is emptied at 1024 entries"]
    A --> B --> D
    A --> C
    B --> F
    E -. no activity drain .-> D
```

Native reconstruction loses the old pending count; 10,000 expired cache entries remain allocated after misses. These are state-model tests, not actual Cloudflare eviction or resource-exhaustion tests.

## NF-17.6 Post creation counts follow save success, including no-op inserts

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1966
    A["Admitted event enters save_event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs:160
    B["INSERT ON CONFLICT id DO NOTHING"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs:266
    C["Regular repeat reports Known, not New,<br/>but is_saved treats Known as saved (storage.rs:138)<br/>replaceable kinds report only a changed row"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2000
    D["counts_as_post kinds 1, 7, 9, 40, 42, 1984<br/>increment posts_created after ACK and broadcast"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs:432
    E["Counter update ignores database result"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1938
    F["Existing-ID check suppresses push fan-out<br/>not the creation counter above"]
    A --> B --> C --> D --> E
    D --> F
```

Source-only exactness gap: an admitted duplicate of a regular kind can increment the counter again, and a failed update can lose activity. Since 6064622 replaceable kinds report stored only when the INSERT changed a row (NF-11.4), and a tombstoned id is refused before the save (NF-03.16). Full admission/rate limits still apply; no duplicate event was published in this audit.

## NF-17.7 Zone memo: pins first, positive 60 s, negative 5 s

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3051
    A["Resolve viewer context from session key<br/>device owner rebinding, admin, cohorts"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3419
    B["Device-owner memo: 60 seconds<br/>including None"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs:46
    C["Admin cache: 30 seconds"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3406
    D["Cohorts plus admin flag: 60 seconds<br/>including empty and false"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs:604
    E["Zone-config pin consulted first<br/>not memoised, no D1 call"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3117
    F["Bound zone memo: 60 seconds"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3123
    G["No-zone memo: 5 seconds<br/>a new binding lands within NEGATIVE_LOOKUP_TTL_SECS"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3088
    H["DOC-DRIFT: doc comment still says an unbound<br/>channel goes back to D1 every time"]
    A --> B --> C --> D
    D --> E --> F --> G
    G -.-> H
```

TTLs from `read_cache.rs:43` and `read_cache.rs:47`; the caches are built at `mod.rs:209` to `mod.rs:217`.

## NF-17.8 A failed zone lookup withholds; only a found-no-row answer is public

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3841
    A["Channel ID from kind 40, 41 or 42"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3859
    B["Pin, memo, else query channel_zones"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs:629
    C["D1 handle, bind or query failure:<br/>ZoneLookupError, never None"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs:606
    D["Channel pinned by two zones:<br/>ZoneLookupError"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2663
    E["Err: Withhold (fail closed)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2960
    F["Ok None: query ran and found no row<br/>unscoped, Deliver"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2962
    G["Ok zone: admin or zone_read_permitted delivers<br/>else visibility rules"]
    A --> B
    B --> C --> E
    B --> D --> E
    B --> F
    B --> G
```

## NF-17.9 Live delivery gates kind 41 like history does

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2394
    A["History: every returned event goes to authoriser"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/broadcast.rs:69
    B["Live needs_read_gate: kinds 40 to 42,<br/>reference kinds, calendar and kanban"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/broadcast.rs:172
    C["Per matching recipient: resolve viewer<br/>then the same authorize_event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2965
    D["Kind 40 or 41 for a non-member:<br/>Deliver only if zone defs are visible"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/broadcast.rs:176
    E["Withhold: skip this session"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/broadcast.rs:85
    F["DOC-DRIFT: hot-path comment still lists<br/>40, 42, calendar and kanban only"]
    A --> D
    B --> C --> D
    D -->|hidden zone| E
    B -.-> F
```
