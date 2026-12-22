---
id: NF-27
title: Zone key distribution, rotation and recovery
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2016-end-to-end-encrypted-zones.md
  - ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md
  - ../nostr-rust-forum/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md
adrs: [ADR-2016, ADR-2026, ADR-2028, ADR-2034, ADR-2036, ADR-2040]
sources:
  - ../nostr-rust-forum/docs/adr/ADR-2016-end-to-end-encrypted-zones.md
  - ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_ledger.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backup.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/wrap_queue.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/rotation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/rotation_run.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/inbox_key.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/indexed_db.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/deletion_sync.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/channels.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/zone_encryption.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/event.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/docs/security/known-findings.md
  - ../nostr-rust-forum/docs/adr/ADR-2034-absence-is-reported-only-after-an-authenticated-answer.md
  - ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md
  - ../nostr-rust-forum/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/indexed_db.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/key_owner.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/store.rs
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

## For developers

[The audit report](../../estate-review/2026-11-01-forum-zone-key-distribution.md) assesses all sections of ADR-2016 and superseded ADR-2026. Native probes establish planning, ledger and crypto behaviour; full relay/browser acceptance remains untested. Re-verified at af4f0d5: the epoch guards (kit PRs #83, #84, #87) and per-identity key rows (#92) are drawn in NF-27.1, NF-27.4 and NF-27.6; the audit predates them and was not re-run. The NIP-171 key plane is on main since a80c572 but dormant (NF-28); the flag-off path is drawn here. Re-verified at de31aaa: kit PR #95 pages the grant backlog past the relay's 1,000-row cap and records per-identity, per-scope backfill markers (NF-27.7 to NF-27.10, superseding NF-27.4); its open limits are KF-31 to KF-35 in the known-findings table (`../nostr-rust-forum/docs/security/known-findings.md:108-112`), collected in NF-32. Re-verified at 9b551c1: the zone-key code moved from the forum client into `nostr-bbs-client-core` (ADR-2036), so the live panels cite it there; only frozen NF-27.4 still cites the old forum-client paths, at its own revision. The first-grant gate, issuer receipts (#192) and the `history_from_epoch` floor are drawn in NF-27.11, and the ADR-2040 rotation registry, built but switched off, in NF-27.12.

## For the business

A generated key, an accepted grant and a member able to read are different outcomes. Administrators need a clear activation state, repairable history delivery and tested device recovery before they can rely on removal or recovery promises. Since kit PR #95 a member with many direct messages no longer silently misses their oldest zone keys on a new device: the forum keeps fetching older pages until it has seen everything, or says the keys are late. On 2026-11-24, after the website moved to this kit commit, the operator opened a Family topic link on a fresh device three times: "Fetching your keys" appeared at 4.5 to 5.4 seconds and the topic with decrypted posts at 11.7 to 13.0 seconds, never "Topic Not Found" (two days earlier the same test took 9.2 and 28.4 seconds). That is a live observation, not a code citation. Removing a member from an encrypted zone still does not rotate its key by itself: the automatic rotation of ADR-2040 is built but switched off.

## NF-27.1 Rotation guards the creator, not every writer

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/zone_encryption.rs:947
    A["Create or Rotate asks plan_mint<br/>Wait, Blocked or Mint above every epoch in use, see NF-27.6<br/>floor_mint refuses a mint below history_from_epoch :946"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/zone_encryption.rs:1274
    RG["ZONE_ROTATION_ENABLED off: Gate Legacy, this path<br/>on: Rotate goes through the registry, see NF-27.12"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/zone_encryption.rs:1363
    P["New key saved pending_delivery before any grant<br/>refused if this device holds a different key, insert_local :1447"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/zone_encryption.rs:1180
    G["Creator adopts it only after the relay accepted<br/>every wrap of the run, its own included, mark_delivered :1197"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:96
    W["Other writers send under their highest held key<br/>pending keys excluded :81, no zone-wide activation barrier"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:726
    E["Encrypt new text with locally supplied key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_config.rs:528
    R["Relay checks ciphertext and zk shape<br/>epoch binding only with ZONE_GROUPS_ENABLED, see NF-28.2"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:617
    D["Old key holder can decrypt obtained ciphertext<br/>read ACL remains a separate boundary"]
    A --> RG --> P --> G
    W --> E --> R --> D
    G -. delayed or absent grant .-> W
```

**What it shows.** Since kit PR #83 a rotation whose grants fail no longer leaves new posts readable only on the creator's device. A member who has not yet received the new key still writes under the old one, and the relay does not refuse it.

## NF-27.2 Newest-key acknowledgement can hide missing history

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:181
    P["plan_missing: recipients with no ledger record<br/>for the zone's newest epoch"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:186
    GS["gate_split: me or known sent, others held, see NF-27.11"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:193
    H["For selected recipients only<br/>include missing older epochs"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay.rs:1128
    Q["publish_with_ack queues or sends and returns<br/>send_grants then waits up to 10 s for answers auto_grant.rs:731"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:701
    N["Positive ACK records that key in the ledger<br/>OK false counted rejected, member stays owed :689"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:181
    X["Newest accepted, older missing<br/>next sweep skips recipient entirely"]
    P --> GS --> H --> Q --> N --> X
    X -. retry uses same newest filter .-> P
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:689
    ADD["Add User form calls after_allocation<br/>with only the cohorts it selected"]
    ADD --> P
```

## NF-27.3 Grant-ledger repair is scoped to one instance

```mermaid
sequenceDiagram
    participant A as Tab A ledger
    participant K as Shared zone KV
    participant B as Tab B ledger
    A->>K: Load empty recipient set
    B->>K: Load empty recipient set
    Note over A,B: grant_ledger.rs:94<br/>loaded sets remain local to each instance
    A->>K: Record Alice and write local snapshot
    Note over A,K: grant_ledger.rs:280<br/>compare snapshot<br/>with own memory
    B->>K: Record Bob and write local snapshot
    Note over K,B: grant_ledger.rs:293<br/>does not merge<br/>another instance's later write
    K-->>B: Reopened ledger contains Bob only
    Note over A,B: grant_ledger.rs:297<br/>one-instance callback repair does not repair this case
    Note over K,B: grant_backup.rs:373<br/>a later backup push merges the relay copy first<br/>so Alice returns if tab A's push reached the relay
```

## NF-27.4 Zone keys follow the signed-in identity, legacy rows stay shared
> **Superseded** by NF-27.7 at de31aaa (frozen at 4a73a7a).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/indexed_db.rs:32
    D["Origin database members-forum<br/>shared by every account on the profile"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/key_owner.rs:69
    O["New rows carry owner in field and id<br/>owner slash store id"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/key_owner.rs:60
    A["Owner set only while authenticated<br/>a locked session loads no keys"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/store.rs:225
    S["switch_owner drops keys, conflicts, inbox key,<br/>grant subscriptions, plaintext back to placeholders"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/key_owner.rs:172
    V["Load own rows, then legacy rows<br/>for slots without one"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/store.rs:589
    G["Grant sync once per sign-in<br/>only for the identity switched to"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/key_owner.rs:13
    L["OPEN O24 KF-26: legacy rows have no owner<br/>every signed-in identity on the browser sees them"]
    D --> O
    A --> S --> V --> G
    O --> V
    L -.-> V
```

**What it shows.** Logout itself still resets no key state (`../nostr-rust-forum/crates/nostr-bbs-forum-client/src/auth/mod.rs:676`); the store's auth effect does it (`../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/store.rs:1226-1230`). Rows are never deleted, so isolation is per identity in the UI, not access control (`../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/key_owner.rs:21-24`).

## NF-27.5 Recovery proposal is superseded and unimplemented on main

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md:6
    S["ADR-2026 superseded by ADR-2028<br/>no implementation or activation"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md:35
    M["Proposed 12-word zone master<br/>derive epoch key with domain and revision"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md:42
    C["Choose first revision not seen in relay history<br/>read-check sequence has no atomic reservation"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md:47
    K["Recovery must not overwrite conflicting held key<br/>old random keys remain unrecoverable from master"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md:55
    F["Master holder can derive future epochs<br/>owner replacement and empty epochs need policy"]
    %% Source: ../nostr-rust-forum/README.md:126
    B["RESOLVED at nostr-rust-forum 4a73a7a: README now says NIP-171<br/>merged into main at a80c572, dormant behind the flag"]
    S --> M --> C --> K --> F
    S --> B
```

## NF-27.6 Four guards keep one key per zone and epoch

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:169
    PLAN["plan_mint: Wait until message sync and keys load<br/>keyset.rs:177"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:220
    BLK["Blocked: keyless identity sees only far-ahead epochs<br/>beyond MAX_EPOCH_SKIP 8, keyset.rs:125"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:234
    MINT["Mint above own latest, believable post epochs<br/>and every account's rows on this browser"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/zone_encryption.rs:1236
    ASK["Below an epoch seen in posts: explicit confirmation"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs:131
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/indexed_db.rs:564
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1997
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:2006
    MD["mint_decision in one transaction: Conflict or Superseded<br/>put_minted_zone_key, then the store's MintPut match"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:187
    CF["conflicts: different secret or pubkey for one store id<br/>is a conflicting mint, never an update"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1886
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1894
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1898
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs:105
    RX["Received grant: memory check, then put_decision<br/>legacy row counts, a Conflict is recorded and settled"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1941
    AD["Storage accepted, memory differs: memory adopts storage"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:81
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:764
    PD["pending_delivery key decrypts, never the send key<br/>cleared by mark_delivered"]
    PLAN --> BLK
    PLAN --> MINT --> ASK --> MD --> PD
    CF --> MD
    CF --> RX --> AD
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:221
    DR["RESOLVED at nostr-rust-forum 4a73a7a: store_id comment now says<br/>flag-off conflicts refuse and keep the held key"]
    DR -.-> CF
```

**What it shows.** Kit PRs #84 and #87: a held key is never replaced by a different one for its slot, and a refused grant is recorded and settled (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1898-1907`). Kit PR #99 corrected the `store_id` comment that predated that guard (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:217-226`).

## NF-27.7 Zone keys follow the signed-in identity, and so does the paged grant sync

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/indexed_db.rs:32
    D["Origin database members-forum<br/>shared by every account on the profile"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs:69
    O["New rows carry owner in field and id<br/>owner slash store id"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs:60
    A["Owner set only while authenticated<br/>a locked session loads no keys"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:355
    S["switch_owner drops keys, conflicts, inbox key, grant subscriptions,<br/>backfill markers, deferred pages, the wrap queue,<br/>conversation keys and the sealed search index"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs:172
    V["Load own rows, then legacy rows<br/>for slots without one"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/app.rs:892
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1244
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1266
    K["Signer kind passed in: a NIP-07 extension can refuse a decrypt<br/>start_grant_sync sets SignerKind on the wrap queue"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1278
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1321
    G["Grant sync once per sign-in, identity scope always<br/>inbox scope too with RECIPIENT_KEYS_ENABLED"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs:13
    L["OPEN O24 KF-26: legacy rows have no owner<br/>every signed-in identity on the browser sees them"]
    D --> O
    A --> S --> V --> K --> G
    O --> V
    L -.-> V
```

**What it shows.** The auth effect still drives the switch (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:2352-2357`); each scope pages as NF-27.8 draws. Rows are never deleted, so isolation is per identity in the UI, not access control (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/key_owner.rs:21-24`).

## NF-27.8 One grant scope pages past the relay's row cap

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1340
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1363
    RS["run_scope: page 0 is the long-lived subscription, no until"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:2240
    F["wrap_filter: kind 1059 to p, limit 1000, until when paging<br/>channels.rs:2865"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1397
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1410
    AP["after_page at each EOSE: ScopePager.eose decides<br/>grant_paging.rs:394, page subscription then closed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:281
    E{"page empty?"}
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:288
    E0["page 0 empty: Done, unverified<br/>no wraps, or a failed query read as empty"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:291
    ER["later page empty: same until again, then until minus 1<br/>grant_paging.rs:295, then Done unverified grant_paging.rs:299"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:305
    R["deletion sync's rule: next_page_within<br/>deletion_sync.rs:431"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:108
    MAX["GRANT_MAX_PAGES 50 after page 0, then GiveUp"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1421
    N["Next page opened only while the wrap queue has room<br/>else deferred wrap_queue.rs:165"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1433
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1443
    DN["Done: scope_delivered, verified unless a boundary was skipped<br/>grant_paging.rs:415, then try_write_markers"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1445
    GU["GiveUp: paging_gave_up, the backlog reads stalled<br/>grant_backlog.rs:316"]
    RS --> F --> AP --> E
    E -->|yes| E0 --> DN
    E -->|yes| ER --> DN
    E -->|no| R
    R -->|older rows| N --> AP
    R -->|nothing older| DN
    R --> MAX --> GU
```

**What it shows.** Kit PR #95: a scope holds at most two subscriptions, page 0 and the current page (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1332-1339`). **Debt (KF-31):** the relay answers a failed query as empty plus EOSE, so an empty page 0 is only unverified, never an error (`../nostr-rust-forum/docs/security/known-findings.md:108`). **Debt (KF-32, KF-33):** past 51,000 wraps, or a full page of one timestamp, the scope gives up every session (`../nostr-rust-forum/docs/security/known-findings.md:109-110`).

## NF-27.9 The backfill marker and the eight-day warm stop

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:209
    ID["marker id per owner, scope and addressed key<br/>grant_backfill_complete v1 grant_paging.rs:214"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:122
    M["Marker: done_at on this device's clock, optional floor"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:269
    W["Writable only when nothing is in flight or retrying<br/>take_due_markers grant_backlog.rs:291"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1463
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1498
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1501
    P["try_write_markers: flush the processed set, then put_zone_kv"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/event.rs:28
    DR["MAX_CREATED_AT_DRIFT_SECS seven days, shared with the relay's<br/>ingress bound nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:44"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:99
    MG["WARM_STOP_MARGIN_SECS: drift plus one day of clock skew<br/>grant_paging.rs:91 grant_paging.rs:95"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:278
    WS["Warm stop: a full page, nothing unprocessed, newest wrap<br/>below done_at minus the margin and below the floor grant_paging.rs:143-146"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:112
    SW["No warm stop while GRANT_SWEEP_ENABLED is on"]
    ID --> M
    W --> P --> M
    DR --> MG --> WS
    M --> WS
    SW -.-> WS
```

**What it shows.** A wrap that reached the relay after the last backfill is dated at most seven days before it landed, so it sorts above any page eight days below the marker (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:48-71`). **Invariant:** the client's margin and the relay's ingress bound read one constant (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs:91`, `../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:44`).

## NF-27.10 How each wrap ends, and when the backlog may settle

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/wrap_queue.rs:8
    Q["Wrap queue: newest-queued first, at most four at once<br/>one until a NIP-07 signer succeeds wrap_queue.rs:49"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:144
    UF["unwrap_failure_outcome: invalid wrap, or local key fails: Unreadable<br/>NIP-07 first failure: Refused grant_backlog.rs:150"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1674
    PK["Refused wraps parked, queued again after another decrypt succeeds<br/>wrap_queue.rs:189"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:151
    UB["Fails again: UnreadableBySigner, settles but sets the marker floor<br/>grant_backlog.rs:245-246"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1775
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1779
    GR["Grant: admin check, validate, persist, then Settled, else Retry"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1845
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1848
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1851
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1854
    TK["Ticket verdict: Retry, Unbound as Unreadable,<br/>SignerFailed classified, Refuse marked processed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:105
    RT["Retry and Refused are retryable: they hold the backlog<br/>and withhold the marker grant_backlog.rs:240-241"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:328
    TH["Through: no give-up, identity scope delivered, inbox scope<br/>delivered or unused, nothing in flight or retrying grant_backlog.rs:333-337"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:343
    PH["phase: Stalled after a give-up or a failed inbox key grant_backlog.rs:349,<br/>or 20 s idle or 120 s from the later of start and last delivery grant_backlog.rs:353"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs:556
    K34["OPEN KF-34: an Unbound ticket whose binding appears later<br/>is lost on a warm device once the warm stop passes it"]
    %% Source: ../nostr-rust-forum/docs/security/known-findings.md:112
    K35["OPEN KF-35: a junk wrap to a NIP-07 member pins the floor,<br/>so every session walks everything newer"]
    Q --> UF
    UF --> PK --> UB
    Q --> GR --> RT
    Q --> TK --> RT
    RT --> TH --> PH
    TK -.-> K34
    UB -.-> K35
```

**What it shows.** A refused NIP-07 prompt is never taken as an unreadable wrap on its first attempt, so the backlog cannot settle over a grant that was only refused (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:131-143`). Since de31aaa an inbox key that could not be set up stalls the backlog instead of settling it, so a page says its keys could not be checked. **Open (KF-34):** a prerequisite for enabling `ZONE_GROUPS_ENABLED` (`../nostr-rust-forum/docs/security/known-findings.md:111`, `../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:158-165`).

## NF-27.11 Every grant path passes the first-grant gate and the history floor

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:225
    GS["gate_split: the one rule for every grant path<br/>sweep, allocation, approval, Create, Rotate, Grant missing"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:239
    EX["Pubkeys removed from a zone owing a rotation dropped first<br/>empty while ADR-2040 is off, see NF-27.12"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:242
    SEND["me, or known for the zone: wrapped now"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:247
    HOLD["anyone else: pending for a one-time approval<br/>unverified when the zone's record was not read :245"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:792
    KN["known: members ever granted a grantable key, relay backup<br/>restored first :775, plus the approved set :793, never the roster"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:865
    RC["Issuer receipts, kit PR #192: NIP-98 GET /api/invites/receipts<br/>on the auth worker, a failed check adds nobody"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:879
    AR["apply_receipts: each completed zone and pubkey pair joins known<br/>only in a zone whose record was read"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:1143
    SI["send_invited: a NIP-07 admin delivers on request<br/>only to receipt pairs :1157"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:608
    WF["send_grants: withhold_below_floor before any wrap :539<br/>withheld grants counted in the report"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:468
    GK["grantable_keys: nothing below history_from_epoch<br/>not even the newest held key, history_floor mod.rs:513"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:295
    FM["floor_mint: a Create or Rotate below the floor is Blocked"]
    EX --> GS
    KN --> GS
    RC --> AR --> KN
    RC --> SI --> WF
    GS --> SEND --> WF
    GS --> HOLD
    GK --> KN
    GK --> WF
    FM -.-> GK
```

**What it shows.** The relay's roster decides who is a candidate, never who is trusted; an issuing admin's own completed invitations, as the auth worker reports them, are the only other way in (ADR-2016 amendment of 2026-12-14). A device whose newest key sits below the floor grants nothing and says why, rather than sending a previous deployment's key.

## NF-27.12 The ADR-2040 rotation registry is built but switched off

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md:5
    ADR["ADR-2040 proposed, partial, inactive<br/>a removal owes a rotation, an admin browser discharges it"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:64
    RF["Relay template: ZONE_ROTATION_ENABLED false"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:536
    RT["Registry routes served only with the flag on<br/>otherwise 404 like any unknown path"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/inbox_key.rs:86
    CF["Client flag from window.__ENV__, absent means off<br/>no probe is sent"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/rotation.rs:539
    G{"registry_gate"}
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/rotation.rs:541
    L["flag off, or probe 404: Legacy<br/>Create and Rotate as NF-27.1 draws"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/rotation.rs:543
    U["flag on, probe unsettled: Unresolved<br/>nothing minted or granted zone_encryption.rs:1275"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/rotation.rs:542
    RG["flag on, probe on: Registry, for Rotate only<br/>Create runs as before zone_encryption.rs:1282"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/rotation_run.rs:696
    RR["run_rotation: claim, store the key, grant admins then members<br/>in chunks with a heartbeat, complete, only then use the key"]
    ADR --> RF --> RT
    ADR --> CF --> G
    G --> L
    G --> U
    G --> RG --> RR
```

**What it shows.** All three switches (relay, auth worker, client) ship off, so a removal still leaves the removed member able to read posts made under keys they hold until an admin rotates by hand (NF-27.1). The relay template warns that a relay-on, client-off mismatch records debts nothing clears (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:58-63`).
