---
id: NF-26
title: Sealed history migration and reader contracts
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2017-sealed-original-history-migration.md
adrs: [ADR-2017]
sources:
  - ../nostr-rust-forum/docs/adr/ADR-2017-sealed-original-history-migration.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/plan.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/cli.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/audit.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/note_view.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/tombstones.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/tombstones.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/offline.rs
  - ../project/agentbox/management-api/lib/zone-keys.js
  - ../project/agentbox/scripts/dream-forum-suggestions.mjs
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

## For developers

[The sealed-history audit](../../estate-review/2026-11-01-forum-sealed-history.md) records source-backed ADR-2017 dispositions and synthetic fault cases. Core cryptography and migration code execute locally; no production relay, key or purge is involved. The fixture relay does not replace Worker/D1 integration evidence. Re-read at 9b551c1 (agentbox citations stay at 59b1aca): the opt-in for first encryption of an all-plaintext zone has landed (NF-26.9 supersedes NF-26.2), an offline D1 sealer and purge exist (NF-26.10), and reply envelopes now expose their topic (NF-26.11 supersedes NF-26.6).

## For the business

History can remain signed by its original authors after encryption. An operator still needs separate evidence that every message was discovered, members can read the replacement, plaintext was removed and the audit receipt survived. A single success counter does not establish all four.

## NF-26.1 Discovery warnings survive only in the report

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/relay.rs:162
    Q["Read pages of up to 1000 events<br/>inclusive timestamp cursor and ID deduplication"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/relay.rs:185
    D["Full page adds no new IDs<br/>record ambiguous second and step past it"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:113
    P["Plan carries incomplete_seconds"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:240
    S["Seal records discovered originals<br/>no completeness refusal"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/cli.rs:977
    W["CLI prints warning<br/>recorded-set success can leave plaintext undiscovered"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/plan.rs:124
    C["Already sealed count means marker found<br/>adoption must still open and verify"]
    Q --> D --> P --> S --> W
    P --> C
```

## NF-26.2 Migrator and member reader require different key checks
> **Superseded** by NF-26.9 at 9b551c1 (frozen at 4a73a7a).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:580
    A["Adopt existing envelope<br/>select key by tag zone and epoch"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:558
    O["Verify outer signature and channel<br/>open sealed original and compare identity"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:375
    I["Core checks inner kind, signature, ID,<br/>no zk, channel and timestamp"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:732
    V["Verify recorded digest<br/>declared zk public key is not bound here"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/mod.rs:569
    R["Member reader first compares<br/>held key public key with zk public key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/mod.rs:570
    F["Mismatch gives Failed<br/>even when migrator can open the inner event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:611
    K["Since 6064622, seal guard: refuse unless the zone's current key matches the<br/>highest observed zk epoch and pubkey of its live posts"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:224
    S["Checked per zone before anything is sealed<br/>adoption and verify are unchanged"]
    A --> O --> I --> V
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:604
    DB["DEBT authors' FOLLOW-UP: a zone with no live encrypted post is refused,<br/>blocking FIRST encryption of an all-plaintext zone until an opt-in lands"]
    K --> S
    K -.-> DB
    S -. binds new envelopes only .-> R
    R --> F
    V -. mismatched admin envelope .-> F
```

## NF-26.3 Purge state trusts an incomplete success response

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:591
    G["Require confirmation and nonempty state<br/>all entries Verified or Purged"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:654
    V["Re-fetch and open this chunk's envelopes<br/>failure blocks that chunk"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:667
    D["Ask relay to delete original IDs"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:685
    P["Every ID not skipped becomes Purged<br/>including an unaccounted-for ID"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:689
    W["Deleted-count mismatch only warns"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:518
    N["Later verify excludes Purged entries<br/>zero checks can report no failures"]
    G --> V --> D --> P --> W --> N
```

## NF-26.4 Silent deletion, relay tombstone and audit receipt are separate operations

```mermaid
sequenceDiagram
    participant C as Admin client
    participant H as Delete handler
    participant D as D1
    participant A as Audit logger
    C->>H: NIP-98 authenticated IDs and reason
    Note over H: admin_events.rs:233-249<br/>validates NIP-98 admin auth and body
    H->>D: Read each ID's stored kind
    Note over H,D: admin_events.rs:274-276<br/>absent goes to notFound, other kinds skipped
    H->>D: kind 42 - tombstone under the row's own author, fail-open
    Note over H,D: admin_events.rs:281-286<br/>relay-only, never served to clients
    H->>D: then DELETE the kind-42 row
    Note over H,D: admin_events.rs:288<br/>no kind-5 or broadcast
    D-->>H: Per-ID outcomes or partial failure
    H->>A: Attempt events.delete receipt
    Note over H,A: admin_events.rs:316<br/>discards logger error
    A->>D: Insert admin_log row
    Note over A,D: audit.rs:38<br/>insertion can fail
    H-->>C: 200 on no delete failure<br/>otherwise 500 with partial outcomes
    Note over H,C: admin_events.rs:329<br/>status does not attest audit persistence
```

The tombstone stops the purged plaintext being published again, including after the zone's encryption is turned off; a D1 backup taken before the purge still restores it (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs:28-36`).

## NF-26.5 Malformed-input outcomes differ across readers

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:699
    R["Rust strict inner deserialisation<br/>duplicate and unknown fields rejected"]
    %% Source: ../project/agentbox/management-api/lib/zone-keys.js:553
    J["JavaScript JSON.parse first<br/>duplicate property names collapse"]
    %% Source: ../project/agentbox/management-api/lib/zone-keys.js:556
    K["Check remaining seven property names<br/>then verify final signed event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:632
    S["Rust notices sealed marker without zk<br/>returns Failed"]
    %% Source: ../project/agentbox/management-api/lib/zone-keys.js:598
    P["JavaScript without zk returns Plain<br/>before checking sealed marker"]
    R -. input-parity gap .-> J --> K
    S -. outcome-parity gap .-> P
```

## NF-26.6 Preserved identity does not restore every lookup
> **Superseded** by NF-26.11 at 9b551c1 (frozen at 4a73a7a).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:479
    E["Relay stores envelope ID<br/>public sealed tag names original ID"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:416
    I["After decryption restore original<br/>author, time, ID and reply tags"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/note_view.rs:121
    N["Permalink asks relay for original ID<br/>purged row is absent"]
    %% Source: ../project/agentbox/scripts/dream-forum-suggestions.mjs:300
    T["Suggestions query original root ID<br/>and reply tags hidden inside ciphertext"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:483
    C["Retained old IDs can correlate<br/>envelopes with old plaintext and authors"]
    E --> I
    E --> C
    N -. no matching envelope retrieval .-> I
    T -. no matching envelope retrieval .-> I
```

## NF-26.7 Deleting a sealed original — relay gate, moderator envelope removal, client honour rule

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1403
    K5["kind 5 naming a sealed original's id"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4275
    MEM["Member below TL3: no row, a sealed tag names it<br/>SealedOriginal, refused whole"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4173
    WHY["Why: the author is inside the ciphertext<br/>the relay cannot check it"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4850
    MOD["Admin or TL3: stored, then process_deletion<br/>also removes the wrapping envelopes"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:987
    SHAPE["Only rows with an envelope's whole wire shape<br/>well-formed sealed tag plus a zk tag"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4667
    ADM["Only envelopes whose author is an admin NOW<br/>fail-open on any lookup error"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4674
    TB["Each envelope tombstoned under its real author<br/>then deleted, never in one batch"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/tombstones.rs:166
    FOLD["Client fold_deletion records id and deleter<br/>for every kind 5 it receives"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/tombstones.rs:122
    HON["Restored sealed original hidden only when the deleter<br/>is its verified inner author or a relay-vouched admin"]
    K5 --> MEM --> WHY
    K5 --> MOD --> SHAPE --> ADM --> TB
    K5 -.->|"whatever the relay accepted"| FOLD --> HON
```

`classify_member_target` reads the sealed flag before the tombstone flag (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4275-4276`), and the member refusal says the purge does not yet record original authors (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4181-4183`). A moderator's removal is fail-open (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4622-4624`), and envelopes go one by one, tombstone then delete (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:4671-4682`).

## NF-26.8 Open items on sealed-original deletion
> **Superseded** by NF-32.11 at de31aaa (frozen at 4a73a7a).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2965
    O19["OPEN NF-10 O19, KF-19: an author cannot delete their own migrated post<br/>the member gate refuses every sealed original"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:870
    O19B["The purge's row-author tombstone exists<br/>but the classifier reads the sealed flag first"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/tombstones.rs:123
    DEAD["For a new kind 5 the client's author branch is reachable<br/>only when the author is also admin or TL3"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3398
    O18["DEBT NF-10 O18, KF-18: a migrator who lost admin leaves<br/>envelopes, any current admin's envelope is removable"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/tombstones.rs:19
    O25["OPEN NF-10 O25, KF-27: the client cannot identify TL3<br/>moderators, so on a restored sealed original<br/>their deletions hide nothing client-side"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs:180
    O25B["check-whitelist isAdmin reads whitelist.is_admin only<br/>whitelist.rs:135"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs:184
    O25C["The relay also honours static ADMIN_PUBKEYS admins<br/>auth.rs:184-189, which the client never sees as admin"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/tombstones.rs:14
    DRIFT1["Resolved at nostr-rust-forum 4a73a7a: the comment now says<br/>since #94 the relay refuses such a kind 5 unless admin or TL3"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs:18
    DRIFT2["Resolved at nostr-rust-forum 4a73a7a: comments now name<br/>tombstones::fold_deletion, also relay_do/nip_handlers.rs:2941"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2017-sealed-original-history-migration.md:262
    DRIFT3["DOC-DRIFT: ADR-2017 still records both comments as saying fold_deletions<br/>and left alone, citing nip_handlers.rs:2942; the code moved on at 4a73a7a"]
    O19 --> O19B --> DEAD
    O25 --> O25B --> O25C
    O18
    DRIFT1
    DRIFT2 --> DRIFT3
```

At 4a73a7a the two relay comments name `tombstones::fold_deletion` (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs:18`, `../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2941`), the function that replaced `fold_deletions` (`../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/tombstones.rs:166`). ADR-2017's 2026-11-22 section was not updated: it still says both comments say `fold_deletions` and were left alone, and it places the second at `nip_handlers.rs:2942` (`../nostr-rust-forum/docs/adr/ADR-2017-sealed-original-history-migration.md:262`). DOC-DRIFT, drawn as DRIFT3.

## NF-26.9 Seal key checks, and the explicit opt-in for a zone's first encryption

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:752
    A["Adopt existing envelope: the sealer's own only,<br/>key selected by zk zone and epoch"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:730
    O["Verify outer signature and channel<br/>open sealed original and compare identity"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:625
    I["Core: outer shape, strict inner parse, six checks<br/>plus check 7, the exact outer tag shape"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:1066
    V["Verify looks the key up by zone and epoch,<br/>compares the recorded digest; zk public key not bound here"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:642
    R["Member reader first compares<br/>held key public key with zk public key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:643
    F["Mismatch gives Failed<br/>even when migrator can open the inner event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:787
    K["check_anchor: current key must match the highest<br/>observed zk epoch and pubkey of live posts"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:281
    S["Checked per zone before anything is sealed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:283
    OPT["Refused, but --allow-unanchored-first-encryption given:<br/>first_encryption_refusal decides"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:867
    COND["Fails closed unless NIP-42 authenticated, key named by --expect-zone-key,<br/>granted by another admin, no other epoch, no encrypted post, complete listing"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:343
    REC["Zone recorded as unanchored in the state file"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:637
    PG["Purge of that zone refused until<br/>a member has posted with the sealed key"]
    A --> O --> I --> V
    K --> S
    K -.->|"refusal"| OPT --> COND --> REC --> PG
    S -. binds new envelopes only .-> R
    R --> F
    V -. mismatched admin envelope .-> F
```

The DEBT recorded in NF-26.2 (an all-plaintext zone could not be encrypted for the first time) is answered by an explicit, fail-closed opt-in, not by relaxing the anchor. The verify/reader key-check difference is unchanged.

## NF-26.10 Offline purge commits Purged only after D1 shows the work done

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/offline.rs:1
    M["Offline path reads the relay's local D1<br/>and writes SQL chunks for wrangler"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/offline.rs:931
    P["purge_sql per id: tombstone into deleted_events,<br/>then DELETE the kind-42 row"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/offline.rs:934
    G["Both statements guarded: the verified envelope<br/>must still exist, kind 42, by the migrator"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/offline.rs:955
    L["One admin_log events.delete row per chunk"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/cli.rs:719
    R["purge-offline-commit re-reads D1:<br/>plaintext present, tombstones, envelopes"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/offline.rs:1003
    C["Purged only if Verified, plaintext gone,<br/>tombstoned and envelope present; else skipped"]
    M --> P --> G --> L
    L -. operator applies the chunks .-> R --> C
```

Unlike the online purge in NF-26.3, which marks every non-skipped id Purged from the relay's reply, the offline commit checks the database itself. It needs the operator to apply the SQL to the right D1; no production database was involved here.

## NF-26.11 Preserved identity, and a reply envelope's public topic

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:785
    E["Relay stores envelope ID<br/>public sealed tag names original ID"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:691
    I["After decryption restore original<br/>author, time, ID and reply tags"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:792
    T["A sealed reply's envelope carries an outer e tag<br/>naming the topic its inner event replies to"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:789
    TR["A sealed topic root carries a t topic marker instead"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:675
    SH["Open check 7: the outer may name that topic and nothing else,<br/>no quote targets or mentions"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/note_view.rs:121
    N["Permalink asks relay for original ID<br/>purged row is absent"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:784
    CO["Retained old IDs and the public topic link can correlate<br/>envelopes with old plaintext, authors and threads"]
    E --> I
    E --> CO
    T --> SH
    TR --> SH
    T --> CO
    N -. no matching envelope retrieval .-> I
```

The outer topic tag files a sealed reply under its thread for relay queries (00ca662a); a permalink by an original's id still finds nothing once the plaintext is purged. The agentbox suggestions consumer in NF-26.6 was not re-read: agentbox is private and superseded.
