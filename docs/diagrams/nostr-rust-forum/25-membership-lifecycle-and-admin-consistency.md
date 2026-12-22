---
id: NF-25
title: Membership lifecycle, cohort grants and admin consistency
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2014-member-lifecycle-one-source-of-truth.md
adrs: [ADR-2014, ADR-2016, ADR-2033, ADR-2040]
sources:
  - ../nostr-rust-forum/docs/adr/ADR-2014-member-lifecycle-one-source-of-truth.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/whitelist_sql.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/invites.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/username.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/auto_grant.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admins.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/lib.rs
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

## For developers

The dynamic admin split has a [scoped source-repair successor, NF-29](29-external-review-repairs.md#nf-292-device-lifecycle-and-dynamic-administration-settle-at-their-owners). The dynamic admin split and invite cohort findings are marked resolved at the re-verified stamp 6064622; the revoke-by-code finding was not effective until 94199e5 (NF-25.9); other membership findings remain separate. Re-verified at af4f0d5: the user purge now writes NIP-09 event tombstones (NF-25.5) and the Add User form now sends zone keys (NF-25.7); nothing else in these sources changed. Re-verified at 8a0ca41: revoke by code now updates the selected row (NF-25.9, which supersedes NF-25.4); no other cited source in this topic changed since af4f0d5. Re-verified at 9b551c1: the whitelist pager and the zone-key auto-grant moved into `nostr-bbs-client-core` (ADR-2036); an allocation now approves only the zones the added cohorts open (NF-25.10, which supersedes NF-25.7); removal and demotion write ADR-2040 rotation records only with `ZONE_ROTATION_ENABLED` on.

[The membership audit](../../estate-review/2026-11-01-forum-membership-lifecycle.md) records 37 selected native cases and seven extracted-SQL scenarios. The pager uses the actual Rust implementation with synthetic pages. SQL cases exercise chosen schedules on SQLite, without running the async Worker handlers or live D1. Consolidation below is proposed, not deployed.

## For the business

Approving, demoting and removing a person should give an operator one intelligible result. Today the interface can derive Pending from an incomplete list and report deletion despite incomplete cleanup. A unified lifecycle needs receipts that explain those outcomes.

## NF-25.1 Pending depends on complete and consistent list reads

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/username.rs:492
    A["Auth: active handle reservations"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs:207
    B["Relay: non-expired whitelist<br/>added_at descending, OFFSET pages"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/whitelist.rs:116
    C["Pager stops on short page,<br/>total reached or 500-page cap"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/whitelist.rs:130
    D["Pending = reservations minus<br/>collected case-folded pubkeys"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/whitelist.rs:120
    E["Returns users only<br/>no incomplete-result marker for the page cap"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/whitelist.rs:106
    F["An empty page short of the reported total<br/>is now an error, not a silent stop"]
    F -.-> C
    A --> D
    B --> C --> E --> D
```

The native fixtures reproduce a missing 50,001st member and a live row skipped after deletion shifts the second OFFSET page. An expired row also stays invisible after a cohort grant because the shared statement preserves expiry. None of these cases used a production membership population.

## NF-25.2 Invite replacement can erase an intervening grant

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:220
    A["Invite seeds a whitelist row if absent"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/whitelist_sql.rs:73
    B["Concurrent shared SQL grant<br/>commits members + zoneB"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:236
    C["Invite merges zoneA inside one UPDATE<br/>over the cohorts stored at that moment"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:230
    D["RESOLVED at nostr-rust-forum 6064622: members, zoneA and zoneB<br/>all survive, no replacement from a stale snapshot"]
    A --> B --> C --> D
```

At the earlier stamp this SQLite schedule lost zoneB. At 6064622 the invite merges inside one UPDATE and a native test asserts that members, zone-a and zone-b all survive (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:240-251`). The shared grant SQL also tolerates a malformed legacy cohort value (`../nostr-rust-forum/crates/nostr-bbs-core/src/whitelist_sql.rs:66-72`).

## NF-25.3 A relay-only demotion leaves another source of authority

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/mod.rs:417
    A["Members UI sends set-admin false<br/>to relay endpoint"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs:463
    B["whitelist.is_admin becomes 0"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs:194
    C["Relay dynamic admin query<br/>now returns false"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs:72
    D["RESOLVED at nostr-rust-forum 6064622: auth members.is_admin may remain 1<br/>but the auth resolver no longer reads it"]
    A --> B --> C
    B -.-> D
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs:67
    E["Fixture assumes no static admin grant<br/>static authority is a separate source"]
    E -.-> C
    E -.-> D
```

At the earlier stamp the auth resolver also consulted members. At 6064622 it reads only the static set and the relay whitelist (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs:62-83`), so a relay demotion is authoritative for both resolvers and a failed relay lookup returns false rather than falling through (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs:85`). The fixture executes the write and both store queries.

## NF-25.4 Invite creation and revocation use different identifiers

> **Superseded** by NF-25.9 at 94199e5 (frozen at af4f0d5).

```mermaid
flowchart LR
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:362
    A["Create invite<br/>ID: 8 characters<br/>code: 16 characters"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/invites.rs:175
    B["Client sends code<br/>in revoke URL"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:733
    C["Handler looks up<br/>WHERE id = input OR code = input"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:743
    D["No row: 404<br/>Invite not found"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:761
    E["DEBT: the UPDATE matches WHERE id = the URL value<br/>so a code changes no row yet the reply is ok"]
    A --> B --> C --> D
    C --> E
```

At the earlier stamp the lookup matched id only, so a revoke by code returned 404. At 6064622 the lookup also matches code, but the UPDATE still matches id only (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:761-762`), so a revoke by code can report ok without changing a row; this is read from source, not executed.

## NF-25.5 Current deletion has separate cleanup outcomes

> **Superseded** by ET-12.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/mod.rs:466
    A["Relay deletion must succeed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs:313
    B["DELETE whitelist row<br/>no removed-state membership record"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs:351-358
    B2["delete_events only: NIP-09 tombstones for the author's rows,<br/>then DELETE events and profiles, fail-open"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs:395-397
    B3["reply and audit row carry tombstoned only when a purge ran"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/mod.rs:465
    B4["TENSION: the client checks only for an error and never reads tombstoned"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/mod.rs:484
    C["Primary pod deprovision<br/>failure logs a warning"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/mod.rs:502
    D["Auth member cleanup<br/>failure logs a warning"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/mod.rs:511
    E["UI reports Deleted<br/>refetch is best effort"]
    A --> B --> C --> D --> E
    B -.-> B2 --> B3 -.-> B4
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs:320
    B5["ADR-2040: only with ZONE_ROTATION_ENABLED on,<br/>record the departure as a rotation debt, never undoing the removal"]
    B -.-> B5
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs:360
    OPEN1["OPEN, NF-10 O17 / KF-16: the purge tombstones and deletes by pubkey only,<br/>so device-key and gift-wrap rows are neither tombstoned nor deleted"]
    B2 -.-> OPEN1
```

The storage fixture can grant a new row after deletion. It establishes missing removed-state enforcement, without demonstrating unauthorised re-admission or exercising pod deletion. The NIP-09 tombstones (tables from da08b53, used by this purge since db6ddfc) are event-level: they stop a re-admitted member re-publishing purged events (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs:348-350`), not re-admission itself, and no route removes one short of `reset-db` (O15 / KF-14 in NF-10.14, NF-08.10).

## NF-25.6 Consolidation remains a proposed migration

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2014-member-lifecycle-one-source-of-truth.md:148
    A["PROPOSED: relay owns members<br/>auth retains real names and handles"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2014-member-lifecycle-one-source-of-truth.md:159
    B["PROPOSED: one transition module<br/>state and audit in one batch"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2014-member-lifecycle-one-source-of-truth.md:180
    C["PROPOSED: copy and canonicalise<br/>resolve expiry and admin conflicts"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2014-member-lifecycle-one-source-of-truth.md:188
    D["PROPOSED: dual-write and reconcile<br/>then retire fallback and old readers"]
    A --> B --> C --> D
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs:565
    E["Design check: past suspension timestamp<br/>does not deny under current predicate"]
    E -.-> C
```

The bounded route/migration inventory finds no proposed relay membership module, table or unified endpoint. Phase 1's shared whitelist SQL and DDL exist. Copying a past expiry to a past suspension while declaring the member active needs a defined denial-preserving rule before migration equivalence can be claimed.

## NF-25.7 Both admin allocation paths send zone keys
> **Superseded** by NF-25.10 at 9b551c1 (frozen at 8a0ca41).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:568
    ADD["Add User form captures AutoGrant, since 071e78c"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:608-613
    ADDOK["after add_to_whitelist_signer succeeds:<br/>after_allocation for the new pubkey"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:643
    EDIT["Members cohort editor captures AutoGrant"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:654-656
    EDITOK["after update_cohorts_signer succeeds and a cohort was added:<br/>after_allocation"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/auto_grant.rs:323-328
    NONE["capture is None with no encrypted zone<br/>or no zone-key store: nothing sent"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/auto_grant.rs:456
    ALLOC["after_allocation narrows the grant run to that one pubkey"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/auto_grant.rs:428-433
    RUN["explicit admin action: never-granted targets are approved,<br/>not held for the first-grant confirmation"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/auto_grant.rs:362
    ROSTER["grants are planned from a fresh whitelist roster read"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/auto_grant.rs:466-470
    FAIL["a failed grant is a toast: retry from Admin, Encryption"]
    ADD --> ADDOK --> ALLOC
    EDIT --> EDITOK --> ALLOC
    ADD -.-> NONE
    ALLOC --> RUN --> ROSTER --> FAIL
```

Before 071e78c only the cohort editor sent keys, so a member added through the form with an encrypted-zone cohort waited for an admin's manual sweep. Both paths now share one client-side grant run; the whitelist write and the key grant remain separate steps, and a grant failure does not undo the membership.

## NF-25.8 The auth worker's admin grant and revoke - two databases, one authority

```mermaid
sequenceDiagram
    autonumber
    participant A as Admin client
    participant W as handle_add / handle_remove<br/>nostr-bbs-auth-worker/src/admins.rs:128
    participant G as require_admin, is_admin<br/>nostr-bbs-auth-worker/src/admin.rs:92
    participant R as RELAY_DB whitelist<br/>nostr-bbs-auth-worker/src/admins.rs:155
    participant M as DB members<br/>nostr-bbs-auth-worker/src/admins.rs:179
    participant K as KV admin_pubkeys_cache<br/>nostr-bbs-auth-worker/src/admins.rs:23

    A->>W: POST /api/admins/add, NIP-98 nostr-bbs-auth-worker/src/lib.rs:496
    W->>G: NIP-98 verify, then static set<br/>or whitelist.is_admin only nostr-bbs-auth-worker/src/admin.rs:115 nostr-bbs-auth-worker/src/admin.rs:53
    W->>W: body pubkey must be 64 hex nostr-bbs-auth-worker/src/admins.rs:146
    W->>R: INSERT whitelist is_admin 1, cohorts home,<br/>ON CONFLICT set is_admin 1 nostr-bbs-auth-worker/src/admins.rs:160-171
    R-->>W: error ends the request with 500 nostr-bbs-auth-worker/src/admins.rs:173-174
    W->>M: INSERT members is_admin 1, result discarded nostr-bbs-auth-worker/src/admins.rs:180-191
    W->>K: delete the cache key nostr-bbs-auth-worker/src/admins.rs:194 nostr-bbs-auth-worker/src/admins.rs:100-102
    W-->>A: 200 ok, action admin_added nostr-bbs-auth-worker/src/admins.rs:196-199
    A->>W: POST /api/admins/remove nostr-bbs-auth-worker/src/lib.rs:500
    W->>G: require_admin returns the caller nostr-bbs-auth-worker/src/admins.rs:214
    W->>W: refuses only self-removal, 403 nostr-bbs-auth-worker/src/admins.rs:228-230
    W->>R: UPDATE whitelist SET is_admin 0, error is a 500 nostr-bbs-auth-worker/src/admins.rs:258-264
    W->>R: ADR-2040, only with ZONE_ROTATION_ENABLED on: a demoted admin<br/>is queued for the relay, failure only logged nostr-bbs-auth-worker/src/admins.rs:241 nostr-bbs-auth-worker/src/admins.rs:272-274
    W->>M: UPDATE members SET is_admin 0, result discarded nostr-bbs-auth-worker/src/admins.rs:277-282
    W->>K: delete the cache key nostr-bbs-auth-worker/src/admins.rs:285
    W-->>A: 200 ok, action admin_removed nostr-bbs-auth-worker/src/admins.rs:287-290

    Note over R,M: Only the whitelist confers authority -<br/>the resolver never reads members nostr-bbs-auth-worker/src/admin.rs:4-5 nostr-bbs-auth-worker/src/admin.rs:71-85, see NF-25.3
    Note over K: The KV entry is written by the list route only and read by nothing,<br/>so the bust protects no authority decision nostr-bbs-auth-worker/src/admins.rs:49-50 nostr-bbs-auth-worker/src/admins.rs:89-93
    Note over A,W: No in-repo client calls add or remove - the Members UI uses<br/>the relay's set-admin admin/mod.rs:417, which refuses only demoting the LAST admin<br/> nostr-bbs-relay-worker/src/whitelist.rs:434-445 and leaves members alone nostr-bbs-relay-worker/src/whitelist.rs:463
```

The two paths agree on the whitelist write but guard differently, and only the relay path writes an audit row (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs:468`).

## NF-25.9 Invite revocation binds the selected row's id

```mermaid
flowchart LR
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:335
    A["Create invite<br/>ID: 8 characters<br/>code: 16 characters"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/invites.rs:196
    B["Client sends code<br/>in revoke URL"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:694
    C["SELECT matches WHERE id = input OR code = input"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:741
    D["No row: 404<br/>Invite not found"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:762
    E["UPDATE binds the selected row.id,<br/>not the raw path segment"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:770
    F["INVARIANT: a change count other than one<br/>is a 500 error, never an ok reply"]
    A --> B --> C --> D
    C --> E --> F
```

**What it shows:** a revoke by code selects the row, then updates it by that row's id; the UPDATE keyed on the code, which matched nothing, is gone (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:697`). The guard `require_revoked` (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs:702`) turns a zero-row update into an error.
**Why it is this way:** commit 94199e5 repaired the regression in which lookup accepted a code but the update did not; unit tests pin both the by-id and by-code paths. Read from source and its tests at 8a0ca41, re-read at 9b551c1; no deployed worker was exercised.

## NF-25.10 An allocation approves only the zones its added cohorts open

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:640
    ADD["Add User form captures AutoGrant"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:680-689
    ADDOK["after add_to_whitelist_signer succeeds:<br/>after_allocation for the new pubkey and the cohorts selected"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:719
    EDIT["Members cohort editor captures AutoGrant"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:738-741
    EDITOK["after update_cohorts_signer succeeds and a cohort was added:<br/>after_allocation with the added cohorts only"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs:731-734
    REMOVE["a cohort removed: after_removal,<br/>ADR-2040 rotation, no request with the flag off"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:893-895
    NONE["capture is None with no encrypted zone<br/>or no zone-key store: nothing sent"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:1063-1067
    OPENED["allocation_opened: zones whose required cohorts<br/>the added cohorts meet; none means nothing approved"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:1073-1074
    APPROVE["record the approval for exactly those zones;<br/>other roster zones stay pending unless already known"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:1010-1013
    GATE["with zone rotation on, an unresolved<br/>exclusion registry refuses the run"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:944
    ROSTER["grants are planned from a fresh whitelist roster read"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:1047-1048
    FAIL["a failed run is an error toast;<br/>undelivered grants say retry from Admin, Encryption"]
    ADD --> ADDOK --> OPENED
    EDIT --> EDITOK --> OPENED
    EDIT -.-> REMOVE
    ADD -.-> NONE
    OPENED --> APPROVE --> GATE --> ROSTER --> FAIL
```

At 8a0ca41 an allocation approved every never-granted target for the member (NF-25.7). At 9b551c1 the grant run lives in `nostr-bbs-client-core` and approves only the zones the cohorts just given open, so a zone the roster reaches through another cohort still waits for an explicit approval. The whitelist write and the key grant remain separate steps.
