---
id: NF-08
title: Config projection, zones, the KV/D1/R2 store map and admin authority
area: nostr-rust-forum
aliases:
  NF-08.13: NF-08.14
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
adrs: [ADR-2004, ADR-2006, ADR-2007, ADR-2011, ADR-2012, ADR-2014, ADR-2016, ADR-2022, ADR-2023, ADR-2027, ADR-2028, ADR-2029, ADR-2033, ADR-2037, ADR-2040, ADR-2045]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/devices.rs
  - ../nostr-rust-forum/forum.example.toml
  - ../nostr-rust-forum/SETUP.md
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/schema.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/zone_approval.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/build.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0008_whitelist.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0009_events.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/tests/events_schema.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/whitelist_sql.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/admin_shared.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0002_governance.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0005_governance_receipts.sql
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/migrations/002_mod_wot_invites_welcome.sql
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/migrations/0003_username_reservations.sql
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/migrations/0005_drop_nip1984_reports.sql
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/username.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admins.rs
  - ../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/feature_gate.rs
  - ../nostr-rust-forum/docs/adr/ADR-2029-room-profile-deployment-type.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/moderation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/recipient_keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0013_recipient_keys_proof.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/recipient_keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/moderation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/wot.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/welcome.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/webauthn.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/did.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod_cache.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/agent_disclosure.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/replay.rs
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** Worker and relay checks use current administrator standing. A sanction follows the member’s keys and connection. Public keys use lowercase hexadecimal.

## NF-08.1 forum.toml — the single source of access truth and its projection

```mermaid
flowchart TB
    TOML["forum.toml (operator-owned)<br/>forum.example.toml:49 deployment (profile line 52, ADR-2029 proposed)<br/>forum.example.toml:58 webauthn<br/>forum.example.toml:66 pod<br/>forum.example.toml:76 relay<br/>forum.example.toml:86 admin"]
    TOML2["forum.toml continued<br/>forum.example.toml:96 branding<br/>forum.example.toml:141 zones (4 example blocks, a commented hidden staff zone :189)<br/>forum.example.toml:222 trust :229 invites :236 moderation<br/>forum.example.toml:214 [[ingress]] commented example, ADR-2022<br/>forum.example.toml:250 mesh :276 ratelimit :283 features"]
    TOML3["forum.toml continued<br/>forum.example.toml:297 nip05 :309 [stratum] commented, ADR-2045 :328 provision<br/>forum.example.toml:338 export :348 git :359 governance<br/>forum.example.toml:374 payments :378 payments.token<br/>forum.example.toml:389 calendar :399 preview :414 poker :445 custody"]
    ZC["ZONE_CONFIG JSON (zones serialised)"]
    RELAYENV["relay-worker env<br/>nostr-bbs-relay-worker/wrangler.toml:52"]
    CLIENTENV["client window.__ENV__.ZONE_CONFIG"]
    GATE["relay gate - the real access boundary<br/>nostr-bbs-relay-worker/src/zone_config.rs:209"]
    TILES["client renders tiles from the same JSON"]

    TOML --> ZC
    TOML2 --> ZC
    TOML3 --> ZC
    ZC --> RELAYENV --> GATE
    ZC --> CLIENTENV --> TILES

    N1["INVARIANT: one JSON, two enforcement points - the tiles a member sees and the gate the relay<br/>enforces cannot describe two different models. Relay side parses at nostr-bbs-relay-worker/src/zone_config.rs:276"]
    N2["INVARIANT deny-by-default: an absent or malformed ZONE_CONFIG yields an EMPTY config,<br/>so every zone lookup misses and every gate denies nostr-bbs-relay-worker/src/zone_config.rs:276"]
    N3["forum.example.toml ships zeroed placeholder pubkeys that FAIL validation by design forum.example.toml:86-91"]
    N4["OPEN: [deployment] profile is proposed (ADR-2029), only forum deploys until it is accepted and implemented<br/>forum.example.toml:47, forum.example.toml:52"]
    N5["[[ingress]] recipients are admitted without a whitelist row, role primary, copy or agent (ADR-2022, live)<br/>forum.example.toml:198-218"]
    N6["ADR-2037 channels pins a kind-40 channel to a zone whatever its section tag or channel_zones row says forum.example.toml:121-129,<br/>and every relay channel-to-zone lookup consults pinned_zone before D1 nostr-bbs-relay-worker/src/zone_config.rs:19-23.<br/>A malformed pin fails closed and is logged once per isolate nostr-bbs-relay-worker/src/zone_config.rs:222-233"]
    N7["The native pod tier is gone (ADR-2045, ca256cca): no [native_pod] section remains, and the optional [stratum]<br/>pair names a Stratum node for private member storage forum.example.toml:303-311"]
```

**Open:** `profile` in `[deployment]` selects a `"forum"` or `"room"` wire shape for the life of the deployment, but ADR-2029 is proposed with implementation none and the example file says only `"forum"` deploys until it is accepted (`../nostr-rust-forum/forum.example.toml:47`, `../nostr-rust-forum/docs/adr/ADR-2029-room-profile-deployment-type.md:5`); its dependencies ADR-2027 (accepted, partial, inactive) and ADR-2028 (proposed, partial, inactive) are likewise not live: ADR-2028's zone group binding and epoch uniqueness (decisions 4, 6 and 8) are on main behind `ZONE_GROUPS_ENABLED`, off by default (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs:1-4`, NF-08.9).

## NF-08.2 Zone visibility and the read/write gate lattice

```mermaid
flowchart LR
    subgraph vis["ZoneVisibility"]
        PUB["Public<br/>nostr-bbs-relay-worker/src/zone_config.rs:34"]
        LOCK["Locked (default)<br/>nostr-bbs-relay-worker/src/zone_config.rs:37"]
        HID["Hidden<br/>nostr-bbs-relay-worker/src/zone_config.rs:39"]
    end
    READ["cohorts_can_read<br/>nostr-bbs-relay-worker/src/zone_config.rs:475"]
    WRITE["cohorts_can_write<br/>nostr-bbs-relay-worker/src/zone_config.rs:497"]
    PUBR["is_public_read - Public AND required_cohorts empty<br/>nostr-bbs-relay-worker/src/zone_config.rs:457"]
    DEFS["defs_visible_to_nonmember - anything not Hidden<br/>nostr-bbs-relay-worker/src/zone_config.rs:466"]
    EFF["effective_write_cohorts = write_cohorts ?? required_cohorts<br/>nostr-bbs-relay-worker/src/zone_config.rs:110"]
    ZENC["Zone.encrypted flag<br/>nostr-bbs-relay-worker/src/zone_config.rs:64"]
    MGATE["ENCRYPTION_ENABLED master gate<br/>field nostr-bbs-relay-worker/src/zone_config.rs:192 loaded :211"]
    ISENC["is_encrypted = gate AND zone.encrypted AND NOT is_public_read<br/>nostr-bbs-relay-worker/src/zone_config.rs:447"]

    PUB --> PUBR --> READ
    LOCK --> DEFS
    PUB --> DEFS
    HID -->|"omitted entirely"| DEFS
    EFF --> WRITE
    ZENC --> ISENC
    MGATE --> ISENC
    PUBR -->|"public zones never enforced, even if flagged"| ISENC

    N1["INVARIANT: an EMPTY effective write set denies every non-admin - writes are never anonymous<br/>nostr-bbs-relay-worker/src/zone_config.rs:502"]
    N2["Unknown zone id returns false on BOTH gates - no zone, no access<br/>read nostr-bbs-relay-worker/src/zone_config.rs:477, write nostr-bbs-relay-worker/src/zone_config.rs:499"]
    N3["A public zone with write_cohorts friends is openly readable and inner-circle writable<br/>asserted at nostr-bbs-relay-worker/src/zone_config.rs:698-701"]
    N4["DOC-DRIFT: ENCRYPTION_ENABLED is read from env at zone_config.rs:211 but declared in NO<br/>wrangler.toml [vars] block in any worker - unlike DEVICE_KEYS_ENABLED (see NF-08.8) it has no<br/>documented deployment default, so a deploy that forgets it silently leaves encryption OFF"]
    N5["see NF-08.9 for the shape check that enforces an encrypted zone once is_encrypted is true"]
```

## NF-08.3 Auto-approval of a new joiner — config-driven cohort grant

```mermaid
sequenceDiagram
    autonumber
    participant U as New user
    participant AW as auth-worker username::claim<br/>nostr-bbs-auth-worker/src/username.rs:210
    participant ZA as zone_approval::new_joiner_cohorts_json<br/>nostr-bbs-auth-worker/src/zone_approval.rs:30
    participant D1 as RELAY_DB whitelist INSERT<br/>nostr-bbs-auth-worker/src/username.rs:307

    U->>AW: POST /api/username/claim (NIP-98 authed)
    AW->>ZA: ZONE_CONFIG string
    ZA->>ZA: base cohort vector starts as members zone_approval.rs:31
    ZA->>ZA: for each zone with auto_approve, add required_cohorts de-duplicated zone_approval.rs:34-38
    ZA-->>AW: JSON cohort array
    AW->>D1: whitelist row for the claimed pubkey, ON CONFLICT DO NOTHING username.rs:308

    Note over ZA: INVARIANT opt-in per zone, deny-by-default - absent, empty or malformed ZONE_CONFIG yields exactly the members cohort alone zone_approval.rs:29, tested zone_approval.rs:53-60
    Note over ZA: Only auto_approve zones grant - family and business stay admin-gated zone_approval.rs:74-78
```

## NF-08.4 Persistent stores — which worker binds which D1, KV and R2

```mermaid
flowchart TB
    subgraph d1["D1 databases"]
        AUTHDB["nostr-bbs-auth<br/>auth-worker DB nostr-bbs-auth-worker/wrangler.toml:9"]
        RELDB["nostr-bbs-relay<br/>relay-worker DB nostr-bbs-relay-worker/wrangler.toml:139"]
    end
    subgraph kv["KV namespaces"]
        SESS["SESSIONS nostr-bbs-auth-worker/wrangler.toml:27"]
        PODMETA["POD_META nostr-bbs-pod-worker/wrangler.toml:16"]
        RL["RATE_LIMIT nostr-bbs-preview-worker/wrangler.toml:9"]
        SCFG["SEARCH_CONFIG nostr-bbs-search-worker/wrangler.toml:19"]
        KVALIAS["KV - same physical id as SESSIONS nostr-bbs-auth-worker/wrangler.toml:43"]
    end
    subgraph r2["R2 buckets"]
        PODS["nostr-bbs-pods nostr-bbs-pod-worker/wrangler.toml:10"]
        VECS["nostr-bbs-vectors nostr-bbs-search-worker/wrangler.toml:15"]
    end
    subgraph do["Durable Object"]
        RELAYDO["RELAY class NostrRelayDO<br/>nostr-bbs-relay-worker/wrangler.toml:155 sqlite class :160"]
    end

    AUTHW["auth-worker"] --> AUTHDB
    AUTHW -->|"RELAY_DB nostr-bbs-auth-worker/wrangler.toml:18"| RELDB
    AUTHW --> SESS
    AUTHW --> KVALIAS
    AUTHW -->|"POD_META backwards-compat reads nostr-bbs-auth-worker/wrangler.toml:34"| PODMETA
    AUTHW -->|"PODS nostr-bbs-auth-worker/wrangler.toml:47"| PODS
    RELAYW["relay-worker"] --> RELDB
    RELAYW -->|"REPLAY_DB points at nostr-bbs-auth nostr-bbs-relay-worker/wrangler.toml:150"| AUTHDB
    RELAYW --> RELAYDO
    PODW["pod-worker"] --> PODS
    PODW --> PODMETA
    PODW -->|"REPLAY_DB nostr-bbs-pod-worker/wrangler.toml:25"| AUTHDB
    PODW -->|"RELAY_DB admin reads nostr-bbs-pod-worker/wrangler.toml:32, zero id :34"| RELDB
    SEARCHW["search-worker"] --> VECS
    SEARCHW --> SCFG
    SEARCHW -->|"REPLAY_DB nostr-bbs-search-worker/wrangler.toml:25"| AUTHDB
    PREVW["preview-worker"] --> RL

    N1["INVARIANT: NIP-98 replay lives in ONE database - relay, pod and search bind REPLAY_DB, and auth uses DB, all to<br/>nostr-bbs-auth so cross-worker replay is detected nostr-bbs-relay-worker/wrangler.toml:144-151<br/>auth DB is nostr-bbs-auth nostr-bbs-auth-worker/wrangler.toml:9-10. The preview worker binds no replay store."]
    N2["ANOMALY O11 now DOCUMENTED, not removed: KV and SESSIONS are still the SAME physical namespace id<br/>nostr-bbs-auth-worker/wrangler.toml:28 and :44; the template says the key prefixes are disjoint<br/>nostr-bbs-auth-worker/wrangler.toml:22-25 and a unit test pins the admin cache key outside the rl: prefix<br/>nostr-bbs-auth-worker/src/admins.rs:407"]
    N3["The auth-worker RELAY_DB database_id is a ZERO placeholder that every deployment must override<br/>nostr-bbs-auth-worker/wrangler.toml:20 - shipped unusable on purpose"]
    N5["DRIFT: the pod template's older comment says admin checks use members.is_admin or whitelist.is_admin<br/>through REPLAY_DB nostr-bbs-pod-worker/wrangler.toml:19-20, the newer one beside the RELAY_DB block says<br/>the relay whitelist only nostr-bbs-pod-worker/wrangler.toml:29-30, and the code reads RELAY_DB only<br/>nostr-bbs-pod-worker/src/lib.rs:3645 - see NF-08.7"]
    N4["PROPOSED AND PARKED: ADR-2012 demotes the pod-worker payment D1 from ledger to a height-stamped<br/>derived view over the sidestr chain, with a staleness bound that is an error<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:48-51. Status proposed, implementation partial, inactive<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:5-7, parked at P3 ADR-2012-d1-ledger-becomes-a-chain-view.md:165.<br/>The chain view is not built, so this store map is unchanged - see NF-04.11"]
```

## NF-08.7 Admin authority — three sources, four resolvers, and where they differ

```mermaid
flowchart TB
    CANON["Canonical algorithm and SQL constants<br/>nostr-bbs-core/src/admin_shared.rs:91 ADMIN_PUBKEYS_VAR<br/>nostr-bbs-core/src/admin_shared.rs:109 is_static_admin"]
    S1["1. Static set - ADMIN_PUBKEYS env var"]
    S2["2. RELAY_DB whitelist.is_admin<br/>nostr-bbs-core/src/admin_shared.rs:72"]
    S3["3. auth DB members.is_admin - still defined, no longer consulted by either resolver<br/>nostr-bbs-core/src/admin_shared.rs:76"]
    AUTHIS["auth-worker is_admin - union of static and RELAY_DB only<br/>nostr-bbs-auth-worker/src/admin.rs:53<br/>static nostr-bbs-auth-worker/src/admin.rs:63<br/>RELAY_DB nostr-bbs-auth-worker/src/admin.rs:72"]
    RELIS["relay-worker query_is_admin<br/>nostr-bbs-relay-worker/src/auth.rs:181<br/>static nostr-bbs-relay-worker/src/auth.rs:185<br/>whitelist nostr-bbs-relay-worker/src/auth.rs:194"]

    PODIS["pod-worker is_admin_user - RELAY_DB whitelist.is_admin ONLY, no static set<br/>nostr-bbs-pod-worker/src/lib.rs:3639, read nostr-bbs-pod-worker/src/lib.rs:3645"]
    CHK["GET check-whitelist isAdmin - whitelist row only<br/>nostr-bbs-relay-worker/src/whitelist.rs:136, reply nostr-bbs-relay-worker/src/whitelist.rs:181"]

    CANON --> S1 & S2 & S3
    S1 & S2 --> AUTHIS
    S1 & S2 --> RELIS
    SRCHIS["search-worker - static ADMIN_PUBKEYS ONLY, no D1 - see NF-07.2"]
    S2 --> PODIS
    S1 --> SRCHIS
    S2 --> CHK

    N1["Auth lower-cases at resolver entry nostr-bbs-auth-worker/src/admin.rs:58<br/>Relay query binds its supplied pubkey nostr-bbs-relay-worker/src/auth.rs:195"]
    N2["RESOLVED at nostr-rust-forum 6064622: the auth resolver no longer falls through to auth members<br/>False after the static set and RELAY_DB grant nothing nostr-bbs-auth-worker/src/admin.rs:85"]
    N3["CLOSED at 66ca8d8: the relay used to query members in its OWN D1 where no migration or bootstrap creates<br/>that table, so the branch failed on every call and the error was swallowed. The query is removed, and relay<br/>authority is ADMIN_PUBKEYS union whitelist.is_admin only nostr-bbs-relay-worker/src/auth.rs:185 nostr-bbs-relay-worker/src/auth.rs:194"]
    N3B["DRIFT: the doc comment on query_is_admin still names members - its Task #7 paragraph says the relay<br/>whitelist/members tables may carry no is_admin row, below a paragraph saying the relay no longer queries it<br/>nostr-bbs-relay-worker/src/auth.rs:174 nostr-bbs-relay-worker/src/auth.rs:164"]
    N3C["REVOCATION GAP: RESOLVED at nostr-rust-forum 6064622 - relay set-admin changes only whitelist nostr-bbs-relay-worker/src/whitelist.rs:463<br/>a retained auth members grant no longer confers authority nostr-bbs-auth-worker/src/admin.rs:72"]
    N6["TENSION, NF-10 O25 / KF-27: a static ADMIN_PUBKEYS admin is an admin to the relay, auth and search workers but not to the<br/>pod worker PODIS, a whitelist-only admin is not one to search, and check-whitelist reports isAdmin false for them, which is what the client reads to honour a<br/>restored sealed original's tombstone - see NF-08.10"]
    N4["DOC-DRIFT: ADMIN_PUBKEYS is DECLARED in exactly one wrangler template - the search worker,<br/>nostr-bbs-search-worker/wrangler.toml:41 - yet is read by the auth worker (admin.rs:63) and the relay<br/>(nostr-bbs-relay-worker/src/auth.rs:185). The relay template asserts the opposite: there is no ADMIN_PUBKEYS reader in src/<br/>nostr-bbs-relay-worker/wrangler.toml:44-47. SETUP.md:147-151 never lists it either."]
    N5["Consequence of N4: a by-the-book deployment has NO static admin bootstrap on relay or auth,<br/>and the search worker ships a REAL non-placeholder pubkey as its default admin<br/>nostr-bbs-search-worker/wrangler.toml:41 - the only non-generic value in any template."]
```

The [1 November membership review](../../estate-review/2026-11-01-forum-membership-lifecycle.md) corrects only the normalisation, error-fallback and revocation claims in NF-08.7. The [2 November review](../../estate-review/2026-11-02-forum-config-ci-invariants.md) re-read every citation in this topic, the template and bootstrap notes included, at the declared revision.

## NF-08.14 Auth D1 tables, after the dead report table was dropped - who writes and who reads each

```mermaid
flowchart TB
    RPL["nip98_replay - all four NIP-98 verifiers, INSERT OR IGNORE nostr-bbs-rate-limit/src/replay.rs:13: auth via DB nostr-bbs-auth-worker/src/auth.rs:11,<br/>relay nostr-bbs-relay-worker/src/auth.rs:31, search nostr-bbs-search-worker/src/auth.rs:31 and pod nostr-bbs-pod-worker/src/auth.rs:13 via REPLAY_DB - one table, so replay is cross-worker"]
    MEM["members - W invite redemption, one batch with the reservation nostr-bbs-auth-worker/src/invites.rs:574 nostr-bbs-auth-worker/src/invites.rs:659, /api/admins nostr-bbs-auth-worker/src/admins.rs:182 nostr-bbs-auth-worker/src/admins.rs:279,<br/>delete-member nostr-bbs-auth-worker/src/admins.rs:339. R the invite flow only nostr-bbs-auth-worker/src/invites.rs:135. NOT read by any admin resolver; the shared<br/>members SQL constants have no caller in the workspace nostr-bbs-core/src/admin_shared.rs:76 nostr-bbs-core/src/admin_shared.rs:82"]
    MOD["moderation_actions, AUTH copy - W /api/mod/ban and siblings nostr-bbs-auth-worker/src/moderation.rs:257, R /api/mod/actions nostr-bbs-auth-worker/src/moderation.rs:415.<br/>A different table from the relay copy the ban gate reads - NF-08.12"]
    MRP["mod_reports - W /api/mod/report nostr-bbs-auth-worker/src/moderation.rs:342, action nostr-bbs-auth-worker/src/moderation.rs:589<br/>R /api/mod/reports nostr-bbs-auth-worker/src/moderation.rs:501 nostr-bbs-auth-worker/src/moderation.rs:572"]
    WOT["wot_entries - W wot.rs:320 wot.rs:389, deletes wot.rs:312 wot.rs:401 - R wot.rs:165 wot.rs:462"]
    INST["instance_settings - W seed schema.rs:164, welcome welcome.rs:226 welcome.rs:279, wot wot.rs:220 wot.rs:331<br/>R welcome.rs:82 wot.rs:117 nostr-bbs-auth-worker/src/invites.rs:117"]
    USR["username_reservations - W claim username.rs:237, release username.rs:376, real name username.rs:435, dismiss username.rs:766,<br/>delete-member nostr-bbs-auth-worker/src/admins.rs:341 - R username.rs:191 username.rs:344 username.rs:466 username.rs:492"]
    NIP["reports (the relay's D1) - W relay kind-1984 projection nostr-bbs-relay-worker/src/moderation.rs:75, R auth GET /api/moderation/reports through RELAY_DB nostr-bbs-auth-worker/src/moderation.rs:632 nostr-bbs-auth-worker/src/moderation.rs:675.<br/>The auth bootstrap no longer creates nip1984_reports nostr-bbs-auth-worker/src/schema.rs:53, and migration 0005 drops it nostr-bbs-auth-worker/migrations/0005_drop_nip1984_reports.sql:10"]
    CH["challenges - W webauthn.rs:803 webauthn.rs:1203, deletes webauthn.rs:800 webauthn.rs:1094 webauthn.rs:1467 - R webauthn.rs:719 webauthn.rs:1350"]
    CRED["webauthn_credentials - W webauthn.rs:1081, counter webauthn.rs:1464<br/>R webauthn.rs:1042 webauthn.rs:1168 webauthn.rs:1273 webauthn.rs:1496 nostr-bbs-auth-worker/src/did.rs:49"]
    RPL --> MEM --> MOD --> MRP --> WOT
    INST --> USR --> NIP --> CH --> CRED
```
