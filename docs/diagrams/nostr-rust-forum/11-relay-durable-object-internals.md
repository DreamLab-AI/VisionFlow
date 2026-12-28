---
id: NF-11
title: Inside the relay Durable Object — sessions, storage, filters, broadcast, projection, receipts and the scheduled sweeps
area: nostr-rust-forum
aliases:
  NF-11.6: NF-11.20
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
adrs: [ADR-2005, ADR-2006, ADR-2010, ADR-2011, ADR-2013, ADR-2014, ADR-2017, ADR-2018, ADR-2023, ADR-2033, ADR-2038]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/session.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/broadcast.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/filter.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod_cache.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/calendar_projection.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/push_fanout.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip42.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/read_cache.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust_sweep.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/nip11.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/audit.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/profiles.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/agent_disclosure.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/moderation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/section_stats.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/topic_page.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/writes_closed.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/single_flight.rs
  - ../nostr-rust-forum/docs/adr/ADR-2038-one-request-returns-a-section-s-topic-stats.md
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** Worker and relay checks use current administrator standing. A sanction follows the member’s keys and connection. Public keys use lowercase hexadecimal.

## NF-11.2 Hibernation — recover_untracked_sessions runs on EVERY wake path

```mermaid
sequenceDiagram
    autonumber
    participant C1 as Sleeping socket A
    participant C2 as Waking socket B
    participant DO as NostrRelayDO
    participant ST as DO storage

    Note over DO: DO hibernates - sessions map, next_session_id and rate limits are gone, but sockets and their sid/ip tags survive relay_do/mod.rs:277
    alt a NEW connection wakes the DO
        C2->>DO: fetch - Upgrade websocket relay_do/mod.rs:235
        DO->>DO: recover_untracked_sessions FIRST, before a new id is allocated relay_do/mod.rs:261
        DO->>ST: for every tagged socket NOT yet tracked - load challenge, subscriptions, authed_pubkey relay_do/session.rs:186-218
        ST-->>DO: A rejoins sessions with its restored state
    else a FRAME on an old socket wakes the DO
        C1->>DO: websocket_message relay_do/mod.rs:315
        DO->>DO: find_session_id in memory relay_do/session.rs:40
        alt not found - woke from hibernation
            DO->>ST: recover_session for THIS socket relay_do/session.rs:75
            DO->>DO: recover_untracked_sessions for every OTHER tagged socket relay_do/session.rs:109
        end
    end

    Note over DO: INVARIANT session ids survive a wake: allocate_session_id resumes from a persisted mark in DO storage and never below 1, so a fresh isolate cannot reuse a stale session id and inherit its ws_auth row relay_do/session.rs:285 relay_do/session.rs:302 relay_do/mod.rs:120 relay_do/session.rs:534
    Note over DO: INVARIANT: recover_untracked_sessions runs on BOTH wake paths relay_do/session.rs:159-161 - a new connection that skipped it would publish to an empty sessions map, so sleeping subscribers (zone-key grants included) never see it relay_do/session.rs:164-165
    Note over DO: INVARIANT: the challenge issued BEFORE hibernation is preserved per socket, so a client that connected earlier can still answer its ORIGINAL challenge relay_do/session.rs:435-440
    Note over ST: authed_pubkey is persisted per session id, so authenticated operations continue across the hibernation boundary for every recovered socket, not only the one that woke the DO relay_do/session.rs:199
    Note over DO: recovered_challenge is a PURE decision function, unit-testable without a DO relay_do/session.rs:444
```

## NF-11.5 Broadcast — the kind-1059 delivery gate

```mermaid
sequenceDiagram
    autonumber
    participant H as handle_event after save
    participant B as broadcast_event<br/>relay_do/broadcast.rs:76
    participant S as Session candidate
    participant W as WebSocket

    H->>B: event
    B->>B: if kind 1059, extract the recipient p tag relay_do/broadcast.rs:79
    B->>B: snapshot candidates - authed pubkey, socket, subscriptions relay_do/broadcast.rs:99
    loop each candidate relay_do/broadcast.rs:125
        alt event is a protected-read kind - 4, 13, 14, 1059, 30910-30916
            B->>B: protected_read_permitted_with_keys per session: a DM needs an authenticated party to it, a moderation event needs AUTH only in nip42 mode relay_do/broadcast.rs:137-138 relay_do/nip42.rs:99
        end
        alt event is kind 1059
            B->>B: that session's inbox and readable epoch keys, looked up only for a wrap relay_do/broadcast.rs:127-135
            B->>B: skip unless the session is AUTHENTICATED as that recipient, or holds it as an inbox or epoch key relay_do/broadcast.rs:152-156
        end
        B->>B: zone-scoped kinds only - 40 to 42, the reference kinds 7, 1111 and 1984, calendar, kanban: resolve_viewer_context then authorize_event relay_do/broadcast.rs:68 relay_do/broadcast.rs:89 relay_do/broadcast.rs:172
        B->>W: deliver if the event matches that subscription's filters
    end

    Note over B: INVARIANT NIP-59: a sealed DM is delivered ONLY to the session whose AUTHENTICATED pubkey matches the p tag - subscribing to kind 1059 is not enough relay_do/broadcast.rs:77-79
    Note over B: INVARIANT the protected-read check runs per event AND per session on the live path too: a filter that omits kinds names none, passed both REQ filter gates and is stored as a subscription, so without this check it would be handed every later moderation event and DM envelope relay_do/broadcast.rs:116-121 relay_do/broadcast.rs:46
    Note over B: This is the read-side twin of the write-side recipient gate in NF-03.5. Admission bounds who may PUBLISH a wrap, this bounds who may RECEIVE one.
    Note over B: INVARIANT what broadcast matches against is the GATED filter, because handle_req now stores the authorised filter rather than the client's raw one relay_do/nip_handlers.rs:2277-2280 relay_do/nip_handlers.rs:2281-2284 - see NF-03.14
    Note over B: A separate filter-level gate rewrites kind-1059 REQ filters to a mandatory #p in BOTH auth modes relay_do/nip_handlers.rs:2988 - so DM privacy never depends on AUTH_MODE relay_do/nip42.rs:310-313. With recipient keys on, the stored filter keeps the client's p tag and this per-session match is the isolation relay_do/nip_handlers.rs:3004-3009
```

## NF-11.7 ModCache — a 60-second ban gate that fails CLOSED

```mermaid
stateDiagram-v2
    [*] --> Miss: is_blocked<br/>relay_do/mod_cache.rs:67
    Miss --> Load: entry absent or older than 60 s<br/>relay_do/mod_cache.rs:80, TTL relay_do/mod_cache.rs:21
    Load --> None: no active action - ADMITTED<br/>relay_do/mod_cache.rs:27
    Load --> Banned: BLOCKED<br/>relay_do/mod_cache.rs:29
    Load --> MutedUntil: blocked while the timestamp is in the future<br/>relay_do/mod_cache.rs:31
    Load --> Unknown: D1 fault - BLOCKED anyway<br/>relay_do/mod_cache.rs:36
    None --> [*]
    Banned --> [*]
    MutedUntil --> [*]
    Unknown --> [*]

    note right of Unknown
        INVARIANT fail-closed: a transient D1 fault returns Unknown, which
        is_blocked maps to TRUE relay_do/mod_cache.rs:67 - a database blip must
        not let a banned author publish
    end note
    note right of Load
        INVARIANT: an Unknown is NEVER cached relay_do/mod_cache.rs:85 - caching a
        transient fault would extend one blip into a 60-second outage for every
        innocent author. Only a real verdict is stored.
        Resolution from the action rows is pure: resolve_block relay_do/mod_cache.rs:145
    end note
    note left of Unknown
        The admission allowlist refuses on a fault too: whitelist_lookup
        retries after 80 and 250 ms, then returns an error when the D1
        binding, the bind or the query still fails relay_do/storage.rs:935
        relay_do/storage.rs:970, and the write is refused with an error:
        retry reason, not a denial relay_do/nip_handlers.rs:1258
        relay_do/nip42.rs:333-334. Neither gate admits on a D1 fault.
    end note
    note right of Miss
        invalidate relay_do/mod_cache.rs:59 is called the moment an admin mirrors a
        ban or unban, so a lifted ban stops being enforced without waiting out the
        TTL - see NF-03.10
    end note
```

## NF-11.8 The tiered NIP-52 calendar projection — the README's "tiered calendar"

```mermaid
flowchart TB
    PT["project_tier - pure, unit-testable<br/>relay_do/calendar_projection.rs:72"]
    OWN["is_owner or is_admin to Full<br/>relay_do/calendar_projection.rs:80"]
    CADM["admin cohort to Full<br/>relay_do/calendar_projection.rs:87"]
    VEN["venue_is_shared = is_known_venue<br/>relay_do/calendar_projection.rs:91"]
    FAM["family cohort to Full<br/>relay_do/calendar_projection.rs:94"]
    FRI["friends cohort<br/>relay_do/calendar_projection.rs:99"]
    FRIV["family or business zone at a SHARED venue to FreeBusy<br/>relay_do/calendar_projection.rs:105"]
    FRIO["off-site to Omit<br/>relay_do/calendar_projection.rs:116"]
    BUS["business cohort - own zone Full, family and friends Omit<br/>relay_do/calendar_projection.rs:121 relay_do/calendar_projection.rs:125"]
    DEF["any other zone, for any viewer, to Omit<br/>relay_do/calendar_projection.rs:138"]
    PUB["public zone to Full for friends, business and uncohorted viewers<br/>relay_do/calendar_projection.rs:112 relay_do/calendar_projection.rs:127 relay_do/calendar_projection.rs:137"]

    PT --> OWN --> CADM --> VEN
    VEN --> FAM & FRI & BUS
    FRI --> FRIV & FRIO
    PT --> DEF
    PT --> PUB

    N1["Three outcomes only: Full serves the event as-is, FreeBusy serves to_free_busy, Omit drops it<br/>relay_do/calendar_projection.rs:53 relay_do/calendar_projection.rs:66-68"]
    N2["INVARIANT deny-by-default: the terminal arm is Omit relay_do/calendar_projection.rs:138 - a viewer with<br/>no recognised cohort must remain UNAWARE the event exists relay_do/calendar_projection.rs:58"]
    N3["Free/busy keeps start, end, venue and a busy flag ONLY. An event NOT at a recognised venue is omitted<br/>rather than shown as free/busy, so friends see venue blocking and never off-site activity<br/>relay_do/calendar_projection.rs:25-29 - this is what makes 'you learn the room is booked, not whose party<br/>it is' true rather than aspirational"]
    N4["README.md:81 now states only the three outcomes and makes no test-count claim. The module carries<br/>its own 25-test suite from relay_do/calendar_projection.rs:190, and the write side is gated by the<br/>SAME function, see NF-03.12 N3"]
```

## NF-11.11 The trust demotion sweep — keyset paging, explicit outcomes

```mermaid
sequenceDiagram
    autonumber
    participant CR as cron trigger every 5 min<br/>nostr-bbs-relay-worker/wrangler.toml:163
    participant SW as sweep_inactive_demotions<br/>trust_sweep.rs:538
    participant RUN as run_demotion_sweep<br/>trust_sweep.rs:244
    participant POL as trust::decide_demotion<br/>trust.rs:326
    participant D1 as whitelist + admin_log

    CR->>SW: scheduled entry, see NF-03.1
    SW->>RUN: page candidates by keyset cursor
    RUN->>D1: page query ordered by (last_active_at, pubkey) trust_sweep.rs:379
    loop each row
        RUN->>RUN: advance cursor before policy or commit trust_sweep.rs:291
        RUN->>POL: decide Hold or Demote - the SHARED pure policy
        alt Demote
            RUN->>D1: trust UPDATE and audit INSERT in ONE batch trust_sweep.rs:504
            RUN->>RUN: counters move only on a CONFIRMED commit trust_sweep.rs:302
        end
    end
    RUN-->>SW: DemotionSweepResult trust_sweep.rs:142

    Note over RUN,POL: scanned equals demoted plus held plus failed trust_sweep.rs:170-171<br/>This accounts for visited rows, not unseen candidates
    Note over RUN,D1: Page failure aborts, row failure increments failed<br/>trust_sweep.rs:117-121 trust_sweep.rs:154
    Note over RUN,POL: Held and failed rows advance the cursor trust_sweep.rs:239<br/>RESOLVED at nostr-rust-forum 6064622: a capped or aborted run stores its resume cursor and the next tick reads it back trust_sweep.rs:544-557 trust_sweep.rs:560-564<br/>See NF-24.2 and NF-29
```

## NF-11.12 Keyset repairs and the remaining bounded-fairness gap

```mermaid
flowchart TB
    PROB["The sweep MUTATES the very column its candidate predicate filters on - trust_level<br/>trust_sweep.rs:13-14"]
    OFF["With LIMIT/OFFSET each demoted row shrinks the result set UNDERNEATH the offset<br/>trust_sweep.rs:14-16"]
    CONC["Concretely: 400 eligible rows, batch 200, all of page one demoted to TL0 - page two asks<br/>OFFSET 200 over a set now holding 200 rows, gets nothing, and the sweep stops having done half<br/>the work while reporting clean completion trust_sweep.rs:17-20"]
    FIX["A keyset cursor over (last_active_at, pubkey) is immune: neither column is written by a demotion,<br/>so every row's ordering key is stable across the mutation boundary trust_sweep.rs:22-25"]
    TIE["The pubkey tiebreak makes the order TOTAL, so a cohort sharing one last_active_at - the common<br/>case for bulk-seeded rows - pages deterministically instead of looping or skipping trust_sweep.rs:26-29"]
    OUT["Outcomes made explicit: the previous implementation discarded both the UPDATE and the audit INSERT<br/>result and returned the PLANNED level, so a failed write was indistinguishable from a committed one<br/>and the demoted count included demotions that never happened trust_sweep.rs:32-38"]

    PROB --> OFF --> CONC --> FIX --> TIE
    PROB --> OUT

    N1["OFFSET and unchecked demotion writes are historical.<br/>Current conditional audit follows the snapshot-guarded UPDATE<br/>trust_sweep.rs:434 trust_sweep.rs:441"]
    N2["TL2 to TL0 is deliberate: one committed transition per row<br/>does not mean one rung trust_sweep.rs:234-236"]
    N3["RESOLVED at nostr-rust-forum 6064622: capped resumption persists the cursor in trust_sweep_state<br/>trust_sweep.rs:560-564; a held or failed prefix no longer starves later rows - see NF-24.2"]
    FIX --> N1
    TIE --> N2
    OUT --> N3
```

## NF-11.14 NIP-11 — the relay information document cannot lie about its own gate

```mermaid
flowchart TB
    RI["relay_info<br/>nostr-bbs-relay-worker/src/nip11.rs:139"]
    AM["auth_mode from the SAME parse_auth_mode the DO uses<br/>nostr-bbs-relay-worker/src/nip11.rs:163"]
    LBL["nip42 to write_model nip42+allowlist, rejection auth-required<br/>nostr-bbs-relay-worker/src/nip11.rs:169-172"]
    ALT["allowlist to write_model whitelist, rejection blocked<br/>nostr-bbs-relay-worker/src/nip11.rs:175"]
    NIPS["supported_nips from SUPPORTED_NIPS: 1 9 11 16 33 40 42 45 50 56 59 65 98, NIP-29 deliberately absent<br/>nostr-bbs-relay-worker/src/nip11.rs:16 served nip11.rs:212, asserted nip11.rs:348"]
    ESC["escalation_defaults block<br/>nostr-bbs-relay-worker/src/nip11.rs:40, tier read at nip11.rs:151, posture nip11.rs:155"]

    RI --> AM --> LBL
    AM --> ALT
    RI --> NIPS & ESC

    N1["INVARIANT: the advertised auth_required must reflect the mode the handlers ACTUALLY enforce - it is<br/>sourced from the same parser, so the NIP-11 claim can never drift from behaviour<br/>nostr-bbs-relay-worker/src/nip11.rs:160-162. This is the strongest possible refutation of the stale<br/>README status row in NF-03.3."]
    N2["The escalation block is explicitly a SCAFFOLD whose authoritative schema is owned by agentbox -<br/>said in the served document itself nostr-bbs-relay-worker/src/nip11.rs:60.<br/>EXTERNAL: see AB-15, and NF-06.12"]
    N5["CHANGED since 6064622: NIP-29 left the advertised list because the relay only gates the NIP-29 admin kinds and<br/>implements no group semantics nostr-bbs-relay-worker/src/nip11.rs:13-15 - the gate itself stays, see NF-03.4 step 12.<br/>With ZONE_GROUPS_ENABLED on, the document also serves the zone-to-group binding nip11.rs:298-307"]
    N3["NIP-45 COUNT is handled at relay_do/nip_handlers.rs:3880. NIP-50 is the REQ search field, applied in SQL<br/>relay_do/filter.rs:197 and on the live path relay_do/filter.rs:585. profiles::handle_search<br/>nostr-bbs-relay-worker/src/profiles.rs:259 is a separate REST endpoint, not NIP-50"]
```

## NF-11.15 Admin and moderation surfaces on the worker

```mermaid
flowchart TB
    UA["user_admin<br/>delete_user user_admin.rs:248 | suspend user_admin.rs:408 | silence user_admin.rs:486<br/>notes get user_admin.rs:548 set user_admin.rs:576 | aliases list user_admin.rs:634 set user_admin.rs:674<br/>delete user_admin.rs:930"]
    MOD["moderation<br/>insert_report moderation.rs:62 | list moderation.rs:142 | resolve moderation.rs:234"]
    AUD["audit<br/>log_admin_action audit.rs:25 | list audit.rs:82"]
    PRO["profiles<br/>batch profiles.rs:96 | search profiles.rs:259 - search excludes pubkey_aliases old_pubkey rows"]
    AGD["agent_disclosure<br/>handle_agent_disclosure agent_disclosure.rs:109"]

    UA --> AUD
    MOD --> AUD

    N1["suspend and silence are the two states the admission pipeline reads at NF-03.4 step 8 -<br/>written here, enforced there"]
    N2["profiles::batch is what the forum client's ProfileCache fetches over HTTP rather than by relay REQ -<br/>see NF-05.6; profiles::search is the REST GET /api/profiles/search profiles.rs:256, separate from<br/>the relay's NIP-50 REQ search, see NF-11.20"]
    N3["agent_disclosure is a PUBLIC endpoint - the client's agent badge reads it without auth, see NF-30.2.<br/>It is how a reader can tell a human post from an agent post."]
    N4["The user_admin and moderation mutations call log_admin_action nostr-bbs-relay-worker/src/audit.rs:25 -<br/>user_admin.rs:372 user_admin.rs:456 user_admin.rs:519 user_admin.rs:614 user_admin.rs:893 user_admin.rs:969 moderation.rs:390 -<br/>into admin_log, the table the trust sweep also writes trust_sweep.rs:441 - see NF-08.5.<br/>DEBT: every call discards the result, so a failed audit write never fails the mutation"]
    N5["A key REPLACED via pubkey_aliases is excluded from both search shapes - roster mode profiles.rs:315<br/>and query mode profiles.rs:326 - so a renamed pubkey never shows twice under two identities"]
    N7["OPEN (NF-10 O16, KF-15): GET /api/reports lists reportedPubkey exactly as the reporter's p tag claimed it<br/>relay_do/nip_handlers.rs:5986 moderation.rs:211, with no join to the stored event - handle_list_reports moderation.rs:142.<br/>Only the resolve route reads the stored row's real author, after the decision moderation.rs:337-345"]
    N8["OPEN (NF-10 O17, KF-16): the user purge tombstones and deletes by pubkey only user_admin.rs:352-363, so events signed by<br/>the user's registered device keys and gift wraps they sent or received (throwaway authors) are untouched"]
    N6["INVARIANT since 1a26e51: alias_set with inherit_cohorts grants the old key's cohorts to the new one through the<br/>shared merge statement, so the successor keeps any cohort it already held; admin is carried only on request<br/>user_admin.rs:862-864 user_admin.rs:873. Unlinking an alias does not revoke what was inherited user_admin.rs:925-927"]
```

**Debt:** each admin mutation in `user_admin` and `moderation` discards the result of its audit write (`let _ = audit::log_admin_action(`, `../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs:372`), so `admin_log` can miss a mutation that took effect.

## NF-11.16 ADR-2017 sealed originals — migrating history into an encrypted zone without a fresh-write hole

```mermaid
flowchart TB
    VAL["validate_event<br/>relay_do/nip_handlers.rs:2109"]
    DRIFT["timestamp_drift_ok<br/>relay_do/nip_handlers.rs:2174"]
    EXEMPT["sealed_drift_exempt - kind 42 AND a well-formed sealed tag<br/>relay_do/nip_handlers.rs:2164"]
    PAST["exempt ONLY from the past bound - created_at must still not be in the future<br/>relay_do/nip_handlers.rs:2175"]
    HAS["has_sealed_tag - ANY sealed tag, well formed or not<br/>relay_do/nip_handlers.rs:1614"]
    REJ["sealed_write_rejection<br/>relay_do/nip_handlers.rs:2195"]
    ADMIN["not admin -> SEALED_ADMIN_ONLY<br/>relay_do/nip_handlers.rs:2204"]
    ENCZ["zone not encrypted -> SEALED_ENCRYPTED_ZONES_ONLY<br/>relay_do/nip_handlers.rs:2207"]
    CIPHER["is_zone_ciphertext shape check - NIP-44 v2 ciphertext, no readable text even for admins<br/>zone_config.rs:528, gate at relay_do/nip_handlers.rs:1632"]
    OK["event accepted, saved with its ORIGINAL created_at"]

    VAL --> DRIFT --> EXEMPT --> PAST
    HAS --> REJ --> ADMIN
    REJ --> ENCZ
    ENCZ -.-> CIPHER --> OK

    N1["INVARIANT: the drift exemption and the write rejection are SEPARATE gates that must both hold - a<br/>malformed sealed marker fails parse_sealed so EXEMPT never fires, but HAS still fires on the raw tag, so<br/>the write is refused rather than silently accepted as a fresh non-exempt event<br/>relay_do/nip_handlers.rs:2160-2163"]
    N2["INVARIANT: order matters. An UNSCOPED channel otherwise lets any whitelisted member post, so the<br/>encrypted-zone check must reject a sealed envelope there even from an admin - checked BEFORE the ordinary<br/>zone-write gate, not folded into it relay_do/nip_handlers.rs:1610-1621"]
    N3["The relay holds no zone key, so CIPHER is a SHAPE check only - it cannot prove the ciphertext decrypts<br/>to anything, only that it is not plaintext masquerading as migrated history relay_do/nip_handlers.rs:1629-1632"]
    N4["Why this exists: an envelope keeps its original created_at so pagination, ordering and client unread<br/>logic stay correct across a migration that is usually far older than MAX_TIMESTAMP_DRIFT (7 days)<br/>relay_do/nip_handlers.rs:2153-2155"]
```

## NF-11.17 ADR-2018 read-side caching — per-DO memos and a throttled activity ledger

```mermaid
flowchart TB
    ZONE["cached_channel_zone - a zone-config pin first, then a 60s memo of zones and a 5s memo of no zone<br/>relay_do/nip_handlers.rs:3101 relay_do/nip_handlers.rs:3117-3129"]
    COH["cached_viewer_cohorts - 60s memo of cohorts, is_admin, BOTH outcomes cached<br/>relay_do/nip_handlers.rs:3406"]
    DEV["cached_device_owner - 60s memo, BOTH outcomes cached<br/>relay_do/nip_handlers.rs:3419"]
    TTL["TtlCache generic memo, entries expire ttl_secs after being stored<br/>read_cache.rs:309"]
    READ["note_read_activity - accumulates delivered reads<br/>relay_do/nip_handlers.rs:3727"]
    WRITE["note_write_activity - records EVERY accepted EVENT; only the stamp and promotion check are throttled<br/>relay_do/nip_handlers.rs:3737 relay_do/nip_handlers.rs:3736"]
    LEDGER["ActivityLedger - flush at most once per pubkey per 300s, or at 50 pending reads<br/>read_cache.rs:361, thresholds read_cache.rs:49-53"]
    FLUSH["flush_activity - increment_posts_read_by, update_last_active, check_promotion<br/>relay_do/nip_handlers.rs:3744"]

    ZONE & COH & DEV --> TTL
    READ & WRITE --> LEDGER --> FLUSH

    N1["Why: authorize_event ran TWO D1 queries per kind-40/42 event delivered, and resolve_viewer_context<br/>re-read device-owner and cohort rows on every frame - a 50-message channel cost ~110 D1 queries, and one<br/>busy evening exhausted the D1 free-tier row-read budget before a human read anything read_cache.rs:5-15"]
    N2["DOC-DRIFT: the module doc still says a negative channel-zone result is never cached read_cache.rs:24-26,<br/>but no zone is now memoised for NEGATIVE_LOOKUP_TTL_SECS = 5 s read_cache.rs:47 relay_do/nip_handlers.rs:3120-3122,<br/>so a newly bound channel can read as unscoped for up to five seconds, not a minute"]
    N3["The 60s TTL matches the existing ModCache (NF-11.7): a cohort revocation or zone re-binding self-heals<br/>within the same window the moderation cache already accepts read_cache.rs:22-23"]
    N4["Stamps are activity SIGNALS for the six-month inactivity sweep (NF-11.11) and TL0-to-TL1 promotion, so a<br/>five-minute coalescing delay is invisible; a DO eviction can drop at most one window of pending reads<br/>read_cache.rs:31-33"]
    N5["Everything here is PURE over an explicit now, so the TTL and flush-threshold decisions are unit-tested<br/>natively without the Workers runtime read_cache.rs:35-36"]
    N6["The same TtlCache now also backs five flagged-off memos - recipient rows and keys (Phase 2), epoch zone, epoch rows<br/>and zone epoch (ADR-2028) relay_do/mod.rs:164-174, filled through cached_recipient_keys and cached_epoch_zone<br/>relay_do/nip_handlers.rs:3069 relay_do/nip_handlers.rs:3557"]
```

[The trust-transition review](../../estate-review/2026-11-01-forum-trust-transitions.md) qualifies NF-11.11/12 with repeated capped-tick tests and confirms the repaired demotion transaction. Promotion has separate unchecked writes; see NF-24.3.

## NF-11.20 Subscription matching — the REQ filter predicate, frame limits and the subscription cap

```mermaid
flowchart TB
    F["NostrFilter<br/>relay_do/filter.rs:17"]
    FLDS["ids relay_do/filter.rs:19 | authors relay_do/filter.rs:21 | kinds relay_do/filter.rs:23<br/>since relay_do/filter.rs:25 | until relay_do/filter.rs:27 | limit relay_do/filter.rs:29"]
    M["event_matches_filters<br/>relay_do/filter.rs:556"]
    C1["ids: event.id must be in the set relay_do/filter.rs:559"]
    C2["authors: event.pubkey must be in the set relay_do/filter.rs:564"]
    C3["kinds: event.kind must be in the set relay_do/filter.rs:569"]
    C4["since / until bound created_at relay_do/filter.rs:574 relay_do/filter.rs:579"]
    C4B["search: NIP-50 content substring, ASCII case-insensitive like the SQL LIKE<br/>relay_do/filter.rs:584 relay_do/filter.rs:585"]
    C5["tag filters: at least one tag must match relay_do/filter.rs:602"]
    OK["all constraints satisfied relay_do/filter.rs:610"]
    HELP["tag_value relay_do/filter.rs:663 | d_tag_value relay_do/filter.rs:693"]
    TAGPLAN["tag_filter_plan decides each #tag key - Ignore, MatchNothing or Values - for BOTH the SQL builder and the live matcher<br/>relay_do/filter.rs:497, used at relay_do/filter.rs:176 and relay_do/filter.rs:595"]
    PROBE["a #probe filter is MatchNothing, so the seeded-probe tag can never be queried for<br/>relay_do/filter.rs:509"]
    SQL["build_filter_query: the first tag filter walks idx_event_tags_time newest-first, so a page costs<br/>about limit rows whatever the channel's size relay_do/filter.rs:138 relay_do/filter.rs:107-115"]

    F --> FLDS --> M
    M --> C1 --> C2 --> C3 --> C4 --> C4B --> C5 --> OK
    M -.-> HELP
    TAGPLAN --> PROBE
    C5 -.-> TAGPLAN
    TAGPLAN -.-> SQL

    N1["Semantics are AND across fields, OR within a field - an absent field is UNCONSTRAINED, which is why<br/>a filter naming no kinds requests everything and is still not blocked by the protected-read gate<br/>(asserted relay_do/nip42.rs:499). See NF-03.3."]
    N2["The SAME predicate serves both directions: query_events_checked replays history relay_do/storage.rs:806 and<br/>broadcast_event tests each live event against every session subscription - see NF-11.5"]
    N4["A frame longer than the advertised max_message_length, 128 KiB, is refused unread: a NOTICE, then the<br/>socket is closed 1009 relay_do/mod.rs:320-333 nostr-bbs-relay-worker/src/nip11.rs:320. A malformed frame<br/>within the limit still gets a NOTICE and the connection stays open relay_do/mod.rs:353-358"]
    N8["Per-frame bounds: at most 10 filters relay_do/mod.rs:112 relay_do/mod.rs:400, each clamped to 1000 rows and all of them<br/>to one row budget relay_do/storage.rs:21 relay_do/storage.rs:29; a value-list tag filter stays within D1's five-term<br/>compound SELECT relay_do/filter.rs:75-79. An event's tags are capped at 16 KiB relay_do/nip_handlers.rs:70"]
    N6["NIP-50 search: search_term ignores an empty term and like_pattern escapes the backslash first, then % and _, so a query cannot widen its own LIKE pattern<br/>relay_do/filter.rs:528 relay_do/filter.rs:535"]
    N5["MAX_SUBSCRIPTIONS = 20 per session relay_do/nip_handlers.rs:46 relay_do/nip_handlers.rs:79-80, refused with CLOSED<br/>relay_do/nip_handlers.rs:2243-2255. The cap is checked again just before the subscription is stored, so concurrent<br/>REQs can no longer pass it together relay_do/nip_handlers.rs:2332-2337, and a CLOSE that lands while a REQ awaits<br/>cancels it rather than leaving an orphan relay_do/session.rs:572 relay_do/session.rs:587. Closes NF-10 O20 - see NF-03.11"]
    N7["DOC-DRIFT in a test: empty_ids_array_matches_all relay_do/filter.rs:1058 opens with a comment calling an empty array no constraint<br/>relay_do/filter.rs:1059, but asserts the opposite, that an empty ids matches nothing relay_do/filter.rs:1066. The code is right per NIP-01;<br/>the name and first comment are wrong"]
```

## NF-11.21 One-shot aggregate verbs, windowed counts and the retired-relay switch

```mermaid
flowchart TB
    subgraph verbs ["one answer or CLOSED, never a held subscription"]
        SS["SECTION-STATS: every topic root of one section with last activity,<br/>last participant and reply count relay_do/section_stats.rs:1-4 relay_do/mod.rs:495"]
        TP["TOPIC-PAGE: one numbered page of 25 posts, by page, last,<br/>focus post or first post after a time relay_do/topic_page.rs:7-15 relay_do/topic_page.rs:109"]
    end
    ADM["Admission is the REQ and COUNT rule for the channel's kind-42 messages, and a<br/>gated channel is refused exactly as a missing one relay_do/section_stats.rs:17-28 relay_do/topic_page.rs:60-74"]
    FL["single flight per key, a few keys at once, 30 s memo<br/>relay_do/single_flight.rs:1-4 relay_do/section_stats.rs:128 relay_do/topic_page.rs:152"]
    MEMO["each save and kind-5 updates the topic-page memo BEFORE the OK, so a writer<br/>finds their own post relay_do/nip_handlers.rs:1981-1995"]
    CNT["COUNT of one channel's messages: a snapshot kept in DO storage, taken in<br/>windows of 2000 rows with 400 ms pauses, then rolled forward or back<br/>relay_do/storage.rs:430-447 relay_do/storage.rs:700"]
    ADV["NIP-11 advertises both verbs, so clients send them only to a relay that lists them<br/>nostr-bbs-relay-worker/src/nip11.rs:283 nostr-bbs-relay-worker/src/nip11.rs:287"]
    WC["WRITES_CLOSED set: every EVENT answers OK false with a blocked: reason naming the new relay,<br/>before any other check, while REQ, COUNT and AUTH still work relay_do/writes_closed.rs:1-9 relay_do/nip_handlers.rs:1127-1137"]

    SS & TP --> ADM --> FL
    TP -.-> MEMO
    ADV -.-> SS & TP

    N1["The aggregate verbs exist because listing a section or opening a long thread meant one request per topic or a cursor<br/>walk; a large imported channel froze D1 for every member relay_do/storage.rs:430-437"]
    N2["ADR-2038 records SECTION-STATS docs/adr/ADR-2038-one-request-returns-a-section-s-topic-stats.md:1-7. TOPIC-PAGE cites ADR-2039<br/>relay_do/topic_page.rs:1, a record that is not on main at this commit - see the Drift line below"]
```

**Drift:** `topic_page.rs` and `mod.rs` name ADR-2039 as the record for `TOPIC-PAGE` (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/topic_page.rs:1`), but `docs/adr/` at this commit holds no ADR-2039; the December 2026 audit found it only on the branch `feat/thread-pages-docs`.
