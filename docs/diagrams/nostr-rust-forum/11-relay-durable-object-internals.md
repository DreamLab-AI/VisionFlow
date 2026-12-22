---
id: NF-11
title: Inside the relay Durable Object — sessions, storage, filters, broadcast, projection, receipts and the scheduled sweeps
area: nostr-rust-forum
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

## NF-11.1 The Durable Object and its in-memory state

> **Superseded** by ET-03.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
classDiagram
    class NostrRelayDO {
        state : State — relay_do/mod.rs:124
        env : Env — relay_do/mod.rs:125
        sessions : RefCell HashMap u64 SessionInfo — relay_do/mod.rs:126
        pending_reqs : REQs between their cap check and storing — relay_do/mod.rs:130
        next_session_id : relay_do/mod.rs:131
        rate_limits : RefCell HashMap String Vec f64 — relay_do/mod.rs:132
        rate_limit_per_sec : Cell Option usize — relay_do/mod.rs:136
        connection_counts : relay_do/mod.rs:137
        mod_cache : ModCache 60 s TTL — relay_do/mod.rs:139
        admin_cache : AdminCache 30 s TTL — relay_do/mod.rs:142
        channel_zone_cache : TtlCache String, 60 s TTL — relay_do/mod.rs:144
        channel_zone_none_cache : no-zone answers, 5 s TTL — relay_do/mod.rs:152
        count_cache : message-count snapshots, durable copy in DO storage — relay_do/mod.rs:155
        cohort_cache : TtlCache Vec String, bool, 60 s TTL — relay_do/mod.rs:161
        device_owner_cache : TtlCache Option String, 60 s TTL — relay_do/mod.rs:163
        recipient_row_cache : TtlCache recipient key to owner and revoked — relay_do/mod.rs:165
        recipient_keys_cache : TtlCache owner to unrevoked inbox keys — relay_do/mod.rs:168
        epoch_zone_cache : TtlCache epoch key to zone, positive only — relay_do/mod.rs:170
        epoch_rows_cache : TtlCache all epoch rows, non-empty only — relay_do/mod.rs:172
        zone_epoch_cache : TtlCache zone and epoch to first key, positive only — relay_do/mod.rs:174
        activity : ActivityLedger — relay_do/mod.rs:180
        section_stats_cache : ADR-2038 SECTION-STATS answers per channel — relay_do/mod.rs:183
        topic_pages : ADR-2039 walked topics behind TOPIC-PAGE — relay_do/mod.rs:193
    }
    class DurableObject {
        new : relay_do/mod.rs:197
        fetch — websocket upgrade only, else 426 : relay_do/mod.rs:235 relay_do/mod.rs:237
        websocket_message : relay_do/mod.rs:315
        one-shot verbs SECTION-STATS and TOPIC-PAGE : relay_do/mod.rs:495 relay_do/mod.rs:506
        websocket_close : relay_do/mod.rs:525
    }
    NostrRelayDO ..|> DurableObject

    note for NostrRelayDO "EVERY field except state and env is volatile in-memory cache. Hibernation wipes all of it, which is what NF-11.2 exists to survive."
    note for NostrRelayDO "DRIFT: the admin_cache field comment says a 5-minute TTL relay_do/mod.rs:140, but the constant it uses is 30 s nostr-bbs-relay-worker/src/auth.rs:46"
    note for NostrRelayDO "rate_limit_per_sec is lazily resolved and CACHED because Env::var crosses the JS boundary on every read relay_do/mod.rs:133-135"
    note for NostrRelayDO "ADR-2018: three 60s-TTL memos plus a throttled activity ledger, added because authorize_event and resolve_viewer_context were re-reading D1 per frame - see NF-11.17. Since 6064622 five more 60s memos serve the flagged-off Phase 2 inbox keys and ADR-2028 epoch keys relay_do/mod.rs:164-174"
    note for NostrRelayDO "Per-IP connection slots are RESERVED atomically at accept (reserve_connection_slot, relay_do/mod.rs:567) and released on a failed WebSocketPair (relay_do/mod.rs:581) and on close (relay_do/session.rs:372), so the count can neither be read stale nor leak. CLOSE of a held subscription skips the limiter because it only sheds load (close_admitted relay_do/mod.rs:558), while AUTH is limited and answers a refused OK relay_do/mod.rs:430"
    note for NostrRelayDO "ADR-2023 content-free Web Push: a push_fanout module extends the DO and runs after save and OK, resolving recipients through the same viewer context and authorize_event gate as live delivery; it returns at once while PUSH_ENABLED is false, which is the shipped default relay_do/push_fanout.rs:47 relay_do/push_fanout.rs:94 - see NF-03.10"
    note for DurableObject "The DO is a singleton reached by get_by_name main from the worker fetch nostr-bbs-relay-worker/src/lib.rs:289 - see NF-03.1"
```

**Drift:** the `admin_cache` field comment calls it a 5-minute TTL cache (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod.rs:140`), but `AdminCache` expires entries after `ADMIN_CACHE_TTL_SECS = 30` (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs:46`). The panel draws the constant.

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

## NF-11.4 Storage — NIP-16 treatment decides how a save writes and what it keeps

> **Superseded** by ET-12.3 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    T["event_treatment<br/>relay_do/broadcast.rs:30"]
    EPH["Ephemeral 20000-29999<br/>relay_do/broadcast.rs:31 - never saved, OK then broadcast"]
    REP["Replaceable 10000-19999 plus kinds 0 and 3<br/>relay_do/broadcast.rs:33"]
    PAR["ParameterizedReplaceable 30000-39999<br/>relay_do/broadcast.rs:35"]
    REG["Regular - everything else<br/>relay_do/broadcast.rs:38"]
    SAVE["save_event returns Stored - New, Known or Failed<br/>relay_do/storage.rs:144 relay_do/storage.rs:112"]
    INS["Regular: INSERT with d_tag and received_at, ON CONFLICT id DO NOTHING; the change count<br/>tells a new row from a Known repeat, which is still acknowledged relay_do/storage.rs:158 relay_do/storage.rs:261-266 relay_do/storage.rs:130"]
    D1D["Replaceable: guarded INSERT unless a stored row for (pubkey, kind) beats it, then PRUNE what it beats,<br/>in one D1 batch relay_do/storage.rs:59 relay_do/storage.rs:71 relay_do/storage.rs:198"]
    D2D["Parameterized: the same pair keyed on (pubkey, kind, d_tag)<br/>relay_do/storage.rs:38 relay_do/storage.rs:51 relay_do/storage.rs:245"]
    KEPT["replaceable kinds report stored only when the INSERT changed a row, so a stale or duplicate<br/>version is not broadcast or projected relay_do/storage.rs:204 relay_do/storage.rs:241-244 relay_do/storage.rs:251-255"]
    CRE["kind 40 stored: INSERT INTO channel_creators, first write wins<br/>relay_do/storage.rs:287 relay_do/storage.rs:290"]
    ISCC["is_channel_creator reads that row, else the kind-40 event<br/>relay_do/nip_handlers.rs:4934 relay_do/nip_handlers.rs:4935"]

    T --> EPH & REP & PAR & REG
    REG --> SAVE --> INS
    REP --> SAVE
    PAR --> SAVE
    SAVE --> D1D & D2D
    D1D & D2D --> KEPT
    INS --> CRE --> ISCC

    N1["The d_tag column is written at INSERT time relay_do/storage.rs:150 relay_do/storage.rs:158, extracted by relay_do/filter.rs:693,<br/>so the addressable guard and prune are indexed lookups on (pubkey, kind, d_tag) rather than scans"]
    N2["kind-1059 gift wraps are REGULAR events - no replacement semantics - asserted<br/>relay_do/broadcast.rs:493"]
    N3["query_events_checked serves REQ from the same table and returns an error when D1 cannot answer, so a failed<br/>read is never shown as a complete empty one relay_do/storage.rs:803-809. Admission now calls whitelist_lookup, which retries<br/>twice before it fails closed relay_do/storage.rs:935 relay_do/storage.rs:970 relay_do/nip_handlers.rs:1242 (NF-03.4 step 7b)"]
    N4["INVARIANT: the channel creator is recorded in the same save that stores the kind-40, so a later kind-5 deletion of the event<br/>cannot change who may edit the channel relay_do/storage.rs:287. DEBT: the INSERT result is discarded<br/>relay_do/storage.rs:299, so a failed write leaves the lookup on the event row relay_do/nip_handlers.rs:4935"]
    N5["INVARIANT NIP-01 order for both replaceable classes: newer created_at wins and, on a tie, the lowest id,<br/>so a late older version is refused rather than stored beside the current one relay_do/storage.rs:177-179 relay_do/storage.rs:215-221"]
    N6["DEBT: the kind-0 profiles projection fails silently - upsert_profile returns without a word on a missing D1 binding,<br/>unparsable content or a non-object relay_do/storage.rs:312-325, and discards the UPSERT result relay_do/storage.rs:391-392,<br/>so a broken or missing profiles table is invisible while the event itself is stored"]
```

The [1 November storage audit](../../estate-review/2026-11-01-forum-spaces-and-replication.md) reproduced late-older and same-second coexistence; at af4f0d5 both replaceable classes apply the NIP-01 order above. Loss of a higher proposed revision remains: this is created_at order, not ADR-2031 revision ordering; see [NF-13](13-group-admission-and-replacement.md).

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

## NF-11.6 Subscription matching — the REQ filter predicate

> **Superseded** by NF-11.20 at 9b551c1 (frozen at de31aaa).

```mermaid
flowchart TB
    F["NostrFilter<br/>relay_do/filter.rs:20"]
    FLDS["ids relay_do/filter.rs:22 | authors relay_do/filter.rs:24 | kinds relay_do/filter.rs:26<br/>since relay_do/filter.rs:28 | until relay_do/filter.rs:30 | limit relay_do/filter.rs:32"]
    M["event_matches_filters<br/>relay_do/filter.rs:253"]
    C1["ids: event.id must be in the set relay_do/filter.rs:256"]
    C2["authors: event.pubkey must be in the set relay_do/filter.rs:261"]
    C3["kinds: event.kind must be in the set relay_do/filter.rs:266"]
    C4["since / until bound created_at relay_do/filter.rs:271 relay_do/filter.rs:276"]
    C4B["search: NIP-50 content substring, ASCII case-insensitive like the SQL LIKE<br/>relay_do/filter.rs:281 relay_do/filter.rs:282"]
    C5["tag filters: at least one tag must match relay_do/filter.rs:299"]
    OK["all constraints satisfied relay_do/filter.rs:307"]
    HELP["tag_value relay_do/filter.rs:360 | d_tag_value relay_do/filter.rs:390"]
    TAGPLAN["tag_filter_plan decides each #tag key - Ignore, MatchNothing or Values - for BOTH the SQL builder and the live matcher<br/>relay_do/filter.rs:194, used at relay_do/filter.rs:129 and relay_do/filter.rs:292"]
    PROBE["a #probe filter is MatchNothing, so the seeded-probe tag can never be queried for<br/>relay_do/filter.rs:206"]

    F --> FLDS --> M
    M --> C1 --> C2 --> C3 --> C4 --> C4B --> C5 --> OK
    M -.-> HELP
    TAGPLAN --> PROBE
    C5 -.-> TAGPLAN

    N1["Semantics are AND across fields, OR within a field - an absent field is UNCONSTRAINED, which is why<br/>a filter naming no kinds requests everything and is still not blocked by the protected-read gate<br/>(asserted relay_do/nip42.rs:493). See NF-03.3."]
    N2["The SAME predicate serves both directions: query_events replays history relay_do/storage.rs:341 and<br/>broadcast_event tests each live event against every session subscription - see NF-11.5"]
    N3["d_tag_value is what storage stamps at INSERT so parameterised replacement is an indexed DELETE -<br/>see NF-11.4 N1"]
    N4["Before a filter is even evaluated: a malformed websocket frame is answered with a NOTICE rather than a<br/>socket close - the relay never drops a connection for one bad message relay_do/mod.rs:250-258"]
    N6["NIP-50 search: search_term ignores an empty term and like_pattern escapes the backslash first, then % and _, so a query cannot widen its own LIKE pattern<br/>relay_do/filter.rs:225 relay_do/filter.rs:232"]
    N5["Subscriptions that install a filter are capped at MAX_SUBSCRIPTIONS = 20 per session, enforced on REQ by<br/>subscription_cap_reached relay_do/nip_handlers.rs:45 relay_do/nip_handlers.rs:52-53 relay_do/nip_handlers.rs:1862. Since #91 a REQ<br/>that reuses a held id replaces it and is never refused. OPEN (NF-10 O20, KF-22): concurrent REQs can exceed the cap - see NF-03.11"]
    N7["DOC-DRIFT in a test: empty_ids_array_matches_all relay_do/filter.rs:755 opens with a comment calling an empty array no constraint<br/>relay_do/filter.rs:756, but asserts the opposite, that an empty ids matches nothing relay_do/filter.rs:763. The code is right per NIP-01;<br/>the name and first comment are wrong"]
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

## NF-11.9 Governance receipts — the ten-stage ladder, owned by core

> **Superseded** by ET-03.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
stateDiagram-v2
    [*] --> Signed: valid signature, correlates to a case<br/>nostr-bbs-core/src/governance.rs:989
    Signed --> RelayAccepted: durably stored - what an OK actually certifies<br/>nostr-bbs-core/src/governance.rs:992
    RelayAccepted --> ProjectionCommitted: decision row, case state and receipt commit TOGETHER<br/>nostr-bbs-core/src/governance.rs:994
    RelayAccepted --> ProjectionFailed: attempted and did not commit<br/>nostr-bbs-core/src/governance.rs:997
    ProjectionCommitted --> ConsumerReceived: the mutation owner has READ it, not acted<br/>nostr-bbs-core/src/governance.rs:999
    ConsumerReceived --> Applied: the act was performed and took effect<br/>nostr-bbs-core/src/governance.rs:1001
    ConsumerReceived --> NotApplied: the owner did not perform it, and says so<br/>nostr-bbs-core/src/governance.rs:1004
    ConsumerReceived --> AppliedManually: an operator did it by hand during an outage<br/>nostr-bbs-core/src/governance.rs:1006
    Applied --> [*]
    NotApplied --> [*]
    AppliedManually --> [*]
    ProjectionFailed --> [*]

    note right of Signed
        The ladder MOVED out of the relay into nostr-bbs-core when FR4.1 added
        the application stages, because the auth worker's receipts endpoint and
        this projection path must agree on it and share no other code
        relay_do/receipts.rs:69-77
        Re-exported here so every existing path keeps working
        relay_do/receipts.rs:77
    end note
    note right of ProjectionFailed
        is_applied is the distinction a downstream operator needs - a DENIED
        action and an APPROVED action whose write FAILED must never look the
        same nostr-bbs-core/src/governance.rs:1002-1003
        Terminal until a reconciliation retry supersedes it
        nostr-bbs-core/src/governance.rs:995-996
    end note
    note right of Applied
        INVARIANT the three application outcomes are a SET, not an order.
        The derived Ord ranks declaration order, which is meaningful for the
        rungs up to consumer-received and NOT for these three - they are
        mutually exclusive claims about the world, and a consumer that reduces
        them with max displays a success as a failure
        nostr-bbs-core/src/governance.rs:968-984
        Compare rungs by ladder_rank, treat outcomes as a set
        nostr-bbs-core/src/governance.rs:1048
    end note
```

**Two side receipts** record something that happened to a case without advancing it
toward application, and so never overwrite a ladder stage
(`nostr-bbs-core/src/governance.rs:1061`).

## NF-11.10 Side receipts, the read API, and what ADR-2010 still leaves open

> **Superseded** by ET-13.5 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    SIDE["Side receipts - never on the ladder<br/>escalated-on-age nostr-bbs-core/src/governance.rs:1009<br/>expired nostr-bbs-core/src/governance.rs:1011<br/>ladder_rank returns None for both nostr-bbs-core/src/governance.rs:1055"]
    API["GET /api/governance/receipts - NIP-98 ADMIN<br/>relay_do/receipts.rs:869, routed at nostr-bbs-relay-worker/src/lib.rs:399"]
    JSON["receipt_json derives the flags rather than making every client<br/>re-implement stage semantics relay_do/receipts.rs:824"]
    FLAGS["applied relay_do/receipts.rs:844<br/>awaitsProjection relay_do/receipts.rs:845<br/>isApplicationStage relay_do/receipts.rs:849<br/>appliedAt appliedBy acknowledgement relay_do/receipts.rs:850"]
    LEDGER["ADR-2010 ledger row: proposed / partial / staged<br/>docs/adr/ADR-2010-durable-governance-outcome-receipts.md:5-7"]
    CORR["correlate now reads the first UNMARKED e tag as the request, the shape the forum client signs -<br/>before a5b809e every UI decision came back Uncorrelated relay_do/receipts.rs:128-130"]
    OPEN["Still SEPARATE consumer implementations<br/>agentbox durable received/outcome ledger<br/>VisionClaw dispatch journal and conditional PR claim"]

    SIDE --> JSON
    API --> JSON --> FLAGS
    LEDGER -.-> API
    CORR --> API
    FLAGS --> OPEN

    N1["The relay now serves the APPLICATION stages on the read API, so the human who approved something<br/>can learn whether it actually happened - the loop ADR-2010 left open relay_do/receipts.rs:846-849"]
    N6["INVARIANT: migration 0006 is mirrored into ensure_schema, the live schema path, so case_side_receipts<br/>and case_delegations exist on a cold start without the migration runner<br/>nostr-bbs-relay-worker/src/lib.rs:1518 nostr-bbs-relay-worker/src/lib.rs:1530 - see NF-08.5"]
    N2["INVARIANT: the projection commit is ATOMIC - decision row, case state and receipt in one batch<br/>relay_do/receipts.rs:452 relay_do/receipts.rs:672 relay_do/receipts.rs:716, every statement checked relay_do/receipts.rs:558. A receipt that says committed cannot outlive a decision that did not land. A superseding decision and an appeal commit through the same Commit enum and stage machine relay_do/receipts.rs:308"]
    N3["DIVERGENCE: the read stays scoped to the relay's existing ADMIN authority because ADR-2010's<br/>history-consumer extension leaves cross-case read authority to ratify relay_do/receipts.rs:865-868"]
    N4["Resolved at 341c5d2: the ledger row moved from inactive to staged on a live signed journey - the M4 run's<br/>system-decider 31403 read back projection-failed and applied false on the edge<br/>docs/adr/ADR-2010-durable-governance-outcome-receipts.md:153. A relay receipt still cannot prove external<br/>application - EXTERNAL: see VC-24 and AB-14, estate loop ES-05"]
    N5["OPEN: the commit path is not yet witnessed live - acceptance needs the owner's own high-tier 31403 at<br/>projection-committed with its broker_decisions row docs/adr/ADR-2010-durable-governance-outcome-receipts.md:157.<br/>Refines NF-10.8; the decision card and correlation half is NF-06.17"]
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

## NF-11.13 The other scheduled work

> **Superseded** by ET-12.3 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart LR
    CRON["scheduled entry<br/>nostr-bbs-relay-worker/src/lib.rs:1836"]
    BF["backfill_profiles - ONE-SHOT, manual only<br/>nostr-bbs-relay-worker/src/cron.rs:72"]
    CAP["BACKFILL_MAX_ROWS ceiling per run<br/>nostr-bbs-relay-worker/src/cron.rs:49, stop at cron.rs:126"]
    RES["BackfillResult<br/>nostr-bbs-relay-worker/src/cron.rs:159"]
    RET["retention / NIP-40 expiry sweep<br/>nostr-bbs-relay-worker/src/cron.rs:345"]
    AGE["ageing sweep - escalate_stale_cases<br/>nostr-bbs-relay-worker/src/cron.rs:601"]
    SW["trust demotion sweep - moved OUT to trust_sweep<br/>nostr-bbs-relay-worker/src/cron.rs:269"]
    ROT["ADR-2040 rotation debt: settle queued admin demotions, compare zone fingerprints,<br/>a no-op unless ZONE_ROTATION_ENABLED nostr-bbs-relay-worker/src/lib.rs:1867-1869"]
    JEV["Jev advisory moderation triage, off by default and fail-open, last<br/>nostr-bbs-relay-worker/src/lib.rs:1933-1936"]
    PUSH["ADR-2023 push: sweep_stale, then flush_pending<br/>nostr-bbs-relay-worker/src/lib.rs:1872 nostr-bbs-relay-worker/src/lib.rs:1874"]
    EXP["ADR-2013: expire_stale_proposals - closes ontology proposals past stale_after<br/>nostr-bbs-relay-worker/src/cron.rs:757, runs AFTER the ageing sweep<br/>nostr-bbs-relay-worker/src/lib.rs:1917"]

    CRON --> SW --> ROT --> PUSH --> RET --> AGE --> EXP --> JEV
    BF --> CAP --> RES

    N1["The profiles backfill is triggered manually via POST /api/admin/profiles/backfill and NOT from the cron,<br/>because it is a one-shot operation and the live ingest hook keeps rows fresh thereafter<br/>nostr-bbs-relay-worker/src/cron.rs:24-26"]
    N2["It is idempotent behind a freshness guard, so a re-run never overwrites a newer row<br/>nostr-bbs-relay-worker/src/cron.rs:11"]
    N3["The sweep was MOVED out of cron.rs because the inline form was unsound - it mutates trust_level, the<br/>very column its own candidate predicate filters on nostr-bbs-relay-worker/src/cron.rs:269-271. See NF-11.12."]
    N4["The advertised retention windows are built from the SAME RETENTION_POLICY the sweep uses, so NIP-11 and<br/>the cron can never diverge nostr-bbs-relay-worker/src/nip11.rs:178-180"]
    N5["INVARIANT: the ageing sweep is ordered and filtered by each case's OWN deadline, not by created_at -<br/>panels declare different deadlines, so oldest first is not most overdue first, and ordering by<br/>created_at made the page ceiling cut the LEAST overdue nostr-bbs-relay-worker/src/cron.rs:612-619,<br/>the SQL at nostr-bbs-relay-worker/src/cron.rs:622"]
    N6["A case exactly AT its deadline has not yet exceeded it nostr-bbs-relay-worker/src/cron.rs:580,<br/>the predicate at nostr-bbs-relay-worker/src/cron.rs:581, asserted nostr-bbs-relay-worker/src/cron.rs:1182"]
    N7["An ageing escalation is a SIDE receipt - it records what happened to a case without advancing it<br/>toward application nostr-bbs-core/src/governance.rs:1009 - see NF-11.10"]
    N8["ADR-2013: a proposal expires when the corpus has moved past its digest - the ontology page it named no<br/>longer describes the same content, so applying a stale decision would silently promote or demote the<br/>WRONG state. Closed WITHOUT a decision, receipted expired rather than left pending forever<br/>nostr-bbs-relay-worker/src/cron.rs:731-756. Runs after ageing so a case that is both overdue and<br/>expired accrues both receipts in the order they became true, per the scheduled-entry comment<br/>nostr-bbs-relay-worker/src/lib.rs:1912-1916"]
    N9["Since 6064622, the admission twin of the retention sweep: a malformed or past NIP-40 expiration<br/>is REFUSED at admission rather than accepted then swept - expiration_admission<br/>relay_do/filter.rs:678 runs before any side effect relay_do/nip_handlers.rs:1159, and the sweep's SQL<br/>skips non-numeric values nostr-bbs-relay-worker/src/cron.rs:419. Closes the mechanism of KF-1, see NF-10.11"]
    N10["The retention and expiry sweep writes NO NIP-09 tombstone, deliberately: storage policy, not a decision the content<br/>must never return. Its own residue: kind 9024's one-day window is shorter than the seven-day drift, so a one to seven<br/>day old copy can be stored again and is pruned again nostr-bbs-relay-worker/src/cron.rs:454-461 - see NF-11.19"]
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

## NF-11.18 NIP-09 process_deletion — tombstone first, then delete (PRs #89, #90, #94)

> **Superseded** by ET-12.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
sequenceDiagram
    autonumber
    participant H as handle_event after save
    participant PD as process_deletion<br/>relay_do/nip_handlers.rs:4731
    participant TB as tombstone_before_delete<br/>nostr-bbs-relay-worker/src/lib.rs:1782
    participant D1 as relay D1

    H->>PD: stored kind 5, can_delete_any = admin or TL3+ relay_do/nip_handlers.rs:2014-2016
    loop each e target
        PD->>D1: well-formed id - INSERT OR IGNORE deleted_events (id, signer) relay_do/nip_handlers.rs:4754-4764 lib.rs:913-914
        PD->>TB: address tombstone - Event for a moderator, OwnEventAddress for a member relay_do/nip_handlers.rs:4770-4779
        TB->>D1: statements read the row's REAL author from events before the row goes lib.rs:1019-1022 lib.rs:1027-1032
        PD->>D1: DELETE by id, scoped to the signer unless can_delete_any relay_do/nip_handlers.rs:4781-4795
        opt member, RECIPIENT_KEYS_ENABLED
            PD->>D1: a wrap whose first p is one of the signer's keys - tombstone under the wrap's own author, then delete relay_do/nip_handlers.rs:4802-4840
        end
    end
    opt can_delete_any
        PD->>D1: delete_sealed_envelopes - admin-authored envelopes wrapping a named sealed original relay_do/nip_handlers.rs:4850-4851 relay_do/nip_handlers.rs:4625
    end
    loop each a target
        PD->>PD: a_ref_target - only replaceable and addressable kinds, own address unless can_delete_any relay_do/nip_handlers.rs:4864-4869 relay_do/nip_handlers.rs:4060
        PD->>D1: upsert deleted_addresses with deleted_until = min(kind-5 created_at, now) relay_do/nip_handlers.rs:4875-4882 lib.rs:918-922
        PD->>D1: DELETE versions up to the kind-5's own created_at, a newer version stays relay_do/nip_handlers.rs:4885-4901
    end

    Note over PD: INVARIANT without delete-any the SQL keeps the author constraint, so a gate regression cannot widen deletion through this path alone relay_do/nip_handlers.rs:4726-4730
    Note over PD: INVARIANT a regular-kind a-ref never acts - one a tag of 1, pubkey and empty d would otherwise delete every kind 1 the author made relay_do/nip_handlers.rs:4054-4059
    Note over TB: INVARIANT never in the same D1 batch as the DELETE - batches are transactional and a failed tombstone must not undo the deletion. The result is reported, never acted on lib.rs:1775-1781
    Note over PD,D1: DEBT (NF-10 O13, KF-17) - the (id, signer) row is written even when no row exists for the id, and a moderator's kind 5 is not gated, so a claim for an id never stored here is recorded - see NF-03.15
    Note over PD,D1: DEBT (NF-10 O18, KF-18) - which envelopes go is decided by whether each envelope's author is an admin NOW, not by a migrator record relay_do/nip_handlers.rs:4658-4669 relay_do/nip_handlers.rs:4617-4620 - see NF-26.7
```

## NF-11.19 Which deletion routes tombstone (PR #90)

> **Superseded** by ET-12.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    subgraph W ["routes that tombstone the stored rows first"]
        R1["kind 5 via process_deletion<br/>relay_do/nip_handlers.rs:4731 - NF-11.18"]
        R2["report resolved as delete, POST /api/reports/resolve<br/>Event target moderation.rs:349-353, then DELETE moderation.rs:356<br/>route nostr-bbs-relay-worker/src/lib.rs:451"]
        R3["admin purge of migrated plaintext, kind 42 only, POST /api/admin/events/delete<br/>RegularEvent target admin_events.rs:281-286, then DELETE admin_events.rs:288<br/>route nostr-bbs-relay-worker/src/lib.rs:434"]
        R4["user purge with delete_events, POST /api/admin/user/delete<br/>Author target user_admin.rs:352-356, then DELETE user_admin.rs:360<br/>route nostr-bbs-relay-worker/src/lib.rs:497"]
    end
    TB["tombstone_before_delete, fail-open, reads the row's real author<br/>nostr-bbs-relay-worker/src/lib.rs:1782 lib.rs:1004-1015"]
    DEL["DELETE FROM events"]
    subgraph N ["routes that write none"]
        C1["cron retention and NIP-40 expiry, deliberately<br/>nostr-bbs-relay-worker/src/cron.rs:345 cron.rs:454-461"]
        C2["reset-db clears every tombstone along with the events<br/>whitelist.rs:558-562, route nostr-bbs-relay-worker/src/lib.rs:419"]
    end
    ING["ingest is_deleted refuses re-publication<br/>relay_do/nip_handlers.rs:1930 - NF-03.16"]

    R1 & R2 & R3 & R4 --> TB --> DEL
    DEL -.-> ING
    C1 --> DEL

    N1["A tombstone must be written BEFORE the row goes, because the statements read the author from events -<br/>an absent row records nothing lib.rs:1004-1015. The id commits to its author, so the wrong author would block nothing lib.rs:890-894"]
    N2["OPEN (NF-10 O15, KF-14): no admin route removes one tombstone. Only reset-db deletes from deleted_events and<br/>deleted_addresses whitelist.rs:560-562, so an event removed by mistake cannot be selectively re-admitted"]
    N3["The report and user-purge routes record whether the tombstone ran and report it to the admin, but proceed<br/>either way moderation.rs:349-354 user_admin.rs:340-344"]
```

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
