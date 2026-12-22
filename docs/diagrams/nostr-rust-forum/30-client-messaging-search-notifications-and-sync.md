---
id: NF-30
title: Forum client messaging, feature surfaces, notification ingress, search, deep links, AUTH and deletion sync
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
adrs: [ADR-2023, ADR-2034, ADR-2036]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay/receipt.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/lookup.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/deletion_sync.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/channels.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/notifications.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/read_state.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/global_search.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/sealed_search.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/dm/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/gift_wrap.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/thread.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/channel.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/message_jump.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/topics/jump.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/pod_browser.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/git_panel.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/agent_disclosure.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/admin/user_table.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/section.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/grant_paging.rs
  - ../nostr-rust-forum/docs/security/known-findings.md
  - ../nostr-rust-forum/docs/adr/ADR-2034-absence-is-reported-only-after-an-authenticated-answer.md
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/category.rs
  - ../nostr-rust-forum/docs/adr/ADR-2027-nip17-overlay-for-nostr-chat-interop.md
  - ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/utils/search_client.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/utils/lookup.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/channels.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/store.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/grant_backlog.rs
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
aliases:
  NF-05.9: NF-30.1
  NF-05.10: NF-30.2
  NF-05.13: NF-30.3
  NF-05.14: NF-30.4
  NF-05.15: NF-30.5
  NF-05.18: NF-30.6
  NF-05.19: NF-30.7
  NF-05.20: NF-30.8
---
Split from NF-05 on 2026-11-23: the client's messaging and relay-facing behaviour (formerly NF-05.9, NF-05.10, NF-05.13 to NF-05.15 and NF-05.18 to NF-05.20). Boot, identity, transport, config and signup stay in NF-05. Old panel IDs resolve through the `aliases:` map above. Re-verified at 9b551c1: under ADR-2036 the relay connection, DM, notification, deletion-sync, lookup and zone-key code moved into `nostr-bbs-client-core`; search over encrypted zones is now sealed and on the device (NF-30.10 supersedes NF-30.4), and a deep link opens the TOPIC-PAGE page holding the post (NF-30.11 supersedes NF-30.5). The `nostr-bbs-forum-client` paths left in `sources:` serve the frozen panels only.

## NF-30.1 Direct messages — two wraps per message, and why history exists

```mermaid
sequenceDiagram
    autonumber
    participant A as send_message<br/>nostr-bbs-client-core/src/dm/mod.rs:485
    participant PAIR as gift_wrap_pair_with_signer<br/>nostr-bbs-core/src/gift_wrap.rs:769
    participant R as relay
    participant B as process_gift_wrap_event<br/>nostr-bbs-client-core/src/dm/mod.rs:1223

    A->>A: optimistic bubble applied synchronously, publish on a spawned task dm/mod.rs:478-479 dm/mod.rs:609
    A->>A: kind-10050 DM relay list published once per pubkey before the first wrap dm/mod.rs:611
    A->>PAIR: one rumor, sealed to the recipient and to the sender dm/mod.rs:655
    PAIR-->>A: (to_recipient, to_self) dm/mod.rs:659
    A->>A: re-key the optimistic message to the SELF copy's id so the relay echo dedups dm/mod.rs:660-678
    A->>R: publish BOTH wraps, own copy FIRST so sent history survives a failed recipient publish dm/mod.rs:691-697
    B->>R: REQ gift wraps by my own p tag, windowed by since dm/mod.rs:908 dm/mod.rs:983
    B->>R: REQ legacy kind-4, unwindowed dm/mod.rs:984
    R-->>B: wraps
    B->>B: unwrap_gift_with_signer dm/mod.rs:1229
    B->>B: InvalidKind {KIND_ZONE_KEY_GRANT} or a poker rumor is not a DM - not an error, the zone-key store or the table handles it dm/mod.rs:1236-1238
    B->>B: a signer without NIP-44 is surfaced through state.error, other failures are logged dm/mod.rs:1246-1264

    Note over A: INVARIANT a single wrap is write-only - encrypted to the recipient, authored by a throwaway key, p-tagged to the recipient alone, so the sender can neither decrypt nor find it, and sent history kept vanishing dm/mod.rs:624-630
    Note over A: A practice-coach request is table traffic, not mail - one wrap, no self-copy dm/mod.rs:631-650
    Note over B: ADR-2016: a zone-key grant rides the SAME gift-wrap transport (kind 1059) as a DM. Core refuses the grant's rumor kind before unwrap can succeed, so dispatch never needs a kind check of its own - dm/mod.rs:1231-1235, zone_crypto/mod.rs:104
    Note over B: The gift-wrap half CANNOT be narrowed to one partner relay-side, so it fetches the whole wrap inbox and selects the conversation locally after unwrapping - the price NIP-59 sender anonymity charges dm/mod.rs:965-969
    Note over B: The realtime window is widened by GIFT_WRAP_LOOKBACK_SECS because NIP-59 randomises the outer created_at into the PAST - a since equals now subscription would skip a message sent this second dm/mod.rs:997 dm/mod.rs:976-984
    Note over B: Tier 0 (ADR-2023): a layout-level incoming watcher subscribes to the account's own gift-wrap inbox, at most 100 stored wraps, unwraps each wrap not yet announced and raises a DM notification, because the per-page DMStore only subscribes while a DM screen is open dm/mod.rs:1116 dm/mod.rs:1102 dm/mod.rs:1144
    Note over B: Read marks are kept per account in localStorage under nbbs:dm-read-marks and message timestamps are clamped to now, so a future-dated rumor cannot pin a conversation dm/mod.rs:1457-1458 dm/mod.rs:1330 dm/mod.rs:1983
    Note over B: Event-id dedup makes the widened overlap free dm/mod.rs:350-351
    Note over B: ANOMALY O6 CORRECTED: the filed defect was a silent no-op NIP-07 DM subscription. The subscription is registered unconditionally dm/mod.rs:359. The NIP-07 limitation is per-event, and it IS surfaced dm/mod.rs:1253-1264
```

**Open:** ADR-2027 (NIP-17 overlay) is accepted, partly implemented and inactive, and ADR-2028 (NIP-171 key plane, superseding ADR-2026) is proposed and inactive (`../nostr-rust-forum/docs/adr/ADR-2027-nip17-overlay-for-nostr-chat-interop.md:6`, `../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:5`, `:7`). Both implementations are on main and stay dormant: the extended DM path (reply and imeta rumors, multi-relay delivery) runs only with `RECIPIENT_KEYS_ENABLED` (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/dm/mod.rs:560`, `:1637-1638`), and the owner activation workflows are still missing ([NF-28](28-nip171-owner-recovery-and-ticket-contracts.md)), so neither is drawn as live here.


## NF-30.2 Feature surfaces the forum client calls out to

```mermaid
flowchart LR
    THREAD["thread reply - kind 42 e-tagging the topic root<br/>nostr-bbs-forum-client/src/pages/thread.rs:1356<br/>delete via kind 5 thread.rs:1560"]
    CHAN["channel message - kind 42<br/>nostr-bbs-forum-client/src/pages/channel.rs:924"]
    EVENTS["calendar - kind 31923 events, 31925 RSVPs<br/>nostr-bbs-forum-client/src/pages/events.rs:137 events.rs:195"]
    SEARCH["global search - sections, topics and members from what the device holds<br/>global_search.rs:504-531, NIP-50 text search over kind-42 on the relay<br/>global_search.rs:579, sealed per-zone search on the device<br/>global_search.rs:593-613. No search server is called - see NF-30.10.<br/>A message hit links to /go/:event_id - see NF-30.11"]
    BADGE["agent disclosure over public HTTP GET /api/agents/disclosure<br/>nostr-bbs-client-core/src/agent_disclosure.rs:225"]
    GIT["pod git control panel - _git/status :213 stage :272 unstage :310<br/>discard :359 commit :385 diff :434 log :466<br/>nostr-bbs-forum-client/src/components/git_panel.rs:213"]
    POD["pod browser - {POD_API}/pods/{pubkey} and /HEAD<br/>nostr-bbs-forum-client/src/pages/pod_browser.rs:516 pod_browser.rs:585<br/>OPEN KF-28: the git and pod cards print the raw error under Details<br/>pod_browser.rs:944-946 pod_browser.rs:1070-1072, the mesh card the row names is gone"]
    ADMINT["admin actions - POST /api/admin/suspend :471 and /api/admin/silence :931, NIP-98 signed<br/>nostr-bbs-forum-client/src/admin/user_table.rs:474"]

    N1["DOC-DRIFT consumer-surface-map: the map lists the git panel as calling /.well-known/apps, but the<br/>client fetches and PUTs /apps/manifest.json instead - git_panel.rs:893 and git_panel.rs:946; no<br/>.well-known path exists anywhere in the crate"]
    N2["Calendar: only 31923 (time-based) and 31925 (RSVP) are used client-side. Kind 31922 (date-based),<br/>which the relay ban-gates and zone-gates, has no client surface - see NF-03.6 and NF-03.12"]
    N4["A zone-encrypted post is never a relay text hit: the relay matches ciphertext, which<br/>relay_text_search discards client-side global_search.rs:925-930. It is found only by the<br/>sealed index, after it decrypts on the device"]
```

## NF-30.3 Notification ingress — why a reply addressed to you is not burned

```mermaid
stateDiagram-v2
    [*] --> Waiting: kind-42 posts in the channel store<br/>nostr-bbs-client-core/src/stores/notifications.rs:703
    Waiting --> Skipped: synced read progress not loaded for this account yet<br/>notifications.rs:711
    Waiting --> Received: read or alerted in another session, so no second alert<br/>notifications.rs:745-747 read_state.rs:204-206
    Waiting --> Classify: classify_post<br/>notifications.rs:774
    Classify --> OwnPost: the viewer wrote it<br/>notifications.rs:1453-1455
    Classify --> BeforeBaseline: older than the persisted first-sync floor<br/>notifications.rs:1458-1459
    Classify --> DirectedAtMe: a p tag names me, so the read-position gate is skipped<br/>notifications.rs:1480-1481
    Classify --> AlreadyRead: at or before the read position<br/>notifications.rs:1483-1484
    DirectedAtMe --> Notify
    Classify --> Notify: genuine unseen activity<br/>notifications.rs:1486
    Notify --> [*]
    OwnPost --> [*]
    BeforeBaseline --> [*]
    AlreadyRead --> [*]
    Skipped --> [*]
    Received --> [*]

    note right of AlreadyRead
        INVARIANT an id is burned into the persisted dedup set only when its
        verdict is permanent (Notify, OwnPost, BeforeBaseline) AND, for a post
        that would notify, the notification level allows it. AlreadyRead is
        reversible, because read positions are written by render-time effects
        and can be wrong, and a level loosened later can still surface the
        post notifications.rs:1431-1435 notifications.rs:1605-1606
        notifications.rs:838-849
        The set is a capacity-bounded FIFO of 2000 ids restored per account
        notifications.rs:58 notifications.rs:182-192 notifications.rs:598-604
    end note
    note right of DirectedAtMe
        The read position is per CHANNEL, but a channel holds many topics
        and is stamped to its newest message by a render-time effect, so
        opening a section's title list marked every reply in every topic
        read having shown the reader nothing but titles
        notifications.rs:1461-1470
        A reply in a topic the member subscribed to is judged by that
        topic's own read marker instead notifications.rs:769-778
        notifications.rs:1534
    end note
    note left of Notify
        Kit #92: a post from an encrypted zone notifies as
        New encrypted message in its channel, with no text
        and no author key notifications.rs:107-113
        notifications.rs:859-864 notifications.rs:882
    end note
    note right of Classify
        Order is deliberate - authorship, then the sync floor, then the read
        position - so the most DURABLE reason wins and a post is not filed
        under a reversible verdict when an irreversible one applies
        notifications.rs:1439-1444
    end note
    note left of Received
        Read progress and post receipts are one NIP-44-to-self
        NIP-78 document per signer, so forum and BBS sessions
        agree; a receipt suppresses a second alert without
        claiming the post was read read_state.rs:1-4
    end note
```

## NF-30.4 Search from the client — relay text search first, the worker as semantic layer
> **Superseded** by NF-30.10 at 9b551c1 (frozen at de31aaa).

```mermaid
sequenceDiagram
    autonumber
    participant U as Member
    participant GS as GlobalSearch<br/>nostr-bbs-forum-client/src/components/global_search.rs:223
    participant R as relay
    participant SC as search_api_base<br/>nostr-bbs-forum-client/src/utils/search_client.rs:109
    participant SW as search-worker

    U->>GS: type a query, debounced
    GS->>R: kind-40 channel names over the relay global_search.rs:467
    GS->>R: relay_text_search - REQ kind-42, NIP-50 search field global_search.rs:744-753
    R-->>GS: matching posts, up to RELAY_TEXT_LIMIT, 1.2s wait then unsubscribe global_search.rs:744-760
    GS->>GS: zone-encrypted hits (zk tag) are discarded client-side global_search.rs:733-742

    alt semantic mode OR relay returned nothing
        GS->>SC: resolve the worker base at RUNTIME search_client.rs:109
        SC-->>GS: one base for both entry points, window.__ENV__ first then a compile-time fallback search_client.rs:73-88
        GS->>SW: POST /search global_search.rs:811
        SW-->>GS: only labels the worker considers public - see NF-07.4
    end

    Note over GS: DRIFT resolved: the worker's index is fed only by an admin-gated /ingest call, so a<br/>non-admin's own post was unfindable through it alone. The relay holds every post and matches<br/>content directly, so it is now the authoritative text path global_search.rs:336-345
    Note over SC: resolve_search_base tries runtime, then compile-time, then a working fallback<br/>search_client.rs:73-81, search_api_base is resolved fresh on every call, never cached, precisely<br/>so a runtime window.__ENV__ value wins over anything baked in at build time search_client.rs:109-110
    Note over SW: The worker request body's result-count field is k - serde discards any other key<br/>(a plausible-looking limit is silently dropped) search_client.rs:119-126
```

## NF-30.5 Message deep-link — /go/:event_id resolves a bare id to a reader position
> **Superseded** by NF-30.11 at 9b551c1 (frozen at de31aaa).

```mermaid
sequenceDiagram
    autonumber
    participant U as Member
    participant MJ as MessageJumpPage<br/>nostr-bbs-forum-client/src/pages/message_jump.rs:102
    participant R as relay
    participant CS as ChannelStore
    participant TP as ThreadPage<br/>nostr-bbs-forum-client/src/pages/thread.rs:379

    U->>MJ: navigate to /go/:event_id (search hit, or any shared link)
    MJ->>R: subscribe ids=[event_id] message_jump.rs:147-153
    R-->>MJ: the target event
    MJ->>CS: ensure_subscribed(&relay, channel_of(event)) message_jump.rs:177
    MJ->>MJ: focus = edit_target_of(event) else event.id - an edit renders as its original message_jump.rs:180
    MJ->>MJ: topic_root_of walks the reply chain (e-tag reply/root markers) up to 64 hops message_jump.rs:85-98 message_jump.rs:189
    MJ->>MJ: resolve the topic's zone via section_to_zone message_jump.rs:194-202
    MJ->>TP: navigate to /forums/:zone/:section/:topic?focus=:id, replace=true message_jump.rs:203-208

    TP->>TP: landing_target - focus post if loaded, else the newest reply thread.rs:269-285
    TP->>TP: scroll_into_view + flash, re-applied while replies stream in for LANDING_SETTLE_MS=2500ms thread.rs:209 thread.rs:709 thread.rs:300

    Note over MJ: If an ancestor is still streaming in, topic_root_of returns None and the Effect simply<br/>re-runs on the next store update - no retry loop, no timer message_jump.rs:85-98 message_jump.rs:189
    Note over MJ: RESOLVE_TIMEOUT_MS=6000: if the topic can never be resolved (unscoped channel, withheld<br/>parent, relay timeout) the page falls back to the single-note view /view/:id instead of hanging message_jump.rs:32 message_jump.rs:157-162
    Note over TP: The 2.5s settle window exists because a reply can still be en route when the page first<br/>paints, re-landing during that window is what keeps the reader ON the target post thread.rs:208-209
```

## NF-30.6 NIP-42 AUTH acceptance, held writes and the per-subscription REQ ledger (kit #91)

```mermaid
sequenceDiagram
    autonumber
    participant C as RelayConnection<br/>nostr-bbs-client-core/src/relay.rs:359
    participant L as ReqLedger<br/>nostr-bbs-client-core/src/relay/receipt.rs:71
    participant R as relay-worker

    C->>R: AUTH frame, pending_auth recorded, answer timer armed nostr-bbs-client-core/src/relay.rs:2065 nostr-bbs-client-core/src/relay.rs:2077
    R-->>C: OK for the AUTH event id nostr-bbs-client-core/src/relay.rs:1995-2001
    C->>C: classify_auth_ok decides Accepted, Retry or Rejected receipt.rs:318 nostr-bbs-client-core/src/relay.rs:1338
    alt Accepted
        C->>L: replay_after_auth: every REQ counted as authenticated nostr-bbs-client-core/src/relay.rs:1674 nostr-bbs-client-core/src/relay.rs:1691
        C->>R: every REQ, pending COUNT and one-shot request re-sent, deferred writes flushed, paced nostr-bbs-client-core/src/relay.rs:1686 nostr-bbs-client-core/src/relay.rs:1711 nostr-bbs-client-core/src/relay.rs:1739
        C->>C: authenticated set true only now nostr-bbs-client-core/src/relay.rs:1749-1750
    else rate-limited, below AUTH_RETRY_LIMIT 3
        C->>R: same AUTH frame re-sent after 1 s times attempts nostr-bbs-client-core/src/relay.rs:1375 receipt.rs:42
    else rejected, unsigned, or stalled
        C->>C: refuse_auth: auth_note set, held writes released so each OK false reaches its callback nostr-bbs-client-core/src/relay.rs:1390 nostr-bbs-client-core/src/relay.rs:1401 nostr-bbs-client-core/src/relay.rs:1409-1414
    end
    R-->>C: EOSE under the current wire id nostr-bbs-client-core/src/relay.rs:1839-1852
    C->>L: answered is authed only when every REQ sent was answered and the last went out after AUTH receipt.rs:109 nostr-bbs-client-core/src/relay.rs:1854
    C->>C: on_receipt(authed) feeds the page receipts in NF-30.9 nostr-bbs-client-core/src/relay.rs:1863-1864
    C->>C: kit #98: the answer clock starts when the REQ frame leaves the paced queue, not when it is queued nostr-bbs-client-core/src/relay.rs:416 receipt.rs:262
    C->>L: timer fires: still queued or under 8 s on the wire, re-check later receipt.rs:245 nostr-bbs-client-core/src/relay.rs:1519-1524 - no longer the latest REQ, nothing receipt.rs:121
    C->>L: 8 s on the wire unanswered: on_watch says Settled, Resend or GiveUp after 2 re-sends receipt.rs:138 receipt.rs:50 receipt.rs:55
    C->>R: Resend: CLOSE the old wire id, REQ under a fresh one nostr-bbs-client-core/src/relay.rs:1540-1545 nostr-bbs-client-core/src/relay.rs:1569-1570

    Note over L: INVARIANT: an answer is never credited to a REQ sent after it - a late EOSE under a retired id is discarded receipt.rs:31-33 receipt.rs:191
    Note over C: Stall check: 60 s without a signature or 10 s without an answer releases held writes, timers carry conn_gen receipt.rs:60 receipt.rs:67 nostr-bbs-client-core/src/relay.rs:1422-1431
    Note over C: OPEN KF-24: a write made while the socket is closed waits in pending_messages and is flushed on reopen before AUTH, where the relay refuses it nostr-bbs-client-core/src/relay.rs:1102-1121 nostr-bbs-client-core/src/relay.rs:1200, known-findings.md:92 (its paths still name nostr-bbs-forum-client)
```

**What it shows.** Before kit #91 the `authenticated` signal meant only "AUTH frame sent", so a REQ answered anonymously could be taken for the member view. Now the relay's `OK true` is the trigger, and the ledger tells the page whether an EOSE is the authenticated answer. Since ADR-2036 this connection lives in `nostr-bbs-client-core` and serves the forum and the retro BBS alike.

## NF-30.7 Incremental kind-5 deletion sync (kit #93)

```mermaid
flowchart TB
    LOAD["Per-scope localStorage record: since marker, sealed and held tombstones<br/>deletion_sync.rs:627 deletion_sync.rs:166"]
    REQ["kind-5 filter with since = marker, limit 1000, beside the channel filters<br/>nostr-bbs-client-core/src/stores/channels.rs:3341-3346 nostr-bbs-client-core/src/stores/channels.rs:852"]
    OBS["Each kind-5: observe for the marker, then apply_deletion per deleter<br/>nostr-bbs-client-core/src/stores/channels.rs:706 nostr-bbs-client-core/src/stores/channels.rs:709 deletion_sync.rs:521"]
    EOSE["Channel EOSE: on_main_eose decides<br/>nostr-bbs-client-core/src/stores/channels.rs:832-839 deletion_sync.rs:583"]
    PAGE["Marked sync filled the page: drive fetches until = oldest delivered, inclusive<br/>deletion_sync.rs:402 deletion_sync.rs:666-693 nostr-bbs-client-core/src/stores/channels.rs:3354"]
    NEXT["Each page: Done, Next or GiveUp, at most 20 pages<br/>deletion_sync.rs:424 deletion_sync.rs:123"]
    DONE["Settled: marker = min(newest delivered, now) minus 14 days, never backwards<br/>deletion_sync.rs:266 deletion_sync.rs:119"]
    GIVE["GiveUp: old marker stays<br/>OPEN O23 / KF-25: no resume cursor, the next session re-fetches the same pages<br/>deletion_sync.rs:30-33"]
    SAVE["persist the record<br/>deletion_sync.rs:641"]

    LOAD --> REQ --> OBS --> EOSE
    EOSE -->|full marked page| PAGE --> NEXT
    NEXT -->|Next| PAGE
    EOSE -->|short or unmarked| DONE
    NEXT -->|Done| DONE
    NEXT -->|GiveUp| GIVE
    DONE --> SAVE
    GIVE --> SAVE

    N1["INVARIANT: a kind-5 the relay accepts after a marker-advancing sync is at or above that marker,<br/>because the relay refuses created_at more than 7 days from its clock deletion_sync.rs:54-58 deletion_sync.rs:110"]
    N2["Only tombstones that hide a restored sealed original persist, the relay hard-deletes ordinary targets.<br/>An unmarked first sync takes the newest 1000 and never pages deletion_sync.rs:25-28"]
```

## NF-30.8 Page lookup states: loading, keys loading, found, not found, timed out (kit #91, kit #98)
> **Superseded** by NF-30.9 at de31aaa (frozen at 4a73a7a).

```mermaid
flowchart TB
    URL(["deep link /forums/zone/section/topic"])
    GATED["zone_is_gated: a non-public zone needs an authenticated receipt<br/>nostr-bbs-forum-client/src/utils/lookup.rs:234 nostr-bbs-forum-client/src/utils/lookup.rs:63"]
    SEC{"thread page: channel found, or channel_receipt settles?<br/>thread.rs:661-665, the zone page applies<br/>the same rule to its sections category.rs:148"}
    TOP{"topic root found among the channel's kind-42 by id?<br/>thread.rs:487 thread.rs:504"}
    HIST["history receipt from ensure_subscribed<br/>nostr-bbs-forum-client/src/stores/channels.rs:761 thread.rs:670"]
    KEYS["key_state_memo: encrypted zone and a zone-key store, phase from key_phase_for<br/>thread.rs:645-656 nostr-bbs-forum-client/src/utils/lookup.rs:195 nostr-bbs-forum-client/src/zone_crypto/store.rs:173"]
    BACK["GrantBacklog: settled once every grant subscription reached EOSE and no wrap is in flight, latched<br/>stalled after 20 s without progress or 120 s from the start of the sync<br/>nostr-bbs-forum-client/src/zone_crypto/grant_backlog.rs:153-159 nostr-bbs-forum-client/src/zone_crypto/grant_backlog.rs:35 nostr-bbs-forum-client/src/zone_crypto/grant_backlog.rs:42 nostr-bbs-forum-client/src/zone_crypto/grant_backlog.rs:164-176"]
    DEC["Lookup.decide_with_keys: presence, then relay answer, then keys, 15 s deadline re-armed per target<br/>nostr-bbs-forum-client/src/utils/lookup.rs:134-151 nostr-bbs-forum-client/src/utils/lookup.rs:38 thread.rs:639 thread.rs:668"]
    LOADING(["Loading topic, or Fetching your keys for this zone<br/>thread.rs:1199-1203"])
    NF(["Topic Not Found<br/>thread.rs:1208"])
    TO(["Topic Unavailable: no relay answer, or keys too slow<br/>thread.rs:1212 thread.rs:1215-1217"])
    FOUND(["render the topic"])

    URL --> GATED --> SEC
    SEC -->|found| TOP
    TOP --> DEC
    HIST --> DEC
    BACK --> KEYS --> DEC
    DEC -->|found| FOUND
    DEC -->|answered, keys settled or not needed| NF
    DEC -->|no answer by the deadline, or keys stalled| TO
    DEC -->|no answer yet, or keys pending or progressing| LOADING

    CLOSED["CLOSED O21 / KF-23 by kit #98 = fd31193: an answered relay no longer means Not Found while keys arrive nostr-bbs-forum-client/src/utils/lookup.rs:146-149.<br/>Why keys matter: a sealed original sits under its envelope id until a key opens it nostr-bbs-forum-client/src/zone_crypto/store.rs:449-451,<br/>and redecrypt restores it in place when a key lands nostr-bbs-forum-client/src/zone_crypto/store.rs:486-488. The section page applies the same rule to its topic list<br/>section.rs:318 section.rs:334 section.rs:575-579 section.rs:603-606. Operator observation 2026-11-22, same cold device:<br/>Fetching your keys from 9.2 s, the topic at 28.4 s, no Topic Not Found; before the fix Not Found showed from 12.2 s to 28.6 s."]
    OPEN["STILL OPEN: keys still take about 28 s on a cold device - the code records 28.6 s to the first usable key nostr-bbs-forum-client/src/zone_crypto/grant_backlog.rs:38-39.<br/>The grant filter asks for at most 1000 wraps, newest first, shared with DMs nostr-bbs-forum-client/src/zone_crypto/store.rs:1138-1148 nostr-bbs-forum-client/src/stores/channels.rs:963, so an account<br/>with more wraps can miss its oldest grants; paging them is kit PR #95, a draft. A member who holds no key settles too nostr-bbs-forum-client/src/utils/lookup.rs:161-163,<br/>so a sealed-original topic they cannot open is Not Found once keys settle nostr-bbs-forum-client/src/utils/lookup.rs:147."]
    CLOSED -.-> DEC
    OPEN -.-> NF
```

**What it shows.** Kit #91 made a deep-linked page wait for the subscription that would carry the topic; kit #98 (fd31193) adds the member's zone-key backlog as an input, so an encrypted zone shows "Fetching your keys" rather than "Topic Not Found" until the grant backlog settles or stalls.

## NF-30.9 Page lookup states after the grant backlog pages (kit #91, #98, #95)

> **Superseded** by ET-12.3 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    URL(["deep link /zone/section/topic, or the legacy /forums/ form"])
    GATED["zone_is_gated: a non-public zone needs an authenticated receipt<br/>nostr-bbs-client-core/src/utils/lookup.rs:238 nostr-bbs-client-core/src/utils/lookup.rs:63"]
    SEC{"thread page: channel found, or channel_receipt settles?<br/>thread.rs:617-625, the zone page applies<br/>the same rule to its sections category.rs:185-188"}
    TOP{"topic root held? thread.rs:501<br/>else the section's root list, a reply naming it, then the channel paged back thread.rs:655-719"}
    HIST["history receipt settles AND the paged walk reached the start of history<br/>thread.rs:628-634, ensure_subscribed nostr-bbs-client-core/src/stores/channels.rs:1042"]
    KEYS["key_state_memo: encrypted zone and a zone-key store, phase from key_phase_for<br/>thread.rs:605-616 nostr-bbs-client-core/src/utils/lookup.rs:199 nostr-bbs-client-core/src/zone_crypto/store.rs:303"]
    BACK["GrantBacklog: settled once every grant scope paged to its end, no wrap is in flight or left to retry, and no scope gave up, latched<br/>stalled after 20 s without progress, 120 s from the later of the sync start and the last scope delivery, or at once after a give-up<br/>nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:328-338 nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:40 nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:49 nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:343-360"]
    DEC["Lookup.decide_with_keys: presence, then relay answer, then keys, 15 s deadline re-armed per target<br/>nostr-bbs-client-core/src/utils/lookup.rs:137-154 nostr-bbs-client-core/src/utils/lookup.rs:38 thread.rs:599 thread.rs:635-640"]
    LOADING(["Loading topic, status Fetching your keys for this zone<br/>thread.rs:1877-1879 thread.rs:330-331"])
    NF(["Topic Not Found<br/>thread.rs:1913-1915"])
    TO(["Topic Unavailable: no relay answer, or keys could not all be fetched or checked<br/>thread.rs:1917-1924"])
    FOUND(["open the topic page, NF-30.11"])

    URL --> GATED --> SEC
    SEC -->|found| TOP
    TOP --> DEC
    HIST --> DEC
    BACK --> KEYS --> DEC
    DEC -->|found| FOUND
    DEC -->|answered, keys settled or not needed| NF
    DEC -->|no answer by the deadline, or keys stalled| TO
    DEC -->|no answer yet, or keys pending or progressing| LOADING

    KEYWAIT["Since kit #98 = fd31193: an answered relay no longer means Not Found while keys arrive nostr-bbs-client-core/src/utils/lookup.rs:149-153.<br/>Why keys matter: a sealed original stays an envelope until a key opens it nostr-bbs-client-core/src/zone_crypto/store.rs:828-834,<br/>and redecrypt restores it in place when a key lands nostr-bbs-client-core/src/zone_crypto/store.rs:978-983. The section page applies the same rule to its topic list<br/>section.rs:474-502 section.rs:214-215 section.rs:230-233. KF-23 reads Closed in the table docs/security/known-findings.md:91."]
    PAGED["Kit PR #95: each grant page still asks for at most 1000 wraps, newest first nostr-bbs-client-core/src/zone_crypto/store.rs:2236-2247 nostr-bbs-client-core/src/stores/channels.rs:2865,<br/>but every scope pages to its end, page 0 plus at most 50 grant_paging.rs:108 (NF-27.8). A grant left to retry keeps the backlog open<br/>nostr-bbs-client-core/src/zone_crypto/grant_backlog.rs:337, so the page shows the keys copy, never Not Found. A member who holds no key settles too<br/>nostr-bbs-client-core/src/utils/lookup.rs:164-166, so a sealed-original topic they cannot open is Not Found once keys settle nostr-bbs-client-core/src/utils/lookup.rs:150."]
    LIMITS["OPEN KF-31 a failed relay query reads as empty, KF-32 the 51,000-wrap bound, KF-33 junk wraps sharing one timestamp<br/>docs/security/known-findings.md:108-110 - each ends in the keys-timed-out copy, never Not Found"]
    KEYWAIT -.-> DEC
    PAGED -.-> NF
    LIMITS -.-> TO
```

**What it shows.** The decision is unchanged since kit #98 (`../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/lookup.rs:137-154`); kit PR #95 changed what it waits on (`../nostr-rust-forum/docs/adr/ADR-2034-absence-is-reported-only-after-an-authenticated-answer.md:75-80`), and since paged history a receipt alone no longer settles absence: the channel walk must reach the start of history. Live, 2026-11-24 at de31aaa: a fresh device on a Family topic link showed "Fetching your keys" at 4.5 to 5.4 s and the topic at 11.7 to 13.0 s, never "Topic Not Found"; an operator observation, not re-run at 9b551c1.

## NF-30.10 Search from the client — relay text search, local lists and sealed per-zone search on the device

```mermaid
sequenceDiagram
    autonumber
    participant U as Member
    participant GS as GlobalSearch<br/>nostr-bbs-forum-client/src/components/global_search.rs:422
    participant R as relay
    participant SS as sealed_search<br/>nostr-bbs-client-core/src/utils/sealed_search.rs:1337
    participant POD as publisher pods
    participant W as search worker on this device

    U->>GS: type a query, debounced
    GS->>GS: sections, topics and members matched in what the device holds, listed first global_search.rs:504-531 global_search.rs:551
    GS->>R: relay_text_search - REQ kind-42 with NIP-50 search, limit 50, 1.2 s then unsubscribe global_search.rs:908 global_search.rs:934-950
    R-->>GS: matches, zone-encrypted (zk-tagged) events dropped client-side global_search.rs:925-930
    GS->>SS: on open, ensure_zone for each zone whose search mode is sealed, when the member holds a key global_search.rs:680-707 sealed_search.rs:346-351
    SS->>POD: NIP-98 GET m.json from every configured publisher's pod sealed_search.rs:909-911 sealed_search.rs:338-340
    POD-->>SS: manifests, the newest that verifies wins - signature, publisher, zone, relay URL, zone_pk, high-water mark sealed_search.rs:6-10 sealed_search.rs:720
    SS->>POD: shards for the epochs held, each checked against the manifest's size and SHA-256, cached in IndexedDB sealed_search.rs:523-543
    SS->>W: only the per-epoch search key, derived from the held key whose pubkey is the manifest's zone_pk, pending keys skipped sealed_search.rs:1000-1030
    GS->>SS: search(query, 10) global_search.rs:594
    SS->>W: embed and rank on the device, k hits plus four decoys per hit sealed_search.rs:1353-1364 sealed_search.rs:84
    SS->>SS: ids the loaded manifest excludes are dropped sealed_search.rs:1384
    SS->>R: one REQ for hits shuffled among decoys, by id and by sealed tag, up to 1.5 s or the authenticated EOSE sealed_search.rs:1394-1399 sealed_search.rs:1404-1421 sealed_search.rs:104-119
    R-->>SS: events
    SS->>SS: verified_hits - zk must name the shard's zone, epoch and key, and the event must decrypt or open to the hit id sealed_search.rs:147-159
    SS-->>GS: hits, rows below score 0.75 dropped global_search.rs:597 global_search.rs:257-261

    Note over GS: Nothing is sent to a search server: the query is embedded in the worker, on this device global_search.rs:450-452 sealed_search.rs:32
    Note over GS: While the index is still loading the panel says encrypted zones were not searched yet, instead of No results global_search.rs:230-231 global_search.rs:246-247
    Note over SS: wipe on sign-out, owner switch, key swap or relay change terminates the worker and deletes the cache sealed_search.rs:47-49 sealed_search.rs:1491-1494
    Note over GS: DOC-DRIFT: relay_text_search's doc still says an empty answer sends callers to the vector worker global_search.rs:913-914, no caller does
```

**What it shows.** Public server search and the worker's `/search` call are gone; plain posts are found through the relay's NIP-50 match and encrypted-zone posts only through a sealed index the member's own keys open. **Open:** this privacy change has no decision record of its own; ADR-2036 and ADR-2037 only mention sealed search (`../nostr-rust-forum/docs/adr/ADR-2037-pin-a-section-to-a-zone-from-zone-config.md:34`).

## NF-30.11 Message deep-link — /go/:event_id opens the topic page that holds the post

```mermaid
sequenceDiagram
    autonumber
    participant U as Member
    participant MJ as MessageJumpPage<br/>nostr-bbs-forum-client/src/pages/message_jump.rs:83
    participant R as relay
    participant CS as ChannelStore
    participant TP as ThreadPage<br/>nostr-bbs-forum-client/src/pages/thread.rs:394

    U->>MJ: navigate to /go/:event_id, with the channel as ?c= hint (search hit, notification, shared link) message_jump.rs:89-95
    MJ->>CS: ensure_subscribed for the hinted channel message_jump.rs:145-148
    MJ->>R: subscribe ids=[event_id] plus kind 42 by sealed tag, since an encrypted post lives under its envelope message_jump.rs:188-204
    R-->>MJ: the post, or its envelope opened through the store and applied message_jump.rs:152-187
    MJ->>CS: else find the post among the store's decrypted lists message_jump.rs:267-269 jump.rs:25-33
    MJ->>MJ: focus = edit_target_of(event) else event.id - an edit renders as its original message_jump.rs:279
    MJ->>MJ: topic_root_of walks the reply chain up to 64 hops jump.rs:132-142 message_jump.rs:304
    MJ->>TP: navigate to the topic path with ?focus=:id, replace=true message_jump.rs:295-315
    TP->>R: open_topic_page with a Focus selector - the relay returns the 25-post page that holds the post thread.rs:892 thread.rs:900 thread.rs:15-21
    TP->>TP: after paint, once per open, scroll the post to the middle and outline it for FLASH_MS 2.5 s thread.rs:1083-1094 thread.rs:294-317 thread.rs:103

    Note over MJ: Give-up after RESOLVE_TIMEOUT_MS 6 s, or up to 20 s while the hinted channel's history is still loading - then the topic the post names, else the note view for a plaintext post, else the channel's topic list, else the note view jump.rs:17 jump.rs:21 jump.rs:74-96 message_jump.rs:212-248
    Note over TP: The page paints once, when its posts, edits and decryptions are in, so nothing above the reader moves and no re-landing window is needed thread.rs:17-21
    Note over TP: DRIFT: the page cites ADR-2039 for TOPIC-PAGE thread.rs:18, a record that is not on forum main
```
