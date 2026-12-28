---
id: NF-31
title: The retro BBS client, zone encryption and Web Push in the client
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
adrs: [ADR-2008, ADR-2016, ADR-2023, ADR-2036]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/channels.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/push_settings.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/settings.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/main.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/router.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/shell.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/prefs.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/thread.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/boards.rs
  - ../nostr-rust-forum/docs/adr/ADR-2036-shared-client-core-and-retro-tui-redesign.md
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/sw.js
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/identity.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/ascii_img.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/upload.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/theme.rs
  - ../nostr-rust-forum/docs/adr/ADR-2023-content-free-web-push-for-pwa-alerts.md
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
aliases:
  NF-31.2: NF-31.6
  NF-31.1: NF-31.5
  NF-05.11: NF-31.5
  NF-05.12: NF-31.6
  NF-05.16: NF-31.3
  NF-05.17: NF-31.4
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** A pending BBS post cannot be sent twice. The user can leave a form while its relay request is in flight.

Split from NF-05 on 2026-11-23: the retro BBS client and the client-side key and push policy (formerly NF-05.11, NF-05.12, NF-05.16 and NF-05.17). Boot, identity, transport, config and signup stay in NF-05. Old panel IDs resolve through the `aliases:` map above; the split kept NF-05's stamp without a re-read; the panels were re-verified at de31aaa in pass C (2026-11-24). Re-verified at 9b551c1 (2026-12-20): ADR-2036 rebuilt the BBS on the shared `nostr-bbs-client-core` and deleted its own signer, relay and screens, so NF-31.1 and NF-31.2 are frozen and NF-31.5 and NF-31.6 draw the client as it is now.

## NF-31.3 Zone encryption depends on resolved policy and locally held keys

[The zone-key audit](../../estate-review/2026-11-01-forum-zone-key-distribution.md) separates tested crypto/planning behaviour from browser-only lifecycle findings. NF-27 expands rotation, delivery and recovery.

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/app.rs:872
    G["Gate on, relay authenticated and this identity's keys loaded<br/>start member grant sync once per sign-in<br/>the BBS runs the same effect nostr-bbs-bbs-client/src/app.rs:288"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:843
    V["unwrap_any: verify wrap and seal, unwrap private rumor<br/>admin check via check-whitelist store.rs:1749 store.rs:2293<br/>key-pair validation zone_crypto/mod.rs:411"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1881
    K["insert_persisted: this identity's row<br/>a different key for the slot is refused store.rs:1886, see NF-27.6"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:2451
    W["prepare_outgoing resolves the channel zone before writing<br/>unknown mapping passes plaintext through store.rs:2452"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:2455
    E["Encrypted zone uses the send key: highest eligible epoch,<br/>never one pending delivery keyset.rs:74<br/>no key means refuse, never plaintext zone_crypto/mod.rs:736"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/channels.rs:910
    T["Incoming event passes tombstone check, then history window channels.rs:947<br/>then decrypt or keep placeholder channels.rs:952"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/channels.rs:959
    I["Check restored original ID against tombstones<br/>insert with ID deduplication channels.rs:2473"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:457
    R["Later key arrival reopens cached events in chunks<br/>ReadCache applies deletion predicate store.rs:1126-1129"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/app.rs:873
    O["Gate off stops grant sync<br/>already held keys can still decrypt"]
    G --> V --> K --> R
    W --> E
    T --> I
    K --> T
    O --> T
```

## NF-31.4 Web Push in the client — default off, staged, content-free

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:245
    CFG["GET /api/push/config - the client learns whether the relay has push on, so no rebuild is needed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/push_settings.rs:27
    CARD["Settings selects Push, LocalOnly Browser alerts, or Hidden<br/>server push being off does not hide local alerts"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:262
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:302
    SUB["enable subscribes this device and registers it with a NIP-98 signed POST /api/push/subscribe<br/> "]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:418
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:429
    PREFS["server-side prefs: replies and DMs on, topics and posts off, mutes, quiet hours<br/> "]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/sw.js:335
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/sw.js:241
    SWPUSH["service worker push handler: the push is EMPTY, so it drains counters from the relay<br/> "]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:163
    LOCAL["Tier 0 local alert only while the page is hidden, permission granted and server push inactive"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:369
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:314
    OUT["sign-out teardown_on_logout, called from auth/mod.rs:891<br/>reads the logout credential copy push.rs:373 that enable keeps push.rs:314<br/>best-effort token deletion, then the copy is deleted push.rs:379"]

    CFG --> CARD
    CARD -->|Push mode| SUB --> SWPUSH
    CARD -->|registered Push mode| PREFS
    LOCAL -. "showNotification directly" .-> SHOWN
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/push.rs:447
    SHOWN["Generic system notification through worker registration"]
    OUT -.-> SUB

    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/sw.js:241
    N1["The empty push body carries no message text, author key or channel ID<br/>the service worker fetches generic counters; see NF-18 for metadata and receipt limits<br/> ADR-2023 decision 1 and 2"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:126
    N2["OPEN: ADR-2023 is accepted and complete but activation is staged - the relay ships PUSH_ENABLED false<br/> - see NF-08.8"]
```

**What it shows.** How the browser side of ADR-2023 works: the client asks the relay whether push is on, subscribes the device with a signed request, and from then on an empty push wakes the service worker, which drains content-free counters. Where server push is off, Tier 0 raises generic system notifications from the page. Logout cleanup is best effort; registration now keeps the localStorage copy of the drain credentials that sign-out reads, so finding F3 of [the push audit](../../estate-review/2026-11-01-forum-web-push.md) no longer holds. The push code now lives in `nostr-bbs-client-core` (ADR-2036), unchanged.

**Why it is this way.** Push payloads transit Google, Apple and Mozilla, and the service worker has no access to the page’s localStorage or sessionStorage, so ADR-2023 chose payload-less push with a bearer-token drain instead of RFC 8291 encryption (`../nostr-rust-forum/docs/adr/ADR-2023-content-free-web-push-for-pwa-alerts.md:34-35`, `../nostr-rust-forum/docs/adr/ADR-2023-content-free-web-push-for-pwa-alerts.md:38-39`).

**Open:** ADR-2023 records `activation_status: staged` (no live Cloudflare deploy, push-service round trip or iOS device run was verified), and the shipped relay template leaves `PUSH_ENABLED = "false"` (`../nostr-rust-forum/docs/adr/ADR-2023-content-free-web-push-for-pwa-alerts.md:7`, `../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:126`).

## NF-31.5 Retro BBS client on the shared client core — session adoption and key custody

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/main.rs:10
    M["Relay-scope check over the shared origin storage<br/>3 s ceiling, then mount"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:86
    A["provide_auth: the same AuthStore as the forum<br/>restore_session auth/mod.rs:1134"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs:350
    RS["Restore the stored session: NIP-07 re-installs its signer<br/>a passkey session restores only the pubkey"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:143
    R["Initial route from the location hash, else Zones"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:170
    P["?pwa=1 boot: signed in enters the pinned zone nostr-bbs-bbs-client/src/app.rs:172<br/>else adopt the bake or rebind nostr-bbs-bbs-client/src/app.rs:176"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs:244
    B["No boot profile: Rebind<br/>unwrap the bake pwa.rs:248, sign in MemoryOnly pwa.rs:253<br/>failure: Rebind pwa.rs:262"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:116
    K["MemoryOnly: key in memory only, reload signs out<br/>RememberFlag is the forum's auth/mod.rs:110"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:187
    S["Relay AUTH signer: NIP-07 async signer, else local key nostr-bbs-bbs-client/src/app.rs:194"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:826
    L["logout_to: zero the key bytes auth/mod.rs:905, drop the boot profile auth/mod.rs:921<br/>then a full page load auth/mod.rs:873"]
    M --> A --> RS --> R
    A --> P --> B --> K
    RS --> S
    K --> L
```

**What it shows.** ADR-2036 deleted the BBS's own `BbsSigner` and supersedes ADR-2008: both clients sign through one `AuthStore`, and the BBS keeps ADR-2008's custody rule by signing in memory-only unless its own box is ticked (`../nostr-rust-forum/docs/adr/ADR-2036-shared-client-core-and-retro-tui-redesign.md:32`). Sign-out now clears the whole account and reloads, so the logout gap drawn in frozen NF-31.1 is gone.

## NF-31.6 BBS routes, shell and encrypted board writes

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/router.rs:18
    RT["Route enum, hash URLs: to_hash router.rs:90<br/>from_hash router.rs:145"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/router.rs:502
    GO["Router.go: apply the PWA pin, set location.hash<br/>enter_pwa goes to the pinned Zone router.rs:547"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/shell.rs:850
    SH["TuiShell keys: Ctrl or Cmd K search, slash command bar shell.rs:879<br/>parse_slash_command router.rs:423, drawer under 900 px shell.rs:125"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/prefs.rs:58
    PR["Theme, CRT, text size, motion and sidebar persist in localStorage<br/>prefs.rs:66"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/boards.rs:211
    BD["Encrypted zone banner: Key Active, or Awaiting Key Grant boards.rs:219"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/thread.rs:2168
    ZW["PostComposer captures ZoneWriter at setup"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/thread.rs:2268
    PREP["writer.prepare encrypts, or refuses without a key, see NF-31.3<br/>refusal keeps the draft thread.rs:2270"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/thread.rs:2297
    PUB["Signed kind-42 published with an ack callback"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:324
    DM["DMs through the shared client-core DM store"]
    RT --> GO
    SH --> GO
    GO --> BD --> ZW --> PREP --> PUB
    GO --> DM
    PR --> SH
```

**What it shows.** The BBS now writes to encrypted boards through the forum's own write rules instead of refusing a reply box there, as frozen NF-31.2 drew. Operator admin consoles stay forum-only (`../nostr-rust-forum/docs/adr/ADR-2036-shared-client-core-and-retro-tui-redesign.md:39`).
