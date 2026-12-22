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
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/menu.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/chrome.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/dm.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/identity.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/ascii_img.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/upload.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/passkey.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/theme.rs
  - ../nostr-rust-forum/docs/adr/ADR-2023-content-free-web-push-for-pwa-alerts.md
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
aliases:
  NF-05.11: NF-31.1
  NF-05.12: NF-31.2
  NF-05.16: NF-31.3
  NF-05.17: NF-31.4
---
Split from NF-05 on 2026-11-23: the retro BBS client and the client-side key and push policy (formerly NF-05.11, NF-05.12, NF-05.16 and NF-05.17). Boot, identity, transport, config and signup stay in NF-05. Old panel IDs resolve through the `aliases:` map above; the split kept NF-05's stamp without a re-read; the panels were re-verified at de31aaa in pass C (2026-11-24). Re-verified at 9b551c1 (2026-12-20): ADR-2036 rebuilt the BBS on the shared `nostr-bbs-client-core` and deleted its own signer, relay and screens, so NF-31.1 and NF-31.2 are frozen and NF-31.5 and NF-31.6 draw the client as it is now.

## NF-31.1 Retro BBS client — session adoption and key custody
> **Superseded** by NF-31.5 at 9b551c1 (frozen at de31aaa).

Custody and boot-routing correction: [current ADR-2008 review](../../estate-review/2026-11-01-forum-bbs-signer.md). That review was narrow; the whole topic was re-read and restamped at nostr-rust-forum c39f41f on 2026-11-02 ([audit](../../estate-review/2026-11-02-forum-clients-agents-search.md)).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:26
    A["Boot adopts forum session"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:332
    B["Valid local key wins<br/>else stored NIP-07 session with provider"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:45
    C["Initial screen: Boards if PWA and pinned<br/>else MainMenu if signed in, else Landing"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:134
    D["PWA with no adopted signer<br/>starts background unwrap"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs:233
    E["Valid baked key installs signer<br/>otherwise route to Rebind"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:126
    F["Local and baked keys live in PrfSigner<br/>behind shared Rc handles"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:40
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:106
    G["SecretKey zeroizes at final drop<br/>retained handles can still sign after logout"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:229
    H["Logout clears stored handles<br/>forum storage and socket remain; see NF-19"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/relay.rs:79
    I["ADR-2016: mask kind-42 posts with zk tag<br/>BBS reader directs users to forum"]
    A --> B --> C
    B --> D --> E
    B --> F --> G --> H
    E --> F
    C -. reader .-> I
```

## NF-31.2 BBS screen machine and its own surfaces
> **Superseded** by NF-31.6 at 9b551c1 (frozen at de31aaa).

```mermaid
flowchart TB
    ENUM["Screen enum<br/>nostr-bbs-bbs-client/src/menu.rs:14<br/>Rebind :28 MainMenu :31 Agents :33 Chat :37"]
    GO["BbsState::go - the single transition point<br/>nostr-bbs-bbs-client/src/chrome.rs:63 chrome.rs:65"]
    KEYS["from_menu_key numeric entry menu.rs:87<br/>parse_command slash entry menu.rs:186<br/>aliases table menu.rs:138<br/>menu_order ten screens menu.rs:56"]
    VIEW["ScreenView dispatch<br/>nostr-bbs-bbs-client/src/screens.rs:124"]
    PWAENTER["enter_pwa jumps straight to Boards<br/>nostr-bbs-bbs-client/src/chrome.rs:82"]
    ASCII["ASCII images are rendered SERVER-side by the preview worker<br/>nostr-bbs-bbs-client/src/ascii_img.rs:203"]
    UP["uploads PUT to the viewer's own pod, NIP-98 authed<br/>nostr-bbs-bbs-client/src/upload.rs:244 upload.rs:255"]
    IDENT["Identity::derive - DID, WebID and pod URLs, fail-closed<br/>nostr-bbs-bbs-client/src/identity.rs:28"]
    DMB["DM filters kinds [4, 1059] for my p tag and my own sent copies<br/>nostr-bbs-bbs-client/src/dm.rs:463 dm.rs:464, a send wraps a NIP-17 pair<br/>and publishes the self-copy first dm.rs:371 dm.rs:377"]

    ENUM --> GO --> VIEW
    KEYS --> GO
    PWAENTER --> GO
    VIEW --> ASCII & UP & DMB
    IDENT --> UP

    N1["Theme cycling is in-memory only - no persistence chrome.rs:97, palette parse<br/>nostr-bbs-bbs-client/src/theme.rs:23"]
    N2["Config is read from window.__ENV__ exactly as the forum client does<br/>nostr-bbs-bbs-client/src/config.rs:267, relay URL config.rs:148, pwa_mode from ?pwa=1 config.rs:186,<br/>plus an ENCRYPTION_ENABLED gate config.rs:68 config.rs:162"]
    N3["The BBS derives its passkey key through the SAME core helper as the forum client<br/>nostr-bbs-bbs-client/src/passkey.rs:179, with the PRF buffer zeroized after use nostr-bbs-bbs-client/src/passkey.rs:181"]
    N4["ADR-2016: board_composer refuses to render a reply box on an encrypted board - board_is_encrypted<br/>gates on the ENCRYPTION_ENABLED config flag and the board's zone, and the reader is pointed at the<br/>forum instead nostr-bbs-bbs-client/src/screens.rs:906-918, nostr-bbs-bbs-client/src/relay.rs:88-98"]
```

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
