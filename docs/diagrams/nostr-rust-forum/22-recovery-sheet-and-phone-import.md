---
id: NF-22
title: Recovery export, phone import and device attribution boundaries
area: nostr-rust-forum
aliases:
  NF-22.6: NF-22.8
  NF-22.4: NF-22.8
  NF-22.3: NF-22.8
  NF-22.2: NF-22.8
  NF-22.1: NF-22.7
governing:
  - ../nostr-rust-forum/docs/archive/adr/ADR-095-recovery-device-onboarding-sheet.md
  - ../nostr-rust-forum/docs/archive/adr/ADR-098-connect-magic-link-onboarding.md
  - ../nostr-rust-forum/docs/archive/adr/ADR-099-revocable-device-keys.md
adrs: [ADR-095, ADR-098, ADR-099, ADR-2004]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/connect.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/connect_link.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/index.html
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** Supersession and storage now operate on the target’s successor chain. A failed standing lookup cannot supply a cached permission.

## For developers

[The section review](../../estate-review/2026-11-01-forum-recovery-and-connect.md) covers archived ADR-095/098/099 with nineteen native cases and five isolated Chrome cases. Extracted callbacks use mocked browser/reactive state; Chrome runs synthetic formatter output and History API controls. Neither suite executes the full signup, relay or phone journey. The recovery sheet was deleted in e546976b: NF-22.1 to NF-22.4 and NF-22.6 are frozen at de31aaa, and NF-22.7 and NF-22.8 describe sign-in link capture and the signup step at 9b551c1.

## For the business

A saved recovery key, a locally imported account and a revocable phone are three different outcomes. Show which one the user has obtained. A copied sign-in link does not prove a usable backup, and a successful local import does not prove access to the forum.

## NF-22.5 Owner policy does not rewrite the signed author or tags

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1120
    A["Receive signed device-authored event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1210
    B["Resolve effective principal for policy<br/>selected kinds use owner lookup"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1966
    C["Pass original event to save_event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs:151
    D["Serialise original tags<br/>store original pubkey and signature"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1996
    E["Broadcast original event after successful save"]
    A --> B --> C --> D
    C -->|save succeeds| E
```

This ordinary stored-event path has no appended owner-attribution tag. Ephemeral events broadcast directly without storage. Separate UI projections were not exhaustively reviewed here. Preserve signed event bytes and specify any owner presentation as an independent authenticated assertion; see NF-20 for policy/cache limits.

## NF-22.7 The sign-in fragment is scrubbed before the bundle loads and imported only on import paths

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/index.html:61-62
    A["index.html capture script: key-like fragment<br/>replaceState to path and query before WASM loads"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/index.html:65-73
    B["One-shot non-enumerable getter<br/>returns the raw fragment once, then deletes itself"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/connect_link.rs:213
    C["take_pending_key: getter first, else read<br/>location.hash and strip it in WASM"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/connect_link.rs:251
    D["WASM fallback strip: replaceState error ignored"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/connect_link.rs:227
    E["Import only on base root or base/connect<br/>other paths drop the key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/connect.rs:147
    F["Connect page derives the incoming pubkey<br/>invalid key shows an error"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/connect.rs:155
    G["prior_identity: another account on this device<br/>asks before switching"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:552
    H["login_with_local_key: nsec or hex,<br/>32 bytes, valid scalar, signer installed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/connect.rs:120
    I["Welcome onboarding<br/>no relay acceptance awaited here"]
    A --> B --> C
    C -.-> D
    C --> E --> F --> G --> H --> I
```

## NF-22.8 Signup shows one private sign-in link; Continue does not wait for a backup

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs:277
    A["Display name trimmed, 2 to 50 bytes"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs:294
    B["Generate key in browser and register<br/>then move to Save access"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs:516
    C["Build root-form sign-in link<br/>origin plus base plus #k= nsec"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs:523
    D["Copy button puts the link, or the raw hex<br/>when no origin, on the clipboard"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs:347
    E["Continue navigates on<br/>no download, print or acknowledgement gate"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs:517
    F["OPEN: no NIP-49 encrypted export;<br/>the only export is the bearer sign-in link"]
    G["No device enrolment at signup:<br/>devices are added in Settings, see NF-20"]
    A --> B --> C --> D
    C --> E
    D -.-> F
    B -.-> G
```

The former panels' HTML injection, backup latch and master-versus-device export findings have no current code path: there is no downloadable or printable document.
