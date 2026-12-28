---
id: NF-19
title: BBS signer — adoption, account lifetime and key custody
area: nostr-rust-forum
aliases:
  NF-19.6: NF-19.10
  NF-19.5: NF-19.10
  NF-19.3: NF-19.8
  NF-19.2: NF-19.8
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2008-bbs-signer-holds-key-directly.md
  - ../nostr-rust-forum/docs/adr/ADR-2036-shared-client-core-and-retro-tui-redesign.md
adrs: [ADR-2008, ADR-2036]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip07.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/system.rs
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** Sign-out clears stored zone keys as well as the shared session. The BBS prevents repeat submissions while waiting for the relay.

## For developers

[ADR-2008 section review](../../estate-review/2026-11-01-forum-bbs-signer.md) distinguishes tested local signer lifetime from browser-only storage, extension and socket findings. No live session was changed. ADR-2036 deleted `BbsSigner`, its NIP-07 bridge, screens and relay: NF-19.8 and NF-19.10 cover sign-out and storage. ET-13.2 covers session adoption and signing.

## For the business

Users need sign-out and backup to refer to the same account shown on screen. The forum and BBS now share one sign-in implementation and its storage, so a sign-out in either clears the stored session both read. Existing extension support reduces raw-key handling, but account binding and cancellation still need work.

## NF-19.8 Sign-out clears storage, the bake and the page

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/system.rs:426
    A["BBS SIGN OUT calls the shared logout"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:847
    B["Document marked signed out first<br/>later sign-in in this page is refused"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:905
    C["In-memory key bytes overwritten,<br/>stored signer handle cleared (mod.rs:911)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:916
    D["Session record, stored key and<br/>boot profile deleted (mod.rs:921)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:928
    E["Installed-app bake deleted asynchronously<br/>failure only logged"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:836
    F["Topic-subscription flush may keep a captured<br/>signer for one last publish, at most 3 s"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:873
    G["Full page load: socket and every Rc signer clone<br/>from get_signer (mod.rs:217) end with the document"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/system.rs:406
    H["Separate FORGET THIS DEVICE: unbake only,<br/>result ignored, session stays signed in"]
    A --> B --> C --> D --> E --> G
    B --> F --> G
    A -. separate control .-> H
```

## NF-19.10 Key custody: one in-memory copy, persisted hex unless MemoryOnly

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:553
    A["Paste or sheet key decoded into<br/>an ordinary Vec, nsec or hex"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:577
    B["In-memory key kept as raw bytes"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:578
    C["Hex written to web storage per persistence<br/>BBS PWA paste and bake use MemoryOnly (system.rs:896)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:250
    D["sign_event copies, signs, zeroizes the copy"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:270
    E["get_privkey_bytes returns a Zeroizing copy<br/>used to bake for one-shot PWA boot (system.rs:384)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/system.rs:547
    F["BBS GENERATE KEYPAIR shows the new nsec once<br/>no backup view for an existing account"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:40
    G["Owned SecretKey zeroizes on final drop"]
    A --> B --> D
    B --> C
    B --> E
    B --> G
```
