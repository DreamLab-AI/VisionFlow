---
id: NF-19
title: BBS signer — adoption, account lifetime and key custody
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2008-bbs-signer-holds-key-directly.md
  - ../nostr-rust-forum/docs/adr/ADR-2036-shared-client-core-and-retro-tui-redesign.md
adrs: [ADR-2008, ADR-2036]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/nip07.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip07.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/system.rs
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

## For developers

[ADR-2008 section review](../../estate-review/2026-11-01-forum-bbs-signer.md) distinguishes tested local signer lifetime from browser-only storage, extension and socket findings. No live session was changed. ADR-2036 deleted `BbsSigner`, its NIP-07 bridge, screens and relay: NF-19.1 to NF-19.6 are frozen at af4f0d5, and NF-19.7 to NF-19.10 describe the shared client-core `AuthStore` the BBS uses at 9b551c1.

## For the business

Users need sign-out and backup to refer to the same account shown on screen. The forum and BBS now share one sign-in implementation and its storage, so a sign-out in either clears the stored session both read. Existing extension support reduces raw-key handling, but account binding and cancellation still need work.

## NF-19.1 Adoption chooses storage before checking the extension
> **Superseded** by NF-19.7 at 9b551c1 (frozen at af4f0d5).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:26
    A["Boot calls adopt_forum_session"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:393
    B["Read localStorage key first<br/>then sessionStorage key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:332
    C["Any valid local key wins<br/>no session metadata required"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:338
    D["Otherwise stored isNip07 and public key<br/>plus provider presence select extension"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:269
    E["Install stored public key<br/>no getPublicKey round-trip"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:134
    F["PWA unwrap runs only if<br/>no signer was adopted"]
    A --> B --> C
    B --> D --> E
    C --> F
    E --> F
```

A non-empty but invalid localStorage key prevents reading a valid sessionStorage key; parsing then falls through to extension selection. The extension-selection helper accepts any non-empty stored public-key string, including malformed values.

## NF-19.2 Sign-out leaves recoverable credentials and the socket
> **Superseded** by NF-19.8 at 9b551c1 (frozen at af4f0d5).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs:1976
    A["User selects sign out"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:229
    B["Clear BBS signer, public key and error"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/relay.rs:464
    C["Clear relay signer reference only<br/>no socket close or subscription reset"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:393
    D["Forum secret storage remains available<br/>for a later boot to adopt"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs:247
    E["Separate Forget this device operation<br/>attempts baked-record and profile deletion"]
    A --> B --> C
    B --> D
    A -. separate control .-> E
```

Ordinary sign-out does not remove the baked key either. Forget this device ignores IndexedDB deletion failures and does not clear forum raw-key storage. Neither operation establishes global account revocation.

## NF-19.3 A retained signer can act after the visible account changes
> **Superseded** by NF-19.8 at 9b551c1 (frozen at af4f0d5).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:106
    A["get_signer clones an Rc handle"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs:942
    B["Composer captures handle and author<br/>when send starts"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:229
    C["Logout clears stored handles<br/>external clones remain alive"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs:1385
    D["Await signature with captured handle"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs:1400
    E["Publish returned event<br/>no current-account generation check"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/relay.rs:543
    F["AUTH also awaits a captured signer<br/>then uses current socket sender"]
    A --> B --> D --> E
    B -. while pending .-> C
    A --> F
```

Two native counterexamples produce strictly verified signatures with retained local signers after logout and account replacement. Publication and extension-prompt races remain source findings, not executed browser journeys.

## NF-19.4 Extension signing does not validate the returned intent
> **Superseded** by NF-19.9 at 9b551c1 (frozen at af4f0d5).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/nip07.rs:97
    A["Signer stores supplied public key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/nip07.rs:109
    B["sign_event delegates to JS bridge<br/>stored public key is not compared"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/nip07.rs:167
    C["Resolve current window.nostr provider"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/nip07.rs:191
    D["Await signEvent Promise<br/>rejection becomes error"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/nip07.rs:202
    E["Deserialize returned event<br/>no signature or input-equivalence check"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs:1400
    F["Composer forwards result to relay"]
    A --> B --> C --> D --> E --> F
```

An extension account change may produce a different author from the visible account. Relay verification can reject invalid signatures; it cannot reconstruct the user’s intended author or content. No malicious extension or deployed account switch was exercised.

## NF-19.5 Backup reads storage rather than the active signer
> **Superseded** by NF-19.10 at 9b551c1 (frozen at af4f0d5).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs:1972
    A["Signed-in panel offers backup<br/>when local_secret_hex returns a value"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:291
    B["Only require some active public key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:295
    C["Read forum secret from storage<br/>no active-public-key comparison"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/screens.rs:1915
    D["Render supplied secret as nsec and hex<br/>copy controls retain String clones"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:147
    E["Generated key returned once to UI<br/>does not update forum storage"]
    A --> B --> C --> D
    E -. does not replace backup source .-> C
```

With forum key A still stored and local signer B installed, the backup path can show A while the account label names B. An in-memory pasted key has no later backup route when forum storage is empty. These are source-traced conditions; browser reproduction remains open.

## NF-19.6 Zeroisation covers selected objects and paths
> **Superseded** by NF-19.10 at 9b551c1 (frozen at af4f0d5).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:253
    A["Storage string passed by reference<br/>original String has ordinary drop"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:358
    B["Parser creates another hex String<br/>manually overwrites this copy"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:371
    C["Decoded Vec remains an ordinary buffer"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:382
    D["Invalid scalar exits through error<br/>before explicit arr.zeroize"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/signer.rs:384
    E["Successful parse zeroizes local array"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:40
    F["Owned SecretKey zeroizes on final drop"]
    A --> B --> C
    C --> D
    C --> E --> F
```

Final-key zeroisation does not prove erasure of browser storage, UI strings, decoded vectors, rejected-input copies or JavaScript allocations. This audit makes no heap-recovery or compiler-level erasure claim.

## NF-19.7 The BBS adopts the forum's session through the shared AuthStore

> **Superseded** by ET-13.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:86
    A["BBS boot mounts provide_auth<br/>same provider order as the forum"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:1134
    B["restore_session reads the stored session record"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs:370
    C["Passkey record: unauthenticated<br/>until the passkey is used again"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs:402
    D["NIP-07 record: extension signer if present,<br/>else re-poll for the provider (session.rs:437)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs:450
    E["Local-key record: read stored hex,<br/>localStorage first, then sessionStorage"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/session.rs:471
    F["Signer built from the stored secret,<br/>state shows stored public_key (session.rs:480)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs:172
    G["PWA mode and still signed out:<br/>adopt_baked_or_rebind"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/pwa.rs:244
    H["No boot profile: rebind<br/>else unwrap the bake, MemoryOnly login (pwa.rs:253)"]
    A --> B
    B --> C
    B --> D
    B --> E --> F
    B --> G --> H
```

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

## NF-19.9 Extension signing

> **Superseded** by ET-13.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:225
    A["NIP-07 session: get_signer builds Nip07Signer<br/>from the stored public key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip07.rs:182
    B["sign_event delegates to window.nostr"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip07.rs:147
    C["Await signEvent Promise<br/>rejection becomes error"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip07.rs:157
    D["Deserialize returned event"]
    A --> B --> C --> D
```

The checks on what an extension returns are drawn in ET-13.2.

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
