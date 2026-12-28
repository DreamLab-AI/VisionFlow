---
id: NF-26
title: Sealed history migration and reader contracts
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2017-sealed-original-history-migration.md
adrs: [ADR-2017]
sources:
  - ../nostr-rust-forum/docs/adr/ADR-2017-sealed-original-history-migration.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/plan.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/cli.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/audit.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/note_view.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/stores/tombstones.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/tombstones.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/offline.rs
  - ../project/agentbox/management-api/lib/zone-keys.js
  - ../project/agentbox/scripts/dream-forum-suggestions.mjs
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## NF-26.6 Preserved identity does not restore every lookup
> **Superseded** by NF-26.11 at 9b551c1 (frozen at 4a73a7a).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:479
    E["Relay stores envelope ID<br/>public sealed tag names original ID"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:416
    I["After decryption restore original<br/>author, time, ID and reply tags"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/note_view.rs:121
    N["Permalink asks relay for original ID<br/>purged row is absent"]
    %% Source: ../project/agentbox/scripts/dream-forum-suggestions.mjs:300
    T["Suggestions query original root ID<br/>and reply tags hidden inside ciphertext"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:483
    C["Retained old IDs can correlate<br/>envelopes with old plaintext and authors"]
    E --> I
    E --> C
    N -. no matching envelope retrieval .-> I
    T -. no matching envelope retrieval .-> I
```
