---
id: DW-10
title: Poker tables — deployment, credit, recovery and verification
area: dreamlab-ai-website
governing:
  - ../dreamlab-ai-website/docs/adr/ADR-2009-dream-poker-table-house-seat.md
  - ../nostr-rust-forum/docs/adr/ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md
adrs: [ADR-2009, nostr-rust-forum:ADR-2020]
sources:
  - ../nostr-rust-forum/docs/adr/ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md
  - ../dreamlab-ai-website/docs/adr/ADR-2009-dream-poker-table-house-seat.md
  - ../dreamlab-ai-website/forum-config/dreamlab.toml
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
  - ../dreamlab-ai-website/scripts/seed/provision-poker-citizen.mjs
  - ../dreamlab-ai-website/scripts/seed/test-poker-citizen.mjs
  - ../project/agentbox/lib/poker-citizen.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/config/poker/run-citizen.sh
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/ledger.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker/src/verify.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/table.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/poker_schedule.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/dm/mod.rs
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## DW-10.1 Deployment selects separate house seats

> **Superseded** by DW-12.1 at 389a644 (frozen at e255b2b).

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/forum-config/dreamlab.toml:320
    A["Website enables poker and configures<br/>DREAM and BLAKES7 house identities"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/mod.rs
    B["Client offers a table for each configured<br/>chain with an asset and house key"]
    %% Source: ../project/agentbox/agentbox.toml:2091-2112
    C["Agentbox enables two house services<br/>with separate keys, chains and daily caps"]
    %% Source: ../project/agentbox/config/poker/run-citizen.sh:23
    D["Runner chooses chain-specific state path<br/>and executes the baked binary"]
    %% Source: ../project/agentbox/lib/poker-citizen.nix:31
    E["DRIFT: open at website e255b2b<br/>service pin 6064622 at agentbox 59b1aca<br/>differs from website client pin fd31193"]
    %% Source: ../dreamlab-ai-website/.github/workflows/deploy.yml:131
    F["Website consumes KIT_REF independently<br/>equal poker source does not prove all dependencies equal"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

**What it shows:** Configuration has expanded beyond the single DREAM seat described by ADR-2009. The service and client pins name different kit commits again: the website moved to `fd31193` on 2026-11-22 while the house service stays at `6064622`; equal pins would not certify the dependency graph or binary provenance anyway.
**Why it is this way:** ADR-2009 places forum behaviour in the kit and service custody in agentbox. Its exact-commit lockstep wording rests on two separately edited pins; the website's nine repins of 2026-11-21 to 22 moved only its own.
