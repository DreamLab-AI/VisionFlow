---
id: DW-12
title: Poker settlement repairs — pins, buy-in reservation, recovery and replay-bound payment
area: dreamlab-ai-website
governing:
  - ../dreamlab-ai-website/docs/adr/ADR-2009-dream-poker-table-house-seat.md
  - ../nostr-rust-forum/docs/adr/ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md
adrs: [ADR-2009, nostr-rust-forum:ADR-2020]
sources:
  - ../dreamlab-ai-website/forum-config/dreamlab.toml
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../dreamlab-ai-website/.github/workflows/rust-ci.yml
  - ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md
  - ../project/agentbox/lib/poker-citizen.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/config/poker/run-citizen.sh
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/ledger.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/state.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker/src/bind.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker/src/protocol.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/choices.rs
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, agentbox: 76ad253ae575d61eb43a2bdefeb163f8247cabb8}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 76ad253) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## DW-12.1 The house seat and the website build the same kit commit
> **Superseded** by DW-13.1 at 5dc4c64 (frozen at 389a644).

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/forum-config/dreamlab.toml:320
    A["Website names a house identity<br/>for each sidestr chain"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/mod.rs
    B["Client offers a table for each chain<br/>with an asset and a house key"]
    %% Source: ../project/agentbox/agentbox.toml:2091
    C["Agentbox enables the DREAM seat and a BLAKES7 seat<br/>(agentbox.toml:2104) with their own keys and caps"]
    %% Source: ../project/agentbox/config/poker/run-citizen.sh:24
    D["Runner picks the chain and per-chain state files<br/>then executes the baked binary (run-citizen.sh:61)"]
    %% Source: ../project/agentbox/lib/poker-citizen.nix:31
    E["Seat is built from forum commit 8a0ca41<br/>nix comment: must equal the website KIT_REF (nix:30)"]
    %% Source: ../dreamlab-ai-website/.github/workflows/deploy.yml:131
    F["Website KIT_REF is 8a0ca41 at deploy.yml:131,<br/>workers-deploy.yml:45 and rust-ci.yml:20"]
    %% Source: ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md:30
    G["CANONICAL_KIT_SHA records the same commit"]
    %% Source: ../project/agentbox/lib/poker-citizen.nix:15
    H["DEBT: agreement is a rule in a comment,<br/>no script in either repository compares the two pins"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    E --> H
```

**What it shows:** The house service and the website client now name the same kit commit, so both speak the same poker protocol. The earlier DRIFT between the service pin and the client pin is gone; the unchanged exposure is that nothing but a comment enforces it. Equal pins do not certify the dependency graph either.
**Why it is this way:** ADR-2009 puts game behaviour in the kit and service custody in agentbox. The website's pin-parity gate covers the workflow sites and the compatibility record (DW-05.10) and does not read agentbox.
