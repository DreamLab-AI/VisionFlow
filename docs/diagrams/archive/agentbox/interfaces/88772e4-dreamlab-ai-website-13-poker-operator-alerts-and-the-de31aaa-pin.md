---
id: DW-13
title: Poker operator alerts and the de31aaa pin — house seat and website pins, alert DMs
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
  - ../dreamlab-ai-website/docs/adr/ADR-2009-dream-poker-table-house-seat.md
  - ../dreamlab-ai-website/docs/IDENTITY-zones.md
  - ../dreamlab-ai-website/scripts/lib/pin-parity.mjs
  - ../project/agentbox/lib/poker-citizen.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/flake.nix
  - ../project/agentbox/config/poker/run-citizen.sh
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/alert.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/ledger.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/state.rs
  - ../nostr-rust-forum/crates/nostr-bbs-poker/src/protocol.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/mod.rs
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, agentbox: ca07b59603137ca76159634cf664a622c34ab9ec}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox ca07b59) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## DW-13.1 The website and the house seat name different kit commits again

> **Superseded** by DW-13.3 at 4673039 (frozen at 5dc4c64).

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/forum-config/dreamlab.toml:320
    A["Website names a house identity<br/>for each sidestr chain"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/mod.rs
    B["Client offers a table for each chain<br/>with an asset and a house key"]
    %% Source: ../dreamlab-ai-website/.github/workflows/deploy.yml:131
    C["Website KIT_REF is de31aaa at deploy.yml:131,<br/>workers-deploy.yml:45 and rust-ci.yml:20"]
    %% Source: ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md:30
    D["CANONICAL_KIT_SHA records the same commit"]
    %% Source: ../project/agentbox/agentbox.toml:2091
    E["Agentbox enables the DREAM seat and a BLAKES7 seat<br/>(agentbox.toml:2105)"]
    %% Source: ../project/agentbox/config/poker/run-citizen.sh:63
    F["Runner executes the baked binary with key, relay,<br/>producer and state (run-citizen.sh:64-67)"]
    %% Source: ../project/agentbox/lib/poker-citizen.nix:33
    G["Seat is built from forum commit c8b8c4e"]
    %% Source: ../project/agentbox/lib/poker-citizen.nix:32
    H["DRIFT: the nix comment says the rev must equal the website KIT_REF,<br/>and it does not - c8b8c4e against de31aaa"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker/src/protocol.rs
    I["Protocol VERSION 1 on both sides; no poker crate or client poker file<br/>differs between c8b8c4e and de31aaa"]
    %% Source: ../project/agentbox/lib/poker-citizen.nix:15
    J["DEBT: agreement is a rule in a comment,<br/>no script in either repository compares the two pins"]
    A --> B
    B --> C
    C --> D
    E --> F
    F --> G
    G --> H
    C --> H
    H --> I
    H --> J
```

**What it shows:** The website moved to kit `de31aaa` while the agentbox house seat stayed at `c8b8c4e`, so the DRIFT that DW-12.1 recorded as gone had reopened. The two commits carry the same poker code (checked with `git diff --stat c8b8c4e de31aaa` over the poker crates and the client's poker module, empty), so the exposure was the unenforced rule, not a protocol mismatch.
**Why it is this way:** ADR-2009 puts game behaviour in the kit and service custody in agentbox; the website's pin-parity gate covers its own workflow sites and record (DW-05.11) and does not read agentbox. **Debt:** unchanged from DW-12.1, nothing but a comment tied the two pins.

## DW-13.3 The website pins 9b551c1 and its own records still place the house seat in the agentbox

> **Superseded** by ET-15.5 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/forum-config/dreamlab.toml:325
    A["Website names a house identity<br/>for each sidestr chain"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/mod.rs:314
    B["Client offers a table for each chain<br/>with an asset and a house key"]
    %% Source: ../dreamlab-ai-website/.github/workflows/deploy.yml:139
    C["Website KIT_REF is 9b551c1 at deploy.yml:139,<br/>workers-deploy.yml:42 and rust-ci.yml:20"]
    %% Source: ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md:30
    D["CANONICAL_KIT_SHA records the same commit"]
    %% Source: ../dreamlab-ai-website/scripts/lib/pin-parity.mjs:10
    E["DEBT: the pin-parity gate ties the three KIT_REF sites to the record<br/>(pin-parity.mjs:11-12) and reads no house seat build"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker/src/protocol.rs:460
    F["Protocol VERSION 1 (protocol.rs:70): the group fields added since c8b8c4e<br/>are additive and defaulted, an old offer still parses"]
    %% Source: ../dreamlab-ai-website/forum-config/dreamlab.toml:333
    G["Website turns on group tables, practice and money (dreamlab.toml:334-335),<br/>and money tables show only while the DREAM house offers group_max"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:103
    H["The house offers group_max only when started with --group-max-seats (run.rs:103),<br/>so a house seat built before kit 22d987c keeps money tables heads-up (mod.rs:265)"]
    %% Source: ../dreamlab-ai-website/forum-config/dreamlab.toml:306
    I["Website records say the house seat runs in the agentbox<br/>(dreamlab.toml:306 and :436, ADR-2009:36, IDENTITY-zones.md:112)"]
    %% Source: ../dreamlab-ai-website/docs/adr/ADR-2009-dream-poker-table-house-seat.md:62
    J["DOC-DRIFT: ADR-2009 Verification names KIT_REF 2ef7ead,<br/>all three workflow sites hold 9b551c1"]
    %% Source: ../project/agentbox/lib/poker-citizen.nix:33
    K["OPEN: the agentbox has been replaced by Stratum. Its last reading here,<br/>c8b8c4e at agentbox ca07b59 (poker-citizen.nix:33), is not the present state"]
    A --> B
    B --> C
    C --> D
    D --> E
    F --> G
    G --> H
    C --> J
    I --> K
    H --> K
```

**What it shows:** The three workflow sites and the compatibility record agree on kit `9b551c1`, which the website's own gate enforces, and which carries the group tables the website's overlay now opts into. The house seat's own build is outside every record the website holds: its docs, comments and ADR-2009 all say agentbox, and the dreamlab-stratum repository's providers/forum-games lists house seats as optional operator services that nothing starts by default (EXTERNAL: read there, not at a revision pinned here).
**Why it is this way:** ADR-2009 puts game behaviour in the kit and service custody with the operator. **Open:** where the house seat runs at this revision, and whether its kit commit includes the group-table offer, is not established by any source in this topic; the website's compatibility record states a six-member hand was dealt against a house seat at kit `22d987c` (kit-compatibility-record.md:26), which is a past claim, not a present one. **Debt:** unchanged in kind from DW-12.1, no script compares the website pin with a house seat build.
