---
id: DW-12
title: Poker settlement repairs — pins, buy-in reservation, recovery and replay-bound payment
area: dreamlab-ai-website
aliases:
  DW-10.4: DW-12.4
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
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, nostr-rust-forum: 3edb99551e66458f3f299dad9d03cf5571e1c661, agentbox: 76ad253ae575d61eb43a2bdefeb163f8247cabb8}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox 76ad253) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

## For developers

This is the successor to DW-10.1 to DW-10.4, which remain in Git history at their original revisions because their citations span three repositories. It records the kit commit `8a0ca41` (buy-in reservation, persisted hands, idempotent payouts, replay-bound client payment), the agentbox house-seat pin that follows it and the website `KIT_REF` that matched. DW-12.1 and DW-12.3 are frozen too (successors in DW-13), and their kit anchors are shown without line numbers: the kit moved to `9b551c1`, its poker client files went to `nostr-bbs-client-core` (ADR-2036) and the house seat's table, ledger and runner grew by thousands of lines. DW-12.2 and DW-12.4 are re-read at `9b551c1`. DW-10.5 and DW-10.6 are not repaired and remain valid in DW-10. The panels below come from reading source; the native tests they name were not run.

## For the business

The house no longer promises the same chips twice: each hand held against the house is set aside from its bankroll and its daily limit when the hand is accepted. A restart resumes a hand only if it proves itself, and a member's browser pays only what the verified hand and the member's own table choice support. A member's report of a payment starts the grace period once and a repeated report no longer renews it; a malformed 64-character transaction id is still accepted as that first report.
## DW-12.4 The member's payment is bound to the replay and the table they chose

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:903
    A["sit stores what the member chose for the hand:<br/>opponent, blinds and buy-in (agreed_for, live.rs:382)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/choices.rs:22
    B["choices are kept in localStorage per commitment<br/>for a day and reloaded on open (live.rs:639)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1876
    C["Done reply arrives with settlement, root and opponent"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1992
    D["browser replays the record against its own nonce<br/>(live.rs:1979-1982)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker/src/bind.rs:151
    E["bind_settlement checks opponent, root, blinds and buy-in<br/>against the choice (bind.rs:166-192)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker/src/bind.rs:193
    F["amount and payee come from the replay, and a different<br/>reported settlement is refused (bind.rs:195-212)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:2043
    G["no stored choice means no payment"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:2071
    H["a payment is refused if the record charges the member<br/>for an action this page never sent (live.rs:2074-2075)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:397
    I["pay_from refuses a house script that is not its key's (live.rs:416-422)<br/>and auto-pay needs a verified hand (live.rs:2135)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1255
    J["wallet checks for an existing payment for the root<br/>before it sends another"]
    A --> B
    A --> E
    C --> D
    D --> E
    E --> F
    D --> G
    F --> H
    H --> I
    I --> J
```

**What it shows:** The Done message is no longer a payment instruction. Opponent, kind of hand, blinds, buy-in, root, amount and payee are each held to the member's own choice or to the verified replay, a member who lost the stored choice is not asked to pay, and a group hand is bound the same way in finish_group (live.rs:1970), not drawn here. The tests in bind.rs from line 314 (tampered amount, destination, hand kind, stakes) and `a_hand_that_did_not_bind_is_never_paid` (live.rs:2225) cover the refusals. **Why it is this way:** ADR-2009 delegates the game to the kit, and a wallet transfer is irreversible, so the amount and the payee are derived from what was verified. The protocol keeps `VERSION` at 1 (protocol.rs:70), adds an optional `log_len` to Act (protocol.rs:169) and a Voided reply (protocol.rs:378), and its group fields are additive and defaulted (protocol.rs:460).
