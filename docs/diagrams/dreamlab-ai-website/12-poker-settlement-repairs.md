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

## For developers

This is the successor to DW-10.1 to DW-10.4, which stay frozen at the revisions they were verified at because their citations span three repositories. It records the kit commit `8a0ca41` (buy-in reservation, persisted hands, idempotent payouts, replay-bound client payment), the agentbox house-seat pin that follows it and the website `KIT_REF` that matched. DW-12.1 and DW-12.3 are frozen too (successors in DW-13), and their kit anchors are shown without line numbers: the kit moved to `9b551c1`, its poker client files went to `nostr-bbs-client-core` (ADR-2036) and the house seat's table, ledger and runner grew by thousands of lines. DW-12.2 and DW-12.4 are re-read at `9b551c1`. DW-10.5 and DW-10.6 are not repaired and remain valid in DW-10. The panels below come from reading source; the native tests they name were not run.

## For the business

The house no longer promises the same chips twice: each hand held against the house is set aside from its bankroll and its daily limit when the hand is accepted. A restart resumes a hand only if it proves itself, and a member's browser pays only what the verified hand and the member's own table choice support. A member's report of a payment starts the grace period once and a repeated report no longer renews it; a malformed 64-character transaction id is still accepted as that first report.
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

## DW-12.2 Acceptance reserves the buy-in against the bankroll and the daily cap

> **Superseded** by ET-15.5 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:1045
    A["sit refuses an overdue debtor or a short member (refusal, table.rs:681)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:641
    B["committed = house hands in play (table.rs:632)<br/>plus payouts the producer has not yet accepted (ledger.rs:272)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:1055
    C["House balance must cover committed plus the new buy-in,<br/>and so must the remaining daily cap (table.rs:1062)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:1128
    D["deal inserts the hand with its buy-in (table.rs:1136),<br/>which is the reservation"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:1646
    E["settle removes the hand and so releases it"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:2101
    F["tick folds a member hand idle past 30 minutes (table.rs:38)<br/>and voids a stuck house turn (table.rs:2126)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:915
    G["DEBT: a 64-character non-hex transaction id passes the length check"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/ledger.rs:320
    H["claim records only the first claim time, so a repeated report<br/>does not renew the grace period (ledger.rs:318-319)"]
    A --> B
    B --> C
    C --> D
    D --> E
    D --> F
    G --> H
    H --> A
```

**What it shows:** The reservation is derived from the hands the house holds, so two buy-ins answered from one chain read cannot claim the same coins, and an abandoned hand releases its share. Hands between members, in pairs or at a group table, reserve nothing because the house moves no funds (table.rs:628-631). The native tests named `concurrent_buy_ins_cannot_overdraw_the_house_bankroll` (table.rs:2461) and `concurrent_buy_ins_cannot_exceed_the_daily_cap` (table.rs:2484) pin both limits, and `a_repeated_claim_does_not_restart_the_grace` (table.rs:4344) pins the claim time.
**Why it is this way:** ADR-2009 funds the house from treasury, so its worst loss in a hand is the buy-in. **Debt:** a non-hex 64-character transaction id still counts as a first payment report (table.rs:915) and so buys one grace period of `claim_grace_secs` (run.rs:91-92) before the chain must show the payment; DW-10.2's renewal of that period by a repeated report no longer happens at this revision, by source reading, and no probe was run.

## DW-12.3 Hands, the book and payouts are saved before anything leaves
> **Superseded** by DW-13.2 at de31aaa (frozen at 389a644).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
    A["on_event hands the message to the table"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
    B["checkpoint saves before run_effects sends"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/state.rs
    C["save writes a private 0600 temporary, syncs it,<br/>renames it and syncs the directory"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
    D["a failed save stops the house"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs
    E["restart: restore resumes a saved hand only if its secret,<br/>seed, seats and replayed actions match"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs
    F["otherwise void reveals the deal to the member<br/>and moves no funds"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
    G["payout: signed transfer is kept and saved<br/>before the POST"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/ledger.rs
    H["a retry resends the same bytes; a new transfer needs chain proof<br/>of coins spent elsewhere or an invalid inclusion"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/ledger.rs
    I["rebuilds are capped at one for rejection and three in all,<br/>then the debt halts"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs
    J["OPEN: the alert for a halted or repeatedly refused payout<br/>is printed to stderr, the only handler found in run.rs"]
    A --> B
    B --> C
    C --> D
    C --> E
    E --> F
    E --> G
    G --> H
    H --> I
    I --> J
```

**What it shows:** Live hands, the ledger and the processed message ids are one saved document, written whole, so a restart sees a hand either in play or settled. An accepted payout stays a debt until the chain shows the payment (the ledger keeps the debt and clears it only when the chain shows the payment). The tests `a_restart_mid_hand_resumes_it_and_no_funds_are_lost_or_counted_twice` and `a_rejected_payout_is_replaced_once_through_the_cap_and_then_the_debt_halts` cover the paths.
**Why it is this way:** ADR-2009's house is a trusted dealer, so a crash must never lose a debt or pay one twice. **Open:** whether an operator sees a halted debt depends on who reads the process's standard error; no other alert path was found.

## DW-12.4 The member's payment is bound to the replay and the table they chose

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:771
    A["sit stores what the member chose for the hand:<br/>opponent, blinds and buy-in (agreed_for, live.rs:313)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/choices.rs:22
    B["choices are kept in localStorage per commitment<br/>for a day and reloaded on open (live.rs:570)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1702
    C["Done reply arrives with settlement, root and opponent"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1816
    D["browser replays the record against its own nonce<br/>(live.rs:1803-1806)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker/src/bind.rs:151
    E["bind_settlement checks opponent, root, blinds and buy-in<br/>against the choice (bind.rs:166-192)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker/src/bind.rs:193
    F["amount and payee come from the replay, and a different<br/>reported settlement is refused (bind.rs:195-212)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1867
    G["no stored choice means no payment"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1895
    H["a payment is refused if the record charges the member<br/>for an action this page never sent (live.rs:1898-1899)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:328
    I["pay_from refuses a house script that is not its key's (live.rs:347-353)<br/>and auto-pay needs a verified hand (live.rs:1959)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/poker/live.rs:1123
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

**What it shows:** The Done message is no longer a payment instruction. Opponent, kind of hand, blinds, buy-in, root, amount and payee are each held to the member's own choice or to the verified replay, a member who lost the stored choice is not asked to pay, and a group hand is bound the same way in finish_group (live.rs:1970), not drawn here. The tests in bind.rs from line 314 (tampered amount, destination, hand kind, stakes) and `a_hand_that_did_not_bind_is_never_paid` (live.rs:2225) cover the refusals.
**Why it is this way:** ADR-2009 delegates the game to the kit, and a wallet transfer is irreversible, so the amount and the payee are derived from what was verified. The protocol keeps `VERSION` at 1 (protocol.rs:70), adds an optional `log_len` to Act (protocol.rs:169) and a Voided reply (protocol.rs:378), and its group fields are additive and defaulted (protocol.rs:460).
