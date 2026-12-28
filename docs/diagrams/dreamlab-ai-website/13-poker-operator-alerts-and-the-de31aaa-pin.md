---
id: DW-13
title: Poker operator alerts and the de31aaa pin — house seat and website pins, alert DMs
area: dreamlab-ai-website
aliases:
  DW-12.3: DW-13.2
  DW-10.3: DW-13.2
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
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox ca07b59) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

## For developers

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** Refusal alerts still fire at positive multiples of the threshold. The table now tests that interval with is_multiple_of.<br/>Successor to DW-12.1 and DW-12.3, which remain in Git history at their original revisions. DW-13.1 is now frozen too and DW-13.3 holds the pin state at website `4673039` and kit `9b551c1`. DW-13.2 is re-read at `9b551c1`: the alert path (kit `c8b8c4e`, a rate-limited gift-wrapped DM to an operator) and the save-before-send path are unchanged in behaviour; the group no-limit tables of ADR-2041 and ADR-2042 (house seat in kit `22d987c`) grew the house seat's table, ledger and runner by thousands of lines around them. Kit anchors in the frozen DW-13.1 are shown without line numbers: the kit moved, and its poker client files went to `nostr-bbs-client-core` in ADR-2036 (`4e14871`). The agentbox pin stays read at `ca07b59`, the last revision of that repository this topic read; no native test was run.

## For the business

When the house cannot settle a payout by itself (a debt halted after repeated rebuilds, or the block producer refusing the same payout again and again) the house seat can message an operator directly on the forum, at most once per debt and cause every six hours. Whether that message is switched on depends on a setting in the service's own deployment: the last agentbox reading had the operator key commented out. The agentbox has since been replaced by Stratum, and no source in this topic says where the house seat runs now or which kit commit it was built from. The website itself now builds the kit commit `9b551c1`.

## DW-13.2 Hands and payouts are saved before anything leaves, and alerts can reach an operator by DM

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:688
    A["on_event hands the message to the table"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:697
    B["checkpoint saves before run_effects sends (run.rs:698)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/state.rs:263
    C["save writes a private 0600 temporary, syncs it,<br/>renames it and syncs the directory (state.rs:277-290)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:355
    D["a failed save stops the house"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:301
    E["restart: restore resumes a saved hand, heads-up or group,<br/>only if its secret, seed, seats and replayed actions match (table.rs:458-543)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:363
    F["otherwise void reveals the deal to the member<br/>and moves no funds (table.rs:328)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:561
    G["payout: signed transfer is kept and saved (run.rs:561-564)<br/>before the POST (run.rs:565)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/ledger.rs:457
    H["rebuilds are capped at one for rejection and three in all,<br/>then the debt halts (ledger.rs:103, :105)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/table.rs:1947
    I["replace_payout raises Alert with cause Halted<br/>house_pay_refused raises Refused every 5th refusal (table.rs:1983, ledger.rs:107)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:236
    J["startup: one Summary alert listing halted debts<br/>queued for the first connection (run.rs:296-297)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:646
    K["run_effects always prints ALERT to stderr"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/alert.rs:138
    L["Alerter.route: none without a key, none if this debt and cause<br/>went out in the last 6 h (alert.rs:20, :143), none past 20 per window (alert.rs:23)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:649
    M["a due Dm goes to the front of the effect queue"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/run.rs:455
    N["send_dm gift-wraps from the house key and publishes on the forum relay (run.rs:463)"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-poker-citizen/src/alert.rs:146
    O["DEBT: route marks the alert sent before the DM is wrapped or published,<br/>and a failure is only logged (run.rs:459, :464), so it is not retried inside the window"]
    %% Source: ../project/agentbox/agentbox.toml:2098
    P["OPEN: at agentbox ca07b59 alert_pubkey is commented out for the DREAM seat, so the flake<br/>projects no POKER_CITIZEN_ALERT_PUBKEY (flake.nix:473) and alerts stay on stderr (run.rs:292)"]
    A --> B
    B --> C
    C --> D
    C --> E
    E --> F
    B --> G
    G --> H
    H --> I
    I --> K
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    L --> P
```

**What it shows:** Live hands, the ledger and the processed message ids are one saved document, written whole before anything the step produced is sent, so a restart sees a hand either in play or settled. An alert carries its debt and cause (alert.rs:50), the runner still logs it, and with an operator key set it also sends one gift-wrapped NIP-17 DM per debt and cause per six-hour window. The DM recipient must be admitted by the relay's gift-wrap gate (run.rs:93), and the dedupe map is in memory only (alert.rs:100), so a restart can repeat an alert inside the window. **Why it is this way:** ADR-2009's house is a trusted dealer whose halted debts need a human, so kit `c8b8c4e` closed DW-12.3's OPEN by giving alerts a destination beyond stderr. **Open:** the key belongs to the service's deployment, which this topic last read in the agentbox at `ca07b59` with it unset; the agentbox has been replaced by Stratum, so whether an operator sees a halted debt today is not established by any source here.
