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
verified_commit: {dreamlab-ai-website: 2ddf2e7598da3d07675cb5fbed74c4c92453e4ba, nostr-rust-forum: 3edb99551e66458f3f299dad9d03cf5571e1c661, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

## For developers

Follow the website overlay into the consumed kit's house state machine and browser settlement path. The associated estate review separates native counterexamples, mocked script results, source-only findings and process observations. DW-10.1 to DW-10.4 are frozen and superseded by DW-12 (their citations span three repositories, so DW-10 keeps its agentbox stamp and reads their website anchors at `e255b2b`). Their kit anchors are shown without line numbers: they were read at `4a73a7a`, and at `9b551c1` the poker client files live in `nostr-bbs-client-core` (ADR-2036) and the house seat's table, ledger and runner have grown by thousands of lines. DW-10.5 and DW-10.6 are live, re-read at website `4673039` and kit `9b551c1`: `poker_schedule.rs` and the invitation flow are unchanged in behaviour, and the probe scripts changed only in how the live-hand probe sits and in the relay URL they import.

## For the business

Members have practice chips and two configured asset tables, with the house acting as a trusted dealer. A completed hand, an accepted transfer and a recoverable record are separate outcomes. The current receipts and recovery behaviour leave gaps between them.
## DW-10.5 Scheduling and invitation delivery are separate

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/table.rs:175
    A["Schedule button requires client is_admin<br/>rather than an explicit moderator predicate"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/poker_schedule.rs:162
    B["Create calendar event with poker hashtag,<br/>chain tag and invited participant keys"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay.rs:1258
    C["Register event ACK callback<br/>then queue publication"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/poker_schedule.rs:200
    D["Immediately start individual invitation DMs<br/>without awaiting event acceptance"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/poker_schedule.rs:203
    E["DEBT: count synchronous DM acceptance<br/>as invitations sent, then close modal"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/dm/mod.rs:577
    F["DM submission first updates local state<br/>before its asynchronous encrypted delivery"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

**What it shows:** Queued work can be labelled sent before the calendar event or invitation is accepted. These are source findings; no live invitation was sent.
**Why it is this way:** ADR-2009 reuses NIP-52 events and NIP-17 invitations. Reuse supplies the transports but does not make their acknowledgements atomic.

## DW-10.6 Operational probes can certify too much

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/scripts/seed/provision-poker-citizen.mjs:67
    A["Profile provisioner sends AUTH<br/>then delays kind-0 publication"]
    %% Source: ../dreamlab-ai-website/scripts/seed/provision-poker-citizen.mjs:68
    B["DEBT: first OK resolves the run<br/>without matching the kind-0 event ID"]
    %% Source: ../dreamlab-ai-website/scripts/seed/provision-poker-citizen.mjs:72
    C["DEBT: rejected publication still resolves<br/>instead of returning a failed exit status"]
    %% Source: ../dreamlab-ai-website/scripts/seed/test-poker-citizen.mjs:96
    D["Live-hand probe sits on the newest offer and remembers its commitment<br/>but the Done check does not compare against it"]
    %% Source: ../dreamlab-ai-website/scripts/seed/test-poker-citizen.mjs:116
    E["Checks self-consistent secret, seed and nonce<br/>without engine replay or settlement confirmation"]
    %% Source: ../dreamlab-ai-website/scripts/seed/test-poker-citizen.mjs:87
    F["DEBT: next Offer prints played and settled<br/>even when the member still owes the transfer"]
    A --> B
    B --> C
    D --> E
    E --> F
```

**What it shows:** Mocked execution reproduces early profile success, a zero exit on rejection, and a hand-probe pass with a substituted commitment and no transfer. All keys and transport responses in these tests were synthetic.
**Why it is this way:** ADR-2009 lists operational probes as verification. A useful receipt must state precisely whether it proved authentication, publication, a completed game, verification or settlement.
