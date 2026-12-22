# Nostr Event-Kind Registry (cross-mesh, canonical)

| Field | Value |
|-------|-------|
| Status | Canonical index (Accepted, 2026-07-03) |
| Owner | **VisionFlow `docs/protocol/`** — this file is the single cross-mesh index of record |
| Scope | Every Nostr `kind` emitted, accepted, or federated by a DreamLab mesh substrate (VisionClaw, nostr-rust-forum, solid-pod-rs, Stratum; Agentbox rows are history), and the externally owned kinds they consume (sidestr, solidpayorg teller; §2.5) |
| Source-of-record | The originating ADR/PRD owns each range's *semantics*; this registry owns the *allocation table* and flags collisions/gaps. It does not redefine any range. |

> **History note (December 2026).** Stratum replaced Agentbox as the estate's agent runtime, and the Agentbox repository is private ([ADR-2026](../adr/ADR-2026-agentbox-to-stratum.md), proposed, not ratified). Every statement here about Agentbox describes the retired runtime. It does not describe Stratum, and no Stratum equivalent is implied.
>
> Stratum emits and accepts kind 27235 (HTTP auth) and kind 1059 (federation gift wrap). It has no producer or consumer for kinds 31400 to 31405 or the 38000 to 38499 band. Rows that name only Agentbox are reserved allocations with no running emitter.

## 1. Why this exists

Before this file the event-kind allocation was unowned and drifting: agentbox
federates a marketplace range (38300-38304) that the forum relay's mesh
allow-list does not carry, and no single document listed which substrate owns
which range. F4 assigns ownership of the *allocation table* to
`VisionFlow/docs/protocol/` (this file). Range semantics stay with the
originating ADR/PRD cited in the table.

## 2. Allocation table

Legend — **Fed?**: is the kind in the forum relay's cross-mesh federation
allow-list (`nostr-rust-forum/.../wrangler.toml` `MESH_FEDERATED_KINDS`)?

### 2.1 Base / non-addressable kinds

| Kind | Name | Substrate / owner | Spec | Fed? |
|------|------|-------------------|------|------|
| 0 | Metadata (profile) | all | NIP-01 | no |
| 1 | Short text note | all | NIP-01 | **yes** |
| 3 | Contacts | all | NIP-01 | no |
| 1059 | Gift wrap (sealed DM, session mirror) | all | NIP-59 | **yes** |
| 3500 | sidestr chain document (regular, immutable); content the document, its **event id is the chain's hash** | **external (sidestr)** | sidestr/spec 0.0.5 §3, App. A | no |
| 3700 | Web Ledgers teller request (`join`, `withdraw`, `transfer`), signed by the account's key | **external (solidpayorg teller)** | solidpayorg/teller `lib/teller.mjs` `REQUEST_KIND` | no |
| 9000-9020 | Group moderation actions | nostr-rust-forum | NIP-29 | no |
| 23500 | sidestr transaction (ephemeral); content the hex, tag `chain` = alias; any key | **external (sidestr)** | sidestr/spec 0.0.5 §11, App. A | no |
| 23501 | sidestr faucet request (ephemeral); content an address; testnet only | **external (sidestr)** | sidestr/spec 0.0.5 §11, App. A | no |
| 23503 | sidestr parent transaction to broadcast (ephemeral); content the hex; the producer's parent node judges it | **external (sidestr)** | sidestr/spec 0.0.4+ §11, App. A | no |
| 23510-23514 | sidestr level-2 signing round (ephemeral): block proposal, partial signature, peg-out PSBT, co-signed PSBT, sealed block | **external (sidestr)** | sidestr/spec 0.0.5 §9.1, App. A | no |
| 27235 | HTTP Auth token | forum, VisionClaw, solid-pod-rs, Stratum | NIP-98 | no (auth, not federated) |

The forum's code also defines kinds 1014, 20779, 20780, 21453, 27236, 27237, 27238, 30301 and 30302 (zone encryption, poker, and the kanban board). They are not in these tables yet.

### 2.2 Addressable / parameterized-replaceable (30000-39999, NIP-33)

| Kind | Name | Substrate / owner | Spec | Fed? |
|------|------|-------------------|------|------|
| 30001 | Generic list | all | NIP-51 | **yes** |
| 30033 | did:nostr mesh federated-broadcast anchor (DIDNostrMesh) | nostr-rust-forum `nostr-bbs-mesh` | ADR-074 §D2 | no (mesh transport is scaffold; see FREEZE/T5) |
| 30050 | App-defined addressable data (mesh allow-listed; no dedicated in-tree handler) | forum mesh config | — | **yes** |
| 30078 | Application-specific data | agentbox, all | NIP-78 | **yes** |
| 30333 | Web Ledgers teller ledger; `d` = the ledger hash (sha256 of the genesis's JCS), `t` = `webledgers`; replaced by the operator as balances move | **external (solidpayorg teller)** | solidpayorg/teller `lib/teller.mjs` `LEDGER_KIND` | no |
| 30840 | Mobile-bridge SessionEnd digest | agentbox `nostr-pod-bridge` | sovereign_mesh mobile_bridge | no |
| 30841 | Mobile-bridge companion (reserved) | agentbox | sovereign_mesh mobile_bridge | no |
| 30910 | Moderation: ban | nostr-rust-forum | PRD-009 moderation | **yes** |
| 30911 | Moderation: mute | nostr-rust-forum | PRD-009 moderation | no |
| 30912-30916 | Moderation: mute-variant / unban (30915) / unmute (30916) | nostr-rust-forum | PRD-009 moderation | no |
| 31400 | ACSP PanelDefinition | VisionClaw `acsp`, forum, agentbox (history) | ADR-110 | **yes** |
| 31401 | ACSP PanelState | VisionClaw, forum, agentbox (history) | ADR-110 | **yes** |
| 31402 | ACSP ActionRequest | VisionClaw, forum, agentbox (history) | ADR-110 | **yes** |
| 31403 | ACSP ActionResponse (human decision); on the December 2026 review branch VisionClaw only forwards the person's own signed event | forum, VisionClaw, agentbox (history) | ADR-110 | **yes** |
| 31404 | ACSP PanelUpdate | VisionClaw, forum, agentbox (history) | ADR-110 | **yes** |
| 31405 | ACSP PanelRetired | VisionClaw, forum, agentbox (history) | ADR-110 | **yes** |
| 31922 | Date-based calendar event | nostr-rust-forum | NIP-52 | no |
| 31923 | Time-based calendar event | nostr-rust-forum | NIP-52 | no |
| 31925 | Calendar RSVP | nostr-rust-forum | NIP-52 | no |
| 33333 | sidestr chain tip, NIP-333 shape; `d` and `n` = chain alias, **`e` = the chain event (3500)**, `t` = `sidestr`, `tip`, `u`, `peg` | **external (sidestr)** | sidestr/spec 0.0.5 §11, App. A | no |
| 33500 | sidestr rule document; `d` = chain alias : activation height | **external (sidestr)** | sidestr/spec 0.0.5 §8, App. A | no |
| 33501 | sidestr genesis document (**legacy**: chains made before 0.0.5 only; from 0.0.5 the genesis travels inside the 3500 event) | **external (sidestr)** | sidestr/spec 0.0.5 §5, App. A | no |
| 33502 | sidestr peg record, `d` = parent txid : vout; **dual-schema**: the desk proposal's pledge uses the same kind, and a decoder returns peg record, pledge or ambiguous rather than guessing | **external (sidestr)** | sidestr/spec 0.0.5 §7, App. A; `proposals/desk.md` | no |
| 38000-38099 | Agent-intent (inbound agent-action request) | agentbox | PRD-004 | **yes** (38000) |
| 38100-38199 | Agent-response (outbound response) | agentbox | PRD-004 | **yes** (38100) |
| 38200 | Agent job cost estimate | agentbox `nostr-bridge` | agentbox payments | no |
| 38201 | Agent job receipt / settlement | agentbox `nostr-bridge` | agentbox payments | no |
| 38300 | LLM marketplace: capability advertisement | agentbox `llm-marketplace` | ADR-021 | **no (gap — see §3)** |
| 38301 | LLM marketplace: capability request | agentbox | ADR-021 | **no (gap)** |
| 38302 | LLM marketplace: grant | agentbox | ADR-021 | **no (gap)** |
| 38303 | LLM marketplace: deny | agentbox | ADR-021 | **no (gap)** |
| 38304 | LLM marketplace: usage receipt | agentbox | ADR-021 | **no (gap)** |
| 38305 | LLM marketplace: reserved | agentbox | ADR-021 | no |
| 38410-38415 | Colloquy knowledge units (KnowledgeUnit, Confirmation, Flag, Supersession, Graduation, ToolGapSignal) | agentbox, nostr-rust-forum | agentbox ADR-2085, moved here by agentbox ADR-2105 | no (deliberate) |
| 38420 | sidestr account binding (PROPOSED) | agentbox | agentbox ADR-2098, ADR-2101, moved here by ADR-2105 | no |
| 38421-38425 | Settlement domain events: PegOutDefaulted, ChildChainOpened, ChildChainClosing, ChainTombstoned, SettlementRecorded (PROPOSED) | agentbox | agentbox DDD-022, ADR-2098, moved here by ADR-2105 | no |
| 39000 | Group metadata (relay-signed) | nostr-rust-forum | NIP-29 | no |
| 39001 | Group admins list (relay-signed) | nostr-rust-forum | NIP-29 | no |
| 39002 | Group members list (relay-signed) | nostr-rust-forum | NIP-29 | no |

### 2.3 Reserved band conventions (agentbox custom, PRD-004 / ADR-021)

| Band | Purpose |
|------|---------|
| 38000-38099 | Agent-intent (inbound) |
| 38100-38199 | Agent-response (outbound) |
| 38200-38299 | Agent job/payment (estimate/settlement) |
| 38300-38399 | LLM resource marketplace (ADR-021) |
| 38400-38499 | agentbox learning and settlement: colloquy 38410-38415, sidestr binding and settlement events 38420-38425 (agentbox ADR-2105) |

Band reservations count even when most of the band is unspent. agentbox ADR-2105
moved colloquy out of 38100-38105 and the settlement pack out of 38110-38115
because 38100-38199 is the agent-response reservation entire; it did not take
38202-38299 either, because the payment row above reserves that hundred. Every
allocation cites the row it occupies.

### 2.4 Governance tags and receipt stages on kinds 31400–31405 (ADR-2011, PRD-augmentation-conditions)

Kinds are unchanged; new data rides NIP-33 tags and `outcome_detail`. Schema owner: `nostr-bbs-core` (1.0.0-beta.24 in the tree at 21 December 2026, beta.23 released).

| Tag / field | Carried on | Values | Owner |
|---|---|---|---|
| `tp-verifiability` | 31400 (panel default), 31402 (tighten only) | `inspectable` \| `partial` \| `opaque` | nostr-bbs-core |
| `tp-reversibility` | 31400, 31402 | `reversible` \| `compensable` \| `irreversible` | nostr-bbs-core |
| `tp-stakes` | 31400, 31402 | `bounded` \| `significant` \| `critical` | nostr-bbs-core |
| `calibration-sample-rate` | 31400 | decimal 0–1, default 0.1 | nostr-bbs-core |
| `max-pending-hours` | 31400 | integer, default 72 | nostr-bbs-core |
| `probe-agent` | 31400 | hex pubkey | nostr-bbs-core |
| `probe` | 31402 | sha256 hex; hidden by the relay until the 31403 exists | nostr-bbs-core |
| `Delegate { to }` | 31403 `outcome_detail` | hex pubkey; admits that pubkey's 31403 for that case only | nostr-bbs-core |

Receipt ladder (relay `governance_receipts`): `signed → relay-accepted → projection-committed → consumer-received → applied | not-applied | applied-manually`; side receipts `escalated-on-age`, `expired`. Application stages are posted by the mutation owner to `POST /api/governance/receipts/{response_event_id}/application` (auth worker, NIP-98). `system:whelk-gate` is a reserved non-DID actor for reasoner outcomes and is never counted as a human reviewer.

### 2.5 External kinds: sidestr and the solidpayorg teller

Every row marked **external** above is owned upstream and mirrored here so that
the allocation table stays complete; this registry does not define, extend or
renumber any of them. Sources, pinned:

- **sidestr** — `sidestr/spec` draft 0.0.5 at `e8deb63` (2026-10-01), Appendix A.
  Upstream states that field names, kinds and document shapes are provisional.
  Kind 3500 is new in 0.0.5: the chain document is a regular event whose id is
  the chain's hash, and 33333 points at it with an `e` tag. Kind 33501 is read
  only for chains made before 0.0.5, which keep their documents, long parent ids
  and aliases until their signer publishes the 3500 event; the estate's existing
  chains, chain ids and published events do not move.
- **teller** — `solidpayorg/teller` at `7c00cea`, `lib/teller.mjs:8-9`: 30333 is
  the Web Ledger the operator publishes and replaces, 3700 a request signed by
  the account's `did:nostr` key.

**Collision check (2026-10-02).** None of 3500, 3700, 23500, 23501, 23503,
23510-23514, 30333, 33333 or 33500-33502 coincides with any other row in this
table, and none falls in an estate-reserved band (38000-38499, §2.3). In
particular none touches **38420** or 38421-38425, and no new kind is allocated in
38400-38499 by mirroring them. None is in the forum's `MESH_FEDERATED_KINDS`, so
every **Fed?** cell is "no"; federating any of them is the same owner decision
as §3.

### 2.6 Routing: rules that ride these kinds

Some estate rules are carried by existing kinds and transactions rather than by
a kind of their own. They are listed here so a reader of the allocation table
lands on the record that implements them.

| Rule | Definition (upstream, pinned) | Carriers |
|------|-------------------------------|----------|
| Anchoring: blocktrail marks on `sidestr:gitmark` | Blocktrails Core with the gitmark profile: the state is the commit as text, `TapTweak(x(P) \|\| sha256(utf8(commit)))` added to the full point, never its even-y lift; every TXO carries a commit and the base key is never an output (`blocktrails/spec` `ef54a08` + `282b096`, `blocktrails/git-mark` `b852d7d`). A trail is verified as `blocktrails/verify` `043e7af` verifies it: every mark's output key recomputed from `pubkeyBase` and the states, then compared with the output on chain | agentbox ADR-2099 D5; VisionClaw ADR-2111 D2 |

## 3. Known federation gap (unresolved — owner decision required)

agentbox's per-node relay `allowed_kinds` (`agentbox.toml`) accepts and emits
**38200, 38201, 38300-38305**, but the forum relay's cross-mesh allow-list
(`MESH_FEDERATED_KINDS` in `nostr-bbs-relay-worker/wrangler.toml`) currently
ends at **38100**:

```
MESH_FEDERATED_KINDS = "1,1059,30001,30050,30078,30910,31400,31401,31402,31403,31404,31405,38000,38100"
```

Consequence: an agentbox node can *locally* accept a kind-38300 LLM-capability
advertisement, but the forum mesh will not federate it to peer relays — the
marketplace is single-node-only across the mesh.

Raising the ceiling (adding `38200,38201,38300,38301,38302,38303,38304,38305`
to `MESH_FEDERATED_KINDS`) is a one-line config change, but it widens the set
of event kinds that cross relay boundaries and therefore the federation attack
surface (DoS / spam / cross-node resource-negotiation trust). That is a
**deployment policy decision for the mesh owner**, not a mechanical closeout
edit, and is deliberately left open here. When the owner decides, update both
`MESH_FEDERATED_KINDS` and the **Fed?** column above in the same change.

## 4. References

- agentbox ADR-009 (embedded Nostr relay, `allowed_kinds`), ADR-021 (LLM
  resource marketplace kinds), PRD-004 (external-agent messaging bands)
- VisionClaw ADR-110 (Agent Control Surface Protocol, kinds 31400-31405),
  ADR-074 §D2 (did:nostr / DIDNostrMesh kind-30033)
- nostr-rust-forum: NIP-29 groups, NIP-52 calendar, PRD-009 moderation
- NIP-01, NIP-33, NIP-51, NIP-59, NIP-78, NIP-98
- sidestr/spec 0.0.5 (`e8deb63`) Appendix A; solidpayorg/teller `7c00cea`;
  blocktrails/spec `ef54a08` + `282b096`, blocktrails/verify `043e7af`,
  blocktrails/git-mark `b852d7d` (§2.5, §2.6)
- VisionFlow ADR-2012 D4 and D7 (this registry's sidestr and teller rows)
