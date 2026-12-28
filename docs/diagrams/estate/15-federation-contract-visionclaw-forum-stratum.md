---
id: ES-15
title: Cross-repo contract now — VisionClaw identifiers, the vendored Agentbox kind policy, forum governance kinds, and where settlement went
area: estate
aliases:
  ES-03.12: ES-15.5
  ES-03.11: ES-15.5
  ES-03.10: ES-15.4
  ES-03.9: ES-15.4
  ES-03.8: ES-15.4
  ES-03.7: ES-15.4
  ES-03.6: ES-15.3
  ES-03.5: ES-15.2
  ES-03.4: ES-15.2
  ES-03.3: ES-15.4
  ES-03.2: ES-15.1
governing:
  - ../project/docs/IDENTIFIER-taxonomy.md
  - ../project/docs/PROTOCOL-registry.md
adrs: [visionclaw:ADR-2023, visionclaw:ADR-2025, visionclaw:ADR-2111, visionflow:ADR-2012, nostr-rust-forum:ADR-2012]
sources:
  - ../project/src/uri/mod.rs
  - ../project/src/uri/federation-kinds.json
  - ../project/crates/visionclaw-domain/src/uri.rs
  - ../project/crates/visionclaw-adapters/src/provenance_writer.rs
  - ../project/src/agent_events/provenance.rs
  - ../project/src/services/acsp/events.rs
  - ../project/docs/IDENTIFIER-taxonomy.md
  - ../project/docs/adr/ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md
  - ../stratum/crates/stratum-federation/src/client.rs
  - docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md
  - docs/diagrams/agentbox-to-stratum.md
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, stratum: 1cef32058feffe5a6c69add38b68809b861247d9, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** Content addresses use a single URI grammar. The earlier voice modules are gone. VC-35.4 covers the active speech connection.

## ES-15.1 VisionClaw urn:visionclaw grammar at a33927b — 7 kinds plus DID, no agent kind
```mermaid
flowchart TD
    NS["NS = urn:visionclaw<br/>src/uri/mod.rs:40"]
    DID["did_nostr pubkey<br/>src/uri/mod.rs:200"]
    CONCEPT["concept domain, slug<br/>src/uri/mod.rs:209"]
    KG["kg owner_pubkey, content<br/>src/uri/mod.rs:222"]
    KGADDR["kg_with_address<br/>src/uri/mod.rs:235"]
    BEAD["bead owner_pubkey, content<br/>src/uri/mod.rs:245"]
    EXEC["execution content, unscoped<br/>re-exported at src/uri/mod.rs:274,<br/>defined in crates/visionclaw-domain/src/uri.rs:31"]
    GROUP["group_members team<br/>src/uri/mod.rs:277"]
    ROOM["room content, unscoped<br/>src/uri/mod.rs:287"]
    AVATAR["avatar pubkey<br/>src/uri/mod.rs:292"]
    NS --> DID
    NS --> CONCEPT
    NS --> KG
    KG -.-> KGADDR
    NS --> BEAD
    NS --> EXEC
    NS --> GROUP
    NS --> ROOM
    NS --> AVATAR
    ERR["UriError::Malformed<br/>require_content_address src/uri/mod.rs:168"]
    KGADDR --> ERR
    subgraph LEGACY["Legacy coexistence"]
        NGM["urn:ngm LEGACY_NGM_NS<br/>src/uri/mod.rs:44"]
        DUAL["parse_dual accepts it, parse rejects it<br/>src/uri/mod.rs:612,502"]
        NGM --> DUAL
    end
    NOTE1["INVARIANT: no urn:visionclaw:agent kind, identity IS the DID<br/>src/uri/mod.rs:26-27"]
    NOTE2["INVARIANT: every durable id is minted through these typed constructors,<br/>ad-hoc format is prohibited, src/uri/mod.rs:33-35"]
    NOTE1 -.-> DID
    NOTE2 -.-> NS
```

**Drift:** `content_address` and `execution` no longer live in `src/uri/mod.rs`; they are re-exported from the `visionclaw-domain` crate (`src/uri/mod.rs:176,274`), so the earlier ES-03.2 anchors (`mod.rs:293`, `:169-174`) are stale; ES-03 stays frozen at the older stamp.

## ES-15.2 cross_from_agentbox at a33927b — a closed map read from a vendored artefact
```mermaid
flowchart TD
    IN["cross_from_agentbox<br/>src/uri/mod.rs:782"] --> DID{"did:nostr with 64-hex tail?<br/>src/uri/mod.rs:784"}
    DID -->|yes| SAME["return unchanged with owner DID<br/>src/uri/mod.rs:786"]
    DID -->|no, urn:agentbox prefix| SPLIT["split kind and scope<br/>src/uri/mod.rs:795"]
    SPLIT --> LOOK["federation_kind kind<br/>src/uri/mod.rs:805, defined :738"]
    LOOK -->|unknown or crosses false| REF["None, caller records the raw string"]
    LOOK -->|crosses true| TGT{"target_kind arm<br/>src/uri/mod.rs:816-828"}
    TGT --> OUT["UrnCrossing<br/>src/uri/mod.rs:833"]
    ART["src/uri/federation-kinds.json, version 1.1.0 at federation-kinds.json:3<br/>crossing rows: agent federation-kinds.json:35, activity :53, thing :67, bead :85<br/>deliberate refusal: memory federation-kinds.json:103-105<br/>not-federated: the other kinds, e.g. knowledge federation-kinds.json:279-281, chain :291-293"]
    ART --> LOOK
    VEND["INVARIANT: the artefact is a frozen snapshot inside VisionClaw, no longer<br/>include_str of the Agentbox submodule. src/uri/mod.rs:632-636"]
    VEND -.-> ART
    CALL["the only runtime caller is the agent-event provenance record<br/>src/agent_events/provenance.rs:91"]
    CALL --> IN
```

**Drift:** `docs/IDENTIFIER-taxonomy.md:146-155` records the vendoring and the archived bridge revision, while the older ES-03.4 panel (frozen) still draws the lookup against the Agentbox artefact.

**Open:** the other half of the closed map, the JS bridge `toVisionclaw`, is archived with Agentbox and `agentbox-to-stratum.md:27` records no successor producer, so the only live user of this policy is VisionClaw's ingest of events that nothing now sends (see ES-14.1).

## ES-15.3 Content address byte-identity, VisionClaw half only
```mermaid
sequenceDiagram
    autonumber
    participant DOM as content_address<br/>crates/visionclaw-domain/src/uri.rs:24
    participant RE as re-export<br/>src/uri/mod.rs:176
    participant PW as provenance_writer<br/>crates/visionclaw-adapters/src/provenance_writer.rs:339
    participant GOLD as golden fixture<br/>provenance_writer.rs:1049

    DOM->>DOM: sha256 of the bytes, first 6 bytes as hex, prefix sha256-12-<br/>crates/visionclaw-domain/src/uri.rs:25-27
    RE-->>DOM: one definition, shared by the server crate and the adapters crate
    PW->>PW: stable_stringify, sorted keys, no whitespace<br/>provenance_writer.rs:344
    PW->>PW: local content_address copy over the canonical string<br/>provenance_writer.rs:373
    PW->>PW: mint_assertion_version_urn gives urn:agentbox:event with owner scope<br/>provenance_writer.rs:413
    GOLD->>PW: entity_urn_matches_uris_js_golden pins the bytes the Agentbox uris.js minted
    Note over PW: GAP: the uris.js half of this contract is archived with Agentbox.<br/>The golden fixture is now the only check that the grammar stays byte-identical,<br/>and VisionClaw still mints urn:agentbox:event identifiers for its provenance entities
```

**Debt:** `provenance_writer.rs` keeps a private `content_address` beside the shared one (`crates/visionclaw-adapters/src/provenance_writer.rs:373` and `crates/visionclaw-domain/src/uri.rs:24`), two definitions of one primitive.

## ES-15.4 What crosses between repositories now
```mermaid
flowchart LR
    subgraph VC["VisionClaw"]
        V1["urn:visionclaw identifiers and did:nostr<br/>src/uri/mod.rs:40,200"]
        V2["ACSP builders narrow the forum kinds to u16<br/>src/services/acsp/events.rs:23-28"]
    end
    subgraph FR["nostr-rust-forum, crate nostr-bbs-core"]
        F1["KIND_PANEL_DEFINITION 31400 to KIND_PANEL_RETIRED 31405<br/>crates/nostr-bbs-core/src/governance.rs:27-32"]
    end
    subgraph ST["Stratum"]
        S1["node-to-node federation as NIP-59 gift wraps, kind 1059<br/>crates/stratum-federation/src/client.rs:172,228"]
        S2["no URN grammar and no kind map"]
    end
    F1 -->|"single source of truth, imported as gov<br/>src/services/acsp/events.rs:18-21"| V2
    S2 -.->|"URN kinds and mandates have no counterpart<br/>agentbox-to-stratum.md:21"| V1
    NOTE["INVARIANT: VisionClaw does not redefine the governance kinds, it narrows the forum constants.<br/>Stratum shares no identifier grammar with VisionClaw, only did:nostr keys and Nostr events"]
    V2 -.-> NOTE
```

**Open:** a search of Stratum `crates/` and `docs/design/` at 1cef320 finds no `urn:` grammar, `federation-kinds` or `cross_from` (the only hit is the archived inventory), so whether Stratum should adopt VisionClaw identifiers is undecided in source.

**Drift:** VisionClaw pins `nostr-bbs-core = "1.0.0-beta.19"` from the registry (`../project/Cargo.toml` is not a source here; `src/services/acsp/events.rs:18-21` consumes it) while the forum workspace stands at beta.23, so the constants VisionClaw compiles may lag the forum's.

## ES-15.5 Sovereign settlement — decision records moved, in-estate echoes remain proposed
```mermaid
flowchart TB
    MOVED["MOVED — the settlement decisions ADR-2096 to ADR-2103, the sealed chain,<br/>the producer and mirror, and the quorum plan are held by the private<br/>sidestr-estate repository, with libraries in the public sidestr-rs.<br/>agentbox-to-stratum.md:39-43"]
    CANON["VisionFlow canon entry, decision proposed, implementation partial, activation inactive<br/>docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:5-7"]
    HOST["VisionClaw ADR-2111, decision proposed, implementation none, activation inactive<br/>docs/adr/ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md:5-7"]
    FRM["forum ADR-2012, the pod-worker ledger as a chain view, proposed, partial, inactive<br/>docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md:5-7"]
    MOVED --> CANON
    MOVED --> HOST
    MOVED --> FRM
    GAP["GAP: Stratum has no settlement code, so none of the three records has an implementing<br/>counterpart in the node. The solid-pod-rs record is not re-checked, its repository is absent here"]
    CANON -.-> GAP
```

**Open:** the three in-estate records still describe an Agentbox wallet and chain surface as their target (ADR-2111 proxies to `agentbox /v1/wallet` in its title), which `agentbox-to-stratum.md:39-43` places in sidestr-estate rather than any repository this topic can cite; whether they should be re-pointed is undecided.
