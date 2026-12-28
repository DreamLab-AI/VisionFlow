---
id: VC-23
title: Identifier taxonomy — typed URN, did:nostr, sha256-12, federation crossing, wire node-id
area: visionclaw
governing:
  - ../project/docs/IDENTIFIER-taxonomy.md
adrs: [ADR-2021, ADR-2022, ADR-2023, ADR-2024, ADR-2025, ADR-2070, ADR-2072]
sources:
  - ../project/crates/visionclaw-adapters/src/oxigraph_ontology_repository.rs
  - ../project/crates/visionclaw-domain/src/uri.rs
  - ../project/src/uri/mod.rs
  - ../project/src/utils/binary_protocol.rs
  - ../project/src/types/user_context.rs
  - ../project/src/services/nostr_identity_verifier.rs
  - ../project/src/services/ontology_mutation_service.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/domain/broker/precedent_registry.rs
  - ../project/src/actors/presence_actor.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/client_filter.rs
  - ../project/src/adapters/oxigraph_graph_repository.rs
  - ../project/agentbox/schema/federation-kinds.json
  - ../project/docs/explanation/visionflow-coordination-platform.md
  - ../project/agentbox/management-api/lib/bc20-provenance-bridge.js
  - ../project/agentbox/management-api/middleware/linked-data/surfaces/s04-did.js
  - ../project/agentbox/mcp/servers/lib/memory-tools.js
  - ../project/src/handlers/presence_handler.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox integration at VisionFlow 88772e4.

## VC-23.6 Federation crossing — toVisionclaw / cross_from_agentbox closed map (ADR-2025)

> **Superseded** by ET-11.5 at 57e2960 (frozen at 3105227a63aa).

```mermaid
sequenceDiagram
    autonumber
    participant CallerAB as agentbox caller
    participant JS as toVisionclaw<br/>agentbox/management-api/lib/bc20-provenance-bridge.js:158
    participant CallerVC as VisionClaw ingest caller
    participant RS as cross_from_agentbox<br/>src/uri/mod.rs:791
    rect rgb(230,230,250)
    Note over CallerAB,JS: federation trust boundary -- agentbox to VisionClaw
    CallerAB->>JS: toVisionclaw(agentboxUrn, opts)
    alt kind is agent
        JS-->>CallerAB: did:nostr:PUBKEY, bc20-provenance-bridge.js:169-176
    else kind is execution
        JS-->>CallerAB: urn:visionclaw:execution:sha256-12-HEX, bc20-provenance-bridge.js:188-191
    else kind is bead, structural passthrough
        JS-->>CallerAB: urn:visionclaw:bead:PUBKEY:sha256-12-LOCAL, bc20-provenance-bridge.js:191-207
    else kind is kg
        JS-->>CallerAB: urn:visionclaw:kg:PUBKEY:sha256-12-HEX, bc20-provenance-bridge.js:207-214
    else kind is memory/concept and opts.domain+opts.slug present
        JS-->>CallerAB: urn:visionclaw:concept:DOMAIN:SLUG, bc20-provenance-bridge.js:214-221
    else kind is memory/concept but elevation target missing, or kind unmapped
        JS-->>CallerAB: null, onDrop logged (never silent), bc20-provenance-bridge.js:180-185,215-219
    end
    end
    rect rgb(220,245,220)
    Note over CallerVC,RS: VisionClaw side closed map -- narrower than agentbox
    CallerVC->>RS: cross_from_agentbox(agentbox_urn)
    alt already-converged did:nostr passthrough
        RS-->>CallerVC: Some(UrnCrossing), src/uri/mod.rs:793-802
    else kind is agent
        RS-->>CallerVC: Some(did:nostr:PUBKEY), src/uri/mod.rs:825
    else kind is activity
        RS-->>CallerVC: Some(urn:visionclaw:execution:sha256-12-HEX), src/uri/mod.rs:826
    else kind is thing
        RS-->>CallerVC: Some(urn:visionclaw:kg:PUBKEY:sha256-12-HEX), src/uri/mod.rs:827
    else kind is bead
        RS-->>CallerVC: Some(urn:visionclaw:bead:PUBKEY:sha256-12-HEX), src/uri/mod.rs:828-838
    else kind is memory (crosses false, deliberate) or any not-federated kind
        RS-->>CallerVC: None -- artefact refusal at src/uri/mod.rs:814-817, closed-map default arm :839
    end
    end
    Note over JS,RS: Resolved ADR-2072 -- cross_from_agentbox now has a bead arm (src/uri/mod.rs:828-838) that crosses<br/>structurally via bead_with_address (:264), PRESERVING the existing sha256-12 address rather than re-hashing,<br/>matching bc20-provenance-bridge.js:191-206. agentbox ADR-2061 holds the cross-repo parity test. The kind map<br/>itself is DERIVED from the shared agentbox artefact agentbox/schema/federation-kinds.json (version 1.1.0 in the agentbox submodule), embedded at src/uri/mod.rs:644 by include_str!,<br/>never transcribed (src/uri/mod.rs:810-813).
    Note over JS: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime
    Note over CallerVC,RS: INVARIANT callers record the raw string plus an unmapped marker, never a synthetic ID, on None -- ADR-2025, src/uri/mod.rs:788-790, :810-813
    Note over JS,RS: 2026-09-14: the agentbox Colloquy learning protocol, Nostr kinds 38410-38415<br/>(agentbox ADR-2105, formerly 38100-38105),<br/>is registered in the host protocol table as agentbox-and-forum only and<br/>DELIBERATELY not federated to VisionClaw.<br/>docs/explanation/visionflow-coordination-platform.md:167
    Note over RS: INVARIANT the refusal is RECORDED, not absent: the knowledge kind carries<br/>refusal_class not-federated with a reason and a null fixture, so the closed map<br/>derives the None arm from data rather than from an omission.<br/>agentbox/schema/federation-kinds.json:279, :281-282, :285-288
    Note over RS: 2026-10-02: a sidestr chain kind was appended to the same closed map,<br/>also not-federated - a chain is named by its kind-3500 event id, already a<br/>globally verifiable identifier, so minting a VisionClaw URN would duplicate<br/>identity (ADR-2098 amended). agentbox/schema/federation-kinds.json:291-300
```
