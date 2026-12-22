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

## For developers

This topic maps every identifier form: typed `urn:visionclaw` kinds, `did:nostr` hex identities, sha256-12 content addresses, the agentbox federation crossing and the u32 wire node id. At ec785afa9 the legacy class-IRI fallback in the Oxigraph repository moved into one `node_class_iri` helper (VC-23.9), and the `qualityScore` key handling in `client_filter.rs` moved. No identifier grammar changed. At a33927b16 `content_address` and `execution` are defined once in `crates/visionclaw-domain/src/uri.rs` and re-exported by `src/uri/mod.rs` (VC-23.2, VC-23.5, VC-23.10), and `cross_from_agentbox` derived its closed map from a frozen VisionClaw copy `src/uri/federation-kinds.json`. At 3105227a6 that copy is deleted and `src/uri/mod.rs:644` embeds the shared `agentbox/schema/federation-kinds.json` again with `include_str!("../../agentbox/schema/federation-kinds.json")` (the `./agentbox` submodule), so the crossing reads the Agentbox artefact at build time once more (VC-23.6). The kind-map citations in VC-23.6 now point at the agentbox artefact at its frozen stamp, whose records sit on the same lines as the deleted copy; no identifier grammar changed.

## For the business

Each thing in the system has a stable name that survives restarts and crosses safely into partner systems. A person's identity is their Nostr key, and a short display form is never used as the identity itself.

## VC-23.1 Typed URN kind taxonomy — src/uri/mod.rs
```mermaid
classDiagram
    class Kind {
      <<enum>>
      Concept
      Kg
      Bead
      Execution
      Group
      Room
      Avatar
    }
    class ParsedUri {
      <<enum>>
    }
    class DidNostr {
      +String pubkey
    }
    class Concept {
      +String domain
      +String slug
    }
    class Kg {
      +String pubkey
      +String address
    }
    class Bead {
      +String pubkey
      +String address
    }
    class Execution {
      +String address
    }
    class Group {
      +String team
    }
    class Room {
      +String address
    }
    class Avatar {
      +String pubkey
    }
    class LegacyNgm {
      +String sub
    }
    class UrnCrossing {
      +String agentbox_urn
      +String visionclaw_id
      +Option~String~ owner_did
    }
    ParsedUri <|-- DidNostr
    ParsedUri <|-- Concept
    ParsedUri <|-- Kg
    ParsedUri <|-- Bead
    ParsedUri <|-- Execution
    ParsedUri <|-- Group
    ParsedUri <|-- Room
    ParsedUri <|-- Avatar
    ParsedUri <|-- LegacyNgm
    Kind ..> ParsedUri : mint and parse
    UrnCrossing ..> ParsedUri : visionclaw_id parses as

    note for UrnCrossing "EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime"
    note for Kind "src/uri/mod.rs:52-68 -- no Agent variant (ADR-2022), identity is did:nostr. Grammar<br/>and mint/parse citations per kind: see VC-23.10"
```

## VC-23.2 Fail-closed mint path — kg() (ADR-2021)
```mermaid
sequenceDiagram
    autonumber
    participant Caller
    participant U as uri::kg<br/>src/uri/mod.rs:222
    participant PK as is_pubkey_hex<br/>src/uri/mod.rs:135
    participant CA as content_address<br/>crates/visionclaw-domain/src/uri.rs:24
    Caller->>U: kg(owner_pubkey, content)
    U->>PK: is_pubkey_hex(owner_pubkey)
    alt owner_pubkey is not 64-char lowercase hex
        PK-->>U: false
        U-->>Caller: Err(UriError::InvalidPubkey) src/uri/mod.rs:224
    else owner_pubkey is valid hex
        PK-->>U: true
        U->>CA: content_address(content)
        CA->>CA: Sha256 digest, first 6 bytes hex-encoded to 12 chars, crates/visionclaw-domain/src/uri.rs:25-27 (re-exported at src/uri/mod.rs:176)
        CA-->>U: sha256-12-HEX
        U-->>Caller: Ok urn:visionclaw:kg:PUBKEY:sha256-12-HEX, src/uri/mod.rs:226-230
    end
    Note over Caller,U: INVARIANT mint rejects what parse tolerates -- ADR-2021
    rect rgb(255,230,204)
    Note over U: RESOLVED ADR-2021 closeout -- emit_proposal_provenance now mints through uri::execution, content-addressing<br/>the same components as every other execution URN instead of the old urn:visionclaw:execution:kind-id ad hoc format,<br/>src/services/ontology_mutation_service.rs:192
    Note over U: RESOLVED -- the local node_iri / edge_iri helpers in oxigraph_graph_repository.rs:87-89, :96-98 now delegate to the<br/>typed uri::ngm::node_iri / edge_iri, src/uri/mod.rs:337, :352, so urn:ngm:node / urn:ngm:edge have one mint
    end
```

## VC-23.3 parse (strict) vs parse_dual (lenient legacy resolve)
```mermaid
sequenceDiagram
    autonumber
    participant MintOrValidate as mint / strict resolve
    participant P as parse<br/>src/uri/mod.rs:502
    participant ResolveSurface as resolve / lookup surface
    participant PD as parse_dual<br/>src/uri/mod.rs:612
    MintOrValidate->>P: parse(input)
    alt input has did:nostr: prefix
        P->>P: is_pubkey_hex check on the did:nostr tail, src/uri/mod.rs:503-509
        alt pubkey invalid
            P-->>MintOrValidate: Err(InvalidPubkey)
        else pubkey valid
            P-->>MintOrValidate: Ok(ParsedUri::DidNostr)
        end
    else input has urn:visionclaw: prefix
        P->>P: split kind token, src/uri/mod.rs:517-519
        alt kind token unrecognised
            P-->>MintOrValidate: Err(UnknownKind) src/uri/mod.rs:520-521
        else kind recognised
            P->>P: per-kind structural validation, src/uri/mod.rs:523-596
            P-->>MintOrValidate: Ok(ParsedUri kind variant)
        end
    else any other namespace, including urn:ngm
        P-->>MintOrValidate: Err(NotVisionclaw) src/uri/mod.rs:512-514
    end
    ResolveSurface->>PD: parse_dual(input)
    PD->>P: parse(input)
    alt parse succeeds
        P-->>PD: Ok(ParsedUri)
        PD-->>ResolveSurface: Ok(ParsedUri) unchanged, src/uri/mod.rs:613-614
    else parse returns NotVisionclaw and input has urn:ngm: prefix
        PD-->>ResolveSurface: Ok(ParsedUri::LegacyNgm) src/uri/mod.rs:615-623
    else parse returns NotVisionclaw and no urn:ngm prefix
        PD-->>ResolveSurface: Err(NotVisionclaw) src/uri/mod.rs:624
    else parse returns any other UriError
        PD-->>ResolveSurface: Err propagated unchanged, src/uri/mod.rs:626
    end
    Note over MintOrValidate,PD: INVARIANT parse rejects urn:ngm, parse_dual accepts it -- mint calls parse, resolve calls parse_dual, ADR-2021
    Note over PD: DIVERGENCE open governance item -- legacy ADR-100/105/050/053/063 identifier prose is superseded by this code<br/>where it diverges, per IDENTIFIER-taxonomy.md Known divergences
```

## VC-23.4 did:nostr identity — hex canonical, npub display-only (ADR-2022)
```mermaid
sequenceDiagram
    autonumber
    participant Caller
    participant DN as did_nostr<br/>src/uri/mod.rs:200
    participant VDC as verify_did_matches_challenge<br/>src/services/nostr_identity_verifier.rs:84
    participant NIV as NostrIdentityVerifier<br/>src/services/nostr_identity_verifier.rs:34
    participant UC as UserContext<br/>src/types/user_context.rs:15
    Caller->>DN: did_nostr(pubkey)
    alt pubkey is not 64-char lowercase hex
        DN-->>Caller: Err(InvalidPubkey) src/uri/mod.rs:201-203
    else pubkey valid
        DN-->>Caller: Ok did:nostr:PUBKEY src/uri/mod.rs:204
    end
    Caller->>VDC: verify_did_matches_challenge(payload_did, challenge, verifier)
    VDC->>VDC: uri::parse(payload_did) -- Gate 1, src/services/nostr_identity_verifier.rs:91-92
    alt payload_did is not a canonical ParsedUri::DidNostr
        VDC-->>Caller: Err(RoomError::InvalidDid) src/services/nostr_identity_verifier.rs:93-97
    else payload_did parses cleanly
        VDC->>NIV: verify_signed_challenge(challenge) -- Gate 2, src/services/nostr_identity_verifier.rs:100-102
        NIV->>NIV: schnorr verify (nonce||timestamp_us) against event pubkey, src/services/nostr_identity_verifier.rs:52-58
        alt schnorr verify fails
            NIV-->>VDC: Err(RoomError::InvalidDid) src/services/nostr_identity_verifier.rs:58-64
        else schnorr verify succeeds
            NIV-->>VDC: Ok(Did::parse(did:nostr:event.pubkey)) src/services/nostr_identity_verifier.rs:65
        end
        VDC->>VDC: compare verified.pubkey_hex to payload_pubkey, src/services/nostr_identity_verifier.rs:105
        alt hex mismatch
            VDC-->>Caller: Err(RoomError::InvalidDid) src/services/nostr_identity_verifier.rs:106-112
        else hex matches
            VDC-->>Caller: Ok(verified Did) src/services/nostr_identity_verifier.rs:114
        end
    end
    Note over UC: display encoding -- npub1... is UI-only, user_id field src/types/user_context.rs:16-17 - hex kept separately in pubkey field src/types/user_context.rs:20
    Note over UC: DIVERGENCE npub-vs-hex mixing risk -- user_context.rs:16 documents npub as the primary user identifier, no automatic hex conversion enforced at that boundary
    Note over NIV: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime
    Note over NIV: DOC-DRIFT docs/IDENTIFIER-taxonomy.md says agentbox s04-did.js still emits the invalid 2019<br/>SchnorrSecp256k1VerificationKey2019 shape - code emits the DIDNostr/Multikey form,<br/>agentbox/management-api/middleware/linked-data/surfaces/s04-did.js:79-91
```

## VC-23.5 sha256-12 content addressing — VisionClaw and agentbox (ADR-2023)
```mermaid
sequenceDiagram
    autonumber
    participant Caller
    participant VC as content_address<br/>crates/visionclaw-domain/src/uri.rs:24
    participant AB as sha12 (bc20-provenance-bridge)<br/>agentbox/management-api/lib/bc20-provenance-bridge.js:132
    participant MT as sha12 (memory-tools)<br/>agentbox/mcp/servers/lib/memory-tools.js:62
    Caller->>VC: content_address(bytes)
    VC->>VC: Sha256::digest(input), hex::encode of the first 6 bytes, crates/visionclaw-domain/src/uri.rs:26-27
    VC-->>Caller: sha256-12-HEX (CONTENT_ADDR_PREFIX + 12 lowercase hex), crates/visionclaw-domain/src/uri.rs:18, :27
    par agentbox BC20 side
        Caller->>AB: sha12(input)
        AB->>AB: sha256 hex digest, slice(0,12), agentbox/management-api/lib/bc20-provenance-bridge.js:132-135
        AB-->>Caller: sha256-12-HEX
    and agentbox memory-tools side
        Caller->>MT: sha12(v)
        MT->>MT: sha256 hex digest, slice(0,12), agentbox/mcp/servers/lib/memory-tools.js:62
        MT-->>Caller: bare 12 hex chars, no sha256-12- prefix added by this helper
    end
    Note over VC,AB: INVARIANT byte-identical -- both truncate to the first 6 bytes (12 hex chars) of the same SHA-256 digest, ADR-2023
    Note over VC: verified fixture sha256-12-b94d27b9934d for input hello world, src/uri/mod.rs:865-877
    Note over AB,MT: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime
    Note over MT: DIVERGENCE memory-tools.js:62 returns the bare 12-hex digest with no sha256-12- prefix, unlike CONTENT_ADDR_PREFIX-enforced VisionClaw and bc20-provenance-bridge sides
```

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

## VC-23.7 Wire node-id u32 bit layout and overflow policy (ADR-2024)
```mermaid
flowchart TD
    subgraph WireU32["u32 wire node id -- src/utils/binary_protocol.rs:17-29"]
        B31["bit 31 -- AGENT_NODE_FLAG -- 0x80000000 -- line 17"]
        B30["bit 30 -- KNOWLEDGE_NODE_FLAG -- 0x40000000 -- line 18"]
        BOnt["bits 26-28 -- ONTOLOGY_TYPE_MASK -- 0x1C000000 -- line 21"]
        BId["bits 0-25 -- NODE_ID_MASK -- 0x03FFFFFF -- line 28 -- range 0 to 67108863"]
    end
    BOnt --> OC["0x04000000 Class -- line 22"]
    BOnt --> OI["0x08000000 Individual -- line 23"]
    BOnt --> OP["0x10000000 Property -- line 24"]

    Enc["enforce_wire_id_bounds -- binary_protocol.rs:185-206"]
    Enc --> Assert["debug_assert node_id within NODE_ID_MASK -- fails fast in debug -- lines 186-193"]
    Enc --> Remap["remap_wire_id masks to 26 bits -- lines 194, 217-219"]
    Remap --> BId
    Enc --> LogCheck{"overflowed?"}
    LogCheck -->|yes| Log["error! NODE ID OVERFLOW, class and both ids logged -- lines 195-204, ADR-2024"]
    LogCheck -->|no| NoLog["masked id returned unchanged"]

    Setters["all six wire-id branches call enforce_wire_id_bounds -- agent line 222, knowledge line 226, ontology-class line 276, ontology-individual line 280, ontology-property line 284, untyped fallback line 490"] --> Enc

    Drift["RESOLVED ADR-2070: IDENTIFIER-taxonomy.md now describes the code - every encoder branch routes through enforce_wire_id_bounds (binary_protocol.rs:185-206), masking via remap_wire_id (:194, :217-219) and logging error! on overflow in ALL builds, untyped fallback included (:490). debug_assert! (:186-193) is a development aid, not the bound. An over-range id is still masked and therefore aliases, but never silently."]
```

## VC-23.8 Durable urn:visionclaw vs ephemeral wire node-id
```mermaid
flowchart LR
    Counter["NEXT_NODE_ID atomic counter"] --> BareId["bare u32 id, 0..67108863 -- NODE_ID_MASK, binary_protocol.rs:28"]
    BareId --> Flagged["flagged wire id -- set_agent_flag / set_knowledge_flag / set_ontology_*_flag, binary_protocol.rs:221-285"]
    Flagged --> Wire["Protocol V3 wire frame, 52 bytes per node, binary_protocol.rs:39-52"]
    Wire --> Decode["decode_node_data_v3 -- get_actual_node_id strips flags, binary_protocol.rs:245-247 and :764,775"]
    Decode --> Durable["urn:visionclaw:kg:PUBKEY:sha256-12-HEX -- graph store, src/uri/mod.rs:222-231"]
    Durable -.-> NoReverse["no code path derives a wire id FROM a urn -- render-plane id is allocated independently per session"]
    Inv["INVARIANT: wire id maps TO a durable urn:visionclaw:kg:*, never the reverse"]
    SeeNote["Note: see VC-14 for the wire protocol"]
```

## VC-23.9 Legacy class IRI mint, frontmatter-only page emission, unminted forms
```mermaid
flowchart TD
    Concept["urn:visionclaw:concept:DOMAIN:SLUG -- durable subject, src/uri/mod.rs:209-219"]
    LegacyClass["urn:ngm:class:SLUG -- typed legacy mint ngm::class_iri, defined crates/visionclaw-domain/src/uri.rs:51 and re-exported src/uri/mod.rs:330 -- legacy scheme, not urn:visionclaw:concept"]
    Draft["draft_class_page -- src/actors/elevation_actor.rs:510"] --> Meta["PageMeta.resource = ngm::class_iri(slug) -- elevation_actor.rs:552"]
    Draft --> Lists["PageMeta.extra_lists related-to -- wikilink list, elevation_actor.rs:535-546"]
    Meta --> Render["vault::render_page(meta, body) -- frontmatter-only emission, elevation_actor.rs:566"]
    Lists --> Render
    Render -.-> NoFence["NO JSON-LD fence, no key:: value lines -- content.starts_with('---\n'), asserted elevation_actor.rs:2047-2049"]
    QS["vc:qualityScore -- provenance noted in a source comment only, src/actors/client_filter.rs:117-120 -- expanded qualityScore key is consumed, the CURIE itself is not emitted as a literal there"]
    OwnerScoped["visionclaw:owner:NPUB/kg/... -- legacy ADR-050 form"] -.-> Absent["grep across src/ and crates/ -- zero occurrences -- superseded by the hex-scoped urn:visionclaw:kg:PUBKEY:ADDRESS grammar"]

    DivB["DIVERGENCE: owner-scoped visionclaw:owner:{npub}/kg/... (legacy ADR-050) is not emitted anywhere in src/ or crates/"]
    DriftX["ADR-2095 class IRI mint stands: CLASS_PREFIX, class_iri and parse_class_iri live in crates/visionclaw-domain/src/uri.rs:36-73, re-exported<br/>at src/uri/mod.rs:330-333 beside the new domain_iri. Mint sites: elevation_actor.rs:352 (case subject_id), :552 (page resource) and :597 (class_ref_iri), oxigraph_ontology_repository.rs:180, and node_class_iri :3256-3259 (called at :1883 and :3274)"]
    Refactor["DOC-DRIFT resolved: draft_class_page no longer embeds a JSON-LD fence string (superseded, ADR-2095 closeout note stale) --<br/>it emits vault YAML frontmatter via visionclaw_domain::vault::render_page; relationships move to extra_lists LISTS<br/>(PRD-sovereign-corpus Q5) rather than a comma-joined scalar, mirroring the amend path in<br/>src/services/ontology_mutation_service.rs:502-533"]
```

## VC-23.10 Per-kind URN grammar, mint/parse sites and live emission
```mermaid
flowchart TD
    subgraph ID["Identity kinds"]
        direction TB
        K1["DidNostr<br/>did:nostr:HEXPUBKEY<br/>mint src/uri/mod.rs:200-205<br/>parse :503-510<br/>kind() returns None :449-452"]
        K9["Avatar<br/>urn:visionclaw:avatar:HEXPUBKEY<br/>1:1 with the avatar DID<br/>mint :292-297 / parse :588-595"]
    end
    subgraph OWNED["Owner-scoped content-addressed kinds"]
        direction TB
        K3["Kg<br/>urn:visionclaw:kg:HEXPUBKEY:sha256-12-HEX<br/>mint :222-231<br/>kg_with_address :235-242<br/>parse :539-560"]
        K4["Bead<br/>urn:visionclaw:bead:HEXPUBKEY:sha256-12-HEX<br/>mint :245-254 / parse :539-560"]
    end
    subgraph UNSCOPED["Unscoped content-addressed kinds"]
        direction TB
        K5["Execution<br/>urn:visionclaw:execution:sha256-12-HEX<br/>owner travels in owner_did, not the URN<br/>mint crates/visionclaw-domain/src/uri.rs:31-33, re-exported src/uri/mod.rs:274 / parse src/uri/mod.rs:561, :562<br/>live emission enrichment_proposals_handler.rs:195"]
        K7["Room<br/>urn:visionclaw:room:sha256-12-HEX<br/>unscoped XR presence room<br/>mint src/uri/mod.rs:287-289 / parse :580-587"]
    end
    subgraph SHARED["Shared and team-scoped kinds"]
        direction TB
        K2["Concept<br/>urn:visionclaw:concept:DOMAIN:SLUG<br/>mint src/uri/mod.rs:209-219 / parse src/uri/mod.rs:524-538<br/>no production mint - precedent_registry.rs:88 is a cfg(test) fixture, module at :68"]
        K6["Group<br/>urn:visionclaw:group:TEAM-hash-members<br/>mint src/uri/mod.rs:277-283 / parse :569-579"]
    end
    subgraph LEGACY["Legacy exception"]
        direction TB
        K8["LegacyNgm<br/>urn:ngm:SUB opaque<br/>accepted only by parse_dual src/uri/mod.rs:612-628, LegacyNgm branch :615-624<br/>rejected by strict parse() (NotVisionclaw) :512-514<br/>typed ngm module :299-413 -- ADR-2021"]
    end
    XR["Room has no production MINT site -- uri::room is never called outside tests. RoomId::parse validates a client-supplied id in production at presence_handler.rs:273, the test fixture is presence_actor.rs:920-921"]
    K7 -.-> XR
    CROSS["UrnCrossing -- federation boundary record, src/uri/mod.rs:754-761 -- see VC-23.6"]
    ID --> CROSS
    ABFROZEN["EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime"]
    ABFROZEN -.- CROSS
    OWNED --> CROSS
    UNSCOPED --> CROSS
```
