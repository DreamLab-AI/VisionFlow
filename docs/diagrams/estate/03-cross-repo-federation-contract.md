---
id: ES-03
title: Cross-repo federation contract (agentbox <-> VisionClaw)
area: estate
governing:
  - ../project/docs/IDENTIFIER-taxonomy.md
  - ../project/docs/PROTOCOL-registry.md
  - ../project/agentbox/docs/PROTOCOL-registry.md
  - ../project/docs/DATA-authority-erasure.md
  - ../project/docs/BASELINE-architecture.md
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [visionclaw:ADR-2023, visionclaw:ADR-2025, agentbox:ADR-2061, agentbox:ADR-2085, agentbox:ADR-2096, agentbox:ADR-2097, agentbox:ADR-2098, agentbox:ADR-2099, agentbox:ADR-2100, agentbox:ADR-2101, agentbox:ADR-2102, agentbox:ADR-2103, visionclaw:ADR-2111, visionflow:ADR-2012, solid-pod-rs:ADR-2008, nostr-rust-forum:ADR-2012]
sources:
  - ../project/src/uri/mod.rs
  - ../project/Cargo.toml
  - ../project/src/services/provenance_writer.rs
  - ../project/src/agent_events/schema.rs
  - ../project/crates/visionclaw-adapters/src/oxigraph_ontology_repository.rs
  - ../project/agentbox/management-api/lib/uris.js
  - ../project/agentbox/management-api/lib/bc20-provenance-bridge.js
  - ../project/agentbox/management-api/adapters/index.js
  - ../project/agentbox/management-api/observability/metrics.js
  - ../project/agentbox/management-api/middleware/privacy-filter.js
  - ../project/agentbox/management-api/middleware/linked-data/encoder.js
  - ../project/agentbox/management-api/server.js
  - ../project/agentbox/management-api/adapters/lifecycle.js
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/management-api/routes/uri-resolver.js
  - ../project/agentbox/management-api/utils/agent-event-publisher.js
  - ../project/agentbox/schema/federation-kinds.json
  - ../project/agentbox/docs/proposals/sovereign-settlement.md
  - ../project/agentbox/docs/developer/economy-loop.md
  - ../project/agentbox/docs/adr/ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md
  - ../project/agentbox/docs/adr/ADR-2098-chain-and-asset-urn-kinds-and-the-chain-nostr-plane.md
  - ../project/agentbox/docs/adr/ADR-2099-the-chain-is-the-ledger-of-record.md
  - ../project/docs/adr/ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md
  - docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md
  - ../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md
  - ../project/docs/IDENTIFIER-taxonomy.md
  - ../project/docs/BASELINE-architecture.md
  - ../project/.github/workflows/ci.yml
  - ../project/src/handlers/pay_handler.rs
  - ../project/agentbox/docs/adr/ADR-2061-federation-kind-map-parity.md
  - ../project/agentbox/docs/adr/ADR-2097-sidestr-rail-supersedes-lightning-first.md
  - ../project/agentbox/docs/adr/ADR-2100-every-settlement-passes-the-authority-gate.md
  - ../project/agentbox/docs/adr/ADR-2101-federation-topology-and-key-separation.md
  - ../project/agentbox/docs/adr/ADR-2102-assets-are-bridged-in-rgb-as-a-wrapped-asset.md
  - ../project/agentbox/docs/adr/ADR-2103-parent-chain-and-header-profile-are-configuration-behind-the-p21-gate.md
  - ../solid-pod-rs/crates/solid-pod-rs/src/payments.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/handlers/pay.rs
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/payments.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/pay_ledger.rs
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb, solid-pod-rs: a28a74832dd0a6e47a531e34e4adc46a3946dfd3, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af}
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026 and is retired; Stratum has no URN grammar, kind map or settlement code, and settlement decisions moved to sidestr-estate. This topic records the Agentbox and VisionClaw grammars and the proposed settlement at the stamped commits and is no longer maintained or re-stamped. Current equivalent: ES-15 (estate/15-federation-contract-visionclaw-forum-stratum.md)."
---
## ES-03.1 Shared wire envelope: AgentActionNotification (agentbox emit -> VisionClaw ingest)

> **Superseded** by ES-14.2 at a33927b (frozen at 59b1aca).
```mermaid
classDiagram
    class AgentActionNotification {
      +String jsonrpc
      +String method
      +AgentActionParams params
      is_canonical() bool
    }
    class AgentActionParams {
      +String kind
      +AgentActionEnvelope event
      +u8 message_type
      +u8 protocol_version
      +String timestamp
    }
    class AgentActionEnvelope {
      +u8 version
      +u64 id
      +u32 source_agent_id
      +u32 target_node_id
      +u8 action_type
      +String action_type_name
      +u64 timestamp
      +u32 duration_ms
      +Option~String~ source_urn
      +Option~String~ target_urn
      +Option~String~ pubkey
      +Option~u64~ token_count
      +Option~String~ handoff_id
      +Option~String~ verification
      +Option~String~ intent
      +Value metadata
      action_type() AgentActionType
      has_ctc() bool
      declared_intent() Option~str~
      to_binary_event() AgentActionEvent
    }
    class AgentActionEvent {
      +u32 source_agent_id
      +u32 target_node_id
      +u8 action_type
      +u32 timestamp
      +u16 duration_ms
      +List~u8~ payload
    }
    AgentActionNotification --> AgentActionParams : params
    AgentActionParams --> AgentActionEnvelope : event
    AgentActionEnvelope --> AgentActionEvent : to_binary_event
    note for AgentActionNotification "src/agent_events/schema.rs:26-30 struct; METHOD const :33;<br/>is_canonical requires jsonrpc 2.0, kind agent_action, version >= 3 at :36-41"
    note for AgentActionEnvelope "src/agent_events/schema.rs:61-147 takes its wire names from agentbox<br/>createMcpNotification, agent-event-publisher.js:305-342 (ADR-059 par2)<br/>INVARIANT: canonical wire names (token_count/handoff_id/verification) come from agentbox;<br/>serde alias accepts the older draft spelling<br/>DRIFT: not byte-for-field. failure_mode and authority_class are emitted at<br/>agent-event-publisher.js:326,335 and silently dropped by serde (no deny_unknown_fields);<br/>intent, schema.rs:143, is never emitted by agentbox"
    note for AgentActionEvent "to_binary_event src/agent_events/schema.rs:173 is the identity-blind 0x23 projection:<br/>source_urn/target_urn/pubkey are dropped on purpose, already resolved server-side (ADR-059) :169-172"
```
## ES-03.2 VisionClaw urn:visionclaw grammar - 7 kinds, no agent kind

> **Superseded** by ES-15.1 at a33927b (frozen at 4900ec6).
```mermaid
flowchart TD
    NS["NS = urn:visionclaw<br/>src/uri/mod.rs:41"]
    DID["did_nostr pubkey<br/>src/uri/mod.rs:220<br/>did:nostr plus hex-pubkey"]
    CONCEPT["concept domain, slug<br/>src/uri/mod.rs:229<br/>concept plus domain plus slug"]
    KG["kg owner_pubkey, content<br/>src/uri/mod.rs:242<br/>kg plus hex-pubkey plus sha256-12"]
    KGADDR["kg_with_address owner_pubkey, content_addr<br/>src/uri/mod.rs:255"]
    BEAD["bead owner_pubkey, content<br/>src/uri/mod.rs:265<br/>bead plus hex-pubkey plus sha256-12"]
    EXEC["execution content<br/>src/uri/mod.rs:293<br/>execution plus sha256-12, unscoped"]
    GROUP["group_members team<br/>src/uri/mod.rs:298<br/>group plus team plus members"]
    ROOM["room content<br/>src/uri/mod.rs:308<br/>room plus sha256-12, unscoped"]
    AVATAR["avatar pubkey<br/>src/uri/mod.rs:313<br/>avatar plus hex-pubkey, identity-bound 1:1 with DID"]
    NS --> DID
    NS --> CONCEPT
    NS --> KG
    KG -.-> KGADDR
    NS --> BEAD
    NS --> EXEC
    NS --> GROUP
    NS --> ROOM
    NS --> AVATAR
    ERR["UriError::MalformedUri"]
    KGADDR -- "require_content_address fails<br/>:169-174" --> ERR
    subgraph LEGACY["Legacy coexistence"]
        NGM["urn:ngm:* LEGACY_NGM_NS<br/>src/uri/mod.rs:45"]
        DUAL["parse_dual()<br/>src/uri/mod.rs:633<br/>resolve paths only"]
        NGM --> DUAL
    end
    NOTE1["INVARIANT: no urn:visionclaw:agent kind - identity IS the DID<br/>src/uri/mod.rs:26-27,51-52"]
    NOTE2["INVARIANT: every durable id minted only via these typed constructors<br/>ad-hoc format! is prohibited - src/uri/mod.rs:33-35"]
    NOTE3["DELIBERATE (2026-09-05, ADR-2061 review): parse rejects urn:ngm:* and parse_dual accepts it<br/>Not drift - a mint vs resolve split. parse refuses the retired namespace so no NEW durable id is minted under it<br/>parse_dual accepts it so ids persisted before the ADR-105 cutover keep resolving<br/>Collapsing them either strands legacy ids or re-opens minting - invariant 7, IDENTIFIER-taxonomy.md:244"]
    NOTE1 -.-> DID
    NOTE2 -.-> NS
    DUAL -.-> NOTE3
```
## ES-03.3 agentbox urn:agentbox grammar - 21 kinds (uris.js KINDS)

> **Superseded** by ES-15.4 at a33927b (frozen at 59b1aca).
```mermaid
flowchart TD
    RE["URN_RE = urn:agentbox colon kind colon scope-or-local<br/>agentbox/management-api/lib/uris.js:138"]
    MINT["mint kind, pubkey, npub, payload, localId<br/>uris.js:181"]
    RE --> MINT
    subgraph CA["contentAddressed true - sha256-12 payload hash"]
        POD["pod - pods surface"]
        ENVELOPE["envelope - pods surface"]
        CRED["credential - pods surface"]
        MANDATE["mandate - pods surface"]
        RECEIPT["receipt - pods surface"]
        ACTIVITY["activity - agent-events surface"]
        EVENT["event - agent-events surface"]
        DECISION["decision - agent-events surface, ADR-048, ownerScope required"]
        BEAD["bead - beads surface, content-addressed to match urn:visionclaw:bead"]
        KNOW["knowledge - memory surface, ADR-2085 colloquy unit<br/>uris.js:115"]
    end
    subgraph SLUG["contentAddressed false - localId slug"]
        MCP["mcp - things, no owner scope"]
        MEMORY["memory - memory, ownerScope optional"]
        SKILL["skill - skills"]
        ADR["adr - docs"]
        PRD["prd - docs"]
        DDD["ddd - docs"]
        THING["thing - things, ownerScope optional"]
        DATASET["dataset - memory, ownerScope required"]
        AGENT["agent - agents, ownerScope optional"]
        META["meta - meta, no owner scope"]
        CHAIN["chain - chains, no owner scope,<br/>64-hex chain-event-id local, ADR-2098"]
    end
    MINT --> CA
    MINT --> SLUG
    POD ~~~ ENVELOPE ~~~ CRED ~~~ MANDATE ~~~ RECEIPT
    ACTIVITY ~~~ EVENT ~~~ DECISION ~~~ BEAD ~~~ KNOW
    MCP ~~~ MEMORY ~~~ SKILL ~~~ ADR ~~~ PRD ~~~ DDD
    THING ~~~ DATASET ~~~ AGENT ~~~ META ~~~ CHAIN
    NORM["_normalisePubkey supplied<br/>uris.js:237-259<br/>accepts hex, did:nostr hex, or npub1 bech32"]
    MINT -- "spec.ownerScope true" --> NORM
    NOTE_KIND["INVARIANT: 21 kinds total, decision added by ADR-048,<br/>knowledge by ADR-2085 and chain by ADR-2098 (uris.js:115,128).<br/>The KINDS table is frozen at uris.js:88 and every durable<br/>identifier is minted through it.<br/>agentbox/CLAUDE.md Parallel namespace"]
    NOTE_R1["INVARIANT: R1 content-addressed local is sha256-12 plus first 12 hex chars, same input gives same URI<br/>uris.js:37-42"]
    RE -.-> NOTE_KIND
    CA -.-> NOTE_R1
```
## ES-03.4 cross_from_agentbox: shared kind policy and typed inbound targets

> **Superseded** by ES-15.2 at a33927b (frozen at 4900ec6).
```mermaid
flowchart TD
    IN["cross_from_agentbox<br/>src/uri/mod.rs:812"] --> DID{"Valid did:nostr hex identity?<br/>src/uri/mod.rs:814-822"}
    DID -->|yes| SAME["Return identity unchanged with owner DID<br/>src/uri/mod.rs:816-819"]
    DID -->|malformed DID| NO["Refuse without inventing an identifier"]
    DID -->|URN| PARSE["Parse agentbox kind and optional hex scope<br/>src/uri/mod.rs:825-829"]
    PARSE --> ROW["Look up shared federation-kinds.json policy<br/>src/uri/mod.rs:835-837"]
    ROW -->|unknown or crossing disabled| NO
    ROW -->|crossing enabled| TARGET{"Typed target constructor<br/>src/uri/mod.rs:845"}
    TARGET --> ID["did:nostr: scoped identity<br/>src/uri/mod.rs:846"]
    TARGET --> EXEC["execution: hash original URN, unscoped<br/>src/uri/mod.rs:847"]
    TARGET --> KG["kg: hash original URN with owner scope<br/>src/uri/mod.rs:848"]
    TARGET --> BEAD["bead: preserve valid scoped content address<br/>src/uri/mod.rs:856-858"]
    TARGET -->|unsupported target| NO
    ID --> OUT["Return crossing with original identifier<br/>src/uri/mod.rs:863-866"]
    EXEC --> OUT
    KG --> OUT
    BEAD --> OUT
    NOTE["INVARIANT: policy comes from the shared artefact; constructors enforce target grammar.<br/>Memory elevation requires explicit domain and slug outside this hot path.<br/>Refusal and translation are narrower than resolved cross-service data."] --> ROW
```
## ES-03.5 bc20-provenance-bridge.js: forward policy and reversible identity recovery

> **Superseded** by ES-15.2 at a33927b (frozen at 59b1aca).
```mermaid
flowchart TD
    FWD["toVisionclaw agentboxUrn, opts<br/>bc20-provenance-bridge.js:158"]
    PARSED["const parsed = uris.parse agentboxUrn, B02<br/>:160"]
    FWD --> PARSED
    PARSED -- "not urn scheme" --> DROP0["_countDrop unknown non-canonical, onDrop<br/>return null :161-164"]
    PARSED -- "kind agent" --> AGENTCHK{"pubkey present and PUBKEY_HEX_RE<br/>:169-170"}
    AGENTCHK -- "no" --> DROP1["_countDrop agent missing-scope<br/>return null :171-173"]
    AGENTCHK -- "yes" --> VCDID["vc = did:nostr plus pubkey<br/>:175"]
    PARSED -- "kind not agent" --> MAPLOOK["vcKind = AGENTBOX_TO_VISIONCLAW kind<br/>:180 - the map is DERIVED at :112-127 from the shared artefact, not written out<br/>schema/federation-kinds.json rows give activity to execution, thing to kg, memory to concept, bead to bead"]
    MAPLOOK -- "no mapping" --> DROP2["_countDrop kind unmapped-kind<br/>return null :181-184"]
    MAPLOOK -- "execution" --> VCEXEC["vc = urn:visionclaw:execution plus sha12 agentboxUrn<br/>:188-190"]
    MAPLOOK -- "bead" --> BEADCHK{"pubkey hex and local matches sha256-12 pattern"}
    BEADCHK -- "no" --> DROP3["_countDrop bead missing-scope or malformed-local<br/>return null :191-206"]
    BEADCHK -- "yes" --> VCBEAD["vc = urn:visionclaw:bead plus pubkey plus local, STRUCTURAL PASS-THROUGH<br/>:206"]
    MAPLOOK -- "kg" --> KGCHK{"pubkey present and hex"}
    KGCHK -- "no" --> DROP4["_countDrop kg missing-scope<br/>return null :207-213"]
    KGCHK -- "yes" --> VCKG["vc = urn:visionclaw:kg plus pubkey plus sha12 agentboxUrn<br/>:213"]
    MAPLOOK -- "concept" --> CONCEPTCHK{"opts.domain and opts.slug supplied"}
    CONCEPTCHK -- "no" --> DROP5["_countDrop concept missing-args<br/>return null :214-219"]
    CONCEPTCHK -- "yes" --> VCCONCEPT["vc = urn:visionclaw:concept plus slugify domain plus slugify slug<br/>:220"]
    VCDID --> RESULT["{visionclaw_id, mapping} plus _countCrossing<br/>:175-177,223-224"]
    VCEXEC --> RESULT
    VCBEAD --> RESULT
    VCKG --> RESULT
    VCCONCEPT --> RESULT
    NOTE_DIFF["resolved ADR-2061 (2026-09-05): both translators now derive this map from one versioned artefact<br/>schema/federation-kinds.json, now v1.1.0 (the bump added an event_kinds section; the 21 kind rows are unchanged),<br/>is read at load, bc20-provenance-bridge.js:112-115, and embedded in Rust with include_str!<br/>A paired fixture asserts per-kind agreement on crossed versus refused and on the target grammar<br/>Recorded, not re-run here: flipping memory failed 3 of 50 jest and 4 of 82 cargo uri cases,<br/>ADR-2061-federation-kind-map-parity.md:196-203"]
    VCBEAD -.-> NOTE_DIFF
    subgraph REV["toAgentbox: source recovery, bc20-provenance-bridge.js:239"]
        REVDID{"Parsed did:nostr?<br/>bc20-provenance-bridge.js:243-244"}
        REVDID -->|yes| DIDSTORE["Return stored source if available;<br/>otherwise stable agent URI from pubkey<br/>bc20-provenance-bridge.js:249-253"]
        REVDID -->|no| VALID{"Known VisionClaw URN kind?<br/>bc20-provenance-bridge.js:256-266"}
        VALID -->|no| DROP["Count drop and return null"]
        VALID -->|yes| STORE{"Mapping store hit?<br/>bc20-provenance-bridge.js:268-272"}
        STORE -->|yes| HIT["Return original agentbox URN"]
        STORE -->|no| BEAD{"Valid scoped bead?<br/>bc20-provenance-bridge.js:275-285"}
        BEAD -->|yes| RECOVER["Preserve pubkey and existing content address<br/>bc20-provenance-bridge.js:281"]
        BEAD -->|no| DROP
        STORE -->|other kind without hit| MISS["Count store miss and return null<br/>bc20-provenance-bridge.js:287-289"]
    end
```

**Tension:** ADR-2061 is recorded `live`, but only its JS half is CI-gated; the Rust half (`cargo test --lib uri`) is not, because the crate owning `src/uri` is outside the CPU crate list (`../project/agentbox/docs/adr/ADR-2061-federation-kind-map-parity.md:232-237`). That still holds at the VisionClaw stamp: the CPU job's own comment (`../project/.github/workflows/ci.yml:98`) leaves `visionclaw-server` to a GPU job, but that job was removed and the crate is compiled and run only on the developer's CUDA host (`../project/.github/workflows/ci.yml:281-282`). A one-sided artefact edit that breaks only Rust is caught locally, not in CI.
## ES-03.6 Content address byte-identity: sha256-12, first 6 bytes, lowercase hex (ADR-2023)

> **Superseded** by ES-15.3 at a33927b (frozen at 4900ec6).
```mermaid
sequenceDiagram
    autonumber
    participant JSC as uris.js._contentAddress<br/>agentbox/management-api/lib/uris.js:460
    participant JSS as uris.js._stableStringify<br/>uris.js:471
    participant RSW as provenance_writer.rs::mint_assertion_version_urn<br/>src/services/provenance_writer.rs:301
    participant RSS as provenance_writer.rs::stable_stringify<br/>src/services/provenance_writer.rs:233
    participant RSC as provenance_writer.rs::content_address<br/>src/services/provenance_writer.rs:264
    Note over JSC,RSC: INVARIANT ADR-2023 - sha256-12 is SHA-256 truncated to first 6 bytes, 12 lowercase hex<br/>chars, byte-identical both sides
    JSC->>JSS: canon = _stableStringify(payload)
    Note right of JSS: sorted object keys, JSON.stringify primitives, no whitespace<br/>uris.js:471-477
    JSS-->>JSC: canon string
    JSC->>JSC: hex = sha256(canon).digest(hex).slice(0,12)
    JSC-->>JSC: sha256-12- + hex
    RSW->>RSS: canon = stable_stringify(&payload)
    Note right of RSS: same rule - keys sorted, ASCII keys so scalar sort matches JS UTF-16 order<br/>src/services/provenance_writer.rs:231-233
    RSS-->>RSW: canon string
    RSW->>RSC: content_address(&canon)
    RSC->>RSC: digest = Sha256::digest(canon.as_bytes)
    RSC-->>RSW: sha256-12- + hex::encode(digest[..6])
    Note over RSW: GOLDEN FIXTURE test entity_urn_matches_uris_js_golden<br/>src/services/provenance_writer.rs:620-630 (declared at :65) - identical payload gives<br/>urn:agentbox:event:aaa...:sha256-12-8c3913fd05a9 on both sides
    alt payload differs only by agent pubkey in scope
        RSW->>RSW: content_address_is_deterministic_and_agent_independent_in_hash<br/>:637-654 - same local hash, different scope segment
    end
    Note over JSC,RSC: DIVERGENCE - JS sha12 hashes the raw string via crypto.createHash on the URN or payload<br/>string, Rust src/uri/mod.rs content_address hashes caller-supplied bytes directly -<br/>equivalence depends on callers feeding byte-identical canonical input on both sides, not<br/>enforced by the type system
```
## ES-03.7 uris.js mint(): alt for every MalformedUri throw

> **Superseded** by ES-15.4 at a33927b (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant M as mint kind,pubkey,npub,payload,localId<br/>agentbox/management-api/lib/uris.js:181
    participant CA as _contentAddress<br/>uris.js:460
    participant SL as _slug<br/>uris.js:479
    participant NP as _normalisePubkey<br/>uris.js:237
    C->>M: mint({kind, ...})
    alt kind not in KINDS
        M-->>C: throw UnknownUriKind kind<br/>uris.js:182
    end
    M->>M: spec = KINDS[kind]
    alt spec.contentAddressed true
        alt payload is undefined
            M-->>C: throw MalformedUri content-addressed kind requires payload<br/>uris.js:188
        else payload present
            M->>CA: _contentAddress(payload)
            CA->>CA: canon = _stableStringify(payload)
            CA-->>M: local = sha256-12- + hex.slice(0,12)
        end
    else contentAddressed false and spec.localGrammar set (chain)
        alt localId fails the local grammar
            M-->>C: throw MalformedUri local id must match the grammar<br/>uris.js:197-198
        else matches
            M->>M: local = lowercased id, never slugged
        end
    else contentAddressed false
        alt localId supplied
            M->>SL: _slug(localId)
            SL-->>M: local, alnum plus dot underscore dash, max 96 chars
        else localId missing
            M-->>C: throw MalformedUri kind requires localId<br/>uris.js:204
        end
    end
    alt spec.ownerScope true
        alt no pubkey and no npub supplied
            alt spec.scopeRequired false
                M-->>C: return urn:agentbox: + kind + : + local, unscoped form<br/>uris.js:212
            else scopeRequired true (default)
                M-->>C: throw MalformedUri kind requires pubkey scope<br/>uris.js:214
            end
        else pubkey or npub supplied
            M->>NP: _normalisePubkey(supplied)
            alt already 64-hex
                NP-->>M: value unchanged
            else did:nostr prefix
                NP-->>M: strip did:nostr: prefix, validate hex
            else npub1 bech32
                NP->>NP: require nostr-tools, nip19.decode
                alt decoder unavailable or wrong type
                    NP-->>M: null
                else decoded ok
                    NP-->>M: hex pubkey
                end
            else unrecognised
                NP-->>M: null
            end
            alt normalised is null
                M-->>C: throw MalformedUri bad pubkey supplied<br/>:218
            else normalised ok
                M-->>C: return urn:agentbox: + kind + : + normalised + : + local<br/>:220
            end
        end
    else ownerScope false
        M-->>C: return urn:agentbox: + kind + : + local<br/>:223
    end
    Note over M: INVARIANT - fail-closed minting, a malformed input yields an error rather than a<br/>structurally-invalid identifier
```
## ES-03.8 URI resolver: redirect routing does not attest target availability

> **Superseded** by ES-15.4 at a33927b (frozen at 59b1aca).
```mermaid
sequenceDiagram
    participant C as Client
    participant R as GET URI resolver<br/>uri-resolver.js:49
    participant U as URI grammar<br/>uris.js:296
    C->>R: request a canonical identifier
    R->>U: isCanonical then parse
    alt malformed
        R-->>C: 400 malformed-uri<br/>uri-resolver.js:53-57
    else did:nostr
        alt DID documents disabled
            R-->>C: 404 not-resolvable<br/>uri-resolver.js:67-74
        else enabled
            R-->>C: 307 pod well-known DID document<br/>uri-resolver.js:75
        end
    else operational URN
        R->>R: select known kind or return 404<br/>uri-resolver.js:80-84
        alt pod or envelope or credential or mandate or receipt
            R-->>C: scoped pod redirect, else 404<br/>uri-resolver.js:96-103
        else activity or event
            R-->>C: 307 agent-events query<br/>uri-resolver.js:108
        else mcp or thing
            R-->>C: 307 things path<br/>uri-resolver.js:113
        else memory or dataset
            R-->>C: 307 memory path and optional namespace<br/>uri-resolver.js:116-126
        else skill or document or meta or bead
            R-->>C: 307 kind-specific route<br/>uri-resolver.js:131-146
        else chain
            R-->>C: 307 /v1/chain/info keyed by the chain event id<br/>uri-resolver.js:149-152
        else no mapped resolver
            R-->>C: 404 not-resolvable<br/>uri-resolver.js:155-162
        end
    end
    Note over R,C: DIVERGENCE: historical 410 language has no implemented 410 response.<br/>A 307 proves a route was selected, and the target may still be missing or refuse access.<br/>Deterministic naming does not guarantee collision-free or available data.
```

**Open:** every `did:nostr:<hex>` redirects to the one pod-level `/.well-known/did.json`; the pubkey in the request is not used to pick a document (`../project/agentbox/management-api/routes/uri-resolver.js:65-75`). Whether that document is the requested identity's is decided by the pod, not this resolver. Source does not show which.
## ES-03.9 Adapter dispatch: observability -> privacy filter -> JSON-LD encoder, in that order

> **Superseded** by ES-15.4 at a33927b (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant Rt as Route handler
    participant WD as wrapDispatch slot,impl,methodName,fn<br/>agentbox/management-api/observability/metrics.js:125
    participant PF as wrapWithPrivacyFilter<br/>agentbox/management-api/middleware/privacy-filter.js:649
    participant OPF as opf-router sidecar<br/>http 127.0.0.1:9092
    participant LD as LinkedDataEncoder.dispatch<br/>agentbox/management-api/middleware/linked-data/encoder.js:117
    participant AA as assertPrivacyFilterApplied<br/>privacy-filter.js:595
    participant Ad as Adapter impl call
    rect rgb(240,240,255)
    Note over Rt,Ad: DOC-DRIFT resolved BY CORRECTION (ADR-2036) - the governing doc's own<br/>THREE-LAYER dispatch claim was the error, retracted at BASELINE-container.md:352.<br/>Observability and privacy wrap the dispatch (metrics.js:125, privacy-filter.js:649),<br/>JSON-LD encoding is a SEPARATE caller action, deliberately, not a third wrapper layer.
    Rt->>WD: instrumentedDispatch(...args)
    WD->>WD: executionId = uris.mint kind event,pubkey,payload
    WD->>PF: privacyWrapped(...args)
    alt slot policy strict (pods and memory, privacy-filter.js:196-197) and sidecar unreachable
        PF->>OPF: redact payload
        OPF--xPF: connection error
        PF-->>WD: throw AdapterWriteRejected, fail-closed 503<br/>privacy-filter.js policy strict
    else slot policy soft (events and beads, privacy-filter.js:198-199) and sidecar unreachable
        PF->>OPF: redact payload
        OPF--xPF: connection error
        PF-->>WD: continue unredacted, fail-open, warn plus counter
    else OPF_MODE off, or slot policy off
        PF->>PF: skip OPF entirely, pass-through, still stamped<br/>privacy-filter.js:223,661-663
    else OPF reachable
        PF->>OPF: redact payload
        OPF-->>PF: redacted text, replaced count
    end
    PF->>PF: stamp WeakSet plus non-enumerable Symbol marker on payload<br/>_markPrivacyApplied privacy-filter.js:149, read back by _hasPrivacyMark :171
    PF-->>WD: result
    WD->>WD: adapterDispatchTotal / adapterDurationSeconds metrics, structured log
    end
    opt route also passes payload to the JSON-LD surface
        Rt->>LD: dispatch({slot, operation, payload, adapterCall})
        LD->>AA: assertPrivacyFilterApplied(payload, slot, logger)
        alt payload carries the privacy mark
            AA-->>LD: pass, no-op
            LD->>LD: validatePayload input-validation limits
            LD->>LD: surface.encode(payload) -> JSON-LD document
            LD->>Ad: adapterCall(payload)
        else payload unmarked (route bypassed wrapWithPrivacyFilter)
            AA-->>LD: throw MiddlewareOrderViolation slot,payloadType<br/>privacy-filter.js:562-571
            LD->>LD: increment opf_middleware_order_violations_total
            alt slot is pods or memory (fail-closed slots, privacy-filter.js:138,613-614)
                LD-->>Rt: throw, request fails
            else other slot
                LD-->>Rt: log and continue, fail-open
            end
        end
    end
    Note over LD: INVARIANT DDD-004 par L08 - privacy redaction completes before the encoder runs, verified<br/>per-dispatch not per-module-load
    Note over Ad: DIVERGENCE BASELINE-container.md:279 - adapter contract versions are STALE<br/>PLACEHOLDERS. pods, memory, events and orchestrator all still declare 1.0.0 despite live<br/>churn, so a breaking change would need a MAJOR bump that has NOT happened. A consumer<br/>cannot tell from the version whether the contract it compiled against still holds.
    Note over Ad: CORRECTED 2026-11-02 (ADR-2035) - connectAdapters races EVERY slot against its OWN<br/>deadline (lifecycle.js:31), and failure and timeout both quarantine the adapter (lifecycle.js:273,296).<br/>They are NOT equally fatal and one slot IS privileged: orchestrator is the only fail-closed slot<br/>(lifecycle.js:75) and aborts startup (lifecycle.js:298-302,329-335). Every other failed slot gets<br/>an off stand-in whose dispatch refuses (lifecycle.js:178,312), and if that cannot be built the slot<br/>stays quarantined and dispatch throws AdapterQuarantined (lifecycle.js:318-326).<br/>toLegacyHealth feeds adapterHealth (server.js:1399), and /ready blocks on any non-off<br/>manifest slot that is not healthy (server.js:518-520).
```

**Drift:** the governing doc's own resolution paragraph still cites `adapters/lifecycle.js:256`, `:274` and the range 292 to 299 (`../project/agentbox/docs/BASELINE-container.md:352`); at the agentbox stamp the first two hold a readiness record and the `reason` assignment, the range holds the late-settle callback's close and the quarantine call (`../project/agentbox/management-api/adapters/lifecycle.js:296`), and the replacement-failed branch is at `../project/agentbox/management-api/adapters/lifecycle.js:318-326`. It also says failure and timeout "no longer have different outcomes", which is true of quarantine but not of startup: `orchestrator` aborts (`../project/agentbox/management-api/adapters/lifecycle.js:75`).
## ES-03.10 Partial convergence: typed operational crossings and remaining RDF identity seams

> **Superseded** by ES-15.4 at a33927b (frozen at 4900ec6).
```mermaid
flowchart TD
    subgraph VC["VisionClaw grammars in live code"]
        G1["urn:visionclaw:* operational URN<br/>src/uri/mod.rs:41 legacy ADR-105"]
        G2["vc:{domain}/{slug} semantic IRI, RDF display / JSON-LD predicate CURIE only<br/>legacy ADR-100"]
        G3["did:nostr:hex plus npub display<br/>src/uri/mod.rs:220"]
        G4["urn:ngm:class / property / axiom IRIs, still minted<br/>crates/visionclaw-adapters/src/oxigraph_ontology_repository.rs:20-25"]
        G5["visionclaw:owner:{npub}/kg/... NOT emitted anywhere in src/ or crates/<br/>legacy ADR-050, superseded by urn:visionclaw:kg pubkey scope"]
    end
    subgraph AB["agentbox grammars in live code"]
        G6["urn:agentbox:kind:scope:local hex-canonical<br/>agentbox/management-api/lib/uris.js:138 legacy ADR-053"]
        G7["did:nostr:hex identity, npub accepted at boundary only<br/>uris.js:208-220, normalised by _normalisePubkey :237-259"]
    end
    G1 -. "cross_from_agentbox, ADR-2025 closed map" .-> G6
    G3 -. "structural round-trip, already converged" .-> G7
    NOTE1["PARTIAL CONVERGENCE: the shared federation-kinds.json governs operational URN crossings<br/>and both translators have typed refusal paths. RDF urn:ngm and semantic display<br/>identities remain separate seams; the historical visionclaw:owner form is not emitted.<br/>Distinct grammars alone are not evidence of a broken join; test each boundary."]
    NOTE2["DIVERGENCE BASELINE-architecture.md:424-425 - identifier grammars unreconciled, DID doc ADR-074-D2prime vs ADR-125 conflict"]
    NOTE3["DELIBERATE REFUSAL: memory needs an explicit ontology elevation target;<br/>unknown kinds are refused. Preserve the raw identifier and refusal reason.<br/>This is a bounded translation contract, not proof that every identifier resolves."]
    NOTE4["PROPOSED 2026-10-30, not implemented: ADR-2157 adds a space-bound room form<br/>urn:visionclaw:room:nip29-hex (IDENTIFIER-taxonomy.md, Proposed section, room table) and ADR-2161 a dataspace<br/>URN plus a federation dataspace kind that amends this closed map (IDENTIFIER-taxonomy.md:203,209,222).<br/>Neither room_from_group nor a dataspace kind exists in src/uri/mod.rs or federation-kinds.json at the stamp.<br/>Today the only live room grammar is room plus sha256-12."]
    G4 -.-> NOTE1
    G2 -.-> NOTE1
    G5 -.-> NOTE2
    G1 -.-> NOTE3
    G1 -.-> NOTE4
```



## ES-03.11 PROPOSED sovereign settlement — one decision, six repositories, nothing live beyond an interim testnet

> **Superseded** by ES-15.5 at a33927b (frozen at 59b1aca).
```mermaid
flowchart TB
    PRD["PROPOSED — PRD-024 Sovereign Settlement, the source record<br/>our own sidestr sidechains are the sole value instrument<br/>agentbox/docs/proposals/sovereign-settlement.md:42"]

    subgraph AB["agentbox — the eight records that implement it, ADR-2096 to ADR-2103: seven proposed, ADR-2097 accepted"]
        A96["ADR-2096 sidechains are the sole value instrument,<br/>ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md:51.<br/>No longer clean-room: ADR-2106 made the crates AGPL derivatives of upstream siding (ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md:61-64)<br/>and ADR-2112 moved them to sidestr-rs (ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md:65-67); rust-bitcoin accepted estate-wide ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md:72"]
        A98["ADR-2098 two new URN kinds chain and asset minted only<br/>through uris.js, plus kind 38420 sidestr-account-binding<br/>ADR-2098-chain-and-asset-urn-kinds-and-the-chain-nostr-plane.md:36,44.<br/>Only chain landed (management-api/lib/uris.js:128); asset is still unminted, ADR-2098:149"]
        A99["ADR-2099 the chain is the ledger of record, a balance<br/>is a UTXO fold and every existing ledger becomes a view<br/>ADR-2099-the-chain-is-the-ledger-of-record.md:33,37"]
    end
    PRD --> AB

    CANON["PROPOSED — VisionFlow canon entry<br/>docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:3<br/>decision_status proposed, implementation_status partial,<br/>activation_status inactive, :5-7"]
    HOST["PROPOSED — host re-sequences ADR-124/128 for bridged assets<br/>only, DELETES FsPaymentStore and moves AnchorConfirmer onto<br/>sidestr-node<br/>ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md:38,43<br/>A 2026-10-01 source qualification records that the sidestr-rs<br/>parity release implements none of it: FsPaymentStore and /pay/*<br/>remain, ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md:83"]
    SPR["PROPOSED — solid-pod-rs ports bitcoin_tx.rs and mrc20.rs<br/>to rust-bitcoin and makes WebLedger a derived chain view<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:51"]
    FRM["PROPOSED — the forum pod-worker D1 ledger is demoted to a<br/>derived, height-stamped view<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:37"]

    AB --> CANON
    AB --> HOST
    AB --> SPR
    AB --> FRM

    INV["CORRECTED 2026-11-02 — not every record is proposed. ADR-2097, the sidestr rail<br/>superseding Lightning-first, is accepted, complete and staged<br/>(ADR-2097-sidestr-rail-supersedes-lightning-first.md:5-7). Every other record carries<br/>decision_status proposed. implementation_status partial: ADR-2096 (ADR-2096:5-6),<br/>ADR-2098 (ADR-2098:5-6), ADR-2103<br/>(ADR-2103-parent-chain-and-header-profile-are-configuration-behind-the-p21-gate.md:5-6),<br/>the canon entry, partial and inactive<br/>(ADR-2012-sidestr-settlement-is-ecosystem-canon.md:5-7), the solid-pod-rs port, partial and staged<br/>(ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:5-7),<br/>and the forum D1 demotion, partial but inactive<br/>(ADR-2012-d1-ledger-becomes-a-chain-view.md:5-7). implementation_status none:<br/>the host at ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md:5-6,<br/>ADR-2099 at ADR-2099-the-chain-is-the-ledger-of-record.md:5-6,<br/>ADR-2100-every-settlement-passes-the-authority-gate.md:5-6,<br/>ADR-2101-federation-topology-and-key-separation.md:5-6 and<br/>ADR-2102-assets-are-bridged-in-rgb-as-a-wrapped-asset.md:5-6."]
    CANON --> INV
    SRCST["PARTIAL, INACTIVE — the canon entry now records that sidestr-rs<br/>publishes seven crates and carries inactive pool, market, EVM and<br/>Hitch code. EVM executes inside a sidestr chain and Hitch speaks to<br/>no Lightning peer, so neither is an estate rail,<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:36-40.<br/>The one running piece is agentbox's interim testnet producer,<br/>mirror and faucet under the sidechain gates, with no sidestr-node,<br/>bridge or port 9097 bind, BASELINE-container.md:284."]
    CANON --> SRCST

    RET["RETIRED — Lightning-first is superseded. x402 and l402 stay<br/>payable false permanently and Lightning may return only as a<br/>bridge on-ramp, never as the planned rail.<br/>agentbox/docs/developer/economy-loop.md:143"]
    PRD --> RET

    KILL["EXTERNAL — the k256-only, zero-rust-bitcoin-dependency posture<br/>is retired estate-wide by ADR-2096 D3, which is why the<br/>solid-pod-rs port is in scope at all.<br/>ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md:72-73"]
    A96 --> KILL
```

## ES-03.12 Three unsynced ledgers, and the derived views they are proposed to become

> **Superseded** by ES-15.5 at a33927b (frozen at 59b1aca).
```mermaid
flowchart LR
    FACT["DIVERGENCE — the estate runs THREE independent did:nostr-keyed<br/>sats ledgers and NONE of them is synced with the others. The host<br/>deposit path is a 501 stub and the crate version pins skew.<br/>agentbox/docs/proposals/sovereign-settlement.md:61"]

    subgraph TODAY["Today — three stores of record"]
        L1["solid-pod-rs StoragePaymentStore (solid-pod-rs-server/src/handlers/pay.rs:130) and WebLedger<br/>(solid-pod-rs/src/payments.rs:283), a stored number mutated by credit and debit<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:43.<br/>At the stamp credit and debit are already pub(crate) (solid-pod-rs/src/payments.rs:565,579)<br/>and an outpoint-keyed credit_by_outpoint is public (solid-pod-rs/src/payments.rs:450)"]
        L2["host FsPaymentStore behind the 402 route set, whose own<br/>deposit handler returns 501 so no value ever entered it<br/>ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md:22-25;<br/>still so at the stamp, pay_handler.rs:202,509,516"]
        L3["forum pod-worker D1 ledger. The ADR describes D1PaymentStore with an atomic<br/>credit and debit pair (ADR-2012-d1-ledger-becomes-a-chain-view.md:22-26); at the stamp<br/>that type is gone: D1Ledger implements the pay_ledger LedgerDb seam<br/>(nostr-bbs-pod-worker/src/payments.rs:61,82; pay_ledger.rs:289) and sats enter only from a confirmed<br/>output credited once by outpoint (nostr-bbs-pod-worker/src/payments.rs:10-11, ADR-2012 D6)"]
    end
    FACT --> TODAY

    CHAIN["PROPOSED — the chain is the ledger of record and a balance<br/>is a UTXO fold rather than a stored number<br/>agentbox/docs/adr/ADR-2099-the-chain-is-the-ledger-of-record.md:33"]
    L1 -->|"PROPOSED: credit and debit leave the public API;<br/>the only credit is a peg-in claim, ADR-2099:37"| CHAIN
    L2 -->|"PROPOSED: deleted outright and replaced by a thin proxy<br/>to the agentbox wallet and chain surfaces, ADR-2111:38"| CHAIN
    L3 -->|"PROPOSED: demoted to a bounded cache whose staleness<br/>bound is an error, ADR-2012-d1-ledger-becomes-a-chain-view.md:48-51"| CHAIN

    INV2["INVARIANT — atomicity is not authority. The forum store settles<br/>atomically and still reconciles with nothing: the record that says<br/>so is the same one that demotes it.<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:27-29"]
    L3 --> INV2

    GATE["OPEN — the payment_settlement authority class is declared today<br/>and currently GATES NOTHING. The settlement pack is what would<br/>give it work to do.<br/>agentbox/docs/developer/economy-loop.md:270"]
    CHAIN --> GATE

    SKEW["DOC-DRIFT — the forum record still reads the host at solid-pod-rs 0.4.0-alpha.15<br/>and the forum at 0.5.0-alpha.7 (ADR-2012-d1-ledger-becomes-a-chain-view.md:28-30),<br/>as does the proposal (sovereign-settlement.md:61). Both are stale: the forum workspace now<br/>requires 0.5.0-alpha.24 (nostr-rust-forum/Cargo.toml:188) and the VisionClaw checkout<br/>0.5.0-alpha.22 (project/Cargo.toml:243). The skew is narrower than recorded, still two<br/>pre-releases apart with the forum now ahead, and no gate compares them. see ES-01.1"]
    TODAY --> SKEW
```
