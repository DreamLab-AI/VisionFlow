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
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-03.3 agentbox urn:agentbox grammar - 21 kinds (uris.js KINDS)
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
## ES-03.5 bc20-provenance-bridge.js: forward policy and reversible identity recovery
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
    NOTE_DIFF["RESOLVED ADR-2061 (2026-09-05): both translators now derive this map from one versioned artefact<br/>schema/federation-kinds.json, now v1.1.0 (the bump added an event_kinds section; the 21 kind rows are unchanged),<br/>is read at load, bc20-provenance-bridge.js:112-115, and embedded in Rust with include_str!<br/>A paired fixture asserts per-kind agreement on crossed versus refused and on the target grammar<br/>Recorded, not re-run here: flipping memory failed 3 of 50 jest and 4 of 82 cargo uri cases,<br/>ADR-2061-federation-kind-map-parity.md:196-203"]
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
## ES-03.7 uris.js mint(): alt for every MalformedUri throw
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
    Note over Rt,Ad: DOC-DRIFT RESOLVED BY CORRECTION (ADR-2036) - the governing doc's own<br/>THREE-LAYER dispatch claim was the error, retracted at BASELINE-container.md:352.<br/>Observability and privacy wrap the dispatch (metrics.js:125, privacy-filter.js:649),<br/>JSON-LD encoding is a SEPARATE caller action, deliberately, not a third wrapper layer.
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
