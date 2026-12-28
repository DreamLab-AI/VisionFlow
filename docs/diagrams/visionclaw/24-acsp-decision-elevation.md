---
id: VC-24
title: ACSP — governed decision/elevation pipeline
area: visionclaw
aliases:
  VC-24.13: VC-24.14
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2006, ADR-2093, ADR-2101, ADR-2110, ADR-2148]
sources:
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/services/kpi_compute.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/adapters/decision_elevation_store.rs
  - ../project/src/services/decision_elevation.rs
  - ../project/src/services/decision_service.rs
  - ../project/src/services/broker_events.rs
  - ../project/src/services/proposal_spine.rs
  - ../project/src/services/nostr_bead_publisher.rs
  - ../project/src/services/nostr_bridge.rs
  - ../project/src/services/acsp/client.rs
  - ../project/src/services/acsp/events.rs
  - ../project/src/services/acsp/mod.rs
  - ../project/src/services/acsp/key_file.rs
  - ../project/src/services/ontology_enrichment_service.rs
  - ../project/src/adapters/sqlite_enrichment_repository.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/utils/agent_key.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/docs/reference/configuration.md
  - ../project/docker-compose.unified.yml
  - ../project/scripts/launch.sh
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/adr/ADR-2148-enable-local-typed-decisions.md
  - ../project/crates/visionclaw-jev/src/proposal_triage.rs
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/agentbox/agentbox.toml
  - ../project/client/src/features/control-center/governance/brokerCaseQueue.ts
  - ../project/src/web_contract/ledger.rs
  - ../project/src/web_contract/reducer.rs
  - ../project/src/web_contract/ritual.rs
  - ../project/src/web_contract/state.rs
  - ../project/src/web_contract/trail.rs
  - ../project/src/app_state.rs
  - ../project/src/services/ontology_mutation_service.rs
  - ../project/src/services/voice_intent_client.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, agentbox: ca07b59603137ca76159634cf664a622c34ab9ec}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox ca07b59) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** The approver list distinguishes human and custodial keys. Drafts identify the accountable key and hidden-page links are filtered.

## For developers

ACSP is the governed path from an enrichment proposal or an agent finding to a recorded decision. The `ElevationActor` drafts a page and follows a pull request to merge, a parallel `DecisionElevationActor` handles typed decisions, and Nostr governance events (kinds 31400-31405) publish the outcome. Re-stamped at ec785afa9 with no mechanism change in the cited sources. At a33927b16 the cited elevation and decision code only shifted (vault parsing now names its visibility rule, and `commit_quads` is documented as the single governed write door rather than the only writer of the asserted graph), so citations were re-anchored; the configuration reference now documents a Stratum decision route whose launcher default still points at the Agentbox proxy (VC-24.14), and VC-24.3 now records that both decide routes take the decider from the request body.

## For the business

Changes that matter to the shared knowledge base are proposed, reviewed and recorded as decisions, never applied silently. The outcome of each decision is published as a signed governance event.

## VC-24.10 web_contract layer structure (reducer/state/ledger/trail/ritual)

```mermaid
flowchart TB
    subgraph L1["Layer 1 - Reducer - web_contract/reducer.rs"]
        TR["trait ContractReducer<br/>reducer.rs:69 validate + transition"]
        RE["ReducerError<br/>reducer.rs:32"]
    end
    subgraph L2["Layer 2 - State - web_contract/state.rs"]
        CS["CanonicalState<br/>state.rs:30 canonical_json + state_hash SHA-256"]
    end
    subgraph L3["Layer 3 - Ledger - web_contract/ledger.rs"]
        LE["Ledger / LedgerEntry<br/>ledger.rs:28,41 balance_sats integer-only"]
    end
    subgraph L4["Layer 4 - Trail - web_contract/trail.rs"]
        GM["GitMark 5-key envelope VERBATIM<br/>trail.rs:102 at-id genesis nick package repository"]
        BT["Blocktrails over solid-pod-rs Blocktrail<br/>trail.rs:184 walked by walk_blocktrail<br/>recomputed keys x(P_i) from pubkeyBase<br/>ritual.rs:215 verify_trail verdicts<br/>verified confirmed partial"]
    end
    subgraph RIT["Ritual + verify - web_contract/ritual.rs"]
        TL["TrustLevel L0/L1Anchored/L2/L3<br/>ritual.rs:81 gate() HARD-REFUSES L2/L3<br/>accepts() ritual.rs:119 L0 confirmed+<br/>L1 only verified"]
        CH["Checks registry run_all<br/>ritual.rs:147,157"]
        VF["verify() ritual.rs:362<br/>trail_ok = well_formed AND accepts(verdict)<br/>ritual.rs:386"]
    end
    TR -->|transition output| CS
    CS -->|hashed into| GM
    TR -->|balances recomputed| LE
    GM -->|commit SHA chained by| BT
    VF -->|1 recompute reducer replay genesis..event log| TR
    VF -->|2 replay ledger == stored ledger.json| LE
    VF -->|3 assert git-clean vs last gitmark commit SHA| GM
    VF -->|4 walk EVERY mark not tip only - each output key x of P_i recomputed,<br/>each mark spends its predecessor, each confirmed - reordered states derive<br/>different keys so the walk refuses| BT
    CH -->|3-gate registry| VF
    TL -->|capability gate| VF
    Note1["Note: this is the ADR-124/128 web-ledger contract<br/>layer (legacy numbering, not in the 20xx governing<br/>pack) - the deploy/verify ritual for gitmark.json /<br/>blocktrails.json payment contracts. It is NOT part of<br/>the ACSP proposal/case state machine (VC-24.1-24.6;<br/>panel number seven is unused);<br/>included here only because the brief names it as a<br/>governance-adjacent entry point under src/"]
```

## VC-24.12 Decision-page OKF/vault frontmatter — draft, wikilinks and the read-back

```mermaid
flowchart TB
    DEC["ElevatedDecision (from VC-24.6)"] --> DRAFT["draft_decision_page<br/>decision_elevation.rs:257"]
    SLUG["decision_slug summary-slug + 12hex urn tail<br/>decision_elevation.rs:152"] --> DRAFT
    DRAFT --> KEYS["DECISION_RELATION_KEYS causes precedes<br/>influences informed-by regulated-by<br/>decision_elevation.rs:186"]
    KEYS --> WL["wikilinks - each dl edge target wrapped<br/>as double-bracket link, empty set emits<br/>no key at all<br/>decision_elevation.rs:207"]
    WL --> META["vault.PageMeta type=Individual resource=decision_urn<br/>status=draft generated.by=agent_did<br/>extra_lists=BTreeMap key to wikilinks<br/>decision_elevation.rs:282-297, 323"]
    META --> RENDER["vault.render_page meta + body<br/>decision_elevation.rs:318"]
    RENDER --> PAGE["knowledge/decisions/&lt;slug&gt;.md (DECISIONS_DIR, flat vault root)<br/>frontmatter Properties, NOT a fenced JSON-LD block"]
    PAGE --> PARSE["parse_decision_page - type==Individual AND<br/>resource starts urn:agentbox:decision: required,<br/>else None (rejects class pages)<br/>decision_elevation.rs:360"]
    PARSE --> UNWL["unwikilink - strips brackets back to bare URNs<br/>per DECISION_RELATION_KEYS entry<br/>decision_elevation.rs:217"]
    UNWL --> IN["DecisionInput caused precedent_for influenced<br/>considered_inputs governed_by, rehydrated"]
    Note1["INVARIANT: the mapping is authoring-only - build_decision_quads still<br/>emits the same dl: predicates from DecisionInput regardless of how the<br/>page spells the edge, so this table decides HOW an edge is written,<br/>never WHAT it means in the graph. decision_elevation.rs:165-173"]
    Note2["DOC-DRIFT resolved: earlier VC-24 draft cited a JSON-LD fenced-block<br/>format for both class pages and decision pages. Both now emit vault<br/>YAML frontmatter (OKF Properties) - class pages via<br/>elevation_actor.rs:510 draft_class_page (see VC-23.9), decision<br/>pages via this module. Neither path writes a fenced JSON-LD block."]
```

## VC-24.14 GET /api/broker/inbox — opt-in Jev proposal triage, the docs now state the local-only default
```mermaid
sequenceDiagram
    autonumber
    participant BR as agentbox broker-bridge
    participant H as inbox<br/>handlers/broker_inbox_handler.rs:228
    participant ST as store::all projection over SqliteEnrichmentRepository<br/>handlers/enrichment_proposals_handler.rs:820
    participant TR as assemble_inbox<br/>handlers/broker_inbox_handler.rs:197
    participant JV as visionclaw_jev proposal_triage<br/>broker_inbox_handler.rs:44
    Note over BR: EXTERNAL: Agentbox side frozen at ca07b5960. Agentbox is retired, Stratum is now the agent runtime

    BR->>H: GET /api/broker/inbox - scope wrapped in RequireAuth::power_user, service credential accepted<br/>broker_inbox_handler.rs:259-263
    H->>ST: store::all - up to 500 proposals via repo.list, the bridge filters category and status itself<br/>broker_inbox_handler.rs:229 handlers/enrichment_proposals_handler.rs:820-831
    H->>TR: assemble_inbox(proposals, jev_triage())<br/>broker_inbox_handler.rs:230
    alt Jev unconfigured, item off or no endpoint - library default off, Compose sets VISIONCLAW_JEV=1 at docker-compose.unified.yml:24 (jev_triage resolves to None once via OnceLock)
        TR-->>H: plain projection, same cases, same order, no jev key<br/>broker_inbox_handler.rs:151-172, :202-205
    else triage state present
        TR->>JV: triage_queue over facts for pending or claimed cases only<br/>broker_inbox_handler.rs:174-177, :206-208
        JV-->>TR: ordered proposals plus per-case annotation, a fallback leaves the case unannotated
        TR-->>H: cases ordered by triage priority within the slots annotated cases already occupy<br/>broker_inbox_handler.rs:193-196, :209-217
    end
    H-->>BR: 200 {cases, total} - total is the unfiltered proposal count<br/>broker_inbox_handler.rs:218, :235
    Note over JV,H: INVARIANT: Jev annotates and orders only - it never approves, rejects or promotes, and the decide route (VC-24.3), signed decisions and receipts are untouched.<br/>crates/visionclaw-jev/src/proposal_triage.rs:8-10
    Note over TR,JV: CHANGED 2026-11-16 (routing, owner ruling): ALLOW_CLOUD now defaults to 0<br/>(docker-compose.unified.yml:25, docs/adr/ADR-2148-enable-local-typed-decisions.md:114)<br/>and BACKEND_LOCAL stays 0 (docker-compose.unified.yml:11), so PROPOSAL_TRIAGE, local-only in code<br/>(Item::local_only crates/visionclaw-jev/src/config.rs:155-160), is not declared local<br/>(config.rs:316-318) and resolves no endpoint (refusal :340-342). By default the inbox<br/>takes the plain projection and the private proposal text does not leave.<br/>The agentbox proxy backend is now laya, local (agentbox.toml:914), but VisionClaw is not told so.<br/>docs/reference/configuration.md:431-439 now says the same: the local-only items take the proxy<br/>only on a backend declared local, ALLOW_CLOUD=1 being the explicit cloud opt-in.<br/>VisionClaw ADR-2148 is accepted / complete / live<br/>(docs/adr/ADR-2148-enable-local-typed-decisions.md:5-7), the agentbox rebuild and the host recreate<br/>both happened (docs/adr/ADR-2148-enable-local-typed-decisions.md:81-91).<br/>docs/BASELINE-architecture.md:57-63 agrees, live since the host recreate,<br/>and now gives ALLOW_CLOUD default 0
    Note over TR,JV: At a33927b16 the docs add a Stratum route: STRATUM_DECISIONS=local pins the clients to laya-typed-decisions<br/>(docs/reference/configuration.md:419-423), but the launcher default is external (scripts/launch.sh:414-415),<br/>which keeps the Compose endpoint default http://agentbox:8094/v1/systemone (docker-compose.unified.yml:9)
    Note over H,ST: DEBT: total is proposals.len() after store::all, which is capped at ALL_LIMIT 500 rows newest-updated first, so total is not the table size once more than 500 proposals exist<br/>handlers/enrichment_proposals_handler.rs:816-823, handlers/broker_inbox_handler.rs:201
```

**What it shows.** Successor to the former VC-24.13, re-read at visionclaw bc6ac309e. Both drifts it recorded are closed by VisionClaw PR #50: the configuration reference (`../project/docs/reference/configuration.md:431-439`) and the baseline (`../project/docs/BASELINE-architecture.md:57-63`) now say that ALLOW_CLOUD defaults to 0, so by default proposal triage takes the plain projection. The route, the projection and the triage path are unchanged.

**Debt:** the launcher's default decision route is still the retired Agentbox System One proxy. `STRATUM_DECISIONS` defaults to `external` (`../project/scripts/launch.sh:414-415`), which adds no overlay, so the shared environment keeps `AGENTBOX_SYSTEM_ONE_ENDPOINT` at `http://agentbox:8094/v1/systemone` (`../project/docker-compose.unified.yml:9`). Only `STRATUM_DECISIONS=local` routes to the Stratum provider (`../project/docs/reference/configuration.md:419-423`). What would close it: make the Stratum route the default, or point the endpoint default at a Stratum service.
