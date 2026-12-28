---
id: NF-06
title: Agent Control Surface Protocol — kinds 31400-31405, the broker aggregate and its consumers
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: [ADR-2010, ADR-2011, ADR-2013, ADR-2014, ADR-2035]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/kanban.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/ontology_governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0002_governance.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0005_governance_receipts.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0006_augmentation_conditions.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0007_ontology_governance.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/rationale_check.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/board.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/panel_registry.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/views/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/kanban_gate.rs
  - ../nostr-rust-forum/contracts/governance/v1/README.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/governance_contract_golden.rs
  - ../nostr-rust-forum/.github/workflows/ci.yml
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/docs/security/known-findings.md
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/governance_view.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/case_projection.rs
  - ../nostr-rust-forum/crates/nostr-bbs-governance-probe/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-governance-probe/src/main.rs
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md
  - ../nostr-rust-forum/docs/adr/ADR-2035-kanban-agent-columns-close-the-dispatch-loop-through-a-governed-case.md
  - ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, dreamlab-ai-website: e255b2b113ee47d58a0c872c6b4702afc62a46e5}
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** The case routes accept earlier Kanban request shapes. Escalation panels bind to agents and the workers validate the request.

## NF-06.1 The six kinds and their publishers

```mermaid
classDiagram
    class ACSKinds {
        KIND_PANEL_DEFINITION 31400 : nostr-bbs-core/src/governance.rs:27
        KIND_PANEL_STATE 31401 : nostr-bbs-core/src/governance.rs:28
        KIND_ACTION_REQUEST 31402 : nostr-bbs-core/src/governance.rs:29
        KIND_ACTION_RESPONSE 31403 : nostr-bbs-core/src/governance.rs:30
        KIND_PANEL_UPDATE 31404 : nostr-bbs-core/src/governance.rs:31
        KIND_PANEL_RETIRED 31405 : nostr-bbs-core/src/governance.rs:32
        GOVERNANCE_KIND_RANGE 31400..=31405 : nostr-bbs-core/src/governance.rs:34
    }
    class TypedPayloads {
        PanelDefinition : nostr-bbs-core/src/governance.rs:102
        ActionRequest : nostr-bbs-core/src/governance.rs:1227
        ActionResponse : nostr-bbs-core/src/governance.rs:1257
    }
    class RegisteredAgent {
        agent registry record : nostr-bbs-core/src/governance.rs:1356
    }
    ACSKinds --> TypedPayloads
    ACSKinds --> RegisteredAgent

    note for ACSKinds "This repo OWNS the 31400-31405 schema for the estate. Every kind constant is re-exported at crate level so no consumer need hardcode a number nostr-bbs-core/src/lib.rs:161. DEBT: the forum client still does - the board declares its own 31402 and 31403 nostr-bbs-forum-client/src/pages/board.rs:46-47 and the app subscribes with a literal list nostr-bbs-forum-client/src/app.rs:963, as the BBS client does nostr-bbs-bbs-client/src/app.rs:240"
    note for TypedPayloads "DOC-DRIFT: the README table (nostr-rust-forum/README.md:113-118) and this module's own doc table (nostr-bbs-core/src/governance.rs:9-16) name six types, but only THREE have a Rust struct - PanelDefinition, ActionRequest and ActionResponse. PanelState, PanelUpdate and PanelRetired exist as kind constants and doc rows only."
    note for RegisteredAgent "INVARIANT: only kinds 31400, 31401, 31402, 31404 and 31405 are agent-published. 31403 is the HUMAN half - see NF-06.3"
```

## NF-06.2 Addressability and validation

```mermaid
flowchart TB
    V["validate_governance_event<br/>nostr-bbs-core/src/governance.rs:1337"]
    K["(a) kind must be in the governance range<br/>nostr-bbs-core/src/governance.rs:1338 via is_governance_kind nostr-bbs-core/src/governance.rs:1264"]
    D["non-empty d tag required - all six kinds are<br/>NIP-33 parameterised-replaceable nostr-bbs-core/src/governance.rs:1344"]
    NOAUD["no append-only rule remains: validate_governance_event takes the event alone, with no seen_audit_ids set and no duplicate-d error<br/>nostr-bbs-core/src/governance.rs:1337"]
    HELP["Tag helpers<br/>extract_d_tag nostr-bbs-core/src/governance.rs:1268<br/>extract_tag nostr-bbs-core/src/governance.rs:1275<br/>extract_e_tag_with_marker nostr-bbs-core/src/governance.rs:1292<br/>extract_supersedes_target nostr-bbs-core/src/governance.rs:1304<br/>extract_appeal_target nostr-bbs-core/src/governance.rs:1310"]

    V --> K --> D --> NOAUD
    V --> HELP

    N1["INVARIANT: d-tag addressability is what makes a panel replaceable - publish the same d again and<br/>the panel updates in place rather than duplicating nostr-bbs-core/src/governance.rs:1344-1349"]
    N2["Kind 31405 is KIND_PANEL_RETIRED and nothing else: the KIND_GOVERNANCE_AUDIT_LOG alias and the GovernanceEventError::DuplicateAuditEntry variant are gone, so a repeated 31405 d tag is simply a NIP-33 replacement<br/>nostr-bbs-core/src/governance.rs:32, error variants nostr-bbs-core/src/governance.rs:1322-1333"]
    N3["The six kind constants are asserted pairwise distinct and inside the range, which replaces the old alias collision as the guard<br/>nostr-bbs-core/src/governance.rs:2222"]
```

## NF-06.8 D1 projection tables

```mermaid
flowchart TB
    subgraph REGISTRY["who may publish and decide"]
        AR["agent_registry<br/>0002_governance.sql:5, bootstrap nostr-bbs-relay-worker/src/lib.rs:1481<br/>admin-gated upsert governance_api.rs:381"]
        BR["broker_roles<br/>0002_governance.sql:52, bootstrap nostr-bbs-relay-worker/src/lib.rs:1490"]
        CD["case_delegations - scoped to one case<br/>0006_augmentation_conditions.sql:89, bootstrap nostr-bbs-relay-worker/src/lib.rs:1530"]
    end
    subgraph CASES["the case aggregate"]
        BC["broker_cases<br/>0002_governance.sql:17, BROKER_CASES_CREATE_SQL nostr-bbs-relay-worker/src/lib.rs:1138<br/>CASE_UPSERT_SQL nip_handlers.rs:1064<br/>nullable stale_after 0007_ontology_governance.sql:16"]
        BD["broker_decisions<br/>0002_governance.sql:39, BROKER_DECISIONS_CREATE_SQL nostr-bbs-relay-worker/src/lib.rs:1162<br/>outcome and detail written by PROJECTION_DECISION_SQL receipts.rs:185"]
    end
    subgraph RECEIPTS["receipts"]
        GR["governance_receipts<br/>0005_governance_receipts.sql:12, GOVERNANCE_RECEIPTS_CREATE_SQL nostr-bbs-relay-worker/src/lib.rs:1180<br/>application-stage columns 0006_augmentation_conditions.sql:79"]
        CS["case_side_receipts - ageing and expiry, keyed case id and stage<br/>0006_augmentation_conditions.sql:65, bootstrap nostr-bbs-relay-worker/src/lib.rs:1518"]
    end
    AR -->|"opens"| BC
    BC -->|"decided by"| BD
    BR -->|"authorises"| BD
    BC -->|"scoped to one case"| CD
    BC -->|"receipts for"| GR
    BC -->|"ageing and expiry"| CS
```

The auth-worker writes `agent_registry` and `whitelist` through the shared `RELAY_DB`
binding so the relay DO can read the registry at admission with no cross-worker call
(`nostr-bbs-auth-worker/src/governance_api.rs:31`). Migration 0007 is additive and
nullable: a case that is not an ontology proposal has no `stale_after` and is
invisible to the expiry sweep — see NF-06.16.

## NF-06.10 Consumers of the surface

```mermaid
flowchart TB
    RELAY["relay-worker - schema owner and gate"]
    FCADMIN["forum-client /governance/admin<br/>decision card publishes 31403 nostr-bbs-forum-client/src/pages/governance.rs:917<br/>panel actions publish 31403 nostr-bbs-forum-client/src/pages/governance.rs:521"]
    FCMEM["forum-client /governance member view<br/>read-only, no 31403 publish path compiles<br/>nostr-bbs-forum-client/src/pages/governance.rs:39"]
    BOARD["forum-client kanban board<br/>subscribes to 31402 and 31403 only<br/>nostr-bbs-forum-client/src/pages/board.rs:46 nostr-bbs-forum-client/src/pages/board.rs:410"]
    REG["PanelRegistry store<br/>nostr-bbs-client-core/src/stores/panel_registry.rs:212"]
    BBS["bbs-client AgentsView - a second decision surface over the same client-core registry<br/>subscribes 31400-31405 nostr-bbs-bbs-client/src/app.rs:240<br/>signs a 31403 with d, an unmarked e and p nostr-bbs-bbs-client/src/views/governance.rs:256-264<br/>after the same rationale check nostr-bbs-bbs-client/src/views/governance.rs:238"]
    KAN["kanban approval decisions are parsed FROM 31403, bound to the request by<br/>decision_request_link nostr-bbs-core/src/kanban.rs:744, parse nostr-bbs-core/src/kanban.rs:755 nostr-bbs-core/src/kanban.rs:761"]

    RELAY --> FCADMIN & FCMEM & BOARD & BBS
    FCADMIN --> REG
    BBS --> REG
    BOARD --> KAN

    N1["The member view is enforced by COMPOSITION, not by a runtime flag - it mounts components that do<br/>not compile a 31403 publish path nostr-bbs-forum-client/src/pages/governance.rs:36-40"]
    N2["The registry resolves a decision chain to the most recent AUTHORISED 31403; superseded events<br/>remain in the store rather than being deleted nostr-bbs-client-core/src/stores/panel_registry.rs:486"]
    N3["EXTERNAL: the README names one documented estate consumer - VisionClaw's ontology-review workflow - and<br/>says universal production use is not established nostr-rust-forum/README.md:122. Treat a universal human-in-the-loop<br/>surface as the design target, not a claim of many production consumers. See VC-24."]
```

## NF-06.12 Task properties set the escalation boundary — ADR-2011, activation live

```mermaid
flowchart TB
    PANEL["PanelDefinition 31400 declares the task-property triple<br/>tp-verifiability nostr-bbs-core/src/governance.rs:380<br/>tp-reversibility nostr-bbs-core/src/governance.rs:382<br/>tp-stakes nostr-bbs-core/src/governance.rs:384"]
    REQUEST["ActionRequest 31402 may restate the triple<br/>TaskProperties nostr-bbs-core/src/governance.rs:439<br/>from_tags nostr-bbs-core/src/governance.rs:464"]
    MERGE["merge is TIGHTENING ONLY - the result is never looser than the panel<br/>nostr-bbs-core/src/governance.rs:500, over the optional pair<br/>nostr-bbs-core/src/governance.rs:512"]
    TIER["effective_tier - total and pure over four inputs<br/>nostr-bbs-core/src/governance.rs:564"]
    DECL["the agent's own risk_tier is TELEMETRY from here on - it can raise<br/>the tier and never lower it below the properties' floor<br/>nostr-bbs-core/src/governance.rs:557-558"]
    DEF["an entirely unlabelled request folds to the relay's advertised<br/>ESCALATION_DEFAULT_TIER nostr-bbs-core/src/governance.rs:574,<br/>nostr-bbs-relay-worker/wrangler.toml:101"]
    STORE["stored on broker_cases.effective_tier at projection<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:5177,<br/>read back nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:5214"]

    PANEL --> MERGE
    REQUEST --> MERGE
    MERGE --> TIER
    DECL --> TIER
    DEF --> TIER
    TIER --> STORE

    N1["INVARIANT ADR-2011: the OPERATOR's task properties set the escalation boundary, not the agent's own<br/>self-tiering. Both are read, and the tighter wins nostr-bbs-core/src/governance.rs:564-583"]
    N2["INVARIANT tightening only: a request may move a property up the tightness ordering and never down<br/>nostr-bbs-core/src/governance.rs:277, asserted over all 729 pairs<br/>nostr-bbs-core/src/governance.rs:3235"]
    N3["A case projected before migration 0006 carries no effective_tier and imposes nothing<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:567"]
    N4["RiskTier itself fails open: parse of an unlabelled or unrecognised tier falls back to the<br/>Medium default, so DECL is never silently hidden nostr-bbs-core/src/governance.rs:235,253.<br/>Only Low is ever member-suppressed nostr-bbs-core/src/governance.rs:266"]
```

## NF-06.14 Calibration sampling and seeded probes — what the relay actually enforces

```mermaid
flowchart TB
    SUP["is_member_suppressed_effective - a view filter over the EFFECTIVE tier<br/>nostr-bbs-core/src/governance.rs:590"]
    ONLY["only a case the member surface would otherwise HIDE is worth sampling<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:449"]
    CAL["is_calibration_sample - HMAC-SHA256 over the request id<br/>nostr-bbs-core/src/governance.rs:644"]
    KEY["ENV_CALIBRATION_SELECTION_KEY is a SECRET, never a plaintext var<br/>nostr-bbs-core/src/governance.rs:609, nostr-bbs-relay-worker/wrangler.toml:104-107"]
    RATE["rate declared on the panel, default 0.1<br/>nostr-bbs-core/src/governance.rs:122 nostr-bbs-core/src/governance.rs:417"]
    PROBE["a probe tag is honoured ONLY from the panel's registered probe agent<br/>nostr-bbs-core/src/governance.rs:744, dropped from anyone else<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:464-465"]
    BLIND["probe blinding: the tag is filtered at the v3 tag-WRITING trigger, which drops the v1 and v2 writers<br/>nostr-bbs-relay-worker/src/lib.rs:792-794, filter nostr-bbs-relay-worker/src/lib.rs:802; the live schema path<br/>runs the sequence as one D1 batch so the writer swap is atomic nostr-bbs-relay-worker/src/lib.rs:1553-1555"]

    SUP --> ONLY --> CAL
    KEY --> CAL
    RATE --> CAL
    PROBE --> BLIND

    N1["INVARIANT the selection is KEYED. The request id is the 31402 d tag the agent chooses freely, so an<br/>unkeyed digest would let it grind ids until one is never sampled - opting itself out of oversight<br/>nostr-bbs-relay-worker/wrangler.toml:109-112"]
    N2["INVARIANT unset key still samples - silently disabling oversight is treated as the worse failure,<br/>and the relay logs a warning on every projection nostr-bbs-relay-worker/wrangler.toml:116-119"]
    N3["The blinding lives in the tag-writing trigger, not a watcher, because SQLite does not fire a trigger<br/>from inside another trigger without recursive_triggers, which is set nowhere here - the watcher was<br/>read as enforcement and was inert nostr-bbs-relay-worker/src/lib.rs:770-777"]
    N4["DIVERGENCE: what the relay enforces is NARROWER than DDD invariant 7. The tag remains on the raw<br/>signed 31402 served over REQ, because removing it would break the signature both clients verify<br/>strictly - blindness on the rendered surface is the CLIENT's responsibility<br/>nostr-bbs-core/src/governance.rs:406-413"]
    N5["The last purge statement is the one the original migration failed to mirror into the live path, so a<br/>deployed relay kept every probe row it had already indexed nostr-bbs-relay-worker/src/lib.rs:807"]
```

## NF-06.15 Two stale-identity classes the registry closed

```mermaid
flowchart TB
    REG["agent registration wrote the pubkey VERBATIM before this fix<br/>nostr-bbs-auth-worker/src/governance_api.rs:86"]
    LOOK["every other path canonicalises to lowercase, and is_registered_agent<br/>looks up with lower(pubkey)<br/>nostr-bbs-auth-worker/src/governance_api.rs:101-105"]
    BUG["so an agent registered with uppercase hex was written and then NEVER matched<br/>by the lookup that decides whether its governance events are admitted"]
    FIX["canonical_agent_pubkey - validate, then lowercase - now called by register too<br/>nostr-bbs-auth-worker/src/governance_api.rs:108"]
    ECHO["the response echoes what was STORED, not what was sent<br/>nostr-bbs-auth-worker/src/governance_api.rs:396-398"]
    NIP33["client side: NIP-33 replaceability per pubkey and d tag - a replayed OLDER<br/>31400 must not roll back the operator's declaration<br/>nostr-bbs-client-core/src/stores/panel_registry.rs:242"]
    HELD["supersedes_held decides it, and accept_panel_state records the newest<br/>31401 or 31404 per address<br/>nostr-bbs-client-core/src/stores/panel_registry.rs:496<br/>nostr-bbs-client-core/src/stores/panel_registry.rs:199"]

    REG --> LOOK --> BUG --> FIX --> ECHO
    NIP33 --> HELD

    N1["INVARIANT: NIP-98 accepts case-insensitive hex and returns event.pubkey verbatim, and the event id is<br/>recomputed over that string, so the SAME key can legitimately present in two casings and both verify<br/>nostr-bbs-auth-worker/src/governance_api.rs:98-100"]
    N2["Canonicalisation is idempotent and still rejects everything it always rejected - length, non-hex and<br/>a blank name nostr-bbs-auth-worker/src/governance_api.rs:87-91"]
    N3["The registry keeps superseded events rather than deleting them - DecisionView tracks whether each<br/>entry is superseded and whether it is the current effective decision<br/>nostr-bbs-client-core/src/stores/panel_registry.rs:174"]
    N4["DRIFT in-code: the validate_agent_fields doc still says register stores the pubkey as supplied<br/>nostr-bbs-auth-worker/src/governance_api.rs:85, though register now canonicalises<br/>nostr-bbs-auth-worker/src/governance_api.rs:372"]
```

## NF-06.16 Ontology proposal expiry — ADR-2013 stale_after and the cron sweep

```mermaid
sequenceDiagram
    autonumber
    participant REQ as 31402 PatchProposal
    participant PB as plan_request_boundary<br/>nip_handlers.rs:415
    participant OG as ontology_governance<br/>ontology_governance.rs
    participant DB as broker_cases.stale_after
    participant CRON as expire_stale_proposals<br/>cron.rs:757

    REQ->>PB: request tags and content
    PB->>OG: stale_after_from_content ontology_governance.rs:251
    OG-->>PB: Option i64, only for a PatchProposal level tag
    PB->>DB: stale_after copied onto the case at projection<br/>migrations/0007_ontology_governance.sql:16

    loop scheduled Worker cron nostr-bbs-relay-worker/src/lib.rs:1917
        CRON->>DB: SELECT id, stale_after WHERE state IN open / under_review / reopened<br/>AND stale_after IS NOT NULL AND stale_after is before now<br/>cron.rs:771-774
        CRON->>OG: is_expired(stale_after, now) ontology_governance.rs:265
        CRON->>DB: INSERT case_side_receipts (closed without a decision) cron.rs:803-811
        CRON->>DB: UPDATE broker_cases SET state=Closed cron.rs:843
    end

    Note over DB: Expiry is nullable, extraction is gated by a level tag, not panel identity<br/>nip_handlers.rs:475-480, migrations/0007_ontology_governance.sql:16
    Note over CRON: The sweep closes a case to CaseState::Closed nostr-bbs-core/src/governance.rs:1468 -<br/>closed WITHOUT a decision, never a silent Approve or Reject cron.rs:740
    Note over DB: The index is partial on stale_after IS NOT NULL so the sweep's scan carries only ontology<br/>cases, never every case the forum has opened migrations/0007_ontology_governance.sql:19-22
```

## NF-06.17 The decision card and the relay now agree — tier read and request correlation

```mermaid
flowchart TB
    CARD["decision card boundary computed from the signed events<br/>nostr-bbs-forum-client/src/pages/governance.rs:145"]
    TIERIN["effective_tier_in reads broker_cases.effective_tier from the case projection,<br/>answering only for the card's own author nostr-bbs-client-core/src/stores/case_projection.rs:126-136"]
    WITH["with_relay_tier adopts the relay's stored tier wherever it has spoken<br/>nostr-bbs-client-core/src/utils/governance_view.rs:280"]
    GATE["the rationale gate on every control reads that effective tier<br/>nostr-bbs-forum-client/src/pages/governance.rs:968-972"]
    PUB["the card signs d plus an UNMARKED e naming the request<br/>nostr-bbs-forum-client/src/pages/governance.rs:918-922"]
    CORR["correlate: marked request, else appeal target, else first unmarked e<br/>nostr-bbs-relay-worker/src/relay_do/receipts.rs:128-130"]
    UNM["unmarked_tag - fewer than four elements or an empty marker<br/>nostr-bbs-relay-worker/src/relay_do/receipts.rs:159"]
    BIND["the projection still requires that id to equal the case's own nostr_event_id<br/>nostr-bbs-relay-worker/src/relay_do/receipts.rs:126-127"]

    CARD --> WITH
    TIERIN --> WITH --> GATE --> PUB --> CORR
    UNM --> CORR --> BIND

    N1["INVARIANT: an unrecognised stored tier is IGNORED, not parsed - RiskTier::parse maps anything unknown<br/>to Medium, and a garbled column must not loosen a high case<br/>nostr-bbs-client-core/src/utils/governance_view.rs:276-278"]
    N2["INVARIANT: a tag carrying any other marker - supersedes, appeal - is never read as the request, so<br/>the fallback cannot bind a decision to the wrong case nostr-bbs-relay-worker/src/relay_do/receipts.rs:124-127"]
    N3["DRIFT: the CaseProjection field doc still says effective_tier is carried for cross-checking and is<br/>not yet what the surfaces gate on nostr-bbs-client-core/src/stores/case_projection.rs:47-48,<br/>while with_relay_tier now makes it the tier the card gates on"]
    N4["Panel actions such as Acknowledge all alerts now also carry an a tag binding them to THIS<br/>author's panel across republication nostr-bbs-forum-client/src/pages/governance.rs:460<br/>nostr-bbs-forum-client/src/pages/governance.rs:501"]
    N5["INVARIANT since ff5780a: a projection row answers only for the card its author published. The map is keyed<br/>by the d tag the requesting agent chooses, which collides across authors, so a second agent reusing a d would<br/>otherwise inherit the first one's tier and calibration flag case_projection.rs:22-28 - is_by matches created_by<br/>case-insensitively case_projection.rs:57-60, and the card passes its own agent pubkey<br/>nostr-bbs-forum-client/src/pages/governance.rs:145-148"]
```

## NF-06.19 The Jev rationale check — an opt-in advisory beside the decision card

```mermaid
flowchart TB
    FLAG["route exists only while JEV_RATIONALE_CHECK is on; flag_on is false when the variable is absent<br/>nostr-bbs-auth-worker/src/rationale_check.rs:53, route nostr-bbs-auth-worker/src/lib.rs:544"]
    ROUTE["POST /api/governance/cases/ID/rationale-check, NIP-98 authenticated<br/>nostr-bbs-auth-worker/src/rationale_check.rs:257 nostr-bbs-auth-worker/src/rationale_check.rs:269"]
    ROW["reads the case row: title, subject, summary, effective tier, task properties<br/>nostr-bbs-auth-worker/src/rationale_check.rs:279"]
    LOCAL["resolve with local_only read from JEV_RATIONALE_CHECK_LOCAL_ONLY, default off: the proxy or TypeSafe may answer; set to 1 the vendor endpoint is refused and only a declared-local backend is used<br/>nostr-bbs-auth-worker/src/rationale_check.rs:38 nostr-bbs-auth-worker/src/rationale_check.rs:303"]
    ADV["answer is an advisory annotation, authority none, or an unavailable body carrying one reason token<br/>nostr-bbs-auth-worker/src/rationale_check.rs:212 nostr-bbs-auth-worker/src/rationale_check.rs:230"]
    GATE["rationale_required and rationale_satisfied, tier, 31403 signing and probes never read it<br/>nostr-bbs-auth-worker/src/rationale_check.rs:4-5"]

    FLAG --> ROUTE --> ROW --> LOCAL --> ADV
    ADV -.->|"shown next to the card, nothing else"| GATE

    N1["INVARIANT the rubric is the estate-shared ES-05 governance-evidence-quality v1 set, vendored and pinned by sha256 so drift breaks a test<br/>nostr-bbs-auth-worker/src/rationale_check.rs:44"]
    N2["Status: a proposed research candidate with no measured uplift; the library defaults off but the checked-in auth manifest sets JEV_RATIONALE_CHECK=1 and, since the 2026-10-30 pin, leaves locality to the operator switch (off by default), so the route reaches TypeSafe with TYPESAFE_API_KEY (the website overlay deployed Workers from this pin in its run 41028875471, with no receipt for the auth Worker's secret) and answers unavailable only when the switch is 1 without a sovereign endpoint nostr-bbs-auth-worker/wrangler.toml:53-58; no governed path above depends on it"]
```

**Open:** the option is named NF-06-S1-01 in the Jev option record and is documented as a proposed research candidate (`nostr-bbs-auth-worker/src/rationale_check.rs:1`), so whether a reviewer's draft rationale should ever be shaped by a model answer is a decision the record leaves unmade.

**Tension (expiry and delivery, 2026-10-31):** NF-06.16 names the actual SQL states. Closing a case does not retract a decision already stored and broadcast. [ES-13](../estate/13-governance-delivery-and-expiry.md) maps the current consumer boundary, and the [ingress audit](../../estate-review/2026-10-31-governance-ingress.md) records signed local probes and parser defects. Every panel was re-read and re-resolved at nostr-rust-forum c39f41f on 2026-11-02 ([audit](../../estate-review/2026-11-02-forum-clients-agents-search.md)).

## NF-06.20 Content bytes and priority rank — canonical key order and the label map

```mermaid
flowchart TB
    CANON["canonical_json_string writes every object's keys sorted by UTF-16 code unit, arrays in order, no whitespace<br/>nostr-bbs-core/src/governance.rs:1185, sort nostr-bbs-core/src/governance.rs:1198 - the JCS key order, not full JCS"]
    FIELDS["ActionRequest.fields is serialised through it nostr-bbs-core/src/governance.rs:1231 via serialize_canonical<br/>nostr-bbs-core/src/governance.rs:1219; typed structs keep declaration order"]
    USERS["free-form content built the same way: kanban approval request nostr-bbs-core/src/kanban.rs:654, agent intent<br/>nostr-bbs-core/src/kanban.rs:1139, panel action 31403 nostr-bbs-forum-client/src/pages/governance.rs:513,<br/>governance view nostr-bbs-client-core/src/utils/governance_view.rs:87,<br/>BBS decision body nostr-bbs-bbs-client/src/views/governance.rs:250, probe nostr-bbs-governance-probe/src/lib.rs:263 nostr-bbs-governance-probe/src/lib.rs:286"]
    RANK["priority_rank maps the 31402 priority label critical, high, medium, low to 100, 75, 50, 25<br/>nostr-bbs-core/src/governance.rs:212, ranks nostr-bbs-core/src/governance.rs:186; a legacy integer is capped at 100<br/>nostr-bbs-core/src/governance.rs:216; absent or unknown is 50 nostr-bbs-core/src/governance.rs:217"]
    STORE["project_action_request stores that rank in broker_cases.priority<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:5136-5137"]

    CANON --> FIELDS --> USERS
    RANK --> STORE

    N1["INVARIANT: one event, one id in every build - the content bytes no longer depend on whether serde_json's preserve_order<br/>feature is unified into a build. Existing events keep their ids; newly published agent intents serialise with sorted keys."]
    N2["Before 15dcc93 the relay parsed the label as an integer, so every label the client, core and contract publish fell back to 50."]
```
