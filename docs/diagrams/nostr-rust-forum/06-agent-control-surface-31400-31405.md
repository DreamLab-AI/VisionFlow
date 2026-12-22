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
frozen_repositories: [dreamlab-ai-website]
frozen_repositories_note: "2026-12-21. This topic cites the website only in NF-06.18, a frozen panel (superseded by NF-32.13), so what it says of the website is a record at its stamp (dreamlab-ai-website e255b2b); the website kit pin is maintained in NF-32.13. The rest of the topic is maintained."
---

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

## NF-06.3 Publish path — agent asks, human signs

> **Superseded** by ET-03.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent (registered pubkey)
    participant R as relay-worker DO
    participant REG as agent_registry (relay D1)
    participant FC as forum-client, PanelRegistry from client-core
    participant HU as Human admin

    AG->>R: kind 31400 PanelDefinition
    R->>REG: is_registered_agent gate nip_handlers.rs:1443
    R-->>FC: subscription on 31400-31405 nostr-bbs-forum-client/src/app.rs:963
    AG->>R: kind 31402 ActionRequest
    R->>R: project_action_request into broker_cases nip_handlers.rs:5122
    FC->>FC: ingest_event into the panel registry nostr-bbs-forum-client/src/app.rs:969
    FC-->>HU: render the decision card
    HU->>FC: approve / reject on the decision card
    FC->>R: kind 31403 ActionResponse nostr-bbs-forum-client/src/pages/governance.rs:917
    R->>R: admin-or-delegated-reviewer gate nip_handlers.rs:1470 via response_admission nip_handlers.rs:338
    R->>R: correlate reads the request id, falling back to the first unmarked e tag nostr-bbs-relay-worker/src/relay_do/receipts.rs:130
    R->>R: project_action_response nip_handlers.rs:5331
    R-->>AG: subscription on 31403

    Note over R: INVARIANT P1-6+FR6.2: a Decision is a PRIVILEGED act, not a generic member action - kind 31403 from a non-admin, non-delegated-reviewer is blocked outright nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1460-1473
    Note over R: 31403 is EXEMPT from the agent-registry gate - it is the human half of the protocol nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1441
    Note over FC: The published response carries an UNMARKED e-tag naming the request it answers nostr-bbs-forum-client/src/pages/governance.rs:920 - the relay read only a request-marked tag until a5b809e, so every UI decision was stored and never projected - see NF-06.17
```

## NF-06.4 The two gates a governance event must pass at ingress

> **Superseded** by ET-03.1 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    EV["governance-kind event at the relay"]
    G1{"is_governance_kind AND kind != 31403<br/>AND not a kanban approval request<br/>AND not a registered agent<br/>nip_handlers.rs:1440-1443"}
    G2{"response_admission: admin admits any case; a reviewer<br/>admits only a case delegated to them; else blocked (FR6.2)<br/>nip_handlers.rs:1470 via response_admission nip_handlers.rs:338"}
    G3{"a 31403 carrying a supersedes e-tag<br/>supersession_authorised<br/>nip_handlers.rs:1509"}
    OK["saved and projected"]

    EV --> G1
    G1 -->|"unregistered"| B1["blocked: pubkey not in agent registry nip_handlers.rs:1449"]
    G1 -->|"pass"| G2
    G2 -->|"not admitted"| B2["blocked: admin-only governance action response, or<br/>case not delegated to this reviewer nip_handlers.rs:1472"]
    G2 -->|"admitted"| G3
    G3 -->|"unauthorised"| B3["blocked: unauthorised supersession nip_handlers.rs:1512"]
    G3 -->|"pass"| OK

    N1["Kanban exception: a 31402 tagged k=30302 is a MEMBER-initiated ask - may this card enter the<br/>approval-gated column - so it is admitted from any whitelisted author. Every other 31402 remains registry-gated<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1432-1434. Decisions (31403) are admin,<br/>or a reviewer delegated to the case nip_handlers.rs:1460-1467.<br/>DRIFT: the comment at nip_handlers.rs:1435 still says admin-only.<br/>Admitting the ask is safe because column ENTRY is checked separately by the kanban gate nip_handlers.rs:1437-1439 - see NF-06.22"]
    N2["F6 supersession authority: only the ORIGINAL decision's signer, or a human of a strictly higher<br/>governance role, may supersede a published decision - rejected BEFORE the event is saved or<br/>projected nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1505-1512"]
    N3["The whitelist gate ran earlier in the pipeline, so registry membership is an ADDITIONAL<br/>requirement on top of forum membership - see NF-03.4 step 7b"]
```

## NF-06.6 The broker case aggregate — decision outcomes including ADR-2013 Promote/Demote

> **Superseded** by ET-03.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
stateDiagram-v2
    [*] --> Open: 31402 ActionRequest projected<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:5122
    Open --> Decided: 31403 routed through the DecisionOrchestrator<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:627-628
    Decided --> Superseded: 31403 carrying a supersedes e-tag<br/>project_supersession nip_handlers.rs:5731
    Decided --> Reopened: appeal-marked 31402 from the requester<br/>project_appeal nip_handlers.rs:5828, reopen nostr-bbs-core/src/governance.rs:1969-1976
    Superseded --> Reopened: appeal-marked 31402<br/>nostr-bbs-core/src/governance.rs:1975
    Reopened --> Decided: a fresh authorised 31403<br/>projection admits open, under_review or reopened nostr-bbs-relay-worker/src/relay_do/receipts.rs:188
    Decided --> [*]

    note right of Decided
        DecisionOutcome::from_response_content parses the 31403 content JSON into a
        typed outcome nostr-bbs-core/src/governance.rs:1629, with an optional detail
        payload nostr-bbs-core/src/governance.rs:1636 (delegate_to, iri or scope)
        A delegate / promote / precedent outcome reaches its matching CaseState
        instead of the former fixed under_review fallback, while a demote lands in
        Decided because nothing branches on a Demoted state
        nostr-bbs-core/src/governance.rs:1869-1874
    end note
    note right of Open
        INVARIANT self-review forbidden: a broker may not decide their own case -
        CaseError::SelfReview nostr-bbs-core/src/governance.rs:1379, enforced in
        record_decision nostr-bbs-core/src/governance.rs:1831 and again on the
        supersession path nostr-bbs-core/src/governance.rs:1928
    end note
    note right of Superseded
        ADR-2013: Promote raises a corpus subject to status:stable and Demote
        lowers it to status:deprecated - its exact inverse, both carrying the
        subject IRI redundantly with the 31402's own context_url tag so the
        signed decision can never be repointed by a later edit to the request
        nostr-bbs-core/src/governance.rs:1587-1597
    end note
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

## NF-06.9 Agent lifecycle through the auth-worker REST surface

> **Superseded** by ET-12.5 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
sequenceDiagram
    autonumber
    participant AD as Admin (NIP-98)
    participant API as auth-worker governance_api
    participant RD as relay D1 (RELAY_DB)
    participant R as relay-worker admission

    AD->>API: POST /api/governance/agents/register governance_api.rs:355
    API->>RD: INSERT OR REPLACE agent_registry governance_api.rs:381
    AD->>API: POST /api/governance/agents/provision governance_api.rs:434
    API->>RD: whitelist cohort MERGE, never a replace governance_api.rs:466
    API->>RD: agent_registry upsert reusing the same identity governance_api.rs:476
    AD->>API: POST /api/governance/agents/revoke governance_api.rs:503
    API->>RD: UPDATE agent_registry SET active = 0 governance_api.rs:532
    R->>RD: is_registered_agent at every governance-kind admission

    Note over API: Provisioning is a TWO-table act - allowlist write plus registry upsert - so an agent that can publish is also a forum member, issued as one D1 batch so it is all-or-nothing governance_api.rs:420-422 governance_api.rs:490
    Note over API: INVARIANT since 1a26e51 provisioning MERGES the agent cohorts into any row the pubkey already holds, so a re-provision or a human grant is never revoked by it governance_api.rs:429-431 governance_api.rs:464-466
    Note over API: Register, provision, revoke and role grant/revoke are require_admin - list agents, cases, decisions and roles are require_authed - see NF-02.6
    Note over R: EXTERNAL: agents minted their own did:nostr key at spawn in agentbox and were registered here - see AB-11 and ES-04. Agentbox is now private, with Stratum as its public successor nostr-rust-forum/README.md:160
```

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

## NF-06.11 Guarded relay projection and separate consumer receipts

> **Superseded** by ET-03.2 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    RESP["Stored 31403 first-order response, relay OK still means storage<br/>project_action_response nip_handlers.rs:5331"]
    SUP["Stored superseding 31403<br/>project_supersession nip_handlers.rs:5731"]
    APP["Stored appeal-marked 31402<br/>project_appeal nip_handlers.rs:5828"]
    COMMIT["one Commit enum carries the three plans: Response, Supersession, Appeal<br/>nostr-bbs-relay-worker/src/relay_do/receipts.rs:308"]
    CORR["correlate builds the receipt identity from the signed event<br/>receipts::correlate receipts.rs:115"]
    MATCH["apply_with_receipt refuses a plan whose event, case, signer and outcome do not match the correlation: Uncorrelated<br/>receipts.rs:452"]
    ACCEPT["Record relay-accepted receipt by full event ID; a completed receipt is not re-run"]
    SQLR["Response: INSERT decision only if request, prior state, latest decision and receipt match, then case UPDATE, then receipt UPDATE"]
    SQLS["Supersession: four statements, each conditional on the previous changing one row: decision INSERT, superseded_by mark, case to superseded, receipt<br/>receipts.rs:234 receipts.rs:242 receipts.rs:244"]
    SQLA["Appeal: reopen only for the case creator, case-insensitively, in a terminal state, with the cited decision on the same case<br/>receipts.rs:283"]
    CHECK["Affected-row counts must all equal one, else projection-failed"]
    LIMIT["Relay projection receipt is not external application proof<br/>Agentbox and VisionClaw retain separate bound consumer records"]

    RESP & SUP & APP --> COMMIT --> CORR --> MATCH --> ACCEPT
    ACCEPT --> SQLR & SQLS & SQLA --> CHECK --> LIMIT

    N1["The supersedable states are held identical to the IN list in the SQL by a test: decided, delegated, promoted, precedent, superseded, reopened<br/>receipts.rs:219"]
    N2["INVARIANT a supersession and an appeal run the same stage machine as a first-order response, so none of the three can half-apply: the earlier gap where only project_action_response was receipt-wired is closed<br/>receipts.rs:452"]
```

**Open:** an appeal receipt binds only the signed event, the appellant and the cited decision, because the receipt's `case_id` is the appeal's `d` tag "until ADR-2024 gives the appeal its own `case` correlation" (`nostr-bbs-relay-worker/src/relay_do/receipts.rs:337`), and no ADR-2024 record exists in `docs/adr/` at this revision (`docs/security/known-findings.md:47` lists KF-12 as partially fixed).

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

## NF-06.13 Who may decide a 31403, and what a consequential decision must carry

> **Superseded** by ET-03.1 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
sequenceDiagram
    autonumber
    participant H as Human or script
    participant R as relay admission<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1460
    participant D1 as broker_roles and case_delegations
    participant AD as response_admission<br/>nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:338
    participant RA as check_rationale<br/>nostr-bbs-core/src/governance.rs:813

    H->>R: signed kind 31403
    R->>R: extract the case id from the d tag nip_handlers.rs:1461
    R->>D1: is_reviewer nip_handlers.rs:5226
    R->>D1: is_delegated_for_case nip_handlers.rs:5250
    R->>AD: is_admin, is_reviewer, delegated for THIS case
    AD-->>R: Admit, BlockedNotAuthorised or BlockedNotDelegated nip_handlers.rs:344 nip_handlers.rs:347 nip_handlers.rs:352
    R->>D1: case_effective_tier nip_handlers.rs:1484
    R->>RA: effective tier, action, reasoning nip_handlers.rs:1488
    RA-->>R: rationale_required when High or Critical and the words are missing nostr-bbs-core/src/governance.rs:813 nostr-bbs-core/src/governance.rs:779-782
    R-->>H: OK false with the refusal reason nip_handlers.rs:1472

    Note over R: INVARIANT FR2.2 is enforced at the RELAY, before save_event, because a 31403 is a signed event any client or script can publish directly - a rule that lives only in the forum UI is a suggestion nostr-bbs-core/src/governance.rs:805-809
    Note over RA: Nothing ever FILLS IN a rationale - absence is refused, never papered over nostr-bbs-core/src/governance.rs:810
    Note over RA: The minimum is 20 Unicode SCALARS, not bytes, so a rationale in a multi-byte script is not asked for more words nostr-bbs-core/src/governance.rs:759
    Note over RA: Approve, reject, amend, delegate and - since d5f6308 - promote and demote are gated - only precedent, a scope note on an already-decided case, is not nostr-bbs-core/src/governance.rs:786-793
    Note over AD: One token for both refusals deliberately - telling an unauthorised caller HOW CLOSE they were tells them nothing useful nostr-bbs-core/src/governance.rs:775-778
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

## NF-06.18 The M4 probe suite and what live activation does not establish
> **Superseded** by NF-32.13 at 5dc4c64 (frozen at de31aaa6e6c6).

```mermaid
flowchart TB
    SUITE["nostr-bbs-governance-probe - the ADR-2011 M4 suite: pure verdicts in the library,<br/>sockets in the binary nostr-bbs-governance-probe/src/lib.rs:1-8"]
    OWN["probes live on their own panel and never need the owner's key<br/>nostr-bbs-governance-probe/src/lib.rs:12-19, PANEL_D nostr-bbs-governance-probe/src/lib.rs:58"]
    TABLE["P01 to P11 - NIP-11 posture, routes, effective_tier stamped high, probe tag blinding,<br/>rationale refusal, system decider refusal, withdrawal nostr-bbs-governance-probe/src/lib.rs:23-35"]
    NOTRUN["NotRun never counts as a pass nostr-bbs-governance-probe/src/lib.rs:43-45"]
    BIN["the binary reads the signing key from a named variable and never prints it<br/>nostr-bbs-governance-probe/src/main.rs:10-11"]
    LIVE["ADR-2011 activation live: run 20261002t132144z passed 11 of 11 on the edge<br/>docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md:193"]
    REC["ADR-2010 activation staged on the same run - the refusal path is live, the commit path is not<br/>docs/adr/ADR-2010-durable-governance-outcome-receipts.md:7, docs/adr/ADR-2010-durable-governance-outcome-receipts.md:153"]
    PIN["the kit pin is now fd31193, a descendant of 9c36b60, 8a5cf81 and ebcfaa2 and so of the correlation fix a5b809e<br/>../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md:30"]

    SUITE --> OWN --> TABLE --> NOTRUN
    SUITE --> BIN
    TABLE --> LIVE --> REC
    PIN --> REC

    N1["OPEN: the requesting agent holds the admin flag, and the relay tells a human from a system by the<br/>31403's own decided_by - so the boundary is as strong as the admin list; not exercised live, on purpose<br/>docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md:201"]
    N2["OPEN: no human has yet decided a high-tier case; the owner's first such 31403 at projection-committed<br/>is what closes ADR-2010 docs/adr/ADR-2010-durable-governance-outcome-receipts.md:157"]
    N3["Resolved 13cbe6c: ADR-2010 now records the correlation fix as on the edge, pinned through 341c5d2<br/>docs/adr/ADR-2010-durable-governance-outcome-receipts.md:155"]
    N4["Probe cases persist as open broker_cases rows after withdrawal, identifiable by subject_kind m4-probe<br/>docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md:204"]
    N5["Resolved at dreamlab 4935b6c, pin since advanced to fd31193: the kit record then pinned 9c36b60 and now pins fd31193 in its SHA column and CANONICAL_KIT_SHA (branch column main at fd31193, tag v1.0.0-beta.21-rc.3);<br/>the 9c36b60 paragraph still describes the env-driven Jev local-only switches that pin brought<br/>../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md:26, :62"]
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

## NF-06.21 The contract as data — golden files generated from the crate

> **Superseded** by ET-13.5 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    AUTH["nostr-bbs-core is the contract's only author - the files are generated from it, never edited by hand<br/>governance/v1/README.md:3-5, governance_contract_golden.rs:1-8"]
    FILES["one signed, fully populated example per kind, the content key-order vectors and manifest.json<br/>with tags, enums and numeric rules such as the minimum rationale governance/v1/README.md:9-11"]
    BUILD["each example is signed deterministically, verified, and passed through validate_governance_event<br/>governance_contract_golden.rs:70-71"]
    BIND["the example 31403 binds to its 31402 by e AND by an equal d, exactly as the apply path checks<br/>governance_contract_golden.rs:528-530"]
    STALE["governance_golden_files_match_the_crate compares byte for byte and fails on any stale file<br/>governance_contract_golden.rs:572, governance_contract_golden.rs:604-606"]
    COVER["every kind in 31400-31405 has exactly one example governance_contract_golden.rs:612-615"]
    CI["run by the hard-gate CI job cargo test --workspace ci.yml:118"]
    ORDER["key-order tests run with preserve_order on, the build a workspace run produces<br/>nostr-bbs-core/Cargo.toml:64-66"]

    AUTH --> FILES
    BUILD --> FILES
    BIND --> BUILD
    FILES --> STALE --> CI
    COVER --> STALE
    ORDER --> STALE

    N1["INVARIANT: a breaking change belongs in a new v2 directory, never an edit to v1 governance/v1/README.md:68-69"]
    N2["A broken key order still verifies, because each producer signs its own bytes - what is lost is one id<br/>for one content governance/v1/README.md:39-40. The rule binds 31401 and 31404 bodies too,<br/>for which core has no typed struct - see NF-06.1"]
```

**Drift:** the contract still names agentbox (JavaScript) as the consumer that copies the directory and loads `manifest.json` (`contracts/governance/v1/README.md:54-56`), while the forum's own README records that Agentbox is now a private repository with Stratum as its public successor (`nostr-rust-forum/README.md:160`); the record does not say who consumes the copied directory today.

## NF-06.22 Kanban approvals — a relay gate over raw events, and a decision that never joins its case

> **Superseded** by ET-12.6 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    ASK["member-signed kanban 31402 ask, admitted past the registry gate<br/>is_kanban_approval_request nostr-bbs-core/src/kanban.rs:611"]
    DEC["admin 31403 decision with a fresh RANDOM d, an e naming the request<br/>nostr-bbs-core/src/kanban.rs:688-689"]
    APPLIES["gate consulted only for a non-admin card version 30302<br/>kanban_gate.rs:209-210, wired at nip_handlers.rs:1835-1836"]
    RULE["check_approved_entry: prior pending_move names a stored kanban 31402 for the same board,<br/>card and column, an admin approved it, the decider is not the requester, the approval unspent<br/>kanban_gate.rs:5-9, nostr-bbs-core/src/kanban.rs:965, self-review nostr-bbs-core/src/kanban.rs:998-999"]
    RAW["reads the RAW stored 31402 and 31403 events, not the governance projection<br/>kanban_gate.rs:11-15"]
    MODE["KANBAN_APPROVAL_GATE warn by default and for unknown values: log and store as before;<br/>enforce refuses kanban_gate.rs:22-25, nip_handlers.rs:1840-1853, shipped as warn nostr-bbs-relay-worker/wrangler.toml:29"]
    CORR["correlate takes a 31403's case id from its d tag<br/>nostr-bbs-relay-worker/src/relay_do/receipts.rs:116"]
    NEVER["so a kanban decision joins no case: the case stays open, no broker_decisions row,<br/>no FR2.2 rationale check - pinned by a test written to fail when fixed kanban_gate.rs:1341-1355"]

    ASK --> RULE
    DEC --> RAW --> RULE
    APPLIES --> RULE --> MODE
    DEC --> CORR --> NEVER

    N1["Contrast NF-06.21: the contract's own example 31403 carries its request's d<br/>governance_contract_golden.rs:530; the kanban producer in the same crate does not"]
    N2["A non-admin kind 5 that would revert a card into an approval column is gated the same way<br/>nip_handlers.rs:1816-1817"]
```

**Debt:** KF-37 is open: fixing it means giving the kanban 31403 its request's `d`, a wire change the finding says needs its own ADR or an ADR-2010 amendment (`docs/security/known-findings.md:121`). Until then ADR-2035's governed-case loop cannot produce an `applied` receipt for a kanban decision.

**Drift:** ADR-2035's context still says the approval-column gate exists only in the client (`ADR-2035-kanban-agent-columns-close-the-dispatch-loop-through-a-governed-case.md:24`); the relay gate exists, but in `warn`, so KF-36 closes only when an operator switches to `enforce` (`docs/security/known-findings.md:120`).
