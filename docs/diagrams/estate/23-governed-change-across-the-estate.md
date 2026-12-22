---
id: ES-23
title: Governed change across the estate — the human-signed decision, where it binds and where it does not
area: estate
governing:
  - README.md
  - docs/current-focus.md
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md
adrs: [visionflow:ADR-2010, visionflow:ADR-2011, visionflow:ADR-2026, nostr-rust-forum:ADR-2010, nostr-rust-forum:ADR-2011, nostr-rust-forum:ADR-2013, visionclaw:ADR-2110, visionclaw:ADR-2006]
sources:
  - README.md
  - docs/current-focus.md
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md
  - docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md
  - docs/diagrams/agentbox-to-stratum.md
  - docs/open-work/register.jsonl
  - ../project/src/main.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/services/role_store.rs
  - ../project/src/models/rbac.rs
  - ../project/src/services/acsp/client.rs
  - ../project/src/services/acsp/events.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/Cargo.toml
  - ../project/docker-compose.unified.yml
  - ../project/docs/adr/ADR-2110-augmentation-conditions-visionclaw-substrate.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/ontology_governance.rs
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md
  - ../stratum/docs/design/knowledge-and-history.md
  - ../stratum/docs/design/PRD.md
verified_commit: {visionflow: b192b4d170df1405b4a8b96c80dc0786ef125f0c, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, stratum: 1cef32058feffe5a6c69add38b68809b861247d9}
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## ES-23.1 The rule, and the three ways a shared fact changes today

> **Superseded** by ET-01.4 at 57e2960 (frozen at b192b4d170df).

```mermaid
flowchart TB
    RULE["THE RULE — a shared fact changes only when an applied change cites a human-signed<br/>decision (kind 31403) bound to an agent-signed proposal (kind 31402), and the forum's<br/>governance contract is the one definition of those events<br/>README.md:17, current-focus.md:31 (design intent, not yet an enforced invariant)"]
    subgraph HOLDS["Path A — holds: forum-signed elevation, see ES-23.2"]
        direction TB
        A1["ElevationActor signs a 31402 with its panel key and journals the exact bytes<br/>elevation_actor.rs:1294, client.rs:134-140"]
        A2["forum relay: 31402 only from the agent_registry, 31403 only from an admin<br/>or a reviewer the case was delegated to, nip_handlers.rs:1440-1449, :1470"]
        A3["VisionClaw accepts a 31403 only when its e tag names the journalled request<br/>and its d tag matches, client.rs:192-197, client.rs:267-275"]
        A4["applied change: an ontology pull request after the EL++ gate,<br/>its decision record keyed on the signed event id<br/>elevation_actor.rs:1490, :1543, :1727"]
        A1 --> A2 --> A3 --> A4
    end
    REST["Paths B and C: decisions taken over REST<br/>see ET-01.4 for how they are drawn now"]
    RULE --> HOLDS
    RULE -.->|"a design intent there, not yet an enforced invariant"| REST
    STR["Stratum: no 31400-31405 producer or consumer in code. Forum-admin decisions with<br/>patch_digest and base_revision pinned in 31402 fields are planned for Step 5 (R18)<br/>knowledge-and-history.md:30, PRD.md:63"]
    RULE -.->|"planned, not built"| STR
```

**Open (rule vs VisionClaw main):** README and current focus state the rule (`README.md:17`, `docs/current-focus.md:31`) as a design intent. The routes that take a decision over REST are being changed; ET-01.4 draws them as they stand on the review branch.

**Open (Stratum):** Stratum signs and consumes no governance kind; its design defers forum-mediated apply to Step 5 (`../stratum/docs/design/knowledge-and-history.md:30`, `../stratum/docs/design/PRD.md:63`) and ADR-2026 lists the approval and elevation flow as not carried (`docs/adr/ADR-2026-agentbox-to-stratum.md:47`).

## ES-23.2 Path A — the forum-signed elevation, request to applied change

> **Superseded** by ET-01.1 at 57e2960 (frozen at b192b4d170df).

```mermaid
sequenceDiagram
    autonumber
    participant EA as ElevationActor<br/>elevation_actor.rs:1294
    participant CL as AcspClient<br/>client.rs:164
    participant RL as forum relay<br/>nip_handlers.rs:1440
    participant RC as receipts and projection<br/>receipts.rs:185
    participant ADM as admin in the forum client
    participant GT as EL++ gate and PR<br/>elevation_actor.rs:1490

    EA->>CL: publish a 31402, d vc-elev-..., signed with the panel key
    CL->>CL: journal the exact signed request before publishing, client.rs:134-140
    CL->>RL: EVENT 31402
    RL->>RL: governance kinds other than 31403 only from the agent_registry, nip_handlers.rs:1440-1449
    RL->>RC: stored, projected into broker_cases as the case's own nostr_event_id
    ADM->>RL: EVENT 31403 with d case and an e tag naming the request
    RL->>RL: admin, or reviewer delegated this case, else refused, nip_handlers.rs:1470
    RL->>RL: rationale gate on the case's effective tier, nip_handlers.rs:1488
    RL->>RL: save and broadcast, nip_handlers.rs:1966
    RL->>RC: project, nip_handlers.rs:2081
    RC->>RC: decision row only if the case still carries this request id, receipts.rs:188-191
    RL-->>CL: the 31403, live on the subscription
    CL->>CL: refuse unless the e tag names a journalled request signed by this key, client.rs:192-197
    CL->>CL: claim dispatch once on disk before handing it on, client.rs:200-210
    CL->>EA: CaseDecision, only for a case still pending, elevation_actor.rs:1416-1417
    EA->>GT: approve runs the consistency gate, a block records a system reject
    GT-->>EA: a draft ontology pull request, elevation_actor.rs:1543
    Note over RC,EA: INVARIANT — on this path the applied change cites the signed<br/>31403 event id (elevation_actor.rs:1727), and the forum only<br/>commits a decision bound to the case's own request, receipts.rs:188-191
    Note over CL,EA: who may decide is settled by the relay on this path,<br/>nip_handlers.rs:1470. ET-10.2 draws the later roster check
```

**Debt (governance contract adoption):** VisionClaw's 31402 content is built through the forum type, but VisionClaw pins `nostr-bbs-core` `1.0.0-beta.19` (`../project/Cargo.toml:145`), which predates the canonical key order the forum now writes (`../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs:1185`), so the same request can get a different event id in different builds; the forum's own producers are fixed.

## ES-23.3 Paths B and C, decisions taken over REST

> **Superseded** by ET-01.4 at 57e2960 (frozen at b192b4d170df).

```mermaid
sequenceDiagram
    autonumber
    participant CALLER as caller
    participant GATE as /api RbacGate<br/>rbac_gate.rs:186
    participant R as decide routes and writeback<br/>ingest_writeback_handler.rs:75
    participant AD as apply_decision<br/>enrichment_proposals_handler.rs:546
    participant OX as Oxigraph :summary
    participant FR as forum relay<br/>nip_handlers.rs:1470

    CALLER->>GATE: POST with a NIP-98 identity
    GATE-->>CALLER: a mutation needs WriteGraph, rbac_gate.rs:186-188
    CALLER->>R: the decision
    R->>AD: apply_decision, ingest_writeback_handler.rs:94
    AD->>AD: production with no forum client refuses 503, enrichment_proposals_handler.rs:554
    AD->>AD: rationale gate on the stricter of declared and caller tier, :586-594
    AD->>AD: persist the decision with no forum event id, :636-639
    AD->>OX: approve, write the fenced summary, :651
    AD->>FR: then publish a 31403 signed by VisionClaw's own panel key, :720-721
    Note over AD,FR: the projected 31403 carries only a d tag, events.rs:360, so the forum's<br/>projection, which requires the case's request id, cannot commit it,<br/>receipts.rs:188-191, and a non-admin signer is refused, nip_handlers.rs:1470
```

**Open (golden thread vs decide core):** on this path the summary is written before the forum event (`../project/src/handlers/enrichment_proposals_handler.rs:651`, `:720-721`). ET-01.4 and ET-10.2 draw the changed order.

**Open (callers):** the service decide route and the writeback route were written for Agentbox's broker bridge and git bridge (`../project/src/handlers/ingest_writeback_handler.rs:1-9`); Agentbox's action pipeline and approvals have no successor (`docs/diagrams/agentbox-to-stratum.md:24`), so both routes stay mounted (`../project/src/main.rs:1247`, `../project/src/main.rs:1258`) with no estate caller in the repositories read here.

## ES-23.4 The rationale gate, on the VisionClaw core and on the relay

> **Superseded** by ET-03.1 at 6ca6ce7 (frozen at b192b4d170df).

```mermaid
sequenceDiagram
    autonumber
    participant UI as operator route or service caller
    participant AD as apply_decision<br/>enrichment_proposals_handler.rs:546
    participant CK as check_rationale<br/>enrichment_proposals_handler.rs:410
    participant RL as relay 31403 admission<br/>nip_handlers.rs:1460
    participant FG as forum check_rationale<br/>governance.rs:813

    UI->>AD: decide with an outcome and optional reasoning
    AD->>AD: tier is the stricter of the case's declared tier and a caller tier,<br/>enrichment_proposals_handler.rs:586
    AD->>CK: tier, outcome, reasoning
    alt high or critical and a human outcome, reasoning too short
        CK-->>AD: Err, 422 before anything is minted or persisted, :594
    else any other case
        CK-->>AD: Ok
    end
    UI->>RL: or publish a signed 31403 straight to the relay
    RL->>RL: read the case's EFFECTIVE tier, nip_handlers.rs:1484
    RL->>FG: effective tier, action, reasoning, nip_handlers.rs:1488
    FG-->>RL: below high it returns Ok at once, governance.rs:818-820
    RL-->>UI: OK false with the refusal, before save_event
    Note over AD,RL: DIVERGENCE — VisionClaw's 31402 declares no tier, events.rs:366-382,<br/>so the relay folds the case to its advertised default, governance.rs:574,<br/>medium in wrangler.toml:101, and neither gate fires on a VisionClaw case<br/>unless a caller forwards a higher tier
```

**Invariant:** both gates are predicates that refuse and never supply text (`../project/src/handlers/enrichment_proposals_handler.rs:410`, `../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs:813-833`), and the relay applies its gate before storage, because a 31403 can be published by any client (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1476-1488`).

## ES-23.5 Who signs which governance kind now

> **Superseded** by ET-01.2 at 57e2960 (frozen at b192b4d170df).

```mermaid
flowchart TB
    subgraph REQ["agent-signed proposals and panels, 31400 and 31402"]
        direction TB
        P1["VisionClaw ElevationActor panel key, registered in the relay's<br/>agent_registry by an admin, elevation_actor.rs:18-21"]
        P2["kanban approval asks, 31402 tagged k 30302, from any whitelisted<br/>member, nip_handlers.rs:1440-1443"]
    end
    subgraph DEC["human-signed decisions, 31403"]
        direction TB
        D1["a forum admin, or a reviewer on a case an admin delegated<br/>response_admission, nip_handlers.rs:338"]
        D2["a system resolver marks decided_by system:..., and may not close a<br/>high or critical case, nip_handlers.rs:274, :573"]
    end
    VCP["VisionClaw REST projection: a 31403 signed by the same panel key,<br/>admitted only if that key is an admin, enrichment_proposals_handler.rs:720"]
    STRA["Stratum signer: signs no governance kind<br/>knowledge-and-history.md:30 plans consumption only"]
    REQ --> DEC
    VCP -.->|"server key in the decision slot"| DEC
    STRA -.-> REQ
    GONE["Agentbox identity port, house key and agent_governance key:<br/>no successor, agentbox-to-stratum.md:24"]
    GONE -.-> REQ
```

**Open (deployment):** whether VisionClaw's panel key is also a forum admin decides whether its server-signed 31403 is stored at all (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1470`); the admin list is deployment state that no repository read here records.

## ES-23.6 The augmentation conditions — where the canon decision lands now

```mermaid
flowchart TB
    CANON["VisionFlow ADR-2010: the six conditions are the canon's audit lens,<br/>accepted, complete, staged, ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:5-7"]
    BOUND["VisionFlow ADR-2011: operator task properties set the boundary,<br/>accepted, complete, staged, ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:5-7"]
    CANON --> BOUND
    VC["VisionClaw ADR-2110, accepted, complete, staged<br/>ADR-2110-augmentation-conditions-visionclaw-substrate.md:5-7"]
    FRM["forum ADR-2011, accepted, partial, LIVE<br/>ADR-2011-operator-task-properties-set-the-escalation-boundary.md:5-7"]
    REC["forum ADR-2010 durable receipts, proposed, partial, staged<br/>ADR-2010-durable-governance-outcome-receipts.md:5-7"]
    REL["relay: effective tier from the merged triple, governance.rs:564,<br/>rationale enforced before storage, nip_handlers.rs:1488"]
    CANON --> VC
    BOUND --> FRM --> REL
    FRM --> REC
    AB["the Agentbox landing, authority_class and the receipt ladder:<br/>no Stratum successor, ADR-2026-agentbox-to-stratum.md:76"]
    BOUND -.->|"carrier retired"| AB
```

**Drift (VisionFlow ADR-2011 vs the estate):** ADR-2011 still records `implementation_status: complete` (`docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:6`) and derives its default triple from Agentbox's `authority_class` (`docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:31`), a carrier ADR-2026 records as gone with no successor (`docs/adr/ADR-2026-agentbox-to-stratum.md:76`).

## ES-23.7 Delivery — storage, projection and expiry are separate receipts

> **Superseded** by ET-03.1 at 6ca6ce7 (frozen at b192b4d170df).

```mermaid
flowchart TD
    EV["signed decision: structure and strict signature checks<br/>nip_handlers.rs:1152, :1166, admission :1470"] --> STORE["save, acknowledge and broadcast<br/>nip_handlers.rs:1966"]
    STORE --> PROJECT["later response projection<br/>nip_handlers.rs:2081"]
    PROJECT --> SQL["commit only for the matching request and an open state<br/>receipts.rs:185-191"]
    EXP["expiry sweep: ontology cases past stale_after, receipt then close<br/>open, under_review, reopened, cron.rs:772-775, :812, :842-845"] --> SQL
    ADMIT["31402 admission reads stale_after from an ontology proposal<br/>nip_handlers.rs:480"] --> PARSE
    PARSE["deadline parser<br/>ontology_governance.rs:289, :313"]
    PARSE --> EXP
    VCX["VisionClaw elevation cases do not read stale_after: they expire on<br/>their own 14-day TTL, elevation_actor.rs:68, :1010"]
    MOVED["the Agentbox ontology consumer that applied promote decisions:<br/>moved to dreamlab-stratum, agentbox-to-stratum.md:33"]
    STORE -.-> VCX
    STORE -.-> MOVED
```

**Tension (forum expiry vs VisionClaw):** the forum closes an ontology case at its `stale_after` (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs:772-775`), while VisionClaw's elevation cases ignore it and expire on a fixed 14-day TTL of their own (`../project/src/actors/elevation_actor.rs:68`), so the two sides can disagree about whether a case is still open.

## ES-23.8 Restart: pending cases and the decision subscription

> **Superseded** by ET-02.3 at 57e2960 (frozen at b192b4d170df).

```mermaid
sequenceDiagram
    autonumber
    participant EA as ElevationActor<br/>elevation_actor.rs:1010
    participant DB as enrichment store
    participant CL as decision subscription<br/>client.rs:164
    participant RL as forum relay
    participant ADM as admin

    Note over EA,RL: VisionClaw is down
    ADM->>RL: a 31403 on pending case X, stored by the relay
    Note over EA,RL: VisionClaw restarts
    EA->>DB: read pending rows, re-arm those inside the TTL<br/>so a late 31403 is still matched, elevation_actor.rs:960
    CL->>RL: subscribe to 31403, client.rs:169-171
    Note over CL: ET-02.3 draws the catch-up that reads<br/>decisions signed while VisionClaw was down
```

**Open:** what happens to a decision signed while VisionClaw is down is drawn, as changed on the review branch, in ET-02.3.

## ES-23.9 The Agentbox parts of the old loop, and what replaced each

```mermaid
flowchart TB
    subgraph NONE["no successor"]
        direction TB
        N1["action pipeline, execution journal, approvals, mutation-owner<br/>acknowledgement and replay refusal, agentbox-to-stratum.md:24"]
        N2["agent events and the provenance bridge, agentbox-to-stratum.md:27"]
        N3["approval and elevation flow deliberately not carried by Stratum<br/>ADR-2026-agentbox-to-stratum.md:47"]
    end
    subgraph ELSE["moved out of the runtime, to dreamlab-stratum"]
        direction TB
        M1["governed ontology writes and the 31403 consumer:<br/>sidecars ontology-tools, agentbox-to-stratum.md:33"]
        M2["dream nights and their forum decisions, reconciled offline:<br/>jobs dream-roster, scripts dream-inbox, agentbox-to-stratum.md:31, :52"]
    end
    PLAN["Stratum Step 5: consume the forum contract, pin patch_digest and<br/>base_revision in 31402 fields before enabling mutation<br/>knowledge-and-history.md:30, PRD.md:63"]
    NONE -.->|"nearest planned successor"| PLAN
    LIVE["what remains live: the forum relay and VisionClaw, ES-23.2 to ES-23.8"]
    ELSE -.-> LIVE
```

**Open:** no successor exists for Agentbox's action pipeline, journal and approvals (`docs/diagrams/agentbox-to-stratum.md:24`) or for its agent-event bridge into VisionClaw (`docs/diagrams/agentbox-to-stratum.md:27`); the nearest planned work is Stratum's Step 5 (`../stratum/docs/design/knowledge-and-history.md:30`), unbuilt at this stamp.
