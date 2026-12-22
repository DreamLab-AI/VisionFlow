---
id: ES-05
title: Human-approval governance loop across the estate
area: estate
governing:
  - ../project/agentbox/docs/GOVERNANCE-capabilities.md
  - ../project/docs/BASELINE-architecture.md
adrs: [agentbox:ADR-2197, agentbox:ADR-2141, visionclaw:ADR-2006, agentbox:ADR-2041, agentbox:ADR-2071, visionflow:ADR-2010, visionflow:ADR-2011, agentbox:ADR-2087, visionclaw:ADR-2110, nostr-rust-forum:ADR-2010, nostr-rust-forum:ADR-2011, agentbox:ADR-2085, agentbox:ADR-2086, agentbox:ADR-2122]
sources:
  - ../project/src/services/acsp/events.rs
  - ../project/src/services/acsp/client.rs
  - ../project/agentbox/management-api/lib/governance-application-receipts.js
  - ../project/agentbox/management-api/lib/authority.js
  - ../project/agentbox/management-api/lib/elevation-publisher.js
  - ../project/agentbox/management-api/lib/elevation-stage.js
  - ../project/agentbox/management-api/lib/governance-evidence-rubric.js
  - ../project/agentbox/management-api/lib/kg-proposal-extractor.js
  - ../project/agentbox/management-api/lib/mandate.js
  - ../project/agentbox/management-api/lib/receipt-minter.js
  - ../project/agentbox/management-api/routes/broker-bridge.js
  - ../project/agentbox/management-api/routes/kg-elevation.js
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/docs/adr/ADR-2110-augmentation-conditions-visionclaw-substrate.md
  - ../project/agentbox/docs/adr/ADR-2087-task-properties-receipts-and-manual-continuation.md
  - ../project/agentbox/docs/GOVERNANCE-capabilities.md
  - docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md
  - docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md
  - ../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-governance-probe/src/main.rs
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../project/src/actors/elevation_actor.rs
  - ../project/scripts/activation/adr-2110-check.sh
  - ../project/agentbox/docs/adr/ADR-2071-journal-the-nightly-dream-cycle.md
  - ../project/agentbox/management-api/routes/exec-record.js
  - ../project/agentbox/scripts/activation/adr-2087-check.sh
  - ../project/agentbox/scripts/activation/adr-2071-api-down-night.sh
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/config/custody/g5-key-split.json
  - ../project/agentbox/config/custody/identity-port-acl.json
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs
  - ../project/agentbox/services/dream-engine/src/governance.rs
  - ../project/agentbox/services/dream-engine/src/relay.rs
  - ../project/agentbox/services/dream-engine/src/engine.rs
  - ../project/agentbox/docs/adr/ADR-2141-extract-the-dream-engine-core-into-a-standalone-permissive-repo.md
  - ../dream-engine/README.md
  - ../dream-engine/crates/dream-core/src/seams.rs
  - ../dream-engine/crates/dream-core/src/automerge.rs
  - ../dream-engine/crates/dream-core/src/runstate.rs
  - ../dream-engine/docs/adr/ADR-DE-006-automerge-is-an-option.md
  - ../dream-engine/docs/adr/ADR-DE-007-a-night-is-identified-by-its-directory.md
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
frozen: "2026-12-20. Agentbox, which carried most of this loop, is retired; this topic records the human-approval loop at its stamped commits and is no longer re-stamped. Current equivalent: ES-23 (estate/23-governed-change-across-the-estate.md), which redraws the forum-signed path, VisionClaw's REST decide routes and Stratum's absent part at current heads."
verified_commit: {dream-engine: 881075377625a9e20e69e9137f679506e93f4b68, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af, dreamlab-ai-website: e255b2b113ee47d58a0c872c6b4702afc62a46e5}
---
## ES-05.2 Wire fields and exact response binding
> **Superseded** by ES-23.2 at a33927b (frozen at 4900ec6).
```mermaid
classDiagram
    class ActionRequest {
        +JSON fields
        +OptionString reasoning
        +OptionString context_url
    }
    class ActionResponse {
        +String action
        +String reasoning
    }
    class CaseDecision {
        +String case_id
        +String action
        +String reasoning
        +String responder_pubkey
        +String event_id
        +u64 created_at
    }
    ActionRequest --> ActionResponse : signed request e reference
    ActionResponse --> CaseDecision : validated consumer dispatch
    note for ActionRequest "events.rs:135. Agentbox embeds canonical operation and digest;<br/>decision-elevation embeds exact corpus draft/path and now travels<br/>as knowledge_enrichment with a vc-decelev- case id, events.rs:156.<br/>Content is the forum crate type, events.rs:380."
    note for ActionResponse "events.rs:145. SDK signature verification plus own journalled request and d agreement at client.rs:267. Relay still owns admin admission."
    note for CaseDecision "A durable dispatch claim precedes delivery. It does not certify actor execution or external application."
```

## ES-05.6 Mutation-owner acknowledgement and replay refusal
> **Superseded** by ES-23.9 at 3eb8575 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    participant Bridge as broker-bridge.js:435 decide route
    participant Gate as authority.js:226
    participant Ledger as governance-application-receipts.js:26
    participant VC as VisionClaw mutation owner
    Bridge->>Gate: concrete case, outcome, actor and reasoning operation
    Gate-->>Bridge: verified approval and operation digest, or refusal
    alt approval released
        Bridge->>Ledger: immutable consumer-received claim before external call
        alt fresh claim
            Bridge->>VC: exact approved operation payload
            VC-->>Bridge: committed acknowledgement or failure
            Bridge->>Ledger: applied only when writeback_committed is true
        else existing claim or storage unavailable
            Bridge-->>Bridge: refuse repeat execution, reconcile uncertain state
        end
    else refusal or timeout
        Bridge-->>Bridge: no governed writeback
    end
    Note over Gate,VC: Recoverable actions and an explicitly disabled authority table retain their existing policy. Live responder policy and remote state need their own evidence.
```

## ES-05.7 Governed ontology elevation — dry-run gate, then federated over Nostr
> **Superseded** by ES-23.9 at 3eb8575 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant KE as kg-elevation<br/>routes/kg-elevation.js
    participant EX as kg-proposal-extractor<br/>lib/kg-proposal-extractor.js:344
    participant SC as scoreCandidate<br/>lib/kg-proposal-extractor.js:195
    participant BD as buildProposalDescriptor<br/>lib/kg-proposal-extractor.js:233
    participant GT as gateElevation<br/>lib/elevation-stage.js:226
    participant EP as elevation-publisher
    participant ACS as agent-control-surface<br/>buildActionRequest / publishPanelEvent
    participant NB as NostrBridge (already connected)

    KE->>EX: extractProposals(entries, opts)
    loop each candidate entry
        EX->>EX: normaliseEntry — lib/kg-proposal-extractor.js:109
        EX->>SC: scoreCandidate(norm)
        SC-->>EX: score
        EX->>BD: buildProposalDescriptor(norm, score, opts)
        BD->>BD: buildVaultProposeCommand — kg-proposal-extractor.js:268
        Note over BD: ADR-2116 retired the HTTP propose route. propose_command is<br/>a GOVERNED vault propose argv plus iri (contract C2), carrying<br/>is_subclass_of and relationships straight from the normalised<br/>entry — kg-proposal-extractor.js:276-277.
        BD-->>EX: descriptor plus an agent_action LINK beam
    end
    EX-->>KE: proposals
    loop each proposal
        KE->>GT: gateElevation(proposal, env) — kg-elevation.js:202
        GT->>GT: stage candidate page, validate, run<br/>vault propose --diff --dry-run (Whelk plus conflicts)
        GT-->>KE: {proposal, blockers, blocked}
    end
    Note over KE,GT: INVARIANT — the dry-run gate runs BEFORE anything is federated<br/>(kg-elevation.js:196-202). A candidate with blockers keeps its<br/>LINK beam but is reported {published:false, reason:'blocked by<br/>vault propose'} and never reaches the publisher — kg-elevation.js:249-252.
    KE->>EP: publish each non-blocked proposal
    EP->>ACS: buildActionRequest — SIGNED ACSP kind 31402
    Note over EP,ACS: URN DISCIPLINE — the panel d-tag REUSES the proposal's own<br/>canonical urn-agentbox-thing-PUBKEY-proposal-SHA256_12,<br/>already minted through lib/uris.js. NIP-33 replaceability<br/>keys re-scans of the same concept to the SAME panel. No<br/>ad-hoc identifiers are invented (elevation-publisher.js:36-39).
    ACS->>NB: publishPanelEvent
    alt federation surface available
        NB-->>EP: published
        Note over NB: The relay's agent_registry gate plus broker_cases<br/>projection surface the elevation in the governance inbox.
    else nostr_bridge gate off, NOSTR_RELAYS empty, no signing<br/>stack, nostr-tools absent, or the key will not decrypt
        NB-->>EP: {published: false, reason}
        Note over EP,NB: STANDALONE-OR-FEDERATED CONTRACT ADR-005 —<br/>a no-op, no longer silent: a warning when unconfigured and on the<br/>first skipped publish, every skip counted for status()<br/>(elevation-publisher.js:93-99,127). It NEVER throws into the request<br/>path: the existing beam plus propose response is returned<br/>unchanged. Federation is ADDITIVE, never load-bearing.
    end
    Note over KE,NB: INVARIANT — this is the SANCTIONED governed path.<br/>The ungoverned /api/ontology/load backdoor is never used<br/>(elevation-publisher.js:16-17).
```

**Open:** after the card is signed and published, `elevation-publisher.js` can compute an advisory evidence-quality signal (four questions, bound to the request digest) and return it beside the publish result, behind `AGENTBOX_JEV_GOVERNANCE_RUBRIC`, off by default; the module's own header says the signal runs after the card is built, writes only to a sidecar and carries `authority: none` (`../project/agentbox/management-api/lib/elevation-publisher.js:248-257`, `../project/agentbox/management-api/lib/governance-evidence-rubric.js:21-28`). The manifest now enables it (`governance_rubric = true` under `[system_one.consumers]`, boot-projected and baked on rebuild, so staged rather than live, `../project/agentbox/agentbox.toml:955-956`, `../project/agentbox/agentbox.toml:971`); its local-only gate is now the env flag `AGENTBOX_JEV_GOVERNANCE_RUBRIC_LOCAL_ONLY`, off unless `[system_one].local_only` names the consumer, so once activated the card text reaches the selected backend, TypeSafe by default (`../project/agentbox/management-api/lib/governance-evidence-rubric.js:118`).

## ES-05.8 Approval, dispatch and application remain distinct
> **Superseded** by ES-23.2 at a33927b (frozen at 59b1aca).
```mermaid
stateDiagram-v2
    [*] --> Requested
    Requested --> Approved: exact signed request response
    Requested --> Refused: mismatch, denial or timeout
    Approved --> Received: durable local claim
    Received --> Applied: committed mutation acknowledgement
    Received --> NotApplied: explicit upstream refusal
    Received --> Unknown: timeout, crash or incomplete outcome
    Unknown --> Reconciliation: never blindly replay
    Applied --> [*]
    NotApplied --> [*]
    Refused --> [*]
    note right of Received
        Agentbox local ledger is unsigned.
        VisionClaw dispatch journal is not an applied receipt.
        PR creation and merge/activation are separate observations.
    end note
```

## ES-05.9 Mandate and receipt — the durable authority artefacts
> **Superseded** by ES-23.9 at 3eb8575 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant I as issuer
    participant M as createMandate<br/>lib/mandate.js:99
    participant S as signMandate<br/>lib/mandate.js:163
    participant T as mandateToAclTurtle<br/>lib/mandate.js:137
    participant CK as isMandateActive<br/>lib/mandate.js:191
    participant RM as receipt-minter<br/>lib/receipt-minter.js

    I->>M: createMandate{issuer, agent, container, modes, issuedAt, expiresAt}
    M->>M: normalisePubkey :53, normaliseModes :60, normaliseContainer :80
    M-->>I: record
    I->>S: signMandate(record, signer)
    S-->>I: signedEvent
    opt reconstruct from the wire
        I->>M: recordFromSignedMandate(signedEvent) — lib/mandate.js:209
    end
    I->>T: mandateToAclTurtle(record)
    T-->>I: WAC turtle for the pod ACL
    loop on each authority check
        I->>CK: isMandateActive(record, nowSec)
        alt within window
            CK-->>I: true
        else expired or not yet valid
            CK-->>I: false — authority refused
        end
    end
    I->>RM: mintSpendReceipt{pubkey, origin, scheme, amountSats, outcome, idempotencyKey}
    RM-->>I: receipt — lib/receipt-minter.js:45
    I->>RM: mintSpendActivity(same shape) — lib/receipt-minter.js:78
    RM->>RM: crossActivityOutbound(activityUrn) — lib/receipt-minter.js:105
    Note over RM: crossActivityOutbound is the federation hop for the<br/>activity URN — see ES-03 for the closed kind map that<br/>governs what may cross.
    Note over I,RM: The receipt URN is content-addressed over the inputs, idempotencyKey included,<br/>so a retried mint yields the SAME receipt id (receipt-minter.js:33-34).<br/>Refusing a duplicate spend is the consumer's job, not this module's.
```

**Drift (corrected at agentbox c57d9c0):** the panel used to say `idempotencyKey` makes a retried decision unable to double-spend. The minter only derives a deterministic URN from its inputs and returns it (`../project/agentbox/management-api/lib/receipt-minter.js:33-34`, `:45-56`); it keeps no record and refuses nothing, so replay safety rests on whichever consumer dedupes on that URN.

## ES-05.10 Remaining governance boundaries after execution closeout
> **Superseded** by ES-23.1 at a33927b (frozen at 59b1aca).
```mermaid
flowchart TB
    Local["Implemented local guards and receipts"] --> AB["Agentbox operation/request binding<br/>durable broker received/outcome records"]
    Local --> VC["VisionClaw signed-request journal<br/>conditional PR claim and uncertain-outcome reconciliation"]
    Local --> Forum["Forum ordinary-response guarded D1 projection"]
    Local --> Tasks["Task-spawn action plane journal<br/>see ES-05.11"]
    AB --> Runtime["Still requires live responder provisioning and deployed consumer evidence"]
    VC --> Runtime
    Forum --> Runtime
    Tasks --> Scope["Route-specific coverage does not prove mediation of every shell or nightly operation"]
    Scope --> UID["Same-UID agents are not isolated by application-level policy"]
    Runtime --> External["External applied, merged and activated states need their own witnessed receipts"]
    Note["ADR decision status is separate from source availability. No blanket governance closure follows from these changes."] -.-> Local
```

## ES-05.11 Journal coverage is route-specific
> **Superseded** by ES-23.9 at 3eb8575 (frozen at 59b1aca).

```mermaid
flowchart LR
    TASK["POST /v1/tasks"] --> PLANE["action-plane.dispatchTaskSpawn"]
    PLANE --> READY{"Events adapter and pipeline ready?"}
    READY -->|no| REFUSE["503: no unjournalled spawn"]
    READY -->|yes| LOCAL["local side-effect classification"]
    LOCAL --> SPAWN["Journalled task spawn; no extra approval receipt"]
    NIGHT["Nightly SSH, model calls, push and publication"] --> REC["POST /v1/exec/record appends tool.called and tool.completed<br/>through the same journal singleton, records only<br/>exec-record.js:63"]
    REC -.-> GAP["ADR-2071 accepted 2026-10-04, activation live:<br/>journalled, never approved or denied<br/>(Phase 2 policing stays out of scope)<br/>ADR-2071-journal-the-nightly-dream-cycle.md:5-7, accepted :202, Phase 2 :214"]
    PEER["Same-UID process"] -.-> LIMIT["Application gate does not establish OS isolation"]
```

Grounded in Agentbox `management-api/lib/action-plane.js`, `routes/tasks.js` and, since ADR-2071 Phase 1, `routes/exec-record.js`; broader governance routes retain their individual contracts. A working task-spawn journal does not establish complete mediation of shell commands or nightly egress. See [audit](../../estate-review/2026-09-07-agentbox-audit.md).

## ES-05.12 The augmentation conditions — one canon decision landing in four repositories
> **Superseded** by ES-23.6 at 3eb8575 (frozen at 59b1aca).
```mermaid
flowchart TB
    CANON["THE SOURCE — VisionFlow canon adopts the six augmentation<br/>conditions as the audit lens for every surface where a human<br/>decides on an agent's behalf<br/>docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:26"]
    RULE["INVARIANT — no surface may fabricate a human's rationale, an<br/>agent's intent or a confidence value. Absence renders as absence.<br/>docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:31"]
    BOUND["THE SECOND CANON RULE — the escalation posture derives from an<br/>operator-declared task-property triple, which a request may<br/>tighten but never loosen<br/>docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:26"]
    CANON --> RULE
    CANON --> BOUND

    AB["LANDING 1, agentbox — derives and stamps the triple on every<br/>31402 it publishes, journals every gate denial as authority.deny,<br/>mirrors the receipt ladder to the human, and gives an outage a<br/>signed manual-continuation path<br/>ADR-2087-task-properties-receipts-and-manual-continuation.md:38,50,59,69"]
    VC["LANDING 2, VisionClaw — instruments the judgment surfaces and<br/>moves the rationale gate onto the shared decide core<br/>ADR-2110-augmentation-conditions-visionclaw-substrate.md:3,120-121"]
    FRM["LANDING 3, the forum — operator task properties set the<br/>escalation boundary, implementation partial, activation LIVE<br/>since the M4 probe run of 2 October<br/>ADR-2011-operator-task-properties-set-the-escalation-boundary.md:6-7"]
    REL["LANDING 4, the relay — the FR2.2 rationale is enforced at the<br/>relay before save_event, not only in the UI<br/>nip_handlers.rs:1390-1409"]

    BOUND --> AB
    RULE --> VC
    BOUND --> FRM
    FRM --> REL

    OPEN["OPEN, restated 2 October — the server rationale gate now takes the<br/>stricter of the case's DECLARED tier and an optional effective tier the<br/>caller forwards (gate_tier, enrichment_proposals_handler.rs:396-404), but<br/>no VisionClaw writer records a declared tier. Closing it is still a<br/>declaration: the operator declares the triple on VisionClaw's panels.<br/>ADR-2110-augmentation-conditions-visionclaw-substrate.md:132-160"]
    NOTIER["VERIFIED AT visionclaw 86cdd76 — VisionClaw's 31400 carries only a d tag and a<br/>PanelDefinition with no tier or task-property field, and its 31402<br/>carries d, priority, category, subject-kind, subject-id and title.<br/>events.rs:269-275, events.rs:96-106, events.rs:366-382,<br/>ElevationActor panel_definition elevation_actor.rs:239"]
    MED["so the relay folds every VisionClaw case to the advertised default,<br/>medium, and check_rationale only bites at high or critical:<br/>NEITHER rationale gate fires on a VisionClaw case<br/>nostr-bbs-core/src/governance.rs:818, wrangler.toml:63, nostr-bbs-core/src/governance.rs:574"]
    OPEN --> NOTIER --> MED
    VC --> OPEN

    TIGHT["INVARIANT — the triple merges on a tightening lattice: an<br/>agent-supplied task_properties may raise the boundary for its own<br/>action and never lower it, and an undeclared class publishes all<br/>three tags at the tightest reversibility.<br/>ADR-2087-task-properties-receipts-and-manual-continuation.md:38,92-94"]
    AB --> TIGHT
```

## ES-05.13 The rationale gate — a predicate that refuses, on both the host core and the relay
> **Superseded** by ES-23.4 at 9b551c1 (frozen at 4900ec6).
```mermaid
sequenceDiagram
    autonumber
    participant UI as operator route or service bridge
    participant AD as apply_decision<br/>src/handlers/enrichment_proposals_handler.rs:546
    participant DT as declared_tier_of and gate_tier<br/>src/handlers/enrichment_proposals_handler.rs:383
    participant CK as check_rationale<br/>src/handlers/enrichment_proposals_handler.rs:410
    participant RL as relay 31403 handler<br/>nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1374
    participant FG as governance check_rationale<br/>nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs:813

    UI->>AD: decide a case with an outcome and optional reasoning
    opt production profile, no forum client, ALLOW_DECIDE_WITHOUT_FORUM unset
        AD-->>UI: 503 forum_not_configured before anything is minted or persisted,<br/>enrichment_proposals_handler.rs:552-556, forum_gate :524
    end
    AD->>AD: read the case ONCE, its tier drives the gate<br/>enrichment_proposals_handler.rs:570-572
    AD->>DT: read the declared tier from the proposal body, then take the<br/>stricter of it and the caller's effective_tier, :583-586
    DT-->>AD: Some(tier), or None when neither is known, :380-382 and :396-402
    AD->>CK: tier, outcome, reasoning
    alt tier is high or critical AND the outcome is a human one
        CK->>CK: count trimmed Unicode scalars, :418
        alt fewer than the minimum
            CK-->>AD: Err(RationaleRejection), :423
            AD-->>UI: 422 refused before anything is minted or persisted,<br/>enrichment_proposals_handler.rs:594
        else long enough
            CK-->>AD: Ok(())
        end
    else any other tier or a non-human outcome
        CK-->>AD: Ok(()) immediately, :415-417
    end

    Note over CK: INVARIANT — the gate is a PREDICATE, not a transformer. It<br/>returns permission and nothing else, so it is structurally<br/>incapable of supplying the text it is demanding.<br/>src/handlers/enrichment_proposals_handler.rs:406-409

    UI->>RL: publish a signed 31403 straight to the relay instead
    RL->>RL: look up the case's EFFECTIVE tier, nip_handlers.rs:1398
    RL->>FG: effective tier, action, reasoning
    FG-->>RL: Err when the rationale is absent or too short
    RL-->>UI: OK false carrying the refusal reason, nip_handlers.rs:1404

    Note over RL,FG: INVARIANT — enforced BEFORE save_event, because a 31403 is a<br/>signed event any client or script can publish straight to the<br/>relay. A rule that lives only in the forum UI is a suggestion.<br/>nip_handlers.rs:1390-1396
    Note over AD,RL: DIVERGENCE (narrowed) — the host gate reads the stricter of the case's DECLARED<br/>tier and an effective tier the caller forwards, enrichment_proposals_handler.rs:583-586, the<br/>agentbox bridge forwards it from the decide body, broker-bridge.js:488-497. The relay reads the<br/>EFFECTIVE tier computed by nostr-bbs-core effective_tier, nostr-bbs-core/src/governance.rs:564. For a VisionClaw case<br/>nothing declares a tier and the relay folds to medium, nostr-bbs-core/src/governance.rs:574, so neither gate<br/>fires unless a caller supplies a higher effective tier. see ES-05.12
```

## ES-05.14 Where each record of the loop stands on 2 October, and the correlation fix that let a UI decision land
> **Superseded** by ES-23.6 at 3eb8575 (frozen at 4a73a7a).

**What it shows.** The governance loop's records by activation state at the stamped revisions, and the
forum relay defect that sat between the human's decision and every downstream receipt: until `a5b809e`
`receipts::correlate` found the request only in an `e` tag marked `request`, which no producer emits, so a
31403 signed in the forum UI was stored and acknowledged but never projected. ADR-2071 left the proposed
list on 4 October: clause (c) ran that morning as a manual API-down night on the live image, all three
Phase 1 clauses passed, and the record is accepted with the 6 October cron one-shot retired.

**Why it is this way.** Each repository activates its own record against its own evidence (ADR-2087's
check script, the forum's M4 probe suite, ADR-2110's check script). The correlation fix was found while
preparing ADR-2010's acceptance and reached the edge with the website kit pin to `341c5d2`; the website pin has since moved on
(see the last paragraph of this section). On 2 October VisionClaw's ADR-2110 check passed on the owner's
dev stack and the record moved to staged; agentbox's one-shot for the night of 6 October was stood down
unused after the manual 4 October run met clause (c) instead.

```mermaid
flowchart TB
    subgraph LIVE["activation live"]
        F2011["forum ADR-2011 task properties set the boundary<br/>M4 probe run 11 of 11 on the edge, nostr-bbs-governance-probe<br/>ADR-2011-operator-task-properties-set-the-escalation-boundary.md:190, main.rs:1-2"]
        A2071["agentbox ADR-2071 nightly journal, ACCEPTED 2026-10-04<br/>clause (c) met on a manual API-down night, activation live<br/>ADR-2071-journal-the-nightly-dream-cycle.md:5-7, acceptance :202-204"]
    end
    A2071 -.->|"clause c was arranged as a cron one-shot for 6 Oct<br/>(ADR-2071-journal-the-nightly-dream-cycle.md:200), stood down<br/>unused after the manual 4 Oct run"| ONESHOT["adr-2071-api-down-night.sh, a stateless tick every 10 minutes<br/>from the checkout crontab, adr-2071-api-down-night.sh:6-7<br/>stops the API in the 00:30-01:00 UTC window, adr-2071-api-down-night.sh:100-108<br/>restarts on night record, deadline or an API back on its own,<br/>adr-2071-api-down-night.sh:133-150 — kept for reuse, crontab removed"]
    ONESHOT -.->|"C3 now also requires a clean stop and restart, adr-2087-check.sh:415-417"| A2087
    subgraph STAGED["activation staged"]
        A2087["agentbox ADR-2087 staged: the check exited 2 on the rebuilt image on<br/>2 Oct (wired, forum_auth_api set, no receipt posted yet), but on the running<br/>image it exits 1 as of 2026-10-30: B4 deny not journalled once, B5/C2 audit<br/>chain does not verify, and B7 has no posted receipt<br/>ADR-2087-task-properties-receipts-and-manual-continuation.md:7,13,172"]
        F2010["forum ADR-2010 durable receipts, decision proposed<br/>ADR-2010-durable-governance-outcome-receipts.md:5-7"]
        V2110["VisionClaw ADR-2110, six checks passed on the dev stack 2 Oct,<br/>staged until a human-decided case, adr-2110-check.sh:2<br/>ADR-2110-augmentation-conditions-visionclaw-substrate.md:324-334"]
    end
    LIVE --> STAGED

    UI["forum UI signs a 31403 with d case and an UNMARKED e request"] --> COR["receipts.correlate: marked request, then appeal target,<br/>then the first unmarked e — never supersedes<br/>receipts.rs:128-130"]
    COR --> PROJ["projection-committed only when the id equals the case's<br/>own nostr_event_id, so a wrong unmarked tag stays Uncorrelated"]
    PROJ --> ACC["ADR-2010 closes on ONE owner-signed 31403 on a high or<br/>critical case, with its receipt row at projection-committed<br/>ADR-2010-durable-governance-outcome-receipts.md:157"]
    ACC --> NOCASE["prerequisite: a REAL high-tier case. The forum record says<br/>none exists, the only high cases being the two M4 probe cases<br/>ADR-2010-durable-governance-outcome-receipts.md:166"]
    V2110 -.->|"names one raised 2 Oct on agentbox-release-ops, ADR-2110-augmentation-conditions-visionclaw-substrate.md:335-337"| NOCASE
    V2110 -.->|"VisionClaw cases fold to medium, see ES-05.12"| NOCASE
    A2087 -.->|"B7 needs that first real governance response, adr-2087-check.sh:336-348,<br/>and B4, B5 and C2 must also pass before the check exits 0"| ACC
```

**Invariant:** reading the unmarked `e` tag cannot bind a decision to the wrong case, because the projection still requires the request id to equal the case's own `nostr_event_id` (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs:121-127`).

**Open:** two activations now wait on the same event — the owner's first decision on a real high-tier case. VisionClaw still declares no tier on its panels or requests (`../project/src/services/acsp/events.rs:366-382`), so its cases fold to `medium` on the forum (`../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs:574`); the candidate case is agentbox's, raised on the agentbox-release-ops panel on 2 October (`../project/docs/adr/ADR-2110-augmentation-conditions-visionclaw-substrate.md:335-337`). Whether the relay stamped it `effective_tier: high` is the prerequisite forum ADR-2010 left unchecked (`../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md:176`), and who declares the first VisionClaw triple remains the owner's policy choice (`../project/docs/adr/ADR-2110-augmentation-conditions-visionclaw-substrate.md:153-155`). VisionFlow's own ADR-2010 and ADR-2011 stay `staged` and now name their activation event in `review_trigger`: the live forum relay's NIP-11 `nostr_bbs.escalation_defaults.status` leaving `scaffolded`, with, for ADR-2010, a read-only probe showing a high or critical case resolved only by a human 31403 (`docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:12`, `docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:12`).

**Tension (forum ADR-2010 and ADR-2011 vs VisionClaw ADR-2110):** the forum records say the only high cases on the edge are the two M4 probe cases (`../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md:166`, `../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md:203`); VisionClaw's ADR-2110 names a real high-tier case raised the same day (`../project/docs/adr/ADR-2110-augmentation-conditions-visionclaw-substrate.md:335-337`). Neither cites a `--list-cases` read of it.

The former drift on the FR3.2 client read is closed: forum ADR-2011 now records it on the edge with kit `341c5d2` (`../nostr-rust-forum/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md:209`), and the Workers deploy now pins kit `fd311930`, tag `v1.0.0-beta.21-rc.3` and a descendant of the earlier pin `6064622d` (`../dreamlab-ai-website/.github/workflows/workers-deploy.yml:45`). The earlier drift, a deploy pin behind a forum main that was already fixed for RUSTSEC-2026-0387, stays closed; the repository does not show what production runs. Separately, the relay worker's advisory System One triage (`JEV_TRIAGE`, `../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:11`, errors retain the existing result) now calls TypeSafe directly with `JEV_ENDPOINT` `https://api.typesafe.ai/v1/systemone` and the `TYPESAFE_API_KEY` Worker secret (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:12-14`), live now, and the deploy refuses to proceed without that secret (`../dreamlab-ai-website/.github/workflows/workers-deploy.yml:288-300`).

## ES-05.15 Who signs which governance kind, and what the agentbox identity port will never sign
> **Superseded** by ES-23.5 at 9b551c1 (frozen at 59b1aca).

```mermaid
flowchart TB
    subgraph SIGNERS["Signers of the governance kinds at this revision"]
        direction TB
        DEC["31403 decisions: the operator's NIP-07 signer b4165401, on the relay allowlist<br/>agentbox/agentbox.toml:160 — recorded 2026-10-03 as Q15, NOT visionclaw-server.<br/>The same row now names it beema, the only beema key since the older one was removed 2026-11-21"]
        VCS["31402 requests from visionclaw-server: signed as the agentbox house key 11ed6422,<br/>agentbox/agentbox.toml:160. Its replacement K_broker is to be minted inside VisionClaw<br/>and still has a null pubkey, agentbox/config/custody/g5-key-split.json:23-30"]
        JJ["31400 panel and 31402 cases from the dream engine: signed by the agent_governance key through the identity port under role_isolation, else the local JunkieJarvis key<br/>agentbox/services/dream-engine/src/governance.rs:65-66, agentbox/services/dream-engine/src/governance.rs:922-930, agentbox/services/dream-engine/src/relay.rs:138-142, agentbox/services/dream-engine/src/relay.rs:150-168"]
        DEC --> VCS --> JJ
    end
    PORT["agentbox identity port, live only under role_isolation: 31401, 31403-31405<br/>and 38414 can never be granted to any caller; 31400, 31402 and kind 5 (a withdrawal of its own events) only to a key marked<br/>agent_governance on forum_event or governance_event, and an ACL that tries otherwise does not load<br/>agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:89-91, acl.rs:102, acl.rs:322-349"]
    SIGNERS --> PORT
    PORT -.-> INV["INVARIANT under role_isolation: no agentbox container process signs a human<br/>decision (31403-31405) or a graduation through the port, so a decision always carries a key<br/>held outside the box. The devuser grant lists colloquy, digest and forum kinds, plus governance_event for the agent_governance key alone<br/>(kinds 31400, 31402 and 5), a key the ACL declares as optional,<br/>agentbox/config/custody/identity-port-acl.json:39-44, agentbox/config/custody/identity-port-acl.json:52-54"]
    JJ -.-> TEN["OPEN: optional agent_governance key still needs independent provisioning and admission<br/>agentbox/config/custody/identity-port-acl.json:16,39-44.<br/>The implemented governance_event operation admits 31400, 31402 and 5<br/>agentbox/config/custody/identity-port-acl.json:54"]
    VCS -.-> OPN["OPEN: the house key stays admitted for every use until its roles are listed as<br/>withdrawn, and that list is empty, agentbox/config/custody/g5-key-split.json:32"]
```

**What it shows.** The three signers the estate's governance loop runs on at this revision, after the 2026-10-03 correction of which key signs what, and the line the agentbox identity port draws: a container process may sign colloquy, digests and forum posts through it, never a human decision, and may sign a governance panel or request only through a marked agent-governance key that does not exist yet.

**Why it is this way.** ADR-2122 built the port on ADR-2101's rule that it permits named operations only, and the port's own refusal list keeps container keys out of human decisions. The G-5 key split, which moves VisionClaw's governance signer off the house key, is staged with public keys only and needs the owner's rebuilds before anything is withdrawn.

**Invariant (under role_isolation):** the agentbox identity port refuses to load any ACL that grants a human-decision kind (31403-31405), 31401 or a graduation (38414), and grants 31400, 31402 and kind 5 only to a key declared `agent_governance` on `forum_event` or `governance_event` alone, so no container caller can obtain a human-decision signature from it (`../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:89-91`, `../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:102`, `../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:322-349`).

**Open (identity port vs the dream governance panel):** resolved at agentbox 720e0d89 — the dream engine now publishes its 31400 panel and 31402 cases through the identity port when role isolation is on: `load_key` asks the port for the `agent_governance` alias and signs with the `governance_event` operation (`../project/agentbox/services/dream-engine/src/governance.rs:922-930`, `../project/agentbox/services/dream-engine/src/relay.rs:138-142`, `../project/agentbox/services/dream-engine/src/relay.rs:150-168`), and the ACL now declares that key and grants the devuser caller `governance_event` for kinds 31400, 31402 and 5 (`../project/agentbox/config/custody/identity-port-acl.json:39-44`, `../project/agentbox/config/custody/identity-port-acl.json:54`). The owner decision of 2026-10-18 stands (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:722-727`). What remains open is provisioning, not code: the key is optional and must be independently provisioned and admitted by the operator before use (`../project/agentbox/config/custody/identity-port-acl.json:16`). Doc drift: the ADR still says nothing is live and grants only `forum_event` (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:729`), the dream engine's module header still names JunkieJarvis as the signer (`../project/agentbox/services/dream-engine/src/governance.rs:9-10`), and the ADR's W3b row still lists dream-engine as a consumer to cut over (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:330-331`).

**Drift (resolved 2026-10-03, Q15):** the relay allowlist used to call `b4165401…` the visionclaw-server governance publisher; it now records it as the operator's NIP-07 signer for 31403 decisions, with visionclaw-server signing 31402 as the house key (`../project/agentbox/agentbox.toml:160`). Resolved in the manifest's wording only; the verifier set is unchanged.

## ES-05.16 The dream engine's two human gates after the extraction
> **Superseded** by ES-23.9 at 3eb8575 (frozen at 59b1aca).

```mermaid
flowchart TB
    subgraph CORE["dream-engine repository, MIT OR Apache-2.0, public, five crates, dream-core and dream-cli at 0.4.0, dream-gate at 0.3.0 (DE-01)"]
        direction TB
        VER["gate verdict: ACCEPT survives only if every required evaluator passed<br/>on a candidate the protected-path guard let through"]
        FG["GhForge::publish_draft: push the branch, open a DRAFT pull request<br/>dream-engine/crates/dream-core/src/seams.rs:433"]
        AM["automerge::decide, default OFF, refuses self-referential targets<br/>dream-engine/crates/dream-core/src/automerge.rs:110"]
        VER --> FG
        AM -.-> FG
    end
    subgraph ADAPT["agentbox services/dream-engine, AGPL-3.0-only (the adapter)"]
        direction TB
        PER["runstate::persist BEFORE the forge request and the ledger commit<br/>agentbox/services/dream-engine/src/engine.rs:1805"]
        PUB["forge.publish_draft called directly by the engine<br/>agentbox/services/dream-engine/src/engine.rs:1869"]
        GOVP["governance::publish after the night: the 31400 panel and one 31402 case per open item<br/>agentbox/services/dream-engine/src/engine.rs:412"]
        GOVI["governance::ingest at the start of the next night: 31403 decisions resolve inbox items<br/>agentbox/services/dream-engine/src/engine.rs:182"]
        PER --> PUB
        GOVP --> GOVI
    end
    PUB --> FG
    PRM["GATE 1, the merge: a human merges or closes the draft pull request,<br/>evaluation is not promotion"]
    FG --> PRM
    FORUM["GATE 2, the answer: a forum admin signs a 31403 decision on the case,<br/>never a container key (ES-05.15)"]
    GOVP --> FORUM
    FORUM --> GOVI
    SIGN["the adapter signs 31400 and 31402 through the identity port as agent_governance (local JunkieJarvis key without role_isolation)<br/>agentbox/services/dream-engine/src/governance.rs:922-930"]
    GOVP --- SIGN
    WHY["WHY the governance drivers stay in the adapter: they link nostr-bbs-core, and zone_crypto is never published<br/>agentbox/docs/adr/ADR-2141-extract-the-dream-engine-core-into-a-standalone-permissive-repo.md:64"]
    ADAPT --- WHY
```

**What it shows.** The two places a human enters the dream loop, and which side of the new licence boundary each sits on. The merge gate is a draft pull request opened through the core's forge seam, the answer gate is a forum case published by the adapter's governance driver. The persist-before-effect journal write sits between the verdict and the forge request.

**Why it is this way.** ADR-2141 kept every driver that signs Nostr events inside the AGPL adapter and moved only the judgement and the loop mechanism out, so the permissive repository holds no key material and no forum wire format.

**Invariant (at source, live since the operator's 2026-10-16 activation, ADR-2141 activation_status):** the engine journals `Persisted` before it asks the forge for anything, so a restart can lose a draft pull request but cannot open a second one for the same night (`../project/agentbox/services/dream-engine/src/engine.rs:1805`, `../dream-engine/crates/dream-core/src/runstate.rs:22`).

**Tension (automerge option vs adapter):** the permissive repository ships an automerge decision tree that is off unless the repository's `dream.config.json` turns it on (`../dream-engine/crates/dream-core/src/automerge.rs:110`), but the adapter calls the forge's draft publication directly and never the function that applies that tree (`../project/agentbox/services/dream-engine/src/engine.rs:1869`), so the option cannot take effect in the estate at this revision: autoMerge is inert in the adapter. The core states it (`../dream-engine/README.md:133-135`, `../dream-engine/docs/adr/ADR-DE-006-automerge-is-an-option.md:44-48`): only `persist::publish` applies the policy, and the first consuming host publishes through `Forge::publish_draft`. Switching the host over is a deliberate separate step, taken only after the `gh` calls are exercised against real GitHub. The engine still leaves merging to a separate actor. The operator-delegated sweep exception added later is recorded below. Re-read on 2026-10-29 at dream-engine 61581d3 and agentbox 1da8d21: ADR-2141 is now `activation_status: live` (`../project/agentbox/docs/adr/ADR-2141-extract-the-dream-engine-core-into-a-standalone-permissive-repo.md:7`) and its own caveat still says `autoMerge` is inert in the adapter. Re-read on 2026-11-02 at agentbox c57d9c0 (dream-engine left at its stamp 59a3e21, which has no wave-2 pin): the adapter still calls `forge.publish_draft` directly, so the tension stands.

**Open:** the forge step has not been exercised against real GitHub, by the core repository's own statement (`../dream-engine/docs/adr/ADR-DE-006-automerge-is-an-option.md:41`), and its publish outcome is not reconciled after a crash, which the core records as a deliberate at-most-once limit (`../dream-engine/docs/adr/ADR-DE-007-a-night-is-identified-by-its-directory.md:34`).


**Governance scope at agentbox e458b308 (ADR-2197):** an explicitly operator-delegated `/dream sweep` may merge correct, green dream PRs on repositories outside the exclusion list, oldest first, with a comment recording that no human review occurred. It may not write `review.json`, answer owner-fact questions, sign a 31403, touch protected or HANDOFF paths, or force-push. Without the required exclusion-list heading it does not run (`../project/agentbox/docs/GOVERNANCE-capabilities.md:326-335`). This is a separate agent workflow: the engine's ACCEPT still triggers nothing and its automatic merging remains off. The self-modifying protected-path case still requires a human (`../project/agentbox/docs/GOVERNANCE-capabilities.md:463-472`). No sweep was invoked by this source review.
