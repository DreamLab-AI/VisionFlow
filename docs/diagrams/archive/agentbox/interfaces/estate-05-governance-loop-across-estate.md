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
verified_commit: {dream-engine: 881075377625a9e20e69e9137f679506e93f4b68, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af, dreamlab-ai-website: e255b2b113ee47d58a0c872c6b4702afc62a46e5}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-05.6 Mutation-owner acknowledgement and replay refusal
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

## ES-05.9 Mandate and receipt — the durable authority artefacts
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

## ES-05.11 Journal coverage is route-specific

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

## ES-05.15 Who signs which governance kind, and what the agentbox identity port will never sign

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

**Open (identity port vs the dream governance panel):** RESOLVED at agentbox 720e0d89 — the dream engine now publishes its 31400 panel and 31402 cases through the identity port when role isolation is on: `load_key` asks the port for the `agent_governance` alias and signs with the `governance_event` operation (`../project/agentbox/services/dream-engine/src/governance.rs:922-930`, `../project/agentbox/services/dream-engine/src/relay.rs:138-142`, `../project/agentbox/services/dream-engine/src/relay.rs:150-168`), and the ACL now declares that key and grants the devuser caller `governance_event` for kinds 31400, 31402 and 5 (`../project/agentbox/config/custody/identity-port-acl.json:39-44`, `../project/agentbox/config/custody/identity-port-acl.json:54`). The owner decision of 2026-10-18 stands (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:722-727`). What remains open is provisioning, not code: the key is optional and must be independently provisioned and admitted by the operator before use (`../project/agentbox/config/custody/identity-port-acl.json:16`). Doc drift: the ADR still says nothing is live and grants only `forum_event` (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:729`), the dream engine's module header still names JunkieJarvis as the signer (`../project/agentbox/services/dream-engine/src/governance.rs:9-10`), and the ADR's W3b row still lists dream-engine as a consumer to cut over (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:330-331`).

**Drift (resolved 2026-10-03, Q15):** the relay allowlist used to call `b4165401…` the visionclaw-server governance publisher; it now records it as the operator's NIP-07 signer for 31403 decisions, with visionclaw-server signing 31402 as the house key (`../project/agentbox/agentbox.toml:160`). Resolved in the manifest's wording only; the verifier set is unchanged.
