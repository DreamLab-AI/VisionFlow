---
id: ET-01
title: The golden thread end to end, as built on 21 December 2026
area: estate-today
aliases:
  ES-05.15: ET-01.2
  ES-05.10: ET-01.4
  ES-05.8: ET-01.1
  ES-05.2: ET-01.1
  ES-23.5: ET-01.2
  ES-23.3: ET-01.4
  ES-23.2: ET-01.1
  ES-23.1: ET-01.4
governing:
  - README.md
  - docs/open-work/README.md
adrs: [visionflow:ADR-2010, visionflow:ADR-2011, visionflow:ADR-2026, nostr-rust-forum:ADR-2010, visionclaw:ADR-2110]
sources:
  - ../project/crates/vault-core/src/verify.rs
  - ../project/crates/vault/src/propose.rs
  - ../project/crates/vault/src/main.rs
  - ../project/crates/vault-core/src/proposal.rs
  - ../project/crates/vault-core/src/apply.rs
  - ../project/src/services/vault_apply.rs
  - ../project/src/services/signed_decision.rs
  - ../project/src/services/acsp/forum_confirmation.rs
  - ../project/src/actors/case_application.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs
  - ../loom/crates/loom-facade/src/routes/attest.rs
  - ../loom/crates/loom-facade/src/routes/decision_event.rs
  - ../ontomark/crates/ontomark-compile/src/write/proposal.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/lib.rs
verified_commit: {visionflow: 37c338a, visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201, nostr-rust-forum: 6ca6ce7b, loom: d2312dc, ontomark: f91dcad}
---

The rule this topic draws is the one in the [README](../../../README.md): a shared fact changes only when an applied change cites a human-signed decision bound to an agent-signed proposal, and the forum's governance contract is the one definition of those events. The README calls it a design intent, not yet an enforced invariant, and that is still so.

**Read the status before the diagram.** The forum's part is on its default branch; its relay and auth workers have not been deployed from it. The rest is on review branches: `fix/golden-thread-2026-12-20` in VisionClaw and `fix/estate-audit-2026-12-20` in the Loom and ontomark, none of them merged at the stamps above. On VisionClaw's default branch only `vault propose` exists. The tests in those repositories exercise the steps separately and against stand-ins. **The thread has never been run end to end against a live relay, a live forum, a real human signer or the real corpus repository.**

## ET-01.1 From proposal to verified change, step by step

```mermaid
sequenceDiagram
    autonumber
    participant AG as Proposing agent<br/>vault propose
    participant RL as Forum relay
    participant HU as Human approver<br/>own signing key
    participant API as Forum decisions API
    participant AP as vault apply<br/>operator's machine
    participant PG as Corpus page
    participant VF as vault verify

    AG->>AG: compute the change, the blockers and the digest
    Note over AG: INVARIANT: a proposal with a blocker is never posted
    AG->>RL: kind 31402 request, signed by the agent key
    RL->>RL: admit, store and project before answering OK
    HU->>RL: kind 31403 decision, signed by the human key
    RL->>RL: bind it to the exact request, check the signer may decide
    opt a later decision or an appeal
        HU->>RL: kind 31403 that names the decision it supersedes
        RL->>RL: one successor for each decision, chain kept
    end
    AP->>RL: read the request and the decision by case id
    AP->>AP: verify both signatures, the binding and the approver roster
    AP->>AP: claim the case, approved to applying
    AP->>PG: read the page and compute the change
    AP->>API: ask which decision is in force now
    API-->>AP: every decision with its full signed event
    AP->>AP: verify them again and stop on any disagreement
    AP->>PG: write the page with the decision stamp in one rename
    AP->>AP: record the page and its digest
    AP->>API: application receipt, consumer-received then applied
    VF->>PG: read the stamp and digest the page bytes
    VF-->>VF: VERIFIED, CONTENT UNPROVEN, SUPERSEDED, INVALID or NOT REVIEWED<br/>HISTORY NOT READ, NOT CHECKED, EVENTS MISSING, SIGNER UNKNOWN or UNVERIFIABLE OFFLINE
```

| Step | Where | Symbol |
|---|---|---|
| Compute the change, blockers and digest | `visionclaw:crates/vault/src/propose.rs`, `visionclaw:crates/vault-core/src/proposal.rs` | `creation_blockers`, `compute_digest_full` |
| A proposal with a blocker is never posted | `visionclaw:crates/vault-core/src/proposal.rs` | `is_postable` |
| Request and decision kinds, one definition | `nostr-rust-forum:crates/nostr-bbs-core/src/governance.rs` | `31402`, `31403` |
| Admit, store and project | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `project_action_request` |
| Bind the decision, check the signer | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `response_admission`, `response_binding_refusal` |
| Supersession and appeal | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `supersession_gate`, `appeal_gate` |
| Case id from the proposal digest | `visionclaw:crates/vault-core/src/apply.rs` | `VAULT_CASE_PREFIX`, `case_id_for` |
| Read, verify, claim, write, record | `visionclaw:src/services/vault_apply.rs` | `VaultApplier`, `apply_vault_case` |
| Signature, binding and roster rules | `visionclaw:src/services/signed_decision.rs` | `verify_signed_decision`, `VISIONCLAW_DECISION_APPROVERS` |
| Claim and point-of-use confirmation | `visionclaw:src/actors/case_application.rs` | `claim_for_application`, `confirm_at_point_of_use` |
| Which decision is in force | `visionclaw:src/services/acsp/forum_confirmation.rs`, `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/governance_api.rs` | `FORUM_API_URL`, `signed_event` |
| Decision stamp on the page | `visionclaw:crates/vault-core/src/apply.rs` | `DecisionStamp`, `page_digest` |
| Application receipt | `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/governance_api.rs` | `consumer-received`, `applied` |
| Verification verdicts | `visionclaw:crates/vault-core/src/verify.rs` | `Verdict::label` |

## ET-01.2 Who signs, and where the trust boundary lies

```mermaid
flowchart TB
    subgraph AGT["Untrusted until signed: the agent"]
        PRO["Proposal<br/>signed by the agent's registered key"]
    end
    subgraph HUM["The human's own signer"]
        DEC["Decision<br/>signed by a key on the approver roster"]
    end
    subgraph FOR["Forum: the one definition of the events"]
        REL["Relay<br/>admits, binds, stores, projects<br/>signs no decision"]
        FAPI["Auth worker<br/>answers with full signed events"]
    end
    subgraph OPS["Operator's machine: holds write access to the corpus"]
        APP["vault apply<br/>checks every signature itself"]
        PAGE["Page with the decision stamp"]
    end
    CHK["Anyone with the page<br/>vault verify"]
    REL_LIMIT["LIMIT: the applier relies on<br/>the forum's list being complete"]
    PRO -->|"31402"| REL
    DEC -->|"31403 bound to that request"| REL
    REL --> FAPI
    REL -->|"request and decision"| APP
    FAPI -->|"decision in force, asked at the moment of writing"| APP
    APP -->|"one atomic write"| PAGE
    APP -->|"receipt, authenticated as the applier"| FAPI
    PAGE --> CHK
    FAPI -.-> REL_LIMIT
    classDef built fill:#dff0d8,stroke:#3c763d,color:#1b1b1b
    classDef limit fill:#fcf8e3,stroke:#8a6d3b,color:#1b1b1b
    class PRO,DEC,REL,FAPI,APP,PAGE,CHK built
    class REL_LIMIT limit
```

The applier does not take the forum's word for a signature. It verifies the request and the decision itself, refuses a decision signed by the proposer, and refuses by default a decision whose signer the roster labels as held by an agent. What it does take from the forum is completeness: that the list of decisions it was given is the whole list.

| Box or arrow | Where | Symbol |
|---|---|---|
| Agent's key must be the applier's own request key | `visionclaw:src/services/vault_apply.rs` | `follow_cited_request` |
| Approver roster, human and custodial labels | `visionclaw:src/services/signed_decision.rs` | `ApproverRoster`, `custodial_guard` |
| Refusal when no human signed | `visionclaw:src/services/vault_apply.rs` | `refuse_no_human_signer` |
| Relay checks who may decide | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs` | `response_admission` |
| Full signed event in the API answer | `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/governance_api.rs` | `signed_event` |
| Https only, no redirects, loopback exception | `visionclaw:src/services/acsp/forum_confirmation.rs` | `forum_api_url`, `forum_http_client` |
| Receipt route | `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/lib.rs` | `/api/governance/receipts/` |
| Offline check of a page | `visionclaw:crates/vault-core/src/verify.rs`, `visionclaw:crates/vault-core/src/apply.rs` | `cites_decision` |

## ET-01.3 What is built, in review, and not built

```mermaid
flowchart LR
    subgraph MAIN["On a default branch"]
        M1["vault propose"]
        M2["Relay accepts 31402 and 31403"]
        R1["Validate before store, bind, supersede, appeal<br/>merged, not deployed"]
        R2["Decisions API with full signed events<br/>merged, not deployed"]
    end
    subgraph REVIEW["Built, in review, not merged"]
        R3["vault apply and its receipt"]
        R4["Point-of-use confirmation"]
        R5["vault verify"]
        R6["Loom attest verifies a signed decision"]
    end
    subgraph NOT["Not built, or known not to join up"]
        N1["Loom refuses a vault case:<br/>its digest must equal the case id"]
        N2["Nothing sends decisions to the Loom's ledger"]
        N3["ontomark cannot check a proposal<br/>that records its base"]
        N4["ontomark apply checks no signed decision"]
        N5["No live run of the whole thread"]
    end
    M1 --> R3
    M2 --> R1 --> R2 --> R4 --> R3 --> R5
    R6 -.-> N1
    R6 -.-> N2
    M1 -.-> N3
    N3 -.-> N4
    R5 -.-> N5
    classDef merged fill:#dff0d8,stroke:#3c763d,color:#1b1b1b
    classDef review fill:#d9edf7,stroke:#31708f,color:#1b1b1b
    classDef absent fill:#f2dede,stroke:#a94442,color:#1b1b1b
    class M1,M2,R1,R2 merged
    class R3,R4,R5,R6 review
    class N1,N2,N3,N4,N5 absent
```

| Box | Where | Symbol |
|---|---|---|
| `vault propose` | `visionclaw:crates/vault/src/main.rs` | `ProposeArgs` |
| `vault apply`, built only with the `apply` feature | `visionclaw:crates/vault/src/main.rs`, `visionclaw:src/services/vault_apply.rs` | `ApplyArgs`, `apply_vault_case` |
| `vault verify` | `visionclaw:crates/vault/src/main.rs` | `VerifyArgs`, `verify_with_events` |
| Loom checks the signed event, digest against case id | `loom:crates/loom-facade/src/routes/decision_event.rs` | `check_binding`, `digest_key` |
| Loom ledger routes | `loom:crates/loom-facade/src/routes/attest.rs` | `/loom/attest` |
| ontomark's proposal type has no base field, so its digest differs | `ontomark:crates/ontomark-compile/src/write/proposal.rs` | `PatchProposal`, `compute_digest` |
| VisionClaw's proposal records a base inside the digest | `visionclaw:crates/vault-core/src/proposal.rs` | `base:` |

## ET-01.4 The other ways a shared fact can change

```mermaid
flowchart TB
    subgraph SIGNED["Cites a signed human decision"]
        A1["vault apply<br/>case prefix vault-"]
        A2["Class elevation<br/>case prefix vc-elev-<br/>opens a pull request"]
        A3["Decision elevation<br/>case prefix vc-decelev-<br/>opens a pull request"]
        A4["Decide routes with a signed 31403<br/>write the derived summary graph"]
    end
    subgraph RECO["Changes nothing shared"]
        B1["Decide routes without a signed event<br/>stored as a recommendation, case stays open"]
    end
    subgraph OUTSIDE["Outside the rule"]
        C1["Ingest write-back<br/>needs Admin or Owner, no signed decision<br/>labelled unsigned-administrative"]
        C2["ontomark apply<br/>an operator's tool, checks no signature"]
        C3["A direct commit to the corpus repository"]
    end
    FORUM["Forum confirmation at the point of use"]
    A1 --> FORUM
    A2 --> FORUM
    A3 --> FORUM
    C1 -.->|"refused for elevation and vault cases"| SIGNED
    classDef ok fill:#dff0d8,stroke:#3c763d,color:#1b1b1b
    classDef neutral fill:#eeeeee,stroke:#666666,color:#1b1b1b
    classDef outside fill:#f2dede,stroke:#a94442,color:#1b1b1b
    class A1,A2,A3,A4,FORUM ok
    class B1 neutral
    class C1,C2,C3 outside
```

Whether the ingest write-back may change the summary graph at all is a decision the owner has not yet made. This drawing replaces ES-23.1 and ES-23.3.

| Box | Where | Symbol |
|---|---|---|
| Class elevation | `visionclaw:src/actors/elevation_actor.rs` | `vc-elev-`, `GitHubPRService` |
| Decision elevation | `visionclaw:src/actors/decision_elevation_actor.rs` | `vc-decelev-` |
| Decide routes, signed or recommendation | `visionclaw:src/handlers/enrichment_proposals_handler.rs` | `admit_decision`, `recommendation`, `should_write_back` |
| Ingest write-back | `visionclaw:src/handlers/ingest_writeback_handler.rs` | `DECIDE_LEVEL`, `writeback_admission` |
| Label on the unsigned write | `visionclaw:src/services/signed_decision.rs` | `UNSIGNED_ADMINISTRATIVE_LABEL` |
| Forum confirmation | `visionclaw:src/actors/case_application.rs` | `confirm_at_point_of_use` |
