---
id: OM-07
title: Governed creation and amendment — proposal, file and receipt identity
area: ontomark
governing:
  - ../project/agentbox/docs/adr/ADR-2109-governance-decisions-apply-through-vault-edit.md
adrs: [ADR-2109, ADR-OM-007]
sources:
  - ../project/agentbox/management-api/adapters/orchestrator/local-process-manager.js
  - ../project/agentbox/management-api/lib/ontology-apply.js
  - ../ontomark/crates/ontomark-compile/src/write/create.rs
  - ../ontomark/crates/ontomark-compile/src/write/apply.rs
  - ../ontomark/crates/ontomark-compile/src/write/proposal.rs
verified_commit: {agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, ontomark: 8222170c5243f58f1f9a93ac800660dfe0197ac4}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## OM-07.1 Outcome selection and case identity

```mermaid
flowchart TD
    A["approve outcome<br/>local-process-manager.js:218"] --> Q["Resolve same case and ontology panel;<br/>proposal digest must equal decision tag<br/>local-process-manager.js:380,398,401"]
    P["promote or demote outcome<br/>local-process-manager.js:227"] --> R["Roster and own-key refusal<br/>local-process-manager.js:233,509"]
    Q --> R
    R --> B["Resolve request; compare request tag and signed IRI<br/>local-process-manager.js:420,445,451"]
    B --> D["Dispatch by outcome and proposal kind<br/>ontology-apply.js:372"]
    D --> C["create proposal: reconstruct staged Markdown<br/>ontology-apply.js:560,578"]
    D --> M["promote amend: stage proposal JSON<br/>ontology-apply.js:692"]
    D --> E["ordinary status edit or demotion<br/>ontology-apply.js:410"]
    B -.-> X["TENSION: explicit promote checks request tag,<br/>but lacks approve's proposal-digest equality check<br/>local-process-manager.js:445,401"]
```

**What it shows.** Approve and explicit promote have different checks before reaching the same amendment writer. A valid proposal digest inside the CLI does not prove that it is the case digest used by the caller.

**Why it is this way.** ADR-2109 added approve-to-amend handling after explicit promotion. The source retains the equality check in that specialised branch. The probe reproduces the discrepancy below signature admission; it does not establish a relay bypass.
