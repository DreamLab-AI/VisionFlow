---
id: VF-01
title: Repo composition and the canon — document taxonomy, ADR lifecycle, index gate
area: visionflow
governing:
  - docs/BASELINE-visionflow.md
  - docs/README.md
  - docs/architecture/repository-map.md
adrs: [ADR-2001, ADR-2002, ADR-2005, ADR-2006, ADR-2007, ADR-2010, ADR-2011, ADR-2012, ADR-2013, ADR-2018, ADR-2019, ADR-2020, ADR-2021, ADR-2026]
sources:
  - ./README.md
  - docs/README.md
  - docs/BASELINE-visionflow.md
  - docs/adr/README.md
  - docs/adr/PREAMBLE.md
  - docs/adr/TEMPLATE.md
  - docs/adr/ADR-2001-corpus-consolidation.md
  - docs/adr/ADR-2002-static-copy-only-website.md
  - docs/adr/ADR-2003-pages-artifact-deploy.md
  - docs/adr/ADR-2004-diagram-baseline-vendored-render-gate.md
  - docs/adr/ADR-2005-drift-counter-allowlist-substrate-sourced.md
  - docs/adr/ADR-2006-canon-owns-crossrepo-view-not-implementation.md
  - docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md
  - docs/adr/ADR-2008-estate-health-collected-by-ci-read-by-the-dream-cycle.md
  - docs/adr/ADR-2009-webgl-mesh-deep-is-sidecar-only.md
  - docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md
  - docs/adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md
  - docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md
  - docs/adr/ADR-2013-sovereign-corpus-is-ecosystem-canon.md
  - docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md
  - docs/adr/ADR-2020-pele-renders-every-estate-diagram.md
  - docs/adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md
  - docs/adr/ADR-2024-provenance-and-certification-freshness.md
  - docs/business/roadmap-2026-11-to-2028-04.md
  - docs/archive/adr/README.md
  - scripts/adr-index-gen.cjs
  - scripts/adr-index-gen.js
  - tests/gates/adr-checker-pin.test.sh
  - docs/purpose.md
  - docs/current-focus.md
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - .github/workflows/adr-index.yml
  - scripts/adr-ratchet.sh
  - docs/architecture/repository-map.md
  - docs/architecture/compatibility-matrix.md
  - docs/architecture/licensing.md
  - docs/architecture/status-reconciliation.md
  - docs/architecture/pod-tier-matrix.md
  - docs/architecture/adr-status-contract.md
  - docs/PRD-augmentation-conditions.md
  - docs/DDD-augmentation-conditions-context.md
  - docs/PRD-sovereign-corpus.md
  - docs/engineering/sovereign-corpus-contracts.md
  - website/static/index.html
  - docs/protocol/event-kind-registry.md
  - docs/protocol/identity-spine.md
  - docs/terminology.md
  - docs/roadmap.md
  - docs/ecosystem-map.md
  - docs/releases/README.md
  - docs/releases/ecosystem-release.schema.json
  - docs/registers/gap-register-v1.3.md
  - docs/registers/F9-federation-fork-record.md
  - docs/PRD-website.md
  - docs/site-verification.md
  - docs/closeout/final-design.md
  - docs/estate-review/README.md
  - docs/engineering/README.md
  - docs/engineering/ADR-004-harness-engineering-framework.md
  - docs/engineering/ADR-005-mandate-at-grant-governance.md
verified_commit: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab
---

## VF-01.2 Document taxonomy — which class a file belongs to, and who owns its truth

> **Superseded** by VF-01.16 at dae9ac0 (frozen at 3ae784e).

```mermaid
flowchart LR
    classDef norm fill:#dfeeda,stroke:#3f7a2f,color:#111
    classDef spec fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef reg fill:#f6efd8,stroke:#8a7020,color:#111
    classDef frozen fill:#ededed,stroke:#777,color:#111
    classDef other fill:#f2e6f5,stroke:#7a4a8a,color:#111

    subgraph LIVING["NORMATIVE — the living decision surface"]
        BASE["docs/BASELINE-visionflow.md<br/>doc_id VF-BASELINE, version 0.5.4<br/>'Invariants' section IS the compliance surface<br/>BASELINE-visionflow.md:301"]:::norm
        LED["docs/adr/ — thin ledger, 24 records ADR-2001..2024<br/>generated index + hand-written PREAMBLE + TEMPLATE<br/>docs/adr/README.md:29"]:::norm
    end

    subgraph SPECS["REQUIREMENT AND DESIGN SET"]
        PRD["docs/PRD-*.md — 7 records<br/>website, ecosystem-alignment, judgment-broker,<br/>gap-close-sprint, gap-close-canon, augmentation-conditions,<br/>sovereign-corpus (added with ADR-2013) — docs/README.md:33,35"]:::spec
        DDD["docs/DDD-*.md — 6 bounded-context records<br/>website, ecosystem-alignment, judgment-broker,<br/>gap-close, gap-close-canon, augmentation-conditions<br/>docs/README.md:34"]:::spec
        ARCH["docs/architecture/ — compatibility-matrix.md:10,<br/>repository-map.md:8, licensing.md:1,<br/>pod-tier-matrix.md:1, status-reconciliation.md:1,<br/>adr-status-contract.md:1 — the three-axis evidence contract"]:::spec
        PROTO["docs/protocol/identity-spine.md:6<br/>the shared did:nostr contract, plus mesh-smoke-test.md<br/>and the cross-mesh allocation table event-kind-registry.md:8"]:::spec
    end

    subgraph EVID["REGISTERS, RELEASES AND EVIDENCE"]
        REG["docs/registers/ — gap-register v1.1 / v1.2 / v1.3<br/>plus the F9 fork record<br/>gap-register-v1.3.md:5 forward-chains, never edits in place;<br/>frozen 2026-11-16, status now in the open-work register — gap-register-v1.3.md:3"]:::reg
        REL["docs/releases/ — releases/README.md:8 generator invocation,<br/>ecosystem-release.schema.json; no committed manifest since the v1 candidate<br/>was deleted on 2026-10-15 — see VF-07"]:::reg
        CLOSE["docs/closeout/final-design.md:5 and docs/estate-closeout/<br/>dated audits — evidence of a day, not the living view"]:::reg
        REVIEW["docs/estate-review/README.md:3<br/>in-progress estate assessment + closeout programme CP-01..CP-09<br/>linked at docs/estate-review/README.md:193; since 2026-11-16 a dated<br/>audit record, not a to-do list — docs/estate-review/README.md:10"]:::reg
    end

    subgraph WORDS["VOCABULARY AND DIRECTION"]
        TERM["docs/terminology.md:19<br/>canon for ontology / knowledge graph / reasoning / grounding"]:::other
        ROAD["docs/roadmap.md:11<br/>a pointer, not a second plan — still names ADR-2007<br/>as owner of sequencing; see the Drift below"]:::other
        BIZ["docs/business/ — the 18-month business roadmap, proposed with ADR-2021<br/>and marked superseded when the owner rejected it on 2026-11-16<br/>roadmap-2026-11-to-2028-04.md:3 and roadmap-2026-11-to-2028-04.md:5<br/>DRIFT: roadmap.md:3 and docs/README.md:29 still call it proposed"]:::other
        MAP["docs/ecosystem-map.md:3<br/>sibling synthesis + gap register"]:::other
    end

    subgraph FROZEN["FROZEN — rationale only, never authority"]
        ARCHV["docs/archive/adr/ — ADR-001..007, frozen 2026-08-31<br/>archive/adr/README.md:3 'Do not add or edit records here'"]:::frozen
        ENG["docs/engineering/ — its OWN ADR-004 / ADR-005 sequence<br/>engineering/README.md:3 — a distinct namespace,<br/>out of scope of the 2026-08-31 cut — BASELINE-visionflow.md:272-273"]:::frozen
    end

    BASE --> LED
    LED -.->|"each record names its governing doc in frontmatter 'domain'"| BASE
    ARCHV -.->|"citable as evidence and history"| BASE
    ENG -.->|"number collision with archived canon ADR-004/005"| ARCHV
    EMPTY["no docs/governance/ in the tree at this revision<br/>no governed content ships from it"]:::frozen
    WORDS -.-> EMPTY
```

**Drift (roadmap vs ADR-2007):** the roadmap still says ADR-2007 and the closeout programme "now own estate-wide sequencing" (`docs/roadmap.md:11`). ADR-2007 itself records that coordinating role as overtaken by the 2026-09-21 planning cycle and narrows the decision to its evidence rule (`docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md:26`). The roadmap's newest entry points at the business roadmap that ADR-2021 proposed and still calls it proposed (`docs/roadmap.md:3`), although the record is now rejected (`docs/adr/README.md:53`).

## VF-01.3 Lookup and authority order — how a reader resolves a claim
```mermaid
flowchart TB
    classDef step fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef deny fill:#f7dede,stroke:#a33333,color:#111

    Q(["A claim about what VisionFlow is or runs"])
    Q --> S1["1. The governing doc for the domain<br/>docs/BASELINE-visionflow.md<br/>docs/adr/PREAMBLE.md:12"]:::step
    S1 --> S2["2. Its file:line citations into code and config<br/>the doc names them; follow them, do not trust the prose<br/>BASELINE-visionflow.md:51 ground-truth order"]:::step
    S2 --> S3["3. The ledger records that AMEND it<br/>docs/adr/README.md:31 index table"]:::step
    S3 --> S4["4. docs/archive/adr/ — RATIONALE AND HISTORY ONLY<br/>archive/adr/README.md:5 frozen because it drifted"]:::step
    S4 -.->|"NEVER as authority"| DENY["INVARIANT: live code/config in this repo outranks<br/>legacy ADR prose, never the reverse<br/>BASELINE-visionflow.md:51-52"]:::deny

    ROUTE["Domain routing table — one row today<br/>docs/adr/PREAMBLE.md:10<br/>'What VisionFlow is, the static website,<br/>the canon/governance role, CI gates' -> BASELINE-visionflow.md"]:::step
    S1 --- ROUTE
    AXES["The three status axes and the lineage-vs-supersession split<br/>are defined outside the ledger, in the estate evidence contract<br/>docs/adr/PREAMBLE.md:23<br/>docs/architecture/adr-status-contract.md:8"]:::step
    ROUTE --- AXES
```

## VF-01.4 ADR record lifecycle — three independent status axes
```mermaid
stateDiagram-v2
    direction LR
    state "decision_status" as DEC {
        [*] --> proposed
        proposed --> accepted
        proposed --> rejected
        accepted --> superseded
    }
    state "implementation_status" as IMP {
        [*] --> none
        none --> partial
        partial --> complete
    }
    state "activation_status" as ACT {
        [*] --> inactive
        inactive --> staged
        staged --> live
    }
    note right of DEC
      Enum enforced at adr-index-gen.cjs:43
      A value outside the set is a hard error,
      not a warning: adr-index-gen.cjs:134
    end note
    note right of IMP
      adr-index-gen.cjs:44
      ADR-2005 frontmatter reads complete since
      2026-09-05 (ADR-2007-estate-closeout-evidence-roadmap.md:58-59),
      but its Consequences text still says partial
      ADR-2005-drift-counter-allowlist-substrate-sourced.md:46-47
    end note
    note right of ACT
      adr-index-gen.cjs:45
      ADR-2007 sits accepted/complete/live and
      carries evidence_class and acceptance_boundary
      ADR-2007-estate-closeout-evidence-roadmap.md:5-7
      ADR-2007-estate-closeout-evidence-roadmap.md:14-15
    end note
```

**Drift (ADR-2005 frontmatter vs body):** the record's frontmatter and the generated index read `accepted / complete / live` (`docs/adr/ADR-2005-drift-counter-allowlist-substrate-sourced.md:6`, `docs/adr/README.md:37`), after the 2026-09-05 acceptance pass moved it from partial to complete (`docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md:58-59`). Its Consequences paragraph was never amended and still says `implementation_status` is partial because two of four axes are not policed (`docs/adr/ADR-2005-drift-counter-allowlist-substrate-sourced.md:46-47`).

## VF-01.6 What adr-index-gen.cjs walks, validates and emits
```mermaid
flowchart TB
    classDef io fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef check fill:#f6efd8,stroke:#8a7020,color:#111
    classDef out fill:#e6f0dc,stroke:#4a7a2a,color:#111

    CLI["node scripts/adr-index-gen.cjs docs/adr [--check]<br/>adr-index-gen.cjs:100"]:::io
    CANON["NOT this file: the estate's canonical ledger checker is the separate scripts/adr-index-gen.js, published from VisionFlow since 2026-12-20,<br/>with --check-index and a per-ledger .ledger.json; consumers pin it by commit and sha256, and must not pin this older, narrower file<br/>adr-index-gen.js:8-12, adr-status-contract.md:23 and adr-status-contract.md:25"]:::io
    CLI -.- CANON
    CLI --> WALK["walk(): recursive *.md,<br/>SKIPPING README.md and PREAMBLE.md<br/>adr-index-gen.cjs:84 / :91-92"]:::io
    WALK --> FM["parseFrontmatter(): minimal YAML —<br/>flat scalars plus inline [a, b] lists only<br/>adr-index-gen.cjs:57"]:::io

    FM --> V1["required fields present — 12 of them<br/>adr-index-gen.cjs:28 / :119"]:::check
    V1 --> V2["required scalars non-empty<br/>list fields supersedes/superseded_by exempt<br/>adr-index-gen.cjs:127-128"]:::check
    V2 --> V3["enum membership: decision / implementation /<br/>activation / repo where repo == visionflow<br/>adr-index-gen.cjs:42 / :134"]:::check
    V3 --> V7["evidence gate (ADR-2007): records dated on or after<br/>2026-10-31 must carry evidence_class and<br/>acceptance_boundary — adr-index-gen.cjs:39 / :139-143;<br/>evidence_class is validated wherever present,<br/>as + joined members of five classes — adr-index-gen.cjs:40 / :146-150"]:::check
    V7 --> V4["supersedes and superseded_by must be lists<br/>adr-index-gen.cjs:156"]:::check
    V4 --> V5["unique ids across the tree<br/>adr-index-gen.cjs:166"]:::check
    V5 --> V6["reciprocity walk, both directions — warnings only:<br/>'X' not present in tree, adr-index-gen.cjs:172 / :179,<br/>or back edge missing, adr-index-gen.cjs:174 / :181 —<br/>a one-sided supersession still passes the gate"]:::check

    EDGE["the ledger's one supersession edge today:<br/>ADR-2020 supersedes ADR-2004, and both sides are recorded —<br/>ADR-2020-pele-renders-every-estate-diagram.md:8, docs/adr/README.md:36 / :52;<br/>ADR-2012 and ADR-2013 still retire prior canon claims in prose<br/>with supersedes: [] — ADR-2012-sidestr-settlement-is-ecosystem-canon.md:8,<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:8"]:::check
    V6 -.-> EDGE

    V6 -->|"errors > 0"| FAIL["exit 1, README NOT generated<br/>adr-index-gen.cjs:186"]
    V6 -->|"--check and 0 errors"| CHECKOK["print 'ok: N ADR(s) valid', write nothing<br/>adr-index-gen.cjs:216"]:::out
    V6 -->|"no --check and 0 errors"| EMIT["emit docs/adr/README.md<br/>adr-index-gen.cjs:218"]:::out

    EMIT --> P1["header comment: GENERATED, DO NOT EDIT BY HAND<br/>docs/adr/README.md:1"]:::out
    EMIT --> P2["PREAMBLE.md inlined verbatim so the routing prose<br/>survives regeneration<br/>adr-index-gen.cjs:202-203"]:::out
    EMIT --> P3["record count line + 10-column table,<br/>rows sorted numerically by id<br/>adr-index-gen.cjs:192 / :205-206"]:::out

    EXEMPT["TEMPLATE.md is id ADR-NNNN: it must carry every key<br/>but is exempt from value-level checks, the evidence gate<br/>and the index — adr-index-gen.cjs:51 / :123"]:::check
    V1 -.-> EXEMPT

    OPT["Two fields ride outside the generator's checks entirely:<br/>domain — which governing doc this record amends —<br/>ADR-2002-static-copy-only-website.md:14,<br/>and lineage — which legacy record it distils or reverses<br/>ADR-2002-static-copy-only-website.md:15"]:::io
    V1 -.-> OPT
```

## VF-01.8 The adr-index.yml gate — four steps: format, ratchet, canonical-checker pin, drift

> **Superseded** by ET-16.3 at 37c338a (frozen at 3eb8575c485e).

```mermaid
sequenceDiagram
    autonumber
    participant PR as "Push to main or pull request touching docs/adr/**, the generator or the ratchet"
    participant GH as "GitHub Actions — adr-index.yml:1"
    participant NODE as "node 22 — adr-index.yml:48"
    participant GEN as "scripts/adr-index-gen.cjs"
    participant RAT as "scripts/adr-ratchet.sh"
    participant PIN as "tests/gates/adr-checker-pin.test.sh"
    participant IDX as "docs/adr/README.md (committed artefact)"

    PR->>GH: "paths filter on push to main (adr-index.yml:10) and on pull_request (adr-index.yml:21)"
    Note over GH: "both filters name docs/adr/**, both generators, the vendored checker's licence, the status contract, the pin test,<br/>adr-ratchet.sh and the workflow: adr-index.yml:13-20 and adr-index.yml:23-30 — permissions are contents: read only, adr-index.yml:34"
    GH->>NODE: "checkout with fetch-depth 0 so the ratchet can diff base to head (adr-index.yml:43), then setup-node"
    NODE->>GEN: "step 1 — adr-index-gen.cjs docs/adr --check"
    Note over GEN: "validates frontmatter, then exits 1 on any invalid record<br/>adr-index.yml:52"
    GEN-->>NODE: exit 0 or 1
    NODE->>RAT: "step 2 — adr-ratchet.sh docs/adr BASE github.sha (adr-index.yml:57)"
    Note over RAT: "BASE is the PR base sha, else the push's before sha<br/>adr-index.yml:56 — an all-zeros or unknown base is skipped, adr-ratchet.sh:46"
    RAT->>RAT: "backlog rule: classify each ADR file in the git range (adr-ratchet.sh:69)"
    Note over RAT: "added and still proposed counts as backlog (adr-ratchet.sh:74),<br/>added already decided is reported, not counted (adr-ratchet.sh:73),<br/>an ADR-Ratchet commit trailer exempts the record it names (adr-ratchet.sh:64),<br/>a modified record that left proposed counts as closed (adr-ratchet.sh:75)"
    RAT->>RAT: "evidence gate (ADR-2007): a record that becomes complete or live in the range<br/>must carry evidence_class and acceptance_boundary at head (adr-ratchet.sh:92-94)"
    alt a closing record lacks either field
        RAT-->>GH: "::error file=... then ADR-RATCHET-FAIL, exit 1 (adr-ratchet.sh:109-111)"
    else added undecided is at most closed from proposed
        RAT-->>NODE: "ADR-RATCHET-OK, exit 0 (adr-ratchet.sh:115-116)"
    else more added than closed, before the rule's end date
        RAT-->>GH: "::error:: then ADR-RATCHET-FAIL, exit 1 (adr-ratchet.sh:123-125)"
    end
    Note over RAT: "the backlog rule self-expires: ADR_RATCHET_UNTIL defaults to 2026-10-20 (adr-ratchet.sh:44),<br/>after which a failing count is reported and passes (adr-ratchet.sh:118-121),<br/>the evidence gate is not tied to that date (adr-ratchet.sh:31)"
    NODE->>PIN: "step 3 — bash tests/gates/adr-checker-pin.test.sh (adr-index.yml:61-62)"
    Note over PIN: "the canonical checker consumers fetch must stay byte-identical to the sha256 recorded in the status contract,<br/>and a stale index and an out-of-ledger repo must still be refused<br/>adr-checker-pin.test.sh:27-33 and adr-checker-pin.test.sh:72-81"
    PIN-->>NODE: exit 0 or 1
    NODE->>GEN: "step 4 — regenerate WITHOUT --check"
    GEN->>IDX: rewrite the index in the working tree
    NODE->>IDX: "git diff --quiet -- docs/adr/README.md"
    alt index drifted from the records
        IDX-->>GH: "::error:: README.md is out of date, diff printed, exit 1"
        Note over GH: adr-index.yml:70
    else in sync
        IDX-->>GH: green
    end
    Note over PR,IDX: "INVARIANT: the index is a build artefact — never hand-edited.<br/>Prose changes go in PREAMBLE.md, which is inlined verbatim.<br/>docs/adr/README.md:1"
    Note over PR,IDX: "DIVERGENCE: the BASELINE change process (BASELINE-visionflow.md:357-362)<br/>also requires updating the governing doc IN THE SAME CHANGE as any new<br/>ADR, but nothing in this gate enforces that half — adr-index.yml checks<br/>frontmatter validity, the ratchet's two rules and index freshness.<br/>The BASELINE coupling is a convention, not a gate."
```

**Debt (expired backlog rule):** `ADR_RATCHET_UNTIL` defaults to 2026-10-20 (`scripts/adr-ratchet.sh:44`) and the workflow does not override it (`.github/workflows/adr-index.yml:55-57`), so since 2026-10-21 the backlog half only reports. The step is still named "a new proposal must close a proposed one" (`.github/workflows/adr-index.yml:54`). ADR-2021 landed `proposed` on 2026-10-30 under the reported-only rule, and the owner rejected it on 2026-11-16 (`docs/adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md:4-5`, `docs/adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md:19`). Only the evidence gate still blocks.

## VF-01.10 The first thirteen ledger records — domain, lineage and what each forecloses
```mermaid
flowchart TB
    classDef live fill:#e6f0dc,stroke:#4a7a2a,color:#111
    classDef part fill:#f9f0d5,stroke:#8a7020,color:#111
    classDef prop fill:#ededed,stroke:#777,color:#111
    BASE["docs/BASELINE-visionflow.md — the governing doc every record names"]

    A1["ADR-2001 corpus consolidation<br/>accepted / complete / live<br/>archives ADR-001..007, creates the 2xxx ledger<br/>ADR-2001-corpus-consolidation.md:30"]:::live
    A2["ADR-2002 copy-only static website<br/>reverses legacy ADR-001 D1/D3 Rust+WASM<br/>ADR-2002-static-copy-only-website.md:30"]:::live
    A3["ADR-2003 Pages artifact deploy<br/>reverses legacy ADR-001 D4 gh-pages branch push<br/>ADR-2003-pages-artifact-deploy.md:29"]:::live
    A4["ADR-2004 committed diagram baseline, vendored Mermaid<br/>diverges from legacy ADR-005 D3<br/>ADR-2004-diagram-baseline-vendored-render-gate.md:30"]:::live
    A5["ADR-2005 drift counter, allowlist-anchored, fail-open per axis<br/>accepted / complete / live in frontmatter; body still says partial<br/>ADR-2005-drift-counter-allowlist-substrate-sourced.md:30"]:::live
    A6["ADR-2006 canon-only — cross-repo view, never substrate truth<br/>makes BASELINE Invariant 4 a standing constraint<br/>ADR-2006-canon-owns-crossrepo-view-not-implementation.md:37"]:::live
    A7["ADR-2007 estate closeout evidence roadmap<br/>accepted / complete / live — narrowed to its evidence rule<br/>(owner decision 2026-10-02); the coordinating-roadmap half<br/>is overtaken by the planning cycle — ADR-2007-estate-closeout-evidence-roadmap.md:26"]:::live
    A8["ADR-2008 estate health collected by CI, read by the dream cycle<br/>extends ADR-2006 — see VF-03<br/>ADR-2008-estate-health-collected-by-ci-read-by-the-dream-cycle.md:34"]:::live
    A9["ADR-2009 webgl-mesh deep is sidecar-only<br/>applies the ADR-2008 pattern, parks a rotation slot — see VF-04<br/>ADR-2009-webgl-mesh-deep-is-sidecar-only.md:36"]:::live
    A10["ADR-2010 the six augmentation conditions are the canon's audit lens<br/>accepted / complete / staged — extends ADR-2006 by giving<br/>the cross-repo view a rubric — see VF-01.13 and VF-05.13<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:26"]:::live
    A11["ADR-2011 operator-declared task properties set the boundary<br/>accepted / complete / staged — applies the ADR-2010 lens<br/>to the one field that decides escalation<br/>ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:26"]:::live
    A12["ADR-2012 sidestr settlement is ecosystem canon<br/>PROPOSED / partial / inactive — sibling source verified,<br/>no estate activation — see VF-01.14<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:5-7"]:::prop
    A13["ADR-2013 sovereign corpus is ecosystem canon<br/>accepted / partial / staged — one vault, one parser,<br/>one gate; carries no implementation of its own — see VF-01.15<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:5-7"]:::part

    BASE --- A1
    BASE --- A2
    BASE --- A3
    BASE --- A4
    BASE --- A5
    BASE --- A6
    BASE --- A7
    BASE --- A12
    A6 -->|"lineage: extends"| A8
    A8 -->|"lineage: applies the same pattern"| A9
    A2 -->|"the build ADR-2003 publishes"| A3
    A6 -->|"lineage: extends, gives the view a rubric"| A10
    A10 -->|"lineage: applies the lens to the escalation field"| A11
    BASE --- A13
```

**Drift (the `domain` field is not universal):** the ledger is meant to be a thin amendment layer over one governing document, and twenty-two of the twenty-five records name `BASELINE-visionflow.md` as their `domain` (for example `docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:14`). ADR-2001, ADR-2007 and ADR-2020 carry no `domain` key at all (`docs/adr/ADR-2001-corpus-consolidation.md:1-14`, `docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md:1-16`, `docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:1-16`). The generator never checks the field (VF-01.6), so nothing flags the gap. Records ADR-2014 to ADR-2026 are outside this panel (the ledger has no ADR-2025); their statuses are in the index at `docs/adr/README.md:46-57`.

**Open:** ADR-2012 withdraws three published claims in prose while leaving `supersedes: []` empty (`docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:8`); nothing states how a retirement that is not a supersession is represented in the generated index.

## VF-01.11 The canon boundary — what VisionFlow may and may not assert
```mermaid
flowchart LR
    classDef may fill:#e6f0dc,stroke:#4a7a2a,color:#111
    classDef mayn fill:#f7dede,stroke:#a33333,color:#111

    VF["VisionFlow canon"]
    VF --> M1["MAY own: the compatibility matrix<br/>compatibility-matrix.md:22"]:::may
    VF --> M2["MAY own: the release-evidence manifest<br/>releases/README.md:3 — see VF-07"]:::may
    VF --> M3["MAY own: the shared maturity vocabulary<br/>ADR-002 ladder, read from the substrates' own fields<br/>ADR-2006-canon-owns-crossrepo-view-not-implementation.md:41"]:::may
    VF --> M4["MAY report observed signals: CI conclusion, release tag, HTTP status<br/>ADR-2008-estate-health-collected-by-ci-read-by-the-dream-cycle.md:76"]:::may

    VF -.-> N1["MAY NOT hold substrate implementation<br/>no server, DB or Rust here<br/>ADR-2006-canon-owns-crossrepo-view-not-implementation.md:35"]:::mayn
    VF -.-> N2["MAY NOT overwrite a substrate's own status<br/>repo-local docs stay authoritative for their own code"]:::mayn
    VF -.-> N3["MAY NOT publish a maturity claim above its evidence tier<br/>that is a governance DEFECT, not a footnote<br/>BASELINE-visionflow.md:322"]:::mayn
    VF -.-> N4["MAY NOT assert a count without one queryable source<br/>policed by the ADR-2005 drift gate<br/>BASELINE-visionflow.md:324"]:::mayn
    VF -.-> N5["MAY NOT read a crate release or oracle pass as an estate feature —<br/>source, publication and activation are separate sidestr claims;<br/>activation needs the owning substrate's deployment receipt<br/>BASELINE-visionflow.md:326-328"]:::mayn
    VF --> M5["MAY own a grading rubric over the substrates' own code —<br/>the six augmentation conditions, each cell cited to file:line<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:28"]:::may

    EXT["EXTERNAL: the substrates own their own implementation truth —<br/>VisionClaw VC-nn, Stratum PUB, NODE, FLOW and DEP-nn,<br/>agentbox AB-nn (frozen: Stratum replaced it as the runtime),<br/>solid-pod-rs SP-nn, nostr-rust-forum NF-nn,<br/>dreamlab-ai-website DW-nn, knowledgeGraph KG-nn,<br/>vowl-wasm VW-nn, visionGraph VG-nn, sidestr-rs SR-nn,<br/>estate ES-nn"]
    N2 -.-> EXT
```

## VF-01.12 Known divergences the BASELINE itself records — the canon's own defect list

> **Superseded** by ET-16.7 at 37c338a (frozen at 3eb8575c485e).

```mermaid
flowchart TB
    classDef drift fill:#f7dede,stroke:#a33333,color:#111
    classDef settled fill:#e6f0dc,stroke:#4a7a2a,color:#111

    SRC["Ground truth: website/build.sh is copy-only<br/>ADR-2002-static-copy-only-website.md:30"]:::settled

    D1["DRIFT: BASELINE-visionflow.md:245-253 still records two README sentences ('The site is a Rust/WASM build' at the old line 192,<br/>'wasm-pack builds both WASM crates' at the old line 196) as open, but the README<br/>at this stamp is 168 lines, says static HTML, CSS and JavaScript and carries neither — ./README.md:85"]:::drift
    D2["DOC-DRIFT: site-verification.md:10 'builds both WASM crates'<br/>and site-verification.md:17 'wasm-pack release builds complete'"]:::drift
    D3["DOC-DRIFT: PRD-website.md:124 still specifies two required<br/>WASM modules, mesh-hero and particle-field,<br/>with PRD-website.md:132 a 300 KB gzip WASM budget"]:::drift
    SRC -.->|"contradicted by"| D1
    SRC -.->|"contradicted by"| D2
    SRC -.->|"contradicted by"| D3

    S1["SETTLED: Tailwind Play CDN never shipped — local CSS ratified<br/>BASELINE-visionflow.md:254"]:::settled
    S2["SETTLED: gh-pages branch push superseded by the Pages actions<br/>BASELINE-visionflow.md:258"]:::settled

    O1["DRIFT: BASELINE still records an ontology-bridge tool count of two figures<br/>in one README diagram (old lines 148 '7' and 155 '12'), but the README diagram<br/>at this stamp has no MCP tool-count node — ./README.md:44-59<br/>BASELINE-visionflow.md:261-268"]:::drift
    O5["OPEN: the README's architecture diagram no longer routes Loom or sidestr-rs through an Agentbox node and now draws Stratum, ./README.md:52 and ./README.md:54,<br/>but says which Agentbox grounding, proposal, activity and pod paths Stratum takes over is not recorded, so they are not redrawn, ./README.md:61"]:::drift
    O2["OPEN: dual ADR numbering hazard — docs/engineering/<br/>carries its own ADR-004 and ADR-005<br/>BASELINE-visionflow.md:275<br/>engineering/ADR-005-mandate-at-grant-governance.md:3 self-labels speculative"]:::drift
    O3["OPEN: legacy ADR-007 governance-loop closure is specified,<br/>not shipped; cross-repo, tracked here not fixed here<br/>BASELINE-visionflow.md:281"]:::drift
    O4["OPEN: the diagram-render gate shipped under a different design<br/>than legacy ADR-005 D3 named — intent honoured,<br/>named artefact absent<br/>BASELINE-visionflow.md:269"]:::drift

    INV["INVARIANT: BASELINE-visionflow.md:6 pins the document's own<br/>verified_commit; each dated subsection instead carries the commit<br/>at which ITS facts were last checked (ADR-2008 subsection: pending<br/>vs c205575, BASELINE-visionflow.md:215; ADR-2010/2011 subsection:<br/>03db671, BASELINE-visionflow.md:241) — per the change process<br/>(BASELINE-visionflow.md:357-362) this is intended per-section staging,<br/>not undetected drift, provided every subsection is re-recorded when its<br/>own facts change"]:::settled
```

**Drift (BASELINE subsections lag the ledger):** the INVARIANT above holds only if every subsection is re-recorded when its own facts change, and at this stamp three have not been; the fourth, ADR-2019, agrees since its activation moved from live to inactive (`docs/BASELINE-visionflow.md:399`, `docs/adr/README.md:51`). BASELINE gives ADR-2010 as partial/staged and ADR-2011 as none/inactive (`docs/BASELINE-visionflow.md:236-240`), while both records read complete/staged (`docs/adr/README.md:42-43`). It calls ADR-2014 to ADR-2016 proposed, unimplemented and inactive (`docs/BASELINE-visionflow.md:376`), while the index shows ADR-2014 and ADR-2016 accepted/partial/staged and ADR-2015 accepted/none/inactive (`docs/adr/README.md:46-48`). It still describes ADR-2007 as a staged proposal (`docs/BASELINE-visionflow.md:484-493`), while the record is accepted/complete/live (`docs/adr/README.md:39`).

## VF-01.13 The augmentation conditions enter canon — a rubric, a graded table and a gate
```mermaid
flowchart TB
    classDef rec fill:#dfeeda,stroke:#3f7a2f,color:#111
    classDef tbl fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef gate fill:#f6efd8,stroke:#8a7020,color:#111
    classDef ext fill:#f2e6f5,stroke:#7a4a8a,color:#111

    SRC["arXiv 2609.12482 — six conditions C1 to C6<br/>adopted as the canon's audit lens for every surface<br/>where a human decides on an agent's behalf<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:26"]:::rec

    SRC --> D1["D1 — the compatibility matrix carries one row per condition<br/>per substrate, status absent, partial or measured, each cell<br/>cited to file:line. A status may be raised ONLY by a citation<br/>to code or a runtime receipt, never by a document<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:28"]:::rec
    SRC --> D2["D2 — CP-05 and CP-07 name the conditions they discharge;<br/>CP-05 cannot exit while C2 or C3 is absent on any substrate<br/>that publishes or consumes kind 31403<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:29"]:::rec
    SRC --> D3["D3 — the workflow record lists its required fields and<br/>marks which substrate owns each. A field with no owner<br/>is a MATRIX DEFECT, not a footnote<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:30"]:::rec
    SRC --> D4["D4 — no surface may fabricate a human's rationale, an agent's<br/>intent or a confidence value. Absence renders as absence<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:31"]:::rec

    D1 --> TBL["docs/architecture/compatibility-matrix.md:36<br/>Augmentation conditions, graded 2026-09-15<br/>six rows by three substrate columns, 18 cells<br/>compatibility-matrix.md:40"]:::tbl
    TBL --> R1["C1 partial, partial, measured — compatibility-matrix.md:42"]:::tbl
    TBL --> R2["C2 and C3 measured across all three — compatibility-matrix.md:43-44"]:::tbl
    TBL --> R3["C4 to C6 are LONGITUDINAL: a first measured is a baseline,<br/>not a pass — compatibility-matrix.md:38 — and the<br/>re-grade trigger is 2026-12-14 — compatibility-matrix.md:53"]:::tbl
    D3 --> OWN["all three prior field-ownership defects now have an owner<br/>compatibility-matrix.md:51"]:::tbl

    TBL --> GATE["the table is machine-checked — exit 1 on a missing path,<br/>an elided path, or a measured cell citing a document<br/>BASELINE-visionflow.md:224 — the gate itself is drawn at VF-05.13"]:::gate

    D4 --> VOCAB["docs/terminology.md:51 'vacuous verification'<br/>a signed decision made without the proposal, its provenance<br/>or a human-authored rationale in view"]
    SRC --> VOCAB2["docs/terminology.md:49 augmentation condition<br/>docs/terminology.md:50 task-property triple<br/>docs/terminology.md:52 calibration sample"]

    TIER["ADR-2011 — the operator-declared task-property triple<br/>verifiability, reversibility, stakes — sets the escalation<br/>boundary; a request may TIGHTEN it, never loosen it<br/>ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:28<br/>risk_tier survives as telemetry with no authority of its own<br/>ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md:32"]:::rec
    SRC --> TIER
    TIER --> KINDS["the allocation table mirrors the new tags rather than<br/>new kinds: tp-verifiability, tp-reversibility, tp-stakes,<br/>probe, Delegate ride 31400 to 31405<br/>event-kind-registry.md:107 and event-kind-registry.md:112"]:::tbl

    BASE["BASELINE-visionflow.md:218 carries the subsection;<br/>ADR-2010 and ADR-2011 are pinned to 03db671, a third<br/>commit distinct from the document's own frontmatter<br/>BASELINE-visionflow.md:241"]
    SRC --> BASE

    SIB["EXTERNAL: the mechanics belong to the substrates, not here —<br/>agentbox ADR-2087, VisionClaw ADR-2110, forum ADR-2011.<br/>Canon names them and grades their code, it does not redraw them<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:41<br/>see AB-NN, VC-NN, NF-NN for the implementations"]:::ext
    TIER --> SIB

    SCOPE["INVARIANT: this is ADR-2006 applied, not breached — canon owns<br/>the rubric and the graded view, the substrates own the code it<br/>grades. Implementation of the surface changes belongs to them<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:33"]
    D1 -.-> SCOPE
```

**Drift (record vs graded table):** ADR-2010 still describes its verification step as `scripts/check-citations.cjs` (`docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:45`); the script that actually gates the table is `scripts/check-augmentation-citations.cjs` (see VF-05.13).

**Drift (the grid's third column is history):** the matrix now says every Agentbox cell, including the `agentbox` column of this grid, is true of Agentbox at the revision it cites and not of any runtime the estate ships, and that Stratum has not been graded (`docs/architecture/compatibility-matrix.md:10`, `docs/architecture/compatibility-matrix.md:18`); the 2026-12-14 longitudinal re-grade trigger it names (`docs/architecture/compatibility-matrix.md:53`) has passed with no re-grade recorded there.

## VF-01.14 ADR-2012 sidestr settlement — a PROPOSED record, source now partial, that retires three live claims
```mermaid
flowchart TB
    classDef prop fill:#ededed,stroke:#777,color:#111
    classDef retire fill:#f7dede,stroke:#a33333,color:#111
    classDef ext fill:#f2e6f5,stroke:#7a4a8a,color:#111
    classDef tbl fill:#e4ecf8,stroke:#3a5a8a,color:#111

    REC["PROPOSED — ADR-2012, decision proposed,<br/>implementation PARTIAL, activation inactive<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:5-7<br/>NOT a live surface: VisionFlow carries no substrate code;<br/>partial tracks verified sibling source only<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:15"]:::prop

    REC --> P1["P1 — canon records ONE financial substrate: DreamLab's own<br/>sidestr sidechains. Decision stays proposed and activation<br/>inactive until the implementing records are accepted and their<br/>runtime evidence is filed; verified source may raise<br/>only the implementation axis<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:48-50"]:::prop
    REC --> P2["P2 — Lightning-first is RETIRED as unbuilt, not rescheduled<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:51"]:::retire
    REC --> P3["P3 — the SHA-256d-only anchoring note is RETIRED;<br/>the parent is named by the sidestr/spec short alias<br/>(0.0.2 onwards): tbtc4, btc, txbt4, xbt — header family<br/>follows the parent, and long ids survive as aliases<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:57-62"]:::retire
    REC --> P4["P4 — the kind registry MIRRORS the sidestr 0.0.5 and teller<br/>kinds as externally owned and provisional — 3500, 23500, 23501,<br/>23503, 23510-23514, 33333, 33500-33502, plus teller 30333 and<br/>3700 — and estate-owned 38420 sidestr-account-binding inside<br/>agentbox's 38400-38499 band (ADR-2105)<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:69-79,<br/>event-kind-registry.md:32-38, event-kind-registry.md:64-67<br/>and event-kind-registry.md:79"]:::tbl
    REC --> P5["P5 — custody is stated honestly: the root chain is LEVEL 1<br/>with one signer we operate and is CUSTODIAL; the k-of-n<br/>federation is rung 2 of the hardening path, not reached<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:84-87"]:::prop
    REC --> P6["P6 — no regulatory claim moves; canon may not be cited<br/>as relief for any cell of the ADR-124 matrix<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:91"]:::prop

    P2 --> C1["the claims P2 withdraws were corrected on the published page<br/>on 2026-10-02 (owner decision Q12): the page now says no<br/>Lightning or NWC rail is built and the pill reads<br/>'testnet research only'<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:169<br/>website/static/index.html:685, website/static/index.html:1179-1180"]:::retire
    P1 --> C2["the did:nostr payment-account claim gets a named instrument<br/>for the first time — the README row for sidestr-rs, ./README.md:35<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:45-46"]:::prop

    P4 --> REG["the registry owns the ALLOCATION TABLE; semantics stay with<br/>the originating record — event-kind-registry.md:8<br/>this ratification criterion is now MET: the sidestr 0.0.5 rows,<br/>the teller rows and 38420 are written, with the §2.5 collision<br/>check finding no collision and nothing new in 38400-38499 —<br/>event-kind-registry.md:135,<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:153"]:::tbl

    ROUTE["Cross-repo routing table — canon records which sibling record<br/>carries each part so a reader lands on the implementing decision<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:94"]:::ext
    REC --> ROUTE
    ROUTE --> EXT1["EXTERNAL: agentbox ADR-2096 (now with its 2026-09-26<br/>amendment: attributed crates, EVM only as an in-chain overlay)<br/>to ADR-2103 and PRD-024, solid-pod-rs ADR-2008, VisionClaw<br/>ADR-2111, nostr-rust-forum ADR-2012 — see AB-NN, SP-NN, VC-NN,<br/>NF-NN, SR-01. Canon routes to them, it does not restate their<br/>mechanics — ADR-2012-sidestr-settlement-is-ecosystem-canon.md:99-108"]:::ext

    QUAL["Source qualification 2026-10-01 — sidestr-rs matches spec fe689e9,<br/>seven crates published, oracle CI green; pools, markets, EVM<br/>and Hitch exist in source; sidestr-evm unpublished; agentbox<br/>still produces sidestr:dreamlab with upstream JavaScript and no<br/>overlay is activated — ADR-2012-sidestr-settlement-is-ecosystem-canon.md:113-128<br/>this promotes implementation only, none to partial<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:129-130"]:::tbl
    REC --> QUAL
    BASEL["the BASELINE mirrors it as its own subsection<br/>and keeps ADR-2012 at proposed / partial / inactive<br/>BASELINE-visionflow.md:146-159"]:::tbl
    QUAL --> BASEL

    VER["Ratification evidence is PARTIAL but narrowed: the registry criterion<br/>is met (see REG) and the site's Lightning/NWC claims are withdrawn<br/>(see C1, PR #15, commit 273a934), yet the compatibility matrix still<br/>carries no settlement row — event-kind-registry.md:135,<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:159-160,<br/>decision proposed and activation inactive throughout<br/>ADR-2012-sidestr-settlement-is-ecosystem-canon.md:5-7"]:::retire
    REC --> VER
```

**Tension (ADR-2012 vs the shipped site) — RESOLVED 2026-10-02:** ADR-2012 withdraws the Lightning and NWC rail claims as unbuilt (`docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:51`), and as of owner decision Q12 the deployed page says the same: no Lightning or NWC rail is built, with the status pill reading "testnet research only" (`website/static/index.html:685`, `website/static/index.html:1179-1180`; disposition at `docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:169`). The record itself stays `proposed / partial / inactive` (`docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:5-7`).

**Drift (ADR-2012 context vs HEAD):** the record's context still points at line 597 and lines 1015 to 1016 of the site page for the withdrawn claims, and at README lines 134 and 248 for the payment-account rows (`docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:28-33`); the site sentences have since been rewritten in place — the withdrawal text sits at `website/static/index.html:685` and `website/static/index.html:1179`, and the corrected pill at `website/static/index.html:1180` — and the README was rewritten (165 lines at this stamp), so the README text that record names no longer exists at those lines: the sidestr-rs row now sits at `./README.md:35`.

The roster probes eight published sidestr-rs crates since `26df6c9` (see VF-03.1, estate register ER-3). The site's sidestr-rs tile no longer states a crate count (`website/static/index.html:1271-1274`), and neither does the README (`./README.md:35`), and BASELINE and ADR-2012 keep seven as the count at the 2026-10-01 parity release they record (`docs/BASELINE-visionflow.md:150`, `docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md:118`).

## VF-01.15 ADR-2013 sovereign corpus — four disagreeing doors become one vault, one parser, one gate

> **Superseded** by VF-01.16 at dae9ac0 (frozen at 3ae784e).

```mermaid
flowchart TB
    classDef before fill:#f7dede,stroke:#a33333,color:#111
    classDef rec fill:#dfeeda,stroke:#3f7a2f,color:#111
    classDef inv fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef ext fill:#f2e6f5,stroke:#7a4a8a,color:#111

    PROB["Four doors disagree about one corpus:<br/>raw vault + ontology-bridge MCP read 8,433 unreasoned,<br/>Loom serves 8,146 reasoned/gated/stamped from a stale bundle,<br/>VisionClaw parses a GitHub pull and reports 4,167 reasoned,<br/>public-only, unstamped — no one can say which number is right<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:22-26"]:::before

    REC["ADR-2013 — accepted / partial / staged<br/>records the ecosystem decision, carries no implementation<br/>of its own; the carriers under Consequences hold it<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:5-7"]:::rec
    PROB --> REC

    REC --> D1["D1 One vault — visionGraph knowledge/+working/ is canonical;<br/>vault, vault-working, the logseq symlink and its host bind<br/>are all deleted, no second copy anywhere<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:41-43"]:::rec
    REC --> D2["D2 Authored in Obsidian, published as OKF v0.2 via Quartz —<br/>ontology folds into typed frontmatter Properties on all<br/>8,454 pages; the two json-ld fences and JSON-LD context<br/>become build outputs, governed by ontology/vocabulary.yaml<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:44-51"]:::rec
    REC --> D3["D3 One parser, one reasoner, one build —<br/>VisionClaw/crates/vault is the only implementation that<br/>parses, reasons over or builds the corpus; Loom consumes<br/>its bundle, VisionClaw ingests it as a local read-only mount<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:52-59"]:::rec
    REC --> D4["D4 One gate, human where it matters — Content, Schema and<br/>Demotion require a human-signed forum 31403; Whelk<br/>inconsistency, subclass cycles and relation contradictions<br/>are automatic blockers that can never be approved around<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:60-66"]:::rec
    REC --> D5["D5 No MCP inside the estate for the corpus — agents use<br/>the vault CLI over Bash and loom-client; humans use Obsidian<br/>desktop; ontology-bridge and ontology-propose are deleted<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:67-71"]:::rec

    BASE["BASELINE-visionflow.md Invariant 8 — one corpus, one build,<br/>one gate; Loom and VisionClaw class counts and<br/>vault build --stats must be equal, a divergence is a defect<br/>BASELINE-visionflow.md:327-340"]:::inv
    D3 --> BASE
    INV9["BASELINE-visionflow.md Invariant 9 — no MCP inside the estate<br/>for the corpus; registering one requires a new ADR and an<br/>amendment here, not a silent change<br/>BASELINE-visionflow.md:341-345"]:::inv
    D5 --> INV9

    DEL["Deleted: workspace/vault, vault-working, the logseq symlink<br/>and host bind; knowledgeGraph/ontology/pages and pipeline<br/>(archived); publishing-tools; vault-migrate crate;<br/>agentbox ontology-bridge.js/ontology-propose.js + hub entry;<br/>loom-mcp-stdio<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:82-88"]:::before
    REC --> DEL

    SIB["EXTERNAL: implementation lives in the siblings —<br/>VisionClaw ADR-2112..2116, agentbox ADR-2107..2109,<br/>nostr-rust-forum ADR-2013, Loom ADR-141; seams frozen in<br/>docs/engineering/sovereign-corpus-contracts.md<br/>ADR-2013-sovereign-corpus-is-ecosystem-canon.md:15"]:::ext
    REC --> SIB

    PRD["Canon entry for PRD-sovereign-corpus, owner-accepted<br/>2026-09-22, decisions Q1 to Q14 — the terms this record<br/>settles<br/>docs/PRD-sovereign-corpus.md:3-8"]:::ext
    REC --> PRD
```

**Invariant:** the estate gains a single answer to "how many classes are there" only if Loom `/health`, VisionClaw `/api/ontology/classes` and `vault build --stats` report the same count at a named commit — a divergence is a defect, not a rounding difference (`docs/adr/ADR-2013-sovereign-corpus-is-ecosystem-canon.md:72-75`, `docs/BASELINE-visionflow.md:335-336`).

**Open:** the record's own `review_trigger` names "the first divergence between Loom's, VisionClaw's and vault build's class counts" (`docs/adr/ADR-2013-sovereign-corpus-is-ecosystem-canon.md:12`) as a forcing event, but nothing in this canon repo currently polls the three counts to detect one. Since 2026-10-30 the same trigger also names the activation event, Loom `/health`, VisionClaw `/api/ontology/classes` and `vault build --stats` reporting the same class count at a named commit, so ADR-2013 stays `staged` until someone runs that comparison.

**Tension (ADR-2013 D3 vs BASELINE alignment note):** ADR-2013 says `VisionClaw/crates/vault` is the only implementation that parses, reasons over or builds the corpus (`docs/adr/ADR-2013-sovereign-corpus-is-ecosystem-canon.md:52`), while the baseline's 2026-10-12 note records Ontomark as the producer of the shared build and VisionClaw as its consumer with its own publish build job retired behind gates (`docs/BASELINE-visionflow.md:53`); ADR-2013 has not been amended.

**Since the earlier stamps:** the ledger gained ADR-2018, which makes parity claims name their comparator, commit and row count. It gained ADR-2019, under which the forge and mirror run in shipped pods, inert until configured, superseding ADR-2018's default-off clause. It gained ADR-2020, under which Pele renders every estate diagram. BASELINE records the first two in one section (`docs/BASELINE-visionflow.md:381-391`) and the third in its render-gate entries (`docs/BASELINE-visionflow.md:126-134`, `docs/BASELINE-visionflow.md:262-267`).

- ADR-2018 is accepted / partial / inactive (`docs/adr/README.md:50`).
- ADR-2019 is accepted / partial / live (`docs/adr/README.md:51`, `docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:5-7`).
- ADR-2020 is now accepted / complete / live, with an evidence class and acceptance boundary (`docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:5-7`, `docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:14-15`).
- ADR-2007 is now complete as well (`docs/adr/README.md:39`).
- ADR-2021 landed proposed and is now rejected / none / inactive by the owner's 2026-11-16 ruling (`docs/adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md:5-7`, `docs/adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md:19`). **Drift:** BASELINE's own section still calls it proposed and names its business roadmap the roadmap of record (`docs/BASELINE-visionflow.md:393-402`).
- The ledger now holds ADR-2024, which separates source attribution, compilation, derivation, human review and governance admission, and binds new human certification stamps to the reviewed content; it is accepted / complete / staged and amends ADR-2023 (`docs/adr/README.md:56`, `docs/adr/ADR-2024-provenance-and-certification-freshness.md:5-9`). BASELINE records it in its own section, with release, consumer adoption and runtime activation left to separate evidence (`docs/BASELINE-visionflow.md:404-416`).

## VF-01.16 ADR-2021 reads rejected in every governing door
```mermaid
flowchart TB
    ADR["ADR-2021: rejected / none / inactive<br/>docs/adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md:5-7<br/>ledger row docs/adr/README.md:53"]
    BASE["BASELINE section retitled Rejected, roadmap not adopted, kept as the record of the proposal<br/>docs/BASELINE-visionflow.md:402, docs/BASELINE-visionflow.md:407-414"]
    ROAD["roadmap.md is now a pointer with no plan of record, and lists the business roadmap and ADR-2021 as rejected on 2026-11-16, history only<br/>docs/roadmap.md:3 and docs/roadmap.md:13"]
    IDX["docs/README.md row: not adopted, rejected 2026-11-16<br/>docs/README.md:29"]
    BIZ["the business roadmap carries its own superseded banner<br/>roadmap-2026-11-to-2028-04.md:3"]
    ADR --> BASE
    ADR --> ROAD
    ADR --> IDX
    ADR --> BIZ
    PURP["the rejection is grounded in the owner's statement of purpose: VisionFlow does not seek customers or users<br/>docs/purpose.md:16 and docs/purpose.md:38"]
    ROAD -.- PURP
```

- **What it shows:** the frozen VF-01.2 and VF-01.15 recorded that roadmap.md, docs/README.md and BASELINE still called ADR-2021 proposed. Since PR #43 (72b18a2, c50670a) all four doors say rejected; BASELINE adds that closed-loop work on the estate itself was not ruled on (`docs/BASELINE-visionflow.md:412-413`).
- **Why it is this way:** the owner's 2026-11-16 ruling; the governing docs caught up on 2026-11-23. The rest of VF-01.2 and VF-01.15 holds at this stamp, except that the roadmap's claim that ADR-2007 owns estate-wide sequencing is gone with the rewrite of `docs/roadmap.md` into a pointer (`docs/roadmap.md:3`), so the sequencing drift recorded in the frozen VF-01.2 no longer exists in the repository; VF-01.17 records the records that replaced it.

## VF-01.17 The canon after the runtime move — purpose, ADR-2026 and the records that now say Stratum

> **Superseded** by ET-16.3 at 37c338a (frozen at 3eb8575c485e).

```mermaid
flowchart TB
    classDef rec fill:#dfeeda,stroke:#3f7a2f,color:#111
    classDef norm fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef hist fill:#ededed,stroke:#777,color:#111
    classDef warn fill:#f7dede,stroke:#a33333,color:#111

    PURP["docs/purpose.md — the one place the purpose is written down: four owner statements of 2026-11-15, quoted exactly,<br/>with an editor's summary that yields to them. Statement 4 names Agentbox and is kept as said<br/>docs/purpose.md:10, docs/purpose.md:16 and docs/purpose.md:22-24"]:::norm
    FOCUS["docs/current-focus.md — the one page to start from: open work is only the open-work register,<br/>and any other list of open work is a defect<br/>docs/current-focus.md:10 and docs/current-focus.md:16-18"]:::norm
    ROAD["docs/roadmap.md — a pointer, there is no plan of record<br/>docs/roadmap.md:3 and docs/roadmap.md:5-7"]:::norm
    PURP --> FOCUS
    PURP --> ROAD

    ADR26["ADR-2026 — Stratum replaces Agentbox as the agent runtime: decision proposed, implementation partial, activation live,<br/>awaiting the owner's ratification, evidence class source plus ci plus runtime<br/>ADR-2026-agentbox-to-stratum.md:5-7, ADR-2026-agentbox-to-stratum.md:17 and ADR-2026-agentbox-to-stratum.md:23"]:::rec
    LEDGER["the ledger now holds 25 records, and the generated index lists ADR-2026<br/>docs/adr/README.md:29 and docs/adr/README.md:57"]:::norm
    ADR26 --> LEDGER
    ADR26 -->|"carrier was Agentbox, so activation moved"| A19["ADR-2019: accepted, partial, and now INACTIVE — Stratum builds the pod server with default features, no forge or mirror<br/>ADR-2019-forge-and-mirror-on-in-shipped-pods.md:7 and ADR-2019-forge-and-mirror-on-in-shipped-pods.md:49-53"]:::rec

    MAP["docs/architecture/repository-map.md — reviewed 2026-12-20: Stratum is the agent runtime, Agentbox is retired and private,<br/>diagram topics still cite the old sibling names, and the health roster, not this page, enumerates the nightly estate<br/>repository-map.md:4, repository-map.md:22, repository-map.md:36, repository-map.md:13 and repository-map.md:40"]:::norm
    ADR26 --> MAP
    COMPAT["docs/architecture/compatibility-matrix.md — Agentbox columns frozen as history, Stratum not yet graded<br/>compatibility-matrix.md:8-10 and compatibility-matrix.md:18"]:::norm
    ADR26 --> COMPAT
    ECO["docs/ecosystem-map.md — marked history, an Agentbox-container reading of May to July 2026<br/>ecosystem-map.md:3"]:::hist
    ADR26 --> ECO
    CANON["the canonical ADR checker is VisionFlow's scripts/adr-index-gen.js since 2026-12-20, no longer fetched from Agentbox<br/>adr-status-contract.md:23 and adr-status-contract.md:25"]:::norm
    ADR26 -.-> CANON

    T1["TENSION: the front door states Stratum as the runtime without qualification, ./README.md:29 and roadmap.md:7,<br/>while the one record that decides it is still proposed and unratified, ADR-2026-agentbox-to-stratum.md:5 and ADR-2026-agentbox-to-stratum.md:23"]:::warn
    ADR26 -.- T1
    O1["OPEN: ADR-2026 lists ten Agentbox capabilities with no Stratum decision and a Stratum workspace without a nightly dream cycle or a scheduled diagram review<br/>ADR-2026-agentbox-to-stratum.md:49-59 and ADR-2026-agentbox-to-stratum.md:63-69"]:::warn
    ADR26 -.- O1
    O2["OPEN: the compatibility matrix has not graded Stratum against any row, and until it does every Agentbox cell is history<br/>compatibility-matrix.md:12 and compatibility-matrix.md:18"]:::warn
    COMPAT -.- O2
```

- **What it shows:** the records added or rewritten between e2ba627 and 3eb8575, extending the frozen VF-01.2 taxonomy, which predates ADR-2026 and `docs/purpose.md`: a purpose page, a current-focus page, a pointer roadmap, the runtime-change record and the pages it forced to say Stratum.
- **Why it is this way:** the owner moved the estate to Stratum in December 2026 and ADR-2026 writes the move down; the earlier phased roadmap, the ecosystem map and the Agentbox-era status words could not be read as present-tense claims, so each was rewritten or marked as history rather than silently edited.
