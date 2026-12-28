---
id: VF-01
title: Repo composition and the canon — document taxonomy, ADR lifecycle, index gate
area: visionflow
aliases:
  VF-01.15: VF-01.16
  VF-01.2: VF-01.16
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

**28 Dec 2026 · [visionflow](https://github.com/DreamLab-AI/VisionFlow/compare/3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab...88772e4da4ac)** Stratum runs agent workflows. The technical material now connects Loom recall, model edits and agent payments.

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
