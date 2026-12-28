---
id: VF-05
title: Governance gates — every CI gate, what it reads, its pass/fail rule and whether it blocks
area: visionflow
governing:
  - docs/BASELINE-visionflow.md
  - docs/architecture/compatibility-matrix.md
adrs: [ADR-2005, ADR-2006, ADR-2010, ADR-2011]
sources:
  - ./README.md
  - scripts/drift-counter/drift-counter.mjs
  - scripts/drift-counter/allowlist.json
  - scripts/drift-counter/README.md
  - .github/workflows/drift-counter.yml
  - scripts/check-fixture-drift.sh
  - .github/workflows/fixture-drift.yml
  - .github/workflows/harness-fitness-gates.yml
  - scripts/harness-audit.sh
  - .github/workflows/copyright-guard.yml
  - .github/workflows/deploy.yml
  - LICENSES/README.md
  - MAINTAINERS.md
  - scripts/mesh-smoke-preflight.sh
  - scripts/generate-release-manifest.sh
  - tests/gates/run-all.sh
  - tests/gates/drift-counter.test.sh
  - tests/gates/harness-audit.test.sh
  - tests/gates/release-manifest.test.sh
  - tests/gates/website-assets.test.sh
  - tests/gates/dream-evaluator-exit.test.sh
  - tests/gates/diagram-index.test.cjs
  - tests/gates/diagram-convention.test.cjs
  - tests/gates/augmentation-citations.test.cjs
  - scripts/check-augmentation-citations.cjs
  - docs/jev-option.md
  - .github/workflows/diagram-index.yml
  - docs/adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md
  - docs/adr/ADR-2020-pele-renders-every-estate-diagram.md
  - docs/architecture/compatibility-matrix.md
  - docs/BASELINE-visionflow.md
  - docs/protocol/mesh-smoke-test.md
  - package.json
  - .github/workflows/adr-index.yml
  - scripts/adr-ratchet.sh
  - tests/gates/estate-health-ci.test.mjs
  - tests/gates/open-work.test.sh
verified_commit: e2ba627abfae72facd0bfb343a8ff80c567e9e81
---

**28 Dec 2026 · [visionflow](https://github.com/DreamLab-AI/VisionFlow/compare/e2ba627abfae72facd0bfb343a8ff80c567e9e81...88772e4da4ac)** Missing documentation inputs fail the gate. Hosted checks compare the declared citation set with the receipt. Local verification reads each revision.

## VF-05.5 fixture-drift.yml — the gate that refuses to pass vacuously
```mermaid
sequenceDiagram
    autonumber
    participant GH as "fixture-drift.yml job"
    participant CO as "actions/checkout DreamLab-AI/VisionClaw<br/>continue-on-error<br/>fixture-drift.yml:81"
    participant LOC as "step locate"
    participant ENF as "step Enforce that a canonical revision set exists"
    participant SH as "check-fixture-drift.sh"

    GH->>CO: check out CANONICAL_REPO into _canonical<br/>fixture-drift.yml:65
    Note over CO: no deploy key or PAT on this runner, so the<br/>checkout is expected to fail and is allowed to
    CO-->>GH: outcome recorded, job continues

    GH->>LOC: resolve a canonical corpus
    alt workflow_dispatch canonical_dir input is a real directory
        LOC-->>GH: has_canonical=true
    else _canonical/tests/fixtures exists AND holds *.json
        LOC-->>GH: has_canonical=true, revision from git rev-parse<br/>fixture-drift.yml:105
    else nothing resolves
        LOC-->>GH: has_canonical=false
    end
    LOC->>LOC: enumerate consumer copies in THIS repo:<br/>find *.json under any */fixtures/*, minus _canonical and node_modules<br/>fixture-drift.yml:121

    alt has_canonical != true
        GH->>ENF: run the enforcement step<br/>fixture-drift.yml:131
        alt waive_reason supplied on workflow_dispatch
            ENF-->>GH: ::warning:: WAIVED, recorded in the log, exit 0<br/>fixture-drift.yml:137
        else no waiver
            ENF-->>GH: ::error:: nothing was compared, exit 1<br/>fixture-drift.yml:149
        end
    else has_canonical == true
        alt copy_count == 0
            GH-->>GH: says so explicitly and exits 0 —<br/>a resolved corpus with no local consumer copies<br/>fixture-drift.yml:163
        else copies present
            GH->>SH: check-fixture-drift.sh --canonical DIR --json COPIES<br/>fixture-drift.yml:172
            SH-->>GH: exit 1 on drift
        end
    end

    Note over GH,ENF: INVARIANT: a gate that cannot fail certifies nothing.<br/>Until 2026-09-05 the locate step always set has_canonical=false<br/>and the job exited 0 through a "No fixtures to check" branch<br/>fixture-drift.yml:5
    Note over GH: DIVERGENCE: option (a), wiring sibling checkouts with a deploy key,<br/>is blocked on credentials that cannot be provisioned from the tree —<br/>so every fixture-touching PR fails this gate deliberately<br/>fixture-drift.yml:19
```

## VF-05.9 copyright-guard.yml — defence in depth beyond .gitignore
```mermaid
flowchart TB
    classDef block fill:#ffe0e0,stroke:#aa3333,color:#222
    classDef ok fill:#e0f2e4,stroke:#2f7a45,color:#222

    T["EVERY push and EVERY pull_request —<br/>the only gate with neither a path nor a branch filter;<br/>deploy.yml has no path filter but runs on main only<br/>copyright-guard.yml:9"] --> S1

    S1["git ls-files for luddites.txt, doctorow.txt<br/>and their nested forms<br/>copyright-guard.yml:25"] --> Q1{"any tracked?"}
    Q1 -->|yes| F1["::error:: copyrighted source text is tracked,<br/>exit 1"]:::block
    Q1 -->|no| S2["enumerate every tracked ROOT-LEVEL *.txt<br/>copyright-guard.yml:36"]

    S2 --> Q2{"on the allowlist<br/>LICENSE.txt requirements.txt<br/>copyright-guard.yml:34"}
    Q2 -->|no| F2["::error:: unallowlisted root .txt —<br/>possible copyrighted source leak, exit 1.<br/>The remedy is naming it in the workflow's<br/>allow list, a reviewed diff<br/>copyright-guard.yml:45"]:::block
    Q2 -->|yes| PASS["OK: no copyrighted source texts tracked<br/>copyright-guard.yml:48"]:::ok

    WHY["INVARIANT: .gitignore alone does not stop a git add -f.<br/>The book's transition chapter reads copyrighted sources that must<br/>never enter this PUBLIC repo, so the check runs on tracked state,<br/>not on the working tree<br/>copyright-guard.yml:3"]
    WHY -.-> T

    NOTE["DIVERGENCE: the guard polices only ROOT-LEVEL *.txt by regex.<br/>A copyrighted .txt committed one directory down passes, and<br/>texput.log at the repo root is a .log, outside the pattern entirely"]

    LICN["LICENSES/README.md: repo documents an MPL-2.0 / AGPL-3.0 mix;<br/>until a root licence file is added, repo-local docs and website<br/>assets need explicit maintainer confirmation before reuse outside<br/>the ecosystem — a prose obligation, this gate the only automated one<br/>LICENSES/README.md:3,5"]:::ok
    MNTN["MAINTAINERS.md triage rule: security/protocol issues go to the<br/>OWNING substrate first; cross-repository architecture issues<br/>belong in VisionFlow docs<br/>MAINTAINERS.md:10"]
    DIVL["RESOLVED: README.md carries no AGPL-3.0 badge and README.md:165<br/>states that this checkout has no root licence grant — matching<br/>LICENSES/README.md:5, whose reuse-confirmation condition (a root licence file) is still unmet"]:::block
    T -.-> LICN
    LICN -.-> DIVL
```

**Drift (corrected 2026-11-02):** the trigger node said this was the only gate with no path filter. `deploy.yml` has no path filter either, but it runs only on a push to `main` or a manual dispatch (`.github/workflows/deploy.yml:34-37`), so the distinguishing property is no path filter and no branch filter together.

## VF-05.12 mesh-smoke-preflight.sh — the read-only, unwired substrate probe
```mermaid
flowchart TB
    classDef ext fill:#f2eaf6,stroke:#7a4a9a,color:#222

    RUN["scripts/mesh-smoke-preflight.sh — no arguments, no services started,<br/>no Nostr events sent<br/>mesh-smoke-preflight.sh:337"]

    RUN --> H["require_file / require_dir raise PASS or MISSING;<br/>grep probes raise WARN; nothing is ever mutated<br/>mesh-smoke-preflight.sh:23"]

    RUN --> P1["VisionClaw — repo present, ADR-075 IS-Envelope contract present,<br/>did:nostr IRI parser found in src/<br/>mesh-smoke-preflight.sh:82"]:::ext
    RUN --> P2["nostr-rust-forum — governance.rs found and carries ALL of<br/>kinds 31400 to 31405; NIP-42 relay gate references; NIP-05 mode<br/>mesh-smoke-preflight.sh:118"]:::ext
    RUN --> P3["dreamlab-ai-website — forum-config/dreamlab.toml references<br/>governance kinds; standalone vs federated inferred from peer_relays<br/>mesh-smoke-preflight.sh:171"]:::ext
    RUN --> P4["agentbox — agentbox.toml federation mode, embedded relay port 7777,<br/>nostr-bridge/relay-consumer.js carrying governance kinds<br/>mesh-smoke-preflight.sh:253"]:::ext
    RUN --> P5["solid-pod-rs — a NIP-98 auth module or verify_schnorr reference;<br/>CORS support; defaults recorded as standalone<br/>mesh-smoke-preflight.sh:283"]:::ext

    P1 --> TAB["summary table: substrate, mounted, mesh-ready, default-mode<br/>mesh-smoke-preflight.sh:321"]
    P2 --> TAB
    P3 --> TAB
    P4 --> TAB
    P5 --> TAB
    TAB --> TOT["TOTALS: passed / failed / warnings<br/>mesh-smoke-preflight.sh:334"]

    TOT --> HAND["Output is pasted BY HAND into the<br/>Preflight Results section of the protocol doc<br/>mesh-smoke-test.md:84"]

    N1["DIVERGENCE: this script has no workflow, no exit-code contract used by CI,<br/>and no assertion of its own — FAIL counts are printed, then the script ends.<br/>It is an operator instrument, not a gate"]
    N2["EXTERNAL: every probe reads a sibling checkout at a fixed workspace path —<br/>VisionClaw VC-NN, nostr-rust-forum NF-NN, dreamlab-ai-website DW-NN,<br/>agentbox AB-NN, solid-pod-rs SP-NN. An unmounted sibling is MISSING, not fatal"]
```

## VF-05.13 check-augmentation-citations.cjs — the gate over the graded matrix
```mermaid
flowchart TB
    classDef parse fill:#e4ecf8,stroke:#33559a,color:#222
    classDef fail fill:#ffe0e0,stroke:#aa3333,color:#222
    classDef ok fill:#e0f2e4,stroke:#2f7a45,color:#222
    classDef local fill:#fff4d6,stroke:#aa8833,color:#222

    CLI["node scripts/check-augmentation-citations.cjs [--root DIR]<br/>default root is the directory ABOVE this repo, where the<br/>sibling checkouts live<br/>check-augmentation-citations.cjs:18"]:::local

    CLI --> SEC["locate the 'Augmentation conditions' section<br/>in docs/architecture/compatibility-matrix.md<br/>check-augmentation-citations.cjs:31"]:::parse
    SEC -->|absent| F0["FAIL 'no Augmentation conditions section', exit 1<br/>check-augmentation-citations.cjs:32"]:::fail
    SEC --> HDR["find the row beginning 'Condition'<br/>check-augmentation-citations.cjs:36"]:::parse
    HDR -->|absent| F1["FAIL 'table header missing', exit 1<br/>check-augmentation-citations.cjs:37"]:::fail

    HDR --> COLS["every column header must be a KNOWN substrate —<br/>nostr-rust-forum, agentbox, VisionClaw — each mapped to<br/>the checkout directory its citations resolve against<br/>check-augmentation-citations.cjs:19"]:::parse
    COLS -->|"header not in the map"| F2["FAIL unknown substrate column<br/>check-augmentation-citations.cjs:43"]:::fail
    COLS -->|"same header twice"| F3["FAIL duplicate substrate column — this is what stops a<br/>column being aliased onto another substrate's evidence<br/>check-augmentation-citations.cjs:44"]:::fail

    COLS --> ROWS["contiguous rows after the separator;<br/>labels must be exactly C1 to C6, each once<br/>check-augmentation-citations.cjs:20"]:::parse
    ROWS -->|"a label outside the set"| F4["FAIL row label is not one of C1 to C6 —<br/>an invented C7 cannot smuggle in fabricated citations<br/>check-augmentation-citations.cjs:52"]:::fail
    ROWS -->|"not exactly six"| F5["FAIL expected 6 condition rows —<br/>deleting a row is as loud as adding one<br/>check-augmentation-citations.cjs:54"]:::fail

    ROWS --> CELL["per cell: read the status token<br/>absent, partial or measured<br/>check-augmentation-citations.cjs:65"]:::parse
    CELL -->|"no token"| F6["FAIL no status token<br/>check-augmentation-citations.cjs:65"]:::fail
    CELL -->|"not absent, no citation"| F7["FAIL a raised status without a citation<br/>check-augmentation-citations.cjs:67"]:::fail
    CELL --> CITE["each backtick-quoted path:line, ranges and<br/>comma lists included<br/>check-augmentation-citations.cjs:23"]:::parse

    CITE --> E1["elided path containing an ellipsis — FAIL<br/>check-augmentation-citations.cjs:71"]:::fail
    CITE --> E2["measured must cite code, config, schema, migration<br/>or a receipt by extension — never a document<br/>check-augmentation-citations.cjs:22<br/>check-augmentation-citations.cjs:73"]:::fail
    CITE --> E3["the path must stat in that substrate's checkout — FAIL missing<br/>check-augmentation-citations.cjs:76"]:::fail
    CITE --> E4["and be a REGULAR FILE, so a directory citation cannot pass<br/>check-augmentation-citations.cjs:77"]:::fail
    CITE --> E5["the highest line in the range must exist in the file<br/>check-augmentation-citations.cjs:80"]:::fail
    CITE --> PASS["counted, summary line, exit 0 only when failures is zero<br/>check-augmentation-citations.cjs:93 and check-augmentation-citations.cjs:116"]:::ok

    SUITE["tests/gates/augmentation-citations.test.cjs — ten deliberate<br/>defects driven through the gate, each asserted to exit 1:<br/>missing path augmentation-citations.test.cjs:35, elided path :39, measured citing a document :44,<br/>five rows :48, line past EOF :52, duplicate header :56,<br/>unknown header :59, directory citation :63, a C7 row :67,<br/>measured citing an extensionless document :72"]:::ok
    PASS --- SUITE
    SUITE --> FIX["the suite materialises a FIXTURE estate of 5000-line stand-ins<br/>so the real table can be checked with no siblings present<br/>augmentation-citations.test.cjs:29"]:::ok
    SUITE --> SKIP["the run against the REAL sibling checkouts is SKIPPED<br/>when they are absent — augmentation-citations.test.cjs:77"]:::local

    WIRE["wired through tests/gates/run-all.sh:25 and the<br/>npm script check:augmentation at package.json:10;<br/>no workflow of its own — CI reaches it only through<br/>job gate-suites, harness-fitness-gates.yml:215"]:::local
    CLI --- WIRE

    INV["INVARIANT: a status may be RAISED only by a citation to code or a<br/>runtime receipt, never by a document — the extension allowlist is<br/>what makes that rule mechanical rather than editorial<br/>ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md:28"]
    E2 -.-> INV

    DIV["DIVERGENCE: the gate resolves every citation against SIBLING<br/>checkouts. CI runs the suite through job gate-suites, but that runner<br/>has no siblings, so the suite skips the real-checkout assertion there —<br/>the matrix's cells are checked against real code only<br/>by whoever remembers to run it locally<br/>augmentation-citations.test.cjs:77"]:::fail
    SKIP -.-> DIV
```

**Debt:** the augmentation-citations gate has no workflow of its own. CI reaches it only through job `gate-suites` (`.github/workflows/harness-fitness-gates.yml:215`), which runs `tests/gates/run-all.sh:25` on a runner with no sibling checkouts, so there the suite proves the gate against fixtures, not the real matrix. The eighteen cited cells of the graded matrix are verified against real code only by a local run.

**Drift (corrected 2026-11-02):** this panel and VF-05.11 said `run-all.sh` was wired to no workflow. Job `gate-suites` has run it since `5a3107d` (2026-10-14).

**Invariant:** the substrate column set is closed — a header outside `SUBSTRATE_DIRS` fails rather than defaulting, so a new substrate cannot be graded until the checker learns where its code lives (`scripts/check-augmentation-citations.cjs:19`, `scripts/check-augmentation-citations.cjs:43`).

**Drift (citation binding, corrected 2026-11-02):** the suite node listed its defect lines as bare `:35`, `:39` … `:72`. The generator binds a bare reference to the last path cited earlier in the diagram, which was the checker, so the gate had been checking those numbers against `scripts/check-augmentation-citations.cjs`. The numbers were right for the suite (`tests/gates/augmentation-citations.test.cjs:35`, `tests/gates/augmentation-citations.test.cjs:72`), and the first reference now names the suite so that the rest bind to it.

**Debt (ratchet half-tested):** `scripts/adr-ratchet.sh` is a blocking step of `adr-index.yml` (`.github/workflows/adr-index.yml:49`). Its second rule, the ADR-2007 evidence gate on a closing transition, now has a suite, `tests/gates/adr-ratchet-evidence.test.sh` (`tests/gates/run-all.sh:30`). No suite drives an added-undecided record through the first rule, the backlog ratchet. That rule's end date is a script default, 2026-10-20 (`scripts/adr-ratchet.sh:44`). The workflow sets no `ADR_RATCHET_UNTIL` (`.github/workflows/adr-index.yml:46-49`), so after that date the backlog rule only reports (`scripts/adr-ratchet.sh:118-121`).
