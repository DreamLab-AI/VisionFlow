---
id: VF-04
title: Dream-cycle integration — rotation slots, evaluator contracts, ledger and the human gate
area: visionflow
governing:
  - docs/BASELINE-visionflow.md
  - docs/adr/README.md
adrs: [ADR-2008, ADR-2009]
sources:
  - dream.config.json
  - docs/dream-cycle/LEDGER.md
  - scripts/dream-build-check.sh
  - scripts/dream-link-check.sh
  - scripts/dream-meta-tags-scan.sh
  - scripts/dream-structured-data-scan.sh
  - tests/gates/dream-evaluator-exit.test.sh
  - scripts/dream-asset-refs-scan.sh
  - scripts/estate-health.mjs
  - scripts/website-assets.mjs
  - website/build.sh
  - website/static/js/mesh-webgl.js
  - website/assets.manifest.json
  - .github/workflows/deploy.yml
  - .github/workflows/estate-health.yml
  - docs/BASELINE-visionflow.md
  - docs/adr/README.md
  - docs/adr/ADR-2008-estate-health-collected-by-ci-read-by-the-dream-cycle.md
  - docs/adr/ADR-2009-webgl-mesh-deep-is-sidecar-only.md
  - ./README.md
  - package.json
  - ../project/agentbox/management-api/lib/dream-ledger.js
verified_commit: {visionflow: e2ba627abfae72facd0bfb343a8ff80c567e9e81, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-28. Agentbox is fully retired. Its pinned interfaces explain historical dependencies."
---

**28 Dec 2026 · [visionflow](https://github.com/DreamLab-AI/VisionFlow/compare/e2ba627abfae72facd0bfb343a8ff80c567e9e81...88772e4da4ac)** The README leads to the website source and deployment workflow. A local build log cannot establish how a tracked PDF was produced.

## VF-04.1 dream.config.json — the whole contract this repo offers the engine
```mermaid
flowchart LR
    classDef cfg fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef gate fill:#f9f0d5,stroke:#8a7020,color:#111

    C["dream.config.json"]
    C --> ID["repo DreamLab-AI/VisionFlow, cron 0 3 * * *<br/>dream.config.json:2 and dream.config.json:3"]:::cfg
    C --> SL["slots — 4 rotation surfaces, each a deep plus 2 scans<br/>dream.config.json:4"]:::cfg
    C --> BM["bonusModuli — night 30 copy-and-messaging-review,<br/>night 60 asset-weight-budget<br/>dream.config.json:34"]:::cfg
    C --> CP["controlPlaneProbes — node --version and a listing of<br/>website/static and website/dist<br/>dream.config.json:38"]:::cfg
    C --> BS["buildStep — cd website and run build.sh, tail 8 lines;<br/>degradeOnWasmFailure false because there is no WASM<br/>dream.config.json:43 and dream.config.json:44"]:::cfg
    C --> EE["evaluatorEntrypoints — 6 entries, 4 plain strings and<br/>2 objects carrying required and deeps<br/>dream.config.json:46"]:::gate
    C --> ED["extraDisciplines — 6 guardrails, prose, enforced by the<br/>night's own reasoning rather than by code<br/>dream.config.json:68"]:::gate
    C --> OUT["ledgerPath docs/dream-cycle/LEDGER.md,<br/>branchPrefix dream/, labels dream-cycle and marketing-site,<br/>autoMerge FALSE<br/>dream.config.json:76 and dream.config.json:82"]:::cfg
    C --> MISC["competitors empty, adrConvention 4-digit<br/>dream.config.json:66 and dream.config.json:67"]:::cfg

    ENG["EXTERNAL: the dream ENGINE is not in this repo. DreamLab's<br/>dream-engine, now a separate Rust repository extracted from the earlier fork<br/>(the fork is archived as dream-machine), runs the night and consumes this file —<br/>see DE-01 for the engine. Its host adapter was agentbox's (AB-23, frozen with Agentbox);<br/>this revision names no successor host. ./README.md:115 and ./README.md:140"]
    C -.->|"read by"| ENG
```

## VF-04.2 The rotation — four slots, one parked, two bonus moduli
```mermaid
stateDiagram-v2
    direction LR
    [*] --> Night
    state "a night at 03:00 UTC draws the next slot — dream.config.json:3" as Night
    Night --> CI
    Night --> BP
    Night --> SEO
    Night --> EH
    state "content-integrity — scans internal-links, asset-refs — dream.config.json:6" as CI
    state "build-pipeline — scans static-build, cname-domain — dream.config.json:13" as BP
    state "seo-and-meta — scans meta-tags, structured-data — dream.config.json:20" as SEO
    state "estate-health — scans snapshot-freshness, persistent-reds — dream.config.json:27" as EH
    CI --> Bonus
    BP --> Bonus
    SEO --> Bonus
    EH --> Bonus
    state "bonus surface on night 30 and night 60 — dream.config.json:34" as Bonus
    Bonus --> [*]
    state "webgl-mesh — PARKED, sidecar-only, absent from slots" as Parked
    Parked --> Night : returns only when a browser runner exists, or CI collects mesh artefacts into the evidence pack
    note right of Parked
      Four nights (08-30, 09-02, 09-06, 09-07) produced zero
      mesh observations: the deep's subject is compiled and
      rendered behaviour, the annexe has no browser sidecar,
      and no evaluator reads mesh-webgl.js
      ADR-2009-webgl-mesh-deep-is-sidecar-only.md:36
      Verified by grep at ADR-2009-webgl-mesh-deep-is-sidecar-only.md:84
    end note
    note right of EH
      DOC-DRIFT: ADR-2008-estate-health-collected-by-ci-read-by-the-dream-cycle.md:44
      still calls estate-health "a fifth rotation slot".
      ADR-2009 removed webgl-mesh, so it is one of four —
      as BASELINE-visionflow.md:196 correctly records.
    end note
```

## VF-04.3 Evaluator entrypoints — which fire on every night, which are deep-scoped
```mermaid
flowchart TB
    classDef always fill:#e6f0dc,stroke:#4a7a2a,color:#111
    classDef scoped fill:#f9f0d5,stroke:#8a7020,color:#111

    EE["evaluatorEntrypoints — dream.config.json:46"]

    EE --> A1["build-check — bash scripts/dream-build-check.sh<br/>dream.config.json:47"]:::always
    EE --> A2["links — bash scripts/dream-link-check.sh, tail 6<br/>dream.config.json:48"]:::always
    EE --> A3["meta-tags — bash scripts/dream-meta-tags-scan.sh<br/>dream.config.json:49"]:::always
    EE --> A4["structured-data — bash scripts/dream-structured-data-scan.sh<br/>dream.config.json:50"]:::always

    EE --> S1["asset-refs — object form: required false,<br/>deeps [content-integrity]<br/>dream.config.json:51"]:::scoped
    EE --> S2["estate-health — object form: git fetch, then a fast-forward-only merge<br/>of the upstream, then node scripts/estate-health.mjs check,<br/>required false, deeps [estate-health]<br/>dream.config.json:58 and dream.config.json:59"]:::scoped

    S1 -.->|"fires only on the content-integrity deep"| D1["content-integrity night"]
    S2 -.->|"fires only on the estate-health deep"| D2["estate-health night"]

    WHY["Why asset-refs exists at all: the config had always listed<br/>asset-refs as a scan surface with no evaluator behind it, so<br/>2026-09-04 honestly recorded FALLBACK rather than inventing a<br/>measurement — dream-asset-refs-scan.sh:7"]:::scoped
    S1 --- WHY

    WHY2["Why estate-health is required false: declared REQUIRED by the<br/>09-06 add, it vetoed every ACCEPT while any sibling repo's CI<br/>was red — six reds unreachable by a website patch<br/>LEDGER.md:21"]:::scoped
    S2 --- WHY2

    SHELL["INVARIANT: every evaluator is a CHECKED-IN script invoked<br/>quote-free. The annexe ssh dispatch strips one level of nested<br/>double quotes, so inline double-quoted logic in the config was<br/>silently mangled — dream-build-check.sh:3, LEDGER.md:8"]
    EE -.-> SHELL
```

## VF-04.5 A night end to end — probe, build, evaluate, ledger, branch, human gate
```mermaid
sequenceDiagram
    autonumber
    participant ENG as "EXTERNAL dream engine — was the agentbox adapter on the HP annexe, AB-23"
    participant CFG as "dream.config.json"
    participant REPO as "the VisionFlow checkout"
    participant EV as "scripts/dream-*.sh and estate-health.mjs check"
    participant LED as "docs/dream-cycle/LEDGER.md"
    participant BR as "a dream/ branch"
    participant H as Human

    Note over ENG,LED: "Agentbox is retired and frozen at its stamp, and Stratum is now the runtime.<br/>Nothing at this revision names the host that runs this sequence now,<br/>and the ledger's last row is the 2026-11-15 night — LEDGER.md:52"
    ENG->>CFG: read slots, evaluators, disciplines, ledger path
    ENG->>REPO: "controlPlaneProbes — node --version, list static and dist<br/>dream.config.json:39"
    ENG->>REPO: "buildStep — cd website and run build.sh, tail 8<br/>dream.config.json:43"
    Note over REPO: "the build emits BUILD-COMPLETE bytes N as its own<br/>terminal sentinel — build.sh:42"
    ENG->>ENG: "form ONE falsifiable hypothesis against tonight's deep"
    ENG->>EV: run the always-on evaluators plus any scoped to this deep
    EV-->>ENG: "stdout receipts — the last sentinel line is the verdict"
    ENG->>LED: "append one dated row — verdict ACCEPT, INCONCLUSIVE or OPERATOR<br/>ledgerPath at dream.config.json:76"
    alt a change is proposed
        ENG->>BR: "branch named with prefix dream/ — dream.config.json:77"
        ENG->>H: "open a DRAFT pull request, labels dream-cycle and marketing-site<br/>dream.config.json:78-80"
        Note over ENG,H: "INVARIANT: autoMerge is false — dream.config.json:82<br/>evaluation is not promotion — an accepted experiment is not a deployment<br/>./README.md:115"
        H-->>BR: "merge, or refuse"
    else no change earned
        ENG->>LED: "the row stands alone, no branch, no PR"
    end
```

## VF-04.6 The six extraDisciplines — guardrails written as prose, checked by judgement
```mermaid
flowchart TB
    classDef inv fill:#e6f0dc,stroke:#4a7a2a,color:#111
    classDef warn fill:#f9f0d5,stroke:#8a7020,color:#111

    D["extraDisciplines — dream.config.json:68"]

    D --> G1["INVARIANT static-site-only: hand-written HTML/CSS/JS with a<br/>self-contained WebGL2 mesh — no bundler, no WASM, no compile.<br/>A hypothesis may not propose introducing a build framework.<br/>dream.config.json:69"]:::inv
    D --> G2["INVARIANT browser-checks-out-of-annexe: accessibility,<br/>Lighthouse performance and Playwright visual tests need the<br/>browsercontainer sidecar, which the HP annexe does NOT have.<br/>Never invent a browser evaluator — record such findings as<br/>HANDOFF (browser): notes — dream.config.json:70"]:::inv
    D --> G3["INVARIANT content-is-the-product: copy, messaging and asset<br/>integrity outrank code-structure concerns on a marketing site<br/>dream.config.json:71"]:::inv
    D --> G4["INVARIANT estate-health-is-read-not-collected: the snapshot is<br/>collected by CI at 02:30 UTC and committed as data. A night<br/>READS it, forms hypotheses about persistent reds, stale<br/>snapshots or roster drift, and never re-collects, never adds a<br/>token, never edits it by hand — dream.config.json:72"]:::inv
    D --> G5["INVARIANT adr-citations-must-exist: cite only ids present in<br/>docs/adr/; propose new ADRs by title and leave the id to the<br/>operator. Reports have cited ADR-0057, ADR-056 and ADR-2024 —<br/>none exist, and two are not even this repo's 4-digit scheme.<br/>dream.config.json:73"]:::inv

    G5 --> WHY["a citation to a record that does not exist is a fabricated<br/>authority, and it is WORSE than no citation because the reader<br/>cannot tell the difference"]:::warn
    D --> G6["INVARIANT orphan-assets-are-kept: owner decision 2026-10-02 (Q13),<br/>added after orphan-image vetoes blocked six nights — the unused<br/>website diagram images are kept on purpose; the asset-refs orphan<br/>count stays a measurement only and no night may propose a prune<br/>dream.config.json:74"]:::inv
    G6 -.->|"fences the 09-08..09-13 veto pattern"| DRYP["see VF-04.8"]
    G2 --> LOCAL["the browser path exists, just not here:<br/>npm run test:a11y and npm run test:perf — package.json:15<br/>see VF-02.10"]:::warn
    G1 --> SRC["ground truth for the discipline: build.sh:7 —<br/>no compile step, no bundler, no WASM"]:::warn
    G4 --> SRC2["ground truth: BASELINE-visionflow.md:322 Invariant 7<br/>renumbered from 6 when the sidestr invariant was inserted"]:::warn
```

## VF-04.8 What the ledger actually records — a dry September, a silent fortnight, then seven ACCEPTs
```mermaid
flowchart TB
    classDef acc fill:#e6f0dc,stroke:#4a7a2a,color:#111
    classDef inc fill:#f9f0d5,stroke:#8a7020,color:#111
    classDef op fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef bad fill:#f7dede,stroke:#a33333,color:#111
    classDef blk fill:#f0d9c8,stroke:#a3661a,color:#111

    L["docs/dream-cycle/LEDGER.md — LEDGER.md:3"]

    L --> A["ACCEPT nights (24): 08-17 x2, 08-29, 08-31, 09-01, 09-02,<br/>09-03, 09-04, 09-05, 09-10 seo-and-meta robots.txt via<br/>PR #3 — LEDGER.md:25 — then seven in a row, 09-30 to 10-06,<br/>then 10-08, 10-10 and 10-11 — LEDGER.md:40,42,43 — and later 10-13 (family 5 of the link gate, PR #21),<br/>10-14, 10-15 and 10-18 — LEDGER.md:44-47"]:::acc
    L --> I["INCONCLUSIVE nights (12): 08-16 content-integrity; three<br/>webgl-mesh nights 08-30, 09-06, 09-07; then six VETOED nights<br/>09-08, 09-09, 09-11, 09-13, 09-27, 09-29; and 10-07 estate-health<br/>(three red agentbox workflows, the collector source, lines 500 to 997 at the night, not shown to it)<br/>LEDGER.md:19,23,24,26,28,29,31,39 — and 11-15 estate-health, a snapshot<br/>231.5 h stale read as the collector idle since 11-05, LEDGER.md:52<br/>DRIFT: the collector names that night as a checkout 64 commits behind,<br/>not an idle collector — estate-health.mjs:1121-1122"]:::inc
    L --> B["BLOCKED-ENV nights (3): 09-12 and 09-28, both<br/>content-integrity, both VETOED — LEDGER.md:27,30 — and 10-09<br/>build-pipeline, VETOED when CNAME-versus-page-host drift failed the link gate<br/>LEDGER.md:41"]:::blk
    L --> R["REJECT nights (4), a verdict the ledger had not used before: 10-20 content-integrity, 10-21 build-pipeline,<br/>10-23 estate-health and 10-24 content-integrity, every one VETOED<br/>LEDGER.md:48-51"]:::bad
    L --> O["OPERATOR rows (5) — human audits, deliberately NOT counted<br/>toward the dry streak that parks a repo"]:::op

    O --> O1["2026-08-28 — evaluators converted to checked-in scripts after<br/>the annexe ssh dispatch mangled nested double quotes<br/>LEDGER.md:8"]:::op
    O --> O2["2026-09-06 — estate-health added as a bound slot, verdicts<br/>OK / STALE over 36 h / RED, governed by ADR-2008<br/>LEDGER.md:18"]:::op
    O --> O3["2026-09-07 — FABRICATED CANDIDATES audit: no branch and no PR<br/>ever existed for the 09-03 or 09-04 candidates; both patches<br/>targeted a path that has never existed in this repo, and the<br/>on-disk receipts contradict the reported counters. The parent<br/>receipts and findings are genuine; the candidate halves are<br/>not — LEDGER.md:20"]:::bad
    O --> O4["2026-09-07 — estate-health demoted to advisory, required false;<br/>the checker is UNTOUCHED because widening the RED band or<br/>relaxing the exit code would be reward hacking — LEDGER.md:21"]:::op
    O --> O5["2026-09-07 — webgl-mesh parked as sidecar-only per ADR-2009<br/>LEDGER.md:22"]:::op

    DRY["09-08 through 09-13: every night but one VETOED — orphan<br/>assets and a frozen build fingerprint blocked content-integrity<br/>and build-pipeline in turn, agentbox's red CI blocked<br/>estate-health, and PR #3 (09-10 ACCEPT) sat unmerged so 09-13<br/>reported the tree still frozen. One of those vetoes escalated to<br/>BLOCKED-ENV rather than INCONCLUSIVE — LEDGER.md:23-28"]:::blk
    A -.->|"last new ACCEPT before the dry run"| DRY
    B --> DRY

    GAP["No row at all for 09-14 through 09-26 — thirteen nights with<br/>no verdict of any kind in the ledger; the next row is 09-27<br/>LEDGER.md:28-29"]:::bad
    DRY --> GAP
    GAP --> LATE["09-27 estate-health INCONCLUSIVE and 09-29 build-pipeline<br/>INCONCLUSIVE; 09-28 content-integrity BLOCKED-ENV after the<br/>link gate was found to skip every ref containing a hash<br/>LEDGER.md:29-31"]:::inc
    LATE --> RUN["seven ACCEPTs in a row: 09-30 seo-and-meta PR #4,<br/>10-01 build-pipeline PR #11 making robots.txt a REQUIRED<br/>asset, 10-02 seo-and-meta PR #12 adding og:site_name and a<br/>WebSite JSON-LD block, 10-03 estate-health PR #13 adding<br/>sidestr-hitch and sidestr-agent to the roster, 10-04<br/>content-integrity PR #14, 10-05 build-pipeline PR #15 adding<br/>the in-page-anchor family to the link gate, 10-06 seo-and-meta<br/>PR #16 adding a robots meta — LEDGER.md:32-38<br/>#11 to #16 all landed on main — see VF-02.3, VF-02.6, VF-03.1"]:::acc

    LESSON["The ledger's own standard, from ADR-2009: a verdict that a<br/>night could not observe its subject should be rare and<br/>informative; repeating INCONCLUSIVE on a schedule for a<br/>structural reason turns it into noise. The 09-08..09-13 run<br/>shows the same risk one level up — repeated VETOED nights on<br/>the same two slots are a structural impediment, not evidence<br/>of nothing to find<br/>ADR-2009-webgl-mesh-deep-is-sidecar-only.md:63"]
    I --> LESSON

    SCHEMA["DIVERGENCE: the ledger header already declares Reviewer and<br/>Review-minutes columns but no row carries a value; the schema note<br/>says rows predate the columns and read back as null, not zero,<br/>and calls the FR6.6 agentbox writer at 19463a588 unmerged<br/>LEDGER.md:1 and LEDGER.md:3 — see the Drift below"]
    L --> SCHEMA
```

## VF-04.9 Landing a night's output — draft branch, human gate, no auto-merge
```mermaid
stateDiagram-v2
    direction TB
    [*] --> Hypothesis
    state "one falsifiable hypothesis against tonight's deep" as Hypothesis
    Hypothesis --> Measured
    Hypothesis --> BlockedEnv
    state "measured on the repo's real evaluators — never on a new evaluator invented for the night" as Measured
    Measured --> Accept
    Measured --> Inconclusive
    state "ACCEPT — a change is earned" as Accept
    state "INCONCLUSIVE — the night could not observe its subject" as Inconclusive
    state "BLOCKED-ENV — engine-raised harness or environment fault, bypassing Measured;<br/>never parsed from the model's report and never counted toward the dry streak —<br/>see AB-23.4, AB-44.6 — observed here 2026-09-12 — LEDGER.md:27" as BlockedEnv
    BlockedEnv --> LedgerOnly
    Accept --> Branch
    state "branch dream/<deep>-<date> — prefix at dream.config.json:77" as Branch
    Branch --> Draft
    state "DRAFT pull request, labels dream-cycle and marketing-site — dream.config.json:78-80" as Draft
    Draft --> Human
    state "a human reads the receipts and merges, or refuses — autoMerge false at dream.config.json:82" as Human
    Human --> Merged
    Human --> Refused
    state "merged to main — deploy.yml then runs every blocking gate like any other push — see VF-02.6" as Merged
    state "refused — the finding stays in the ledger as evidence" as Refused
    Inconclusive --> LedgerOnly
    state "a ledger row only" as LedgerOnly
    Merged --> [*]
    Refused --> [*]
    LedgerOnly --> [*]
    note right of Draft
      The judgment-broker boundary wired into development:
      evaluation is not promotion. ./README.md:115
      DIVERGENCE: nothing in this repo enforces the draft-PR
      shape — the branch prefix, the labels and autoMerge
      false are declarations the external engine honours —
      no workflow here rejects a dream/ branch that skipped
      the gate. The 2026-09-07 operator audit found reports
      claiming candidate branches that never existed.
    end note
```
