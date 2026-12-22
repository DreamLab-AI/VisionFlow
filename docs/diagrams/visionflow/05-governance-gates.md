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

## VF-05.1 Gate route table — trigger, script, verdict, blocking

> **Superseded** by ET-16.4 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart TB
    classDef block fill:#ffe0e0,stroke:#aa3333,color:#222
    classDef report fill:#fff4d6,stroke:#aa8833,color:#222
    classDef tool fill:#e4ecf8,stroke:#33559a,color:#222

    subgraph TRIG["Triggers"]
        PR["pull_request<br/>path-filtered"]
        PUSHMAIN["push to main"]
        ANY["push OR pull_request<br/>no path filter"]
        DISP["workflow_dispatch"]
    end

    PR --> WDRIFT["drift-counter.yml<br/>paths README.md, docs/**,<br/>scripts/drift-counter/**<br/>drift-counter.yml:28"]
    DISP --> WDRIFT
    WDRIFT --> SDRIFT["node drift-counter.mjs<br/>drift-counter.yml:80"]:::tool
    SDRIFT --> VDRIFT["exit 1 on any enforced-axis drift<br/>drift-counter.mjs:298"]:::block

    PR --> WFIX["fixture-drift.yml<br/>paths tests/fixtures/**<br/>fixture-drift.yml:39"]
    PUSHMAIN --> WFIX
    WFIX --> SFIX["check-fixture-drift.sh --json<br/>fixture-drift.yml:172"]:::tool
    SFIX --> VFIX["exit 1 on sha256 mismatch;<br/>exit 1 when NO canonical corpus<br/>resolves, unless waived<br/>fixture-drift.yml:149"]:::block

    PR --> WHARN["harness-fitness-gates.yml<br/>paths docs/engineering/templates/**<br/>harness-fitness-gates.yml:6"]
    PUSHMAIN --> WHARN
    WHARN --> J1["job harness-audit<br/>harness-audit.sh --target 50<br/>harness-fitness-gates.yml:56"]:::tool
    WHARN --> J2["job fixture-parity<br/>inline jq template schema check<br/>harness-fitness-gates.yml:108"]:::tool
    WHARN --> J3["job release-manifest<br/>release-manifest.test.sh, then dream-evaluator-exit.test.sh<br/>harness-fitness-gates.yml:166 and harness-fitness-gates.yml:171"]:::tool
    WHARN --> J4["job gate-suites<br/>bash tests/gates/run-all.sh, agentbox checked out at the drift pin<br/>harness-fitness-gates.yml:178 and harness-fitness-gates.yml:215<br/>after cargo fetch for the offline open-work build, harness-fitness-gates.yml:209-210"]:::tool
    J4 --> VH4["exit 1 when any suite fails<br/>run-all.sh:49-52"]:::block
    J1 --> VH["exit 1 when pairing ratio &lt; target<br/>harness-audit.sh:430"]:::block
    J2 --> VH2["exit 1 on bad JSON, missing field,<br/>duplicate id or dangling pairing ref<br/>harness-fitness-gates.yml:144"]:::block
    J3 --> VH3["exit 1 when a candidate manifest<br/>can be cut with no fixture comparison"]:::block

    ANY --> WCOPY["copyright-guard.yml<br/>no path filter at all<br/>copyright-guard.yml:9"]
    WCOPY --> SCOPY["git ls-files over root *.txt<br/>copyright-guard.yml:36"]:::tool
    SCOPY --> VCOPY["exit 1 if luddites.txt / doctorow.txt<br/>or any unallowlisted root .txt is tracked<br/>copyright-guard.yml:45"]:::block

    PUSHMAIN --> WDEPL["deploy.yml<br/>publication path"]
    WDEPL --> DG1["BLOCKING gate 6 — committed diagram<br/>baseline text visibility<br/>deploy.yml:128"]:::block
    WDEPL --> DG2["drift counter, REPORTED when the<br/>pinned agentbox checkout failed<br/>deploy.yml:138"]:::report

    MANUAL["operator, by hand — no workflow"] --> SMESH["mesh-smoke-preflight.sh<br/>read-only substrate probe<br/>mesh-smoke-preflight.sh:337"]:::report
    MANUAL --> SREL["generate-release-manifest.sh<br/>exit 3 without a canonical revision set<br/>generate-release-manifest.sh:242"]:::block

    NOTE1["INVARIANT: every count claimed in canon prose has one queryable source;<br/>a second distinct figure for one axis is a failure, not a footnote<br/>BASELINE-visionflow.md:316"]
    NOTE2["DIVERGENCE: mesh-smoke-preflight.sh is wired to NO workflow.<br/>Its output is pasted by hand into mesh-smoke-test.md:84"]
    NOTE3["HISTORICAL SNAPSHOT: compatibility-matrix.md:97 records the July<br/>harness PASS at target 80%, under a heading now explicitly<br/>marked historical and not rerun — compatibility-matrix.md:81.<br/>Current CI passes --target 50: different run configurations,<br/>not a fresh 80% CI result"]
```

## VF-05.2 drift-counter — axis truth query and the sibling source pin

> **Superseded** by ET-16.2 at 2b912db (frozen at e2ba627abfae).

```mermaid
sequenceDiagram
    autonumber
    participant CI as "drift-counter.yml job"
    participant AB as "_agentbox checkout pinned at ref<br/>drift-counter.yml:61"
    participant DC as "drift-counter.mjs"
    participant AL as "allowlist.json"
    participant SKC as "agentbox scripts/skill-count-check.js"
    participant OB as "agentbox mcp/servers/ontology-bridge.js"

    CI->>AB: actions/checkout DreamLab-AI/agentbox into _agentbox<br/>drift-counter.yml:62
    CI->>DC: DRIFT_AGENTBOX_DIR=_agentbox node drift-counter.mjs<br/>drift-counter.yml:80
    DC->>AL: read DRIFT_ALLOWLIST or the committed allowlist<br/>drift-counter.mjs:58
    DC->>DC: resolveAgentbox — first candidate holding<br/>mcp/servers/ontology-bridge.js wins<br/>drift-counter.mjs:77

    rect rgb(228, 238, 250)
    Note over DC,AB: PIN CHECK runs BEFORE any figure is compared
    DC->>AB: git -C agentbox rev-parse HEAD<br/>drift-counter.mjs:104
    alt HEAD equals allowlist source_pin.revision
        AB-->>DC: pinned-ok<br/>drift-counter.mjs:111
    else HEAD moved
        AB-->>DC: pin-mismatch — hard fail unless --allow-pin-drift<br/>drift-counter.mjs:253
    else checkout absent or git unreadable
        AB-->>DC: pin-unverifiable — hard fail only under --strict<br/>drift-counter.mjs:254
    end
    end

    DC->>SKC: execFileSync node skill-count-check.js, parse .count<br/>drift-counter.mjs:129
    Note over DC,SKC: exit 1 from the agentbox script still carries JSON on stdout —<br/>the count is recovered from it rather than lost<br/>drift-counter.mjs:141
    SKC-->>DC: skills axis truth
    DC->>OB: scan the const TOOLS array, counting only<br/>two-space object literals and bare references<br/>drift-counter.mjs:165
    OB-->>DC: mcp-ontology-tools axis truth
    DC->>DC: ontology-classes — env or committed count file, else UNAVAILABLE<br/>drift-counter.mjs:187
    Note over DC: roster axis is declared planned in the allowlist and is never queried<br/>drift-counter.mjs:258
    DC-->>CI: RESULT line then process.exit(hardFail ? 1 : 0)<br/>drift-counter.mjs:298
```

**Drift (2026-12-20, Agentbox private):** every count source this counter queries lives in Agentbox, which `./README.md:26` now calls a private repository, and the three workflows still check out `DreamLab-AI/agentbox` at the pin with no credential (`.github/workflows/drift-counter.yml:57-62`, `.github/workflows/harness-fitness-gates.yml:188-193`, `.github/workflows/deploy.yml:62-69`). Only the deploy step continues on error and drops the counter to REPORTED (`.github/workflows/deploy.yml:64`, `.github/workflows/deploy.yml:138-142`), so on a public runner the self-description gate no longer enforces, and the other two workflows' checkouts have no fallback. Whether those runs have failed was not checked here.

## VF-05.3 What an allowlist entry actually does — policing, not suppressing

> **Superseded** by ET-16.2 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart TB
    classDef policed fill:#e0f2e4,stroke:#2f7a45,color:#222
    classDef free fill:#f0f0f0,stroke:#888,color:#222
    classDef fail fill:#ffe0e0,stroke:#aa3333,color:#222

    TREE["Every 'N skills' / 'N MCP tools' string in the tree"]

    TREE --> Q{"Does a site or file in<br/>allowlist.json name it?"}

    Q -->|no| FREE["NOT policed. The counter never reads it.<br/>Legitimately distinct subjects survive:<br/>a case study's 350 skills, VisionClaw's<br/>native 7 MCP tools, agentbox's 180+ total<br/>allowlist.json:2"]:::free

    Q -->|"yes, scan mode"| SCAN["skills axis, match=scan<br/>allowlist.json:22"]:::policed
    SCAN --> SCANR["EVERY occurrence of<br/>pattern in EVERY listed file<br/>must equal the queried truth<br/>allowlist.json:23"]
    SCANR --> SCANF["files: docs/ecosystem-map.md and docs/PRD-website.md —<br/>README.md and website/static/index.html were retired from the<br/>skills axis on 2026-10-21 because they no longer assert a numeric total<br/>allowlist.json:21 and allowlist.json:25-28"]
    SCANF --> SCANV{"stated == truth?"}
    SCANV -->|no| DRIFT["DRIFT finding, hardFail<br/>drift-counter.mjs:210"]:::fail
    SCANV -->|"file listed but pattern never matched"| NOMATCH["no-match finding — a policed file<br/>that carries no tracked figure FAILS<br/>drift-counter.mjs:213"]:::fail

    Q -->|"yes, sites mode"| SITES["mcp-ontology-tools axis, match=sites<br/>allowlist.json:41"]:::policed
    SITES --> SITER["Each pinned file+regex must match ONCE<br/>and equal the truth; the regex carries its<br/>own context so it cannot hit a sibling figure<br/>allowlist.json:43"]
    SITER --> SITEV{"regex matched?"}
    SITEV -->|"file gone"| FMISS["file-missing — FAIL<br/>drift-counter.mjs:228"]:::fail
    SITEV -->|"pattern moved"| SMISS["site-missing — FAIL<br/>drift-counter.mjs:231"]:::fail
    SITEV -->|yes| CMP["compare stated vs truth<br/>drift-counter.mjs:234"]

    EXCL["An allowlist entry SUPPRESSES NOTHING.<br/>It is the opposite of a mute list: entry = policed,<br/>absence = invisible. Adding a self-description site<br/>REQUIRES an allowlist edit — that is the review contract<br/>drift-counter/README.md:52"]
    EXCL -.-> Q

    DENOM["Each axis publishes a denominator so a reader can settle<br/>what a policed figure claims without reading the counter:<br/>counts, expression, authority, excludes<br/>allowlist.json:14"]
    DENOM -.-> SCAN
    DENOM -.-> SITES

    HOLE["The archived-ADR-002 hole: two sites pointed at a path moved<br/>into docs/archive/, reported file-missing on every run, and that<br/>looked like coverage. Repointed 2026-09-05<br/>allowlist.json:49"]:::fail
    HOLE -.-> FMISS

    DIV["DRIFT: the README site of the tool-count axis was retired on 2026-10-21 (the bridge is retired in current Agentbox),<br/>so the 7-versus-12 adjacency the BASELINE still records at BASELINE-visionflow.md:254-261<br/>can no longer occur in the README; other revision-pinned historical sites stay monitored<br/>allowlist.json:32 and allowlist.json:43-51"]
```

## VF-05.4 drift-counter verdict — per-axis states and the fail-open rule

> **Superseded** by ET-16.2 at 2b912db (frozen at e2ba627abfae).

```mermaid
stateDiagram-v2
    [*] --> PinCheck

    PinCheck --> PinnedOk : "HEAD == source_pin.revision"
    PinCheck --> PinMismatch : "sibling moved off the pin"
    PinCheck --> PinUnverifiable : "no checkout, or git unreadable"
    PinCheck --> NoPin : "allowlist declares no source_pin"

    PinMismatch --> HardFail : "default"
    PinMismatch --> PinnedOk : "--allow-pin-drift downgrades to WARN"
    PinUnverifiable --> HardFail : "--strict only"

    PinnedOk --> PerAxis
    NoPin --> PerAxis
    PinUnverifiable --> PerAxis : "not strict"

    state PerAxis {
        [*] --> Planned : "spec.status == planned (roster)"
        [*] --> Unavailable : "source query returned unavailable"
        [*] --> Enforced : "source available"

        Planned --> Reported : "never queried, never enforced"
        Unavailable --> Reported : "reported, not enforced"
        Unavailable --> AxisFail : "--strict flips unavailability into failure"
        Enforced --> AxisPass : "every finding ok"
        Enforced --> AxisFail : "any drift, file-missing, site-missing or no-match"
    }

    AxisFail --> HardFail
    AxisPass --> Green
    Reported --> Green

    HardFail --> [*] : "exit 1 — RESULT: FAIL"
    Green --> [*] : "exit 0 — RESULT: PASS"

    note right of PerAxis
        INVARIANT: partial-source failure mode. A source being
        down blocks THAT axis, never the whole gate — a figure
        disagreeing with an AVAILABLE source is a hard failure.
        drift-counter.mjs:266 and drift-counter/README.md:57
    end note

    note right of Unavailable
        ontology-classes stays unavailable until VisionClaw
        publishes a script-queryable count — the allowlist records
        the exact switch that turns it on with no code change.
        allowlist.json:73
    end note

    note right of Planned
        EXTERNAL: the roster axis is blocked on nostr-rust-forum
        exposing agent_registry as script-queryable — see NF-NN
        for the forum-side registry. allowlist.json:90
    end note
```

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

## VF-05.6 check-fixture-drift.sh — checksum comparison and its stale default

> **Superseded** by ET-16.5 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart TB
    classDef bad fill:#ffe0e0,stroke:#aa3333,color:#222
    classDef ok fill:#e0f2e4,stroke:#2f7a45,color:#222

    START["check-fixture-drift.sh [OPTIONS] [REPO_PATH ...]"] --> ARGS["parse --canonical, --json, --quiet<br/>check-fixture-drift.sh:50"]
    ARGS --> RESOLVE{"--canonical supplied?"}

    RESOLVE -->|no| PROBE["probe well-known locations, first of which is<br/>project/docs/specs/fixtures<br/>check-fixture-drift.sh:82"]:::bad
    PROBE --> STALE["DOC-DRIFT: that path was REMOVED. The corpus moved to<br/>VisionClaw tests/fixtures/ on 2026-06-29, which<br/>the historical Tests/Ops row at compatibility-matrix.md:55 records,<br/>while the script header<br/>at check-fixture-drift.sh:5 still contradicts.<br/>Unqualified runs therefore exit 2, never 0"]:::bad
    STALE --> EXIT2["ERROR: Canonical fixture directory not found, exit 2<br/>check-fixture-drift.sh:93"]:::bad

    RESOLVE -->|yes| DEFREPOS{"any REPO_PATH given?"}
    DEFREPOS -->|no| DEFAULTS["fall back to fixed workspace paths:<br/>agentbox upstream_vectors, two solid-pod-rs crates,<br/>nostr-rust-forum tests/fixtures<br/>check-fixture-drift.sh:104"]
    DEFREPOS -->|yes| INDEX
    DEFAULTS --> INDEX["build CANONICAL_SUMS — sha256 per *.json,<br/>keyed by path relative to the corpus root<br/>check-fixture-drift.sh:133"]

    INDEX --> LOOP["check_repo per consumer path<br/>check-fixture-drift.sh:162"]
    LOOP --> C1{"canonical file present<br/>in the consumer copy?"}
    C1 -->|no| MISS["MISS — counted, reported, does NOT set DRIFT_DETECTED<br/>check-fixture-drift.sh:215"]
    C1 -->|yes| C2{"sha256 equal?"}
    C2 -->|yes| MATCH["MATCH<br/>check-fixture-drift.sh:225"]:::ok
    C2 -->|no| DRIFT["DRIFT — prints both truncated digests<br/>and sets DRIFT_DETECTED<br/>check-fixture-drift.sh:231"]:::bad

    LOOP --> EXTRA["a consumer *.json with no canonical twin is EXTRA only when it<br/>looks protocol-shaped: schemas/*, *.schema.json, or a basename<br/>a canonical file also uses. Everything else is silently skipped<br/>check-fixture-drift.sh:186"]

    MATCH --> SUM["summary: canonical count, repos checked,<br/>matched / drifted / missing / extra<br/>check-fixture-drift.sh:300"]
    MISS --> SUM
    DRIFT --> SUM
    EXTRA --> SUM
    SUM --> VERD{"DRIFT_DETECTED?"}
    VERD -->|yes| E1["exit 1<br/>check-fixture-drift.sh:335"]:::bad
    VERD -->|no| E0["exit 0 — note that MISSING alone still exits 0<br/>check-fixture-drift.sh:337"]:::ok

    NOTE["EXTERNAL: the canonical corpus and its consumers live in sibling repos —<br/>VisionClaw (VC-NN), agentbox (AB-NN), solid-pod-rs (SP-NN),<br/>nostr-rust-forum (NF-NN). VisionFlow's own tests/fixtures/ holds no JSON"]
```

## VF-05.7 harness-fitness-gates.yml — four independent jobs, four verdicts

> **Superseded** by ET-16.4 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart LR
    classDef job fill:#e4ecf8,stroke:#33559a,color:#222
    classDef block fill:#ffe0e0,stroke:#aa3333,color:#222

    TRIG["pull_request or push to main touching<br/>docs/engineering/templates/**, schemas/**,<br/>compatibility-matrix.md, harness-audit.sh,<br/>generate-release-manifest.sh, the release schema,<br/>tests/gates/**<br/>harness-fitness-gates.yml:6"]

    TRIG --> A["job harness-audit<br/>Pairing ratio audit"]:::job
    TRIG --> B["job fixture-parity<br/>Template schema validation"]:::job
    TRIG --> C["job release-manifest<br/>Roster and fixture gate"]:::job
    TRIG --> D["job gate-suites<br/>All governance-gate regression suites<br/>harness-fitness-gates.yml:178"]:::job
    D --> D1["check out agentbox at the drift-counter pin, then<br/>bash tests/gates/run-all.sh with DRIFT_AGENTBOX_DIR set<br/>harness-fitness-gates.yml:188-192 and harness-fitness-gates.yml:215"]:::block

    A --> A1["FIRST prove the audit can fail:<br/>tests/gates/harness-audit.test.sh<br/>harness-fitness-gates.yml:44"]
    A1 --> A2["then bash harness-audit.sh --target 50,<br/>exit code captured, NOT propagated directly<br/>harness-fitness-gates.yml:56"]
    A2 --> A3["separate step turns a non-zero code into<br/>::error:: below the minimum threshold, exit 1<br/>harness-fitness-gates.yml:64"]:::block
    A2 --> A4["--strict-sources deliberately OMITTED: the sibling<br/>substrate checkouts are absent on a hosted runner, so<br/>strict would fail for the environment, not the templates<br/>harness-fitness-gates.yml:53"]

    B --> B1["per docs/engineering/templates/*.json:<br/>jq empty parses the file"]
    B1 --> B2["require topology, version, guides, sensors, pairings<br/>harness-fitness-gates.yml:108"]:::block
    B2 --> B3["guide ids unique<br/>harness-fitness-gates.yml:115"]:::block
    B3 --> B4["sensor ids unique<br/>harness-fitness-gates.yml:122"]:::block
    B4 --> B5["every pairing guide_id and sensor_id<br/>resolves to a declared control<br/>harness-fitness-gates.yml:129"]:::block
    B5 --> B6["errors accumulate, one exit 1 at the end<br/>harness-fitness-gates.yml:144"]

    C --> C1["tests/gates/release-manifest.test.sh —<br/>the generator itself is not run in CI<br/>harness-fitness-gates.yml:166"]:::block
    C --> C2["then tests/gates/dream-evaluator-exit.test.sh (4159e08):<br/>dream-build-check.sh and dream-link-check.sh must print<br/>the FAIL marker AND exit 1 on a broken tree<br/>harness-fitness-gates.yml:171"]:::block

    NOTE1["TARGET SCOPE: the script default is 80 (harness-audit.sh:57).<br/>Historical Harness Coverage totals at compatibility-matrix.md:97<br/>record July's PASS at target 80%, while this workflow passes --target 50"]
    NOTE4["the same suite also runs from run-all.sh, which now lists fourteen suites, so job D runs it a second time<br/>run-all.sh:18-33"]
    NOTE2["INVARIANT: the missing template directory is a skip, not a failure —<br/>job B exits 0 when docs/engineering/templates does not exist"]
```

**Drift (resolved 2026-10-12, `4159e08`):** the release-manifest job gained a second step, `tests/gates/dream-evaluator-exit.test.sh` (`.github/workflows/harness-fitness-gates.yml:170-171`), which copies `scripts/dream-build-check.sh` and `scripts/dream-link-check.sh` into a scratch tree and asserts each prints its marker and exits with it (`tests/gates/dream-evaluator-exit.test.sh:36-65`); the evaluators it pins are described in VF-02.7 and VF-04.4.

**Debt:** the workflow's path filter names `tests/gates/**` but neither dream script (`.github/workflows/harness-fitness-gates.yml:5-12`), so an edit to `scripts/dream-build-check.sh` alone does not run the suite that pins its exit code. `tests/gates/run-all.sh` lists it (`tests/gates/run-all.sh:28`), and job `gate-suites` runs that list in CI (`.github/workflows/harness-fitness-gates.yml:215`), but under the same path filter, so only a local run covers a dream-script-only edit.

**Drift (corrected 2026-11-02):** this panel said three jobs. Since `5a3107d` (2026-10-14) the workflow has a fourth job, `gate-suites`, which runs `tests/gates/run-all.sh` (`.github/workflows/harness-fitness-gates.yml:178`, `.github/workflows/harness-fitness-gates.yml:215`). The topic's previous stamp post-dated that change, so the panel was already stale when it was stamped.

## VF-05.8 harness-audit.sh — the three defects the counting rules close

> **Superseded** by ET-16.4 at 2b912db (frozen at e2ba627abfae).

```mermaid
sequenceDiagram
    autonumber
    participant SH as "harness-audit.sh"
    participant TPL as "docs/engineering/templates/*.json"
    participant FS as "sibling substrate checkouts"

    SH->>TPL: jq guides[].id, sensors[].id, pairings[]

    rect rgb(230, 242, 232)
    Note over SH: DEFECT 2 — edges were counted with duplicates,<br/>so one pairing repeated twice scored 200% and passed any target
    SH->>SH: EDGE_SEEN is keyed on the guide-id and sensor-id pair —<br/>a repeat is counted as duplicate and dropped<br/>harness-audit.sh:257
    SH->>SH: an edge naming an id that does not exist is<br/>DANGLING and cannot evidence coverage<br/>harness-audit.sh:264
    SH->>SH: coverage = DISTINCT paired controls / declared controls,<br/>bounded by 100% by construction<br/>harness-audit.sh:276
    end

    rect rgb(232, 238, 250)
    Note over SH,FS: DEFECT 1 — source paths were never resolved. A control counted<br/>as source-backed whenever source_status was absent or "present"
    SH->>SH: source_status == planned short-circuits to state planned<br/>harness-audit.sh:305
    SH->>FS: otherwise resolve SUBSTRATE:LOCATOR against the<br/>substrate root map<br/>harness-audit.sh:67
    alt no substrate prefix, or an http(s) URL
        FS-->>SH: descriptor — stays IN the backing denominator<br/>harness-audit.sh:134
    else substrate has no configured or existing root
        FS-->>SH: unverifiable — EXCLUDED from the denominator<br/>harness-audit.sh:143
    else locator contains a space
        FS-->>SH: descriptor, a prose artefact no filesystem check settles<br/>harness-audit.sh:175
    else locator is a glob
        FS-->>SH: resolved if any match exists<br/>harness-audit.sh:186
    else plain path
        FS-->>SH: resolved when the path exists, else unresolved<br/>harness-audit.sh:196
    end
    end

    rect rgb(250, 244, 228)
    Note over SH: DEFECT 3 — backing was counted per control, so two controls<br/>naming one file scored as two backed controls
    SH->>SH: SOURCE_STATE keyed by the source STRING —<br/>planned loses only to a resolved sibling<br/>harness-audit.sh:326
    SH->>SH: BACKABLE = distinct sources minus unverifiable<br/>harness-audit.sh:396
    SH->>SH: backed_pct = resolved / BACKABLE<br/>harness-audit.sh:398
    end

    SH->>SH: verdict — pairing ratio vs TARGET_RATIO<br/>harness-audit.sh:430
    SH->>SH: --strict-sources additionally fails on any<br/>unresolved OR unverifiable source<br/>harness-audit.sh:437
    SH-->>SH: exit "$FAIL"<br/>harness-audit.sh:464

    Note over SH,FS: EXTERNAL: substrate roots point at VisionClaw (VC-NN), agentbox (AB-NN),<br/>solid-pod-rs (SP-NN), nostr-rust-forum (NF-NN) and ruvector — VisionFlow<br/>resolves against itself. Their absence is reported, never a silent pass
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

## VF-05.11 tests/gates — proving each gate can still fail

> **Superseded** by ET-16.4 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart TB
    classDef suite fill:#e4ecf8,stroke:#33559a,color:#222

    WHY["A gate nobody tests is a gate nobody knows is broken:<br/>the harness audit scored duplicate pairings 200% PASS,<br/>the drift counter policed two archived files forever, and<br/>a release candidate could assert fixture parity nothing compared<br/>run-all.sh:5"]

    WHY --> RUN["bash tests/gates/run-all.sh — fourteen suites, one verdict<br/>run-all.sh:18-33"]
    RUN --> PRINT["GATE-TESTS-OK or GATE-TESTS-FAIL<br/>run-all.sh:46 and run-all.sh:51"]

    RUN --> S1["drift-counter.test.sh"]:::suite
    RUN --> S2["harness-audit.test.sh"]:::suite
    RUN --> S3["release-manifest.test.sh"]:::suite
    RUN --> S4["website-assets.test.sh"]:::suite
    RUN --> S5["diagram-index.test.cjs — the .cjs and .mjs suites are run<br/>with node rather than bash, chosen per suite by extension<br/>run-all.sh:39"]:::suite
    RUN --> S6["augmentation-citations.test.cjs — see VF-05.13<br/>run-all.sh:25"]:::suite
    RUN --> S7["estate-health-ci.test.mjs — imports the collector's pure<br/>CI-state functions and drives the 2026-09-23 knowledgeGraph<br/>false red through them — run-all.sh:26<br/>estate-health-ci.test.mjs:1 — see VF-03.4"]:::suite
    RUN --> S8["jev-option.test.cjs — the opt-in Jev option must fall back to the pre-change output of each script<br/>run-all.sh:27"]:::suite
    RUN --> S9["dream-evaluator-exit.test.sh — the dream build and link evaluators print their marker and exit with it<br/>run-all.sh:28"]:::suite
    RUN --> S10["adr-evidence-field.test.sh, adr-ratchet-evidence.test.sh and pele-pin.test.sh —<br/>the three suites added since, see VF-05.14 for the ratchet one<br/>run-all.sh:29-31"]:::suite
    RUN --> S11["open-work.test.sh — builds scripts/open-work offline, then drives four defects<br/>through the open-work register gate: reused id, undefined seam, undated state, stale view<br/>run-all.sh:32, open-work.test.sh:20 and open-work.test.sh:43-58"]:::suite
    RUN --> S12["diagram-convention.test.cjs — the diagram repair convention, the resolved-panel ratchet,<br/>panel aliases and the size cap, each driven through the real CLI on a throwaway corpus<br/>run-all.sh:24 and diagram-convention.test.cjs:2-6"]:::suite
    S7 --> E1["a verdict on an older commit reads none, not red<br/>estate-health-ci.test.mjs:24"]
    E1 --> E2["a red run on HEAD stays red<br/>estate-health-ci.test.mjs:28"]
    E2 --> E3["only documentation carries a verdict to HEAD<br/>estate-health-ci.test.mjs:44"]
    E3 --> E4["importing the collector runs no CLI; run bare it exits 2<br/>estate-health-ci.test.mjs:68-70"]
    E4 --> E5["case 9: staleCause names why a snapshot is stale — behind upstream,<br/>or level with it and the collector idle; no upstream, no line<br/>estate-health-ci.test.mjs:74 and estate-health-ci.test.mjs:88<br/>DEBT: it runs after the OK sentinel at estate-health-ci.test.mjs:72;<br/>a failure still exits non-zero, but the log shows OK first"]

    S5 --> DI0["a frozen panel is read at its frozen revision after the source is deleted,<br/>while an active panel citing the deleted file still fails<br/>diagram-index.test.cjs:54-65"]
    S5 --> DI1["allowlist waives topic+diagram+path+line EXACTLY —<br/>wrong line, wrong diagram or wrong topic still fails,<br/>and an entry matching no citation fails as stale<br/>diagram-index.test.cjs:109,120,154"]
    DI1 --> DI2["VERIFICATION.md freshness — a topic re-stamped without<br/>its citations re-resolved invalidates it<br/>diagram-index.test.cjs:179"]

    S1 --> D1["seeded mismatch at a policed site goes red<br/>drift-counter.test.sh:83"]
    D1 --> D2["a policed file that has MOVED fails, never passes<br/>drift-counter.test.sh:102"]
    D2 --> D3["a policed pattern that no longer matches fails<br/>drift-counter.test.sh:111"]
    D3 --> D4["a sibling checkout off the pin fails, now against a throwaway one-commit repo<br/>standing in for agentbox so it needs no real checkout<br/>drift-counter.test.sh:123 and drift-counter.test.sh:130"]
    D4 --> D5["allow-pin-drift downgrades that to a warning<br/>drift-counter.test.sh:139"]
    D5 --> D6["the COMMITTED allowlist passes with no unreadable site — drift-counter.test.sh:147<br/>CHANGED: with DRIFT_AGENTBOX_DIR unset it shared-clones the pinned agentbox from a local<br/>repository, drift-counter.test.sh:167 and drift-counter.test.sh:171; with none it SKIPS,<br/>never passes, drift-counter.test.sh:185, refuses to skip under CI, drift-counter.test.sh:183,<br/>and the summary reads INCOMPLETE, drift-counter.test.sh:204"]

    S2 --> H1["duplicate pairing edges de-duplicated<br/>harness-audit.test.sh:59"]
    H1 --> H2["a fabricated source path is NOT source-backed<br/>harness-audit.test.sh:71"]
    H2 --> H3["a real path resolves<br/>harness-audit.test.sh:88"]
    H3 --> H4["two controls sharing one file are one distinct source<br/>harness-audit.test.sh:98"]
    H4 --> H5["an unchecked-out substrate is unverifiable, not a pass<br/>harness-audit.test.sh:106"]
    H5 --> H6["a dangling edge cannot evidence coverage<br/>harness-audit.test.sh:116"]
    H6 --> H7["the committed templates still pass<br/>harness-audit.test.sh:126"]

    S3 --> R1["the roster covers every inventoried repository, now sixteen<br/>with ontomark and ontomark-obsidian (release-manifest.test.sh:27, :34-35)"]
    R1 --> R2["every repository declares provenance<br/>release-manifest.test.sh:62"]
    R2 --> R3["a candidate with no canonical revision set is REFUSED<br/>release-manifest.test.sh:88"]
    R3 --> R4["an unresolvable canonical revision set is refused<br/>release-manifest.test.sh:107"]
    R4 --> R5["output validates against the committed schema<br/>release-manifest.test.sh:143"]
    R5 --> R6["absent Ontomark producers are recorded, not omitted;<br/>present ones resolve their real HEAD and dirty state<br/>release-manifest.test.sh:166"]

    S4 --> W1["a missing required asset fails the build<br/>website-assets.test.sh:61"]
    W1 --> W2["a zero-byte required asset also fails<br/>website-assets.test.sh:77"]
    W2 --> WX["website asset gate and build receipt — see VF-02"]

    CI1["drift-counter.yml runs its suite BEFORE trusting the counter<br/>drift-counter.yml:75"]
    CI2["harness-fitness-gates.yml runs the audit suite first<br/>harness-fitness-gates.yml:44"]
    CI3["run-all.sh runs in CI as job gate-suites, harness-fitness-gates.yml:215,<br/>but only when that workflow's path filter fires, harness-fitness-gates.yml:4-12;<br/>locally through package.json's test:gates script, package.json:17"]
```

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

## VF-05.14 Gate route table, continued — the diagram index gate and the ADR ledger gate

> **Superseded** by ET-16.3 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart TB
    classDef block fill:#ffe0e0,stroke:#aa3333,color:#222
    classDef tool fill:#e4ecf8,stroke:#33559a,color:#222

    PR["pull_request<br/>path-filtered"]
    PUSHMAIN["push to main"]
    PR --> WDIAG["diagram-index.yml<br/>paths docs/diagrams/**, diagram-index-gen.cjs,<br/>diagram-convention.cjs, both gate suites, diagram-index.yml<br/>diagram-index.yml:6-14"]
    PUSHMAIN --> WDIAG
    WDIAG --> SDIAG1["structural check --no-source-paths<br/>diagram-index.yml:60"]:::tool
    WDIAG --> SDIAG2["tests/gates/diagram-index.test.cjs<br/>citations, allowlist, ADR regression<br/>diagram-index.yml:63"]:::tool
    WDIAG --> SDIAG6["tests/gates/diagram-convention.test.cjs<br/>repair convention and alias regression<br/>diagram-index.yml:67"]:::tool
    WDIAG --> SDIAG3["--check-verification — VERIFICATION.md<br/>freshness against declared revisions<br/>diagram-index.yml:79"]:::tool
    WDIAG --> SDIAG5["--render — every block must parse under the vendored Pele and stay within 4500 px, no browser needed<br/>diagram-index.yml:69-73"]:::tool
    WDIAG --> SDIAG4["COVERAGE.md regenerate-and-diff<br/>diagram-index.yml:81-84"]:::tool
    SDIAG1 --> VDIAG1["exit 1 on structure, id or prose errors"]:::block
    SDIAG6 --> VDIAG6["exit 1 when a convention rule stops failing"]:::block
    SDIAG2 --> VDIAG2["exit 1 on an unallowlisted unverifiable citation,<br/>a stale allowlist entry, or an ADR regression"]:::block
    SDIAG3 --> VDIAG3["exit 1 when a re-stamp was not re-resolved<br/>diagram-index.yml:79"]:::block
    SDIAG5 --> VDIAG5["exit 1 on a Pele parse error or a render wider than 4500 px"]:::block
    SDIAG4 --> VDIAG4["exit 1 on a stale generated index<br/>diagram-index.yml:85"]:::block

    WDIAG ~~~ WADR["adr-index.yml — triggered by push to main and by pull_request,<br/>paths docs/adr/**,<br/>adr-index-gen.cjs, adr-ratchet.sh, the workflow<br/>adr-index.yml:10 and adr-index.yml:17<br/>three steps: --check at adr-index.yml:44,<br/>adr-ratchet.sh at adr-index.yml:49,<br/>regenerate-and-diff at adr-index.yml:55"]:::tool
    WADR --> VADR["exit 1 on invalid frontmatter, on a stale index, or on a record<br/>closed to complete or live without evidence_class and acceptance_boundary<br/>adr-ratchet.sh:108-111. The undecided-backlog rule ended 2026-10-20<br/>and now only reports — adr-ratchet.sh:44 and adr-ratchet.sh:118-121<br/>see VF-01.8"]:::block

```

**What it shows.** The same route table as VF-05.1 for the two documentation gates that fire on `docs/**` paths: the diagrams-as-code index gate, which now also renders every block with Pele on the hosted runner, and the ADR ledger gate with its ratchet.
**Why it is this way.** VF-05.1 was split because the single table rendered 4,681 px wide under Pele's layout and the 4,500 px ceiling is enforced (docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:39-40).

**Drift (ratchet verdict, corrected 2026-11-02):** the ledger node said the ratchet fails when more records were added undecided than left proposed, until 2026-10-20. The script now has a second, unexpiring rule, which fails a record closed to `complete` or `live` without `evidence_class` and `acceptance_boundary` (`scripts/adr-ratchet.sh:80-111`). The backlog rule passed its default end date, so it only reports, because `adr-index.yml` sets no `ADR_RATCHET_UNTIL` (`scripts/adr-ratchet.sh:44`, `scripts/adr-ratchet.sh:118-121`). This is source tracing. Whether a hosted run has gone red on the evidence rule was not checked.

**Since the last stamp:** `scripts/check-augmentation-citations.cjs` gained an opt-in advisory pass (`--jev` or `VISIONFLOW_JEV=claim`) that runs after the deterministic gate has printed its summary and can only append `JEV claim` lines for cells a typed-decision model finds unsupported; it never changes a FAIL, the summary line or the exit code, and, since the 2026-10-30 System One unification, it is no longer local-only by default: it sends excerpts of sibling checkouts to the shared proxy's selected backend (TypeSafe) unless `VISIONFLOW_JEV_CLAIMS_LOCAL_ONLY=1` pins it local (`scripts/check-augmentation-citations.cjs:13-16`, `scripts/check-augmentation-citations.cjs:27`, `scripts/check-augmentation-citations.cjs:96-106`, `docs/jev-option.md:12`). LIVE NOW in the script; agentbox projects `VISIONFLOW_JEV=all` into service and shell environments at boot (configured, taking effect when the new agentbox image is activated, ADR-2155), while hosted CI and the dream annexe inherit nothing and still make no call (`docs/jev-option.md:16`). Agentbox is now retired, so that projection no longer runs anywhere; see the Drift under VF-03.13.
