---
id: ES-90
title: Supporting repositories, evidence boundaries and closeout admission
area: estate
governing:
  - docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md
  - docs/architecture/repository-map.md
adrs: [visionflow:ADR-2020, visionflow:ADR-2004, visionflow:ADR-2006, visionflow:ADR-2007, dream-machine:ADR-0003, dream-machine:ADR-0005, dream-machine:ADR-0006, dream-machine:ADR-0007, WasmVOWL:ADR-001]
sources:
  - scripts/estate-health/roster.json
  - docs/architecture/repository-map.md
  - docs/diagrams/agentbox-to-stratum.md
  - scripts/estate-doc-audit.py
  - scripts/diagram-index-gen.cjs
  - ../dream-machine/packages/compile/src/index.ts
  - ../dream-machine/packages/cli/src/index.ts
  - ../dream-machine/packages/cli/src/darwinBounds.ts
  - ../dream-machine/scripts/darwin-entrypoint.sh
  - ../dream-machine/dream.config.json
  - ../project/agentbox/services/dream-engine/src/engine.rs
  - ../dream-engine/crates/dream-core/src/readiness.rs
  - ../dream-engine/Cargo.toml
  - ../dream-engine/crates/dream-core/Cargo.toml
  - ../dream-engine/crates/dream-gate/Cargo.toml
  - ../dream-machine/docs/adrs/ADR-0007-darwin-mutator-loom-shim.md
  - ../project/agentbox/services/dream-engine/Cargo.toml
  - ../WasmVOWL/modern/src/hooks/useWasmSimulation.ts
  - ../WasmVOWL/modern/package-lock.json
  - docs/estate-review/evidence/execution-2026-09-07/wasmvowl-schema-probe.log
  - ../prose-sanitiser/Cargo.toml
  - ../diagram-ir/Cargo.toml
  - ../loom/Cargo.toml
  - docs/estate-review/2026-09-07-estate-audit.md
verified_commit: {visionflow: b192b4d170df1405b4a8b96c80dc0786ef125f0c, agentbox: 1ea5494a1a9eca5e8da62a3f7db7354970b1c0f2, dream-engine: f438e031fbb5792274fb5f0dd73075ff771c0123, wasmvowl: af25086a605482c8234580ccd1062cf506e0b181, loom: 7350f79ca6f12aa4619b9114796c1a92ec48f5d9, dream-machine: b77093e564ef689923fb523b0e0b18d2bb4a21a4, prose-sanitiser: 0e2641a7030de880371d4bfb904af323688f8fbb, diagram-ir: d0b6ba40c46d6a283ba2b4b33da0b3526db327dc}
frozen_repositories: [wasmvowl]
frozen_repositories_note: "2026-12-21. This topic cites WasmVOWL only in ES-90.3, a frozen panel (superseded by ES-11.6), so what it says of WasmVOWL is a record at its stamp (wasmvowl af25086). At the tip (53b8446) useWasmSimulation.ts lays out through the ontomark-graph driver instead of loadOntology with graph JSON; ES-11.6 is the maintained view. The rest of the topic is maintained."
---

## ES-90.1 Three scopes — health roster, source review and workspace neighbours
```mermaid
flowchart TB
    R["Declared health roster: 21 repositories<br/>scripts/estate-health/roster.json:5-25"] --> P["Primary diagram directories include:<br/>VisionFlow, VisionClaw, Stratum (roster.json:25), pod, forum,<br/>website, knowledgeGraph, visionGraph, vowl-wasm,<br/>sidestr-rs (roster.json:12), ontomark (roster.json:13),<br/>visiontouch-rs (roster.json:21), Dream Engine (roster.json:20)"]
    R -.-> AB["Agentbox is NOT on the roster: retired and private since 19 December 2026,<br/>its diagram directory is a frozen record, repository-map.md:36 and :40"]
    R --> S["Also on roster: Loom (see LM-01), ontomark-obsidian (see OO-01), WasmVOWL (see WV-01),<br/>vitrine-object-sidecar (see VO-01), THG-world-record-attempt (see TH-01),<br/>prose-sanitiser, diagram-ir, codescape, sealmap, visioncraft. The Dream Engine row still<br/>describes a fork of ruvnet/dream-machine, roster.json:20<br/>(see DE-01)"]
    C["Git census and ADR candidate discovery<br/>scripts/estate-doc-audit.py"] --> R
    C --> D["Consumed or historical extension:<br/>RuVector, RuView, archived Logseq"]
    C --> N["Other checkouts: inventory only,<br/>no estate adoption from directory proximity"]
    P --> E["DIVERGENCE: a count of diagrams or repositories<br/>does not measure source coverage or deployment acceptance"]
    S --> E
    D --> E
```

## ES-90.2 Archived TypeScript fork: compiler, diagnostic and runtime are separate paths
```mermaid
sequenceDiagram
    participant C as compile prompt<br/>compile/src/index.ts:268-270
    participant A as agent session
    participant D as verify-entrypoint<br/>cli/src/index.ts:323
    participant E as darwin evaluator<br/>scripts/darwin-entrypoint.sh:197
    participant B as checkDarwinBounds<br/>darwinBounds.ts:104
    participant R as Agentbox Rust service<br/>services/dream-engine/src/engine.rs
    C-->>A: parent-then-candidate evaluation rule and the<br/>promotion gate, compile/src/index.ts:248-249
    A->>E: the configured darwin evaluator, dream.config.json:55
    E->>E: refuse exit 64 unless the head is exactly npx plus one exact pin, no<br/>dash argument precedes it and no tracked flag repeats, the sandbox is mock<br/>or agent, and the ruvllm mutator names its Loom door,<br/>scripts/darwin-entrypoint.sh:57-135
    E->>D: verify-entrypoint darwin --passthrough, scripts/darwin-entrypoint.sh:197
    D->>D: run darwin, echo its output under --passthrough, classify liveness,<br/>cli/src/index.ts:347-355
    opt live Darwin output
        D->>B: parse rows, pass promotedLineages zero,<br/>cli/src/index.ts:369-383
        B-->>D: violations against 3 generations, 5 candidates,<br/>1 lineage, darwinBounds.ts:61-66, and score uniformity<br/>with realMutation count, darwinBounds.ts:190-197
        D-->>E: exit 3 on a bound breach, an unparsable leaderboard,<br/>or uniform scores with zero real shim edits, cli/src/index.ts:405-412
    end
    E-->>A: exit status IS the evaluator outcome, so a breach is a<br/>FAILED required evaluator, scripts/darwin-entrypoint.sh:26-37,199
    Note over E,R: CHANGED 2026-10-06 (ADR-0006, ADR-0007) — with --mutator ruvllm the<br/>mutator is routed through a loopback Loom shim that outlasts darwin's<br/>30 s fetch abort, scripts/darwin-entrypoint.sh:157-184, and a uniform<br/>leaderboard then fails only when the shim counted zero real model edits
    Note over E: CHANGED 2026-10-08 (ADR-0008, named in the script only) — the command head<br/>must be exactly npx plus the pin, every dash argument before the pin is refused<br/>and a repeated sandbox, mutator or URL flag is refused,<br/>scripts/darwin-entrypoint.sh:56-100,113-122
    Note over D,B: CHANGED 2026-10-02 (ADR-0005) — the check was a hand-run diagnostic<br/>and is now the darwin evaluator itself, and the bound rose from four<br/>candidates per generation to five to match darwin 0.10.2's five-surface<br/>map, darwinBounds.ts:63-64. Promotion count is still unobserved: the leaderboard<br/>has no promotion line, so zero is passed explicitly, cli/src/index.ts:369-374
    Note over E,R: EXTERNAL: enforcement still depends on the annexe runner honouring a<br/>failed required evaluator. This repo makes the failure, it does not veto the night
    Note over A,R: EXTERNAL: the Rust judgement and loop moved to DreamLab-AI/dream-engine<br/>(DE-01, public with five crates at 0.1.0) and the estate adapter is AB-23.<br/>Toolkit tests do not identify the loaded Nix binary or prove a nightly run
```

**Drift:** the toolkit this diagram traces is no longer the estate's dream engine. The previous TypeScript fork is renamed DreamLab-AI/dream-machine and archived, and the slug DreamLab-AI/dream-engine now belongs to the Rust repository that holds the extracted judgement and loop crates (mapped in DE-01; its workspace declares dream-cli at 0.4.0, `../dream-engine/Cargo.toml:11`, dream-core sets its own 0.5.0 since the 2026-11-23 automerge head-pin release (0.4.1 at the earlier stamp), `../dream-engine/crates/dream-core/Cargo.toml:3`, and dream-gate stays at 0.3.0, `../dream-engine/crates/dream-gate/Cargo.toml:3`; the agentbox adapter pins `dream-core =0.5.0` (adopted in agentbox PR #53, e31fe2f) and `dream-gate =0.3.0`, `../project/agentbox/services/dream-engine/Cargo.toml:26-27`). The Darwin path drawn above is not carried into it: the Rust core keeps only a readiness refusal for a darwin entrypoint run without a sandbox flag, a safety check that appends a problem to the admission report and mutates nothing (`../dream-engine/crates/dream-core/src/readiness.rs:228-232`). The estate adapter was AB-23 (frozen); the nightly roster job it served now lives in dreamlab-stratum `jobs/dream-roster` (`docs/diagrams/agentbox-to-stratum.md:31`), and the repository map records that no nightly dream cycle is documented as running under Stratum (`docs/architecture/repository-map.md:44`).

**Drift:** `darwin-entrypoint.sh` cites ADR-0008 for the exact `npx <pin>` head rule (`../dream-machine/scripts/darwin-entrypoint.sh:36,113`) while the archived repository's decision records stop at ADR-0007 (`../dream-machine/docs/adrs/ADR-0007-darwin-mutator-loom-shim.md:1`); the toolkit paths above were re-read at `b77093e`, where only the entrypoint script among them had changed since `6426583`.

## ES-90.3 WasmVOWL demo is a separate consumer from the published engine

> **Superseded** by ES-11.6 at 2bb54b3 (frozen at b192b4d170df).

```mermaid
sequenceDiagram
    participant H as useWasmSimulation<br/>useWasmSimulation.ts:36
    participant J as JSON graph
    participant P as Installed vowl-wasm 0.1.1 archive
    participant V as Other published engine consumers
    H->>J: serialise nodes and edges
    H->>P: loadOntology with graph JSON<br/>useWasmSimulation.ts:105
    P->>J: require class and property arrays
    J-->>P: required arrays missing
    P-->>H: parse error
    Note over H,P: DIVERGENCE: remote extraction adds position accessors,<br/>but does not repair this input schema.<br/>Actual installed WASM probe fails nodes/edges and accepts class/property.<br/>wasmvowl-schema-probe.log:1-3
    Note over V: EXTERNAL: visionGraph and knowledgeGraph consumers are separate.<br/>Their package identity and rendering must be traced independently, see ES-11
```

## ES-90.4 Tool packages and sensing remain distinct acceptance surfaces

> **Superseded** by ET-17.2 at d2312dc (frozen at b192b4d170df).

```mermaid
flowchart TB
    PS["prose-sanitiser workspace<br/>prose-sanitiser/Cargo.toml:20 members<br/>core, unicode, UK, slop, media, CLI, server"] --> PT["Tool capability, not proof every publisher invokes it"]
    DI["diagram-ir Cargo.toml<br/>diagram extraction and self-check binaries"] --> PT
    L["Loom Cargo.toml<br/>sibling RuVector core path dependency, loom/Cargo.toml:73,<br/>and the published ontomark-compile 0.9.0 and ontomark-parse 0.1.4 crates, loom/Cargo.toml:62-63"] --> INPUT["Declared dependency input must match<br/>the reproducible build and served generation"]
    RV["RuView sensing server, a consumed extension repository<br/>OPEN: outside this audit's scope, no source claim made"] --> SIM["a simulated sensing source is a separate mode<br/>from real hardware input, unverified here"]
    SIM --> BOUND["INVARIANT: simulation output is not hardware sensing evidence"]
    PT --> BOUND
    INPUT --> BOUND
```

**Open:** RuView is outside this audit's scope; its claims are unverified. The operator excluded it on 2026-11-02, so ES-90.4 names the RuView sensing server in prose only, with no line claims.

## ES-90.5 Evidence types do not imply one another
```mermaid
flowchart TB
    F["Source paths and ADR metadata"] --> G["Structural/index gate: writeIndexes<br/>diagram-index-gen.cjs:872"]
    F --> C["Citation diagnostics; strict mode refuses warnings<br/>citeCheck, diagram-index-gen.cjs:644"]
    F --> SYM["Symbol-anchor check: warns when a cited line<br/>falls outside the labelled function's body<br/>symbolCheck, diagram-index-gen.cjs:782"]
    F --> JEV["Opt-in advisory per-citation review (--jev, or env VISIONFLOW_JEV, with --cite-check), off by default,<br/>stderr only, never changes an exit code or an index; one Noul per resolved citation,<br/>flagged only for jev-* models at p_defect 0.9 or more<br/>jevCitationReview, diagram-index-gen.cjs:957"]
    F --> R["Optional Mermaid rendering with pinned Pele, no browser: renderAll<br/>diagram-index-gen.cjs:848"]
    F --> S["Semantic source review with file hashes<br/>scripts/estate-doc-audit.py"]
    G --> DOC["Documentation evidence"]
    C --> DOC
    SYM --> DOC
    R --> DOC
    JEV -.->|"a pointer for a human reviewer, not evidence"| DOC
    S --> DOC
    ALLOW["citation-allowlist.json waives a citation<br/>that exists in no commit, with a reason;<br/>a stale entry fails the run<br/>loadAllowlist, diagram-index-gen.cjs:520"] --> DOC
    VER["VERIFICATION.md: declared-revisions anchor,<br/>records what actually resolved at HEAD<br/>writeVerificationReport, diagram-index-gen.cjs:586"] --> DOC
    TEST["Named local test and raw result"] --> LOCAL["Only the exercised contract"]
    RUN["Loaded binary, effective config,<br/>identity and cross-service receipt"] --> ACCEPT["Only the observed system journey"]
    DOC -.->|"does not establish"| ACCEPT
    LOCAL -.->|"does not establish"| ACCEPT
    NOTE["INVARIANT: default citations may read declared revisions;<br/>worktree-citations explicitly checks current source.<br/>Neither mode proves behaviour or deployment.<br/>revisionLines, diagram-index-gen.cjs:483,486"] --> DOC
```
