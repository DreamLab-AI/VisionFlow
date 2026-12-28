---
id: ET-16
title: VisionFlow's own gates
area: estate-today
aliases:
  VF-08.12: ET-16.7
  VF-08.1: ET-16.7
  VF-06.12: ET-16.6
  VF-05.14: ET-16.3
  VF-05.11: ET-16.4
  VF-05.8: ET-16.4
  VF-05.7: ET-16.4
  VF-05.6: ET-16.5
  VF-05.4: ET-16.2
  VF-05.3: ET-16.2
  VF-05.2: ET-16.2
  VF-05.1: ET-16.4
  VF-04.10: ET-16.1
  VF-04.4: ET-16.1
  VF-02.9: ET-16.1
  VF-02.8: ET-16.1
  VF-02.7: ET-16.1
  VF-02.6: ET-16.1
  VF-01.17: ET-16.3
  VF-01.12: ET-16.7
  VF-01.8: ET-16.3
governing:
  - docs/engineering/gates.md
  - docs/architecture/adr-status-contract.md
adrs: [visionflow:ADR-2026]
sources:
  - .github/workflows/deploy.yml
  - scripts/dream-link-check.sh
  - website/build.sh
  - scripts/drift-counter/allowlist.json
  - scripts/drift-counter/drift-counter.mjs
  - .github/workflows/drift-counter.yml
  - .github/workflows/adr-index.yml
  - scripts/adr-ledger-check.cjs
  - scripts/adr-ratchet.sh
  - .github/workflows/harness-fitness-gates.yml
  - scripts/harness-audit.sh
  - tests/gates/run-all.sh
  - scripts/check-fixture-drift.sh
  - .github/workflows/diagram-index.yml
  - .github/workflows/diagram-citations-scheduled.yml
  - scripts/diagram-index-gen.cjs
  - docs/site-verification.md
  - README.md
  - docs/diagrams/agentbox-to-stratum.md
  - docs/PRD-website.md
  - scripts/generate-release-manifest.sh
  - scripts/mesh-smoke-preflight.sh
  - docs/architecture/compatibility-matrix.md
verified_commit: {visionflow: 37c338a}
---

These panels replace older ones in which several gates checked out Agentbox. None does now.

## ET-16.1 What must pass before the site is published

Replaces VF-02.6, VF-02.7, VF-02.8, VF-02.9, VF-04.4, VF-04.10.

```mermaid
flowchart TD
    B["Copy the static site into dist"] --> A["Assets present"]
    A --> C["Build check"]
    C --> L["Internal links"]
    L --> M["Page metadata, structured data,<br/>diagram text"]
    M --> D["Drift counter, blocking"]
    D --> R["Receipt written"]
    R --> P["GitHub Pages"]
    L -->|"no dist directory, or a dead link"| X["Fail"]
    D -->|"a figure differs"| X
```

| Element | Where | Symbol |
|---|---|---|
| Steps | `visionflow:.github/workflows/deploy.yml` | `drift counter`, `blocking-pass` |
| Link check fails without a build | `visionflow:scripts/dream-link-check.sh` | `NO-DIST`, `LINK-INTEGRITY-FAIL` |
| Copy only | `visionflow:website/build.sh` | `dist` |

## ET-16.2 The drift counter checks against a frozen record

Replaces VF-05.2, VF-05.3, VF-05.4.

```mermaid
flowchart TD
    PG["Figures written in the site and documents"] --> CMP{"Equal to the record?"}
    FZ["Frozen record of Agentbox's last figures:<br/>130 skills, 12 ontology tools"] --> CMP
    CMP -->|"no"| F["Fail"]
    CMP -->|"yes"| OK["Pass"]
    OPT["Optional: a local checkout<br/>at the pinned commit"] -->|"counts again"| AG{"Agrees with the record?"}
    AG -->|"no"| F
    AG -->|"yes"| CMP
```

The record describes a retired component. It keeps historical figures consistent; it says nothing about Stratum.

| Element | Where | Symbol |
|---|---|---|
| Record | `visionflow:scripts/drift-counter/allowlist.json` | `frozen_truth` |
| Logic | `visionflow:scripts/drift-counter/drift-counter.mjs` | `checkSourcePin`, `resolveAgentbox` |
| Workflow | `visionflow:.github/workflows/drift-counter.yml` | `drift-counter.mjs` |

## ET-16.3 The decision record gate has five steps

Replaces VF-01.8, VF-01.17, VF-05.14.

```mermaid
flowchart LR
    A["Frontmatter check"] --> B["Ratchet"] --> C["Checker pin test"] --> D["Ledger against the<br/>canonical checker"] --> E["Regenerate the index<br/>and compare"]
    B -.->|"backlog rule expired 2026-10-20,<br/>now only reports"| B1["Evidence rule still blocks"]
```

| Element | Where | Symbol |
|---|---|---|
| Steps | `visionflow:.github/workflows/adr-index.yml` | `adr-ledger-check.cjs`, `adr-ratchet.sh` |
| Named exceptions | `visionflow:scripts/adr-ledger-check.cjs` | `CROSS_REPOSITORY_VERIFICATION` |
| Expiry | `visionflow:scripts/adr-ratchet.sh` | `2026-10-20` |

ADR-2026 once listed ten Agentbox capabilities without a Stratum decision. Stratum has since recorded an answer for each, most of them still open.

## ET-16.4 The harness fitness workflow: six jobs

Replaces VF-05.1, VF-05.7, VF-05.8, VF-05.11.

```mermaid
flowchart TB
    W["harness-fitness-gates"] --> J1["harness audit"]
    W --> J2["template schemas"]
    W --> J3["release manifest and dream tests"]
    W --> J4["gate suites"]
    W --> J5["ontomark pins"]
    W --> J6["open-work ledger"]
    J1 --> ST["A control's source is present, planned or retired<br/>retired: counted apart, never fails"]
    J4 --> RA["tests/gates/run-all.sh"]
```

| Element | Where | Symbol |
|---|---|---|
| Jobs | `visionflow:.github/workflows/harness-fitness-gates.yml` | `gate-suites`, `ontomark-pins`, `open-work` |
| Statuses | `visionflow:scripts/harness-audit.sh` | `retired`, `BACKABLE` |
| Suites | `visionflow:tests/gates/run-all.sh` | `SUITES` |

## ET-16.5 Fixture parity

Replaces VF-05.6.

```mermaid
flowchart LR
    C["VisionClaw's fixtures<br/>first location that exists"] --> CMP{"Same files,<br/>same bytes?"}
    P["Two solid-pod-rs crates"] --> CMP
    N["nostr-rust-forum"] --> CMP
    CMP -->|"yes"| E0["exit 0"]
    CMP -->|"no"| E1["exit 1"]
    C -->|"none found"| E2["exit 2"]
```

| Element | Where | Symbol |
|---|---|---|
| Locations and exits | `visionflow:scripts/check-fixture-drift.sh` | `AR-AI-Knowledge-Graph/tests/fixtures`, `WORKSPACE_ROOT` |

## ET-16.6 The diagram gate: what runs where

Replaces VF-06.12.

```mermaid
flowchart TB
    subgraph LOC["Local, before pushing"]
        S["Resolve every citation at its<br/>declared commit, write VERIFICATION.md"]
    end
    subgraph PUSH["On every push and pull request"]
        K["Structure and tests"] --> REN["Render every diagram"] --> V["VERIFICATION.md matches the<br/>citations the topics make"] --> IX["Index is up to date"]
    end
    subgraph WEEK["Weekly"]
        F["Fetch the cited files, resolve again<br/>private or unpushed: not verified"]
    end
    S --> V
```

A green push therefore says the record matches the topics, not that the cited lines were read again.

| Element | Where | Symbol |
|---|---|---|
| Push gate | `visionflow:.github/workflows/diagram-index.yml` | `--check-verification`, `--render` |
| Weekly job | `visionflow:.github/workflows/diagram-citations-scheduled.yml` | `diagram-fetch-stamped.cjs` |
| Digests | `visionflow:scripts/diagram-index-gen.cjs` | `citationDigests` |

## ET-16.7 Where VisionFlow's own pages are still behind

Replaces VF-01.12, VF-08.12.

```mermaid
flowchart LR
    subgraph FIXED["Corrected on 21 December 2026"]
        A["No WASM build is claimed for the site"]
        B["The README says which Agentbox parts<br/>Stratum took over, and which it did not"]
        C["The drift counter is described as blocking"]
    end
    subgraph LEFT["Still behind"]
        D["The website requirements still set<br/>budgets for a WASM build"]
        E["The release manifest script lists<br/>agentbox and not Stratum"]
        F["The smoke-test preflight still looks<br/>for an Agentbox checkout"]
        G["The compatibility matrix has<br/>not graded Stratum"]
    end
```

The two scripts are left alone here because this was a documentation change.

| Element | Where | Symbol |
|---|---|---|
| Copy-only build | `visionflow:docs/site-verification.md` | `nothing is compiled` |
| What Stratum took over | `visionflow:README.md`, `visionflow:docs/diagrams/agentbox-to-stratum.md` | `Stratum took over` |
| Website budgets | `visionflow:docs/PRD-website.md` | `WASM` |
| Release manifest | `visionflow:scripts/generate-release-manifest.sh` | `sovereign agent runtime` |
| Preflight | `visionflow:scripts/mesh-smoke-preflight.sh` | `agentbox.toml` |
| Matrix | `visionflow:docs/architecture/compatibility-matrix.md` | `Stratum` |
