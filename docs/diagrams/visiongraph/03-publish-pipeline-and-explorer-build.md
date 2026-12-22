---
id: VG-03
title: Publisher assembly order and the limits of its gates
area: visiongraph
governing:
  - ../visionGraph/docs/PUBLICATION-contract.md
adrs: [ADR-VG-001, ADR-VG-002, ADR-VG-004, ADR-VG-008]
sources:
  - ../visionGraph/.github/workflows/publish.yml
  - ../visionGraph/publishing-tools/WasmVOWL/modern/package.json
  - ../visionGraph/publishing-tools/WasmVOWL/modern/scripts/check-space-domains.mjs
  - ../visionGraph/publishing-tools/WasmVOWL/modern/scripts/check-fabrication-domain.mjs
  - ../visionGraph/publishing-tools/WasmVOWL/modern/scripts/check-supply-chain-domain.mjs
  - ../visionGraph/quartz/scripts/check-secrets.sh
  - ../visionGraph/quartz/scripts/check-urls.sh
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
verified_commit: {visiongraph: 29d6a86dcda466977aeeb3d4faefaeba5f387c0a, ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55}
---

**Repair note — 2026-11-03:** selected counterexamples below have a [scoped successor verification](08-promoted-certificate-consumption.md). The successor states the repaired contracts and acceptance boundaries.

## For developers

Follow the configured publisher from its released compiler (pinned at ontomark v0.16.0 with a sha256) through a gate job and a build-and-deploy job to the final site and downstream dispatch; the [publication and identity audit](../../estate-review/2026-11-01-visiongraph-publication-and-identity.md) separates source checks, staging receipts and consumer acceptance.

## For the business

The build combines public knowledge, notes and an interactive explorer, but a successful stage check does not prove final page completeness, privacy or that another application has loaded the new content.

## VG-03.1 A gate job decides, one deploy job assembles three outputs

> **Superseded** by ET-05.1 at f91dcad (frozen at 29d6a86dcda4).

```mermaid
flowchart TB
    START["Push to main, pull request or manual dispatch<br/>Gate job runs every time, deploy job only when the gate says deploy"]
    GATE["Gate job: decide step, consumer tests, checksum-pinned ontomark v0.16.0<br/>source validation, body residue, conflicts, collision lint,<br/>plugin lock and the full-tier reasoner"]
    CLI["Deploy job needs the gate and is never run for a pull request<br/>runner pinned to Ubuntu 24.04, serial deploy-ontology group<br/>fetches the same pinned ontomark again"]
    BUILD["All-vault public build and content staging<br/>certificate re-check"]
    DATA["Overlay tracked static files (contact page only)<br/>machine volume, v3 and v5 output, space, fabrication and supply checks"]
    NOTES["Install explorer dependencies and Chromium first<br/>Quartz builds notes from staged content<br/>copy machine files, then gzip selected outputs"]
    SPA["Size check, then explorer build<br/>static routes and notices"]
    FINAL["Browser smoke, credential scan, layout check<br/>deploy to knowledgeGraph gh-pages"]
    EVENT["Send corpus-sync with source repository and SHA<br/>request delivery is not downstream completion<br/>DOC-DRIFT: no VisionClaw workflow listens for it, see VG-04.1"]
    START --> GATE --> CLI --> BUILD --> DATA --> NOTES --> SPA --> FINAL --> EVENT
    %% Source: .github/workflows/publish.yml:20
    %% Source: .github/workflows/publish.yml:28
    %% Source: .github/workflows/publish.yml:60-63
    %% Source: .github/workflows/publish.yml:90
    %% Source: .github/workflows/publish.yml:137
    %% Source: .github/workflows/publish.yml:147
    %% Source: .github/workflows/publish.yml:176
    %% Source: .github/workflows/publish.yml:186
    %% Source: .github/workflows/publish.yml:205
    %% Source: .github/workflows/publish.yml:212
    %% Source: .github/workflows/publish.yml:218
    %% Source: .github/workflows/publish.yml:221
    %% Source: .github/workflows/publish.yml:231
    %% Source: .github/workflows/publish.yml:269
    %% Source: .github/workflows/publish.yml:290
    %% Source: .github/workflows/publish.yml:360
    %% Source: .github/workflows/publish.yml:391
    %% Source: .github/workflows/publish.yml:394
    %% Source: .github/workflows/publish.yml:457
    %% Source: .github/workflows/publish.yml:470
    %% Source: .github/workflows/publish.yml:476
    %% Source: .github/workflows/publish.yml:530
    %% Source: .github/workflows/publish.yml:679
    %% Source: .github/workflows/publish.yml:689
```

**What it shows:** the actual ordering, including the gate and deploy split, the source collision gate, the body check and the post-deploy event; the event carries the source commit, not the assembled site digest (`publish.yml:90`, `publish.yml:269`, `publish.yml:689`).
**Why it is this way:** one job owns the public site while consumers refresh through separate paths; the pinned compiler has no source-build fallback and both jobs fetch it by tag and digest (`publish.yml:54`, `publish.yml:147`, `publish.yml:269`).

## VG-03.3 Explorer assembly preserves the machine tree

```mermaid
flowchart TB
    INPUT["Read built ontology, graph tiers and search index<br/>stage local preview copies"]
    DEPS["npm ci, run earlier in the browser-prepare step<br/>ontomark-graph 0.2.0 and vowl-wasm 0.4.0 tarballs"]
    CHECK["TypeScript, runtime-notices Rust checks<br/>unit tests, then Vite production build"]
    COPY["Copy shell and assets into www<br/>do not copy preview api or data trees"]
    ROUTES["Five static route shells with hash comparisons<br/>legacy explorer redirect"]
    NOTICE["Require named notices, copy and hash-compare<br/>browser smoke against assembled www<br/>requires vowl-wasm-0.4.0.md"]
    INPUT --> DEPS --> CHECK --> COPY --> ROUTES --> NOTICE
    %% Source: .github/workflows/publish.yml:576
    %% Source: publishing-tools/WasmVOWL/modern/package.json:24-25
    %% Source: .github/workflows/publish.yml:470
    %% Source: .github/workflows/publish.yml:585
    %% Source: .github/workflows/publish.yml:598
    %% Source: .github/workflows/publish.yml:609
    %% Source: .github/workflows/publish.yml:618
    %% Source: .github/workflows/publish.yml:631
    %% Source: .github/workflows/publish.yml:646
```

**What it shows:** the configured integration and output-copy boundary; dependency versions are source pins, not a newly measured browser-performance result (`package.json:24`, `publish.yml:585`).
**Why it is this way:** the compiler's machine artefacts remain authoritative while the host app owns navigation, rendering and attribution (`publish.yml:598`, `publish.yml:618`).

## VG-03.5 Source, certificate and domain gates prove different things

```mermaid
flowchart TB
    VALIDATE["Gate job: validate --vault all<br/>nonzero exit refuses the job, warnings remain nonfatal<br/>then body residue, conflicts and the full-tier reasoner"]
    BUILD["Deploy job: build --vault all --with-markdown-mirror<br/>--publish-out and --certificate-out"]
    CERT["oo-cert v2.0.1 checksum-verified<br/>asserted and derivation files, JSON ok required"]
    STAGE["Require pages and working staging directories<br/>machine paths including v3 and v5 contexts, non-empty v3 pages<br/>and three minimum-volume checks"]
    SPACE["Space and Earth IDs, counts and catalogue checks<br/>tier path existence is not binary validation"]
    FAB["Fabrication domain 9 ID, taxonomy positions, catalogue identities<br/>tier file only needs a non-zero size"]
    SUPPLY["Supply ID and present-category checks<br/>missing catalogue skips identity checks"]
    VALIDATE --> BUILD --> CERT --> STAGE --> SPACE --> FAB --> SUPPLY
    %% Source: .github/workflows/publish.yml:176
    %% Source: .github/workflows/publish.yml:186
    %% Source: .github/workflows/publish.yml:212
    %% Source: .github/workflows/publish.yml:318
    %% Source: .github/workflows/publish.yml:360
    %% Source: .github/workflows/publish.yml:394
    %% Source: .github/workflows/publish.yml:441
    %% Source: .github/workflows/publish.yml:445
    %% Source: crates/ontomark-compile/src/build/mod.rs:985
    %% Source: crates/ontomark-compile/src/build/mod.rs:1022
    %% Source: crates/ontomark-compile/src/build/mod.rs:1029
    %% Source: .github/workflows/publish.yml:457
    %% Source: publishing-tools/WasmVOWL/modern/scripts/check-space-domains.mjs:14
    %% Source: publishing-tools/WasmVOWL/modern/scripts/check-space-domains.mjs:26
    %% Source: .github/workflows/publish.yml:460
    %% Source: publishing-tools/WasmVOWL/modern/scripts/check-fabrication-domain.mjs:11
    %% Source: publishing-tools/WasmVOWL/modern/scripts/check-fabrication-domain.mjs:13
    %% Source: .github/workflows/publish.yml:463
    %% Source: publishing-tools/WasmVOWL/modern/scripts/check-supply-chain-domain.mjs:31
    %% Source: publishing-tools/WasmVOWL/modern/scripts/check-supply-chain-domain.mjs:39
    %% Source: publishing-tools/WasmVOWL/modern/scripts/check-supply-chain-domain.mjs:50
```

**What it shows:** checks for source errors, derivation validity, output volume and selected domain metadata; none independently certifies scientific truth or all emitted bytes (`publish.yml:176`, `publish.yml:360`, `publish.yml:445`). The compiler writes `context/v3.jsonld` and, under vocabulary 3 only, `context/v5.jsonld` (`build/mod.rs:1022`, `build/mod.rs:1029`).
**Why it is this way:** the workflow guards distinct failure modes; the domain scripts' actual checks are narrower than their names and the earlier diagram's fifteen-category guarantee (`check-supply-chain-domain.mjs:39`). The fabrication check asserts domain ID 9 and so needs the repository profile (`check-fabrication-domain.mjs:11`, `publish.yml:318`).

## VG-03.6 Receipts precede transformations and final acceptance

> **Superseded** by ET-05.1 at f91dcad (frozen at 29d6a86dcda4).

```mermaid
flowchart TB
    OVERLAY["Copy the tracked static files (contact page only) into site-data<br/>after the compiler created its generation markers"]
    RECEIPT["Inventory files and hash-check copy into www"]
    ZIP["Compress page JSON, Markdown and ontology JSON<br/>raw filenames replaced by gzip paths"]
    SIZE["Measure site size before SPA, route and notice additions"]
    ASSEMBLE["Complete explorer assembly and browser smoke"]
    SCAN["Credential self-test then grep-based final scan<br/>DEBT: compressed-only content is not scanned as text"]
    LAYOUT["Layout checks raw-or-gzip path presence<br/>notes completeness is a count comparison"]
    DEPLOY["Deploy assembled tree<br/>these checks do not regenerate a final-site manifest"]
    OVERLAY --> RECEIPT --> ZIP --> SIZE --> ASSEMBLE --> SCAN --> LAYOUT --> DEPLOY
    %% Source: crates/ontomark-compile/src/build/mod.rs:1224
    %% Source: .github/workflows/publish.yml:391
    %% Source: .github/workflows/publish.yml:454
    %% Source: .github/workflows/publish.yml:489
    %% Source: .github/workflows/publish.yml:505
    %% Source: .github/workflows/publish.yml:542
    %% Source: .github/workflows/publish.yml:576
    %% Source: .github/workflows/publish.yml:657
    %% Source: quartz/scripts/check-secrets.sh:150
    %% Source: quartz/scripts/check-urls.sh:91
    %% Source: quartz/scripts/check-urls.sh:116
    %% Source: .github/workflows/publish.yml:679
```

**What it shows:** each receipt covers the bytes at its own stage; the retained KG-P probes reproduced compression, count-substitution and final-size gaps at the earlier stamp dbc50f2, and the stage order they exercise is unchanged at the new revision.
**Why it is this way:** copying, compression and app assembly are separate steps, so a successful earlier hash check does not describe every file finally deployed (`publish.yml:489`, `publish.yml:505`, `publish.yml:585`).

**Debt:** the push filter now lists `working/**` and `static/**`, but still omits the root `assets/` store that the build links into the staging tree; a change to assets alone does not trigger a publish (`publish.yml:32`, `publish.yml:338`).
