---
id: VG-01
title: Vault structure, publication boundaries and domain gates
area: visiongraph
governing:
  - ../visionGraph/docs/PUBLICATION-contract.md
adrs: [ADR-VG-001, ADR-VG-002, ADR-VG-003, ADR-VG-004, ADR-VG-008, ADR-VG-010, ADR-VG-012, ADR-VG-013, ADR-VG-014]
sources:
  - ../visionGraph/README.md
  - ../visionGraph/CLAUDE.md
  - ../visionGraph/docs/PUBLICATION-contract.md
  - ../visionGraph/docs/adr/README.md
  - ../visionGraph/docs/adr/ADR-VG-003-obsidian-only-authoring.md
  - ../visionGraph/docs/adr/ADR-VG-004-space-and-earth-domains.md
  - ../visionGraph/docs/adr/ADR-VG-008-supply-chains-and-logistics-domain.md
  - ../visionGraph/docs/adr/ADR-VG-010-vocabulary-v3-time-supersession-typed-sources-and-memory-kinds.md
  - ../visionGraph/docs/adr/ADR-VG-014-digital-fabrication-and-physical-computing.md
  - ../visionGraph/publishing-tools/WasmVOWL/modern/scripts/check-supply-chain-domain.mjs
  - ../visionGraph/publishing-tools/WasmVOWL/modern/scripts/check-space-domains.mjs
  - ../visionGraph/publishing-tools/WasmVOWL/modern/scripts/check-fabrication-domain.mjs
  - ../visionGraph/vault.toml
  - ../visionGraph/ontology/vocabulary.yaml
  - ../visionGraph/.github/workflows/publish.yml
  - ../visionGraph/scripts/check-bases.sh
  - ../visionGraph/scripts/adr-ledger.sh
  - ../visionGraph/quartz/quartz/plugins/filters/explicit.ts
  - ../visionGraph/quartz/quartz.config.ts
verified_commit: 29d6a86dcda466977aeeb3d4faefaeba5f387c0a
---

## For developers

Trace the two authoring roles (the manifest is at vocabulary 3 since 2026-11-25: `vault.toml` `version = 3`, `ontology/vocabulary.yaml` `version: 3`), the publication override and the limits of domain and Bases checks; the [dated source review](../../estate-review/2026-11-01-visiongraph-vault-and-domain-contracts.md) assesses all six panels with thirteen scoped probes.

## For the business

The vault supports private work and public knowledge, but neither a successful view check nor a domain tile proves a complete, usable publication; curator intent, emitted identities and downstream acceptance need separate evidence.

## VG-01.1 Current repository layout and asset ownership

> **Superseded** by ET-05.1 at f91dcad (frozen at 29d6a86dcda4).

```mermaid
flowchart TB
    K["knowledge/ governed role<br/>Pages at the vault root<br/>vault.toml:27-39"]
    W["working/ curator role<br/>Nine kinds: Note, Episode, Brief, Proposal, Belief, Procedure,<br/>Transcript, Journal, Canvas. visibility gates publication<br/>vault.toml:41-50"]
    AS["One repo-level assets/ store<br/>working/assets is a symlink<br/>knowledge/assets is a synced real subset<br/>vault.toml:56-66"]
    VOC["ontology/vocabulary.yaml<br/>Vocabulary 3 (version 3, context v5)<br/>working_private_store: git<br/>vault.toml:17-21, vocabulary.yaml:20,41"]
    %% Source: publish.yml:290-324,345-348,476-503
    PUB["Publisher uses ontomark, Quartz and explorer<br/>Publication workflow"]
    K --> AS
    W --> AS
    VOC --> K
    K --> PUB
    W --> PUB
    DRIFT["DRIFT: README calls knowledge/index.md committed<br/>Manifest says the index is a build artefact<br/>visionGraph/README.md:18, vault.toml:30-31"]
    K --- DRIFT
```

**What it shows:** The flattened vaults share an asset store through different mechanisms; neither the old `pages/` layout nor a knowledge-assets symlink describes the current tree.
**Why it is this way:** The asset section records the October layout change, while ADR-VG-003 retires the legacy authoring path; the report verifies tracked tree types and the missing committed index. Vocabulary 3 (ADR-VG-010 to -013) changed the working kinds and made `visibility` the working-vault gate (`vault.toml:45-48`).

## VG-01.3 Publication staging and the Quartz inclusion predicate

> **Superseded** by ET-05.1 at f91dcad (frozen at 29d6a86dcda4).

```mermaid
flowchart TB
    SRC["Authored knowledge and working vaults<br/>Workflow explicitly selects --vault all<br/>publish.yml:318-324"]
    STAGE["Compiler machine outputs and Quartz staging<br/>Working pages with visibility public are included by this route<br/>publish.yml:298-304"]
    QUARTZ["Quartz configured with key public, visibilityKey visibility<br/>and visibilityFolder working<br/>quartz.config.ts:130"]
    FILTER["Under working/ only visibility public opens the gate<br/>elsewhere boolean true OR the exact string true<br/>explicit.ts:40-49"]
    SITE["www/ deployed to knowledgeGraph gh-pages<br/>Then a VisionClaw refresh request is sent<br/>publish.yml:679-695"]
    SRC --> STAGE --> QUARTZ --> FILTER --> SITE
    LIMIT["TENSION: README and CLAUDE.md describe a typed public true<br/>The downstream predicate also accepts the string true for knowledge pages<br/>visionGraph/README.md:149-151, CLAUDE.md:10, explicit.ts:43<br/>Upstream compiler filtering is a separate boundary"]
    FILTER --- LIMIT
```

**What it shows:** The publisher chooses both vaults and Quartz applies its own predicate to the staging tree. The filter is folder-aware since vocabulary 3: a working page is gated by `visibility` only, any other page by `public` only, so a stale `public: true` on a working page does not pass (`explicit.ts:47-48`); an exact string true still passes for knowledge pages (`explicit.ts:43`).
**Why it is this way:** Staging and rendering are distinct steps, and a broader downstream predicate does not by itself demonstrate that a malformed source flag can pass the upstream compiler.

## VG-01.4 Historical findings and current acceptance obligations

> **Superseded** by ET-05.1 at f91dcad (frozen at 29d6a86dcda4).

```mermaid
flowchart TB
    HIST["September publication evidence is historical<br/>Retired Python behaviour is not a current runbook<br/>PUBLICATION-contract.md:3-8"]
    %% Source: ADR-VG-003-obsidian-only-authoring.md:25-33
    RETIRE["ADR-VG-003 retires Logseq authoring and fallbacks<br/>Keep rejection tests and provenance history<br/>ADR-VG-003 decision"]
    GATE["Current workflow validates through ontomark in a separate gate job<br/>Then checks body repair, conflicts, collision lint and the reasoner<br/>publish.yml:176-213"]
    ACCEPT["Inclusion and generation decisions remain proposed<br/>ADR-VG-001 and ADR-VG-002: partial, inactive<br/>docs/adr/README.md:13-14"]
    HIST --> RETIRE --> GATE --> ACCEPT
    NEW["CHANGED 2026-12-15: index is now 14 records<br/>ADR-VG-012 and ADR-VG-013 still proposed, impl none, inactive<br/>ADR-VG-014 domain 9 accepted, complete, staged<br/>docs/adr/README.md:9,24-26"]
    PINCK["Index regenerated by the agentbox checker<br/>pin bumped to 1ea5494 with sha256<br/>scripts/adr-ledger.sh:19-20"]
    ACCEPT --> NEW --> PINCK
    VDRIFT["DOC-DRIFT: ADR-VG-010 says vocabulary.yaml is still version 2<br/>and nothing here is implemented, yet it is version 3 and pinned in production<br/>ADR-VG-010-vocabulary-v3-time-supersession-typed-sources-and-memory-kinds.md:22-23<br/>vocabulary.yaml:20, vault.toml:19, publish.yml:61"]
    NEW --- VDRIFT
    LIMIT["OPEN: retiring old code does not certify<br/>visibility, identity or consumer activation<br/>PUBLICATION-contract.md:20-26"]
    ACCEPT --- LIMIT
```

**What it shows:** The historical failure set and the current implementation have different evidence boundaries; old tests are neither current failures nor successor acceptance.
**Why it is this way:** The publication contract marks its historical scope, and the operative decision index still leaves inclusion and consumer-generation acceptance open.

## VG-01.5 Manifest declarations and workflow overrides

```mermaid
flowchart TB
    K["knowledge role declares unknown_keys=fail<br/>Required metadata and public gate<br/>vault.toml:27-39"]
    W["working role declares unknown_keys=allow<br/>publishable=true on visibility public and reasoned=false<br/>vault.toml:41-50"]
    DEFAULT["Build defaults to knowledge, public_only=true<br/>Domain-root disjointness disabled<br/>vault.toml:74-80"]
    PUBLISH["Publish section says content is knowledge<br/>and working joins through the staging tree<br/>vault.toml:144-153"]
    ACTUAL["TENSION: build default is vault knowledge<br/>while the active workflow passes --vault all<br/>vault.toml:76, publish.yml:301-324"]
    K --> DEFAULT
    W --> DEFAULT
    DEFAULT --> PUBLISH --> ACTUAL
    PIN["DRIFT: README says the workflow triggers on knowledge, quartz and ontology only<br/>The workflow also triggers on working, static, explorer and itself<br/>visionGraph/README.md:137-138, publish.yml:33-41"]
    ARTS["DRIFT: manifest artefact list stops at context v2<br/>The workflow requires context v3 and v5 as well<br/>vault.toml:93-94, publish.yml:414-419"]
    ACTUAL --- ARTS
    ACTUAL --- PIN
```

**What it shows:** Manifest values express defaults and policy declarations; the active workflow selects a broader publication route than the manifest default. The compiler pin now agrees across README, CLAUDE.md and the workflow (`v0.16.0`: `README.md:72`, `CLAUDE.md:24`, `publish.yml:61`).
**Why it is this way:** The migration retained some manifest and documentation text while the publisher evolved; this map records those tensions without declaring every manifest field a proven enforcement point.

## VG-01.6 Bases checks are a bounded linter

```mermaid
flowchart TB
    FILES["Four knowledge and six working .base files<br/>Checker walks both bases/ directories<br/>check-bases.sh:8"]
    YAML["Parse YAML, restrict top-level keys<br/>Require views sequence<br/>check-bases.sh:9-14"]
    VIEW["Check listed type and name-key presence<br/>check-bases.sh:15-18"]
    FORM["Compare declared formulas with references in<br/>view order, sort and property keys<br/>check-bases.sh:19-23"]
    PASS["Ten committed files pass this checker<br/>Not an Obsidian UI execution test"]
    FILES --> YAML --> VIEW --> FORM --> PASS
    GAP1["DEBT: blank name hides an invalid view type<br/>The failure test inspects extracted name text<br/>check-bases.sh:15-16"]
    GAP2["DEBT: filter/formula-expression references<br/>are outside the extracted reference set<br/>check-bases.sh:20-21"]
    VIEW --- GAP1
    FORM --- GAP2
```

**What it shows:** The checker gives useful structural feedback but accepts two reproduced cases that its broad schema-conformance description suggests it covers.
**Why it is this way:** Shell tests use an extracted display name to detect invalid types, and formula discovery inspects selected fields instead of parsing all expressions.

## VG-01.7 Domain expansion gates and their unverified geometry

```mermaid
flowchart TB
    ROOTS["Ten vocabulary roots<br/>Space and Earth appended, then supply chains, then fabrication<br/>vocabulary.yaml:390-394"]
    %% Source: check-space-domains.mjs:14-39,41-75
    SPACE["Space gate: IDs 6 and 7, minimum counts,<br/>root titles and catalogue-backed page checks<br/>Space domain gate"]
    %% Source: check-supply-chain-domain.mjs:31-46,62-74
    SUP["Supply gate: ID 8, root and one-member minimum<br/>Check present category IDs and new/rehome pages<br/>Supply-chain domain gate"]
    %% Source: check-space-domains.mjs:26, check-supply-chain-domain.mjs:36
    TIERS["DEBT: tier existence is checked, bytes are not decoded<br/>Empty and invalid tiers pass scoped probes<br/>Space gate: tier presence<br/>Supply gate: tier presence"]
    %% Source: check-supply-chain-domain.mjs:49-54
    %% Source: check-fabrication-domain.mjs:11-13,21,26-29,37-47
    FAB["Fabrication gate (ADR-VG-014): ID 9, tier file non-empty,<br/>taxonomy positions 68 onward, catalogue identities, ancestry<br/>DEBT: needs the repository profile, tier bytes are still not decoded<br/>Fabrication domain gate"]
    SKIP["DEBT: absent supply catalogue exits successfully<br/>No requirement that all 15 category IDs exist<br/>Supply gate: optional catalogue"]
    ROOTS --> SPACE --> TIERS
    ROOTS --> SUP --> SKIP
    ROOTS --> FAB
    %% Source: ADR-VG-004-space-and-earth-domains.md:43-44
    NOTE["OPEN: stable IDs and page metadata do not prove<br/>competency answers or meaningful bridges<br/>ADR-VG-004 acceptance"]
    TIERS --> NOTE
    SKIP --> NOTE
    FAB --> NOTE
```

**What it shows:** Domain metadata and catalogue identities are checked, but binary tier integrity and complete category identity are outside these particular gates. Domain 9 (Digital Fabrication and Physical Computing, ADR-VG-014, accepted, staged) adds a third gate that fails on the built-in estate profile, which knows only nine domains (`check-fabrication-domain.mjs:11`, `README.md:135`).
**Why it is this way:** The expansion records require useful cross-domain behaviour as well as stable identifiers; the gates only establish part of that acceptance contract, and later workflow checks must be assessed separately.
