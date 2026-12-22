---
id: ES-11
title: Publishing axis — corpus, bundle and kit edges the other estate topics do not own
area: estate
governing:
  - ../project/docs/BASELINE-architecture.md
  - docs/architecture/repository-map.md
adrs: [visionclaw:ADR-2147]
sources:
  - ../visionGraph/.github/workflows/publish.yml
  - ../knowledgeGraph/CNAME
  - ../visionGraph/publishing-tools/WasmVOWL/modern/package.json
  - ../vowl-wasm/Cargo.toml
  - ../dreamlab-ai-website/.github/workflows/rust-ci.yml
  - ../dreamlab-ai-website/.github/workflows/kit-pin-guard.yml
  - ../dreamlab-ai-website/.github/workflows/ci.yml
  - ../dreamlab-ai-website/scripts/dream-kit-pin-guard.sh
  - scripts/estate-health/roster.json
  - scripts/estate-health.mjs
  - scripts/drift-counter/allowlist.json
  - .github/workflows/drift-counter.yml
  - ../project/.github/workflows/ontology-publish.yml
  - ../project/src/services/ontology_pull.rs
  - ../project/docs/adr/ADR-2147-inferences-carry-a-re-checkable-certificate-and-proposals-carry-a-consequence-delta.md
  - ../dreamlab-ai-website/forum-config/Cargo.toml
  - ../WasmVOWL/modern/package.json
  - ../WasmVOWL/modern/src/hooks/useWasmSimulation.ts
  - ../WasmVOWL/.github/workflows/ci.yml
  - ../ontomark/packages/graph/package.json
  - website/static/data/estate-health.json
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, knowledgegraph: e7120119a6538363b4516c14df4499dfc12097f4, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, visionflow: b192b4d170df1405b4a8b96c80dc0786ef125f0c, visiongraph: 29d6a86dcda466977aeeb3d4faefaeba5f387c0a, vowl-wasm: 0779174612a3942b15331356422f58bf8379912b, wasmvowl: 2bb54b3ee2dc3a7eda34b60d9f08fdb0fb535aab, ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55}
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## ES-11.1 The publishing axis — six cross-repo edges, each previously drawn from one side only

> **Superseded** by ET-05.1 at f91dcad (frozen at b192b4d170df).

```mermaid
flowchart TB
    subgraph AUTHOR["Authoring"]
        VG["EXTERNAL: visionGraph — the vault<br/>private, jjohare/visionGraph. see VG-01"]
        OM["EXTERNAL: DreamLab-AI/ontomark — the released CLI<br/>v0.16.0 pinned by tag AND sha256, no build-from-source fallback<br/>publish.yml:60-63. see OM-03"]
    end
    subgraph PUB["Publication"]
        PUBYML["visionGraph publish.yml<br/>publish.yml:679-680 peaceiris/actions-gh-pages pinned SHA"]
        KG["EXTERNAL: knowledgeGraph — Pages host<br/>CNAME:1 narrativegoldmine.com. see KG-01"]
        REL["VisionClaw ontology-latest release<br/>ontology-publish.yml:288,297. see ES-09.13"]
    end
    subgraph CONSUME["Consumption"]
        POD["VisionClaw embedded pod<br/>ontology_pull.rs:346. see ES-08.11"]
        EXPL["EXTERNAL: one live VOWL explorer in visionGraph and the WasmVOWL demo,<br/>knowledgeGraph's copy retired 2026-11-23. see ES-11.3, VG-03, WV-01"]
        LOOM["Ontology Loom grounding<br/>see ES-06.1"]
    end
    subgraph PINS["Version pins that can drift"]
        VW["EXTERNAL: vowl-wasm 0.4.0, 0.2.3 at the earlier stamp<br/>vowl-wasm/Cargo.toml:5. see VW-01"]
        NF["EXTERNAL: nostr-rust-forum kit<br/>see NF-01"]
        DW["EXTERNAL: dreamlab-ai-website<br/>KIT_REF rust-ci.yml:20. see DW-01"]
    end

    OM -->|"edge 17 - CHANGED 2026-10: publish.yml fetches the released ontomark CLI<br/>by tag and digest, publish.yml:147-166; the VisionClaw vault<br/>binary is no longer its producer"| PUBYML
    VG -->|"edge 11 - cross-ORG deploy"| PUBYML
    PUBYML -->|"external_repository DreamLab-AI/knowledgeGraph<br/>publish_branch gh-pages, publish.yml:683-684"| KG
    PUBYML -.->|"edge 9 - SEVERED 2026-11-16: the publish run still dispatches<br/>corpus-sync with source_repo and source_sha, publish.yml:689-695,<br/>but VisionClaw no longer listens, ontology-publish.yml:4-9 (manual dispatch only)"| REL
    REL -->|"production by default, dev only when ONTOLOGY_PULL_URL names the release"| POD
    LOCAL["local release built from the vault checkout,<br/>the dev compose default since 2026-11-16, see ES-08.11"]
    STALE["DIVERGENCE - with edge 9 severed and the release rebuilt only by manual dispatch,<br/>the production pod pulls a release that no corpus publish refreshes. see ES-09.13"]
    REL --> STALE
    LOCAL --> POD
    KG -->|"edge 16 - /ns/v2.jsonld is the contract<br/>consumers dereference, roster.json:38-43"| LOOM
    KG -->|"edge 12"| EXPL
    VW --> EXPL
    NF -->|"edge 13 - source clone at KIT_REF for the client and workers,<br/>plus the library crates from crates.io at exact versions"| DW

    INV["INVARIANT - ONE authored corpus, TWO distribution paths.<br/>The gh-pages deploy publishes the browsable site to<br/>narrativegoldmine.com; the release feeds the embedded pod<br/>by boot pull. Neither is the other's fallback. CHANGED 2026-11-16:<br/>the release is no longer triggered by the publish run (edge 9),<br/>and the dev pod reads a release built locally from the vault<br/>checkout instead, so the routes no longer start from one<br/>recorded commit. The site and the GitHub release each carry a<br/>re-checkable derivation certificate (publish.yml:360-375,<br/>ontology-publish.yml:181-192). see ES-09.13 and ES-08.11"]
    GAP["Why this topic exists - before it, estate/ named none of<br/>vowl-wasm, KIT_REF, narrativegoldmine, roster.json, gh-pages<br/>or the CLI provisioning edge (then a vault binary, now the pinned ontomark release). Each was drawn only<br/>from the repo that owns one END of it, so a contributor<br/>changing a pin had no diagram showing who breaks."]

    PUBYML --> INV
    PINS --> GAP
    OM --> GAP
```

## ES-11.2 Edge 11 - visionGraph publishes into another org's repo, now via a pinned ontomark release, a certificate re-check and Quartz notes

> **Superseded** by ET-05.1 at f91dcad (frozen at b192b4d170df).

```mermaid
sequenceDiagram
    autonumber
    participant VG as "EXTERNAL: visionGraph publish.yml"<br/>see VG-03
    participant OM as "EXTERNAL: DreamLab-AI/ontomark release"<br/>see OM-05
    participant OO as "EXTERNAL: oo-cert release<br/>fabio-rovai/open-ontologies"
    participant WWW as "www/ build output"
    participant KG as "EXTERNAL: DreamLab-AI/knowledgeGraph"<br/>see KG-05
    participant VC as "EXTERNAL: DreamLab-AI/VisionClaw"<br/>see VC-21

    Note over VG: a GATE job runs on every push, pull request and dispatch, publish.yml:69-71.<br/>It decides whether anything publishable changed, publish.yml:90-132:<br/>a pull request is gated and never deploys, publish.yml:111-112, :221
    VG->>OM: gh release download ONTOMARK_RELEASE_TAG, then sha256sum --check --strict, publish.yml:147-166
    Note over VG,OM: no fallback - a run that cannot obtain the pinned release<br/>fails, publish.yml:149-154 and the comment at publish.yml:53-59
    VG->>VG: ontomark validate --vault all, the source gate, publish.yml:176-184
    VG->>VG: body residue check STOPS the publish on Logseq outline residue, publish.yml:186-193
    VG->>VG: collision lint, one concept one page, fails on title or alias collisions, publish.yml:205-206
    VG->>OM: ontomark gate --tier full, the EL reasoner stops a push that makes a class unsatisfiable, publish.yml:212-213
    Note over VG,OM: the BUILD AND DEPLOY job needs the gate and fetches the same pinned CLI again,<br/>publish.yml:218-221, :269-288
    VG->>WWW: ontomark build --vault all --out site-data<br/>--publish-out quartz/content --certificate-out, publish.yml:318-324
    VG->>OO: download the pinned oo-cert v2.0.1, check its sha256, publish.yml:362-370
    OO-->>VG: re-derives every certificate line from its premises or exits 1<br/>site-data/certificate/ ships with the site, publish.yml:372-375
    VG->>VG: gate the machine artefacts - context and ns v3 and v5 are required beside the v1 and v2 files,<br/>and api/v3/pages must be non-empty, publish.yml:416-419, :441
    VG->>VG: verify the space and Earth domain contract, the fabrication domain contract,<br/>then the supply chains and logistics domain contract, publish.yml:457-464
    VG->>VG: install the explorer dependencies and the Playwright browser before the long render,<br/>so a runner incompatibility fails early, the job is pinned to ubuntu-24.04, publish.yml:470-474, :222-223
    VG->>WWW: Quartz v4 renders /notes/ from staged content<br/>(replaces the old Logseq SPA), publish.yml:476-486
    VG->>WWW: place machine artefacts at site root and check each unaltered<br/>publish.yml:488-503
    VG->>WWW: gzip the per-page artefacts at rest, write CNAME<br/>publish.yml:505-533
    VG->>WWW: build WasmVOWL explorer SPA at site root, publish.yml:576-607
    VG->>KG: actions-gh-pages pinned SHA publish.yml:680<br/>external_repository :683, publish_branch :684
    Note over VG,OM: INVARIANT - ontomark is the ONLY producer of both the machine<br/>artefacts and the Quartz content staging tree, pinned twice,<br/>by release tag and by digest, publish.yml:53-63. The pin moved from<br/>a VisionClaw vault binary to the ontomark release in 2026-10<br/>(publish.yml:17-18), so VisionClaw is no longer a build-time<br/>dependency of this pipeline.
    Note over VG,KG: INVARIANT - this is still a CROSS-ORG, CROSS-REPO deploy:<br/>the workflow lives in jjohare/visionGraph and writes into<br/>DreamLab-AI/knowledgeGraph, authenticated by a personal_token<br/>secret (publish.yml:682). knowledgeGraph does not build the<br/>site it serves - it is a publication TARGET.
    VG->>VC: repository_dispatch corpus-sync with source_sha, publish.yml:689-695.<br/>No VisionClaw workflow listens since 2026-11-16. see ES-11.1 edge 9 and ES-09.13
    Note over WWW: DOC-DRIFT resolved - the old gh-pages clone-and-preserve<br/>/notes step is gone. Quartz v4 builds /notes/ fresh every<br/>run from staged content, so there is no cross-deploy<br/>carry-over left to document.
    Note over KG: knowledgeGraph/CNAME:1 is narrativegoldmine.com - the same<br/>domain publish.yml:533 writes, so the CNAME exists on both<br/>sides of the deploy. see KG-01
```

## ES-11.3 Edge 12 - VOWL explorer bundle pins, divergent until 2026-11-23
```mermaid
flowchart LR
    CRATE["EXTERNAL: vowl-wasm<br/>version 0.4.0, vowl-wasm/Cargo.toml:5<br/>see VW-01"]

    subgraph KGE["EXTERNAL: knowledgeGraph explorer copy - see KG-04"]
        KGP["@dreamlab-ai/vowl-wasm pinned to the v0.1.1 release tarball<br/>in the explorer manifest as knowledgeGraph 7815bbc had it<br/>retired from main on 2026-11-23 (d77a41c): nothing built or deployed it,<br/>and the manifest no longer exists at the tip, so this is history, not a live pin"]
    end
    subgraph VGE["EXTERNAL: visionGraph WasmVOWL, the live explorer - see VG-03"]
        VGP["@dreamlab-ai/vowl-wasm pinned to the v0.4.0 release tarball<br/>publishing-tools/WasmVOWL/modern/package.json:25<br/>ontomark-graph 0.2.0 tarball, publishing-tools/WasmVOWL/modern/package.json:24"]
    end
    subgraph WVE["EXTERNAL: WasmVOWL demo repository - see WV-01"]
        WVP["@dreamlab-ai/vowl-wasm 0.4.0 from npm, ontomark-graph 0.4.0 tarball<br/>../WasmVOWL/modern/package.json:19-20, NggExplorer through the ontomark-graph driver<br/>useWasmSimulation.ts:4-6"]
    end
    OMG["EXTERNAL: ontomark-graph package version 0.4.0<br/>packages/graph/package.json:3. see OM-00"]

    CRATE -->|"GitHub release asset"| VGP
    CRATE -->|"npm"| WVP
    OMG --> WVP

    D1["DIVERGENCE - both live consumers now take vowl-wasm 0.4.0 and its NggExplorer,<br/>the earlier v0.1.1 against v0.2.3 split is gone with the retired copy.<br/>They still differ on ontomark-graph, 0.2.0 in visionGraph against 0.4.0 in WasmVOWL,<br/>and visionGraph's notices step checks its own two versions only, publish.yml:635-636"]
    D2["DIVERGENCE - the roster carries BOTH vowl-wasm and WasmVOWL<br/>as separate first-party repositories (roster.json:15,17) and<br/>registers @dreamlab-ai/vowl-wasm on npm beside the crate<br/>(roster.json:63,88). The WasmVOWL demo now resolves the npm copy,<br/>visionGraph still pins the release tarball. see VF-03.1"]

    VGP --> D1
    WVP --> D1
    CRATE --> D2
```

## ES-11.4 Edge 13 - the forum kit pin, and the gate that keeps five files in lockstep
```mermaid
sequenceDiagram
    autonumber
    participant NF as "EXTERNAL: nostr-rust-forum (the kit)"<br/>see NF-01
    participant CI as "EXTERNAL: dreamlab-ai-website rust-ci.yml"<br/>see DW-02
    participant GUARD as "EXTERNAL: kit-pin-guard.yml"<br/>see DW-02

    CI->>NF: git clone the kit, then checkout --detach $KIT_REF<br/>rust-ci.yml:33
    Note over CI: KIT_REF is a literal 40-char SHA pinned in the workflow<br/>env block, rust-ci.yml:20, with the comment at :18<br/>requiring lockstep with workers-deploy.yml and deploy.yml.<br/>It moves with the kit: website 4673039 pins 9b551c1,<br/>the forum head read for this corpus.<br/>The kit crates are pinned exactly at 1.0.0-beta.23, forum-config/Cargo.toml:52-55
    NF-->>CI: the kit tree at exactly that commit
    GUARD->>GUARD: run scripts/dream-kit-pin-guard.sh, kit-pin-guard.yml:26, a thin wrapper over<br/>scripts/pin-parity.mjs, dream-kit-pin-guard.sh:4-7, which compares the pin across<br/>deploy.yml, workers-deploy.yml, rust-ci.yml, forum-config/Cargo.toml crate versions<br/>and the CANONICAL_ entries in the kit-compatibility record
    alt any of the five disagrees
        GUARD--xCI: "::error::Kit pin drift detected" kit-pin-guard.yml:29
    end
    Note over NF,GUARD: INVARIANT - the website consumes the forum kit TWO ways:<br/>the client and workers are built from a source clone at the<br/>KIT_REF SHA, while the four library crates come from crates.io<br/>at exact versions, forum-config/Cargo.toml:47-51. Correctness<br/>therefore depends on five files<br/>agreeing. CORRECTED - kit-pin-guard.yml is not the only check: the<br/>same pin-parity.mjs also runs as the pin-check job in ci.yml,<br/>dreamlab-ai-website/.github/workflows/ci.yml:215,225, and as the nightly dream evaluator.
    Note over NF: EXTERNAL - this diagram asserts only what the WEBSITE's<br/>workflows state about the kit. The kit's own contract is<br/>NF's to describe. see NF-01 and DW-02
```

**Drift (corrected 2026-11-02):** ES-11.4 said `kit-pin-guard.yml` was the only check on the five pin sites. At website `0e15728` that workflow only runs `scripts/dream-kit-pin-guard.sh` (`../dreamlab-ai-website/.github/workflows/kit-pin-guard.yml:26`), a wrapper whose logic lives in `scripts/pin-parity.mjs`. The same script runs as the `pin-check` job (`../dreamlab-ai-website/.github/workflows/ci.yml:215,225`) and in the dream cycle (`../dreamlab-ai-website/scripts/dream-kit-pin-guard.sh:4-7`). In ES-11.1 the ontomark pin read v0.6.0. visionGraph `556a015` pinned v0.7.0, `d8277151` pinned v0.8.0 and `1df8eb4` pinned v0.9.0, each with a new digest; `29d6a86` pins v0.16.0 (`../visionGraph/.github/workflows/publish.yml:60-63`), so a pin figure in this topic goes stale with each ontomark release.

## ES-11.5 Edges 14 and 15 - the roster is the estate's only enumeration, and what reads it
```mermaid
flowchart TB
    ROSTER["scripts/estate-health/roster.json<br/>21 repos, plus surfaces and registries, Agentbox is not among them<br/>the _doc at roster.json:3 calls it the ONLY<br/>place the estate is enumerated"]

    subgraph READERS["What walks it"]
        EH["scripts/estate-health.mjs collect<br/>reads the roster and interrogates the GitHub API,<br/>the public surfaces and the package registries<br/>estate-health.mjs:18-20. see VF-03"]
        DC[".github/workflows/drift-counter.yml<br/>checks out ONE sibling at a pinned ref<br/>drift-counter.yml:44-64. see VF-05"]
    end

    subgraph TARGETS["What it reaches"]
        R1["EXTERNAL: VisionClaw · stratum · solid-pod-rs<br/>nostr-rust-forum · dreamlab-ai-website · sidestr-rs<br/>see VC-01, SP-01, NF-01, DW-01, SR-01<br/>stratum is the last row, roster.json:25, the agent runtime that replaced Agentbox<br/>sidestr-rs rostered since c001415, roster.json:12"]
        R2["EXTERNAL: knowledgeGraph · visionGraph · vowl-wasm · ontomark<br/>see KG-01, VG-01, VW-01, OM-00"]
        R3["EXTERNAL: every rostered repository now has a diagram area:<br/>prose-sanitiser and diagram-ir gained areas on 2026-11-21 (PS, DI),<br/>loom, ontomark-obsidian and WasmVOWL on 2026-11-23 (LM, OO, WV). dream-engine has DE-01, ontomark has OM-00,<br/>visiontouch-rs has an area of its own"]
        SURF["public surfaces incl. narrativegoldmine.com<br/>and /ns/v2.jsonld, roster.json:33-43"]
        REG["registries - crates.io and npm,<br/>incl. @dreamlab-ai/vowl-wasm and the eight sidestr-rs crates,<br/>seven sidestr-* plus webledgers-teller, roster.json:76-83,<br/>registries list roster.json:62-88"]
    end

    ROSTER --> EH
    ROSTER --> DC
    EH --> R1
    EH --> R2
    EH --> R3
    EH --> SURF
    EH --> REG

    INV["INVARIANT roster.json:3 - adding a repository to the estate means<br/>adding a ROW here: the collector holds no repository names, and<br/>the page, the snapshot order and the dream evaluator all follow<br/>roster order. This is the enumeration the tree treats as canonical."]
    D1["DIVERGENCE - drift-counter does NOT walk the roster. Its skills and tool<br/>axes were read from ONE pinned agentbox sibling. Agentbox is retired<br/>and private, so the workflow checks out no sibling, drift-counter.yml:47-50,<br/>and enforces against the truth recorded at the pin,<br/>allowlist.json:4-10. The roster no longer lists agentbox, roster.json:5-25,<br/>yet the counter still polices an agentbox revision.<br/>The two gates therefore disagree about what the estate is."]
    D2["DIVERGENCE - ES-01.1 draws SIX repositories, the count<br/>Agentbox's ecosystem document used (a retired runtime's view). That is the VisionClaw checkout's<br/>own neighbourhood, not the estate: it omits knowledgeGraph,<br/>visionGraph, vowl-wasm and the other roster rows.<br/>ES-01.1 now states its scope explicitly. see VF-08"]

    EXEMPT["2026-10 (ea85a3c) - a repository may declare ci_by_design, a<br/>reason string, and then reads exempt rather than none when it<br/>has no verdict on HEAD: knowledgeGraph is a publish target, roster.json:11.<br/>WasmVOWL was exempt as a frozen shell until 5da3567 removed it, roster.json:15, see ES-11.6.<br/>A red or amber verdict on HEAD is never exempted, estate-health.mjs:107-112 and :590-594."]
    EH --> EXEMPT
    ROSTER --> INV
    DC --> D1
    ROSTER --> D2
```

## ES-11.6 WasmVOWL leaves the exemption: the roster now expects its CI
```mermaid
flowchart TB
    ROW["roster row for WasmVOWL, no ci_by_design since 5da3567 (PR #44)<br/>roster.json:15"]
    RULE["exempt only when the row declares ci_by_design, otherwise none or the real verdict<br/>estate-health.mjs:591-593"]
    CI["WasmVOWL CI on master: lint, type-check, test and build in modern/,<br/>plus root build-surface guards, ../WasmVOWL/.github/workflows/ci.yml:8-12, :22-45, :47-56"]
    SNAP["the committed snapshot, generated 2026-12-20 (estate-health.json:3),<br/>reads WasmVOWL CI green at head 53b8446, estate-health.json:542 and :548,<br/>and counts no repository exempt, estate-health.json:14"]
    ROW --> RULE --> CI
    RULE -.-> SNAP
    AREAS["VF-03.1 also called loom and ontomark-obsidian arealess:<br/>both have areas since 2026-11-23, see LM-01, OO-01 and ES-11.5"]
    ROW -.- AREAS
```

- **What it shows:** successor to VF-03.1 and ES-90.3. WasmVOWL is no longer a frozen shell: it runs CI on master (wasmvowl 2bb54b3) and the roster has dropped its exemption, and the committed snapshot of 2026-12-20 reports its real verdict, green.
- **Why it is this way:** WasmVOWL PR #2 added the workflow and PR #3 moved the demo onto NggExplorer through ontomark-graph 0.4.0 (ES-11.3); VisionFlow PR #44 then removed the exemption.
