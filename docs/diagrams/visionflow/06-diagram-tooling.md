---
id: VF-06
title: Diagram tooling — the report render gate and this tree's own generator, both rendering with Pele
area: visionflow
governing:
  - docs/BASELINE-visionflow.md
adrs: [ADR-2004, ADR-2020]
sources:
  - scripts/capture-diagram-source-snapshot.cjs
  - scripts/check-diagram-render-sources.py
  - tests/gates/diagram-index.test.cjs
  - tests/gates/run-all.sh
  - .github/workflows/diagram-render.yml
  - .github/workflows/diagram-index.yml
  - .github/workflows/deploy.yml
  - scripts/diagram-render/render.mjs
  - scripts/diagram-render/lib/preprocess.mjs
  - scripts/diagram-render/package.json
  - scripts/lib/pele-static.cjs
  - scripts/vendor/pele/VERSION
  - scripts/vendor/pele/pele.js
  - scripts/check-diagram-text.js
  - scripts/check-cdp-sidecar.mjs
  - scripts/diagram-index-gen.cjs
  - scripts/validate-mermaid-diagrams.sh
  - scripts/generate-diagram-art.sh
  - docs/diagrams/README.md
  - docs/diagrams/citation-allowlist.json
  - docs/diagrams/VERIFICATION.md
  - docs/adr/ADR-2004-diagram-baseline-vendored-render-gate.md
  - docs/adr/ADR-2020-pele-renders-every-estate-diagram.md
  - scripts/lib/jev.cjs
  - scripts/lib/jev-questions.cjs
  - docs/jev-option.md
  - docs/BASELINE-visionflow.md
  - docs/site-verification.md
  - scripts/diagram-register-gen.cjs
  - scripts/lib/diagram-convention.cjs
  - scripts/lib/diagram-repo-roots.cjs
  - tests/gates/diagram-register.test.cjs
verified_commit: b192b4d170df1405b4a8b96c80dc0786ef125f0c
---

## VF-06.1 Two diagram pipelines, one repository — what each owns

> **Superseded** by VF-06.16 at dae9ac0 (frozen at 3ae784e).

```mermaid
flowchart TB
    classDef pipeA fill:#e4ecf8,stroke:#33559a,color:#222
    classDef pipeB fill:#e0f2e4,stroke:#2f7a45,color:#222
    classDef orphan fill:#f0f0f0,stroke:#888,color:#222

    subgraph A["Pipeline A — report render gate (RES-b)"]
        direction TB
        AS["presentation/report/diagrams/*.mmd<br/>ten dark-theme authored sources"]:::pipeA
        APRE["preprocess.mjs — strip theme directive<br/>and dark palette<br/>preprocess.mjs:19"]:::pipeA
        AREN["render.mjs — vendored Pele, sha256-checked, in-process,<br/>no browser; output flattened to static SVG with a baked<br/>white background and text fill<br/>render.mjs:31-61"]:::pipeA
        ABASE["presentation/report/diagrams/rendered/*.svg<br/>COMMITTED baseline — the authority"]:::pipeA
        ACHK["check-diagram-text.js — browserless<br/>visibility and label probe<br/>check-diagram-text.js:160"]:::pipeA
        ADIFF["check-diagram-text.js --diff —<br/>visible-word set comparison<br/>check-diagram-text.js:123"]:::pipeA
        AS --> APRE --> AREN --> ABASE
        ABASE --> ACHK
        AREN -.->|"secondary drift check only"| ADIFF
        ABASE --> ADIFF
    end

    subgraph B["Pipeline B — this diagrams-as-code tree"]
        direction TB
        BS["docs/diagrams/AREA/NN-*.md<br/>frontmatter plus fenced mermaid blocks"]:::pipeB
        BGEN["diagram-index-gen.cjs main IIFE — walk, parse,<br/>validate, optionally render and index<br/>diagram-index-gen.cjs:871"]:::pipeB
        BALLOW["citation-allowlist.json — loadAllowlist waives the revision<br/>requirement for one named citation, never the line checks<br/>loadAllowlist diagram-index-gen.cjs:420"]:::pipeB
        BVER["a whole-tree --cite-check run writes VERIFICATION.md — verified,<br/>unverified, unresolvable and allowlisted counts, plus a<br/>declared-revisions anchor; an --only run never does<br/>writeVerificationReport diagram-index-gen.cjs:485<br/>guard diagram-index-gen.cjs:913"]:::pipeB
        BCHKV["--check-verification (hosted CI) — refuses a VERIFICATION.md<br/>written against revisions the tree no longer declares<br/>diagram-index-gen.cjs:919"]:::pipeB
        BREND["docs/diagrams/rendered/ via the same Pele build,<br/>widths measured on its layout, gitignored and regenerable<br/>renderOne diagram-index-gen.cjs:721, renderAll diagram-index-gen.cjs:733"]:::pipeB
        BIDX["docs/diagrams/README.md index block<br/>plus COVERAGE.md inverted indexes<br/>writeIndexes at diagram-index-gen.cjs:757, COVERAGE.md written diagram-index-gen.cjs:826"]:::pipeB
        BS --> BGEN
        BGEN -->|"--cite-check"| BALLOW --> BVER
        BVER -.->|"CI freshness gate"| BCHKV
        BGEN -->|"--render"| BREND
        BGEN -->|"no --check, no --only"| BIDX
    end

    WA["diagram-render.yml — PR-triggered on<br/>presentation/report/diagrams/** and the vendored Pele<br/>diagram-render.yml:17-24"] --> A
    WB["diagram-index.yml — push and PR on<br/>docs/diagrams/**, the generator and the Pele files<br/>diagram-index.yml:3-20"] --> B
    WD["deploy.yml — BLOCKING publication gate runs<br/>the browser-free baseline probe only<br/>deploy.yml:128"] --> ACHK

    subgraph O["Neither pipeline — unwired scripts"]
        OV["validate-mermaid-diagrams.sh<br/>hardcoded to a file in ANOTHER repo<br/>validate-mermaid-diagrams.sh:7"]:::orphan
        OG["generate-diagram-art.sh<br/>Gemini image generation, needs an API key<br/>generate-diagram-art.sh:5"]:::orphan
    end

    NOTE1["INVARIANT: the COMMITTED baseline is the authority, not a CI render.<br/>A green build never depends on a browser matching byte for byte<br/>ADR-2004-diagram-baseline-vendored-render-gate.md:30, kept by docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:41-42"]
    NOTE2["INVARIANT: this very file is held to pipeline B — the tooling block lists the check,<br/>render, cite-check and strict-citations runs every topic must pass<br/>docs/diagrams/README.md:98-102"]
    PELE["scripts/lib/pele-static.cjs — the one shared renderer: loadPele checks the vendored<br/>pele.js against the sha256 in VERSION before import, renderStatic flattens every CSS variable<br/>pele-static.cjs:26-32 and pele-static.cjs:55"]:::pipeA
    AREN --> PELE
    BREND --> PELE
    NOTE3["INVARIANT: both pipelines now render with the same pinned Pele 1.12.0 (ADR-2020) and share<br/>pele-static.cjs, so a diagram that parses in one parses in the other; they share no other code<br/>scripts/vendor/pele/VERSION:1 and docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:30-35"]
    NOTE4["ADR-2020 is now accepted, complete and live: its 2026-10-31 close-out records pin agreement on seven surfaces,<br/>with a boundary of local source and run evidence only — no hosted workflow and no running-image inspection<br/>docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:6-7 and docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:87<br/>DRIFT: its Consequences still say follow-ons are tracked by implementation_status partial<br/>docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:54-56"]
    NOTE5["DRIFT: the generator renders with Pele but the tooling block of docs/diagrams/README.md still reads parse every block with mmdc<br/>docs/diagrams/README.md:99"]
```

## VF-06.2 diagram-render.yml — two stages, baseline first, no browser
```mermaid
sequenceDiagram
    autonumber
    participant GH as "diagram-render.yml job render-gate"
    participant CHK as "check-diagram-text.js"
    participant REN as "render.mjs"

    Note over GH: triggers only on presentation/report/diagrams/**, scripts/diagram-render/**,<br/>scripts/vendor/pele/**, pele-static.cjs, check-diagram-text.js and this workflow<br/>diagram-render.yml:16-25

    rect rgb(228, 240, 232)
    Note over GH,CHK: STAGE 1 — the AUTHORITATIVE guard. No browser, fully deterministic
    GH->>CHK: node check-diagram-text.js presentation/report/diagrams/rendered<br/>diagram-render.yml:42-43
    CHK-->>GH: exit 1 unless every committed SVG has visible text and its key labels
    end

    rect rgb(250, 244, 228)
    Note over GH,REN: STAGE 2 — re-render from source with the vendored Pele, then diff. Secondary, not truth
    GH->>GH: copy the committed baseline aside into RUNNER_TEMP/baseline<br/>diagram-render.yml:50-51
    GH->>REN: node render.mjs, in-process, no Chrome to provision<br/>diagram-render.yml:52
    REN-->>GH: rendered/*.svg overwritten in place
    GH->>CHK: re-run the visibility probe on the fresh output<br/>diagram-render.yml:53
    GH->>CHK: --diff RUNNER_TEMP/baseline against rendered<br/>diagram-render.yml:54
    CHK-->>GH: exit 1 on any visible-word drift — this is what catches an<br/>edited .mmd whose baseline was never regenerated
    GH->>GH: git diff --stat over rendered/ is INFORMATIONAL only<br/>diagram-render.yml:55-56
    end

    Note over GH: INVARIANT: the stage that installed pinned mermaid-cli and puppeteer and resolved a Chrome binary<br/>is gone: the job's only setup is checkout and Node 22, so it runs on a plain hosted runner<br/>diagram-render.yml:34-39
    Note over GH: INVARIANT: the committed baseline was re-rendered with Pele in the same change that replaced the engine,<br/>and ADR-2020 records that its text-diff against the previous Mermaid baseline reported identical visible words for all ten diagrams<br/>docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:41-42 and docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:59-62
```

## VF-06.3 render.mjs — how Pele is obtained and verified
```mermaid
flowchart TB
    classDef ci fill:#e4ecf8,stroke:#33559a,color:#222
    classDef fail fill:#ffe0e0,stroke:#aa3333,color:#222

    START["main — list the .mmd sources, create rendered/<br/>render.mjs:31-34"]:::ci --> LOAD["peleStatic.loadPele — import the vendored build<br/>render.mjs:35"]:::ci
    LOAD --> PIN["read the sha256 line from scripts/vendor/pele/VERSION<br/>pele-static.cjs:29"]:::ci
    PIN --> NOPIN["VERSION carries no sha256 line — throw<br/>pele-static.cjs:30"]:::fail
    PIN --> HASH["hash pele.js and compare<br/>pele-static.cjs:31"]:::ci
    HASH --> MISMATCH["vendored pele.js sha256 does not match VERSION — throw<br/>pele-static.cjs:32"]:::fail
    HASH --> IMPORT["import the file by URL, once per process<br/>pele-static.cjs:26"]:::ci
    IMPORT --> RENDER["renderStatic with responsive false and autoDirection false<br/>so a width belongs to the diagram, not a viewport<br/>pele-static.cjs:21 and pele-static.cjs:55"]:::ci

    NOTE["INVARIANT: no CDN, no npm renderer, no browser and no CDP client. The engine is the committed pele.js,<br/>pinned by npm integrity and sha256 in VERSION; npm pele 1.0.0 is an unrelated 2020 package and is never accepted<br/>scripts/vendor/pele/VERSION:3-5 and docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:32-35"]
    NOTE2["DRIFT: scripts/check-cdp-sidecar.mjs and docs/site-verification.md still describe a raw CDP connection to the shared browser sidecar<br/>for site checks, which is now unrelated to diagram rendering and is not touched by ADR-2020<br/>scripts/check-cdp-sidecar.mjs:14-16"]
```

## VF-06.4 render.mjs — static flatten, baked background and baked text fill
```mermaid
sequenceDiagram
    autonumber
    participant N as "render.mjs in node"
    participant P as "preprocess.mjs"
    participant S as "pele-static.cjs"
    participant FS as "presentation/report/diagrams/rendered/"

    loop each .mmd in sorted order
        N->>P: preprocessSource on the raw source<br/>render.mjs:40
        P-->>N: light-theme-safe definition
        N->>S: renderStatic with a white background and a per-diagram id prefix<br/>render.mjs:42-45
        S->>S: pele.render with the gate options, then flatten<br/>pele-static.cjs:56-57
        S->>S: replace each var of a Pele custom property by the default Pele declares for it,<br/>inside tag markup only so diagram text reading var is left alone<br/>pele-static.cjs:40-41
        S->>S: resolve the root-local aliases over four passes, throw if any variable survives<br/>pele-static.cjs:42-49
        S->>S: insert a full-size white rect as the FIRST child —<br/>the transparent-background trap that let dark text vanish<br/>pele-static.cjs:50
        S-->>N: svg, width, height and diagram type
        N->>N: give every text element without a fill the print fill 1f1f1f<br/>render.mjs:24-29
        N->>FS: write rendered NAME.svg with an XML prolog<br/>render.mjs:48
    end

    alt any diagram threw
        N-->>N: log FAILED per file with the Pele code, line and snippet, then exit 1<br/>render.mjs:51-59
    else all rendered
        N-->>N: report the number of diagrams rendered<br/>render.mjs:60
    end

    Note over N,FS: INVARIANT: the fill is BAKED into the file so the standalone checker reads the visible colour<br/>with no browser and no stylesheet, as the earlier gate did with browser-computed colours<br/>render.mjs:3-9
    Note over S: DIVERGENCE: the earlier text said TOP-LEVEL htmlLabels false forced SVG text nodes and measured<br/>visible counts in a page. Neither step exists now, so visible-text evidence rests on the baked fill and check-diagram-text.js<br/>render.mjs:26-29
```

## VF-06.5 preprocess.mjs — dark-to-light transform and label-word extraction
```mermaid
flowchart TB
    classDef strip fill:#ffe0e0,stroke:#aa3333,color:#222
    classDef keep fill:#e0f2e4,stroke:#2f7a45,color:#222

    RAW["raw .mmd authored for a DARK mermaid theme: a leading<br/>init directive plus hardcoded style, linkStyle and classDef<br/>lines with near-white text<br/>preprocess.mjs:3"]

    RAW --> T1["drop every full-line init directive —<br/>they force theme dark and dark themeVariables<br/>preprocess.mjs:22"]:::strip
    T1 --> T2["drop every style, linkStyle and classDef line —<br/>the hardcoded dark palette overrides<br/>preprocess.mjs:24"]:::strip
    T2 --> T3["drop b and i emphasis tags: the non-HTML label<br/>renderer would print them verbatim<br/>preprocess.mjs:26"]:::strip
    T3 --> T4["keep the line-break tag — mermaid splits on it<br/>preprocess.mjs:16"]:::keep
    T4 --> T5["collapse runs of three or more newlines the strips left, then trim<br/>preprocess.mjs:28"]
    T5 --> OUT["definition rendered by Pele, whose default text colour is the<br/>dark print-safe 1f1f1f the flatten step bakes in"]:::keep

    RAW --> W1["extractLabelWords reads the ORIGINAL source, not the transform<br/>preprocess.mjs:38"]
    W1 --> W2["fragments: every quoted string and every bracketed label<br/>preprocess.mjs:40"]
    W2 --> W3["strip markup and entities, keep letters only<br/>preprocess.mjs:54"]
    W3 --> W4["keep words of four or more characters that are not in the stop set<br/>preprocess.mjs:57"]
    W4 --> W5["word level, not phrase level, so it survives mermaid wrapping<br/>one label across several tspan lines<br/>preprocess.mjs:35"]:::keep
    W5 --> CONS["consumed by check-diagram-text.js as the required-label set<br/>check-diagram-text.js:25"]

    NOTE["DIVERGENCE: the transform is lossy by design — a diagram whose meaning<br/>depended on a classDef colour loses it. The gate certifies text visibility<br/>and label presence, never that a diagram is semantically correct<br/>ADR-2004-diagram-baseline-vendored-render-gate.md:110"]
```

## VF-06.6 check-diagram-text.js — what counts as invisible
```mermaid
flowchart TB
    classDef bad fill:#ffe0e0,stroke:#aa3333,color:#222
    classDef ok fill:#e0f2e4,stroke:#2f7a45,color:#222

    IN["runCheck over a render directory, defaulting to<br/>presentation/report/diagrams/rendered<br/>check-diagram-text.js:160"] --> E0{"directory exists<br/>and holds any .svg?"}
    E0 -->|no| F0["render directory not found, or no rendered SVGs — exit 1<br/>check-diagram-text.js:166"]:::bad
    E0 -->|yes| WALK["extractTextNodes walks every text element, resolving fill<br/>from tspan, then text, then the style default, then black<br/>check-diagram-text.js:100"]

    WALK --> J{"isInvisibleFill<br/>check-diagram-text.js:46"}
    J -->|"fill-opacity below 0.1"| INV["invisible"]:::bad
    J -->|"none, transparent, white or #fff"| INV
    J -->|"rgb with alpha below 0.1"| INV
    J -->|"r, g and b all at least 240 — hex or rgb"| INV
    J -->|"a named colour other than white"| VIS["visible — named colours are trusted<br/>check-diagram-text.js:69"]:::ok
    J -->|"anything else"| VIS

    VIS --> P1{"at least one visible node?"}
    INV --> P2["any invisible node is a problem, with up to four samples<br/>printed as text equals fill<br/>check-diagram-text.js:179"]:::bad
    P1 -->|no| P3["no visible text nodes<br/>check-diagram-text.js:178"]:::bad

    P1 -->|yes| L1{"matching .mmd source exists?"}
    L1 -->|no| L2["no matching .mmd source is a problem, so an orphan<br/>SVG in rendered/ fails the gate<br/>check-diagram-text.js:196"]:::bad
    L1 -->|yes| L3["extractLabelWords over the raw source, then a substring<br/>search in the lower-cased VISIBLE text only<br/>check-diagram-text.js:189"]
    L3 --> L4{"every wanted word found?"}
    L4 -->|no| L5["missing label words in visible text, first eight listed<br/>check-diagram-text.js:192"]:::bad
    L4 -->|yes| PASS["ok NAME with the visible-node count and label tally<br/>check-diagram-text.js:203"]:::ok

    P2 --> AGG
    P3 --> AGG
    L2 --> AGG
    L5 --> AGG["failures counted, one exit 1 after every file is judged<br/>check-diagram-text.js:208"]:::bad

    NOTE["INVARIANT: pure node built-ins — no browser, no npm dependency — so<br/>this probe runs anywhere, including as a blocking step at deploy.yml:115<br/>check-diagram-text.js:16"]
```

## VF-06.7 check-diagram-text.js --diff — word-set drift against the baseline
```mermaid
sequenceDiagram
    autonumber
    participant CI as "diagram-render.yml stage 3"
    participant D as "runDiff over baseline and candidate<br/>check-diagram-text.js:123"
    participant BL as "RUNNER_TEMP/baseline — the committed SVGs"
    participant CA as "rendered/ — freshly re-rendered SVGs"

    CI->>D: --diff with exactly three argv entries, else usage exit 2<br/>check-diagram-text.js:216
    D->>BL: list the SVGs
    D->>CA: list the SVGs
    loop union of both lists, sorted
        alt present in candidate, absent from baseline
            D-->>CI: DRIFT — an SVG appeared with no committed twin<br/>check-diagram-text.js:137
        else present in baseline, absent from candidate
            D-->>CI: DRIFT — a committed SVG no longer renders<br/>check-diagram-text.js:138
        else present in both
            D->>D: reduce each file to a SET of lower-cased visible words,<br/>splitting on every non-alphanumeric run<br/>check-diagram-text.js:127
            D->>D: removed is baseline minus candidate, added is the converse<br/>check-diagram-text.js:141
            alt either set is non-empty
                D-->>CI: DRIFT with up to eight removed and eight added words
            else identical
                D-->>CI: ok NAME, visible words match baseline<br/>check-diagram-text.js:149
            end
        end
    end
    D-->>CI: exit 1 if any file drifted<br/>check-diagram-text.js:154

    Note over D: INVARIANT: word level, not phrase level and not byte level. Invariant to<br/>the sub-pixel font metrics that make one Chrome wrap a label across a<br/>different number of tspan lines, and to SVG element ordering<br/>check-diagram-text.js:118
    Note over CI,CA: What it still catches: a label added, removed or changed because the<br/>committed baseline went stale against an edited .mmd. That forgotten-regen<br/>failure is the cost ADR-2004 accepts for the design
```

## VF-06.8 diagram-index-gen.cjs — walk, parse, validate, then say which repositories were reachable
```mermaid
sequenceDiagram
    participant CLI as main IIFE<br/>diagram-index-gen.cjs:1039
    participant W as walk<br/>diagram-index-gen.cjs:171
    participant P as parseTopic<br/>diagram-index-gen.cjs:256
    participant F as parseFrontmatter<br/>diagram-index-gen.cjs:201
    participant DR as declaredRepositories<br/>diagram-index-gen.cjs:423
    participant L as createRepoLocator<br/>diagram-repo-roots.cjs:75
    CLI->>W: traverse topics excluding generated and archived trees
    loop each topic
        CLI->>P: parse topic, collect errors<br/>diagram-index-gen.cjs:1045
        P->>F: parse flat metadata and lists
        F-->>P: frontmatter and body
        P->>P: check metadata, source paths, headings and diagram structure
        P-->>CLI: topic and diagrams
    end
    CLI->>CLI: reject duplicate topic and diagram identifiers<br/>diagram-index-gen.cjs:1049
    CLI->>DR: unless --no-source-paths, list every sibling repository the topics reach<br/>diagram-index-gen.cjs:1059
    DR->>L: sibling name to directory, first match wins: DIAGRAM_REPO_ROOTS pairs, DIAGRAM_REPO_ROOT, sibling layout, then /projects<br/>diagram-repo-roots.cjs:92-94
    L-->>DR: directory, how it was found, and an alias such as project to AR-AI-Knowledge-Graph<br/>diagram-repo-roots.cjs:42-45
    DR-->>CLI: each repository present or absent, with the topics that need it
    CLI->>CLI: print the repositories line, one row per repository, ABSENT rows naming the topic count<br/>diagram-index-gen.cjs:446-452
    Note over L: a DIAGRAM_REPO_ROOTS pair is final: if its path is missing the repository is reported absent and is never searched for elsewhere<br/>diagram-repo-roots.cjs:101-102
    Note over CLI,P: Source paths may be skipped by hosted structural checks.<br/>Structure does not attest behaviour, clean source or activation.
    Note over P: the area list includes stratum and estate, stratum is a narrative area, and REGISTER.md is skipped as a non-topic file<br/>diagram-index-gen.cjs:119, diagram-index-gen.cjs:125, diagram-index-gen.cjs:129
```

## VF-06.9 Citation refusal, the allowlist waiver, and structural failures
```mermaid
flowchart TB
    I["Topic input"] --> P["Structural parse and duplicate checks<br/>diagram-index-gen.cjs:256"]
    P --> ERR["Accumulated errors"]
    I --> C["Citation and symbol diagnostics<br/>citeCheck diagram-index-gen.cjs:644<br/>symbolCheck diagram-index-gen.cjs:782"]
    C --> WAIVE{"allowMatch against<br/>citation-allowlist.json?<br/>diagram-index-gen.cjs:541"}
    WAIVE -->|yes| NOTE["counted allowlisted, printed with its reason;<br/>never folded into verified or into warnings<br/>diagram-index-gen.cjs:662"]
    WAIVE -->|no| STRICT{"strict-citations?"}
    STRICT -->|yes| ERR
    STRICT -->|no| WARN["Advisory warnings remain visible,<br/>per-citation reason tracked: unverified,<br/>unresolvable or allowlisted<br/>diagram-index-gen.cjs:556"]
    C --> VER["a whole-tree --cite-check run writes VERIFICATION.md whatever the verdict, strict or not, unless a declared repository is absent:<br/>then it prints VERIFICATION.md not written and names the absent repositories, and only --partial-verification<br/>records it, marked as a partial record; an --only run leaves the file untouched<br/>diagram-index-gen.cjs:637 and diagram-index-gen.cjs:1089-1093"]
    I --> R["Optional render and width checks<br/>diagram-index-gen.cjs:1126-1129"]
    R --> ERR
    ERR --> FAIL["Exit 1 when errors exist<br/>diagram-index-gen.cjs:1132-1135"]
    MODE["Strict citations reject no-source-paths<br/>diagram-index-gen.cjs:162"] --> STRICT
    LIMIT["A strict pass establishes citation hygiene;<br/>semantic and deployment evidence remain separate.<br/>An allowlist entry that matches nothing is stale<br/>and fails the run rather than broadening silently<br/>diagram-index-gen.cjs:764"]
    WARN --> LIMIT
    NOTE --> LIMIT
```

## VF-06.10 Citation resolution: dual paths, allowlist exemptions, inference limits
```mermaid
flowchart TB
    A["Mermaid source"] --> SCAN["Dotted path plus line/range scan<br/>CITE_RE diagram-index-gen.cjs:368"]
    SCAN --> MATCH["Exact sources: entry wins; otherwise the unique<br/>suffix match; zero or >1 hits is unresolvable/ambiguous<br/>diagram-index-gen.cjs:673-679"]
    MATCH --> EXIST["existsForTopic — the located checkout first (LOCATOR.physical), else<br/>git cat-file -e &lt;sha&gt;:&lt;path&gt; at the topic's declared revision<br/>for that repo, or at any frozen panel's revision when the path is in<br/>the topic's own repository<br/>diagram-index-gen.cjs:234-241, existsAtRevision diagram-index-gen.cjs:243-254"]
    MATCH --> LOC["the repository directory comes from the locator, so a repository found under /projects<br/>is read with git -C there; one found nowhere is ABSENT, and each citation into it<br/>falls through to unresolvable<br/>diagram-index-gen.cjs:414-418 and diagram-index-gen.cjs:502"]
    EXIST --> FROZ["the frozen revisions are collected from the panel banners<br/>after the panels are extracted, so a frozen panel may keep<br/>a source the topic's revision has since deleted<br/>diagram-index-gen.cjs:347, diagram-index-gen.cjs:355"]
    MATCH --> MODE["revisionLines chooses source bytes<br/>diagram-index-gen.cjs:483"]
    MODE --> PIN["declared revision: git show &lt;sha&gt;:&lt;path&gt;<br/>— 'verified at revision'<br/>diagram-index-gen.cjs:497"]
    MODE --> WT["no repo mapping, no sha for repo, or a failed<br/>git show — falls back to the located working tree,<br/>each reason tracked separately<br/>— 'unverified (working-tree fallback)'<br/>diagram-index-gen.cjs:477-482 and diagram-index-gen.cjs:502"]
    MODE --> WTFLAG["--worktree-citations: current working tree only,<br/>by explicit flag, not fallback"]
    PIN --> READ["Check line bounds and anchors<br/>diagram-index-gen.cjs:704"]
    WT --> WAIVE{"allowMatch in citation-allowlist.json?<br/>diagram-index-gen.cjs:541"}
    WAIVE -->|yes| ALLOWED["counted allowlisted, never verified;<br/>line checks still run against it<br/>diagram-index-gen.cjs:662-669"]
    WAIVE -->|no| UNVER["counted unverified, reason recorded<br/>diagram-index-gen.cjs:697"]
    ALLOWED --> READ
    UNVER --> READ
    WTFLAG --> READ
    A --> BARE["Bare-line context from explicit citations and participant bindings<br/>diagram-index-gen.cjs:753-755"]
    BARE --> READ
    A --> SYMBOL["Function-labelled participant checked against a unique definition<br/>symbolCheck diagram-index-gen.cjs:782"]
    READ --> DIAG["Diagnostic: ambiguous, missing, unreadable, out of bounds or empty anchor"]
    SYMBOL --> DIAG
    DIAG --> EXIT["Strict mode adds diagnostics to errors<br/>diagram-index-gen.cjs:1097"]
    LIMIT["Context inference and brace counting are heuristics.<br/>A real source line can still support the wrong claim.<br/>An allowlist waiver is of the revision requirement<br/>alone, never of whether the cited line is right."] --> EXIT
```

## VF-06.11 Render invocation and width boundary
```mermaid
sequenceDiagram
    participant G as renderAll<br/>diagram-index-gen.cjs:848
    participant R as renderOne<br/>diagram-index-gen.cjs:836
    participant M as Pele via renderStatic
    participant O as rendered topic directory
    G->>G: load Pele once, then walk every block in order
    G->>R: render current block
    R->>O: write exact Mermaid input
    R->>M: renderStatic of the block source
    alt Pele throws
        M-->>R: PeleError with code, line and snippet
        R-->>G: diagnostic naming the topic, diagram and md line
    else successful render
        M-->>R: flattened SVG and its width
        R->>O: write the SVG
        R->>R: reject a width above 4500px, with advice to wrap Notes or split<br/>diagram-index-gen.cjs:845
    end
    R-->>G: success or diagnostic
    Note over G,O: Exact-source comparison and execution logs are distinct evidence.<br/>A cached SVG by itself is not proof of a fresh successful render.
    Note over G,M: TENSION: widths come from Pele's own Node text-width table and are not comparable with the earlier mmdc numbers,<br/>so a block that passed the old 4500px ceiling may fail now. The refresh found 17 corpus blocks over the ceiling and 4 with a bare semicolon<br/>diagram-index-gen.cjs:830-834 and docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:62-65
```

## VF-06.12 diagram-index.yml — six steps, and what a hosted runner cannot see

> **Superseded** by ET-16.6 at 2b912db (frozen at b192b4d170df).

```mermaid
sequenceDiagram
    autonumber
    participant CI as "diagram-index.yml job index"
    participant G as writeIndexes<br/>diagram-index-gen.cjs:872
    participant T as "tests/gates/diagram-index.test.cjs"
    participant RM as "docs/diagrams/README.md"
    participant CV as "docs/diagrams/COVERAGE.md"

    Note over CI: "push to main and pull_request, path-filtered to docs/diagrams/**,<br/>the generator, the repair-convention lib, both gate tests and the workflow itself<br/>diagram-index.yml:3-24"

    rect rgb(232, 238, 250)
    Note over CI,G: "STEP 1 — structural check, sibling paths tolerated"
    CI->>G: "diagram-index-gen.cjs docs/diagrams --check --no-source-paths<br/>diagram-index.yml:59-60"
    Note over G: "frontmatter shape, unique ids, heading and block structure,<br/>prose limits. sources: path existence is WAIVED"
    end

    rect rgb(228, 240, 232)
    Note over CI,T: "STEP 2 — prove the gate can still fail"
    CI->>T: "node tests/gates/diagram-index.test.cjs<br/>diagram-index.yml:62-63"
    T->>T: "three fixture topics carrying the SAME ADR number in three areas<br/>diagram-index.test.cjs:10"
    T-->>CI: "coverage must key them visionflow:ADR-2002, agentbox:ADR-2002,<br/>estate-unresolved:ADR-2002 and must NOT collapse them<br/>diagram-index.test.cjs:19"
    T->>T: "a past-EOF citation: advisory under --cite-check,<br/>exit 1 under --strict-citations<br/>diagram-index.test.cjs:29"
    T-->>CI: "--strict-citations with --no-source-paths is refused with exit 2,<br/>never silently downgraded — diagram-index.test.cjs:30"
    T->>T: "declared-revision mode reads git show at the stamped sha,<br/>so a drifted working tree passes and --worktree-citations fails<br/>diagram-index.test.cjs:51 and diagram-index.test.cjs:52"
    T->>T: "a frozen panel may cite a source deleted at the topic's revision,<br/>but the same citation in a live panel still fails strict mode<br/>diagram-index.test.cjs:63 and diagram-index.test.cjs:65"
    T->>T: "the citation allowlist: an unverifiable citation not named in it<br/>still fails strict mode — naming it waives only that one citation,<br/>counted apart as allowlisted<br/>diagram-index.test.cjs:67"
    T-->>CI: "a waiver that matches nothing fails the run rather than<br/>broadening silently<br/>diagram-index.test.cjs:108"
    T->>T: "the repository locator: the sibling layout wins when present, /projects with the VisionClaw alias<br/>is the fallback, DIAGRAM_REPO_ROOT replaces that fallback, a DIAGRAM_REPO_ROOTS pair is final<br/>and a mistyped name is refused<br/>diagram-index.test.cjs:246-260"
    T-->>CI: "a run missing a repository must not rewrite VERIFICATION.md and must name the absent repository, <br/>a partial record is written only on request and --check-verification refuses it<br/>diagram-index.test.cjs:320-330"
    end

    rect rgb(240, 236, 250)
    Note over CI,T: "STEP 2a — the repair convention can still fail"
    CI->>T: "node tests/gates/diagram-convention.test.cjs: successor-only repairs,<br/>the resolved-marker ratchet, panel aliases and the size cap<br/>diagram-index.yml:65-67"
    end

    rect rgb(232, 245, 245)
    Note over CI,G: "STEP 2b — every block must parse and stay under 4500px"
    CI->>G: "diagram-index-gen.cjs docs/diagrams --check --no-source-paths --render<br/>diagram-index.yml:69-73"
    Note over G: "Pele renders in-process, so the hosted runner needs neither a browser nor a sibling checkout.<br/>A diagram that does not parse cannot reach main — the corpus render gate had never run hosted before this step"
    end

    rect rgb(245, 232, 250)
    Note over CI,CV: "STEP 3 — the local strict-citations run must be fresh"
    CI->>CV: "diagram-index-gen.cjs docs/diagrams --check --no-source-paths<br/>--check-verification<br/>diagram-index.yml:76-81"
    Note over CV: "recomputes declaredRevisions from frontmatter alone (no source<br/>access) and refuses VERIFICATION.md if it is a partial record (a run that could not reach<br/>every repository, diagram-index-gen.cjs:1110-1112) or if its declared-revisions<br/>anchor no longer matches — also checks citation-allowlist.json<br/>is well formed and names real topics<br/>diagram-index-gen.cjs:1100"
    end

    rect rgb(250, 244, 228)
    Note over CI,CV: "STEP 4 — the index must already be in sync"
    CI->>CV: "copy COVERAGE.md aside, then regenerate<br/>diagram-index.yml:83-86"
    G->>RM: "emit topic tables and the regeneration command"
    G->>CV: "qualify ADR identities by repository<br/>diagram-index-gen.cjs:931"
    CI->>CI: "diff the copy against the regenerated file, and a mismatch<br/>raises a workflow error saying COVERAGE.md is stale, exit 1<br/>diagram-index.yml:87"
    end

    Note over CI,CV: "INVARIANT: sources: reach sixteen repositories at forty-one declared<br/>revisions, two of them unfetchable here (a private repo, a local-only<br/>clone), so --no-source-paths is the only runnable form on this runner.<br/>Verification stays LOCAL — this runner gates its FRESHNESS instead<br/>diagram-index.yml:40-53"
    Note over CI,CV: "DOC-DRIFT: that count is the 2026-09-21 measurement and the README repeats it<br/>docs/diagrams/README.md:177, while the declared-revisions anchor of the committed<br/>VERIFICATION.md now lists 95 entries, VERIFICATION.md:20"
```

## VF-06.13 Unwired diagram scripts — what they point at and why they are orphaned
```mermaid
flowchart TB
    classDef orphan fill:#f0f0f0,stroke:#888,color:#222
    classDef ext fill:#f2eaf6,stroke:#7a4a9a,color:#222

    subgraph V["validate-mermaid-diagrams.sh"]
        V1["DOCS_DIR is a HARDCODED absolute path into<br/>ANOTHER repository's checkout<br/>validate-mermaid-diagrams.sh:7"]:::orphan
        V2["FILE is that repo's event-flow-diagrams.md;<br/>the script exits 1 if it is absent<br/>validate-mermaid-diagrams.sh:8"]:::orphan
        V3["counts mermaid fences and asserts exactly ten<br/>validate-mermaid-diagrams.sh:31"]
        V4["greps for named participants — EventBus, GraphRepository,<br/>PhysicsService, EventStore<br/>validate-mermaid-diagrams.sh:60"]:::ext
        V5["greps for event type names and for figures such as<br/>316 nodes, 450 edges and 60 FPS<br/>validate-mermaid-diagrams.sh:136"]:::ext
        V6["exit 0 only when the fence count is exactly ten;<br/>every component and detail check is advisory<br/>validate-mermaid-diagrams.sh:154"]
        V1 --> V2 --> V3 --> V4 --> V5 --> V6
    end

    subgraph A["generate-diagram-art.sh"]
        A1["needs a Gemini API key from the environment;<br/>without one every call silently returns no image<br/>generate-diagram-art.sh:5"]:::orphan
        A2["writes into assets/generated/ at an absolute path<br/>generate-diagram-art.sh:6"]:::orphan
        A3["curl to the Google generative-language endpoint with<br/>response modalities TEXT and IMAGE<br/>generate-diagram-art.sh:16"]
        A4["inline python3 pulls the first inlineData part;<br/>failures land in a per-name debug file under /tmp<br/>generate-diagram-art.sh:30"]
        A5["five fixed prompts: evolution-line, five-substrates,<br/>judgment-broker, coordination-topology, identity-spine<br/>generate-diagram-art.sh:62"]
        A6["no exit-code contract — the loop reports per image and<br/>the script always ends by listing the directory<br/>generate-diagram-art.sh:83"]:::orphan
        A1 --> A2 --> A3 --> A4 --> A5 --> A6
    end

    V6 ~~~ A1

    N1["DOC-DRIFT: validate-mermaid-diagrams.sh asserts a diagram count<br/>and component set for a file this repository does not contain,<br/>and the model it describes — EventBus, CQRS, cache invalidation —<br/>is VisionClaw's, not the canon's. No workflow, no package script<br/>and no doc invokes it"]

    N2["DOC-DRIFT: generate-diagram-art.sh's header names<br/>gemini-2.0-flash-exp while the URL it actually calls is<br/>gemini-2.5-flash-image. Its outputs under assets/generated/<br/>are referenced by no workflow, gate or generator"]

    N3["EXTERNAL: the subjects validate-mermaid-diagrams.sh probes<br/>belong to VisionClaw — see VC-NN for the real event-flow<br/>and CQRS topology"]

    A6 ~~~ N1
    N1 ~~~ N2
    N2 ~~~ N3
```

The companion `scripts/capture-diagram-source-snapshot.cjs` runs the strict current-worktree check between two source-hash captures and refuses to publish a snapshot if the input bytes changed. Its directory entries are markers rather than recursive attestations, and it excludes RuView source reads. Semantic audit and render execution remain separate evidence. Files listed only under `governing:` are not hashed: the collector iterates `meta.sources` at `scripts/capture-diagram-source-snapshot.cjs:25`. A governing-document-only edit can therefore leave the captured source map unchanged.

## VF-06.14 check-diagram-render-sources.py — render-input byte parity, and what it refuses to claim
```mermaid
flowchart TB
    classDef parse fill:#e4ecf8,stroke:#33559a,color:#222
    classDef ok fill:#e0f2e4,stroke:#2f7a45,color:#222
    classDef fail fill:#ffe0e0,stroke:#aa3333,color:#222

    CLI["python3 scripts/check-diagram-render-sources.py ROOT [--report FILE]<br/>check-diagram-render-sources.py:9"]:::parse
    CLI --> WALK["sorted glob of every AREA/NN-*.md under the root;<br/>a file not starting with a frontmatter fence is skipped<br/>check-diagram-render-sources.py:14"]:::parse
    WALK --> SCAN["track the last '## ID.n ' heading, then capture each<br/>fenced block's body verbatim<br/>check-diagram-render-sources.py:23"]:::parse
    SCAN -->|"a mermaid block with no heading above it"| HALT["SystemExit Missing diagram heading — the walk stops,<br/>it does not warn and continue<br/>check-diagram-render-sources.py:32"]:::fail

    SCAN --> CMP["for each mermaid block compare THREE things<br/>check-diagram-render-sources.py:40"]:::parse
    CMP --> T1["render_input_matches — the committed rendered/.../ID.mmd<br/>must equal the current block bytes exactly"]:::parse
    CMP --> T2["the sibling SVG must exist and its viewBox must parse<br/>check-diagram-render-sources.py:38"]:::parse
    CMP --> T3["width must be present and at most 4500 px"]:::parse

    T1 --> VERD{"ok = all three"}
    T2 --> VERD
    T3 --> VERD
    VERD -->|no| E1["exit 1, and the printed summary names<br/>topics_needing_render<br/>check-diagram-render-sources.py:49"]:::fail
    VERD -->|"yes, and at least one record"| E0["exit 0<br/>check-diagram-render-sources.py:50"]:::ok
    VERD -->|"zero records"| E2["exit 1 — an empty run is a failure,<br/>not a vacuous pass"]:::fail

    REP["--report writes source_sha256, svg_sha256, width and the<br/>per-diagram verdict, alongside a method string that states<br/>the limit in the artefact itself<br/>check-diagram-render-sources.py:45"]:::ok
    E0 --> REP

    SIB["sibling instrument: capture-diagram-source-snapshot.cjs hashes every<br/>topic and included sources entries BEFORE and AFTER a passing strict<br/>worktree check, and refuses to publish if the bytes moved between<br/>capture-diagram-source-snapshot.cjs:48"]:::ok
    REP --- SIB

    LIM["INVARIANT: neither instrument makes a semantic claim. Byte parity<br/>between a topic block and its render input does not prove SVG provenance<br/>or that the diagram claims are true<br/>check-diagram-render-sources.py:45"]
    REP -.-> LIM

    DIV["DIVERGENCE: this checker is wired to no workflow and no npm script.<br/>It reads docs/diagrams/rendered/, which is gitignored and regenerable,<br/>so on a fresh checkout every diagram reports render_input_matches false"]:::fail
    E1 -.-> DIV
```

**Invariant (--only leaves VERIFICATION.md alone; Debt resolved at VisionFlow 54e1d02):** `--only` filters the topic set before anything else (`scripts/diagram-index-gen.cjs:1044`) and suppresses the README and COVERAGE writes (`scripts/diagram-index-gen.cjs:1137`); since 54e1d02 the cite-check block also skips `writeVerificationReport` under `--only` (`scripts/diagram-index-gen.cjs:1089`), so a per-topic `--cite-check --only` run no longer overwrites the committed VERIFICATION.md with one topic's counts and a subset declared-revisions anchor (`scripts/diagram-index-gen.cjs:571`). Only a whole-tree run writes it, and only when every declared repository is present or `--partial-verification` says otherwise (`scripts/diagram-index-gen.cjs:1091-1093`); `--check-verification` (`scripts/diagram-index-gen.cjs:1100`) judges it and always refuses a partial record (`scripts/diagram-index-gen.cjs:1110-1112`).

## VF-06.15 The opt-in Jev advisory step — a typed-decision review that never gates
```mermaid
flowchart TB
    FLAG["--jev, --jev=diagram, --jev-report PATH, --jev-max N parsed beside the other flags;<br/>VISIONFLOW_JEV enables the same from the environment, the CLI value wins<br/>scripts/diagram-index-gen.cjs:155-157 and scripts/lib/jev.cjs:51-58"]
    OFF["flag off, no endpoint, or no --cite-check:<br/>the generator prints what it printed before and exits the same<br/>scripts/lib/jev.cjs:13-15, scripts/diagram-index-gen.cjs:958-959"]
    RUN["jevCitationReview runs AFTER every deterministic check, for at most 5 requests of 24 citations by default<br/>scripts/diagram-index-gen.cjs:957-964 and scripts/diagram-index-gen.cjs:1099"]
    ASK["per request: one Noul per citation the gate resolved, the diagram line that carries it<br/>plus the cited lines, sent as a typed question set, data class public, no confidence floor<br/>scripts/diagram-index-gen.cjs:967-970"]
    OUT["a citation with p_defect 0.9 or more is printed to stderr as JEV-ADVISORY, and only for jev-* models;<br/>every answer goes to the optional JSON report; nothing reaches an index, VERIFICATION.md or verified_commit<br/>scripts/diagram-index-gen.cjs:972-984 and scripts/lib/jev-questions.cjs:83-96"]
    FLAG --> RUN --> ASK --> OUT
    FLAG -.-> OFF
    N1["INVARIANT: authority stays in code — Jev only asks and validates, writes nothing and approves nothing,<br/>and every fallback must behave exactly as before Jev existed<br/>scripts/lib/jev.cjs:7-18"]
    N2["OPEN: every item in the option is a proposed research candidate with no measured uplift;<br/>the 0.9 flag is fitted on one model family and the default confidence floor of 0.5 is unfitted<br/>docs/jev-option.md:5, scripts/lib/jev-questions.cjs:54-55 and scripts/lib/jev.cjs:41-42"]
    OUT --- N1
    ASK --- N2
```

**What it shows.** The generator can ask a typed-decision model, one question per resolved citation, whether the cited lines hold what the diagram label says, as an advisory line after all the deterministic gates have already passed or failed.
**Why it is this way.** The checks that decide the exit code, citation resolution, render and width, stay deterministic; the option adds a second opinion that can flag a claim for human review before a restamp, and cannot change a verdict (docs/jev-option.md:3-5, scripts/diagram-index-gen.cjs:946-953). Since the 2026-10-29 operator decision (VF-06-S1-02) the review is public data, not local-only, because the corpus code is not private and its 0.9 flag was fitted on the cloud model; this is LIVE NOW in the script. The library default is off. The option document still says agentbox projects `VISIONFLOW_JEV=all` into its service and shell environments (docs/jev-option.md:11, docs/jev-option.md:16), but Stratum has replaced Agentbox as the agent runtime, so that projection no longer reaches a local gate run; nothing in VisionFlow at e2ba627 records an equivalent setting for Stratum, and hosted CI still makes no call.


## Audit corrections — 2026-10-31, folded in 2026-11-02

**Drift (VF-06.1 NOTE4, corrected 2026-11-02):** the 2026-10-31 correction recorded here, that ADR-2020's close-out supersedes the old follow-on wording, is now in NOTE4 itself, at the restamped revision. The ADR's frontmatter reads `implementation_status: complete` (`docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:6`), but its Consequences bullet still says the follow-ons are tracked by `implementation_status: partial` (`docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:54-56`). That is a stale sentence inside the ADR, not a contradiction in the code. This audit does not reproduce the ADR's own test receipts (`docs/adr/ADR-2020-pele-renders-every-estate-diagram.md:85`).

**Debt (snapshot completeness):** `capture-diagram-source-snapshot.cjs:25` enumerates only `sources`, and lines 27–29 exclude RuView. The before/after equality at line 48 establishes stability only for included files and directory markers; it cannot certify the entire estate or governing-document stability. Include governing paths in a future collector repair and test a change to a governing-only file. Product tooling was not changed by this audit.

**Drift (anchors re-resolved, 2026-11-02):** restamping at `5f8b1da` moved the generator's lines by two below its prefix table, and ADR-2020's lines by two below its frontmatter, so each was re-derived from the symbol or the sentence it names. Five anchors were also weak or wrong at the earlier stamp and were repointed (the line numbers in this list are those of the 5f8b1da stamp, kept as recorded):
- VF-06.1 NOTE2 had cited a README line as proof that this file was "validated". It now cites the tooling block the topic is held to (`docs/diagrams/README.md:106-110`).
- VF-06.2's no-browser invariant now cites the job's whole setup, checkout and Node 22 (`.github/workflows/diagram-render.yml:34-39`), not the Node step alone.
- VF-06.3 NOTE2 now cites where the CDP endpoint is built (`scripts/check-cdp-sidecar.mjs:14-16`).
- VF-06.12's `writeIndexes` participant now cites the function itself (`scripts/diagram-index-gen.cjs:799` at this stamp), not a comment inside it.
- VF-06.12's hosted-runner invariant had cited the `setup-node` line. It now cites the comment block that states the decision (`.github/workflows/diagram-index.yml:40-53`).

## VF-06.16 Pipeline B at b192b4d — the repair convention, the VisionClaw register generator, the repository locator and the partial-record refusal
```mermaid
flowchart TB
    MAIN["diagram-index-gen.cjs main IIFE<br/>diagram-index-gen.cjs:1039"]
    CONV["runConvention after parse: successor-only repairs, resolved-marker ratchet,<br/>panel aliases, size warnings, from the shared lib<br/>diagram-index-gen.cjs:1058, runConvention diagram-index-gen.cjs:1002, check diagram-convention.cjs:208"]
    IDX["writeIndexes now takes the convention result for the README and COVERAGE.md blocks<br/>diagram-index-gen.cjs:872"]
    TOOL["README tooling block now says every block renders with Pele, the mmdc wording of the frozen VF-06.1 NOTE5 is gone<br/>docs/diagrams/README.md:108"]
    REG["diagram-register-gen.cjs: collects the five marker kinds from visionclaw topics into REGISTER-visionclaw.md<br/>diagram-register-gen.cjs:30-32, refuses any other area diagram-register-gen.cjs:52-54"]
    CHK["--check exits 1 when the committed register is stale<br/>diagram-register-gen.cjs:109-113, listed in the tooling block docs/diagrams/README.md:114"]
    LOC["createRepoLocator maps each sibling spelling to a checkout: DIAGRAM_REPO_ROOTS pairs, DIAGRAM_REPO_ROOT, the sibling layout, then /projects,<br/>so ../project is found as AR-AI-Knowledge-Graph<br/>diagram-repo-roots.cjs:92-94 and diagram-repo-roots.cjs:42-45"]
    PART["a whole-tree --cite-check run missing a repository no longer rewrites VERIFICATION.md, it names the absent ones;<br/>--partial-verification records a marked partial file and --check-verification always refuses it<br/>diagram-index-gen.cjs:1091-1093 and diagram-index-gen.cjs:1110-1112"]
    MAIN --> CONV --> IDX
    MAIN --> LOC --> PART
    MAIN -.-> TOOL
    REG --> CHK
    D1["DRIFT: the README layout row still says REGISTER-visionclaw.md comes from the skill's collector<br/>docs/diagrams/README.md:52, while the generator says only VisionClaw uses its format diagram-register-gen.cjs:18-21"]
    REG -.- D1
    D2["DEBT: no hosted step runs the register check; its regression test needs full history,<br/>so it is kept out of run-all.sh, diagram-register.test.cjs:10-11"]
    CHK -.- D2
```

- **What it shows:** what pipeline B gained by b192b4d, superseding the frozen VF-06.1 overview: the repair-convention pass inside the index generator, the repository locator and partial-record refusal that let the generator run in the /projects workspace, and a committed generator for the VisionClaw register, which before PR #43 had no generator in the repository (`tests/gates/diagram-register.test.cjs:4-5`).
- **Why it is this way:** PR #43 (72b18a2) committed the register generator; the convention arrived with ecbfedb; the locator and the partial-record rule arrived after e2ba627, so that a degraded local run reads as degraded rather than as a corpus defect (`scripts/diagram-index-gen.cjs:1085-1088`). The rest of VF-06.1 (pipeline A, the unwired scripts, the Pele invariants) holds at this stamp.
