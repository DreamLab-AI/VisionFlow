---
id: VF-02
title: Website build and deploy — copy-only build, asset inventory, gated Pages publication
area: visionflow
governing:
  - docs/BASELINE-visionflow.md
  - docs/site-verification.md
  - docs/PRD-website.md
adrs: [ADR-2002, ADR-2003, ADR-2004, ADR-2005]
sources:
  - website/build.sh
  - website/.gitignore
  - website/assets.manifest.json
  - website/static/index.html
  - website/static/js/main.js
  - website/static/js/mesh-webgl.js
  - website/static/js/contact.js
  - website/static/js/nostr-contact.js
  - website/static/css/styles.css
  - website/static/data/estate-health.json
  - scripts/website-assets.mjs
  - scripts/website-browser-check.mjs
  - scripts/check-cdp-sidecar.mjs
  - scripts/dream-build-check.sh
  - scripts/dream-link-check.sh
  - tests/gates/dream-evaluator-exit.test.sh
  - .github/workflows/harness-fitness-gates.yml
  - scripts/dream-meta-tags-scan.sh
  - scripts/dream-structured-data-scan.sh
  - scripts/check-diagram-text.js
  - .github/workflows/deploy.yml
  - package.json
  - playwright.config.js
  - tests/site.spec.js
  - tests/fixtures/cdp.js
  - tests/gates/run-all.sh
  - tests/gates/website-assets.test.sh
  - docs/BASELINE-visionflow.md
  - docs/site-verification.md
  - docs/PRD-website.md
  - docs/adr/ADR-2002-static-copy-only-website.md
  - docs/adr/ADR-2003-pages-artifact-deploy.md
  - docs/architecture/compatibility-matrix.md
  - ./README.md
verified_commit: e2ba627abfae72facd0bfb343a8ff80c567e9e81
---

## VF-02.1 The copy-only build — every step of website/build.sh
```mermaid
sequenceDiagram
    autonumber
    participant OP as "Operator or CI"
    participant B as "website/build.sh"
    participant FS as "website/dist/"
    participant WA as "scripts/website-assets.mjs"
    participant RC as "website/build-receipt.json"

    OP->>B: "cd website, then run ./build.sh"
    Note over B: "set -euo pipefail, then cd to the script's own dir<br/>build.sh:2"
    B->>FS: "rm -rf dist then mkdir -p dist — build.sh:17"
    B->>FS: "cp -r static/* dist/ — build.sh:21"
    B->>FS: "rm -f dist/video/the-next-shift.mp4 — the retired film stays in source only,<br/>because its subtitles describe the former runtime — build.sh:22-23"
    Note over B,FS: "INVARIANT: static/* deliberately does not glob dotfiles,<br/>and dist/.claude-flow is removed outright, so tool state<br/>never reaches the published artefact — build.sh:24-26"
    B->>FS: "echo www.visionflow.info into dist/CNAME — build.sh:29"
    B->>WA: "node ../scripts/website-assets.mjs stage — build.sh:32"
    WA-->>FS: "derived plus optional copies, staging sidecar written"
    B->>WA: "node ../scripts/website-assets.mjs verify — build.sh:35"
    WA-->>RC: "receipt written OUTSIDE dist/ so its own hash stays stable"
    B->>OP: "ls -la dist/ then the sentinel BUILD-COMPLETE bytes N — build.sh:38 and build.sh:42"
    Note over OP,B: "INVARIANT: no compile step, no bundler, no WASM — build.sh:7<br/>ADR-2002-static-copy-only-website.md:30"
```

## VF-02.2 What is in the artefact, and what compiles it — nothing
```mermaid
flowchart LR
    classDef src fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef out fill:#e6f0dc,stroke:#4a7a2a,color:#111
    classDef ext fill:#f6efd8,stroke:#8a7020,color:#111

    subgraph STATIC["website/static/ — hand-written source"]
        IDX["index.html — one page, ~123 KB, H1 AI agents, Human control — index.html:115<br/>a system map of six cards, Stratum among them — index.html:146-151<br/>main module at index.html:1359, contact module at index.html:1360<br/>one local stylesheet at index.html:27"]:::src
        CSS["css/styles.css — the sole stylesheet"]:::src
        MAIN["js/main.js — the main ES module; contact.js is the other<br/>DOMContentLoaded wiring at main.js:869"]:::src
        MESH["js/mesh-webgl.js — hand-written WebGL2 ES module<br/>initMesh returns null without WebGL2<br/>mesh-webgl.js:15"]:::src
        CONTACTF["js/contact.js — contact form mounted by index.html, js/nostr-contact.js — a 57 KB vendored minified transport,<br/>rebuilt in dreamlab-ai-website and committed here, not compiled here<br/>nostr-contact.js:1-2"]:::src
        DATA["data/estate-health.json — committed nightly snapshot<br/>estate-health.json:2 schema visionflow.estate-health/1<br/>see VF-03"]:::src
        MEDIA["img/showcase/*.webp and video/*.mp4,<br/>the retired the-next-shift.mp4 kept in source but deleted from dist — build.sh:23"]:::src
    end

    subgraph DIST["website/dist/ — the published artefact"]
        D1["dist equals static/ minus dotfiles,<br/>plus CNAME, plus staged repo images"]:::out
        D2["file_count, bytes and tree_sha256 are recorded per build<br/>in the receipt, never in a commit — website-assets.mjs:228-233"]:::out
    end

    STATIC ==>|"cp -r, no transform — build.sh:21"| DIST
    ASSETS["repo assets/diagrams, assets/generated,<br/>assets/heroes, assets/screenshots<br/>staged by the manifest, not by static/*"]:::src
    ASSETS ==>|"website-assets.mjs stage"| DIST

    FONTS["CHANGED: no external font fetch — the Google Fonts link is gone;<br/>Inter and JetBrains Mono are self-hosted under fonts/<br/>@font-face at styles.css:4 and styles.css:13, preload at index.html:26"]:::src
    IDX -.-> FONTS

    NEG["ABSENT BY DECISION: no Cargo.toml, no rs, no wasm,<br/>no bundler, no framework, no CDN CSS<br/>ADR-2002-static-copy-only-website.md:53"]
    DIST -.-> NEG
```

## VF-02.3 The asset inventory — three classes, three failure semantics
```mermaid
flowchart TB
    classDef req fill:#f7dede,stroke:#a33333,color:#111
    classDef der fill:#f9f0d5,stroke:#8a7020,color:#111
    classDef opt fill:#e4ecf8,stroke:#3a5a8a,color:#111

    M["website/assets.manifest.json<br/>manifest_version 1, site_root static, output dist<br/>assets.manifest.json:4"]

    M --> REQ["required — 22 entries<br/>assets.manifest.json:6<br/>index.html, CNAME, robots.txt, css/styles.css, two self-hosted woff2 fonts<br/>and their two OFL licences, js/main.js, js/mesh-webgl.js, js/contact.js,<br/>js/nostr-contact.js, data/estate-health.json, img/og-card.png,<br/>five showcase webp, the film poster, two mp4 — assets.manifest.json:24-36 and assets.manifest.json:84-92"]:::req
    M --> DER["derived — required destinations sourced from OUTSIDE static/<br/>assets.manifest.json:143-146 img/og-card.png<br/>from ../assets/screenshots/visionflow-final.png"]:::der
    M --> OPT["optional — four directory groups<br/>repo-diagrams, repo-generated, repo-heroes, repo-screenshots<br/>assets.manifest.json:96<br/>three carry an exclude list of retired images, agentbox-overview.png among them<br/>assets.manifest.json:104, assets.manifest.json:120 and assets.manifest.json:131,<br/>honoured by the stage filter — website-assets.mjs:156-157"]:::opt

    REQ -->|"absent or zero bytes in dist/"| F1["verify exits 1, naming the file and its 'why'<br/>website-assets.mjs:251"]:::req
    DER -->|"source file missing"| F2["stage exits 1 — a derived entry backs a REQUIRED dest<br/>website-assets.mjs:129"]:::der
    OPT -->|"source directory absent"| F3["recorded as status source-absent, exit 0<br/>website-assets.mjs:147"]:::opt

    HIST["The defect this closes: build.sh staged repo images with<br/>cp -r ... 2 dev null or true, so every optional copy could<br/>fail while the build still printed BUILD-COMPLETE<br/>website-assets.mjs:9"]
    M -.-> HIST

    LINK["data/estate-health.json is REQUIRED specifically because<br/>the estate section links it by href, so the link-integrity<br/>gate must resolve it in dist/ — assets.manifest.json:56"]:::req
    REQ -.-> LINK
    ROBOTS["robots.txt is REQUIRED since dream PR 11 (2026-10-01 night):<br/>it reaches dist/ only through the wholesale static/* copy,<br/>so without the entry a copy regression would publish<br/>the site with no crawler policy — assets.manifest.json:16"]:::req
    REQ -.-> ROBOTS
    CONTACT["js/contact.js and js/nostr-contact.js are REQUIRED since the contact form landed: the form gift-wraps the message (NIP-17)<br/>in the browser and publishes it to the DreamLab relay, nothing is stored by this site, and the vendored transport<br/>loads only on first submit — assets.manifest.json:48 and assets.manifest.json:52, contact.js:5-6, contact.js:112"]:::req
    REQ -.-> CONTACT
```

## VF-02.4 website-assets.mjs — stage, verify, and the receipt handoff
```mermaid
sequenceDiagram
    autonumber
    participant CLI as "node scripts/website-assets.mjs"
    participant MAN as "website/assets.manifest.json"
    participant D as "website/dist/"
    participant SC as "website/.staging-report.json"
    participant R as "website/build-receipt.json"

    Note over CLI: "usage guard: the only accepted commands are stage and verify<br/>website-assets.mjs:64"
    rect rgb(226,236,248)
        CLI->>MAN: "read and JSON.parse, then DIST is website plus manifest.output"
        Note over CLI,MAN: website-assets.mjs:78
    end
    alt command is stage
        CLI->>D: "dist must already exist, else exit 1 — website-assets.mjs:279"
        CLI->>D: "copy each derived entry and hash it — website-assets.mjs:136"
        CLI->>D: "copy each optional group by its include glob, minus its exclude list<br/>website-assets.mjs:156-157 and website-assets.mjs:160"
        CLI->>SC: "writeStagingSidecar(report) — website-assets.mjs:269"
    else command is verify
        CLI->>D: "assert every required dest exists and is non-empty — website-assets.mjs:178"
        CLI->>D: "walk dist/, total bytes, per-file sha256"
        Note over CLI,D: "tree_sha256 is a sha256 over the sorted 'sha256 path' lines<br/>two builds agree iff they published byte-identical trees<br/>website-assets.mjs:198"
        CLI->>SC: "readStagingSidecar() folded into the receipt — website-assets.mjs:272"
        CLI->>R: "write the receipt, outside dist/ — website-assets.mjs:243"
        alt any required asset missing
            CLI-->>CLI: "print each dest, reason and why, then exit 1 — website-assets.mjs:253"
        else all present
            CLI-->>CLI: "print ASSET-INVENTORY-OK — website-assets.mjs:261"
        end
    end
```

## VF-02.5 The build receipt — what a published page can be traced back to
```mermaid
erDiagram
    BUILD_RECEIPT {
        int receipt_version "1 — website-assets.mjs:204"
        string generated_at "ISO to seconds — website-assets.mjs:205"
        object manifest "path, sha256 of the manifest bytes, required_count, optional_count — website-assets.mjs:206-211"
        object revision "source is local git HEAD; published is GITHUB_SHA or --published-revision; workflow_run; dirty — website-assets.mjs:212-227"
        object dist "path, file_count, bytes, tree_sha256 — website-assets.mjs:228-233"
        list required_assets "dest plus bytes plus sha256 per required entry — website-assets.mjs:189"
        list missing_required "dest plus why plus reason absent or empty — website-assets.mjs:181"
        object staging "the stage-step sidecar, derived and optional outcomes — website-assets.mjs:236"
        bool ok "true when missing_required is empty — website-assets.mjs:237"
        object gates "per-gate verdict, written by the deploy workflow — deploy.yml:155"
        object published "target, revision, workflow_run, ref — deploy.yml:164"
    }
    REQUIRED_ASSET {
        string dest "dist-relative path"
        int bytes "non-zero, else the gate fails"
        string sha256 "per-file digest"
    }
    ARTEFACT {
        string placement "the receipt lives OUTSIDE dist/, at website/build-receipt.json by default, so it never becomes part of the tree it hashes — website-assets.mjs:36 and website-assets.mjs:240-241"
        string upload "uploaded as its own workflow artefact named website-build-receipt — deploy.yml:177"
    }
    BUILD_RECEIPT ||--o{ REQUIRED_ASSET : lists
    BUILD_RECEIPT ||--|| ARTEFACT : describes
```

## VF-02.6 deploy.yml — the publication gate graph

> **Superseded** by ET-16.1 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart TB
    classDef block fill:#f7dede,stroke:#a33333,color:#111
    classDef report fill:#f9f0d5,stroke:#8a7020,color:#111
    classDef ok fill:#e6f0dc,stroke:#4a7a2a,color:#111

    TRIG["push to main, or workflow_dispatch — deploy.yml:34<br/>concurrency group 'pages', cancel-in-progress false<br/>deploy.yml:44"]
    TRIG --> J1["job build on ubuntu-latest<br/>permissions contents read, pages write, id-token write<br/>deploy.yml:39"]

    J1 --> CO["actions/checkout@v4 plus setup-node 22"]
    CO --> AB["OPTIONAL checkout of DreamLab-AI/agentbox at the pinned ref<br/>continue-on-error true — deploy.yml:64"]:::report
    AB --> BUILD["run website/build.sh — deploy.yml:78"]

    BUILD --> G1["BLOCKING 1 asset inventory<br/>website-assets.mjs verify --published-revision GITHUB_SHA<br/>deploy.yml:83"]:::block
    G1 --> G2["BLOCKING 2 build output, grep BUILD-OK<br/>deploy.yml:94"]:::block
    G2 --> G3["BLOCKING 3 internal link integrity, grep LINK-INTEGRITY-OK<br/>deploy.yml:104"]:::block
    G3 --> G4["BLOCKING 4 meta tags, grep META-SCAN-OK<br/>deploy.yml:113"]:::block
    G4 --> G5["BLOCKING 5 structured data, grep SD-SCAN-OK<br/>deploy.yml:122"]:::block
    G5 --> G6["BLOCKING 6 committed diagram baseline text visibility<br/>node scripts/check-diagram-text.js — deploy.yml:129"]:::block
    G6 --> G7["REPORTED 7 self-description drift counter<br/>blocks only when the agentbox checkout landed<br/>deploy.yml:138"]:::report

    HEAD["what gates 4 and 5 now see in the head — dream PRs 12 to 16:<br/>a robots meta, index.html:9 (PR 16), og:site_name, index.html:11,<br/>og:image width and height 1280 x 720, index.html:16-17, an<br/>Organization block that carries legalName DreamLab AI Consulting<br/>Ltd, index.html:34, a second JSON-LD block typed WebSite,<br/>index.html:40-47, which links the Organization by @id (index.html:32, :46),<br/>a third typed SoftwareSourceCode for Codescape, index.html:48-59,<br/>plus og:locale en_GB, index.html:19"]
    G5 -.-> HEAD
    G7 --> REC["write gate verdicts and the published block into the receipt<br/>deploy.yml:151"]:::ok
    REC --> UPR["upload-artifact website-build-receipt — deploy.yml:176"]:::ok
    UPR --> UP["upload-pages-artifact@v3, path website/dist<br/>reached only when every blocking gate passed<br/>deploy.yml:184"]:::ok
    UP --> J2["job deploy, needs build<br/>environment github-pages, deploy-pages@v4<br/>deploy.yml:197"]:::ok

    INV["INVARIANT: no gh-pages branch push anywhere;<br/>the CNAME is emitted by build.sh into the artefact<br/>ADR-2003-pages-artifact-deploy.md:29<br/>BASELINE-visionflow.md:310"]
    J2 -.-> INV
```

## VF-02.7 Why every gate still greps a sentinel - and what the exit code now adds

> **Superseded** by ET-16.1 at 2b912db (frozen at e2ba627abfae).

```mermaid
sequenceDiagram
    autonumber
    participant W as "deploy.yml step"
    participant S as "scripts/dream-link-check.sh"
    participant SH as "bash"

    W->>S: "capture stdout of bash scripts/dream-link-check.sh, an or-true keeps set -e from aborting before the echo<br/>deploy.yml:102"
    S->>SH: "cd website/dist, or echo NO-DIST and exit 0<br/>dream-link-check.sh:43"
    Note over S: "Resolved 2026-10-12 (4159e08): the evaluators used to exit 0 even on failure.<br/>Both now print the marker AND exit 1 on failure, so the verdict holds when the<br/>script runs on its own - dream-link-check.sh:155-156, dream-build-check.sh:12-13"
    S-->>W: "stdout ends LINK-INTEGRITY-OK or LINK-INTEGRITY-FAIL<br/>since the 10-05 ACCEPT the gate also reports anchors-checked<br/>and dangling, and a dangling anchor fails it - dream-link-check.sh:149-150"
    W->>W: "grep -q for the OK sentinel, else exit 1"
    Note over W: deploy.yml:104
    alt sentinel absent
        W-->>W: "::error:: internal links or assets are missing from dist/"
    else sentinel present
        W-->>W: continue to the next gate
    end
    Note over W,S: "INVARIANT: the marker, not the exit code, is what the workflow reads - the or-true<br/>discards the code and the grep decides. Without the grep the first five gates<br/>would be decorative - ADR-2003-pages-artifact-deploy.md:85"
```

**Drift (resolved 2026-10-12, `4159e08`):** this topic recorded that the dream evaluators exit 0 on failure, so that the annexe would read a failure as a finding rather than an infrastructure fault; `scripts/dream-build-check.sh:12-13` now prints `BUILD-FAIL` and exits 1, and `scripts/dream-link-check.sh:155-156` prints `LINK-INTEGRITY-FAIL` and exits 1, while the header comment (`scripts/dream-build-check.sh:5-6`) states that the printed marker stays the verdict the deploy gate and the dream engine read (the engine side is catalogued in AB-23). `tests/gates/dream-evaluator-exit.test.sh:36-65` drives both scripts through a scratch tree and asserts marker and exit code together, and `.github/workflows/harness-fitness-gates.yml:170-171` runs it (see VF-05.7).

**Drift (ADR-2003 rationale vs the scripts):** ADR-2003 still justifies the sentinel greps by saying "the first five sentinel-based scripts exit 0 even when they fail" (`docs/adr/ADR-2003-pages-artifact-deploy.md:85`). Since `4159e08` the build and link scripts exit 1 on failure (`scripts/dream-build-check.sh:12-13`, `scripts/dream-link-check.sh:155-156`). The grep is still needed because the `|| true` discards the code (`.github/workflows/deploy.yml:92`, `.github/workflows/deploy.yml:102`), but the record's stated reason is out of date.

**Debt:** the no-`dist/` path still prints `NO-DIST` and exits 0 with no marker (`scripts/dream-link-check.sh:43`), and the exit-code test exercises only the marker paths (`tests/gates/dream-evaluator-exit.test.sh:48-65`).

## VF-02.8 The drift counter's two modes — reported vs enforced

> **Superseded** by ET-16.1 at 2b912db (frozen at e2ba627abfae).

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Attempt
    state "checkout DreamLab-AI/agentbox at the pinned ref into _agentbox" as Attempt
    Attempt --> Enforced : steps.agentbox.outcome is success
    Attempt --> Reported : checkout failed, no credentials on the runner
    state "ENFORCED — drift-counter.mjs runs and a mismatch fails the job" as Enforced
    state "REPORTED — drift-counter.mjs runs tolerantly, verdict is reported" as Reported
    Enforced --> Receipt : verdict enforced-pass
    Reported --> Receipt : warning annotation, the job continues
    state "gates.drift_counter recorded in build-receipt.json" as Receipt
    Receipt --> [*]
    note right of Attempt
      deploy.yml:59-68 — the ref is pinned to the same
      revision as the drift-counter allowlist source_pin
    end note
    note right of Reported
      deploy.yml:139 — the partial-source failure mode:
      an axis whose truth lives in a sibling repo cannot
      be evaluated without that checkout, so it is not
      allowed to block. DIVERGENCE: on a runner without
      the checkout this axis is never actually measured
      on the publication path, yet the page still ships.
      Agentbox is now a private repository, ./README.md:26,
      so a runner with no credential always lands here.
    end note
```

## VF-02.9 The local verify chain — npm scripts and what each one proves

> **Superseded** by ET-16.1 at 2b912db (frozen at e2ba627abfae).

```mermaid
flowchart LR
    classDef step fill:#e4ecf8,stroke:#3a5a8a,color:#111
    classDef needs fill:#f9f0d5,stroke:#8a7020,color:#111

    V["npm run verify — package.json:19"]
    V --> S1["npm run build<br/>cd website and run build.sh — package.json:7"]:::step
    S1 --> S2["npm run check:assets<br/>website-assets.mjs verify — package.json:9"]:::step
    S2 --> S3["npm run test:gates<br/>bash tests/gates/run-all.sh — package.json:17"]:::step
    S3 --> S4["npm run check:sidecar<br/>node scripts/check-cdp-sidecar.mjs — package.json:8"]:::needs
    S4 --> S5["npm run test:site<br/>playwright test — package.json:14"]:::needs

    S3 --> SUITES["fourteen suites, each driving a deliberate defect through its<br/>gate and asserting the gate goes red — harness-audit, drift-counter,<br/>release-manifest, website-assets, diagram-index, diagram-convention, augmentation-citations,<br/>estate-health-ci (the CI-state-at-HEAD rule, see VF-03.4), jev-option,<br/>dream-evaluator-exit, and the ADR-2007 adr-evidence-field and<br/>adr-ratchet-evidence suites, pele-pin and open-work — run-all.sh:18-33<br/>.cjs and .mjs suites run under node — run-all.sh:39<br/>sentinel GATE-TESTS-OK at run-all.sh:46"]:::step

    SIDE["EXTERNAL, not in this repo: the browsercontainer Chrome sidecar<br/>in-network port 9223, from the host port 9222<br/>check-cdp-sidecar.mjs:15, probes /json/version at :31<br/>see ES-01 for the sidecar's place in the estate"]:::needs
    S4 --- SIDE

    OTHER["npm run test:a11y and test:perf are grep-selected subsets<br/>of the same spec — package.json:15<br/>npm run health:collect and health:check — package.json:12, see VF-03"]:::step
    V -.-> OTHER
```

## VF-02.10 Browser verification topology — what needs the sidecar and why
```mermaid
sequenceDiagram
    autonumber
    participant T as "playwright test"
    participant C as "playwright.config.js"
    participant WS as "python3 http.server on 4173 over website/dist"
    participant FX as "tests/fixtures/cdp.js"
    participant CH as "EXTERNAL browsercontainer Chrome — see ES-01"
    participant P as "the built page"

    C->>WS: "webServer command, url is loopback port 4173<br/>playwright.config.js:38-39"
    Note over C: "testIgnore skips tests/gates, whose suites run on import and have their own runner<br/>playwright.config.js:28"
    Note over C: "baseURL is SITE_BASE_URL, else the container's own<br/>172.20.x address when running inside Docker<br/>playwright.config.js:23 and playwright.config.js:20"
    T->>FX: "the page fixture is overridden — fixtures/cdp.js:74"
    FX->>CH: "resolve browsercontainer to an IP, GET /json/version,<br/>then chromium.connectOverCDP — fixtures/cdp.js:76"
    Note over FX,CH: "the sidecar rejects a non-localhost Host header on the<br/>WebSocket upgrade, so the hostname is resolved first<br/>fixtures/cdp.js:25"
    CH->>WS: navigate to baseURL
    WS-->>P: serve website/dist
    P-->>T: "structure assertions: twenty named sections, exactly one canvas,<br/>the WebGL mesh-gl, aria-hidden, and zero console errors<br/>site.spec.js:5-26 and site.spec.js:46-51"
    P-->>T: "H1 AI agents then Human control, a bar of five links, a section index in document order<br/>that restores focus, and six system-map links each focusing its own card<br/>site.spec.js:36, site.spec.js:54, site.spec.js:73 and site.spec.js:94-97"
    P-->>T: "@a11y — axe-core analyze, violations must be empty<br/>site.spec.js:140-143"
    P-->>T: "@perf — total transferSize at most 800 KB, mp4 and webm left out<br/>site.spec.js:173 and site.spec.js:186"
    P-->>T: "@perf — media bytes read during load, counted over CDP,<br/>at most 64 KiB — site.spec.js:204 and site.spec.js:228"
    Note over T,CH: "INVARIANT: no local Chromium is installed in CI — both<br/>projects, chromium and mobile-chrome, drive the sidecar<br/>BASELINE-visionflow.md:309"
```

## VF-02.11 The deeper browser receipt — three scenarios over raw CDP
```mermaid
flowchart TB
    classDef sc fill:#e4ecf8,stroke:#3a5a8a,color:#111
    BC["scripts/website-browser-check.mjs<br/>publication-candidate verification over raw CDP<br/>website-browser-check.mjs:6<br/>npm run test:browser — package.json:18"]

    BC --> S1["baseline — WebGL2 available, motion normal;<br/>expect initMesh to return a controller and a rAF loop to run<br/>website-browser-check.mjs:16"]:::sc
    BC --> S2["reduced-motion — prefers-reduced-motion reduce;<br/>expect one settled frame and no sustained rAF<br/>website-browser-check.mjs:18"]:::sc
    BC --> S3["no-webgl — the webgl2 context forced to null before any<br/>page script runs; expect initMesh null, the page still<br/>renders, nothing throws — website-browser-check.mjs:20"]:::sc

    S1 --> PROOF["paint is proven by comparing canvas-region screenshot BYTES<br/>across scenarios, not by readPixels — a canvas without<br/>preserveDrawingBuffer returns a cleared buffer<br/>website-browser-check.mjs:24"]
    S2 --> PROOF
    S3 --> PROOF

    CDPH["CDP host resolution: the sidecar host is resolved to an IP,<br/>because Chrome's DevTools endpoint rejects any Host header<br/>that is not localhost or a bare IP<br/>website-browser-check.mjs:54"]
    BC --- CDPH

    OUT["receipt and screenshots written under --out,<br/>default docs/estate-closeout/2026-09-05<br/>website-browser-check.mjs:48"]
    PROOF --> OUT

    DRIFT["DIVERGENCE: this script is run by hand, never by deploy.yml.<br/>The publication path has no browser gate at all — every<br/>blocking gate in VF-02.6 is browser-free by design."]
    OUT -.-> DRIFT
```

## VF-02.12 The page at runtime — one module, progressive enhancement, no framework
```mermaid
stateDiagram-v2
    direction TB
    [*] --> Parse
    state "browser parses index.html — one stylesheet, one module" as Parse
    Parse --> DOMReady
    state "DOMContentLoaded handler — main.js:869" as DOMReady
    DOMReady --> Nav
    DOMReady --> Sections
    DOMReady --> Estate
    DOMReady --> Mesh
    state "initNavScroll, drawGlobe, initScrollReveal" as Nav
    state "initFigures, initDoors, initSidechainCarousel, initReadingSwitch, initIndex, initProgress, initSheet" as Sections
    state "initEstateHealth, async, renders at rest without it — see VF-03" as Estate
    state "initMeshBackdrop" as Mesh
    Mesh --> WebGL2Yes : getContext webgl2 succeeded
    Mesh --> WebGL2No : getContext returned null
    state "initMesh returns null — the page renders every section regardless — mesh-webgl.js:15" as WebGL2No
    state "hero star-field plus scroll-driven ontology figures" as WebGL2Yes
    WebGL2Yes --> Reduced : prefers-reduced-motion reduce
    state "one settled frame, no rAF, no bounce — mesh-webgl.js:16" as Reduced
    Nav --> [*]
    Sections --> [*]
    Estate --> [*]
    note right of Estate
      The background video is skipped entirely under
      reduced motion — main.js:882
    end note
    note right of WebGL2No
      DOC-DRIFT: PRD-website.md:198 still requires a static
      SVG fallback under reduced motion, and PRD-website.md:140
      requires role img plus an aria-label on the canvas
      elements. What ships is a null return and a single
      settled WebGL2 frame.
    end note
```

**Invariant (supply chain):** every third-party action in the publication workflow is pinned to a commit sha rather than a moving tag, so a compromised `@v4` cannot enter the artefact (`.github/workflows/deploy.yml:52`, `.github/workflows/deploy.yml:55`).

**Drift closed (page copy vs the graded table):** the page used to date the augmentation grade to 14 September and call control and recovery *partial*. It now says graded on 15 September 2026, with meaningful human control and accountability *measured* and durable net value *partial* (`website/static/index.html:634`), which matches the section it links (`docs/architecture/compatibility-matrix.md:24`, `docs/architecture/compatibility-matrix.md:30-32`).

**Debt (reveal threshold):** `initScrollReveal` was moved from a 10 percent intersection threshold to zero because a tall section may never occupy a tenth of its own area in the viewport (`website/static/js/main.js:30`); nothing in the site tests asserts that a long section still reveals.

**Drift (generated source, closed in this stamp):** this topic used to list `website/build-receipt.json` in `sources:` and cite four of its lines. The file is a gitignored build output (`website/.gitignore:8`). It exists in no commit, so the strict gate failed on it in a clean checkout, and its figures (51 files, 60,241,361 bytes) were true of one local build, not of a revision. The receipt's fields are now cited where they are written (`scripts/website-assets.mjs:203-238`), and the one-build figures are dropped. The VF-02 entries for this file have since left `docs/diagrams/citation-allowlist.json`, which now names only `texput.log`.

**Invariant (site states CUDA counts, README no longer does):** the page now states more than 80 CUDA kernels in nine `.cu` files, about 6,400 lines, recounted on 14 December 2026 (`website/static/index.html:316`, `website/static/index.html:1144`). That matches VisionClaw at `3105227`: the nine `.cu` files under `crates/visionclaw-gpu/src/cuda_sources` hold 6,378 lines and 88 `__global__` lines (a tenth `.cu` file is a test). The repository README carries no CUDA count; its GPU, XR and haptics row says only that product-specific source and evidence links exist (`./README.md:131`). The drift counter still carries no CUDA axis, so the page's figures rest on review, not on a gate.
