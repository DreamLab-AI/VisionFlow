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

**28 Dec 2026 · [visionflow](https://github.com/DreamLab-AI/VisionFlow/compare/e2ba627abfae72facd0bfb343a8ff80c567e9e81...88772e4da4ac)** Stratum runs agent workflows. The technical material now connects Loom recall, model edits and agent payments.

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
