---
id: DW-01
title: Repo composition and deploy topology
area: dreamlab-ai-website
aliases:
  DW-01.9: DW-01.10
  DW-01.8: DW-01.11
  DW-01.5: DW-01.10
governing:
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
adrs: [ADR-2001, ADR-2002, ADR-2003, ADR-2004]
sources:
  - ../dreamlab-ai-website/CLAUDE.md
  - ../dreamlab-ai-website/README.md
  - ../dreamlab-ai-website/CNAME
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../dreamlab-ai-website/.github/workflows/rust-ci.yml
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
  - ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md
  - ../dreamlab-ai-website/forum-config/Cargo.toml
  - ../dreamlab-ai-website/forum-config/Cargo.lock
  - ../dreamlab-ai-website/docs/adr/ADR-2002-split-hosting-pages-workers.md
  - ../dreamlab-ai-website/forum-config/dreamlab.toml
  - ../dreamlab-ai-website/forum-config/src/workers.rs
  - ../dreamlab-ai-website/src/App.tsx
verified_commit: 46730393c543b832f7b379ab4dc3cb4144b266e2
---

**28 Dec 2026 · [dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website/compare/46730393c543b832f7b379ab4dc3cb4144b266e2...2ddf2e7598da)** Deployment checks out forum kit a853cfe4 (beta.29). The website also mirrors to thedreamlab.uk. Earlier kit hashes in the diagrams identify prior releases.

## DW-01.1 Repo composition — thin operator overlay, not a protocol owner
```mermaid
flowchart TB
    REPO["dreamlab-ai-website"] --> REACT["React 18 marketing SPA<br/>src/, this repo<br/>BASELINE-architecture.md:50"]
    REPO --> FCFG["forum-config/ overlay<br/>branding, zones, CF resource ids, kit pin<br/>CLAUDE.md:5-11"]
    REPO --> DOCS["docs/ — BASELINE, IDENTITY-zones,<br/>adr, api, security, deployment"]
    FCFG -. "cloned at KIT_REF" .-> KIT["nostr-rust-forum kit<br/>forum client, BBS client, 5 Workers<br/>see NF-*"]
    REPO -. "published crates" .-> CRATES["Published kit crates<br/>core, config, mesh, rate-limit<br/>=1.0.0-beta.23<br/>forum-config/Cargo.toml:52-55"]
    REPO -. "poker route" .-> POKER["/community/table<br/>practice + two asset tables, group tables<br/>DREAM and BLAKES7 house seats<br/>dreamlab.toml:325"]
```
- "What this repo is" (BASELINE-architecture.md:35-41): a thin operator overlay — the forum source, Nostr crates, and five Workers all live upstream; this repo carries only the React site, `forum-config/`, and docs.
- INVARIANT: `forum-config/Cargo.toml` license is `AGPL-3.0-only` (Cargo.toml:9) because it statically links the AGPL kit crates — the package comment (Cargo.toml:6-8) explicitly corrects an earlier "Proprietary" framing as "legally incoherent".

## DW-01.2 Three frontends, one origin
```mermaid
flowchart LR
    ORIGIN["dreamlab-ai.com<br/>CNAME:1"] --> ROOT["/  React 18 marketing SPA<br/>src/App.tsx, Vite+React Router<br/>BASELINE-architecture.md:50"]
    ORIGIN --> COMM["/community/  Leptos 0.7 CSR-WASM forum<br/>kit crate nostr-bbs-forum-client, Trunk-built<br/>deploy.yml:253 'Build Leptos forum with Trunk'"]
    ORIGIN --> BBS["/community/bbs/  retro ASCII/BBS terminal<br/>kit crate nostr-bbs-bbs-client, Trunk-built<br/>deploy.yml:395 'Build retro ASCII/BBS client with Trunk'"]
    ORIGIN --> TBL["/community/table  poker route<br/>practice + DREAM and BLAKES7 tables<br/>dreamlab.toml:325"]
    LEGACY["/bbs"] -. "legacy client redirect" .-> BBS
```
- **Drift:** `BASELINE-architecture.md:145-147` records that the README says "Two SPAs, one origin" while the deploy ships a third client at `/community/bbs/` (`deploy.yml:395`); the README has since been rewritten and now states "three independently built frontends" (`README.md:54`), so that divergence entry describes a README that no longer exists, and `CLAUDE.md:14` still reads "static dual-SPA".
- The forum client also carries the poker table at `/community/table` (ADR-2009, kit ADR-2020): a practice table plus DREAM and BLAKES7 tables with separate configured house seats (`dreamlab.toml:325`), and group no-limit tables switched on by `[poker.group]` (`dreamlab.toml:333-336`, mirrored in `deploy.yml:110`). The baseline paragraph now names both chains' seats (`BASELINE-architecture.md:54-66`) but not the group tables; DW-10 covers current credit, recovery and receipt boundaries.
- All three are static assets after build; React gets Vite build variables, forum/BBS get a `window.__ENV__` block injected by `sed` at deploy time (BASELINE-architecture.md:68-72), and the `[stratum]` pair is merged in afterwards by the kit's `forum-env` (`deploy.yml:347-368`).

## DW-01.3 Deploy topology — GitHub Pages primary, Cloudflare Pages gated off
```mermaid
flowchart TB
    BUILD["build-and-deploy job<br/>deploy.yml"] --> GHPAGES["peaceiris/actions-gh-pages<br/>publish_branch gh-pages, cname dreamlab-ai.com<br/>deploy.yml:494-502"]
    BUILD --> MIRROR{"DREAMLAB_UK_TOKEN present?<br/>deploy.yml:504-515 step 'Check mirror token'"}
    MIRROR -->|yes| MIRRORDEPLOY["mirror to TheDreamLabUK/website<br/>cname thedreamlab.uk<br/>deploy.yml:517-528"]
    MIRROR -->|no| SKIP["skip, ::notice::"]
    BUILD --> CFGATE{"vars.CLOUDFLARE_PAGES_ENABLED == 'true'?<br/>deploy.yml:531"}
    CFGATE -->|yes| CFPAGES["cloudflare/wrangler-action<br/>pages deploy dist/ --project-name=dreamlab-ai"]
    CFGATE -->|no, default| CFOFF["Cloudflare Pages step does not run"]
```
- **Drift:** the baseline's first divergence says `README.md` frames the site as a "dual-SPA Cloudflare-edge deployment" (`BASELINE-architecture.md:140-144`); the README now says "GitHub Pages: one origin" (`README.md:43`) and the only surviving "dual-SPA" wording is `CLAUDE.md:14`. The origin is GitHub Pages, Cloudflare only hosts the backend Workers (five: auth, pod, relay, search, preview — `forum-config/src/workers.rs:152-173`; `workers-deploy.yml` deploys only three of them, by manual dispatch, `workers-deploy.yml:9-18,66-75`), and Cloudflare Pages is opt-in behind an explicit repo variable (`BASELINE-architecture.md:82`).
- INVARIANT: GitHub Pages is the origin of record for `dreamlab-ai.com` until DNS is re-cut; the Cloudflare Pages step must stay gated behind that repo variable (BASELINE-architecture.md:190-192, Invariant 4).
- The branded custom domains for those Workers (`relay./api./pods./search./preview.dreamlab-ai.com`) are the documented end-state but are **not provisioned in DNS** — the client instead talks to raw `*.workers.dev` hosts baked into the build env (`deploy.yml:57-69`; verified 2026-06-09 `ERR_NAME_NOT_RESOLVED`, not re-checked as of 2026-08-31) — shipping the branded domains baked in previously severed every client API call (BASELINE-architecture.md:91-97).

## DW-01.7 SPA deep-link 404 shim — load-bearing, not incidental
```mermaid
stateDiagram-v2
    [*] --> HardLoad: GET /workshops/foo (no server-side routing on GH Pages)
    HardLoad --> Pages404: GitHub Pages serves dist/404.html
    Pages404 --> Redirect: script rewrites to /?__p=%2Fworkshops%2Ffoo
    Redirect --> ReactBoot: React app boots, reads __p via public/spa-redirect.js
    HardLoad --> Community404: path starts with /community
    Community404 --> CommunityRedirect: /community/?__p=%2Flogin
    CommunityRedirect --> ForumPickup: the kit's own dist/community/index.html restores the sub-path<br/>under /community/ BEFORE WASM reads window.location,<br/>nothing is injected by deploy.yml any more (deploy.yml:326-329)
    HardLoad --> BbsRedirect: path is /bbs or /bbs/*
    BbsRedirect --> BbsServed: replaced with /community/bbs/ directly (single-screen terminal)
```
- "SPA deep links depend on a 404-redirect shim" is called out as load-bearing in the Known-divergences section, not incidental (BASELINE-architecture.md:170-173, `deploy.yml:456-486`, `326-329`).
- The React pickup script is deliberately external (`public/spa-redirect.js`), not an inline `<script>`, because `index.html`'s CSP (`script-src 'self'`, no `'unsafe-inline'`) would block an injected inline script — exactly the bug class that broke `/workshops` deep links (`deploy.yml:488-491`, the comment above the "Deploy" step).

## DW-01.10 The pin rule at 4673039 — kit 9b551c1 at all four sites, crates at beta.23
```mermaid
flowchart TB
    RULE["dual-pin rule, four sites move together<br/>CLAUDE.md:250-261"]
    subgraph SHAT["SHA track: the kit source the clients and workers build from"]
        A["1. KIT_REF<br/>.github/workflows/deploy.yml:139"] --- SHA["9b551c1d4419f26fb6258607ea81ca5f2657216e<br/>kit main at 9b551c1 (kit #202 to #204),<br/>ahead of the beta.23 release commit 8cd5701<br/>kit-compatibility-record.md:26"]
        B["2. KIT_REF<br/>.github/workflows/workers-deploy.yml:42"] --- SHA
        C["3. KIT_REF<br/>.github/workflows/rust-ci.yml:20"] --- SHA
        D["4. CANONICAL_KIT_SHA<br/>kit-compatibility-record.md:30"] --- SHA
    end
    subgraph VERT["Library track: the crates forum-config links"]
        E["four exact = pins, no git rev<br/>forum-config/Cargo.toml:52-55"] --- VER["1.0.0-beta.23 from crates.io<br/>Cargo.lock:959-962 core registry source + checksum,<br/>same shape for config, mesh, rate-limit at 945-948, 988-991, 1005-1008"]
        F["CANONICAL_KIT_VERSION<br/>kit-compatibility-record.md:31"] --- VER
        G["the four resolved-crate checksum lines<br/>kit-compatibility-record.md:114-117"] --- VER
    end
    RULE --> SHAT
    RULE -.->|"crates move only when the kit publishes<br/>CLAUDE.md:263-267"| VERT
    SHA -.->|"runs ahead of the published crates by design<br/>BASELINE-architecture.md:177-183"| VER
    SHA -.- DRIFT["DOC-DRIFT: the BASELINE snapshot still records KIT_REF 3307b8d and =1.0.0-beta.22,<br/>BASELINE-architecture.md:110,118, and CLAUDE.md:265 still says =1.0.0-beta.22"]
    SHA -.- DRIFT2["DOC-DRIFT: workers-deploy.yml has no push trigger, workflow_dispatch only, workers-deploy.yml:16-18,<br/>so a re-pin ships no worker, yet BASELINE-architecture.md:126-129 says it fires on Cargo.lock and KIT_REF changes"]
```
- **What it shows:** successor to the frozen DW-01.9. Since 5dc4c64 the three `KIT_REF`s and `CANONICAL_KIT_SHA` moved together many times, to kit `9b551c1` (`.github/workflows/deploy.yml:139`, `kit-compatibility-record.md:30`), and the crate track moved from `=1.0.0-beta.20` to `=1.0.0-beta.23` (`forum-config/Cargo.toml:52-55`, `kit-compatibility-record.md:31`); the pin gate is drawn in DW-05.12.
- **Drift:** the governing doc's pin snapshot and `CLAUDE.md:265` lag the crates by one release, and `CLAUDE.md:247-248` still says the workers workflow builds five worker crates when its matrix holds three (`workers-deploy.yml:66-75`); the register entry is DW-06.13.
- The pin rule itself is unchanged: every site equals `CANONICAL_KIT_SHA` and the crate pins equal `CANONICAL_KIT_VERSION`, with provenance kept in the compatibility record, not in the pin-site comments (`deploy.yml:130-138`, `workers-deploy.yml:33-41`).

## DW-01.11 EXTERNAL — estate authority map at 4673039
```mermaid
flowchart LR
    DW["dreamlab-ai-website<br/>this area"] -->|"clones at KIT_REF"| NF["nostr-rust-forum kit<br/>EXTERNAL, see NF-*"]
    DW -->|"crates.io consumption, =1.0.0-beta.23<br/>forum-config/Cargo.toml:52-55"| NF
    DW -->|"[stratum] private member storage and mesh nodes,<br/>the browser calls the node directly<br/>forum-config/dreamlab.toml:249-263"| ST["Stratum node stratum.dreamlab-ai.com<br/>EXTERNAL, see the stratum area"]
    DW -->|"BrokerActor governance publisher,<br/>visionclaw-server key, governance only<br/>forum-config/dreamlab.toml:280-282"| VC["VisionClaw server<br/>EXTERNAL, see VC-*"]
    DW -->|"junkiejarvis website chat bridge<br/>the website records still say agentbox<br/>CLAUDE.md:17, deploy.yml:93"| AB["agentbox, as named by the website<br/>frozen private repository<br/>OPEN: replaced by Stratum"]
```
- **What it shows:** successor to the frozen DW-01.8. The native pod tier is gone: kit ADR-2045 replaced it with private member storage on a Stratum node, the ADR-2002 open item closed by removal on 2026-12-09, and `dreamlab.toml` carries `[stratum]` plus `[[stratum.mesh_nodes]]` in place of `[native_pod]` (`ADR-2002-split-hosting-pages-workers.md:171-175`, `BASELINE-architecture.md:155-160`, `forum-config/dreamlab.toml:249-263`).
- **Drift:** `visionclaw-server` is now only a governance publisher (`dreamlab.toml:280-282`); `[admin].static_pubkeys` holds the single beema key (`dreamlab.toml:41-46`), so the shared-admin-key note under the frozen DW-01.8 no longer holds, but `deploy.yml:76-80` still describes `VITE_ADMIN_PUBKEY` as the visionclaw-server key at `dreamlab.toml:57`.
- **Open:** the website's records still place the junkiejarvis bridge and the poker house seats in the agentbox (`CLAUDE.md:17`, `deploy.yml:93`, `BASELINE-architecture.md:57-58`); the agentbox has been replaced by Stratum and where these run at the target is established by no source in this topic.
