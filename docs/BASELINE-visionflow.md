---
title: VisionFlow Baseline — What This Repo Is and Runs Today
doc_id: VF-BASELINE
version: 0.5.4
status: draft-for-ratification
verified_commit: 4a8d4b5
sources:
  - README.md
  - website/build.sh
  - website/static/index.html
  - website/static/js/mesh-webgl.js
  - website/static/css/styles.css
  - .github/workflows/deploy.yml
  - .github/workflows/diagram-render.yml
  - .github/workflows/drift-counter.yml
  - .github/workflows/estate-health.yml
  - scripts/diagram-render/render.mjs
  - scripts/lib/pele-static.cjs
  - scripts/vendor/pele/VERSION
  - scripts/drift-counter/drift-counter.mjs
  - scripts/estate-health.mjs
  - scripts/generate-release-manifest.sh
  - docs/releases/ecosystem-release.schema.json
  - docs/estate-review/evidence/adr-inventory.json
  - tests/gates/release-manifest.test.sh
  - docs/architecture/compatibility-matrix.md
  - docs/architecture/repository-map.md
  - scripts/check-augmentation-citations.cjs
  - scripts/live-forum-probe.mjs
  - docs/README.md
  - docs/PRD-sovereign-corpus.md
  - docs/engineering/sovereign-corpus-contracts.md
  - package.json
  - dream.config.json
date: 2026-10-11
---

# VisionFlow Baseline — What This Repo Is and Runs Today

## Purpose

Single source of truth for what the VisionFlow repository **is** and **runs** at
this commit. VisionFlow is not an application: it is the **ecosystem canon** — the
coordination and governance layer over the DreamLab repositories (VisionClaw,
agentbox, solid-pod-rs, nostr-rust-forum, loom, knowledgeGraph,
dreamlab-ai-website and sidestr-rs; since December 2026 Stratum has replaced agentbox
as the agent runtime, see ADR-2026) — plus one shipped
artefact of its own, the `visionflow.info` **marketing website**. This document
fixes the two things that actually exist here in present tense, with `file:line`
citations, so that the legacy ADR-001..007 prose (now archived) is read as
evidence and history, never as the current build. Ground-truth order:
live code/config in this repo > legacy ADR prose.

Estate alignment, 2026-10-12: [ADR-2014](adr/ADR-2014-shared-ontology-workspace.md) §Estate alignment records that VisionClaw consumes the shared build (its force superset is an explicit projection), that its publish build job is retired behind gates, that `working/` stays in the GPU view via a private machine bundle, and that generation identity is separable from distribution. Evidence in Ontomark ADR-OM-005.

Ownership continuation, 2026-10-11: [ADR-2014](adr/ADR-2014-shared-ontology-workspace.md)
selects Ontomark as the external core, codec and shared graph source owner;
[ADR-2016](adr/ADR-2016-local-markdown-ontology-application.md) locates Obsidian
host integration in its separate plugin repository. This remains canon work:
no substrate implementation moves into VisionFlow. Producer receipts bound the
released capabilities and Linux desktop checks; estate-wide migration and mobile
acceptance remain open. [ADR-2006](adr/ADR-2006-canon-owns-crossrepo-view-not-implementation.md)
records the addition of both public producers to the operational release roster:
[`scripts/generate-release-manifest.sh`](../scripts/generate-release-manifest.sh#L106),
the [schema](releases/ecosystem-release.schema.json) and
[inventory](estate-review/evidence/adr-inventory.json) now cover sixteen identities,
checked by the [count-integrity suite](../tests/gates/release-manifest.test.sh).
The original fourteen-repository inventory scan and closeout remain dated
2026-09-05 evidence. Adding producer identities does not qualify a coordinated
release or raise a maturity claim.

## Current State

### The repo has two concrete surfaces

1. **A static marketing website** under `website/`, and
2. **Governance/coordination canon** under `docs/` — registers, compatibility
   matrix, protocol positions, PRDs/DDDs — plus CI gates that enforce claim
   integrity across the ecosystem.

Everything else in the tree (`pitch/`, `presentation/`, `website/`,
`the-bubble-is-the-architecture*.md`) is content that these two surfaces publish.
There is **no server runtime and no database in this repository**. It holds no
Rust code that ships: the only Rust is two maintenance tools, `scripts/open-work`
and `scripts/estate-review-ledger` (each a Cargo crate, linted by
`.github/workflows/rust-lint.yml`). At `c205575` a `find` for
`Cargo.toml`/`*.rs`/`*.wasm` returned nothing; that is no longer true.

### The website is pure static HTML/CSS/JS — no WASM

`website/build.sh` is a pure copy step: it wipes `dist/`, copies `static/*`,
writes the `CNAME`, and stages repo images (`website/build.sh:11-27`). Its own
header states it outright: *"No compile step, no bundler, no WASM"*
(`website/build.sh:6-7`).

- The hero and scroll figures are a **hand-written WebGL2 ES module**,
  `website/static/js/mesh-webgl.js` (`initMesh(canvas)`, `getContext('webgl2')` —
  `mesh-webgl.js:13-15`), progressively enhanced (returns `null` without WebGL2;
  honours `prefers-reduced-motion` — `mesh-webgl.js:11,17`).
- The page loads exactly one script, `js/main.js` as `type="module"`
  (`website/static/index.html:826`), and one local stylesheet, `css/styles.css`
  (`index.html:17`). The only external fetch is Google Fonts (Inter + JetBrains
  Mono — `index.html:16`).
- CSS is **local static** (`website/static/css/styles.css`); there is no
  `cdn.tailwindcss` reference anywhere in `website/`.

### The website deploys to GitHub Pages via the artifact actions

`.github/workflows/deploy.yml` runs `website/build.sh`, uploads
`website/dist` with `actions/upload-pages-artifact@v3`, and publishes with
`actions/deploy-pages@v4` (`deploy.yml:24-49`). There is **no push to a
`gh-pages` branch**. The custom domain is `www.visionflow.info`, written into the
artefact by `build.sh` (`website/build.sh:20`).

### Browser verification runs through the external sidecar, not a local Chrome

`package.json` drives verification: `build` → `check:sidecar` → `test:site`
(`package.json:6-11`). Playwright connects over CDP to the shared
`browsercontainer` Chrome DevTools sidecar; the contract is
`http://browsercontainer:9223` in-network / `http://localhost:9222` from the host
(`docs/site-verification.md`). No local Chromium is installed in CI.

### The canon owns cross-repo governance and enforces it with CI gates

The governance role is documented, not merely asserted, and is backed by three
running CI gates:

- **Drift counter** — `scripts/drift-counter/drift-counter.mjs`, gated by
  `.github/workflows/drift-counter.yml` on changes under `scripts/drift-counter/**`
  (`drift-counter.yml:32,64`), anchored to `scripts/drift-counter/allowlist.json`.
  It fails CI when a prose count in the canon disagrees with its queried source.
- **Diagram-render gate (RES-b)** — `.github/workflows/diagram-render.yml` renders
  `presentation/report/diagrams/*.mmd` with **Pele**, sha256-pinned in
  `scripts/vendor/pele` and run in-process with no browser
  (`scripts/diagram-render/render.mjs` via `scripts/lib/pele-static.cjs`), and asserts
  rendered text carries a visible fill via `scripts/check-diagram-text.js` (ADR-2020).
  The diagrams-as-code corpus gate (`diagram-index.yml`) renders every corpus block
  with the same engine and fails on a parse error or a render wider than 4500 px.
- **Fixture / copyright / harness gates** — `fixture-drift.yml`,
  `copyright-guard.yml`, `harness-fitness-gates.yml`.

Release coordination uses `scripts/generate-release-manifest.sh` against
`docs/releases/ecosystem-release.schema.json`; the human-readable cross-repo posture
lives in `docs/architecture/compatibility-matrix.md`.

### Sidestr source capability and estate activation are separate claims

VisionFlow counts `sidestr-rs` as a library component in the nine-repository estate, not as
one of the six running substrates (`README.md`, `docs/architecture/repository-map.md`). Its
2026-10-01 parity release matches `sidestr/spec` `fe689e9`, publishes seven crates and adds
assets, pools, binary markets, exact producer eviction, federated tip trust, shared relay
sockets, restorable EVM histories and Hitch channel state machines.

Deployment remains separate. EVM is an unpublished overlay inside a sidestr chain,
not an external EVM rail. Hitch is a Lightning-shaped kernel that does not speak to Lightning
peers and still needs a host. Since 2026-12-19 the private sidestr-estate repository, not Agentbox, operates
`sidestr:dreamlab` with the pinned upstream JavaScript producer, and the estate chain has activated none of pools, markets, EVM or Hitch. The Dell
BLAKE2b pair is parent-node staging only. [ADR-2012](adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md)
therefore remains `proposed / partial / inactive`.

### The estate snapshot is collected nightly by CI and read offline by the dream cycle

`scripts/estate-health.mjs` is a zero-dependency Node collector. In `collect` mode it
queries the repositories listed in `scripts/estate-health/roster.json` — each
one's default-branch CI state, open PRs, latest release, head commit and Pages status —
together with the six public surfaces and the crates.io and npm entries, and writes one
snapshot, `website/static/data/estate-health.json`, against schema id
`visionflow.estate-health/1`.

- **Collection belongs to CI, on a 02:30 UTC schedule.** `.github/workflows/estate-health.yml` runs
  `collect` on a `30 2 * * *` cron (GitHub starts it late: the runs of 16 to 20 December
  2026 started between 08:13 and 13:37 UTC) (plus `workflow_dispatch`), commits the snapshot as
  `estate-health[bot]` when it changed, and then **explicitly dispatches** `deploy.yml`:
  a push made with `GITHUB_TOKEN` fires no `on: push` trigger, so the deploy does not
  start itself. The snapshot reaches the site through the ordinary publication gates of
  the subsection above, not by a privileged path.
- **The page reads the committed file and nothing else.** The `#estate` section of
  `website/static/index.html` renders `data/estate-health.json` from the deployed
  artefact and performs no live queries. The file is a required entry in
  `website/assets.manifest.json`, so a missing snapshot fails the asset gate.
- **The dream cycle reads; it never collects.** `dream.config.json` carries
  `{"deep": "estate-health", "scan": ["snapshot-freshness", "persistent-reds"]}` as one
  of its four rotation slots, whose evaluator is `node scripts/estate-health.mjs check`. That
  mode is offline: it reads the committed snapshot and prints one verdict line,
  `ESTATE-HEALTH-OK`, `ESTATE-HEALTH-STALE` when `generated_at` is older than 36 hours,
  or `ESTATE-HEALTH-RED`, exiting 0 on the first and 1 on the others. The HP annexe the
  cycle ran on under Agentbox held no credentials (the last VisionFlow dream night in
  `dream-cycle/LEDGER.md` is 2026-11-15, and no host for the cycle is documented under
  Stratum), and the matching `extraDisciplines` entry
  (`estate-health-is-read-not-collected`) binds a dream night to reading that snapshot —
  never re-collecting one, adding a token, or editing it by hand.
- **One roster entry is unreadable.** `visionGraph` is owned by `jjohare`, so the
  workflow's repo-scoped `GITHUB_TOKEN` returns 404 for it. Without an
  `ESTATE_READ_TOKEN` secret the collector records `readable: false`,
  `ci.state: "unknown"` and null counts rather than failing the run, and the page shows
  the repository as unreadable.
- **Estate health reports; it does not gate.** No publication gate in `deploy.yml`
  consults the snapshot, and the workflow does not fail on a `check` exit of 1 — a red
  snapshot still deploys. The dream gate does not gate on it either: the
  evaluator is declared `"required": false` in `dream.config.json`, so a red sibling
  repository is evidence available to tonight's hypothesis, not a veto over its verdict
  (ADR-2008).
- **The rotation is four slots, and the mesh is not one of them.** `content-integrity`,
  `build-pipeline`, `seo-and-meta` and `estate-health`. The `webgl-mesh` deep was removed
  after four nights produced zero mesh observations: its subject is compiled and rendered
  behaviour, the annexe has no browser sidecar, and no evaluator entrypoint reads
  `website/static/js/mesh-webgl.js`. Mesh questions are `HANDOFF (browser):` notes for a
  sidecar-equipped run, and the slot returns when a browser runner exists or CI collects
  mesh artefacts into the evidence pack the way it already collects the estate snapshot
  (ADR-2009).

Decision of record:
[ADR-2008](adr/ADR-2008-estate-health-collected-by-ci-read-by-the-dream-cycle.md)
(accepted / complete / live). Its `verified_commit` is `pending` until the change lands;
the facts in this subsection are verified at that landing commit, not at the `c205575`
recorded in this document's frontmatter.

### Human judgement is graded by the six augmentation conditions (2026-09-14)

- **The canon carries a rubric for the Judgment Broker loop, not only a protocol
  record.** `docs/architecture/compatibility-matrix.md` §"Augmentation conditions" grades
  nostr-rust-forum, agentbox and VisionClaw against C1–C6 of arXiv 2609.12482, one
  `file:line` per non-`absent` cell, checked by `scripts/check-augmentation-citations.cjs`
  (exit 1 on a missing path, an elided path, or a `measured` cell citing a document).
- **CP-05 and CP-07 name the conditions they discharge** (`docs/estate-review/closeout/README.md`
  rows CP-05, CP-07) and cannot exit while C2/C3 (CP-05) or C4-for-humans (CP-07) is `absent`.
- **The workflow record has named owners per field**, and three fields (unapproved agent
  actions, effort including verification, effects on human capability) are recorded as
  owner-less defects until the substrate branches under
  `docs/PRD-augmentation-conditions.md` land.
- **Live-edge evidence is probed, not inferred.** `scripts/live-forum-probe.mjs` records the
  live relay's NIP-11, the governance kinds it serves, and the auth worker's answer for the new
  endpoints; an unauthenticated 401 is recorded as *ambiguous*, never as "deployed"
  (`docs/estate-closeout/2026-09-14/live-forum-probe.baseline.json`).

Decisions of record:
[ADR-2010](adr/ADR-2010-augmentation-conditions-are-the-canon-audit-lens.md)
(accepted / partial / staged) and
[ADR-2011](adr/ADR-2011-task-properties-set-the-boundary-not-agent-self-tiering.md)
(accepted / none / inactive — implementation lives in the substrates). Their
`verified_commit` for ADR-2010 and ADR-2011 is `03db671` (the re-grade at merged mains).

## Known divergences & open items

- **The website is not a Rust/WASM build — the docs still say it is.** Legacy
  ADR-001 D1/D3 decided "static HTML/CSS/JS with Rust WASM modules built via
  wasm-pack" and a Cargo workspace of `mesh-hero` + `particle-field` crates. **No
  such code exists** at `c205575`. Stale claims that must be corrected:
  `README.md:192` ("The site is a Rust/WASM build"), `README.md:196` ("wasm-pack
  builds both WASM crates"), `docs/site-verification.md:10,17` ("builds both WASM
  crates" / "wasm-pack release builds"), and `docs/PRD-website.md:75-101,153,167,197`
  (WASM module budgets, `mesh-hero`/`particle-field`). The truthful statement is
  the one in `website/build.sh:6-7`.
- **Tailwind Play CDN was never shipped.** Legacy ADR-001 D2 (Tailwind Play CDN)
  is superseded by local CSS — the ADR self-notes this and
  `docs/site-verification.md` records it. No follow-up ADR ever ratified local CSS
  as the permanent path; this baseline does so (see Invariants).
- **gh-pages branch push is superseded.** Legacy ADR-001 D4 (push a built `dist/`
  to the `gh-pages` branch) does not match `deploy.yml`, which uses the Pages
  artifact/deploy actions. ADR-001 self-amends; recorded here as settled.
- **Ontology-bridge tool count still shows two figures in the README.** ADR-005
  Decision 2 folded the MCP ontology-bridge count into the drift gate to close the
  "7 vs 12" conflict. Today `README.md:148` renders a diagram node "7 Ontology MCP
  Tools" **and** `README.md:155` "12 MCP Ontology Tools", while
  `compatibility-matrix.md:15` and `ecosystem-map.md:30` both read 12. The two
  numbers denote different things (VisionClaw-side vs bridge tools) but the
  adjacency in one README diagram is exactly the re-drift the gate exists to catch;
  the allowlist should disambiguate or annotate them.
- **The diagram-render gate is built under a different design than ADR-005 D3
  specified.** ADR-005 D3 called for `scripts/render-diagrams.sh` wrapping a pinned
  `mmdc`/puppeteer/chromium. ADR-2004 replaced that with a vendored `mermaid.min.js`
  driven in Chrome over raw CDP, and ADR-2020 replaced the engine again with Pele,
  which needs no browser at all. The intent (reproducible render + invisible-text
  probe + committed baseline) is unchanged; the artefact ADR-005 D3 named never existed.
- **Dual ADR numbering hazard.** `docs/engineering/` carries its own
  `ADR-004-harness-engineering-framework.md` and `ADR-005-mandate-at-grant-governance.md`,
  colliding by number with the archived canon ADR-004/005. ADR-005's numbering note
  flagged this as unresolved. The new `docs/adr/` ledger (2xxx range, namespaced,
  index-validated) is the structural fix for the canon side; the `docs/engineering/`
  sequence is **out of scope of this cut** and remains where it is.
- **Governance-loop closure is proposed, not implemented.** Legacy ADR-007 (close
  the governance loop) is Proposed; its D1–D5 describe fixes to the ontology-bridge
  write path, decision-to-closure consumption, store backups, and key-registration
  canaries that are **specified, not shipped**. Legacy ADR-006's findings (bridge
  create-path bug; degraded discover) are open with named owners upstream. These are
  cross-repo (agentbox/VisionClaw) concerns tracked here, not code in this repo.
- **Engineering ADR-005 (mandate-at-grant) is speculative.** It self-labels
  "implementation is not committed" (kind 31406 absent from `agentbox.toml`); noted
  so a reader does not treat it as active.
- **The corpus had four doors that disagreed about it — now being closed.** Until
  2026-09-22 the estate held one corpus and four readers of it with four different
  answers: the raw vault on disk and agentbox's `ontology-bridge` MCP server both
  reported 8,433 classes unreasoned, ungated and unstamped; Loom served 8,146 from a
  bundle built 2026-08-22, reasoned, gated and stamped; VisionClaw parsed the json-ld
  fences itself from a GitHub pull on boot and reported 4,167, gated on `public` only.
  The vault spec named frontmatter keys that occurred zero times (the ontology lived in
  two `json-ld` fences per page), 23,900 Logseq `key:: value` lines and 37 `{{embed}}`s
  survived against the vault's own rule, and this repo's README, website and pitch deck
  described "a Logseq corpus". [ADR-2013](adr/ADR-2013-sovereign-corpus-is-ecosystem-canon.md)
  and [PRD-sovereign-corpus](PRD-sovereign-corpus.md) close this: one vault, one parser
  and reasoner (`VisionClaw/crates/vault`), one build, one human gate. The canon prose is
  corrected in the same change as that record; the implementing workstreams land in
  sibling repos and are **not** complete at this commit, so the decision is accepted while
  its implementation stays `partial` and its activation `staged`. The finding is closed
  when acceptance 2 holds — Loom `/health`, VisionClaw `/api/ontology/classes` and
  `vault build --stats` reporting the same class count at a named commit.

## Invariants (must not silently change)

1. **The website has no build-time compilation.** `website/build.sh` stays a
   copy-only step; any reader or CI job may assume `dist/` is `static/` plus
   generated images. Reintroducing WASM/a bundler requires a new ADR and an update
   here — it is not a silent change.
2. **One script, one stylesheet, sidecar-verified.** The site loads a single
   `type="module"` entry and local CSS; browser verification runs through the
   external sidecar with **no local Chromium** in CI.
3. **Deploy is via the Pages artifact/deploy actions**, never a `gh-pages` branch
   push. The `CNAME` is emitted by `build.sh`, not committed as a branch file.
4. **The canon owns the cross-repo view; substrates own implementation.** Repo-local
   docs stay authoritative for their own code; VisionFlow owns compatibility,
   maturity vocabulary, and release evidence (legacy ADR-002). A maturity claim above
   the tier its evidence supports is a governance defect.
5. **Every count claimed in canon prose has one queryable source.** The drift gate
   must stay green; a second distinct figure for one axis anywhere in the tree is a
   failure, not a footnote.
6. **Source, publication and activation are separate sidestr claims.** A crate release or
   oracle pass may raise source maturity only. A capability becomes an estate feature when
   the owning substrate records a deployment and acceptance receipt (ADR-2012).
7. **Estate health is collected by CI and read by the dream cycle.** The nightly
   snapshot is written by `.github/workflows/estate-health.yml` and committed as data; a
   dream night reads it offline through `node scripts/estate-health.mjs check` and never
   collects one, acquires a token, or edits the snapshot by hand. The annexe staying
   credential-free is what this protects (ADR-2008).
8. **One corpus, one build, one gate.** The canonical vault is
   the visionGraph repository (`jjohare/visionGraph`, `knowledge/` + `working/`; mounted
   at `/projects/visionGraph` in a Stratum workspace) and no second copy
   of the corpus exists in the estate. Ontology lives in **frontmatter only** — no
   `json-ld` fences, no `key:: value` lines, no `{{embed}}` — governed by a versioned
   `ontology/vocabulary.yaml`, with the JSON-LD context and the inferred closure as build
   outputs rather than stored state. Exactly one implementation parses and reasons over
   it: `VisionClaw/crates/vault` (`vault-core` shared with VisionClaw's ingest, Whelk-rs
   for the closure). Loom and VisionClaw read one build, so their class counts and
   `vault build --stats` must be equal; a divergence is a defect, not a rounding
   difference. Content, Schema and Demotion changes require a human-signed forum `31403`
   (Schema floored at tier High); exposure-level changes self-evolve under a paired-eval
   gate with auto-revert and are ledgered, never signed; Whelk inconsistency, subclass
   cycles and relation contradictions are blockers that cannot be approved around
   (ADR-2013).
9. **No MCP inside the estate for the corpus.** Agents reach the corpus through the
   `vault` binary over Bash and through `loom-client`; humans use Obsidian desktop with
   core plugins only. Loom's `/mcp` is the external-host door and nothing else.
   Registering an MCP server for the corpus inside the estate requires a new ADR and an
   amendment here — it is not a silent change (ADR-2013).

## Change process

Any change to the website build, deploy mechanism, the canon's governance role, or
a CI gate requires: (1) updating the affected section here with the new `file:line`;
(2) confirming the relevant Invariant still holds (or amending it deliberately);
(3) bumping `version` and re-recording `verified_commit` from
`git rev-parse --short HEAD` in this repo; (4) recording the decision as a new
`docs/adr/ADR-NNNN-*.md` from `docs/adr/TEMPLATE.md` and regenerating the index
(`node scripts/adr-index-gen.cjs docs/adr`). Legacy ADR-001..007 prose in
`docs/archive/adr/` is citable evidence, never authority — cite it, do not defer to
it.

## Proposed shared ontology workspace (2026-10-11)

[ADR-2014](adr/ADR-2014-shared-ontology-workspace.md),
[ADR-2015](adr/ADR-2015-typed-ontology-model-and-migration.md) and
[ADR-2016](adr/ADR-2016-local-markdown-ontology-application.md) propose shared
Rust/native/WASM capabilities, a revised typed ontology model and a complete
local Obsidian application. Markdown and machine-readable headers remain the
authored authority. The proposal includes estate consumer consolidation and
reversible migration, with OCR and non-Markdown ingestion out of scope.
These records are proposed, unimplemented and inactive; they do not supersede
the accepted corpus baseline. See the
investigation and delivery gates in visionGraph (private) at `planning/ontology-workspace/README.md`.

## Supporting haptic input study (2026-10-17)

[ADR-2017](adr/ADR-2017-haptic-input-device-is-a-supporting-study.md) admits
visiontouch-rs, a private proof-of-principle study of a clean-room host stack for
a lawfully owned haptic arm, as a supporting repository. It is not a substrate,
has no economic use and does not change the invariants above. Node grab in
VisionClaw is a future integration through the existing input path only. The
record is accepted, unimplemented and inactive.

## Parity claims name their comparator (2026-10-19)

[ADR-2018](adr/ADR-2018-parity-claims-name-their-comparator.md) fixes how canon states
solid-pod-rs parity with JavaScriptSolidServer: by comparator, commit and row count,
sourced from the solid-pod-rs checklist script. The current figure is 99.2% strict over
264 rows against JSS `8d68ceb` (package `0.0.221`) and, for the forge only, the JSS
`plugins` repository at `63a16cb`. Forge features reach consumers only through a
solid-pod-rs release. [ADR-2019](adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md)
supersedes ADR-2018's default-off clause: shipped agentbox pods run the forge and the
mirror, inert until configured, while open edit, mainnet and any external follow list
stay opt-in. Both records are accepted, partial and inactive. Pods now ship from
Stratum, which builds the pod server without the forge (ADR-2019, note of 2026-12-20).

## Rejected: closed-loop operations and 18-month roadmap (2026-10-30, ruled 2026-11-16)

[ADR-2021](adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md) proposed that
DreamLab close the agent loop on its own estate first (wake-on-signal, area-owning sessions, a
decision corpus, then a citing judge), then sell an operated, governed agent fleet on client
hardware, with every regulated action behind a hard human gate per ADR-2011. The owner rejected
it on 2026-11-16: VisionFlow does not seek customers or users; it is open-source research into a
collaborative platform, a marketing umbrella and a foil for training. The operated service, its
assurance ladder and the business roadmap
[`business/roadmap-2026-11-to-2028-04.md`](business/roadmap-2026-11-to-2028-04.md) are not
adopted; the roadmap is kept as the record of what was proposed. Running closed-loop agent work
on the estate itself was not ruled on and would need its own record. The record is rejected,
unimplemented and inactive and changes none of the invariants above.

## Provenance and review freshness (2026-11-15)

[ADR-2024](adr/ADR-2024-provenance-and-certification-freshness.md) separates source
attribution, bundle compilation, logical derivation, human review and governance
admission. Missing content attribution and legacy compiler metadata remain unknown.
Ontomark owns the portable review digest and assessment contract.

New human stamps bind their reviewed scope to source content. Changed values make
review stale; legacy unbound and stale stamps still protect historically reviewed
keys from automated ingest. Builders and ordinary edits never recertify. The v3
page API exposes source freshness separately from historical protection, while v1/v2
contexts retain their meanings. Public projection retains its existing private-data
boundary. Release, consumer adoption and runtime activation need separate evidence.

## Adapted from NVIDIA auto-ontology (2026-11-04)

[ADR-2023](adr/ADR-2023-adapt-nvidia-auto-ontology.md) adapts three ideas from
NVIDIA auto-ontology, implemented and staged:
- **Certification per field.** A `verified` stamp may name the keys it certifies,
  and ingest never patches a certified key.
- **Question coverage grading** with `ontomark ground`, which the
  `ontology-augment` skill now uses before answering.
- **Per-question directions** in `loom-bench score`.

The corpus header moves to vocabulary v2 with a generated, closed JSON-LD context
(`context/v2.jsonld`, also served at `ns/v2.jsonld`). `context/v1` keeps its exact
bytes, and no page needed a retrofit. VisionClaw's frontmatter writer no longer
drops `verified`, `sources` or `generated.process`. Going live needs an ontomark
release and a bump to the publisher pin (the agentbox image rebuild this once also
needed no longer applies: see ADR-2026).

## Temporal knowledge contract (2026-11-03)

[ADR-2022](adr/ADR-2022-temporal-knowledge-contract.md) makes `estate-temporal-v1` the
estate's meaning of a time-qualified ontology fact: half-open `[validFrom, validTo)` valid
time, a separate recorded time (`prov:generatedAtTime`), append-only retraction, and
reasoning only on single-instant projections. ontomark owns the spec and vectors, and
VisionClaw conforms. Each full VisionClaw sync now appends public corpus history to the
provenance graph, checks the assert rebuild by digest, and serves `state-at?view=subjects`
to a timeline overlay that now tints the graph. Losing concurrent writes (P5) is withdrawn
until a multi-writer path exists. The `:assert` graph, GPU state and RuVector stay
disposable. The record is accepted and staged until a deployed force_full sync
proves it. It changes none of the invariants above.

**Amended 2026-11-25: `estate-temporal-v2`.** The contract moves to a single form,
decided and being implemented (ontomark and VisionClaw branches, not merged): a
version carries memory-ontology's `temporal:validFrom` and `temporal:recordedFrom`
(in place of `dl:validFrom` and `prov:generatedAtTime`) and never an end; an end is a separate closure record naming the
memory-ontology clock it closes (`memory:ValidTime` and/or `memory:RecordedTime`),
with its own recorded time; version identity includes recorded time; federation
tombstones are outside the contract. The v1 description above is what runs today,
so ADR-2022's implementation status is now partial. A planned P2 amendment, not
implemented, makes the corpus sync honour a page's authored clock (`corrected` and
`withdrawn` close recorded time; merges and renames record no close). v2 goes live
only after the operator's offline refit of the deployed store passes its verify
step.

## Agent runtime: Stratum replaces Agentbox (proposed 2026-12-20)

[ADR-2026](adr/ADR-2026-agentbox-to-stratum.md) records a change the owner has already
made: agents run in [Stratum](https://github.com/DreamLab-AI/stratum) workspaces, and
Agentbox is retired as the runtime, private since 2026-12-19 and kept only for jobs not
yet moved. The record awaits the owner's ratification (proposed, partial, live). Where
this baseline describes Agentbox as a governed repository, a producer or a host, read
it as history. The record lists what Stratum does not carry, what it has not yet
answered, and what a Stratum workspace does not yet provide (among them the nightly
dream cycle and the scheduled diagram review).

## Proposed estate closeout extension (2026-09-04)

[ADR-2007](adr/ADR-2007-estate-closeout-evidence-roadmap.md) proposes an
[estate-wide ADR closeout roadmap](estate-review/closeout/README.md), requested
as an extension of the current implementation review. It adds a candidate
inventory, dependency-ordered work packages and system acceptance journeys.
The proposal is staged: existing governing decisions remain in force, declared
completion is not treated as runtime proof, and frozen records retain their
historical role. Cross-repository amendments and acceptance evidence remain
work in progress; this section does not declare the estate closed out.


## Estate closeout qualification — 2026-09-04

The seven operative records now link to the [current canon assessment](estate-review/canon-and-verification.md#visionflow-operative-closeout-scope) and [ordered delivery sequence](estate-review/closeout/execution-sequence.md). Historical verification remains dated. The accepted build/deploy/diagram mechanisms do not certify publication quality or complete-system acceptance. ADR-2005 remains partial, ADR-2007 proposed/partial/staged, and the separate engineering decisions retain outstanding section-level review. Use the assessment's source and execution receipts when interpreting the earlier baseline claims.
