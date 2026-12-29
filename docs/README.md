# VisionFlow Documentation

VisionFlow is the coordination architecture spanning the DreamLab repositories. Start here for the local, repo-owned documentation entry points.

New here? Read the [reader's map](readers-map.md): one page through the estate in the order a change travels, with a diagram for each step.

Back to the [top-level README](../README.md) for the ecosystem overview, quickstart, and dated status ledger. Why the estate exists is stated once, in the owner's words, in [purpose](purpose.md); what is open now is in [current focus](current-focus.md). Agents run in [Stratum](https://github.com/DreamLab-AI/stratum) workspaces since December 2026; Agentbox, the earlier runtime, is retired and private ([ADR-2026](adr/ADR-2026-agentbox-to-stratum.md)).

**Architecture ground truth (consolidated 2026-08-31):** the living baseline for what this repo is and runs is [`BASELINE-visionflow.md`](BASELINE-visionflow.md); new decisions go in the [`adr/`](adr/) ledger. The legacy ADR-001..007 corpus is archived (read-only) under [`archive/adr/`](archive/adr/README.md) — cite it for history, never as current authority.

## Ecosystem

| Document | Purpose |
|---|---|
| [Jev option](jev-option.md) | Opt-in, advisory typed-decision checks beside four gates; off by default, what leaves and where to |
| [Estate Review](estate-review/README.md) | Developing source-grounded assessment of the expanded estate: vision, implementation, integration and gaps |
| [Ecosystem Alignment PRD](PRD-ecosystem-alignment.md) | Requirements for compatibility, maturity, ownership, fixture, and release-readiness work |
| [Ecosystem Alignment ADR-002](archive/adr/ADR-002-ecosystem-alignment-governance.md) _(archived)_ | Decision record for cross-repo alignment governance and maturity vocabulary |
| [Ecosystem Alignment DDD](DDD-ecosystem-alignment-context.md) | Bounded context, aggregates, invariants, and language for ecosystem alignment |
| [Ecosystem Map](ecosystem-map.md) _(history)_ | The May to July 2026 synthesis of the sibling repositories, read from an Agentbox container; superseded by the repository map |
| [Diagrams as code](diagrams/README.md) | Estate-wide, citation-verified Mermaid coverage with a generated index. [`estate-today`](diagrams/estate-today/) shows the estate as the code stands; the Agentbox (AB) topics are a frozen record |
| [VisionClaw visualisation (`ET-18`)](diagrams/estate-today/18-visionclaw-visualisation.md) | Estate-level diagrams-as-code view of VisionClaw's desktop, XR, GPU physics/DAG, Explore, and shared-room visualisation system — linked bi-directionally with [VisionClaw's Visualisation Hub](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/visualisation/README.md) and the [VC diagram guide](diagrams/visionclaw/README.md) |
| [Repository Map](architecture/repository-map.md) | Every estate repository: GitHub identity, visibility, role, and how checkouts are laid out in a Stratum workspace |
| [Compatibility Matrix](architecture/compatibility-matrix.md) | Current identity, mesh, pod, governance, deployment, and tests/ops posture |
| [Status Reconciliation](architecture/status-reconciliation.md) | Current reading of older PRD/ADR claims versus implementation status |
| [Pod Tier Matrix](architecture/pod-tier-matrix.md) | Capability comparison across Cloudflare Workers, Stratum, native and git-capable pod tiers, with the retired Agentbox tier kept as history |
| [Identity Spine](protocol/identity-spine.md) | Shared `did:nostr` identity contract and compatibility checklist |
| [Mesh Smoke Test](protocol/mesh-smoke-test.md) | The May 2026 plan for an end-to-end governance proof, now partly history; the current path is in [the golden thread](diagrams/estate-today/01-the-golden-thread.md) |
| [Release Manifests](releases/README.md) | Machine-readable manifest process for coordinated ecosystem releases |
| [Licensing](architecture/licensing.md) | Licence boundaries across the ecosystem |
| [Roadmap](roadmap.md) | A pointer: there is no plan of record; open work is in the register |
| [Business roadmap](business/roadmap-2026-11-to-2028-04.md) | 18-month DreamLab roadmap (Nov 2026 – Apr 2028): closed-loop operations, offer and assurance; not adopted (ADR-2021, rejected 2026-11-16) |
| [Judgment Broker PRD](PRD-judgment-broker.md) | Distributed decision loop between agents and humans across the Nostr relay mesh |
| [Judgment Broker ADR-003](archive/adr/ADR-003-judgment-broker-distributed-architecture.md) _(archived)_ | Architecture decision: broker is distributed by design across 4 substrates |
| [Judgment Broker DDD](DDD-judgment-broker-context.md) | Bounded context for the distributed decision loop |
| [Augmentation Conditions PRD](PRD-augmentation-conditions.md) | Adopts the six augmentation conditions (arXiv 2609.12482) across the estate: non-vacuous decision surface, task-property boundary, closed receipt loop, intent persistence, reviewer instrumentation, manual continuation |
| [Augmentation Conditions DDD](DDD-augmentation-conditions-context.md) | Bounded context for grading and instrumenting human–agent decision surfaces |
| [Sovereign Corpus PRD](PRD-sovereign-corpus.md) | One vault, one build, one gate: the corpus authored in Obsidian, published as OKF v0.2, parsed and reasoned by a single implementation, human-signed where it matters |
| [Sovereign Corpus contracts](engineering/sovereign-corpus-contracts.md) | Frozen interface seams between the sovereign-corpus workstreams: vocabulary, `vault` CLI, build bundle, `PatchProposal`, forum events, baselines |

## Website

| Document | Purpose |
|---|---|
| [Website PRD](PRD-website.md) | Product requirements for `visionflow.info` |
| [Website DDD](DDD-website-context.md) | Bounded contexts for the website |
| [Website ADR-001](archive/adr/ADR-001-website-technology.md) _(archived — superseded by [`BASELINE-visionflow.md`](BASELINE-visionflow.md); the shipped site is static HTML/CSS/JS, no WASM)_ | Static site technology decision |
| [Site Verification](site-verification.md) | Current verification status against website PRD acceptance criteria |
