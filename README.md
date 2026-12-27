<div align="center">

# VisionFlow

### Coordination engineering for federated human–AI intelligence

**The architectural canon, compatibility ledger and public showcase for the DreamLab open-source estate.**

[Website](https://www.visionflow.info/) · [Start here](#choose-your-starting-point) · [How the pieces fit](#how-the-pieces-fit) · [Synergies](#what-you-can-combine-today) · [Status](#working-status) · [Documentation](docs/README.md)

</div>

VisionFlow is an open-source research and teaching ecosystem exploring how people and AI agents share compute, own their data, reason over structured knowledge and check each other's work through inspectable records. Every component is designed to stand on its own — a Solid pod server as a pod server, a Nostr forum as a forum, a 3D code graph as a code graph — while composing cleanly around shared `did:nostr` identity, versioned Markdown ontologies and owner-signed permissions.

- **Why it exists:** Read the owner's own statement in [purpose](docs/purpose.md) and the longer argument in the [vision report](presentation/report/). VisionFlow is exploratory research, a personal tool factory and a foil for training — not a commercial SaaS pitch (the [May 2026 pitch](pdf-reports/visionflow-ecosystem-pitch.pdf) and [ADR-2021](docs/adr/ADR-2021-closed-loop-agent-operations-and-18-month-roadmap.md) are preserved as rejected history).
- **What lives in this repo:** Estate architecture, cross-repo diagrams as code, compatibility boundaries, the open-work register and the [visionflow.info](https://www.visionflow.info/) static website. Contributors and agents start with [AGENTS.md](AGENTS.md) and the [Estate README Standard](docs/README-STANDARD.md).

## What you can combine today

The estate's components reinforce each other across four live workflows:

- **Sovereign multi-tenant workspaces & live telemetry:** [Stratum](https://github.com/DreamLab-AI/stratum) (`0.1.0-alpha.31`, 64 optional skills across 17 modules) builds member pods on [solid-pod-rs](https://github.com/DreamLab-AI/solid-pod-rs) (`0.5.0-alpha.30`), publishes node and animation crates consumed directly by [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum) (`1.0.0-beta.29`) for federated BBS/capybara-voice/telemetry workspaces, and streams host metrics into [SystemScape](https://github.com/DreamLab-AI/systemscape) (`0.5.1`).
- **Markdown-native knowledge, reasoning & grounding:** Write classes and aliases in Obsidian with [ontomark-obsidian](https://github.com/DreamLab-AI/ontomark-obsidian) (`0.9.0`) or in VS Code with [Vellum](https://github.com/DreamLab-AI/vellum-markdown-editor) (`0.6.0`). [Ontomark](https://github.com/DreamLab-AI/ontomark) (`0.17.2`) compiles, validates and derives RDFS/OWL consequences; [vowl-wasm](https://github.com/DreamLab-AI/vowl-wasm) (`0.4.0`) renders the graphs; [Loom](https://github.com/DreamLab-AI/loom) grounds model answers against versioned generations; and [VisionClaw](https://github.com/DreamLab-AI/VisionClaw) explores the graph spatially in desktop and XR while proposing governed edits via the forum.
- **Evidence-gated engineering & code intelligence:** Specify behavioural expectations with [VisionCraft](https://github.com/DreamLab-AI/visioncraft) (`0.3.0`), explore call graphs and blast radius in 3D with [Codescape](https://github.com/DreamLab-AI/codescape), anchor review receipts to exact revisions with [Sealmap](https://github.com/DreamLab-AI/sealmap) (`0.4.0`), run measured improvement loops with [dream-engine](https://github.com/DreamLab-AI/dream-engine) (`0.5.1`), and verify prose and diagrams with [prose-sanitiser](https://github.com/DreamLab-AI/prose-sanitiser) (`0.1.7`) and [diagram-ir](https://github.com/DreamLab-AI/diagram-ir) (`0.1.1`).
- **Global trust ledger & value transfer:** [sidestr-rs](https://github.com/DreamLab-AI/sidestr-rs) provides Rust protocol, wallet, channel and settlement libraries that underpin global trust ledger and value transfer capabilities across the VisionFlow ecosystem, with live chain mirrors in [sidestr-dreamlab](https://github.com/DreamLab-AI/sidestr-dreamlab) and [sidestr-dreamlab-txbt4](https://github.com/DreamLab-AI/sidestr-dreamlab-txbt4).

## Choose your starting point

### Core platforms & interactive products

| Repository | Release / Stack | What it owns | Key synergies |
|---|---|---|---|
| [Stratum](https://github.com/DreamLab-AI/stratum) | `0.1.0-alpha.31` · Rust | Multi-tenant sovereign node: AI coding workspaces, member Solid pods, sealed scheduled jobs, 64 optional skills, PQ-TLS federation ([replaces Agentbox](docs/adr/ADR-2026-agentbox-to-stratum.md)) | Uses `solid-pod-rs`; consumed by `nostr-rust-forum` & `SystemScape`; runs estate skills |
| [VisionClaw](https://github.com/DreamLab-AI/VisionClaw) | Rust / Godot XR / WebGL | Spatial knowledge graph, GPU layout, desktop & XR clients, governed vault proposal/verification CLI | Consumes `ontomark` bundles & `solid-pod-rs`; proposes changes through `nostr-rust-forum` |
| [Codescape](https://github.com/DreamLab-AI/codescape) | Rust / WebGL | 3D multi-scale code-graph explorer (directories → files → symbols), blast radius and voice collaboration | Isolated code-graph sibling sharing wire/host patterns with `VisionClaw` |
| [SystemScape](https://github.com/DreamLab-AI/systemscape) | `0.5.1` · Rust TUI | 3D terminal ridges for hardware telemetry and 3D session-city replays of agent activity | Reads mounted `Stratum` federation feeds (`--federation`) and remote SSH hosts |
| [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum) | `1.0.0-beta.29` · Rust / WASM / CF Workers | Nostr community forum, encrypted zones, signed governance events and federated BBS/voice workspace | Consumes `Stratum` (`alpha.31`) & `solid-pod-rs` (`alpha.30`); powers `dreamlab-ai-website` |
| [dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website) | Rust / WASM / Astro / CF | DreamLab AI public site and branded community overlay consuming pinned forum crates | Wraps `nostr-rust-forum` (`beta.29`) with DreamLab zones and contact flows |
| [Loom](https://github.com/DreamLab-AI/loom) | Rust | Grounded retrieval, alias search, bounded SPARQL and replayable generation-pinned evidence | Consumes `ontomark` bundles and published `knowledgeGraph` / `visionGraph` releases |
| [ontomark-obsidian](https://github.com/DreamLab-AI/ontomark-obsidian) | `0.9.0` · TypeScript / WASM | Obsidian plugin for live ontology authoring, in-note SPARQL, diagnostics and diff-reviewed fact extraction | Bundles `ontomark` (`0.17.2`) and `vowl-wasm` (`0.4.0`) directly in Obsidian |
| [Vellum](https://github.com/DreamLab-AI/vellum-markdown-editor) | `0.6.0` · TypeScript / VS Code | Live WYSIWYG Markdown editor for VS Code with Pele diagrams, backlinks and interactive note graph | Shares `vowl-wasm` (`0.4.0`) graph renderer with `ontomark-obsidian` |
| [knowledgeGraph](https://github.com/DreamLab-AI/knowledgeGraph) | Public corpus | Published knowledge corpus and static explorer backing [narrativegoldmine.com](https://narrativegoldmine.com/) | Built from private `visionGraph` via `ontomark` (`0.17.2`) and `vowl-wasm` (`0.4.0`) |

### Engines, protocols, verification & supporting tools

| Repository | Release / Stack | What it owns |
|---|---|---|
| [ontomark](https://github.com/DreamLab-AI/ontomark) | `0.17.2` · Rust / WASM | Markdown-to-RDF/OWL compiler, reasoner, derivation certificates and bundle producer |
| [solid-pod-rs](https://github.com/DreamLab-AI/solid-pod-rs) | `0.5.0-alpha.30` · Rust | Solid storage, WAC access control, `did:nostr` / NIP-98 auth and tier-specific pod servers |
| [sidestr-rs](https://github.com/DreamLab-AI/sidestr-rs) | Rust | Protocol, wallet, channel and settlement libraries for Nostr-anchored sidechains (plus mirrors [sidestr-dreamlab](https://github.com/DreamLab-AI/sidestr-dreamlab) & [sidestr-dreamlab-txbt4](https://github.com/DreamLab-AI/sidestr-dreamlab-txbt4)) |
| [vowl-wasm](https://github.com/DreamLab-AI/vowl-wasm) & [WasmVOWL](https://github.com/DreamLab-AI/WasmVOWL) | `0.4.0` · Rust / WASM & React | High-performance VOWL force-layout engine (MIT) and standalone reference viewer |
| [VisionCraft](https://github.com/DreamLab-AI/visioncraft) | `0.3.0` · Rust | Expectation-driven engineering contracts, evidence bundles and architecture-record checks |
| [Sealmap](https://github.com/DreamLab-AI/sealmap) | `0.4.0` · Rust | Revision-bound Rust code indexing, blast-radius analysis and verified review receipts |
| [dream-engine](https://github.com/DreamLab-AI/dream-engine) | `0.5.1` · Rust | Evidence-gated autonomous experiment and judgement crates for repository improvement |
| [prose-sanitiser](https://github.com/DreamLab-AI/prose-sanitiser) | `0.1.7` · Rust | UK English, Unicode hygiene, structure and image/document metadata auditing before publication |
| [diagram-ir](https://github.com/DreamLab-AI/diagram-ir) | `0.1.1` · Rust | Format-independent diagram intermediate representation (Mermaid, draw.io, SVG) for critique and redraw |
| [vitrine-object-sidecar](https://github.com/DreamLab-AI/vitrine-object-sidecar) | Python | Photogrammetry & 3D Gaussian Splatting object reconstruction sidecar for UOS Vitrine preservation |
| [THG-world-record-attempt](https://github.com/DreamLab-AI/THG-world-record-attempt) | Pipeline & assets | February–March 2026 Topshop SS26 generative campaign pipeline, voice prompts and VFX tracking archive |

Private estate repositories (`dreamlab-stratum`, `visionGraph`, `sidestr-estate`, `visiontouch-rs`, and retired `agentbox`) are tracked in the [repository map](docs/architecture/repository-map.md).

## How the pieces fit

```mermaid
flowchart TB
    AUTHOR["Author: Obsidian / Vellum Markdown"] --> OM["Ontomark (0.17.2)\nparse, validate, reason, compile"]
    PLUGIN["ontomark-obsidian (0.9.0)\n+ Vellum (0.6.0)"] --> AUTHOR
    OM --> BUNDLE["Versioned ontology bundles\n+ vowl-wasm (0.4.0)"]
    BUNDLE --> KG["knowledgeGraph\nnarrativegoldmine.com"]
    BUNDLE --> VC["VisionClaw\nspatial graph + governed vault CLI"]
    BUNDLE --> LOOM["Loom\ngrounded retrieval & replay"]
    POD["solid-pod-rs (0.5.0-alpha.30)\npersonal pods & WAC"] -->|"pod server"| ST["Stratum (0.1.0-alpha.31)\nagent workspaces, pods & 64 skills"]
    ST -->|"node & animation crates"| FORUM["nostr-rust-forum (1.0.0-beta.29)\ncommunity, BBS & governance"]
    ST -->|"federation telemetry"| SYS["SystemScape (0.5.1)\n3D ridges & session city"]
    FORUM -.->|"signed proposals & decisions"| VC
    FORUM --> EDGE["dreamlab-ai-website\nbranded consumer"]
    CS["Codescape\n3D code graph"] -.->|"shared wire & host patterns"| VC
    ENG["VisionCraft + Sealmap + dream-engine\nverification & measured improvements"] --> ST
    SR["sidestr-rs\ntrust ledger & value transfer"] -.->|"chain operations"| SE["sidestr-estate & mirrors"]
```

Arrows show ownership and integration seams across the estate; see the [reader's map](docs/readers-map.md), [cross-estate diagrams](docs/diagrams/estate/) and [compatibility matrix](docs/architecture/compatibility-matrix.md) for what is wired in each deployment. For the December 2026 transition from Agentbox to Stratum, see [Agentbox to Stratum](docs/diagrams/agentbox-to-stratum.md).

### How shared knowledge changes

The intended governance rule across the estate is that a shared fact changes only when an applied edit cites a human-signed decision bound to an agent's signed proposal — using the forum's event contract as the single definition:

```mermaid
sequenceDiagram
    participant A as Author or agent
    participant V as VisionClaw vault
    participant F as nostr-rust-forum
    participant H as Human reviewer
    participant N as Source note
    A->>V: vault propose (edit + consequence delta)
    V->>F: Post signed proposal and case ID
    H->>F: Sign decision for that proposal
    V->>F: Verify decision still stands
    alt Approved
        V->>N: vault apply (write note citing both events)
        A->>V: vault verify (check cryptographic stamp)
    else No valid approval
        V-->>A: Leave note unchanged
    end
```

1. **Author & inspect:** Edit Markdown notes with [Ontomark](https://github.com/DreamLab-AI/ontomark) / [ontomark-obsidian](https://github.com/DreamLab-AI/ontomark-obsidian) and inspect the inferred consequence delta.
2. **Propose & decide:** Submit a signed proposal with `vault propose` ([VisionClaw](https://github.com/DreamLab-AI/VisionClaw/tree/main/crates/vault)); a reviewer signs the decision on [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum).
3. **Apply & republish:** `vault apply` verifies the decision and stamps the note; rebuilding the corpus generation lets [Loom](https://github.com/DreamLab-AI/loom) and [knowledgeGraph](https://github.com/DreamLab-AI/knowledgeGraph) verify the updated derivations independently.

<details>
<summary><strong>Identity, reasoning and grounding: shared vocabulary</strong></summary>

- **`did:nostr` identity spine:** Derived from secp256k1 public keys. Each service enforces its own verification, authorisation, replay and key-custody policy; sharing an identifier never implies blanket capability.
- **Ontology / Knowledge graph / Reasoning / Grounding:** An *ontology* defines vocabulary and axioms; a *knowledge graph* represents facts in those terms; *reasoning* derives consequences under the engine's formal profile; *grounding* selects corpus slices for model context. None of these alone proves that an underlying premise is true. See the [terminology guide](docs/terminology.md).
- **Earlier strategy map:** ![Historical Wardley map of VisionFlow components](assets/diagrams/wardley-map.png) *(Preserved as historical context; use the repository tables above for current ownership.)*

</details>

## Build the website

The public site ([visionflow.info](https://www.visionflow.info/)) is static HTML, CSS and JavaScript with a WebGL2 mesh view. Node is required for staging and verification; there is no Rust/WASM build step in this repository.

```bash
npm ci
npm run build
# Output: website/dist/
python3 -m http.server 8000 --directory website/dist
```

Run the build and publication gates locally:

```bash
npm run check:assets
npm run test:gates
# Full browser verification also requires the Chrome/CDP sidecar (see docs/site-verification.md):
npm run verify
```

<details>
<summary><strong>What CI publishes and checks</strong></summary>

- [`deploy.yml`](.github/workflows/deploy.yml) builds [`website/static/`](website/static/) via [`website/build.sh`](website/build.sh), runs blocking checks (asset inventory, internal links, metadata, structured data, diagram baseline and drift counter against [`allowlist.json`](scripts/drift-counter/allowlist.json)) and publishes `website/dist/` to GitHub Pages (`www.visionflow.info`).
- [`estate-health.yml`](.github/workflows/estate-health.yml) collects dated public repository snapshots into [`estate-health.json`](website/static/data/estate-health.json).
- [`dream.config.json`](dream.config.json) defines this repository's local improvement evaluators.

</details>

## Working status

**Updated 27 December 2026.** This repository owns documentation, diagrams, site assets and verification gates; runtime evidence lives in each implementation repository. Read status claims alongside their revision, feature flags and host evidence ([status reconciliation](docs/architecture/status-reconciliation.md)).

| Surface | What this checkout establishes | What needs separate evidence |
|---|---|---|
| Public website | Static source, asset receipts and CI publication gates | Live deployed revision and browser journeys |
| Architecture & diagrams | Revision-stamped source maps and cross-repo diagrams | Semantic re-review after code changes; live multi-service runs |
| Shared ontology | Ontomark (`0.17.2`) compiler, derivation certificates and consumer projections | Consumer upgrades and live generation alignment |
| Governed knowledge edits | Forum decision contracts + VisionClaw `propose` / `apply` / `verify` | End-to-end live run with human attribution (development vaults allow an exception; see [current focus](docs/current-focus.md#how-shared-knowledge-changes)) |
| Agent runtime & pods | Stratum (`0.1.0-alpha.31`) + `solid-pod-rs` (`0.5.0-alpha.30`) | Host-trial ledger in [Stratum `docs/status.md`](https://github.com/DreamLab-AI/stratum/blob/main/docs/status.md) |
| Dreaming & hardware | Repository configs (`dream-engine` `0.5.1`), GPU/XR/haptics source | Scheduled host activation and target-device acceptance |

## Read the architecture

| Entry point | Use it for |
|---|---|
| [Reader's map](docs/readers-map.md) | One-page walkthrough in the order a change travels across the estate |
| [Estate README Standard](docs/README-STANDARD.md) | Shared visual grammar, repo tiers, media slots and editorial boundaries |
| [Documentation index](docs/README.md) | Requirements, protocols, engineering guides and [sovereign corpus contracts](docs/engineering/sovereign-corpus-contracts.md) |
| [Current baseline](docs/BASELINE-visionflow.md) & [ADRs](docs/adr/README.md) | Governing architecture and decision ledger |
| [Repository map](docs/architecture/repository-map.md) & [Compatibility matrix](docs/architecture/compatibility-matrix.md) | Ownership, visibility, dependency graph and cross-service seams |
| [Diagrams as code](docs/diagrams/README.md) | Revision-stamped cross-estate diagrams and narrative specs |
| [Current focus](docs/current-focus.md) & [Open-work register](docs/open-work/README.md) | Single source of truth for open work across the estate |
| [Purpose](docs/purpose.md) & [Roadmap](docs/roadmap.md) | Owner statement of intent and non-commercial research scope |

## Attribution and reuse

Maintained by [DreamLab AI](https://www.dreamlab-ai.com/) and [John O'Hare](https://github.com/jjohare); see [MAINTAINERS.md](MAINTAINERS.md). The Solid and identity lineage builds on [Melvin Carvalho](https://github.com/melvincarvalho)'s [JavaScriptSolidServer](https://github.com/JavaScriptSolidServer/JavaScriptSolidServer), DID:Nostr and [Web Ledgers](https://webledgers.org/).

Licences vary by repository (AGPL-3.0, GPL-3.0, MIT/Apache-2.0, corpus terms); consult each repository's `LICENSE` file and the [licensing map](docs/architecture/licensing.md). This repository carries no root licence grant; see [LICENSES/README.md](LICENSES/README.md).
