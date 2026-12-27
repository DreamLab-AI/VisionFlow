# Repository Map

**Status:** Source-reviewed map; deployment acceptance is separate
**Reviewed:** 2026-12-20, after the agent runtime moved from Agentbox to Stratum ([ADR-2026](../adr/ADR-2026-agentbox-to-stratum.md)). Visibility, archive state and last push were read with `gh repo view` on that date. Earlier reviews: initial map 2026-05-20; sidestr 2026-10-01; dream-engine and dream-machine 2026-10-15; visiontouch-rs 2026-10-17; Codescape 2026-10-19; sealmap and VisionCraft 2026-11-05.

VisionFlow is a federated ecosystem. No single repository contains the whole runtime. Version numbers are deliberately left out of this page: the [nightly health snapshot](../../website/static/data/estate-health.json) records each roster repository's latest release, and the releases themselves are the authority.

## Where the repositories are

Identify a repository by its GitHub owner and name, not by a local path.

- **In a Stratum workspace** (the agent runtime since December 2026), the operator mounts selected checkouts at `/projects/<name>`. VisionClaw is mounted as `/projects/AR-AI-Knowledge-Graph`, its former repository name (GitHub redirects `DreamLab-AI/AR-AI-Knowledge-Graph` to `DreamLab-AI/VisionClaw`). Which repositories are mounted is the operator's choice per node; a repository missing from `/projects` is not mounted, which says nothing about whether it exists.
- **The names the diagrams cite.** Diagram topics and some scripts still cite sibling paths in the older layout, where every repository sat beside VisionFlow: `../project/` for VisionClaw, `../project/agentbox/` for Agentbox, `../<name>/` for the rest (the table in `scripts/diagram-index-gen.cjs`). These are logical names, kept so that stamped citations stay readable. They are not paths on a Stratum node. To resolve them, map `project` to `AR-AI-Knowledge-Graph` and every other name to `/projects/<name>`.
- **Older documents** use `~/workspace/<repo>` and `/home/devuser/workspace/…`. Those were Agentbox container paths and do not exist in a Stratum workspace.

## Estate repositories

| Repository (GitHub) | Visibility | Diagram name | Role | Primary docs entry |
|---|---|---|---|---|
| [DreamLab-AI/VisionFlow](https://github.com/DreamLab-AI/VisionFlow) | public | (this repository) | Ecosystem guide, public website, coordination architecture, the open-work register | `README.md`, [`docs/purpose.md`](../purpose.md), [`docs/current-focus.md`](../current-focus.md) |
| [DreamLab-AI/VisionClaw](https://github.com/DreamLab-AI/VisionClaw) | public | `project` | Knowledge engineering, OWL + SHACL reasoning, W3C PROV-O provenance, GPU graph physics, XR, MCP tools, broker kernel/REST/ACSP integration and agent-event beam renderer (gluon deferred; legacy BrokerActor is not the current implementation). Formerly `AR-AI-Knowledge-Graph`; mounted under that name. Its `.gitmodules` still declares `agentbox` and `codescape` submodules | `README.md`; the earlier PRD-010/014/015 documents are under `docs/archive/prd/` and `archive/visionclaw-process/` |
| [DreamLab-AI/stratum](https://github.com/DreamLab-AI/stratum) | public | `stratum` | **The agent runtime.** Operator-run nodes that give agents isolated workspaces and members their own Solid pods, with `did:nostr` identity, owner-signed grants and approved applications run as jobs. Pre-release (`0.1.0-alpha.N`); its decision register is `docs/design/ADR.md` (D01 onward) | `README.md`, `docs/status.md`, `docs/design/ADR.md`, its own diagram corpus `docs/diagrams/` |
| [DreamLab-AI/dreamlab-stratum](https://github.com/DreamLab-AI/dreamlab-stratum) | private | — | DreamLab's own Stratum deployment: providers, sidecars, skills, clients, jobs and the node profile. The counterpart for Stratum of what dreamlab-ai-website is for the forum kit | `README.md`, `SKILL-MIGRATION.md`, `docs/runbooks/` |
| [DreamLab-AI/solid-pod-rs](https://github.com/DreamLab-AI/solid-pod-rs) | public | `solid-pod-rs` | Solid/JSS foundation library and server: LDP, WAC, NIP-98, DID:Nostr, git pods. Stratum builds `solid-pod-rs-server` from its crates.io release with default features | `README.md`, `crates/solid-pod-rs/docs/explanation/ecosystem-integration.md`, `crates/solid-pod-rs/GAP-ANALYSIS.md` |
| [DreamLab-AI/nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum) | public | `nostr-rust-forum` | Forum kit, Cloudflare Workers, passkey auth, relay, governance UI. Its client core depends on Stratum's published `stratum-node-core` and `stratum-animation` crates | `README.md`, `docs/architecture.md`, `docs/consumer-surface-map.md` |
| [DreamLab-AI/dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website) | public | `dreamlab-ai-website` | DreamLab branded deployment and operator overlay for the forum kit | `README.md`, `forum-config/` docs |
| [DreamLab-AI/ontomark](https://github.com/DreamLab-AI/ontomark) | public | `ontomark` | Shared Markdown-ontology toolchain (MIT OR Apache-2.0): `ontomark` CLI, compiler, parser, model, reasoner, ingest, `whelk-el`, the portable engine for the Obsidian plugin, and the estate temporal contract (`conformance/temporal/`); sole producer of visionGraph's machine artefacts (ADR-OM-005) | `README.md`, `docs/HANDOFF.md`, `docs/adr/` |
| [DreamLab-AI/ontomark-obsidian](https://github.com/DreamLab-AI/ontomark-obsidian) | public | `ontomark-obsidian` | Standalone Obsidian desktop plugin over the ontomark WASM engine, pinned by `engine.json`: offline OWL 2 EL reasoning, in-note SPARQL, an ontology graph and diff-reviewed frontmatter edits | `README.md`, `engine.json` |
| [DreamLab-AI/visionGraph](https://github.com/DreamLab-AI/visionGraph) | private | `visionGraph` | Authoring vault and publishing pipeline for narrativegoldmine.com; its `publish.yml` builds the corpus explorer against the published vowl-wasm bundle | `README.md`, `.github/workflows/publish.yml` |
| [DreamLab-AI/knowledgeGraph](https://github.com/DreamLab-AI/knowledgeGraph) | public | `knowledgeGraph` | Published public knowledge-graph corpus and Pages host for narrativegoldmine.com (ODbL-1.0 data, AGPL-3.0 pipeline); content is pushed by visionGraph | `README.md` |
| [DreamLab-AI/vowl-wasm](https://github.com/DreamLab-AI/vowl-wasm) | public | `vowl-wasm` | Ontology visualisation WASM engine (clean-room Rust reimplementation of the VOWL notation, MIT): OWL parsing, Barnes-Hut and SIMD force layout, render data; consumed by the corpus explorer | `README.md` |
| [DreamLab-AI/loom](https://github.com/DreamLab-AI/loom) | public | `loom` | Rust grounding facade: retrieval and context assembly behind a model-swappable serving interface; generation-identity consumer contract | `README.md` |
| [DreamLab-AI/sidestr-rs](https://github.com/DreamLab-AI/sidestr-rs) | public | `sidestr-rs` | Rust port of Melvin Carvalho's sidestr sidechains (AGPL-3.0-only): header families, consensus, Nostr, wallets, level-2 rounds, Hitch channels and agent payments. A library, not a running service | `README.md` |
| [DreamLab-AI/sidestr-estate](https://github.com/DreamLab-AI/sidestr-estate) | private | — | Operations for the estate's two sidestr chains and the forum's poker bots: chain documents, pinned upstream code, producer, mirror and faucet scripts. Block production still uses the pinned upstream JavaScript producer. Took over this role from Agentbox's `config/sidechain`; its decision records were imported from Agentbox on 19 December 2026 | `README.md` |
| [DreamLab-AI/sidestr-dreamlab](https://github.com/DreamLab-AI/sidestr-dreamlab) and [sidestr-dreamlab-txbt4](https://github.com/DreamLab-AI/sidestr-dreamlab-txbt4) | public | — | Public mirrors of the block files of `sidestr:dreamlab` and `sidestr:dreamlab-txbt4`, pushed by sidestr-estate | `README.md` |
| [DreamLab-AI/agentbox](https://github.com/DreamLab-AI/agentbox) | **private** | `project/agentbox` | **Retired as the agent runtime.** The Nix-built agent container the estate used until December 2026; made private on 19 December 2026 and kept for jobs not yet moved. Its 47 diagram topics in `docs/diagrams/agentbox/` are a historical record. Mounted on this node only as a clone inside the VisionClaw checkout | not readable without access; see [ADR-2026](../adr/ADR-2026-agentbox-to-stratum.md) |

## Supporting and historical scope

The [health roster](../../scripts/estate-health/roster.json) is the authoritative list for nightly health collection, not a declaration that every repository is deployed together. Agentbox is not on it. The [dated audit](../estate-review/2026-09-07-estate-audit.md) and [Git/ADR census](../estate-review/evidence/2026-09-07/estate-inventory.md) cover supporting source and historical obligations without adopting unrelated workspace projects.

| Repository (GitHub) | Visibility | Scope |
|---|---|---|
| [DreamLab-AI/dream-engine](https://github.com/DreamLab-AI/dream-engine) | public | Roster component: the Rust judgement and loop crates (`pairwise-gate`, `failure-fingerprint`, `dream-gate`, `dream-core`, `dream-cli`), MIT OR Apache-2.0, published on crates.io. Not a fork (`isFork: false`); the roster's "fork of ruvnet/dream-machine" wording is wrong. Its consumer was Agentbox's `services/dream-engine` adapter, which went with Agentbox. A Stratum job package for the nightly roster exists in dreamlab-stratum (`jobs/dream-roster`); the migration record of 19 December 2026 says no live schedule was changed, so no nightly dream cycle is documented as running under Stratum. Diagram corpus: `docs/diagrams/dream-engine/` |
| [DreamLab-AI/dream-machine](https://github.com/DreamLab-AI/dream-machine) | public, **archived** | The former TypeScript fork of ruvnet/dream-machine, renamed from DreamLab-AI/dream-engine; history only |
| [DreamLab-AI/dream-artefacts](https://github.com/DreamLab-AI/dream-artefacts) | private | Archive of dream-cycle night artefacts: reports, candidate patches, gate decisions and evaluator receipts |
| [DreamLab-AI/codescape](https://github.com/DreamLab-AI/codescape) | public | Code-graph repository extracted from VisionClaw under [ADR-2143](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md) and mounted back into VisionClaw as the `codescape/` submodule. `codescape-model` and `codescape-collab` are MIT OR Apache-2.0 and published on crates.io; ingest, layout, server and the desktop client are AGPL-3.0-only. The agent-activity hook was an Agentbox branch (agentbox ADR-2144) and has no Stratum counterpart. Source and CI do not establish headset or GPU acceptance |
| [DreamLab-AI/sealmap](https://github.com/DreamLab-AI/sealmap) | public | Roster component: Rust code maps and review evidence for diagrams-as-code corpora, published on crates.io. Stratum's skill catalogue carries a `sealmap-review` skill; the scheduled diagram review that Agentbox ran has not been set up under Stratum. Diagram corpus: `docs/diagrams/sealmap/` |
| [DreamLab-AI/visioncraft](https://github.com/DreamLab-AI/visioncraft) | public | Roster component: expectation-driven development method, contracts and skill, published on crates.io; carried as a skill in Stratum's catalogue. Diagrams: `docs/diagrams/visioncraft/` |
| [DreamLab-AI/vellum-markdown-editor](https://github.com/DreamLab-AI/vellum-markdown-editor) | public | VS Code Markdown editor with Pele-rendered diagrams (GPL-3.0, a modified fork of thinh-vu/vscode-markdown-editor) |
| [DreamLab-AI/systemscape](https://github.com/DreamLab-AI/systemscape) | public | Local, read-only 3D terminal landscapes for system telemetry and agent work history; Stratum's `stratum-telemetry` crate can emit opt-in counts for it |
| [DreamLab-AI/jev-research](https://github.com/DreamLab-AI/jev-research) | private | Jev / System One research notes |
| [DreamLab-AI/prose-sanitiser](https://github.com/DreamLab-AI/prose-sanitiser) | public | Roster tool: published crate; invocation and publication integration must be traced separately |
| [DreamLab-AI/diagram-ir](https://github.com/DreamLab-AI/diagram-ir) | public | Roster diagram tool: published crate; availability does not prove the topic-tree gate calls it |
| [DreamLab-AI/WasmVOWL](https://github.com/DreamLab-AI/WasmVOWL) | public | Roster component: retained standalone demo, not an alias for the published vowl-wasm engine or embedded explorers |
| [DreamLab-AI/visiontouch-rs](https://github.com/DreamLab-AI/visiontouch-rs) | private | Supporting study (proof of principle, no economic use): clean-room Rust host stack for a lawfully owned haptic arm; node-grab input into VisionClaw is a future integration ([ADR-2017](../adr/ADR-2017-haptic-input-device-is-a-supporting-study.md)) |
| [DreamLab-AI/vitrine-object-sidecar](https://github.com/DreamLab-AI/vitrine-object-sidecar) | public | Object-level 3D reconstruction sidecar for the UOS Vitrine preservation pipeline; diagram area `vitrine-object-sidecar` (VO) |
| [DreamLab-AI/THG-world-record-attempt](https://github.com/DreamLab-AI/THG-world-record-attempt) | public | February 2026 campaign scripts and March 2026 VFX tracking package; diagram area `thg-world-record-attempt` (TH) |
| [ruvnet/RuVector](https://github.com/ruvnet/ruvector) | public, upstream | Consumed dependency. On a Stratum node a RuVector Postgres instance holds the node's shared memory pool; the registry crates and that service are distinct identities |
| [ruvnet/RuView](https://github.com/ruvnet/RuView) | public, upstream | Optional sensing product and dependency review; simulation and firmware source do not establish hardware acceptance |
| [JavaScriptSolidServer/podkey](https://github.com/JavaScriptSolidServer/podkey) | public, upstream | An upstream dependency, mounted on DreamLab's node; not an estate repository |
| [DreamLab-AI/factrail](https://github.com/DreamLab-AI/factrail), [DreamLab-AI/selvedge](https://github.com/DreamLab-AI/selvedge) | public | Rust tools (context compaction; model-file verification). Whether they belong to the estate has not been decided |
| Logseq history (`project4`, `logseq`) | — | Archived publisher lineage; no repository under either name was found under DreamLab-AI on 2026-12-20. The current authoring and publishing owner is visionGraph |

## Dependency direction

```mermaid
flowchart TB
    VF["VisionFlow\ncoordination docs"]
    VC["VisionClaw\nknowledge engineering"]
    ST["Stratum\nagent runtime and member pods"]
    DS["dreamlab-stratum\nDreamLab's deployment (private)"]
    AB["agentbox\nretired runtime (private, history)"]
    SPR["solid-pod-rs\nSolid foundation"]
    NRF["nostr-rust-forum\nforum kit"]
    DLW["dreamlab-ai-website\nbranded deployment"]
    VW["vowl-wasm\nVOWL WASM engine (MIT)"]
    KG["knowledgeGraph\npublished corpus + pipeline"]
    VG["visionGraph\nauthoring vault + narrativegoldmine.com"]
    VT["visiontouch-rs\nhaptic input (proof of principle)"]
    CS["Codescape\ncode-graph 3D view"]
    GR["Graphicle\ncode-graph extraction (external)"]
    SE["sidestr-estate\nchain operations (private)"]
    SRS["sidestr-rs\nchain libraries"]

    SPR -->|"pod server, crates.io release"| ST
    SPR --> VC
    SPR --> NRF
    ST -->|"published node crates"| NRF
    ST --> DS
    NRF --> DLW
    SRS --> SE
    VW --> VG
    VW --> KG
    VG -->|"publish corpus artefacts"| KG
    VG -->|"ontology release producer"| VC
    NRF -.->|"governance event contract, application acceptance partial"| VC
    AB -.->|"replaced by"| ST

    VF -.-> VC
    VF -.-> ST
    VF -.-> SPR
    VF -.-> NRF
    VF -.-> DLW
    VF -.-> VW
    VF -.-> KG
    VF -.-> VG
    VF -.-> VT
    VC -->|"hosts compose service, V3/V5 wire, runtime PTX"| CS
    GR -->|"extraction library, pinned rev"| CS
    VF -.-> CS
```

The Agentbox edges this diagram used to draw (agent-event ingestion into VisionClaw, broker REST and ACSP integration, relay and pod seams with the forum, the Codescape activity hook) described Agentbox. Whether Stratum takes each of them over is not recorded; they are left out rather than redrawn onto Stratum.

## Ownership rule

Protocol primitives should have one source of truth:

| Primitive | Preferred owner |
|---|---|
| Solid LDP, WAC, WebID, pod storage | solid-pod-rs |
| DID:Nostr document/resolution primitives | solid-pod-rs or a shared crate extracted from it |
| NIP-98 verification and replay contract | shared crate, using the most complete implementation as reference |
| Agent Control Surface kinds `31400-31405` | nostr-rust-forum, with schema consumed by VisionClaw (Agentbox consumed it until December 2026) |
| Judgment Broker domain | VisionClaw kernel and current adapters; legacy actor name is not runtime proof |
| Operator deployment config | dreamlab-ai-website for DreamLab's forum deployment, dreamlab-stratum for DreamLab's Stratum nodes; per-operator overlays elsewhere |
