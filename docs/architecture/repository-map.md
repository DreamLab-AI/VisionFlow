# Repository Map

**Status:** Source-reviewed map; deployment acceptance is separate
**Reviewed:** 2026-10-17 (initial map 2026-05-20; sidestr row refreshed 2026-10-01; dream-engine and dream-machine rows refreshed 2026-10-15; visiontouch-rs row added 2026-10-17; Codescape row and edges added 2026-10-19; sealmap and VisionCraft rows added and Dream Engine corpus note updated 2026-11-05)

VisionFlow is a federated ecosystem. No single repository contains the whole runtime.

| Repository | Local path | Role | Primary docs entry |
|---|---|---|---|
| VisionFlow | `../VisionFlow` | Ecosystem guide, public website, coordination architecture | `README.md`, `docs/ecosystem-map.md` |
| VisionClaw | `../project` | Knowledge engineering, OWL + SHACL reasoning, W3C PROV-O provenance, GPU graph physics, XR, MCP tools, broker kernel/REST/ACSP integration and agent-event beam renderer (gluon deferred; legacy BrokerActor is not the current implementation) | `README.md`, `docs/PRD-010-did-nostr-mesh-federation.md`, `docs/PRD-014-ecosystem-productionisation.md`, `docs/PRD-015-ecosystem-code-hygiene.md` |
| agentbox | `../project/agentbox` | Sovereign agent runtime, Nix container, skills/tools, Solid pod and Nostr bridge | `README.md`, `docs/developer/ecosystem.md`, `docs/developer/identity-mesh.md` |
| solid-pod-rs | `../solid-pod-rs` | Solid/JSS foundation library and server: LDP, WAC, NIP-98, DID:Nostr, git pods | `README.md`, `crates/solid-pod-rs/docs/explanation/ecosystem-integration.md`, `crates/solid-pod-rs/GAP-ANALYSIS.md` |
| nostr-rust-forum | `../nostr-rust-forum` | Forum kit, Cloudflare Workers, passkey auth, relay, governance UI | `README.md`, `docs/architecture.md`, `docs/consumer-surface-map.md` |
| dreamlab-ai-website | `../dreamlab-ai-website` | DreamLab branded deployment and operator overlay for forum kit | `README.md`, `forum-config/` docs |
| vowl-wasm | `../vowl-wasm` | Ontology visualisation WASM engine (clean-room Rust reimplementation of the VOWL notation, MIT, outside the AGPL boundary): OWL parsing, Barnes-Hut and SIMD force layout, render data; consumed by the corpus explorer; NGG1 and markdown-ontology paths feature-gated | `README.md` |
| knowledgeGraph | `../knowledgeGraph` | Published public knowledge graph corpus and build pipeline (ODbL-1.0 data, AGPL-3.0 pipeline); the OWL 2 TBox VisionClaw renders and the Loom grounds on; explorer frontend consumes vowl-wasm | `README.md` |
| sidestr-rs | `../sidestr-rs` | Rust port of Melvin Carvalho's sidestr sidechains: seven published AGPL crates for both header families, consensus, Nostr, wallets, level-2 rounds, Hitch channels and agent payments; activated assets, pools and prediction markets; an unpublished EVM rule. It is a library estate component, not a running substrate. The live `sidestr:dreamlab` instance and its interim JavaScript producer stay in agentbox `config/sidechain` (agentbox ADR-2112). | `README.md` |
| ontomark | `../ontomark` | Shared Markdown-ontology toolchain (MIT OR Apache-2.0): `ontomark` CLI (`build`, `validate`, `migrate`), `ontomark-compile`, `ontomark-parse`/`-model`/`-reason`/`-ingest`, `whelk-el`, portable engine for the Obsidian plugin; sole producer of visionGraph's machine artefacts (ADR-OM-005) | `README.md`, `docs/HANDOFF.md`, `docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md` |
| ontomark-obsidian | `../ontomark-obsidian` | Standalone Obsidian desktop plugin (MIT OR Apache-2.0) over the ontomark WASM engine, pinned by `engine.json`: offline OWL 2 EL reasoning, in-note SPARQL, an ontology graph and diff-reviewed frontmatter edits; optional model-assisted ingest. Released as 0.3.3 | `README.md`, `engine.json` |
| visionGraph | `../visionGraph` | Authoring vault and publishing pipeline for narrativegoldmine.com; its `publish.yml` builds the corpus explorer against the published vowl-wasm bundle (a publishing consumer; other explorer copies remain distinct) | `README.md`, `.github/workflows/publish.yml` |

## Supporting and historical scope

The [health roster](../../scripts/estate-health/roster.json) is the authoritative list for nightly health collection, not a declaration that every repository is deployed together. The [dated audit](../estate-review/2026-09-07-estate-audit.md) and [Git/ADR census](../estate-review/evidence/2026-09-07/estate-inventory.md) cover supporting source and historical obligations without adopting unrelated workspace projects.

| Repository | Local path | Scope |
|---|---|---|
| Stratum | `../stratum` | Operator-run nodes for agent workspaces and member-owned Solid pods. [Architecture diagrams](../diagrams/stratum/) and default-branch CI in the nightly roster |
| Loom | `../loom` | Roster component: Rust grounding facade; declared sibling RuVector dependency and generation-identity consumer contract |
| Dream Engine | `../dream-engine` | Roster component: the extracted Rust judgement and loop crates (`pairwise-gate`, `failure-fingerprint`, `dream-gate`, `dream-core`, `dream-cli`), MIT OR Apache-2.0, whose diagram corpus moved into the estate master record (`docs/diagrams/dream-engine/`, DE-07 to DE-14) on 2026-11-05. Public (`main` 5578a24 on 2026-10-16) with all five crates published on crates.io at 0.1.0; Agentbox's AGPL-3.0-only `services/dream-engine` adapter consumes `dream-core` and `dream-gate` at `=0.1.0` from the registry (agentbox ADR-2141), merged on agentbox main (PR 28, aa9b094c3); the image rebuild is pending. The roster row still describes the former fork until it is corrected |
| dream-machine | `../dream-machine` | Archived: the former TypeScript fork of ruvnet/dream-machine, renamed from DreamLab-AI/dream-engine; toolkit and Darwin evaluator history only, not the running engine |
| WasmVOWL | `../WasmVOWL` | Roster component: retained standalone demo, not an alias for the published vowl-wasm engine or embedded explorers |
| vitrine-object-sidecar | `../vitrine-object-sidecar` | Object-level 3D reconstruction sidecar for the UOS Vitrine preservation pipeline; diagram area `vitrine-object-sidecar` (VO) |
| THG-world-record-attempt | `../THG-world-record-attempt` | February 2026 campaign scripts and March 2026 VFX tracking package; diagram area `thg-world-record-attempt` (TH) |
| prose-sanitiser | `../prose-sanitiser` | Roster tool package; invocation and publication integration must be traced separately |
| diagram-ir | `../diagram-ir` | Roster diagram tool package; availability does not prove the topic-tree gate calls it |
| RuVector | `../ruvector` | Consumed dependency source; local core, registry crates and Agentbox Postgres image are distinct identities |
| RuView | `../RuView` | Optional sensing product/dependency review; simulation and firmware source do not establish hardware acceptance |
| Codescape | `../codescape` | Public code-graph repository, born as a VisionClaw section and extracted under [ADR-2143](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md) (mounted back into VisionClaw as the `codescape/` submodule). Five crates: `codescape-model` and `codescape-collab` are MIT OR Apache-2.0 and published on crates.io at 0.1.0; ingest, layout, server and the desktop client are AGPL-3.0-only. The CPU layout runs standalone; the CUDA engine drives VisionClaw's `visionclaw_unified` PTX, and the deploy contract is VisionClaw-shaped. The agent-activity hook (agentbox ADR-2144) is on branch `feat/codescape-activity-sink`, not agentbox `main`. Source and CI do not establish headset or GPU acceptance |
| sealmap | `../sealmap` | Roster component: public Rust code maps and review evidence for diagrams-as-code corpora (`sealmap` 0.4.0 and its crates on crates.io), used by the estate's diagram review (agentbox ADR-2131) and VisionCraft's CI. Its own diagram corpus moved into the estate master record (`docs/diagrams/sealmap/`, SM-01 to SM-21) on 2026-11-05 |
| VisionCraft | `../visioncraft` | Roster component: public expectation-driven development method, contracts and skill (`visioncraft` 0.2.0 on crates.io), pinned and baked by agentbox; browser-targeted logic defaults to Rust compiled to WebAssembly. Diagrams: `docs/diagrams/visioncraft/` (VK-NN); its own `docs/diagrams/generated/` is `sealmap generate` output |
| visiontouch-rs | `../visiontouch-rs` | Private supporting study (proof of principle, no economic use): clean-room Rust host stack for a lawfully owned haptic arm; source and offline tests do not establish hardware acceptance or delivered force; node-grab input into VisionClaw is a future integration ([ADR-2017](../adr/ADR-2017-haptic-input-device-is-a-supporting-study.md)) |
| Logseq history | `../project4` (`../logseq` alias) | Archived publisher lineage; current authoring/publishing owner is visionGraph |

## Dependency Direction

```mermaid
flowchart TB
    VF["VisionFlow\ncoordination docs"]
    VC["VisionClaw\nknowledge engineering"]
    AB["agentbox\nagent runtime"]
    SPR["solid-pod-rs\nSolid foundation"]
    NRF["nostr-rust-forum\nforum kit"]
    DLW["dreamlab-ai-website\nbranded deployment"]
    VW["vowl-wasm\nVOWL WASM engine (MIT)"]
    KG["knowledgeGraph\npublished corpus + pipeline"]
    VG["visionGraph\nauthoring vault + narrativegoldmine.com"]
    VT["visiontouch-rs\nhaptic input (proof of principle)"]
    CS["Codescape\ncode-graph 3D view"]
    GR["Graphicle\ncode-graph extraction (external)"]

    SPR --> VC
    SPR --> AB
    SPR --> NRF
    NRF --> DLW
    VW --> VG
    VW --> KG
    VG -->|"publish corpus artefacts"| KG
    VG -->|"ontology release producer"| VC

    AB -->|"agent-event ingestion"| VC
    VC -->|"broker REST and ACSP integration"| AB
    NRF -.->|"governance event contract, application acceptance partial"| VC
    AB -.->|"relay and pod seams, federation join points deferred"| NRF

    VF -.-> VC
    VF -.-> AB
    VF -.-> SPR
    VF -.-> NRF
    VF -.-> DLW
    VF -.-> VW
    VF -.-> KG
    VF -.-> VG
    VF -.-> VT
    VC -->|"hosts compose service, V3/V5 wire, runtime PTX"| CS
    GR -->|"extraction library, pinned rev"| CS
    AB -.->|"ADR-2144 activity hook, branch only"| CS
    VF -.-> CS
```

## Ownership Rule

Protocol primitives should have one source of truth:

| Primitive | Preferred owner |
|---|---|
| Solid LDP, WAC, WebID, pod storage | solid-pod-rs |
| DID:Nostr document/resolution primitives | solid-pod-rs or a shared crate extracted from it |
| NIP-98 verification and replay contract | shared crate, using the most complete implementation as reference |
| Agent Control Surface kinds `31400-31405` | nostr-rust-forum, with schema consumed by agentbox and VisionClaw |
| Judgment Broker domain | VisionClaw kernel and current adapters; legacy actor name is not runtime proof |
| Operator deployment config | dreamlab-ai-website for DreamLab production; per-operator overlays elsewhere |
