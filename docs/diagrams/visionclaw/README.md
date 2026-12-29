# VisionClaw Diagram Corpus — Topical Reading Guide

> [Estate Diagram Index](../README.md) · [Estate Visualisation Overview (`ET-18`)](../estate-today/18-visionclaw-visualisation.md) · [VisionClaw Visualisation System Hub](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/visualisation/README.md) · [VisionClaw Register](../REGISTER-visionclaw.md)

This reading guide groups VisionClaw's citation-verified Mermaid topic files (`VC-01`–`VC-72`) by subsystem and cross-links them to VisionClaw's user and architecture documentation.

## Visualisation, layout, GPU physics & XR

For a narrative overview of how all visualisation surfaces compose today, start at [ET-18: VisionClaw visualisation across desktop, XR, GPU physics and shared rooms](../estate-today/18-visionclaw-visualisation.md) or VisionClaw's [Visualisation System Hub](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/visualisation/README.md).

### GPU physics, forces, layering, GPU DAG & rest-when-settled

| Topic | Focus | VisionClaw docs |
|---|---|---|
| [VC-10](10-gpu-supervision-and-context-bus.md) | GPU supervision tree and shared `UnifiedGPUCompute` mutex | [Physics & GPU Engine](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/explanation/physics-gpu-engine.md) |
| [VC-11](11-physics-step-and-force-channels.md) | Per-step kernel pipeline, force channels, semantic forces | [Layouts, Forces, Layering & GPU DAG](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/layout-forces-and-gpu-dag.md) |
| [VC-12](12-simparams-abi-and-ptx.md) | 212-byte `SimParams` ABI and PTX ISA 9.0 downgrade | [GPU Wire ABI](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/GPU-wire-abi.md) |
| [VC-54](54-layout-mode-step-cadence-and-settle.md) | Single `physics.layoutMode`, ack-paced cadence, settle definitions | [Physics Parameters](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/reference/physics-parameters.md) |
| [VC-59](59-force-terms-and-where-configured.md) | Force terms, FA2/Coulomb repulsion, LinLog/Hooke springs | [Layouts, Forces, Layering & GPU DAG](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/layout-forces-and-gpu-dag.md) |
| [VC-60](60-gpu-buffer-lifecycle-and-kernel-harness.md) | Unified `graph_sized_buffers!` table, invalidation, SSSP default off | [GPU Wire ABI](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/GPU-wire-abi.md) |
| [VC-61](61-reasoner-and-node-thinning-switches.md) | Ontology constraint policy switches and `maxNodes` thinning | [Explore, Filtering & Sorting](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/filtering-nodes.md) |
| **[VC-71](71-layout-rest-limit-persistence-and-dag.md)** | **PR #223 `Travel` + `Homing` rest limit, physics-off initial layout, `saved-layout.json`, domain repulsion, semantic DAG Y-overwrite, visibility-filtered shares** | [Layouts, Forces, Layering & GPU DAG](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/layout-forces-and-gpu-dag.md) |

### Overview-first rendering, visual encoding, Explore crossfiltering & clustering

| Topic | Focus | VisionClaw docs |
|---|---|---|
| [VC-15](15-gpu-analytics.md) | Leiden/Louvain, K-Means, DBSCAN, LOF, PageRank, SSSP | [Visual Encoding, Colour & Clustering](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/visual-encoding-colour-and-clustering.md) |
| [VC-31](31-client-graph-render-pipeline.md) | Desktop R3F tree, `WebGPURenderer`/WebGL2, overview layer, fault notices | [Client Architecture](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/explanation/client-architecture.md) |
| [VC-34](34-client-features.md) | Settings sync, Ask box, Solid saved views, Memory cloud | [Desktop Navigation Guide](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/navigation-guide.md) |
| [VC-56](56-client-explore-layer.md) | Columnar node table, Explore crossfiltering, `highlightMask`, `GraphLegend` | [Explore, Filtering & Sorting](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/filtering-nodes.md) |
| [VC-57](57-control-centre-ia-and-drawer.md) | Seven-section Control Centre IA, dock dials, right drawer | [Control Centre](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/explanation/control-center.md) |
| [VC-66](66-graph-primitives-and-effects.md) | `InstancedLabels`, `GlassEdges`, `GemNodes`, `TransientBeamsLayer` | [Client Architecture](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/explanation/client-architecture.md) |
| **[VC-70](70-overview-adaptation-hulls-and-hops.md)** | **Adaptive density edges, own-colour shine, `KeepView` recovery, community core hulls & auto-Leiden, client-side BFS hops & paths** | [Visual Encoding, Colour & Clustering](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/visual-encoding-colour-and-clustering.md) |

### Interaction, pinning, XR spatial volumes, bare hands & shared rooms

| Topic | Focus | VisionClaw docs |
|---|---|---|
| [VC-13](13-broadcast-pipeline-and-websocket.md) · [VC-14](14-wire-frames-and-tag-registry.md) | V5/V3 wire frames, tag registry, broadcast pipeline | [Binary Protocol](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/reference/binary-protocol.md) |
| [VC-16](16-interaction-drag-pin-layout.md) · [VC-52](52-drag-holds-and-observation-gates.md) | `HoldRegistry` drag-holds vs explicit pins, elastic hold overlay | [Interaction, Pinning, Views & Collaboration](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/interaction-pinning-and-collaboration.md) |
| [VC-17](17-xr-presence-crate.md) · [VC-49](49-room-admission.md) | `0x43` presence frames, NIP-98 room sign-in, role admission, desk seats | [Interaction, Pinning, Views & Collaboration](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/interaction-pinning-and-collaboration.md) |
| [VC-36](36-godot-xr-client.md) · [VC-37](37-browser-xr-and-desktop-input.md) | Godot OpenXR boot, transport, SpacePilot & desktop input | [XR Architecture](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/explanation/xr-architecture.md) |
| [VC-38](38-xr-memory-cloud-internals.md) · [VC-69](69-xr-audio-and-memory-effects.md) | XR memory cloud, relayed routes, beat sync | [XR Client Spec](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/XR-client.md) |
| [VC-40](40-xr-two-backends-capability-gating.md) · [VC-44](44-xr-concurrent-backend-connections.md) | Concurrent VisionClaw + Codescape connections & capability gating | [XR Architecture](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/explanation/xr-architecture.md) |
| [VC-46](46-spatial-volume-fit-and-link-budget.md) · [VC-47](47-portal-entry-and-scaled-walkthrough.md) | Spatial volume fit, 512 cross-volume links, portals & walk-through | [Immersive XR Controls](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/immersive-controls.md) |
| [VC-51](51-xr-visual-budget-and-engine-gates.md) · [VC-53](53-xr-grab-lifetimes-and-input.md) | Overview-first without bloom, visual extras budget, per-hand grabs | [Immersive XR Controls](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/immersive-controls.md) |
| [VC-67](67-xr-controls-and-queries.md) · [VC-68](68-xr-render-and-embodiment.md) | XR HUD, visual pattern query builder, `RenderStore`, agent embodiment | [XR Architecture](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/explanation/xr-architecture.md) |
| **[VC-72](72-xr-bare-hands-six-places-collaboration-and-splats.md)** | **Quest bare hands & `HeldView`, gesture/two-press guards, Hold-to-Talk, Six Places & 6–66 m rooms, desktop+headset rooms & `CrowdView`, Gaussian splats, L3 core pinning** | [Immersive XR Controls](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/immersive-controls.md) |

## Core backend, ontology, governance & Codescape

- **Backend, auth & storage:** `VC-01`–`VC-09`, `VC-18`, `VC-19`, `VC-62`–`VC-65`
- **Ontology, corpus, provenance & elevation:** `VC-20`–`VC-28`, `VC-30`, `VC-32`, `VC-33`, `VC-35`, `VC-41`, `VC-48`, `VC-50`, `VC-55`, `VC-58`
- **Codescape integration:** `VC-39`, `VC-42`, `VC-43`, `VC-45`
