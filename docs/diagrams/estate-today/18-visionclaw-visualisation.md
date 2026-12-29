---
id: ET-18
title: VisionClaw visualisation across desktop, XR, GPU physics and shared rooms
area: estate-today
governing:
  - ../project/docs/GPU-wire-abi.md
  - ../project/docs/XR-client.md
  - ../project/docs/PROTOCOL-registry.md
adrs: [ADR-2135, ADR-2140, ADR-2141, ADR-2158, ADR-2159, ADR-2164, ADR-2166, ADR-2169, ADR-2170, ADR-2172, ADR-2178, ADR-2179, ADR-2181, ADR-2182, ADR-2183, ADR-2184, ADR-2185, ADR-2186, ADR-2188, ADR-2189, ADR-2191, ADR-2206, ADR-2237, ADR-2239, ADR-2240, ADR-2241, ADR-2242, ADR-2243, ADR-2244, ADR-2252, ADR-2255, ADR-2256, ADR-2260, ADR-2262, ADR-2263, ADR-2264, ADR-2268, ADR-2269, ADR-2270, ADR-2271, ADR-2272, ADR-2273]
sources:
  - ../project/crates/visionclaw-gpu/src/cuda_sources/visionclaw_unified.cu
  - ../project/crates/visionclaw-gpu/src/cuda_sources/semantic_forces.cu
  - ../project/src/actors/gpu/force_compute_actor.rs
  - ../project/src/actors/gpu/hold_registry.rs
  - ../project/src/actors/gpu/saved_layout.rs
  - ../project/src/actors/gpu/display_projection.rs
  - ../project/src/actors/physics_orchestrator_actor.rs
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/src/services/share_contents.rs
  - ../project/client/src/features/graph/overview/edgeDensity.ts
  - ../project/client/src/features/graph/overview/OverviewEdgeNotice.tsx
  - ../project/client/src/rendering/materials/nodeGlow.ts
  - ../project/client/src/features/graph/components/ClusterHulls.tsx
  - ../project/client/src/features/graph/utils/communityLabels.ts
  - ../project/client/src/features/graph/paths/linkPaths.ts
  - ../project/client/src/features/graph/components/KeepView.tsx
  - ../project/client/src/features/room-presence/RoomStrip.tsx
  - ../project/client/src/features/room-presence/RoomMarks.tsx
  - ../project/client/src/features/splats/SplatScene.tsx
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/scripts/hand_input.gd
  - ../project/xr-client/scripts/held_view.gd
  - ../project/xr-client/scripts/second_press.gd
  - ../project/xr-client/scripts/voice_control.gd
  - ../project/xr-client/scripts/hud_ia.gd
  - ../project/xr-client/scripts/room_size.gd
  - ../project/xr-client/scripts/room_marks.gd
  - ../project/xr-client/scripts/crowd_view.gd
  - ../project/xr-client/scripts/badge_room.gd
  - ../project/xr-client/scripts/start_spot.gd
  - ../project/xr-client/scripts/space_portals.gd
  - ../project/xr-client/scripts/splat_volume.gd
  - ../project/xr-client/rust/src/hand_gesture.rs
  - ../project/xr-client/rust/src/thread_cpu.rs
verified_commit: {visionclaw: 6a262f1b40a553fc481c44ada9e4081479c93628}
---

This sub-page gives an estate-level view of VisionClaw's spatial visualisation system as implemented at `6a262f1b40` across the CUDA GPU engine, the desktop browser client, and the Godot 4.8-beta2 OpenXR headset client.

**Companion user documentation in VisionClaw:** [VisionClaw Visualisation System Hub](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/visualisation/README.md) · [Layouts, Forces, Layering & GPU DAG](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/layout-forces-and-gpu-dag.md) · [Visual Encoding, Colour & Clustering](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/visual-encoding-colour-and-clustering.md) · [Explore, Filtering & Sorting](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/filtering-nodes.md) · [Interaction, Pinning, Views & Collaboration](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/interaction-pinning-and-collaboration.md) · [Immersive XR Controls](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/how-to/features/immersive-controls.md).  
**Deep citation-verified topic files in this corpus:** [VisionClaw Diagram Reading Guide](../visionclaw/README.md) · [VC-70](../visionclaw/70-overview-adaptation-hulls-and-hops.md) · [VC-71](../visionclaw/71-layout-rest-limit-persistence-and-dag.md) · [VC-72](../visionclaw/72-xr-bare-hands-six-places-collaboration-and-splats.md).

## ET-18.1 One GPU simulation feeding two native surfaces

```mermaid
flowchart TB
    subgraph GPU["Server CUDA Physics & Analytics (56 kernels, 6 .cu files)"]
        SIM["212 B SimParams + 5 device globals<br/>LinLog/Hooke, domain repulsion, GPU DAG, semantic forces"]
        ANA["Host Leiden/Louvain (auto 8 s on load)<br/>GPU K-Means/DBSCAN/LPA/LOF/PageRank/SSSP + Tarjan cycles"]
        REST["Travel + Homing Rest Judge & saved-layout.json<br/>Physics-off runs 1 initial layout (<=2400 steps)"]
        PROJ["Separated 3-Body Triangle (SEPARATION=190)<br/>Exact inverse unproject_point for drags/pins"]
        SIM --> PROJ
        ANA --> SIM
        REST --> SIM
    end

    WIRE["/wss V5 Binary (52 B V3 records, ack chunks)<br/>/ws/presence 0x43 @ 30 Hz + /wss/agent-events 0x23"]
    PROJ --> WIRE

    subgraph DESK["Desktop Browser (WebGPURenderer / WebGL2)"]
        DOV["Overview sprites (4 px) -> 4,096 gems<br/>Density-scaled edges, own-colour glow, fixed labels"]
        DEXP["25-column (+ degree) node table + Explore crossfiltering<br/>Highlight mask grey-out, CSV export, client BFS hops/paths"]
        DROOM["7-Section Control Centre, RoomStrip & RoomMarks<br/>Solid Pod views, SplatScene, KeepView recovery"]
    end

    subgraph XR["Immersive XR (Godot 4.8-beta2 + godot-rust + OpenXR)"]
        XVOL["SpatialVolumes & Portals (6-66 m rooms)<br/>Knowledge, Ontology, Codescape, Splat + cross-volume links"]
        XOV["Overview-First (No Bloom, gl_compatibility)<br/>3 px impostors -> 80 gems, 1.5 px ribbons, 1-call SDF labels"]
        XIN["Single & Dual-Node Trigger Grabs + Both-Grip Box Manip<br/>Quest bare hands, Six Places HUD, CrowdView & L3 core pinning"]
    end

    WIRE --> DESK
    WIRE --> XR
```

Both clients consume the same V5 full-snapshot stream while maintaining independent cameras, encodings, filters, and transforms. Live physics requires CUDA; there is no CPU physics fallback.

| Element | Where | Symbol |
|---|---|---|
| Core GPU kernels & globals | `visionclaw:crates/visionclaw-gpu/src/cuda_sources/visionclaw_unified.cu` | `write_node_force`, `integrate_pass_kernel`, `g_force_settings` |
| Semantic DAG Y-overwrite | `visionclaw:crates/visionclaw-gpu/src/cuda_sources/semantic_forces.cu` | `apply_dag_force`, `sf_scatter_add_forces` |
| Rest judge, initial layout & holds | `visionclaw:src/actors/gpu/force_compute_actor.rs` | `Travel`, `Homing`, `may_rest`, `INITIAL_LAYOUT_STEPS` |
| Layout persistence across restarts | `visionclaw:src/actors/gpu/saved_layout.rs` | `capture`, `read`, `write`, `place_beside_neighbours` |
| Triangle projection & inverse | `visionclaw:src/actors/gpu/display_projection.rs` | `unproject_point` |
| Auto-Leiden grouping on load | `visionclaw:src/actors/graph_service_supervisor.rs` | `VISIONCLAW_AUTO_COMMUNITY_ENABLED` |

## ET-18.2 Overview-first rendering, columnar encoding, hulls and client hops

```mermaid
flowchart LR
    LOAD["Graph Load + V5 Inline Analytics<br/>cluster, community, centrality, anomaly"] --> TAB["Columnar Table & Auto-Leiden<br/>25 typed columns (+ degree); 16 Colour-By (+ scheme), 6 Size-By (+ none)"]
    TAB --> MASK["Highlight Mask (grey-out by default)<br/>Search, Timeline, Histogram, Category, Legend, nodeFilter"]
    TAB --> HULL["Community Core Hulls & Grounded Names<br/>freshness >=90%, GPU outlines, bridge emphasis"]
    TAB --> HOPS["Client-Side BFS Hops & Shortest Paths<br/>Local undirected BFS + low-degree tie-break (PathLine)"]
    MASK --> EDGES["Adaptive Overview Edges<br/>35% coverage cap, length fade 50-150 px, OverviewEdgeNotice"]
    MASK --> NODES["Sprites -> Close-Zoom Gems<br/>Own-colour glow (ADR-2273); emphasis bloom on desktop, no bloom in XR"]
    HULL --> NODES
    HOPS --> NODES
```

Every interactive filter, colour pick, legend isolate, and hop-distance overlay runs locally in the viewer's client without touching the server simulation or disturbing colleagues. See [VC-70](../visionclaw/70-overview-adaptation-hulls-and-hops.md) and [VC-56](../visionclaw/56-client-explore-layer.md) for the line-cited mechanics.

| Element | Where | Symbol |
|---|---|---|
| Density-aware overview edges | `visionclaw:client/src/features/graph/overview/edgeDensity.ts` | `DENSITY_TARGET_COVERAGE`, `SELECTION_BACKGROUND_SCALE` |
| Explicit edge truncation notice | `visionclaw:client/src/features/graph/overview/OverviewEdgeNotice.tsx` | `OverviewEdgeNotice` |
| Own-colour node shine | `visionclaw:client/src/rendering/materials/nodeGlow.ts` | `applyOwnColourGlow` |
| Community core hulls & labels | `visionclaw:client/src/features/graph/components/ClusterHulls.tsx`, `client/src/features/graph/utils/communityLabels.ts` | `ClusterHulls`, `planCommunityLayers`, `acceptLabels` |
| Client-side BFS hops & paths | `visionclaw:client/src/features/graph/paths/linkPaths.ts` | `linkDistances`, `shortestPath` |
| Context-loss view recovery | `visionclaw:client/src/features/graph/components/KeepView.tsx` | `KeepView` |

## ET-18.3 Single and dual-node holds, explicit pins and rest-when-settled

```mermaid
sequenceDiagram
    autonumber
    participant USER as Desktop Drag or XR Hand 1 and 2
    participant HR as HoldRegistry
    participant GPU as CUDA Integrate and Force Pass
    participant REST as Travel and Homing Judge

    USER->>HR: nodeDragStart (max 2 holds per client, first holder wins)
    HR->>GPU: pinned_mask = 2 (HOLD_MASK_HELD), Verlet + 20x springs + 0.3 follow
    USER->>HR: nodeDragEnd (never pins on release)
    HR->>GPU: mask -> 0 (or 1 if explicitly pinned via metadataId)
    HR->>REST: register released node in Homing, 2 s settle window + 0.05 impulse
    loop While Homing non-empty or Travel > 1.0
        REST->>GPU: continue physics ticks (bypasses stability early-exit)
    end
    REST->>GPU: auto-pause once settled for equilibriumCheckFrames and save layout
```

Explicit pinning (`nodePin` / `nodeUnpin`, mask `1`) is separated from transient dragging (mask `2`) across both clients and survives graph reloads via `metadataId` renumbering. In XR, holding two distinct nodes with both triggers stretches the live graph while both-grip volume manipulation stays mutually exclusive. See [VC-52](../visionclaw/52-drag-holds-and-observation-gates.md), [VC-53](../visionclaw/53-xr-grab-lifetimes-and-input.md), and [VC-71](../visionclaw/71-layout-rest-limit-persistence-and-dag.md).

| Element | Where | Symbol |
|---|---|---|
| Holds vs explicit pins | `visionclaw:src/actors/gpu/hold_registry.rs` | `HoldRegistry`, `renumber` |
| Travel & Homing rest gates | `visionclaw:src/actors/gpu/force_compute_actor.rs`, `src/actors/physics_orchestrator_actor.rs` | `Travel`, `Homing`, `may_rest`, `check_equilibrium_and_auto_pause` |
| XR dual-node grab & grip manip | `visionclaw:xr-client/scripts/graph_scene.gd` | `_begin_grab`, `_update_two_hand_manip`, `DRAG_ARM_SEC` |
| Live visibility-filtered shares | `visionclaw:src/services/share_contents.rs` | `as_of_today`, `sweep_expired_shares_every` |

## ET-18.4 Immersive XR volumes, bare hands, Six Places and desktop-plus-headset rooms

```mermaid
flowchart TB
    subgraph INPUT["XR Input & Safety Guards"]
        BARE["Quest Bare Hands (26 joints)<br/>hand_input.gd + hand_gesture.rs -> virtual controllers<br/>1-call HeldView bones & rays"]
        GUARD["Gesture Guards (ADR-2263)<br/>0.3 s / 5 cm drag arm + SecondPress (600 ms - 6 s)<br/>Hold-to-Talk moves wearer only (ADR-2262)"]
        BARE --> GUARD
    end

    subgraph SPACES["Spatial Volumes, Portals & Splats"]
        RING["Volume Ring -> Enterable 6-66 m Room (default 60 m)<br/>Up to 8 live portals (1 membrane call), 512 cross-volume links"]
        SPLAT["Gaussian Splat Volume (CPU radix-sorted quads)<br/>Optional merged walkable Splat + Ontology cube (ADR-2178)"]
        HUD["Six Places HUD (Show, Find, Agents, Room, Layout, Settings)<br/>Mapped to 7 desktop sections via ia.json"]
    end

    subgraph COLLAB["Shared Room (Desktop + Headset)"]
        ADM["NIP-98 Signed Room Entry & Role Recheck (1 s)"]
        PEERS["Fixed Metric PeersRoot (0x43 @ 30 Hz)<br/>StartSpot (>=0.9 m), CrowdView (5 full people / 10 agents), BadgeRoom"]
        DESKC["Desktop RoomStrip (/wss) + RoomMarks<br/>Coloured rings on held/selected nodes + live headset visors (NodeSight)"]
        ADM --> PEERS
        ADM --> DESKC
    end

    GUARD --> SPACES
    SPACES --- COLLAB
```

Multi-user LiveKit spatial voice calls remain deferred (`ADR-2160`); headset voice is private Hold-to-Talk navigation and NIP-46-confirmed task proposals. See [VC-49](../visionclaw/49-room-admission.md), [VC-67](../visionclaw/67-xr-controls-and-queries.md), and [VC-72](../visionclaw/72-xr-bare-hands-six-places-collaboration-and-splats.md).

| Element | Where | Symbol |
|---|---|---|
| Bare hands & 1-call hand mesh | `visionclaw:xr-client/scripts/hand_input.gd`, `xr-client/rust/src/hand_gesture.rs`, `xr-client/scripts/held_view.gd` | `is_bare`, `HandGestures`, `show_hand`, `flush` |
| Two-press & Hold-to-Talk guards | `visionclaw:xr-client/scripts/second_press.gd`, `xr-client/scripts/voice_control.gd` | `MIN_GAP_MS`, `SEEN_FRAMES`, `WITHOUT_ENCRYPTION` |
| Six Places, portals & room size | `visionclaw:xr-client/scripts/hud_ia.gd`, `xr-client/scripts/space_portals.gd`, `xr-client/scripts/room_size.gd` | `SECTION_IDS`, `portal_layout`, `MERGED_SCALES`, `grown` |
| Gaussian splat volumes | `visionclaw:xr-client/scripts/splat_volume.gd`, `client/src/features/splats/SplatScene.tsx` | `TIER_COUNTS`, `SplatScene` |
| Shared rooms & crowd batching | `visionclaw:client/src/features/room-presence/RoomStrip.tsx`, `client/src/features/room-presence/RoomMarks.tsx`, `xr-client/scripts/room_marks.gd`, `xr-client/scripts/crowd_view.gd`, `xr-client/scripts/badge_room.gd`, `xr-client/scripts/start_spot.gd` | `RoomStrip`, `RoomMarks`, `MAX_MARKS`, `FULL_PEOPLE`, `BETTER_AFTER_SEC`, `CLEAR_M` |
| Linux L3 core-group pinning | `visionclaw:xr-client/rust/src/thread_cpu.rs`, `xr-client/scripts/graph_scene.gd` | `pin_current_thread_to_l3`, `_stay_near_the_cache` |
