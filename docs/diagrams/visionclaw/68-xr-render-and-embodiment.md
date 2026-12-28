---
id: VC-68
title: XR render data, native classes and agent embodiment
area: visionclaw
governing:
  - ../project/docs/XR-client.md
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2032, ADR-2033, ADR-2034, ADR-2035, ADR-2036, ADR-2039, ADR-2076, ADR-2079, ADR-2107, ADR-2108, ADR-2109, ADR-2133, ADR-2134, ADR-2135, ADR-2141, ADR-2142, ADR-2143, ADR-2186, ADR-2188, ADR-2189]
sources:
  - ../project/docs/XR-client.md
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/scripts/hud.gd
  - ../project/xr-client/rust/src/lib.rs
  - ../project/xr-client/rust/src/binary_protocol.rs
  - ../project/xr-client/rust/src/render_store.rs
  - ../project/xr-client/rust/src/presence.rs
  - ../project/xr-client/rust/src/signer.rs
  - ../project/xr-client/rust/src/webrtc_audio.rs
  - ../project/xr-client/rust/Cargo.toml
  - ../project/src/actors/gpu/force_compute_actor.rs
  - ../project/xr-client/rust/src/avatar_state.rs
  - ../project/xr-client/rust/src/gaze.rs
  - ../project/xr-client/rust/src/interaction.rs
  - ../project/xr-client/rust/src/lod.rs
  - ../project/xr-client/rust/src/proxemics.rs
  - ../project/xr-client/rust/src/selection.rs
  - ../project/xr-client/scripts/agent_avatar.gd
  - ../project/xr-client/scripts/agent_choreography.gd
  - ../project/xr-client/scripts/agent_role.gd
  - ../project/xr-client/scripts/agent_effects.gd
  - ../project/docs/adr/ADR-2109-xr-agent-embodiment-single-pose-owner-and-demo-via-ingest.md
  - ../project/xr-client/rust/src/render_store_pack.rs
  - ../project/xr-client/rust/src/frame_budget.rs
  - ../project/xr-client/rust/src/memory_cloud.rs
  - ../project/xr-client/rust/src/memory_route.rs
  - ../project/xr-client/rust/src/memory_query.rs
  - ../project/xr-client/rust/src/cloud_frame.rs
  - ../project/xr-client/rust/src/pulse.rs
  - ../project/xr-client/scripts/node_lod.gd
  - ../project/xr-client/scripts/graph_parity.gd
  - ../project/src/actors/gpu/display_projection.rs
  - ../project/crates/visionclaw-tri-layout/src/lib.rs
  - ../project/crates/visionclaw-tri-layout/src/drift.rs
  - ../project/xr-client/scripts/connection_volume_source.gd
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
aliases:
  VC-36.7: VC-68.1
  VC-36.13: VC-68.2
  VC-36.21: VC-68.3
  VC-36.22: VC-68.4
  VC-36.23: VC-68.5
  VC-36.24: VC-68.6
  VC-36.26: VC-68.7
  VC-36.27: VC-68.8
---

## VC-68.1 RenderStore instance packing and the stride-16 invariant (ADR-2034)

```mermaid
sequenceDiagram
    autonumber
    participant GD as graph_scene.gd _physics_process<br/>xr-client/scripts/graph_scene.gd:3060
    participant PV as _pack_volumes<br/>xr-client/scripts/graph_scene.gd:1759
    participant CV as ConnectionVolumeSource.pack<br/>xr-client/scripts/connection_volume_source.gd:147
    participant UB as _update_beam_multimesh<br/>xr-client/scripts/graph_scene.gd:3630
    participant RS as build_edge_buffer<br/>xr-client/rust/src/render_store.rs:2096
    participant SC as edge_style_code<br/>xr-client/rust/src/render_store.rs:132
    participant MM as each volume's own Edges and Ribbons MultiMesh<br/>use_custom_data = true

    Note over RS: NODE_STRIDE = 20 (12 transform + 4 colour + 4 custom) render_store.rs:108<br/>EDGE_STRIDE = 12 (semantic-plane edges, uniform tint) render_store.rs:120<br/>EDGE_STRIDE_TYPED = 16 (12 transform + 4 INSTANCE_CUSTOM) render_store.rs:124
    GD->>PV: _pack_volumes() every physics frame graph_scene.gd:3115
    loop each volume, overlay last graph_scene.gd:1766-1771
        alt volume hidden or its connection offline
            PV->>CV: clear_instances(), nothing packed graph_scene.gd:1777-1781
        else
            PV->>CV: pack(eye, node and edge ratios, this volume's near caps, near radii)<br/>graph_scene.gd:1782-1785
            CV->>CV: set_pack_slot(mask) so two volumes on one client keep separate plans<br/>connection_volume_source.gd:153-154, :78-80
            CV->>RS: build_node_buffer_lod, then build_edge_buffer_lod(content_pairs, ...)<br/>connection_volume_source.gd:158-166
            Note over CV,RS: content_pairs is this volume's own edges, both ends in its class mask,<br/>heaviest first, re-read every 0.25 s or on a new generation connection_volume_source.gd:124-139
        end
    end
    loop each drawn edge
        RS->>SC: edge_style_code(edge_type)
        SC-->>RS: 2 subclass/taxonomy - 1 typed - 0 untyped
        Note right of SC: local-name match after last / # or :<br/>case-insensitive render_store.rs:126-134
        RS->>RS: pack 12 transform floats + custom[r,g,b,a=style]
    end
    RS-->>CV: near cylinders, far tier read back via ribbon_edge_buffer()<br/>binary_protocol.rs:2136 binary_protocol.rs:2216
    CV->>MM: NodeLod.assign_stride(edges, ebuf, EDGE_STRIDE) and the same for ribbons<br/>connection_volume_source.gd:167-168
    Note over CV,MM: ADR-2034 INVARIANT: divide by 16, never 12. EDGE_STRIDE = 16 here<br/>(connection_volume_source.gd:31-32) and assign_stride sizes instance_count from<br/>buf.size() / stride before the single buffer assignment (xr-client/scripts/node_lod.gd:65-75).<br/>A /12 divisor mis-sizes instance_count, set_buffer rejects EVERY frame and all edges<br/>vanish (regression 63d9bb9b8)
    Note over GD,PV: Both node and edge packs run on EVERY physics frame, no longer on alternating<br/>frames at 45 Hz, because the Rust pack plans make the pair cost about 1 ms<br/>at 13k nodes and 20k edges graph_scene.gd:3111-3116, render_store_pack.rs:1-12.<br/>The scene's own NodesMulti and EdgesMulti are only templates now and stay empty<br/>graph_scene.gd:1427-1432
    GD->>UB: _update_beam_multimesh() graph_scene.gd:3124
    alt agent_multi, its multimesh or _binary_client missing, or no build_beam_buffer
        UB-->>GD: return (BREAK) graph_scene.gd:3631-3634
    end
    UB->>RS: build_beam_buffer(EDGE_WORLD_RADIUS / (BEAM_MESH_RADIUS * _graph_scale)) graph_scene.gd:3637-3638
    RS->>RS: source = the published embodiment anchor, and nothing else
    Note over RS: ADR-2109 INVARIANT: the beam starts at the BODY the user sees.<br/>build_beam_buffer reads only agent_anchors: an agent with no anchor has<br/>NO beam, and an agent id is never looked up as a graph node.<br/>Anchors are visual-only, positions and physics untouched.<br/>render_store.rs:2183-2187, render_store.rs:2210-2212, set_agent_anchors render_store.rs:1161
    RS-->>UB: agent-to-target beams, same stride 16, custom r = action code, g/b = taper, a = status code<br/>render_store.rs:2178-2179
    UB->>UB: count = buf.size() / 16 graph_scene.gd:3640
    UB->>MM: GraphRoot/AgentMulti instance_count + buffer graph_scene.gd:3641-3644
    Note over UB: ADR-2034 server-which/client-where: the server owns WHICH node<br/>an agent works on plus status. The capsule room-position and the<br/>work-beam geometry are client concerns. Beam count = live<br/>working/blocked agents (tens), so this runs every frame.<br/>Beams use only the VisionClaw client (_binary_client), never Codescape.
```

## VC-68.2 gdext class surface (GDScript composes, Rust owns the wire)

```mermaid
classDiagram
    class VisionclawXrExtension {
        <<gdextension>>
        on_level_init(InitLevel) : xr-client/rust/src/lib.rs:79
        init_tracing at InitLevel::Scene : xr-client/rust/src/lib.rs:89
    }
    class BinaryProtocolClient {
        base RefCounted : binary_protocol.rs:1221
        poll()
        build_edge_buffer(pairs, radius)
        build_beam_buffer(radius)
        last_agent_action_age_ms() : binary_protocol.rs:1868
    }
    class PresenceClientNode {
        base RefCounted : presence.rs:448
        handshake challenge-auth-joined
        0x43 pose - 0x44 agent co-presence
    }
    class NostrAuth {
        base RefCounted : signer.rs:208
        from_secret_hex(hex) : signer.rs:35
        generate() ephemeral : signer.rs:55
        nip98_authenticate_json(url, method) : signer.rs:126
        nip98_http_authorization(url, method) : signer.rs:138
    }
    class XrInteraction {
        base RefCounted : interaction.rs:122
        hand ray cast + pinch detection
        HandRay, TargetCandidate, RaycastHit : interaction.rs:28
    }
    class GazeTracker {
        base RefCounted : gaze.rs:215
        GazeResolver, OneEuroFilter : gaze.rs:115
        degrades eye-gaze to head when unsupported
    }
    class SelectionArbiterNode {
        base RefCounted : selection.rs:436
        three-resolver arbiter selection.rs:240
        DwellCharger, SelectionConfig : selection.rs:125
    }
    class ProxemicsSolver {
        base RefCounted : proxemics.rs:203
        Hall's-zones arc solver
    }
    class AgentAvatarNode {
        base RefCounted : avatar_state.rs:455
        per-agent activity + gaze attention
    }
    class LodPolicy {
        base RefCounted : lod.rs:379
        distance-bucket LOD
    }
    class SpatialVoiceRouter {
        base RefCounted : webrtc_audio.rs:141
        SpatialVoiceRouterCore : webrtc_audio.rs:43
        ListenerTransform, VoiceTrackState : webrtc_audio.rs:30
    }
    class RenderStore {
        plain struct : render_store.rs:524
        NODE_STRIDE 20 - EDGE_STRIDE 12 - EDGE_STRIDE_TYPED 16
    }
    VisionclawXrExtension --> BinaryProtocolClient
    VisionclawXrExtension --> PresenceClientNode
    VisionclawXrExtension --> NostrAuth
    VisionclawXrExtension --> XrInteraction
    VisionclawXrExtension --> GazeTracker
    VisionclawXrExtension --> SelectionArbiterNode
    VisionclawXrExtension --> ProxemicsSolver
    VisionclawXrExtension --> AgentAvatarNode
    VisionclawXrExtension --> LodPolicy
    VisionclawXrExtension --> SpatialVoiceRouter
    BinaryProtocolClient --> RenderStore
    PresenceClientNode --> NostrAuth
    SpatialVoiceRouter --> AgentAvatarNode
```

## VC-68.3 Registry to embodiment, the ~4 Hz reconcile (ADR-2109)

```mermaid
sequenceDiagram
    autonumber
    participant PR as _process label cadence<br/>xr-client/scripts/graph_scene.gd:3145
    participant RC as _reconcile_embodiment<br/>xr-client/scripts/graph_scene.gd:4236
    participant BP as BinaryProtocolClient registry<br/>xr-client/rust/src/binary_protocol.rs:1221
    participant SP as _spawn_work_agent<br/>xr-client/scripts/graph_scene.gd:4295
    participant CH as AgentChoreography.add_agent<br/>xr-client/scripts/agent_choreography.gd:81
    participant RL as AgentRole.infer<br/>xr-client/scripts/agent_role.gd:62
    participant DS as _despawn_work_agent<br/>xr-client/scripts/graph_scene.gd:4333

    PR->>RC: every LABEL_UPDATE_SEC (~4 Hz), alongside the proximity labels
    RC->>BP: agent_ids()
    loop each id in the Rust registry
        alt not yet embodied
            RC->>SP: _spawn_work_agent(id, "agent_<id>")
            SP->>SP: instantiate AgentAvatar under AgentsRoot/AgentSpawner<br/>xr-client/scripts/graph_scene.gd:1168
            Note over SP: ADR-2109 INVARIANT: embodiments hang off the UNIT-SCALE<br/>AgentsRoot,<br/>never under GraphRoot. Under GraphRoot they inherited the<br/>fit scale and<br/>a 0.15 m orb rendered as about 5 mm. graph_scene.gd:1167,<br/>graph_scene.gd:1169
            SP->>RL: infer(display_name, "")
            RL-->>SP: architect, analyst, coder, reviewer, tester, optimizer or<br/>generic<br/>xr-client/scripts/agent_role.gd:18
            SP->>SP: place at _drift_rest_slot(wire_id, cursor), alpha 0<br/>xr-client/scripts/graph_scene.gd:4320
            SP->>CH: add_agent(sid, rim, 0.0, rim)
        end
        RC->>BP: agent_status, agent_target_node, agent_task
        RC->>CH: update_registry(sid, status, has_target, target_id,<br/>target_world)<br/>xr-client/scripts/agent_choreography.gd:131
        Note over RC,CH: to_global converts the streamed server position to world<br/>metres<br/>graph_scene.gd:4210. Server owns WHICH node, status and<br/>task, the<br/>client owns WHERE in the room (ADR-140 motion-authority<br/>split).
        opt role still generic
            RC->>RL: infer(display_name, task) - a live agent may reveal its role in the task line
        end
    end
    loop each embodied id no longer in the registry
        RC->>DS: _despawn_work_agent(id) - remove record, clear its work ring, free the node
    end
    RC->>RC: _apply_drift_rest_slots() - step_agent_drift, then<br/>set_rim_slot(sid, centroid plus drift)<br/>graph_scene.gd:4274 graph_scene.gd:4282
    Note over RC: ADR-2135 INVARIANT: the layout is always separated, so a<br/>work agent rests at the triangle centroid<br/>(server origin) plus its activity drift on a 0.18 m ring by<br/>slot index, and a new agent materialises there.<br/>The old front-facing rim arc around the fitted bounds is<br/>deleted. The scene still only chooses the slot,<br/>agent_choreography.gd stays the sole pose writer<br/>graph_scene.gd:4287 graph_scene.gd:4133,<br/>binary_protocol.rs:1908
    Note over RC: DEBT: the rim vocabulary outlived the geometry - RIM_SLOTS,<br/>_rim_slot_cursor, the rim_index meta and<br/>AgentChoreography.set_rim_slot all now name the drift rest<br/>slot graph_scene.gd:4129 graph_scene.gd:4142<br/>graph_scene.gd:4318 agent_choreography.gd:124
    Note over RC: DEBT: the reconcile walks the whole registry every tick and<br/>rebuilds<br/>nothing incrementally. That is cheap at swarm scale (tens)<br/>and would not<br/>be at graph scale. graph_scene.gd:4236
```

## VC-68.4 The single pose owner, one embodiment's phase machine

```mermaid
stateDiagram-v2
    [*] --> Materialise
    Materialise --> Edge: settled and status already done
    Materialise --> Travel: settled and live with a target
    Materialise --> Rest: settled but idle or no target
    Travel --> Arrive: move finished, arrive event
    Arrive --> Work: ARRIVE_SEC elapsed
    Work --> Travel: registry target changed, hand-off
    Work --> Edge: status becomes done
    Arrive --> Edge: status becomes done
    Travel --> Edge: done transition from the registry
    Rest --> Edge: done transition from the registry
    Work --> Rest: target lost or status idle
    Arrive --> Rest: target lost or status idle
    Edge --> Travel: named again, live with a target
    Edge --> Rest: no longer done and not live
    Rest --> Travel: live again with a target
    note right of Work
        agent_choreography.gd is the SOLE writer of a work-layer
        embodiment's position and alpha. tick agent_choreography.gd:149
        pose agent_choreography.gd:155, applied graph_scene.gd:4408
        phases PH_MATERIALISE to PH_REST agent_choreography.gd:30-35
        transitions _after_settled :232-238, _check_work_transitions :246-255,
        done from update_registry :144-145, edge run exit :307-313, rest exit :258-261
        INVARIANT the proxemics arc places CONVERSATION-layer avatars only
        graph_scene.gd:4082, graph_scene.gd:4380
        INVARIANT nudge targets, idle radial drift and random graph points
        are deleted and must not return, ADR-2109 Consequences
        ADR-2135 activity drift moves only the REST SLOT, never a pose:
        graph_scene.gd:4282, Invariant 8 docs/XR-client.md:1264
    end note
    note left of Edge
        DONE RULE shared with the desktop (ADR-2135, ADR-2109):
        r0 + (edge - r0) * easeOutCubic(elapsed / 30 s) from the centre
        EDGE_SECONDS 30.0 agent_choreography.gd:50, run :306-323
        stops at the scene edge or the head-exclusion sphere, whichever is nearer :318
        holds when the edge is unknown agent_choreography.gd:314-316
        TRAVEL_SPEED 0.32 m per second agent_choreography.gd:45
        SLOT_DISTANCE 0.32 m off the node agent_choreography.gd:56
        HEAD_EXCLUSION 1.0 m agent_choreography.gd:59
        ALPHA_FADED 0.3 for Edge and Rest, agents stay selectable
        agent_choreography.gd:60, :296, :346
        Rest relaxes onto the drift rest slot :352-358
        Reduced motion replaces travel with fade, relocate, fade
        agent_choreography.gd:63, :382-396
        The 30 s evidence TTL is the other exit from working
        render_store.rs:1062
    end note
```

**Drift:** the earlier Complete and Park phases, `COMPLETE_SEC`, `ALPHA_PARKED` and the `park` event are gone at this stamp. A done agent now runs to the scene edge (`xr-client/scripts/agent_choreography.gd:282-298`) and a lapsed one rests on its slot (`xr-client/scripts/agent_choreography.gd:342-347`). The cross-client constant is pinned by `tests/unit/test_agent_edge_run.gd`, per the header at `xr-client/scripts/agent_choreography.gd:20-28`.

## VC-68.5 Demo mode is one server-side producer of 0x23 frames that the headset only controls and mirrors (ADR-2109 D5, ADR-2142)

```mermaid
sequenceDiagram
    autonumber
    participant HD as Swarm tab Start Agent Demo<br/>xr-client/scripts/hud.gd:1378
    participant GP as GraphParity<br/>xr-client/scripts/graph_parity.gd:134
    participant GS as _post_demo<br/>xr-client/scripts/graph_scene.gd:5565
    participant SV as server agents demo<br/>POST and GET /api/agents/demo
    participant BP as BinaryProtocolClient<br/>xr-client/rust/src/binary_protocol.rs:1989
    participant ST as RenderStore agent registry<br/>xr-client/rust/src/render_store.rs:944

    HD->>GP: control_pressed("toggle_demo") graph_parity.gd:134
    GP->>GS: _post_demo(not _demo_running) graph_parity.gd:137-138
    GS->>GS: _gate_for_volume(_focused_volume, BackendCaps.DEMO) refuses it on a backend without the<br/>route graph_scene.gd:5568, gate at graph_scene.gd:2256
    GS->>SV: POST {running: bool} with a NIP-98 header graph_scene.gd:5573
    Note over SV: the demo is produced ONCE, on the server: six agents on the<br/>reserved ids 0x80000000 | 0xD001..0xD006 send ordinary 0x23<br/>frames to EVERY client,<br/>so the headset and the browser see the same agents working<br/>the same nodes. The former client-side AgentDemoDirector<br/>GDScript and its tests are deleted.<br/>docs/adr/ADR-2109-xr-agent-embodiment-single-pose-owner-and-demo-via-ingest.md:146-153
    SV-->>BP: 0x23 frames over /wss, ingested like any agent action (the<br/>SAME door a live swarm uses)
    BP->>ST: record_agent_action
    GS->>GP: _on_demo_completed, apply_demo_body(body) on a 2xx graph_scene.gd:5581
    alt server refused or unreachable
        GS-->>HD: flash_notice with the server error, for example an empty<br/>graph graph_scene.gd:5587-5593
    end
    loop every DEMO_POLL_SEC 4.0
        GP->>SV: GET /api/agents/demo graph_parity.gd:404, graph_parity.gd:421
        SV-->>GP: running true or false, parse_demo_status graph_parity.gd:366
        GP->>GP: apply_demo_body adopts the SERVER state, so a demo started<br/>from the browser reads as running here graph_parity.gd:386
    end
    opt the demo has just STOPPED, from either client
        GP->>BP: retire_agents(DEMO_AGENT_IDS) for exactly the six reserved<br/>ids graph_parity.gd:393-397, binary_protocol.rs:1989
        BP->>ST: remove record and anchor outright render_store.rs:1220
        GP->>GS: _reconcile_embodiment() at once, real agents untouched graph_parity.gd:398-399
    end
    Note over GS,ST: ADR-2109 INVARIANT: no fake position frames, no demo branch<br/>in rendering or protocol. The scene only names the six<br/>agents through demo_role_name (graph_scene.gd:4189)<br/>and the synthetic agents carry NO demo marker in frames,<br/>roster rows or payloads, provenance is the reserved id range<br/>alone.<br/>A demo regression is therefore a production regression.
    Note over BP: server_clock_ms is no longer a producer dependency on the<br/>headset because timestamps come from the server, it is still<br/>exposed binary_protocol.rs:2006
```

**What it shows.** The headset holds only the HUD button and a mirror of the server's demo state. The producer, the six reserved agent ids and the timestamps all live on the server, so both clients see one demo.

**Why it is this way.** The demo used to exist once per client and each copy fed only its own screen. ADR-2142 made it one server-side producer and the 2026-10-19 amendment to ADR-2109 records that D5 ("demo via ingest" from a client director) no longer matches the code while D1-D4 and D6 hold.

## VC-68.6 What an embodied agent is made of, and the effects that follow it

```mermaid
flowchart TB
    subgraph body["Body - one AgentAvatar under AgentsRoot"]
        CORE["Faceted core, CORE_RADIUS 0.14 m<br/>xr-client/scripts/agent_avatar.gd:52"]
        FRAME["Procedural role frame, six shapes plus generic hoop<br/>frame_mesh caches per role<br/>xr-client/scripts/agent_role.gd:80"]
        PTR["Pointer cone, POINTER_LENGTH 0.09 m, aimed at the target<br/>xr-client/scripts/agent_avatar.gd:53, set_aim agent_avatar.gd:267"]
        BADGE["World-size badge, two-letter role code plus name<br/>set_work_identity xr-client/scripts/agent_avatar.gd:240"]
        CAP["Task caption, shown only while announcing or selected<br/>set_caption_visible xr-client/scripts/agent_avatar.gd:227"]
    end
    subgraph fx["Work cues - AgentEffects under AgentEffectsRoot"]
        RING["Pulsing ring on the node being worked<br/>set_ring xr-client/scripts/agent_effects.gd:104"]
        BEADS["Hand-off packet beads on a straight line between the previous and the new target node<br/>send_packets xr-client/scripts/agent_effects.gd:86 xr-client/scripts/agent_choreography.gd:268-271"]
        FLASH["600 ms arrival flash on the body<br/>flash xr-client/scripts/agent_avatar.gd:219"]
        BURST["Completion burst<br/>burst xr-client/scripts/agent_effects.gd:118"]
        BEAM["Work beam on GraphRoot/AgentMulti, origin at the anchor, built each frame from the registry<br/>working or blocked agents only, and only when the target is in the drawn set<br/>xr-client/rust/src/render_store.rs:2191 xr-client/rust/src/render_store.rs:2203-2206 xr-client/rust/src/render_store.rs:2210-2212"]
        POSE["Per-frame pose from the single pose owner: ring only while working with a target<br/>xr-client/scripts/graph_scene.gd:4423-4426"]
    end
    EV["_choreo.take_events drains depart, arrive, handoff and complete - there is no park event now<br/>xr-client/scripts/agent_choreography.gd:174 emitted at xr-client/scripts/agent_choreography.gd:298 xr-client/scripts/agent_choreography.gd:269 xr-client/scripts/agent_choreography.gd:279 xr-client/scripts/agent_choreography.gd:408<br/>the scene consumes only complete, handoff and arrive, depart is ignored<br/>xr-client/scripts/graph_scene.gd:4440-4454"]
    RM["Reduced motion default ON: beads, flash and hover suppressed<br/>xr-client/scripts/graph_scene.gd:4350"]
    TOG["Agents layer toggle hides AgentsRoot, AgentEffectsRoot and the Rust agent-type MultiMesh via set_type_visible 2,<br/>then forces a draw-list rebuild, which also drops beams to hidden targets<br/>choreography, registry, handles and physics keep running<br/>xr-client/scripts/graph_scene.gd:2494 xr-client/scripts/graph_scene.gd:2501 xr-client/scripts/graph_scene.gd:2504"]
    CORE --> FRAME --> PTR --> BADGE --> CAP
    CAP --> EV
    EV -->|"handoff"| BEADS
    EV -->|"arrive"| FLASH
    EV -->|"complete"| BURST
    CAP --> POSE --> RING
    CAP --> BEAM
    BURST --> RM
    RING --> RM
    BEAM --> RM --> TOG
    TOG --> INV["INVARIANT: anchors are visual only. set_agent_anchors never<br/>touches node positions or physics. An agent with no anchor has NO beam:<br/>the old fallback to a streamed node position is removed, and an agent id is never read as a node id.<br/>xr-client/rust/src/render_store.rs:1161 xr-client/rust/src/render_store.rs:2183-2187 xr-client/rust/src/render_store.rs:2210-2212"]
```

**Drift:** the comments at `xr-client/scripts/graph_scene.gd:4445` ("travels the real edge") and `xr-client/scripts/agent_effects.gd:84` ("along a real edge") describe an edge route, but the hand-off event carries only two world points (`xr-client/scripts/agent_choreography.gd:268-271`) and `send_packets` interpolates between them (`xr-client/scripts/agent_effects.gd:93-97`).

## VC-68.7 The separated triangle, from the server projection to an agent's rest slot (ADR-2135)

```mermaid
flowchart TB
    TRI["visionclaw-tri-layout is the single definition of the geometry:<br/>knowledge, ontology and memory on the vertices of a ground-plane triangle, agents at the centroid<br/>crates/visionclaw-tri-layout/src/lib.rs:1 crates/visionclaw-tri-layout/src/lib.rs:106 (SEPARATION)"]
    SRV["server display projection, always on since the operator decision of 2026-10-08<br/>src/actors/gpu/display_projection.rs:110 src/actors/gpu/display_projection.rs:190"]
    FCA["ForceComputeActor calls project_display on every broadcast<br/>src/actors/gpu/force_compute_actor.rs:27 src/actors/gpu/force_compute_actor.rs:2507"]
    DRIFT["each action credits the vertex of the body it touched, credit halves over time and the agent falls back<br/>to the centroid, the offset recomputed from the current frame<br/>crates/visionclaw-tri-layout/src/drift.rs:1 crates/visionclaw-tri-layout/src/drift.rs:66 crates/visionclaw-tri-layout/src/drift.rs:133"]
    CLI["xr-client links the same crate<br/>xr-client/rust/Cargo.toml:24"]
    BPC["BinaryProtocolClient.agent_drift_offset, fed by applied 0x23 actions and memory flashes<br/>xr-client/rust/src/binary_protocol.rs:1908"]
    SLOT["_apply_drift_rest_slots moves the slot, _drift_rest_slot adds the ring spread<br/>xr-client/scripts/graph_scene.gd:4274 xr-client/scripts/graph_scene.gd:4287"]
    CH["AgentChoreography.set_rim_slot, still the only pose writer<br/>xr-client/scripts/agent_choreography.gd:124"]

    TRI --> SRV --> FCA
    TRI --> DRIFT
    TRI --> CLI --> BPC
    DRIFT --> BPC --> SLOT --> CH

    N1["Replaces the dual-disc projection that lived in force_compute_actor.rs: GraphPopulation, the centroid helper, the<br/>per-node projection and DISC_RIM_RADIUS moved to display_projection.rs, and dual-disc is now an option on top of the<br/>triangle, adding the rim clamp src/actors/gpu/display_projection.rs:30 src/actors/gpu/display_projection.rs:70"]
    N2["INVARIANT: ADR-2109 deleted the idle radial drift as a pose writer and ADR-2135 reintroduces a drift only as the rest slot<br/>a pose parks at. ADR-2109 records that its decision holds because the choreography still writes every pose<br/>docs/adr/ADR-2109-xr-agent-embodiment-single-pose-owner-and-demo-via-ingest.md:33 docs/adr/ADR-2109-xr-agent-embodiment-single-pose-owner-and-demo-via-ingest.md:136"]
    CH --> N2
    SRV --> N1
```

**What it shows.** One geometry crate feeds the server's display projection and
the headset's agent rest positions, so the room and the desktop agree where the
knowledge graph, the ontology and the memory cloud sit.

**Why it is this way.** The operator fixed the layout as always separated on
2026-10-08 (`src/actors/gpu/force_compute_actor.rs:2349-2354`, ADR-2135), so the
earlier front-arc rim slots lost their reason to exist.

## VC-68.8 gdext classes added after the af3dff3 stamp

```mermaid
classDiagram
    class BeatPulse {
        base RefCounted : pulse.rs:41
        beat clock, memory bursts, attention heat glue
    }
    class MemoryFlashCodec {
        base RefCounted : pulse.rs:208
    }
    class MemoryCloud {
        base RefCounted : memory_cloud.rs:883
    }
    class MemoryRoute {
        base RefCounted : memory_route.rs:1575
    }
    class MemoryQuery {
        base RefCounted : memory_query.rs:466
    }
    class CloudFrame {
        base RefCounted : cloud_frame.rs:276
    }
    class FrameBudget {
        base RefCounted : frame_budget.rs:762
        allocate : frame_budget.rs:341
    }
    FrameBudget ..> MemoryCloud : takes the sprite cap and triangle constants
    FrameBudget ..> MemoryRoute : takes the route ring cap
    CloudFrame ..> MemoryCloud : takes the desktop sprite constants
```

**What it shows.** The seven Godot-facing classes the crate gained since the stamp,
each a plain RefCounted handle that GDScript composes; the wire and the render store
stay the single owners of state, as in VC-36.13. The three dependencies between them
are the shared constants drawn below; the ownership, data flow and wire formats behind
each class are VC-38.1 to VC-38.19.

**Why it is this way.** The crate's own header names `semantic`, `attention` and `beat` as
ports of the desktop logic and `pulse` as their Godot glue
(`xr-client/rust/src/lib.rs:18-19`); `pulse` is the module `cargo test` excludes by
`cfg(not(test))` (`xr-client/rust/src/lib.rs:55-56`).
