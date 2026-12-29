---
id: VC-72
title: XR bare hands, gesture guards, Six Places, shared rooms, splats and L3 core pinning
area: visionclaw
governing:
  - ../project/docs/XR-client.md
  - ../project/docs/PROTOCOL-registry.md
adrs: [ADR-2170, ADR-2178, ADR-2239, ADR-2242, ADR-2260, ADR-2262, ADR-2263, ADR-2268, ADR-2270, ADR-2271]
sources:
  - ../project/xr-client/scripts/hand_input.gd
  - ../project/xr-client/rust/src/hand_gesture.rs
  - ../project/xr-client/scripts/held_view.gd
  - ../project/xr-client/scripts/second_press.gd
  - ../project/xr-client/scripts/voice_control.gd
  - ../project/xr-client/scripts/hud_ia.gd
  - ../project/xr-client/scripts/room_size.gd
  - ../project/xr-client/scripts/space_portals.gd
  - ../project/xr-client/scripts/splat_volume.gd
  - ../project/xr-client/scripts/room_marks.gd
  - ../project/xr-client/scripts/crowd_view.gd
  - ../project/xr-client/scripts/badge_room.gd
  - ../project/xr-client/scripts/start_spot.gd
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/rust/src/thread_cpu.rs
  - ../project/client/src/features/room-presence/RoomStrip.tsx
  - ../project/client/src/features/room-presence/RoomMarks.tsx
  - ../project/client/src/features/splats/SplatScene.tsx
  - ../project/client/src/features/splats/commands.ts
verified_commit: {visionclaw: 6a262f1b40a553fc481c44ada9e4081479c93628}
---

## VC-72.1 Quest bare hands driving the virtual controller path and one-call HeldView

```mermaid
flowchart LR
    TRK["26 XRHandTracker joints, is_bare rejects controller-inferred<br/>hand_input.gd:21,114,150"] --> GEST["Rust HandGestures: pinch, fist, menu debounce, 6 mm touch<br/>hand_gesture.rs:56,91,786"]
    GEST --> VIRT["Virtual XRControllerTrackers drive graph_scene unchanged<br/>hand_input.gd:23,74"]
    GEST --> MESH["HeldView draws both hands & aim rays in 1 MultiMesh call<br/>held_view.gd:44,64,89"]
```

## VC-72.2 Drag-arming, two-press shared-action guards and Hold-to-Talk isolation

```mermaid
flowchart TD
    TRIG["Trigger press selects; drag arms only after DRAG_ARM_SEC=0.3 s or 5 cm<br/>graph_scene.gd:1064,5183,5262"] --> DUAL["Up to 2 distinct nodes held; mutually exclusive with both-grip manip<br/>graph_scene.gd:4694,5183"]
    ACT["Shared action (Reset, Approve/Deny, Demo)"] --> SP["SecondPress requires 3 visible frames + 600 ms to 6 s gap<br/>second_press.gd:13,15,18,54"]
    MIC["Hold-to-Talk (0.3-10 s) moves wearer only<br/>voice_control.gd:34,36"] --> ENC["Tasks & sensitive fetches refused without encryption<br/>voice_control.gd:58,65"]
```

## VC-72.3 Six XR places, 6-66 m configurable rooms and Gaussian splat volumes

```mermaid
flowchart TD
    IA["hud_ia.gd maps 6 XR places onto 7 desktop SECTION_IDS<br/>hud_ia.gd:13,17,98"] --> ROOM["room_size.gd scales speed, reach & portals from grown(width)<br/>room_size.gd:17,103"]
    ROOM --> PORT["SpacePortals keeps teleports within_walls & places portal_layout<br/>space_portals.gd:175,639"]
    SPLAT["XR splat_volume.gd CPU radix-sorted TIER_COUNTS at RING_YAW=180<br/>splat_volume.gd:63,82"] --> MERGE["Merged walkable splat + ontology cube via MERGED_SCALES<br/>space_portals.gd:101,256"]
    DSPL["Desktop SplatScene & Command Palette splat commands<br/>SplatScene.tsx:30<br/>commands.ts:64"] -.-> SPLAT
```

## VC-72.4 Shared desktop-plus-headset rooms, CrowdView batching and BadgeRoom

```mermaid
flowchart LR
    DESK["Desktop RoomStrip joins room over /wss<br/>RoomStrip.tsx:175"] --> DMARKS["Desktop RoomMarks draws node rings & headset visors<br/>RoomMarks.tsx:171"]
    XRJOIN["XR join waits in StartSpot for CLEAR_M=0.9 m across 48 SPOTS<br/>start_spot.gd:19,26"] --> CROWD["CrowdView batches parts: FULL_PEOPLE=5, FULL_AGENTS=10<br/>crowd_view.gd:41,42"]
    CROWD --> BADGE["BadgeRoom avoids overlap with BETTER_AFTER_SEC=0.6 s hysteresis<br/>badge_room.gd:31,191"]
    XRJOIN --> XMARKS["XR room_marks.gd draws up to MAX_MARKS=32 peer selection shells<br/>room_marks.gd:18,73"]
```

## VC-72.5 Linux workstation L3 cache-domain pinning on headset boot

```mermaid
flowchart LR
    READY["graph_scene._ready calls _stay_near_the_cache<br/>graph_scene.gd:1465"] --> PIN["pin_current_thread_to_l3 checks MIN_DOMAIN_CPUS >= 4<br/>thread_cpu.rs:69,93"]
    PIN --> AFF["Main & spawned threads stay within one L3 cache domain<br/>eliminating cross-CCD pack spikes"]
```
