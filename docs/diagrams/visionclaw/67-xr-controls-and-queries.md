---
id: VC-67
title: XR controls, input, queries, labels and preferences
area: visionclaw
governing:
  - ../project/docs/XR-client.md
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2032, ADR-2033, ADR-2034, ADR-2035, ADR-2036, ADR-2039, ADR-2076, ADR-2079, ADR-2107, ADR-2108, ADR-2109, ADR-2133, ADR-2134, ADR-2135, ADR-2141, ADR-2142, ADR-2143, ADR-2186, ADR-2188, ADR-2189]
sources:
  - ../project/docs/XR-client.md
  - ../project/xr-client/project.godot
  - ../project/xr-client/scripts/xr_boot.gd
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/scripts/hud.gd
  - ../project/xr-client/scripts/hud_ia.gd
  - ../project/xr-client/scripts/label_budget.gd
  - ../project/xr-client/scripts/xr_prefs.gd
  - ../project/xr-client/scripts/spatial_volume.gd
  - ../project/xr-client/scripts/space_portals.gd
  - ../project/docs/adr/ADR-2188-the-xr-client-adopts-the-overview-first-contract-without-bloom.md
  - ../project/xr-client/tests/unit/test_hud_ia.gd
  - ../project/xr-client/openxr_action_map.tres
  - ../project/xr-client/rust/src/lib.rs
  - ../project/xr-client/rust/src/binary_protocol.rs
  - ../project/xr-client/rust/src/render_store.rs
  - ../project/xr-client/rust/src/signer.rs
  - ../project/xr-client/rust/perf-regression/src/main.rs
  - ../project/xr-client/rust/Cargo.toml
  - ../project/src/utils/auth.rs
  - ../project/src/main.rs
  - ../project/xr-client/rust/src/gaze.rs
  - ../project/xr-client/rust/src/interaction.rs
  - ../project/xr-client/rust/src/lod.rs
  - ../project/xr-client/rust/src/selection.rs
  - ../project/xr-client/scenes/GraphScene.tscn
  - ../project/xr-client/materials/node_halo.gdshader
  - ../project/xr-client/scripts/spatial_environment.gd
  - ../project/xr-client/scripts/agent_avatar.gd
  - ../project/xr-client/materials/spatial_floor.gdshader
  - ../project/xr-client/tests/spatial_visual_fixture.gd
  - ../project/xr-client/scripts/agent_choreography.gd
  - ../project/xr-client/tests/unit/test_agent_choreography.gd
  - ../project/xr-client/tests/unit/test_write_denied_notice.gd
  - ../project/xr-client/rust/src/render_store_pack.rs
  - ../project/xr-client/rust/src/frame_budget.rs
  - ../project/xr-client/rust/src/settings_sync.rs
  - ../project/xr-client/rust/src/hulls.rs
  - ../project/xr-client/rust/src/memory_cloud.rs
  - ../project/xr-client/rust/src/memory_route.rs
  - ../project/xr-client/rust/src/memory_query.rs
  - ../project/xr-client/rust/src/cloud_frame.rs
  - ../project/xr-client/scripts/node_lod.gd
  - ../project/xr-client/scripts/frame_budget_pass.gd
  - ../project/xr-client/scripts/graph_parity.gd
  - ../project/xr-client/scripts/beat_pulse.gd
  - ../project/xr-client/scripts/memory_cloud_layer.gd
  - ../project/xr-client/scripts/memory_search.gd
  - ../project/crates/visionclaw-tri-layout/src/lib.rs
  - ../project/src/handlers/socket_flow_handler/filter_auth.rs
  - ../project/src/settings/auth_extractor.rs
  - ../project/docs/adr/ADR-2036-defensive-openxr-boot.md
  - ../project/xr-client/scripts/backend_connection.gd
  - ../project/xr-client/scripts/connection_volume_source.gd
  - ../project/src/handlers/api_handler/graph/mod.rs
  - ../project/src/handlers/graph_access.rs
  - ../project/src/services/ontology_visibility.rs
  - ../project/src/settings/models.rs
  - ../project/src/actors/client_coordinator_actor.rs
  - ../project/client/src/features/graph/explore/nodeFilter.ts
  - ../project/xr-client/scripts/backend_caps.gd
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
aliases:
  VC-36.8: VC-67.1
  VC-36.11: VC-67.2
  VC-36.14: VC-67.3
  VC-36.16: VC-67.4
  VC-36.18: VC-67.5
  VC-36.19: VC-67.6
  VC-36.20: VC-67.7
  VC-36.25: VC-67.8
  VC-36.28: VC-67.9
  VC-36.29: VC-67.10
  VC-36.30: VC-67.11
  VC-36.31: VC-67.12
---

## VC-67.1 Six XR places share the desktop section definitions

```mermaid
flowchart LR
    IA["Seven desktop sections"] --> Rail["Show · Find · Agents<br/>Room · Layout · Settings"]
    Rail --> Page["Rail page maps to a desktop section"]
    Page --> HUD["1280 × 800 canvas<br/>1.4 × 0.875 m panel"]
    HUD -->|intent| Scene["Scene owns state"]
    Scene -->|refresh| HUD
    HUD -->|Back| History["Previous page"] --> Page
    Scene --> Guide["Confirm address and certificate trust"]
    Guide --> Trust["Shared HTTP and WebSocket trust policy"] --> Admission["Separate admission check"]
    Scene --> Voice{"Encrypted matching<br/>visible proposal?"}
    Voice -->|yes| Confirm["Voice or press"]
    Voice -->|local unencrypted| Press["Press only"]
    Press --> Sign["Block duplicate presses while signing"]
    Confirm --> Sign --> Cancel["Confirmed task can be cancelled"]
```

See [navigation](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/xr-client/scripts/hud_ia.gd#L3-L69), [HUD](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/xr-client/scripts/hud.gd#L217-L351), [connection guide](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/xr-client/scripts/connection_guide.gd#L54-L187), [trust](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/xr-client/scripts/net_trust.gd#L3-L39) and [voice tasks](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/xr-client/scripts/voice_tasks.gd#L147-L211).

## VC-67.2 HTTP writes — NIP-98 per-request header and the dev-bearer fallback

```mermaid
sequenceDiagram
    autonumber
    participant HD as hud.gd control_pressed
    participant GS as graph_scene.gd handler
    participant HB as _http_base, then BackendConnection.http_base<br/>xr-client/scripts/graph_scene.gd:2983
    participant AH as _auth_headers<br/>xr-client/scripts/graph_scene.gd:2871
    participant NA as NostrAuth (gdext)<br/>xr-client/rust/src/signer.rs:208
    participant SV as VisionClaw REST

    HD->>GS: control_pressed(action)
    GS->>HB: _http_base()
    Note over HB: every VisionClaw request uses the visionclaw connection's base graph_scene.gd:2983-2986,<br/>xr-client/scripts/backend_connection.gd:213-225. Codescape serves none of these routes
    alt XR_BACKEND_HTTP set
        HB-->>GS: with_backend_prefix(override) - trailing "/" stripped backend_connection.gd:214-216, backend_connection.gd:85-89
    else wss:// prefix
        HB-->>GS: "https://" + ws.substr(6)
    else ws:// prefix
        HB-->>GS: "http://" + ws.substr(5)
    else neither
        HB-->>GS: ws unchanged
    end
    GS->>AH: _auth_headers(url, method)
    alt _nostr_auth non-null and _nostr_secret_present and has nip98_header
        AH->>NA: nip98_header(url, method)
        NA->>NA: nip98_http_authorization signer.rs:138
        NA-->>AH: "Nostr <b64 kind-27235>"
        AH-->>GS: Authorization: Nostr <b64>
        Note over AH,NA: INVARIANT the signed URL must be the EXACT request URL<br/>including query, or the server tag check fails.<br/>graph_scene.gd:2865-2866, docs/XR-client.md INVARIANT 6
    else no real secret
        AH-->>GS: Authorization: PHYSICS_BEARER
        AH-->>GS: X-Nostr-Pubkey: <pubkey_hex>
        Note over AH: DIVERGENCE the legacy dev bearer path still exists and is<br/>still constructed by the client. The server refuses it for any<br/>non-loopback peer, so the HP headset never passes it.<br/>_nostr_secret_present gates it graph_scene.gd:804, graph_scene.gd:1218, graph_scene.gd:2873-2878.<br/>docs/XR-client.md:1054 (Dev bearer fallback)
    end
    AH-->>GS: Content-Type: application/json
    GS->>SV: POST /api/settings/physics/reset-layout graph_scene.gd:2888
    GS->>SV: PUT /api/settings/physics?graph=knowledge graph_scene.gd:2932
    GS->>SV: GET /api/graph/fold?level=<n> graph_scene.gd:2571
    GS->>SV: GET /api/graph/node/<id>/relations graph_scene.gd:5030
    GS->>SV: POST /api/canary/observe/<CANARY_M4_RAY> graph_scene.gd:4538
    Note over GS,SV: hud.gd's intervention decide POST uses the same signing path<br/>via hud.configure_intervention(_http_base(), _nostr_auth) graph_scene.gd:2196
    Note over GS,SV: INVARIANT REPEL_K_MAX is 500 and must not exceed the server validator bound (0..500):<br/>a Spread press that clamped above it was rejected with HTTP 400 and the whole PUT discarded.<br/>The bound lives server-side, so the two constants move together graph_scene.gd:1016-1020, clamp at graph_scene.gd:2827
    SV-->>GS: 401 or 403
    GS->>GS: _describe_write_failure names status, credential path and remedy<br/>xr-client/scripts/graph_scene.gd:2912
    GS->>HD: hud.flash_notice(_last_write_error) graph_scene.gd:2857
    Note over GS,HD: ADR-2108: the HP is never a loopback peer, so before this landed<br/>every server-routed HUD write 401d into an invisible push_warning.<br/>GUT cover: test_write_denied_notice.gd:16, :30, :38
```

## VC-67.3 OpenXR action map and input bindings

```mermaid
flowchart LR
    subgraph acts["Actions - openxr_action_map.tres"]
        A1["trigger / trigger_click / trigger_touch<br/>openxr_action_map.tres:4,9,15 - /user/hand/left + right"]
        A2["grip / grip_click / grip_force<br/>openxr_action_map.tres:21,26,32"]
        A3["primary + primary_click + primary_touch<br/>openxr_action_map.tres:37,43,49"]
        A4["secondary + secondary_click + secondary_touch<br/>openxr_action_map.tres:55,61,67"]
        A5["menu_button openxr_action_map.tres:73 - select_button openxr_action_map.tres:79"]
        A6["ax_button + ax_touch + by_button + by_touch (A/X and B/Y)<br/>openxr_action_map.tres:85,91,97,103"]
        A7["poses: default_pose, aim, grip_pose, palm_pose openxr_action_map.tres:109,115,121,127 - haptic openxr_action_map.tres:133<br/>23 actions in all, sub-resources at openxr_action_map.tres:3-132"]
    end
    subgraph prof["Interaction profiles bound in the map"]
        P1["khr/simple_controller openxr_action_map.tres:200"]
        P2["htc/vive_controller openxr_action_map.tres:316 - the validated device"]
        P3["microsoft/motion_controller openxr_action_map.tres:440"]
        P4["oculus/touch_controller openxr_action_map.tres:588"]
        P5["bytedance/pico4_controller openxr_action_map.tres:740"]
        P6["valve/index_controller openxr_action_map.tres:920"]
        P7["hp/mixed_reality_controller openxr_action_map.tres:1036"]
        P8["samsung/odyssey_controller openxr_action_map.tres:1160"]
        P9["htc/vive_cosmos_controller openxr_action_map.tres:1284"]
        P10["htc/vive_focus3_controller openxr_action_map.tres:1424"]
        P11["huawei/controller openxr_action_map.tres:1516"]
        P12["htc/vive_tracker_htcx openxr_action_map.tres:1648"]
        P14["ext/hand_interaction_ext openxr_action_map.tres:1732"]
    end
    acts --> prof
    prof -.-> P13X
    prof --> XI["project.godot:65<br/>openxr/default_action_map"]
    P13X["REMOVED (ER-13, VisionClaw 2bf892c3f): the ext/eye_gaze_interaction profile, its gaze-pose binding and /user/eyes_ext in the default pose top-level paths are gone from the map.<br/>Eye gaze is now unbound on every headset and the gaze source always falls back to head gaze, because an interaction profile cannot be added to a live action map after the session starts.<br/>docs/adr/ADR-2036-defensive-openxr-boot.md:101-107, xr_boot.gd:40-50, gaze.rs:138"]
    XI --> CTL["XRController3D left and right read the actions<br/>xr-client/scripts/graph_scene.gd:1170 xr-client/scripts/graph_scene.gd:1171"]
    CTL -. "GDScript pushes values, no action-map read in Rust" .-> XR["XrInteraction (RefCounted) hand ray + pinch<br/>xr-client/rust/src/interaction.rs:122 xr-client/scripts/graph_scene.gd:1207"]
    CTL -.-> GZ["GazeTracker (RefCounted) head/eye ray<br/>xr-client/rust/src/gaze.rs:215 xr-client/scripts/graph_scene.gd:1212"]
    CTL -.-> SA["SelectionArbiterNode (RefCounted)<br/>xr-client/rust/src/selection.rs:436 xr-client/scripts/graph_scene.gd:1211"]
```

## VC-67.4 Desktop deploy ceremony and the perf-regression gate

Since 2026-11-10 the deployment document specifies a versioned `vc-<sha9>/` export with `build_stamp.json`, a backend pinned in `live.env` and a Session header showing the commit, export/library times and backend (`docs/XR-client.md:333-339`). The diagram retains the desktop runtime prerequisites and dated test counts; it is not evidence of a new deployment. GitHub Actions remains disabled and the document names `scripts/xr-gate.sh` as the pre-merge check.

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator (from machinelearn)
    participant HP as HP-Desktop via ssh john@10.10.10.1
    participant SVR as SteamVR + OpenXR runtime
    participant GD as godot --path xr-client
    participant CT as cargo test -p visionclaw-xr-gdext
    participant PR as xr-perf-regression<br/>xr-client/rust/perf-regression/src/main.rs:216

    Note over OP,HP: The verified path onto a headset is NOT the APK - it is the<br/>Compatibility renderer on native X11 driving SteamVR.<br/>docs/XR-client.md 'Deploy ceremony'
    OP->>HP: ssh (25G rail 10.10.10.0/30)
    OP->>SVR: verify SteamVR running, VIVE Pro tracked,<br/>~/.config/openxr/1/active_runtime.json -> SteamVR
    OP->>HP: kill previous godot process
    Note over OP,HP: SEPARATE kill then launch over TWO ssh calls -<br/>a single chained call races the compositor.
    OP->>HP: launch call carrying XAUTHORITY
    Note right of HP: The process has no inherited session, so without<br/>XAUTHORITY Godot cannot open the X11 display for<br/>the SteamVR compositor.
    HP->>GD: XR_BACKEND_WS=ws to the host LAN address (port 4000) XR_NOSTR_SECRET=<hex><br/>godot --path xr-client --rendering-driver opengl3<br/>--display-driver x11 res://scenes/XRBoot.tscn
    GD->>SVR: stereo submission via Compatibility (OpenGL 3)
    Note over GD,SVR: ADR-2032 INVARIANT: only OpenGL3 Compat submits BOTH eyes on<br/>SteamVR + Linux + NVIDIA. Vulkan/Forward+ renders one eye or<br/>fails to composite. Re-test before any renderer change.
    par change process
        OP->>CT: cargo test -p visionclaw-xr-gdext
        Note right of CT: 479 headless tests (361 library + 118 integration) as of 2026-10-07 per<br/>docs/XR-client.md:1277 - no headset/Godot/network. Godot-facing runtime<br/>classes are excluded by cfg(test) (xr-client/rust/src/lib.rs:71-78), so no scene/shader test runs.<br/>The count is the governing document's, not re-run for this stamp: the topic quoted 141 here and 218<br/>at VC-36.18 before the xr-graph and xr-cloud merges.
    and perf gate
        OP->>PR: --current run.json --baseline crates/visionclaw-xr-presence/benches/baseline.json
        Note right of PR: Flags --current --baseline --bench-name --update-baseline<br/>perf-regression/src/main.rs:45-49.<br/>Exit 0 no regression, 1 regression beyond budget, 2 bad input.<br/>Own workspace member so it does not drag in gdext<br/>(xr-client/rust/Cargo.toml:8)
        alt exit 1
            PR-->>OP: regression - markdown report, do not merge
        else exit 0
            PR-->>OP: clean
        end
    end
    Note over OP: Debug library: the headset run loads target/debug, so xr-client/rust/Cargo.toml sets [profile.dev] opt-level = 2.<br/>Measured on HP 2026-10-07: the 13 164-node pack took 18-20 ms unoptimised against 1.8 ms optimised<br/>xr-client/rust/Cargo.toml:74-75. GUT is vendored 9.6.1, 182 pass on HP docs/XR-client.md:1283.
    Note over OP: GUT scene tests xr-client/tests/unit/: test_scene_load, test_hud_tabs,<br/>test_hud_intervention, test_swarm_tab, test_query_builder,<br/>test_graph_agents, test_agent_avatar, test_agent_beam,<br/>test_did_badge, test_xr_config - runner xr-client/tests/run_gut.gd
    Note over OP: ADR-2109 added five and three remain: test_agent_choreography.gd:31 (materialise then travel),<br/>:55 (head turns never move a working agent), :69 (explicit done starts the edge run at<br/>once and stays selectable). Its two test_agent_demo_director cases were deleted<br/>with the client-side director (ADR-2142). ADR-2108 added test_write_denied_notice.gd:16
```

## VC-67.5 Query builder execute path — implemented, acceptance open

```mermaid
sequenceDiagram
    autonumber
    participant HD as _build_query_page<br/>xr-client/scripts/hud.gd:1051
    participant QB as query_builder.gd<br/>xr-client/scripts/query_builder.gd
    participant GS as graph_scene.gd
    participant SV as query_pattern, POST /api/graph/query/pattern<br/>src/handlers/api_handler/graph/mod.rs:1689
    participant PM as plane_manager.gd<br/>xr-client/scripts/plane_manager.gd

    HD->>HD: Execute button built via _press_fire hud.gd:504
    HD->>GS: control_pressed("query_execute")
    GS->>QB: read EXECUTE_ENABLED
    alt EXECUTE_ENABLED false
        QB-->>GS: no-op (BREAK)
    else true
        GS->>SV: POST /api/graph/query/pattern + NIP-98 headers (_auth_headers)
        SV->>SV: fetch_graph_snapshot then caller_view - the pattern runs over the caller's view only<br/>src/handlers/api_handler/graph/mod.rs:1697 src/handlers/api_handler/graph/mod.rs:1203 src/handlers/graph_access.rs:23
        alt 2xx
            SV-->>GS: result set
            GS->>PM: build result planes
            Note over PM: Semantic-plane edges use EDGE_STRIDE = 12<br/>(uniform tint, no per-instance channel)<br/>render_store.rs:120
        else 4xx/5xx
            SV-->>GS: error
            Note right of GS: DIVERGENCE: server correctness and the user-visible<br/>denied/error states are UNVERIFIED. Query Execute is<br/>implemented but runtime acceptance remains open.<br/>docs/XR-client.md:1043 (Query Execute is implemented)
        end
    end
    HD->>HD: Clear button built by _action_btn hud.gd:1794
    Note over HD,PM: DIVERGENCE: no headset/scene/shader test covers this path.<br/>The 218 library tests the 2026-09-04 closeout counted (docs/XR-client.md:1292), 361 at docs/XR-client.md:1277 now,<br/>exclude Godot-facing runtime<br/>classes by cfg(test) and source and helper results do not certify<br/>Godot execution. docs/XR-client.md closeout 2026-09-04
```

## VC-67.6 Co-proximate label fade — second MultiMesh, not a transparent gem.tres

```mermaid
sequenceDiagram
    autonumber
    participant GS as _update_proximity_labels<br/>xr-client/scripts/graph_scene.gd:1878
    participant SL as _set_labelled_nodes<br/>xr-client/scripts/graph_scene.gd:2151
    participant BP as set_labelled<br/>xr-client/rust/src/binary_protocol.rs:2078
    participant RS as RenderStore.set_labelled<br/>xr-client/rust/src/render_store.rs:1348
    participant UM as ConnectionVolumeSource.pack<br/>xr-client/scripts/connection_volume_source.gd:147
    participant NM as NodesMulti (opaque, gem.tres)
    participant NF as each volume's Faded MultiMesh, copied from NodesFadedMulti (gem_faded.tres)<br/>xr-client/scenes/GraphScene.tscn:123

    loop label cadence (~4 Hz)
        GS->>GS: Rust picks pinned and ranked labels (VC-36.29)
        loop each pool slot
            GS->>GS: a = distance-fade alpha for this label
            alt a > LABEL_VISIBLE_MIN_A (0.05), and pinned or within SPHERE_FADE_M 0.5 m graph_scene.gd:870, graph_scene.gd:1976, label_budget.gd:33
                GS->>SL: labelled.append(node_id)
            end
        end
        GS->>SL: _set_labelled_nodes(labelled)
        SL->>BP: set_labelled(ids) binary_protocol.rs:2078
        BP->>RS: store.set_labelled(&v) render_store.rs:1348
        RS->>RS: labelled.clear() then extend(ids)<br/>label_alpha.entry(id).or_insert(1.0)
    end
    Note over RS: Rather than make gem.tres transparent (all ~2.5k instances in the<br/>transparent queue, no depth write, broken overlap ordering), a labelled<br/>node is routed to a SECOND MultiMesh (NodesFadedMulti) instead.<br/>render_store.rs:113, render_store.rs:117, commit f508937dd
    loop every physics frame, once per visible volume (graph_scene.gd:3115, graph_scene.gd:1785)
        UM->>RS: build_node_buffer_lod(content_ids, ...) connection_volume_source.gd:158 - the tiered form of build_node_buffer render_store.rs:1939
        RS->>RS: pack_nodes runs step_label_fades() first render_store_pack.rs:128 render_store_pack.rs:129<br/>labelled id: alpha -= LABEL_FADE_STEP (0.1), floor LABEL_FADE_ALPHA (0.3)<br/>dropped id: alpha += LABEL_FADE_STEP, ceil 1.0, pruned once >= 1.0 render_store.rs:1370
        alt cached plan valid for this epoch, id list and sizes
            RS->>RS: pack_nodes_from_plan rewrites transforms only, faded entries take label_alpha render_store_pack.rs:145 render_store_pack.rs:155
        else rebuild
            loop each drawn id (emit_node render_store.rs:2014)
                alt label_alpha has an entry for id
                    RS->>RS: col[3] = alpha, append to faded_buf (NOT buf) render_store.rs:2079
                else
                    RS->>RS: append to buf (opaque, alpha 1.0)
                end
            end
        end
        RS-->>UM: buf (opaque) via build_node_buffer<br/>faded_buf via faded_node_buffer() render_store.rs:1365
        UM->>NM: NodeLod.assign(nodes, nbuf), instance_count = buf.size()/20<br/>connection_volume_source.gd:160, xr-client/scripts/node_lod.gd:53-62
        UM->>NF: NodeLod.assign(faded, faded_node_buffer()), size()/20<br/>connection_volume_source.gd:162-163
    end
    Note over RS: DRIFT: the doc comment on LABEL_FADE_STEP still says build_node_buffer runs at about 45 Hz on the desktop-Vive path,<br/>so 0.1 per build is a 0.15 s ramp. The scene now builds every physics frame, so the ramp is about 0.1 s at 90 Hz<br/>render_store.rs:114-116, graph_scene.gd:3111-3116
    Note over RS,UM: TENSION the fade state is per client, not per pack slot (render_store.rs:1370-1388), and two visible<br/>volumes share the VisionClaw client: knowledge and ontology (graph_scene.gd:90-93). Each pack steps every fade<br/>once (render_store_pack.rs:272, render_store_pack.rs:129), so with both volumes up a fade advances twice per frame, about 0.05 s at 90 Hz.<br/>Source tracing only: the rate on a headset is not measured
    Note over RS,NF: INVARIANT a fading/labelled node still enters drawn +<br/>render_ids/render_positions in emit_node (render_store.rs:2089-2091)<br/>even though it left the opaque buffer, so edges still attach to it and<br/>the interaction ray still hits it.
    Note over NF: node_halo.gdshader multiplies rim ALPHA by COLOR.a<br/>(node_halo.gdshader:61, :93) so the halo dims with the sphere too. Halo quads are a third MultiMesh,<br/>the volume's Halos, filled from the same buffers connection_volume_source.gd:164.<br/>set_labelled reaches only the VisionClaw client (graph_scene.gd:2151-2154), so Codescape nodes never fade
    Note right of RS: Tests - fade-in to 0.3 and stay hittable<br/>labelled_node_moves_to_faded_buffer_and_eases_to_label_alpha<br/>render_store.rs:4057. Fade-out back to opaque<br/>unlabelled_node_fades_back_then_returns_to_opaque_buffer<br/>render_store.rs:4086. Replace-set and clear resets fades<br/>set_labelled_replaces_the_set_and_clear_resets_fades render_store.rs:4119
```

## VC-67.7 Spatial visual experience and its validation boundary (ADR-2107)


```mermaid
flowchart TB
    Scene["Production GraphScene<br/>procedural sky, shadow-free cool key and warm fill<br/>xr-client/scenes/GraphScene.tscn"]
    Env["SpatialEnvironment ready<br/>duplicate scene materials; create grid and one pooled focus marker<br/>xr-client/scripts/spatial_environment.gd:29"]
    Grid["Stationary metre grid<br/>transparent, no depth write; never an opaque floor<br/>xr-client/materials/spatial_floor.gdshader:4"]
    Focus["Current target or grab at actual world depth<br/>hover target expires after 350 ms, an active grab persists until release<br/>marker scale follows the node size factor, floored at 0.5<br/>xr-client/scripts/spatial_environment.gd:109 xr-client/scripts/spatial_environment.gd:122"]
    Comfort["Reduced motion ON by default<br/>Low cost removes grid, halo and MSAA and drops edge base alpha to 0.09<br/>reduced motion stops edge and halo pulses<br/>xr-client/scripts/spatial_environment.gd:128 xr-client/scripts/spatial_environment.gd:160 xr-client/scripts/spatial_environment.gd:161"]
    MSAA["INVARIANT: MSAA stays off whenever the viewport is an XR viewport.<br/>Under Compat the OpenXR multiview swapchain cannot be multisampled,<br/>so forcing it leaves both eye framebuffers incomplete and the headset<br/>goes black. viewport.use_xr is the gate.<br/>xr-client/scripts/spatial_environment.gd:140"]
    Agents["Agent motion respects the same preference: flash skipped, core bob stilled, no hover, fade-relocate replaces travel<br/>status colour and badge retained; alpha is the choreography's<br/>xr-client/scripts/agent_avatar.gd:220 xr-client/scripts/agent_avatar.gd:366 xr-client/scripts/agent_choreography.gd:367 xr-client/scripts/agent_choreography.gd:413 alpha xr-client/scripts/agent_avatar.gd:169"]
    Fixture["Offline production-material fixture<br/>48 opaque + 1 faded node, 60 edges, 4 relation styles<br/>xr-client/tests/spatial_visual_fixture.gd:7"]
    Limits["Observed desktop GL renders and GUT assertions<br/>No fresh headset, live authenticated graph or Quest frame-budget certification"]
    Scene --> Env
    Env --> Grid
    Env --> Focus
    Env --> Comfort
    Comfort --> MSAA
    MSAA --> Agents
    Scene --> Fixture
    Fixture --> Limits
```

## VC-67.8 Desktop-parity layers added after the af3dff3 stamp (WP1-WP8, ADR-2047, ADR-2133, ADR-2134)

```mermaid
flowchart TB
    LIB["gdext crate grows by fourteen modules: attention, beat, cloud_frame, domain_palette, frame_budget,<br/>hulls, memory_cloud, memory_query, memory_route, perf_fixture, semantic, settings_sync, thread_cpu,<br/>and pulse (cfg not test) xr-client/rust/src/lib.rs:33-67.<br/>Since that count, link_index and link_packer joined for the ADR-2164 link layer (xr-client/rust/src/lib.rs:44-45, see VC-45),<br/>and liveness owns the read-clock policy (xr-client/rust/src/lib.rs:46, see VC-44)"]
    WIRE["INVARIANT: no new wire version. Records stay V3 0x03 and V5 0x05, 52 bytes<br/>binary_protocol.rs:25 binary_protocol.rs:29 binary_protocol.rs:32.<br/>The new data arrives as /wss TEXT frames and as REST reads"]

    subgraph text["Text frames routed in _on_graph_text"]
        T1["settingsUpdated, filter_update_success, graphUpdated<br/>graph_parity.gd:24, routed at graph_scene.gd:4558"]
        T2["beatClock, pong, memory_flash<br/>beat_pulse.gd:95, routed at graph_scene.gd:4562"]
        T3["memoryRoute, relayed per session<br/>memory_cloud_layer.gd:473, routed at graph_scene.gd:4572"]
    end

    subgraph rust["Rust side behind BinaryProtocolClient"]
        S1["handle_settings_text stores the received nodeFilter below any local quality override, ADR-2047 receive rules<br/>binary_protocol.rs:1625 settings_sync.rs:258; never writes back to the server"]
        S2["graphUpdated coalesced into requestInitialData by RefetchGate<br/>binary_protocol.rs:1667 settings_sync.rs:326"]
        S3["domain colour mode and cluster hulls<br/>binary_protocol.rs:1583 binary_protocol.rs:1783 hulls.rs:461"]
        S4["memory_flash credits the memory vertex of the agent drift field<br/>binary_protocol.rs:1890"]
    end

    subgraph pack["Per-frame pack, one pass shared by every layer"]
        P1["pack plans: transforms only while the visual epoch, id list and sizes hold<br/>render_store_pack.rs:128 render_store_pack.rs:145"]
        P2["tiers: NEAR_CAP gem nodes within NEAR_RADIUS_M, the rest 2-triangle impostors<br/>node_lod.gd:26 node_lod.gd:28 render_store_pack.rs:262 lod.rs:266"]
        P3["edges: NEAR_EDGE_CAP cylinders, the rest far ribbons<br/>node_lod.gd:15 node_lod.gd:17 render_store_pack.rs:363"]
        P4["FrameBudget turns drawn instance counts and the measured frame total into caps<br/>graph_scene.gd:3583 frame_budget_pass.gd:111, now also taking the per-volume demand frame_budget.rs:341"]
    end

    subgraph scene["Scene wiring in _ready"]
        W1["MemoryCloudLayer and MemorySearch under GraphRoot<br/>graph_scene.gd:1288 memory_cloud_layer.gd:42 memory_search.gd:21"]
        W2["GraphParity: colour, filter, hulls<br/>graph_scene.gd:1354 graph_parity.gd:170"]
        W3["impostor and ribbon MultiMeshes, then BeatPulse<br/>graph_scene.gd:1364 graph_scene.gd:1366 graph_scene.gd:1371"]
    end

    LIB --> WIRE
    WIRE --> T1 & T2 & T3
    T1 --> S1 --> S2
    T1 --> S3
    T2 --> S4
    S3 --> P1 --> P2 --> P3 --> P4
    P4 -->|"caps"| W2
    T3 --> W1
    T2 --> W3

    N1["INVARIANT: microphone capture is opt-in per session, shown by the MIC badge, analysed in memory only<br/>and never recorded or transmitted docs/XR-client.md:1270. The beat clock pings every 2 s beat_pulse.gd:32"]
    N2["OPEN: the memory cloud, its relayed route and the beat-clock relay have been exercised by GUT and desktop<br/>screenshots, not in a headset - stereo agreement, sprite legibility and route brightness are unmeasured<br/>docs/XR-client.md:1072"]
    N3["This topic catalogues the seams only. The internals of memory_cloud.rs, memory_route.rs, memory_query.rs,<br/>cloud_frame.rs, beat.rs and semantic.rs, about 9 300 lines at this stamp, are drawn in VC-38<br/>xr-client/rust/src/memory_route.rs:1575 xr-client/rust/src/memory_cloud.rs:883"]
    P4 --> N1
    S4 --> N2
    LIB --> N3
```

**What it shows.** The client's second life since af3dff3: a desktop-parity layer
(domain colour, ADR-2047 settings and filter sync, cluster hulls), a memory
cloud with a relayed query route, a beat clock with memory bursts, and a node
and edge LOD that keeps the triangle budget. None of it changes the graph wire.

**Why it is this way.** The benchmark scene failed its triangle budget at
baseline, 576 000 triangles for 1 000 gem nodes and 1.04 million at 13k nodes
once edges were drawn, so halo quads and node and edge LOD were added; every
benchmark run now stays under 100 000 triangles with at most six draw calls
(`docs/XR-client.md:1003`, design at `docs/XR-client.md:680`).

## VC-67.9 Server-state HUD layers added after the a053adc stamp (Forces, Shapes and cycles, physics readout, agent offsets, chase time)

```mermaid
flowchart TB
    HUD["HUD pages built in TAB_ORDER, reached through six places (VC-36.8)<br/>xr-client/scripts/hud.gd:275"]
    GP["GraphParity polls and writes against the server<br/>xr-client/scripts/graph_parity.gd:63"]
    HUD --> F["Forces page (Layout, Semantic forces): one group of semantic-force rows at a time, prev / next / toggle<br/>hud.gd:924, hud.gd:976, graph_parity.gd:140-150"]
    HUD --> S["Shapes page (Layout, Shape) and Cycles toggle<br/>hud.gd:997, hud.gd:2184"]
    HUD --> AO["Agent offsets switch (per viewer, default on)<br/>hud.gd:2724, binary_protocol.rs:1603, render_store.rs:722"]
    F --> PUT["writes through the shared field document to the physics PUT, via _put_physics_body, gated by BackendCaps.PHYSICS_WRITE<br/>graph_parity.gd:352-358"]
    S --> CY["GET /api/analytics/cycles, committed only on a 2xx<br/>graph_scene.gd:2633, graph_scene.gd:2651"]
    CY --> OV["set_cycle_overlay(ids): cycle members glow, every other node dims to 0.22<br/>binary_protocol.rs:2648, render_store.rs:710, render_store.rs:713, render_store.rs:1328"]
    GP --> ST["GET /api/graph/settlement: settling, settled, paused, GPU not reporting or unavailable<br/>graph_parity.gd:59-63"]
    ST --> HUD
    CH["Chase time constant CHASE_MS 120: a node covers 63 percent of the way to its server target in that time at any frame rate<br/>graph_scene.gd:3572, graph_scene.gd:3576"]
    CH -. "pinned equal to the desktop responseMs by a cross-client test" .-> DESK["desktop tweening.responseMs<br/>client/src/features/settings/config/settings.ts"]
    ACK["Why 120: the acknowledged stream (ADR-2141) updates a node about 16 times a second, so the old fixed per-frame ease was slower than it looked"]
    ACK -.-> CH
    CAP["after ADR-2143 A6 every server-bound control above is greyed or hidden when the backend is Codescape: see VC-40"]
    HUD -.-> CAP
```

**What it shows.** The HUD gained three server-driven surfaces since the stamp: a Forces tab that edits the semantic-force parameters, a Shapes tab with a directed-cycle overlay from the server's analysis, and a physics-state readout. Two client-only switches sit beside them, the agent-offsets toggle and the chase time.

**Why it is this way.** The server owns every number the HUD shows. GraphParity reads the physics settings back at boot so the HUD never displays values the GPU is not running (`xr-client/scripts/graph_scene.gd` comments at the physics seed), and the cycle overlay is committed only on a successful response so the button never claims a state the renderer is not showing.

## VC-67.10 Label admission prioritises pins and prevents overlaps

```mermaid
flowchart LR
    V["Volume and node ID"] --> R["Rust projects label rectangles"]
    R --> P["Pinned first · up to 4"]
    R --> Q["Ranked candidates · up to 8"]
    P --> C{"Rectangle collides<br/>with an accepted label?"}
    Q --> C
    C -->|yes| Skip["Skip candidate"]
    C -->|no| Batch["Batch accepted text for drawing"]
```

[Rust selection](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/xr-client/rust/src/title_pick.rs#L180-L247) applies the [legibility budget](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/xr-client/scripts/label_budget.gd#L3-L19). The limits count labels, not draw calls.

## VC-67.11 Headset preferences in xr_prefs.cfg, and Fit undoing the two-hand turn and scale (ADR-2189)

```mermaid
flowchart TD
    FILE["user://xr_prefs.cfg, section xr; a GUT run writes a test file instead<br/>xr_prefs.gd:17,19,20,44,45,47"] --> KEYS
    KEYS["view keys: label budget and text scale, dwell, haptics,<br/>reduced motion, low-cost visuals, VisionClaw colour mode<br/>xr_prefs.gd:156,157,159,160,163,164,165"]
    KEYS --> LIVE["inert under GUT unless a test sets path_override<br/>xr_prefs.gd:171,172,177,185"]
    BOOT["_ready applies the stored choices<br/>graph_scene.gd:1351,2057,2058,2059,2060,2061"] --> KEYS
    ENV["comfort: stored flag, overridden by XR_REDUCED_MOTION or XR_VISUAL_QUALITY<br/>spatial_environment.gd:79,80,81,84,85"] --> KEYS
    PRESS["HUD press: steps write back at once<br/>graph_scene.gd:1986,1992,1995,1999,2002"] --> KEYS
    COL["colour mode stored only while the focused volume is VisionClaw<br/>graph_scene.gd:2070,2071,2075,2077"] --> KEYS
    FIT["Fit header button emits fit_view<br/>hud.gd:531,543"] --> FV["fit_focused_volume<br/>graph_scene.gd:1988,1989,2028"]
    FV --> UNDO["clear the manual and two-hand state, arrangement back to its home transform<br/>graph_scene.gd:2029,2030,2031,2033,1399"]
    UNDO --> REFIT["refit the focused volume, else the knowledge volume; physics untouched<br/>graph_scene.gd:2034,2036,2038; spatial_volume.gd:156,157"]
    NOT["INVARIANT: layout mode is never persisted, because it POSTs<br/>the shared /api/layout/mode and a boot replay would move every viewer<br/>XR-client.md:1149,1150,1151"]
    RS["render scale left unwired until measured on a headset<br/>XR-client.md:1154,1155,1156"]
```

**What it shows.** Every headset-local control the ADR-2189 audit added survives a restart in one per-device file, while Fit is a pure view reset: the arrangement returns home and the focused volume refits, and the physics layout is not touched. **Why it is this way.** These are viewer settings, not shared state, so they belong to the headset (`docs/XR-client.md:1127-1140`); layout mode is shared through `/api/layout/mode`, so re-applying it at boot would move every viewer's graph (`docs/XR-client.md:1149-1152`).
**Open:** Fit resets the arrangement to its home transform without consulting the portal state (`xr-client/scripts/graph_scene.gd:2028-2038`), while entering a space snapshots and locks that arrangement (`xr-client/scripts/space_portals.gd:399`, `xr-client/scripts/space_portals.gd:411`); the Fit test covers only the ring view (`xr-client/tests/unit/test_hud_ia.gd:257`).
**Debt (loose end):** render scale, one of the desktop's five `xr.*` settings the headset never read, is deliberately left unwired because it acts on the 90 fps budget (`docs/XR-client.md:1153-1156`); no control or preference key exists for it (`xr-client/scripts/xr_prefs.gd:155-165`).

## VC-67.12 Caller-scoped query results and local versus received filters

```mermaid
flowchart TB
    subgraph query["HUD Explore query panel"]
        Q1["preview and Execute both POST /api/graph/query/pattern with NIP-98 headers<br/>xr-client/scripts/graph_scene.gd:5448 xr-client/scripts/graph_scene.gd:5515"]
        Q2["query_pattern takes the caller as OptionalAuth<br/>src/handlers/api_handler/graph/mod.rs:1689-1692"]
        Q3["fetch_graph_view applies caller_view before matching<br/>src/handlers/api_handler/graph/mod.rs:1186 src/handlers/api_handler/graph/mod.rs:1203"]
        Q4["caller_view is visible_subgraph for the caller's pubkey, anonymous sees public only<br/>src/handlers/graph_access.rs:23 src/handlers/graph_access.rs:36-38"]
        Q1 --> Q2 --> Q3 --> Q4
    end
    subgraph onto["Ontology deny-list, not on the headset's path"]
        O1["every ontology read surface scrubs the caller's HiddenClasses<br/>src/services/ontology_visibility.rs:4-8"]
        O2["the headset calls graph, layout, settings, memory-cloud, analytics, agents, splats,<br/>canary and broker-decide routes, never /api/ontology - so O1 never runs for it<br/>xr-client/scripts/backend_caps.gd:30"]
        O1 -.-> O2
    end
    subgraph filt["Node filter: three default copies, one fixture"]
        F1["server NodeFilterSettings default<br/>src/settings/models.rs:192-208"]
        F2["filter_update_from_wire: an omitted key takes that default<br/>src/handlers/socket_flow_handler/filter_auth.rs:12 src/handlers/socket_flow_handler/filter_auth.rs:17"]
        F3["the reply goes through visible_subgraph for the sender, then its own filter<br/>src/actors/client_coordinator_actor.rs:58 src/actors/client_coordinator_actor.rs:1747"]
        F4["XR NodeFilter default, a third hand copy<br/>xr-client/rust/src/settings_sync.rs:44"]
        F7["INVARIANT: the XR default is asserted equal to the fixture default case<br/>xr-client/rust/src/settings_sync.rs:669-670"]
        F5["desktop NODE_FILTER_DEFAULTS<br/>client/src/features/graph/explore/nodeFilter.ts:57"]
        F6["INVARIANT: server wire defaults pinned to the fixture's shipped-default case<br/>src/handlers/socket_flow_handler/filter_auth.rs:588"]
        F1 --> F2 --> F3
        F2 --> F6
        F4 --> F5
        F4 --> F7
    end
    subgraph ack["filter_update_success on the headset"]
        A1["parsed as FilterAck and surfaced as filter_ack<br/>xr-client/rust/src/settings_sync.rs:267 xr-client/rust/src/binary_protocol.rs:1643"]
        A2["quality toggle applies the local predicate, then sends filter_update<br/>xr-client/scripts/backend_connection.gd:300-303"]
        A3["local override takes precedence; off restores the received filter or none<br/>xr-client/rust/src/render_store.rs:2551-2575"]
        A2 --> A3
        A1 --> A2
    end
    query --> onto
    filt --> ack
```

**What it shows.** Every server read the headset's Explore panel makes now runs over the caller's own view. The ontology per-caller deny-list never applies, because no headset script calls an ontology route. The node-filter defaults live in three hand copies, all pinned by one fixture. **Why it is this way.** The 2026-11-06 visibility sweep (`ab05ee9d6`) gave every graph read one caller gate. `923feef34` and `f86704227` put the filter reply through the same gate and gave the frame's omitted keys the shipped defaults.
**Debt (parallel):** the node-filter defaults are written by hand three times: server (`src/settings/models.rs:192-208`), desktop (`client/src/features/graph/explore/nodeFilter.ts:57-68`) and headset (`xr-client/rust/src/settings_sync.rs:44-56`). The copies agree, and the shared fixture's default case pins the server wire copy (`src/handlers/socket_flow_handler/filter_auth.rs:588-591`) and the XR copy (`xr-client/rust/src/settings_sync.rs:669-670`). A new filter key still has to be added in three places.
**Invariant:** the headset quality toggle greys nodes locally without waiting for the server, then sends the corresponding `filter_update` (`xr-client/scripts/backend_connection.gd:300-303`). Its predicate enables quality only, with AND mode and linked pages excluded (`xr-client/rust/src/settings_sync.rs:73-87`). The local override survives store clear/reconnect and takes precedence until switched off (`xr-client/rust/src/render_store.rs:2556-2575`). Filter acknowledgements are reachable; the previous description of an unreachable branch is retired.
**Open (risk):** the pattern query sees the public nodes plus those owned by the signing pubkey (`src/handlers/graph_access.rs:36-41`), and power-user status plays no part. A headset with an ephemeral signer, or one granted `DEV_MODE_PUBKEY` under dev mode (`src/settings/auth_extractor.rs:25-30`), therefore counts over the public graph only. A desktop signed in as the owner counts over more, and the query page does not say which view answered.
Resolved at a950f4d80: the headset receipt is now on record. On 2026-11-06, on the HP at main 809a859aa, the OpenXR session was focused and ran at 88-90 fps with all three volumes (knowledge 84 nodes, ontology 9,604, Codescape 4,817), with zero script, parse, shader, heartbeat or reconnect errors over 15 minutes (`docs/adr/ADR-2188-the-xr-client-adopts-the-overview-first-contract-without-bloom.md:52`, `docs/XR-client.md:8`). ADR-2188 activation is now live (`docs/adr/ADR-2188-the-xr-client-adopts-the-overview-first-contract-without-bloom.md:7`).

**Open:** the receipt measures frame rate and errors only. Visual legibility of the rail and pages in the headset is still a human check (`docs/adr/ADR-2188-the-xr-client-adopts-the-overview-first-contract-without-bloom.md:52`).
