---
id: VC-36
title: Godot + gdext OpenXR immersive client
area: visionclaw
governing:
  - ../project/docs/XR-client.md
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2032, ADR-2033, ADR-2034, ADR-2035, ADR-2036, ADR-2039, ADR-2076, ADR-2079, ADR-2107, ADR-2108, ADR-2109, ADR-2133, ADR-2134, ADR-2135, ADR-2141, ADR-2142, ADR-2143, ADR-2186, ADR-2188, ADR-2189]
sources:
  - ../project/docs/XR-client.md
  - ../project/docs/BASELINE-architecture.md
  - ../project/xr-client/project.godot
  - ../project/xr-client/scripts/xr_boot.gd
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/scripts/hud.gd
  - ../project/xr-client/scripts/hud_ia.gd
  - ../project/xr-client/scripts/label_budget.gd
  - ../project/xr-client/tests/unit/test_label_budget.gd
  - ../project/xr-client/scripts/xr_prefs.gd
  - ../project/xr-client/scripts/spatial_volume.gd
  - ../project/xr-client/scripts/highlight_writer.gd
  - ../project/xr-client/scripts/space_portals.gd
  - ../project/docs/adr/ADR-2188-the-xr-client-adopts-the-overview-first-contract-without-bloom.md
  - ../project/docs/adr/ADR-2189-desktop-and-xr-menus-share-one-seven-section-information-architecture.md
  - ../project/xr-client/data/ia.json
  - ../project/xr-client/tests/unit/test_hud_ia.gd
  - ../project/xr-client/openxr_action_map.tres
  - ../project/xr-client/rust/src/lib.rs
  - ../project/xr-client/rust/src/binary_protocol.rs
  - ../project/xr-client/rust/src/render_store.rs
  - ../project/xr-client/rust/src/transport.rs
  - ../project/xr-client/rust/src/liveness.rs
  - ../project/xr-client/rust/src/presence.rs
  - ../project/xr-client/rust/src/signer.rs
  - ../project/xr-client/rust/src/webrtc_audio.rs
  - ../project/xr-client/rust/perf-regression/src/main.rs
  - ../project/xr-client/rust/Cargo.toml
  - ../project/src/actors/gpu/force_compute_actor.rs
  - ../project/src/handlers/layout_handler.rs
  - ../project/src/utils/auth.rs
  - ../project/src/main.rs
  - ../project/docker-compose.unified.yml
  - ../project/src/actors/presence_actor.rs
  - ../project/xr-client/rust/src/avatar_state.rs
  - ../project/xr-client/rust/src/gaze.rs
  - ../project/xr-client/rust/src/interaction.rs
  - ../project/xr-client/rust/src/lod.rs
  - ../project/xr-client/rust/src/proxemics.rs
  - ../project/xr-client/rust/src/selection.rs
  - ../project/xr-client/scenes/GraphScene.tscn
  - ../project/xr-client/materials/node_halo.gdshader
  - ../project/xr-client/scripts/spatial_environment.gd
  - ../project/xr-client/scripts/xr_theme.gd
  - ../project/xr-client/scripts/agent_avatar.gd
  - ../project/xr-client/materials/spatial_floor.gdshader
  - ../project/xr-client/tests/spatial_visual_fixture.gd
  - ../project/xr-client/scripts/agent_choreography.gd
  - ../project/xr-client/scripts/agent_role.gd
  - ../project/xr-client/scripts/agent_effects.gd
  - ../project/xr-client/tests/unit/test_agent_choreography.gd
  - ../project/xr-client/tests/unit/test_write_denied_notice.gd
  - ../project/docs/adr/ADR-2109-xr-agent-embodiment-single-pose-owner-and-demo-via-ingest.md
  - ../project/xr-client/rust/src/render_store_pack.rs
  - ../project/xr-client/rust/src/frame_budget.rs
  - ../project/xr-client/rust/src/settings_sync.rs
  - ../project/xr-client/rust/src/hulls.rs
  - ../project/xr-client/rust/src/memory_cloud.rs
  - ../project/xr-client/rust/src/memory_route.rs
  - ../project/xr-client/rust/src/memory_query.rs
  - ../project/xr-client/rust/src/cloud_frame.rs
  - ../project/xr-client/rust/src/pulse.rs
  - ../project/xr-client/scripts/node_lod.gd
  - ../project/xr-client/scripts/frame_budget_pass.gd
  - ../project/xr-client/scripts/graph_parity.gd
  - ../project/xr-client/scripts/beat_pulse.gd
  - ../project/xr-client/scripts/memory_cloud_layer.gd
  - ../project/xr-client/scripts/memory_search.gd
  - ../project/src/actors/gpu/display_projection.rs
  - ../project/crates/visionclaw-tri-layout/src/lib.rs
  - ../project/crates/visionclaw-tri-layout/src/drift.rs
  - ../project/src/handlers/socket_flow_handler/filter_auth.rs
  - ../project/src/settings/auth_extractor.rs
  - ../project/src/handlers/memory_cloud_handler.rs
  - ../project/src/handlers/speech_socket_handler.rs
  - ../project/docs/adr/ADR-2036-defensive-openxr-boot.md
  - ../project/xr-client/scripts/backend_connection.gd
  - ../project/xr-client/scripts/connection_volume_source.gd
  - ../project/src/handlers/socket_flow_handler/http_handler.rs
  - ../project/src/handlers/socket_flow_handler/position_updates.rs
  - ../project/nginx.dev.conf
  - ../project/src/handlers/api_handler/graph/mod.rs
  - ../project/src/handlers/graph_access.rs
  - ../project/src/services/ontology_visibility.rs
  - ../project/src/settings/models.rs
  - ../project/src/actors/client_coordinator_actor.rs
  - ../project/client/src/features/graph/explore/nodeFilter.ts
  - ../project/xr-client/scripts/backend_caps.gd
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** The headset presents Show, Find, Agents, Room, Layout and Settings over the shared section definitions. Rust selects label candidates. Standalone headsets retain their own server address and key.

## For developers

Reviewed at 2e7ecc2 (2026-11-14): the client now detects read silence, jitters graph reconnects and resets their failure count only on the first applied position frame. Resuming an open, down connection redials immediately; manual reconnect releases held nodes before closing the old socket. Local quality filtering takes precedence over received settings and survives reconnect. These are source findings; the dated headset receipts below have not been rerun.

Restamped at 86cdd76: the 2026-10-30 note that the spatial-volume merge 772039bd1 (ADR-2158, ADR-2159, ADR-2164) had not been re-read is closed: VC-36.3, VC-36.4, VC-36.7, VC-36.19, VC-36.22 and VC-36.24 are redrawn, and VC-36.23 has its gate line corrected, against the per-source `BackendConnection`, the per-volume `ConnectionVolumeSource` packing and the edge-run choreography at this stamp. The connections, volumes, portals, grabs and link layer themselves are drawn in VC-40, VC-44, VC-45, VC-46, VC-47 and VC-53, not here.

The [visual-budget and engine-gate audit](51-xr-visual-budget-and-engine-gates.md) qualifies the later extras allowance and 4.8-beta2 target; older engine and allocator descriptions below retain their historical pins.

Restamped at a950f4d80 (2026-11-06): only docs moved. The ADR-2188 headset receipt (`docs/adr/ADR-2188-the-xr-client-adopts-the-overview-first-contract-without-bloom.md:52`, `docs/XR-client.md:8`) resolves the live-run Open, ADR-2189's amendment resolves its acceptance-boundary Drift, and the XR-client.md changelog entry moves later citations down one line.


Restamped at ec785afa9 (2026-11-06): VC-36.3 is redrawn for the signed WebSocket upgrade of `6b811f7a1`, VC-36.8 for the ADR-2189 seven-section HUD, and VC-36.29 and VC-36.30 are new for the ADR-2188 label budget and the headset preferences with Fit. The ADR-2188 overview tier, edge limit and highlight mask are drawn in [VC-51](51-xr-visual-budget-and-engine-gates.md). Evidence at this stamp is headless GUT and Rust units; shader compilation and headset legibility were not checked from the container.

## For the business

The headset is a second way into the same knowledge graph: a person in a VIVE or Quest sees the graph, the memory cloud and the agents at room scale, and can grab and pin nodes when the server lets them write. Its menu maps six places to desktop sections, labels go to the most important nearby nodes, and its own settings survive a restart. What is still unproven is the experience in the headset itself: legibility, comfort and the 90 fps floor are measured by a person wearing it, not by the tests here.

[XR controls, input, queries, labels and preferences](67-xr-controls-and-queries.md)

[XR render data, native classes and agent embodiment](68-xr-render-and-embodiment.md)

## VC-36.1 Boot — OpenXR init, capability probe, deferred scene swap (ADR-2036)

```mermaid
sequenceDiagram
    autonumber
    participant G as Godot runtime<br/>xr-client/project.godot:15
    participant B as xr_boot.gd _ready<br/>xr-client/scripts/xr_boot.gd:9
    participant XS as XRServer<br/>godot builtin
    participant XI as OpenXR XRInterface<br/>vendor addon
    participant P as _probe_capabilities<br/>xr-client/scripts/xr_boot.gd:25
    participant T as _transition_to_graph_scene<br/>xr-client/scripts/xr_boot.gd:53
    participant E as _show_error ErrorOverlay<br/>xr-client/scripts/xr_boot.gd:64

    Note over G: run/main_scene=res://scenes/XRBoot.tscn<br/>project.godot:15 - openxr/enabled=true project.godot:64
    G->>B: _ready()
    B->>XS: find_interface("OpenXR")
    alt interface null
        B->>E: "OpenXR runtime not present."
        Note right of E: push_error + Label3D<br/>xr_boot.gd:64-67 - both error branches return from _ready,<br/>no use_xr, probe or scene swap xr_boot.gd:13 xr_boot.gd:17
    else present but not initialized
        B->>XI: initialize()
        alt returns false
            B->>E: "OpenXR initialise() returned false."
        end
    end
    B->>G: get_viewport().use_xr = true
    B->>P: _probe_capabilities(xr_interface)
    P->>XI: has_method("get_capabilities")
    opt method absent
        P-->>P: warn "capability queries unavailable"
        Note right of P: hand_tracking_available stays false so the<br/>controller-fallback warning also fires xr_boot.gd:32-38
    end
    P->>XI: is_passthrough_supported()
    opt false
        P-->>P: warn "proceeding without passthrough overlay"
    end
    P->>XI: get_capabilities()
    Note over P: XRInterface.XR_HAND_TRACKING = 16 (bit 4)<br/>caps & 16 - xr_boot.gd:34-36
    opt hand tracking bit clear
        P-->>P: warn "falling back to controller input"
    end
    P->>XI: has_method guard, then is_eye_gaze_interaction_supported() xr_boot.gd:47-48
    Note over P,XI: ADR-2036 INVARIANT: eye gaze is only QUERIED.<br/>The action map carries no eye-gaze profile since ER-13, so even a supporting device runs head gaze (Quest 3 = false anyway).<br/>xr_boot.gd:40-50
    opt unsupported or method absent
        P-->>P: warn "head-gaze primary (extension left disabled)"
    end
    P-->>B: _warnings
    opt warnings non-empty
        B->>G: push_warning(joined warnings)
    end
    B->>T: _transition_to_graph_scene()
    T->>T: load("res://scenes/GraphScene.tscn")
    alt load null
        T->>E: "GraphScene.tscn missing."
    else
        T->>G: change_scene_to_packed.call_deferred(graph_scene)
        Note over T,G: ADR-2036 INVARIANT: DEFERRED. A synchronous swap during<br/>_ready trips "Parent node is busy adding/removing children"<br/>while the OpenXR vendor addon is still adding XR nodes<br/>(Godot upstream hazard #113717). xr_boot.gd:58-61
    end
```

## VC-36.2 Renderer and XR project configuration (ADR-2032, forced Compatibility)

```mermaid
flowchart TB
    subgraph cfg["xr-client/project.godot"]
        A["config/features = PackedStringArray('4.3','Forward Mobile')<br/>project.godot:16"]
        R["renderer/rendering_method = 'gl_compatibility'<br/>project.godot:56"]
        RM["renderer/rendering_method.mobile = 'mobile'<br/>project.godot:57"]
        M["anti_aliasing/quality/msaa_3d = 0<br/>project.godot:59"]
        H["viewport/hdr_2d = false<br/>project.godot:60"]
        PH["common/physics_ticks_per_second = 90<br/>project.godot:51"]
        MS["common/max_physics_steps_per_frame = 8<br/>project.godot:52"]
        AL["[autoload] section is EMPTY<br/>project.godot:24"]
    end
    subgraph xr["[xr] block"]
        X1["openxr/enabled = true<br/>project.godot:64"]
        X2["openxr/default_action_map = res://openxr_action_map.tres<br/>project.godot:65"]
        X3["openxr/form_factor = 0 (HMD)<br/>project.godot:66"]
        X4["openxr/view_configuration = 1 (stereo)<br/>project.godot:67"]
        X5["openxr/reference_space = 2 (stage)<br/>project.godot:68"]
        X6["openxr/environment_blend_mode = 0 (opaque)<br/>project.godot:69"]
        X7["openxr/foveation_level = 0 - foveation_dynamic = false<br/>project.godot:70-71"]
        X8["openxr/submit_depth_buffer = true<br/>project.godot:72"]
        X9["openxr/startup_alert = false<br/>project.godot:73"]
    end
    subgraph inv["ADR-2032 consequences that travel with Compatibility"]
        C1["Glow/bloom OFF in WorldEnvironment<br/>glow blanks the second eye under Compat multiview"]
        C2["NVIDIA 580 open driver pinned - 610 fails the GL multiview second eye"]
        C3["Native X11 only - Wayland never brought up"]
        C4["Linear tonemap"]
    end
    cfg ~~~ xr
    xr ~~~ inv
    R --> C1
    R --> C2
    R --> C3
    R --> C4
    A -. "DOC-DRIFT" .-> D1
    D1["project.godot:3-6 names Godot 4.8-beta2 Compatibility as the one runtime.<br/>The 4.3 / Forward Mobile feature array remains editor-managed metadata.<br/>DRIFT: docs/XR-client.md:994-1002 still describes 4.6.1 as the working build.<br/>The dated 4.6.1 and 4.8-beta2 evidence is separated in VC-51"]
    AUD["[audio] driver/enable_input = true<br/>project.godot:22 - the engine may open an input device;<br/>capture itself is opt-in per session, docs/XR-client.md:1270"]
    RM -. "unexercised" .-> D2
    D2["DIVERGENCE: the .mobile override targets the Quest 3 APK,<br/>which is UNBUILT - no Android NDK is provisioned.<br/>90fps was measured only on VIVE Pro + dual RTX 6000.<br/>docs/BASELINE-architecture.md:287-288"]
    RM -. "TENSION" .-> D3
    D3["TENSION: project.godot:2 header still calls the Quest 3 APK the ship<br/>target, while xr-client/scripts/graph_scene.gd:42-43 reworded Quest 3<br/>standalone as a PLANNED target and names the Vive/SteamVR rig as the<br/>currently deployed one. project.godot:2, graph_scene.gd:42-43"]
```

## VC-36.3 Transport — signed /wss upgrade, topology request, position acknowledgements

```mermaid
sequenceDiagram
    autonumber
    participant GS as _connect_from_env<br/>xr-client/scripts/graph_scene.gd:2952
    participant CT as connect_to_server<br/>xr-client/scripts/graph_scene.gd:2989
    participant BC as BackendConnection, one per source<br/>xr-client/scripts/backend_connection.gd:68
    participant BP as BinaryProtocolClient (gdext)<br/>xr-client/rust/src/binary_protocol.rs:1221
    participant TR as spawn_graph_stream<br/>xr-client/rust/src/transport.rs:156
    participant SG as NostrSigner<br/>xr-client/rust/src/signer.rs:26
    participant SV as VisionClaw server /wss

    Note over GS,BC: _ready builds TWO connections, visionclaw with XR_NOSTR_SECRET and codescape with<br/>no secret, each with its own BinaryProtocolClient<br/>graph_scene.gd:1378-1388 (ADR-2159).<br/>GRAPH_STREAM_PATH="/wss" graph_scene.gd:84, PRESENCE_PATH="/ws/presence" graph_scene.gd:85
    GS->>GS: _vc_base() = XR_BACKEND_WS (default ws://localhost:4000), trailing "/" stripped graph_scene.gd:2969-2970
    GS->>CT: connect_to_server(base+"/wss", base+"/ws/presence", XR_ROOM_URN, XR_DISPLAY_NAME, XR_NOSTR_SECRET)
    Note over GS,CT: graph_scene.gd:2953-2960. The graph URL argument is only logged now: each<br/>connection owns its own URL (graph_scene.gd:2996-2998, backend_connection.gd:122-123).<br/>RESOLVED ADR-2076: no token argument - NIP-98 is the only graph-socket credential.<br/>RESOLVED ADR-2058 (see VC-32.1): the server's ?token= fallback is compiled out of release.<br/>DRIFT BASELINE-architecture.md still lists it as open (docs/BASELINE-architecture.md:414)
    CT->>BC: _connect_graph releases held nodes on the old socket, clears the mirror,<br/>then opens every connection graph_scene.gd:3020-3028
    BC->>BC: open() resets this connection's backoff, then _dial backend_connection.gd:131-135
    BC->>BP: close() then connect_to_url(graph_ws_url, secret), generation += 1<br/>backend_connection.gd:399-407
    BP->>BP: clear the store, swap in a fresh inbox, re-arm the freshness gate<br/>binary_protocol.rs:1356-1374
    BP->>TR: spawn_graph_stream(url, nostr_secret_hex, inbox) binary_protocol.rs:1376-1380
    TR->>TR: graph_upgrade_request builds the HTTP upgrade: same-authority Origin,<br/>Sec-WebSocket-Protocol "visionclaw" alone, or plus a signed NIP-98 "nostr." carrier when a secret is set<br/>transport.rs:52, transport.rs:71-73, transport.rs:74-85, transport.rs:87-90
    opt nostr_secret_hex non-empty (the codescape connection never has one)
        TR->>SG: nip98_http_authorization(signed URL, "GET") signer.rs:138
        SG-->>TR: Nostr header, re-encoded URL-safe as the carrier transport.rs:78-84
    end
    alt upgrade request cannot be built (bad scheme or malformed key)
        TR-->>BP: Disconnected, no connect attempted transport.rs:188-192
    end
    TR->>SV: connect_graph: TCP wrapped by ReadClock<br/>then client_async_with_config<br/>transport.rs:111-134, transport.rs:197
    Note over TR,SV: only ws:// accepted in this build, no TLS backend transport.rs:122-123
    Note over TR,SV: the server verifies the carrier before upgrading and answers 401 to a bad or replayed signature,<br/>then echoes the visionclaw subprotocol<br/>src/handlers/socket_flow_handler/http_handler.rs:151-153, src/handlers/socket_flow_handler/http_handler.rs:161-167, src/handlers/socket_flow_handler/http_handler.rs:448
    alt connect fails, including a refused signature
        TR-->>BP: Disconnected pushed into the inbox transport.rs:242 transport.rs:244
        Note right of BP: reconnect scheduled by the connection - see VC-36.4
    else connected
        TR->>SV: Text {"type":"requestInitialData"}
        Note over TR: GRAPH_REQUEST_INITIAL transport.rs:49
        Note over TR,SV: there is no position subscription, the server streams positions to every registered session and waits for the acknowledgements of this client (ADR-2141), the old GRAPH_SUBSCRIBE text frame is removed
        Note over TR: a failed send logs and falls through to Disconnected,<br/>Connected is never pushed transport.rs:205 transport.rs:244
        TR->>BP: Connected pushed only after the topology request is sent transport.rs:211
        BP-->>BC: poll emits connection_changed true binary_protocol.rs:1408-1410
        BC-->>GS: connected_changed(conn_id, true), retry count retained<br/>backend_connection.gd:428-436
        opt server selected NO subprotocol and a secret is set (the older first-message contract)
            TR->>SG: nip98_authenticate_json(url, "GET") signer.rs:126
            TR->>SV: Text authenticate transport.rs:215-221
            Note over TR,SV: never taken against VisionClaw, which always echoes visionclaw,<br/>and never by the codescape connection, which has no secret graph_scene.gd:1381
        end
        loop select over the socket, outbound channel and liveness timer
            Note over TR: defaults: ping every 3 s, expire after 10 s without read progress liveness.rs:46-47<br/>ReadClock counts bytes, large text parsing completion refreshes the clock transport.rs:283-286
            TR->>SV: client Ping when due, break on read-silence expiry transport.rs:255-275
            SV-->>TR: Binary becomes Frame transport.rs:278
            SV-->>TR: Text classified, frames of 64 KiB or more on the blocking pool<br/>transport.rs:283, transport.rs:321, transport.rs:331-335
            SV-->>TR: Ping answered with Pong transport.rs:289
            BP-->>TR: Outbound::Text (drag, pin, topology refetch) or Outbound::Binary (the 0x34 position acknowledgement) from the outbound channel transport.rs:94-101,<br/>transport.rs:299-305
            TR->>BP: push into inbox VecDeque transport.rs:348
        end
    end
    loop every physics tick
        GS->>BC: conn.poll(delta) for each connection, which calls client.poll() graph_scene.gd:3068-3069
        Note over BC: backend_connection.gd:158-160 - drain inbox, decode, emit signals
    end
```

**Invariant:** `Connected` reaches GDScript after sending the topology request (`xr-client/rust/src/transport.rs:207-211`); it does not prove the server is delivering graph data. The first applied position frame emits `stream_live`, which resets the reconnect count (`xr-client/rust/src/binary_protocol.rs:2902-2904`, `xr-client/scripts/backend_connection.gd:446-447`). The watchdog watches read progress; it is not a timeout around every awaited operation. See VC-44.4 for its scope.
**Invariant:** wire ids are valid within one connection generation only; `_dial`, `close` and every topology load bump it (`xr-client/scripts/backend_connection.gd:17-19`, `xr-client/scripts/backend_connection.gd:410-412`), and the client swaps its inbox on reconnect so nothing from the old socket surfaces (`xr-client/rust/src/binary_protocol.rs:1362-1369`).
**Open (risk):** a refused upgrade signature (`src/handlers/socket_flow_handler/http_handler.rs:161-167`) reaches the headset only as a logged connect failure (`xr-client/rust/src/transport.rs:242`) followed by backoff retries, with no HUD notice naming the credential, unlike the REST write path of VC-36.15.
**Debt (loose end):** the first-message `authenticate` fallback (`xr-client/rust/src/transport.rs:212-230`) is justified by Codescape, but the Codescape connection is always built with an empty secret (`xr-client/scripts/graph_scene.gd:1381`) and VisionClaw always selects a subprotocol (`src/handlers/socket_flow_handler/http_handler.rs:10`), so no current connection takes it.

## VC-36.4 Per-socket independent reconnect backoff

```mermaid
stateDiagram-v2
    [*] --> Disconnected
    Disconnected --> Connecting: open() or retry timer fires
    Connecting --> Backoff: connect error or failed topology-request send, both surface as Disconnected
    Connecting --> Subscribed: requestInitialData sent, only then connection_changed true
    Subscribed --> Backoff: close, receive error or read silence, surfaced as Disconnected
    Subscribed --> Streaming: first applied position frame, reset attempts
    Streaming --> Backoff: connection drops
    Streaming --> Closed: close() - no reconnect
    Backoff --> Connecting: timer expires or resume while open and not dialling
    Backoff --> Backoff: presence only, kicked from presence calls the scheduler directly
    Subscribed --> Closed: close() - no reconnect
    note right of Subscribed
        The client has no Authenticated state.
        A configured identity signs the HTTP upgrade itself,
        so a refused signature never connects, transport.rs:52-92
    end note
    note right of Backoff
        GRAPH, per BackendConnection: backoff_delay backend_connection.gd:93-94
        nominal min(base * 2^(max(attempts,1)-1), cap), shortened by up to 20 percent jitter
        jittered_delay backend_connection.gd:99-100, default backend_connection.gd:30
        base 2.0 s backend_connection.gd:26, cap 60.0 s backend_connection.gd:27
        scheduled on a drop only while open backend_connection.gd:440-441, backend_connection.gd:422-425
        timer counted down in poll backend_connection.gd:161-166
        attempts reset on stream_live backend_connection.gd:446-447
        open and eligible resume also reset, backend_connection.gd:131-135, backend_connection.gd:187-193
        PRESENCE, on the scene: _backoff_delay graph_scene.gd:4607-4611
        same 2.0 s / 60.0 s constants graph_scene.gd:38, graph_scene.gd:39
        presence timer graph_scene.gd:4616, kicked entry graph_scene.gd:4890
        INVARIANT every socket backs off INDEPENDENTLY: one
        BackendConnection per source plus the presence socket
        graph_scene.gd:879-881, backend_connection.gd:8-10
    end note
```

**Debt:** the presence socket keeps its own copy of the backoff (`xr-client/scripts/graph_scene.gd:4607-4618`) beside `BackendConnection.backoff_delay` (`xr-client/scripts/backend_connection.gd:93-94`). The base formulas differ at `attempts` 0, which the presence path never passes; graph reconnects additionally use up to 20 percent shortening jitter (`xr-client/scripts/backend_connection.gd:99-100`, `xr-client/scripts/backend_connection.gd:422-425`).
**Drift:** the comment in `_on_client_connection_changed` says a drag-end pin persists across a reconnect (`xr-client/scripts/backend_connection.gd:438-439`), but a drag end records no pin since ADR-2172 F3 (`xr-client/scripts/backend_connection.gd:354-356`).

## VC-36.5 V3 / V5 wire records decoded by the gdext crate

```mermaid
classDiagram
    class FrameHeader {
        +u8 version_byte
        +PROTOCOL_V3 0x03 : binary_protocol.rs:25
        +PROTOCOL_V5 0x05 : binary_protocol.rs:29
        +HEADER_BYTES 1 : binary_protocol.rs:33
        +V5_SEQ_BYTES 8 : binary_protocol.rs:30
        +MSG_AGENT_ACTION 0x23 sibling frame, peeled off before the position decoder : binary_protocol.rs:1028
    }
    class V5Envelope {
        +u8 tag_0x05 offset 0
        +u64 broadcast_seq offset 1..9 LE
        +bytes v3_records offset 9..
    }
    class NodeRecord52 {
        +u32 raw_id offset 0 : parse_node_record binary_protocol.rs:977
        +f32 position_x offset 4
        +f32 position_y offset 8
        +f32 position_z offset 12
        +f32 velocity_x offset 16
        +f32 velocity_y offset 20
        +f32 velocity_z offset 24
        +f32 sssp_distance offset 28
        +i32 sssp_parent offset 32
        +u32 cluster_id offset 36
        +f32 anomaly offset 40
        +u32 community_id offset 44
        +f32 centrality offset 48
        +NODE_RECORD_BYTES 52 : binary_protocol.rs:32
    }
    class NodeIdFlags {
        +NODE_ID_MASK 0x03FF_FFFF : binary_protocol.rs:41
        +AGENT_NODE_FLAG 0x8000_0000 : binary_protocol.rs:42
        +KNOWLEDGE_NODE_FLAG 0x4000_0000 : binary_protocol.rs:43
        +ONTOLOGY_TYPE_MASK 0x1C00_0000 : binary_protocol.rs:44
        +ONTOLOGY_CLASS_FLAG 0x0400_0000 : binary_protocol.rs:45
        +ONTOLOGY_INDIVIDUAL_FLAG 0x0800_0000 : binary_protocol.rs:46
        +ONTOLOGY_PROPERTY_FLAG 0x1000_0000 : binary_protocol.rs:47
    }
    class VisualsKey {
        +u32 community_id
        +u8 centrality_bucket 1/64ths
        +u8 anomaly_bucket 1/16ths
        +of(NodeUpdate) : binary_protocol.rs:131
    }
    V5Envelope "1" o-- "N" NodeRecord52
    NodeRecord52 --> NodeIdFlags
    NodeRecord52 --> VisualsKey : quantised - signal only on change
    FrameHeader <|-- V5Envelope
```

**Debt (loose end):** VisionClaw now writes only the defaults `(INFINITY, -1)` into slot 28 (`docs/BASELINE-architecture.md:256-259`). The headset decodes that slot (`xr-client/rust/src/binary_protocol.rs:992`), sanitises +Inf to 0.0 (`xr-client/rust/src/binary_protocol.rs:961-962`), and no other module reads it, so on the VisionClaw volume the eight SSSP bytes per record carry nothing.

## VC-36.6 Frame ingest — drain, version dispatch, decode and sanitise, then freshness admission

```mermaid
sequenceDiagram
    autonumber
    participant SV as server /wss
    participant IX as transport inbox VecDeque<br/>xr-client/rust/src/transport.rs:159
    participant PL as BinaryProtocolClient::poll<br/>xr-client/rust/src/binary_protocol.rs:1399
    participant EF as emit_frame<br/>xr-client/rust/src/binary_protocol.rs:2807
    participant AD as FreshnessGate::admit_and_ack<br/>xr-client/rust/src/binary_protocol.rs:922
    participant DP as decode_position_frame_with_sequence<br/>xr-client/rust/src/binary_protocol.rs:671
    participant PR as parse_node_record<br/>xr-client/rust/src/binary_protocol.rs:977
    participant SN as sanitize_node_update<br/>xr-client/rust/src/binary_protocol.rs:940
    participant FG as FreshnessGate::admit<br/>xr-client/rust/src/binary_protocol.rs:858
    participant RS as RenderStore<br/>xr-client/rust/src/render_store.rs:524
    participant GD as graph_scene.gd

    SV-->>IX: Binary frame pushed as Frame<br/>transport.rs:278
    GD->>PL: poll() once per physics tick, through each BackendConnection<br/>graph_scene.gd:3068-3069
    PL->>IX: drain the whole inbox into a Vec<br/>binary_protocol.rs:1404
    PL->>EF: Frame(bytes) goes to emit_frame<br/>binary_protocol.rs:1424
    alt first byte is 0x23
        EF-->>PL: MSG_AGENT_ACTION to the agent registry, early return, see VC-36.9<br/>binary_protocol.rs:2812 binary_protocol.rs:2843
    else position frame
        EF->>AD: admit_and_ack(bytes, now_ms) which calls admit_frame<br/>binary_protocol.rs:2852-2853, binary_protocol.rs:906
        AD->>DP: decode first, gate second<br/>binary_protocol.rs:910
        alt version 0x05
            DP-->>AD: read u64 broadcast_seq at 1..9<br/>binary_protocol.rs:686 binary_protocol.rs:696
        else version 0x03
            DP-->>AD: no sequence, None<br/>binary_protocol.rs:685
        else other
            DP-->>EF: DecodeError::BadVersion<br/>binary_protocol.rs:698
            Note right of EF: error! and return, same arm for TooShort and Misaligned<br/>binary_protocol.rs:2861-2863<br/>the quiet warn-and-ignore path is ingest_frame, tests only<br/>binary_protocol.rs:1006
        end
        loop each 52-byte record
            DP->>PR: parse_node_record(chunk)<br/>binary_protocol.rs:711
            PR-->>DP: NodeUpdate
            DP->>SN: sanitize_node_update(u)
            alt non-finite position or velocity, or any position component above WORLD_LIMIT_M
                SN-->>DP: None, record dropped<br/>binary_protocol.rs:941-952
                Note right of SN: WORLD_LIMIT_M = 10_000.0 binary_protocol.rs:38<br/>velocity is checked for finiteness only
            else survives
                SN-->>DP: Some(u), non-finite anomaly, centrality, sssp_distance zeroed<br/>binary_protocol.rs:955-957
            end
        end
        DP-->>AD: Option seq and updates
        AD->>FG: admit(sequence)<br/>binary_protocol.rs:911
        alt no sequence (V3)
            FG-->>AD: AcceptUnsequenced, watermark untouched<br/>binary_protocol.rs:859-864
        else awaiting_resync armed by a Disconnect (any sequenced frame, every frame is a full snapshot)
            FG-->>AD: AcceptResync, watermark re-based even backwards<br/>binary_protocol.rs:867-876
        else seq above watermark
            FG-->>AD: Accept<br/>binary_protocol.rs:884
        else seq equal to watermark
            FG-->>AD: RejectDuplicate<br/>binary_protocol.rs:889
        else seq below watermark
            FG-->>AD: RejectStale<br/>binary_protocol.rs:893
        end
        AD-->>EF: Some(updates) only when is_accepted<br/>binary_protocol.rs:912
        Note right of EF: a rejected frame was already decoded and sanitised, then dropped with warn! and NOT acknowledged, so the server rebuilds the chunk after its ack timeout<br/>binary_protocol.rs:2855-2859<br/>FrameKind and RejectAwaitingResync are removed, there are no deltas (ADR-2139)
        EF->>EF: ack_sequence(verdict) names a sequence only for Accept or AcceptResync, encode_broadcast_ack builds [0x34][u64 seq][u32 nodes][u64 ms]<br/>binary_protocol.rs:741, binary_protocol.rs:728
        EF->>RS: upsert, set_cluster, set_node_kind per update<br/>binary_protocol.rs:2870-2882
        RS-->>GD: node_visuals_updated only when VisualsKey changes or the node is new<br/>binary_protocol.rs:2886
        Note over RS,GD: GraphScene no longer connects this signal to a centrality mirror.<br/>Packing stays in Rust
        EF->>SV: after the records are applied, Outbound::Binary(ack) tells the server, which then builds this client's next chunk (ADR-2141)<br/>binary_protocol.rs:2899-2900
        EF-->>GD: first applied position frame emits stream_live once per connection binary_protocol.rs:2902-2904
        Note over RS,GD: Per-frame signal traffic stays near zero<br/>once communities stabilise. binary_protocol.rs:124-130
    end
    Note over PL,FG: On Disconnected, poll arms FreshnessGate::reconnect<br/>so the next sequenced frame re-baselines<br/>binary_protocol.rs:1416 binary_protocol.rs:853.<br/>connect_to_url arms it too, because an aborted pump never pushes Disconnected<br/>binary_protocol.rs:1370-1373
```

**Debt:** `ingest_frame` is a second decode-and-sink path with a quiet `BadVersion` arm that production never calls, only tests (`xr-client/rust/src/binary_protocol.rs:1006`, `xr-client/rust/src/binary_protocol.rs:3367`). The live path is `emit_frame` (`xr-client/rust/src/binary_protocol.rs:2807`).
**Invariant:** a frame is fully decoded and sanitised before the freshness gate judges it, so a stale frame costs a full decode and is then dropped (`xr-client/rust/src/binary_protocol.rs:910-911`).

## VC-36.9 Agent co-presence and the 0x23 work-beam data plane

```mermaid
sequenceDiagram
    autonumber
    participant SV as server broadcast_to_all<br/>src/utils/binary_protocol.rs MessageType::AgentAction
    participant BP as BinaryProtocolClient::poll<br/>xr-client/rust/src/binary_protocol.rs:1399
    participant DA as decode agent-action batch<br/>xr-client/rust/src/binary_protocol.rs:1135
    participant AS as avatar_state AgentAvatarNode<br/>xr-client/rust/src/avatar_state.rs:455
    participant RS as RenderStore beam buffer<br/>xr-client/rust/src/render_store.rs:524
    participant HD as _build_swarm_page<br/>xr-client/scripts/hud.gd:1372

    Note over SV,BP: MSG_AGENT_ACTION = 0x23 binary_protocol.rs:1028.<br/>Fanned to every /wss client on the SAME binary path as<br/>position frames - separated from 0x03/0x05 by the leading byte.
    SV-->>BP: [0x23][u16 count]([u16 ev_len][ev_len bytes])*
    BP->>DA: decode_agent_actions(frame)
    alt leading byte is not 0x23
        DA-->>BP: None
    else
        loop count events
            DA->>DA: source u32 | target u32 | action u8 | ts u32 | task line
            Note right of DA: build_agent_action_frame mirrors the server<br/>encode_agent_actions binary_protocol.rs:2973
        end
        DA-->>BP: Vec<AgentAction>
    end
    BP->>AS: update per-agent activity + gaze attention
    BP->>BP: record last_agent_action instant binary_protocol.rs:2815
    Note over BP: last_agent_action_age_ms returns -1 if none has arrived<br/>binary_protocol.rs:1870 - P1 liveness probe
    AS->>RS: agent status -> beam target + status code
    RS-->>RS: beam re-routes to the fold representative when the<br/>real target is folded away (render_store.rs:3234 test)
    BP->>HD: swarm roster update
    HD->>HD: SWARM_STATUS_COLORS {0 idle slate, 1 working green,<br/>2 blocked amber-red, 3 done cyan-white} hud.gd:292
    Note over HD: Mirrors render_store::agent_status_color - ADR-140 Pillar 3
    Note over AS,RS: INVARIANT: evidence only moves forward. record_agent_action rejects an<br/>action no newer than the record's evidence_ts (render_store.rs:959) and<br/>set_agent_state_at does the same (render_store.rs:1040), both via ts_is_newer<br/>(render_store.rs:512). Stale hits increment agent_actions_stale /<br/>agent_states_stale and expire_stale_agents (render_store.rs:1062) ages records out.<br/>RESOLVED: the XR-client.md paragraph that claimed actions were stored without<br/>freshness checks has been superseded in the governing doc
    RS->>RS: agent_hover_offset(target, agent_id, HOVER_RADIUS)
    Note over RS: Hover motion IS implemented. Golden-angle walk 2.3999632 rad keyed by<br/>agent id fans multiple agents around one node instead of stacking them,<br/>lifted by HOVER_LIFT. HOVER_RADIUS = 1.5 render_store.rs:441, render_store.rs:451-461
    Note over RS: Per-node target priority in hunt render_store.rs:1886-1896 - a grabbed node is<br/>pinned, an ACTIVE AGENT hovers at its target (local hover point, not a<br/>server position), a member folding IN chases its representative, everything<br/>else eases to self.targets. DIVERGENCE agent endpoints use LOCAL positions<br/>directly while beam targets are fold-remapped and drawn-gated - the closeout<br/>asks for explicit state precedence, expiry and visible stale/error handling.<br/>docs/XR-client.md 'Estate closeout qualification 2026-09-04'
    Note over RS,HD: ADR-2109 changed WHERE a beam starts, not what feeds the registry.<br/>The registry is now also the source of embodiment - see VC-36.21.<br/>graph_scene.gd:4236
```

## VC-36.12 Constrained layouts and the DAG-rank label accept (ADR-2035)

```mermaid
sequenceDiagram
    autonumber
    participant HD as hud.gd Layout tab
    participant GS as graph_scene.gd
    participant PM as _post_layout_mode<br/>xr-client/scripts/graph_scene.gd:2762
    participant PR as _post_radial<br/>xr-client/scripts/graph_scene.gd:2782
    participant LH as layout_handler.rs<br/>src/handlers/layout_handler.rs:45
    participant FC as force_compute_actor.rs<br/>src/actors/gpu/force_compute_actor.rs:450
    participant DR as compute_dag_ranks<br/>src/actors/gpu/force_compute_actor.rs:469

    Note over GS: LAYOUT_MODES = [forceDirected, hierarchical, radial, spectral,<br/>temporal, clustered] graph_scene.gd:946. DRIFT the server no longer advertises the<br/>same list: LIVE_LAYOUT_MODES is forceDirected, hierarchical, radial, dagLeftRight,<br/>typeClustering, spectral, temporal (layout_handler.rs:23-31), served by GET at :33-42.<br/>clustered is accepted but not advertised (:20-22, parse at :64-71), and the headset's<br/>cycle can never reach dagLeftRight or typeClustering
    HD->>GS: control_pressed("layout_cycle")
    GS->>GS: next_idx = (_layout_mode_idx + 1) % LAYOUT_MODES.size() graph_scene.gd:2754
    GS->>PM: _post_layout_mode(LAYOUT_MODES[next_idx])
    PM->>LH: POST /api/layout/mode + NIP-98 header
    HD->>GS: control_pressed("radial:<dagRank|typeTier|ego>")
    GS->>PR: _post_radial(mode)
    PR->>LH: POST /api/layout/radial (server layout_handler.rs:168-199)
    HD->>GS: Hierarchy toggle
    GS->>LH: PUT dagBiasK = 0.6 on / 0.0 off graph_scene.gd:2696
    HD->>GS: Shells +/- nudge
    GS->>LH: PUT dagLevelDistance graph_scene.gd:2708
    LH->>FC: SetRadialLayout{DagRank}
    loop each edge
        FC->>FC: hierarchy_pairs - filter edge.asserts_subsumption
        alt owl_property_iri provenance is rdfs:subClassOf
            FC-->>DR: (parent_idx, child_idx) pair
            Note right of FC: ADR-2035 AMENDED 2026-10-02 (N-14): ranks key on<br/>subClassOf PROVENANCE (Edge.asserts_subsumption),<br/>never on the bare "hierarchical" force label.<br/>force_compute_actor.rs:443-449, :450-467
        else equivalentClass, sameAs, subPropertyOf, instance-of,<br/>domain membership, or no provenance at all
            FC-->>DR: skipped - edge not on the GPU is skipped too
            Note right of FC: the ingest folds equivalence, sameAs, sub-property<br/>and instance-of into the same "hierarchical" label and<br/>domain membership has its own label - ranking any of<br/>them would fabricate layers. force_compute_actor.rs:443-448
        end
    end
    DR->>DR: ranks initialised to -1.0 for every node
    alt num_nodes == 0 or hierarchy_edges empty
        DR-->>LH: all nodes stay -1.0 (unranked)
        Note right of DR: Before the accept landed (73540faa0) EVERY node stayed<br/>unranked, so Radial: DAG and the Hierarchy toggle were<br/>silently inert - reported in-headset as the Radial Shells<br/>buttons "appearing disconnected". force_compute_actor.rs:469-473
    else
        DR-->>LH: ranks assigned
    end
    Note over FC: RESOLVED DOC-DRIFT: docs/XR-client.md 0.1.3 (2026-10-02) now<br/>documents the provenance keying, and the corrected doc-comment<br/>at force_compute_actor.rs:443-449 is committed at this revision -<br/>the old excludes-vs-accepts contradiction is gone from both.
    Note over DR: RESOLVED ADR-2079, SUPERSEDED by the amendment: the closeout's<br/>predicate test is replaced by only_subsumption_provenance_ranks<br/>at force_compute_actor.rs:5538 - bare "hierarchical" with no<br/>subClassOf IRI is now REJECTED, and equivalence, sub-property,<br/>sameAs and instance-of foldings stay out of the rank space.
    Note over FC,DR: RESOLVED DIVERGENCE: the old lossy-accept cost is gone - a<br/>domain-membership edge under "hierarchical" no longer ranks and<br/>can no longer shortcut a subclass chain (BFS lift), asserted by<br/>membership_edges_neither_rank_nor_shortcut_a_subclass_chain at<br/>force_compute_actor.rs:5618 and a_domain_root_never_ranks_below_its_own_members at force_compute_actor.rs:5430.
```
