---
id: VC-40
title: XR backend capability table, per-volume request gate, the retired exclusive switch and the Codescape palette (ADR-2143 A6, ADR-2159)
area: visionclaw
governing:
  - ../project/docs/XR-client.md
  - ../project/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md
  - ../project/docs/adr/ADR-2159-the-xr-client-holds-one-backend-connection-per-content-source.md
adrs: [ADR-2143, ADR-2159, ADR-2172, ADR-2134, ADR-2108, ADR-2189]
sources:
  - ../project/docs/XR-client.md
  - ../project/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md
  - ../project/docs/adr/ADR-2159-the-xr-client-holds-one-backend-connection-per-content-source.md
  - ../project/xr-client/scripts/backend_caps.gd
  - ../project/xr-client/scripts/backend_connection.gd
  - ../project/xr-client/scripts/connection_volume_source.gd
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/scripts/hud.gd
  - ../project/xr-client/scripts/graph_parity.gd
  - ../project/xr-client/rust/src/domain_palette.rs
  - ../project/xr-client/rust/src/render_store.rs
  - ../project/xr-client/rust/src/binary_protocol.rs
  - ../project/xr-client/tests/unit/test_backend_caps.gd
  - ../project/xr-client/tests/unit/test_hud_tabs.gd
  - ../project/xr-client/tests/unit/test_graph_parity.gd
  - ../project/xr-client/tests/unit/test_backend_switch.gd
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
---

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959)** Node controls lose their target when the node leaves the graph. Back follows the headset’s six-place navigation history.<br/>ADR-2143 A6 (2026-10-21) introduced the capability table, the request gate, the HUD greying, an exclusive `_switch_backend` and the Codescape palette. ADR-2159 then replaced the exclusive switch with one `BackendConnection` per content source; [VC-44](44-xr-concurrent-backend-connections.md) maps that arrangement. This topic was restamped on 2026-11-02 at the VisionClaw pin and redrawn: VC-40.1 shows the table and gate as they now run per volume, VC-40.2 shows what replaced the switch's hygiene, and VC-40.3 shows the palette and a gap in how it reaches the Codescape volume. Evidence is source tracing; no headset or GUT run was made for this review.

## For the business

Knowledge and code each keep their own connection, and the headset greys out any control the focused source cannot serve rather than letting a request fail silently. The menu now follows the seven shared sections, and a whole section hides only when none of its pages applies. One gap remains visible to a viewer: the code volume does not get the code palette.

## VC-40.1 One capability table gates every server-bound request per volume and greys the matching controls

```mermaid
flowchart TB
    subgraph TABLE["backend_caps.gd: pure data, no I/O"]
        KEYS["thirteen surfaces: physics_write, layout_mode, radial, fold, cycles, demo, memory_cloud,<br/>pattern_query, canary, node_relations, intervention, pin, drag<br/>xr-client/scripts/backend_caps.gd:20 xr-client/scripts/backend_caps.gd:32 xr-client/scripts/backend_caps.gd:34"]
        MODE["for_mode: VisionClaw and any unknown mode grant everything; Codescape grants CODESCAPE_SUPPORTED, which is empty<br/>xr-client/scripts/backend_caps.gd:45 xr-client/scripts/backend_caps.gd:100"]
        AMAP["ACTION_CAPS and ACTION_PREFIX_CAPS: every server-bound HUD action to its surface,<br/>forces_step:, memory_preset:, memory_hit:, memory_typed: by prefix<br/>xr-client/scripts/backend_caps.gd:49 xr-client/scripts/backend_caps.gd:77 xr-client/scripts/backend_caps.gd:133"]
        TMAP["TAB_CAPS: forces, swarm and pins have no live control left on Codescape, so the whole tab hides<br/>xr-client/scripts/backend_caps.gd:87 xr-client/scripts/backend_caps.gd:115"]
        KEYS --> MODE
        MODE --> AMAP
        MODE --> TMAP
    end
    subgraph CONN["each BackendConnection holds its own caps"]
        CGATE["gate(cap, label, quiet): true when served, else emits refused and sends nothing<br/>xr-client/scripts/backend_connection.gd:203 xr-client/scripts/backend_connection.gd:207"]
        DRAG["drag start, update and end ask the DRAG gate before the client is called<br/>xr-client/scripts/backend_connection.gd:331,340,349"]
    end
    subgraph SCENE["graph_scene.gd: the gate sits at the request, routed by the focused volume"]
        GATE["_gate_for_volume resolves the volume's connection and asks its gate<br/>xr-client/scripts/graph_scene.gd:2256 xr-client/scripts/graph_scene.gd:2262"]
        CTRL["_on_hud_control refuses a gated action before graph_parity.handle_control sees it<br/>xr-client/scripts/graph_scene.gd:2385 xr-client/scripts/graph_scene.gd:2386 xr-client/scripts/graph_scene.gd:2388"]
        REQ["request helpers ask the gate: fold, cycles, layout mode, radial, unpin all (PIN), reset, physics PUT,<br/>canary (quiet), relations (quiet), expand, pattern count (quiet) and execute, demo<br/>xr-client/scripts/graph_scene.gd:2547 xr-client/scripts/graph_scene.gd:2654 xr-client/scripts/graph_scene.gd:2765 xr-client/scripts/graph_scene.gd:2788 xr-client/scripts/graph_scene.gd:2808 xr-client/scripts/graph_scene.gd:2886 xr-client/scripts/graph_scene.gd:2930 xr-client/scripts/graph_scene.gd:4535 xr-client/scripts/graph_scene.gd:5028 xr-client/scripts/graph_scene.gd:5094 xr-client/scripts/graph_scene.gd:5443 xr-client/scripts/graph_scene.gd:5513 xr-client/scripts/graph_scene.gd:5568"]
        PAR["graph_parity.gd asks backend_supports, the focused volume's connection, before its forces write and its demo poll<br/>xr-client/scripts/graph_parity.gd:355 xr-client/scripts/graph_parity.gd:407 xr-client/scripts/graph_scene.gd:2246"]
        SYNC["_sync_hud_backend pushes the focused connection's caps to the HUD<br/>xr-client/scripts/graph_scene.gd:2208 xr-client/scripts/graph_scene.gd:2217"]
        GATE --> CTRL
        GATE --> REQ
    end
    subgraph HUD["hud.gd: grey, never reflow"]
        REG["_action_btn keeps an action-to-buttons registry and the original hint<br/>xr-client/scripts/hud.gd:1794"]
        APPLY["_apply_cap_to_button: disabled plus UNSUPPORTED_HINT, restored when the capability returns<br/>xr-client/scripts/hud.gd:1812 xr-client/scripts/backend_caps.gd:94"]
        SET["set_backend_capabilities: every registered button, the memory type field, pattern Execute,<br/>a section tab shows while any of its pages is live (ADR-2189),<br/>a hidden active page falls back to the Layers page<br/>xr-client/scripts/hud.gd:1823 xr-client/scripts/hud.gd:1843 xr-client/scripts/hud.gd:1845 xr-client/scripts/hud.gd:1847 xr-client/scripts/hud.gd:1848 xr-client/scripts/hud.gd:281"]
        DEC["intervention decide POST refused with the same hint when the caps lack the broker route<br/>xr-client/scripts/hud.gd:2654 xr-client/scripts/hud.gd:2662"]
        REG --> APPLY --> SET
        SET --> DEC
    end
    MODE --> CGATE
    CGATE --> GATE
    CGATE --> DRAG
    SYNC -->|"set_backend_capabilities(conn.caps)"| SET
    INV["INVARIANT: the UI and the network cannot drift apart - hiding a tab is cosmetic, the gate in the request helper is the property<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:339"]
    T1["GUT: test_backend_caps pins the table, test_hud_tabs the greying, hidden tabs, fallback and restore<br/>xr-client/tests/unit/test_backend_caps.gd:8 xr-client/tests/unit/test_hud_tabs.gd:287 xr-client/tests/unit/test_hud_tabs.gd:317"]
    REQ --> INV
    SET --> T1
```

**What it shows.** Codescape serves the graph stream, presence, voice, a read-only physics view and settlement, and answers 404 (405 for the physics PUT) to every knowledge route by design. One table names each surface; each connection holds its own copy and refuses at its gate; the scene routes a request through the focused volume's connection; the HUD greys from the focused connection's table. Since the A6 text, the table has gained `drag` (ADR-2158 E9), and the drag-end pin record it listed is gone (ADR-2172 F3). **Why it is this way.** The advisor's objection to gating at the action name was that `graph_parity.handle_control` and its per-frame demo poll issue HTTP of their own, so only a gate at the point of sending covers every route out (ADR-2143-codescape-section-separate-workspace-and-port.md:333-340). ADR-2159 moved the table from a scene-wide `_caps` onto each connection.

**Drift:** ADR-2143 A6 item 2 still names `GraphScene._gate(cap, label)` and the drag-end pin record (`ADR-2143-codescape-section-separate-workspace-and-port.md:333,336`); the gate is now `_gate_for_volume` over `BackendConnection.gate` (`graph_scene.gd:2256`; `backend_connection.gd:203`).

## VC-40.2 The exclusive switch is retired; its hygiene now lives in focus sync and connection close

```mermaid
flowchart TD
    GONE["GUT asserts the scene has no _switch_backend<br/>xr-client/tests/unit/test_backend_switch.gd:32"]
    FOCUS["Focus change, portal entry and connection change all re-sync the HUD<br/>xr-client/scripts/graph_scene.gd:2326 xr-client/scripts/graph_scene.gd:1564 xr-client/scripts/graph_scene.gd:4659"] --> SYNC["_sync_hud_backend: focused connection's caps to the HUD<br/>xr-client/scripts/graph_scene.gd:2208 xr-client/scripts/graph_scene.gd:2217"]
    SYNC --> MEM["memory cloud and search follow the live base, folded away where the route is absent<br/>xr-client/scripts/graph_scene.gd:2222 xr-client/scripts/graph_scene.gd:2223 xr-client/scripts/graph_scene.gd:2227"]
    MEM --> BASE["the base is always the VisionClaw connection's origin<br/>xr-client/scripts/graph_scene.gd:2983 xr-client/scripts/graph_scene.gd:2985"]
    CLOSE["BackendConnection.close: cancel its own HTTPRequests, release its pins while the socket is up,<br/>close the client, bump the generation<br/>xr-client/scripts/backend_connection.gd:142 xr-client/scripts/backend_connection.gd:149 xr-client/scripts/backend_connection.gd:150 xr-client/scripts/backend_connection.gd:154"]
    PINS["release_pins iterates a set nothing fills since ADR-2172 F3<br/>xr-client/scripts/backend_connection.gd:378 xr-client/scripts/backend_connection.gd:61"]
    CLOSE --> PINS
    PAR["graph_parity.on_backend_switched still cancels polls and re-reads physics<br/>xr-client/scripts/graph_parity.gd:493"] -.-> DEBT["DEBT: no production caller; only test_graph_parity reaches it<br/>xr-client/tests/unit/test_graph_parity.gd:256"]
    DOC["A6 item 4 and the XR client doc still describe _switch_backend<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:346 docs/XR-client.md:1355"] -.-> GONE
```

**What it shows.** There is no switch to abandon a server any more: both connections stay open, and each owns its requests, pins and generation. What A6 did at a switch now happens in two places: focus changes re-sync the HUD's capability table, and a connection's `close()` cancels its own requests and releases its own pins. Memory always talks to VisionClaw, so it no longer needs re-pointing for correctness. **Why it is this way.** ADR-2159 D1 gives each connection its own client, acknowledgement sequence and request state, so ids from one source can no longer be applied to another by a late reply; the epoch problem that A6 item 4 solved is now solved by per-connection generations (VC-44, VC-53.2).

**Debt:** `graph_parity.on_backend_switched` (`graph_parity.gd:493`) survives with no production caller; delete it or wire it to a connection event.

**Drift:** `docs/XR-client.md:1355` ("Switch hygiene. `_switch_backend` cancels ...") and ADR-2143 A6 item 4 (`:347`) describe a function the scene no longer has, while `docs/XR-client.md:1239` correctly says `BackendConnection` replaced it.

## VC-40.3 Colour mode 2, the Codescape web client's palette, reaches only the VisionClaw client

```mermaid
flowchart LR
    ENUM["ColorMode: Domain 0 (default), Community 1, Codescape 2; for_backend picks 2 for codescape, 0 otherwise<br/>xr-client/rust/src/domain_palette.rs:48 xr-client/rust/src/domain_palette.rs:50 xr-client/rust/src/domain_palette.rs:64 xr-client/rust/src/domain_palette.rs:82"]
    GD["gdext: set_color_mode and default_color_mode_for_backend, per client<br/>xr-client/rust/src/binary_protocol.rs:1583 xr-client/rust/src/binary_protocol.rs:1596"]
    PAL["codescape_community_color: hue (community * 83) mod 360, CSS hsl() at 0.68 / 0.56, no per-node fallback,<br/>activity heat keeps the warm blend<br/>xr-client/rust/src/render_store.rs:279 xr-client/rust/src/render_store.rs:282"]
    BASE["base_color picks the palette per node slot when the node buffer is packed<br/>xr-client/rust/src/render_store.rs:2511 xr-client/rust/src/render_store.rs:2515 xr-client/rust/src/render_store.rs:2045"]
    CYC["Encode page Colour button cycles 0, 1, 2 on the parity client; face reads Domain, Community, Codescape<br/>xr-client/scripts/hud.gd:701 xr-client/scripts/hud.gd:706 xr-client/scripts/graph_parity.gd:121 xr-client/scripts/graph_parity.gd:125 xr-client/scripts/hud.gd:2173"]
    PREF["the VisionClaw mode persists in xr_prefs.cfg and is restored onto the VisionClaw client only<br/>xr-client/scripts/graph_scene.gd:2070 xr-client/scripts/graph_scene.gd:2071 xr-client/scripts/graph_scene.gd:2077"]
    CYC --> PREF
    PREF -.-> D2["DRIFT: the comment says a Codescape switch re-applies its palette,<br/>but apply_backend_palette runs only at boot with visionclaw<br/>xr-client/scripts/graph_scene.gd:2067 xr-client/scripts/graph_scene.gd:2068 xr-client/scripts/graph_scene.gd:1360"]
    DEF["apply_backend_palette runs once, at boot, with visionclaw, on the client parity holds: the VisionClaw client<br/>xr-client/scripts/graph_scene.gd:1359 xr-client/scripts/graph_scene.gd:1360 xr-client/scripts/graph_parity.gd:507"]
    CSV["Codescape volume packs from its own connection's client, whose mode no code sets<br/>xr-client/scripts/connection_volume_source.gd:150 xr-client/scripts/connection_volume_source.gd:158"]
    ENUM --> GD --> PAL --> BASE
    GD --> CYC
    GD --> DEF
    CSV --> BASE
    CSV -.-> GAP["DEBT: the Codescape client stays at Domain, whose fallback is one default swatch for code nodes;<br/>ADR-2159 D1 gives each connection its own palette<br/>ADR-2159-the-xr-client-holds-one-backend-connection-per-content-source.md:37"]
    N1["DIVERGENCE closed in the formula: the browser's swatches are ported exactly<br/>docs/XR-client.md:1362 docs/XR-client.md:1363"]
    PAL --> N1
```

**What it shows.** The palette formula matches the Codescape desktop client, and the Colour button cycles all three modes, but only on the VisionClaw client that `GraphParity` holds. Under ADR-2159 the Codescape volume packs from a second `BinaryProtocolClient` (`connection_volume_source.gd:150`), and nothing calls `set_color_mode` on it, so it keeps the `Domain` default (`domain_palette.rs:50`). **Why it is this way.** A6 selected the palette at each exclusive switch, on the one client there was. When the switch was deleted, `apply_backend_palette` kept its boot call (`graph_scene.gd:1360`) and lost its per-switch call. Nobody moved the call onto connection construction. Source tracing only: no headset image was taken to confirm the colours drawn.


**Drift:** `docs/XR-client.md:1366` still says `apply_backend_palette` selects the backend's default "at boot and on every switch".
