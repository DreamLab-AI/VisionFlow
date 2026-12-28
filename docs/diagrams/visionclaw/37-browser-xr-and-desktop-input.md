---
id: VC-37
title: Browser XR surface and desktop spatial input
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/XR-client.md
adrs: [ADR-2032, ADR-2081, ADR-2169, ADR-2180, ADR-2189]
sources:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/adr/ADR-2081-remove-dead-browser-xr-surface.md
  - ../project/client/src/services/platformManager.ts
  - ../project/client/src/contexts/ApplicationModeContext.tsx
  - ../project/client/src/services/SpaceDriverService.ts
  - ../project/client/src/features/visualisation/hooks/useSpacePilot.ts
  - ../project/client/src/features/control-center/status/useSpacePilot.ts
  - ../project/client/src/features/visualisation/controls/SpacePilotController.ts
  - ../project/client/src/features/visualisation/components/SpacePilotSimpleIntegration.tsx
  - ../project/client/src/features/settings/config/settings.ts
  - ../project/client/src/hooks/useHeadTracking.ts
  - ../project/client/src/features/visualisation/components/HeadTrackedParallaxController.tsx
  - ../project/client/src/features/graph/components/GraphCanvas.tsx
  - ../project/client/src/rendering/rendererFactory.ts
  - ../project/client/src/features/graph/hooks/useCameraAutoFit.ts
  - ../project/client/src/features/graph/components/GraphManager.tsx
  - ../project/client/src/features/graph/components/InstancedLabels.tsx
  - ../project/client/src/features/graph/managers/graphWorkerProxy.ts
  - ../project/client/src/features/visualisation/components/EmbeddingCloudLayer.tsx
  - ../project/client/vite.config.ts
  - ../project/client/package.json
  - ../project/xr-client/project.godot
  - ../project/client/src/app/App.tsx
  - ../project/client/src/services/remoteLogger.ts
  - ../project/client/src/features/graph/contexts/NodePositionContext.tsx
  - ../project/client/src/features/graph/hooks/useGraphEventHandlers.ts
  - ../project/client/src/features/graph/hooks/dragHeartbeat.ts
  - ../project/client/src/features/graph/hooks/__tests__/dragHeartbeat.test.ts
  - ../project/src/handlers/socket_flow_handler/types.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** A failed renderer rebuild surfaces an error. Grabs end with the connection. Pins persist across reloads.

## For developers

SpaceDriver feeds the mounted SpacePilotSimpleIntegration camera controls. VC-37.11 covers the drag heartbeat and [VC-52.6](52-drag-holds-and-observation-gates.md) covers the server hold.

## For the business

A 3D mouse moves the desktop camera. Headsets use the Godot client. A drag keeps a node pinned for other viewers until release.

## VC-37.4 SpaceMouse / SpacePilot — WebHID acquisition and secure-context gate

```mermaid
sequenceDiagram
    autonumber
    participant MOD as module load of SpaceDriverService
    participant IN as SpaceDriverService.initialize<br/>client/src/services/SpaceDriverService.ts:63
    participant HID as navigator.hid (WebHID)
    participant DV as HIDDevice
    participant ST as Status surface hook<br/>client/src/features/control-center/status/useSpacePilot.ts:33
    participant UI as SpacePilotSimpleIntegration<br/>mounted at GraphCanvas.tsx:398

    MOD->>IN: SpaceDriver.initialize() on import, once (SpaceDriverService.ts:318, :320-323)
    IN->>IN: return if isInitialized (SpaceDriverService.ts:64)
    IN->>HID: feature-detect navigator.hid (SpaceDriverService.ts:68)
    alt navigator.hid absent
        IN-->>IN: warn 4 causes - not HTTPS/localhost, browser lacks WebHID,<br/>flag disabled, insecure context (SpaceDriverService.ts:69-73)
        opt window.isSecureContext === false
            IN-->>IN: warn remediation - use http://localhost:3000, use HTTPS,<br/>or chrome://flags insecure-origins-treated-as-secure
            Note right of IN: SpaceDriverService.ts:76-84
        end
        IN-->>IN: dispatchEvent('webhid-unavailable', {isSecureContext, hostname, protocol})
        Note right of IN: SpaceDriverService.ts:87-93 - returns without setting isInitialized
    else navigator.hid present
        IN->>HID: getDevices() (SpaceDriverService.ts:100)
        HID-->>IN: already-paired devices
        IN->>IN: filter on SUPPORTED_VENDOR_IDS (SpaceDriverService.ts:101)
        Note over IN: VENDOR_ID_LOGITECH 0x046d SpaceDriverService.ts:11<br/>VENDOR_ID_3DCONNEXION 0x256f SpaceDriverService.ts:12<br/>SUPPORTED_VENDOR_IDS SpaceDriverService.ts:13
        opt at least one supported paired device
            IN->>DV: openDevice(first candidate) (SpaceDriverService.ts:109-113)
            Note right of IN: DEBT the loop means to try each device until one opens<br/>(SpaceDriverService.ts:107), but openDevice swallows its own<br/>failure (SpaceDriverService.ts:178-180), so opened=true after<br/>the FIRST candidate whatever happened (SpaceDriverService.ts:115-116)
            IN->>DV: addEventListener('inputreport', handleInputReport) (SpaceDriverService.ts:170)
        end
        IN->>HID: addEventListener disconnect and connect (SpaceDriverService.ts:129, :132-140)
        IN->>IN: isInitialized = true (SpaceDriverService.ts:142)
    end
    ST->>IN: connect button calls SpaceDriver.scan() (client/src/features/control-center/status/useSpacePilot.ts:82-88)
    IN->>HID: requestDevice(REQUEST_PARAMS) (SpaceDriverService.ts:289-291)
    Note over IN,HID: DEVICE_FILTERS derived from the vendor ids<br/>SpaceDriverService.ts:14, REQUEST_PARAMS :15
    alt user picks nothing
        HID-->>IN: [] - return false (SpaceDriverService.ts:293-296)
    else device chosen
        IN->>DV: openDevice(devices[0]) (SpaceDriverService.ts:298)
    end
    IN-->>ST: 'connect' event, status chip shows the device (client/src/features/control-center/status/useSpacePilot.ts:54-57)
    IN-->>UI: 'connect' event sets isConnected (SpacePilotSimpleIntegration.tsx:95-97)
    Note over UI: TENSION the status hook seeds from SpaceDriver.isConnected() when it subscribes<br/>(client/src/features/control-center/status/useSpacePilot.ts:73) - the camera integration does not,<br/>so a device opened by the import-time initialize before the canvas mounts<br/>leaves isConnected false and useFrame returns early (SpacePilotSimpleIntegration.tsx:40, :166)
```

**What it shows.** Who actually acquires the device at this pin: the service initialises itself when first imported, the Status surface's hook offers the pairing button, and the camera integration mounted in `GraphCanvas` only listens. **Why it is this way.** WebHID needs a secure context and a user gesture for `requestDevice`; already-paired devices can be opened silently through `getDevices`.

**Debt:** the "try each paired device until one opens" loop stops at the first candidate, because `openDevice` catches and logs its own error instead of rethrowing (client/src/services/SpaceDriverService.ts:107-120, client/src/services/SpaceDriverService.ts:178-180); with two paired devices and the first unplugged, the second is never tried.

**Tension:** the Status hook seeds its state from `SpaceDriver.isConnected()` (client/src/features/control-center/status/useSpacePilot.ts:73) but `SpacePilotSimpleIntegration` starts with `isConnected` false and only flips it on a later `connect` event (client/src/features/visualisation/components/SpacePilotSimpleIntegration.tsx:40, client/src/features/visualisation/components/SpacePilotSimpleIntegration.tsx:95-97). Whether the import-time open beats the canvas mount is a runtime race this source trace cannot settle.

## VC-37.5 SpacePilot HID report decode and the mounted camera drive

```mermaid
sequenceDiagram
    autonumber
    participant DV as HIDDevice inputreport
    participant HR as handleInputReport<br/>client/src/services/SpaceDriverService.ts:219
    participant HT as handleTranslation<br/>client/src/services/SpaceDriverService.ts:249
    participant HRo as handleRotation<br/>client/src/services/SpaceDriverService.ts:260
    participant HB as handleButtons<br/>client/src/services/SpaceDriverService.ts:272
    participant SI as SpacePilotSimpleIntegration listeners<br/>client/src/features/visualisation/components/SpacePilotSimpleIntegration.tsx:150
    participant CAM as three camera via useThree<br/>SpacePilotSimpleIntegration.tsx:12

    DV-->>HR: inputreport event
    HR->>HR: values = new Int16Array(evt.data.buffer)
    Note over HR: log on reports 1-3 then every 1000th<br/>SpaceDriverService.ts:220-223
    alt reportId === REPORT_ID_TRANSLATION (1)
        alt values.length >= 6
            HR->>HT: handleTranslation(values)
            HR->>HRo: handleRotation(Int16Array[values3, values4, values5])
            Note right of HR: SpaceNavigator USB packs all 6 axes into report 1<br/>(12 bytes). SpaceDriverService.ts:228-231
        else 6 bytes
            HR->>HT: handleTranslation(values)
            Note right of HR: SpacePilot sends translation only in report 1<br/>SpaceDriverService.ts:233-234
        end
    else reportId === REPORT_ID_ROTATION (2)
        HR->>HRo: handleRotation(values)
    else reportId === REPORT_ID_BUTTONS (3)
        HR->>HB: handleButtons(new Uint16Array(buffer)[0])
    else unknown
        HR-->>HR: warn 'Unknown report ID' - BREAK
        Note right of HR: SpaceDriverService.ts:243-244
    end
    Note over HR: REPORT_ID_TRANSLATION=1, REPORT_ID_ROTATION=2,<br/>REPORT_ID_BUTTONS=3 SpaceDriverService.ts:18-20
    HT->>SI: CustomEvent 'translate' {x: v0, y: v1, z: v2}
    HRo->>SI: CustomEvent 'rotate' {rx: -v0, ry: -v1, rz: v2}
    Note over HRo: INVARIANT rx and ry are NEGATED, rz is not -<br/>SpaceDriverService.ts:262-266
    HB->>HB: walk 16 bits of buttonBits
    HB->>SI: CustomEvent 'buttons' {buttons: ['[1]','[A]', ...]}
    Note over HB: label = (i+1).toString(16).toUpperCase() so button 10<br/>reads [A]. SpaceDriverService.ts:273-284
    SI->>SI: scale by 1/90, zero below deadzone 0.02 per axis<br/>SpacePilotSimpleIntegration.tsx:112-136
    Note over SI: listeners for connect, disconnect, translate, rotate, buttons<br/>SpacePilotSimpleIntegration.tsx:150-154, torn down at :156-162
    loop useFrame while isConnected
        SI->>SI: exponential smoothing 0.85 SpacePilotSimpleIntegration.tsx:169-177
        SI->>SI: active motion disables OrbitControls, re-enabled only on the next<br/>mouse or wheel event SpacePilotSimpleIntegration.tsx:190-206, :76-92
        SI->>CAM: camera.position and camera.quaternion moved in camera space<br/>SpacePilotSimpleIntegration.tsx:209-225
    end
    Note over SI,CAM: button [1] re-targets OrbitControls at the origin SpacePilotSimpleIntegration.tsx:138-148.<br/>The tuning is a hard-coded literal SpacePilotSimpleIntegration.tsx:29-38
```

**What it shows.** The HID decode is unchanged and sound; what consumes it at this pin is `SpacePilotSimpleIntegration`, mounted inside the canvas (client/src/features/graph/components/GraphCanvas.tsx:398), which drives the camera directly with fixed tuning. **Why it is this way.** The integration hands off with OrbitControls lazily so releasing the puck does not snap the view level (client/src/features/visualisation/components/SpacePilotSimpleIntegration.tsx:61-71).

**Debt:** `client/src/features/visualisation/hooks/useSpacePilot.ts` (the hook with camera, object and navigation modes, client/src/features/visualisation/hooks/useSpacePilot.ts:39) has no importer at this pin, and `SpacePilotController` is imported only by that hook (client/src/features/visualisation/hooks/useSpacePilot.ts:4), so the controller has no production importer. The earlier drawing of this panel routed every event through them.

## VC-37.7 How desktop camera input shares state with the R3F path

```mermaid
flowchart LR
    subgraph inputs["Desktop spatial inputs"]
        SP["SpaceDriver WebHID singleton<br/>client/src/services/SpaceDriverService.ts:318"]
    end
    subgraph r3f["Shared R3F context (useThree)"]
        CAM["PerspectiveCamera"]
    end
    subgraph graph["Graph render path (VC-31)"]
        SAB["worker SharedArrayBuffer positions<br/>getPositionsSync graphWorkerProxy.ts:321"]
        GMx["GraphManager.tsx useFrame copies the buffer once per frame<br/>into the drawn array GraphManager.tsx:436, :449-451"]
        ILx["InstancedLabels reads the drawn array through nodePositionsRef<br/>GraphManager.tsx:776-779"]
        NPC["NodePositionContext module singleton<br/>sharedNodePositions and sharedNodeIdToIndexMap<br/>client/src/features/graph/contexts/NodePositionContext.tsx:8, :11"]
        ECL["EmbeddingCloudLayer reads both to frame the memory cloud<br/>EmbeddingCloudLayer.tsx:48, :85-90"]
    end
    SP --> SIx["SpacePilotSimpleIntegration useThree camera<br/>SpacePilotSimpleIntegration.tsx:12, mounted GraphCanvas.tsx:398"] --> CAM
    SIx -.-> CFG["Camera constants: translation 5, Y 2.5, rotation 0.02<br/>deadzone 0.02, smoothing 0.85, invertRX true<br/>SpacePilotSimpleIntegration.tsx:29-38"]
    SAB --> GMx
    CAM --> GMx
    GMx --> ILx
    GMx --> NPC
    NPC --> ECL
    ILx --> NOTE1
    NOTE1["RESOLVED ADR-2081: the isXRMode prop chain from the platform store<br/>through GraphManager into InstancedLabels is deleted, along with the<br/>constant-false vrMode parameter of buildLabelLines. Label layout takes<br/>no XR input."]
    inputs --> NOTE2
    NOTE2["INVARIANT SpacePilot changes the R3F camera and writes nothing into the position buffers. Position data flows<br/>one way - websocket to worker buffer to drawn copy to renderer<br/>(VC-32, VC-31) - so an input device cannot desynchronise graph state."]
    NPC --> NOTE3
    NOTE3["DEBT: NodePositionContext is named a context but is a module-level<br/>mutable singleton, not a React context. GraphManager publishes the drawn<br/>copy on every frame (GraphManager.tsx:451) and the id map on every<br/>node-set change (GraphManager.tsx:90), and the memory cloud layer reads<br/>them directly. Nothing clears them on unmount, so a reader after a<br/>remount sees the last frame. NodePositionContext.tsx:13-19"]
```

**What it shows.** Who writes the camera and who shares the node positions at this pin. The agent overlay that used to read the singleton (`BotsVisualization.tsx`) was retired in VisionClaw `923f9ae83`; its one reader now is the memory cloud layer, which takes the graph's bounds from it. **Why it is this way.** The drawn array is a per-frame copy so drag and layout transitions write the copy, never the buffer the worker rewrites (client/src/features/graph/components/GraphManager.tsx:447-448).

## VC-37.8 Browser path versus the shipped Godot path

```mermaid
flowchart TB
    subgraph br["Browser client (client/)"]
        B1["Three.js / R3F on WebGPURenderer only, three's WebGL2 backend<br/>when no adapter or forced - createGemRenderer rendererFactory.ts:106, :112-117<br/>mounted as the Canvas gl factory GraphCanvas.tsx:268, see VC-31"]
        B2["no capability probe in the bundle - platformManager.ts<br/>and remoteLogger.ts are imported by nothing"]
        B3["No requestSession, no XRButton, no XR session state<br/>(RESOLVED ADR-2081 - the shell is deleted)"]
        B4["Spatial input = WebHID SpaceMouse via SpacePilotSimpleIntegration<br/>+ MediaPipe head parallax"]
        B5["Binary V3/V5 over /wss to SAB<br/>see VC-32"]
    end
    subgraph gd["Godot XR client (xr-client/)"]
        G1["Godot 4.8-beta2 target + gdext, OpenXR<br/>gl_compatibility on desktop project.godot:56"]
        G1M["TENSION: rendering_method.mobile is 'mobile', so an Android or Quest export<br/>would take the Mobile renderer, not Compatibility, unless overridden<br/>project.godot:57"]
        G1D["DEBT: config/features metadata is still pinned at 4.3 while the single engine target is 4.8-beta2,<br/>to be re-pinned in the editor with the Quest renderer decision<br/>project.godot:3-7"]
        G1 -.-> G1D
        G1 -.-> G1M
        G2["Real stereo submission on SteamVR<br/>ADR-2032"]
        G3["OpenXR action map, 13 interaction profiles<br/>xr-client/openxr_action_map.tres"]
        G4["Hand ray + pinch, head/eye gaze<br/>see VC-36"]
        G5["Same binary V3/V5 wire, decoded in Rust<br/>see VC-36.5"]
    end
    B5 --- SHARED["Shared server surface: /wss binary position stream,<br/>/api REST. Identical V3 52-byte record and V5 envelope."]
    G5 --- SHARED
    B2 --> DIV
    G2 --> DIV
    DIV["RESOLVED ADR-2081: docs/BASELINE-architecture.md:291-292 describes the<br/>React client as 'consuming the binary WebSocket position stream and the<br/>/api REST surface' - which is what the code is. The XR-mode<br/>shell and the unimported @react-three/xr dependency are deleted, so no<br/>reader can mistake the browser client for an immersive one. The immersive<br/>client is the Godot app alone. Babylon.js was already removed<br/>(client/vite.config.ts:47)."]
```

**What it shows.** The two clients side by side: the browser one draws and accepts desktop spatial input, the Godot one is the only immersive client. **Why it is this way.** ADR-2032 put immersive XR in Godot; ADR-2081 removed the browser's unreachable XR shell.

**Tension:** the project forces `gl_compatibility` (xr-client/project.godot:56) but sets `rendering_method.mobile="mobile"` beside it (xr-client/project.godot:57), so the Quest renderer is not the one the desktop runtime verified; the header defers that decision to the editor re-pin (xr-client/project.godot:3-7).

## VC-37.9 SpaceDriver hot-plug — disconnect and reconnect lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant NAV as navigator.hid
    participant SD as SpaceDriver singleton<br/>client/src/services/SpaceDriverService.ts:318
    participant DV as open HIDDevice
    participant SI as SpacePilotSimpleIntegration<br/>client/src/features/visualisation/components/SpacePilotSimpleIntegration.tsx:150
    participant ST as Status surface hook<br/>client/src/features/control-center/status/useSpacePilot.ts:68

    Note over SD,NAV: handleDisconnect bound in the constructor SpaceDriverService.ts:59,<br/>both listeners registered by initialize() SpaceDriverService.ts:129, :132
    NAV-->>SD: 'disconnect' event (unplug, power off)
    SD->>SD: handleDisconnect(evt)<br/>SpaceDriverService.ts:210
    alt evt.device === this.device
        SD->>SD: disconnect()
        SD->>DV: removeEventListener('inputreport') then close()<br/>SpaceDriverService.ts:187-189
        SD-->>SI: dispatchEvent(new Event('disconnect'))<br/>SpaceDriverService.ts:195
        SI->>SI: isConnected false, sync OrbitControls to the camera, re-enable them<br/>SpacePilotSimpleIntegration.tsx:99-110
        SD-->>ST: same event, chip cleared (client/src/features/control-center/status/useSpacePilot.ts:58-62)
    else evt.device is a different, already-idle device
        SD-->>SD: ignored - not the active device (SpaceDriverService.ts:211)
    end
    NAV-->>SD: 'connect' event (device replugged or newly paired)
    Note right of SD: inline closure, not handleDisconnect -<br/>SpaceDriverService.ts:132-140
    alt evt.device.vendorId in SUPPORTED_VENDOR_IDS
        SD->>SD: openDevice(evt.device)
        opt this.device already set
            SD->>DV: disconnect() the previous device first<br/>SpaceDriverService.ts:154-156 - replaces, does not stack
        end
        SD->>DV: device.open(), addEventListener('inputreport')<br/>SpaceDriverService.ts:159, :170
        SD-->>SI: dispatchEvent(new CustomEvent('connect', {device}))<br/>SpaceDriverService.ts:175-177
        SI->>SI: isConnected true SpacePilotSimpleIntegration.tsx:95-97
        SD-->>ST: same event, chip shows the device name (client/src/features/control-center/status/useSpacePilot.ts:54-57)
    else unsupported vendor
        SD-->>SD: connect event ignored - no open() call
    end
    Note over SD,ST: INVARIANT only one device is held at a time -<br/>openDevice() always disconnects the current device first,<br/>SpaceDriverService.ts:154-156. Reconnection is event-driven, not polled.
    Note over SD: DEBT destroy() removes only the disconnect listener SpaceDriverService.ts:307-313 -<br/>the connect closure cannot be removed, so destroy then initialize stacks a second one
```

**What it shows.** Unplug and replug at this pin, with the two live listeners: the camera integration and the Status surface. **Why it is this way.** WebHID reports hot-plug on `navigator.hid`; the service keeps one device and replaces it rather than stacking.

**Debt:** the `connect` handler is an anonymous closure (client/src/services/SpaceDriverService.ts:132-140) and `destroy()` removes only the `disconnect` listener (client/src/services/SpaceDriverService.ts:307-313); nothing in the client calls `destroy()` at this pin, so this is latent.

## VC-37.11 A still desktop drag keeps its server hold alive with a heartbeat

```mermaid
flowchart TD
    START["Drag start sends nodeDragStart with the start position<br/>useGraphEventHandlers.ts:159"] --> BEAT["Any old heartbeat stopped, a new one started<br/>useGraphEventHandlers.ts:171,172"]
    BEAT --> TICK["Every 500 ms resend the current position as nodeDragUpdate<br/>dragHeartbeat.ts:9,15<br/>useGraphEventHandlers.ts:175,176"]
    TICK --> SERVER["Server releases a hold after 2000 ms with no update<br/>types.rs:23"]
    END["Drag end sends nodeDragEnd<br/>useGraphEventHandlers.ts:278"] --> STOP["Heartbeat cleared, also on unmount<br/>useGraphEventHandlers.ts:296,85<br/>dragHeartbeat.ts:16"]
    TEST["Test pins heartbeat below half the timeout<br/>dragHeartbeat.test.ts:5,17"] -.-> DEBT["DEBT: the 2000 ms server timeout is restated<br/>as a client test constant, not shared<br/>dragHeartbeat.test.ts:5"]
    SERVER -.-> DEBT
```

**What it shows.** The desktop only sends an update when the pointer moves, so a held-still node would be dropped without the timer. **Why it is this way.** ADR-2169 made a drag a hold with a 2 s socket timeout (2026-11-01). The heartbeat (`db1ab342d`) is the client half of that contract.
