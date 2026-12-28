---
id: VC-31
title: R3F/Three.js graph render pipeline, overview layer and WASM scene effects
area: visionclaw
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e}
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2135, ADR-2142, ADR-2179, ADR-2181, ADR-2182, ADR-2183, ADR-2184, ADR-2186, ADR-2189]
sources:
  - ../project/client/src/app/MainLayout.tsx
  - ../project/client/src/features/graph/components/GraphCanvas.tsx
  - ../project/client/src/features/graph/components/GraphCanvasWrapper.tsx
  - ../project/client/src/features/graph/components/GraphManager.tsx
  - ../project/client/src/features/graph/components/GemNodes.tsx
  - ../project/client/src/features/bots/components/AgentOverlay.tsx
  - ../project/client/src/features/bots/agentMarkerPass.ts
  - ../project/client/src/store/agentTargetStore.ts
  - ../project/client/src/features/graph/utils/drawnPositions.ts
  - ../project/client/src/features/graph/contexts/NodePositionContext.tsx
  - ../project/client/src/features/graph/components/GlassEdges.tsx
  - ../project/client/src/features/graph/components/InstancedLabels.tsx
  - ../project/client/src/features/graph/components/KnowledgeRings.tsx
  - ../project/client/src/features/graph/components/ClusterHulls.tsx
  - ../project/client/src/features/graph/components/InferredEdges.tsx
  - ../project/client/src/features/graph/components/TimelineScrubber.tsx
  - ../project/client/src/features/graph/components/PerfProbe.tsx
  - ../project/client/src/features/graph/components/NodeContextMenu.tsx
  - ../project/client/src/features/graph/components/NodeDetailPanel.tsx
  - ../project/client/src/features/control-center/drawer/RightDrawer.tsx
  - ../project/client/src/features/graph/hooks/useEdgeBufferComputation.ts
  - ../project/client/src/features/graph/hooks/edgeBufferPlan.ts
  - ../project/client/src/features/graph/hooks/useGraphFiltering.ts
  - ../project/client/src/features/graph/explore/filterRegistry.ts
  - ../project/client/src/features/graph/overview/OverviewLayer.tsx
  - ../project/client/src/features/graph/overview/OverviewEdgeLines.tsx
  - ../project/client/src/features/graph/overview/OverviewNodes.tsx
  - ../project/client/src/features/graph/overview/OverviewEdgeNotice.tsx
  - ../project/client/src/features/graph/overview/nodePositionTexture.ts
  - ../project/client/src/features/graph/overview/overviewEdgeStore.ts
  - ../project/client/src/features/graph/overview/overviewLive.ts
  - ../project/client/src/features/graph/overview/useOverviewMaterial.ts
  - ../project/client/src/features/graph/overview/useRenderFaultWatch.ts
  - ../project/client/src/features/graph/overview/useNodeEncodingSync.ts
  - ../project/client/src/features/graph/overview/tubeSelect.ts
  - ../project/client/src/features/graph/overview/gemLod.ts
  - ../project/client/src/features/graph/overview/edgeStyle.ts
  - ../project/client/src/features/graph/overview/__tests__/edgeOpacity.test.ts
  - ../project/client/src/features/graph/overview/__tests__/overdraw.test.ts
  - ../project/client/src/features/graph/overview/__tests__/tubeSelect.test.ts
  - ../project/client/src/features/graph/utils/layoutTransition.ts
  - ../project/client/src/features/graph/state/analyticColours.ts
  - ../project/client/src/features/bots/components/lineDrawCount.ts
  - ../project/client/src/features/bots/components/AgentTrail.tsx
  - ../project/client/src/features/bots/components/AgentCollabEdges.tsx
  - ../project/client/src/features/control-center/registry/groups/motion.ts
  - ../project/crates/visionclaw-domain/src/types/physics_config.rs
  - ../project/docs/adr/ADR-2181-overview-edges-are-screen-space-lines-with-no-silent-cap.md
  - ../project/client/src/features/control-center/registry/groups/look.ts
  - ../project/client/src/api/settings/defaults.ts
  - ../project/client/src/features/graph/overview/highlightVisual.ts
  - ../project/client/src/features/graph/overview/labelBudget.ts
  - ../project/client/src/features/graph/overview/labelRunner.ts
  - ../project/client/src/features/graph/state/highlightMask.ts
  - ../project/client/src/features/graph/state/nodeEncoding.ts
  - ../project/client/src/features/graph/state/nodeIndex.ts
  - ../project/client/src/features/graph/state/overviewEdgeCapacity.ts
  - ../project/client/src/features/graph/utils/agentNudge.ts
  - ../project/client/src/features/visualisation/components/VirtualAgentMarkers.tsx
  - ../project/client/src/features/graph/hooks/useFpsMonitor.ts
  - ../project/client/src/features/graph/managers/graphWorkerProxy.ts
  - ../project/client/src/features/graph/hooks/useGraphSelection.ts
  - ../project/client/src/store/transientBeamStore.ts
  - ../project/client/src/store/websocket/binaryProtocol.ts
  - ../project/client/src/rendering/GemPostProcessing.tsx
  - ../project/client/src/rendering/postProcessingGuard.ts
  - ../project/client/src/rendering/rendererFactory.ts
  - ../project/client/src/rendering/renderFaults.ts
  - ../project/client/src/rendering/glowEffect.ts
  - ../project/client/src/rendering/StudioEnvironment.tsx
  - ../project/client/src/rendering/bloomLayer.ts
  - ../project/client/src/rendering/troikaConfig.ts
  - ../project/client/src/rendering/materials/GemNodeMaterial.ts
  - ../project/client/src/rendering/materials/CrystalOrbMaterial.ts
  - ../project/client/src/rendering/materials/AgentCapsuleMaterial.ts
  - ../project/client/src/features/bots/agentVisualConstants.ts
  - ../project/client/src/rendering/materials/GlassEdgeMaterial.ts
  - ../project/client/src/rendering/materials/OverviewEdgeMaterial.ts
  - ../project/client/src/rendering/materials/OverviewNodeMaterial.ts
  - ../project/client/src/rendering/text/createTextMaterial.ts
  - ../project/client/src/rendering/text/GlyphAtlas.ts
  - ../project/client/src/rendering/text/textLayout.ts
  - ../project/client/src/wasm/scene-effects-bridge.ts
  - ../project/client/src/hooks/useWasmSceneEffects.ts
  - ../project/client/src/features/visualisation/components/WasmSceneEffects.tsx
  - ../project/client/src/features/visualisation/components/TransientBeamsLayer.tsx
  - ../project/client/src/features/visualisation/components/EmbeddingCloudLayer.tsx
  - ../project/client/src/features/visualisation/hooks/useTransientBeams.ts
  - ../project/client/src/features/visualisation/semanticEncoding.ts
  - ../project/client/crates/scene-effects/src/particles.rs
  - ../project/client/crates/scene-effects/src/energy_wisps.rs
  - ../project/client/crates/scene-effects/src/atmosphere.rs
  - ../project/client/src/wasm/scene-effects/scene_effects.js
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/4900ec60bc1ba9075343fe848c62e64434126c7e...955f9744d959)** Stored visual settings drive rendering. The legend can dim a relation type, and labels use outlined glyphs with accented Latin coverage.

## For developers

The desktop graph is one R3F `Canvas` whose `GraphManager` copies the worker's shared positions once a frame and feeds two edge renderers, two node renderers and one label path. Since 809a859 there is one desktop renderer, three's `WebGPURenderer`, which runs on its own WebGL2 backend where WebGPU is missing (VC-31.6). Every material is TSL; the WebGLRenderer branch, the GLSL twins, the EffectComposer bloom, the DOM label layer and the blend-space correction are deleted (renderer consolidation, 5d1b2d04d). The overview layer (VC-31.12) draws screen-space edge quads and pixel-sized sprites from one float position texture, with glass tubes and gems kept as close-zoom detail (VC-31.4, VC-31.14). A shader that fails on either backend now faults the layer that owns its material, labels included (VC-31.14). Two render-indexed buffers, the highlight mask and the node encoding, are the contracts every drawer reads (VC-31.13). The overview "slab" was a layout pinned to the 400-unit physics bounds, not edge overdraw (VC-31.15). The explore widgets (ADR-2185) and the camera fit (ADR-2180, VC-37) belong to other topics; the explore layer is VC-56.

## For the business

At the default view a visitor sees the whole knowledge graph as dots and fine lines, now as a round cloud rather than a crushed square. Filtering greys the rest out without removing it. Browsers without WebGPU get the same picture through a built-in fallback, not a second, older renderer. If the graph is larger than the screen can draw, or the graphics card cannot build part of the drawing, labels included, a notice says so on the canvas instead of parts disappearing quietly. Rich glass gems and tubes appear only when you zoom in.

[Graph labels, materials, geometry, effects and instancing](66-graph-primitives-and-effects.md)

## VC-31.1 Canvas consumers and shared child tree
```mermaid
flowchart LR
    ML["MainLayoutContent<br/>MainLayout.tsx:15"] -->|mounts| GCW["GraphCanvasWrapper<br/>GraphCanvasWrapper.tsx:134"]
    GCW -->|CanvasErrorBoundary wraps| GC["GraphCanvas<br/>GraphCanvas.tsx:181"]
    GC -->|"gl = createGemRenderer"| CANVAS["R3F Canvas, shadows off as PCFShadowMap<br/>GraphCanvas.tsx:267-271"]
    CANVAS --> CAS["CameraAspectSync<br/>GraphCanvas.tsx:66"]
    CANVAS --> EEC["EnsureEventsConnected<br/>GraphCanvas.tsx:110"]
    CANVAS --> PP["PerfProbe, DEV only, lazy<br/>GraphCanvas.tsx:16, PerfProbe.tsx:388"]
    CANVAS --> ENV["StudioEnvironment cube map, skipped on a software WebGL2 backend<br/>GraphCanvas.tsx:338-340, StudioEnvironment.tsx:53"]
    CANVAS --> WSE["WasmSceneEffects<br/>GraphCanvas.tsx:344, WasmSceneEffects.tsx:538"]
    CANVAS --> EPL["EchoPulseLayer<br/>GraphCanvas.tsx:360"]
    CANVAS --> SPL["SplatScene, world-locked, outside the graph root<br/>GraphCanvas.tsx:363"]
    CANVAS --> ECL["EmbeddingCloudLayer<br/>EmbeddingCloudLayer.tsx:123"]
    CANVAS -->|"canvasReady and nodeCount above 0"| GM["GraphManager<br/>GraphCanvas.tsx:373-374"]
    GM --> GN["GemNodes x3 populations<br/>GraphManager.tsx:679"]
    GM --> GE["GlassEdges x2, main and selection highlight<br/>GraphManager.tsx:707, :724"]
    GM --> OL["OverviewLayer, edges and sprites (VC-31.12)<br/>GraphManager.tsx:736-744"]
    OL --> IE["InferredEdges on the overview path<br/>GraphManager.tsx:743, InferredEdges.tsx:55"]
    GM --> KR["KnowledgeRings<br/>KnowledgeRings.tsx:31"]
    GM --> CH["ClusterHulls<br/>ClusterHulls.tsx:219"]
    GM --> VAM["VirtualAgentMarkers, agents are not graph nodes (ADR-2142)<br/>VirtualAgentMarkers.tsx:35"]
    GM --> TBL["TransientBeamsLayer<br/>GraphManager.tsx:769"]
    GM --> IL["InstancedLabels<br/>GraphManager.tsx:776"]
    CANVAS --> AO["AgentOverlay, nameplates, trails, collab edges, payment labels<br/>GraphCanvas.tsx:382, AgentOverlay.tsx:23"]
    CANVAS --> OC["OrbitControls makeDefault<br/>GraphCanvas.tsx:387"]
    CANVAS --> GPP["GemPostProcessing enabled by glow.enabled<br/>GraphCanvas.tsx:196, :408"]
    GC --> OEN["OverviewEdgeNotice, outside the Canvas<br/>GraphCanvas.tsx:420, OverviewEdgeNotice.tsx:18"]
    GC -->|"provenance.enableTimeline"| TS["TimelineScrubber<br/>GraphCanvas.tsx:433, TimelineScrubber.tsx:76"]
    GC --> SIP["SplatInfoPanel<br/>GraphCanvas.tsx:436"]
    ML --> NCM["NodeContextMenu, HTML overlay<br/>MainLayout.tsx:83, NodeContextMenu.tsx:41"]
    GM -.->|"visionclaw:node-contextmenu CustomEvent"| NCM
    RD["RightDrawer tabs: explore, Memory explorer, node detail (ADR-2189)<br/>RightDrawer.tsx:86, :287, :301, :317"] --> NDP["NodeDetailPanel embedded<br/>NodeDetailPanel.tsx:65"]
    Note1["Note: the Memory explorer and node detail left the canvas and MainLayout for<br/>the drawer (MainLayout.tsx:80). No GraphViewport.tsx exists, it was retired<br/>(GraphCanvas.tsx:369)."]
```

**What it shows.** Who mounts what inside and around the canvas at 809a859. **Why it is this way.** ADR-2189 moved the detail, explore and memory panels into one right-hand drawer, and ADR-2181 D4 needs an in-canvas notice outside the drawing surface. drei's `<Environment>` was replaced because its WebGL cube target fails on the WebGL2 backend (`StudioEnvironment.tsx:6-10`).

**Open (risk):** `StudioEnvironment` was verified only on the WebGL2 backend; the renderer lane had no WebGPU adapter, so the cube-map path on real WebGPU (`StudioEnvironment.tsx:63-69`) is unobserved.

## VC-31.2 GraphManager per-frame hot loop (priority -2) and the edge pass (-0.5)
```mermaid
sequenceDiagram
    autonumber
    participant R3F as R3F render loop
    participant GM as GraphManager.useFrame priority -2<br/>GraphManager.tsx:394
    participant WP as getPositionsSync<br/>graphWorkerProxy.ts:321
    participant DP as drawnPositions<br/>drawnPositions.ts:17,46
    participant LT as lerpLayoutTransition<br/>layoutTransition.ts:37
    participant MP as agentMarkers pass<br/>agentMarkerPass.ts:71,144
    participant SEL as useGraphSelection focusCameraOnNode writes the fly-to refs<br/>useGraphSelection.ts:120-133
    participant EBC as useEdgeBufferComputation useFrame<br/>useEdgeBufferComputation.ts:122, registered at priority -0.5 (:248)
    participant GE as GlassEdges imperative handle<br/>GlassEdges.tsx:491-579

    rect rgb(232,238,250)
    Note over GM: INVARIANT frame order by priority: GraphManager -2 (GraphManager.tsx:504), GemNodes -1 (GemNodes.tsx:1166),<br/>edges -0.5 (useEdgeBufferComputation.ts:248), position texture -0.4 (OverviewLayer.tsx:77), sprites -0.3 (OverviewNodes.tsx:198),<br/>labels 0, post-processing 1 (GemPostProcessing.tsx:270). Every reader sees this frame's drawn copy.
    R3F->>GM: frame(state, delta)
    opt flyToTargetRef.current set (GraphManager.tsx:401)
        GM->>SEL: read flyToTargetRef, flyToLookAtRef, flyToProgressRef
        GM->>GM: progress += delta / 0.6, eased 1-(1-p)^3 - GraphManager.tsx:415-417
        alt p at least 1
            GM->>GM: camera.position.copy(dest), cancelFlyTo() - GraphManager.tsx:427-431
        else in flight
            GM->>GM: lerp camera and OrbitControls pivot - GraphManager.tsx:419-422
        end
    end
    GM->>WP: getPositionsSync() - GraphManager.tsx:436
    alt positions null
        GM-->>R3F: return (skip rest of frame)
    else positions available
        opt nothing published yet and the prefix is all zero
            GM-->>R3F: return, so the overview never sees an all-zero texture - GraphManager.tsx:439-445
        end
        GM->>DP: drawn = drawnPositions.copy(positions), one copy a frame - GraphManager.tsx:449, drawnPositions.ts:26
        GM->>GM: nodePositionsRef.current = drawn, setSharedNodePositions(drawn) - GraphManager.tsx:450-451
        Note over GM: the module-level singleton publishes the drawn copy without a React context (NodePositionContext.tsx:7-8)
        opt transitionRef.current.active (layout mode change)
            GM->>LT: easeInOutQuad progress, lerp every slot by its own degree - GraphManager.tsx:454-462
            LT->>LT: progress / transitionMassFactor(degree), 1 / (1 + sqrt(cc)*0.3) - layoutTransition.ts:9-11, :48
        end
        Note over GM,LT: degrees come from slotDegrees, keyed by the id in each slot, built once per transition<br/>(GraphManager.tsx:292, layoutTransition.ts:18-31). The old render-index lookup is gone.
        GM->>GM: every 30 frames the scene edge from sceneFitBounds - GraphManager.tsx:465-470
        GM->>MP: agentMarkers.step(..., edge, clocks), the only agent position writer - GraphManager.tsx:474-481 (ADR-2142, ADR-2135)
        GM->>DP: applyDrag(dragIndex, hand) once, into the copy - GraphManager.tsx:483-485, drawnPositions.ts:36
        GM->>GM: tickCameraFit() (fit itself: VC-37) - GraphManager.tsx:487
        GM->>GM: fillLabelPositions(drawn, labelCount, labelArr) - GraphManager.tsx:489-502
    end
    end

    rect rgb(240,232,250)
    Note over EBC: the memoised plan is rebuilt only on topology, filter or scaling change (useEdgeBufferComputation.ts:81-88, edgeBufferPlan.ts:67)
    R3F->>EBC: frame()
    alt positions short of nodes.length*3
        EBC-->>R3F: return - useEdgeBufferComputation.ts:131
    else sufficient
        opt tubeLod set: the overview edges are enabled and not faulted, pending included (VC-31.4)
            EBC->>EBC: selectTubeEdges on mask or LOD change, or every 6 frames while camera or layout moves<br/>useEdgeBufferComputation.ts:137-159, tubeSelect.ts:134
        end
        EBC->>EBC: EdgeFrameGate.shouldSkip(frame), same plan, handles, selection, subset and positions<br/>useEdgeBufferComputation.ts:173, edgeBufferPlan.ts:306
        EBC->>EBC: fillEdgeFrame over the whole plan, or over the tube subset only - useEdgeBufferComputation.ts:177-179
        opt selectedNodeId set
            EBC->>GE: fillHighlightFrame then highlightEdgeFlowRef.updatePoints - useEdgeBufferComputation.ts:185-188, edgeBufferPlan.ts:214
        end
        EBC->>GE: updateWidths BEFORE updatePoints, then updateColors - useEdgeBufferComputation.ts:206-209
    end
    end
    Note over GM,EBC: the plan is returned to GraphManager, which hands it to OverviewLayer as a ref plus version, never the plan as a prop (useEdgeBufferComputation.ts:250, GraphManager.tsx:506, :527, :737). See VC-30 for the worker SAB.
```

**What it shows.** One frame of the CPU side: drawn copy, layout transition, agent markers, drag, then the edge pass that feeds either every edge or only the tube subset. **Why it is this way.** One copy of the shared buffer per frame keeps every drawer on the same positions (ADR-2135, ADR-2142). ADR-2181 D3 makes tubes a close-zoom subset whose CPU cost scales with the tube budget, not the edge count. The transition mass now follows the node in each slot (a2ecefdb0), and the unread label tick and frustum are deleted.

## VC-31.6 One renderer: WebGPURenderer, its WebGL2 fallback, the guards and bloom scope
```mermaid
sequenceDiagram
    autonumber
    participant CANVAS as R3F Canvas gl prop
    participant RF as createGemRenderer<br/>rendererFactory.ts:106
    participant WGPU as WebGPURenderer three/webgpu
    participant RFX as renderFaults watches<br/>renderFaults.ts:101, :145
    participant GPP as GemPostProcessing<br/>GemPostProcessing.tsx:48
    participant GUARD as initRenderGuard<br/>postProcessingGuard.ts:44

    CANVAS->>RF: await createGemRenderer(defaultProps)
    RF->>WGPU: new WebGPURenderer(forceWebGL = forceWebGLOverride) - rendererFactory.ts:112-121
    Note over RF,WGPU: no navigator.gpu or no adapter: three's own getFallback runs the WebGL2 backend,<br/>so there is no second renderer class (rendererFactory.ts:97-105)
    RF->>WGPU: race init() against 5 s - rendererFactory.ts:122-127
    alt init throws or times out, and WebGL2 was not forced
        RF->>WGPU: dispose, new WebGPURenderer(forceWebGL true), await init() - rendererFactory.ts:128-134
    end
    RF->>WGPU: ACES tone map, sRGB output, pixel ratio, setSize, ResizeObserver - rendererFactory.ts:136-159
    RF->>RFX: installPipelineErrorWatch on three's console hook, installShaderErrorWatch - rendererFactory.ts:163-167
    RF->>WGPU: wrap renderObject: catch, warn once per object, notifyRenderFault - rendererFactory.ts:173-189
    RF->>RF: rendererCapabilities backend from backendIsWebGPU, never constructor.name - rendererFactory.ts:84-87, :191-212
    RF-->>CANVAS: the one WebGPURenderer, on the WebGPU or the WebGL2 backend

    Note over GPP: glow.* alone drives the effect (glowEffect.ts:22-32), bloom.* is retired. bloomScope emphasis (default), scene or off<br/>GemPostProcessing.tsx:67-75
    alt emphasis
        GPP->>GPP: second pass from a camera on BLOOM_LAYER only, background nulled, threshold 0 - GemPostProcessing.tsx:141-160
    else scene
        GPP->>GPP: scenePass to texture, bloom with the threshold, add - GemPostProcessing.tsx:126-137, :160-162
    else off or glow disabled
        GPP->>GPP: no pipeline, R3F renders the frame - GemPostProcessing.tsx:83-84, :98-107
    end
    GPP->>GPP: RenderPipeline(gl, outputNode), pipelineReady - GemPostProcessing.tsx:165-171
    loop priority 1 while pipelineReady and not ppDisabled (GemPostProcessing.tsx:222-270)
        GPP->>GPP: copy the scene camera into bloomCamera, keep the bloom-only layer mask - GemPostProcessing.tsx:225-230
        alt render succeeds
            GPP->>GUARD: recordRenderSuccess
        else throws
            GPP->>GUARD: recordRenderFailure, MAX 8 (GemPostProcessing.tsx:24)
            opt 8 in a row
                GPP->>GPP: dispose, setPpDisabled(true), R3F renders from now on - GemPostProcessing.tsx:253-268
            end
        end
    end
    Note over GPP: OPEN: a pipeline that fails to BUILD is only logged (GemPostProcessing.tsx:179-181), glow is then<br/>silently absent and no notice says so
```

**What it shows.** One renderer class for the desktop, with three's WebGL2 backend as the fallback, the two failure watches installed for both backends, and glow limited to the bloom layer by default. **Why it is this way.** The operator chose WebGPURenderer only (renderer consolidation, 5d1b2d04d; ADR-2181/2182 implementation notes): every material is TSL, so the WebGL2 backend draws the same scene and the GLSL twins could go. ADR-2182 D4 keeps selective bloom on `BLOOM_LAYER` (`bloomLayer.ts:13`), and ADR-2181 D4 requires the renderObject guard to report faults.

**Tension (parallel):** RESOLVED at visionclaw 46edc196 — the two readers of `glow.enabled` now agree: `GraphCanvas.tsx:196` treats a missing value as on (`!== false`) and `glowEffect.ts:25-27` applies the same rule, so the AND at `GemPostProcessing.tsx:84` no longer lets one default silence the other.

**Open (risk):** `installShaderErrorWatch` patches three's private `backend.createRenderPipeline` and reads `backend.get(...).programGPU` (`renderFaults.ts:148-163`). If a three upgrade renames either, the guard at `:148` turns the watch into a silent no-op, and WebGL2 link failures stop faulting their layer.

**Open (risk):** the WebGL2 retry after a failed WebGPU init is not itself guarded (`rendererFactory.ts:132-133`), and a forced-WebGL init failure rethrows (`:129`); either reaches the canvas error boundary rather than a notice.

## VC-31.10 Frame budget instrumentation -- FPS auto-degrade and PerfProbe
```mermaid
sequenceDiagram
    autonumber
    participant R3F as R3F render loop
    participant FPS as useFpsMonitor.useFrame<br/>useFpsMonitor.ts:36
    participant SETSTORE as settingsStore.updateSettings<br/>useFpsMonitor.ts:117
    participant PP as PerfProbe.useFrame priority -10000<br/>PerfProbe.tsx:407
    participant CTRL as PerfController singleton<br/>PerfProbe.tsx:49, window.__perf

    R3F->>FPS: frame(state, delta) -- mounted inside GraphManager, GraphManager.tsx:161
    alt qualityGates.autoAdjust is false
        FPS->>FPS: reset internal tracking (samples, degradeLevel) but leave visual settings alone
    else autoAdjust enabled
        FPS->>FPS: fps = 1/delta, push to ring buffer, cap SAMPLE_SIZE=60 (about 1s at 60fps)
        alt fewer than 30 samples collected (SAMPLE_SIZE/2)
            FPS-->>R3F: wait for meaningful window
        else enough samples
            FPS->>FPS: avgFps = mean(samples)
            alt avgFps below minFpsThreshold (default 30) and degradeLevel < 3
                alt sustained below threshold for DEGRADE_SUSTAIN_MS=2000ms
                    FPS->>SETSTORE: updateSettings -- degradeLevel++, applyDegradeLevel(level)
                    Note over SETSTORE: level1 particleCount 128 atmosphereResolution 64. level2 wispsEnabled false particleCount 64. level3 sceneEffects.enabled false entirely
                end
            else avgFps recovered above threshold
                FPS->>FPS: reset lastDegradeTime = 0
            end
            alt avgFps above minFpsThreshold+10 (hysteresis band) and degradeLevel > 0
                alt sustained above band for RESTORE_SUSTAIN_MS=3000ms
                    FPS->>SETSTORE: updateSettings -- degradeLevel--, applyDegradeLevel(level)
                end
            end
        end
    end

    Note over PP: DEV-only, lazy-loaded (GraphCanvas.tsx:16), master-gated OFF by default -- zero overhead until window.__perf.on() or query perf=1 or localStorage perfProbe=1
    R3F->>PP: frame() -- priority -10000 runs FIRST every frame, before all other useFrame subscribers
    PP->>CTRL: controller.tick()
    alt controller.enabled false
        CTRL-->>PP: no-op, return immediately
    else armed
        CTRL->>CTRL: frameBuf ring buffer (FRAME_BUF=240 samples) records now-lastFrameTs
        CTRL->>CTRL: snapshot gl.info.render calls/triangles/programs, then gl.info.reset()
        opt now - lastRescan > 1000ms
            CTRL->>CTRL: rescanInstanced -- wrap any new InstancedMesh.setMatrixAt/setColorAt to count per-frame uploads
        end
        loop every reportIntervalMs=4000ms (setInterval, not useFrame)
            CTRL->>CTRL: report() -- console.table of frame p50/p90/p99, rAF callback costs, instanced upload counts, scene census
        end
    end
```

**What it shows.** The FPS auto-degrade ladder and the opt-in DEV PerfProbe. **Why it is this way.** Scene effects are the first thing shed under load. The probe runs first in every frame so it can time the rest.


## VC-31.11 Agent marker pass, a purely visual position over the drawn node positions

```mermaid
sequenceDiagram
    autonumber
    participant WS as 0x23 agent-action dispatch<br/>client/src/store/websocket/binaryProtocol.ts:442
    participant REG as agentTargetStore registry<br/>client/src/store/agentTargetStore.ts:43
    participant GM as GraphManager.useFrame<br/>client/src/features/graph/components/GraphManager.tsx:474
    participant MP as AgentMarkerPass.step<br/>client/src/features/bots/agentMarkerPass.ts:77
    participant NUDGE as stepAgentOffset<br/>client/src/features/graph/utils/agentNudge.ts:62
    participant OUT as positions map, wire id to world point<br/>client/src/features/bots/agentMarkerPass.ts:73

    WS->>REG: pushActions(actions) - presence, targets and lifecycle state<br/>client/src/store/websocket/binaryProtocol.ts:455
    GM->>MP: agentMarkers.step(liveMarkerDeps, resolveNode, triFrame, edge, clocks) once per frame, after the drawn copy<br/>client/src/features/graph/components/GraphManager.tsx:474-481, agentMarkerPass.ts:152-154
    loop each agent in registry.seenAt with live presence (agentMarkerPass.ts:82-83)
        alt no work node on record
            MP->>MP: base = scene centre - agentMarkerPass.ts:87-88
        else work node on screen
            MP->>MP: base = that node's drawn position - agentMarkerPass.ts:89-90
        else work node not on screen
            MP->>MP: skip - the marker is hidden, never drawn elsewhere - agentMarkerPass.ts:91-92
        end
        MP->>MP: plus the id-hashed hover ring and the activity drift (drift stepped once per pass)<br/>agentMarkerPass.ts:84, :94-99
        alt offsetsEnabled
            MP->>NUDGE: stepAgentOffset(off, 0, base, done or null, edge, finish, nowMs) - agentMarkerPass.ts:107-110
            alt state done and the scene edge is known
                NUDGE->>NUDGE: run outward to the scene edge over AGENT_EDGE_SECONDS 30 s, easeOutCubic on elapsed time,<br/>never past the edge, then hold - agentNudge.ts:72-92, :29
            else not done
                NUDGE->>NUDGE: offset relaxes by AGENT_RELAX_SPEED 0.03 a frame, snaps to zero under AGENT_RELAX_SNAP<br/>agentNudge.ts:94-100, :33, :38
            end
        else offsets off
            MP->>MP: offset zeroed and the 30 s run clock paused, not elapsed - agentMarkerPass.ts:111-115
        end
        MP->>OUT: positions[id] = base + offset - agentMarkerPass.ts:116-118
    end
    MP->>OUT: retired, expired or hidden ids leave the map and the state, so a reused id starts from zero<br/>agentMarkerPass.ts:120-126
    Note over OUT: every agent drawing reads this map through agentMarkerPosition (agentMarkerPass.ts:147-149): the marker<br/>spheres, the beam source (VC-31.9), nameplates, trails, collaboration edges and payment labels
    Note over MP,OUT: INVARIANT the pass is VISUAL ONLY. It writes its own map, never the drawn positions array or the shared<br/>buffer, so physics and the wire remain the single source of node position (agentMarkerPass.ts:1-8, :72-73)
    Note over MP,NUDGE: RESOLVED (VisionClaw 15acb9219, 6cc5c153d): the agentWorkTargets registry, the working nudge toward the<br/>target and the GemNodes per-instance offset array are deleted. Pass state is keyed by wire id (agentMarkerPass.ts:74, :100-104),<br/>which retires the old DEBT of a grow-only offset array indexed by visible instance.
    Note over NUDGE: the headset runs the same 30 s edge rule in its own choreography and a test fails if the two constants<br/>differ (agentNudge.ts:17-19) - see VC-36.22
```

**What it shows.** The visual-only agent marker pass over the drawn positions. **Why it is this way.** Agents are not graph nodes (ADR-2142). The pass writes its own map and never the physics buffer.

## VC-31.12 Overview layer: one GPU node source for edges and sprites
```mermaid
flowchart TB
    subgraph SRC["Inputs, render-indexed (VC-31.13)"]
        DRAWN["drawn positions, nodePositionsRef<br/>GraphManager.tsx:450"]
        MASK["highlight mask bytes and version<br/>highlightMask.ts:101, :221"]
        PLAN["edge plan: srcIdx, tgtIdx, colours, weights<br/>useEdgeBufferComputation.ts:81-88"]
    end
    DRAWN --> TEX["NodePositionTexture.update, priority -0.4, then setOverviewPositions(true)<br/>OverviewLayer.tsx:70-77"]
    MASK --> TEX
    TEX --> SKIP["INVARIANT: no upload unless positions, mask version or count changed<br/>nodePositionTexture.ts:75-76"]
    SKIP --> FILL["RGBA float texel i = x, y, z, highlightLevel, 2048 wide, nearest<br/>nodePositionTexture.ts:21, :57-66, :84-92"]
    FILL --> GROW["grow-only power-of-two rows, listeners rebind uPos<br/>nodePositionTexture.ts:77-83, OverviewEdgeLines.tsx:92"]
    PLAN --> CAPN["resolveOverviewEdgeCapacity: auto = next power of two, a number caps it<br/>OverviewLayer.tsx:83-88, overviewEdgeCapacity.ts:27-33"]
    CAPN --> PICK["truncated: selectDrawnEdges keeps the heaviest, ties by plan order<br/>edgeStyle.ts:145-163"]
    CAPN --> REP["publishOverviewEdgeReport, N of M edges drawn<br/>OverviewLayer.tsx:92-96, overviewEdgeStore.ts:56-59"]
    PICK --> EL["OverviewEdgeLines: instance attributes only on a data version or width change<br/>OverviewEdgeLines.tsx:118-144"]
    FILL --> EL
    SET["Edge Opacity (all edges), Look - Edges, 0 to 0.3, default 0.15<br/>look.ts:15, defaults.ts:317"] --> OPA["overviewEdgeOpacity: piecewise linear, default maps to 0.6, slider top to 1<br/>edgeStyle.ts:107-120, OverviewLayer.tsx:104-105"]
    OPA --> EL
    OPA -.-> I2["INVARIANT: the default reproduces base alpha 0.6, the whole slider is live,<br/>bad input falls back (edgeOpacity.test.ts:12-35)"]
    EL --> EUN["per frame only uniforms, and hidden until positions are ready or once faulted<br/>OverviewEdgeLines.tsx:146-161"]
    EUN --> EMAT["edge quad: fetch both endpoints, extrude by half width in px,<br/>alpha = fadeAlphaWith on TSL nodes times opacity<br/>OverviewEdgeMaterial.ts:169-214, :200"]
    EMAT -.-> ONE["one fade: fadeAlphaWith over ScalarOps, numbers for the tests,<br/>TSL nodes for the shader (edgeStyle.ts:16-26, :79-85, :51-68)"]
    FILL --> NODES["OverviewNodes, priority -0.3: mirror the knowledge gem mesh,<br/>hidden until positions are ready (OverviewNodes.tsx:120-152)"]
    NODES --> HALO["halo batch: emphasised nodes only, on the bloom layer, max-blended so overlaps keep the brightest<br/>OverviewNodes.tsx:98, :109, :159-170, OverviewNodeMaterial.ts:144-157"]
    NODES --> NMAT["sprite size = spriteSizePx scaled by the encoded size, clamped 2 to 24 px<br/>OverviewNodeMaterial.ts:173-182"]
    FILL --> INF["InferredEdges: dashed amber, same texture and edge component<br/>InferredEdges.tsx:55-56, :77-86"]
    REP --> NOTICE["OverviewEdgeNotice joins fault, node-buffer and edge text<br/>OverviewEdgeNotice.tsx:18-25"]
    WRK["worker SAB grows from the node count, else N of M nodes drawn<br/>graphWorkerProxy.ts:349-368"] --> NOTICE
    NODES -.-> O1["scope moved since the ADR-2182 note: the sprites mirror one population, the largest at 1000 nodes or more,<br/>so an ontology-dominant scene hands off as a knowledge one, the rest stay gems<br/>(gemLod.ts:23, :33-41, GraphManager.tsx:672-673, OverviewLayer.tsx:56-57, :127, the header at :13 still says knowledge)"]
    OPA -.-> O2["OPEN: the tubes take the same setting verbatim (GlassEdges.tsx:383-384),<br/>so one slider means two different curves"]
```

**What it shows.** How the screen-space overview gets its endpoints and centres from one texture refilled only on change, how one Edge Opacity setting maps onto the line alpha, and how capacity limits become a visible notice. **Why it is this way.** ADR-2181 D1/D4 and ADR-2182 D1/D5 ask for no per-edge CPU loop, no per-node work on a settled graph and no silent truncation. The renderer consolidation left one TSL material per layer and one length fade (`edgeStyle.ts:1-10`); the scene blends in linear space on both backends, so the grey-out alpha is used as set (`OverviewLayer.tsx:99-101`).

**Invariant:** the overview meshes stay hidden until real positions reach the texture (`overviewLive.ts:17-20`, `OverviewEdgeLines.tsx:149`, `OverviewNodes.tsx:123-125`), and GraphManager publishes `nodePositionsRef` only once the stream has non-zero positions (`GraphManager.tsx:439-445`), so the sprites never collapse onto the origin while the gems are hidden.

**Open (risk):** `setOverviewPositions(true)` runs every frame once `nodePositionsRef` is set (`OverviewLayer.tsx:70-76`), relying on GraphManager's first-frame all-zero check (`GraphManager.tsx:439-445`); that check runs only while nothing is published, so a later all-zero buffer (a reset stream) still counts as ready.

## VC-31.13 Highlight mask and node encoding: the render-index contracts
```mermaid
flowchart TB
    IDX["INVARIANT: one render index, a node's slot in graphData.nodes, shared by positions,<br/>analytics, mask and encoding (nodeIndex.ts:4-10, :24)"]
    subgraph W["Writers, through named sources (explore lane: other topic)"]
        WF["settings node filter greys via writeFilter exclude<br/>useGraphFiltering.ts:115-131, filterRegistry.ts:92"]
        WS["selection, neighbours, search via writeEmphasis<br/>useGraphSelection.ts:188-189, :215, filterRegistry.ts:117"]
        WH["hover<br/>GraphManager.tsx:598, filterRegistry.ts:175"]
    end
    IDX --> W
    W --> REC["HighlightMask.recompose: FILTERED_OUT if any filter excludes, emphasis flags ORed,<br/>version++ (highlightMask.ts:193-222)"]
    REC --> LVL["highlightLevel: selected or hovered beat filtered-out, which beats search and neighbour<br/>highlightMask.ts:54-58"]
    LVL --> HV["highlightVisualFor: greyed = luma mixed to the background, no glow, no label,<br/>emphasised = x1.35 size, x1.25 colour (highlightVisual.ts:58-88, :22-24)"]
    HV --> GN["GemNodes colour and scale passes<br/>GemNodes.tsx:883, :922"]
    LVL --> TEXL["texel w of the position texture<br/>nodePositionTexture.ts:91"]
    LVL --> LBL["label eligibility<br/>labelBudget.ts:174"]
    ENC["useNodeEncodingSync, the one encodeAll caller over all delivered nodes<br/>GraphManager.tsx:93, useNodeEncodingSync.ts:48, :100"] --> NE["nodeEncoding colours and sizes by render index, version++<br/>nodeEncoding.ts:206-226"]
    AC["analyticColours: communityHsl, clusterHsl, centralityHsl, anomalyRgb<br/>analyticColours.ts:12-28"] --> NE
    AC --> GN
    NE --> GN
    GN --> SPR["instanceColor is the sprite colour source<br/>OverviewNodes.tsx:126, :149"]
    TEXL --> LIN["greyed alpha used as set, both backends blend in linear space<br/>OverviewLayer.tsx:99-101, OverviewEdgeMaterial.ts:205"]
    WF -.-> T1["opt-in removal accepted in ADR-2183 notes: hideFiltered drops greyed<br/>nodes from the render set (useGraphFiltering.ts:140-149)"]
```

**What it shows.** The two render-indexed buffers that every drawer reads, who writes them, and how a highlight bit becomes a look. The analytic colour formulas now live once, in `analyticColours.ts`, read by the encoding for knowledge nodes (`nodeEncoding.ts:36`, `:91-100`) and by GemNodes for ontology and agent nodes (`GemNodes.tsx:35`, `:529-540`). **Why it is this way.** ADR-2183 D1-D3 has filters grey nodes out through one combinator instead of removing them, and ADR-2184 D4 makes the encoding the single source of the knowledge base colour, so sprites, gems and labels agree. The blend-space correction went with the WebGLRenderer, its only cause (5d1b2d04d).

## VC-31.14 Overview-live gating and the GPU fault fallback
```mermaid
flowchart TB
    MB["useOverviewMaterial: one TSL build, async, paired with its geometry,<br/>a rejected build calls onError (useOverviewMaterial.ts:14-46)"]
    MB -->|"onError = buildFault(layer)"| MARK
    MB --> LIVE["setOverviewLive edges or nodes when the mesh exists<br/>OverviewEdgeLines.tsx:110-115, OverviewNodes.tsx:111-117"]
    POS["setOverviewPositions: first upload of real positions<br/>OverviewLayer.tsx:76, overviewLive.ts:59-63"] --> STATE
    LIVE --> STATE["live = positions ready and mounted and not faulted<br/>overviewLive.ts:43-50, :93-95"]
    STATE --> GEMS["gem LOD only when the sprites of the chosen population are live<br/>GemNodes.tsx:947, gemLod.ts:23, :33-41"]
    TUBES["tubeLod null only when overview edges are off or faulted,<br/>pending already takes the subset (tubeSelect.ts:49-58)"]
    GEMS --> INV["INVARIANT: until the sprites draw, or once they fault, every gem stays drawn,<br/>so the graph never vanishes at fit (overviewLive.ts:5-12)"]
    subgraph F["Fault sources, all routed per material or per mesh"]
        G1["draw throws: renderObject guard calls the mesh hook<br/>rendererFactory.ts:175-189, renderFaults.ts:46-50"]
        G1 --> DEB["debounceFault: 3 separate frames, throws within 8 ms are one frame<br/>renderFaults.ts:24-43"]
        G2["WebGPU backend: pipeline error never throws, routed from three's console by material id<br/>renderFaults.ts:73-91, :101-114"]
        G3["WebGL2 backend: renderer.debug.onShaderError, program to material recorded in createRenderPipeline<br/>renderFaults.ts:145-171"]
        G4["material build rejects: buildFault<br/>overviewLive.ts:78-80"]
    end
    DEB --> MARK["markOverviewFault, first reason wins, sticky until unmount<br/>overviewLive.ts:71-75, :86-90"]
    G2 --> MARK
    G3 --> MARK
    G4 --> MARK
    MARK --> HIDE["mesh hidden every frame, live drops, gems return, tubes get every edge<br/>useRenderFaultWatch.ts:19-32, tubeSelect.ts:56"]
    HIDE --> TXT["notice: Overview ... failed on this GPU, drawing gems and glass tubes instead,<br/>labels named without a fallback (overviewLive.ts:106-112)"]
    G1 -.-> D1["DEBT: the guard catches every throw and warns once per object; an object<br/>with no fault hook just stops drawing (rendererFactory.ts:173-189)"]
    TXT -.-> T1["P4 gap: back on all-edge tubes, the 65,536 ceiling<br/>clips with a console line only (GlassEdges.tsx:420-438), which the notice never mentions"]
    TUBES -.-> TR["trade-off: the far edges are blank for the pending frames<br/>instead of drawn as tubes (tubeSelect.ts:42-47)"]
```

**What it shows.** An overview layer counts as live only once its material has built, real positions are in the texture and no fault has been seen. A throw, a WebGPU pipeline error, a WebGL2 link failure or a rejected build hands the frame back to gems and tubes, and the canvas notice says so; the labels layer reports the same way with no fallback. **Why it is this way.** ADR-2181 D4 rules out a silent skip. Pipeline and program failures never throw on either backend (`renderFaults.ts:52-71`), so the fallback listens to three's console and its shader-error hook as well as wrapping `renderObject`. The tube trigger stopped waiting for "live" because feeding every edge during startup grew `GlassEdges` to its ceiling (`tubeSelect.ts:38-48`, f3738825c).

**Tension (ADR-2179 P4 vs fallback):** after a fault the tubes carry every edge again, and above the 65,536 ceiling they clip with only a console line (`GlassEdges.tsx:420-438`). The canvas notice reports the fault but not that clip (`overviewLive.ts:106-112`).

**Debt (loose end):** only meshes that set a fault hook are protected; any other object whose draw throws is skipped every frame after one console warning (`rendererFactory.ts:174-186`, `renderFaults.ts:46-48`). The renderer lane records this as the remaining part of the old fault gap.

## VC-31.15 The overview "slab": overdraw model, boundary-pinned layout, empty line draws
```mermaid
flowchart TB
    SYM["symptom at default fit: about 140k overview edges read as a near-opaque square<br/>overdraw.test.ts:4-7"]
    SYM --> M1["edgeOverdrawCoverage: k = edges x length x width / area, cover = 1 - exp(-k alpha)<br/>edgeStyle.ts:176-187"]
    M1 --> M2["inverses: maxEdgeAlphaForCoverage, maxEdgesForCoverage<br/>edgeStyle.ts:189-199"]
    M2 --> M3["at the D2 defaults the box saturates, still at a quarter of the alpha<br/>overdraw.test.ts:52-58"]
    M3 --> M4["half coverage needs about 0.004 per-edge alpha, a few thousand edges at 0.15<br/>overdraw.test.ts:60-69"]
    SYM --> L1["root cause: knowledge nodes pinned at the 400-unit soft cube, p5 and p95 on y at +-400<br/>ADR-2181-overview-edges-are-screen-space-lines-with-no-silent-cap.md:65"]
    L1 --> L2["fix b11d8cba1: default_bounds_size 1600, PhysicsSettings default 1600<br/>physics_config.rs:172-174, :655"]
    L2 --> L3["client copies follow: defaults.ts:57, registry slider max 2000 at motion.ts:42"]
    L2 --> L4["INVARIANT: test_physics_settings_default asserts 1600<br/>physics_config.rs:1036"]
    L2 -.-> DR["DRIFT RESOLVED at visionclaw 46edc196 for the comment on the default, physics_config.rs:652-654 now says it was measured under the earlier 400u bounds<br/>the test comment still says the graph settles within the 400u cube, physics_config.rs:1031"]
    E1["Dawn Draw(0) warnings: empty trails and collab edges"] --> E2["setLineDrawCount hides a line with fewer than 2 vertices<br/>lineDrawCount.ts:12-15, AgentTrail.tsx:26, AgentCollabEdges.tsx:41"]
```

**What it shows.** Two explanations of the overview "slab" side by side: an overdraw planning model that says the default alpha saturates a dense fit box, and the measured root cause, a layout crushed against the 400-unit physics bounds; plus the empty-line fix from the same WebGPU fault lane. **Why it is this way.** The overdraw model is a planning tool for the D2/D4 thresholds, not a renderer path (`edgeStyle.ts:180-181`). The real-WebGPU check found the slab survived an edge alpha of 0.05 and that the nodes themselves formed the square, so the bounds default was raised (b11d8cba1; `ADR-2181-overview-edges-are-screen-space-lines-with-no-silent-cap.md:65`).

**Tension (ADR-2181 D2 vs code, resolved):** the slab at default fit was read as a D2 alpha failure, but it was a boundary-pinned layout; `default_bounds_size` went from 400 to 1600 (`physics_config.rs:172-174`, `:655`), with the ADR-2181 note recording "check the position quantiles before touching edge alpha" (`ADR-2181-overview-edges-are-screen-space-lines-with-no-silent-cap.md:65`).

**Tension (overdraw test vs ADR-2181 note):** `overdraw.test.ts:52` names its case "the slab is overdraw, on any backend", while the ADR note says the slab was the nodes crushed into the cube (`ADR-2181-overview-edges-are-screen-space-lines-with-no-silent-cap.md:65`).

**Debt (parallel):** the bounds default is written four times, `default_bounds_size` (`physics_config.rs:172-174`), the `PhysicsSettings` literal (`:655`), the client defaults (`defaults.ts:57`) and the registry description (`motion.ts:42`); only the Rust test pins one (`physics_config.rs:1036`).

**Drift:** RESOLVED at visionclaw 46edc196 for the comment on the default (`physics_config.rs:652-654` now says it was measured under the earlier 400u bounds), but `:1031` still says the graph settles "within the ~400u soft-cube bounds", beside the 1600 it annotates.
