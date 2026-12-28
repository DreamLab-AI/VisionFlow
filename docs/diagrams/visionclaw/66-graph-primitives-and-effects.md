---
id: VC-66
title: Graph labels, materials, geometry, effects and instancing
area: visionclaw
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e}
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2135, ADR-2142, ADR-2179, ADR-2181, ADR-2182, ADR-2183, ADR-2184, ADR-2186, ADR-2189]
sources:
  - ../project/client/src/features/graph/components/GraphManager.tsx
  - ../project/client/src/features/graph/components/GemNodes.tsx
  - ../project/client/src/features/graph/components/GlassEdges.tsx
  - ../project/client/src/features/graph/components/InstancedLabels.tsx
  - ../project/client/src/features/graph/hooks/useEdgeBufferComputation.ts
  - ../project/client/src/features/graph/overview/OverviewNodes.tsx
  - ../project/client/src/features/graph/overview/overviewLive.ts
  - ../project/client/src/features/graph/overview/useOverviewMaterial.ts
  - ../project/client/src/features/graph/overview/useRenderFaultWatch.ts
  - ../project/client/src/features/graph/overview/tubeSelect.ts
  - ../project/client/src/features/graph/overview/gemLod.ts
  - ../project/client/src/features/graph/overview/__tests__/tubeSelect.test.ts
  - ../project/client/src/features/graph/overview/labelBudget.ts
  - ../project/client/src/features/graph/overview/labelRunner.ts
  - ../project/client/src/store/transientBeamStore.ts
  - ../project/client/src/store/websocket/binaryProtocol.ts
  - ../project/client/src/rendering/troikaConfig.ts
  - ../project/client/src/rendering/materials/GemNodeMaterial.ts
  - ../project/client/src/rendering/materials/CrystalOrbMaterial.ts
  - ../project/client/src/rendering/materials/AgentCapsuleMaterial.ts
  - ../project/client/src/features/bots/agentVisualConstants.ts
  - ../project/client/src/rendering/materials/GlassEdgeMaterial.ts
  - ../project/client/src/rendering/text/createTextMaterial.ts
  - ../project/client/src/rendering/text/GlyphAtlas.ts
  - ../project/client/src/rendering/text/textLayout.ts
  - ../project/client/src/wasm/scene-effects-bridge.ts
  - ../project/client/src/hooks/useWasmSceneEffects.ts
  - ../project/client/src/features/visualisation/components/WasmSceneEffects.tsx
  - ../project/client/src/features/visualisation/components/TransientBeamsLayer.tsx
  - ../project/client/src/features/visualisation/hooks/useTransientBeams.ts
  - ../project/client/src/features/visualisation/semanticEncoding.ts
  - ../project/client/crates/scene-effects/src/particles.rs
  - ../project/client/crates/scene-effects/src/energy_wisps.rs
  - ../project/client/crates/scene-effects/src/atmosphere.rs
  - ../project/client/src/wasm/scene-effects/scene_effects.js
aliases:
  VC-31.3: VC-66.1
  VC-31.4: VC-66.2
  VC-31.5: VC-66.3
  VC-31.7: VC-66.4
  VC-31.8: VC-66.5
  VC-31.9: VC-66.6
---

## VC-66.1 Labels: priority budget, one glyph path, a labels fault
```mermaid
flowchart TB
    subgraph MATB["glyph material, InstancedLabels.tsx:382-397"]
        BUILD["createTslTextMaterial for either backend, paired with its geometry<br/>InstancedLabels.tsx:387-390, createTextMaterial.ts:18"]
        BUILD -->|"build rejects"| BF["markOverviewFault labels, labels hidden<br/>InstancedLabels.tsx:391-394"]
        BUILD --> WATCH["draw throw (debounced) or shader failure: fault labels<br/>InstancedLabels.tsx:401-412"]
    end
    WATCH --> GLY["useFrame: a faulted labels layer stays hidden<br/>InstancedLabels.tsx:416-419"]
    BUILD -.->|"while building nothing draws, no DOM layer"| NOTE0["ADR-2186 D4 one label path<br/>InstancedLabels.tsx:257-262"]
    GLY --> CAP["glyph buffer from the budget, not MAX_GLYPHS<br/>InstancedLabels.tsx:308-309, labelBudget.ts:51-54"]
    GLY --> MOT["camera moving fast: instanceCount 0, then 150 ms still<br/>InstancedLabels.tsx:441-454"]
    MOT --> PATCH["every still frame: patch aLabelPos from the drawn array<br/>InstancedLabels.tsx:456-477"]
    PATCH --> DUE["runner.due: 250 ms, camera stop or a mask version change<br/>InstancedLabels.tsx:446, labelRunner.ts:67-71"]
    DUE --> RUN["LabelBudgetRunner.run: rank on population or analytics change,<br/>project every node, read mask bits<br/>InstancedLabels.tsx:545, labelRunner.ts:89-148"]
    RUN --> SEL["selectLabels<br/>labelBudget.ts:160"]
    SEL --> T1["1. selection tier: selected and hovered always, then search hits,<br/>then focus neighbours by priority<br/>labelBudget.ts:176-193"]
    T1 --> T1B["1b. cluster labels out of the overview budget<br/>labelBudget.ts:195-206"]
    T1B --> T2["2. overview tier: global top-budget by centrality or degree<br/>labelBudget.ts:208-216, :61-80"]
    T2 --> T3["3. dynamic tier: best remaining on-screen nodes<br/>labelBudget.ts:218-225"]
    T3 --> GREY["greyed nodes are never eligible, a taken grid cell skips<br/>labelBudget.ts:174, :214"]
    GREY --> LAY["layoutTextInline per chosen node, font sized in CSS px at depth<br/>InstancedLabels.tsx:568-569, :587"]
    LAY --> CL["cluster labels at centroids, not position-patched<br/>InstancedLabels.tsx:609-625"]
    LAY -.-> OFF["parallel sizing: label lift uses computeNodeScale times nodeSize<br/>InstancedLabels.tsx:574-575, while gems size from the encoding<br/>and the emphasis scale, GemNodes.tsx:883"]
    BF -.-> DUPF["parallel fault wiring: the glyph material builds and watches itself,<br/>beside useOverviewMaterial and useRenderFaultWatch<br/>InstancedLabels.tsx:382-412, useOverviewMaterial.ts:14, useRenderFaultWatch.ts:16"]
```

**What it shows.** The label pipeline after ADR-2186 and the renderer consolidation: one importance-ranked budget, refreshed about 4 times a second, drawn as glyph quads with one TSL material on both backends; a failed build or draw becomes a `labels` fault on the canvas notice. **Why it is this way.** Proximity labels crowded the overview, and a fixed budget ranked by centrality (ADR-2186 D1-D2) keeps the count and the glyph buffer bounded. With one renderer the DOM fallback had no job left, so ADR-2186 D4's single label path now holds.

**Debt (parallel):** labels are lifted by `computeNodeScale × nodeSize` (`InstancedLabels.tsx:574-575`), but gems are sized from the encoding and the emphasis scale (`GemNodes.tsx:883`), so a label sits wrong on a size-by column or an emphasised node.

**Debt (parallel):** the glyph material builds, pairs and fault-watches itself (`InstancedLabels.tsx:382-412`), a hand copy of `useOverviewMaterial` (`useOverviewMaterial.ts:14-46`) and `useRenderFaultWatch` (`useRenderFaultWatch.ts:16-33`); `buildFault` says it serves "the glyph material" (`overviewLive.ts:77`), yet the labels call `markOverviewFault` directly (`InstancedLabels.tsx:394`).

**Drift:** the comment at `InstancedLabels.tsx:377-379` still says WebGL uses "the GLSL one at once" and that "the DOM fallback takes over"; neither exists at 809a859 (`InstancedLabels.tsx:257-262`, `:387`).

## VC-66.2 GlassEdges instancing, now the close-zoom tube LOD
```mermaid
sequenceDiagram
    autonumber
    participant CALLER as useEdgeBufferComputation useFrame<br/>useEdgeBufferComputation.ts:122
    participant TS as selectTubeEdges<br/>tubeSelect.ts:134
    participant GE as GlassEdges<br/>GlassEdges.tsx:217
    participant GEOM as createGlassEdgeGeometry<br/>GlassEdgeMaterial.ts:128
    participant CIM as computeInstanceMatrices<br/>GlassEdges.tsx:140
    participant MESH as THREE.InstancedMesh

    Note over GEOM: CylinderGeometry radius, height 1, open-ended. Default radius 0.03 (GlassEdgeMaterial.ts:128),<br/>but GlassEdges passes settings.baseWidth, falling back to 0.1 (GlassEdges.tsx:249)
    Note over GE: EDGE_INITIAL 1024, DEFAULT_EDGE_CEILING 65536 (GlassEdges.tsx:40-41). The highlight instance sits on the bloom layer (GlassEdges.tsx:302, :610)

    rect rgb(240,236,252)
    Note over CALLER,TS: tubeLod from resolveTubeLod: null only when the overview edges are off or faulted, so a pending overview<br/>(startup) already gets the subset. maxDistance = gemLodDistance, or 0 when glassAtCloseZoom is off, budget 4096<br/>(GraphManager.tsx:101-108, tubeSelect.ts:49-58, :36). Pinned by tubeSelect.test.ts:122-149
    CALLER->>TS: selectTubeEdges(plan, adjacency, positions, mask, emphasis, camera, lod) - useEdgeBufferComputation.ts:149-153
    TS->>TS: 1. edges of hovered nodes and focus-to-neighbour edges - tubeSelect.ts:158-169
    TS->>TS: 2. edges of the nodes nearest the camera within maxDistance, nearest first - tubeSelect.ts:171-196
    TS->>TS: selected-node edges skipped, the highlight tubes draw them - tubeSelect.ts:150-151
    TS-->>CALLER: subset indices in plan order, never above budget - tubeSelect.ts:198-200
    Note over TS: ADR-2181 D3 gap, D3 picks close-zoom edges by on-screen length, the code by world distance<br/>of a node to the camera (tubeSelect.ts:172-180)
    Note over TS: ADR-2183 D1 gap, take() checks only the SELECTED bit (tubeSelect.ts:147-156) and GlassEdges reads no mask,<br/>so a greyed edge near the camera is drawn as a full-colour tube
    end

    rect rgb(236,250,232)
    CALLER->>GE: updateWidths(weights, count), cached factors = clamp(sqrt(w), 0.5, 2) - GlassEdges.tsx:520, :128-132
    CALLER->>GE: updatePoints(points, count) - GlassEdges.tsx:491-508
    GE->>GE: imperativeActiveRef = true, the prop-driven reveal stops for good - GlassEdges.tsx:497
    GE->>GE: ensureCapacity, grow x2 up to the ceiling, else clamp - GlassEdges.tsx:413-425
    GE->>CIM: computeInstanceMatrices(mesh, pts, capacity, undefined, len, radiusFactors) - GlassEdges.tsx:507
    loop for each edge
        alt length below 1e-6
            CIM->>MESH: zero-scale matrix - GlassEdges.tsx:162
        else
            CIM->>MESH: compose(midpoint, quat from up to dir, scale r,len,r) - GlassEdges.tsx:173-186
        end
    end
    CIM->>MESH: mesh.count = renderCount, instanceMatrix.needsUpdate - GlassEdges.tsx:190-191
    end
    Note over GE: own useFrame, default priority: emissive pulse, plus the reveal ramp until the imperative path takes over (GlassEdges.tsx:584-605).<br/>Historical fix: no hash gate on updatePoints, a 3-sample hash froze edges (GlassEdges.tsx:488-490)
```

**What it shows.** How tubes are chosen and instanced once the overview edges are live. **Why it is this way.** ADR-2181 D3 demotes world-space tubes, which were sub-pixel at fit and capped at 65,536, to close-zoom detail within a 4,096 budget.

**Tension (ADR-2181 D3 vs code):** D3 picks close-zoom tubes by on-screen edge length. The code picks the edges of nodes within `gemLodDistance` world units of the camera (`tubeSelect.ts:172-180`, `GraphManager.tsx:107`).

**Tension (ADR-2183 D1 vs code):** the tube subset skips only SELECTED edges (`tubeSelect.ts:147-156`), and `GlassEdges` reads no mask, so at close zoom a greyed edge near the camera is drawn as a full-colour tube over its greyed overview line.

## VC-66.3 Node geometries, materials, LOD and colour order per population
```mermaid
classDiagram
    class GemNodes {
        GemNodes.tsx:201 GemNodesInner
        GemNodes.tsx:326 capacity nextPowerOf2 of max nodes 4096
        GemNodes.tsx:484-490 getOverviewSource for the sprites
        GemNodes.tsx:947 gem LOD only for the sprite population (props.spriteMode, chosen by size) while sprites are live
        GemNodes.tsx:1057 a non-LOD gem gets scale 0
    }
    class GemLod {
        gemLod.ts:80 selectGemLod
        gemLod.ts:12 GEM_BUDGET 4096, nearest within gemLodDistance
        GemNodes.tsx:970 selected and hovered are forced
    }
    class ColourPass {
        GemNodes.tsx:913 computeColor, knowledge from the encoding at GemNodes.tsx:183-186
        GemNodes.tsx:914-918 timeline tint
        GemNodes.tsx:922-923 highlightVisualFor grey or emphasis
        GemNodes.tsx:928-930 heat brighten, then setColorAt
        GemNodes.tsx:1151-1161 2 Hz heat repaint from the cached base
    }
    class GemGeometry {
        GemNodeMaterial.ts:269 createGemGeometry
        THREE.IcosahedronGeometry radius 0.5 detail 1, knowledge
    }
    class CrystalOrbGeometry {
        CrystalOrbMaterial.ts:161 createCrystalOrbGeometry
        THREE.IcosahedronGeometry radius 0.5 detail 1, ontology
    }
    class AgentCapsuleGeometry {
        AgentCapsuleMaterial.ts:179 createAgentCapsuleGeometry
        THREE.CapsuleGeometry radius 0.3 length 0.6, agent
    }
    class GemNodeMaterial {
        GemNodeMaterial.ts:38 createGemNodeMaterial
        MeshStandardMaterial, TSL emissive and opacity on WebGPU only
    }
    class CrystalOrbMaterial {
        CrystalOrbMaterial.ts:35 createCrystalOrbMaterial
    }
    class AgentCapsuleMaterial {
        AgentCapsuleMaterial.ts:35 createAgentCapsuleMaterial
        AgentCapsuleMaterial.ts:76 createTslAgentCapsuleMaterial
        AgentCapsuleMaterial.ts:161-163 activity below 0.1 fades alpha to 0.3
    }
    class AgentStatusActivity {
        agentVisualConstants.ts:96-104 AGENT_STATUS_ACTIVITY table
        agentVisualConstants.ts:107 agentStatusActivity
        GemNodes.tsx:1131 packed into meta.w for agents only
    }
    GemNodes ..> GemLod : knowledge only
    GemNodes ..> ColourPass : on colour hash change
    GemNodes ..> GemGeometry : dominant knowledge
    GemNodes ..> CrystalOrbGeometry : dominant ontology
    GemNodes ..> AgentCapsuleGeometry : dominant agent
    GemGeometry --> GemNodeMaterial : paired
    CrystalOrbGeometry --> CrystalOrbMaterial : paired
    AgentCapsuleGeometry --> AgentCapsuleMaterial : paired
    GemNodes ..> AgentStatusActivity : meta.w
    AgentCapsuleMaterial ..> AgentStatusActivity : done fade
    note for ColourPass "ADR-2183 D3 gap: heat brightens<br/>after the grey-out, so a greyed node an agent<br/>touches lights up again, and the sprites copy<br/>these colours (OverviewNodes.tsx:149)"
    note for AgentStatusActivity "DRIFT: AgentCapsuleMaterial.ts:159-160 says a done<br/>agent has no recent work-target beam, but only<br/>offline (0.0) falls below the 0.1 threshold"
```

**What it shows.** The three populations' meshes and the colour pass's order: encoding, timeline, highlight, heat. **Why it is this way.** ADR-2182 D2 keeps the gem look as close-zoom detail for knowledge nodes only, and ADR-2184 D4 moves the knowledge base colour into the shared encoding.

**Tension (ADR-2183 D3 vs code):** greyed nodes get no glow, yet attention heat is applied after the grey-out (`GemNodes.tsx:928-930`, `:1151-1161`), so a greyed node an agent touches brightens, and the sprites copy that colour (`OverviewNodes.tsx:149`).

[Atlas repertoire and packing](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/client/src/rendering/text/GlyphAtlas.ts#L24-L87)

## VC-66.4 Text rendering: one glyph atlas, one TSL material
```mermaid
sequenceDiagram
    autonumber
    participant BOOT as troika configureTextBuilder<br/>troikaConfig.ts:19
    participant IL as InstancedLabels useMemo<br/>InstancedLabels.tsx:329
    participant ATLAS as createGlyphAtlas<br/>GlyphAtlas.ts:32
    participant UNI as createTextUniforms<br/>createTextMaterial.ts:74
    participant TSL as createTslTextMaterial<br/>createTextMaterial.ts:18
    participant LAY as layoutTextInline<br/>textLayout.ts:87

    BOOT->>BOOT: useWorker false when crossOriginIsolated - troikaConfig.ts:21-22, for small agent labels only
    IL->>ATLAS: createGlyphAtlas(), 48 px default, module cache - InstancedLabels.tsx:330, GlyphAtlas.ts:27, :33
    ATLAS->>ATLAS: Pack 48 px glyphs on a 2048 × 1024 canvas with outline padding
    Note over ATLAS: Printable ASCII, accented Latin and Extended-A, punctuation and selected symbols
    alt Row exceeds atlas height
        ATLAS-->>IL: Fail atlas construction
    else Space remains
        ATLAS->>ATLAS: Draw black outline, then fill each glyph
    end
    ATLAS-->>IL: CanvasTexture plus metrics plus lineHeight - GlyphAtlas.ts:90-100
    Note over ATLAS: ADR-2186 D4 gap, D4 names an SDF or MSDF atlas, the atlas is a stroked bitmap (GlyphAtlas.ts:70, :74)
    IL->>UNI: uniforms per glyph mesh, the TextUniforms type - InstancedLabels.tsx:332, createTextMaterial.ts:4
    IL->>TSL: createTslTextMaterial(uniforms, geometry), bound to that geometry - InstancedLabels.tsx:387
    TSL->>TSL: billboard and atlas sampling in TSL, discard below 0.01 alpha - createTextMaterial.ts:56
    alt build rejects
        TSL-->>IL: labels fault, labels hidden (VC-31.3) - InstancedLabels.tsx:391-394
    end
    IL->>LAY: layoutTextInline into the attribute buffers at the label cadence - InstancedLabels.tsx:587
    LAY-->>IL: glyphCount, zero allocation
```

**What it shows.** The glyph atlas and the single TSL glyph material, which WebGPURenderer compiles to WGSL or, on its WebGL2 backend, to GLSL. **Why it is this way.** ADR-2186 D4 asks for one label path. With one renderer the hand-kept GLSL twin was deleted (5d1b2d04d), so only the TSL material remains.

**Tension (ADR-2186 D4 vs code):** D4 specifies an SDF or MSDF atlas, but the atlas is a stroked bitmap raster (`GlyphAtlas.ts:70`, `:74`), so glyphs soften when scaled.

## VC-66.5 WASM scene-effects zero-copy -- init, tick, view rebuild, dispose
```mermaid
sequenceDiagram
    autonumber
    participant COMP as WasmSceneEffects<br/>WasmSceneEffects.tsx:538
    participant HOOK as useWasmSceneEffects<br/>useWasmSceneEffects.ts:53
    participant BRIDGE as initSceneEffects<br/>scene-effects-bridge.ts:453
    participant WASM as scene_effects.js glue (built output)<br/>client/src/wasm/scene-effects
    participant RUST as ParticleField / EnergyWisps / AtmosphereField<br/>particles.rs:65, energy_wisps.rs:80, atmosphere.rs:72
    participant PFB as ParticleFieldBridge<br/>scene-effects-bridge.ts:84
    participant PARTINST as WasmParticleInstances useFrame<br/>WasmSceneEffects.tsx:151

    COMP->>HOOK: useWasmSceneEffects({particleCount, wispCount, atmosphereWidth,<br/>atmosphereHeight, enabled})
    HOOK->>BRIDGE: initSceneEffects() (module singleton, cachedAPI or initPromise)
    alt already cached or in-flight
        BRIDGE-->>HOOK: return cachedAPI or shared initPromise
    else first call
        BRIDGE->>WASM: dynamic import scene-effects/scene_effects.js, wasmModule.default()
        WASM-->>BRIDGE: initOutput.memory (WebAssembly.Memory)
        BRIDGE-->>HOOK: SceneEffectsAPI {createParticleField, createAtmosphereField,<br/>createWispField, version}
    end
    HOOK->>BRIDGE: api.createParticleField(particleCount), createAtmosphereField(w,h),<br/>createWispField(wispCount)
    BRIDGE->>RUST: new wasmModule.ParticleField(count) etc (wasm_bindgen constructor)
    BRIDGE->>PFB: new ParticleFieldBridge(inner, memory)
    HOOK-->>COMP: {ready:true, particles, atmosphere, wisps, update}

    rect rgb(232,244,250)
    Note over PARTINST,RUST: per frame -- WasmParticleInstances.useFrame (no explicit<br/>priority, default 0)
    PARTINST->>HOOK: update(dt clamped to 0.05, camera.x, camera.y, camera.z)
    HOOK->>PFB: particles.update(dt, camX, camY, camZ)
    PFB->>RUST: inner.update(dt, camera_x, camera_y, camera_z) -- particles.rs:109
    PARTINST->>PFB: getPositions(), getOpacities(), getSizes()
    PFB->>PFB: refreshViews() -- compare current byteLength/ptr/len vs cached
    alt unchanged since last frame (steady state, expected every frame)
        PFB-->>PARTINST: return cached Float32Array view (zero allocation)
    else WebAssembly.Memory grew or wasm-side buffer relocated
        PFB->>PFB: bounds check ptr+len*4 <= byteLength, throw if violated
        PFB->>PFB: logger.warn rebuilding views (byteLength changed, posPtr changed)
        PFB->>PFB: new Float32Array(memory.buffer, ptr, len) for positions/opacities/sizes
        Note over PFB: INVARIANT this IS the memory-growth view-invalidation hazard handled --<br/>every accessor calls refreshViews() before returning a view, so a stale view (from<br/>before Memory.grow detached the old ArrayBuffer) is never returned
    end
    loop for i in 0..min(count, mesh.count)
        PARTINST->>PARTINST: setMatrixAt(i, compose(position, identityQuat, scale=size*0.12))
        PARTINST->>PARTINST: instanceColor[i] = baseColor * opacity[i]
    end
    PARTINST->>PARTINST: instanceMatrix.needsUpdate = true, instanceColor.needsUpdate = true
    end

    rect rgb(252,238,230)
    Note over COMP,RUST: unmount -- useWasmSceneEffects cleanup (useWasmSceneEffects.ts:122-140)
    HOOK->>PFB: particles.dispose(), atmosphere.dispose(), wisps.dispose()
    PFB->>PFB: _disposed=true, views nulled
    PFB->>RUST: inner.free() (wasm_bindgen drop)
    end
    Note over RUST: get_positions_ptr/get_positions_len (particles.rs:189,194),<br/>get_pixels_ptr/get_pixels_len (atmosphere.rs:160,165), get_hues_ptr/get_hues_len<br/>(energy_wisps.rs:269,272) are the raw pointer/length exports underlying every<br/>Float32Array/Uint8Array view above
```

**What it shows.** WASM particles, wisps and atmosphere are read through zero-copy views that rebuild when WebAssembly memory grows. **Why it is this way.** Copying them every frame was avoidable. Rebuilding the views on every growth stops a detached `ArrayBuffer` from ever being read. The sources are unchanged since the last stamp.

## VC-66.6 Transient agent-action beam -- store event to expiry
```mermaid
sequenceDiagram
    autonumber
    participant WS as handleAgentActionTagged<br/>store/websocket/binaryProtocol.ts:435
    participant STORE as transientBeamStore.pushBeams<br/>transientBeamStore.ts:68
    participant LAYER as TransientBeamsLayer<br/>TransientBeamsLayer.tsx:69
    participant HOOK as useTransientBeams<br/>useTransientBeams.ts:24
    participant MESH as TransientBeamMesh.updateBeam useFrame<br/>TransientBeamsLayer.tsx:166
    participant ENC as semanticEncoding agentActionColorHex/Shape<br/>semanticEncoding.ts:126,131

    Note over WS: 0x23 wire frame is a bare type tag, not a V4 header colon separated fields<br/>count:u16 then repeated len:u16 plus event bytes (store/websocket/binaryProtocol.ts:421-425, decoded at :435-438). See VC-30<br/>for the surrounding websocket store and worker plumbing.
    WS->>WS: dispatchAgentActions drops state frames (presence and lifecycle reach only the registry)<br/>store/websocket/binaryProtocol.ts:442-446, :455
    WS->>STORE: pushTransientBeams(work) exported non-React entry point<br/>(store/websocket/binaryProtocol.ts:452, transientBeamStore.ts:119)
    STORE->>STORE: pushBeams -- clampDuration(durationMs) floor MIN_BEAM_DURATION_MS=400,<br/>default DEFAULT_BEAM_DURATION_MS=1500
    STORE->>STORE: beams.concat(incoming), FIFO trim to MAX_TRANSIENT_BEAMS=256 (oldest<br/>evicted first)

    LAYER->>HOOK: useTransientBeams() subscribes to beams array
    loop every frame (LAYER's own useFrame, no explicit priority)
        LAYER->>STORE: prune() calls pruneExpired()
        STORE->>STORE: filter beams where now - startTime < durationMs
        opt something expired
            STORE->>STORE: set({beams: alive}) -- only commits when count actually changed, avoids<br/>gratuitous re-render
        end
    end

    alt beams.length === 0
        LAYER-->>LAYER: return null (nothing rendered)
    else beams present
        LAYER->>MESH: mount one TransientBeamMesh per beam (React key=beam.id)
        MESH->>ENC: agentActionShape(actionType) -- radiusTop/radiusBottom/radialSegments per verb
        Note over ENC: Create widens into target, Delete narrows into it, Query thin probe, Link<br/>thick tie, Transform rounder beam. Colours QUERY blue UPDATE yellow CREATE green DELETE<br/>red LINK purple TRANSFORM cyan
        MESH->>MESH: CylinderGeometry(radiusTop, radiusBottom, height=1, radialSegments, 1,<br/>openEnded=true) built once in useMemo
        loop every frame (own useFrame, per beam mesh)
            MESH->>MESH: resolveAgentPosition(sourceAgentId), resolveNodePosition(targetNodeId) - TransientBeamsLayer.tsx:166-172<br/>the agent resolver is agentMarkerPosition, so a beam starts at the drawn agent marker (GraphManager.tsx:180)
            alt either resolver returns false
                MESH->>MESH: mesh.visible = false, skip silently (never throws)
            else both resolved
                MESH->>MESH: progress = (now - startTime) / durationMs
                MESH->>MESH: opacity = opacityEnvelope(progress) * maxOpacity -- fade-in 0..0.18, hold,<br/>fade-out 0.68..1
                alt opacity <= 0
                    MESH->>MESH: mesh.visible = false
                else visible
                    MESH->>MESH: compose midpoint, quaternion src-to-tgt direction, scale Y = distance
                    MESH->>MESH: material.opacity = opacity, mesh.visible = true
                end
            end
        end
    end
    Note over STORE,MESH: beam removed from the React tree once pruneExpired drops it from<br/>the store array -- React unmount runs the geometry.dispose()/material.dispose() cleanup<br/>(TransientBeamsLayer.tsx:159-164)
```

**What it shows.** An agent-action event, from the 0x23 frame through the store to a fading beam. **Why it is this way.** A beam starts at the drawn agent marker, which is the only agent position (ADR-2142). A bounded FIFO and a 400 ms floor keep bursts cheap.
