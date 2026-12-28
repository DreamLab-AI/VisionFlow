---
id: VC-34
title: Client feature directories — API and WebSocket surface
area: visionclaw
aliases:
  VC-34.5: VC-34.4
  VC-34.13: VC-34.1
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2041, ADR-2115, ADR-2006, ADR-2074, ADR-2077, ADR-2142, ADR-2189]
sources:
  - ../project/docs/explanation/control-center.md
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/src/actors/agent_beam_actor.rs
  - ../project/client/src/features/settings/config/settings.ts
  - ../project/client/src/features/control-center/registry/settingsRegistry.ts
  - ../project/client/src/features/control-center/registry/manifest.ts
  - ../project/client/src/features/control-center/registry/groups/motion.ts
  - ../project/client/src/features/control-center/hooks/useSettingField.ts
  - ../project/client/src/store/settingsStore.ts
  - ../project/client/src/store/autoSaveManager.ts
  - ../project/client/src/store/settingsRetryManager.ts
  - ../project/client/src/api/settings/endpoints.ts
  - ../project/client/src/api/layoutApi.ts
  - ../project/crates/visionclaw-domain/src/config/app_settings.rs
  - ../project/src/bin/generate_types.rs
  - ../project/client/scripts/emit-settings-manifest.ts
  - ../project/client/src/features/control-center/registry/settings-manifest.json
  - ../project/client/src/features/ontology/services/jss/contextLoader.ts
  - ../project/client/src/features/ontology/hooks/useOntologyStore.ts
  - ../project/client/src/features/ontology/services/jss/schemaParser.ts
  - ../project/client/src/store/websocketStore.ts
  - ../project/client/src/features/ontology/services/sparqlService.ts
  - ../project/client/src/features/ontology/services/inferredAxiomsService.ts
  - ../project/client/src/features/ontology/hooks/useConstraintStats.ts
  - ../project/client/src/features/ontology/hooks/useOntologyWebSocket.ts
  - ../project/src/handlers/socket_flow_handler/filter_auth.rs
  - ../project/src/actors/ontology_actor.rs
  - ../project/client/src/features/control-center/ControlCenter.tsx
  - ../project/client/src/app/MainLayout.tsx
  - ../project/client/src/features/control-center/panels/SettingsPanel.tsx
  - ../project/client/src/features/control-center/panels/SolidPanel.tsx
  - ../project/client/src/features/control-center/panels/OntologyPanel.tsx
  - ../project/client/src/features/solid/components/SolidTabContent.tsx
  - ../project/client/src/features/ontology/components/OntologyTabContent.tsx
  - ../project/client/src/features/control-center/governance/AcspCaseQueue.tsx
  - ../project/client/src/features/control-center/governance/useBrokerCaseQueue.ts
  - ../project/client/src/features/control-center/governance/brokerCaseQueue.ts
  - ../project/client/src/features/control-center/status/useConnectionTelemetry.ts
  - ../project/client/src/features/control-center/status/useSpacePilot.ts
  - ../project/client/src/features/control-center/kpi/useKpiSummary.ts
  - ../project/client/src/features/control-center/macros/useMacro.ts
  - ../project/client/src/features/control-center/echo/echoPulseBus.ts
  - ../project/client/src/features/bots/hooks/useAgentPolling.ts
  - ../project/client/src/features/bots/services/AgentPollingService.ts
  - ../project/client/src/features/bots/contexts/BotsDataContext.tsx
  - ../project/client/src/features/bots/services/BotsWebSocketIntegration.ts
  - ../project/client/src/features/bots/components/AgentDetailPanel.tsx
  - ../project/client/src/services/WebSocketEventBus.ts
  - ../project/client/src/features/analytics/store/nodeAnalyticsStore.ts
  - ../project/client/src/store/websocket/binaryProtocol.ts
  - ../project/client/src/features/graph/components/GemNodes.tsx
  - ../project/client/src/features/graph/components/ClusterHulls.tsx
  - ../project/src/handlers/layout_handler.rs
  - ../project/client/src/features/command-palette/CommandRegistry.ts
  - ../project/client/src/features/command-palette/hooks/useCommandPalette.ts
  - ../project/client/src/features/command-palette/defaultCommands.ts
  - ../project/client/src/features/command-palette/components/CommandPalette.tsx
  - ../project/client/src/features/help/HelpRegistry.ts
  - ../project/client/src/features/help/components/HelpProvider.tsx
  - ../project/client/src/features/onboarding/components/OnboardingEventHandler.tsx
  - ../project/client/src/features/onboarding/hooks/useOnboarding.ts
  - ../project/client/src/features/onboarding/flows/defaultFlows.ts
  - ../project/client/src/features/design-system/animations.ts
  - ../project/client/src/features/solid/hooks/useSolidPod.ts
  - ../project/client/src/features/solid/hooks/useSolidContainer.ts
  - ../project/client/src/features/solid/hooks/useSolidResource.ts
  - ../project/client/src/features/solid/components/PodBrowser.tsx
  - ../project/client/src/features/solid/components/PodSettings.tsx
  - ../project/client/src/features/solid/components/ResourceEditor.tsx
  - ../project/client/src/services/SolidPodService.ts
  - ../project/client/src/services/api/UnifiedApiClient.ts
  - ../project/client/src/features/visualisation/components/CommandInput.tsx
  - ../project/client/src/features/visualisation/components/EmbeddingCloudLayer.tsx
  - ../project/client/src/services/jev/jevClient.ts
  - ../project/client/src/services/jev/commandFlow.ts
  - ../project/client/src/features/bots/agentDemo.ts
  - ../project/client/src/features/graph/components/GraphCanvas.tsx
  - ../project/client/src/features/visualisation/components/TransientBeamsLayer.tsx
  - ../project/client/src/features/visualisation/hooks/useTransientBeams.ts
  - ../project/client/src/store/transientBeamStore.ts
  - ../project/client/src/features/control-center/agents/AgentOpsSurface.tsx
  - ../project/client/src/features/control-center/primitives/SettingSlider.tsx
  - ../project/client/src/features/control-center/state/useControlCenterUI.ts
  - ../project/client/src/features/control-center/status/StatusSurface.tsx
  - ../project/client/src/features/design-system/components/SearchInput.tsx
  - ../project/src/services/broker_events.rs
  - ../project/src/main.rs
  - ../project/docker-compose.unified.yml
  - ../project/client/src/features/control-center/state/settingWrites.ts
  - ../project/client/src/store/settings/coreSlice.ts
  - ../project/client/src/store/settings/retiredPaths.ts
  - ../project/client/src/features/graph/overview/__tests__/edgeOpacity.test.ts
  - ../project/client/src/features/graph/overview/edgeStyle.ts
  - ../project/client/src/store/settingsSyncStatus.ts
  - ../project/client/src/api/settings/schemaMappings.ts
  - ../project/client/src/api/settings/__tests__/settingsRoundTrip.test.ts
  - ../project/client/src/features/control-center/drawer/RightDrawer.tsx
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959)** The browser uses UnifiedApiClient for server API calls. Account changes clear the graph and queued work. VC-32.1 covers ownership and VC-32.9 covers reconnects.

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## For developers

`client/src/features/` holds one directory per product surface, and this topic traces what each one calls on the server: REST through `unifiedApiClient`, WebSocket through `webSocketService`, and settings through the registry and autosave chain. The ec785afa9 refresh picked up the ADR-2189 control-centre rework, and the 809a859 refresh picks up the settings-integrity audit: a failed or held save is now recorded and shown as an unsaved count (VC-34.1), the chat no longer writes a node opacity nothing reads, and glow is the one glow switch (VC-34.19). The analytics store sends only a numeric SSSP source and computes locally otherwise (VC-34.12). Every settings change from a registry row, a dock dial, the Ask box or a Jev patch now goes through one function, `applySettingWrites` (VC-34.1, VC-34.19). The registry regroups its ten source groups into seven sections, and the emitter writes a v2.0 manifest plus two `ia.json` copies (VC-34.2). The memory explorer has moved into the right drawer (VC-34.20). VC-34.12 covers the analytics buffer used by the renderer. The section layout, the drawer and the scope badges belong to VC-57, and the explore layer to VC-56.

**Debt (parallel):** the chat clamp `EDGE_OPACITY_MAX` (`CommandInput.tsx:161`) restates `EDGE_OPACITY_SLIDER_MAX` (`edgeStyle.ts:96`) instead of importing it. A test pins the edgeStyle constant to the registry slider top (`edgeOpacity.test.ts:29-30`); nothing pins the chat copy.


## For the business

The client is a set of product surfaces: settings, ontology, governance, agents, analytics, the command bar and voice. Each one talks to the server in its own way. A setting typed into the Ask box behaves exactly like moving the slider. A setting the server did not take is no longer lost quietly: the status bar shows how many are unsaved and why, and the list survives a reload. It is saved the same way, respects the sync switch and moves the layout when it should. "Make the edges fainter" now changes the edges. Asking for transparent nodes now gets a plain answer that nodes have no opacity setting, with the nearest controls named, instead of a reported change that did nothing. The settings menu now has seven sections instead of eleven groups. The headset reads the same menu layout from a generated copy.

## VC-34.1 settings — field edit to server PUT
```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant SS as SettingSlider<br/>client/src/features/control-center/primitives/SettingSlider.tsx
    participant USF as useSettingField<br/>client/src/features/control-center/hooks/useSettingField.ts:40
    participant SW as applySettingWrites<br/>client/src/features/control-center/state/settingWrites.ts:42
    participant Store as useSettingsStore.updateSettings<br/>client/src/store/settingsStore.ts
    participant ASM as autoSaveManager<br/>client/src/store/autoSaveManager.ts:65
    participant LA as layoutApi.setMode<br/>client/src/api/layoutApi.ts
    participant EP as settingsApi.updateSettingsByPaths<br/>client/src/api/settings/endpoints.ts:326
    participant SRV as Rust settings handlers

    U->>SS: drag slider
    SS->>USF: set(next)
    USF->>SW: applySettingWrites([path, next]) useSettingField.ts:47
    Note over USF,SW: ADR-2189 one writer per setting - the registry row,<br/>the dock dials (useMacro.ts:35-37) and the Ask box (CommandInput.tsx:601)<br/>all call this one function (settingWrites.ts:2-11)
    SW->>Store: updateSettings(draft) one immer batch over every write settingWrites.ts:46-58
    Note over Store: path is the FROZEN backend contract (settingsRegistry.ts:5)
    Store-->>ASM: queueChanges (internal, autoSaveManager.queueChange path -> value)
    SW->>ASM: queueChange(path, value) per write - explicit second queue settingWrites.ts:60-64
    alt path in LAYOUT_SETTING_PATHS, physics.layoutMode or layoutAlgorithm settingWrites.ts:29-32
        SW->>LA: setMode(value, 800) settingWrites.ts:65-68
        LA->>SRV: POST /api/layout/mode with the name unchanged, client/src/api/layoutApi.ts:70-77
        Note over LA: the engine LayoutMode names are the stored physics.layoutMode values (ADR-2140), there is no<br/>remapping layer any more, toEngineLayoutMode is gone client/src/api/layoutApi.ts:47-60
    end
    ASM->>ASM: scheduleFlush - clearTimeout then setTimeout 500ms DEBOUNCE_DELAY autoSaveManager.ts:20, autoSaveManager.ts:88-95
    Note right of ASM: INVARIANT - CLIENT_ONLY_PATHS (auth.nostr.connected, auth.nostr.publicKey) never leave the browser autoSaveManager.ts:38-47
    loop every queueChange before flush
        USF->>ASM: further edits reset the 500ms timer
    end
    ASM->>EP: updateSettingsByPaths(updates) on flush autoSaveManager.ts:120
    EP->>EP: bucket path by prefix - physics/rendering/qualityGates/nodeFilter/constraints/visual/local-only endpoints.ts:339-361
    par physics bucket
        EP->>SRV: PUT /api/settings/physics
    and rendering bucket
        EP->>SRV: PUT /api/settings/rendering
    and qualityGates bucket
        EP->>SRV: PUT /api/settings/quality-gates
    and nodeFilter and constraints buckets
        EP->>SRV: PUT /api/settings/node-filter, PUT /api/settings/constraints
    and visual bucket
        EP->>SRV: PUT /api/settings/visual
    end
    alt any bucket rejects, 401 included
        EP-->>ASM: markUnsaved(paths, failed), then each update<br/>goes to settingsRetryManager.addFailedUpdate autoSaveManager.ts:123-148
        ASM->>EP: retry processor every 5 s, one path through updateSettingByPath,<br/>which now rethrows settingsRetryManager.ts:106-115, endpoints.ts:307-309
        Note over EP,ASM: OPEN: the processor catches never raise attempts (settingsRetryManager.ts:112-115),<br/>so the give-up at settingsRetryManager.ts:121 is unreachable from it and a failing path<br/>is re-sent until reload. settings-auth-failed still has no listener (endpoints.ts:302)
    else PUT ok
        SRV-->>EP: 200
        EP-->>ASM: markSaved(paths) clears them from the unsaved list autoSaveManager.ts:122
    end
    Note over ASM: sync off or store not initialised - the change is held (not-ready)<br/>or kept in this browser (sync-off) and recorded with its reason<br/>autoSaveManager.ts:72-81, autoSaveManager.ts:58-63.<br/>Held changes flush on setInitialized(true) autoSaveManager.ts:54
    ASM-->>U: useSettingsSyncStatus keeps path to reason in localStorage settingsSyncStatus.ts:30-39, settingsSyncStatus.ts:54-57,<br/>and StatusSurface shows an N unsaved chip with the reasons StatusSurface.tsx:47-48, StatusSurface.tsx:92-99
```
## VC-34.2 settings — type generation and QA manifest (build-time, not runtime)
```mermaid
flowchart TD
    RustStruct["AppFullSettings struct<br/>crates/visionclaw-domain/src/config/app_settings.rs:79"] -.->|mirrored by hand, not read| Gen["generate_typescript_interfaces()<br/>src/bin/generate_types.rs:64, a raw-string TS literal :65-568"]
    Bin["cargo run --bin generate_types<br/>main() src/bin/generate_types.rs:9"] --> Gen
    Bin --> OntGen["write_ontology_agent_types()<br/>src/bin/generate_types.rs:768-769, client/src/types/generated/ontology-agent.ts,<br/>serialised from the real ontology enums (wire(), union_of() :590-598)"]
    Debt1["DEBT: the settings interfaces are a hand-maintained string, not derived from AppFullSettings.<br/>A field added to the Rust struct is absent from settings.ts until someone edits the literal.<br/>Only the ontology-agent output is generated from Rust types (src/bin/generate_types.rs:590-600)"] -.-> Gen
    Gen -->|convert_to_camel_case| Out["client/src/types/generated/settings.ts<br/>build output written at src/bin/generate_types.rs:21, :30, gitignored (.gitignore line 151), not in the repository at this stamp"]
    Note1["settingsUIDefinition.ts and unifiedSettingsConfig.ts no longer exist. The chain is<br/>registry/settingsRegistry.ts + registry/manifest.ts (settingsRegistry.ts:6 names the old<br/>file only inside a zero-drift-test description). NOT doc drift - docs/explanation/<br/>control-center.md:88,110,296 already describes unifiedSettingsConfig.ts as deleted. It was<br/>the swarm brief that was stale, not the governing docs. Verified 2026-09-05"]
    Groups["registry/groups/*.ts - ten SOURCE groups where each field is declared<br/>motion, look, labels, quality, atmosphere, intelligence, system, agents, provenance, graphView<br/>(immersion and decisions are gone, client/src/features/control-center/registry/manifest.ts:27-39)<br/>semanticForces.ts is not a group, it feeds motion (registry/groups/motion.ts:5, registry/groups/motion.ts:8)"] --> ManifestTs["GROUP_DATA<br/>client/src/features/control-center/registry/manifest.ts:27"]
    ManifestTs -->|placeField per field| Sections["SECTION_DATA - the seven ADR-2189 sections, hotkeys 1..7<br/>client/src/features/control-center/registry/manifest.ts:108, buildSections :75"]
    Sections --> Registry["settingsRegistry.ts:30 REGISTRY - SECTION_DATA with icons attached"]
    DriftReg["DRIFT: the header still says the registry assembles GROUP_DATA (settingsRegistry.ts:4)<br/>and manifest.ts:6 says the same, while REGISTRY maps SECTION_DATA (settingsRegistry.ts:30)"] -.-> Registry
    Sections -->|npm run gen:manifest, ts-node| Emit["client/scripts/emit-settings-manifest.ts:24 buildManifest()<br/>and buildIa() written twice, emit-settings-manifest.ts:19-21, :27"]
    Emit --> ManifestJson["registry/settings-manifest.json - version 2.0, 253 settings, 7 sections (settings-manifest.json:2-4)<br/>each entry now carries section, sourceGroup, subgroup and scope (manifest.ts:156)"]
    Emit --> Ia["registry/ia.json and xr-client/data/ia.json - section, subsection, fields<br/>built by buildIa (manifest.ts:238), see VC-57 for the parity test and scope badges"]
    ManifestJson -->|consumed by| QA["browser-automation coverage phase: assert every testid present+interactive"]
    ADR["ADR-2041 renamed logseq to knowledge, superseded by ADR-2115<br/>which retires the server-side logseq alias entirely -<br/>touches settings.ts, app_settings.rs, generate_types.rs output"] -.-> RustStruct
    ADR -.-> Out
    Note2["settingsStore.ts:59-63 keeps a receive-side migrateGraphSettingsKey<br/>shim for stored localStorage state - ADR-2115 retired only the<br/>server alias, not this client migration. ADR-2189 wraps it in<br/>stripRemovedPaths so menu-deleted paths are dropped on rehydrate"] -.-> Out
```
## VC-34.4 Ontology reports and validation results

```mermaid
flowchart TB
    UI["InferencePanel"] -->|refresh| API["UnifiedApiClient · GET /api/ontology/inferred"]
    API --> Page["Page whole axioms by offset until complete or page cap"]
    Page --> Report["Group by axiom and render triples with provenance"]
    API -->|refused| Empty["Empty report"]
    WS["ontology_validation_update"] --> Gate{"Completed with job ID?"}
    Gate -->|no| Ignore["Ignore"]
    Gate -->|yes| Own{"Current job?"}
    Own -->|yes| Read["Read job report · event carries only a count"]
    Read -->|same job after await| Set["Set violations or failure"]
    Own -->|no| Busy{"Local validation running?"}
    Busy -->|yes| Ignore
    Busy -->|no| Other["Fetch other job report"]
    Other -->|readable and state unchanged| Swap["Replace job, ontology and violations together"]
    Other -->|otherwise| Ignore
```

[Report pages](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/client/src/features/ontology/services/inferredAxiomsService.ts#L193-L227) · [completion event](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/client/src/features/ontology/hooks/useOntologyWebSocket.ts#L17-L29) · [job ownership](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/client/src/features/ontology/store/useOntologyStore.ts#L34-L89)

## VC-34.6 control-center — shell composition (SettingsPanel hosts Solid and Ontology panels)
```mermaid
flowchart TD
    CC["ControlCenter.tsx:37<br/>ControlCenter component"] --> Dock["GlassDock<br/>primitives/GlassDock.tsx"]
    CC --> MacroBar["MacroBar<br/>macros/MacroBar.tsx"]
    CC --> CmdInput["CommandInput<br/>visualisation/components/CommandInput.tsx"]
    CC --> SP["SettingsPanel<br/>panels/SettingsPanel.tsx:50"]
    SP -->|REGISTRY, GROUP_BY_ID, ALL_FIELDS - seven sections| Reg["settingsRegistry.ts:30"]
    SP -->|PANELS solid+ontology, each opened from a launcher in its home section| Man["manifest.ts:41, SettingsPanel.tsx:115-126, :137"]
    SP --> SolidPanel["SolidPanel<br/>panels/SolidPanel.tsx:11"]
    SP --> OntPanel["OntologyPanel<br/>panels/OntologyPanel.tsx:12"]
    SolidPanel --> SolidTab["SolidTabContent<br/>client/src/features/solid/components/SolidTabContent.tsx"]
    OntPanel --> OntTab["OntologyTabContent<br/>client/src/features/ontology/components/OntologyTabContent.tsx"]
    SP -->|SearchInput| DS["design-system SearchInput.tsx"]
    CC --> Hotkeys["useControlCenterHotkeys, useExclusiveSidePanels, useRevealSetting<br/>client/src/features/control-center/ControlCenter.tsx:81-83"]
    CC --> Drawer["RightDrawer, LegendSlot, ShortcutSheet mounted beside the dock<br/>client/src/features/control-center/ControlCenter.tsx:134-136 - drawer tabs and IA are VC-57"]
    CC -->|SpaceDriver| SPD["SpaceDriverService - see VC-37 for device wire protocol"]
    Note1["AgentOpsSurface and StatusSurface are NOT children of ControlCenter: MainLayout mounts both beside it<br/>(app/MainLayout.tsx:70, :90, :103), and ControlCenter.tsx:14-15 says the status surface reads SpaceDriver and websocket state itself"]
    Note2["AgentOpsSurface hosts the shared agent-demo toggle: useAgentDemo polls GET /agents/demo (4 s) and POSTs {running} to start or stop it, so the state shown is the server's and a headset-started demo reads as running here (agentDemo.ts:56, :73, AgentOpsSurface.tsx:55)"]
```
## VC-34.8 control-center — status telemetry, KPI polling and echo/macro bus
```mermaid
sequenceDiagram
    autonumber
    participant Status as StatusSurface / StatusFlyout<br/>client/src/features/control-center/status/StatusSurface.tsx
    participant WsStat as useWebSocketStatus<br/>client/src/features/control-center/status/useConnectionTelemetry.ts:28
    participant LM as useLayoutMotion<br/>client/src/features/control-center/status/useConnectionTelemetry.ts:61
    participant SPHook as useSpacePilot (control-center)<br/>client/src/features/control-center/status/useSpacePilot.ts:33
    participant Kpi as KpiPanel/useKpiSummary<br/>client/src/features/control-center/kpi/useKpiSummary.ts:26
    participant UAC as unifiedApiClient
    participant Macro as useMacro<br/>client/src/features/control-center/macros/useMacro.ts:47
    participant Echo as echoPulseBus<br/>client/src/features/control-center/echo/echoPulseBus.ts:39
    participant WSS as websocketStore

    Status->>WsStat: subscribe websocketStore connection state
    Status->>LM: read useWebSocketStore statistics for motion readout
    Status->>SPHook: read SpaceDriver connected/deviceName state
    Note right of SPHook: see VC-37 for SpaceDriver<br/>WebHID wire protocol - not redrawn here
    Kpi->>UAC: getData GET /kpi/summary
    UAC-->>Kpi: raw payload
    Kpi->>Kpi: normaliseKpiSummary(raw) -> KpiTileView[]
    Macro->>Macro: applyMacroWrites - delegates to applySettingWrites, the one write path of VC-34.1 (useMacro.ts:35-37)
    Macro->>Echo: emitEchoPulse(detail) - CustomEvent visionclaw:echo-pulse
    Echo-->>Status: EchoPulseLayer subscribeEchoPulse renders transient ring
    Note over Status,WSS: see VC-32 for the underlying WebSocket connection lifecycle
```
## VC-34.9 bots — adaptive REST polling of the agent population
```mermaid
sequenceDiagram
    autonumber
    participant Ctx as BotsDataContext<br/>client/src/features/bots/contexts/BotsDataContext.tsx
    participant Hook as useAgentPolling<br/>client/src/features/bots/hooks/useAgentPolling.ts:128
    participant Svc as AgentPollingService<br/>client/src/features/bots/services/AgentPollingService.ts:79
    participant UAC as unifiedApiClient
    participant SRV as GraphServiceSupervisor to AgentBeamActor

    Ctx->>Hook: mount
    Hook->>Svc: subscribe(callback) then start()
    Svc->>Svc: subscriberCount++ - only subscriber 1 begins poll() AgentPollingService.ts:126-128, useAgentPolling.ts:245-248
    loop poll every currentInterval (2000ms active / 10000ms idle) AgentPollingService.ts:97-98
        Svc->>UAC: getData GET /bots/data AgentPollingService.ts:221
        UAC->>SRV: HTTP GET
        Note right of SRV: ADR-2142 amendment - GetBotsGraphData forwarded by the supervisor<br/>graph_service_supervisor.rs:1829 to AgentBeamActor agent_beam_actor.rs:271<br/>the roster stays SEPARATE from the main graph, /graph/data?graph_type=agent stays empty
        SRV-->>Svc: envelope {success, data:{nodes, edges}} or bare body (older builds)
        Svc->>Svc: use envelope.data only when envelope.data.nodes is truthy, else the whole envelope AgentPollingService.ts:227-228
        Svc->>Svc: hashData(data) - skip callback fan-out if unchanged AgentPollingService.ts:235
        Svc->>Svc: updateActivityLevel - activeRatio>0.2 or hasChanged or tasks pending -> active 2000ms else idle 10000ms AgentPollingService.ts:284, AgentPollingService.ts:293
        alt hasChanged
            Svc->>Hook: callback(data) fan-out to all subscribers
            Hook->>Hook: transformAgentData(data) / isGenuineAgentNode filter useAgentPolling.ts:18, useAgentPolling.ts:24-28, useAgentPolling.ts:149
        end
        alt request throws
            Svc->>Svc: handlePollingError - retryCount++, errorCallbacks, retryDelay 2000 times 2 pow (n-1) AgentPollingService.ts:308-336
            break retryCount >= maxRetries (3) AgentPollingService.ts:100, AgentPollingService.ts:324
                Svc->>Svc: stop() and no retry timer, polling halts AgentPollingService.ts:326-327
            end
        end
    end
    Hook-->>Ctx: unmount -> Svc.stop() - subscriberCount-- only clears timer at zero AgentPollingService.ts:141-152, useAgentPolling.ts:267-270
    Note over Svc: DEBT: the max-retry stop() releases a subscriber slot no subscriber gave up. With two subscribers the count drops to one,<br/>isPolling stays true and no timer runs, so polling is dead, and a later start() sees count 2, not 1, and never restarts it<br/>(AgentPollingService.ts:126-128, AgentPollingService.ts:141-143, AgentPollingService.ts:324-327)
```
## VC-34.10 bots — WebSocket integration and interrupt


```mermaid
sequenceDiagram
    autonumber
    participant WSI as BotsWebSocketIntegration<br/>client/src/features/bots/services/BotsWebSocketIntegration.ts:9
    participant WSS as webSocketService<br/>client/src/store/websocketStore.ts
    participant Bus as webSocketEventBus<br/>client/src/services/WebSocketEventBus.ts
    participant WSStore as useWebSocketStore<br/>client/src/store/websocketStore.ts
    participant Panel as AgentDetailPanel<br/>client/src/features/bots/components/AgentDetailPanel.tsx:58
    participant UAC as unifiedApiClient
    participant SRV as interrupt_task handler

    WSI->>WSS: onConnectionStatusChange, onMessage, onBinaryMessage<br/>BotsWebSocketIntegration.ts:34, BotsWebSocketIntegration.ts:49, BotsWebSocketIntegration.ts:102
    WSS-->>WSI: message.type == graph-update | botsGraphUpdate | bots-full-update BotsWebSocketIntegration.ts:55-91
    WSI->>Bus: emit message:bots BotsWebSocketIntegration.ts:53
    WSI->>WSI: emit knowledge-graph-update / bots-graph-update / bots-full-update<br/>BotsWebSocketIntegration.ts:57, BotsWebSocketIntegration.ts:80, BotsWebSocketIntegration.ts:91
    Note over WSI,WSS: DEBT: the bots-position-update listener was removed from this class since the last<br/>stamp, and nothing else in client/src listens for it, yet the store still emits it for every<br/>frame with agent ids (store/websocket/binaryProtocol.ts:333, :388). Agents reach the scene<br/>only through the 0x23 registry (VC-32.11). See VC-32 for the frame layout
    Panel->>UAC: POST /bots/interrupt {task_id, agent_id} AgentDetailPanel.tsx:104
    UAC->>SRV: HTTP POST
    alt the server resolves the id to a task and stops it
        SRV-->>Panel: response.message - status done AgentDetailPanel.tsx:111
    else HTTP 422, resolution unresolved or interruptible false
        Panel->>Panel: interruptStatus = not-interruptible<br/>Externally spawned - not interruptible from here<br/>AgentDetailPanel.tsx:21, AgentDetailPanel.tsx:27, AgentDetailPanel.tsx:114
    end
    Note over Panel,SRV: D2 steering - the id is sent as-is, the server resolves task_id or swarm agent_id<br/>to a task before stopping AgentDetailPanel.tsx:93-97. A not-interruptible answer is<br/>remembered and blocks further tries until the selection changes<br/>AgentDetailPanel.tsx:79-80, AgentDetailPanel.tsx:101
```
## VC-34.12 Analytics buffers consumed by the graph renderer

```mermaid
sequenceDiagram
    participant NAS as nodeAnalyticsStore<br/>client/src/features/analytics/store/nodeAnalyticsStore.ts:36
    participant Gem as GemNodes / ClusterHulls<br/>client/src/features/graph/components/
    Note right of NAS: ADR-03 D7, ADR-031 D2/D6 - stride 5 buffer<br/>[clusterId, anomalyScore, communityId, centrality, ssspDistance]
    Gem->>NAS: getIndexedBuffer(nodeIdToIndexMap) on every 30th frame while an analytic colour scheme or quality gate is on (GemNodes.tsx:654-657),<br/>and every TICK_INTERVAL frames in ClusterHulls.tsx:253-257. nodeAnalyticsStore.ts:104
```

## VC-34.14 command-palette, help and onboarding — CustomEvent dispatch chain
```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant CP as CommandPalette.tsx<br/>client/src/features/command-palette/components/CommandPalette.tsx
    participant UCP as useCommandPalette<br/>client/src/features/command-palette/hooks/useCommandPalette.ts:10
    participant Reg as CommandRegistry<br/>client/src/features/command-palette/CommandRegistry.ts:6
    participant Def as defaultCommands.ts<br/>client/src/features/command-palette/defaultCommands.ts
    participant Help as helpRegistry / HelpProvider<br/>client/src/features/help/HelpRegistry.ts:3
    participant Onb as OnboardingEventHandler<br/>client/src/features/onboarding/components/OnboardingEventHandler.tsx:11
    participant Store as useSettingsStore

    U->>CP: Ctrl+K opens palette, types query
    CP->>UCP: filter Reg.getCommands() by query/category
    opt Jev palette-search enabled and endpoint available · retired Compose proxy default requires override
        UCP->>UCP: after a 350 ms debounce, jevRankPalette(query, enabled commands)<br/>client/src/features/command-palette/hooks/useCommandPalette.ts:47-60
        UCP-->>CP: suggestedCommands appended AFTER the lexical results under "Suggested (semantic)", never reordering them<br/>client/src/services/jev/jevClient.ts:156, :182
    end
    U->>CP: select command
    CP->>Reg: command.handler() execute
    alt id nav.help
        Reg->>Def: window.dispatchEvent(show-help) defaultCommands.ts:79, defaultCommands.ts:86
    else id help.search
        Reg->>Def: window.dispatchEvent(search-help) defaultCommands.ts:92, defaultCommands.ts:100
        Note over Def,Help: DEBT: nothing in client/src listens for show-help or search-help (git grep finds only these two dispatches),<br/>so both commands do nothing. HelpProvider does not subscribe to either event
    else id help.tour
        Reg->>Def: window.dispatchEvent(start-tour) defaultCommands.ts:116, defaultCommands.ts:123
        Def->>Onb: window.addEventListener start-tour OnboardingEventHandler.tsx:32
        Onb->>Onb: startFlow(welcomeFlow, forceRestart true) OnboardingEventHandler.tsx:24
    else id settings.reset
        Reg->>Store: resetSettings() then window.location.reload() defaultCommands.ts:162-163
    else id settings.export
        Reg->>Store: exportSettings() - Blob download, client-only defaultCommands.ts:175
    else id settings.import
        Reg->>Store: importSettings(text) then reload defaultCommands.ts:201-202
    else id system.save
        Reg->>Store: flushPendingUpdates() - forces autoSaveManager.forceFlush (VC-34.1) defaultCommands.ts:277
    end
    Note over CP,Onb: help.tour is the only command-palette to onboarding link, and the only help command with a listener -<br/>onboarding otherwise self-contained via localStorage.onboarding.completedFlows
```


## VC-34.15 design-system — presentational primitives, no network calls of its own
```mermaid
flowchart LR
    DS["design-system/components/*.tsx<br/>Alert, Badge, Button, Card, Dialog, Input,<br/>Select, Slider, Switch, Tabs, Toast, Tooltip, SearchInput..."]
    MD["MarkdownRenderer.tsx<br/>client/src/features/design-system/patterns/MarkdownRenderer.tsx"]
    Anim["animations.ts<br/>client/src/features/design-system/animations.ts"]
    SP["control-center/panels/SettingsPanel.tsx:25<br/>SearchInput"]
    DS --> SP
    Anim -.-> DS
    MD -.-> DS
    Note1["No fetch/axios/unifiedApiClient/WebSocket anywhere under<br/>client/src/features/design-system - a pure component library, 32 importers across other feature dirs"]
```
## VC-34.18 solid — feature-owned Pod UI components (own composition only)
```mermaid
flowchart TD
    Tab["SolidTabContent.tsx:48<br/>client/src/features/solid/components/SolidTabContent.tsx"] --> PS["PodSettings.tsx:94"]
    Tab --> PB["PodBrowser.tsx:222"]
    Tab --> RE["ResourceEditor.tsx:134"]
    PS -->|useSolidPod| USP["useSolidPod.ts:32<br/>checkPod, createPod, deletePod, initPod auto-provision"]
    PB -->|useSolidPod + useSolidContainer| USC["useSolidContainer.ts:31<br/>containerPath listing"]
    RE -->|useSolidResource| USR["useSolidResource.ts:30"]
    USP --> SPS["solidPodService<br/>client/src/services/SolidPodService.ts"]
    USC --> SPS
    USR --> SPS
    USP -->|useNostrAuth| Auth["nostrAuth / useNostrAuth"]
    PS -.-> DSComp["design-system Button/Card/Badge/Input/Label - see VC-34.15"]
    PB -.-> DSComp
    RE -.-> DSComp
    Note1["publicUrl() in useSolidPod.ts:16-20 rewrites internal JSS Docker<br/>hostnames (visionclaw-jss/jss/localhost) to the /solid/ public proxy path"]
    Note2["see VC-33 for Nostr NIP-98 auth issuance, VC-26 for the JSS<br/>Solid pod data path itself - not redrawn here"]
```
## VC-34.19 visualisation — CommandInput natural-language command bar
```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant CI as CommandInput.tsx<br/>client/src/features/visualisation/components/CommandInput.tsx
    participant UAC as unifiedApiClient
    participant Pod as SolidPodService<br/>client/src/services/SolidPodService.ts
    participant SRV as Rust handlers

    participant SW as applySettingWrites<br/>client/src/features/control-center/state/settingWrites.ts:42
    U->>CI: types command, submit
    CI->>CI: parseCommandToActions(cmd) - keyword match against lower-cased text CommandInput.tsx:189, CommandInput.tsx:724
    Note over CI,SW: ADR-2189 - every settings action is now a writes list, not a direct PUT or a store mutation,<br/>so chat edits honour the Sync switch and the layout side effect (settingWrites.ts:12-14, CommandInput.tsx:51-58)
    alt knowledge-engineer question (main themes, what connects X and Y, gaps), checked before every other rule
        CI->>CI: planInsightIntent(cmd) - the answer line rides on a writes list, each analytics request is optional<br/>so a failure becomes a Skipped status line and the rest still run CommandInput.tsx:196-217, CommandInput.tsx:740-746
    else matches a dial-owned or physics command (spread, springs, damping, reset, labels)
        CI->>CI: spread and label-budget wording reuse the dock dial transfer functions MACROS_BY_ID.density and .focus,<br/>reset reads DEFAULT_PHYSICS_SETTINGS instead of restating numbers CommandInput.tsx:241-245, CommandInput.tsx:430, CommandInput.tsx:438, CommandInput.tsx:374-380
    else edge transparency wording
        CI->>CI: edgeOpacityFromCommand(lower) - a stated value is a fraction or percentage of the Edge Opacity slider range 0 to 0.3,<br/>transparency inverts it, bare fainter or stronger words scale the default CommandInput.tsx:161, CommandInput.tsx:171-187
        Note over CI: INVARIANT: chat edge values stay inside the slider range - round clamps to EDGE_OPACITY_MAX (CommandInput.tsx:176),<br/>pinned by edgeOpacity.test.ts:38-52. The edge rule runs before the node rule, which used to swallow it (CommandInput.tsx:338-341)
    else node plus opacity or transparency wording
        CI->>U: no write - replies that node opacity is not a setting and names Edge Opacity and Gem Transmission CommandInput.tsx:346-354
        Note over CI: the old nodes.opacity write is gone and the path is retired (retiredPaths.ts:25)
    else glow or bloom wording
        CI->>CI: writes visualisation.glow.enabled, the one glow switch, bloom.* is retired CommandInput.tsx:385-392, retiredPaths.ts:86-90
        CI->>Pod: dynamic import SolidPodService then saveGraphView/loadGraphView/listGraphViews CommandInput.tsx:504, CommandInput.tsx:519, CommandInput.tsx:547
        CI->>CI: a loaded view's defined physics keys and nodeTypeVisibility become one writes list CommandInput.tsx:521-532
    else matches inject/show agent or swarm (and not node/only)
        CI->>UAC: POST /bots/mock-agents {agents: [...]} CommandInput.tsx:568
        UAC->>SRV: HTTP POST
        CI->>CI: window.dispatchEvent visionclaw:status with injected count CommandInput.tsx:577
    else no deterministic keyword match
        opt Jev command flow enabled and endpoint available · retired Compose proxy default requires override
            CI->>CI: planJevCommand(cmd, registry fields) -- a patch or intent suggestion held for the user's decision, null on flag off, error, timeout or low confidence<br/>client/src/features/visualisation/components/CommandInput.tsx:733, client/src/services/jev/commandFlow.ts:43
            CI->>U: Apply, Run, Ask the settings assistant instead, or Dismiss -- Apply also goes through applySettingWrites, Jev itself writes nothing<br/>client/src/features/visualisation/components/CommandInput.tsx:787-791
        end
        CI->>CI: dispatchToSettingsLLM(command) when no review is held CommandInput.tsx:734-739
        CI->>UAC: POST /bots/settings-command {command, settingsContext} CommandInput.tsx:132, CommandInput.tsx:142
        Note right of CI: agent applies changes back through /api/settings/* -<br/>see VC-34.1 for that write path
    end
    CI->>SW: executeAction(action) - writes first, then localAction, then the endpoint, a string from localAction<br/>or afterRequest comes back as an answer line that stays until the next command CommandInput.tsx:599-616, CommandInput.tsx:713
    CI->>CI: endpoint actions (non-setting jobs only) strip a leading /api and use<br/>unifiedApiClient.request(method, path, body) CommandInput.tsx:612-613
    Note over CI,SRV: raw fetch would send no auth and get 401 -<br/>unifiedApiClient's interceptor injects NIP-98/dev token (VC-33)
```
## VC-34.20 visualisation — EmbeddingCloudLayer and TransientBeamsLayer
```mermaid
sequenceDiagram
    autonumber
    participant ECL as EmbeddingCloudLayer.tsx<br/>client/src/features/visualisation/components/EmbeddingCloudLayer.tsx
    participant MCS as useMemoryCloudStore<br/>client/src/features/visualisation/memoryCloud/memoryCloudInstance.ts
    participant WSStore as useWebSocketStore
    participant Store as transientBeamStore<br/>client/src/store/transientBeamStore.ts
    participant TBH as useTransientBeams<br/>client/src/features/visualisation/hooks/useTransientBeams.ts:24
    participant TBL as TransientBeamsLayer<br/>client/src/features/visualisation/components/TransientBeamsLayer.tsx:69

    ECL->>MCS: reads snapshot, status, query run and response (selectors)<br/>EmbeddingCloudLayer.tsx:134
    Note right of MCS: points are a stratified PCA-projected sample from GET /api/memory-cloud, loaded by the memory explorer store.<br/>The static /embedding-cloud.json is retired.<br/>EmbeddingCloudLayer.tsx:4
    ECL->>ECL: enabled flag check, frame the cloud on the graph (cloudFrame.ts) and slice to maxPoints
    WSStore->>ECL: on('memoryFlash', event)<br/>EmbeddingCloudLayer.tsx:334
    ECL->>ECL: resolveFlashTargets -- the flashed key, else a few rows of its namespace, else counted as unmatched for the explorer HUD
    ECL->>MCS: recordFlash(match)<br/>EmbeddingCloudLayer.tsx:338
    ECL->>ECL: spawnBurst with semanticBurstColor at each matched point
    Note over ECL,MCS: while a query route is shown the cloud stops rotating and off-route points dim.<br/>The explorer panel is now a Memory tab of the right drawer, mounted only while the cloud is on<br/>(client/src/features/control-center/drawer/RightDrawer.tsx:91, :291, :301, see VC-57)
    Note over Store,TBH: 0x23 AGENT_ACTION frame decoded in binaryProtocol.ts<br/>pushes into transientBeamStore, state frames dropped (transientBeamStore.ts:70-72) - see VC-32.11 for the dispatch
    TBH->>Store: read beams, pruneExpired() useTransientBeams.ts:25-30
    TBL->>TBH: beams, prune() called every R3F frame TransientBeamsLayer.tsx:78-80
    TBL->>TBL: beamRadius prop default 0.35 - matches AgentVisualSettings.beamRadius default (VC-34.1 schema) TransientBeamsLayer.tsx:72
    Note over ECL,TBL: node/edge render layers themselves are VC-31 -<br/>this diagram covers only these two features' own data intake
```
