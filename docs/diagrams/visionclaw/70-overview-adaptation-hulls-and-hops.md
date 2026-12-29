---
id: VC-70
title: Overview adaptation, own-colour shine, community hulls and client hop distances
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/PROTOCOL-registry.md
adrs: [ADR-2206, ADR-2240, ADR-2243, ADR-2244, ADR-2273]
sources:
  - ../project/client/src/features/graph/overview/edgeDensity.ts
  - ../project/client/src/features/graph/overview/OverviewEdgeNotice.tsx
  - ../project/client/src/rendering/materials/nodeGlow.ts
  - ../project/client/src/features/graph/components/KeepView.tsx
  - ../project/client/src/features/graph/state/heldView.ts
  - ../project/client/src/features/graph/components/ClusterHulls.tsx
  - ../project/client/src/features/graph/utils/communityLabels.ts
  - ../project/client/src/features/control-center/hooks/useGroupingRun.ts
  - ../project/src/actors/graph_service_supervisor.rs
  - ../project/client/src/features/graph/paths/linkPaths.ts
  - ../project/client/src/features/graph/paths/PathControls.tsx
verified_commit: {visionclaw: 6a262f1b40a553fc481c44ada9e4081479c93628}
---

## VC-70.1 Density-scaled overview edges, own-colour shine and context-loss view recovery

```mermaid
flowchart TD
    DENS["Density alpha caps on-screen edge coverage at 35%<br/>edgeDensity.ts:7,25,107"] --> SEL["Selection scales background links to 0.35<br/>edgeDensity.ts:145,168"]
    CAP["Truncation or shader fault shows explicit top notice<br/>OverviewEdgeNotice.tsx:18,45"] --> SEL
    GLOW["applyOwnColourGlow tints emissive by diffuseColor<br/>nodeGlow.ts:24"] --> RENDER["Close-zoom gems keep colour-scale accuracy"]
    HOLD["Device loss calls holdView to save camera & selection<br/>heldView.ts:14,27"] --> KEEP["KeepView restores camera & target on remount<br/>KeepView.tsx:7"]
```

## VC-70.2 Auto-Leiden grouping on load and manual grouping runs

```mermaid
sequenceDiagram
    autonumber
    participant GSS as GraphServiceSupervisor<br/>graph_service_supervisor.rs:55
    participant UI as Grouping Hook<br/>useGroupingRun.ts:28
    participant API as Communities Labels API<br/>communityLabels.ts:57

    Note over GSS: Auto-runs Leiden 8 s after upload<br/>unless VISIONCLAW_AUTO_COMMUNITY_ENABLED=0 (:1018)
    UI->>UI: runGrouping dispatches communities, kmeans or dbscan (:52)
    API->>API: fetchCommunityLabels GETs /analytics/communities/labels (:59)
    API->>API: acceptLabels requires freshness match against wire counts (:71,84)
```

## VC-70.3 Community core hulls, grounded labels and bridge emphasis

```mermaid
flowchart TD
    LBL["Community labels response with coreIds & domainMix<br/>communityLabels.ts:14,46"] --> ACC{"acceptLabels >= 90%<br/>wire agreement?<br/>communityLabels.ts:71"}
    ACC -->|yes| PLAN["planCommunityLayers builds core hulls & chip centroids<br/>communityLabels.ts:144,164"]
    ACC -->|no| FALL["Hold or fall back to server clusters / opt-in modes<br/>ClusterHulls.tsx:226,345"]
    PLAN --> HULL["ClusterHulls draws core meshes, GPU outlines & bridges<br/>ClusterHulls.tsx:226,351,491"]
    LBL --> PROV["Legend shows provenanceLine & domainMixLine<br/>communityLabels.ts:193,229"]
```

## VC-70.4 Client-side BFS hop distances and low-degree shortest paths

```mermaid
flowchart LR
    SEL["Selected node in NodeDetailPanel<br/>PathControls.tsx:22"] --> HOP["Colour by distance: local undirected BFS over loaded graph<br/>linkPaths.ts:18"]
    SEL --> PICK["Find a path: pick second node in canvas or Explore<br/>PathControls.tsx:22"]
    PICK --> PATH["Shortest path prefers low-degree nodes & named links<br/>linkPaths.ts:38"]
    HOP --> LOCAL["Local highlight & colour ramp only, nothing sent to server"]
    PATH --> LOCAL
```
