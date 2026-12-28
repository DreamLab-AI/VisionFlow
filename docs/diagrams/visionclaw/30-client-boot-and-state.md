---
id: VC-30
title: Browser startup, account lifetime, graph delivery and settings writes
area: visionclaw
aliases:
  VC-30.12: VC-30.1
  VC-30.11: VC-30.2
  VC-30.5: VC-30.3
  VC-30.13: VC-30.4
  VC-30.10: VC-30.9
governing: []
adrs: [ADR-2074, ADR-2100, ADR-2192]
sources:
  - ../project/client/src/app/main.tsx
  - ../project/client/src/app/App.tsx
  - ../project/client/src/app/AppInitializer.tsx
  - ../project/client/src/services/api/UnifiedApiClient.ts
  - ../project/client/src/services/api/authInterceptor.ts
  - ../project/client/src/services/nostrAuthService.ts
  - ../project/client/src/store/autoSaveManager.ts
  - ../project/client/src/store/settingsWriteOrder.ts
  - ../project/client/src/store/settingsStore.ts
  - ../project/client/src/features/graph/managers/graphDataManager.ts
  - ../project/client/src/features/graph/managers/graphWorkerProxy.ts
  - ../project/client/src/store/websocket/index.ts
verified_commit: 955f9744d9598780c24da77488fbbe5e2079f201
---

## For developers

Authentication sets the lifetime of HTTP requests, socket sends and pending edits. VC-32 covers graph recovery and binary delivery.

## For the business

An edit from a previous user cannot be retried under the next identity. A refused value is reloaded from the server.

## VC-30.1 Sign-in boundary and layout providers

```mermaid
flowchart TB
    M["Install the API interceptor and authentication listener before React<br/>main.tsx:33-41"] --> A{"Checking identity?<br/>App.tsx:126-144"}
    A -->|yes| L["Loading screen"]
    A -->|no| S{"Signed in or permitted client bypass?"}
    S -->|no| C["Sign-in card with reason for session end"]
    S -->|yes| P["Tooltip, help and onboarding providers<br/>App.tsx:161-187"]
    P --> I["AppInitializer reports success or error for this epoch<br/>App.tsx:122-124,172"]
    I -->|ready| G["BotsDataProvider wraps MainLayout<br/>App.tsx:153-156"]
    S -.-> D["Public demo or developer bypass affects the screen only<br/>server permissions still apply"]
```

## VC-30.2 Initialisation order and worker memory

```mermaid
flowchart TB
    I["Effect starts graph worker proxy and checks manager readiness<br/>AppInitializer.tsx:21-40"] --> W{"Shared memory available and Comlink override off?<br/>graphWorkerProxy.ts:83-91"}
    W -->|yes| S["Shared position view"]
    W -->|no| C["Transfer Float32Array through Comlink<br/>graphWorkerProxy.ts:21-29"]
    S --> A["Initialise settings, then apply debug options<br/>AppInitializer.tsx:72-93"]
    C --> A
    A --> B["Start graph socket<br/>AppInitializer.tsx:103-109"]
    A --> F["Fetch initial graph<br/>AppInitializer.tsx:116-123"]
    B --> J["Await both promises<br/>AppInitializer.tsx:127"]
    F --> J
```

## VC-30.3 Store ownership and account changes

```mermaid
flowchart TB
    A["Storage and focus listeners plus checks before sending<br/>nostrAuthService.ts:253-254,760-772"] --> B{"Shared identity differs from stored key?"}
    B -->|yes| E["End this stay once, block further sends<br/>websocket/index.ts:326,358"]
    E --> H["HTTP stay changes invalidate pending GETs<br/>UnifiedApiClient.ts:172-175"]
    E --> Q["Discard queued edits by writer generation<br/>settingsWriteOrder.ts:8-9 and autoSaveManager.ts:103-122"]
    B -->|no| G["Graph socket state belongs to useWebSocketStore<br/>websocket/index.ts:103-125"]
    G --> P["Pod manager owns notification reconnect<br/>websocket/index.ts:462-470 and VC-32.16"]
    T["Settings state and helpers<br/>settingsStore.ts:26-48,86"] --> Q
```

## VC-30.4 Ordered settings writes and rollback

```mermaid
flowchart TB
    A["Queue writes in order, bound request duration<br/>settingsWriteOrder.ts:16-36"] --> B["Snapshot pending paths, capture writer, clear pending set<br/>autoSaveManager.ts:155-166"]
    B --> C{"Request outcome<br/>autoSaveManager.ts:168-191"}
    C -->|success| S["Mark only latest values saved"]
    C -->|writer changed| X["Ignore former session failure"]
    C -->|superseded edit| X
    C -->|HTTP 400| R["Mark rejected and reload those paths from server"]
    C -->|other failure| T["Retry current values through the failure handler<br/>autoSaveManager.ts:192-211"]
```

## VC-30.8 One HTTP client, identity-aware coalescing and bounded reauthentication

```mermaid
flowchart TB
    G{"Plain GET eligible to share?<br/>UnifiedApiClient.ts:431-461"} -->|yes| K["Key by identity and full URL, reuse active promise, evict on completion"]
    K --> A["Build request headers from method, URL and body<br/>authInterceptor.ts:51-94"]
    G -->|no| A
    A --> S{"Still same stay after signing?<br/>UnifiedApiClient.ts:247-254"}
    S -->|no| X["Reject request for previous identity"]
    S -->|yes| F["Fetch with abort controller and timeout, default 30 s<br/>UnifiedApiClient.ts:59,269-294"]
    F --> R{"401 session_key_expired and eligible for first retry?<br/>UnifiedApiClient.ts:342-358"}
    R -->|yes| B["Rebind, check identity again and retry once if successful"]
    B -->|identity changed| X
    R -->|no| D["Return parsed response or surface API error"]
```

## VC-30.9 REST and socket topology delivery

```mermaid
flowchart TB
    R["Begin initial fetch, count active REST loads<br/>graphDataManager.ts:225-246"] --> H["Resolve held server load when REST work drains"]
    H --> S["Handle loading and failure signals<br/>graphDataManager.ts:263-298"]
    F["Apply position buffer via worker<br/>graphDataManager.ts:660-667"] --> U{"Unknown nodes?"}
    U -->|yes| L["One pending refetch timer<br/>graphDataManager.ts:686-705"]
    L --> B["If graph hash unchanged, double wait to a cap"]
    B --> R
    U -->|no| A["Continue stream and acknowledge sequenced frames<br/>see VC-32.8"]
```
