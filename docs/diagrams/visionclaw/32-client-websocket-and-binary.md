---
id: VC-32
title: Browser graph socket, topology recovery and acknowledged positions
area: visionclaw
aliases:
  VC-32.6: VC-32.5
  VC-32.7: VC-32.5
  VC-32.4: VC-32.8
  VC-32.12: VC-32.8
  VC-32.17: VC-32.15
governing: []
adrs: [ADR-2141, ADR-2142, ADR-2100]
sources:
  - ../project/client/src/store/websocket/index.ts
  - ../project/client/src/store/websocket/connectionManager.ts
  - ../project/client/src/store/websocket/reconnect.ts
  - ../project/client/src/store/websocket/graphReload.ts
  - ../project/client/src/store/websocket/binaryFrameDispatcher.ts
  - ../project/client/src/store/websocket/binaryProtocol.ts
  - ../project/client/src/store/websocket/agentActionDispatch.ts
  - ../project/client/src/store/websocket/textMessageHandler.ts
  - ../project/client/src/store/websocket/solidWebSocket.ts
  - ../project/client/src/store/websocket/filterSync.ts
  - ../project/client/src/types/binaryProtocol.ts
  - ../project/client/src/services/BinaryWebSocketProtocol.ts
  - ../project/client/src/services/binaryProtocol/backpressure.ts
  - ../project/src/actors/client_coordinator_actor.rs
verified_commit: 955f9744d9598780c24da77488fbbe5e2079f201
---

## For developers

Start with the connection generation, then distinguish graph identity from position delivery. The browser signs the upgrade before it submits any queued work.

## For the business

A reconnect can resume a matching graph. A change of account stops the old session from sending work as the new user.

## VC-32.1 Upgrade, cancellation and account boundaries

```mermaid
flowchart TB
    A["Shared in-flight connection attempt<br/>index.ts:125-132"] --> B{"Signed upgrade?<br/>index.ts:165-174"}
    B -->|development| D["Open without signed protocols, authenticate after open<br/>index.ts:190 and connectionManager.ts:286-297"]
    B -->|normal| C{"Extension could prompt and server unreachable?"}
    C -->|yes| R["Fail before prompting, schedule retry<br/>index.ts:166-168,260"]
    C -->|no| S["Sign upgrade protocols, check generation before and after await"]
    S -->|cancelled| X["Obsolete attempt opens nothing<br/>index.ts:169-174,292-296"]
    S -->|current| O["ArrayBuffer transport, register graph socket and emit open<br/>index.ts:174-185"]
    D --> O
    O --> Q{"Another tab changed sign-in?<br/>index.ts:326,358 and connectionManager.ts:167"}
    Q -->|yes| STOP["Stop former account sends and queue replay"]
    Q -->|no| SEND["Process queued messages with bounded retries<br/>connectionManager.ts:163-194"]
```

## VC-32.2 Heartbeat, close and retry ownership

```mermaid
flowchart TB
    A["Ping and wait for pong<br/>connectionManager.ts:200-209,233-245"] --> B{"Answer before timeout?"}
    B -->|yes| C["Clear timer, binary silence is allowed<br/>connectionManager.ts:264-269"]
    B -->|no| D["Close with code 4000<br/>connectionManager.ts:274-281"]
    D --> E{"Still current and unexpected close?<br/>index.ts:216-238"}
    E -->|yes| F["Mark graph connection lost, stop heartbeat, unregister and schedule"]
    E -->|no| G["Ignore stale or deliberate close"]
    F --> H{"Connection wanted and no timer pending?<br/>reconnect.ts:52-68"}
    H -->|yes| I["Ceiling doubles from 1 s to 30 s, random delay in upper half<br/>reconnect.ts:13-14,47-50"]
    I --> J["Retry connect. Another failure schedules the next attempt"]
    K["Network or page returns<br/>reconnect.ts:71-90"] --> J
```

## VC-32.9 Reconnect and the topology revision handshake

```mermaid
flowchart TB
    A["Socket reopens, raise graph doubt<br/>graphReload.ts:24,125-145"] --> B{"Filter reply names graph?<br/>textMessageHandler.ts:70-93"}
    B -->|waiting| C["After 10 s probe connection, allow time for a large graph<br/>graphReload.ts:67-75"]
    B -->|no name| L["Spread reload attempts<br/>graphReload.ts:173-176"]
    B -->|revision| D{"Held revision matches and REST idle?<br/>graphReload.ts:156-169"}
    D -->|no| L
    D -->|yes| E["Cancel pending load, settle doubt and refresh inferred data when allowed"]
    U["graphUpdated signal raises doubt and debounces<br/>textMessageHandler.ts:104-112 and graphReload.ts:117-129"] --> L
    L --> F["After REST, reassert active server-side quality or authority removal<br/>graphReload.ts:183-201"]
```

## VC-32.3 Per-connection queue, overflow and tag dispatch

```mermaid
flowchart TB
    A["One dispatcher per connection<br/>binaryFrameDispatcher.ts:12-18,47-55"] --> B{"Queue at 256?<br/>binaryFrameDispatcher.ts:28,72-80"}
    B -->|yes| C["Drop oldest waiting frame. Recovery for position chunks relies on ACK timeout"]
    C --> D["Enqueue and drain oldest first via microtasks<br/>binaryFrameDispatcher.ts:57-68"]
    B -->|no| D
    D --> E{"First byte 0x23?<br/>websocket/binaryProtocol.ts:247-260"}
    E -->|yes| F["Agent action decoder, see VC-32.11"]
    E -->|no| G["Position reader declines unknown tags, see VC-32.5"]
```

## VC-32.5 Wire records, ID flags and decoder precedence

```mermaid
flowchart TB
    B["Open nonempty buffer<br/>types/binaryProtocol.ts:221-238"] --> V{"Lead byte"}
    V -->|3| P["One byte header, no sequence"]
    V -->|5| Q["Require 9 bytes. Read low then high u32 LE for sequence"]
    V -->|other| X["Decline"]
    P --> R["Iterate complete 52 byte records<br/>types/binaryProtocol.ts:83-85,175-202"]
    Q --> R
    R --> A["ID, xyz, velocity, shortest distance and parent,<br/>cluster, anomaly, community and centrality"]
    R --> M["Mask ID with 0x03FFFFFF for identity<br/>types/binaryProtocol.ts:103-105,137-139"]
    R --> T["Type precedence on original ID<br/>agent then knowledge then ontology class, individual, property or unknown<br/>types/binaryProtocol.ts:122-135"]
```

## VC-32.8 Client application, the 21-byte ACK and server pacing

```mermaid
flowchart TB
    A["Pump one client when no live chunk is waiting<br/>client_coordinator_actor.rs:698-720,767-789"] --> B["Read analytics and node types before transferring the buffer<br/>websocket/binaryProtocol.ts:197-204"]
    B --> C{"Position update applied?<br/>websocket/binaryProtocol.ts:212-229"}
    C -->|failure| N["No ACK, timeout permits another pump"]
    N --> A
    C -->|V3| V["No sequence to acknowledge"]
    C -->|V5| D["Prefix 0x34 to the payload. No general framing header<br/>BinaryWebSocketProtocol.ts:10-21"]
    D --> E["Little-endian sequence u64, node count u32, timestamp u64<br/>backpressure.ts:12-33"]
    E --> F["Send on open socket<br/>websocket/binaryProtocol.ts:46-63"]
    F --> G["Acknowledge by client and sequence<br/>client_coordinator_actor.rs:783-794"]
    G --> A
```

## VC-32.11 Agent action frames during topology uncertainty

```mermaid
flowchart TB
    A["0x23, u16 count, length-prefixed events<br/>websocket/binaryProtocol.ts:235-243"] --> B["Separate work from lifecycle keepalives<br/>agentActionDispatch.ts:67-80"]
    B --> C{"Graph in doubt?"}
    C -->|no| D["Display work, send all actions to registry"]
    C -->|yes| E["Registry gets target zero. Hold bounded work and last live targets<br/>agentActionDispatch.ts:38-46,73-77"]
    E --> F{"Doubt changes<br/>agentActionDispatch.ts:48-65"}
    F -->|new generation| G["Drop held actions"]
    F -->|settled| H["Replay work by receipt time, restore targets"]
```

## VC-32.15 Control events and settings ownership

```mermaid
flowchart TB
    A["Text message<br/>textMessageHandler.ts:34-123"] --> B["Connection and graph loading state, errors and layout write refusals"]
    A --> C["Filter success names topology and reports counts, failure triggers recovery"]
    A --> D["Initial graph, memory flash or graphUpdated signal"]
    A --> E{"Settings update<br/>textMessageHandler.ts:130-167"}
    E -->|shared filter| F["Offer peer filter for user acceptance"]
    E -->|category refresh| G["Refetch category<br/>textMessageHandler.ts:169-192"]
    C --> H["Filter response expectation and per-socket reset<br/>filterSync.ts:33-60"]
```

## VC-32.16 Pod notifications use a separate shared manager

```mermaid
flowchart TB
    A["Bind open, close, protocol, error and publication events<br/>solidWebSocket.ts:32-63"] --> B{"Manager already connected?<br/>solidWebSocket.ts:71-82"}
    B -->|yes| M["Mirror existing socket into the store"]
    B -->|no| C["Ask shared manager to connect"]
    S["Resource URL and callback<br/>solidWebSocket.ts:107-128"] --> R["Register with manager and local subscription set"]
    R --> U["Returned disposer removes both registrations<br/>solidWebSocket.ts:124-141"]
    X["Explicit disconnect<br/>solidWebSocket.ts:84-101"] --> Y["Disconnect manager and update store"]
```
