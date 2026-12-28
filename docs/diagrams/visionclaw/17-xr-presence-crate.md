---
id: VC-17
title: XR presence crate and co-presence
area: visionclaw
governing:
  - ../project/docs/PROTOCOL-registry.md
  - ../project/docs/XR-client.md
adrs: [ADR-2019, ADR-2020, ADR-2237, ADR-2260, ADR-2264]
sources:
  - ../project/docs/XR-client.md
  - ../project/crates/visionclaw-xr-presence/src/lib.rs
  - ../project/crates/visionclaw-xr-presence/src/wire.rs
  - ../project/crates/visionclaw-xr-presence/src/agent_presence.rs
  - ../project/crates/visionclaw-xr-presence/src/validate.rs
  - ../project/src/handlers/presence_handler.rs
  - ../project/src/actors/presence_actor.rs
  - ../project/src/main.rs
verified_commit: {visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201}
aliases:
  VC-17.1: VC-49.1
---

## For developers

A session owns authentication and ingress limits. One actor per room owns pose history, peer delivery and membership events. See VC-49.1 and VC-49.3 for admission.

## For the business

A slow headset can miss intermediate poses while everyone else keeps moving. Participants still learn when people enter and leave.

## VC-17.2 From a headset pose to a bounded 0x43 stream

```mermaid
sequenceDiagram
    participant H as Headset
    participant S as PresenceSession<br/>presence_handler.rs:476-502
    participant R as PresenceActor<br/>presence_actor.rs:1051-1110
    participant P as Peer session
    H->>S: Binary pose
    alt Not joined or over rate limit
        S-->>H: Close the connection
    else Admitted
        S->>R: IngestPose with session and avatar
        R->>R: Check current member, decode, compare avatar and room hash, run validators
        alt Decode or identity violations
            R-->>S: Reject or kick on repeated violations
        else Accepted
            R->>R: Replace newest pose for that avatar
        end
    end
    loop Room timer at 30 Hz · presence_actor.rs:51-66
        R->>R: Skip peers with six unanswered frames · presence_actor.rs:696-730
        R->>P: Try sending newest changes excluding the recipient
        P-->>R: PosesDelivered frees capacity · presence_actor.rs:1112-1124
    end
    Note over R,P: Join and leave announcements continue while pose delivery is behind · presence_actor.rs:9-17
```

## VC-17.3 Agent co-presence deltas travel independently on 0x44

```mermaid
flowchart TB
    Msg["IngestAgentPresence<br/>presence_actor.rs:1126-1131"] --> Joined{"Avatar subscribed?"}
    Joined -->|no| Deny["PermissionDenied"]
    Joined -->|yes| Valid{"Valid node correlation?<br/>presence_actor.rs:564-584"}
    Valid -->|no| Invalid["InvalidNodeCorrelation"]
    Valid -->|yes| Diff["First publication is full, then compare with previous state"]
    Diff --> Store["Store latest state even when unchanged<br/>presence_actor.rs:588-607"]
    Store -->|empty delta| Quiet["No broadcast"]
    Store -->|changed| Send["Encode 0x44 and exclude sender<br/>No pose flush · presence_actor.rs:611-626"]
```

## VC-17.6 Room lifecycle, desktops and participant visibility

```mermaid
flowchart LR
    Desk["JoinDesk · no avatar<br/>presence_actor.rs:973-999"] --> View["RoomView for desks and compatible headsets<br/>presence_actor.rs:19-21"]
    VR["JoinRoom · avatar and local wire ID<br/>presence_actor.rs:859-897"] --> View
    VR --> Pose["Pose channel · VC-17.2"]
    Timer["Refresh changed participant state every 200 ms<br/>presence_actor.rs:53-61"] --> Sight{"Node visible to recipient?"}
    Sight -->|yes · cache for one second| View
    Sight -->|no or two second timeout| Hide["Hide node"]
    Stop["Session stopping<br/>presence_handler.rs:643-660"] --> Leave["LeaveRoom or LeaveDesk<br/>presence_actor.rs:961-1011"]
    Sweeper["Room sweep every 100 ms<br/>presence_actor.rs:838-843"] --> Cleanup["Remove lost sessions"]
```
