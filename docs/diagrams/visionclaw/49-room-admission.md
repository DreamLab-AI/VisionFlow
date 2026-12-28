---
id: VC-49
title: XR room membership, signed entry and revocation
area: visionclaw
governing:
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/docs/IDENTIFIER-taxonomy.md
adrs: [ADR-2019, ADR-2157, ADR-2236, ADR-2264]
sources:
  - ../project/xr-client/rust/src/presence.rs
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/docs/IDENTIFIER-taxonomy.md
  - ../project/crates/visionclaw-xr-presence/src/types.rs
  - ../project/crates/visionclaw-xr-presence/src/room.rs
  - ../project/crates/visionclaw-xr-presence/src/ports/mod.rs
  - ../project/src/handlers/presence_handler.rs
  - ../project/src/actors/presence_actor.rs
  - ../project/src/services/room_admission.rs
  - ../project/tests/xr_room_admission.rs
verified_commit: {visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201}
aliases:
  VC-36.10: VC-49.1
  VC-49.2: VC-49.1
---

## For developers

The upgrade admits a connection. The challenge identifies the signer. The room policy decides whether that key can join and stay.

## For the business

Room members see names, keys and motion. The private list takes precedence even during demonstrations.

## VC-49.1 A signed room join uses the verified key

```mermaid
flowchart TB
    WS["/ws/presence · socket admission<br/>presence_handler.rs:743-750"] --> ID["RoomId parses a sha256-12 suffix<br/>types.rs:44-65"]
    Headset["Headset requires nip98 challenge<br/>Reject legacy or unknown sign-in · presence.rs:220-236"] --> Reply["Sign address, room and nonce<br/>Send event, room and avatar metadata · presence.rs:240-254"]
    Reply --> Event
    Room --> Joined["Joined roster, then 0x43 poses and text membership events<br/>presence.rs:5-16 · VC-17.2"]
    ID --> Event{"Challenged, within ten seconds and valid JSON with signed event?<br/>presence_handler.rs:274-317"}
    Event -->|no| Close
    Event -->|yes| Sign["Check the sign-in against server, room and nonce<br/>presence_handler.rs:321-333"]
    Sign -->|valid| Replay{"Already used?<br/>presence_handler.rs:335-350"}
    Replay -->|yes| Close["Reject"]
    Replay -->|no| Gate{"Admitted within five seconds?<br/>presence_handler.rs:205-212"}
    Gate -->|no or unavailable| Close
    Gate -->|yes| Join["JoinRoom with verified identity<br/>presence_handler.rs:356-390"]
    Join --> Room["Room checks duplicate membership<br/>room.rs:63-74"]
```

## VC-49.3 Entry policy and periodic checks

```mermaid
flowchart LR
    Policy{"Valid private room configuration?<br/>room_admission.rs:20-25"}
    Policy -->|no| Deny["Refuse all rooms"]
    Policy -->|yes| Private{"Private room?"}
    Private -->|yes| File["Require listed key in membership file<br/>room_admission.rs:8-12"]
    Private -->|no| Role["Require explicitly assigned role or demo override<br/>fallback role does not qualify · room_admission.rs:14-18"]
    File --> Check["Check again each second while joined<br/>presence_handler.rs:537-560"]
    Role --> Check
    Check -->|lost permission| Out["Remove member"]
    Check -->|source unreadable five times in a row| Out
    Check -->|admitted| Stay["Remain in room"]
```
