---
id: VC-43
title: Codescape presence admission, replacement and queue loss
area: visionclaw
governing:
  - ../project/codescape/docs/BASELINE-codescape.md
  - ../project/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md
adrs: [ADR-2143, ADR-2159]
sources:
  - ../project/codescape/docs/BASELINE-codescape.md
  - ../project/codescape/crates/codescape-server/src/auth.rs
  - ../project/codescape/crates/codescape-server/src/proxy.rs
  - ../project/codescape/crates/codescape-server/src/origin.rs
  - ../project/codescape/crates/codescape-server/src/routes/ws.rs
  - ../project/codescape/crates/codescape-server/src/routes/presence.rs
  - ../project/codescape/crates/codescape-server/src/xr_presence.rs
  - ../project/xr-client/rust/src/presence.rs
  - ../project/xr-client/scripts/graph_scene.gd
verified_commit: {codescape: a9c407af4fc556b8b054be8858601ed3bdf37ff7, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

Consumer scope checked on 23 November 2026: VisionClaw main `4900ec60bc1ba9075343fe848c62e64434126c7e` still pins Codescape gitlink `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`. This topic retains that producer revision; the standalone Codescape area describes newer source. No deployment was requalified by this pin check. Re-checked on 20 December 2026: `git ls-tree` at VisionClaw local `main` `a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301` (not yet on the remote) still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`; only the VisionClaw key moved. Re-verified on 21 December 2026 against standalone Codescape `origin/main` `a9c407af4fc556b8b054be8858601ed3bdf37ff7`: the `codescape` key now names that tip, while the VisionClaw gitlink at `3105227a63aa4f6ce8226af5844e504ad4e14bb1` still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`. VC-43.2 and VC-43.3 record the pin's behaviour and are frozen at it; VC-43.4 and VC-43.5 record the tip, where the standalone repair (`d2c3c3b`) has landed.

The Codescape hub relays poses and roster events. The [production-library probes](../../estate-review/2026-10-31-codescape-presence-and-xr.md) expose stale membership and queue-loss boundaries; they do not measure a live socket race.

## For the business

An avatar label is not authenticated identity here. Reconnects and slow readers can also leave a consumer with an inconsistent roster. The default XR scene uses VisionClaw presence, not this endpoint (`graph_scene.gd:2952,2956`).

## VC-43.1 Admission has an origin filter but no identity verifier

```mermaid
flowchart TD
    CFG{"require_auth?<br/>auth.rs:137"} -->|true| STOP["Refuse startup<br/>auth.rs:138"]
    CFG -->|false| OPEN["Open mode returns no pubkey<br/>auth.rs:124,127,142"]
    OPEN --> WS["Common open: verifier, origin, repo and connection slot<br/>routes/ws.rs:192"]
    PEER["Forwarded host only when proxy trust applies<br/>disabled by default, optional peer restriction<br/>proxy.rs:267,283"] --> WS
    WS --> CH["Challenge then auth envelope within 10 seconds<br/>routes/presence.rs:34,120,130"]
    CH --> LABEL["Signature ignored, DID resolved as label<br/>routes/presence.rs:98,136"]
    LABEL --> ROOM["Join hub and send initial roster<br/>routes/presence.rs:150,155"]
    ROOM --> POSE["Decode finite pose and rate-limit before relay<br/>routes/presence.rs:175,178,181"]
```

**What it shows.** Origin filtering and proxy trust do not establish a signed principal. Missing Origin is allowed for native clients (`origin.rs:127`); the audit confirms required-auth startup refusal and the separate ingest-token guard. **Why it is this way.** ADR-2143 A4 deliberately permits open dev-LAN access pending P6. This is a documented deployment boundary, not a newly discovered signature bypass.

## VC-43.2 Replacement changes the roster before the old handle loses relay ability
> **Superseded** by VC-43.4 at a9c407af4 (frozen at 3105227a6).

```mermaid
sequenceDiagram
    participant OLD as Old Membership<br/>xr_presence.rs L649@e3b76f6
    participant HUB as PresenceHub.join<br/>xr_presence.rs L552@e3b76f6
    participant NEW as Replacement Membership<br/>xr_presence.rs L615@e3b76f6
    participant OBS as Existing observer<br/>xr_presence.rs L523@e3b76f6
    HUB->>HUB: Remove entry with the same avatar (L565)
    HUB-->>OLD: try_send Close, failure ignored (L568)
    HUB-->>OBS: AvatarLeft then AvatarJoined (L569,602)
    HUB->>NEW: Allocate a different local_id and store new entry (L581,604)
    OLD->>HUB: relay checks held room and avatar only (L668)
    HUB-->>OBS: Pose carries removed local_id (L673,677)
    HUB-->>NEW: Same stale pose reaches replacement (L677)
    Note over OLD,HUB: Drop removes only the old local_id<br/>Replacement stays (L638,683)
```

**What it shows.** The probe relays from the old handle after replacement and observes the removed local id at both recipients. **Why it is this way.** `relay` does not check whether its local id remains in the room. The socket loop eventually consumes Close or channel termination (`routes/presence.rs:198`); the audit does not claim permanent survival of a replaced socket.

**Tension:** The replacement contract promises closure (`xr_presence.rs L550@e3b76f6`), but roster removal does not revoke relay authority (`xr_presence.rs L668@e3b76f6`).

## VC-43.3 One bounded queue drops both replaceable poses and roster transitions
> **Superseded** by VC-43.5 at a9c407af4 (frozen at 3105227a6).

```mermaid
flowchart TD
    FILL["64 pose messages fill observer queue<br/>xr_presence.rs L71,603@e3b76f6"] --> SEND["send_all uses try_send for every message kind<br/>xr_presence.rs L521,524@e3b76f6"]
    JOIN["New join announces AvatarJoined<br/>xr_presence.rs L594,602@e3b76f6"] --> SEND
    LEAVE["Leave announces AvatarLeft<br/>xr_presence.rs L640@e3b76f6"] --> SEND
    SEND --> FULL["Full queue loses announcement<br/>only successful sends counted<br/>xr_presence.rs L524@e3b76f6"]
    FULL --> DRAIN["Observer drains queued poses<br/>route forwards queued bytes<br/>routes/presence.rs:198,200"]
    DRAIN --> LATER["New member pose carries local id<br/>xr_presence.rs L673@e3b76f6"]
    LATER --> MAP["Client maps id from Joined or AvatarJoined<br/>xr-client/rust/src/presence.rs:591,599"]
    MAP --> MISS["Missing mapping falls back to decimal local id<br/>xr-client/rust/src/presence.rs:633,636"]
```

**What it shows.** The probe fills a queue using poses admitted by the real rate limiter over synthetic time, loses a join announcement, then receives that member's pose. Leave and replacement-Close loss are also reproduced. **Why it is this way.** The queue has no separate reliable roster channel or resynchronisation path. The XR client's numeric-id fallback is source evidence; no headset rendering outcome was tested.

**Drift:** The baseline says presence carries no avatars (`../project/codescape/docs/BASELINE-codescape.md:120`), although the current hub forwards them (`xr_presence.rs L668@e3b76f6`).

**Tension (risk):** Both defects are fixed only upstream: standalone Codescape `d2c3c3b` adds a cancel fence and a separate control queue for roster messages, but VisionClaw `a33927b16` still pins `e3b76f6`, where `relay` checks only room and avatar (`xr_presence.rs L668@e3b76f6`) and `send_all` uses one `try_send` queue (`xr_presence.rs L524@e3b76f6`).

## VC-43.4 Replacement fences the old handle and cancels its socket

```mermaid
sequenceDiagram
    participant OLD as Old Membership<br/>xr_presence.rs:720
    participant HUB as PresenceHub.join<br/>xr_presence.rs:613
    participant NEW as Replacement Membership<br/>xr_presence.rs:681
    participant OBS as Existing observer<br/>xr_presence.rs:526
    HUB->>HUB: Remove entry with the same avatar (:625,626)
    HUB-->>OLD: Close on the control queue, then cancel signal (:627,630)
    HUB-->>OBS: AvatarLeft on the control queue (:631)
    HUB->>NEW: Allocate a different local_id and store new entry (:639,668)
    OLD->>HUB: relay finds its local_id absent and reaches no one (:746,750)
    Note over OLD,HUB: Drop leaves by local_id, a no-op once replaced (:709)<br/>Replacement stays (:756)
```

**What it shows.** At `a9c407af4` `relay` forwards only while the sender's local id is still a member of the room, so the replaced handle reaches nobody; the test asserts zero recipients (`xr_presence.rs:1013`). The old inbox is told to close on both the control queue and the cancel signal, which `MemberInbox::recv` reads first (`xr_presence.rs:532,540`). **Why it is this way.** The repair `d2c3c3b` fences by membership rather than by room and avatar alone, which closes the defect VC-43.2 recorded.

**Open:** The fence stops relay by the stale handle; it does not make the signature check real. Admission still treats the claimed DID as a label (VC-43.1), and the pin VisionClaw consumes still has the VC-43.2 behaviour.

## VC-43.5 Roster transitions have a separate queue and overflow closes the peer

```mermaid
flowchart TD
    FILL["Poses go to the pose queue of 64<br/>xr_presence.rs:73,577,665"] --> SEND["send_all routes by message kind<br/>xr_presence.rs:576,578"]
    JOIN["New join announces AvatarJoined<br/>xr_presence.rs:664"] --> SEND
    LEAVE["Leave announces AvatarLeft<br/>xr_presence.rs:711"] --> SEND
    SEND -->|"binary pose, lossy"| POSEQ["try_send drops when full<br/>xr_presence.rs:577"]
    SEND -->|"text and close, reliable"| CTRL["Control queue of 2 x 64 members<br/>xr_presence.rs:666,578"]
    CTRL -->|full| CANCEL["Set cancel signal for that peer<br/>xr_presence.rs:580,581"]
    CANCEL --> CLOSE["Inbox yields Close roster overflow, reconnect<br/>xr_presence.rs:532,534,553"]
    CTRL --> DRAIN["Inbox reads control before poses<br/>xr_presence.rs:538,541,557<br/>routes/presence.rs:198"]
    POSEQ --> DRAIN
    CLOSE --> FRESH["Reconnect gets a fresh roster in Joined<br/>xr_presence.rs:676,679"]
```

**What it shows.** A pose flood can no longer displace a join, leave or replacement Close: the test fills the pose queue and still receives AvatarLeft first (`xr_presence.rs:1025`), and control overflow ends the session instead of leaving a silent hole (`xr_presence.rs:1082`). **Why it is this way.** The module header states the bounds and the close-on-saturation rule (`xr_presence.rs:24,28`), so the client never keeps an inconsistent roster, and its numeric-id fallback (`xr-client/rust/src/presence.rs:633,636`) is reached only after a reconnect has failed to deliver the join.

**Drift:** The baseline records the repair at its head (`../project/codescape/docs/BASELINE-codescape.md:3`) but still says `/ws/presence` carries no avatars between clients (`../project/codescape/docs/BASELINE-codescape.md:120`), although the hub forwards them (`xr_presence.rs:744,748`).
