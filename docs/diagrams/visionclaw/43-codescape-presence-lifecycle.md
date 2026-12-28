---
id: VC-43
title: Codescape presence admission, replacement and queue loss
area: visionclaw
aliases:
  VC-43.3: VC-43.5
  VC-43.2: VC-43.4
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
verified_commit: {codescape: 9c4881087cc5d1cedc519ce9b43c02235f9fce94, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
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
    OPEN --> WS["Common open: verifier, origin, repo and connection slot<br/>routes/ws.rs:232"]
    PEER["Forwarded host only when proxy trust applies<br/>disabled by default, optional peer restriction<br/>proxy.rs:267,283"] --> WS
    WS --> CH["Challenge then auth envelope within 10 seconds<br/>routes/presence.rs:35 :110 :120"]
    CH --> LABEL["Signature ignored, DID resolved as label<br/>routes/presence.rs:89 :126"]
    LABEL --> ROOM["Join hub and send initial roster<br/>routes/presence.rs:140 :145"]
    ROOM --> POSE["Decode finite pose and rate-limit before relay<br/>routes/presence.rs:165 :168 :171"]
```

**What it shows.** Origin filtering and proxy trust do not establish a signed principal. Missing Origin is allowed for native clients (`origin.rs:127`); the audit confirms required-auth startup refusal and the separate ingest-token guard. **Why it is this way.** ADR-2143 A4 deliberately permits open dev-LAN access pending P6. This is a documented deployment boundary, not a newly discovered signature bypass.

## VC-43.4 Replacement fences the old handle and cancels its socket

```mermaid
sequenceDiagram
    participant OLD as Old Membership<br/>xr_presence.rs:702
    participant HUB as PresenceHub.join<br/>xr_presence.rs:595
    participant NEW as Replacement Membership<br/>xr_presence.rs:663
    participant OBS as Existing observer<br/>xr_presence.rs:508
    HUB->>HUB: Remove entry with the same avatar (:607 :608)
    HUB-->>OLD: Close on the control queue, then cancel signal (:609 :612)
    HUB-->>OBS: AvatarLeft on the control queue (:613)
    HUB->>NEW: Allocate a different local_id and store new entry (:621 :650)
    OLD->>HUB: relay finds its local_id absent and reaches no one (:728 :732)
    Note over OLD,HUB: Drop leaves by local_id, a no-op once replaced (:691)<br/>Replacement stays (:738)
```

**What it shows.** At `a9c407af4` `relay` forwards only while the sender's local id is still a member of the room, so the replaced handle reaches nobody; the test asserts zero recipients (`xr_presence.rs:1013`). The old inbox is told to close on both the control queue and the cancel signal, which `MemberInbox::recv` reads first (`xr_presence.rs:532,540`). **Why it is this way.** The repair `d2c3c3b` fences by membership rather than by room and avatar alone, which closes the defect VC-43.2 recorded.

**Open:** The fence stops relay by the stale handle; it does not make the signature check real. Admission still treats the claimed DID as a label (VC-43.1), and the pin VisionClaw consumes still has the VC-43.2 behaviour.

## VC-43.5 Roster transitions have a separate queue and overflow closes the peer

```mermaid
flowchart TD
    FILL["Poses go to the pose queue of 64<br/>xr_presence.rs:73 :559 :647"] --> SEND["send_all routes by message kind<br/>xr_presence.rs:558 :560"]
    JOIN["New join announces AvatarJoined<br/>xr_presence.rs:646"] --> SEND
    LEAVE["Leave announces AvatarLeft<br/>xr_presence.rs:693"] --> SEND
    SEND -->|"binary pose, lossy"| POSEQ["try_send drops when full<br/>xr_presence.rs:559"]
    SEND -->|"text and close, reliable"| CTRL["Control queue of 2 x 64 members<br/>xr_presence.rs:648 :560"]
    CTRL -->|full| CANCEL["Set cancel signal for that peer<br/>xr_presence.rs:562 :563"]
    CANCEL --> CLOSE["Inbox yields Close roster overflow, reconnect<br/>xr_presence.rs:514 :516 :535"]
    CTRL --> DRAIN["Inbox reads control before poses<br/>xr_presence.rs:520 :523 :539<br/>routes/presence.rs:188"]
    POSEQ --> DRAIN
    CLOSE --> FRESH["Reconnect gets a fresh roster in Joined<br/>xr_presence.rs:658 :661"]
```

**What it shows.** A pose flood can no longer displace a join, leave or replacement Close: the test fills the pose queue and still receives AvatarLeft first (`xr_presence.rs:1025`), and control overflow ends the session instead of leaving a silent hole (`xr_presence.rs:1082`). **Why it is this way.** The module header states the bounds and the close-on-saturation rule (`xr_presence.rs:24,28`), so the client never keeps an inconsistent roster, and its numeric-id fallback (`xr-client/rust/src/presence.rs:633,636`) is reached only after a reconnect has failed to deliver the join.

**Drift:** The baseline records the repair at its head (`../project/codescape/docs/BASELINE-codescape.md:3`) but still says `/ws/presence` carries no avatars between clients (`../project/codescape/docs/BASELINE-codescape.md:120`), although the hub forwards them (`xr_presence.rs:744,748`).
