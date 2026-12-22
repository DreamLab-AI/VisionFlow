---
id: FLOW-09
title: LAN federation delivery and hardware telemetry
area: stratum
governing: [../stratum/docs/design/ADR.md, ../stratum/docs/evidence/step-4/step-4a-lan-federation-trial.md]
adrs: [D07, D14]
sources:
  - ../stratum/crates/stratum-controller/src/api/federation.rs
  - ../stratum/crates/stratum-controller/src/federation.rs
  - ../stratum/crates/stratum-federation/src/client.rs
  - ../stratum/crates/stratum-federation/src/tls.rs
  - ../stratum/crates/stratum-signer/src/custody.rs
  - ../stratum/crates/stratum-store/src/federation.rs
  - ../stratum/crates/stratum-store/src/schema.rs
  - ../stratum/crates/stratum-node-core/src/federation.rs
  - ../stratum/crates/stratum-node-config/src/config.rs
  - ../stratum/crates/stratum-telemetry/src/main.rs
  - ../stratum/crates/stratum-telemetry/src/bridge.rs
  - ../stratum/crates/stratum-telemetry/src/demand.rs
  - ../stratum/crates/stratum-telemetry/src/node.rs
  - ../stratum/crates/stratum-telemetry/src/wire.rs
  - ../stratum/crates/stratum-telemetry/src/files.rs
  - ../stratum/crates/stratum-telemetry/src/probe.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/deploy/host/stratum-telemetry.service
  - ../stratum/deploy/workspace/sessions.toml
  - ../stratum/deploy/README.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/federation/01-relay-transport-and-tls.md` (FD-01), `docs/diagrams/federation/02-federation-in-the-node.md` (FD-02) and `docs/diagrams/federation/04-federated-telemetry.md` (FD-04)."
---

## For developers

Federation here means node to node over a trusted peer's relay. A message is wrapped in the signer (rumor, seal, gift wrap), queued in the sender's SQLite outbox, published by a background worker over TLS 1.3 and acknowledged by the relay. The receiving node subscribes to its own wraps on each peer relay, unwraps in its signer, checks the peer, direction and kind live, and commits to its inbox, deduplicating on `(sender, recipient, rumor_id)`. Relay acceptance (`relay_ok`) and receiver persistence are separate facts (`crates/stratum-controller/src/federation.rs:237-253`, `crates/stratum-store/src/federation.rs:810-868`). Memory requests and answers of Step 4e ride the same transport and are covered by FLOW-11, not here.

The hardware telemetry of the Federation tab is an ordinary client of that transport. The `stratum-telemetry` daemon (which replaced the `stratum-telemetry-sync` timer and script, `deploy/host/stratum-telemetry.service:1-3`) calls the local `stratum` CLI with the operator key to send and to list messages (`crates/stratum-telemetry/src/node.rs:92-101`), and files what it receives under a directory that workspaces mount read-only (`crates/stratum-runner/src/profile.rs:584-590`).

## For the business

An operator can exchange messages with trusted peers on the LAN, and every message is end to end private to the two nodes: the relay only ever holds a wrapped event addressed to the recipient node. A federated host can also show its hardware readings in a workspace's Federation tab. Nothing is sent for that purpose while nobody is looking at the tab, so an idle estate generates no telemetry traffic beyond a once-a-minute read of the local node's own message list (`crates/stratum-telemetry/src/bridge.rs:36`). Telemetry shares the message list and the seven-day retention with ordinary messages, which is why a busy telemetry link can crowd older human messages out of the newest-first listing (see the Tension under FLOW-09.2).

## FLOW-09.1 Relay receipt and inbox commit

```mermaid
sequenceDiagram
    participant A as Sending controller
    participant K as Sending signer
    participant R as LAN relay
    participant B as Receiving controller
    participant S as Receiving signer
    A->>A: Admin route checks egress flag and peer trust (crates/stratum-controller/src/api/federation.rs:249-269)
    A->>K: Wrap for the peer as rumor, seal, gift wrap (crates/stratum-signer/src/custody.rs:1024-1076)
    A->>A: Queue the signed wrap in the outbox (crates/stratum-store/src/federation.rs:567-613)
    A->>R: Publish the due wrap over TLS 1.3 (crates/stratum-controller/src/federation.rs:234-236)
    R-->>A: NIP-20 OK, true marks published, else retry (crates/stratum-federation/src/client.rs:191-203)
    R-->>B: Subscription event, kind 1059 addressed to this node (crates/stratum-federation/src/client.rs:249-273)
    B->>B: Refuse a wrap older than the replay window (crates/stratum-controller/src/federation.rs:412-418)
    B->>S: Unwrap and verify seal and rumor (crates/stratum-signer/src/custody.rs:1094-1140)
    B->>B: Re-check peer, direction, kind then commit or deduplicate (crates/stratum-store/src/federation.rs:810-868)
```

**What it shows.** Relay acceptance and receiver persistence are separate events. The sender sets `relay_ok` only when the relay answers `OK true` to the exact event id (`crates/stratum-federation/src/client.rs:191-203`), and learns nothing about whether the peer later committed it. The receiver commits only after its own signer has opened and verified the wrap, and only for a sender that is trusted, allowed inbound and allowed that kind at that moment (`crates/stratum-store/src/federation.rs:816-823`). The TLS client is TLS 1.3 only with `X25519MLKEM768` first in its key-exchange list (`crates/stratum-federation/src/tls.rs:63-102`).

**Why it is this way.** The outbox retries relay failures with a doubling delay capped at 30 seconds (`crates/stratum-controller/src/federation.rs:184-187`), and the receiver deduplicates by rumor identity, which is stable across re-wrapping where the outer event id is not (`crates/stratum-store/src/federation.rs:852-868`, `docs/design/ADR.md:13`). The route measures content as escaped in the rumor, at most 4096 bytes, so the receiving signer can still open the wrap (`crates/stratum-controller/src/api/federation.rs:243-248`, `crates/stratum-node-core/src/federation.rs:62-64`).

**Invariant:** Nothing is queued unless the peer is trusted, allows outbound and allows the kind, checked in the route and again inside the queueing transaction (`crates/stratum-controller/src/api/federation.rs:262-269`, `crates/stratum-store/src/federation.rs:586-591`).

**Invariant:** The outer wrap is signed by a fresh ephemeral key and the seal by the node key, so the relay never sees the sender identity and the receiver takes the sender from the verified seal, not from the wrap (`crates/stratum-signer/src/custody.rs:1067-1078`, `crates/stratum-signer/src/custody.rs:1131-1139`).

**Invariant:** A wrap not addressed to this node's own key by its `p` tag is refused by the signer (`crates/stratum-signer/src/custody.rs:1103-1110`).

**Invariant:** A wrap whose stamp is older than six days is refused before it is unwrapped, so a message already pruned after seven days cannot return as new on a relay replay (`crates/stratum-controller/src/federation.rs:36-39`, `crates/stratum-controller/src/federation.rs:71-73`).

**Tension:** A node that was offline for longer than the replay window loses what peers sent it in that time, by design of the six-day window (`crates/stratum-controller/src/federation.rs:12-14`).

**Open:** Egress disabled stops the outbox worker (`crates/stratum-controller/src/federation.rs:211-215`), but the inbound subscription and `receive` carry no such check (`crates/stratum-controller/src/federation.rs:51-63`, `crates/stratum-controller/src/federation.rs:411-431`), so a node with `federation.egress_enabled = false` still connects to peer relays and commits what arrives. ADR D08 speaks of egress on restore (`docs/design/ADR.md:14`) without saying whether inbound is meant to be covered.

**Drift:** ADR D07 says the local recipient is verified before an inbox item is committed and a tenant recipient is delivered under that tenant's grant (`docs/design/ADR.md:13`). The inbound path parses the `recipient_member` tag into the row without checking that the DID is a local member (`crates/stratum-controller/src/federation.rs:439-453`).

**Drift:** ADR D07 says peer policy is kept in `stratum.toml` (`docs/design/ADR.md:13`). Peers live in a SQLite table changed through the administrator routes (`crates/stratum-controller/src/api/federation.rs:40-48`, `crates/stratum-store/src/federation.rs:500-502`), and the only federation key in the configuration schema is `federation.egress_enabled` (`crates/stratum-node-config/src/config.rs:127`).

## FLOW-09.2 Project telemetry into the workspace

```mermaid
flowchart TB
    Probe["Local probe, systemscape --probe --record<br/>crates/stratum-telemetry/src/probe.rs:84-99"]
    Watch["Viewer opens a frame file under the mount<br/>crates/stratum-telemetry/src/demand.rs:27"]
    Want["Watching host sends each peer a want<br/>crates/stratum-telemetry/src/bridge.rs:176-183"]
    Serve["A peer with a fresh want sends frames<br/>crates/stratum-telemetry/src/bridge.rs:385-419"]
    Hist["A new want is also answered with recorded slots<br/>crates/stratum-telemetry/src/bridge.rs:350-382"]
    Send["Send through the local stratum CLI<br/>crates/stratum-telemetry/src/node.rs:92-96"]
    Poll["List messages, keep each trusted peer's frame<br/>crates/stratum-telemetry/src/bridge.rs:276-293"]
    Write["Rename a dot-named temporary into place<br/>crates/stratum-telemetry/src/files.rs:32-53"]
    Mount["Directory mounted read-only at /run/telemetry<br/>crates/stratum-runner/src/profile.rs:584-590"]
    Tab["Federation tab reads the frame files<br/>deploy/workspace/sessions.toml:65"]
    Probe --> Serve
    Mount --> Tab
    Tab --> Watch
    Watch --> Want
    Want --> Send
    Serve --> Send
    Hist --> Send
    Send --> Poll
    Poll --> Write
    Write --> Mount
```

**What it shows.** The only demand signal is a read of a frame file. Both the `Watch` and `Write` ends are the same host directory: the daemon writes it, the runner mounts it read-only into workspaces, and an inotify watch on the host directory sees opens made through any mount of it (`crates/stratum-telemetry/src/demand.rs:1-7`). A watching host asks every peer for telemetry every two minutes. A peer whose newest want is under 330 seconds old sends a frame every 150 seconds, and answers a want it has not seen before with the recorded 150 second slots the watcher lacks, at most two hours of them (`crates/stratum-telemetry/src/bridge.rs:27-45`).

**Why it is this way.** Sending only on demand keeps an idle estate quiet, and the want carries the newest slot the watcher already holds so catch-up costs about three messages (`deploy/README.md:665-675`). The daemon never opens a target file itself and writes by renaming a temporary, so any open of a frame file is a viewer and a reader never sees half a file (`crates/stratum-telemetry/src/files.rs:1-10`). File names come from the peer name configured for the verified sender DID and never from message content (`crates/stratum-telemetry/src/bridge.rs:290-299`). The message formats are three prefixes, `STRATUM_TELEMETRY:`, `STRATUM_TELEMETRY_WANT:` and `STRATUM_TELEMETRY_HISTORY:`, each followed by the sender name and a version-1 JSON body (`crates/stratum-telemetry/src/wire.rs:24-28`, `crates/stratum-telemetry/src/wire.rs:49-73`).

**Invariant:** Only messages whose verified sender DID equals a configured peer are read at all; any other sender is skipped (`crates/stratum-telemetry/src/bridge.rs:289-292`).

**Invariant:** A frame is sent only if the probe's newest frame is under 30 seconds old, so a stalled probe is never reported as live (`crates/stratum-telemetry/src/bridge.rs:41`, `crates/stratum-telemetry/src/bridge.rs:406`).

**Invariant:** A history file keeps at most 24 hours of slots and merges by slot start, so replays are idempotent (`crates/stratum-telemetry/src/bridge.rs:45`, `crates/stratum-telemetry/src/files.rs:87-99`).

**Tension:** Telemetry is carried as ordinary federation messages, one frame per 150 seconds per watching peer, and the administrator listing returns only the newest 1024 rows per direction (`crates/stratum-telemetry/src/bridge.rs:39`, `crates/stratum-controller/src/api/federation.rs:319-320`). An older human message therefore leaves the newest-first listing within a day or two of continuous watching, though the row stays until the seven-day prune (`crates/stratum-controller/src/federation.rs:35-36`).

**Tension:** The daemon sends and lists through the `stratum` CLI signing with the full administrator key file, so the service account that runs it holds administrator authority over the node, not a telemetry-only credential (`crates/stratum-telemetry/src/node.rs:33-45`, `crates/stratum-telemetry/src/main.rs:50-52`).

**Tension:** A peer's frame is written verbatim into a directory mounted read-only into every workspace on the node once it passes a version-1 JSON object check, with no check of its fields (`crates/stratum-telemetry/src/wire.rs:55-61`, `crates/stratum-telemetry/src/bridge.rs:293-308`). The README advises a multi-tenant node to leave the mount unset (`deploy/README.md:687`).

**Debt:** The earlier shell timer is gone from the tree, but a comment in the daemon and the unit file still name it (`crates/stratum-telemetry/src/main.rs:4-6`, `deploy/host/stratum-telemetry.service:3`), and an older systemscape keeps frames flowing whether or not the tab is on screen (`deploy/README.md:689`).

## FLOW-09.3 The telemetry daemon's demand states

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Watching: viewer read a frame file
    Watching --> Watching: viewer read again within 60 s
    Watching --> Idle: no read for 60 s
    Idle --> Serving: peer want received under 330 s ago
    Watching --> Serving: peer want received under 330 s ago
    Serving --> Idle: peer want older than 330 s
    Idle: Idle, read message list every 60 s
    Watching: Watching, want to each peer every 120 s, list every 20 s
    Serving: Serving, frame every 150 s per wanting peer, list every 20 s
```

**What it shows.** Watching and serving are independent conditions, and the diagram shows each as a state the daemon can be in on its own. The daemon is in the Watching state while a viewer read happened within `DEMAND_GRACE`, and serves a given peer while that peer's newest want is under `WANT_TTL_SECS` old. The `step` method evaluates both on every tick and chooses a one-minute or a twenty-second list poll from them (`crates/stratum-telemetry/src/bridge.rs:127-142`, `crates/stratum-telemetry/src/bridge.rs:184-188`).

**Why it is this way.** The 330 second want lifetime is two repeats of the 120 second want and a little more, so one lost want does not interrupt frames (`crates/stratum-telemetry/src/bridge.rs:30-32`). A fresh directory gets one frame at start-up, because a view with no file to read would never signal that it is watching (`crates/stratum-telemetry/src/bridge.rs:171-175`). The probe runs all the time when recording is on and otherwise only while a frame is needed (`crates/stratum-telemetry/src/bridge.rs:143-149`).

**Invariant:** The daemon's own writes never count as demand, because every write is a rename of a dot-named temporary and the demand filter ignores dot-named files and history files (`crates/stratum-telemetry/src/files.rs:38-53`, `crates/stratum-telemetry/src/demand.rs:59-65`).

**Open:** Demand is a read of any non-dot `.json` file in the directory, so any process mounting the directory, not only the Federation tab, keeps the host asking its peers for frames (`crates/stratum-telemetry/src/demand.rs:45-46`).

## FLOW-09.4 Outbox row states

```mermaid
stateDiagram-v2
    [*] --> Queued: admin route queues the signed wrap
    Queued --> Queued: relay refused or unreachable, next try after backoff
    Queued --> Published: relay answered OK true
    Published --> [*]: pruned after seven days
    Failed --> [*]: pruned after seven days
```

**What it shows.** An outbox row is `queued`, `published` or `failed` (`crates/stratum-store/src/schema.rs:430-436`). Queued rows are retried whenever the peer is still trusted and allows outbound, and a retry only updates the attempt count, last error and next try (`crates/stratum-store/src/federation.rs:683-701`, `crates/stratum-store/src/federation.rs:762-775`). Only a relay `OK true` moves a row to published (`crates/stratum-store/src/federation.rs:719-731`). The diagram draws `Failed` with no inbound arrow because nothing in the store writes it.

**Why it is this way.** The prune deletes published and failed outbox rows, and every inbox row, past the seven-day retention in batches of 500 each under a short hold of the core lock (`crates/stratum-store/src/federation.rs:957-985`, `crates/stratum-controller/src/federation.rs:90-117`).

**Drift:** `OutboxState::Failed` is documented as permanently failed or peer withdrawn before delivery (`crates/stratum-node-core/src/federation.rs:163-164`), but no code sets it. A withdrawn peer's queued rows stay `queued` and never become due (`crates/stratum-store/src/federation.rs:696-699`).

**Debt:** A queued row has no attempt cap, so a peer relay that never accepts is retried every 30 seconds for as long as the peer stays trusted, and a queued row for a withdrawn peer is never pruned because the prune takes only published and failed rows (`crates/stratum-controller/src/federation.rs:34`, `crates/stratum-store/src/federation.rs:975-979`).

**Invariant:** Withdrawing a peer revokes every live memory grant naming it in the same transaction (`crates/stratum-store/src/federation.rs:540-551`); grants are FLOW-11.
