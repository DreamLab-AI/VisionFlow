---
id: FLOW-08
title: Interactive workspace attachment and the default tmux session
area: stratum
governing: [../stratum/docs/workspace-defaults.md, ../stratum/docs/evidence/step-3/step-3b3-host-trial.md]
adrs: []
sources:
  - ../stratum/crates/stratum-node-cli/src/attach.rs
  - ../stratum/crates/stratum-controller/src/api/sessions.rs
  - ../stratum/crates/stratum-controller/src/api/workspace.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/api/members.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/work/slots.rs
  - ../stratum/crates/stratum-controller/src/work/enforce.rs
  - ../stratum/deploy/host/stratum-host.sh
  - ../stratum/crates/stratum-runner/src/server.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/slots/ops.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/deploy/workspace/sessions.toml
  - ../stratum/docs/workspace-defaults.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/workspace/01-workspace-anatomy-and-profile.md` (WS-01) and `docs/diagrams/workspace/03-the-session-plane.md` (WS-03)."
---

## For developers

`stratum attach` is two requests. A signed `POST /api/v1/sessions/attach` makes the member's slot and workspace worker ready and returns a single-use ticket. A signed `GET /api/v1/sessions/stream` carrying that ticket is upgraded to a WebSocket, which the controller bridges to the runner's `stratum-pty` stream (`crates/stratum-controller/src/api/sessions.rs:3-6`). The runner opens an exec PTY inside the long-lived worker and runs the attach script, which creates or re-joins the member's tmux session (`crates/stratum-runner/src/workspaces.rs:631-652`).

Every admission check is repeated after the ticket is consumed, and a suspension, removal or cancellation closes live streams through a broadcast the stream subscribes to before it consumes the ticket (`crates/stratum-controller/src/api/sessions.rs:426`). The panels below follow the path in order: the whole path (08.1), slot provisioning and return (08.2, 08.3), the ticket (08.4), the upgrade and bridge (08.5), the runner PTY (08.6), the tmux profile (08.7), refusals (08.8), suspension (08.9) and who holds what (08.10).

## For the business

A member opens a terminal on the node and finds the same running session each time: the work they left in a tmux window is still there after they disconnect, in a private, fixed-size workspace that belongs to them alone. The first attach gives them a standard layout of four monitoring views and four shell tabs (`crates/stratum-runner/src/workspaces.rs:643-646` names the launcher, `deploy/workspace/sessions.toml:76-90` the work tabs).

The operator controls the edge cases: a suspended member is refused and any open terminal is closed at once, a member cannot attach to another member's workspace, and returning a workspace's capacity to the pool needs a recorded wipe that the runner confirms.

## FLOW-08.1 From attach request to tmux

```mermaid
sequenceDiagram
    participant C as CLI
    participant N as Controller
    participant R as Runner
    participant T as Workspace tmux
    C->>N: POST attach with session name and size (crates/stratum-node-cli/src/attach.rs:706)
    N->>N: Require an active member and a valid session name (crates/stratum-controller/src/api/sessions.rs:276-284)
    N->>R: Ensure the member slot and worker (crates/stratum-controller/src/api/sessions.rs:306-309)
    R-->>N: Reuse the running worker or start one (crates/stratum-runner/src/workspaces.rs:387-411)
    N-->>C: Single-use ticket, valid 30 seconds (crates/stratum-controller/src/api/sessions.rs:320-346)
    C->>N: GET stream, Upgrade websocket, ticket header (crates/stratum-node-cli/src/attach.rs:409-421)
    N->>R: GET runner attach, Upgrade stratum-pty (crates/stratum-controller/src/api/sessions.rs:511-534)
    R->>T: Exec the attach script in the worker (crates/stratum-runner/src/workspaces.rs:653)
    T-->>C: New or existing tmux session over the bridge (crates/stratum-runner/src/workspaces.rs:661)
```

**What it shows.** A terminal attaches through a ticket and a runner-owned PTY. The CLI never talks to the runner, and the runner never sees the member's signature: the controller passes it the owner, generation, slot, session name and size as headers.

**Why it is this way.** Runner-owned creation keeps the resource profile and the slot mount under runner control (`crates/stratum-runner/src/profile.rs:453`), and the worker's PID 1 is an idle loop so the member's tmux server outlives a disconnect (`crates/stratum-runner/src/profile.rs:505`).

## FLOW-08.2 Provision and assign a fixed-size slot

```mermaid
flowchart TB
    Prepare["Host preallocates and formats an ext4 loop image<br/>deploy/host/stratum-host.sh:1292-1297"]
    Measure["Measure usable space, enlarge, refuse a sparse image<br/>deploy/host/stratum-host.sh:1302-1319"]
    Read["Controller reads the runner slot inventory once<br/>crates/stratum-controller/src/api/sessions.rs:175-181"]
    Reserve["Controller reserves a free candidate row for the member<br/>crates/stratum-controller/src/api/sessions.rs:239-242"]
    Check["Runner checks the slot is empty and big enough, then writes the marker<br/>crates/stratum-runner/src/slots/ops.rs:722-778"]
    Assign["Controller records the slot assigned and wakes jobs<br/>crates/stratum-controller/src/work/slots.rs:670-681"]
    Prepare --> Measure --> Read --> Reserve --> Check --> Assign
```

**What it shows.** The host supplies capacity in advance. At a member's first attach the controller picks a free slot and the runner proves it is empty, root and member directories included, and writes the slot marker naming that member and generation. Only then does the controller record the slot assigned.

**Why it is this way.** A preallocated image bounds a slot's capacity and the host script retries up to three times to reach the usable size (`deploy/host/stratum-host.sh:22`). The controller re-reads the row under its locks before recording the runner's answer, so a row that changed meanwhile is left alone (`crates/stratum-controller/src/work/slots.rs:651-664`). A slot the runner refuses for what it holds is quarantined and the next candidate is tried, up to sixteen times (`crates/stratum-controller/src/work/slots.rs:107`).

**Invariant:** the runner writes a marker only after the emptiness, daemon-view and size checks pass, and a refused reserve writes none (`crates/stratum-runner/src/slots/ops.rs:722-778`).

**Invariant:** an `assigned` row is trusted only when the runner's last reading shows the same marker, with no wipe begun and no problem (`crates/stratum-controller/src/work/slots.rs:536-549`).

## FLOW-08.3 Return a slot to the pool

```mermaid
sequenceDiagram
    participant O as Operator
    participant C as Controller
    participant R as Runner
    participant S as Store
    O->>C: Wipe a pending or quarantined slot (crates/stratum-controller/src/api/workspace.rs:543-546)
    C->>S: Record the wipe begun or replay the stored answer (crates/stratum-controller/src/api/workspace.rs:341-359)
    C->>R: Run the wipe with the expected marker (crates/stratum-controller/src/api/workspace.rs:392-394)
    R-->>C: Wipe result or refusal (crates/stratum-controller/src/api/workspace.rs:406)
    alt Wipe confirmed
        C->>S: Finish the wipe and free the slot (crates/stratum-controller/src/api/workspace.rs:407-420)
    else Runner refused for marker or filesystem
        C->>S: Quarantine the slot and clear its owner (crates/stratum-controller/src/api/workspace.rs:468-481)
    else Container still exists or entry blocked
        C-->>O: 409 and the slot is unchanged (crates/stratum-controller/src/api/workspace.rs:453-459)
    end
```

**What it shows.** Returning capacity to the pool needs a recorded wipe and the runner's confirmation. A mismatch between what the controller expects and what the runner finds moves the slot to quarantine rather than freeing it. A worker or container still holding the slot, or an entry the wipe cannot remove, leaves the slot as it was.

**Why it is this way.** A shutdown during the runner call keeps the begun state, so the same request finishes after restart (`crates/stratum-controller/src/api/workspace.rs:395-401`). No lock is held across the runner call because a wipe can take half an hour (`crates/stratum-controller/src/work/slots.rs:14-16`).

**Drift:** earlier text for this panel said a refused wipe is handled "without freeing the slot". The code now distinguishes three outcomes, and only a `workspace_mismatch` changes the store (`crates/stratum-controller/src/api/workspace.rs:437-439`).

## FLOW-08.4 The attach ticket

```mermaid
stateDiagram-v2
    [*] --> Minted: attach by an active member, workspace ensured
    Minted --> Consumed: stream by the same signer within 30 seconds
    Minted --> Expired: 30 seconds pass or a newer insert sweeps it
    Minted --> Revoked: owner suspended, removed or cancelled
    Minted --> Minted: stream by another member, ticket left untouched
    Consumed --> Streaming: member, generation and suspension still match
    Consumed --> Refused: member changed or slot no longer assigned
    Streaming --> [*]
    Refused --> [*]
    Expired --> [*]
    Revoked --> [*]
    note right of Minted
        in memory only, at most 256 held
        crates/stratum-controller/src/api/sessions.rs:51
        bound to owner, generation, suspension count, slot
        crates/stratum-controller/src/api/sessions.rs:322-331
    end note
    note right of Consumed
        removed under one lock, wrong owner not removed
        crates/stratum-controller/src/api/sessions.rs:112-122
    end note
```

**What it shows.** A ticket is a random 64-hex token held only in the controller's memory, tied to the member, their generation, their suspension count and the slot. It lives 30 seconds (`crates/stratum-controller/src/api/sessions.rs:49`), can be used once, and is checked again against the live member and slot row when it is spent (`crates/stratum-controller/src/api/sessions.rs:443-464`).

**Why it is this way.** The stream request is signed with the member's key as well, so a stolen ticket does not work for a different signer and does not burn the rightful ticket (`crates/stratum-controller/src/api/sessions.rs:117`). The CLI accepts only exactly 64 lowercase hex digits before it puts the ticket in a request head (`crates/stratum-node-cli/src/attach.rs:111-121`).

**Invariant:** `take` validates owner and expiry and removes the ticket in one critical section (`crates/stratum-controller/src/api/sessions.rs:112-122`).

**Invariant:** the suspension count is read before and after the worker is ensured, and a change refuses the attach (`crates/stratum-controller/src/api/sessions.rs:316-318`).

**Tension:** tickets are in memory only, so a controller restart voids every outstanding ticket. A ticket not yet spent at restart is gone, and the member must attach again (`crates/stratum-controller/src/api/sessions.rs:93-95`).

## FLOW-08.5 WebSocket upgrade and stream bridge

```mermaid
sequenceDiagram
    participant C as CLI
    participant N as Controller
    participant R as Runner
    C->>N: GET stream with NIP-98 header, Upgrade, key, ticket (crates/stratum-node-cli/src/attach.rs:409-421)
    N->>N: Verify signature, Upgrade, key, ticket header present (crates/stratum-controller/src/api/sessions.rs:409-422)
    N->>N: Subscribe to revocations, then consume the ticket (crates/stratum-controller/src/api/sessions.rs:426-441)
    N->>N: Recheck member state and slot assignment (crates/stratum-controller/src/api/sessions.rs:444-464)
    N->>R: Unix socket upgrade to stratum-pty with owner, slot, session, size (crates/stratum-controller/src/api/sessions.rs:502-534)
    R-->>N: 101 Switching Protocols (crates/stratum-runner/src/server.rs:323-330)
    N-->>C: 101 with Sec-WebSocket-Accept (crates/stratum-controller/src/api/sessions.rs:488-496)
    C->>N: Binary frames are keystrokes, text frames resize (crates/stratum-controller/src/api/sessions.rs:705-730)
    N->>R: PTY data and resize frames (crates/stratum-controller/src/api/sessions.rs:578-589)
    R-->>N: PTY output frames and EOF (crates/stratum-controller/src/api/sessions.rs:783-796)
    N-->>C: Binary frames, then Close (crates/stratum-controller/src/api/sessions.rs:784-793)
```

**What it shows.** The controller is a framing bridge. It accepts a WebSocket from the CLI and speaks a five-byte-header framed protocol to the runner over a Unix socket. It forwards data and resize, answers pings itself, and turns a runner EOF into a WebSocket Close.

**Why it is this way.** Buffers are capped on both sides, a client that oversteps closes the runner side with EOF (`crates/stratum-controller/src/api/sessions.rs:652-655`), and the CLI treats the end of a plain stream without a Close frame as a cut, not a normal end (`crates/stratum-node-cli/src/attach.rs:163-177`). Stream setup has one 30-second deadline however slowly the peer answers (`crates/stratum-node-cli/src/attach.rs:37`).

**Invariant:** the controller subscribes to revocations before it consumes the ticket, so a suspension cannot fall between the state check and the bridge loop (`crates/stratum-controller/src/api/sessions.rs:424-426`).

## FLOW-08.6 Runner PTY and the workspace worker

```mermaid
flowchart TB
    Route["GET runner attach, Upgrade stratum-pty required<br/>crates/stratum-runner/src/server.rs:292-299"]
    Headers["Parse owner, generation, slot, session, size<br/>crates/stratum-runner/src/server.rs:334-363"]
    Turn["Take the owner's turn, release any held worker<br/>crates/stratum-runner/src/workspaces.rs:587-588"]
    Slot["Check the slot marker names this owner and generation<br/>crates/stratum-runner/src/slots/ops.rs:522-525"]
    Worker["Find the worker, require ours, matching labels, running<br/>crates/stratum-runner/src/workspaces.rs:592-606"]
    Mounts["Compare the worker mounts with the current configuration<br/>crates/stratum-runner/src/workspaces.rs:614-630"]
    Exec["Exec the attach script as the job user in workspace<br/>crates/stratum-runner/src/workspaces.rs:631-653"]
    Relay["Relay PTY frames until either side closes<br/>crates/stratum-runner/src/workspaces.rs:661-724"]
    Route --> Headers --> Turn --> Slot --> Worker --> Mounts --> Exec --> Relay
```

**What it shows.** The runner reproves, at attach time, everything the controller checked at ticket time, from its own state: the marker on the slot, the worker's labels and running state, and the mounts. Only then does it open an exec PTY with `HOME`, `TERM` and `TMUX_TMPDIR` set, running the attach script or, on an image without it, plain `tmux new-session -A` (`crates/stratum-runner/src/workspaces.rs:634-648`).

**Why it is this way.** The worker is hardened and idle: read-only root, every capability dropped, no new privileges, no network, private IPC and cgroup namespaces and tmpfs only for `/tmp`, `/run/tmux` and the home directory (`crates/stratum-runner/src/profile.rs:508-511`). The member's tmux socket lives under `/run/tmux`, which is `noexec` (`crates/stratum-runner/src/profile.rs:488`).

**Invariant:** a worker whose mounts differ from the runner's configuration is never attached to. It is removed on the first attach that finds it, and one the daemon will not remove holds its owner out (`crates/stratum-runner/src/workspaces.rs:622-629`).

**Open:** the runner takes the owner, generation and slot from request headers, so whether anything beyond the socket's own access rules restricts who may send them was not traced here (`crates/stratum-runner/src/server.rs:378`).

## FLOW-08.7 The default tmux profile

```mermaid
flowchart TB
    Start["Attach script starts with the session name, default main<br/>deploy/workspace/stratum-workspace-attach.sh:32"]
    Auth["Link per-member auth directories under workspace<br/>deploy/workspace/stratum-workspace-attach.sh:64-87"]
    Bridges["Start egress and model gateway loopback bridges<br/>deploy/workspace/stratum-workspace-attach.sh:151-181"]
    Exists{"Session already exists in the member tmux server?"}
    Apply["Apply the declared tabs with stratum-sessions<br/>deploy/workspace/stratum-workspace-attach.sh:346-362"]
    Fallback["No tool or no session made, seed eight tabs imperatively<br/>deploy/workspace/stratum-workspace-attach.sh:370-419"]
    Attach["Replace the script with tmux attach-session<br/>deploy/workspace/stratum-workspace-attach.sh:421"]
    Start --> Auth --> Bridges --> Exists
    Exists -- "no" --> Apply --> Fallback --> Attach
    Exists -- "yes" --> Attach
    subgraph Tabs["Declared default tabs, focus alpha"]
        direction TB
        Mon["Monitoring: system, sessions, activity, federation<br/>deploy/workspace/sessions.toml:28-61"]
        Work["Work shells: alpha, beta, gamma, delta<br/>deploy/workspace/sessions.toml:76-90"]
        Mon --> Work
    end
    Apply --> Tabs
```

**What it shows.** The tabs are declared, not scripted. The node's default is `sessions.toml`, with `alpha` focused (`deploy/workspace/sessions.toml:26`). A member's own file in the credential directory can reorder, disable or add tabs but cannot change what a node tab runs (`deploy/workspace/sessions.toml:6-9`). A declaration that is refused does not stop the attach: the script logs it and the default is applied (`deploy/workspace/stratum-workspace-attach.sh:341-345`). Re-attaching to a live session applies nothing and leaves ad-hoc tabs alone (`docs/workspace-defaults.md:103-106`).

**Why it is this way.** The persistence is the tmux server inside the long-lived worker: detach leaves every tab running, and the layout is applied only when the session does not exist (`deploy/workspace/stratum-workspace-attach.sh:346`). A member's credentials live in the slot, so they survive a worker restart and go with a wipe (`docs/workspace-defaults.md:128-131`).

**Invariant:** the fallback seeds the same eight tabs, so an image without `stratum-sessions` and one with it present the same layout (`deploy/workspace/stratum-workspace-attach.sh:368-369`).

**Drift:** `docs/workspace-defaults.md` names the session picker `agentbox-sessions` in its tool table and `stratum-sessions` elsewhere (`docs/workspace-defaults.md:26`, `docs/workspace-defaults.md:96`). The script runs `stratum-sessions` (`deploy/workspace/stratum-workspace-attach.sh:40`).

## FLOW-08.8 Refusals along the attach path

```mermaid
flowchart TB
    subgraph CLI["CLI, before any request"]
        direction TB
        C1["Invalid session name is a usage error<br/>crates/stratum-node-cli/src/attach.rs:678-682"]
        C2["Ticket not 64 lowercase hex is a protocol error, no stream opened<br/>crates/stratum-node-cli/src/attach.rs:111-121"]
        C1 --> C2
    end
    subgraph Admit["Controller, attach and stream"]
        direction TB
        A1["Suspended member, 403 suspended<br/>crates/stratum-controller/src/api/sessions.rs:158"]
        A2["Not an active member, 403<br/>crates/stratum-controller/src/api/sessions.rs:159"]
        A3["Node has no runner, 503 runner_unavailable<br/>crates/stratum-controller/src/api/sessions.rs:285-287"]
        A4["No free slot or slot named elsewhere, workspace_unavailable<br/>crates/stratum-controller/src/api/sessions.rs:231-246"]
        A5["Ticket missing or expired is 401, other member is 403<br/>crates/stratum-controller/src/api/sessions.rs:431-440"]
        A1 --> A2 --> A3 --> A4 --> A5
    end
    subgraph Run["Runner, ensure and attach"]
        direction TB
        R1["Image missing or declares a volume, 409<br/>crates/stratum-runner/src/workspaces.rs:347-363"]
        R2["Missing host directory for gateway or memory, ask the operator<br/>crates/stratum-controller/src/api/sessions.rs:351-362"]
        R3["Worker not running, mounts differ, or held, 409<br/>crates/stratum-runner/src/workspaces.rs:592-629"]
        R4["Runner answers other than 101, controller maps 409 or 502<br/>crates/stratum-controller/src/api/sessions.rs:567-572"]
        R1 --> R2 --> R3 --> R4
    end
    CLI --> Admit --> Run
```

**What it shows.** Each layer refuses for its own reason and the member sees a stable code. The member-facing wording for a missing host directory ends with "ask the operator" (`crates/stratum-controller/src/api/sessions.rs:352-353`), and the CLI turns the codes into exit statuses, for example 34 for `suspended` and 39 for `workspace_unavailable` (`crates/stratum-node-cli/src/attach.rs:671-672`).

**Why it is this way.** The messages are written for the member and carry no host path or internal name. The cause of a missing mount is logged by the runner with the host path, and the member is told only which service lacks a directory (`crates/stratum-runner/src/workspaces.rs:479-484`).

**Invariant:** a worker started without a required mount is not created, because it would differ from every later ensure and be removed on each attach (`crates/stratum-runner/src/workspaces.rs:479-484`).

## FLOW-08.9 Suspension closes live attachments

```mermaid
sequenceDiagram
    participant O as Operator
    participant C as Controller
    participant B as Stream bridge
    participant R as Runner
    O->>C: Suspend, remove or cancel the member (crates/stratum-controller/src/api/lifecycle.rs:105)
    C->>C: Commit, then revoke sessions for the owner (crates/stratum-controller/src/api/lifecycle.rs:155)
    C->>B: Drop pending tickets, broadcast the owner (crates/stratum-controller/src/server.rs:619-622)
    B->>R: EOF frame to the PTY (crates/stratum-controller/src/api/sessions.rs:629)
    B-->>B: Close frame to the client, loop ends (crates/stratum-controller/src/api/sessions.rs:630-633)
    C->>R: Enforcement stops every container of the owner (crates/stratum-controller/src/work/enforce.rs:432)
    R-->>C: Workspace worker and its tmux server end (crates/stratum-runner/src/service.rs:844-848)
    O->>C: Member attaches again (crates/stratum-controller/src/api/sessions.rs:158)
    C-->>O: 403 suspended
```

**What it shows.** Suspension acts at three speeds. The terminal is closed at once by the broadcast, pending tickets are dropped at once, and the worker, with the tmux server and every process in it, is stopped by the enforcement worker a little later. A fresh attach is refused as soon as the member's state is `suspended`.

**Why it is this way.** Each stream owns a receiver, and a lagged or closed channel closes the stream as well, so a missed signal fails shut (`crates/stratum-controller/src/api/sessions.rs:623-627`). Removal and cancellation use the same call (`crates/stratum-controller/src/api/lifecycle.rs:257`, `crates/stratum-controller/src/api/members.rs:476`). The worker's idle loop traps termination so a stop does not wait out the daemon's grace period (`crates/stratum-runner/src/profile.rs:447-449`).

**Invariant:** the revocation is published after the store commit, with `Core` released, so the bridge is never closed for a suspension that did not commit (`crates/stratum-controller/src/api/lifecycle.rs:140-155`).

**Tension:** a member suspended while attached loses the terminal by two separate paths, the immediate broadcast and the later container stop by the enforcement worker. The broadcast is not replayed to a stream that subscribes after it was sent, and such a stream is caught instead by the suspension count the ticket carries (`crates/stratum-controller/src/api/sessions.rs:447-449`).

## FLOW-08.10 Trust boundary: who may reach what

```mermaid
flowchart TB
    subgraph Member["Member machine"]
        direction TB
        Key["Member signing key<br/>crates/stratum-node-cli/src/attach.rs:683"]
        Tty["Local terminal in raw mode<br/>crates/stratum-node-cli/src/attach.rs:717-724"]
    end
    subgraph Node["Node, controller"]
        direction TB
        Verify["NIP-98 on tenant.sock, active member only<br/>crates/stratum-controller/src/api/sessions.rs:8-9"]
        Tickets["Ticket store, memory only<br/>crates/stratum-controller/src/api/sessions.rs:93-95"]
        Verify --> Tickets
    end
    subgraph RunnerBox["Runner, runner.sock"]
        direction TB
        Marker["Slot marker names owner and generation<br/>crates/stratum-runner/src/slots/ops.rs:522-525"]
        Labels["Worker labels name node, owner, generation, slot<br/>crates/stratum-runner/src/profile.rs:471-476"]
        Marker --> Labels
    end
    subgraph Worker["Workspace worker"]
        direction TB
        Slot["Member slot only, read-write<br/>crates/stratum-runner/src/profile.rs:543-548"]
        Net["No network, loopback bridges only<br/>crates/stratum-runner/src/profile.rs:511"]
        Slot --> Net
    end
    Member --> Node --> RunnerBox --> Worker
```

**What it shows.** The member's key never leaves the member's machine and signs both requests. The controller holds the ticket and the member state. The runner holds the slot markers and the worker identity labels. The worker holds nothing but its own slot, mounted read-write, the sockets the runner chose to mount and a loopback bridge to each, so a member's harness reaches the model gateway and the egress proxy by socket and not by network (`deploy/workspace/stratum-workspace-attach.sh:151-181`).

**Why it is this way.** Identity is checked at three independent points, the signature on each request, the ticket's owner, and the slot marker, so a failure at one does not give access to another member's slot.

**Invariant:** the worker mounts only the slot assigned to the attaching owner, derived from the owner's marker and not from a request header (`crates/stratum-runner/src/workspaces.rs:589-590`).
