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
  - ../stratum/crates/stratum-controller/src/work/slots.rs
  - ../stratum/deploy/host/stratum-host.sh
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
verified_commit: 1896c39af701d94a1366c6fd16da5b468eb32be0
---

## For developers

The local attach path obtains a ticket before upgrading to a WebSocket. The controller hands the terminal stream to the runner, which opens a PTY in the member's workspace. See `attach.rs:486`, `sessions.rs:390` and `workspaces.rs:190`.

## For the business

Members can return to a running terminal session and keep work in their allocated slot. The default tmux layout provides system, session, activity and federation views alongside four shell tabs (`profile.rs:322`, `stratum-workspace-attach.sh:177-237`).

## FLOW-08.1 From attach request to tmux

```mermaid
sequenceDiagram
    participant C as CLI
    participant N as Controller
    participant R as Runner
    participant T as Workspace tmux
    C->>N: Request attachment (attach.rs:486)
    N->>R: Ensure member workspace (sessions.rs:270)
    R-->>N: Reuse or create workspace (workspaces.rs:82-153)
    N-->>C: Return attach ticket (sessions.rs:270-346)
    C->>N: Upgrade with ticket (sessions.rs:390-458)
    N->>R: Connect to runner PTY (sessions.rs:489)
    R->>T: Open PTY in workspace (workspaces.rs:190)
    T-->>C: Attach to existing or newly created tmux session (stratum-workspace-attach.sh:177-237)
```

**What it shows** A terminal attaches through a ticket and a runner-owned PTY.

**Why it is this way** Runner-owned creation keeps the resource profile and slot mount under runner control (`profile.rs:281-325`, `workspaces.rs:153`).

## FLOW-08.2 Provision and assign a fixed-size slot

```mermaid
flowchart TB
    Prepare["Preallocate and format an ext4 loop image<br/>stratum-host.sh:1292-1299"]
    Measure["Measure usable space and refuse sparse images<br/>stratum-host.sh:1300-1321"]
    Read["Controller reads runner inventory at first attachment<br/>sessions.rs:173-207"]
    Reserve["Runner checks filesystem and writes slot marker<br/>slots.rs:553-558"]
    Assign["Controller records assignment and wakes jobs<br/>slots.rs:665-682"]
    Prepare --> Measure --> Read --> Reserve --> Assign
```

**What it shows** The host supplies capacity in advance. The controller uses runner evidence to assign a slot to a member generation.

**Why it is this way** A preallocated image bounds a slot's capacity and the reservation contract accounts for usable space. The controller checks that the row still matches before recording the runner's answer (`stratum-host.sh:1290-1321`, `slots.rs:640-665`).

## FLOW-08.3 Return a slot to the pool

```mermaid
sequenceDiagram
    participant O as Operator
    participant C as Controller
    participant R as Runner
    participant S as Store
    O->>C: Request wipe of pending or quarantined slot (workspace.rs:317-339)
    C->>S: Record wipe begun or replay stored result (workspace.rs:341-359)
    C->>R: Run wipe with expected marker when assigned (workspace.rs:376-394)
    R-->>C: Return wipe result (workspace.rs:392-406)
    alt Wipe confirmed
        C->>S: Finish wipe and return slot to pool (workspace.rs:407-428)
    else Runner refused
        C->>C: Handle refusal without freeing the slot (workspace.rs:431)
    end
```

**What it shows** Returning workspace capacity to the pool requires a recorded wipe and runner confirmation.

**Why it is this way** A shutdown during the runner call keeps the begun state so the same request can finish after restart (`workspace.rs:395-401`).
