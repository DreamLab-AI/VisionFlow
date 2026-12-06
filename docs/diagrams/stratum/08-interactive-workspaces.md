---
id: FLOW-08
title: Interactive workspace attachment and the default tmux session
area: stratum
governing: [../stratum/docs/workspace-defaults.md]
adrs: []
sources:
  - ../stratum/crates/stratum-node-cli/src/attach.rs
  - ../stratum/crates/stratum-controller/src/api/sessions.rs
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
