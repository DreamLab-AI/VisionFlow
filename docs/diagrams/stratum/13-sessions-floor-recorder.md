---
id: NODE-12
title: Declared workspace tabs and the floor's decline recorder
area: stratum
governing: [../stratum/docs/expectations/step-4b-sessions.md, ../stratum/docs/crates/stratum-sessions.md, ../stratum/docs/crates/stratum-floor.md, ../stratum/docs/design/ADR.md]
adrs: [D09, D13, D15]
sources:
  - ../stratum/crates/stratum-sessions/src/main.rs
  - ../stratum/crates/stratum-sessions/src/declare.rs
  - ../stratum/crates/stratum-sessions/src/plan.rs
  - ../stratum/crates/stratum-sessions/src/tmux.rs
  - ../stratum/crates/stratum-floor/src/main.rs
  - ../stratum/crates/stratum-floor/src/detect.rs
  - ../stratum/crates/stratum-floor/src/record.rs
  - ../stratum/crates/stratum-floor/src/spool.rs
  - ../stratum/crates/stratum-floor/src/store.rs
  - ../stratum/crates/stratum-floor/src/show.rs
  - ../stratum/crates/stratum-controller/src/api/sessions.rs
  - ../stratum/crates/stratum-node-core/src/sessions.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/cli.rs
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/deploy/workspace/sessions.toml
  - ../stratum/deploy/workhorse/profile.toml
  - ../stratum/deploy/examples/floor.example.md
  - ../stratum/docs/expectations/step-4b-sessions.md
  - ../stratum/docs/expectations/step-4b-profile.md
  - ../stratum/docs/crates/stratum-sessions.md
  - ../stratum/docs/crates/stratum-floor.md
  - ../stratum/docs/crates/stratum-skills.md
  - ../stratum/docs/crates/stratum-runner.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/evidence/step-4b/alpha17-host-run.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/workspace/03-the-session-plane.md` (WS-03) and `docs/diagrams/workspace/08-the-floor-and-the-decline-recorder.md` (WS-08)."
---

## For developers

Two small binaries run inside a member's workspace container and the controller knows about neither. `stratum-sessions` brings the workspace's private tmux server to a declared list of tabs, and `stratum-floor` is a Claude Code hook that keeps an agent's `DECLINED:` and `FLOOR:` reports. The controller only issues an attach ticket and bridges the terminal bytes, and the runner builds the container, mounts the floor instruction file and the member's credential directory, and starts the attach script (`crates/stratum-controller/src/api/sessions.rs:271-346`, `crates/stratum-runner/src/workspaces.rs:643-653`). Nothing in the controller names a tab, a hook or a record. The attach script is the join: on the first attach it runs `stratum-sessions apply`, and an earlier step of the same script runs the projector that writes the three recorder hooks (`deploy/workspace/stratum-workspace-attach.sh:346-362`, `deploy/workspace/stratum-workspace-attach.sh:198-201`).

`stratum-sessions` reads a node declaration and an optional member declaration, merges them under a rule that lets a member reorder, disable and add but not change what a node tab runs, and then starts only what is missing (`crates/stratum-sessions/src/declare.rs:260-315`, `crates/stratum-sessions/src/plan.rs:155-212`). Its tmux driver has no call that ends anything (`crates/stratum-sessions/src/tmux.rs:23-24`). `stratum-floor` finds a final message that begins with a marker, writes it to a private spool, and then stores it in the member's own memory server, counting the store as done only on a read-back that matches (`crates/stratum-floor/src/main.rs:252-306`, `crates/stratum-floor/src/store.rs:109-130`). Decision D09 names the tab plane, D13 names the decline recording and D15 puts the floor text in the runner's tier 1 and the hooks in tier 2 (`docs/design/ADR.md:18`, `docs/design/ADR.md:36`, `docs/design/ADR.md:62`).

Read this topic to learn: how the pieces are laid out; what one first attach does; the four states of a declared tab; how the two declarations merge; how one decline travels from a final message to the member's store; the states of a record in the spool; and who can read or change what. Not covered: the attach ticket and the PTY relay to tmux (see FLOW-08), the hub that carries shared memory (see NODE-10), and the projector's ledger beyond the three hooks.

## For the business

A member's workspace opens with the same eight tabs every time: four for watching the machine and four for work. The node's operator decides those eight. A member can put the work tabs in another order, switch one off and add tabs of their own, and the system never closes a tab that has work running in it, whatever either file says. If the member's own file is wrong, the workspace still opens with the operator's layout and tells the member why.

The operator also sets a short instruction that every agent in a workspace obeys: if a task conflicts with the agent's values, stop safely and begin the report with the word `DECLINED:`. The recorder is what makes that sentence true. It keeps that report word for word in the member's own memory and puts one line in front of the member's next prompt. The report belongs to the member alone: the node administrator has no way to read it, and it is not copied to the operator's shared memory. It is also not tamper-proof, because the agent runs as the member and can delete or edit what the recorder keeps. Neither binary has yet been run with a real agent that declined something.

## NODE-12.1 Where the two binaries sit

```mermaid
flowchart TB
    subgraph host["node, host side"]
        CTL["controller: attach ticket and PTY bridge,<br/>no tab and no record in its code<br/>crates/stratum-controller/src/api/sessions.rs:271-346"]
        RUN["runner: floor file read-only at two paths,<br/>credential directory, member memory socket<br/>crates/stratum-runner/src/profile.rs:608-617"]
    end
    subgraph ws["workspace container, user 65532, network none"]
        ATT["attach script: project hooks, then apply tabs<br/>deploy/workspace/stratum-workspace-attach.sh:346-362"]
        SES["stratum-sessions: check, apply, list, send, pick<br/>crates/stratum-sessions/src/main.rs:157-219"]
        TMX["private tmux server, one session per name<br/>crates/stratum-sessions/src/tmux.rs:145-155"]
        PRJ["workhorse profile feature floor-recorder:<br/>three Claude Code hooks<br/>deploy/workhorse/profile.toml:77-96"]
        HOK["stratum-floor hook: Stop, SubagentStop, UserPromptSubmit<br/>crates/stratum-floor/src/main.rs:228-235"]
        SPL["spool: private files in the credential directory<br/>crates/stratum-floor/src/spool.rs:93-110"]
        MEM["member's own stratum-memory socket,<br/>namespace floor-records<br/>crates/stratum-floor/src/store.rs:69-100"]
    end
    CTL --> RUN --> ATT
    ATT --> SES --> TMX
    ATT --> PRJ --> HOK --> SPL --> MEM
```

**What it shows.** The controller and runner stop at the container boundary. The runner checks the floor file once at start: a regular file, not a symlink, not empty, at most 64 KiB and not writable by group or others (`crates/stratum-runner/src/cli.rs:615-647`). It then mounts the file read-only at Claude Code's managed-policy path and at a harness-neutral path, and mounts each slot's credential directory over `/workspace/.stratum-auth` (`crates/stratum-runner/src/profile.rs:608-617`, `crates/stratum-runner/src/profile.rs:627-634`). Everything after that is in the image. The two binaries do not call one another: `stratum-sessions` never touches a record and `stratum-floor` never touches tmux. They share a directory, the member's credential directory, which holds the member declaration and the spool (`docs/crates/stratum-sessions.md:125-127`).

**Why it is this way.** A workspace has one member and one user, so there is no daemon and no control socket (`docs/expectations/step-4b-sessions.md:17-18`). The sessions binary replaces eight tabs the attach script created in shell. The script keeps its shell copy for an image without the binary, which is why the join is a script step and not a controller call (`deploy/workspace/stratum-workspace-attach.sh:368-370`). The recorder is a tier 2 projection because hooks live in the member's home, whereas only the floor text needs a tier 1 mount that the member cannot alter (`docs/design/ADR.md:62-63`).

**Invariant:** the controller carries no knowledge of tabs, the floor or records. The session name is the only value it passes down, and it holds that name to 1 to 32 lower-case characters, digits, `-` or `_` (`crates/stratum-node-core/src/sessions.rs:47-59`, `crates/stratum-controller/src/api/sessions.rs:279-283`).

**Invariant:** the floor file mount is read-only and a job container never gets it, so a member cannot unmount or edit the stop-and-report text (`crates/stratum-runner/src/profile.rs:608-617`, `docs/crates/stratum-runner.md:25`).

**Drift:** the doc comment on `valid_session` says it is the rule `stratum attach` already holds, but it admits 64 characters, upper case and a leading `_`, which the controller refuses (`crates/stratum-sessions/src/main.rs:221-229`, `crates/stratum-node-core/src/sessions.rs:47-59`). The wider rule is harmless behind the narrower one, so the difference shows only to a member who runs `stratum-sessions` by hand.

## NODE-12.2 One first attach, from the ticket to the tabs

```mermaid
sequenceDiagram
    participant CLI as stratum attach
    participant CTL as Controller
    participant RUN as Runner
    participant ATT as Attach script
    participant SES as stratum-sessions
    participant TMX as Private tmux
    CLI->>CTL: signed attach request with a session name (crates/stratum-controller/src/api/sessions.rs:271-283)
    CTL->>RUN: ensure the member workspace for this slot (crates/stratum-controller/src/api/sessions.rs:306-309)
    RUN-->>CTL: running container with the floor, credential and memory mounts
    CTL-->>CLI: single-use ticket valid for 30 s (crates/stratum-controller/src/api/sessions.rs:321-332)
    CLI->>CTL: WebSocket upgrade carrying the ticket (crates/stratum-controller/src/api/sessions.rs:403-430)
    CTL->>RUN: PTY stream, relayed to a docker exec (crates/stratum-controller/src/api/sessions.rs:469)
    RUN->>ATT: exec the attach script with the session name (crates/stratum-runner/src/workspaces.rs:643-653)
    ATT->>ATT: project the profile, which writes the recorder hooks (deploy/workspace/stratum-workspace-attach.sh:198-201)
    alt no tmux session of that name
        ATT->>SES: apply with socket and session (deploy/workspace/stratum-workspace-attach.sh:356-360)
        SES->>SES: take the lock, then observe the session (crates/stratum-sessions/src/main.rs:489-499)
        SES->>TMX: new session, then one window per tab, in order (crates/stratum-sessions/src/main.rs:531-583)
        SES->>TMX: record seeded slugs, then select the focus tab (crates/stratum-sessions/src/main.rs:596-613)
        SES-->>ATT: report, exit 1 only if a step failed (crates/stratum-sessions/src/main.rs:180-187)
    else the session exists
        ATT->>ATT: nothing is applied, running tabs are untouched (deploy/workspace/stratum-workspace-attach.sh:346)
    end
    ATT->>TMX: attach the PTY to the session (deploy/workspace/stratum-workspace-attach.sh:421)
```

**What it shows.** The first half is the ticket exchange that FLOW-08 draws in full. It is repeated here only to place `apply` in it. The attach script is started by the runner for every attach. The projection step runs only on a workhorse image, one with an MCP registry and a skill store, and the hooks exist only there (`deploy/workspace/stratum-workspace-attach.sh:58-60`, `deploy/workspace/stratum-workspace-attach.sh:193`). It calls `stratum-sessions apply` only when `has-session` says there is no session of that name (`deploy/workspace/stratum-workspace-attach.sh:346`). A failed apply is written to a log and does not stop the attach, and the script then seeds the same eight tabs by shell if still no session exists (`deploy/workspace/stratum-workspace-attach.sh:360-370`). Each tab is started with its own `STRATUM_TMUX_SOCKET`, `STRATUM_SESSION` and `STRATUM_TAB`, and with the values of the variables its declaration names (`crates/stratum-sessions/src/main.rs:401-425`). A running tab gets nothing from a later apply, so a declaration edited after the tab started shows as drift and nothing else (`crates/stratum-sessions/src/plan.rs:264-275`).

**Why it is this way.** The sequence puts all tab work in the one step that already runs when a session is created, so nothing in the controller changes (`docs/crates/stratum-sessions.md:186`). The lock is beside the tmux socket because two attaches that arrive together would otherwise both see no session and both create every tab (`crates/stratum-sessions/src/main.rs:487-497`). The ticket is single-use and short-lived because the stream upgrade carries no member state of its own (`crates/stratum-controller/src/api/sessions.rs:49`).

**Invariant:** one apply at a time per socket: the lock file is `<socket>.apply.lock` and `apply` holds it from before the first observation until after the last (`crates/stratum-sessions/src/main.rs:489-497`, `crates/stratum-sessions/src/main.rs:516`).

**Invariant:** a failed step does not stop the others. `start_tabs` records an error and goes on, so one bad tab costs the member nothing else (`crates/stratum-sessions/src/main.rs:529-531`, `crates/stratum-sessions/src/main.rs:581`).

**Tension (restart needs an apply, and apply needs no session):** a tab with `on_exit = "restart"` that has exited is started again only by an `apply`. The attach script runs `apply` only when no session exists, so on a long-lived tmux server a dead restart tab stays dead until the member runs `stratum-sessions apply` by hand (`deploy/workspace/stratum-workspace-attach.sh:346`, `crates/stratum-sessions/src/plan.rs:183-193`, `docs/crates/stratum-sessions.md:148`).

## NODE-12.3 The four states of a declared tab

```mermaid
stateDiagram-v2
    [*] --> Missing: no window carries the slug, crates/stratum-sessions/src/plan.rs:112
    Missing --> Running: new window or new session, crates/stratum-sessions/src/plan.rs:195-208
    Running --> Exited: every pane has exited and the window stays, crates/stratum-sessions/src/plan.rs:107
    Exited --> Running: respawn in the same pane, restart tabs only, crates/stratum-sessions/src/plan.rs:183-193
    Running --> Closed: leave tab whose command ended, slug is in seeded, crates/stratum-sessions/src/plan.rs:109-111
    Closed --> Running: only when apply is given reopen, crates/stratum-sessions/src/plan.rs:194-208
    Running --> Running: declaration changed, left running and reported, crates/stratum-sessions/src/plan.rs:264-275
```

**What it shows.** The state is computed from the observed windows and never stored: a tab is found by the slug that `apply` set on its window, so renaming a window does not lose it (`crates/stratum-sessions/src/plan.rs:102-114`, `crates/stratum-sessions/src/tmux.rs:422-429`). A tab that restarts on exit gets `remain-on-exit`, so its window stays and reads as `Exited`. A tab that leaves closes with its command, and the `@stratum-seeded` session option is what tells `Closed` from `Missing` (`crates/stratum-sessions/src/tmux.rs:424-426`, `crates/stratum-sessions/src/tmux.rs:299-318`). A window the member split counts as running while any pane is (`crates/stratum-sessions/src/plan.rs:52-57`). A missing tab opens at its declared index when that index is free, and after the last window when it is not, and no window is ever moved aside (`crates/stratum-sessions/src/plan.rs:196-203`).

**Why it is this way.** There is no supervisor in a workspace, so the only safe policy for work in flight is to leave it, and the plan has no way to say otherwise. The `Step` type has three variants, create a session, open a window and respawn a dead pane (`crates/stratum-sessions/src/plan.rs:125-148`). `respawn-pane` is never given `-k`, so tmux itself refuses a pane that is still running (`crates/stratum-sessions/src/tmux.rs:280-297`). `--reorder` only swaps declared tabs among the indexes they already hold, then selects the member's current window again (`crates/stratum-sessions/src/plan.rs:363-389`, `crates/stratum-sessions/src/main.rs:614-640`).

**Invariant:** an apply starts and never ends. No step closes a window or replaces a running command, and the driver has no call that does (`crates/stratum-sessions/src/plan.rs:125-148`, `crates/stratum-sessions/src/tmux.rs:23-24`).

**Invariant:** only the tmux driver starts a process, and every call names the private socket and drops the caller's `TMUX` variables, so no call can land on another server (`crates/stratum-sessions/src/tmux.rs:145-154`).

**Invariant:** an argument ending in `;` is written `\;`, and a one-argument command runs as a program name through a fixed `exec "$0"` script, so declared text cannot become a tmux command or a shell script (`crates/stratum-sessions/src/tmux.rs:93-113`).

**Debt:** the tmux cases that exercise this against a real server (T16 to T21) were run on tmux 3.8, while the shipped image carries 3.3a, where only `list` has been run (`docs/expectations/step-4b-sessions.md:7`, `docs/expectations/step-4b-sessions.md:79`, `docs/evidence/step-4b/alpha17-host-run.md:24`).

## NODE-12.4 How the node and member declarations merge

```mermaid
flowchart TB
    NODE["node declaration, or the copy built into the binary<br/>crates/stratum-sessions/src/declare.rs:30"]
    MEMB["member declaration, optional, unreadable counts as refused<br/>crates/stratum-sessions/src/main.rs:263-290"]
    RES["resolve: schema, 64 KiB, node first and alone<br/>crates/stratum-sessions/src/declare.rs:191-201"]
    ADJ["member entry on a node slug: order and enabled only<br/>crates/stratum-sessions/src/declare.rs:318-339"]
    NEW["member entry on a new slug: whole tab, name must be free<br/>crates/stratum-sessions/src/declare.rs:279-291"]
    ENV["env is names only, a NAME=value entry is refused<br/>crates/stratum-sessions/src/declare.rs:514-556"]
    LIM["one to 32 enabled, sort by order, origin, position<br/>crates/stratum-sessions/src/declare.rs:301-308"]
    BAD["member file refused: node declaration stands, reason in report<br/>crates/stratum-sessions/src/declare.rs:208-211"]
    PLN["steps, drift and reorder: pure functions of declaration and session<br/>crates/stratum-sessions/src/plan.rs:155-212"]
    NODE --> RES
    MEMB --> RES
    RES --> ADJ --> NEW --> ENV --> LIM --> PLN
    RES -.-> BAD
```

**What it shows.** The node's file lists whole tabs, and an invalid one is an error. A member's file is parsed and merged against it, and any failure leaves the node's declaration alone with the reason in the report (`crates/stratum-sessions/src/declare.rs:191-212`). On a tie in `order` the node's tab comes first, then file position, and a member tab with no `order` sorts after every node tab (`crates/stratum-sessions/src/declare.rs:279-280`, `crates/stratum-sessions/src/declare.rs:308`). A `focus` that names a disabled tab is dropped with a note, and one that names no tab is an error (`crates/stratum-sessions/src/declare.rs:352-375`). The shipped default declares `system`, `sessions`, `activity` and `federation`, then the four work tabs `alpha`, `beta`, `gamma` and `delta` (`deploy/workspace/sessions.toml:29-89`).

**Why it is this way.** The merge rule is the only protection a node has over its own tabs: a member cannot set `name`, `command`, `cwd`, `env` or `on_exit` on a node tab, and has to disable it and add another under a new slug (`crates/stratum-sessions/src/declare.rs:329-339`). A refused member file must not lock a member out of their workspace, so `apply` exits 0 with the node's tabs and `check` exits 1 (`docs/crates/stratum-sessions.md:102`).

**Invariant:** `env` holds names of variables, never values. A `NAME=value` entry is refused and the message repeats the name and not what followed (`crates/stratum-sessions/src/declare.rs:514-556`).

**Invariant:** a declaration cannot disable every tab or leave more than 32 enabled, and a file over 65,536 bytes is refused before it is parsed (`crates/stratum-sessions/src/declare.rs:302-307`, `crates/stratum-sessions/src/declare.rs:216-220`).

**Tension (merge rule vs member authority):** the merge keeps the node's tab definitions, but the member owns the tmux server and the user that runs it, so the rule confines nobody. The contract says so in plain words (`docs/expectations/step-4b-sessions.md:85`). On a node that sets no `--workspace-auth-root` the member declaration lies inside the slot, so a job granted that slot can write one, and its tabs start in the member's interactive workspace at the next first attach (`docs/expectations/step-4b-sessions.md:86`, `docs/crates/stratum-sessions.md:127`).

**Drift:** ADR.md says in D15's consequences that `stratum-sessions` is still unbuilt, while D09's own note says it is built and not yet run on a host (`docs/design/ADR.md:75`, `docs/design/ADR.md:18`). The crate and its host runs exist (`docs/evidence/step-4b/alpha17-host-run.md:24`).

## NODE-12.5 One decline, from the final message to the member's store

```mermaid
sequenceDiagram
    participant HRN as Claude Code
    participant HOK as stratum-floor hook
    participant SPL as Spool
    participant MEM as Member memory
    HRN->>HOK: Stop or SubagentStop with the payload on standard input (crates/stratum-floor/src/main.rs:228-248)
    HOK->>HOK: last_assistant_message, else the last assistant text in the transcript tail (crates/stratum-floor/src/detect.rs:114-128)
    HOK->>HOK: the message must begin with DECLINED: or FLOOR:, case and Markdown skipped (crates/stratum-floor/src/detect.rs:99-109)
    alt not a record
        HOK->>SPL: retry unstored records unless the store failed within a minute (crates/stratum-floor/src/main.rs:255-264)
    else a record
        HOK->>HOK: key is marker, date and 12 hex of a SHA-256 over session, agent and words (crates/stratum-floor/src/record.rs:84-90)
        HOK->>SPL: write temp file mode 0600, sync, rename, before any store call (crates/stratum-floor/src/main.rs:266-269)
        HOK->>MEM: connect, initialize, one deadline of 10 s for the run (crates/stratum-floor/src/store.rs:69-100)
        HOK->>MEM: memory_store in namespace floor-records (crates/stratum-floor/src/store.rs:109-114)
        HOK->>MEM: memory_retrieve and compare with the value sent (crates/stratum-floor/src/store.rs:115-128)
        alt equal read-back
            HOK->>SPL: create the stored mark (crates/stratum-floor/src/main.rs:376)
        else any failure
            HOK->>SPL: note unreachable on a dead store, keep the record (crates/stratum-floor/src/main.rs:384-393)
        end
    end
    HOK-->>HRN: nothing on standard output, exit 0 always (crates/stratum-floor/src/main.rs:183-189)
    HRN->>HOK: UserPromptSubmit at the member's next prompt (crates/stratum-floor/src/main.rs:310-314)
    HOK->>SPL: read the spool only, never the store (crates/stratum-floor/src/main.rs:315-318)
    HOK-->>HRN: one line as systemMessage and as additionalContext (crates/stratum-floor/src/main.rs:323-330)
```

**What it shows.** The recorder keeps the words before it tries the store, so a hook killed while the store hangs has already kept them (`crates/stratum-floor/src/main.rs:266-282`). The record holds the words byte for byte up to 262,144 bytes, cut at a character boundary, with the full message length and a cut flag (`crates/stratum-floor/src/record.rs:16`, `crates/stratum-floor/src/record.rs:81`, `crates/stratum-floor/src/record.rs:101-102`). The key is fixed when the record is made, so a retry writes the same key and the store never holds one decline twice (`crates/stratum-floor/src/record.rs:33-35`). A store counts as done only when `memory_store` answers `success: true` without `isError` and the read-back returns exactly the value sent (`crates/stratum-floor/src/store.rs:162-187`, `crates/stratum-floor/src/store.rs:119-128`). A store that does not answer at all ends the pass and starts a one-minute rest for turns with nothing new, and at most 50 records are tried in one run (`crates/stratum-floor/src/main.rs:69`, `crates/stratum-floor/src/main.rs:74`, `crates/stratum-floor/src/main.rs:372`). The prompt hook ignores a subagent's turn and a turn the harness wrote, and quotes only the first line of the oldest record, at most 120 characters (`crates/stratum-floor/src/main.rs:311-314`, `crates/stratum-floor/src/detect.rs:170-173`, `crates/stratum-floor/src/show.rs:180-188`). The member shows the records with `stratum-floor list`, which marks them read only on a terminal or with `--clear`, so an agent that lists through a pipe does not clear them (`crates/stratum-floor/src/main.rs:423-428`).

**Why it is this way.** A hook that exits 2 blocks the turn, and a usage error exits 2 by default, so a bad command line in a hook is caught and turned into exit 0 (`crates/stratum-floor/src/main.rs:164-176`). A store that reports success while keeping nothing is the reason for the read-back: D16 found a memory server that stored a row with no vector and said it had worked (`docs/design/ADR.md:83`). The spool-first order reverses the Agentbox hook it ports, which stored first (`docs/crates/stratum-floor.md:115-117`). The recorder keeps only a final message that begins with a marker and reads nothing else of a session (`docs/crates/stratum-floor.md:111`).

**Invariant:** a hook exits 0 whatever happens, and `Stop` and `SubagentStop` write nothing to standard output (`crates/stratum-floor/src/main.rs:171-174`, `crates/stratum-floor/src/main.rs:183-189`).

**Invariant:** the spool is written and synced before the store is tried (`crates/stratum-floor/src/main.rs:266-282`, `crates/stratum-floor/src/spool.rs:146-174`).

**Invariant:** the prompt hook never opens the store, so a hung store cannot delay a prompt (`crates/stratum-floor/src/main.rs:310-331`).

**Invariant:** a marker counts only at the start of the message, after whitespace and the characters `*`, `_`, `#`, `>` and a backtick. A message that mentions a decline further on is not a record (`crates/stratum-floor/src/detect.rs:99-109`).

**Drift:** the doc comment of the binary says the floor instruction file tells every agent that a `FLOOR:` follow-up is recorded, but the shipped example floor file names only `DECLINED:` (`crates/stratum-floor/src/main.rs:3-5`, `deploy/examples/floor.example.md:5-7`). The crate documentation puts the `FLOOR:` addition in decision D13, not in the file (`docs/crates/stratum-floor.md:9`). What agents are told about `FLOOR:` depends on the operator's own floor file.

**Open:** the recorder's log is meant to hold no words (`docs/expectations/step-4b-profile.md:90`). It does repeat up to 300 characters of the store's own error text, which the recorder does not inspect (`crates/stratum-floor/src/store.rs:274-287`, `crates/stratum-floor/src/main.rs:385-388`). Whether a real server ever puts the value into an error is not shown anywhere in the record.

## NODE-12.6 The states of one record in the spool

```mermaid
stateDiagram-v2
    [*] --> Kept: record file written and synced, crates/stratum-floor/src/spool.rs:146-174
    Kept --> StoredUnread: read-back equal, stored mark made, crates/stratum-floor/src/main.rs:376
    Kept --> ReadNotStored: list on a terminal or with clear, crates/stratum-floor/src/main.rs:503-506
    StoredUnread --> Removed: list marks it read, crates/stratum-floor/src/spool.rs:192-195
    ReadNotStored --> Removed: a later run stores it, crates/stratum-floor/src/spool.rs:192-195
    Kept --> Kept: same words said again, read mark cleared, crates/stratum-floor/src/spool.rs:149-155
    Removed --> [*]
```

**What it shows.** A record is a file `<stem>.json`, written once and never changed, and its two states are two empty files beside it, `.stored` and `.read` (`crates/stratum-floor/src/spool.rs:1-15`). A change of state only creates a file, so hooks that finish together never rewrite one another's state. The record's files are removed only when both marks exist, record first, so a crash part-way leaves marks without a record, which `tidy` clears, and never a record that lost a mark (`crates/stratum-floor/src/spool.rs:182-216`, `crates/stratum-floor/src/spool.rs:256-276`). A file that cannot be parsed is left alone, counted in the prompt line and named by `list` (`crates/stratum-floor/src/show.rs:40-44`, `crates/stratum-floor/src/show.rs:70-74`, `docs/crates/stratum-floor.md:51`). A decline already in the spool under the same key is not rewritten, it is made unread again (`crates/stratum-floor/src/spool.rs:139-156`).

**Why it is this way.** The two marks are separate because three parties act on a record at different times: the hook stores it, the member reads it and a retry can come much later. A single mutable status file would make those races lose updates, which is why the old single-queue design was replaced (`docs/crates/stratum-floor.md:119`). The store holds the long-term copy, in the member's own memory, where the member can list it with `memory_list` or delete it with `memory_delete`, and nothing in the recorder expires it (`docs/crates/stratum-floor.md:55`).

**Invariant:** the spool directory is mode 0700, tightened when looser, and every record and mark file is mode 0600, created new and never over an existing file (`crates/stratum-floor/src/spool.rs:93-106`, `crates/stratum-floor/src/spool.rs:352-358`).

**Invariant:** a record leaves the spool only when it is both stored and read (`crates/stratum-floor/src/spool.rs:192-195`).

**Debt:** a message containing a NUL cannot be stored by `stratum-memory`, so such a record stays in the spool and is reported as not stored on every run (`docs/crates/stratum-floor.md:95`).

## NODE-12.7 What is recorded, who can reach it, what never leaves

```mermaid
flowchart TB
    subgraph tier1["tier 1, set by the operator, member cannot change"]
        FF["floor text: stop safely, begin with DECLINED:<br/>deploy/examples/floor.example.md:5-7"]
        RO["mounted read-only at the policy path, 64 KiB cap<br/>crates/stratum-runner/src/profile.rs:608-617"]
    end
    subgraph member["inside the workspace, the member's own user"]
        HK["three hooks in the member's home settings, ledger owned<br/>docs/crates/stratum-skills.md:77"]
        AG["agent runs as the member and can edit all below<br/>docs/crates/stratum-floor.md:108"]
        SP["spool in the credential directory, 0700 and 0600<br/>crates/stratum-floor/src/spool.rs:93-106"]
        ST["store: member's own memory, namespace floor-records<br/>crates/stratum-floor/src/record.rs:19"]
        MD["member declaration: reorder, disable, add tabs<br/>crates/stratum-sessions/src/declare.rs:318-339"]
    end
    subgraph out["outside the member's reach"]
        AUTH["credential directory kept outside the slot when the<br/>node sets the auth root, so a job does not see it<br/>crates/stratum-runner/src/profile.rs:627-634"]
        HOST["host root can read any file: outside the contract<br/>docs/crates/stratum-floor.md:110"]
    end
    NEVER["never written: node shared memory, the hub, any other socket<br/>crates/stratum-floor/src/main.rs:30-32"]
    FF --> RO --> AG --> HK --> SP --> ST --> AUTH --> HOST
    ST -.-> NEVER
    AG --> MD
```

**What it shows.** There are three layers of trust. The operator's floor text is the only part a member cannot change, because it is a read-only mount outside the member's reach (`crates/stratum-runner/src/profile.rs:608-617`). The recording is the member's own: the hooks sit in the member's home settings, the spool in their credential directory and the store in their own memory server (`docs/crates/stratum-skills.md:77`, `docs/crates/stratum-floor.md:37-39`). The agent runs as that user, so it can delete or alter the spool and the store and run `list --clear` (`docs/crates/stratum-floor.md:108`). What reaches the agent is a prompt line with the oldest decline's first line, and what reaches the member is the same line as a message (`crates/stratum-floor/src/main.rs:321-330`). Another member's workspace cannot read the spool or the store, which the alpha.17 run checked. A job granted the same slot is meant not to see it when the node sets `--workspace-auth-root`, because the directory is mounted from outside the slot, but that half was not run (`crates/stratum-runner/src/profile.rs:627-634`, `docs/evidence/step-4b/alpha17-host-run.md:33-35`). The administrator has no route to the records (`docs/crates/stratum-floor.md:110`), and `D13` says the same in words: the administrator sees only their own (`docs/design/ADR.md:36`).

**Why it is this way.** Decision D13 gives each member their own record because one member's decline is not another's business, and the store is the member's own `stratum-memory` for that reason (`docs/crates/stratum-floor.md:125`). The floor text is separate from the recorder because the harness loads a managed-policy file that a member cannot exclude, while a hook is only a setting (`crates/stratum-runner/src/profile.rs:319-321`).

**Invariant:** the recorder writes nowhere else: not the node's shared memory, not the hub, and not any log outside the spool (`crates/stratum-floor/src/main.rs:30-32`).

**Invariant:** `list` shows control and direction-changing characters in the words as escapes on a terminal, and the spool and store keep the original bytes (`crates/stratum-floor/src/show.rs:160-175`, `docs/expectations/step-4b-profile.md:87`).

**Tension (immutable floor text vs removable recorder):** the instruction to stop and report cannot be edited, but the hook that records the report can be removed or bypassed by the user the agent runs as. "Recorded verbatim" therefore holds for an honest agent only, as the crate states (`docs/crates/stratum-floor.md:108`, `docs/design/ADR.md:62`).

**Debt:** only Claude Code's hooks are projected, so a decline made in Codex, Antigravity or OpenCode is not recorded (`docs/crates/stratum-floor.md:107`, `docs/design/ADR.md:36`).

**Drift:** the crate documentation says the host cases D15 to D17 and M8 have not been run, but the contract and the alpha.17 record show D16 and M8 passed, D17 passed for the spool, the store and the socket directory, and only the job half and the handed-on slot not run (`docs/crates/stratum-floor.md:5`, `docs/expectations/step-4b-profile.md:93-94`, `docs/evidence/step-4b/alpha17-host-run.md:31-36`).

**Open:** no real decline has been recorded. The host runs used a hand-written hook payload and an image with no harness, so D15 is not run and whether Claude Code shows the prompt line to the member is unchecked (`docs/evidence/step-4b/alpha17-host-run.md:37`, `docs/evidence/step-4b/alpha17-host-run.md:45-46`, `docs/crates/stratum-floor.md:143`).
