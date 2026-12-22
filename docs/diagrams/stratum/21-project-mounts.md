---
id: FLOW-14
title: Project mounts, host directories bound into one member's workspace
area: stratum
governing: [../stratum/docs/expectations/project-mounts.md, ../stratum/docs/project-mounts.md, ../stratum/docs/design/ADR.md, ../stratum/docs/expectations/multi-repo-workspaces.md]
adrs: [D17]
sources:
  - ../stratum/crates/stratum-runner/src/projects.rs
  - ../stratum/crates/stratum-runner/src/cli.rs
  - ../stratum/crates/stratum-runner/src/main.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/docker.rs
  - ../stratum/crates/stratum-e2e/tests/e2e/compose.rs
  - ../stratum/crates/stratum-skills/src/filter.rs
  - ../stratum/crates/stratum-skills/src/project.rs
  - ../stratum/deploy/tenant-compose.projects.yml
  - ../stratum/deploy/tenant-compose.defaults.yml
  - ../stratum/deploy/Dockerfile.workspace.workhorse
  - ../stratum/deploy/workhorse/profile.toml
  - ../stratum/deploy/workhorse/meta-tools.toml
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/docs/expectations/project-mounts.md
  - ../stratum/docs/project-mounts.md
  - ../stratum/docs/multi-repo-workspaces.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/design/roadmap.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/workspace/09-host-project-directories.md` (WS-09)."
---

## For developers

Decision D17 lets a host operator name host directories to bind into one named member's interactive workspace. The list is a TOML file that root writes on the host and the runner reads once at start (`docs/design/ADR.md:101`). Every entry has a `member`, a `source`, an optional `destination` (default: the source) and an optional `mode` (default `ro`) (`crates/stratum-runner/src/projects.rs:509-525`). Nothing in node policy, the admin API or a member request reaches the file, and a search of the crates at this revision finds the feature only in `stratum-runner`, two deploy files and one compose test (`docs/expectations/project-mounts.md:15`). It is a runner feature, not a controller feature.

The runner runs in a container and cannot see host paths, so its start-time checks are about text and relations: the shape of the file, the form of each path, its relation to the paths the runner itself hands the tenant daemon, and the owner it sees on the file (`crates/stratum-runner/src/projects.rs:28-33`). Whether a source exists, is a directory and has no symbolic link is checked only by `stratum-runner check-project-mounts`, which the operator runs as root on the host (`crates/stratum-runner/src/cli.rs:730-735`). At start the runner also asks the tenant daemon for its data root, keeps every source clear of it, and force-removes any workspace worker whose project binds differ from what the file now grants its owner (`crates/stratum-runner/src/cli.rs:873-905`).

Read this topic to learn: what the pieces are and where each check lives; the order in which a configuration becomes a mount; the decision flow of the runner's refusals; what only the host check can see, symlinks and ownership included; the states of a workspace worker and of a held owner; who may reach which path; and how far the multi-repo workspace feature is built in code. Not covered: attaching a terminal to the workspace (FLOW-08), the workspace sidecars and the profile projector beyond the one feature named in FLOW-14.7.

## For the business

A member who works on code can be given the project checkouts that already sit on the node's host, in the same place they have on the host, as ordinary folders in their interactive workspace. The operator decides which folders, for which member, and whether the member may change them or only read them. The member cannot ask for more, and neither can the administrator's web session: it is a decision taken on the host by whoever holds root there.

For an operator the point is control and revocation. Removing a line, or narrowing it to read-only, takes effect when the runner is next recreated, before anyone attaches, because the old workspace is removed as the runner starts. If the node's container engine will not remove it, only that member is turned away until someone removes it by hand, and everyone else keeps working. The feature is off until the operator adds one override file and one file of entries. It is built and released, but it is not accepted: four cases that need a real node, a repository with a linked worktree, a recreated workspace and a read-only entry, have not been run, so the roadmap box stays open (`docs/design/roadmap.md:20`).

The multi-repo feature is a separate thing. It is an option of the workspace image and profile, off by default, that lets an agent look across several repositories at once. It reads no mounts file and adds no mount (`docs/multi-repo-workspaces.md:5`).

## FLOW-14.1 What the feature is made of

```mermaid
flowchart TB
    subgraph hostside["Host, root only"]
        FILE["project-mounts.toml, root-owned, mode 0644,<br/>in a directory only root writes<br/>docs/project-mounts.md:85"]
        HCHK["stratum-runner check-project-mounts<br/>as root, with the runner path flags<br/>crates/stratum-runner/src/cli.rs:730"]
    end
    subgraph compose["Compose, two files"]
        DEF["defaults: two flags, empty means off<br/>deploy/tenant-compose.defaults.yml:97"]
        PRJ["projects override: one read-only bind<br/>of the file into the runner<br/>deploy/tenant-compose.projects.yml:39-44"]
    end
    subgraph runner["stratum-runner serve"]
        FLAGS["--project-mounts-file and --project-mounts-host-file<br/>crates/stratum-runner/src/cli.rs:149-155"]
        LOAD["ProjectMounts::load and parse<br/>crates/stratum-runner/src/projects.rs:546-633"]
        SETTLE["settle_project_mounts: data root check,<br/>then the start sweep<br/>crates/stratum-runner/src/cli.rs:873-905"]
        SWEEP["remove_stale_workspaces, this node's workers only<br/>crates/stratum-runner/src/workspaces.rs:170"]
        ENS["ensure_workspace builds the spec per owner<br/>crates/stratum-runner/src/workspaces.rs:329"]
        SOCK["workspace_sockets: bind_mounts for this owner only<br/>crates/stratum-runner/src/workspaces.rs:562"]
        SPEC["workspace_spec appends project binds after<br/>every fixed mount<br/>crates/stratum-runner/src/profile.rs:643-645"]
        BIND["each bind sent private and non-recursive<br/>crates/stratum-runner/src/docker.rs:223-230"]
    end
    subgraph tenant["Tenant daemon"]
        WK["workspace worker, one per member<br/>binds source at destination"]
    end
    FILE --> HCHK
    FILE --> PRJ
    DEF --> FLAGS
    PRJ --> FLAGS
    FLAGS --> LOAD --> SETTLE --> SWEEP
    SETTLE --> ENS --> SOCK --> SPEC --> BIND --> WK
    SWEEP -.-> WK
```

**What it shows.** There is one new module, `projects.rs`, and the rest is wiring in the runner. `ProjectMounts` can be built only by `parse` or `load`, so every entry the rest of the runner holds has passed every check (`crates/stratum-runner/src/projects.rs:526-532`). An entry is read from the runner in exactly one place when a worker is made, `bind_mounts(owner)`, which filters by member (`crates/stratum-runner/src/projects.rs:659-665`). The spec function reads the list in one place, after the fixed mounts, so no destination can sit under a fixed mount (`crates/stratum-runner/src/profile.rs:643-645`). The compose files are two: the defaults file always passes both flags, empty when the variables are unset, and the override only adds the read-only bind of the file (`crates/stratum-e2e/tests/e2e/compose.rs:2363-2402`).

**Why it is this way.** Which host paths a workspace sees is a host decision, so the file is in neither node policy nor the admin API and no store, controller or wire change is needed (`docs/design/ADR.md:101`). The runner never mounts the project directories itself; it names each host path to the tenant daemon when it creates that member's workspace (`deploy/tenant-compose.projects.yml:10-13`).

**Invariant:** the project binds enter a worker through one field of the workspace socket set, and only the workspace spec reads it, so a job, a wipe or a check container carries none (`crates/stratum-runner/src/profile.rs:436`, `crates/stratum-runner/src/profile.rs:645`).

**Invariant:** with both flags empty the runner returns an empty list before reading anything, so a node without the feature behaves as before (`crates/stratum-runner/src/cli.rs:538-540`).

**Invariant:** each entry is one bind, read-only unless the entry says `rw`, and carries `PrivateNonRecursive`, so a filesystem mounted beneath a source on the host is not carried in (`crates/stratum-runner/src/projects.rs:151-157`).

## FLOW-14.2 From the operator's file to a mount in the workspace

```mermaid
sequenceDiagram
    participant OP as Operator as root
    participant HC as check-project-mounts
    participant CO as Compose
    participant RU as Runner
    participant DA as Tenant daemon
    participant EN as Ensure caller
    OP->>OP: write the file, root-owned 0644, outside etc and run (docs/project-mounts.md:85)
    OP->>HC: run on the host with the runner path flags and tenant home (crates/stratum-runner/src/cli.rs:730)
    HC->>HC: load, owner, ancestors, then each source on disk (crates/stratum-runner/src/cli.rs:731-734)
    OP->>CO: up with the defaults and projects files (deploy/tenant-compose.projects.yml:5-8)
    CO->>RU: start with both flags and the read-only file bind (deploy/tenant-compose.defaults.yml:97-98)
    RU->>RU: read the file, check form and relations (crates/stratum-runner/src/cli.rs:554)
    RU->>RU: owner as seen must be host root (crates/stratum-runner/src/cli.rs:569)
    RU->>DA: ask for the daemon data root (crates/stratum-runner/src/cli.rs:880)
    RU->>RU: refuse any source in or over it (crates/stratum-runner/src/cli.rs:884)
    RU->>DA: list workers labelled this node and workspace (crates/stratum-runner/src/docker.rs:521)
    alt a worker's project binds differ from the file
        RU->>DA: force remove it, hold its owner if that fails (crates/stratum-runner/src/workspaces.rs:205)
    end
    RU->>RU: bind runner.sock and serve (crates/stratum-runner/src/cli.rs:1048)
    EN->>RU: ensure for one member (crates/stratum-runner/src/workspaces.rs:329)
    RU->>RU: build the spec with that member's binds (crates/stratum-runner/src/workspaces.rs:437)
    alt a worker exists with equal bind mounts
        RU-->>EN: reused true (crates/stratum-runner/src/workspaces.rs:391)
    else a worker exists with other mounts
        RU->>DA: force remove it, then create (crates/stratum-runner/src/workspaces.rs:403)
    end
    RU->>DA: create and start the worker (crates/stratum-runner/src/workspaces.rs:411)
    DA-->>RU: refuses when a source is missing on the host (crates/stratum-runner/src/docker.rs:469)
    RU-->>EN: 409 mount_source_missing, field mount (crates/stratum-runner/src/workspaces.rs:506)
    Note over RU,DA: the runner names host paths and never opens them
```

**What it shows.** Every refusal that the runner can make on its own, a bad file, a bad owner, a source in the data root, comes before `runner.sock` is bound, so a refused file stops the node's runner and never serves part of a list (`crates/stratum-runner/src/cli.rs:973-975`, `crates/stratum-runner/src/cli.rs:1041-1048`). The start sweep runs whether or not a file exists, because deleting the file is itself a revocation and the runner keeps no record of an earlier one (`docs/expectations/project-mounts.md:91`). The runner logs that sources were not checked on disk unless the host check was run (`crates/stratum-runner/src/cli.rs:1084-1089`). The create refusal is the first the runner sees of a missing source; the member is told only which service lacks the directory, and the cause is logged (`crates/stratum-runner/src/workspaces.rs:480-488`).

**Why it is this way.** The data root is known only to the tenant daemon, so it is asked at start and not guessed (`crates/stratum-runner/src/projects.rs:241-255`). A worker is not made without the mount a spec asks for, because one that lacked it would differ from every later spec and be replaced on each attach (`crates/stratum-runner/src/workspaces.rs:480-484`).

**Invariant:** a worker is never reused when its bind mounts differ from the spec the current configuration gives, for any mount and not only a project mount (`crates/stratum-runner/src/workspaces.rs:386-392`).

**Invariant:** `ensure_workspace` and the attach path each call `release_held` for the owner before anything else acts on its workspace, so a held worker is retried and refuses first (`crates/stratum-runner/src/workspaces.rs:340`, `crates/stratum-runner/src/workspaces.rs:588`).

**Debt:** the start sweep compares only project binds, because the fixed mounts depend on the slot and a start does not check the slot; a worker whose fixed mounts differ waits for the member's next ensure (`crates/stratum-runner/src/workspaces.rs:152-155`).

## FLOW-14.3 The runner's refusals, in the order the code makes them

```mermaid
flowchart TB
    START["load: file path as the runner sees it<br/>crates/stratum-runner/src/projects.rs:546"]
    F1{"symlink, not a regular file, over 64 KiB,<br/>writable by group or others, or not UTF-8?<br/>crates/stratum-runner/src/projects.rs:718-739"}
    F2{"unknown key, bad TOML, or version other than 1?<br/>crates/stratum-runner/src/projects.rs:508-603"}
    E1{"member is not did:nostr and 64 lower-case hex,<br/>or mode not ro or rw?<br/>crates/stratum-runner/src/projects.rs:903-907"}
    E2{"source not absolute and normalised, one component,<br/>a home directory, under a system root,<br/>or a dot component?<br/>crates/stratum-runner/src/projects.rs:974-990"}
    E3{"source equals, lies under or contains a protected path:<br/>the runner's own paths, the file and its directory?<br/>crates/stratum-runner/src/projects.rs:994-1004"}
    E4{"destination badly formed, or equals, lies under<br/>or contains a reserved path?<br/>crates/stratum-runner/src/projects.rs:1007-1018"}
    E5{"more than 16 entries for this member?<br/>crates/stratum-runner/src/projects.rs:619-624"}
    E6{"against earlier entries: same or nested destination,<br/>same source for one member, nested source for any,<br/>one source shared by two members when either is rw?<br/>crates/stratum-runner/src/projects.rs:1021-1051"}
    OWN{"owner the runner sees may not be host root?<br/>crates/stratum-runner/src/cli.rs:569"}
    DR{"a source lies in or over the daemon data root?<br/>crates/stratum-runner/src/cli.rs:884"}
    REF["refused: message names the file, entry number,<br/>member prefix and source, and the runner does not bind its socket<br/>crates/stratum-runner/src/projects.rs:490-503"]
    OK["accepted: entries in file order, one list for the process<br/>crates/stratum-runner/src/projects.rs:628-631"]
    START --> F1 --> F2 --> E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> OWN --> DR --> OK
    F1 -->|yes| REF
    F2 -->|yes| REF
    E1 -->|yes| REF
    E2 -->|yes| REF
    E3 -->|yes| REF
    E4 -->|yes| REF
    E5 -->|yes| REF
    E6 -->|yes| REF
    OWN -->|yes| REF
    DR -->|yes| REF
```

**What it shows.** The order is the code's: file metadata first, then the TOML shape, then each entry in turn, then its relation to the entries before it, then, in the caller, the owner and the daemon's data root. The first fault wins, and it is reported with the entry number (`crates/stratum-runner/src/projects.rs:608-619`). The file itself is refused if it is a symlink where the runner examines it directly (`crates/stratum-runner/src/projects.rs:720-722`); a symlink inside a source is not examined by the runner at all, only by the host check (FLOW-14.4). The entry cap is counted after the entry's own fields pass (`crates/stratum-runner/src/projects.rs:619-624`). The protected paths the runner knows are the lease bridge, the slot root, the workspace sockets and directories, the floor file, the member directory roots, and the project mounts file and its directory by host path (`crates/stratum-runner/src/cli.rs:518-526`).

**Why it is this way.** Nested sources are refused across members because, through a read-write outer bind, a member could swap a component of an inner path for a link and redirect the inner bind the next time it is made. A source shared read-write by two members is refused because either could plant a git hook that runs in the other's workspace (`crates/stratum-runner/src/projects.rs:1035-1048`).

**Invariant:** a source under `/proc`, `/sys`, `/dev`, `/run`, `/etc`, `/boot`, `/root`, `/usr`, `/bin`, `/sbin`, `/lib*`, `/var`, `/opt` or `/tmp`, or with a dot component, is refused whatever else is true (`crates/stratum-runner/src/projects.rs:61-65`, `crates/stratum-runner/src/projects.rs:982-990`).

**Invariant:** every key of the file and of an entry is refused when unknown, so a misspelt safety key cannot be ignored (`crates/stratum-runner/src/projects.rs:508`, `crates/stratum-runner/src/projects.rs:517`).

**Invariant:** two members may name one source only when both entries are `ro` (`crates/stratum-runner/src/projects.rs:1044-1048`).

**Tension:** the tenant user's home is protected by the runner only when the daemon's data root sits at the rootless default `<home>/.local/share/docker`; the runner is not told the home, so an `rw` source beside the data root is caught only if the operator gave the host check `--tenant-home` (`crates/stratum-runner/src/projects.rs:249-253`, `docs/expectations/project-mounts.md:82`).

## FLOW-14.4 What only the host check sees: ownership, ancestors and symlinks

```mermaid
flowchart TB
    subgraph hostcheck["check-project-mounts, run as root on the host"]
        H0["load with the runner's protected paths, plus the<br/>file as a canonical path, daemon data roots<br/>and the tenant home as given and canonical<br/>crates/stratum-runner/src/cli.rs:692-714"]
        H1{"file not owned by uid 0,<br/>by symlink_metadata?<br/>crates/stratum-runner/src/projects.rs:748-760"}
        H2{"an ancestor of the file, as given or canonical,<br/>not root's or writable by group or others?<br/>crates/stratum-runner/src/projects.rs:855-880"}
        H3{"a component of the source is missing,<br/>unexaminable, or a symbolic link?<br/>crates/stratum-runner/src/projects.rs:1055-1074"}
        H4{"source not a directory, or not its own<br/>canonical path?<br/>crates/stratum-runner/src/projects.rs:1076-1090"}
        HOK["prints each entry and exits 0<br/>crates/stratum-runner/src/cli.rs:735-755"]
        H0 --> H1 --> H2 --> H3 --> H4 --> HOK
    end
    subgraph runnerown["runner at start, in its container"]
        R0{"uid_map is exactly the identity map?<br/>crates/stratum-runner/src/projects.rs:812-824"}
        R1["accept only uid 0"]
        R2["accept only the overflow uid, host root's face<br/>in a user namespace, and also when the map is unreadable"]
        R3["owner may be host root, but this cannot tell it from<br/>another unmapped host user<br/>crates/stratum-runner/src/projects.rs:796-807"]
        R0 -->|yes| R1 --> R3
        R0 -->|no or unreadable| R2 --> R3
    end
    REFUSE["any yes: refused, naming the entry, exit non-zero<br/>crates/stratum-runner/src/cli.rs:730"]
    H1 -->|yes| REFUSE
    H2 -->|yes| REFUSE
    H3 -->|yes| REFUSE
    H4 -->|yes| REFUSE
```

**What it shows.** Ownership is judged twice, by two different observers. On the host, root's files are uid 0 and the check is exact. In the runner's container under a rootless daemon, host root is not mapped and shows as the overflow uid, uid 0 is the tenant user, and any other uid is a subordinate uid a container may run as, so the runner accepts only the overflow uid there; without a user namespace it accepts only uid 0 (`crates/stratum-runner/src/projects.rs:772-792`). A map that cannot be read is not evidence of the identity map and gets the stricter rule, with a warning logged (`crates/stratum-runner/src/cli.rs:555-566`). The source walk uses `symlink_metadata` on every prefix of the path, the last component included, so a link anywhere is refused rather than followed (`crates/stratum-runner/src/projects.rs:1055-1074`).

**Why it is this way.** The runner in its container cannot see the sources, the file's real owner or the host's links; what it can do is rule out an owner host root could not show as (`docs/project-mounts.md:98`). A file with a writable ancestor can be replaced by whoever can write that directory, so both the given and the canonical path of every ancestor are walked, and a link on the way is no way round (`crates/stratum-runner/src/projects.rs:848-851`).

**Invariant:** the host check and the runner use the same loading code and the same protected-path list for the flags they share, so a source the runner would refuse is refused by the check too (`crates/stratum-runner/src/cli.rs:731`, `crates/stratum-runner/src/cli.rs:554`).

**Tension:** the runner's start never runs the host check. A source that is missing, is a file or has a symlink component is found only when someone runs the check or when the daemon refuses the create at the member's next ensure; the runner says so in its start log (`crates/stratum-runner/src/cli.rs:1084-1089`, `docs/design/ADR.md:101`).

**Tension:** the rules compare sources as paths, so one directory reachable by two unrelated-looking host paths (a second bind mount of it) defeats the shared-source and nesting rules, and neither the runner nor the host check can see it (`docs/project-mounts.md:55`).

**Tension:** a destination is checked as text. The daemon resolves it inside the image, so a top-level symbolic link in a workspace image would let a destination land in a reserved tree. The contract rests this on a test that the Dockerfile makes no link and on PM31, which checks the built image on a host (`docs/expectations/project-mounts.md:38`).

## FLOW-14.5 States of a member's workspace worker and of a held owner

```mermaid
stateDiagram-v2
    [*] --> NoWorker
    NoWorker --> Current: ensure creates it with the owner's binds, crates/stratum-runner/src/workspaces.rs:411
    Current --> Current: ensure finds equal bind mounts, reused true, crates/stratum-runner/src/workspaces.rs:386-392
    Current --> Stale: file or a mount flag changes, binds differ from the grant, crates/stratum-runner/src/profile.rs:883
    Stale --> NoWorker: start sweep force removes it, crates/stratum-runner/src/workspaces.rs:205
    Stale --> NoWorker: ensure replaces it, crates/stratum-runner/src/workspaces.rs:403-409
    Stale --> NoWorker: attach finds other mounts and removes it, crates/stratum-runner/src/workspaces.rs:625
    Stale --> Held: the daemon will not remove it, crates/stratum-runner/src/workspaces.rs:245-265
    Held --> NoWorker: next ensure or attach retries and it goes, crates/stratum-runner/src/workspaces.rs:292-306
    Held --> Held: retry fails, 409 workspace_unavailable field container, crates/stratum-runner/src/workspaces.rs:312-317
```

**What it shows.** The three ways a stale worker leaves are the start sweep, an ensure that replaces it and an attach that finds it; all three use a forced removal, so a kill that fails cannot leave it in place (`crates/stratum-runner/src/workspaces.rs:245-248`). A worker the daemon will not remove puts only its owner in the held map, refused at ensure and attach with 409 `workspace_unavailable` and `field` `container`, before any worker is made or exec run; every other member is served (`crates/stratum-runner/src/workspaces.rs:56-72`). `project_bind_changes` sorts a differing destination into revoked (the worker holds more than the file grants) or added (the file grants more than the worker holds), and the start log reads as a warning for the first and as information for the second, since a worker that only predates a new grant is no revocation (`crates/stratum-runner/src/workspaces.rs:94-116`). A worker whose inspect fails, or whose owner label cannot be read, counts as stale because its mounts cannot be shown to be granted (`crates/stratum-runner/src/workspaces.rs:193-203`).

**Why it is this way.** Refusing the start for one stubborn worker would not end its access and would take every other member's service with it (`docs/expectations/project-mounts.md:88`).

**Invariant:** the sweep touches only a container whose node label is this node's and whose role is the workspace role, checked again in the runner after the daemon's filter, so a job or another node's container is never inspected or removed (`crates/stratum-runner/src/workspaces.rs:237-241`, `crates/stratum-runner/src/docker.rs:526-533`).

**Invariant:** the start refuses in two cases only: the daemon will not give its data root, or will not answer the filtered list (`crates/stratum-runner/src/workspaces.rs:136-140`, `crates/stratum-runner/src/workspaces.rs:175`).

**Debt:** the held map is process memory. A restarted runner forgets it and the next start sweep finds the worker again, which is the intended recovery, but until then no refusal protects the owner from the stale worker's presence (`crates/stratum-runner/src/service.rs:280`).

**Open:** the sweep treats every failed inspect of a listed worker as unreadable, so a transient daemon fault at start can force-remove a worker that is current; the member loses its sessions and processes, not its files. Recorded as follow-up FU1 (`crates/stratum-runner/src/docker.rs:551-560`, `docs/expectations/project-mounts.md:96`).

**Open:** one listed container whose ID does not parse fails the whole list, and so refuses the start under the list rule. Recorded as follow-up FU3 (`crates/stratum-runner/src/docker.rs:545-547`, `docs/expectations/project-mounts.md:97`).

## FLOW-14.6 Trust boundary: host paths and the workspace

```mermaid
flowchart TB
    subgraph rootzone["Host root"]
        HFILE["the file, root-owned, readable to the runner<br/>docs/project-mounts.md:85"]
        HSRC["source directories and the data root of the tenant daemon"]
    end
    subgraph runnerzone["Runner container, no view of host paths"]
        RUN["reads the file through one read-only bind, never<br/>opens a source, names each path to the daemon<br/>deploy/tenant-compose.projects.yml:36-44"]
        PROT["protects its own paths, the file and its directory,<br/>the data root as the daemon reports it<br/>crates/stratum-runner/src/cli.rs:520-526"]
    end
    subgraph daemonzone["Tenant daemon, run by the tenant user"]
        DAEMON["binds each source into the worker<br/>crates/stratum-runner/src/docker.rs:223-230"]
    end
    subgraph wszone["Member's workspace worker, uid 65532"]
        WORK["sees each destination, read-only unless rw<br/>docs/project-mounts.md:102"]
    end
    subgraph outside["Cannot reach the file or the list"]
        MEM["member request, administrator API, node policy,<br/>controller<br/>docs/expectations/project-mounts.md:15"]
    end
    HFILE -->|read only bind| RUN
    RUN -->|host paths by name| DAEMON
    HSRC -.->|bound by the daemon| DAEMON
    DAEMON -->|binds| WORK
    PROT -.-> RUN
    MEM -.->|no route| HFILE
    WORK -.->|source never equals file or its directory| HFILE
```

**What it shows.** The file lives where only host root writes. The runner reads it through a read-only bind and cannot change it; no source may equal, lie under or contain the file or its directory, so a writable bind cannot reach it from the workspace (`crates/stratum-runner/src/projects.rs:206-218`). The runner trusts the owner it sees only as far as host root can be told from the tenant user, and leaves the rest to the host check (`docs/project-mounts.md:32`). The tenant daemon is run by the tenant user, who controls every member's containers, so an `rw` source inside that user's home would run code as them; the source rules protect the home and the data root for that reason (`docs/project-mounts.md:42-43`). Inside the workspace the processes run as a subordinate uid, so what a source holds is readable or writable only if the operator granted that uid access, and files a member writes belong on the host to that uid (`docs/project-mounts.md:102-105`).

**Why it is this way.** The mount is the boundary: a workspace has no network, no socket to the file and no view of the host beyond what the daemon binds. There is no `nosuid` or `nodev` on a Docker bind; `no-new-privileges` and dropped capabilities cover the first, and nothing covers `nodev`, so a device node already in a source can be opened if its permissions allow (`docs/expectations/project-mounts.md:17`).

**Invariant:** the file's host path and its directory are protected whenever the runner has a file, and the runner refuses to start with a file but no host path for it (`crates/stratum-runner/src/cli.rs:541-546`, `crates/stratum-runner/src/cli.rs:522-524`).

**Tension:** read-write grants give a member write access to a checkout whose `.git/config`, hooks and build scripts later run in other contexts. A source once `rw` for one member and later granted to another still holds whatever the first left there; the code cannot see that and the guide says to review or re-clone (`docs/project-mounts.md:56`).

**Tension:** the file's mode must be readable by the runner as the tenant user, so the guide recommends `0644` and every local account can read which member has which host directory; the narrower `0640` with the tenant user's group has not been run on a host (`docs/project-mounts.md:86-87`).

## FLOW-14.7 Multi-repo workspaces, as far as built in code

```mermaid
flowchart TB
    IMG["image build: WITH_META defaults to 0,<br/>1 builds meta from a pinned commit<br/>deploy/Dockerfile.workspace.workhorse:41"]
    STG["stage: fetch the 40-character commit, compare it,<br/>cargo build locked, install four binaries<br/>deploy/Dockerfile.workspace.workhorse:62-69"]
    ENV["ENV META_DATA_DIR and META_WORKTREES<br/>deploy/Dockerfile.workspace.workhorse:158-159"]
    ATT["attach script makes the two directories when meta-mcp is present<br/>deploy/workspace/stratum-workspace-attach.sh:93-96"]
    FEAT["profile feature meta, requires meta and meta-mcp on the path<br/>deploy/workhorse/profile.toml:123-124"]
    JUDGE["judge_features: a failed requirement omits the feature whole<br/>crates/stratum-skills/src/project.rs:262-292"]
    GRANT["harness starts tool-filter with grant read only<br/>deploy/workhorse/profile.toml:128-137"]
    NEED["filter refuses to start if either variable is unset or empty<br/>crates/stratum-skills/src/filter.rs:700-705"]
    CALL["a call to a tool outside the grant is answered by the filter<br/>with isError and never forwarded<br/>crates/stratum-skills/src/filter.rs:331-351"]
    MCP["meta-mcp, started by the filter in the workspace"]
    IMG --> STG --> ENV --> ATT
    ENV --> FEAT --> JUDGE --> GRANT --> NEED --> MCP
    NEED --> CALL
    GRANT -.- GAP["not in code: a gate on worktree hooks or on plugins in a cloned workspace<br/>docs/multi-repo-workspaces.md:72-73"]
```

**What it shows.** Multi-repo is entirely an image-and-profile feature. The binaries come from one commit built `--locked` only when `WITH_META=1`; the profile declares the feature and the projector applies it only where the commands exist (`deploy/Dockerfile.workspace.workhorse:62-69`, `crates/stratum-skills/src/project.rs:262-292`). What a harness may do through MCP is decided in the process the harness starts, not in a harness's own settings, so it is the same in all four harnesses (`docs/multi-repo-workspaces.md:58`). Its sets and plugin folder live under `/workspace`, and a project-mounts destination can never be under `/workspace`, so the two features share no path and no code (`crates/stratum-runner/src/projects.rs:69-71`, `docs/multi-repo-workspaces.md:33-35`). A linked git worktree used through project mounts is a different mechanism, two sibling `rw` entries at their own paths (`docs/project-mounts.md:129-132`).

**Why it is this way.** meta runs `worktree.hooks` from a cloned `.meta.yaml` with `sh -c`, and starts any `.meta/plugins` executable it finds; at the pinned commit it has no setting that stops either, so the feature offers advice, not a switch (`docs/multi-repo-workspaces.md:72-82`). The `read` group is Stratum's own judgement, since the server marks no tool read-only (`docs/multi-repo-workspaces.md:60`).

**Invariant:** the filter refuses a call to an ungranted tool in the filter itself, before the server sees it, and the answer names the tool and its group (`crates/stratum-skills/src/filter.rs:331-351`, `crates/stratum-skills/src/filter.rs:240-247`).

**Invariant:** only the group `read` is granted by the shipped profile, because the profile's argument list names no other (`deploy/workhorse/profile.toml:132`).

**Drift:** the image definition says the stage is `NOT YET BUILT` and written, not run (MR11); the guide records the stage built and four binaries installed on a labelled overlay at `0.1.0-alpha.19`, not the release image (`deploy/Dockerfile.workspace.workhorse:28-29`, `docs/multi-repo-workspaces.md:7`).

**Drift:** the groups file says its 26 tool names were read from meta's source and are to be confirmed against the pinned build; the guide records `--audit` exiting 0 on the host run (`deploy/workhorse/meta-tools.toml:7-10`, `docs/multi-repo-workspaces.md:14`).

**Tension:** the grant is not a sandbox. An agent with a shell can run `meta git push`, `meta exec` or plain `git push`, and a hook in a cloned configuration runs in a `noexec` workspace because it is a shell string (`docs/multi-repo-workspaces.md:64`, `docs/multi-repo-workspaces.md:72`).

**Open:** no real harness was in the image used for the host run, egress was off, and a plugin that runs in a member's own workspace was not exercised, so MR13, MR14, MR17, MR18 and the plugin half of MR16 remain host cases (`docs/multi-repo-workspaces.md:105`).

## Register: what is accepted and what is waiting

**Open:** four project-mounts cases need a real tenant daemon and are not run: PM22 (a repository and its linked worktree, both `rw`, `git status` works and a build writes), PM23 (the files survive the workspace being recreated), PM24 (a `ro` entry refuses writes, a host mount beneath a source is not visible, `findmnt` shows the mode, a later job sees none) and PM31 (the file at modes `0644` and `0640` read, `0600` refused, the owner rules under the real daemon, no top-level image link outside the reserved trees, a recreate with an unchanged file removes no worker). D17 is accepted only after they pass, so the roadmap box stays open (`docs/expectations/project-mounts.md:103-106`, `docs/design/roadmap.md:20`).

**Drift:** the decision text names only PM22 to PM24 as the acceptance cases, and its amendment, the roadmap and the contract header add PM31 (`docs/design/ADR.md:101`, `docs/design/ADR.md:103`, `docs/expectations/project-mounts.md:7`).

**Drift:** the operator guide says the contract is PM1 to PM35, and the contract at this revision runs to PM36 (`docs/project-mounts.md:5`, `docs/expectations/project-mounts.md:92`).

**Open:** the guide says a non-recursive bind of a directory with a mount beneath it may be refused by a rootless daemon's kernel, which would fail the workspace create with 502 `daemon_error`; the answer is left to the host run (`docs/project-mounts.md:62`).
