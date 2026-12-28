---
id: NODE-06
title: The stratum-runner and the fake container engine
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md, ../stratum/docs/crates/stratum-runner.md]
adrs: [D05, D08, D17]
sources:
  - ../stratum/crates/stratum-runner/Cargo.toml
  - ../stratum/crates/stratum-runner/src/main.rs
  - ../stratum/crates/stratum-runner/src/cli.rs
  - ../stratum/crates/stratum-runner/src/server.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-runner/src/validate.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/refusal.rs
  - ../stratum/crates/stratum-runner/src/backend.rs
  - ../stratum/crates/stratum-runner/src/docker.rs
  - ../stratum/crates/stratum-runner/src/fake.rs
  - ../stratum/crates/stratum-runner/src/cgroup.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/slots/ops.rs
  - ../stratum/crates/stratum-work-wire/src/runner.rs
  - ../stratum/crates/stratum-work-wire/src/ids.rs
  - ../stratum/crates/stratum-work-wire/src/lease.rs
  - ../stratum/crates/stratum-fake-docker/Cargo.toml
  - ../stratum/crates/stratum-fake-docker/src/lib.rs
  - ../stratum/crates/stratum-fake-docker/src/options.rs
  - ../stratum/crates/stratum-fake-docker/src/control.rs
  - ../stratum/crates/stratum-fake-docker/src/docker.rs
  - ../stratum/crates/stratum-fake-docker/src/engine.rs
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/expectations/step-4f.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/crates/stratum-runner.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/03-the-runner.md` (WK-03) and `docs/diagrams/estate/05-test-and-gate-system.md` (ES-05)."
---

## For developers

`stratum-runner` is the unpublished crate and binary that runs on the tenant daemon, the second, rootless container daemon that owns every job container (`crates/stratum-runner/Cargo.toml:4`, `docs/expectations/step-3b.md:98`). It is the only crate in the workspace that links `bollard`, so the controller never does (`crates/stratum-runner/Cargo.toml:44`). It serves one Unix socket, `runner.sock`, to the controller. The controller sends the facts of a create; the runner builds every container itself from a profile fixed in its code (`crates/stratum-runner/src/profile.rs:77`, `docs/expectations/step-3b.md:411`).

The binary has grown beyond the job runner of Step 3b-2. It is now also the keeper of the workspace slots, the owner of the interactive workspace workers, the maker of the egress bridge directory a job may mount, and the holder of the operator's project mounts, and it has four sub-commands besides `serve` (`crates/stratum-runner/src/main.rs:42`). This topic draws the job path in full: what `serve` checks, which routes the socket takes, the order of effects inside one create, the fixed job profile, limit verification, per-owner ordering, stop, stop-owner, list and delete, and the fake engine in `stratum-fake-docker`. The other duties are drawn in their own topics and are cited here by id: slots and workspace workers in FLOW-08, project mounts in FLOW-14, a job's egress mount in FLOW-13 and the proxy behind it in NODE-14.

The wire types and the blocking client for `runner.sock` live in `stratum-work-wire`, which the controller links instead of the runner (`crates/stratum-work-wire/src/runner.rs:1054`). The 32-hex identifiers it shares with the proxy and the controller are one macro (`crates/stratum-work-wire/src/ids.rs:62`, `crates/stratum-work-wire/src/lease.rs:14`).

Step 3b-2 shipped in alpha.4 and ran on two rootless daemons in the [host trial](https://github.com/DreamLab-AI/stratum/blob/7b9c652/docs/evidence/step-3/step-3b2-host-trial.md). Not covered here: the controller's side of each call (NODE-09), the proxy the job talks to (NODE-07), the job library inside the container (NODE-08), the end-to-end flow (FLOW-07), and the tenant Compose project and host installer (DEP-02).

## For the business

The runner is the only part of the node that can start a program on the machine. For a job it starts only one kind: an application the administrator approved, as a container with no network, no extra privileges, a read-only disk, a small scratch area and fixed limits on processor, memory and process count. The node asks for a job; the runner decides how the container is built, and nothing in the request can change that. A job that has approved outbound access gets one more folder to talk through, and a job that was granted a member's workspace gets that workspace. It gets nothing else.

The same program also keeps each member's interactive workspace running, and it binds the host folders the operator has granted one named member into that member's workspace only. Those duties are described where they belong; what matters here is that they all pass through the one component that holds the container daemon.

It runs under a separate, unprivileged user with its own container daemon, so a misbehaving application, or a compromised runner, reaches that user's containers and nothing of the node's: no keys, no member data, no database.

Before a job's application can sign anything, the runner reads the limits the kernel actually applied to the container and kills the container if any differs from what was asked. The node then counts that attempt as failed. A runner that cannot reach its daemon says so, and the node treats every such answer as "outcome unknown", never as "stopped".

## NODE-06.1 Boot order of `stratum-runner serve`

```mermaid
flowchart TB
    A["parse flags, five sub-commands, serve is one<br/>crates/stratum-runner/src/main.rs:61"]
    B["ceilings from the flags, CPUs times 1000<br/>crates/stratum-runner/src/cli.rs:392"]
    C{"any ceiling zero?<br/>crates/stratum-runner/src/cli.rs:403"}
    F2["slot flags, workspace extras and the project<br/>mounts file read and refused on a fault<br/>crates/stratum-runner/src/cli.rs:970"]
    D{"cgroup root an existing directory?<br/>crates/stratum-runner/src/cli.rs:977"}
    BR{"egress bridge apart from the lease bridge,<br/>no workspace path reaching either?<br/>crates/stratum-runner/src/cli.rs:983"}
    E["connect to the tenant daemon socket<br/>crates/stratum-runner/src/cli.rs:994"]
    F["Runner.start asks the daemon its facts<br/>crates/stratum-runner/src/service.rs:368"]
    G{"live-restore off, cgroup v2, systemd driver,<br/>seccomp in the security options?<br/>crates/stratum-runner/src/service.rs:120"}
    SL["with slots: wipe image present and without<br/>volumes<br/>crates/stratum-runner/src/service.rs:414"]
    H["boot identifier drawn from the OS<br/>crates/stratum-runner/src/service.rs:374"]
    PM["project mounts settled, stale workspace<br/>workers removed, FLOW-14.2<br/>crates/stratum-runner/src/cli.rs:873"]
    SG["SIGTERM and SIGINT handlers installed<br/>crates/stratum-runner/src/cli.rs:1046"]
    I["bind runner.sock, then chmod 0660<br/>crates/stratum-runner/src/server.rs:392"]
    J["serve until a stop signal<br/>crates/stratum-runner/src/cli.rs:1057"]
    UN["on a clean stop remove the socket only if it is<br/>the file this process made<br/>crates/stratum-runner/src/server.rs:448"]
    X["refuse to start<br/>crates/stratum-runner/src/cli.rs:1017"]
    A --> B --> C
    C -- "yes" --> X
    C -- "no" --> F2 --> D
    D -- "no" --> X
    D -- "yes" --> BR
    BR -- "no" --> X
    BR -- "yes" --> E --> F --> G
    G -- "no" --> X
    G -- "yes" --> H --> SL --> PM --> SG --> I --> J --> UN
```

**What it shows.** The runner refuses to start on any ceiling of zero, a missing cgroup root, an egress bridge that holds or lies inside the lease bridge, or a daemon whose facts would break the profile: `live-restore` on, cgroup version other than 2, a driver other than `systemd`, or no seccomp (`crates/stratum-runner/src/service.rs:121`, `crates/stratum-runner/src/service.rs:124`, `crates/stratum-runner/src/service.rs:127`, `crates/stratum-runner/src/service.rs:134`). A runner with slots also needs the image of its one-off containers on the daemon, declaring no volume (`crates/stratum-runner/src/service.rs:419`, `crates/stratum-runner/src/service.rs:421`). The socket is bound only after those checks and the project-mount sweep pass (`crates/stratum-runner/src/cli.rs:1048`); a stale socket at the path is replaced and any other file refused (`crates/stratum-runner/src/server.rs:394`, `crates/stratum-runner/src/server.rs:395`).

**Why it is this way.** The contract's `info` route reports the daemon's cgroup version and driver, `live-restore` and security options (`docs/expectations/step-3b.md:536`), and the design review made `seccomp` required (`docs/expectations/step-3b.md:916`); the runner checks them before it serves, and requires a `chmod` after `bind()` because the kernel applies the process umask to a new socket (`docs/expectations/step-3b.md:128`). `live-restore` must be off so that a daemon restart kills every job container rather than leaving them running unseen (`docs/expectations/step-3b.md:232`). The signal handlers are installed before the bind so that a stop at any later moment still ends in a clean exit that removes the socket (`crates/stratum-runner/src/cli.rs:1043-1046`).

**Invariant:** the socket mode is 0660, set after `bind()` (`crates/stratum-runner/src/server.rs:53`, `crates/stratum-runner/src/server.rs:405`).

**Invariant:** a stopping runner removes the socket path only when its device and inode are those of the socket it bound, so a runner that started later at the same path keeps its own (`crates/stratum-runner/src/server.rs:448`, `crates/stratum-runner/src/server.rs:450`).

**Debt:** the contract has the runner restart with its daemon (`docs/expectations/step-3b.md:232`); nothing in the binary does that, which is left to the tenant Compose project (DEP-02).

## NODE-06.2 The routes on `runner.sock`

> **Superseded** by NODE-06.10 at 9e4b109 (frozen at 7b9c652).

```mermaid
flowchart TB
    R["router<br/>crates/stratum-runner/src/server.rs:172"]
    INF["GET /v1/info: boot, node, daemon, images,<br/>slots always empty<br/>crates/stratum-runner/src/service.rs:294"]
    IMG["GET /v1/images/ID: image_id and volumes,<br/>404 image_absent<br/>crates/stratum-runner/src/service.rs:314"]
    CRE["POST /v1/containers: create, NODE-06.3<br/>crates/stratum-runner/src/service.rs:325"]
    LST["GET /v1/containers, optional owner=HEX<br/>crates/stratum-runner/src/server.rs:130"]
    STP["POST /v1/containers/LEASE/stop<br/>crates/stratum-runner/src/service.rs:525"]
    DEL["DELETE /v1/containers/LEASE<br/>crates/stratum-runner/src/service.rs:639"]
    OWN["POST /v1/owners/PK/stop<br/>crates/stratum-runner/src/service.rs:560"]
    NR["other path: 404 not_found<br/>crates/stratum-runner/src/server.rs:183"]
    WM["wrong method: 405 bad_request<br/>crates/stratum-runner/src/server.rs:164"]
    ERR["daemon unreachable 503 daemon_unavailable,<br/>refused or unreadable 502 daemon_error<br/>crates/stratum-runner/src/refusal.rs:88"]
    R --> INF
    R --> IMG
    R --> CRE
    R --> LST
    R --> STP
    R --> DEL
    R --> OWN
    R --> NR
    R --> WM
    CRE -.-> ERR
    STP -.-> ERR
    OWN -.-> ERR
```

**What it shows.** Seven routes and two fallbacks. Every refusal is the Step 1 error shape built from static strings, so no request value is echoed (`crates/stratum-runner/src/server.rs:45`, `crates/stratum-runner/src/refusal.rs:12`). A malformed lease, image or owner parameter is 400 naming the field (`crates/stratum-runner/src/server.rs:58`, `crates/stratum-runner/src/server.rs:72`, `crates/stratum-runner/src/server.rs:115`). The list takes no query but `owner`.

**Why it is this way.** Contract revision 2 added the image route, so approval can read an image's volumes, and made `owner` optional on the list, so reconcile can list every container of the node (`docs/expectations/step-3b.md:809`). It also fixed the two daemon codes and that the controller treats both as an unknown outcome (`docs/expectations/step-3b.md:821`).

**Tension (contract vs code):** the contract's runner routes include `POST /v1/slots/{slot}/reserve` and `/wipe` (`docs/expectations/step-3b.md:529`); the router has no slot route and `info` always answers an empty slot list (`crates/stratum-runner/src/server.rs:174`, `crates/stratum-runner/src/service.rs:299`). Workspaces are Step 3b-3.

**Drift (contract vs code):** a wrong method is answered 405 with the code `bad_request` (`crates/stratum-runner/src/server.rs:163`, `crates/stratum-runner/src/server.rs:164`); the contract's code list for `runner.sock` has no 405.

## NODE-06.3 One create, from body to answer

```mermaid
sequenceDiagram
    participant CT as controller
    participant SV as create handler
    participant VA as parse and validate
    participant RN as Runner create
    participant DK as tenant daemon
    CT->>SV: POST /v1/containers, body at most 64 KiB (crates/stratum-runner/src/validate.rs:25)
    SV->>VA: bytes held zeroising, strict parse, unknown members refused (crates/stratum-work-wire/src/runner.rs:718)
    VA-->>SV: 400 naming the member, or a request (crates/stratum-runner/src/validate.rs:161)
    SV->>RN: body dropped and zeroised first (crates/stratum-runner/src/server.rs:168)
    RN->>RN: limits within ceilings, tmp below memory, slot in the list (crates/stratum-runner/src/validate.rs:277)
    RN->>RN: lease registered pending, then the owner's turn (crates/stratum-runner/src/service.rs:588)
    RN->>RN: past not_after on CLOCK_MONOTONIC, 409 create_expired (crates/stratum-runner/src/service.rs:591)
    RN->>RN: the rest runs in its own task to its end (crates/stratum-runner/src/service.rs:599)
    RN->>RN: with egress, make the lease's bridge directory, FLOW-13.6 (crates/stratum-runner/src/service.rs:624)
    RN->>RN: with a workspace, check the slot for this owner, FLOW-08.2 (crates/stratum-runner/src/service.rs:632)
    RN->>DK: inspect by name, an existing container must match labels and profile (crates/stratum-runner/src/service.rs:639)
    RN->>DK: image present and without volumes, else 409 (crates/stratum-runner/src/service.rs:659)
    RN->>DK: create from the fixed profile, not started (crates/stratum-runner/src/service.rs:674)
    RN->>DK: start by full ID (crates/stratum-runner/src/service.rs:682)
    RN->>RN: verify limits on the cgroup, NODE-06.5 (crates/stratum-runner/src/service.rs:688)
    RN-->>CT: name, ID, state, limits_verified (crates/stratum-work-wire/src/runner.rs:788)
```

**What it shows.** The body is parsed strictly and zeroised before any effect, because it carries the lease secret in the job's environment (`crates/stratum-runner/src/server.rs:160`). Validation runs before the owner lock (`crates/stratum-runner/src/service.rs:587`); the `not_after` check runs once the lock is held, so a create that waited too long behind another is refused with nothing begun (`crates/stratum-runner/src/service.rs:589`, `crates/stratum-runner/src/service.rs:591`). From then on the create runs to its end in a spawned task even if the caller goes away (`crates/stratum-runner/src/service.rs:605`). A create that asks for egress on a runner without an egress bridge is refused 409 before anything is made (`crates/stratum-runner/src/service.rs:616`). A same-named container with different labels or profile is 409 `container_identity_conflict` and left untouched (`crates/stratum-runner/src/service.rs:652`); a matching one is resumed (`crates/stratum-runner/src/service.rs:657`). A failed create or start removes what it made under the name, if it carries this node's label (`crates/stratum-runner/src/service.rs:678`, `crates/stratum-runner/src/service.rs:684`).

**Why it is this way.** The contract has every create carry `not_after`, the controller's monotonic reading plus a margin, and the runner refuse one received past it (`docs/expectations/step-3b.md:230`); the margin is 30 s (`crates/stratum-work-wire/src/lease.rs:189`). The comparison is strict (`crates/stratum-work-wire/src/lease.rs:246`). An environment name outside the fixed list is refused (`crates/stratum-work-wire/src/runner.rs:628`, `crates/stratum-runner/src/validate.rs:212`), as the contract requires (`docs/expectations/step-3b.md:411`). Whether a requested workspace slot is the owner's is decided under the owner's turn, not in validation, which only checks the slot is in the runner's list (`crates/stratum-runner/src/validate.rs:315`).

**Invariant:** a create body's parse failure never echoes the parser's text, and every parsed string is zeroised (`crates/stratum-runner/src/validate.rs:95`, `crates/stratum-runner/src/validate.rs:96`).

**Debt:** resuming an existing `created` container returns a start failure without removing it, unlike a fresh create (`crates/stratum-runner/src/service.rs:701`).

**Debt:** an existing container that has already exited is answered `limits_verified: false` with no cgroup read (`crates/stratum-runner/src/service.rs:709`); the controller fails that attempt as limits not applied (`crates/stratum-work-wire/src/runner.rs:798`).

**Debt:** the member list that names a failing member leaves out `egress`, so a create that carries `egress: true` and one other fault is answered `the body has an unknown member` instead of naming the member that failed (`crates/stratum-runner/src/validate.rs:52`, `crates/stratum-runner/src/validate.rs:126`, `crates/stratum-work-wire/src/runner.rs:744`).

## NODE-06.4 The fixed profile every job container gets

```mermaid
flowchart TB
    BS["build_spec, the only constructor of a job spec<br/>crates/stratum-runner/src/profile.rs:77"]
    subgraph ident["identity"]
        NM["name stratum-NODE16-LEASE<br/>crates/stratum-work-wire/src/runner.rs:229"]
        LB["labels org.stratum.node, owner, generation,<br/>installation, lease, profile job/1<br/>crates/stratum-runner/src/profile.rs:79"]
    end
    subgraph conf["confinement"]
        US["user 65532:65532<br/>crates/stratum-runner/src/profile.rs:39"]
        RO["read-only root, every capability dropped,<br/>no-new-privileges<br/>crates/stratum-runner/src/profile.rs:99"]
        NS["network none, IPC private, PID and cgroup<br/>namespaces private<br/>crates/stratum-runner/src/profile.rs:102"]
        HC["image health check disabled in the create body<br/>crates/stratum-runner/src/docker.rs:320"]
    end
    subgraph fs["filesystem"]
        MT["one bind, lease bridge LEASE at /run/stratum,<br/>read-only<br/>crates/stratum-runner/src/profile.rs:106"]
        TM["tmpfs /tmp, size tmp_bytes, noexec,<br/>nosuid, nodev<br/>crates/stratum-runner/src/profile.rs:112"]
        EG["with egress, one more read-only bind,<br/>label job/2, FLOW-13.6<br/>crates/stratum-runner/src/profile.rs:132"]
        WS["with a workspace, the slot at /workspace,<br/>read-only unless write, FLOW-08.2<br/>crates/stratum-runner/src/profile.rs:151"]
    end
    subgraph lim["limits"]
        ME["memory, swap equal to memory<br/>crates/stratum-runner/src/profile.rs:114"]
        CP["NanoCpus from millicpus, pids limit<br/>crates/stratum-runner/src/profile.rs:115"]
        LG["logging none, restart no<br/>crates/stratum-runner/src/profile.rs:117"]
    end
    BS --> ident --> conf --> fs --> lim
```

**What it shows.** Everything a container gets is decided here; the create body supplies only the lease, owner, generation, installation, image, limits, environment, an optional workspace slot and mode, and an optional egress flag (`crates/stratum-work-wire/src/runner.rs:719`). The daemon receives mounts, never `Binds`, and no `StorageOpt` (`crates/stratum-runner/src/docker.rs:44`, `crates/stratum-runner/src/docker.rs:237`); the image is named by ID (`crates/stratum-runner/src/docker.rs:306`). The environment is the one place the lease secret leaves the runner (`crates/stratum-runner/src/docker.rs:299`), and its debug form prints names only (`crates/stratum-runner/src/backend.rs:94`). The egress source is the runner's own bridge and the validated lease, never a path from the request (`crates/stratum-runner/src/profile.rs:128-131`).

**Why it is this way.** The contract fixes the profile in the runner's code (`docs/expectations/step-3b.md:412`), uses `--mount` and never `-v` because a rootless daemon would create a missing bind source, and never sets `StorageOpt` (`docs/expectations/step-3b.md:413`). The container name ties a container to one node and one lease, so the runner can find it again by name after a restart (`docs/expectations/step-3b.md:222`). The health check is switched off because a daemon passes a container's environment, the lease secret included, to a health check and keeps its output in inspectable history even with logging off (`crates/stratum-runner/src/docker.rs:316`).

**Invariant:** the runner only acts on a container whose `org.stratum.node` label is this node's DID (`crates/stratum-runner/src/service.rs:532`), and lists only by that label (`crates/stratum-runner/src/docker.rs:497`).

**Invariant:** the egress and workspace mounts are added after the fixed lease mount and only by `mount_egress` and `mount_workspace`, which take a path the runner formed and a mode already validated (`crates/stratum-runner/src/service.rs:628`, `crates/stratum-runner/src/service.rs:636`).

## NODE-06.5 Limit verification and the kill

```mermaid
flowchart TB
    S["started container<br/>crates/stratum-runner/src/service.rs:688"]
    E["expected: cpu.max from millicpus, memory.max,<br/>memory.swap.max 0, pids.max<br/>crates/stratum-runner/src/cgroup.rs:50"]
    R["read docker-ID.scope under the cgroup root,<br/>four files in order<br/>crates/stratum-runner/src/cgroup.rs:131"]
    M{"no mismatch and every file read?<br/>crates/stratum-runner/src/service.rs:727"}
    OK["limits_verified true<br/>crates/stratum-runner/src/service.rs:753"]
    K["kill the container<br/>crates/stratum-runner/src/service.rs:743"]
    KF{"kill succeeded?<br/>crates/stratum-runner/src/service.rs:743"}
    RI["state read again, limits_verified false<br/>crates/stratum-runner/src/service.rs:745"]
    UK["error up, outcome unknown<br/>crates/stratum-runner/src/service.rs:743"]
    S --> E --> R --> M
    M -- "yes" --> OK
    M -- "no" --> K --> KF
    KF -- "yes" --> RI
    KF -- "no" --> UK
```

**What it shows.** The runner reads the four limit files of the started container's own cgroup scope and compares each with the request (`crates/stratum-runner/src/cgroup.rs:60`, `crates/stratum-runner/src/cgroup.rs:145`). An unreadable file counts as not verified (`crates/stratum-runner/src/service.rs:735`). A container that fails is killed before the answer, so `false` means the runner has already stopped it (`crates/stratum-work-wire/src/runner.rs:798`). The scope name is built from a 64-hex container ID, so it cannot leave the cgroup root (`crates/stratum-runner/src/cgroup.rs:134`, `crates/stratum-runner/src/backend.rs:45`). The same check serves a resumed container and a fresh one (`crates/stratum-runner/src/service.rs:702`).

**Why it is this way.** The cgroup exists only once the container runs, so the contract has the limits read after start and before the signing window opens; the time between is the unverified interval it accepts (`docs/expectations/step-3b.md:427`, `docs/expectations/step-3b.md:428`). `memory.swap.max` is read because a daemon can apply memory without swap (`crates/stratum-runner/src/cgroup.rs:68`).

**Invariant:** no answer of `limits_verified: false` leaves a running container behind unless the kill itself failed, and that failure is returned as an error, never as a stopped container (`crates/stratum-runner/src/service.rs:741`, `crates/stratum-runner/src/service.rs:743`).

## NODE-06.6 Calls for one owner, in arrival order

```mermaid
flowchart TB
    C["create arrives, lease registered pending<br/>with its owner<br/>crates/stratum-runner/src/service.rs:588"]
    T["owner turn: the owner's FIFO mutex,<br/>entry made on first use<br/>crates/stratum-runner/src/service.rs:521"]
    SC["scoped list waits for the owner's turn<br/>crates/stratum-runner/src/service.rs:900"]
    UL["unscoped list waits once for each owner<br/>with a call in progress at that moment<br/>crates/stratum-runner/src/service.rs:903"]
    OO["stop and delete: owner from a pending create,<br/>else the container's owner label<br/>crates/stratum-runner/src/service.rs:778"]
    RL["turn released, owner entry pruned when idle<br/>crates/stratum-runner/src/service.rs:153"]
    C --> T
    OO --> T
    SC --> T
    T --> RL
    UL -.-> T
```

**What it shows.** Every call for one owner, create, stop, stop-owner, delete and a list scoped to that owner, waits its turn on one first-in-first-out lock (`crates/stratum-runner/src/service.rs:142`). A list of the whole node snapshots the owners whose calls are in progress and waits for each of those turns to finish, without blocking a new call for another owner (`crates/stratum-runner/src/service.rs:163`, `crates/stratum-runner/src/service.rs:904`). A stop that names a lease whose create is still queued resolves the owner from the pending entry, so it queues behind that create (`crates/stratum-runner/src/service.rs:779`, `crates/stratum-runner/src/service.rs:812`). The workspace ensure and attach calls take the same per-owner turn (`crates/stratum-runner/src/workspaces.rs:587`).

**Why it is this way.** Rule 2 of "What stopped means": the runner serialises calls per owner in arrival order, and a list for an owner waits for any create for that owner it has begun, so a list can never miss a container being made (`docs/expectations/step-3b.md:298`). The crate's own header states why the whole-node list does not hold every owner at once: one member's slow container start must never delay another member (`crates/stratum-runner/src/service.rs:11`).

**Invariant:** a create is registered pending before it waits for the lock, and the registration is removed only when the create's task has finished (`crates/stratum-runner/src/service.rs:588`, `crates/stratum-runner/src/service.rs:602`).

**Drift (docs vs code):** `docs/crates/stratum-runner.md:94` says a list of the whole node waits for every owner; the code waits for the owners with a call in progress when the list begins (`crates/stratum-runner/src/service.rs:903`).

## NODE-06.7 Stop, stop-owner, list and delete

```mermaid
flowchart TB
    subgraph stop["stop one lease"]
        S1["unknown lease 404, else container by name<br/>with this node's label<br/>crates/stratum-runner/src/service.rs:811"]
        S2["running: SIGTERM, 10 s grace, then SIGKILL,<br/>created: removed<br/>crates/stratum-runner/src/service.rs:794"]
        S3["state read again, answer state and exit code<br/>crates/stratum-runner/src/service.rs:816"]
    end
    subgraph owner["stop an owner"]
        O1["owner's containers by node and owner label<br/>crates/stratum-runner/src/service.rs:829"]
        O2["created or running ones stopped concurrently<br/>crates/stratum-runner/src/service.rs:848"]
        O3["any failure fails the call, else re-listed,<br/>exited workspace workers removed<br/>crates/stratum-runner/src/service.rs:867"]
    end
    subgraph del["delete"]
        D1["gone or unknown: empty answer<br/>crates/stratum-runner/src/service.rs:939"]
        D2["running: 409 conflict<br/>crates/stratum-runner/src/service.rs:946"]
        D3["otherwise removed without force,<br/>and the lease's egress directory with it<br/>crates/stratum-runner/src/service.rs:949"]
    end
    S1 --> S2 --> S3
    O1 --> O2 --> O3
    D1 --> D2 --> D3
```

**What it shows.** Stop uses a fixed 10 s grace (`crates/stratum-runner/src/profile.rs:45`, `crates/stratum-runner/src/docker.rs:566`). Stop-owner reports the owner's containers left afterwards, in any state (`crates/stratum-runner/src/service.rs:879`). Delete is idempotent and never forces a running container (`crates/stratum-runner/src/docker.rs:590`). A delete also removes the lease's directory of the egress bridge when the runner has one (`crates/stratum-runner/src/service.rs:950`). The list reads each container's lease, owner, generation, installation and slot from its labels and omits one whose labels do not parse or that carries a role label, which marks the runner's own wipe, check or workspace container (`crates/stratum-runner/src/service.rs:920`, `crates/stratum-runner/src/service.rs:978`).

**Why it is this way.** The contract's container lifecycle: stop sends SIGTERM then SIGKILL, and the runner removes a container only after the controller has read its exit code (`docs/expectations/step-3b.md:227`, `docs/expectations/step-3b.md:228`). A daemon 404 on stop or kill is success, because the container is already gone, and a 409 on kill is success because it is not running (`crates/stratum-runner/src/docker.rs:573`, `crates/stratum-runner/src/docker.rs:585`).

**Debt:** stop-owner leaves exited job containers in `remaining` and does not remove them, while it does remove an owner's exited workspace worker (`crates/stratum-runner/src/service.rs:871`, `crates/stratum-runner/src/service.rs:879`); one failed stop does not cancel the others, and the last failure is the answer (`crates/stratum-runner/src/service.rs:853`, `crates/stratum-runner/src/service.rs:856`).

## NODE-06.8 The container states the runner reports

```mermaid
stateDiagram-v2
    [*] --> created: create, crates/stratum-runner/src/service.rs:674
    created --> running: start, crates/stratum-runner/src/service.rs:682
    running --> exited: process ends or stop, crates/stratum-runner/src/docker.rs:363
    created --> absent: stop removes a never-started container, crates/stratum-runner/src/service.rs:797
    exited --> absent: delete after the exit code is read, crates/stratum-runner/src/service.rs:949
    running --> exited: limits not verified, killed, crates/stratum-runner/src/service.rs:743
```

**What it shows.** Four states on the wire (`crates/stratum-work-wire/src/runner.rs:767`), mapped from the daemon's: `running`, `paused`, `restarting` and `stopping` all read as running, and `exited`, `dead`, `removing` and `stopped` as exited (`crates/stratum-runner/src/docker.rs:357`, `crates/stratum-runner/src/docker.rs:363`). An exit code is reported only for an exited container (`crates/stratum-runner/src/docker.rs:371`). `created` and `running` are the states that may still run (`crates/stratum-work-wire/src/runner.rs:781`).

**Why it is this way.** "Stopped", for a scope, is the runner's list returning nothing in `created` or `running` (`docs/expectations/step-3b.md:74`); a daemon state the runner cannot read is refused as malformed rather than guessed (`crates/stratum-runner/src/docker.rs:368`).

## NODE-06.9 The fake container engine

```mermaid
flowchart TB
    FD["stratum-fake-docker, flags socket, state dir,<br/>cgroup root, images<br/>crates/stratum-fake-docker/src/options.rs:15"]
    BIND["leftover process groups swept, socket bound 0600<br/>crates/stratum-fake-docker/src/lib.rs:143"]
    DSP["one dispatcher, version prefix stripped,<br/>body at most 1 MiB<br/>crates/stratum-fake-docker/src/docker.rs:121"]
    API["Docker subset: info, images, create, start,<br/>stop, kill, delete, list, inspect<br/>crates/stratum-fake-docker/src/docker.rs:167"]
    REF["refuses Binds, swap below memory,<br/>a missing bind source, a bad name<br/>crates/stratum-fake-docker/src/docker.rs:320"]
    RUN["start runs the image's binary as a host process<br/>with the create's environment<br/>crates/stratum-fake-docker/src/engine.rs:754"]
    CG["writes cpu.max, memory.max, memory.swap.max,<br/>pids.max unless limits are withheld<br/>crates/stratum-fake-docker/src/engine.rs:825"]
    CTL["control routes under /_fake/v1: requests,<br/>behaviour, containers, held, release,<br/>inject-env, daemon-restart<br/>crates/stratum-fake-docker/src/control.rs:25"]
    REC["every Docker request recorded,<br/>SECRET values redacted<br/>crates/stratum-fake-docker/src/engine.rs:594"]
    OTH["any other call 501<br/>crates/stratum-fake-docker/src/docker.rs:198"]
    FD --> BIND --> DSP
    DSP --> API
    DSP --> CTL
    DSP --> OTH
    API --> REF
    API --> RUN --> CG
    API --> REC
```

**What it shows.** An unpublished binary that serves the Docker calls the runner makes, and nothing else (`crates/stratum-fake-docker/Cargo.toml:4`, `crates/stratum-runner/src/docker.rs:13`). A started container is a host process in its own process group, given `--lease-dir` when a bind targets `/run/stratum`, and likewise `--workspace-dir`, `--egress-dir`, `--report` and the member-directory flags for the other runner targets (`crates/stratum-fake-docker/src/engine.rs:806`, `crates/stratum-fake-docker/src/lib.rs:56`). Its cgroup files are written from the create's limits, or withheld or unlimited on request, so a test can make limit verification fail (`crates/stratum-fake-docker/src/engine.rs:69`). Hold points before and after create and start, and a simulated daemon restart that kills every running container, let a test place a crash between any two steps (`crates/stratum-fake-docker/src/engine.rs:86`, `crates/stratum-fake-docker/src/engine.rs:956`). A test can also queue environment entries for the next matching create, which reach the process and are not shown by inspect (`crates/stratum-fake-docker/src/control.rs:68`, `crates/stratum-fake-docker/src/engine.rs:678`).

**Why it is this way.** The work engine's crash points need a daemon whose timing a test controls, and the evidence that the runner never sends the lease secret anywhere but the environment needs a record of every call (`crates/stratum-fake-docker/src/engine.rs:517`). Control calls are answered before any recording, so they never appear in the record they are used to read (`crates/stratum-fake-docker/src/docker.rs:127`, `crates/stratum-fake-docker/src/docker.rs:148`). The runner also carries an in-process fake backend for its own unit tests, behind a feature never enabled in a shipped binary (`crates/stratum-runner/src/fake.rs:140`, `crates/stratum-runner/Cargo.toml:37`).

**Invariant:** the fake engine refuses `HostConfig.Binds` outright, so a runner that regressed to `-v` style binds fails every test that creates a container (`crates/stratum-fake-docker/src/docker.rs:326`).

**Open:** the fake engine runs jobs as the test's own user with no namespace, mount or network isolation (`crates/stratum-fake-docker/src/lib.rs:76`); everything NODE-06.4 confines is unproven until the host trial.

## NODE-06.10 The routes on `runner.sock`, current

```mermaid
flowchart TB
    R["router, eleven routes and two fallbacks<br/>crates/stratum-runner/src/server.rs:363"]
    subgraph jobs["job containers, NODE-06.3 to NODE-06.7"]
        INF["GET /v1/info: boot, node, daemon, images,<br/>and one entry for each configured slot<br/>crates/stratum-runner/src/service.rs:549"]
        IMG["GET /v1/images/ID: image_id and volumes,<br/>404 image_absent<br/>crates/stratum-runner/src/service.rs:566"]
        CRE["POST /v1/containers: create, NODE-06.3<br/>crates/stratum-runner/src/service.rs:586"]
        LST["GET /v1/containers, optional owner=HEX<br/>crates/stratum-runner/src/service.rs:898"]
        STP["POST /v1/containers/LEASE/stop<br/>crates/stratum-runner/src/service.rs:809"]
        OWN["POST /v1/owners/PK/stop<br/>crates/stratum-runner/src/service.rs:844"]
        DEL["DELETE /v1/containers/LEASE<br/>crates/stratum-runner/src/service.rs:938"]
    end
    subgraph egress["job egress, FLOW-13.6 and NODE-14.6"]
        EGP["POST /v1/egress/LEASE: make the lease's<br/>bridge directory, idempotent<br/>crates/stratum-runner/src/service.rs:965"]
    end
    subgraph slots["workspace slots, FLOW-08.2 and FLOW-08.3"]
        RSV["POST /v1/slots/SLOT/reserve<br/>crates/stratum-runner/src/slots/ops.rs:680"]
        WPE["POST /v1/slots/SLOT/wipe<br/>crates/stratum-runner/src/slots/ops.rs:843"]
    end
    subgraph wk["workspace workers, FLOW-08.6 and FLOW-14.5"]
        ENS["POST /v1/workspaces/ensure<br/>crates/stratum-runner/src/workspaces.rs:329"]
        ATT["GET /v1/workspaces/attach, Upgrade stratum-pty<br/>crates/stratum-runner/src/workspaces.rs:574"]
    end
    NR["other path: 404 not_found<br/>crates/stratum-runner/src/server.rs:243"]
    WM["wrong method: 405 bad_request<br/>crates/stratum-runner/src/server.rs:247"]
    ERR["daemon unreachable 503 daemon_unavailable,<br/>refused or unreadable 502 daemon_error<br/>crates/stratum-runner/src/refusal.rs:84"]
    R --> jobs
    jobs --> egress --> slots --> wk
    R --> NR
    R --> WM
    CRE -.-> ERR
    STP -.-> ERR
    OWN -.-> ERR
```

**What it shows.** The router adds four route families to the seven of Step 3b-2: egress preparation, the two slot routes, and workspace ensure and attach (`crates/stratum-runner/src/server.rs:369`, `crates/stratum-runner/src/server.rs:375`, `crates/stratum-runner/src/server.rs:377`). Every refusal is the Step 1 error shape built from static strings, so no request value is echoed (`crates/stratum-runner/src/server.rs:55`, `crates/stratum-runner/src/refusal.rs:9`); a wipe that stopped also lists the entry it stopped at (`crates/stratum-runner/src/server.rs:62`). A malformed lease, image, owner or slot parameter is 400 naming the field (`crates/stratum-runner/src/server.rs:132`, `crates/stratum-runner/src/server.rs:148`, `crates/stratum-runner/src/server.rs:192`, `crates/stratum-runner/src/server.rs:266`). The list takes no query but `owner` (`crates/stratum-runner/src/server.rs:202`). A slot or workspace body is read to at most 4 KiB (`crates/stratum-runner/src/server.rs:49`). What each of the slot, workspace and project-mount routes does is in FLOW-08 and FLOW-14, not here.

**Why it is this way.** Contract revision 2 added the image route, so approval can read an image's volumes, and made `owner` optional on the list, so reconcile can list every container of the node (`docs/expectations/step-3b.md:823`). It also fixed the two daemon codes and that the controller treats both as an unknown outcome (`docs/expectations/step-3b.md:835`). The egress route exists so the runner, not the egress service, makes the directory a job will mount (`docs/expectations/step-4f.md:501`).

**Invariant:** a wrong method is 405 and any other path 404, both from static text, and only the eleven routes reach a handler (`crates/stratum-runner/src/server.rs:379`, `crates/stratum-runner/src/server.rs:380`).

**Drift (contract vs code):** a wrong method is answered 405 with the code `bad_request` (`crates/stratum-runner/src/server.rs:249`, `crates/stratum-runner/src/server.rs:250`); the contract's code list for `runner.sock` has no 405.

**Drift (contract vs code):** the contract's runner route table lists nine routes (`docs/expectations/step-3b.md:536`, `docs/expectations/step-3b.md:543`); the router also serves `POST /v1/egress/{lease}`, `POST /v1/workspaces/ensure` and `GET /v1/workspaces/attach` (`crates/stratum-runner/src/server.rs:369`, `crates/stratum-runner/src/server.rs:377`, `crates/stratum-runner/src/server.rs:378`).

**Drift (docs vs code):** the crate page lists seven routes and says `slots` is always empty (`docs/crates/stratum-runner.md:77`, `docs/crates/stratum-runner.md:83`); the router has the two slot routes and `info` answers one entry for each configured slot (`crates/stratum-runner/src/server.rs:375`, `crates/stratum-runner/src/service.rs:557`).

## NODE-06.11 Trust boundary, what the runner holds and who may reach it

```mermaid
flowchart TB
    subgraph node["node side"]
        CTL["controller: holds the lease secret and sends it<br/>once, in a create body<br/>crates/stratum-work-wire/src/runner.rs:719"]
    end
    subgraph runnerc["runner container, no network"]
        SOCK["runner.sock, mode 0660 after bind<br/>crates/stratum-runner/src/server.rs:405"]
        RUN["runner: parses, validates, builds the spec,<br/>holds no key<br/>docs/crates/stratum-runner.md:101"]
        CGR["cgroup slice, read only by the cgroup reader<br/>crates/stratum-runner/src/cgroup.rs:136"]
    end
    subgraph tenant["tenant daemon user"]
        DSOCK["daemon socket, the only call path<br/>crates/stratum-runner/src/docker.rs:161"]
        JOB["job container, network none, secret only in its Env<br/>crates/stratum-runner/src/docker.rs:299"]
    end
    CTL --> SOCK --> RUN
    RUN --> DSOCK --> JOB
    RUN -.-> CGR
```

**What it shows.** The only caller of `runner.sock` is the controller, and the only thing the runner calls is the tenant daemon, through one socket (`crates/stratum-runner/src/docker.rs:161`). The runner can do everything the tenant daemon can, so it can act on every container on that daemon, every workspace slot and every lease secret in a running container's environment; the contract names this as its boundary and notes that every Compose project sharing the daemon shares it (`docs/expectations/step-3b.md:98`). It holds none of the node's keys, state or pod data. The lease secret passes through the runner in memory, zeroised, and leaves it only in the container's `Env` (`crates/stratum-runner/src/backend.rs:94`, `crates/stratum-runner/src/docker.rs:333`); the normalised profile it compares containers by has no member for the environment (`crates/stratum-runner/src/profile.rs:721`).

**Why it is this way.** A job is confined by its profile, not by trusting the image: no network, no capability, a read-only root, an `Env` that nothing can read back through the runner, and a health check that cannot copy it (`crates/stratum-runner/src/docker.rs:320`). The runner's reach is deliberately the tenant daemon's reach and no further, so a compromised runner reaches that user's containers and nothing of the node's.

**Tension:** the runner is a single holder of every tenant-daemon capability, and the contract accepts that every Compose project on one tenant daemon shares it (`docs/expectations/step-3b.md:98`); the runner's own label check separates nodes only because it filters by label, not because the daemon enforces it (`crates/stratum-runner/src/service.rs:532`).

**Open:** who besides the controller may connect to a 0660 socket in the bridge directory is host configuration, not something the runner checks beyond the mode it sets (`crates/stratum-runner/src/server.rs:405`); the same gap is recorded for the workspace headers in FLOW-08.6.
