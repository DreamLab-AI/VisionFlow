---
id: NODE-06
title: The stratum-runner and the fake container engine
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D05, D08]
sources:
  - ../stratum/crates/stratum-runner/Cargo.toml
  - ../stratum/crates/stratum-runner/src/main.rs
  - ../stratum/crates/stratum-runner/src/server.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-runner/src/validate.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/refusal.rs
  - ../stratum/crates/stratum-runner/src/backend.rs
  - ../stratum/crates/stratum-runner/src/docker.rs
  - ../stratum/crates/stratum-runner/src/fake.rs
  - ../stratum/crates/stratum-runner/src/cgroup.rs
  - ../stratum/crates/stratum-work-wire/src/runner.rs
  - ../stratum/crates/stratum-work-wire/src/ids.rs
  - ../stratum/crates/stratum-work-wire/src/lease.rs
  - ../stratum/crates/stratum-node-core/src/error_code.rs
  - ../stratum/crates/stratum-fake-docker/Cargo.toml
  - ../stratum/crates/stratum-fake-docker/src/main.rs
  - ../stratum/crates/stratum-fake-docker/src/lib.rs
  - ../stratum/crates/stratum-fake-docker/src/options.rs
  - ../stratum/crates/stratum-fake-docker/src/control.rs
  - ../stratum/crates/stratum-fake-docker/src/docker.rs
  - ../stratum/crates/stratum-fake-docker/src/engine.rs
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-runner` is the unpublished crate and binary that runs on the tenant daemon, the second, rootless container daemon that owns every job container (`crates/stratum-runner/Cargo.toml:4`, `docs/expectations/step-3b.md:89`). It is the only crate in the workspace that links `bollard`, so the controller never does (`crates/stratum-runner/Cargo.toml:25`). It serves one Unix socket, `runner.sock`, to the controller, and on it a fixed set of routes: daemon facts, one image's declared volumes, create, list, stop, stop every container of an owner, and delete (`crates/stratum-runner/src/server.rs:174`). The controller sends the facts of a create; the runner builds every container itself from a profile fixed in its code (`crates/stratum-runner/src/profile.rs:68`, `docs/expectations/step-3b.md:399`).

Read this topic to learn: what `serve` checks before it binds its socket; which routes the socket takes and what each refuses; the order of effects inside one create, from the body's parse to the limit check that can kill the container; what the fixed profile sets on every container; how calls for one owner are ordered; what stop, stop-owner, list and delete do; and what the fake engine in `stratum-fake-docker` emulates so the work engine can be tested without a daemon.

The wire types and the blocking client for `runner.sock` live in `stratum-work-wire`, which the controller links instead of the runner (`crates/stratum-work-wire/src/runner.rs:580`). The 32-hex identifiers it shares with the proxy and the controller (boot identifiers, epochs, leases) are one macro (`crates/stratum-work-wire/src/ids.rs:62`, `crates/stratum-work-wire/src/lease.rs:14`).

Step 3b-2 shipped in alpha.4 and ran on two rootless daemons in the [host trial](https://github.com/DreamLab-AI/stratum/blob/7b9c652/docs/evidence/step-3/step-3b2-host-trial.md). Not covered here: the controller's side of each call (NODE-09), the proxy the job talks to (NODE-07), the job library inside the container (NODE-08), the end-to-end flow (FLOW-07), and the tenant Compose project and host installer (DEP-02).

## For the business

The runner is the only part of the node that can start a program on the machine, and it starts only one kind: an application the administrator approved, as a container with no network, no extra privileges, a read-only disk, a small scratch area and fixed limits on processor, memory and process count. The node asks for a job; the runner decides how the container is built, and nothing in the request can change that.

It runs under a separate, unprivileged user with its own container daemon, so a misbehaving application, or a compromised runner, reaches that user's containers and nothing of the node's: no keys, no member data, no database.

Before a job's application can sign anything, the runner reads the limits the kernel actually applied to the container and kills the container if any differs from what was asked. The node then counts that attempt as failed. A runner that cannot reach its daemon says so, and the node treats every such answer as "outcome unknown", never as "stopped".

## NODE-06.1 Boot order of `stratum-runner serve`

```mermaid
flowchart TB
    A["parse flags, serve or normalise-profile<br/>crates/stratum-runner/src/main.rs:75"]
    B["CPU ceiling in millicpus = max-cpus x 1000<br/>crates/stratum-runner/src/main.rs:111"]
    C{"any ceiling zero?<br/>crates/stratum-runner/src/main.rs:119"}
    D{"cgroup root an existing directory?<br/>crates/stratum-runner/src/main.rs:126"}
    E["connect to the tenant daemon socket<br/>crates/stratum-runner/src/main.rs:132"]
    F["Runner.start asks the daemon its facts<br/>crates/stratum-runner/src/service.rs:226"]
    G{"live-restore off, cgroup v2, systemd driver,<br/>seccomp in the security options?<br/>crates/stratum-runner/src/service.rs:93"}
    H["boot identifier drawn from the OS<br/>crates/stratum-runner/src/service.rs:231"]
    I["bind runner.sock, then chmod 0660<br/>crates/stratum-runner/src/server.rs:209"]
    J["serve until SIGTERM or SIGINT<br/>crates/stratum-runner/src/main.rs:151"]
    X["refuse to start<br/>crates/stratum-runner/src/main.rs:139"]
    A --> B --> C
    C -- "yes" --> X
    C -- "no" --> D
    D -- "no" --> X
    D -- "yes" --> E --> F --> G
    G -- "no" --> X
    G -- "yes" --> H --> I --> J
```

**What it shows.** The runner refuses to start on any ceiling of zero, a missing cgroup root, or a daemon whose facts would break the profile: `live-restore` on, cgroup version other than 2, a driver other than `systemd`, or no seccomp (`crates/stratum-runner/src/service.rs:96`, `crates/stratum-runner/src/service.rs:99`, `crates/stratum-runner/src/service.rs:106`). The socket is bound only after those checks pass (`crates/stratum-runner/src/main.rs:144`); a stale socket at the path is replaced and any other file refused (`crates/stratum-runner/src/server.rs:198`, `crates/stratum-runner/src/server.rs:201`).

**Why it is this way.** The contract's `info` route reports the daemon's cgroup version and driver, `live-restore` and security options (`docs/expectations/step-3b.md:523`), and the design review made `seccomp` required (`docs/expectations/step-3b.md:875`); the runner checks them before it serves, and requires a `chmod` after `bind()` because the kernel applies the process umask to a new socket (`docs/expectations/step-3b.md:119`). `live-restore` must be off so that a daemon restart kills every job container rather than leaving them running unseen (`docs/expectations/step-3b.md:222`).

**Invariant:** the socket mode is 0660, set after `bind()` (`crates/stratum-runner/src/server.rs:40`, `crates/stratum-runner/src/server.rs:209`).

**Debt:** the contract has the runner restart with its daemon (`docs/expectations/step-3b.md:222`); nothing in the binary does that, which is left to the tenant Compose project (DEP-02).

## NODE-06.2 The routes on `runner.sock`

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

**What it shows.** Seven routes and two fallbacks. Every refusal is the Step 1 error shape built from static strings, so no request value is echoed (`crates/stratum-runner/src/server.rs:45`, `crates/stratum-runner/src/refusal.rs:12`). A malformed lease, image or owner parameter is 400 naming the field (`crates/stratum-runner/src/server.rs:58`, `crates/stratum-runner/src/server.rs:72`, `crates/stratum-runner/src/server.rs:115`). The list takes no query but `owner` (`crates/stratum-runner/src/server.rs:130`).

**Why it is this way.** Contract revision 2 added the image route, so approval can read an image's volumes, and made `owner` optional on the list, so reconcile can list every container of the node (`docs/expectations/step-3b.md:809`). It also fixed the two daemon codes and that the controller treats both as an unknown outcome (`docs/expectations/step-3b.md:821`).

**Tension (contract vs code):** the contract's runner routes include `POST /v1/slots/{slot}/reserve` and `/wipe` (`docs/expectations/step-3b.md:529`); the router has no slot route and `info` always answers an empty slot list (`crates/stratum-runner/src/server.rs:174`, `crates/stratum-runner/src/service.rs:299`). Workspaces are Step 3b-3.

**Drift (contract vs code):** a wrong method is answered 405 with the code `bad_request` (`crates/stratum-runner/src/server.rs:163`, `crates/stratum-runner/src/server.rs:164`); the contract's code list for `runner.sock` has no 405.

## NODE-06.3 One create, from body to answer

```mermaid
sequenceDiagram
    participant CT as controller
    participant SV as create handler<br/>crates/stratum-runner/src/server.rs:81
    participant VA as parse_create and validate<br/>crates/stratum-runner/src/validate.rs:83
    participant RN as Runner.create<br/>crates/stratum-runner/src/service.rs:325
    participant DK as tenant daemon<br/>crates/stratum-runner/src/docker.rs:361
    CT->>SV: POST /v1/containers, body at most 64 KiB (crates/stratum-runner/src/validate.rs:23)
    SV->>VA: bytes held zeroising, strict parse, unknown members refused (crates/stratum-work-wire/src/runner.rs:334)
    VA-->>SV: 400 naming the member, or a request (crates/stratum-runner/src/validate.rs:160)
    SV->>RN: body dropped and zeroised first (crates/stratum-runner/src/server.rs:92)
    RN->>RN: limits within ceilings, tmp below memory, no workspace (crates/stratum-runner/src/validate.rs:291)
    RN->>RN: lease registered pending, then the owner's turn (crates/stratum-runner/src/service.rs:327)
    RN->>RN: past not_after on CLOCK_MONOTONIC, 409 create_expired (crates/stratum-runner/src/service.rs:330)
    RN->>RN: the rest runs in its own task to its end (crates/stratum-runner/src/service.rs:338)
    RN->>DK: inspect by name, an existing container must match labels and profile (crates/stratum-runner/src/service.rs:355)
    RN->>DK: image present and without volumes, else 409 (crates/stratum-runner/src/service.rs:378)
    RN->>DK: create from the fixed profile, not started (crates/stratum-runner/src/service.rs:390)
    RN->>DK: start by full ID (crates/stratum-runner/src/service.rs:398)
    RN->>RN: verify limits on the cgroup, NODE-06.5 (crates/stratum-runner/src/service.rs:404)
    RN-->>CT: name, ID, state, limits_verified (crates/stratum-work-wire/src/runner.rs:396)
```

**What it shows.** The body is parsed strictly and zeroised before any effect, because it carries the lease secret in the job's environment (`crates/stratum-runner/src/server.rs:84`). Validation runs before the owner lock (`crates/stratum-runner/src/service.rs:326`); the `not_after` check runs once the lock is held, so a create that waited too long behind another is refused with nothing begun (`crates/stratum-runner/src/service.rs:333`). From then on the create runs to its end in a spawned task even if the caller goes away (`crates/stratum-runner/src/service.rs:340`). A same-named container with different labels or profile is 409 `container_identity_conflict` and left untouched (`crates/stratum-runner/src/service.rs:369`); a matching one is resumed (`crates/stratum-runner/src/service.rs:373`). A failed create or start removes what it made under the name, if it carries this node's label (`crates/stratum-runner/src/service.rs:394`, `crates/stratum-runner/src/service.rs:400`).

**Why it is this way.** The contract has every create carry `not_after`, the controller's monotonic reading plus a margin, and the runner refuse one received past it (`docs/expectations/step-3b.md:220`); the margin is 30 s (`crates/stratum-work-wire/src/lease.rs:189`). The comparison is strict (`crates/stratum-work-wire/src/lease.rs:247`). An environment name outside the fixed list is refused (`crates/stratum-runner/src/validate.rs:214`), as the contract requires (`docs/expectations/step-3b.md:399`).

**Invariant:** a create body's parse failure never echoes the parser's text, and every parsed string is zeroised (`crates/stratum-runner/src/validate.rs:93`, `crates/stratum-runner/src/validate.rs:100`).

**Debt:** resuming an existing `created` container returns a start failure without removing it, unlike a fresh create (`crates/stratum-runner/src/service.rs:417`).

**Debt:** an existing container that has already exited is answered `limits_verified: false` with no cgroup read (`crates/stratum-runner/src/service.rs:429`); the controller fails that attempt as limits not applied (`crates/stratum-work-wire/src/runner.rs:406`).

## NODE-06.4 The fixed profile every job container gets

```mermaid
flowchart TB
    BS["build_spec, the only constructor<br/>crates/stratum-runner/src/profile.rs:68"]
    subgraph ident["identity"]
        NM["name stratum-NODE16-LEASE<br/>crates/stratum-work-wire/src/runner.rs:89"]
        LB["labels org.stratum.node, owner, generation,<br/>installation, lease, profile job/1<br/>crates/stratum-runner/src/profile.rs:70"]
    end
    subgraph conf["confinement"]
        US["user 65532:65532<br/>crates/stratum-runner/src/profile.rs:30"]
        RO["read-only root, every capability dropped,<br/>no-new-privileges<br/>crates/stratum-runner/src/profile.rs:89"]
        NS["network none, IPC private, PID and cgroup<br/>namespaces private<br/>crates/stratum-runner/src/profile.rs:92"]
    end
    subgraph fs["filesystem"]
        MT["one bind, lease bridge LEASE at /run/stratum,<br/>read-only<br/>crates/stratum-runner/src/profile.rs:97"]
        TM["tmpfs /tmp, size tmp_bytes, noexec,<br/>nosuid, nodev<br/>crates/stratum-runner/src/profile.rs:101"]
    end
    subgraph lim["limits"]
        ME["memory, swap equal to memory<br/>crates/stratum-runner/src/profile.rs:103"]
        CP["NanoCpus from millicpus, pids limit<br/>crates/stratum-runner/src/profile.rs:105"]
        LG["logging none, restart no<br/>crates/stratum-runner/src/profile.rs:106"]
    end
    BS --> ident --> conf --> fs --> lim
```

**What it shows.** Everything a container gets is decided here; the create body supplies only the lease, owner, generation, installation, image, limits and environment (`crates/stratum-work-wire/src/runner.rs:335`). The daemon receives mounts, never `Binds`, and no `StorageOpt` (`crates/stratum-runner/src/docker.rs:44`, `crates/stratum-runner/src/docker.rs:199`); the image is named by ID (`crates/stratum-runner/src/docker.rs:224`). The environment is the one place the lease secret leaves the runner (`crates/stratum-runner/src/docker.rs:219`), and its debug form prints names only (`crates/stratum-runner/src/backend.rs:93`).

**Why it is this way.** The contract fixes the profile in the runner's code (`docs/expectations/step-3b.md:400`), uses `--mount` and never `-v` because a rootless daemon would create a missing bind source, and never sets `StorageOpt` (`docs/expectations/step-3b.md:401`). The container name ties a container to one node and one lease, so the runner can find it again by name after a restart (`docs/expectations/step-3b.md:212`).

**Invariant:** the runner only acts on a container whose `org.stratum.node` label is this node's DID (`crates/stratum-runner/src/service.rs:275`), and lists only by that label (`crates/stratum-runner/src/docker.rs:394`).

## NODE-06.5 Limit verification and the kill

```mermaid
flowchart TB
    S["started container<br/>crates/stratum-runner/src/service.rs:404"]
    E["expected: cpu.max from millicpus, memory.max,<br/>memory.swap.max 0, pids.max<br/>crates/stratum-runner/src/cgroup.rs:52"]
    R["read docker-ID.scope under the cgroup root,<br/>four files in order<br/>crates/stratum-runner/src/cgroup.rs:134"]
    M{"no mismatch and every file read?<br/>crates/stratum-runner/src/service.rs:449"}
    OK["limits_verified true<br/>crates/stratum-runner/src/service.rs:469"]
    K["kill the container<br/>crates/stratum-runner/src/service.rs:456"]
    KF{"kill succeeded?<br/>crates/stratum-runner/src/service.rs:459"}
    RI["state read again, limits_verified false<br/>crates/stratum-runner/src/service.rs:461"]
    UK["error up, outcome unknown<br/>crates/stratum-runner/src/service.rs:459"]
    S --> E --> R --> M
    M -- "yes" --> OK
    M -- "no" --> K --> KF
    KF -- "yes" --> RI
    KF -- "no" --> UK
```

**What it shows.** The runner reads the four limit files of the started container's own cgroup scope and compares each with the request (`crates/stratum-runner/src/cgroup.rs:62`, `crates/stratum-runner/src/cgroup.rs:71`). An unreadable file counts as not verified (`crates/stratum-runner/src/service.rs:453`). A container that fails is killed before the answer, so `false` means the runner has already stopped it (`crates/stratum-work-wire/src/runner.rs:406`). The scope name is built from a 64-hex container ID, so it cannot leave the cgroup root (`crates/stratum-runner/src/backend.rs:42`).

**Why it is this way.** The cgroup exists only once the container runs, so the contract has the limits read after start and before the signing window opens; the time between is the unverified interval it accepts (`docs/expectations/step-3b.md:415`, `docs/expectations/step-3b.md:416`). `memory.swap.max` is read because a daemon can apply memory without swap (`crates/stratum-runner/src/cgroup.rs:68`).

**Invariant:** no answer of `limits_verified: false` leaves a running container behind unless the kill itself failed, and that failure is returned as an error, never as a stopped container (`crates/stratum-runner/src/service.rs:457`).

## NODE-06.6 Calls for one owner, in arrival order

```mermaid
flowchart TB
    C["create arrives, lease registered pending<br/>with its owner<br/>crates/stratum-runner/src/service.rs:136"]
    T["owner turn: shared all-owners read lock,<br/>then the owner's FIFO mutex<br/>crates/stratum-runner/src/service.rs:262"]
    SC["scoped list waits for the owner's turn<br/>crates/stratum-runner/src/service.rs:609"]
    UL["unscoped list takes the all-owners lock<br/>exclusively<br/>crates/stratum-runner/src/service.rs:612"]
    OO["stop and delete: owner from a pending create,<br/>else the container's owner label<br/>crates/stratum-runner/src/service.rs:495"]
    RL["turn released, owner entry pruned when idle<br/>crates/stratum-runner/src/service.rs:128"]
    C --> T
    OO --> T
    SC --> T
    T --> RL
    UL -.-> T
```

**What it shows.** Every call for one owner, create, stop, stop-owner, delete and a list scoped to that owner, waits its turn on one first-in-first-out lock (`crates/stratum-runner/src/service.rs:114`). A list of the whole node waits for every owner at once (`crates/stratum-runner/src/service.rs:612`). A stop that names a lease whose create is still queued resolves the owner from the pending entry, so it queues behind that create (`crates/stratum-runner/src/service.rs:527`).

**Why it is this way.** Rule 2 of "What stopped means": the runner serialises calls per owner in arrival order, and a list for an owner waits for any create for that owner it has begun, so a list can never miss a container being made (`docs/expectations/step-3b.md:286`).

**Invariant:** a create is registered pending before it waits for the lock, and the registration is removed only when the create's task has finished (`crates/stratum-runner/src/service.rs:327`, `crates/stratum-runner/src/service.rs:340`).

## NODE-06.7 Stop, stop-owner, list and delete

```mermaid
flowchart TB
    subgraph stop["stop one lease"]
        S1["unknown lease 404, else container by name<br/>with this node's label<br/>crates/stratum-runner/src/service.rs:529"]
        S2["running: SIGTERM, 10 s grace, then SIGKILL,<br/>created: removed<br/>crates/stratum-runner/src/service.rs:512"]
        S3["state read again, answer state and exit code<br/>crates/stratum-runner/src/service.rs:532"]
    end
    subgraph owner["stop an owner"]
        O1["owner's containers by node and owner label<br/>crates/stratum-runner/src/service.rs:550"]
        O2["created or running ones stopped concurrently<br/>crates/stratum-runner/src/service.rs:563"]
        O3["any failure fails the call, remaining re-listed<br/>crates/stratum-runner/src/service.rs:583"]
    end
    subgraph del["delete"]
        D1["gone or unknown: empty answer<br/>crates/stratum-runner/src/service.rs:641"]
        D2["running: 409 conflict<br/>crates/stratum-runner/src/service.rs:648"]
        D3["otherwise removed without force<br/>crates/stratum-runner/src/service.rs:650"]
    end
    S1 --> S2 --> S3
    O1 --> O2 --> O3
    D1 --> D2 --> D3
```

**What it shows.** Stop uses a fixed 10 s grace (`crates/stratum-runner/src/profile.rs:36`, `crates/stratum-runner/src/docker.rs:421`). Stop-owner reports the owner's containers left afterwards, in any state (`crates/stratum-runner/src/service.rs:586`). Delete is idempotent and never forces a running container (`crates/stratum-runner/src/docker.rs:449`). The list reads each container's lease, owner, generation and installation from its labels and omits one whose labels do not parse (`crates/stratum-runner/src/service.rs:625`, `crates/stratum-runner/src/service.rs:660`).

**Why it is this way.** The contract's container lifecycle: stop sends SIGTERM then SIGKILL, and the runner removes a container only after the controller has read its exit code (`docs/expectations/step-3b.md:217`, `docs/expectations/step-3b.md:218`). A daemon 404 on stop or kill is success, because the container is already gone (`crates/stratum-runner/src/docker.rs:425`, `crates/stratum-runner/src/docker.rs:437`).

**Debt:** stop-owner leaves exited containers in `remaining` and does not remove them (`crates/stratum-runner/src/service.rs:564`); one failed stop does not cancel the others, and the last failure is the answer (`crates/stratum-runner/src/service.rs:572`).

## NODE-06.8 The container states the runner reports

```mermaid
stateDiagram-v2
    [*] --> created: create, crates/stratum-runner/src/service.rs:390
    created --> running: start, crates/stratum-runner/src/service.rs:398
    running --> exited: process ends or stop, crates/stratum-runner/src/docker.rs:274
    created --> absent: stop removes a never-started container, crates/stratum-runner/src/service.rs:513
    exited --> absent: delete after the exit code is read, crates/stratum-runner/src/service.rs:650
    running --> exited: limits not verified, killed, crates/stratum-runner/src/service.rs:456
```

**What it shows.** Four states on the wire (`crates/stratum-work-wire/src/runner.rs:375`), mapped from the daemon's: `running`, `paused`, `restarting` and `stopping` all read as running, and `exited`, `dead`, `removing` and `stopped` as exited (`crates/stratum-runner/src/docker.rs:268`, `crates/stratum-runner/src/docker.rs:274`). An exit code is reported only for an exited container (`crates/stratum-runner/src/docker.rs:278`). `created` and `running` are the states that may still run (`crates/stratum-work-wire/src/runner.rs:390`).

**Why it is this way.** "Stopped", for a scope, is the runner's list returning nothing in `created` or `running` (`docs/expectations/step-3b.md:65`); a daemon state the runner cannot read is refused as malformed rather than guessed (`crates/stratum-runner/src/docker.rs:275`).

## NODE-06.9 The fake container engine

```mermaid
flowchart TB
    FD["stratum-fake-docker, flags socket, state dir,<br/>cgroup root, images<br/>crates/stratum-fake-docker/src/options.rs:19"]
    BIND["socket bound 0600, leftover process groups swept<br/>crates/stratum-fake-docker/src/lib.rs:126"]
    DSP["one dispatcher, version prefix stripped,<br/>body at most 1 MiB<br/>crates/stratum-fake-docker/src/docker.rs:27"]
    API["Docker subset: info, images, create, start,<br/>stop, kill, delete, list, inspect<br/>crates/stratum-fake-docker/src/docker.rs:176"]
    REF["refuses Binds, swap below memory,<br/>a missing bind source, a bad name<br/>crates/stratum-fake-docker/src/docker.rs:324"]
    RUN["start runs the image's binary as a host process<br/>with exactly the create's environment<br/>crates/stratum-fake-docker/src/engine.rs:663"]
    CG["writes cpu.max, memory.max, memory.swap.max,<br/>pids.max unless limits are withheld<br/>crates/stratum-fake-docker/src/engine.rs:685"]
    CTL["control routes under /_fake/v1: requests,<br/>behaviour, held, release, daemon-restart<br/>crates/stratum-fake-docker/src/control.rs:13"]
    REC["every Docker request recorded,<br/>SECRET values redacted<br/>crates/stratum-fake-docker/src/engine.rs:400"]
    OTH["any other call 501<br/>crates/stratum-fake-docker/src/docker.rs:199"]
    FD --> BIND --> DSP
    DSP --> API
    DSP --> CTL
    DSP --> OTH
    API --> REF
    API --> RUN --> CG
    API --> REC
```

**What it shows.** An unpublished binary that serves the Docker calls the runner makes, and nothing else (`crates/stratum-fake-docker/Cargo.toml:4`, `crates/stratum-runner/src/docker.rs:13`). A started container is a host process in its own process group, given `--lease-dir` when a bind targets `/run/stratum` (`crates/stratum-fake-docker/src/engine.rs:644`, `crates/stratum-fake-docker/src/engine.rs:669`). Its cgroup files are written from the create's limits, or withheld or unlimited on request, so a test can make limit verification fail (`crates/stratum-fake-docker/src/engine.rs:41`). Hold points before and after create and start, and a simulated daemon restart that kills every running container, let a test place a crash between any two steps (`crates/stratum-fake-docker/src/engine.rs:58`, `crates/stratum-fake-docker/src/engine.rs:819`).

**Why it is this way.** The work engine's crash points need a daemon whose timing a test controls, and the evidence that the runner never sends the lease secret anywhere but the environment needs a record of every call (`crates/stratum-fake-docker/src/engine.rs:394`). The runner also carries an in-process fake backend for its own unit tests, behind a feature never enabled in a shipped binary (`crates/stratum-runner/src/fake.rs:103`, `crates/stratum-runner/Cargo.toml:18`).

**Invariant:** the fake engine refuses `HostConfig.Binds` outright, so a runner that regressed to `-v` style binds fails every test that creates a container (`crates/stratum-fake-docker/src/docker.rs:324`).

**Open:** the fake engine runs jobs as the test's own user with no namespace, mount or network isolation (`crates/stratum-fake-docker/src/lib.rs:60`); everything NODE-06.4 confines is unproven until the host trial.
