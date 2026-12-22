---
id: DEP-02
title: The Step 3b-2 deployment, the proxy service, the tenant project and the host installer
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md, ../stratum/deploy/README.md]
adrs: [D01, D08]
sources:
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/compose.egress.yml
  - ../stratum/deploy/compose.federation.yml
  - ../stratum/deploy/compose.memory.yml
  - ../stratum/deploy/tenant-compose.yml
  - ../stratum/deploy/tenant-compose.workspace.yml
  - ../stratum/deploy/tenant-compose.defaults.yml
  - ../stratum/deploy/tenant-compose.floor.yml
  - ../stratum/deploy/tenant-compose.projects.yml
  - ../stratum/deploy/tenant-compose.egress.yml
  - ../stratum/deploy/registry-workspace.sh
  - ../stratum/deploy/host/stratum-host.sh
  - ../stratum/deploy/host/README.md
  - ../stratum/deploy/README.md
  - ../stratum/crates/stratum-e2e/tests/e2e/compose.rs
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/operations/05-images-and-the-node-project.md` (OP-05) and `docs/diagrams/operations/06-host-scripts-instances-and-the-gpu-host.md` (OP-06)."
---

## For developers

Step 3b-2 adds three things to the deployment of DEP-01. The node project in `deploy/compose.yml` gains a `proxy` service, a `proxy-run` volume and one host bind, the runner bridge, on the node (`deploy/compose.yml:205`, `deploy/compose.yml:399`, `deploy/compose.yml:114`). A second Compose project, `deploy/tenant-compose.yml`, runs the runner on the tenant daemon (`deploy/tenant-compose.yml:42`, `deploy/tenant-compose.yml:45`). And `deploy/host/stratum-host.sh` is the root-run installer that makes the tenant daemon user, its rootless daemon and the two bridge directories the projects meet in (`deploy/host/stratum-host.sh:2`). The Dockerfile now builds twelve runtime images (`deploy/Dockerfile:3`).

Since the alpha.7 build both projects have grown overlay files that this topic's first version did not draw: the node project takes `compose.egress.yml`, `compose.federation.yml` and `compose.memory.yml`, and the tenant project takes `tenant-compose.workspace.yml`, `tenant-compose.defaults.yml`, `tenant-compose.floor.yml`, `tenant-compose.projects.yml` and `tenant-compose.egress.yml` (DEP-02.8). The installer gained a tenant cgroup slice item (`deploy/host/stratum-host.sh:1082`), and one instance file per node is run through `deploy/host/stratum-instance`, which DEP-04 draws.

Read this topic to learn: which image each binary ships in and how the workspace build gets its crates; who mounts which volume and which bind; which networks each service joins; what the tenant project runs and with which mounts; what each installer command does; which file adds what; and the order a fresh start and an upgrade must follow.

Step 3b-2 shipped in alpha.4 and ran on two rootless daemons in the [host trial](https://github.com/DreamLab-AI/stratum/blob/7b9c652/docs/evidence/step-3/step-3b2-host-trial.md). DEP-01 stays the record of the Step 3b-1 deployment; its panels on images, code sources, mounts and networks are frozen and succeeded here. The system the deployment carries is FLOW-07.

## For the business

The node runs on two container engines on one machine. The node's own engine runs the node, its key service, its front door, the members' data and the door for applications. A second engine, owned by a separate user that owns nothing of the node's, runs the applications themselves and one small service that starts and stops them. The two engines share no network; they meet only through two folders on the host, each with exactly the permissions one side needs.

Optional capabilities arrive as extra files laid over the two base files: a service with a route to the outside for approved job traffic, a link to a neighbouring node on the local network, a private memory database, member workspaces, a house instruction file, and operator-chosen project folders. A node that uses none of them runs the base files unchanged, and each extra file adds one named thing and is checked on its own.

Preparing the machine is a one-off job for the host's administrator, done with one script that checks the machine, says what is missing, creates only that, and can undo what it made. The script names no user, number or path of any particular machine: everything comes from its options.

## DEP-02.1 Twelve runtime images from one Dockerfile

```mermaid
flowchart TB
    WS["workspace stage builds the binaries,<br/>cargo auditable, locked<br/>deploy/Dockerfile:120"]
    AU["every binary checked auditable<br/>deploy/Dockerfile:131"]
    subgraph nodeimgs["node project images, deploy/compose.yml"]
        NODE["node: stratumd, signer, client,<br/>the only VOLUME<br/>deploy/Dockerfile:359"]
        SIGN["signer<br/>deploy/Dockerfile:229"]
        GATE["gate<br/>deploy/Dockerfile:195"]
        POD["pod<br/>deploy/Dockerfile:210"]
        PPX["pod-proxy, user 65532, no VOLUME<br/>deploy/Dockerfile:246"]
    end
    subgraph optimgs["optional images, overlays and sidecars"]
        EGJ["egress-jobs, deploy/compose.egress.yml<br/>deploy/Dockerfile:317"]
        EGP["egress, relay and memory<br/>deploy/Dockerfile:306"]
    end
    subgraph tenantimgs["tenant project image"]
        RUN["runner, image user 65532,<br/>run as UID 0 by Compose<br/>deploy/Dockerfile:262"]
    end
    subgraph jobimgs["job images, built by hand"]
        REP["report, no command, lease dir /run/stratum<br/>deploy/Dockerfile:274"]
        PRB["probe<br/>deploy/Dockerfile:285"]
    end
    WS --> AU
    AU --> nodeimgs
    AU --> optimgs
    AU --> tenantimgs
    AU --> jobimgs
```

**What it shows.** One file, twelve targets: `node`, `signer`, `gate`, `pod`, `pod-proxy`, `egress-jobs`, `runner`, `report`, `probe`, `relay`, `egress` and `memory`. The node project builds five of them, the tenant project the runner, `compose.egress.yml` the `egress-jobs` image, and the two job images are built by hand and loaded into the tenant daemon (`deploy/Dockerfile:18-19`). The `relay`, `egress` and `memory` targets are federation, workspace-egress and memory images that no Compose file in `deploy/` starts (`deploy/Dockerfile:295`, `deploy/Dockerfile:306`, `deploy/Dockerfile:331`). Runtime images are distroless and pinned by digest (`deploy/Dockerfile:195`). No stage but `node` declares a `VOLUME` (`deploy/Dockerfile:22`).

**Why it is this way.** A declared `VOLUME` gets an anonymous writable volume from Docker, and the runner and approval both refuse an image that declares one, so the job images must declare none (`deploy/Dockerfile:22`, `docs/expectations/step-3b.md:442`). The runner image keeps its own user at 65532 even though Compose runs it as UID 0, because only UID 0 inside the tenant daemon's namespace may use that daemon's socket (`deploy/Dockerfile:266`, `deploy/tenant-compose.yml:59`). Every mount point is copied into its image owned by 65532 and, since alpha.20, with `--chmod=0700`, because `COPY` of a directory otherwise creates it at 0755 (`deploy/Dockerfile:153-157`, `deploy/Dockerfile:348`).

**Drift:** the Dockerfile's own header says "Eleven runtime targets" but the file defines twelve, counting `node`, the five node-project stages, `egress-jobs`, `runner`, the two job images, `relay`, `egress` and `memory` (`deploy/Dockerfile:3`, `deploy/Dockerfile:343`).

**Invariant:** the node image alone declares a `VOLUME`, so no other service receives an anonymous writable volume (`deploy/Dockerfile:359`, `deploy/Dockerfile:22`).

## DEP-02.2 Where each binary's code comes from

```mermaid
flowchart TB
    RW["registry-workspace.sh writes the image workspace<br/>deploy/registry-workspace.sh:19"]
    IN["internal members: store, signer, federation,<br/>controller, gate, pod-launch, work-wire, pod-proxy,<br/>runner, node-sdk, egress, memory, report<br/>deploy/registry-workspace.sh:19"]
    CR["stratum-node-core and stratum-node-config<br/>from crates.io<br/>deploy/registry-workspace.sh:33"]
    CP["the crates copied into the workspace stage<br/>deploy/Dockerfile:91"]
    CL["the stratum client installed from crates.io<br/>at a pinned version against a committed checksum<br/>deploy/Dockerfile:170"]
    RW --> IN
    RW --> CR
    IN --> CP
    CL -.-> NODEI["node image<br/>deploy/Dockerfile:347"]
    CP -.-> NODEI
```

**What it shows.** The image's workspace takes the two published libraries from crates.io and every unpublished crate from this repository, thirteen crates in all with the egress, memory and federation crates that Step 4 added (`deploy/registry-workspace.sh:19`, `deploy/registry-workspace.sh:31`). The `stratum` client in the node image is the published crate, installed with its own lock file and its archive checked against `deploy/stratum-node-cli.sha256`, not the working tree (`deploy/Dockerfile:170`, `deploy/Dockerfile:173`). The build fails if the workspace is not at the version the Dockerfile builds (`deploy/Dockerfile:108`), and every binary is checked for the cargo-auditable section (`deploy/Dockerfile:131`).

**Why it is this way.** ADR D01 ships the published crates through crates.io and the rest from the repository, so the image proves the published versions work with the node (`docs/design/ADR.md:7`).

**Drift:** the Dockerfile header lists the crates built from this repository without `stratum-federation`, `stratum-egress` and `stratum-memory`, although it copies and builds all three and `registry-workspace.sh` lists them (`deploy/Dockerfile:35`, `deploy/Dockerfile:93`, `deploy/Dockerfile:102`, `deploy/registry-workspace.sh:19`).

**Open:** the client's `app`, `application` and `installations` commands reach the node image only once a published `stratum-node-cli` carries them; the image pins the version it installs (`deploy/Dockerfile:170`). I did not resolve against crates.io which published version carries them.

## DEP-02.3 Who mounts which volume and which bind

```mermaid
flowchart TB
    subgraph vols["named volumes, node project"]
        KEYS["keys: signer, and the offline one-offs<br/>deploy/compose.yml:151"]
        SEC["secrets: signer alone<br/>deploy/compose.yml:156"]
        SAD["signer-admin: signer rw, node ro<br/>deploy/compose.yml:104"]
        SAP["signer-app: signer rw, proxy ro<br/>deploy/compose.yml:223"]
        RUNV["run: node rw, gate ro<br/>deploy/compose.yml:191"]
        PRV["proxy-run: node rw, proxy ro<br/>deploy/compose.yml:224"]
        EGR["egress-run: node rw, egress-jobs ro<br/>deploy/compose.egress.yml:47"]
    end
    subgraph binds["host binds, create_host_path false"]
        RB["runner bridge: runner rw, node ro<br/>deploy/compose.yml:114"]
        LB["lease bridge: proxy rw, each job its own LEASE ro<br/>deploy/compose.yml:227"]
        EB["egress bridge: egress-jobs rw, runner rw<br/>deploy/compose.egress.yml:71"]
        DS["tenant daemon socket: runner<br/>deploy/tenant-compose.yml:90"]
        CG["tenant cgroup slice, read-only: runner<br/>deploy/tenant-compose.yml:103"]
    end
```

**What it shows.** The proxy mounts only `signer-app` and `proxy-run`, both read-only, and the lease bridge; it never mounts `run`, so it cannot reach `gate.sock` or `tenant.sock` (`deploy/compose.yml:222`). The node mounts the runner bridge read-only and never the lease bridge (`deploy/compose.yml:114`, `deploy/compose.yml:117`). The runner names the lease bridge to the daemon for each job's mount but does not mount it itself (`deploy/tenant-compose.yml:74`). Neither bridge path is written in the Compose files: each comes from a required variable, and Compose refuses to start while one is unset (`deploy/compose.yml:115`, `deploy/compose.yml:228`). The `secrets` volume, which holds the signer's own identity and the members' secrets, is mounted by the signer alone (`deploy/compose.yml:152`). With the egress overlays the egress bridge is a second host bind that the runner and the `egress-jobs` service both mount read-write, and the service holds no other bind (`deploy/compose.egress.yml:13`, `deploy/tenant-compose.egress.yml:41`).

**Why it is this way.** A socket can be created only by a user with write permission on its directory, so whoever mounts a directory read-write is the side that may create its socket (`docs/expectations/step-3b.md:85`). A long-form bind with `create_host_path: false` stops the container on a missing directory instead of letting the daemon create an empty one with the wrong owner (`deploy/compose.yml:119`).

**Invariant:** `keys` is mounted by the signer alone among the long-running services, `secrets` by the signer alone, and `signer-admin` by the node alone besides the signer (`deploy/compose.yml:151`, `deploy/compose.yml:156`, `deploy/compose.yml:104`).

**Invariant:** the egress service mounts neither the proxy's directory, the lease bridge, the run volume, the keys, the secrets nor a signer socket (`deploy/compose.egress.yml:69`, `deploy/compose.egress.yml:13`).

**Drift:** the volume table in `deploy/README.md` has no column for the proxy, so its `signer-app` and `proxy-run` rows show no proxy mount although the same file's service table and `compose.yml` give the proxy both, read-only (`deploy/README.md:39`, `deploy/README.md:43`, `deploy/README.md:20`, `deploy/compose.yml:223`).

## DEP-02.4 Networks, and which services have none

```mermaid
flowchart TB
    subgraph edge["edge networks, masquerading off"]
        NE["node-edge: node<br/>deploy/compose.yml:431"]
        GE["gate-edge: gate, alias gate-member-listener<br/>deploy/compose.yml:428"]
    end
    subgraph internal["internal networks"]
        GP["gate-pod: gate, pod<br/>deploy/compose.yml:422"]
        NP["node-pod: node, pod<br/>deploy/compose.yml:424"]
        PG["proxy-gate: proxy, gate, alias gate-proxy-listener<br/>deploy/compose.yml:426"]
        MN["memory-net: the memory database only<br/>deploy/compose.memory.yml:28"]
    end
    subgraph overlay["overlay networks"]
        EO["egress-out, the only network with a route out:<br/>egress-jobs alone<br/>deploy/compose.egress.yml:83"]
        FD["federation: node, when the overlay is used<br/>deploy/compose.federation.yml:55"]
    end
    subgraph none["no network"]
        SG["signer and the one-offs<br/>deploy/compose.yml:135"]
        RN["runner and every job container,<br/>on the tenant daemon<br/>deploy/tenant-compose.yml:65"]
    end
```

**What it shows.** The proxy joins `proxy-gate` and nothing else, and the gate's two listeners are bound each to an alias that exists on one network (`deploy/compose.yml:232`, `deploy/compose.yml:175`, `deploy/compose.yml:178`). The tenant project publishes no port and has no network (`deploy/tenant-compose.yml:39`, `deploy/tenant-compose.yml:65`). The three node-project overlays each add a network: `egress-out` for the one service that may reach outside, `federation` for the controller alone, and `memory-net`, which is internal, for the per-tenant memory database (`deploy/compose.egress.yml:76`, `deploy/compose.federation.yml:49`, `deploy/compose.memory.yml:16`).

**Why it is this way.** The contract's network table: `proxy-gate` joins exactly the proxy and the gate, and the runner has no network (`docs/expectations/step-3b.md:119`, `docs/expectations/step-3b.md:116`). Revision 2 bound the member listener to `gate-edge` alone (`docs/expectations/step-3b.md:831`). The edge networks turn address masquerading off, so the gate and the node cannot open connections to the outside (`deploy/compose.yml:429`).

**Invariant:** no service of the base node project has a route out: the two edge networks do not masquerade and the rest are internal or `none`, and the first service with a route is the egress overlay's, on its own network (`deploy/compose.yml:429`, `deploy/compose.egress.yml:76`).

## DEP-02.5 The tenant project

```mermaid
flowchart TB
    PRJ["project stratum-tenant, one service<br/>deploy/tenant-compose.yml:42"]
    RUN["runner, restart unless-stopped,<br/>labelled with the node DID<br/>deploy/tenant-compose.yml:51"]
    HD["UID 0 of the tenant daemon, read-only root,<br/>no capabilities, no-new-privileges, network none<br/>deploy/tenant-compose.yml:59"]
    CMD["serve, runner.sock, the daemon socket,<br/>node DID required, lease bridge named,<br/>cgroup root<br/>deploy/tenant-compose.yml:66"]
    CEIL["ceilings from environment defaults:<br/>4 CPUs, 4 GiB, 512 pids, 1 GiB tmp<br/>deploy/tenant-compose.yml:78"]
    MNT["three long-form binds, none created if missing:<br/>socket, runner bridge, cgroup slice<br/>deploy/tenant-compose.yml:90"]
    PRJ --> RUN --> HD --> CMD --> CEIL --> MNT
```

**What it shows.** The base file is still one service and exactly three mounts. The runner restarts with its daemon or its user's service manager (`deploy/tenant-compose.yml:51`). It needs the node's DID, so it starts after the node project has made one, and it carries that DID as a label so that it can find its own container and its own image later (`deploy/tenant-compose.yml:55`, `deploy/tenant-compose.yml:73`, `deploy/README.md:697`). Every other thing the runner can be given, the workspace root, the optional workspace sockets and directories, the floor file, the project mounts file and the egress bridge, comes from an overlay file (DEP-02.8).

**Why it is this way.** The contract has the runner restart with its daemon (`docs/expectations/step-3b.md:657`) and refuse a create above its own ceilings, with the controller checking the node's (`docs/expectations/step-3b.md:614`, `docs/expectations/step-3b.md:429`).

**Debt:** the runner's ceilings are separate environment defaults, not read from the node's `limits.job_max_*`, so the two can drift apart (`deploy/tenant-compose.yml:24`, `deploy/tenant-compose.yml:79`).

**Tension:** the runner container runs as UID 0 so that the tenant daemon's socket admits it, which gives that one process the whole of the tenant daemon's API; the bound is that the daemon is rootless and its user owns nothing of the node's, not any restriction inside the runner's container (`deploy/tenant-compose.yml:57`, `deploy/host/stratum-host.sh:446`).

## DEP-02.6 The host installer

```mermaid
flowchart TB
    CK["check: read-only, one PASS or FAIL per item,<br/>exit 1 on any failure<br/>deploy/host/stratum-host.sh:877"]
    PR["prepare: root only, checks each item,<br/>creates only what is missing<br/>deploy/host/stratum-host.sh:1218"]
    AS["add-slots: workspace slots, Step 3b-3 only<br/>deploy/host/stratum-host.sh:1334"]
    UD["undo: reverses what the state file records,<br/>in reverse order<br/>deploy/host/stratum-host.sh:1516"]
    subgraph items["items"]
        I1["1 cgroup v2, cpu memory pids delegated<br/>deploy/host/stratum-host.sh:428"]
        I2["2 tenant user: system, locked, no SSH key,<br/>cannot write the rootful socket<br/>deploy/host/stratum-host.sh:446"]
        I3["3 one subordinate range each, not overlapping<br/>deploy/host/stratum-host.sh:487"]
        I4["4 lingering, user manager running<br/>deploy/host/stratum-host.sh:519"]
        I5["5 rootless daemon: checksums, systemd driver,<br/>live-restore off, seccomp<br/>deploy/host/stratum-host.sh:598"]
        I5S["5 tenant cgroup slice drop-in,<br/>user.slice started before the daemon<br/>deploy/host/stratum-host.sh:1082"]
        I6["6 bridge directories, mode 710, exact ACLs<br/>deploy/host/stratum-host.sh:679"]
        I8["8 images on the tenant daemon<br/>deploy/host/stratum-host.sh:1190"]
    end
    CK --> items
    PR --> items
    PR -.-> UD
    AS -.-> UD
```

**What it shows.** Every input is an option or a `STRATUM_*` variable; the script names no user, UID, address or path of any host (`deploy/host/stratum-host.sh:6-7`, `deploy/host/stratum-host.sh:22`). A failing item stops the run, so nothing after it is done (`deploy/host/stratum-host.sh:231`). Each bridge's ACL set is compared exactly with the expected one, and the owner and mode must read 710 (`deploy/host/stratum-host.sh:668`, `deploy/host/stratum-host.sh:670`). The state file records every item created, so `undo` reverses only what the script made and removes a directory only when it is empty (`deploy/host/stratum-host.sh:276`, `deploy/host/stratum-host.sh:1458`). `--dry-run` is supported by every command that changes anything and refused for `check` (`deploy/host/stratum-host.sh:80`, `deploy/host/stratum-host.sh:210`). Item 5 now has a second part: the runner bind-mounts the tenant manager's `user.slice` cgroup, which systemd creates only when a unit first lands in it, so the script writes a drop-in making the daemon want and follow that slice (`deploy/host/stratum-host.sh:1073`, `deploy/host/stratum-host.sh:1102`). `undo` without `--host` reverses one project's slots and bridges, and with `--host` it also reverses the host-wide items, but only once no project's records remain (`deploy/host/stratum-host.sh:1529`, `deploy/host/stratum-host.sh:1549`).

**Why it is this way.** Revision 1 made host preparation an installer that checks, then creates what is missing, with no delegation drop-in, extra bridge ACLs and `live-restore` checked (`docs/expectations/step-3b.md:813`). E3b.36 has `check` on the target host record the facts before any change (`docs/expectations/step-3b.md:639`).

**Invariant:** the installer adds what is missing and never rewrites what exists: existing subordinate ranges are not changed, the run stops instead, an existing drop-in that differs is refused, and a tenant user is created only with a new home, never adopting an existing one (`deploy/host/stratum-host.sh:954`, `deploy/host/stratum-host.sh:1112`, `deploy/host/stratum-host.sh:926`).

**Debt:** the installer makes the lease and runner bridges but not the egress bridge, which the egress overlays need; the operator makes it by hand with its own owner, mode and default ACL (`deploy/README.md:152`, `deploy/tenant-compose.egress.yml:22`).

## DEP-02.7 The start order, and why the installer comes first in an upgrade

```mermaid
sequenceDiagram
    autonumber
    participant AD as Administrator
    participant HI as stratum-host.sh
    participant NP as Node project
    participant TP as Tenant project
    AD->>HI: check, prepare dry run, prepare, check, once (deploy/README.md:695)
    HI-->>AD: bridges, tenant daemon and slice exist
    AD->>NP: up -d, signer then node, pod, gate, proxy (deploy/README.md:696)
    NP-->>AD: the node DID, taken from the signer on first start (deploy/compose.yml:33)
    AD->>TP: up -d with STRATUM_NODE_DID (deploy/README.md:697)
    AD->>TP: load and approve the job images (deploy/README.md:698)
    Note over AD,TP: Upgrade from a 3b-1 deployment: prepare the host first, then restart the node project, then start the tenant project (deploy/README.md:954)
```

**What it shows.** Neither project uses `depends_on`; each process waits for what it needs, and the node stays up, degraded, while the signer, the proxy or the runner is down (`deploy/README.md:693`, `deploy/compose.yml:30`). Layering an overlay changes none of this: each overlay adds a service or a mount and the same rule holds (`deploy/compose.egress.yml:40`).

**Why it is this way.** Contract revision 2: the node bind-mounts the runner bridge and refuses to start without it, so in an upgrade the installer runs before the node is restarted, although the contract had listed it after the proxy (`docs/expectations/step-3b.md:830`, `deploy/README.md:954`).

**Invariant:** a test fails the node project if any service has a `depends_on` (`crates/stratum-e2e/tests/e2e/compose.rs:2078`).

## DEP-02.8 Which Compose files make which project

```mermaid
flowchart TB
    subgraph nodeproj["node project, node daemon"]
        NB["compose.yml: five services, four one-offs<br/>deploy/compose.yml:50"]
        NEG["compose.egress.yml adds egress-jobs, egress-run, egress-out<br/>deploy/compose.egress.yml:40"]
        NFD["compose.federation.yml puts node on the federation network<br/>deploy/compose.federation.yml:17"]
        NMEM["compose.memory.yml adds the memory database<br/>deploy/compose.memory.yml:7"]
    end
    subgraph tenantproj["tenant project, tenant daemon"]
        TB["tenant-compose.yml: the runner, three binds<br/>deploy/tenant-compose.yml:42"]
        TW["tenant-compose.workspace.yml: workspace root, slots, image<br/>deploy/tenant-compose.workspace.yml:38"]
        TD["tenant-compose.defaults.yml: optional workspace flags, all empty by default<br/>deploy/tenant-compose.defaults.yml:51"]
        TF["tenant-compose.floor.yml: the floor file, one read-only bind<br/>deploy/tenant-compose.floor.yml:23"]
        TPR["tenant-compose.projects.yml: the project mounts file, one read-only bind<br/>deploy/tenant-compose.projects.yml:36"]
        TEG["tenant-compose.egress.yml: the egress bridge, read-write<br/>deploy/tenant-compose.egress.yml:36"]
    end
    NB --> NEG --> NFD --> NMEM
    TB --> TW --> TD --> TF --> TPR
    TW -.-> TEG
```

**What it shows.** Each overlay names the file it extends. The workspace file restates the base file's command word for word and adds the workspace flags, because Compose replaces `command` and merges `volumes` (`deploy/tenant-compose.workspace.yml:30`, `deploy/tenant-compose.workspace.yml:42`). The defaults file restates the same command again and adds every optional workspace flag as `--flag=${VARIABLE:-}`, so a variable left unset passes an empty value that turns the feature off (`deploy/tenant-compose.defaults.yml:53`, `deploy/tenant-compose.defaults.yml:81`). The floor and projects files add one read-only bind each and no command, so that the other files' flags are not dropped, and each takes its path from a variable with no default (`deploy/tenant-compose.floor.yml:26`, `deploy/tenant-compose.projects.yml:39`). The egress file adds one bind and one environment name (`deploy/tenant-compose.egress.yml:38`). The federation file restates the node's command to add `--federation-ca-file` and a read-only CA bind, and joins the node to one more network (`deploy/compose.federation.yml:19`, `deploy/compose.federation.yml:40`). The memory file holds one service, a database on an internal network with no published port (`deploy/compose.memory.yml:7`, `deploy/compose.memory.yml:27`).

**Why it is this way.** The base files stay what the contract describes, so a node that uses no overlay has the same services, mounts and networks as before (`deploy/compose.egress.yml:8`, `deploy/tenant-compose.workspace.yml:7`). A test pins the workspace override to the base file, the floor and projects overrides to one mount each, and the egress overlay to its two services (`crates/stratum-e2e/tests/e2e/compose.rs:1425`, `crates/stratum-e2e/tests/e2e/compose.rs:2324`, `crates/stratum-e2e/tests/e2e/compose.rs:2363`, `crates/stratum-e2e/tests/e2e/compose.rs:2991`).

**Invariant:** the floor and projects overrides each add exactly one mount, read-only, from a variable with no default, and no `command` (`deploy/tenant-compose.floor.yml:26`, `deploy/tenant-compose.projects.yml:39`).

**Debt:** the base command is written three times, in the base, workspace and defaults files, and in the federation file for the node, so a flag added to one is dropped by the others unless each is edited; the tests I found compare the workspace file to the base and read single flags of the defaults file (`deploy/tenant-compose.workspace.yml:42`, `deploy/tenant-compose.defaults.yml:53`, `deploy/compose.federation.yml:19`, `crates/stratum-e2e/tests/e2e/compose.rs:2430`).

**Open:** whether any test compares the defaults file's restated command prefix with the workspace file's; the compose test file reads the defaults file flag by flag (`crates/stratum-e2e/tests/e2e/compose.rs:2364`).

**Drift:** `tenant-compose.workspace.yml` says it adds "the three workspace flags" after the base command but adds four, the root, the source, the slots and the image (`deploy/tenant-compose.workspace.yml:30`, `deploy/tenant-compose.workspace.yml:62`). `tenant-compose.defaults.yml` calls itself an additive override but restates the entire command, so using it replaces the workspace file's command (`deploy/tenant-compose.defaults.yml:1`, `deploy/tenant-compose.defaults.yml:53`). `deploy/README.md` introduces the tenant project with one overlay, the workspace file, and describes the others only in later sections (`deploy/README.md:6`, `deploy/README.md:150`, `deploy/README.md:633`).

**Drift:** the job-image commands in `deploy/README.md` tag the report and probe images `0.1.0-alpha.11`, while every image in the Compose files and the Dockerfile's version argument is `0.1.0-alpha.20` (`deploy/README.md:477`, `deploy/compose.yml:69`, `deploy/Dockerfile:47`).

## DEP-02.9 Trust boundary: who holds what

```mermaid
flowchart TB
    subgraph host["host, root"]
        HS["stratum-host.sh makes users, daemon, bridges<br/>deploy/host/stratum-host.sh:1218"]
    end
    subgraph nd["node daemon, node user"]
        SG["signer: keys and secrets, no network<br/>deploy/compose.yml:127"]
        ND["node: state and control, no keys<br/>deploy/compose.yml:63"]
        GT["gate: nothing durable, run read-only<br/>deploy/compose.yml:160"]
        PX["proxy: lease bridge, signer-app read-only<br/>deploy/compose.yml:205"]
        EJ["egress-jobs: the only route out<br/>deploy/compose.egress.yml:49"]
    end
    subgraph td["tenant daemon, tenant user"]
        RN["runner: the daemon socket,<br/>runner bridge, cgroup slice<br/>deploy/tenant-compose.yml:45"]
        JB["job containers: their own lease directory only<br/>deploy/compose.yml:225"]
    end
    HS --> nd
    HS --> td
    RN --> JB
    EJ --> JB
```

**What it shows.** The administrator's host script is the only root step; it makes the two bridge directories and everything the tenant daemon needs, then the two projects run unprivileged (`deploy/host/stratum-host.sh:1155`). The signer is the only holder of key material and of the members' secrets and has no network (`deploy/compose.yml:135`, `deploy/compose.yml:151`). The node holds state and the control directory but reads `signer-admin` read-only and mounts no keys (`deploy/compose.yml:99`, `deploy/compose.yml:101`, `deploy/compose.yml:104`). The gate holds nothing durable and sees only the controller's sockets, read-only (`deploy/compose.yml:191`). The proxy can sign only through `signer-app` and reaches only the gate's second listener (`deploy/compose.yml:223`, `deploy/compose.yml:233`). The runner holds the tenant daemon's socket, the one capability that can start containers, and gives each job only its own lease directory (`deploy/tenant-compose.yml:90`, `deploy/compose.yml:225`). The egress service holds no key, no lease secret and no secret value, and a job reaches the outside only through the socket the service places in its own lease directory (`deploy/compose.egress.yml:13`, `deploy/compose.egress.yml:16`).

**Why it is this way.** The two projects authenticate to each other only through mounts, directory permissions and the lease secret, never through peer credentials, because a peer's UID across two user namespaces is the overflow UID (`docs/expectations/step-3b.md:809`).

**Invariant:** the node does not mount the lease bridge, and the proxy does not mount the runner bridge, which a test refuses (`deploy/compose.yml:113`, `crates/stratum-e2e/tests/e2e/compose.rs:2129`).

## DEP-02.10 States of the node while its neighbours start and stop

```mermaid
stateDiagram-v2
    [*] --> Starting
    Starting --> Starting: first start and signer-admin.sock does not answer, restart unless-stopped tries again, deploy/compose.yml:33
    Starting --> Running: signer answers and the store names the node DID
    Running --> Degraded: signer, proxy or runner goes down, the node stays up, deploy/compose.yml:38
    Degraded --> Running: the missing service answers again
    Starting --> Refused: legacy key material still in state, deploy/compose.yml:42
    Refused --> Starting: keymove has run, deploy/compose.yml:44
```

**What it shows.** On its first start the controller refuses to start until `signer-admin.sock` answers, and the restart policy runs it again until it does; once the store names its node DID it starts without the signer and reports itself degraded, not stopped (`deploy/compose.yml:33`, `deploy/compose.yml:40`). A version 1 node key left in the state volume stops it until `keymove`, which sits behind its profile, has been run by hand (`deploy/compose.yml:42`, `deploy/compose.yml:44`). `depends_on` is left out because Compose may stop or restart a dependent with the service it depends on, and the node must stay up while the signer is down (`deploy/compose.yml:35`).

**Why it is this way.** Contract E3b.35a requires the node to stay up, degraded, while the signer is down (`deploy/compose.yml:38`, `deploy/README.md:693`).

**Open:** the compose comment says the host trial checks how `docker compose stop signer` treats a dependent; I did not find the record that closes that check (`deploy/compose.yml:38`).
