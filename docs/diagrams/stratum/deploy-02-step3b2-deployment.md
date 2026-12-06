---
id: DEP-02
title: The Step 3b-2 deployment, the proxy service, the tenant project and the host installer
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md, ../stratum/deploy/README.md]
adrs: [D01, D08]
sources:
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/tenant-compose.yml
  - ../stratum/deploy/registry-workspace.sh
  - ../stratum/deploy/host/stratum-host.sh
  - ../stratum/deploy/README.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

Step 3b-2 adds three things to the deployment of DEP-01. The node project in `deploy/compose.yml` gains a `proxy` service and a `proxy-run` volume, and the node itself two host binds (`deploy/compose.yml:198`, `deploy/compose.yml:391`, `deploy/compose.yml:115`). A second Compose project, `deploy/tenant-compose.yml`, runs the runner on the tenant daemon (`deploy/tenant-compose.yml:35`, `deploy/tenant-compose.yml:42`). And `deploy/host/stratum-host.sh` is the root-run installer that makes the tenant daemon user, its rootless daemon and the two bridge directories the projects meet in (`deploy/host/stratum-host.sh:3`). The Dockerfile now builds eight runtime images (`deploy/Dockerfile:3`).

Read this topic to learn: which image each binary ships in and how the workspace build gets the new crates; who mounts which volume and which bind; which networks each service joins; what the tenant project runs and with which mounts; what each installer command does; and the order a fresh start and an upgrade must follow.

Step 3b-2 shipped in alpha.4 and ran on two rootless daemons in the [host trial](https://github.com/DreamLab-AI/stratum/blob/7b9c652/docs/evidence/step-3/step-3b2-host-trial.md). DEP-01 stays the record of the Step 3b-1 deployment; its panels on images, code sources, mounts and networks are frozen and succeeded here. The system the deployment carries is FLOW-07.

## For the business

The node now runs on two container engines on one machine. The node's own engine runs the node, its key service, its front door, the members' data and the new door for applications. A second engine, owned by a separate user that owns nothing of the node's, runs the applications themselves and one small service that starts and stops them. The two engines share no network; they meet only through two folders on the host, each with exactly the permissions one side needs.

Preparing the machine for that is a one-off job for the host's administrator, done with one script that checks the machine, says what is missing, creates only that, and can undo what it made. The script names no user, number or path of any particular machine: everything comes from its options.

## DEP-02.1 Eight runtime images from one Dockerfile

```mermaid
flowchart TB
    WS["workspace stage builds eight binaries,<br/>cargo auditable, locked<br/>deploy/Dockerfile:120"]
    AU["every binary checked auditable<br/>deploy/Dockerfile:129"]
    subgraph nodeimgs["node project images"]
        NODE["node: stratumd, signer, client,<br/>the only VOLUME<br/>deploy/Dockerfile:287"]
        SIGN["signer<br/>deploy/Dockerfile:205"]
        GATE["gate<br/>deploy/Dockerfile:172"]
        POD["pod<br/>deploy/Dockerfile:187"]
        PPX["pod-proxy, user 65532, no VOLUME<br/>deploy/Dockerfile:221"]
    end
    subgraph tenantimgs["tenant project image"]
        RUN["runner, image user 65532,<br/>run as UID 0 by Compose<br/>deploy/Dockerfile:237"]
    end
    subgraph jobimgs["job images, built by hand"]
        REP["report, no command, lease dir /run/stratum<br/>deploy/Dockerfile:249"]
        PRB["probe<br/>deploy/Dockerfile:260"]
    end
    WS --> AU
    AU --> nodeimgs
    AU --> tenantimgs
    AU --> jobimgs
```

**What it shows.** One file, eight targets: the node project builds five, the tenant project the runner, and the two job images are built by hand and loaded into the tenant daemon (`deploy/Dockerfile:14`). Runtime images are distroless and pinned by digest (`deploy/Dockerfile:272`). No stage but `node` declares a `VOLUME` (`deploy/Dockerfile:18`).

**Why it is this way.** A declared `VOLUME` gets an anonymous writable volume from Docker, and the runner and approval both refuse an image that declares one, so the job images must declare none (`deploy/Dockerfile:18`, `docs/expectations/step-3b.md:616`). The runner image keeps its own user at 65532 even though Compose runs it as UID 0, because only UID 0 inside the tenant daemon's namespace may use that daemon's socket (`deploy/Dockerfile:237`, `deploy/tenant-compose.yml:47`).

## DEP-02.2 Where each binary's code comes from

```mermaid
flowchart TB
    RW["registry-workspace.sh writes the image workspace<br/>deploy/registry-workspace.sh:19"]
    IN["internal members: store, signer, controller, gate,<br/>pod-launch, work-wire, pod-proxy, runner, node-sdk, report<br/>deploy/registry-workspace.sh:19"]
    CR["stratum-node-core and stratum-node-config<br/>from crates.io<br/>deploy/registry-workspace.sh:33"]
    CP["the new crates copied into the workspace stage<br/>deploy/Dockerfile:92"]
    CL["the stratum client installed from crates.io<br/>at a pinned version against a committed checksum<br/>deploy/Dockerfile:147"]
    RW --> IN
    RW --> CR
    IN --> CP
    CL -.-> NODEI["node image<br/>deploy/Dockerfile:287"]
    CP -.-> NODEI
```

**What it shows.** The image's workspace takes the two published libraries from crates.io and every unpublished crate from this repository, the five Step 3b-2 crates included (`deploy/registry-workspace.sh:19`, `deploy/registry-workspace.sh:38`). The `stratum` client in the node image is the published crate, not the working tree (`deploy/Dockerfile:147`).

**Why it is this way.** ADR D01 ships the published crates through crates.io and the rest from the repository, so the image proves the published versions work with the node (`docs/design/ADR.md:7`).

**Open:** the client's `app`, `application` and `installations` commands reach the node image only once a published `stratum-node-cli` carries them; the image pins the version it installs (`deploy/Dockerfile:147`).

## DEP-02.3 Who mounts which volume and which bind

```mermaid
flowchart TB
    subgraph vols["named volumes"]
        KEYS["keys: signer, and the one-offs<br/>deploy/compose.yml:149"]
        SAD["signer-admin: signer rw, node ro<br/>deploy/compose.yml:102"]
        SAP["signer-app: signer rw, proxy ro<br/>deploy/compose.yml:216"]
        RUNV["run: node rw, gate ro<br/>deploy/compose.yml:184"]
        PRV["proxy-run: node rw, proxy ro<br/>deploy/compose.yml:217"]
    end
    subgraph binds["host binds, create_host_path false"]
        RB["runner bridge: runner rw, node ro<br/>deploy/compose.yml:115"]
        LB["lease bridge: proxy rw, each job its own LEASE ro<br/>deploy/compose.yml:221"]
        DS["tenant daemon socket: runner<br/>deploy/tenant-compose.yml:80"]
        CG["tenant cgroup slice, read-only: runner<br/>deploy/tenant-compose.yml:93"]
    end
```

**What it shows.** The proxy mounts only `signer-app` and `proxy-run`, both read-only, and the lease bridge; it never mounts `run`, so it cannot reach `gate.sock` or `tenant.sock` (`deploy/compose.yml:197`). The node mounts the runner bridge read-only and never the lease bridge (`deploy/compose.yml:112`, `deploy/compose.yml:117`). The runner names the lease bridge to the daemon for each job's mount but does not mount it itself (`deploy/tenant-compose.yml:63`). Neither bridge path is written in the Compose files: each comes from a required variable, and Compose refuses to start while one is unset (`deploy/compose.yml:115`, `deploy/compose.yml:221`).

**Why it is this way.** A socket can be created only by a user with write permission on its directory, so whoever mounts a directory read-write is the side that may create its socket (`docs/expectations/step-3b.md:76`). A long-form bind with `create_host_path: false` stops the container on a missing directory instead of letting the daemon create an empty one with the wrong owner (`deploy/compose.yml:119`).

**Invariant:** `keys` is mounted by the signer alone among the long-running services, and `signer-admin` by the node alone besides the signer (`deploy/compose.yml:149`, `deploy/compose.yml:102`).

## DEP-02.4 Networks, and which services have none

```mermaid
flowchart TB
    subgraph edge["edge networks, masquerading off"]
        NE["node-edge: node<br/>deploy/compose.yml:423"]
        GE["gate-edge: gate, alias gate-member-listener<br/>deploy/compose.yml:420"]
    end
    subgraph internal["internal networks"]
        GP["gate-pod: gate, pod<br/>deploy/compose.yml:414"]
        NP["node-pod: node, pod<br/>deploy/compose.yml:416"]
        PG["proxy-gate: proxy, gate, alias gate-proxy-listener<br/>deploy/compose.yml:418"]
    end
    subgraph none["no network"]
        SG["signer and the one-offs<br/>deploy/compose.yml:135"]
        RN["runner and every job container,<br/>on the tenant daemon<br/>deploy/compose.yml:406"]
    end
```

**What it shows.** The proxy joins `proxy-gate` and nothing else, and the gate's two listeners are bound each to an alias that exists on one network (`deploy/compose.yml:169`, `deploy/compose.yml:172`, `deploy/compose.yml:190`). The tenant project publishes no port and has no network (`deploy/tenant-compose.yml:32`, `deploy/tenant-compose.yml:53`).

**Why it is this way.** The contract's network table: `proxy-gate` joins exactly the proxy and the gate, and the runner has no network (`docs/expectations/step-3b.md:110`, `docs/expectations/step-3b.md:107`). Revision 2 bound the member listener to `gate-edge` alone (`docs/expectations/step-3b.md:817`).

## DEP-02.5 The tenant project

```mermaid
flowchart TB
    PRJ["project stratum-tenant, one service<br/>deploy/tenant-compose.yml:35"]
    RUN["runner, restart unless-stopped<br/>deploy/tenant-compose.yml:44"]
    HD["UID 0 of the tenant daemon, read-only root,<br/>no capabilities, no-new-privileges, network none<br/>deploy/tenant-compose.yml:47"]
    CMD["serve, runner.sock, the daemon socket,<br/>node DID required, lease bridge named,<br/>cgroup root<br/>deploy/tenant-compose.yml:57"]
    CEIL["ceilings from environment defaults:<br/>4 CPUs, 4 GiB, 512 pids, 1 GiB tmp<br/>deploy/tenant-compose.yml:67"]
    PRJ --> RUN --> HD --> CMD --> CEIL
```

**What it shows.** The runner restarts with its daemon or its user's service manager (`deploy/tenant-compose.yml:44`). It needs the node's DID, so it starts after the node project has made one (`deploy/tenant-compose.yml:61`, `deploy/README.md:187`).

**Why it is this way.** The contract has the runner restart with its daemon (`docs/expectations/step-3b.md:222`) and refuse a create above its own ceilings, with the controller checking the node's (`docs/expectations/step-3b.md:417`).

**Debt:** the runner's ceilings are separate environment defaults, not read from the node's `limits.job_max_*`, so the two can drift apart (`deploy/tenant-compose.yml:24`).

## DEP-02.6 The host installer

```mermaid
flowchart TB
    CK["check: read-only, one PASS or FAIL per item,<br/>exit 1 on any failure<br/>deploy/host/stratum-host.sh:57"]
    PR["prepare: root only, checks each item,<br/>creates only what is missing<br/>deploy/host/stratum-host.sh:1139"]
    AS["add-slots: workspace slots, Step 3b-3 only<br/>deploy/host/stratum-host.sh:59"]
    UD["undo: reverses what the state file records,<br/>in reverse order<br/>deploy/host/stratum-host.sh:60"]
    subgraph items["items"]
        I1["1 cgroup v2, cpu memory pids delegated<br/>deploy/host/stratum-host.sh:433"]
        I2["2 tenant user: system, locked, no SSH key,<br/>cannot write the rootful socket<br/>deploy/host/stratum-host.sh:446"]
        I3["3 one subordinate range each, not overlapping<br/>deploy/host/stratum-host.sh:487"]
        I4["4 lingering, user manager running<br/>deploy/host/stratum-host.sh:519"]
        I5["5 rootless daemon: checksums, systemd driver,<br/>live-restore off, seccomp<br/>deploy/host/stratum-host.sh:598"]
        I6["6 bridge directories, mode 710, exact ACLs<br/>deploy/host/stratum-host.sh:655"]
        I8["8 images on the tenant daemon<br/>deploy/host/stratum-host.sh:870"]
    end
    CK --> items
    PR --> items
    PR -.-> UD
```

**What it shows.** Every input is an option or a `STRATUM_*` variable; the script names no user, UID, address or path of any host (`deploy/host/stratum-host.sh:6`, `deploy/host/stratum-host.sh:28`). A failing item stops the run, so nothing after it is done (`deploy/host/stratum-host.sh:231`). Each bridge's ACL set is compared exactly with the expected one (`deploy/host/stratum-host.sh:671`). The state file records every item created, so `undo` reverses only what the script made and removes a directory only when it is empty (`deploy/host/stratum-host.sh:276`, `deploy/host/stratum-host.sh:1347`). `--dry-run` is supported by every command that changes anything (`deploy/host/stratum-host.sh:80`).

**Why it is this way.** Revision 1 made host preparation an installer that checks, then creates what is missing, with no delegation drop-in, extra bridge ACLs and `live-restore` checked (`docs/expectations/step-3b.md:799`). E3b.36 has `check` on the target host record the facts before any change (`docs/expectations/step-3b.md:625`).

**Invariant:** the installer adds what is missing and never rewrites what exists: existing subordinate ranges are not changed, the run stops instead, and a tenant user is created only with a new home, never adopting an existing one (`deploy/host/stratum-host.sh:953`, `deploy/host/stratum-host.sh:925`).

## DEP-02.7 The start order, and why the installer comes first in an upgrade

```mermaid
flowchart TB
    H["1 host preparation, once<br/>deploy/README.md:187"]
    N["2 node project: signer, node, pod, gate, proxy<br/>deploy/README.md:188"]
    T["3 tenant project: runner with the node DID<br/>deploy/README.md:189"]
    I["4 load and approve the job images<br/>deploy/README.md:190"]
    U["upgrade: prepare the host before the upgraded<br/>node first starts, then start proxy and tenant project<br/>deploy/README.md:397"]
    H --> N --> T --> I
    U -.-> H
```

**What it shows.** Neither project uses `depends_on`; each process waits for what it needs, and the node stays up, degraded, while the signer, the proxy or the runner is down (`deploy/README.md:185`, `deploy/compose.yml:30`).

**Why it is this way.** Contract revision 2: the node bind-mounts the runner bridge and refuses to start without it, so in an upgrade the installer runs before the node is restarted, although the contract had listed it after the proxy (`docs/expectations/step-3b.md:816`, `deploy/README.md:397`).
