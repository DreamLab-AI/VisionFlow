---
id: DEP-01
title: The Step 3b-1 container images and compose project
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md, ../stratum/deploy/README.md]
adrs: [D01, D08, D12, D14]
sources:
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/registry-workspace.sh
  - ../stratum/deploy/refresh-lock.sh
  - ../stratum/deploy/Cargo.lock
  - ../stratum/deploy/stratum-node-cli.sha256
  - ../stratum/deploy/solid-pod-rs-server.sha256
  - ../stratum/deploy/cargo-auditable.sha256
  - ../stratum/deploy/README.md
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/.github/workflows/ci.yml
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/statelock.rs
  - ../stratum/crates/stratum-controller/src/api/public.rs
  - ../stratum/crates/stratum-node-config/src/schema.rs
  - ../stratum/crates/stratum-gate/src/main.rs
  - ../stratum/crates/stratum-gate/src/lib.rs
  - ../stratum/crates/stratum-signer/src/main.rs
  - ../stratum/crates/stratum-signer/src/keymove.rs
  - ../stratum/crates/stratum-gate/tests/gate/app_keys.rs
  - ../stratum/crates/stratum-e2e/tests/e2e/support/stack.rs
  - ../stratum/crates/stratum-e2e/tests/e2e/step3b1.rs
  - ../stratum/crates/stratum-e2e/tests/e2e/compose.rs
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/operations/05-images-and-the-node-project.md` (OP-05)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`deploy/` turns the workspace into one Compose project of four long-running services and four profile-gated one-offs. The node (`stratumd`) serves the administrator API, the signer (`stratum-signer`) holds every private key and serves two Unix sockets, the gate (`stratum-gate`) admits tenant and application requests, and the pod server runs behind `stratum-pod-launch`. The one-offs are `restore`, `purge`, `signer-recipients` and `keymove`. Four runtime images come from one Dockerfile: `node` (which also runs `restore`, `purge` and `keymove`), `signer` (the signer and `signer-recipients`), `gate` and `pod`.

Read this topic to learn where each binary's code comes from, which service mounts which volume and which socket (and whether read-only), which services share a network and which have none, why the daemons bind a non-loopback address inside the container and why that is still loopback-only from the host's point of view, and which promises of the contracts and of ADR D01 the images do not keep yet.

The Dockerfile has a shared tools stage with `cargo-auditable` (DEP-01.6), a workspace stage that builds four binaries against the deployment lock file, a client stage and a pod-server stage, and four runtime targets, `signer` among them (DEP-01.11). The earlier build-stage and runtime-stage panels are frozen (DEP-01.1, DEP-01.2, DEP-01.7) and superseded by DEP-01.6 and DEP-01.11; the loopback panel DEP-01.3 is superseded by DEP-01.12 now that both port mappings are under test. DEP-01.8 draws the volume and socket mounts, DEP-01.9 the networks, and DEP-01.10 the one-off services and the upgrade order.

What this topic does not cover: the daemon's boot sequence and HTTP surface (NODE-03), the signer's keystore (NODE-02, FLOW-05), the gate's checks (NODE-04), the pod launcher's start (NODE-05), the restore mechanics (FLOW-02), the member lifecycle that `purge` ends (FLOW-04), the Step 3 system as a whole (FLOW-06), or the CLI's setup flow (PUB-03, FLOW-01).

Step 3b-2 adds the `proxy` service, the tenant Compose project, two host binds and the host installer, and changes the upgrade order so that the installer runs before the node restarts; those are DEP-02, with the start and upgrade order in DEP-02.7. The panels here on images, code sources, mounts and networks are frozen at the Step 3b-1 deployment and succeeded there.

## For the business

The node ships as four containers that only the machine running it can reach. There is no encryption on the wire and no remote administration in this step, so the deployment's whole security posture rests on two ports (the administrator port and the member port) being published to the host's own loopback address and nowhere else, and on the network split between the containers. An operator who edits those port lines in the compose file exposes an unauthenticated setup page and, before the node is claimed, a bootstrap route to the network.

The private keys no longer sit with the node's state. They live in a separate volume that only the signer container mounts, and the signer has no network at all; the node asks it to sign over a socket it may only read. The gate holds nothing durable and sees only the sockets the node offers it. A second listener on the gate is wired for the application proxy of a later step, bound only on that proxy's own network, and no service joins that network yet.

The images are built from the public crates as anyone could download them, with checksums committed, and every binary carries its dependency list so it can be audited after the fact. Backups are written inside the same storage volume as the state they protect; the operator has to copy them somewhere else for them to be worth anything. The health endpoint now reports the lock-file checksum of the build, but its "which image is this" field is still empty in this deployment, so monitoring cannot yet tell two image digests apart from the outside.

## DEP-01.1 Where each binary's code comes from

> **Superseded** by DEP-01.6 at ba06669 (frozen at d93cefc).

```mermaid
flowchart TB
    subgraph REPO["this repository"]
        INT["stratum-store, stratum-signer,<br/>stratum-controller sources<br/>deploy/Dockerfile:22"]
        RW["registry-workspace.sh rewrites members<br/>and drops the path of the two libraries<br/>deploy/registry-workspace.sh:23"]
        LOCK["deploy/Cargo.lock, registry source<br/>with checksum for node-config and node-core<br/>deploy/Cargo.lock:1844"]
        SUM["committed archive SHA-256<br/>deploy/stratum-node-cli.sha256:1"]
    end
    subgraph CRATES["crates.io"]
        LIB["stratum-node-core<br/>stratum-node-config<br/>deploy/Cargo.lock:1858"]
        CLI["stratum-node-cli 0.1.0-alpha.1<br/>with the lock file it ships"]
    end
    subgraph BUILD["build stage, digest-pinned rust image<br/>deploy/Dockerfile:18"]
        B1["cargo build --release --locked<br/>-p stratum-controller<br/>deploy/Dockerfile:31"]
        B2["cargo install --locked, then<br/>sha256sum -c on the archive<br/>deploy/Dockerfile:35"]
    end
    INT --> RW --> B1
    LOCK --> B1
    LIB --> B1
    CLI --> B2
    SUM --> B2
    B1 --> D["stratumd"]
    B2 --> S["stratum"]
```

**What it shows.** `stratumd` is compiled from the repository's internal crates against the two published libraries, whose versions and checksums are fixed by `deploy/Cargo.lock`. `stratum` is not compiled against that lock file at all: it is installed from crates.io with its own shipped lock and pinned by an archive checksum.

**Why it is this way.** E1.18 (`docs/expectations/step-1.md:60`) requires the published crates to come from crates.io with a committed lock file, and the contract change that moved `restore`, `verify-restore` and `audit verify` into `stratumd` (`docs/expectations/step-1.md:98`) made the CLI depend only on the two published libraries, so it can be installed from the registry on its own. The script and the lock share one generator so the lock always describes what the image compiles (`deploy/registry-workspace.sh:6`).

**Tension (E1.18 check vs deploy):** the check for E1.18 says the deployment lock file names the registry source "with checksums for the three crates" (`docs/expectations/step-1.md:60`), but `deploy/Cargo.lock` carries entries only for `stratum-node-config` and `stratum-node-core` (`deploy/Cargo.lock:1844`, `deploy/Cargo.lock:1858`); `stratum-node-cli` is pinned by a separate archive digest (`deploy/stratum-node-cli.sha256` at aff3114, checked at `deploy/Dockerfile:49`).

**Invariant:** the deployment manifest can never silently fall back to a path dependency on a published crate: the script fails if any `crates/stratum-node-` path survives the rewrite (`deploy/registry-workspace.sh:31`).

## DEP-01.2 The two image stages and what reaches the runtime

> **Superseded** by DEP-01.7 at ba06669 (frozen at d93cefc).

```mermaid
flowchart TB
    subgraph S1["stage build"]
        R["rust 1.99 slim bookworm<br/>pinned by sha256 digest<br/>deploy/Dockerfile:18"]
        V["volume root created 0700<br/>owned by 65532<br/>deploy/Dockerfile:41"]
    end
    subgraph S2["runtime stage"]
        DL["distroless cc debian12 nonroot<br/>pinned by sha256 digest<br/>deploy/Dockerfile:44"]
        BIN["stratumd and stratum in /usr/local/bin<br/>deploy/Dockerfile:46"]
        VOL["/var/lib/stratum, chown 65532<br/>deploy/Dockerfile:48"]
        U["USER 65532<br/>deploy/Dockerfile:50"]
        EP["ENTRYPOINT stratumd, CMD serve<br/>--state-dir /var/lib/stratum/state<br/>--bind-private-network<br/>deploy/Dockerfile:58"]
    end
    R --> BIN
    V --> VOL
    DL --> BIN --> U --> EP
    VOL --> U
```

**What it shows.** Only the two binaries and an empty, private volume root cross from the build stage to a distroless runtime with no shell. The daemon runs unprivileged and its default command serves with an explicit state directory inside the volume.

**Why it is this way.** ADR D01 asks for digest-pinned builder and distroless runtime bases with no floating `apt-get` (`docs/design/ADR.md:7`); both `FROM` lines carry a digest and neither stage installs packages. A named volume copies ownership and mode from the image path it is mounted on, so creating `/var/lib/stratum` as `0700` for UID 65532 gives a fresh volume the right owner (`deploy/Dockerfile:51`). The state directory itself is created by the daemon at boot (`crates/stratum-controller/src/boot.rs:162`).

**Drift (ADR D01 vs deploy):** ADR D01 names `cargo-deny`, `cargo-audit` and `cargo-auditable` as supply-chain gates "from Step 1" (`docs/design/ADR.md:7`). Repository CI runs `cargo-deny` (`.github/workflows/ci.yml:41`), but nothing runs `cargo-audit`, and the image build embeds no `cargo-auditable` SBOM (`deploy/Dockerfile:113`, `deploy/Dockerfile:147`).

**Invariant:** the default backup directory lies inside the same volume as the state directory: `storage.backup_dir` defaults to `/var/lib/stratum/backups` (`crates/stratum-node-config/src/schema.rs:471`) while the image serves `/var/lib/stratum/state` from the one volume (`deploy/Dockerfile:63`).

**Debt:** the compose file and the guide both tell the operator to copy backups off the volume (`deploy/compose.yml:31`, `deploy/README.md:72`), but nothing in the deployment does so, so a lost volume loses state and backups together.

## DEP-01.3 Why a non-loopback bind is still loopback-only

> **Superseded** by DEP-01.12 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    H["host loopback, port 7460<br/>published by compose<br/>deploy/compose.yml:63"]
    subgraph NS["container network namespace"]
        L["listener on all container interfaces<br/>--listen with --bind-private-network<br/>deploy/compose.yml:51"]
        CK{"override given and<br/>scope LoopbackOnly?<br/>crates/stratum-controller/src/boot.rs:158"}
        RF["refuse start, non-loopback listen<br/>crates/stratum-controller/src/boot.rs:159"]
        CF["configured listen.address<br/>always required loopback<br/>crates/stratum-controller/src/boot.rs:213"]
        W["warn at start, caller asserted<br/>a private network<br/>crates/stratum-controller/src/server.rs:687"]
        HP["Host and Origin rules unchanged<br/>crates/stratum-controller/src/server.rs:256"]
    end
    G["gate takes the same flag for<br/>--listen and --proxy-listen<br/>crates/stratum-gate/src/main.rs:34"]
    H --> L --> CK
    CK -- "yes" --> RF
    CK -- "no, PrivateNetwork" --> W --> HP
    CF -. "used only without --listen" .-> HP
    G -.-> L
```

**What it shows.** Inside the container the daemon binds every interface, because a published port arrives on the container's own interface and never on its loopback. The flag that allows it is accepted only together with `--listen` (`crates/stratum-controller/src/main.rs:88`) and relaxes nothing but the bind check: request `Host` must still be a loopback name or literal. The gate takes the same flag for its member listener and its proxy listener (`crates/stratum-gate/src/main.rs:43`), and the compose file gives it both addresses (`deploy/compose.yml:168`, `deploy/compose.yml:171`).

**Why it is this way.** Added by the contract change for `--bind-private-network` (`docs/expectations/step-1.md:114`): the flag is the operator's statement that the namespace is private and the port is published on the host's loopback address only. The compose file carries that statement as port mappings prefixed with the host's loopback address (`deploy/compose.yml:93`, `deploy/compose.yml:179`), and its header tells the operator not to change the prefix (`deploy/compose.yml:7`). The refusal is also made before the state lock is taken (`crates/stratum-controller/src/server.rs:925`).

**Invariant:** a configured `listen.address` can never open a non-loopback socket, with or without the flag; only an explicit `--listen` override can (`crates/stratum-controller/src/boot.rs:246`, `crates/stratum-controller/src/boot.rs:247`).

**Open:** the guarantee that the host ports are loopback-only lives in two lines of `deploy/compose.yml` (`deploy/compose.yml:93`, `deploy/compose.yml:179`). The daemon cannot see how its port was published, so a mapping changed to all host interfaces would start without complaint apart from the start-up warning (`crates/stratum-controller/src/server.rs:860`). The guide gives the operator a manual check (`deploy/README.md:233`), and an end-to-end test asserts the gate's mapping starts with the loopback address (the E3b.33 Compose test in `crates/stratum-e2e/tests/e2e/step3b1.rs` at ba06669), but nothing automated asserts the node's mapping. Who owns that check before a later step brings TLS?

## DEP-01.4 Compose hardening and what `/readyz` reports from it

```mermaid
flowchart TB
    subgraph SVC["every service, shared hardening block"]
        U["runs as UID and GID 65532<br/>deploy/compose.yml:53"]
        RO["read-only root filesystem<br/>tmpfs on /tmp<br/>deploy/compose.yml:54"]
        CAP["cap_drop ALL<br/>deploy/compose.yml:55"]
        NNP["no-new-privileges<br/>deploy/compose.yml:58"]
        ENV["no environment section on any service, so<br/>STRATUM_IMAGE_DIGESTS is unset<br/>deploy/compose.yml:63"]
    end
    subgraph D["stratumd"]
        E["read STRATUM_IMAGE_DIGESTS,<br/>absent gives None<br/>crates/stratum-controller/src/main.rs:247"]
        R["/readyz image_digests field<br/>crates/stratum-controller/src/api/public.rs:134"]
        B["/readyz build field, lock file hash<br/>crates/stratum-controller/src/api/public.rs:143"]
    end
    LK["image build exports the lock file hash<br/>deploy/Dockerfile:110"]
    ENV --> E --> R
    R --> N["image_digests is null"]
    LK --> B
```

**What it shows.** The shared hardening block gives every service a non-root user, a read-only root filesystem with a tmpfs for `/tmp`, no capabilities and no privilege escalation; the node, gate and pod services merge it with the same anchor (`deploy/compose.yml:64`, `deploy/compose.yml:154`, `deploy/compose.yml:229`), and so do the signer and the one-offs. The daemon reports image digests only when the environment supplies them as a JSON object, and the compose project supplies none. It also reports the version and the lock file's SHA-256 under `build`, which the image build supplies at compile time (`deploy/Dockerfile:110`, `crates/stratum-controller/src/api/public.rs:23`).

**Why it is this way.** E1.13 allows `null` "when the environment supplies none" (`docs/expectations/step-1.md:55`). ADR D08 wants readiness to report deployed digests (`docs/design/ADR.md:14`); the image cannot know its own digest at build time, so the value has to come from whoever starts the container. The lock file hash is the part of the image's identity the build can know, so the build supplies it.

**Tension (ADR D08 vs compose):** ADR D08 has readiness "reporting deployed digests and config hash" (`docs/design/ADR.md:14`), while the shipped compose project leaves `STRATUM_IMAGE_DIGESTS` unset (`deploy/compose.yml:63`), so `/readyz` always reports `image_digests: null` in this deployment (`crates/stratum-controller/src/main.rs:252`). The `build` field narrows the gap but is not a digest.

**Invariant:** a malformed `STRATUM_IMAGE_DIGESTS` refuses the start rather than reporting a wrong value (`crates/stratum-controller/src/main.rs:249`, `crates/stratum-controller/src/main.rs:274`).

## DEP-01.5 The operator path through the containers

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator on the host
    participant CMP as compose<br/>deploy/compose.yml:62
    participant SG as signer<br/>deploy/compose.yml:127
    participant ND as stratumd serve<br/>crates/stratum-controller/src/main.rs:266
    participant VOL as state volume<br/>deploy/compose.yml:99
    OP->>CMP: up with build and the node env file, then read the node log (deploy/README.md:99)
    CMP->>SG: start the signer, which makes the node key in keys (crates/stratum-signer/src/main.rs:43)
    CMP->>ND: start serve with the signer socket (deploy/compose.yml:71)
    ND->>VOL: boot, write the bootstrap token file (crates/stratum-controller/src/boot.rs:215)
    ND-->>OP: listening on the address, node DID (crates/stratum-controller/src/main.rs:294)
    OP->>VOL: copy the token file out under umask 077 (deploy/README.md:112)
    OP->>ND: stratum setup with the token file and expect-node (deploy/README.md:114)
    OP->>ND: config apply node.canonical_origin, restart node, pod starts (deploy/README.md:124)
    OP->>SG: signer-recipients one-off sets the age recipient (deploy/README.md:286)
    OP->>ND: config apply backup.age_recipients, then backup (deploy/README.md:288)
    ND->>VOL: backup directory inside the volume (crates/stratum-node-config/src/schema.rs:472)
    OP->>VOL: stop everything, restore offline from a host directory (deploy/README.md:337)
```

**What it shows.** The documented run book: start four services, read the node DID from the log, copy the bootstrap token out of the volume, claim with the DID pinned, set the canonical origin and restart so the pod server can start, set both sets of backup recipients, back up with all four services up, and restore offline in a separate container with no network. FLOW-01 draws the claim itself and FLOW-02 the backup and restore.

**Why it is this way.** ADR D02 requires every HP deployment to be set up through the setup page or `stratum`, never a hand-edited `stratum.toml` (`docs/design/ADR.md:8`), and E1.18 repeats it (`docs/expectations/step-1.md:60`). The log line exists so the operator can pin the node (`docs/expectations/step-1.md:110`). The signer is a separate process that creates its own keys on an empty keys directory (`crates/stratum-signer/src/main.rs:43`), so the node cannot start until the signer answers (`crates/stratum-controller/src/boot.rs:270`).

**Tension (contract vs deploy):** `--expect-node` is the deployment's only defence against an impostor on the port, but the contract records that Step 1 has no TLS and the pin trusts an unsigned `/readyz` (`docs/expectations/step-1.md:107`); the guide presents the pinned `setup` without that limit (`deploy/README.md:114`).

## DEP-01.6 Where each binary's code comes from, and what pins it

> **Superseded** by DEP-02.2 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph REPO["this repository"]
        INT["stratum-store, stratum-signer, stratum-controller,<br/>stratum-gate, stratum-pod-launch sources<br/>deploy/Dockerfile:74"]
        RW["registry-workspace.sh keeps five members<br/>and drops the path of the two libraries<br/>deploy/registry-workspace.sh:18"]
        LOCK["deploy/Cargo.lock, registry source<br/>with checksum for node-config and node-core<br/>deploy/Cargo.lock:1889"]
        SUM["committed archive SHA-256 files<br/>deploy/stratum-node-cli.sha256:1"]
    end
    subgraph CRATES["crates.io"]
        LIB["stratum-node-core<br/>stratum-node-config<br/>deploy/Cargo.lock:1903"]
        CLI["stratum-node-cli at the workspace version<br/>with the lock file it ships<br/>deploy/Dockerfile:121"]
        POD["solid-pod-rs-server, exact pinned version<br/>archive checked before it is unpacked<br/>deploy/Dockerfile:134"]
        AUD["cargo-auditable, pinned version<br/>archive checked<br/>deploy/Dockerfile:50"]
    end
    subgraph BUILD["build stages, digest-pinned rust image<br/>deploy/Dockerfile:39"]
        B1["cargo auditable build --release --locked<br/>four binaries, then assert-auditable<br/>deploy/Dockerfile:95"]
        B2["install the client, sha256sum -c<br/>on the archive<br/>deploy/Dockerfile:124"]
        B3["build the pod server with the lock<br/>file it carries<br/>deploy/Dockerfile:140"]
    end
    INT --> RW --> B1
    LOCK --> B1
    LIB --> B1
    AUD --> B1
    CLI --> B2
    SUM --> B2
    POD --> B3
    B1 --> D["stratumd, stratum-signer,<br/>stratum-gate, stratum-pod-launch"]
    B2 --> S["stratum"]
    B3 --> P["solid-pod-rs-server"]
```

**What it shows.** Four binaries are compiled from the repository's internal crates against the two published libraries, whose versions and checksums are fixed by `deploy/Cargo.lock`. The client is not compiled against that lock file at all: it is installed from crates.io with its own shipped lock and pinned by an archive checksum. The pod server is downloaded from crates.io at an exact version, checked against a committed checksum before anything in it runs, and built with the lock file it carries (`deploy/Dockerfile:162`). The deployment workspace is built by one script that both the image build and `deploy/refresh-lock.sh` call, so the lock always describes what the image compiles (`deploy/registry-workspace.sh:7`, `deploy/refresh-lock.sh:52`).

**Why it is this way.** E1.18 (`docs/expectations/step-1.md:60`) requires the published crates to come from crates.io with a committed lock file, and E2.28 requires the pod server to be built from crates.io at the pinned version with a recorded archive hash and dependency information embedded in every binary (`docs/expectations/step-2.md:93`). The contract change that moved `restore`, `verify-restore` and `audit verify` into `stratumd` (`docs/expectations/step-1.md:98`) made the client depend only on the two published libraries, so it can be installed from the registry on its own. The refresh script checks the client's archive hash against the crates.io index before writing it (`deploy/refresh-lock.sh:78`) and refuses when a compose image tag or the guide's install line names another version (`deploy/refresh-lock.sh:42`).

**Invariant:** the deployment manifest can never silently fall back to a path dependency on a published crate: the script fails if any `crates/stratum-node-` path survives the rewrite (`deploy/registry-workspace.sh` at aff3114).

**Invariant:** the build fails if any shipped binary lacks the embedded dependency list: `assert-auditable` reads the `.dep-v0` section of each (`deploy/Dockerfile:69`, `deploy/Dockerfile:121`, `deploy/Dockerfile:151`, `deploy/Dockerfile:168`).

**Drift (ADR D01 vs deploy):** ADR D01 asks for builder and runtime bases pinned by digest with "zero floating `apt-get`" and names `cargo-deny`, `cargo-audit` and `cargo-auditable` as gates (`docs/design/ADR.md:7`). The shared tools stage runs an unpinned `apt-get install` of `binutils` in the digest-pinned builder (`deploy/Dockerfile:55`), and repository CI runs `cargo-deny` (`.github/workflows/ci.yml:51`) but nothing in it runs `cargo-audit`. The embedded dependency list is in place, so `cargo audit bin` can be run by hand against a shipped binary (`deploy/README.md:73`).

**Open:** the pod server's source is the upstream crate and its recorded checksum (`deploy/solid-pod-rs-server.sha256:1`), but nothing in the build records which upstream revision of the pod server the pinned pre-release corresponds to, and ADR D01 notes it has no stable release (`docs/design/ADR.md:7`).

## DEP-01.7 Three runtime images from one Dockerfile

> **Superseded** by DEP-01.11 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    subgraph W["workspace stage"]
        WB["four release binaries<br/>deploy/Dockerfile:94"]
        WM["seven empty mount points, 0700, owned by 65532<br/>deploy/Dockerfile:111"]
    end
    subgraph G["target gate"]
        GB["stratum-gate only<br/>deploy/Dockerfile:147"]
        GM["run mount point only<br/>deploy/Dockerfile:148"]
        GE["ENTRYPOINT stratum-gate, EXPOSE 7461 7462<br/>deploy/Dockerfile:155"]
    end
    subgraph PD["target pod"]
        PB["stratum-pod-launch and solid-pod-rs-server<br/>deploy/Dockerfile:162"]
        PM["control and pods mount points<br/>deploy/Dockerfile:164"]
        PE["ENTRYPOINT stratum-pod-launch<br/>deploy/Dockerfile:169"]
    end
    subgraph N["target node, last so a plain build gives it"]
        NB["stratumd, stratum-signer and the stratum client<br/>deploy/Dockerfile:176"]
        NM["state, run, control, pods, keys,<br/>signer-admin and signer-app mount points<br/>deploy/Dockerfile:179"]
        NE["ENTRYPOINT stratumd, default CMD serve<br/>deploy/Dockerfile:196"]
    end
    WB --> GB
    WM --> GM
    GB --> GM --> GE
    GE --> PB
    WB --> PB
    WM --> PM
    PB --> PM --> PE
    PE --> NB
    NB --> NM --> NE
```

**What it shows.** The gate image holds one binary and one empty mount point. The pod image holds the launcher and the unmodified pod server. The node image holds the daemon, the signer and the client, and carries every mount point any node-image service needs. All three run as UID 65532 (`deploy/Dockerfile:177`, `deploy/Dockerfile:194`, `deploy/Dockerfile:286`), on the same digest-pinned distroless base (`deploy/Dockerfile:172`).

**Why it is this way.** A named volume copies ownership and mode from the image path it is first mounted on, so each image carries its mount points empty, `0700` and owned by 65532 (`deploy/Dockerfile:131`); restore needs an empty pod data directory and an empty keys directory, so nothing may be created inside them. The compose file picks the target per service (`deploy/compose.yml:68`, `deploy/compose.yml:158`, `deploy/compose.yml:233`) and starts the signer from the node image with a different entrypoint (the `signer` service in `deploy/compose.yml` at ba06669).

**Invariant:** the default backup directory lies inside the same volume as the state directory: `storage.backup_dir` defaults to `/var/lib/stratum/backups` (`crates/stratum-node-config/src/schema.rs:472`) while the node serves `/var/lib/stratum/state` from the one volume (`deploy/compose.yml:74`, `deploy/compose.yml:99`).

**Debt:** the compose file and the guide both tell the operator to copy backups off the volume (`deploy/compose.yml:98`, `deploy/README.md:295`), but nothing in the deployment does so, so a lost volume loses state and backups together.

**Debt:** the signer and the one-off services run from the node image, so each carries `stratumd` and the client that it never runs (`deploy/Dockerfile:274`, `deploy/Dockerfile:276`, and the `signer` service's build target in `deploy/compose.yml` at ba06669); the signer container's isolation rests on its mounts and on having no network, not on a smaller image.

**Drift (comment vs code):** the Dockerfile says the default command runs the node without pods "as in Step 1" (`deploy/Dockerfile:293`), but boot now asks the signer for the node key before anything else (`crates/stratum-controller/src/boot.rs:270`), so the default command cannot start without a signer socket at the default path (`crates/stratum-controller/src/main.rs:74`).

## DEP-01.8 Who mounts which volume and which socket

> **Superseded** by DEP-02.3 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph KEYS["keys, the version 2 keystore"]
        K1["signer read-write<br/>deploy/compose.yml:122"]
        K2["restore, signer-recipients, keymove read-write<br/>deploy/compose.yml:227<br/>deploy/compose.yml:256<br/>deploy/compose.yml:282"]
    end
    subgraph SOCK["signer sockets"]
        SA["signer-admin: signer read-write<br/>node read-only<br/>deploy/compose.yml:123<br/>deploy/compose.yml:89"]
        SP["signer-app: signer only<br/>deploy/compose.yml:124"]
    end
    subgraph RUN["run, controller sockets for the gate"]
        R1["node read-write<br/>deploy/compose.yml:85"]
        R2["gate read-only<br/>deploy/compose.yml:154"]
    end
    subgraph CTL["control, pod admin key and canonical origin"]
        C1["node read-write<br/>deploy/compose.yml:86"]
        C2["pod read-only<br/>deploy/compose.yml:182"]
    end
    subgraph PODS["pods, the pod server data root"]
        P1["pod read-write<br/>deploy/compose.yml:183"]
        P2["node read-only<br/>deploy/compose.yml:92"]
        P3["restore and purge read-write<br/>deploy/compose.yml:228<br/>deploy/compose.yml:315"]
    end
    subgraph STATE["state, store, token and backups"]
        S1["node, restore, keymove, purge read-write<br/>deploy/compose.yml:84<br/>deploy/compose.yml:226<br/>deploy/compose.yml:281<br/>deploy/compose.yml:312"]
    end
    KEYS --> SOCK --> RUN --> CTL --> PODS --> STATE
```

**What it shows.** Each volume's mounters, and for each socket volume the side that may create and the side that may only connect. Only the signer among the long-running services mounts `keys`; the node mounts `signer-admin` read-only and so can connect to the signer's administration socket but never replace it; the gate mounts only `run`, read-only, so it can connect to the controller's two sockets and cannot remove or replace them; the pod server reads `control` and owns `pods`; the node reads `pods` and writes nothing there. `signer-app` has one mounter, the signer, because its client, the proxy, is a later step.

**Why it is this way.** Step 3b-1's contract requires that no service but the signer mounts `keys` and that no service but the controller mounts `signer-admin` (`docs/expectations/step-3b.md:621`), because whoever mounts `signer-admin` can create, enable, disable and destroy keys (`docs/expectations/step-3b.md:91`). The gate has no mount that holds the pod admin key, state, keys or pod data (`deploy/compose.yml:181`). The node's pod mount is read-only because only `restore` and `purge` delete pod data (`deploy/compose.yml:105`, `docs/expectations/step-3a.md:100`). An end-to-end test parses `deploy/compose.yml` with a YAML parser, holds every service's mounts to a table, and then states the keys, `signer-admin` and `signer-app` rules over the long-running services directly (`crates/stratum-e2e/tests/e2e/compose.rs:550`, `crates/stratum-e2e/tests/e2e/compose.rs:862`, `crates/stratum-e2e/tests/e2e/compose.rs:922`, `crates/stratum-e2e/tests/e2e/compose.rs` at aff3114, `crates/stratum-e2e/tests/e2e/compose.rs:931`).

**Invariant:** the keys volume is mounted by exactly one always-on service, the signer; the other three mounters are profile-gated one-offs (`crates/stratum-e2e/tests/e2e/compose.rs:922`, `deploy/compose.yml:149`).

**Invariant:** the controller's two sockets live in a volume the gate can read but not write (`crates/stratum-controller/src/server.rs:1129`, `crates/stratum-controller/src/server.rs:1130`, `deploy/compose.yml:184`).

**Open:** the contract's mount table has the node mount `proxy-run` and a runner bridge, and the proxy mount `signer-app` and `proxy-run` (`docs/expectations/step-3b.md:102`, `docs/expectations/step-3b.md:106`); those belong to Step 3b-2 and are absent from the compose file, which therefore has a volume with a single mounter (`deploy/compose.yml:151`).

## DEP-01.9 Networks, and which services have none

> **Superseded** by DEP-02.4 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    HL["host loopback"]
    subgraph EDGE["edge networks, masquerade off"]
        NE["node-edge<br/>deploy/compose.yml:353"]
        GE["gate-edge<br/>deploy/compose.yml:350"]
    end
    ND["node, port 7460<br/>joins node-pod and node-edge<br/>deploy/compose.yml:93"]
    GT["gate, ports 7461 and 7462<br/>joins gate-pod, gate-edge, proxy-gate<br/>deploy/compose.yml:155"]
    subgraph INTERNAL["internal networks, no route out"]
        NP["node-pod<br/>deploy/compose.yml:346"]
        GP["gate-pod<br/>deploy/compose.yml:344"]
        PG["proxy-gate<br/>deploy/compose.yml:348"]
    end
    PD["pod, port 3000, no published port<br/>joins gate-pod and node-pod<br/>deploy/compose.yml:184"]
    NONE["network_mode none: signer, restore,<br/>signer-recipients, keymove, purge<br/>deploy/compose.yml:108"]
    HL --> NE --> ND
    HL --> GE --> GT
    ND --> NP --> PD
    GT --> GP --> PD
    GT --> PG
```

**What it shows.** The administrator port reaches the node over `node-edge`, the member port reaches the gate over `gate-edge`, and both reach the pod server over their own internal network. The gate and the node share no network, so a compromised gate cannot reach the administrator API; they talk only over the Unix sockets in `run`. The signer and the four offline one-offs have no network. `proxy-gate` is internal and the gate is the only service on it, with a second listener at port 7462 bound through an alias that exists on `proxy-gate` alone (`deploy/compose.yml:172`, `deploy/compose.yml:190`).

**Why it is this way.** The compose file's own table says who can reach whom and "nothing else" (`deploy/compose.yml:393`), and E3b.33 requires the signer to have no network and the gate to join `proxy-gate` (`docs/expectations/step-3b.md:621`). The two edge networks exist only to carry a published port, with address masquerading off so the gate and the node cannot open connections to the outside either (`deploy/compose.yml:410`, `deploy/compose.yml:422`). The end-to-end test asserts that the three internal networks are internal and the edges are not, that the signer and the four one-offs have `network_mode: none` and no network list, that only the node and the gate publish a port, that the gate's networks are exactly its three, that `proxy-gate` joins the gate alone, and that the proxy listener is bound through the gate's one alias (`crates/stratum-e2e/tests/e2e/compose.rs:737`, `crates/stratum-e2e/tests/e2e/compose.rs:825`, `crates/stratum-e2e/tests/e2e/compose.rs:888`, `crates/stratum-e2e/tests/e2e/compose.rs:593`, `crates/stratum-e2e/tests/e2e/compose.rs` at aff3114, `crates/stratum-e2e/tests/e2e/compose.rs` at aff3114).

**Invariant:** the pod server publishes nothing and sits only on internal networks (`deploy/compose.yml:250`, `deploy/compose.yml:415`, `deploy/compose.yml:417`); the guide gives a check that no address of the pod container answers from the host (`deploy/README.md:221`).

**Open:** `proxy-gate` has no member besides the gate until the application proxy of Step 3b-2, so the gate's proxy listener on port 7462 has no peer in the deployment (`deploy/compose.yml` at aff3114, `deploy/compose.yml:172`). The listener is exercised only by the gate's and the end-to-end tests (`crates/stratum-gate/tests/gate/app_keys.rs:84`, `crates/stratum-e2e/tests/e2e/support/stack.rs` at aff3114).

**Debt:** that the edge networks cannot reach the outside rests on one Docker bridge driver option set in two places (`deploy/compose.yml:422`, `deploy/compose.yml:425`); the guide asks the operator to verify isolation by hand because it depends on the Docker version (`deploy/README.md:231`).

## DEP-01.10 The one-off services and the upgrade order

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator
    participant GT as gate service<br/>deploy/compose.yml:153
    participant ND as node service<br/>deploy/compose.yml:63
    participant KM as keymove one-off<br/>deploy/compose.yml:327
    participant SR as signer-recipients one-off<br/>deploy/compose.yml:304
    participant SG as signer service<br/>deploy/compose.yml:127
    OP->>OP: take a backup and copy it off the volume (deploy/README.md:399)
    OP->>GT: upgrade the gate first, it accepts both directories (deploy/README.md:403)
    OP->>ND: stop the node (deploy/README.md:409)
    OP->>KM: keymove, state to keys as version 2, no network (deploy/README.md:410)
    OP->>SR: set the export recipients on keys (deploy/README.md:411)
    OP->>SG: start the signer, then the upgraded node and pod (deploy/README.md:419)
    ND->>ND: refuse to start while any version 1 key file remains in state (crates/stratum-controller/src/boot.rs:165)
```

**What it shows.** Four profile-gated one-off services have no network; `restore`, `keymove` and `purge` run from the node image and `signer-recipients` from the signer image (`deploy/compose.yml:271`, `deploy/compose.yml:311`, `deploy/compose.yml:334`, `deploy/compose.yml:363`): `restore` writes `state`, `keys` and `pods`; `signer-recipients` mounts only `keys`; `keymove` mounts `state` and `keys`; `purge` mounts `state` and `pods`. The upgrade from a Step 3a deployment upgrades the gate first, stops the node, moves the keystore with `keymove`, sets the signer's recipients, then starts the signer and the upgraded node. `purge` and `restore` need the whole project stopped because `serve`, `restore` and `purge` take one lock file beside the state directory.

**Why it is this way.** The signer entrypoint serves, shows or sets recipients, and moves a keystore as three subcommands of one binary (`crates/stratum-signer/src/main.rs:46`, `crates/stratum-signer/src/main.rs:60`, `crates/stratum-signer/src/main.rs:70`); the one-offs run it with `network_mode: none` and only the volumes each needs (`deploy/compose.yml:314`, `deploy/compose.yml:321`, `deploy/compose.yml:337`, `deploy/compose.yml:346`). The lock is an exclusive `flock` on a file beside the state directory (`crates/stratum-controller/src/statelock.rs:5`), taken by `serve` (`crates/stratum-controller/src/server.rs:826`), which is why `restore` and `purge` mount the parent of the state directory rather than the directory itself (`deploy/compose.yml:376`). `purge` is the one service besides `restore` that mounts the pod data volume read-write (`deploy/compose.yml:379`), and E3a.18 makes it refuse before the grace has passed (`docs/expectations/step-3a.md:172`). FLOW-04 draws the member lifecycle that ends in `purge`, and FLOW-05 the custody the keymove step changes.

**Invariant:** the node refuses to start while any version 1 key file or temporary secret remains in the state directory (`crates/stratum-controller/src/boot.rs:165`, `crates/stratum-controller/src/boot.rs:176`, `crates/stratum-controller/src/boot.rs:178`).

**Invariant:** `serve`, `restore` and `purge` cannot run beside each other: each takes the same state lock and refuses when it is held (`crates/stratum-controller/src/statelock.rs:38`, `crates/stratum-controller/src/server.rs:931`).

**Debt:** the offline procedures are written as compose commands in the guide, with no check that the services that must be stopped are stopped other than the lock itself (`deploy/README.md:266`, `deploy/README.md:269`); `keymove` is the exception: it takes no state lock (`crates/stratum-signer/src/keymove.rs:116`), so that the node is stopped rests on the operator following the guide (`deploy/compose.yml:325`) and, afterwards, on the controller's refusal to start while a version 1 key remains (`crates/stratum-controller/src/boot.rs:176`).

**Open:** the upgrade path has no downgrade: the guide says a Step 3a `stratumd` refuses schema version 4 and leaves it unchanged (`deploy/README.md:422`); the only way back is the backup taken first.

## DEP-01.11 Four runtime images from one Dockerfile

> **Superseded** by DEP-02.1 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph W["workspace stage"]
        WB["four release binaries<br/>deploy/Dockerfile:95"]
        WM["seven empty mount points, 0700, owned by 65532<br/>deploy/Dockerfile:112"]
    end
    subgraph G["target gate"]
        GB["stratum-gate only, run mount point<br/>deploy/Dockerfile:148"]
        GE["ENTRYPOINT stratum-gate, EXPOSE 7461 7462<br/>deploy/Dockerfile:156"]
    end
    subgraph PD["target pod"]
        PB["stratum-pod-launch and solid-pod-rs-server,<br/>control and pods mount points<br/>deploy/Dockerfile:163"]
        PE["ENTRYPOINT stratum-pod-launch<br/>deploy/Dockerfile:170"]
    end
    subgraph SG["target signer, no VOLUME"]
        SB["stratum-signer alone<br/>deploy/Dockerfile:181"]
        SM["keys, signer-admin and signer-app mount points<br/>deploy/Dockerfile:182"]
        SE["ENTRYPOINT stratum-signer<br/>deploy/Dockerfile:188"]
    end
    subgraph N["target node, last so a plain build gives it"]
        NB["stratumd, stratum-signer and the stratum client<br/>deploy/Dockerfile:196"]
        NM["every mount point, VOLUME on the state path<br/>deploy/Dockerfile:208"]
        NE["ENTRYPOINT stratumd, default CMD serve<br/>deploy/Dockerfile:216"]
    end
    SV["services: node, restore, keymove, purge on node;<br/>signer and signer-recipients on signer<br/>deploy/compose.yml:105"]
    WB --> GB --> GE
    WB --> PB --> PE
    WB --> SB --> SM --> SE
    WM --> SM
    WB --> NB --> NM --> NE
    SE --> SV
    NE --> SV
```

**What it shows.** A fourth runtime image, `signer`, holds `stratum-signer` alone and the empty mount points of its three volumes, and declares no `VOLUME` (`deploy/Dockerfile:205`, `deploy/Dockerfile:207`, `deploy/Dockerfile:208`, `deploy/Dockerfile:210`, `deploy/Dockerfile:201`). The `signer` and `signer-recipients` services build it; `node`, `restore`, `keymove` and `purge` stay on the node image, which still declares a `VOLUME` at the state path that each of them mounts the `state` volume over (`deploy/compose.yml:132`, `deploy/compose.yml:311`, `deploy/compose.yml:68`, `deploy/compose.yml:271`, `deploy/compose.yml:334`, `deploy/compose.yml:363`, `deploy/Dockerfile:287`). All four images run as UID 65532 on the same digest-pinned distroless base (`deploy/Dockerfile:177`, `deploy/Dockerfile:194`, `deploy/Dockerfile:212`, `deploy/Dockerfile:286`, `deploy/Dockerfile:172`).

**Why it is this way.** On the node image Docker would add an anonymous writable volume at the state path to the signer, beyond its three mounts, and Compose cannot remove a `VOLUME` an image declares (`deploy/Dockerfile:202`, `deploy/compose.yml:124`). A named volume copies ownership and mode from the image path it is first mounted on, so each image carries its mount points empty, `0700` and owned by 65532 (`deploy/Dockerfile:131`). Recorded as review finding S26 in the Step 3b-1 review fixes, deploy part.

**Invariant:** no service gets an anonymous volume: E3b.33's Compose test reads each stage's `VOLUME` lines and refuses one the service built from it does not mount, and holds every service to its image target and tag (`crates/stratum-e2e/tests/e2e/compose.rs:874`, `crates/stratum-e2e/tests/e2e/compose.rs:776`, `crates/stratum-e2e/tests/e2e/compose.rs:782`).

**Invariant:** the default backup directory lies inside the same volume as the state directory: `storage.backup_dir` defaults to `/var/lib/stratum/backups` (`crates/stratum-node-config/src/schema.rs:472`) while the node serves `/var/lib/stratum/state` from the one volume (`deploy/compose.yml:74`, `deploy/compose.yml:99`).

**Debt:** the compose file and the guide both tell the operator to copy backups off the volume (`deploy/compose.yml:98`, `deploy/README.md:295`), but nothing in the deployment does so, so a lost volume loses state and backups together.

**Debt:** `keymove` runs `stratum-signer` from the node image, so it carries `stratumd` and the client it never runs (`deploy/compose.yml:334`, `deploy/compose.yml:339`, `deploy/Dockerfile:274`, `deploy/Dockerfile:276`).

**Drift (comment vs code):** the Dockerfile says the default command runs the node without pods "as in Step 1" (`deploy/Dockerfile:293`), but boot asks the signer for the node key before anything else (`crates/stratum-controller/src/boot.rs:270`), so the default command cannot make a first start without a signer socket at the default path (`crates/stratum-controller/src/main.rs:74`); only a store that already names the node lets it start degraded without one (`crates/stratum-controller/src/boot.rs:193`).

## DEP-01.12 Why a non-loopback bind is still loopback-only, with both mappings under test

```mermaid
flowchart TB
    H["host loopback, port 7460<br/>published by compose<br/>deploy/compose.yml:93"]
    subgraph NS["container network namespace"]
        L["listener on all container interfaces<br/>--listen with --bind-private-network<br/>deploy/compose.yml:77"]
        CK{"override given and<br/>scope LoopbackOnly?<br/>crates/stratum-controller/src/boot.rs:158"}
        RF["refuse start, non-loopback listen<br/>crates/stratum-controller/src/boot.rs:159"]
        CF["configured listen.address<br/>always required loopback<br/>crates/stratum-controller/src/boot.rs:247"]
        W["warn at start, caller asserted<br/>a private network<br/>crates/stratum-controller/src/server.rs:860"]
        HP["Host and Origin rules unchanged<br/>crates/stratum-controller/src/server.rs:351"]
    end
    G["gate takes the same flag for<br/>--listen and --proxy-listen<br/>crates/stratum-gate/src/main.rs:43"]
    H --> L --> CK
    CK -- "yes" --> RF
    CK -- "no, PrivateNetwork" --> W --> HP
    CF -. "used only without --listen" .-> HP
    G -.-> L
```

**What it shows.** Inside the container the daemon binds every interface, because a published port arrives on the container's own interface and never on its loopback. The flag that allows it is accepted only together with `--listen` (`crates/stratum-controller/src/main.rs:88`) and relaxes nothing but the bind check: request `Host` must still be a loopback name or literal. The gate takes the same flag for its member listener and its proxy listener (`crates/stratum-gate/src/main.rs:43`), and the compose file gives it the member listener's host name and the proxy listener's host name, each resolved address of which must pass the same rule (`deploy/compose.yml:168`, `deploy/compose.yml:171`, `crates/stratum-gate/src/lib.rs:855`).

**Why it is this way.** Added by the contract change for `--bind-private-network` (`docs/expectations/step-1.md:114`): the flag is the operator's statement that the namespace is private and the port is published on the host's loopback address only. The compose file carries that statement as port mappings prefixed with the host's loopback address (`deploy/compose.yml:93`, `deploy/compose.yml:179`), and its header tells the operator not to change the prefix (`deploy/compose.yml:7`). The refusal is also made before the state lock is taken (`crates/stratum-controller/src/server.rs:925`).

**Invariant:** a configured `listen.address` can never open a non-loopback socket, with or without the flag; only an explicit `--listen` override can (`crates/stratum-controller/src/boot.rs:246`, `crates/stratum-controller/src/boot.rs:247`).

**Invariant:** the test suite fails if either published mapping is anything but one port on the host's loopback address: E3b.33's Compose test holds the node to `127.0.0.1` port 7460 and the gate to `127.0.0.1` port 7461, and every other service to none (`crates/stratum-e2e/tests/e2e/compose.rs:884`, `crates/stratum-e2e/tests/e2e/compose.rs:885`, `crates/stratum-e2e/tests/e2e/compose.rs:888`).

**Open:** the daemon still cannot see how its port was published, so a deployment whose mapping is edited outside the repository starts with nothing but the start-up warning (`crates/stratum-controller/src/server.rs:860`); the guide's manual check is the only guard there (`deploy/README.md:233`). Who owns that check before a later step brings TLS?
