---
id: ES-21
title: Stratum build, images and CI — what replaced the Agentbox flake, its workflows and its submodule pin
area: estate
aliases:
  ES-09.24: ES-21.5
  ES-09.22: ES-21.5
  ES-09.18: ES-21.3
  ES-09.17: ES-21.3
  ES-09.16: ES-21.3
  ES-09.15: ES-21.3
  ES-09.10: ES-21.1
governing:
  - ../stratum/deploy/README.md
  - ../stratum/docs/design/agentbox-retirement.md
adrs: []
sources:
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/Dockerfile.workspace
  - ../stratum/deploy/Dockerfile.workspace.harnesses
  - ../stratum/deploy/Dockerfile.workspace.workhorse
  - ../stratum/deploy/compose.yml
  - ../stratum/.github/workflows/ci.yml
  - ../stratum/docs/design/scope.md
  - ../stratum/Cargo.toml
  - ../project/scripts/launch.sh
  - ../project/.gitmodules
  - ../project/docker-compose.unified.yml
  - docs/diagrams/agentbox-to-stratum.md
verified_commit: {stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379, visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
---

**28 Dec 2026 · [stratum](https://github.com/DreamLab-AI/stratum/compare/76de8fc0bb927991114d760a21ddc57ab3edd379...c164cb2aed42)** The Stratum deployment now pins solid-pod-rs-server 0.5.0-alpha.30. Distinguish this server package from the node release.

## ES-21.1 Stratum node images — one digest-pinned Dockerfile with a target per daemon
```mermaid
flowchart TB
    GT["Gateway check validates and prints configuration"]
    GT2["Gateway serve installs stop handlers before starting sockets"]
    GT2 -->|SIGTERM or SIGINT| GS["Drain and shut down"]
    RUN["Runner serve checks daemon and optional slot prerequisites before serving runner.sock"]
    GATE["Start gate uses a fixed release directory"]
    POD["Pod launcher parses arguments and delegates"]
    POD -->|launch error| RC["Print diagnostic and return the launch error exit code"]
    FRONT["BuildKit frontend pinned by digest, first line of deploy/Dockerfile<br/>(no line cite: extensionless file)"]
    TOOLS["stage tools: rust 1.99 slim-bookworm at a sha256 digest<br/>plus binutils from apt (see the Debt below)<br/>cargo-auditable crate downloaded, checked against its pin, then built"]
    ASSERT["assert-auditable: a binary without a .dep-v0 section fails the build"]
    WORKSPACE["stage workspace: stratumd, signer, gate, pod-launch, pod-proxy,<br/>runner, report, probe built from the repository"]
    CLIENT["stage client: stratum client from crates.io, archive checked against its pin"]
    PODSRV["stage podserver: solid-pod-rs-server from crates.io at one version,<br/>archive checked before anything in it runs"]
    subgraph RUNTIME["runtime targets: gcr.io distroless cc-debian12 nonroot at a sha256 digest, USER 65532"]
        T1["node, signer, gate, pod, pod-proxy<br/>deploy/compose.yml:68, :140, :173, :248, :218"]
        T2["runner, report, probe, echo-sidecar, relay,<br/>egress, egress-jobs, memory"]
    end
    TAG["image tags carry the release, stratum-node:0.1.0-alpha.30<br/>deploy/compose.yml:69, :141, :174"]
    FRONT --> TOOLS --> ASSERT
    ASSERT --> WORKSPACE
    ASSERT --> CLIENT
    ASSERT --> PODSRV
    WORKSPACE --> RUNTIME
    CLIENT --> T1
    PODSRV --> T1
    RUNTIME --> TAG
    GONE["GONE: the Nix flake, apply-class gates and the rebuild step. Images are<br/>built from Dockerfiles, and apply classes live in the node configuration schema<br/>docs/diagrams/agentbox-to-stratum.md:11"]
    TAG -.-> GONE
    CTX["Build context is the repository root, no submodule input.<br/>deploy/compose.yml:65-68 builds with context .. and dockerfile deploy/Dockerfile"]
    TAG --> CTX
    JOBEG["Job egress polls controller lease policy and creates one socket per lease"]
    WSEG["Workspace proxy loads host and port policy"]
    WSBR["Workspace bridge exposes loopback ports for egress and model gateway"]
    WSBR --> WSEG
    WSBR -->|model traffic| GT2
    T1 -.-> POD
    T1 -.-> SIGNAL["Gate, pod proxy and signer install stop handlers before binding"]
    SIGNAL -->|gate starts| LISTEN["Log bound address and boot ID"]
    SIGNAL -->|signer opens admin and app sockets| READY["Announce signer after both listeners start"]
    SIGNAL -->|startup error| FAIL["Return failure to supervisor"]
    SIGNAL -->|stop after startup| DOWN["Shut down service and release sockets"]
    T2 -.-> RUN
    T2 -.-> JOBEG
    T2 -.-> REPORT["Report reads job environment and opens lease client"]
    REPORT -->|invalid environment| BAD["Exit 1 before calling lease service"]
    REPORT -->|completed| RESULT["Print result line and return its exit code"]
```

[Gate](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-gate/src/main.rs#L98-L136) · [Pod proxy](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-pod-proxy/src/main.rs#L50-L84) · [Signer](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-signer/src/main.rs#L186-L221) · [Report](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-report/src/main.rs#L27-L47)

[Gateway](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-gateway/src/main.rs#L39-L64) · [Runner](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-runner/src/main.rs#L1-L10) · [Start gate](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-start-gate/src/main.rs#L1-L14) · [Pod launcher](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-pod-launch/src/main.rs#L10-L19) · [Job egress](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-egress/src/bin/stratum_egress_jobs.rs#L1-L8) · [Workspace proxy](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-egress/src/bin/stratum_egress_proxy.rs#L1-L8) · [Workspace bridge](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/crates/stratum-egress/src/bin/stratum_ws_bridge.rs#L1-L8)


**Debt:** the base images are digest-pinned but the builder installs `binutils` from the live Debian mirror with no snapshot or version pin (`../stratum/deploy/Dockerfile:61-62`), and `docs/design/scope.md` still claims "zero floating `apt-get`" for `deploy/` (`../stratum/docs/design/scope.md:97`). Verified at 1cef320: the images are not reproducible from their digests alone. The distroless runtime targets run no `apt-get`.

## ES-21.3 Stratum ci.yml — the one workflow, and how it covers what the Agentbox workflow family did
```mermaid
flowchart TB
    TRIG["push to main, every pull request, manual dispatch .github/workflows/ci.yml:2-7<br/>contents read only :8-9, a newer push cancels a pull request run :12-14<br/>every action pinned by commit sha, e.g. :24"]
    CHECK["check :19 fmt, clippy -D warnings, test, doc over the workspace<br/>.github/workflows/ci.yml:42-46, pod server pinned :38-41"]
    MSRV["msrv :49 cargo check on the declared rust-version :57"]
    MAC["macos-client :59 client builds and unit tests :67-68"]
    WEB["web-dist :75 rebuilds the committed wasm bundle,<br/>fails on any diff :100-101, binaryen checked by sha256 :97"]
    DEPLOY["deploy-scripts :108 shellcheck of every script :117,<br/>host and instance tests :119-125"]
    LINT["workflow-lint :131 actionlint :151 and zizmor :154,<br/>release binaries checked by sha256 :141, :146"]
    SUPPLY["supply-chain :155 cargo-deny advisories bans licenses sources :161-163,<br/>review-by dates must not have passed :166-181"]
    RVF["rvf-sidecar :186 own workspace, own lock, own deny policy :189-223"]
    ARM["arm-scope :242 then aarch64 :270 on a native arm64 runner:<br/>tests, host tests, and a buildx build of 12 image targets :322-324"]
    TRIG --> CHECK
    TRIG --> MSRV
    TRIG --> MAC
    TRIG --> WEB
    TRIG --> DEPLOY
    TRIG --> LINT
    TRIG --> SUPPLY
    TRIG --> RVF
    TRIG --> ARM
    ARM -.->|"pull requests run it only when deploy/, runner, deploy or egress crates,<br/>the lock, the toolchain or workflows changed :259-267"| CHECK
    MAP["Agentbox family frozen at ES-09.15 to ES-09.18: one aggregate ci-passed job<br/>waiting on separate workflows. Stratum has no aggregate job,<br/>each job in this file is its own check"]
    ARM -.-> MAP
```

**Open:** `.github/workflows/ci.yml` has no image-scan or SBOM job (the Agentbox `image-scan.yml` ran Trivy and CycloneDX), no secret-scan job and no release job; `git ls-tree` at 76de8fc lists `ci.yml` as the only workflow beside `dependabot.yml`. The nearest controls are the cargo-auditable section check inside the image build (ES-21.1) and `cargo-deny` (`../stratum/.github/workflows/ci.yml:162-164`). Whether a scan job is wanted is an owner decision.

## ES-21.4 Stratum compose — loopback publish, hardening and bind paths that must already exist
```mermaid
flowchart TB
    HEAD["header rule: ports are published on the host's loopback address only,<br/>do not change the 127.0.0.1 prefixes. The pod server publishes nothing<br/>deploy/compose.yml:7-9"]
    HARD["x-hardening anchor: user 65532, read_only, cap_drop ALL,<br/>no-new-privileges, tmpfs /tmp deploy/compose.yml:52-60"]
    NODE["node: published 127.0.0.1 port 7460 only deploy/compose.yml:99<br/>listens with --bind-private-network on its own network address :85"]
    GATE["gate: published 127.0.0.1 port 7461 only deploy/compose.yml:194<br/>--bind-private-network :188"]
    SIGNER["signer: network_mode none, keys and secrets volumes mounted by the signer alone<br/>deploy/compose.yml:143, :157-164"]
    BINDS["two host directories bound read-only and read-write, long form with<br/>create_host_path false, so a missing directory stops the container<br/>deploy/compose.yml:25-28"]
    NODEPS["no depends_on, so stopping the node leaves gate and pod server running<br/>deploy/compose.yml:30-39"]
    HEAD --> NODE
    HEAD --> GATE
    HARD --> NODE
    HARD --> GATE
    HARD --> SIGNER
    BINDS --> NODE
    NODEPS --> NODE
    GAP["GAP: no CI step reads the compose file for the loopback prefix.<br/>The Agentbox gate check-ports-loopback (frozen at ES-09.15) has<br/>no counterpart in .github/workflows/ci.yml, so the rule is a comment<br/>and the controller refusal drawn at ES-10.13"]
    HEAD -.-> GAP
    MAPPED["Agentbox compose overlays and the loopback invariant map to the node's compose project<br/>docs/diagrams/agentbox-to-stratum.md:16"]
    GAP -.-> MAPPED
```

**Open:** the loopback publish rule is enforced by the file's own wording (`../stratum/deploy/compose.yml:7-9`) and, for the controller and the gate, by the listen-address refusal (ES-10.13), not by a CI check over `ports:`. A change that drops the `127.0.0.1:` prefix in `../stratum/deploy/compose.yml:99` or `:194` would pass `../stratum/.github/workflows/ci.yml` as written. Verified by reading the workflow at 1cef320: its compose steps only resolve an example instance file (`../stratum/.github/workflows/ci.yml:106-107`, `:119`).

## ES-21.5 Agentbox CI gates and where their duty went — most have no named Stratum step
```mermaid
flowchart LR
    subgraph AB["Agentbox gates, frozen at ES-09.22 and ES-09.24"]
        A1["manifest catalogue parity, apply-class honesty"]
        A2["skill lint and skill-count authority"]
        A3["federation fixture check"]
        A4["custody suites: env-secret inventory, RC-X1 contracts, identity port"]
        A5["ADR ledger checker and ratchet"]
    end
    subgraph ST["Stratum at 1cef320"]
        S1["node configuration schema holds the apply classes<br/>docs/diagrams/agentbox-to-stratum.md:15"]
        S2["workspace tests, one command for every crate<br/>.github/workflows/ci.yml:45"]
        S3["workspace members are crates/*, signer included<br/>Cargo.toml:3"]
        S4["no job for skills lint, federation fixture or ADR ledger<br/>.github/workflows/ci.yml:19-46"]
    end
    A1 --> S1
    A1 -.-> S2
    A2 -.-> S4
    A3 -.-> S4
    A4 --> S3
    S3 --> S2
    A5 -.-> S4
    NOTE["A solid arrow means the duty has a home. A dotted arrow means no named gate:<br/>the checks may run inside cargo test, but this panel does not claim it,<br/>because no workflow step names them"]
    S4 --> NOTE
```

**Open:** AB-04, AB-14, AB-17, AB-21 and the other "None" rows of the mapping table have no Stratum successor, so their CI gates have none either (`docs/diagrams/agentbox-to-stratum.md:14`, `:24`, `:27`, `:29`). For the rest, `cargo test --workspace --locked` (`../stratum/.github/workflows/ci.yml:45`) is the only gate that can carry Agentbox's contract suites, and nothing in the workflow names them.

## ES-21.6 How VisionClaw consumes Stratum at a33927b — a client call and a nested repository, not a submodule pin
```mermaid
flowchart TB
    subgraph VC["VisionClaw tracked tree at a33927b"]
        GM[".gitmodules lists agentbox and codescape only<br/>.gitmodules:1-6, no stratum entry"]
        LS["launch.sh workspace and workspace-status exec the stratum client<br/>scripts/launch.sh:1292-1293"]
        LB["workspace-stage and workspace-build exec PROJECT_ROOT/stratum/scripts/workspace.sh<br/>scripts/launch.sh:1294-1295"]
        SP["speech engines from PROJECT_ROOT/stratum/providers/speech<br/>scripts/launch.sh:798-821"]
        DR["check_decision_route validates a private Stratum decision network<br/>scripts/launch.sh:826-854"]
        CS["codescape mounts stratum/clients, jobs, providers, scripts, sidecars, skills<br/>docker-compose.unified.yml:562-567"]
        ENV["compose still defaults the System One endpoint to agentbox:8094<br/>docker-compose.unified.yml:9"]
    end
    subgraph OUT["Outside the VisionClaw tree"]
        NEST["stratum/ nested repository, dreamlab-stratum, not tracked here"]
        CLIENT["stratum client, crates/stratum-node-cli<br/>docs/diagrams/agentbox-to-stratum.md:55"]
    end
    LS --> CLIENT
    JOIN{"up or restart with workspace requested?"}
    JOIN -->|yes| PRE["Preflight client, origin, readable key and session name"]
    PRE -->|invalid| STOP["Stop before deployment"]
    PRE -->|valid| STACK["Launch stack in subshell with member settings unset"]
    STACK -->|success| CLIENT
    LB --> NEST
    SP --> NEST
    CS --> NEST
    DR --> NEST
    NOPIN["no Stratum revision is recorded in VisionClaw: the origin and key file are<br/>read from the environment at launch scripts/launch.sh:1306-1307"]
    LS -.-> NOPIN
    AB["the agentbox gitlink is still declared .gitmodules:1-3<br/>but no build step reads it, see ES-09.25"]
    GM -.-> AB
    ENV -.-> DR
```

[Workspace dispatch and preflight](https://github.com/DreamLab-AI/VisionClaw/blob/4399b3b51149ce88a818fc28f31d035b7637585e/scripts/launch.sh#L1289-L1322)


**Drift:** `docker-compose.unified.yml` still defaults the System One endpoint to the retired Agentbox proxy (`../project/docker-compose.unified.yml:9`), while `launch.sh` validates a Stratum decision route when `STRATUM_DECISIONS` is `local` or `openjev` (`../project/scripts/launch.sh:826-833`); the default `external` returns without any check (`../project/scripts/launch.sh:829`).

**Open:** `stratum/` is not tracked by VisionClaw, so `workspace-stage` and `workspace-build` fail on a clean clone (`../project/scripts/launch.sh:1294-1295`) and no Stratum version is pinned anywhere in the tracked tree. The submodule pin-bump flow of ES-09.10 has no successor: Stratum is consumed as an installed client, not a checked-out dependency.
