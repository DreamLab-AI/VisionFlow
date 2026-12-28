---
id: ES-09
title: Build, deploy and CI estate — source to running container, every gate
area: estate
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [agentbox:ADR-2153, visionclaw:ADR-2148, visionclaw:ADR-2147, visionclaw:ADR-2143, visionclaw:ADR-2008, visionclaw:ADR-2037, agentbox:ADR-2013, agentbox:ADR-2028, agentbox:ADR-2039, agentbox:ADR-2056, agentbox:ADR-2082, agentbox:ADR-2083, agentbox:ADR-2085, agentbox:ADR-2091, agentbox:ADR-2092, agentbox:ADR-2093, agentbox:ADR-2094, visionclaw:ADR-2086, visionclaw:ADR-2119, agentbox:ADR-2122]
sources:
  - ../project/Dockerfile.unified
  - ../project/Dockerfile.production
  - ../project/supervisord.dev.conf
  - ../project/supervisord.production.conf
  - ../project/docker-compose.unified.yml
  - ../project/docker-compose.cloudflared.yml
  - ../project/nginx.dev.conf
  - ../project/nginx.production.conf
  - ../project/nginx.conf
  - ../project/scripts/dev-entrypoint.sh
  - ../project/scripts/rust-backend-wrapper.sh
  - ../project/scripts/prod-entrypoint.sh
  - ../project/scripts/production-startup.sh
  - ../project/docs/adr/ADR-2037-production-build-excludes-dev-auth.md
  - ../project/docs/adr/ADR-2086-ci-gate-dev-auth-excluded-from-release.md
  - ../project/src/main.rs
  - ../project/src/utils/auth.rs
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/docs/adr/ADR-2119-prod-ingress-is-declared-lan-or-tunnel.md
  - ../project/.gitmodules
  - ../project/agentbox/flake.nix
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/management-api/lib/system-manifest.js
  - ../project/.github/workflows/ci.yml
  - ../project/.github/workflows/docs-ci.yml
  - ../project/.github/workflows/ontology-publish.yml
  - ../project/.github/workflows/xr-godot-ci.yml
  - ../project/agentbox/.github/workflows/invariants.yml
  - ../project/agentbox/.github/workflows/ci.yml
  - ../project/agentbox/.github/workflows/contract-tests.yml
  - ../project/agentbox/.github/workflows/manifest-validate.yml
  - ../project/agentbox/.github/workflows/flake-check.yml
  - ../project/agentbox/.github/workflows/secret-scan.yml
  - ../project/agentbox/.github/workflows/shellcheck.yml
  - ../project/agentbox/.github/workflows/image-scan.yml
  - ../project/agentbox/.github/workflows/deepsec.yml
  - ../project/agentbox/.github/workflows/tui-tests.yml
  - ../project/agentbox/.github/workflows/build-multi-arch.yml
  - ../project/agentbox/.github/workflows/nix-flake-update.yml
  - ../project/agentbox/.github/workflows/release.yml
  - ../project/agentbox/.github/workflows/adr-checker.yml
  - ../project/agentbox/.github/workflows/security-vex.yml
  - ../project/build.rs
  - ../project/src/uri/mod.rs
  - ../project/src/uri/federation-kinds.json
  - docs/diagrams/agentbox-to-stratum.md
  - ../project/agentbox/scripts/ci/check-ports-loopback.sh
  - ../project/agentbox/scripts/ci/check-ports-loopback.mjs
  - ../project/agentbox/scripts/ci/check-no-logseq-paths.sh
  - ../project/scripts/adr-index-gen.js
  - ../project/scripts/adr-ratchet.sh
  - ../project/agentbox/scripts/adr-ratchet.sh
  - ../project/scripts/ontology/pack-pod-resources.py
  - ../project/scripts/launch.sh
  - ../project/scripts/start.sh
  - ../project/agentbox/.github/workflows/browsercontainer.yml
  - ../project/agentbox/tests/runtime-contract/README.md
  - ../project/agentbox/tests/sovereign/identity-port.node-test.js
  - ../project/agentbox/tests/sovereign/g5-key-split.node-test.js
  - ../project/agentbox/tests/sovereign/role-secret.node-test.js
  - ../project/agentbox/tests/config/role-isolation-rehearsal.test.sh
  - ../project/agentbox/tests/config/sidechain-producer-baked.test.sh
  - ../project/agentbox/services/nostr-pod-bridge/tests/identity_port.rs
  - ../project/agentbox/services/nostr-pod-bridge/tests/role_isolation.rs
  - ../project/agentbox/scripts/ci/env-secret-inventory.js
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
  - ../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md
  - ../project/agentbox/docs/adr/ADR-2013-loopback-publish-except-9096.md
  - ../project/agentbox/docker-compose.system-one.yml
aliases:
  ES-09.20: ES-09.25
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** Stored roles govern access. A request signature binds server and body, and socket upgrades share the admission check. See VC-63.2 for the route mount order.

## ES-09.1 The host-vs-container build trap — wrong path vs sanctioned path
```mermaid
flowchart TB
    classDef wrong fill:#5a1414,stroke:#ff4444,color:#fff
    classDef right fill:#144a1e,stroke:#33cc55,color:#fff
    classDef fact fill:#333,stroke:#999,color:#eee

    ENVFACT["ENV-FACT (operator-verified, not repo-committed):<br/>this container has the HOST Docker socket mounted.<br/>DinD builds LOOK like they work — they do not for source mounts:<br/>bind paths resolve against the HOST filesystem"]:::fact

    subgraph CCBOX["Claude Code container (this session)"]
        EDIT["Edit source<br/>/home/devuser/workspace/project"]
        SSHTRY["NEVER: ssh to the host"]
        LAUNCHTRY["NEVER: ./scripts/launch.sh up dev<br/>run from inside this container"]
    end

    subgraph HOSTFS["Host filesystem<br/>bind: /mnt/mldata/githubs/AR-AI-Knowledge-Graph"]
        HOSTSRC["src/, Cargo.toml, client/src<br/>(same inode as CC edit — content identical)"]
    end

    subgraph HOSTDOCKERD["Host dockerd (reached via forwarded socket)"]
        BUILDREQ["docker compose --profile dev up<br/>issued from inside CC"]
    end

    EDIT ---|"bind mount, always in sync"| HOSTSRC
    LAUNCHTRY -->|"socket-forwarded request"| BUILDREQ:::wrong
    SSHTRY -.->|"refused: no LAN IP path from CC to host shell"| REFUSED(("blocked")):::wrong
    BUILDREQ -->|"resolves HOST_PROJECT_ROOT-relative<br/>bind-mount paths against ITS OWN (host-side)<br/>cwd/view, not the CC container path"| MISBIND["docker-compose.unified.yml:190-226<br/>bind source path mismatch"]:::wrong
    MISBIND --> STALE["Running dev container serves the<br/>image-build-time COPY'd source,<br/>NOT the just-edited host file"]:::wrong
    STALE -.->|"the trap: container starts, health check passes,<br/>edits never take effect"| TRAPEND(("silent stale-code failure")):::wrong

    ENVFACT -.-> LAUNCHTRY

    subgraph HOSTSHELL["Host shell — tmux tab 6"]
        RIGHT1["tmux send-keys -t 6<br/>./scripts/launch.sh up dev Enter<br/>source-only, ~2 min"]
        RIGHT2["tmux send-keys -t 6<br/>./scripts/launch.sh rebuild dev Enter<br/>Dockerfile/deps changed, ~15 min"]
        MONITOR["tmux capture-pane -t 6"]
    end

    HOSTSRC ==>|"host operator, or this session's own<br/>tmux send-keys into tab 6"| RIGHT1
    HOSTSRC ==> RIGHT2
    RIGHT1 ==>|"bind mounts resolve correctly:<br/>host cwd IS the bind source"| GOODBUILD["Correct dev container<br/>live-reload works"]:::right
    RIGHT2 ==> GOODBUILD
    GOODBUILD ==> MONITOR:::right

    DOCKEREXEC["docker exec (safe from CC — no bind-path resolution involved)"]
    CCBOX -.->|"Stratum workspace image: launch.sh workspace-build<br/>scripts/launch.sh:1294-1295"| WSBUILD["workspace-build stages and builds a local image<br/>(agentbox rebuild is retired, ES-21.2)"]:::right
    CCBOX -.->|"read-only inspection, always fine"| DOCKEREXEC
```

## ES-09.2 Edit-build-verify cycle across the container/host boundary
```mermaid
sequenceDiagram
    autonumber
    participant Dev as Developer
    participant CC as ClaudeCodeContainer<br/>bind:/home/devuser/workspace/project
    participant T6 as HostShellTmux6
    participant DD as HostDockerd
    participant DC as visionclaw_container<br/>docker-compose.unified.yml:75
    participant W as rust-backend-wrapper.sh

    Dev->>CC: edit src/main.rs
    Note over CC: same bind mount as host path<br/>/mnt/mldata/githubs/AR-AI-Knowledge-Graph
    rect rgb(230,235,245)
    Note over T6,DD: container/host process boundary — build MUST cross here, never from CC
    Dev->>T6: tmux send-keys -t 6 ./scripts/launch.sh up dev Enter
    T6->>T6: sync_dev_inputs publishes Cargo.toml, Cargo.lock, build.rs and the Vite root files<br/>into the gitignored .dev-inputs, stamped with the source commit<br/>scripts/launch.sh:656-667
    T6->>DD: docker compose --profile dev up -d
    DD->>DD: resolve HOST_PROJECT_ROOT bind mounts, directories only plus the<br/>stamped .dev-inputs (create_host_path false)<br/>docker-compose.unified.yml:190-226
    DD->>DC: recreate container with correct host-side binds
    end
    DC->>W: supervisord starts program:rust-backend<br/>supervisord.dev.conf:34
    W->>W: dev_inputs_install, refuse to build unless the stamp verifies<br/>scripts/rust-backend-wrapper.sh:91-95
    W->>W: needs_rebuild scripts/rust-backend-wrapper.sh:100
    alt source or Cargo manifest changed
        W->>W: cargo build --locked --profile dev-runtime --features "$BUILD_FEATURES"<br/>scripts/rust-backend-wrapper.sh:66, default gpu,ontology,dev-auth :42
        W->>W: write_build_stamp scripts/rust-backend-wrapper.sh:113
    else stamp up to date
        W->>W: skip cargo scripts/rust-backend-wrapper.sh:107
    end
    Note over W: ADR-2156 (2026-10-29) - a failed build is retried after cleaning the root<br/>package only, never a full cargo clean, so compiled dependencies survive,<br/>scripts/rust-backend-wrapper.sh:119-124. The dev-runtime profile also drops<br/>cross-crate LTO, so the dev loop is no longer a single-core fat-LTO link.<br/>build.rs declares .git/HEAD only when it exists, build.rs:38-39
    W->>DC: exec visionclaw-server
    Dev->>CC: sudo docker exec visionclaw_container curl localhost:4000/api/health
    CC->>DC: docker exec (socket path, no bind resolution — safe from CC)
    DC-->>CC: 200 OK
    Note over Dev,CC: NEVER ssh to the host, NEVER run launch.sh from inside CC (ENV-FACT)
    Note over T6,DD: monitor with tmux capture-pane -t 6, never poll inside CC
```

## ES-09.3 Dockerfile.unified — multi-stage build, dev vs prod target divergence
```mermaid
flowchart LR
    BASE["base<br/>Dockerfile.unified:27<br/>cachyos-v3 pinned digest<br/>ARG CUDA_ARCH=75 (:30) promoted to ENV:39-46"]
    RUSTDEPS["rust-deps<br/>Dockerfile.unified:145<br/>COPY Cargo.toml/crates, cargo fetch:183,<br/>cargo build --release --features gpu:184"]
    RUSTBUILD["rust-builder<br/>Dockerfile.unified:190<br/>COPY src:193, cargo build --release --features gpu:207<br/>strip target/release/visionclaw-server:208"]
    NODEDEPS["node-deps<br/>Dockerfile.unified:215<br/>npm ci --prefer-offline --no-audit:227"]
    NODEBUILD["node-builder<br/>Dockerfile.unified:232<br/>npx vite build:241"]
    DEV["development target<br/>Dockerfile.unified:248<br/>FROM base — NO rust-builder/node-builder<br/>COPY src SOURCE (not binaries):282, COPY client:287<br/>ENTRYPOINT ./dev-entrypoint.sh at Dockerfile.unified:333"]
    PROD["production target<br/>Dockerfile.unified:341<br/>FROM cachyos-v3 fresh, NOT from base<br/>COPY --from=rust-builder binary:400<br/>COPY --from=node-builder dist:403<br/>USER appuser:421, ENTRYPOINT prod-entrypoint.sh at Dockerfile.unified:431"]

    BASE --> RUSTDEPS --> RUSTBUILD
    BASE --> NODEDEPS --> NODEBUILD
    BASE --> DEV
    RUSTBUILD --> PROD
    NODEBUILD --> PROD

    DIVERGE["DIVERGENCE: dev COPYs raw src and compiles at container<br/>start. The entrypoint no longer runs cargo itself: it backgrounds<br/>scripts/rust-backend-wrapper.sh (dev-entrypoint.sh:104), which<br/>owns the rebuild decision and the feature set. Prod COPYs the<br/>pre-compiled rust-builder binary and compiles nothing at start."]
    DEV -.-> DIVERGE
    PROD -.-> DIVERGE
```

## ES-09.4 Dockerfile.production — cache-optimised 5-stage pipeline
```mermaid
flowchart LR
    TOOLCHAIN["toolchain<br/>Dockerfile.production:13<br/>ARG CUDA_ARCH=86:15, ENV CUDA_ARCH promoted:17-22<br/>cachyos-v3 pinned digest, rustup stable, node 20.18.3"]
    DEPS["deps<br/>Dockerfile.production:59<br/>FROM toolchain — writes stub src/main.rs + 4 stub bins<br/>(ADR-2114 renamed sync_local.rs/sync_github.rs to sync_corpus.rs)<br/>at Dockerfile.production:73-84, stub build.rs at :88<br/>cargo fetch --locked:100 MUST pass; crate build :101-102 may fail"]
    CUDAPTX["cuda-ptx<br/>Dockerfile.production:107<br/>FROM toolchain — re-declares ARG CUDA_ARCH=86:109<br/>nvcc -ptx -arch sm_CUDA_ARCH:120"]
    FRONTEND["frontend<br/>Dockerfile.production:127<br/>FROM toolchain — npm ci:138, npx vite build:143"]
    BUILDER["builder<br/>Dockerfile.production:148<br/>FROM deps — COPY real src:158, cargo build --release:164<br/>COPY --from=cuda-ptx ptx:154"]
    RUNTIME["runtime (final, unnamed)<br/>Dockerfile.production:171<br/>fresh cachyos-v3 — NOT from toolchain<br/>COPY --from=builder binary:230, COPY start script :237<br/>USER appuser:243, ENTRYPOINT /app/start.sh at Dockerfile.production:245"]

    TOOLCHAIN --> DEPS
    TOOLCHAIN --> CUDAPTX
    TOOLCHAIN --> FRONTEND
    DEPS --> BUILDER
    CUDAPTX --> BUILDER
    BUILDER --> RUNTIME
    FRONTEND --> RUNTIME
    CUDAPTX --> RUNTIME

    NOTE1["cache-layer rationale: deps layer invalidates only on<br/>Cargo.toml/lock change; cuda-ptx only on .cu file change;<br/>frontend only on client/ change — code-only edits skip<br/>dependency download and PTX recompilation entirely"]
    BUILDER -.-> NOTE1
```

## ES-09.5 CUDA_ARCH ARG-to-ENV promotion, and the ADR-2037 hygiene-stub divergence
```mermaid
sequenceDiagram
    autonumber
    participant U as Dockerfile-unified-base<br/>Dockerfile.unified:27
    participant C1 as rust-deps-child-stage<br/>Dockerfile.unified:145
    participant P as Dockerfile-production-toolchain<br/>Dockerfile.production:13
    participant C2 as cuda-ptx-child-stage<br/>Dockerfile.production:107

    U->>U: ARG CUDA_ARCH=75 (:30, scoped to this stage only)
    U->>U: ENV CUDA_ARCH=CUDA_ARCH (:44, promotes ARG into ENV)
    U->>C1: FROM base AS rust-deps
    Note over C1: INVARIANT: ENV values set in a parent stage ARE<br/>inherited by a child FROM stage, ARG values are NOT
    C1->>C1: nvcc build.rs reads env CUDA_ARCH (inherited, correct)

    P->>P: ARG CUDA_ARCH=86 (:15, scoped to toolchain stage only)
    P->>P: ENV CUDA_ARCH=CUDA_ARCH (:21, promotes ARG into ENV)
    P->>C2: FROM toolchain AS cuda-ptx
    Note over C2: re-declares ARG CUDA_ARCH=86 (:109) redundantly,<br/>ENV already inherited from toolchain — both agree
    C2->>C2: nvcc -ptx -arch sm_CUDA_ARCH (:120)

    Note over U,P: DIVERGENCE (ADR-2008 vs ADR-2037): the dev build is now a<br/>NAMED PROFILE rather than release — cargo build --profile<br/>dev-runtime with BUILD_FEATURES defaulting to gpu,ontology,dev-auth<br/>(scripts/rust-backend-wrapper.sh:42,66). The binary still carries<br/>enforce_release_env_hygiene as a no-op stub (src/main.rs:169), so<br/>the ADR-2037 boundary is the CI gate and the profile name, not the<br/>compiler flag
    Note over U,P: ADR-2037 is proposed, implementation_status partial, activation staged<br/>(ADR-2037-production-build-excludes-dev-auth.md:5-7). Its CI half is ADR-2086,<br/>accepted, complete and live (ADR-2086-ci-gate-dev-auth-excluded-from-release.md:5-7):<br/>a hermetic text gate over the committed Dockerfiles, see ES-09.11. No gate<br/>inspects a BUILT image, so a mis-targeted pipeline that bypasses those files<br/>could still promote the stubbed-hygiene binary
```

**Open (no gate inspects a built image):** ADR-2037 remains proposed and partial (`../project/docs/adr/ADR-2037-production-build-excludes-dev-auth.md:5-7`). Its CI half, ADR-2086, is live (`../project/docs/adr/ADR-2086-ci-gate-dev-auth-excluded-from-release.md:5-7`), but that gate is a text assertion over the committed Dockerfiles (`../project/.github/workflows/ci.yml:184-189`). A production binary built outside those files, still carrying the hygiene stub (`../project/src/main.rs:169`), would not be caught.

## ES-09.6 supervisord.dev.conf — program set and restart policy
```mermaid
stateDiagram-v2
    [*] --> supervisordRoot
    supervisordRoot: supervisord nodaemon supervisord.dev.conf:1
    supervisordRoot --> nginx
    supervisordRoot --> rustBackend
    supervisordRoot --> viteDev
    supervisordRoot --> devInputsSync

    nginx: program nginx supervisord.dev.conf:8 autorestart true
    devInputsSync: program dev-inputs-sync supervisord.dev.conf:21 keeps the host root build files current, ADR-2008 supervisord.dev.conf:19-22
    rustBackend: program rust-backend supervisord.dev.conf:33 command rust-backend-wrapper.sh supervisord.dev.conf:34
    viteDev: program vite-dev supervisord.dev.conf:48 npm run dev supervisord.dev.conf:49

    rustBackend --> rustBackendRetry: crash, startretries 3 supervisord.dev.conf:37
    rustBackendRetry --> rustBackend: restart, startsecs 10
    rustBackendRetry --> rustBackendFatal: exceeds startretries
    rustBackendFatal --> [*]

    nginx --> nginxRestart: crash, autorestart true
    nginxRestart --> nginx

    viteDev --> viteRestart: crash, autorestart true
    viteRestart --> viteDev

    note right of rustBackend
        environment RUST_LOG, MCP_TCP_PORT 9500
        supervisord.dev.conf 46
    end note
    note right of supervisordRoot
        unix_http_server /tmp/supervisor.sock
        supervisord.dev.conf 60
    end note
```

## ES-09.7 supervisord.production.conf — reached only by the Dockerfile.unified production target
```mermaid
stateDiagram-v2
    [*] --> supervisordRootProd
    supervisordRootProd: supervisord declares user root supervisord.production.conf:1-3
    supervisordRootProd --> nginxProd
    supervisordRootProd --> rustBackendProd

    nginxProd: program nginx supervisord.production.conf:18 priority 10
    rustBackendProd: program rust-backend supervisord.production.conf:28 command /app/target/release/visionclaw-server --port 4001 supervisord.production.conf:29

    rustBackendProd --> rustBackendProdRetry: crash, startretries 5 supervisord.production.conf:38
    rustBackendProdRetry --> rustBackendProd: restart, startsecs 10, stopasgroup killasgroup true supervisord.production.conf:39-41
    nginxProd --> nginxProdRetry: crash, startretries 3 supervisord.production.conf:26
    nginxProdRetry --> nginxProd

    note right of rustBackendProd
        environment NVIDIA_VISIBLE_DEVICES
        supervisord.production.conf 32
    end note
    note right of supervisordRootProd
        DIVERGENCE vs dev: no vite-dev program,
        binary already compiled, no wrapper script
    end note
    note left of supervisordRootProd
        cross-estate compare (agentbox/docker-compose.yml:89-93,<br/>agentbox/flake.nix:2892-2895):
        agentbox supervisord also runs as PID1 root,
        the default service blocks drop to devuser
        per-program. Here the image switches to USER appuser
        before the entrypoint (Dockerfile.unified 421), so the
        user=root line cannot raise privilege and every program
        runs as appuser
    end note
    note left of rustBackendProd
        DEBT: the command path does not exist in the image
        that uses this file. Dockerfile.unified copies the
        binary to /app/visionclaw-server (lines 387 and 400),
        not /app/target/release
    end note
```

**Divergence (which production path uses this file):** only `Dockerfile.unified`'s `production` target copies this config (`../project/Dockerfile.unified:408`) and execs it (`../project/scripts/prod-entrypoint.sh:23`). The compose `visionclaw-production` service builds `Dockerfile.production` instead (`../project/docker-compose.unified.yml:268-270`), whose entrypoint is `/app/start.sh` (`../project/Dockerfile.production:237`, `:245`). That script starts the backend on port 4001 in the background and runs nginx in the foreground itself, with no supervisord (`../project/scripts/production-startup.sh:38-41`, `:68-70`). From source, nothing on the compose production path restarts a backend that crashes after startup: nginx keeps the container alive, so `restart: unless-stopped` (`../project/docker-compose.unified.yml:336`) does not fire.

**Debt (binary path):** the `rust-backend` program runs `/app/target/release/visionclaw-server` (`../project/supervisord.production.conf:29`), but the image that reads this file puts the binary at `/app/visionclaw-server` (`../project/Dockerfile.unified:400`, with `WORKDIR /app` at `:387`). Traced in source only and not run: from source, the `Dockerfile.unified` production target would fail its backend start. Closing it means pointing the command at `/app/visionclaw-server`, or retiring the target if `Dockerfile.production` is the only production build.

## ES-09.8 Compose profiles — dev, production, tunnel, loom
```mermaid
flowchart TB
    subgraph PROFILES["docker-compose.unified.yml services block"]
        DEVSVC["visionclaw<br/>docker-compose.unified.yml:86 target development, compose-hash label :81<br/>profiles development and dev, docker-compose.unified.yml:255-257<br/>ports 3001 and 4000 on 127.0.0.1 unless VISIONCLAW_BIND=0.0.0.0, docker-compose.unified.yml:236-238<br/>source-bind volumes docker-compose.unified.yml:190-226,<br/>docker.sock read-only docker-compose.unified.yml:226"]
        VAULTMOUNT["ADR-2114 corpus vault mount<br/>agent-workspace:/vault:ro docker-compose.unified.yml:230-233<br/>external named volume multi-agent-docker_workspace<br/>declared docker-compose.unified.yml:691-693"]
        PRODSVC["visionclaw-production<br/>docker-compose.unified.yml:260<br/>profiles production and prod, docker-compose.unified.yml:345-347<br/>port 3001 only, with NO bind address so every host interface, docker-compose.unified.yml:319-321<br/>NO source mounts and NO docker.sock, docker-compose.unified.yml:314-318"]
        CLOUDFLARED["cloudflared<br/>docker-compose.unified.yml:352, image cloudflare/cloudflared at a pinned<br/>digest :355, its OWN profile tunnel docker-compose.unified.yml:371-372 (ADR-2119)<br/>depends_on visionclaw OR visionclaw-production (optional)"]
        LOOM["loom<br/>docker-compose.unified.yml:395, image loom:rust built outside this repo :397<br/>loom compose profile docker-compose.unified.yml:466-467<br/>host port 8090 (127.0.0.1 unless LOOM_BIND) to container port 8080 docker-compose.unified.yml:451<br/>hostname loom :398, alias ontology-loom docker-compose.unified.yml:456"]
        CODESCAPE["codescape (ADR-2143, opt-in profile codescape)<br/>the Codescape submodule built and run as a sidecar on port 4100,<br/>ingest token as a compose secret<br/>docker-compose.unified.yml:476-489, docker-compose.unified.yml:537-538,<br/>docker-compose.unified.yml:679-680, published on 127.0.0.1 unless CODESCAPE_PUBLISH_ADDR, docker-compose.unified.yml:652"]
        SYS1["System One (VisionClaw ADR-2148, accepted / complete / live, close-out of ADR-2148-enable-local-typed-decisions, amended 2026-10-30): the x-system-one-environment anchor, docker-compose.unified.yml:2-11,<br/>is merged into the VisionClaw common environment :14,25, loom :400-410 and codescape :488. All three<br/>reach the agentbox proxy agentbox:8094, not the laya facade systemone:8097. CHANGED 2026-11-16 (owner ruling):<br/>JEV_ALLOW_CLOUD now defaults to 0 in all three, so private-content items use the proxy only when<br/>the backend is declared local, otherwise their non-judge fallback, docker-compose.unified.yml:19-23<br/>(still an opt-in local backend, agentbox docker-compose.system-one.yml:3 and :111). Thresholds stay unset and uncalibrated. DRIFT at a33927b: the compose default endpoint still names the retired agentbox proxy, docker-compose.unified.yml:9, while launch.sh checks a Stratum decision route when STRATUM_DECISIONS is local or openjev, scripts/launch.sh:826-854.<br/>Codescape command acceptance is qualified in VC-42. LIVE: both activation conditions (the agentbox rebuild and the host recreate)<br/>happened on 2026-10-30, per the ADR-2148 close-out"]
    end
    subgraph EXTFILE["docker-compose.cloudflared.yml (standalone)"]
        CFSTANDALONE["cloudflared<br/>joins external visionclaw_network<br/>alias visionclaw-server:3001"]
    end
    NET["visionclaw_network (external, pre-created)<br/>docker-compose.unified.yml:682-685"]
    INGRESS["launch.sh up prod reads VISIONCLAW_INGRESS from .env.prod,<br/>lan or tunnel, undeclared means tunnel, scripts/launch.sh:177-190<br/>tunnel activates prod,tunnel, lan activates prod alone :296-300;<br/>dev adds the codescape profile only when the sidecar is chosen :270-275"]
    INGRESS -->|"tunnel"| CLOUDFLARED
    INGRESS -->|"prod in both modes"| PRODSVC

    DEVSVC --> VAULTMOUNT
    DEVSVC --> NET
    PRODSVC --> NET
    CLOUDFLARED --> NET
    LOOM --> NET
    CODESCAPE --> NET
    CFSTANDALONE --> NET

    GATE["Deployment constraint: default dev and production<br/>both publish host port 3001, so concurrent activation collides.<br/>Compose profiles do not enforce mutual exclusion."]
    DEVSVC -.-> GATE
    PRODSVC -.-> GATE
```

## ES-09.9 nginx route tables — dev vs production upstreams
```mermaid
flowchart LR
    subgraph DEVNGINX["nginx.dev.conf — listen 3001 nginx.dev.conf:56"]
        DUPRUST["upstream rust_backend<br/>127.0.0.1:4000 :44-47"]
        DUPVITE["upstream vite_frontend<br/>127.0.0.1:5173 :49-52"]
        DAPI["^~ /api/ -> rust_backend :108-109"]
        DWSS["/wss, /ws/speech, /ws/mcp-relay -> rust_backend :128, :148, :168"]
        DSOLID["^~ /solid/, ^~ /pods/ -> rust_backend/api/solid/ :209, :235"]
        DHMR["/vite-hmr, /@vite, /node_modules -> vite_frontend :296, :308"]
        DROOT["/ -> vite_frontend (dev server, no static build) :332"]
        DCODESCAPE["^~ /codescape/ -> the codescape sidecar on codescape:4100, resolved lazily<br/>through Docker DNS so nginx starts when it is down (ADR-2143 A4)<br/>nginx.dev.conf:59-98"]
        DXFH["X-Forwarded-Host = http_host, the dialled host:port,<br/>on /api/, /wss and /ws/speech only nginx.dev.conf:112, nginx.dev.conf:134, nginx.dev.conf:154<br/>/solid/ and /pods/ still send host without port nginx.dev.conf:236, nginx.dev.conf:262"]
    end
    subgraph PRODNGINX["nginx.production.conf — listen 3001 :85"]
        PUPRUST["upstream rust_backend<br/>127.0.0.1:4001 max_fails=0 :69-72"]
        PAPI["^~ /api/ -> rust_backend :114-115"]
        PWS["wss / ws/speech / ws/mcp-relay / ws/hybrid-status -> rust_backend :235-236"]
        PSOLID["^~ /solid/, ^~ /pods/ -> rust_backend/api/solid/ :170,215"]
        PSTATIC["/, *.html, *.js/css/png -> static /app/client/dist :271,284,297"]
        PHEALTH["/health, /healthz, /readyz -> rust_backend or static :306,315,321"]
        PXFH["X-Forwarded-Host = http_host on /api/ and the ws routes<br/>nginx.production.conf:126,248<br/>/solid/ and /pods/ send host nginx.production.conf:177,222"]
    end
    LEGACY["nginx.conf (root, listen 4000 nginx.conf:82)<br/>generic template, NOT referenced by any<br/>Dockerfile/compose COPY — kept as reference only"]

    DAPI --> DUPRUST
    DWSS --> DUPRUST
    DSOLID --> DUPRUST
    DHMR --> DUPVITE
    DROOT --> DUPVITE
    PAPI --> PUPRUST
    PWS --> PUPRUST
    PSOLID --> PUPRUST
    PHEALTH --> PUPRUST
    DAPI -.-> DXFH
    PAPI -.-> PXFH
    XFHWHY["2026-10-02 (e7e6b61d8): a NIP-98 u tag signs the URL the client<br/>dialled, port included. nginx Host drops the port, so the backend<br/>rebuilds the URL from X-Forwarded-Proto and X-Forwarded-Host,<br/>auth.rs:239-258"]
    DXFH -.-> XFHWHY
    PXFH -.-> XFHWHY
    XFHOPEN["OPEN: the pod NIP-98 check also rebuilds its URL from<br/>X-Forwarded-Host, solid_proxy_handler.rs:207-222, but the /solid/ and<br/>/pods/ blocks still forward host without the port. Whether a LAN<br/>client signing host:3001 for a pod write is refused is untested."]
    DSOLID -.-> XFHOPEN

    DIVNOTE["DIVERGENCE: dev proxies ALL non-API routes to the<br/>Vite dev server (live HMR); prod serves a static<br/>client/dist build directly from nginx root, only<br/>API/WS routes reach the backend upstream"]
    DROOT -.-> DIVNOTE
    PSTATIC -.-> DIVNOTE

    PRECED["RESOLVED 2026-10-01 (648c9c442) — in nginx a regex location<br/>outranks a plain prefix, so the asset-extension regex<br/>(nginx.dev.conf:342, nginx.production.conf:271) captured any<br/>/solid/, /pods/ or /api/ path ending in .png or .js and sent it to<br/>Vite or the static root. Every backend prefix now carries ^~,<br/>which makes the prefix match final: nginx.dev.conf:108, nginx.dev.conf:229, nginx.dev.conf:255<br/>and nginx.production.conf:114,215 (production /solid/ already had it)."]
    DSOLID -.-> PRECED
    PSOLID -.-> PRECED
```

## ES-09.11 VisionClaw ci.yml — Rust CPU/client blocking gates, GPU excluded
```mermaid
sequenceDiagram
    autonumber
    participant GH as GitHub pull request to main or manual dispatch (the push trigger was removed 2026-11-10)<br/>project/.github/workflows/ci.yml:41-62
    participant FMT as rust-fmt job<br/>project/.github/workflows/ci.yml:77 blocking
    participant CPU as rust-cpu job<br/>project/.github/workflows/ci.yml:92 blocking
    participant CLI as client job<br/>project/.github/workflows/ci.yml:141 blocking
    participant GATE as dev-auth-release-gate job<br/>project/.github/workflows/ci.yml:163 blocking
    participant LINT as client-quality job<br/>project/.github/workflows/ci.yml:255 advisory, manual only :258
    participant PW as playwright job<br/>project/.github/workflows/ci.yml:288 manual only

    GH->>FMT: cargo fmt --all --check :89-90
    GH->>CPU: cargo build CPU_CRATES :124, now built over<br/>vault-core and vault (ADR-2113), replacing vault-migrate :108-109
    CPU->>CPU: cargo clippy CPU_CRATES --all-targets :128
    CPU->>CPU: cargo test CPU_CRATES :130
    CPU->>CPU: cargo clippy/test -p visionclaw-integration-tests, hermetic targets<br/>backup_posture, dev_build_inputs, prod_ingress (ADR-2119) and layer_direction :137,139
    GH->>CLI: npm ci :156-157, then npm run test (vitest) :161
    GH->>GATE: hermetic text assertion over the<br/>committed Dockerfiles/entrypoints :167-176
    GATE->>GATE: no --release cargo line may name dev-auth :184-189
    opt workflow_dispatch only :258 (gated 2026-11-15, Actions volume)
        GH->>LINT: npm run lint (ESLint) :277, npx tsc --noEmit :279
    end
    Note over LINT: continue-on-error true :264, never a required check
    opt workflow_dispatch only :294
        GH->>PW: npx playwright install :310, npm run test:e2e :312
    end
    Note over GATE: INVARIANT: ADR-2037 via ADR-2086 - a production/release<br/>image must never carry the dev-auth cargo feature (it compiles in<br/>the Bearer dev-session-token bypass and stubs<br/>enforce_release_env_hygiene to a no-op).<br/>Hermetic: no cargo, no docker, no network - project/.github/workflows/ci.yml:163,167
    Note over CPU: DIVERGENCE: visionclaw-gpu and root server crate link<br/>CUDA at runtime, removed from hosted CI 2026-07-24 (project/.github/workflows/ci.yml:281-283)
    Note over CPU: GPU crates validated only on the developer CUDA<br/>host via scripts/launch.sh, not by any GitHub runner
```

## ES-09.12 VisionClaw docs-ci.yml — ADR ledger gate and documentation quality score
```mermaid
sequenceDiagram
    autonumber
    participant GH as pull request touching docs/** or the ratchet and its tests, or manual dispatch (the push trigger was removed 2026-11-10)<br/>docs-ci.yml:3-16
    participant ADR as validate-adr-ledger job<br/>docs-ci.yml:23
    participant DOC as validate-documentation job<br/>docs-ci.yml:45, manual dispatch only :47-48

    GH->>ADR: checkout fetch-depth 0 :31 (staleness diffs old commits)
    ADR->>ADR: node scripts/adr-index-gen.js docs/adr --check :33
    Note over ADR: checks frontmatter, supersession reciprocity,<br/>verified_commit staleness, and the evidence_class enum (see ES-09.23)
    ADR->>ADR: ratchet evidence-gate self-test :34-35, evidence_class value check :37-38
    ADR->>ADR: bash scripts/adr-ratchet.sh docs/adr BASE sha :40-43
    Note over ADR: TWO RULES in the ratchet. Backlog: fails when more ADRs were ADDED<br/>undecided than LEFT proposed over the push range, project/scripts/adr-ratchet.sh:115-126.<br/>A record added already decided is reported, not counted (:74), an ADR-Ratchet<br/>trailer exempts the record it names (:65-66, :73), and after ADR_RATCHET_UNTIL,<br/>default 2026-10-20 (:45), it reports only (:119-123). Evidence (VisionFlow ADR-2007):<br/>a record turning complete or live without evidence_class and acceptance_boundary<br/>fails, with no end date (:81-113)

    opt workflow_dispatch only :48 (gated 2026-11-15, Actions volume)
        GH->>DOC: checkout
        DOC->>DOC: validate internal links :56-121
        DOC->>DOC: validate mermaid diagrams :123-176
        DOC->>DOC: check stale references :178-224
        Note over DOC: stale refs are warnings only, never a score penalty :221-224
        DOC->>DOC: validate directory structure :226-255
        Note over DOC: required Diataxis dirs: tutorials, how-to,<br/>explanation, reference, plus docs/README.md :234-246
        DOC->>DOC: score = (links_rate*60 + mermaid_rate*40)/100<br/>minus 10 per structure error, clamp 0-100 :268-274
        alt score below 50
            DOC->>GH: exit 1, quality threshold failed :340-342
        else score at or above 50
            DOC->>GH: pass :344
        end
    end
```

**Open (the backlog rule has lapsed):** `ADR_RATCHET_UNTIL` defaults to 2026-10-20 (`../project/scripts/adr-ratchet.sh:45`), so on any run after that date a push that adds more undecided records than it closes is reported and passes (`../project/scripts/adr-ratchet.sh:119-123`). Only the evidence rule still fails a build. Whether the backlog rule should be extended or retired is the owner's decision; the workflow step's name still describes it as live (`../project/.github/workflows/docs-ci.yml:40`).

## ES-09.13 VisionClaw ontology-publish.yml — vault build now runs in-repo, pull model to pod, parked to manual dispatch
```mermaid
sequenceDiagram
    autonumber
    participant GH as manual dispatch only, parked 2026-11-16<br/>ontology-publish.yml:3-9
    participant VAL as validate-source job<br/>ontology-publish.yml:43
    participant BLD as build-ontology job<br/>ontology-publish.yml:133
    participant REL as publish-release job<br/>ontology-publish.yml:287
    participant SRV as visionclaw-server boot<br/>src/services/ontology_pull.rs
    participant DEP as deploy-jss job (push path)<br/>ontology-publish.yml:358
    participant WS as notify-websocket job<br/>ontology-publish.yml:469
    participant MIS as deploy-target-missing job<br/>ontology-publish.yml:553

    GH->>VAL: preflight gh repo view on the private ontology source :67-73<br/>ONTOLOGY_SOURCE_TOKEN, falling back to GITHUB_TOKEN :67-68
    alt source unreadable
        VAL--xGH: ::error + OPS ACTION naming the fine-grained PAT, exit 1 :74-87
    end
    GH->>VAL: checkout ontology source into vault-source/, same token :89-95,<br/>at the dispatch payload's source_sha or main :93
    VAL->>VAL: detect changed markdown files :97-118
    VAL->>BLD: has_changes true, needs validate-source :137-138
    BLD->>BLD: checkout the source into vault-source/ again :149-155,<br/>pinned to validate-source's source_sha :153
    BLD->>BLD: ADR-2113 — cargo build --release --locked -p vault :169<br/>(crates/vault in THIS repo, cached by Cargo.lock hash :157-165)
    BLD->>BLD: ./target/release/vault --repo vault-source build<br/>--vault knowledge --out output/vault :171-174
    BLD->>BLD: ADR-2147 vault certify writes an oo-cert/1 derivation certificate and<br/>exits 1 if the certified closure stops matching Whelk's :181-190, then a pinned<br/>Lean 4 oo-cert binary re-checks it by digest :192-209, reports and certificate uploaded :211-228
    BLD->>BLD: pack-pod-resources.py output/vault output/pod — public-only<br/>TTL, JSON-LD compacted against the vault context, LDP index<br/>manifest, substance floor :242-248
    BLD->>BLD: re-parse packed resources :250-266, upload<br/>ontology-ttl :271-272 and ontology-jsonld :278-279
    BLD->>REL: main only, needs validate-source + build-ontology :291
    REL->>REL: assemble five assets + SHA256SUMS :311-319,<br/>create or move release tag ontology-latest
    REL->>REL: upload --clobber, verify the public<br/>download path diffs SHA256SUMS :352-355
    Note over SRV: ADR-2106 pull model — at boot and every<br/>ONTOLOGY_PULL_INTERVAL_SECS: GET index.jsonld, compare<br/>visionflow:buildSha and visionflow:sourceSha with the pod's, and if moved GET<br/>SHA256SUMS plus the files, verify every digest, then write<br/>via Storage in order: containers, .acl only if absent,<br/>content, manifest last. Fail-open. see ES-08.11
    SRV->>REL: production by default, dev only when ONTOLOGY_PULL_URL names this release (dev default is a local file:// release, see ES-08.11),<br/>GET releases/download/ontology-latest/{index.jsonld, SHA256SUMS, ...}
    alt vars.SOLID_POD_URL set (a pod a runner can reach)
        BLD->>DEP: needs build-ontology, ref main :363
        DEP->>DEP: backup current pod index for rollback :386
        DEP->>DEP: PUT visionflow.ttl, context/ontology/index jsonld :404-421, verify :430-446
        alt deployment fails
            DEP->>DEP: rollback to backed-up index :462
        end
        DEP->>WS: deployment_status success
        WS->>WS: POST to SOLID_POD_URL/.notifications :513, PATCH index.jsonld :518
    else unset (default: the in-process pod is not reachable from a hosted runner)
        REL->>MIS: ::notice: push deploy skipped, pull model in effect :558-561
    end
    Note over GH,BLD: CHANGED 2026-11-16 (ADR-2106 amendment) — push, pull_request and the corpus-sync<br/>repository_dispatch are all removed: the pod ontology is built locally, and this<br/>workflow refreshes ontology-latest only when dispatched :4-9. publish-release still<br/>needs build-ontology, so a broken build never publishes :291
    Note over VAL,WS: RESOLVED ADR-2098 (2026-09-05): SOLID_POD_URL now<br/>defaults to the loopback /solid scope :35-37 — what the embedded<br/>solid-pod-rs serves in-process (ADR-032 M3). The POST to<br/>/.notifications is annotated a best-effort no-op there:<br/>that path is a GET WebSocket upgrade
    Note over BLD: RESOLVED — ADR-2112/ADR-2113 replaced the Python<br/>pipeline.build converter (0 owl:Class from 380 pages on run<br/>34045488066, itself a fix of two earlier Logseq-only jobs) first<br/>with a vault-owned Python step, now with an IN-REPO Rust build:<br/>cargo build -p vault then ./target/release/vault build against<br/>the checked-out vault-source/, no external converter left to own
    Note over GH,BLD: DRIFT resolved — the source repo is still checked out (path<br/>renamed logseq-source to vault-source, and the corpus-sync trigger is now removed, :6)<br/>but it no longer runs anyone's pipeline in<br/>place: `vault build` reads it via --repo and writes output/vault.<br/>scripts/ontology/pack-pod-resources.py remains this repo's own<br/>script, run from the repo root :248. see VG-04.1, KG-05
    Note over GH,BLD: 2026-10 (805219679) — the job still reads a dispatch payload's<br/>source repo :29 and sha :93, though no repository_dispatch trigger remains,<br/>and the build job checks out exactly the sha validate-source detected :153,<br/>so a build can no longer publish a later corpus commit than the one it validated
    Note over SRV,MIS: RESOLVED ADR-2106 (2026-09-06): deploy-jss had never<br/>run and could not from a hosted runner — delivery inverted to a<br/>boot pull from the ontology-latest release. see ES-08.11
```

## ES-09.14 VisionClaw xr-godot-ci.yml — gdext + GUT under a GL display, Quest 3 advisory
```mermaid
sequenceDiagram
    autonumber
    participant GH as pull request touching xr-client/** or manual dispatch (the push trigger was removed 2026-11-10)<br/>xr-godot-ci.yml:26-40
    participant RT as xr-rust-tests job<br/>xr-godot-ci.yml:58 blocking
    participant GUT as gut-headless job<br/>xr-godot-ci.yml:82 blocking
    participant Q3 as quest3-android job<br/>xr-godot-ci.yml:142 advisory, manual only :145

    GH->>RT: cargo test -p visionclaw-xr-gdext --all-features :78
    RT->>RT: cargo test -p visionclaw-xr-presence :80
    GH->>GUT: cargo build -p visionclaw-xr-gdext (debug cdylib) :99
    GUT->>GUT: launch-guard tests, then fail if the library Godot loads is older<br/>than its Rust source :100-103
    GUT->>GUT: install GL display deps, xvfb and mesa :104-105
    GUT->>GUT: install Godot 4.8-beta2, verify SHA-512 before unzip :52-54, :106-113
    GUT->>GUT: check the committed GUT pin is 9.6.1, not a fetched tag :114-118
    GUT->>GUT: godot --headless --editor --xr-mode off --import, log kept :124
    GUT->>GUT: xvfb-run godot gl_compatibility -s gut_cmdln.gd, log kept :126-128
    GUT->>GUT: GUT guard fails on any parse or compile error or a short script count :129-132
    Note over GUT: the job is still named gut-headless :82 but the suite runs<br/>under a virtual GL display, because the world-space HUD fit<br/>gate needs real GL font metrics :125
    opt workflow_dispatch only :145 (gated 2026-11-15, Actions volume)
        GH->>Q3: continue-on-error true :148
        Q3->>Q3: cargo ndk build aarch64-linux-android :172
        Q3->>Q3: export Quest 3 arm64 APK :188-197
        Q3->>Q3: APK size gate, fail if greater than 80MB :198-203
    end
    Note over GH,GUT: Cargo.lock no longer triggers this workflow (dropped 2026-11-15):<br/>a dependency-only pull request is left to ci.yml rust-cpu, which<br/>builds visionclaw-xr-presence (:37-38, project/.github/workflows/ci.yml:106)
    Note over GH,Q3: Workflow header says Actions is off on this repo, see the drift below<br/>xr-godot-ci.yml:16
    Note over Q3: advisory until first green hosted run,<br/>then promote to blocking (per file header comment)
```

**Drift (Actions status):** the workflow header says Actions is off on this repo (`../project/.github/workflows/xr-godot-ci.yml:16`), but ADR-2037's 2026-11-15 review records `dev-auth-release-gate` passing on pull request #44 (`../project/docs/adr/ADR-2037-production-build-excludes-dev-auth.md:212`), and the 2026-11-15 workflow commit `d1d3fa0d5` describes the change as cutting Actions volume, not as running none. Actions is restricted, not shown to be off, so the manual-only gating of the advisory jobs in ES-09.11, ES-09.12 and ES-09.14 is a cost control rather than a record that nothing runs.

## ES-09.19 End-to-end artefact flow — source to running container
```mermaid
flowchart LR
    SRC["Source on host bind<br/>/mnt/mldata/githubs/AR-AI-Knowledge-Graph"]
    CIGATE["CI gates (ES-09.11 to ES-09.18)<br/>rust-fmt, rust-cpu, client, docs-ci,<br/>invariants, contract-tests, manifest-validate"]
    DOCKERBUILD["docker compose build<br/>Dockerfile.unified or Dockerfile.production<br/>host tmux tab 6 only (ES-09.1)"]
    IMAGE["Built image<br/>cachyos-v3 base + compiled binary or dev toolchain"]
    COMPOSEUP["docker compose --profile dev|production up<br/>docker-compose.unified.yml"]
    CONTAINER["visionclaw_container: supervisord manages nginx, rust-backend, vite-dev<br/>visionclaw_prod_container: production-startup.sh runs the backend and nginx itself,<br/>no supervisord (ES-09.7)"]
    NGINXROUTE["nginx.dev.conf or nginx.production.conf<br/>route table (ES-09.9)"]
    HEALTH["/api/health, /readyz<br/>docker-compose.unified.yml:248, docker-compose.unified.yml:338"]

    SRC --> CIGATE
    CIGATE --> DOCKERBUILD
    DOCKERBUILD --> IMAGE
    IMAGE --> COMPOSEUP
    COMPOSEUP --> CONTAINER
    CONTAINER --> NGINXROUTE
    CONTAINER --> HEALTH

    subgraph STRATUMPATH["Successor path: Stratum builds and CI (ES-21)"]
        STGATE["stratum .github/workflows/ci.yml jobs (ES-21.3)"]
        STIMG["digest-pinned deploy/Dockerfile targets (ES-21.1)<br/>workspace images (ES-21.2)"]
        STCOMP["deploy/compose.yml, loopback publish only (ES-21.4)"]
        STGATE --> STIMG --> STCOMP
    end
    subgraph RETIRED["Retired parallel path: agentbox (frozen ES-09.10, ES-09.15 to ES-09.17)"]
        ABGATE["agentbox invariants.yml, contract-tests.yml,<br/>manifest-validate.yml"]
        ABFLAKE["agentbox.sh rebuild -> flake.nix"]
        ABGATE --> ABFLAKE
    end
    LAUNCH["scripts/launch.sh workspace and workspace-build<br/>exec the stratum client (ES-21.6)<br/>scripts/launch.sh:1292-1295"]
    COMPOSEUP -.->|"VisionClaw consumes Stratum as a client,<br/>no submodule pin"| LAUNCH
    LAUNCH --> STIMG
```

## ES-09.21 scripts/launch.sh — env-file resolution, the Stratum commands and the retired workstation path
```mermaid
flowchart TB
    START["launch.sh main()<br/>scripts/launch.sh:1290<br/>PROJECT_ROOT = dirname SCRIPT_DIR :15"]

    subgraph SANCTIONED["Sanctioned path — up / rebuild dev|prod"]
        LAUNCHSTACK["launch_stack :1326 validates, then load_env_config :1335<br/>sidecars chosen for dev up and restart :1337-1339"]
        LOADENV["load_env_config<br/>looks for .env.$ENVIRONMENT :193-194"]
        INGR["prod: resolve_prod_ingress reads VISIONCLAW_INGRESS,<br/>lan or tunnel, anything else exits :200, function :177-190"]
        PRODREQ["production: .env.prod REQUIRED<br/>refuses four forbidden dev settings :205-210<br/>demands concrete values :225-232, the tunnel token only<br/>for tunnel, CORS_ALLOWED_ORIGINS for lan :215-223<br/>hard error if absent :241-244"]
        DEVFALL["dev: falls back to plain .env :246-251<br/>hard error if neither exists :253-254"]
        DECIDE["check_decision_route before anything is stopped :1341-1343<br/>STRATUM_DECISIONS external, local or openjev :826-833,<br/>local needs a healthy engine and facade on a private network :834-853"]
        HPR["detect_dind: HOST_PROJECT_ROOT export :364, :372, :380<br/>the DinD path translation the dev-inputs bind in<br/>docker-compose.unified.yml:207 depends on"]
    end

    subgraph STRATUMCMD["Stratum commands, handled before the stack"]
        WS["workspace -> exec stratum attach scripts/launch.sh:1292<br/>workspace-status -> stratum app capabilities :1293"]
        WSB["workspace-stage and workspace-build -> exec<br/>PROJECT_ROOT/stratum/scripts/workspace.sh scripts/launch.sh:1294-1295"]
        WITH["up or restart with --with-workspace launches the stack,<br/>then attaches, with deployment variables unset scripts/launch.sh:1300-1321"]
    end

    subgraph RETIRED["Retired workstation path"]
        RA["restart-agent and rebuild-agent print<br/>Retired workstation command, return 64 scripts/launch.sh:1296-1298"]
    end

    START --> LAUNCHSTACK
    START --> WS
    START --> WSB
    START --> WITH
    START --> RA
    LAUNCHSTACK --> LOADENV
    LOADENV --> INGR --> PRODREQ
    LOADENV --> DEVFALL
    LAUNCHSTACK --> DECIDE
    LAUNCHSTACK --> HPR
    WITH --> LAUNCHSTACK

    GAP["GAP: the path stratum/scripts/workspace.sh is not tracked in the<br/>VisionClaw tree at a33927b. It belongs to the separate dreamlab-stratum<br/>repository (docs/diagrams/agentbox-to-stratum.md:33), so a fresh clone<br/>cannot run workspace-stage. see ES-21.6"]
    WSB -.-> GAP
    INV["INVARIANT ADR-2027 — profile selection is env-file driven, and the<br/>production branch fails closed: a missing or dev-contaminated<br/>.env.prod aborts the launch rather than defaulting. see ES-10"]
    PRODREQ --> INV
```

## ES-09.23 The host ADR ledger gates its own staleness, and the gate is opt-in per record
```mermaid
sequenceDiagram
    autonumber
    participant CI as docs-ci workflow<br/>project/.github/workflows/docs-ci.yml:33
    participant GEN as adr-index-gen check<br/>project/scripts/adr-index-gen.js:186
    participant REC as one ADR record's frontmatter
    participant GIT as git

    CI->>GEN: node scripts/adr-index-gen.js docs/adr --check
    GEN->>REC: does it declare verified_paths
    alt no verified_paths
        REC-->>GEN: nothing to check, the loop continues, project/scripts/adr-index-gen.js:207
        Note over GEN: The staleness gate is OPT-IN per record. The abbreviated-SHA<br/>warning fires only for a record that HAS verified_paths,<br/>project/scripts/adr-index-gen.js:204-206, so a record without them gets no nudge
    else verified_paths declared
        REC-->>GEN: verified_commit plus the governed paths
        GEN->>GIT: does the commit exist, and is it an ancestor of HEAD
        alt either answer is no
            GIT-->>GEN: no
            GEN-->>CI: fail, project/scripts/adr-index-gen.js:210-213
        else both yes
            GEN->>GIT: diff those paths from the commit to HEAD
            alt anything changed
                GIT-->>GEN: a non-empty path list
                GEN-->>CI: STALE, re-verify and bump verified_commit,<br/>project/scripts/adr-index-gen.js:217-218
            else nothing changed
                GIT-->>GEN: empty
                GEN-->>CI: the claim still holds
            end
        end
    end

    Note over GEN,CI: DEBT (historical) — at visionclaw f223bbd40 FIFTEEN host records failed this<br/>gate, each naming the governed path that moved under it. This audit did not<br/>re-run the gate at the stamp, so the current count is not known,<br/>project/scripts/adr-index-gen.js:217-218.
    Note over CI: INVARIANT — the gate is wired into the docs workflow rather than<br/>left to a habit: invalid frontmatter, asymmetric supersession<br/>edges and stale verification claims all fail the build,<br/>project/.github/workflows/docs-ci.yml:33. see VF-01
    Note over CI: SECOND AND THIRD LEDGER GATES — the same job runs the ratchet's<br/>evidence-gate self-tests and then the ratchet itself, project/.github/workflows/docs-ci.yml:34-43.<br/>Staleness asks whether a claim still holds, the ratchet asks whether the<br/>proposed backlog grew, project/scripts/adr-ratchet.sh:115-126, and whether a<br/>closing record carries its evidence, project/scripts/adr-ratchet.sh:81-113. see ES-09.12
    Note over REC: Presence of verified_paths is what ARMS the gate, which is why<br/>a record can be honestly unverified without failing CI,<br/>project/scripts/adr-index-gen.js:207. A proposed or rejected record may also<br/>leave verified_commit empty, project/scripts/adr-index-gen.js:118-121.
```

**Drift (comment vs code):** the block comment says records without `verified_paths` "only get a soft nudge toward full 40-char SHAs" (`../project/scripts/adr-index-gen.js:190-191`), but the nudge is guarded on `verified_paths` being a non-empty list (`../project/scripts/adr-index-gen.js:204`), and those records skip the block at `:207`. A record with no `verified_paths` therefore gets no message at all. Either the comment or the guard should change; source tracing alone cannot say which one the authors meant.
## ES-09.25 federation-kinds.json is a frozen in-repo copy, not a compile-time submodule input
```mermaid
sequenceDiagram
    autonumber
    participant URI as visionclaw-server src/uri<br/>src/uri/mod.rs:636
    participant FK as src/uri/federation-kinds.json<br/>version 1.1.0, ADR-2061
    participant DF as Dockerfile.unified rust-builder<br/>Dockerfile.unified:190
    participant CMP as dev compose mounts<br/>docker-compose.unified.yml:212-214
    participant AB as agentbox submodule<br/>.gitmodules:1-3

    URI->>FK: const FEDERATION_KINDS_JSON = include_str federation-kinds.json<br/>src/uri/mod.rs:636
    Note over URI,FK: the bytes sit beside mod.rs, frozen at 1.1.0 for historical ingest<br/>src/uri/mod.rs:632-636. The path no longer leaves the crate
    DF->>DF: COPY src and COPY data/schema only<br/>Dockerfile.unified:193-194, no agentbox COPY
    CMP->>CMP: src, crates and docs binds only<br/>docker-compose.unified.yml:212-214, no agentbox/schema bind
    AB--xURI: no build input reaches the submodule any more
    Note over AB: the gitlink and the .gitmodules entry remain, .gitmodules:1-3,<br/>but nothing in the build reads them. The previous mount and COPY are gone
    Note over URI: INVARIANT — the kind list is still not transcribed in Rust:<br/>cross_from_agentbox derives its map from the embedded artefact<br/>src/uri/mod.rs:760
```

**Drift (record vs code):** ADR-2061 is still written around a shared artefact that both translators read, while the Rust side now reads a frozen copy and the JSON `description` still describes the old submodule path (`../project/src/uri/mod.rs:632-636`, `../project/src/uri/mod.rs:760`). The optional migration check compares the snapshot with the bridge before an update is accepted (`../project/src/uri/mod.rs:632-635`). No Stratum counterpart exists: the mapping table records no agent-event stream and no BC20 bridge (`docs/diagrams/agentbox-to-stratum.md:27`).
