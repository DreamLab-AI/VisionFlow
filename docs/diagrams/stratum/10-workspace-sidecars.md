---
id: DEP-03
title: Workspace egress and external memory sidecars
area: stratum
governing: [../stratum/docs/workspace-defaults.md]
adrs: [D05]
sources:
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/cli.rs
  - ../stratum/crates/stratum-egress/src/proxy.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_sidecar_relay.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_ws_bridge.rs
  - ../stratum/crates/stratum-memory/src/main.rs
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/deploy/workhorse/mcp.json
  - ../stratum/deploy/README.md
  - ../stratum/docs/workspace-defaults.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/estate/04-deployment-topologies.md` (ES-04) and `docs/diagrams/workspace/06-memory.md` (WS-06)."
---

## For developers

A workspace worker runs with `network_mode: none`, a read-only root filesystem and every capability dropped (`crates/stratum-runner/src/profile.rs:508-511`). Everything it can reach beyond its own slot arrives as a host-prepared bind mount that the runner assembles from `WorkspaceSockets` (`crates/stratum-runner/src/profile.rs:391-433`, `crates/stratum-runner/src/profile.rs:542-622`):

- **Egress**, a shared directory holding the allowlisting proxy's socket, mounted at `/run/egress`.
- **Memory**, this owner's directory holding that member's memory sidecar socket, mounted at `/run/memory`.
- **Gateway**, this owner's model gateway socket directory, read-only, at `/run/gateway`.
- **Sidecars**, a directory of relay sockets, one per sidecar port, at `/run/sidecars`, plus loopback `/etc/hosts` names for them.
- **Telemetry**, the read-only frame directory of FLOW-09, at `/run/telemetry`.
- **Skills and floor**, read-only stores at `/run/skills` and the floor instruction file.

Inside the container the launcher turns each socket back into something tools understand: loopback TCP bridges for egress, gateway and named sidecars, and a stdio bridge for the memory MCP server (`deploy/workspace/stratum-workspace-attach.sh:149-192`). The egress proxy itself is NODE-14 and the member memory server is NODE-13; the MCP hub that the sidecar directory also carries is NODE-10. This topic is the overview of how they are wired to the workspace and what each holds.

## For the business

A member's workspace has no network of its own. It can reach approved HTTPS services (code hosts, package registries, the AI providers a harness needs) through one controlled doorway, it can keep and search its own memory in a private database that no other member's workspace can open, and on a single-operator node it can reach the operator's own services such as image generation or a browser sidecar by name. Each doorway is a separate local service run by the node, so a tool that should reach nothing else has nothing else to reach. The sidecar part is an opt-in profile for one operator's workstation, not a default for a multi-tenant node (`deploy/README.md:574`).

## DEP-03.1 Socket-backed capabilities

```mermaid
flowchart TB
    Workspace["Workspace worker, no network, read-only root<br/>crates/stratum-runner/src/profile.rs:508-511"]
    Mounts["Runner assembles host-prepared mounts<br/>crates/stratum-runner/src/profile.rs:542-622"]
    Egress["Egress, shared socket directory at /run/egress<br/>crates/stratum-runner/src/profile.rs:549-559"]
    Memory["Memory, this owner's directory at /run/memory<br/>crates/stratum-runner/src/profile.rs:561-569"]
    Gateway["Gateway, this owner's directory at /run/gateway, read-only<br/>crates/stratum-runner/src/profile.rs:570-583"]
    Sidecars["Sidecar relay sockets at /run/sidecars<br/>crates/stratum-runner/src/profile.rs:592-598"]
    Proxy["Allowlist CONNECT proxy, NODE-14<br/>crates/stratum-egress/src/proxy.rs:68-136"]
    MemSrv["Member memory server, NODE-13<br/>crates/stratum-memory/src/main.rs:243-246"]
    Relay["Fixed-target sidecar relay<br/>crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:113-138"]
    Workspace --> Mounts
    Mounts --> Egress
    Mounts --> Memory
    Mounts --> Gateway
    Mounts --> Sidecars
    Egress --> Proxy
    Memory --> MemSrv
    Sidecars --> Relay
```

**What it shows.** Each capability is a Unix socket in a host directory that the runner bind-mounts into the worker. The egress and sidecar directories are the same for every workspace on the node, while the memory and gateway directories are named for the owner, so a worker sees its own member's sockets only (`crates/stratum-runner/src/workspaces.rs:527-562`). The policy lives in the host services: the proxy decides hosts, ports and public addresses, the memory server holds the database credentials, the relay holds the sidecar addresses.

**Why it is this way.** The runner mounts the socket's parent directory rather than the socket file, so a host service that restarts and re-binds a new socket inode stays visible to a long-lived worker (`crates/stratum-runner/src/profile.rs:549-552`, `crates/stratum-runner/src/profile.rs:649-659`). The gateway mount is read-only because a worker connects to the socket and has no business replacing it, and Linux still allows `connect` on a read-only mount (`crates/stratum-runner/src/profile.rs:570-583`).

**Invariant:** A memory or gateway socket path is built from the owner's own DID, so the directory mounted for one member never contains another member's socket (`crates/stratum-runner/src/workspaces.rs:750-752`, `crates/stratum-runner/src/workspaces.rs:527-535`).

**Invariant:** Project mounts are appended last, so none can sit beneath a fixed mount (`crates/stratum-runner/src/profile.rs:643-645`).

**Tension:** The egress, memory and sidecar directories are mounted writable while the gateway directory is read-only for a stated reason (`crates/stratum-runner/src/profile.rs:549-559`, `crates/stratum-runner/src/profile.rs:561-569`, `crates/stratum-runner/src/profile.rs:592-598`, `crates/stratum-runner/src/profile.rs:570-579`). Whether a worker can replace the shared egress or sidecar socket depends on the ownership and mode of the host directory, which no code in the runner checks.

**Drift:** The guide names the in-container egress bridge `stratum-egress-bridge` and the harness memory shim `stratum-memory-mcp` (`docs/workspace-defaults.md:160`, `docs/workspace-defaults.md:203`), while the launcher and the workhorse registry use `stratum-ws-bridge egress` and `stratum-ws-bridge stdio` for both (`deploy/workspace/stratum-workspace-attach.sh:152-154`, `deploy/workhorse/mcp.json:4-10`).

## DEP-03.2 What the launcher wires at attach

```mermaid
flowchart TB
    Start["stratum-workspace-attach runs in the worker<br/>deploy/workspace/stratum-workspace-attach.sh:57-60"]
    Names["Every sidecar name joins NO_PROXY<br/>deploy/workspace/stratum-workspace-attach.sh:139-147"]
    EgressB["If the egress socket exists, bridge loopback 8118 and set proxy variables<br/>deploy/workspace/stratum-workspace-attach.sh:151-168"]
    GatewayB["If the gateway socket exists, bridge loopback 8119<br/>deploy/workspace/stratum-workspace-attach.sh:175-181"]
    Work{"Workhorse image, registry and skills tool present"}
    SideB["Bridge each sidecar name and port<br/>deploy/workspace/stratum-workspace-attach.sh:186-192"]
    Proj["Project registry servers and skills into each harness<br/>deploy/workspace/stratum-workspace-attach.sh:198-201"]
    Slim["Slim image, write memory MCP entry for four harnesses<br/>deploy/workspace/stratum-workspace-attach.sh:213-217"]
    Tabs["Apply the declared tabs through stratum-sessions<br/>deploy/workspace/stratum-workspace-attach.sh:346-360"]
    Start --> Names --> EgressB --> GatewayB --> Work
    Work -->|yes| SideB --> Proj --> Tabs
    Work -->|no| Slim --> Tabs
```

**What it shows.** The launcher is the only place the capabilities become tool-visible. It tests for each socket before bridging it, so a node that mounts no egress socket gets a workspace with no proxy variables, and a worker on the workhorse image gets sidecars and the projected registry where a slim worker gets only the memory entry.

**Why it is this way.** Sidecars are reached by name through the in-container bridge and never through the egress proxy, because the proxy only tunnels to public addresses; every sidecar name therefore joins `NO_PROXY`, by name because Node ignores address ranges there (`deploy/workspace/stratum-workspace-attach.sh:136-147`, `crates/stratum-egress/src/proxy.rs:101-114`). Nothing is pointed at the gateway bridge by the launcher: a harness uses it only when its profile or the member configures it, since that takes the harness off its direct subscription route (`deploy/workspace/stratum-workspace-attach.sh:170-181`).

**Invariant:** The in-container bridges listen only on loopback addresses, and a sidecar name that does not resolve to a loopback address is skipped (`crates/stratum-egress/src/bin/stratum_ws_bridge.rs:141-145`, `crates/stratum-egress/src/bin/stratum_ws_bridge.rs:100-110`).

**Invariant:** The runner accepts an extra host name only as a single DNS label bound to an address in `127.0.0.0/8` (`crates/stratum-runner/src/cli.rs:457-464`).

**Drift:** The guide says attach writes the memory MCP entry into every harness's configuration (`docs/workspace-defaults.md:201-207`). The launcher writes it only on a slim image, and on a workhorse image the registry carries it (`deploy/workspace/stratum-workspace-attach.sh:213`, `deploy/workhorse/mcp.json:4-10`).

## DEP-03.3 A tool reaches a relayed sidecar

```mermaid
sequenceDiagram
    participant T as Tool in workspace
    participant W as Workspace bridge
    participant R as Host sidecar relay
    participant D as Docker API
    participant X as Sidecar
    T->>W: Connect to name and port on a loopback address (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:100-114)
    W->>R: Copy bytes to the matching socket in the sidecar directory (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:121-126)
    R->>R: Accept on a socket owned by the workspace user (crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:203-211)
    R->>D: For a container target, look up the PID and recheck its cgroup (crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:266-281)
    R->>X: Connect to the one configured target (crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:241-262)
    X-->>T: Bytes copied both ways (crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:237-239)
```

**What it shows.** The relay binds one socket per sidecar port, `<name>-<port>.sock`, and forwards every connection to exactly one target fixed in the host's configuration, either a TCP address the host reaches or a port on a container's own loopback reached by switching into that container's network namespace (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:112-143`, `crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:324-343`).

**Why it is this way.** Nothing a workspace sends can choose the destination, so reach is granted to the listed sidecars and nothing else. A container target is followed across restarts by checking the cached PID against the container's cgroup on every connection, which is why the relay needs root (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:1-15`, `crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:266-274`).

**Invariant:** A sidecar names exactly one target kind, `connect` or `container` with `container_port`, and a name must be a single DNS label, else the relay refuses to start (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:113-138`).

**Invariant:** Each socket is owned by the configured workspace uid and given mode 600, so another host account cannot use the relay (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:205-210`).

**Invariant:** A container name is checked against a character set before it is placed in a Docker API path (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:284-290`).

**Tension:** Without `socket_owner` the relay starts anyway with a warning and every host account can connect to every sidecar socket (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:192-194`).

**Drift:** ADR D05 puts node-shared sidecars strictly behind a broker that enforces tenant identity, policy revision, data class and budget (`docs/design/ADR.md:11`). The relay is a byte pipe with no tenant identity: the socket owner is the workspace user as the host sees it, the same for every workspace (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:74-81`, `crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:113-138`). The deployment guide scopes the profile to a single-operator node (`deploy/README.md:574`).

## DEP-03.4 Trust boundary, what holds which secret

```mermaid
flowchart TB
    subgraph Worker["Workspace worker, holds no host credential"]
        Tools["Harnesses and tools<br/>crates/stratum-runner/src/profile.rs:508-511"]
        Secrets["Per-member secrets file in the slot<br/>deploy/workspace/stratum-workspace-attach.sh:115-123"]
    end
    subgraph Host["Host services, each holds its own secret"]
        Proxy["Proxy holds no secret, decides destinations<br/>crates/stratum-egress/src/proxy.rs:85-114"]
        MemSrv["Memory server holds the database password file<br/>crates/stratum-memory/src/main.rs:233-245"]
        Relay["Relay holds sidecar addresses and Docker socket access<br/>crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:70-84"]
    end
    subgraph Remote["Beyond the node"]
        Public["Approved public HTTPS hosts"]
        Pg["Per-tenant PostgreSQL database"]
        Side["Operator's sidecars"]
    end
    Tools --> Proxy
    Tools --> MemSrv
    Tools --> Relay
    Proxy --> Public
    MemSrv --> Pg
    Relay --> Side
```

**What it shows.** The worker holds a socket to each service and no credential for what is behind it. The proxy checks method, port, host and resolved address (`crates/stratum-egress/src/proxy.rs:75-114`), the memory server connects to its database with a password read from a file on the host (`crates/stratum-memory/src/main.rs:233-245`), and the relay holds the addresses and, for container targets, the Docker socket path (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:70-84`). The member's own harness logins and API keys live in the workspace slot and nowhere else (`deploy/workspace/stratum-workspace-attach.sh:115-123`).

**Why it is this way.** Reach and secrets are split so that an unreviewed tool in a workspace can use a capability without being able to read the credential behind it. The memory socket mode defaults to 0666 on the stated basis that its directory is scoped to the owner, which is the per-owner mount of DEP-03.1 and not the mode, that keeps another member from connecting (`crates/stratum-memory/src/main.rs:95-97`, `crates/stratum-runner/src/workspaces.rs:531`).

**Invariant:** The memory server's second, grant socket is refused when it sits in the directory the runner mounts into the workspace, so a workspace never sees it (`crates/stratum-memory/src/main.rs:277-291`). Grants are FLOW-11.

**Invariant:** The proxy answers only `CONNECT`, only for an allowed port and host, and tunnels only to resolved addresses that are public (`crates/stratum-egress/src/proxy.rs:75-83`, `crates/stratum-egress/src/proxy.rs:90-114`).

**Open:** The relay's socket owner and the memory directory's scoping are host configuration the repository documents but does not verify at runner start, beyond the mount sources existing (`crates/stratum-egress/src/bin/stratum_sidecar_relay.rs:74-81`, `crates/stratum-runner/src/workspaces.rs:485-520`).
