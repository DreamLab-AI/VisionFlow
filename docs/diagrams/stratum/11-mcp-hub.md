---
id: NODE-10
title: The MCP hub, stdio servers behind Unix sockets and the governed shared-memory route
area: stratum
governing: [../stratum/docs/crates/stratum-hub.md, ../stratum/docs/expectations/step-4b-profile.md, ../stratum/docs/design/ADR.md]
adrs: [D15, D16]
sources:
  - ../stratum/crates/stratum-hub/src/main.rs
  - ../stratum/crates/stratum-hub/src/hub.rs
  - ../stratum/crates/stratum-hub/src/config.rs
  - ../stratum/crates/stratum-hub/src/socket.rs
  - ../stratum/crates/stratum-hub/src/http.rs
  - ../stratum/crates/stratum-hub/src/rpc.rs
  - ../stratum/crates/stratum-hub/src/resident.rs
  - ../stratum/crates/stratum-hub/src/per_connection.rs
  - ../stratum/crates/stratum-hub/src/proc.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_ws_bridge.rs
  - ../stratum/crates/stratum-skills/src/reach.rs
  - ../stratum/crates/stratum-memory/src/guard.rs
  - ../stratum/crates/stratum-memory/src/main.rs
  - ../stratum/deploy/examples/hub.example.toml
  - ../stratum/deploy/host/stratum-hub.service
  - ../stratum/deploy/workhorse/profile.toml
  - ../stratum/docs/crates/stratum-hub.md
  - ../stratum/docs/crates/stratum-memory.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/expectations/step-4b-profile.md
  - ../stratum/docs/evidence/step-4b/hub-host-run.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/workspace/05-the-mcp-hub.md` (WS-05)."
---

## For developers

`stratum-hub` is a host daemon that serves stdio MCP servers to workspace containers over Unix sockets. A workspace has `network_mode: none` and reaches the host only through a bind-mounted socket directory (`crates/stratum-runner/src/profile.rs:511`, `crates/stratum-runner/src/profile.rs:592-598`), so a tool that needs a network service or a credential runs on the host, as a child of the hub, and the workspace sees only its socket (`docs/crates/stratum-hub.md:7`). One TOML file, readable only on the host, declares each server's command, arguments, environment, credentials file and user (`crates/stratum-hub/src/config.rs:303-321`). A request names a configured server and nothing else (`crates/stratum-hub/src/http.rs:174-178`).

There are two kinds of server (`crates/stratum-hub/src/config.rs:161-174`). A **resident** server is one long-lived child shared by every client, behind a small streamable-HTTP front on one socket, with the hub itself doing the `initialize` handshake, remapping ids, filtering methods and restarting the child with back-off (`crates/stratum-hub/src/resident.rs:1-12`). A **per_connection** server has a socket of its own and a child per accepted connection, joined to the socket by a byte pump, for servers that keep state (`crates/stratum-hub/src/per_connection.rs:1-7`). Decision D15 makes the hub the first tier 3 service of the workspace profile (`docs/design/ADR.md:68`); decision D16 reaches the operator's governed shared memory as a per_connection server of the hub, so `stratum-memory` does not write that corpus (`docs/design/ADR.md:86`).

Read this topic to learn: how the daemon is put together; what happens to one request on a resident server; the states of a resident child and its restart back-off; how a per_connection session lives and ends; how a child is started and stopped; what each party in the chain may reach; and how the shared-memory route is built. Not covered: the sidecar relay that shares the socket directory and the in-workspace profile projector (see DEP-03 and FLOW-08), and the tenant memory server's tools beyond its refusal of shared writes.

## For the business

The hub lets a member's agent use tools that need secrets or the internet, such as research and search services and the operator's own long-term memory, without the member's workspace holding any of those secrets or having any network route. The workspace gets a private door per service. The service itself runs on the node, as a locked-down unprivileged account, with its keys in files that only the node's administrator can read.

Two things follow for an operator. First, adding a tool service is a node configuration change, not a change to the workspace image, and a member cannot make the node run anything the operator did not list. Second, the hub is shared by everyone who can open its doors: today it is meant for a node with one operator, and it cannot tell one caller from another. The operator's shared memory has exactly one writer, the memory service the operator already runs. The hub only carries the conversation to it, one private process per session.

## NODE-10.1 What the hub is made of

```mermaid
flowchart TB
    CFG["hub.toml, host only, unknown keys refused<br/>crates/stratum-hub/src/config.rs:265-278"]
    VAL["validated at load: names, absolute command,<br/>env_file mode, user and group, limits<br/>crates/stratum-hub/src/config.rs:488-580"]
    STA["Hub::start: resolve every server identity,<br/>then take the lock and bind sockets<br/>crates/stratum-hub/src/hub.rs:65-93"]
    LCK["one hub per socket dir by flock, staging dir 0700<br/>crates/stratum-hub/src/socket.rs:137-167"]
    subgraph resident["resident side, one listener for every resident server"]
        RL["stratum-hub-port.sock, HTTP/1, no keep-alive<br/>crates/stratum-hub/src/http.rs:57-107"]
        RS["Resident per name: slot, in-flight semaphore<br/>crates/stratum-hub/src/resident.rs:340-371"]
        RC["one shared child, started by proc::spawn<br/>crates/stratum-hub/src/resident.rs:601-689"]
    end
    subgraph perconn["per_connection side, one socket per server"]
        PL["name.sock, accept loop with a session cap<br/>crates/stratum-hub/src/per_connection.rs:143-172"]
        PS["session task per connection<br/>crates/stratum-hub/src/per_connection.rs:174-236"]
        PC["one child per session, started by proc::spawn<br/>crates/stratum-hub/src/per_connection.rs:187"]
    end
    HZ["GET healthz on the resident listener<br/>crates/stratum-hub/src/http.rs:180-188"]
    CFG --> VAL --> STA --> LCK
    LCK --> RL --> RS --> RC
    RL --> HZ
    LCK --> PL --> PS --> PC
```

**What it shows.** The hub is one process with one validated configuration. `Hub::start` first resolves every server's `user` and `group`, so a server that cannot run as its user stops the hub before any socket exists (`crates/stratum-hub/src/hub.rs:69-76`). It then binds one resident listener, only if some server is resident, and one socket per per_connection server (`crates/stratum-hub/src/hub.rs:107-132`). Each resident server is warmed in the background at start (`crates/stratum-hub/src/hub.rs:171-175`). `--check` loads the file and prints the sockets without binding (`crates/stratum-hub/src/main.rs:31-38`). Shutdown stops accepting, removes the sockets, stops every child and waits for sessions to drain (`crates/stratum-hub/src/hub.rs:240-256`).

**Why it is this way.** The hub is a port of the owner's loopback MCP hub onto Unix sockets with a configuration of its own (`docs/crates/stratum-hub.md:9`). Sockets are the only thing a `network_mode: none` workspace can reach, and a directory mount lets the workspace see a socket that is re-bound after a restart (`crates/stratum-runner/src/profile.rs:405-408`).

**Invariant:** every table of the configuration refuses a key it does not know, so a misspelt safety key cannot be silently ignored (`crates/stratum-hub/src/config.rs:266`, `crates/stratum-hub/src/config.rs:304`).

**Invariant:** a server name is `[a-z0-9][a-z0-9-]{0,62}`, unique across both kinds, and a per_connection name cannot end in `-` and digits, so its socket can never be taken for a bridged TCP service (`crates/stratum-hub/src/config.rs:465-475`, `crates/stratum-hub/src/config.rs:502-508`).

**Debt:** `/healthz` exists only on the resident listener, so a hub configured with per_connection servers alone binds no listener for it and reports no health (`crates/stratum-hub/src/hub.rs:171-181`, `crates/stratum-hub/src/http.rs:151-153`).

## NODE-10.2 One request to a resident server

```mermaid
sequenceDiagram
    participant WS as Workspace tool
    participant BR as ws-bridge
    participant HT as Hub HTTP handler
    participant RS as Resident server
    participant CH as Child process
    WS->>BR: POST name/mcp to name and port on loopback (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:93-135)
    BR->>HT: bytes copied to stratum-hub-port.sock (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:121-124)
    HT->>HT: body at most 1 MiB in 30 s, batch of at most 64 (crates/stratum-hub/src/http.rs:192-216)
    HT->>RS: take one in-flight place, else 503 busy (crates/stratum-hub/src/http.rs:253-258)
    alt initialize
        HT->>RS: initialize_result from the cache (crates/stratum-hub/src/resident.rs:387-390)
        RS-->>HT: the child's result from its one handshake
        HT-->>WS: version clamped, listChanged and subscribe removed (crates/stratum-hub/src/rpc.rs:81-98)
    else client notification
        HT-->>WS: 202 Accepted, nothing forwarded (crates/stratum-hub/src/http.rs:280-288)
    else request
        HT->>HT: method must be on the allowlist, else -32601 (crates/stratum-hub/src/http.rs:300-304)
        HT->>RS: request with the deadline (crates/stratum-hub/src/resident.rs:399-418)
        RS->>RS: register a hub id and put it on the line (crates/stratum-hub/src/resident.rs:233-248)
        RS->>CH: one whole line, client id replaced, through the single writer (crates/stratum-hub/src/resident.rs:745-775)
        CH-->>RS: reply line routed by hub id (crates/stratum-hub/src/resident.rs:805-813)
        RS-->>HT: raw reply
        HT-->>WS: 200 with the client's own id restored (crates/stratum-hub/src/http.rs:306-311)
    end
    Note over HT,CH: on deadline or client disconnect, notifications/cancelled is sent with the hub id (crates/stratum-hub/src/resident.rs:191-208)
```

**What it shows.** A request body is read within a size and a time bound before it takes an in-flight place, so slow bodies cannot hold the places (`crates/stratum-hub/src/http.rs:238-258`). The hub answers `initialize` itself from the child's cached result and never forwards a client notification (`crates/stratum-hub/src/http.rs:268-288`). Only nine methods reach the child, and any other method that carries an id gets `-32601` (`crates/stratum-hub/src/rpc.rs:20-30`). Failures are JSON-RPC errors with fixed text in an HTTP 200, for example `server timed out` (`crates/stratum-hub/src/resident.rs:100-108`, `crates/stratum-hub/src/http.rs:332-334`). Once the batch deadline has passed the rest of the batch is answered as timed out and never sent (`crates/stratum-hub/src/http.rs:294-299`).

**Why it is this way.** The child is shared, so a client's own request id would collide with another client's, and a client's `notifications/cancelled` would cancel someone else's call in the hub's id space (`crates/stratum-hub/src/rpc.rs:129-134`, `crates/stratum-hub/src/http.rs:281-285`). The hub therefore owns the child's id space, and the permit stays held until the cancellation is sent (`crates/stratum-hub/src/resident.rs:173-179`).

**Invariant:** no client id reaches the child. `set_id` overwrites it with a hub counter before the line is encoded, and the client's id is put back on the reply (`crates/stratum-hub/src/rpc.rs:198-202`, `crates/stratum-hub/src/http.rs:307-309`).

**Invariant:** one writer per child stdin. Requests are queued whole to a single writer task, so a timed-out request cannot leave half a message in the pipe (`crates/stratum-hub/src/resident.rs:741-744`).

**Invariant:** a request that never reached a child that has just died is sent once more to its replacement, and a request the child had received is not (`crates/stratum-hub/src/resident.rs:405-409`).

**Drift:** the crate documentation says a client's `initialize` is answered with a fresh `Mcp-Session-Id` (`docs/crates/stratum-hub.md:71`); the handler keeps a header the client supplied, makes a new id only when there is none, and never stores or checks one (`crates/stratum-hub/src/http.rs:231-236`, `crates/stratum-hub/src/http.rs:269`).

## NODE-10.3 States of a resident child

```mermaid
stateDiagram-v2
    [*] --> Idle: slot starts empty, crates/stratum-hub/src/resident.rs:315-327
    Idle --> Starting: warm up at hub start or first request, crates/stratum-hub/src/hub.rs:171-175
    Starting --> Running: initialize answered and initialized sent, crates/stratum-hub/src/resident.rs:680-688
    Starting --> BackOff: spawn, env_file or handshake failed, crates/stratum-hub/src/resident.rs:580-593
    Running --> Dead: exit, line over limit, write failure or stuck, crates/stratum-hub/src/resident.rs:735
    Dead --> Starting: next request, child had stayed up 30 s or more, crates/stratum-hub/src/resident.rs:551-556
    Dead --> BackOff: next request, child died within 30 s of coming up, crates/stratum-hub/src/resident.rs:557-560
    BackOff --> Starting: next request after the retry time, crates/stratum-hub/src/resident.rs:510-524
    Running --> Closed: hub shutdown, crates/stratum-hub/src/resident.rs:439-455
    Closed --> [*]
```

**What it shows.** There is no restart loop. A dead child is noticed, reaped and restarted only when a request next asks for it, and a start runs in a task of its own so a client that gives up cannot orphan the child (`crates/stratum-hub/src/resident.rs:494-525`). Back-off is 0.5 s doubling to 30 s (`crates/stratum-hub/src/resident.rs:330-336`). It is counted from the moment the child died, and a run of `restart_stable_secs` (default 30 s) resets it (`crates/stratum-hub/src/resident.rs:541-561`, `crates/stratum-hub/src/config.rs:109`). A request that arrives in back-off is answered `server unavailable` at once (`crates/stratum-hub/src/resident.rs:510-512`). A child is declared stuck, and stopped, only after three request timeouts in a row and then a failed ping of the hub's own, so a slow tool call never restarts a shared child that is alive (`crates/stratum-hub/src/resident.rs:462-485`). A child line longer than `max_line_bytes` ends the child (`crates/stratum-hub/src/resident.rs:793-797`).

**Why it is this way.** A child a caller can crash with one request must not be restarted at full speed, and a long stable run must forgive earlier failures (`crates/stratum-hub/src/resident.rs:537-540`). `/healthz` reports `running`, `restarts` and a fixed-word `last_error` for each resident, never any text from the child (`crates/stratum-hub/src/resident.rs:51-86`, `crates/stratum-hub/src/resident.rs:422-435`).

**Invariant:** no child is started after shutdown begins, and one that was coming up is stopped (`crates/stratum-hub/src/resident.rs:507-509`, `crates/stratum-hub/src/resident.rs:569-574`).

## NODE-10.4 A per_connection session

```mermaid
sequenceDiagram
    participant WS as Workspace agent
    participant BR as ws-bridge stdio
    participant LS as Hub listener
    participant SS as Hub session
    participant CH as Child server
    WS->>BR: MCP over stdio (deploy/workhorse/profile.toml:58-60)
    BR->>LS: connect to name.sock (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:169-170)
    LS->>LS: try to take one of max_connections places (crates/stratum-hub/src/per_connection.rs:161)
    alt at the cap
        LS-->>BR: closed at once, refused count raised (crates/stratum-hub/src/per_connection.rs:166-170)
    else a place is free
        LS->>SS: spawn the session task (crates/stratum-hub/src/per_connection.rs:162-165)
        SS->>CH: start with cleared environment and the server's user (crates/stratum-hub/src/per_connection.rs:187)
        BR->>CH: bytes from socket to child stdin, no framing (crates/stratum-hub/src/per_connection.rs:200-203)
        CH-->>BR: bytes from child stdout to socket (crates/stratum-hub/src/per_connection.rs:204)
        Note over SS,CH: ends on the first of client end of input, child exit, idle timeout, hub shutdown (crates/stratum-hub/src/per_connection.rs:206-222)
        SS->>BR: shut the write side (crates/stratum-hub/src/per_connection.rs:224)
        SS->>CH: stop ladder, end of input then TERM then KILL (crates/stratum-hub/src/per_connection.rs:228)
    end
```

**What it shows.** The hub does not read the bytes of a per_connection session. It copies them both ways and starts a child for each accepted connection (`crates/stratum-hub/src/per_connection.rs:68-86`). A client that half-closes, as `socat` and `nc -N` do, still gets what the child writes for up to 10 s (`crates/stratum-hub/src/per_connection.rs:24`, `crates/stratum-hub/src/per_connection.rs:207-212`). If the child exits first, the last output gets one stop grace to reach the client (`crates/stratum-hub/src/per_connection.rs:214-217`). `idle_timeout_secs` ends a session with no traffic in either direction (`crates/stratum-hub/src/per_connection.rs:52-65`). A child that cannot start closes the connection with no reply (`crates/stratum-hub/src/per_connection.rs:187-193`). The count of active, served and refused sessions is in `/healthz` (`crates/stratum-hub/src/per_connection.rs:122-131`).

**Why it is this way.** A stateful server must not share a process between sessions, so process and session are made the same thing, and the `max_connections` cap, default 8, bounds the processes (`crates/stratum-hub/src/config.rs:328`, `crates/stratum-hub/src/config.rs:509`). The first user is the operator's governed memory server run unmodified (`docs/crates/stratum-hub.md:14`).

**Invariant:** a connection over the cap is closed before anything is started for it (`crates/stratum-hub/src/per_connection.rs:141-142`, `crates/stratum-hub/src/per_connection.rs:166-169`).

**Invariant:** the child's stdin is closed the moment the client stops sending, because the stdin handle lives inside the upstream half (`crates/stratum-hub/src/per_connection.rs:198-203`).

**Tension (resident filtering vs per_connection):** a resident server sits behind a method allowlist, id remapping and size limits, but a per_connection socket is a plain pipe that applies none of them, so whatever the child accepts, a caller on the socket can send (`crates/stratum-hub/src/http.rs:300-304`, `crates/stratum-hub/src/per_connection.rs:200-205`).

**Tension (probe vs per_connection):** the projector decides whether a service answers by connecting and holding the connection for 300 ms (`crates/stratum-skills/src/reach.rs:33-34`, `crates/stratum-skills/src/reach.rs:54-88`). On a per_connection socket that connection is a session, so each attach that probes `shared-memory.sock` starts and stops one real child, here a `docker exec` (`crates/stratum-hub/src/per_connection.rs:161-165`, `crates/stratum-hub/src/per_connection.rs:187`).

## NODE-10.5 One child, from launch to stop

```mermaid
flowchart TB
    E1["environment: PATH and LANG from the daemon, HOME from<br/>working_dir or the state dir or slash, never the daemon HOME<br/>crates/stratum-hub/src/proc.rs:97-110"]
    E2["then the env table, then env_file read by the hub as root<br/>crates/stratum-hub/src/proc.rs:111-114"]
    I1["user and group from passwd and group files,<br/>refused without CAP_SETUID and CAP_SETGID<br/>crates/stratum-hub/src/proc.rs:233-253"]
    H1["home under STATE_DIRECTORY, mode 0700, given to the user<br/>crates/stratum-hub/src/proc.rs:257-292"]
    C1["Command: env_clear, own process group,<br/>uid and gid applied after fork, all three pipes<br/>crates/stratum-hub/src/proc.rs:303-318"]
    S1["stderr read by a bounded task, content discarded,<br/>only line and byte counts logged<br/>crates/stratum-hub/src/proc.rs:352-400"]
    T1["stop begins: end of input on the child stdin first<br/>crates/stratum-hub/src/resident.rs:727-732"]
    T2["after the grace, SIGTERM to the process group<br/>crates/stratum-hub/src/proc.rs:424-425"]
    T3["after another grace, SIGKILL to the group<br/>crates/stratum-hub/src/proc.rs:426-427"]
    T4["always SIGKILL the group last, so a grandchild does not survive<br/>crates/stratum-hub/src/proc.rs:433"]
    E1 --> E2 --> I1 --> H1 --> C1 --> S1
    S1 -->|running| T1
    T1 --> T2 --> T3 --> T4
```

**What it shows.** A child starts with nothing inherited: the environment is built in three layers, a fixed allowlist, the server's `env` table, then its `env_file`, each overriding the one before, and the daemon's own `HOME` is never passed on (`crates/stratum-hub/src/proc.rs:89-96`). The hub reads the `env_file` itself, as root, before the child exists, and re-checks it at every start (`crates/stratum-hub/src/proc.rs:112-114`). The uid and gid are applied by the standard library after the fork, so the command starts without privilege and without a capability (`crates/stratum-hub/src/proc.rs:316-318`). Supplementary groups are cleared, there is no `groups` key, and one extra group such as `docker` is named as `group` (`docs/crates/stratum-hub.md:64`). Both server kinds stop a child the same way, and closing stdin first is the only request that reaches a process outside the group, such as the far side of `docker exec -i` (`crates/stratum-hub/src/proc.rs:415-422`, `crates/stratum-hub/src/per_connection.rs:225-228`).

**Why it is this way.** The shipped unit runs the hub as root so it can give sockets to the workspace user, read root-owned env files and drop privilege; the capability bounding set is `CAP_CHOWN CAP_SETUID CAP_SETGID` and the child keeps none (`deploy/host/stratum-hub.service:10-24`, `deploy/host/stratum-hub.service:43-44`). The standard library ignores a refused clearing of supplementary groups for want of `CAP_SETGID`, which would leave the child in the hub's groups, so the hub refuses to start without both capabilities (`crates/stratum-hub/src/proc.rs:212-226`). A child's stderr often holds tool arguments or credentials, so the default throws it away; `stderr = "journal"` opts a server in (`crates/stratum-hub/src/proc.rs:343-351`).

**Invariant:** a child with no `user` runs as the hub's user, which under the shipped unit is root, and the example file tells the operator to give every server an unprivileged user (`deploy/examples/hub.example.toml:60-66`).

**Invariant:** every child leads its own process group and the group is sent `SIGKILL` at the end of every stop (`crates/stratum-hub/src/proc.rs:312`, `crates/stratum-hub/src/proc.rs:433`).

**Debt:** `read_env_file` is a blocking read inside the async start of both server kinds. The crate documentation records this as a hardening note, and the file is bounded to 1 MiB (`crates/stratum-hub/src/proc.rs:113`, `crates/stratum-hub/src/config.rs:666-672`, `docs/crates/stratum-hub.md:106`).

**Drift:** the crate documentation says the user-switching path "has not been run end to end as a different uid" and that the unit "is not yet exercised" (`docs/crates/stratum-hub.md:64`, `docs/crates/stratum-hub.md:117`). The host record shows both children running as uid 65534 and, in its second run, the hub under the shipped unit with nine unprivileged children (`docs/evidence/step-4b/hub-host-run.md:11`, `docs/evidence/step-4b/hub-host-run.md:22-38`).

## NODE-10.6 Trust boundary, from the workspace to the secret

```mermaid
flowchart TB
    subgraph ws["workspace container, untrusted"]
        A["agent tools: user 65532, no capabilities,<br/>no new privileges, network_mode none<br/>crates/stratum-runner/src/profile.rs:507-511"]
        B["ws-bridge: loopback name and port, or stdio,<br/>copied to a Unix socket<br/>crates/stratum-egress/src/bin/stratum_ws_bridge.rs:93-135"]
    end
    subgraph door["the only way out, one bind-mounted directory"]
        M["socket_dir mounted at /run/sidecars, read-write<br/>crates/stratum-runner/src/profile.rs:592-598"]
        K["sockets made in a 0700 staging dir, mode set then owner given,<br/>then renamed in: only socket_owner and root connect<br/>crates/stratum-hub/src/socket.rs:178-199"]
    end
    subgraph hubp["hub, root with CAP_CHOWN, CAP_SETUID, CAP_SETGID"]
        P["the request path selects a configured name, nothing else<br/>crates/stratum-hub/src/http.rs:174-178"]
        C["hub.toml holds commands, arguments, env: host only<br/>crates/stratum-hub/src/config.rs:359-395"]
        F["env_file: regular file, root or hub owner, no group or other bits<br/>crates/stratum-hub/src/config.rs:643-665"]
    end
    subgraph kid["child process"]
        X["unprivileged user, cleared environment plus its secrets,<br/>own process group, stderr discarded<br/>crates/stratum-hub/src/proc.rs:303-318"]
    end
    U["upstream services, the docker socket, the memory database<br/>docs/crates/stratum-hub.md:62"]
    A --> B --> M --> K --> P --> C --> F --> X --> U
```

**What it shows.** The workspace holds no secret and no route. It has a socket directory, a bridge binary and the right to connect to sockets given to its uid (`crates/stratum-runner/src/profile.rs:507-511`, `docs/crates/stratum-hub.md:31`). What it can send is bounded by a path that selects a name, a body of at most 1 MiB, nine methods on a resident server, and a session cap on a per_connection one. The hub is the only party that reads the `env_file`, and it reads it before dropping to the child's user (`crates/stratum-hub/src/proc.rs:112-114`). The child holds its secrets in its environment and runs without privilege (`crates/stratum-hub/src/proc.rs:316-318`).

**Why it is this way.** Socket ownership is the only authentication: the hub does not authenticate callers beyond a socket's owner and mode (`docs/crates/stratum-hub.md:92`). The socket is made inside a private staging directory so there is no moment when it exists with the wrong owner or mode, and the mode is set before the owner because a hub without `CAP_FOWNER` cannot change the mode of a socket it has given away (`crates/stratum-hub/src/socket.rs:178-182`, `docs/evidence/step-4b/hub-host-run.md:26`). A second hub on the same directory is refused by an exclusive `flock`, not by connecting, because root without `CAP_DAC_OVERRIDE` cannot connect to a socket given to another user (`crates/stratum-hub/src/socket.rs:86-93`, `crates/stratum-hub/src/socket.rs:123-125`).

**Invariant:** `socket_dir` must be a real directory, never a symlink, owned by root or the hub's user and not writable by group or others, and an existing path that is not a socket is never replaced (`crates/stratum-hub/src/socket.rs:214-229`, `crates/stratum-hub/src/socket.rs:254-263`).

**Invariant:** an `env_file` readable by group or others stops the load of the configuration, so a bad file fails `--check` and each start (`crates/stratum-hub/src/config.rs:552-553`, `crates/stratum-hub/src/config.rs:651-658`).

**Drift:** the crate documentation says a socket that something still answers on stops the start (`docs/crates/stratum-hub.md:85`). The code never connects to a socket to find out: it holds an exclusive `flock` and treats every socket found under it as stale, and a second hub is refused at the lock (`crates/stratum-hub/src/socket.rs:86-93`, `crates/stratum-hub/src/socket.rs:252-253`).

**Tension (node-shared hub vs member isolation):** D15 says the alpha.9 hub is node-shared and meant for a single-operator node, and that no member profile grants shared memory on a multi-member node (`docs/design/ADR.md:69`, `docs/design/ADR.md:85`). The runner mounts the same sidecar directory into every member's workspace, whereas project mounts are keyed by owner (`crates/stratum-runner/src/workspaces.rs:549`, `crates/stratum-runner/src/workspaces.rs:559`). The hub has no caller identity, so every client of a socket is equal (`docs/crates/stratum-hub.md:109`). Nothing in the code refuses a second member's workspace the hub's sockets.

**Tension (host root through the child):** a server left as root with the Docker socket reachable, or given the `docker` group, is host root, and the workspace can send it tool arguments (`docs/crates/stratum-hub.md:62`, `deploy/examples/hub.example.toml:80-89`). The hub checks only that an unprivileged `user` is possible, not that one is named (`crates/stratum-hub/src/config.rs:555-565`).

**Open:** the socket owner is a host uid, while the workspace runs as 65532 inside its container (`crates/stratum-runner/src/profile.rs:39`, `deploy/examples/hub.example.toml:17-21`). How that container uid becomes the configured host uid is a host setting that the code does not state, and the sidecar mount is read-write where the gateway mount is read-only with a stated reason (`crates/stratum-runner/src/profile.rs:592-598`).

## NODE-10.7 The route to the governed shared memory

```mermaid
flowchart TB
    AG["agent calls memory_store, memory_search, memory_retrieve<br/>deploy/workhorse/profile.toml:54-63"]
    BR["ws-bridge stdio to run/sidecars/shared-memory.sock<br/>deploy/workhorse/profile.toml:58-60"]
    SK["per_connection socket, no port suffix,<br/>so the TCP bridge skips it<br/>crates/stratum-egress/src/bin/stratum_ws_bridge.rs:80-81"]
    HB["hub starts one governed server per connection,<br/>bytes passed unfiltered<br/>crates/stratum-hub/src/per_connection.rs:187"]
    GS["operator's governed memory server, unmodified,<br/>holds the database password and embedding endpoint<br/>docs/design/ADR.md:86"]
    DB["operator's shared memory corpus"]
    SM["stratum-memory, shared table: store and delete refused<br/>before any SQL, success false<br/>crates/stratum-memory/src/guard.rs:94-102"]
    AG --> BR --> SK --> HB --> GS --> DB
    SM -. reads only .-> DB
```

**What it shows.** The shared memory has one writer, the operator's own governed server. The hub starts it once per connection through a command such as `docker exec -i` and joins it to the socket (`deploy/examples/hub.example.toml:73-89`). The workspace holds no database password and has no route to the database, and the host record passed the case for a key written through the hub being found by semantic search from the governed server's other clients (`docs/design/ADR.md:86`, `docs/expectations/step-4b-profile.md:130`, `docs/expectations/step-4b-profile.md:133`). The profile feature is left out whole while `shared-memory.sock` does not answer (`deploy/workhorse/profile.toml:54-56`). `stratum-memory` reaches the same table only for reads: in `agentbox` mode a `memory_store` or `memory_delete` is refused before any argument is read (`crates/stratum-memory/src/guard.rs:94-102`, `crates/stratum-memory/src/main.rs:706-708`, `docs/crates/stratum-memory.md:14`).

**Why it is this way.** D16's inventory of the governed server found 39 behaviours, 37 missing or partial in the Rust server and 31 that mattered, among them storing a row with no vector and deleting by key whatever wrote it, so a second writer would be silent damage (`docs/design/ADR.md:83`). Relaying Postgres into the workspace would put the password and every table in reach of any workspace process (`docs/design/ADR.md:95`). The hub therefore adds no memory logic: it is a conduit that gives each session a private process.

**Invariant:** `stratum-memory` writes the shared table only if `--unsafe-shared-writes` or `--own-database` is passed; with neither, the default is refusal (`crates/stratum-memory/src/guard.rs:41-50`, `crates/stratum-memory/src/guard.rs:82-88`).

**Tension (one writer vs flags that add another):** D16 says a Rust replacement is admitted only when a conformance suite passes, and until then there is no second writer (`docs/design/ADR.md:90`), yet `--own-database` turns writes on for a shared-layout table on the operator's statement alone, and no check in `stratum-memory` or the hub tests that nothing else writes it (`crates/stratum-memory/src/guard.rs:46-49`, `crates/stratum-memory/src/main.rs:259-266`).

**Open:** governance of what a session may store lives wholly in the child. The per_connection pipe applies no method filter and the socket has no caller identity, so which namespaces a workspace may write is whatever the governed server enforces for an anonymous caller (`crates/stratum-hub/src/per_connection.rs:200-205`, `docs/crates/stratum-hub.md:109`). The expectation that a write to a protected namespace is refused is listed as a host case with no passing record beside it (`docs/expectations/step-4b-profile.md:131`).
