---
id: NODE-13
title: The per-member memory server, one database per member behind a Unix socket
area: stratum
governing: [../stratum/docs/crates/stratum-memory.md, ../stratum/docs/design/ADR.md]
adrs: [D09, D16]
sources:
  - ../stratum/crates/stratum-memory/src/main.rs
  - ../stratum/crates/stratum-memory/src/guard.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_ws_bridge.rs
  - ../stratum/crates/stratum-controller/src/memory/sidecar.rs
  - ../stratum/deploy/stratum-memory-provision.sh
  - ../stratum/deploy/compose.memory.yml
  - ../stratum/deploy/tenant-compose.defaults.yml
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/workhorse/mcp.json
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/docs/crates/stratum-memory.md
  - ../stratum/docs/workspace-defaults.md
  - ../stratum/docs/memory-grants.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/evidence/step-4c/alpha17-host-run.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/workspace/06-memory.md` (WS-06)."
---

## For developers

`stratum-memory` is one process per member: an MCP server that listens on a Unix socket and stores notes in that member's own RuVector Postgres database (`docs/crates/stratum-memory.md:3`). The workspace container has no network, so it reaches the server only through a bind-mounted directory holding `memory.sock`, which the runner mounts from a per-owner path (`crates/stratum-runner/src/workspaces.rs:528-531`, `crates/stratum-runner/src/profile.rs:561-568`). Inside the workspace a bridge copies bytes between the harness's stdio and that socket (`crates/stratum-egress/src/bin/stratum_ws_bridge.rs:169-185`). The server speaks newline-delimited JSON-RPC and offers six tools (`docs/crates/stratum-memory.md:7`).

The server has two table layouts, picked at start (`crates/stratum-memory/src/main.rs:426-479`). The `stratum` layout is its own table with full-text search and no vector column, so it never embeds (`docs/crates/stratum-memory.md:13`). The `agentbox` layout is the table a governed corpus uses, and under decision D16 this server does not write it unless told the database is its own (`docs/design/ADR.md:81`, `docs/design/ADR.md:87`). A second, read-only socket for the node's controller is optional and is covered here only as far as the memory server's side of it; the grant flow belongs to FLOW-11.

Read this topic to learn: what the server is made of; one tool call from the workspace to Postgres; how a member's database and role are provisioned; what each party may reach and which secret it holds; the states the server passes through at start and the write policy they fix; and where the D16 refusal sits. Not covered: the hub's governed writer for the operator's shared corpus (see NODE-10, `11-mcp-hub.md`) and the grant protocol between nodes (FLOW-11).

## For the business

Each member gets a private notebook for their agent. Notes the agent saves survive restarts, and no other member's agent can read them, because each member has their own database, their own database login and their own socket. The member's workspace has no route to the database and never holds its password.

For an operator there are three things to know. A new member needs a provisioning step on the node before the notebook exists, and the node does not do it for them (see the open item below). Search is by words, not by meaning, unless the operator has pointed the server at a local embedding service and the database is in the other layout. The operator's own long-term memory, if they have one, is not written by this server at all: it is reached through the hub, which is the one governed writer, and this server refuses to change it.

## NODE-13.1 What the memory server is made of

```mermaid
flowchart TB
    ARGS["flags and environment: socket, database, user,<br/>password file, schema, embed URL, own-database<br/>crates/stratum-memory/src/main.rs:91-173"]
    PW["password read from a 0600 file, no password in the process arguments<br/>crates/stratum-memory/src/main.rs:233-235"]
    DB["one tokio-postgres Client, NoTls, shared by every connection<br/>crates/stratum-memory/src/main.rs:243-248"]
    SCH["init_schema: detect layout, create the stratum table if absent<br/>crates/stratum-memory/src/main.rs:426-479"]
    ST["MemoryState: schema mode, write policy, protected list, embed URL<br/>crates/stratum-memory/src/main.rs:184-194"]
    subgraph surfaces["two listeners, the socket is the caller's role"]
        MS["member socket, mode 666 by default<br/>crates/stratum-memory/src/main.rs:318-327"]
        GS["grant socket, mode 600, optional<br/>crates/stratum-memory/src/main.rs:328-330"]
    end
    CONN["serve_connection: one task per connection, one JSON line in, one out<br/>crates/stratum-memory/src/main.rs:482-517"]
    RPC["handle_rpc: initialize, ping, tools/list, tools/call<br/>crates/stratum-memory/src/main.rs:530-578"]
    POL["policy gate: admit before any argument is read<br/>crates/stratum-memory/src/guard.rs:94-102"]
    TOOLS["six tools on the member surface, two on the grant surface<br/>crates/stratum-memory/src/main.rs:687-718"]
    EMB["optional embedding call, plain http only, no timeout<br/>crates/stratum-memory/src/main.rs:1152-1175"]
    ARGS --> PW --> DB --> SCH --> ST
    ST --> MS --> CONN
    ST --> GS --> CONN
    CONN --> RPC --> POL --> TOOLS
    TOOLS --> EMB
```

**What it shows.** The process reads its flags, connects once to Postgres, settles its table layout and write policy, and only then binds sockets (`crates/stratum-memory/src/main.rs:250-300`). Every accepted connection carries a `Surface` value, `Member` or `Grant`, chosen by the listener it arrived on and used for the whole connection (`crates/stratum-memory/src/main.rs:177-182`, `crates/stratum-memory/src/main.rs:326-329`). A member call goes to `call_tool` and a grant call to `call_grant_tool` (`crates/stratum-memory/src/main.rs:566-567`). The embedding call is a hand-written HTTP/1.1 client for an OpenAI-style endpoint such as a local Xinference (`crates/stratum-memory/src/main.rs:1150-1153`). It is reached only from the `agentbox` layout (`crates/stratum-memory/src/main.rs:925-935`, `crates/stratum-memory/src/main.rs:762-763`).

**Why it is this way.** One process per member, each with its own database role, was chosen over a shared sidecar once the host's measured memory removed the shared fallback (`docs/design/ADR.md:18`). A socket carries no caller identity, so the role of a caller is fixed by which socket it reached and by what that socket offers (`docs/crates/stratum-memory.md:39`).

**Invariant:** the policy gate runs before any argument is parsed or any SQL is built, so a refused write cannot leak through argument handling (`crates/stratum-memory/src/main.rs:706-708`, `crates/stratum-memory/src/guard.rs:94-101`).

**Invariant:** every result carries `success`, `true` on success and `false` on any error, so a hook that treats a store as failed only on `success === false` sees every failure (`crates/stratum-memory/src/guard.rs:340-358`, `docs/crates/stratum-memory.md:64`).

**Debt:** the Postgres connection is spawned once and its end is only logged. The process keeps accepting connections after the database connection has gone, and every later query then fails, with no reconnect (`crates/stratum-memory/src/main.rs:243-248`).

**Debt:** a request line is read with `lines()` and no length bound, and each accepted connection gets its own task without a cap. A process in the workspace can grow the host-side server's memory, which the workspace's own memory limit does not cover (`crates/stratum-memory/src/main.rs:488-489`, `crates/stratum-memory/src/main.rs:417-424`).

**Debt:** an error from `accept` on either listener ends the whole server, because the loop uses `?` on it (`crates/stratum-memory/src/main.rs:325-329`).

## NODE-13.2 One tool call from the workspace to Postgres

```mermaid
sequenceDiagram
    participant AG as Agent harness
    participant BR as ws-bridge stdio
    participant SV as stratum-memory
    participant GD as Policy gate
    participant PG as Member database
    participant EM as Embedding endpoint
    AG->>BR: JSON line on stdin (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:169-185)
    BR->>SV: bytes copied to /run/memory/memory.sock (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:170-178)
    SV->>SV: parse the line, a bad line gets -32700, a line with no id is dropped (crates/stratum-memory/src/main.rs:494-512)
    SV->>SV: tools/call on the Member surface (crates/stratum-memory/src/main.rs:566)
    SV->>GD: admit(schema mode, write policy, tool) (crates/stratum-memory/src/main.rs:708)
    alt write tool, shared layout, writes not enabled
        GD-->>SV: Refusal, no argument read, no SQL run
        SV-->>AG: isError true, refused true, success false (crates/stratum-memory/src/guard.rs:348-353)
    else admitted
        alt stratum layout, memory_search
            SV->>PG: full-text query plus ILIKE on key and value (crates/stratum-memory/src/main.rs:883-905)
            PG-->>SV: rows with ts_rank score
        else agentbox layout, memory_search
            SV->>EM: POST the query text, model bge-small-en-v1.5 by default (crates/stratum-memory/src/main.rs:1152-1175)
            EM-->>SV: vector, or any failure falls back to keyword (crates/stratum-memory/src/main.rs:1140-1148)
            SV->>PG: vector-hnsw query, or keyword-fallback query (crates/stratum-memory/src/main.rs:925-980)
        end
        SV-->>AG: result as structuredContent and as JSON text (crates/stratum-memory/src/guard.rs:363-371)
    end
```

**What it shows.** The common path on a member's own database is short: a call enters, passes the gate, and becomes one SQL statement on the member's connection. The six tools are `memory_store`, `memory_search`, `memory_retrieve`, `memory_list`, `memory_delete` and `memory_health` (`crates/stratum-memory/src/main.rs:708-717`). In the `stratum` layout a store is an upsert on `(namespace, key)` that sets `updated_at` (`crates/stratum-memory/src/main.rs:740-754`). A search falls back from the vector form to keyword matching when the embedding call fails, but a store in the `agentbox` layout does the opposite and refuses to write if a configured embedder fails (`crates/stratum-memory/src/guard.rs:488-500`). On the member's own database none of the embedding path runs. The host run searched a paraphrase and got nothing back in `fulltext` mode, which the record calls expected with no embedder (`docs/evidence/step-4c/alpha17-host-run.md:19`).

**Why it is this way.** A refused call must never reach argument parsing or a query, so the gate comes first and the refusal is a structured body with `isError` set (`docs/crates/stratum-memory.md:18`). A search failing soft and a store failing hard is the governed server's own rule: an unembedded row is invisible to semantic search, so it is better refused than written (`docs/crates/stratum-memory.md:68`).

**Invariant:** a store in the `agentbox` layout with a configured embedder that fails writes nothing (`crates/stratum-memory/src/guard.rs:493-499`).

**Tension:** `memory_health` reports `embeddings: active` whenever an embed URL is set, even in the `stratum` layout, where no tool embeds anything, so the word describes configuration and not behaviour (`crates/stratum-memory/src/main.rs:1075-1079`, `docs/crates/stratum-memory.md:13`).

**Debt:** the embedding client connects with `TcpStream::connect` and reads to the end of the stream with no timeout, so a stalled endpoint holds the search or store that called it (`crates/stratum-memory/src/main.rs:1171-1176`).

## NODE-13.3 Provisioning a member's database and role

```mermaid
flowchart TB
    IN["inputs: Postgres container, owner as 64 lowercase hex, secrets directory<br/>deploy/stratum-memory-provision.sh:10-12"]
    VAL["owner must match 64 lowercase hex, else exit 1<br/>deploy/stratum-memory-provision.sh:14-17"]
    NAME["role and database both named stratum_t_ plus the first 16 hex digits<br/>deploy/stratum-memory-provision.sh:19-21"]
    DIR["secrets directory created, mode 700<br/>deploy/stratum-memory-provision.sh:23-24"]
    PWF["password file owner.pgpass: 32 random bytes as hex, mode 600, written once<br/>deploy/stratum-memory-provision.sh:25-31"]
    ROLE["role created LOGIN, no superuser, no createdb, no createrole, or password reset<br/>deploy/stratum-memory-provision.sh:33-43"]
    CDB["database created owned by the role, if absent<br/>deploy/stratum-memory-provision.sh:45-48"]
    GR["revoke all from PUBLIC, grant all to the role, create extension ruvector<br/>deploy/stratum-memory-provision.sh:50-53"]
    OUT["prints db, role and password file path<br/>deploy/stratum-memory-provision.sh:55"]
    subgraph pg["Postgres on an internal-only network"]
        IMG["ruvector-postgres image pinned by digest, admin password required<br/>deploy/compose.memory.yml:7-13"]
        NET["memory-net internal, no published port<br/>deploy/compose.memory.yml:27-29"]
    end
    LATER["later, by the operator: stratum-memory started with the database, role and password file<br/>crates/stratum-memory/src/main.rs:117-127"]
    IN --> VAL --> NAME --> DIR --> PWF --> ROLE --> CDB --> GR --> OUT
    IMG --> NET
    ROLE -.-> IMG
    OUT --> LATER
```

**What it shows.** The script is a set of `docker exec psql` calls as the admin role against the memory Postgres container (`deploy/stratum-memory-provision.sh:33`, `deploy/stratum-memory-provision.sh:45-53`). It can be run again: an existing password file is kept, an existing role gets its password set to the file's value, and an existing database is left alone (`deploy/stratum-memory-provision.sh:26`, `deploy/stratum-memory-provision.sh:36-40`, `deploy/stratum-memory-provision.sh:45`). The compose file defines only the database service, on a network marked internal, with the admin password taken from the environment and refused if empty (`deploy/compose.memory.yml:10-17`, `deploy/compose.memory.yml:27-29`). The host run found two members' sidecars on different databases, each with a role of the same name (`docs/evidence/step-4c/alpha17-host-run.md:27`).

**Why it is this way.** Giving each member a database and a login of their own removes any shared credential and any cross-member query (`docs/workspace-defaults.md:193-196`). The role name comes from the owner key, so the owner's hex is checked against a fixed pattern before it reaches either the file name or the SQL (`deploy/stratum-memory-provision.sh:14-17`).

**Invariant:** the owner string is checked to be exactly 64 lowercase hex digits before any command runs, so the role, database and file names carry nothing else (`deploy/stratum-memory-provision.sh:14-17`).

**Invariant:** the password file is made under `umask 077` and set to mode 600, and the secrets directory to 700 (`deploy/stratum-memory-provision.sh:23-30`).

**Invariant:** the database's public privileges are revoked and the member's role is created without superuser, database-creation or role-creation rights (`deploy/stratum-memory-provision.sh:37`, `deploy/stratum-memory-provision.sh:51`).

**Debt:** `CREATE EXTENSION IF NOT EXISTS ruvector` is part of one command ended with `|| true`, so a missing extension, or a failed revoke or grant in the same command, does not stop the script (`deploy/stratum-memory-provision.sh:50-53`).

**Open:** the compose file's header says access is through the tenant's `stratum-memory` socket, but the file defines only the database (`deploy/compose.memory.yml:1-4`, `deploy/compose.memory.yml:6-22`). The tenant overrides pass the memory socket directory to the runner and define no memory service (`deploy/tenant-compose.defaults.yml:80`), and the Dockerfile has a `memory` image target (`deploy/Dockerfile:333-337`). No unit or compose service that starts one `stratum-memory` per member was found in `deploy/`. Where the process runs is left to the operator.

## NODE-13.4 Who may reach what, and who holds which secret

```mermaid
flowchart TB
    subgraph ws["Workspace container, network mode none"]
        WK["harness plus ws-bridge stdio<br/>deploy/workhorse/mcp.json:4-11"]
        MD["/run/memory, this member's directory only<br/>crates/stratum-runner/src/profile.rs:561-568"]
    end
    subgraph host["Node host, per member"]
        SOCK["memory.sock, mode 666, in an owner-scoped directory<br/>crates/stratum-memory/src/main.rs:96-97"]
        SRV["stratum-memory process, holds the Postgres password file path<br/>crates/stratum-memory/src/main.rs:125-127"]
        GSOCK["grant socket, mode 600, a different directory tree<br/>crates/stratum-memory/src/main.rs:282-287"]
    end
    subgraph ctl["Controller container"]
        GC["grant client, reads two tools only, one line each way<br/>crates/stratum-controller/src/memory/sidecar.rs:221-231"]
    end
    subgraph db["Internal Postgres network"]
        PGS["member's database and role<br/>deploy/stratum-memory-provision.sh:19-21"]
        EMB["optional local embedding service, http only<br/>crates/stratum-memory/src/main.rs:1154-1155"]
    end
    WK --> MD --> SOCK --> SRV
    GC --> GSOCK --> SRV
    SRV --> PGS
    SRV -.-> EMB
```

**What it shows.** The workspace sees one directory, `/run/memory`, taken from `<memory dir>/<owner hex>/` for its own owner, so another member's socket is not in its mount (`crates/stratum-runner/src/workspaces.rs:528-531`, `crates/stratum-runner/src/workspaces.rs:750-752`). If the node has no directory for a member the runner refuses the workspace with a message that says so (`crates/stratum-runner/src/workspaces.rs:498-502`). The server is given the database login as the path of a 0600 file, and the host run found no database password variable in the worker and no interface in it but loopback (`crates/stratum-memory/src/main.rs:125-127`, `docs/evidence/step-4c/alpha17-host-run.md:24`). The grant socket is made in a separate tree because the runner mounts the member socket's whole directory into the workspace, so a grant socket beside it would be reachable from there (`crates/stratum-memory/src/main.rs:372-382`). The controller side connects, writes one line and reads one line, and bounds the answer (`crates/stratum-controller/src/memory/sidecar.rs:219-235`).

**Why it is this way.** The runner mounts the parent directory, not the socket file, so that restarting the server, which unlinks and re-binds the socket, is invisible to a long-lived workspace (`docs/workspace-defaults.md:240-244`). The member socket defaults to mode 666 and relies on its directory being owner-scoped, so the mounted directory and not the socket mode is the access control (`crates/stratum-memory/src/main.rs:94-97`). The host run found the neighbouring directory not listable from the workspace (`docs/evidence/step-4c/alpha17-host-run.md:23`).

**Invariant:** a grant socket path equal to the member socket, or inside its directory, stops the server before any socket exists (`crates/stratum-memory/src/main.rs:277-290`).

**Invariant:** on the grant surface only `memory_search` and `memory_retrieve` are admitted, a namespace is required and `"*"` is refused, and a result row from any other namespace is dropped (`crates/stratum-memory/src/guard.rs:202-207`, `crates/stratum-memory/src/guard.rs:285-296`).

**Tension:** the member socket is open to every process in the workspace, and the server cannot tell the harness from any other process there. Isolation between members holds because the socket is in a directory mounted for one owner, and not because the server checks who is calling (`crates/stratum-memory/src/main.rs:326`, `docs/design/ADR.md:97`).

**Tension:** a socket is created and then given its mode, so between the two it has the mode the process umask gives it. The code and the guide both say to keep its directory owner-scoped (`crates/stratum-memory/src/main.rs:393-406`, `docs/crates/stratum-memory.md:45`).

**Debt:** `bind_socket` removes whatever file is at the path, not only a stale socket, before binding (`crates/stratum-memory/src/main.rs:401-403`).

## NODE-13.5 Start-up, and the write policy it fixes

```mermaid
stateDiagram-v2
    [*] --> ReadingPassword
    ReadingPassword --> Connecting : flags parsed
    Connecting --> DetectingSchema : connected, no stop handler yet
    DetectingSchema --> StratumLayout : stratum, or auto with no embedding column
    DetectingSchema --> SharedLayoutRefused : agentbox, no flag
    DetectingSchema --> SharedLayoutOwned : agentbox with own-database
    DetectingSchema --> SharedLayoutUnsafe : agentbox with unsafe-shared-writes
    StratumLayout --> CheckingGrant : writes on
    SharedLayoutRefused --> CheckingGrant : store and delete refused
    SharedLayoutOwned --> CheckingGrant : writes on, one writer stated
    SharedLayoutUnsafe --> CheckingGrant : writes on, warning logged
    CheckingGrant --> Binding : no grant socket, or grant socket permitted
    CheckingGrant --> [*] : grant refused on a shared corpus, or path inside the member directory
    Binding --> Serving : stop handlers installed, sockets bound and moded
    Serving --> Stopping : SIGTERM or SIGINT
    Stopping --> [*] : sockets removed
```

**What it shows.** The write policy is a pair of values fixed once at start and never changed: the layout (`SchemaMode`) and the opt-in (`SharedWrites`: `Refused`, `Unsafe`, `Owned`) (`crates/stratum-memory/src/guard.rs:22-27`, `crates/stratum-memory/src/guard.rs:41-51`). `writes_enabled` is true for the `stratum` layout and, in the `agentbox` layout, only for `Unsafe` or `Owned` (`crates/stratum-memory/src/guard.rs:82-88`). The grant socket is checked before either socket is bound, so a refused start leaves nothing listening (`crates/stratum-memory/src/main.rs:274-278`). The stop handlers are installed just before the first bind, so a stop after that is held for the accept loop and never kills the process half-way (`crates/stratum-memory/src/main.rs:292-295`, `crates/stratum-memory/src/main.rs:196-203`). A stop during the database connect ends the process at once, by design (`crates/stratum-memory/src/main.rs:292-293`). This is a start-up sequence read from `main`, not a stored state: the code has no state field, only these two policy values and the serving loop.

**Why it is this way.** A table's layout does not say who governs it, and a member's private database can carry the `agentbox` layout too, so the layout alone cannot decide whether writes are safe. The operator states ownership with `--own-database`, which cannot be combined with `--unsafe-shared-writes` (`docs/crates/stratum-memory.md:35`, `crates/stratum-memory/src/main.rs:160-164`).

**Invariant:** the grant socket is refused on the `agentbox` layout unless the database is stated to be the server's own, and `--unsafe-shared-writes` does not lift that (`crates/stratum-memory/src/guard.rs:247-257`).

**Invariant:** the empty protected-namespace override means the default list and never "nothing protected" (`crates/stratum-memory/src/guard.rs:377-390`).

**Drift:** `docs/workspace-defaults.md` says the shared layout with `--embed-url` enables "embedded writes" (`docs/workspace-defaults.md:216-222`). Since D16 a store on that layout is refused unless `--own-database` or `--unsafe-shared-writes` is given (`crates/stratum-memory/src/guard.rs:82-88`, `docs/design/ADR.md:87`).

## NODE-13.6 Where decision D16 puts the writers

```mermaid
flowchart TB
    subgraph tenant["Tenant memory, D16 item 1"]
        TM["member's own database, stratum layout<br/>crates/stratum-memory/src/main.rs:462-475"]
        TW["stratum-memory writes it, one writer<br/>crates/stratum-memory/src/guard.rs:82-84"]
    end
    subgraph shared["Shared memory, the operator's corpus"]
        SC["governed corpus, agentbox layout<br/>docs/design/ADR.md:83"]
        HUB["governed server started by the hub, one process per connection<br/>docs/design/ADR.md:86"]
        RO["stratum-memory on that layout, refuses store and delete<br/>crates/stratum-memory/src/main.rs:708"]
        OPT["opt-ins: own-database, or unsafe-shared-writes<br/>crates/stratum-memory/src/main.rs:259-267"]
    end
    NOTE["the hub's route is drawn in NODE-10, 11-mcp-hub.md<br/>docs/design/ADR.md:86"]
    TM --> TW
    SC --> HUB
    SC --> RO
    RO --> OPT
    HUB --> NOTE
```

**What it shows.** There are two memories kept distinct: tenant memory, which `stratum-memory` writes in its own layout, and shared memory, which belongs to an operator's governed server and which `stratum-memory` only reads (`docs/design/ADR.md:85`, `docs/design/ADR.md:87`). In the read-only case reads still apply the shared table's expiry rule and treat `"*"` as every namespace except the protected ones (`crates/stratum-memory/src/guard.rs:431-436`, `crates/stratum-memory/src/guard.rs:406-421`). The route through the hub is the subject of NODE-10 and is not drawn again here.

**Why it is this way.** An inventory found 39 behaviours of the governed server, of which this server lacked or half-had 37, and the lack allowed a store with no vector, an old vector kept against a new value, and a delete of every row for a namespace and key (`docs/design/ADR.md:83`). Extending this server to parity first would leave 31 gaps open for as long as two writers were live (`docs/design/ADR.md:95`).

**Invariant:** `memory_store` and `memory_delete` are the only tools the policy treats as writes (`crates/stratum-memory/src/guard.rs:77-79`).

**Open:** D16 is recorded as accepted only on the host run in the Step 4b contract, and the Step 4c host run used a fresh database in the `stratum` layout, not the shared one, so the refusal on a shared corpus was not seen there (`docs/design/ADR.md:81`, `docs/evidence/step-4c/alpha17-host-run.md:11`).

**Open:** the guide says the grant socket, the retrieve, list and keyword queries on a shared schema and every write path have not been run against Postgres, and that the grant socket has not been run with a controller connected (`docs/crates/stratum-memory.md:90`).

**Drift:** `docs/workspace-defaults.md` names the in-workspace shim `stratum-memory-mcp` (`docs/workspace-defaults.md:203`). The attach script and the workhorse registry use `stratum-ws-bridge` with `stdio --socket /run/memory/memory.sock` (`deploy/workspace/stratum-workspace-attach.sh:217`, `deploy/workhorse/mcp.json:4-10`).
