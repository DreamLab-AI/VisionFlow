---
id: NODE-14
title: The egress proxy, allowlisted HTTPS tunnels for workspaces and approved leases
area: stratum
governing: [../stratum/docs/workspace-defaults.md, ../stratum/docs/expectations/step-4f.md, ../stratum/docs/design/ADR.md]
adrs: [D05, D09]
sources:
  - ../stratum/crates/stratum-egress/src/lib.rs
  - ../stratum/crates/stratum-egress/src/policy.rs
  - ../stratum/crates/stratum-egress/src/proxy.rs
  - ../stratum/crates/stratum-egress/src/stop.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_egress_proxy.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_egress_jobs.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_ws_bridge.rs
  - ../stratum/crates/stratum-egress/src/jobs/mod.rs
  - ../stratum/crates/stratum-egress/src/jobs/poller.rs
  - ../stratum/crates/stratum-egress/src/jobs/registry.rs
  - ../stratum/crates/stratum-egress/src/jobs/sockets.rs
  - ../stratum/crates/stratum-egress/src/jobs/tunnel.rs
  - ../stratum/crates/stratum-egress/src/jobs/hello.rs
  - ../stratum/crates/stratum-egress/src/jobs/own.rs
  - ../stratum/crates/stratum-node-core/src/lan.rs
  - ../stratum/crates/stratum-node-core/src/app_egress.rs
  - ../stratum/crates/stratum-work-wire/src/egress.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/egress_dir.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-runner/src/cli.rs
  - ../stratum/crates/stratum-controller/src/egress.rs
  - ../stratum/crates/stratum-controller/src/api/egress.rs
  - ../stratum/crates/stratum-controller/src/work/launch.rs
  - ../stratum/crates/stratum-store/src/egress.rs
  - ../stratum/deploy/compose.egress.yml
  - ../stratum/deploy/tenant-compose.egress.yml
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/README.md
  - ../stratum/docs/workspace-defaults.md
  - ../stratum/docs/expectations/step-4f.md
  - ../stratum/docs/evidence/step-4c/alpha17-host-run.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/07-egress-and-secrets.md` (WK-07)."
---

## For developers

`stratum-egress` is two services that share one policy file. The **workspace proxy** (`stratum-egress-proxy`) is one process per node. It listens on one Unix socket, serves an HTTP `CONNECT` and tunnels it to a host that matches its allowlist, on a port in its port list, at a public address (`crates/stratum-egress/src/bin/stratum_egress_proxy.rs:19-36`, `crates/stratum-egress/src/proxy.rs:68-136`). A workspace has no network, so a loopback bridge inside the container forwards `HTTPS_PROXY` traffic to that socket (`crates/stratum-egress/src/bin/stratum_ws_bridge.rs:141-155`, `deploy/workspace/stratum-workspace-attach.sh:151-160`). The **job egress service** (`stratum-egress-jobs`) is a second binary of the same crate. It holds no policy of its own: it polls the controller once a second, receives a view of which destinations each lease may reach, binds one socket per lease and tunnels only to what that lease lists (`crates/stratum-egress/src/jobs/mod.rs:1-12`, `crates/stratum-egress/src/jobs/poller.rs:94-138`). Decision D05 puts a workspace's egress behind an allowlisting proxy, and D09 confines direct subscription routes by an egress allowlist (`docs/design/ADR.md:11`, `docs/design/ADR.md:18`). Both services judge addresses with the same function, `is_public_ip` (`crates/stratum-egress/src/policy.rs:124-130`, `crates/stratum-egress/src/jobs/tunnel.rs:129-136`). The job service adds a second address class for the LAN, and a TLS server-name check on external tunnels (`crates/stratum-egress/src/jobs/tunnel.rs:317-338`).

Read this topic to learn: how the pieces fit; what one workspace `CONNECT` goes through and in what order; the same for a job's `CONNECT`; which addresses each class reaches; the life of a job tunnel and what is recorded when it ends; how the runner puts the sockets into a container and why it mounts directories; and who may reach what. The approvals, consents and the audit of a lease's use are another topic (FLOW-13); this one draws only the view they produce.

## For the business

A member's workspace has no internet. When an agent or a tool inside it needs to reach a model provider, a package registry or a code host, it asks a small service on the node, which checks the destination against a list the operator controls and then passes the encrypted traffic through. The service never reads that traffic. It refuses names that are not on the list, ports that are not on the list, and any name that turns out to point at the node's own network or at a private address, so a workspace cannot use the proxy to reach the node's other services.

Scheduled jobs are stricter. A job has no route out unless the operator switched external access on, the administrator approved the application and the member consented. Then the job gets a private door that opens only on the exact destinations the member agreed to, with a cap on bytes and connections, and the operator's audit log records what was carried and what was refused, though never the content. Today the workspace proxy keeps no such record, and it is one list for every member of the node.

## NODE-14.1 What the egress crate is made of

```mermaid
flowchart TB
    subgraph wsb["inside a workspace, network_mode none"]
        TOOL["harness, git or curl with HTTPS_PROXY<br/>deploy/workspace/stratum-workspace-attach.sh:156-159"]
        BR["stratum-ws-bridge egress, loopback port 8118<br/>crates/stratum-egress/src/bin/stratum_ws_bridge.rs:141-155"]
    end
    subgraph wp["workspace proxy, one process per node"]
        SRV["serve_unix: bind, set mode, accept loop<br/>crates/stratum-egress/src/proxy.rs:25-66"]
        HND["handle_client: one task per connection<br/>crates/stratum-egress/src/proxy.rs:68-136"]
    end
    subgraph pol["policy.rs, used by both services"]
        ALW["Allowlist: host patterns and a port list<br/>crates/stratum-egress/src/policy.rs:60-97"]
        PUB["is_public_ip, a positive test<br/>crates/stratum-egress/src/policy.rs:124-130"]
    end
    subgraph jb["job egress service, the one process with a route out"]
        POL["poll once a second, apply the view<br/>crates/stratum-egress/src/jobs/poller.rs:94-138"]
        REG["Egress: leases, limits, counters, kill switches<br/>crates/stratum-egress/src/jobs/registry.rs:269-285"]
        SOK["Sockets: one egress.sock per lease<br/>crates/stratum-egress/src/jobs/sockets.rs:176-226"]
        TUN["serve_connection: one CONNECT<br/>crates/stratum-egress/src/jobs/tunnel.rs:231-340"]
        CLS["belongs: external or LAN class<br/>crates/stratum-egress/src/jobs/tunnel.rs:129-136"]
        LAN["lan_address_allowed with its own table<br/>crates/stratum-node-core/src/lan.rs:404-415"]
    end
    subgraph up["what feeds the job service"]
        VIEW["build_view: leases, destinations, byte caps, LAN ranges<br/>crates/stratum-controller/src/egress.rs:339-361"]
        RUN["runner: makes lease directory, mounts it read-only<br/>crates/stratum-runner/src/egress_dir.rs:134-158"]
    end
    TOOL --> BR --> SRV --> HND
    HND --> ALW
    HND --> PUB
    VIEW --> POL --> REG --> SOK --> TUN --> CLS
    CLS --> PUB
    CLS --> LAN
    RUN --> SOK
```

**What it shows.** The crate has one library and four binaries. The library holds the workspace proxy (`proxy.rs`, `policy.rs`), the stop handler both daemons install (`stop.rs`) and the `jobs` module (`crates/stratum-egress/src/lib.rs:1-14`). The binaries are the proxy, the job service, the in-container bridge and a sidecar relay that is DEP-03's, not this topic's. `is_public_ip` is the only code the two services share, and the job service shares it with the model gateway as well (`docs/expectations/step-4f.md:542`). Among the workspace's crates the job service depends on `stratum-node-core` and `stratum-work-wire` only, so it links no key, store or signer code (`docs/expectations/step-4f.md:462`).

**Why it is this way.** The workspace proxy came first, with one list for a node and no knowledge of members or leases. The job service was added when jobs needed per-lease, per-destination, metered egress, and it is built to hold nothing: every limit and every destination comes from the controller's view (`crates/stratum-egress/src/jobs/mod.rs:5-11`). The view is the intersection of the manifest, the administrator's approval, the node switch and the member's consent, worked out in one function (`crates/stratum-controller/src/egress.rs:1-16`).

**Invariant:** a node without the egress overlay has no process with a route out. The proxy and job service are separate images, and only the job service is on a network with a route out (`deploy/compose.egress.yml:1-11`, `deploy/compose.egress.yml:76-77`).

**Invariant:** the job service refuses everything until a view arrives, and applies only a view that parses completely, because a destination that is not an exact DNS name cannot be deserialised (`crates/stratum-egress/src/jobs/registry.rs:287-290`, `crates/stratum-node-core/src/app_egress.rs:236-247`, `crates/stratum-work-wire/src/egress.rs:176-178`).

**Tension:** the workspace proxy has one socket, one process and one allowlist for every member of the node. The socket is not per member. The runner passes a single node-wide path to every workspace, where it does give each owner their own memory and gateway sockets (`crates/stratum-runner/src/service.rs:257`, `crates/stratum-runner/src/workspaces.rs:528-535`, `crates/stratum-runner/src/workspaces.rs:545`). The per-member property exists for job leases, which have one socket each (`crates/stratum-egress/src/jobs/sockets.rs:60-74`).

## NODE-14.2 One CONNECT through the workspace proxy

```mermaid
sequenceDiagram
    participant TL as Workspace tool
    participant BR as ws-bridge
    participant PX as Workspace proxy
    participant DN as System resolver
    participant UP as Upstream host
    TL->>BR: CONNECT host:443 to loopback port 8118 (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:141-155)
    BR->>PX: new connection to egress.sock, bytes copied both ways (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:148-153)
    PX->>PX: head within 10 s and 8192 bytes (crates/stratum-egress/src/proxy.rs:69)
    alt method is not CONNECT
        PX-->>BR: 405 (crates/stratum-egress/src/proxy.rs:75-83)
    else target is not host:port
        PX-->>BR: 400 (crates/stratum-egress/src/proxy.rs:85-88)
    else port or host not on the lists
        PX-->>BR: 403, logged as blocked by allowlist (crates/stratum-egress/src/proxy.rs:90-99)
    else listed
        PX->>DN: lookup_host once, bare name (crates/stratum-egress/src/proxy.rs:101-102)
        DN-->>PX: addresses, the non-public ones are dropped (crates/stratum-egress/src/proxy.rs:103-104)
        alt no public address is left
            PX-->>BR: 403, logged as no public IP (crates/stratum-egress/src/proxy.rs:105-114)
        else at least one
            PX->>UP: dial each kept address in turn, 15 s each (crates/stratum-egress/src/proxy.rs:116-122)
            alt every dial fails
                PX-->>BR: 502 (crates/stratum-egress/src/proxy.rs:123-126)
            else one connects
                PX-->>BR: 200 Connection Established (crates/stratum-egress/src/proxy.rs:128-132)
                BR->>UP: opaque bytes both ways until either side closes (crates/stratum-egress/src/proxy.rs:134)
            end
        end
    end
```

**What it shows.** Each connection is one task, with no cap on how many may run. The decision is made before any dial, and the dial is to an address from the filtered answer, never to the name again, so the answer that was judged is the answer that is used (`crates/stratum-egress/src/proxy.rs:101-122`). A resolver failure ends the task with no reply to the client, because the error is returned rather than answered (`crates/stratum-egress/src/proxy.rs:101-102`, `crates/stratum-egress/src/proxy.rs:56-60`). The proxy adds no timeout, byte cap or idle limit after the 200 (`crates/stratum-egress/src/proxy.rs:134`).

**Why it is this way.** The proxy is the workspace's only route out, and the workspace has no network of its own (`docs/workspace-defaults.md:151-153`), so it judges names first and addresses second. The port list defaults to 443 alone and the allowlist is the built-in set of model providers and code registries unless `--no-defaults` is given (`crates/stratum-egress/src/bin/stratum_egress_proxy.rs:30-36`, `crates/stratum-egress/src/bin/stratum_egress_proxy.rs:48-58`, `crates/stratum-egress/src/policy.rs:7-43`). The host run at alpha.17 saw public hosts answer, an unlisted host and the private ranges refused, and plain HTTP refused with 405 (`docs/evidence/step-4c/alpha17-host-run.md:37-40`).

**Invariant:** an IP literal is never an allowed host and a wildcard needs a dot boundary and at least one label before it. `*.example.org` does not match `example.org` or `evilexample.org` (`crates/stratum-egress/src/policy.rs:79-83`, `crates/stratum-egress/src/policy.rs:85-91`).

**Debt:** the proxy keeps no record of a refusal beyond a log line, with three causes in the code: not allowed, no public address and allowed (`crates/stratum-egress/src/proxy.rs:91`, `crates/stratum-egress/src/proxy.rs:106`, `crates/stratum-egress/src/proxy.rs:128`). There is no usage count and no audit record.

**Tension:** the proxy and the job service apply the address test differently to a mixed answer. The proxy drops the non-public addresses and dials the rest. The job service refuses the whole answer if any one address is out of class (`crates/stratum-egress/src/proxy.rs:101-104`, `crates/stratum-egress/src/jobs/tunnel.rs:284-292`). The job service also resolves an absolute name so the container's search list cannot apply (`crates/stratum-egress/src/jobs/tunnel.rs:55-61`); the proxy resolves the bare name (`crates/stratum-egress/src/proxy.rs:101`).

**Tension:** the proxy discards any byte a client sends behind the blank line that ends the head, because the head reader returns the head alone, so a client that sends its TLS hello without waiting for the 200 hangs (`crates/stratum-egress/src/proxy.rs:138-155`). The job service keeps and forwards those bytes (`crates/stratum-egress/src/jobs/tunnel.rs:177-184`, `crates/stratum-egress/src/jobs/tunnel.rs:316`).

**Tension:** the default list holds wildcards of hosting domains, `*.googleapis.com` among them, and code hosts a member can publish to (`crates/stratum-egress/src/policy.rs:21`, `crates/stratum-egress/src/policy.rs:33-35`). The list limits which names a workspace can reach, not which content it sends there.

**Drift:** decision D05 gives a job profile egress only to the pod proxy, while Step 4f gives an approved job a socket to this service and a route out through it (`docs/design/ADR.md:11`, `crates/stratum-runner/src/profile.rs:124-141`).

**Open:** the workspace proxy has no contract in `docs/expectations/`. Its host cases XE1 to XE6 are ids proposed by the alpha.17 run (`docs/evidence/step-4c/alpha17-host-run.md:9`).

## NODE-14.3 Decision order of a job's CONNECT

```mermaid
flowchart TB
    A["read the head within 10 s<br/>crates/stratum-egress/src/jobs/tunnel.rs:235-238"]
    B["method CONNECT and target host:port, else 405 or 400<br/>crates/stratum-egress/src/jobs/tunnel.rs:243-250"]
    C["lease in the view, view fresh, before its deadline<br/>crates/stratum-egress/src/jobs/registry.rs:551-562"]
    D["charge the rate limit, every attempt counts<br/>crates/stratum-egress/src/jobs/registry.rs:563-575"]
    E["exact host and port in the external or the LAN list, else not_listed<br/>crates/stratum-egress/src/jobs/registry.rs:580-586"]
    F["byte cap, lease tunnel limit, node tunnel limit<br/>crates/stratum-egress/src/jobs/registry.rs:587-597"]
    G["only now resolve once, absolute name, unless a LAN literal<br/>crates/stratum-egress/src/jobs/tunnel.rs:260-279"]
    H["every address must belong to the listed class, else address_class<br/>crates/stratum-egress/src/jobs/tunnel.rs:283-292"]
    I["dial the first that answers, judging each again<br/>crates/stratum-egress/src/jobs/tunnel.rs:344-379"]
    J["no 200 if the kill switch was thrown meanwhile<br/>crates/stratum-egress/src/jobs/tunnel.rs:304-307"]
    K["200, then for external the first bytes must be a ClientHello naming the host<br/>crates/stratum-egress/src/jobs/tunnel.rs:308-338"]
    L["counted copy under the byte cap, idle limit and deadline<br/>crates/stratum-egress/src/jobs/tunnel.rs:384-447"]
    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L
```

**What it shows.** The order is fixed and each step can only refuse. Step E precedes every resolve, so a destination not on the list never reaches the resolver and a job cannot use a name as a channel out (`crates/stratum-egress/src/jobs/mod.rs:21-26`). A refusal at steps C to F is answered with a status and, for a lease the service holds, counted under a reason, whereas a 405 or 400 is only answered (`crates/stratum-egress/src/jobs/registry.rs:538-542`, `crates/stratum-egress/src/jobs/tunnel.rs:243-250`). The statuses are 403 for `not_listed`, `stale_view`, `lease_gone`, `lease_expired`, `byte_cap` and `address_class`, 429 for `rate` and `lease_tunnels`, 503 for `node_tunnels` and 502 for `resolve` and `connect`. `server_name` carries 403 in the table but no status is sent, because the 200 has already gone (`crates/stratum-egress/src/jobs/registry.rs:83-98`, `crates/stratum-egress/src/jobs/tunnel.rs:330-336`). The default limits are 4 tunnels a lease, 30 `CONNECT` in 60 s, 32 tunnels a node, a 60 s idle limit and a view fresh for 300 s (`crates/stratum-work-wire/src/egress.rs:50-66`).

**Why it is this way.** The allowlist is exact because the member consented to named destinations, and the controller's list is the only thing the service trusts (`crates/stratum-egress/src/jobs/mod.rs:5-11`). Each address is judged again at the moment it is dialled, because a narrowing, a kill or a change of the LAN ranges may arrive during a slow resolve (`crates/stratum-egress/src/jobs/tunnel.rs:280-283`, `crates/stratum-egress/src/jobs/tunnel.rs:351-365`). DNS rebinding is handled by classifying every answer at every tunnel and dialling only a classified address. The host run showed a name that changed class between tunnels was refused the second time, using a local throwaway resolver and no firewall rule (`docs/expectations/step-4f.md:493`).

**Invariant:** the allowlist is checked before the resolver is called, in the code order and not only in the documentation (`crates/stratum-egress/src/jobs/registry.rs:580-586`, `crates/stratum-egress/src/jobs/tunnel.rs:265-269`).

**Invariant:** one address out of class refuses the whole answer, and the connection is made to an address, never to the name (`crates/stratum-egress/src/jobs/tunnel.rs:286-292`, `crates/stratum-egress/src/jobs/tunnel.rs:366-367`).

**Invariant:** no payload byte and no 200 is sent on a tunnel whose lease left the view, whose list narrowed or whose LAN address stopped passing before the 200 (`crates/stratum-egress/src/jobs/tunnel.rs:300-307`).

**Invariant:** an external tunnel forwards nothing until its first bytes are a TLS `ClientHello` whose server name equals the destination host, ignoring case and a trailing dot, and the bytes read are forwarded unchanged (`crates/stratum-egress/src/jobs/tunnel.rs:329`, `crates/stratum-egress/src/jobs/hello.rs:88-92`, `crates/stratum-egress/src/jobs/hello.rs:51-85`).

**Tension:** the server-name check proves the name in the hello, not the `Host` header inside the encrypted stream, and a hello that uses Encrypted Client Hello shows only its outer name (`crates/stratum-egress/src/jobs/hello.rs:11-18`). A shared front end that routes by `Host` is not caught.

## NODE-14.4 Which addresses each class may reach

```mermaid
flowchart TB
    IN["one address from the answer"]
    CL["class the destination was listed in<br/>crates/stratum-egress/src/jobs/registry.rs:580-586"]
    EX["External: is_public_ip<br/>crates/stratum-egress/src/policy.rs:124-130"]
    V4["IPv4 refused in 0, 10, 100.64, 127, 169.254, 172.16, 192.0.0, 192.0.2, 192.88.99, 192.168, 198.18, 198.51.100, 203.0.113 and 224 upward<br/>crates/stratum-egress/src/policy.rs:131-147"]
    V6["IPv6 public only in 2000::/3, minus 2001::/23, 2001:db8, 2002::/16, 3fff::/20, mapped judged as IPv4<br/>crates/stratum-egress/src/policy.rs:149-158"]
    LN["LAN: lan_address_allowed<br/>crates/stratum-node-core/src/lan.rs:404-415"]
    N1["never reachable table and two named metadata hosts<br/>crates/stratum-node-core/src/lan.rs:66-93"]
    N2["must be inside private space<br/>crates/stratum-node-core/src/lan.rs:96-102"]
    N3["not in a network the service is attached to<br/>crates/stratum-egress/src/jobs/own.rs:13-20"]
    N4["inside egress.lan_cidrs, not a network or broadcast address<br/>crates/stratum-node-core/src/lan.rs:258-264"]
    OK["belongs, the address may be dialled"]
    IN --> CL
    CL --> EX --> V4 --> V6 --> OK
    CL --> LN --> N1 --> N2 --> N3 --> N4 --> OK
```

**What it shows.** The external class asks whether an address is routable on the Internet. The LAN class asks the opposite and is stricter. It reaches only an address the operator wrote in `egress.lan_cidrs`, and never loopback, link-local with the metadata address, multicast, the reserved block, any IPv4-mapped, NAT64, 6to4 or Teredo form (refused and never unwrapped), or a network or broadcast address of a range (`crates/stratum-node-core/src/lan.rs:1-28`). The ranges the view carries are kept only if the service's own rules pass them (`crates/stratum-egress/src/jobs/registry.rs:384-392`). The controller sends ranges only when the LAN class is switched on and at least one range is set (`crates/stratum-controller/src/egress.rs:215-222`, `crates/stratum-controller/src/egress.rs:351-355`). A LAN destination written as an IP literal is not resolved and is judged as written (`crates/stratum-egress/src/jobs/tunnel.rs:260-264`).

**Why it is this way.** The service's bridge has the host as its gateway and other containers as neighbours, so those networks are read from the kernel's routing tables at every poll and excluded from the LAN class (`crates/stratum-egress/src/jobs/own.rs:1-5`, `crates/stratum-egress/src/jobs/poller.rs:121-124`). The table of unreachable addresses is the service's own and not part of the view, so a controller that listed the metadata address still could not reach it (`crates/stratum-egress/src/jobs/mod.rs:40-44`).

**Invariant:** the LAN class fails closed. Until the networks have been read, and after any failed reading, it reaches nothing and open LAN tunnels are judged again (`crates/stratum-egress/src/jobs/tunnel.rs:132-134`, `crates/stratum-egress/src/jobs/registry.rs:314-324`).

**Invariant:** a reading is trusted only when the IPv4 table holds an on-link row and, if the IPv6 table yields none, no global IPv6 address is listed (`crates/stratum-egress/src/jobs/own.rs:37-45`).

**Tension:** the LAN class excludes the networks the service is attached to, not the node's own address on the operator's LAN. A range that covers an address the node holds lets a permitted job reach every port the node publishes there (`deploy/README.md:170`).

**Open:** the LAN class has not been run on a host. Only the server-name check and part of the network half ran at alpha.19 (`deploy/README.md:161`, `deploy/README.md:165`).

## NODE-14.5 States of a job tunnel and what is recorded when it ends

```mermaid
stateDiagram-v2
    [*] --> Admitted: slot taken, kill switch armed, crates/stratum-egress/src/jobs/registry.rs:598-619
    Admitted --> Refused: resolve, class or dial refused, crates/stratum-egress/src/jobs/tunnel.rs:275-297
    Admitted --> Dialled: first classified address answers, crates/stratum-egress/src/jobs/tunnel.rs:367-370
    Dialled --> Refused: kill switch thrown before the 200, crates/stratum-egress/src/jobs/tunnel.rs:304-307
    Dialled --> Established: 200 sent, crates/stratum-egress/src/jobs/tunnel.rs:308-315
    Established --> HelloWait: external destination, crates/stratum-egress/src/jobs/tunnel.rs:317-327
    Established --> Copying: LAN destination, crates/stratum-egress/src/jobs/tunnel.rs:339
    HelloWait --> Copying: server name equals host, crates/stratum-egress/src/jobs/tunnel.rs:329
    HelloWait --> Closed: wrong or missing name recorded as server_name, crates/stratum-egress/src/jobs/tunnel.rs:330-336
    HelloWait --> Closed: kill, deadline or stale view, nothing recorded, crates/stratum-egress/src/jobs/tunnel.rs:324-326
    Copying --> Closed: both directions finished, crates/stratum-egress/src/jobs/tunnel.rs:439-443
    Copying --> Closed: idle limit, byte cap or I/O error in one direction, crates/stratum-egress/src/jobs/tunnel.rs:456-462
    Copying --> Closed: lease deadline or view gone or kill switch, crates/stratum-egress/src/jobs/tunnel.rs:440-446
    Refused --> Closed: answered with status and reason counted, crates/stratum-egress/src/jobs/tunnel.rs:197-207
    Closed --> [*]: slot dropped, lease and node counts released, crates/stratum-egress/src/jobs/registry.rs:253-258
```

**What it shows.** A tunnel has one state machine and three ways to be killed. The kill switch is thrown when the lease leaves the view (`close_entry`), when a view narrows the list so a destination is no longer listed, and when the LAN policy judges a LAN tunnel's address again (`crates/stratum-egress/src/jobs/registry.rs:644-655`, `crates/stratum-egress/src/jobs/registry.rs:431-446`, `crates/stratum-egress/src/jobs/registry.rs:329-347`). A kill before the 200 is recorded under its real cause: `lease_gone` if the entry closed, `not_listed` for an external tunnel or a destination no longer listed, and `address_class` only for a LAN tunnel (`crates/stratum-egress/src/jobs/registry.rs:229-240`). A tunnel killed during the last failed dial is `not_listed`, not `connect` (`crates/stratum-egress/src/jobs/tunnel.rs:373-377`, `deploy/README.md:215-220`). The service reports its figures to the controller each poll, and when the lease has ended the store writes one `egress.used` or `egress.refused` record per destination and reason, in a bounded grammar (`crates/stratum-egress/src/jobs/poller.rs:99-107`, `crates/stratum-controller/src/api/egress.rs:48-80`, `crates/stratum-store/src/egress.rs:555-571`).

**Why it is this way.** The recorded host is a name a job chose, so only a lower-case host name in the RFC 1123 grammar reaches the log and anything else goes to the bucket `-` on port 1. A lease reports at most 8 distinct refused destinations, then counts the rest together as `other`, and bytes for at most 16 destinations (`crates/stratum-egress/src/jobs/tunnel.rs:143-159`, `crates/stratum-egress/src/jobs/registry.rs:26-31`, `crates/stratum-egress/src/jobs/registry.rs:631-639`). The cause is recorded where the service can still be sure of it. After the 200, the lease's own cap, its deadline and the stale view simply end the copy, since the bytes carried are already counted (`crates/stratum-egress/src/jobs/tunnel.rs:510-526`).

**Invariant:** the slot is released on drop, whatever ended the tunnel, so the lease and node counts cannot leak (`crates/stratum-egress/src/jobs/registry.rs:253-258`).

**Invariant:** a view older than its freshness, 300 s, ends open tunnels as well as refusing new ones (`crates/stratum-egress/src/jobs/registry.rs:494-508`, `crates/stratum-egress/src/jobs/tunnel.rs:445`).

**Debt:** a tunnel that ends after the 200 for idle time, the byte cap, the deadline, a stale view or a kill leaves no recorded cause. Only the bytes are counted. The refusal reasons describe a tunnel that never carried data, plus `server_name` (`crates/stratum-egress/src/jobs/tunnel.rs:440-446`, `crates/stratum-egress/src/jobs/tunnel.rs:515-526`). A refusal for a lease the service does not hold, `lease_gone`, is answered but not counted (`crates/stratum-egress/src/jobs/registry.rs:538-542`).

**Tension:** an open tunnel keeps the deadline it had when it was admitted. A later view that shortens `expires_in_secs` does not shorten it. Only the lease leaving or the list narrowing closes it (`crates/stratum-egress/src/jobs/registry.rs:559`, `crates/stratum-egress/src/jobs/registry.rs:615`, `crates/stratum-egress/src/jobs/tunnel.rs:444`).

**Drift:** the contract's known limits cite lines of the service that no longer hold the code described. Limit 10 says a client's bytes behind the head are discarded and cites a line of `read_head`; they are kept (`docs/expectations/step-4f.md:554-557`, `crates/stratum-egress/src/jobs/tunnel.rs:184`). Limit 9 cites two lines of `registry.rs` for the deadline, which now fall in `apply_view` and in a comment (`crates/stratum-egress/src/jobs/registry.rs:381`).

## NODE-14.6 Sockets and mounts, and what survives a restart

```mermaid
sequenceDiagram
    participant CT as Controller
    participant RN as Runner
    participant JS as Job egress service
    participant JC as Job container
    participant WC as Workspace container
    CT->>RN: prepare the lease directory before any wait (crates/stratum-controller/src/work/launch.rs:155-162)
    RN->>RN: mkdirat under the bridge, open no-follow, check owner and mode (crates/stratum-runner/src/egress_dir.rs:134-158)
    JS->>CT: poll, answered with the view that lists the lease (crates/stratum-egress/src/jobs/poller.rs:118-126)
    JS->>JS: bind egress.sock, mode 0660, only in an existing directory (crates/stratum-egress/src/jobs/sockets.rs:60-74)
    JS->>CT: next poll reports the lease as held (crates/stratum-egress/src/jobs/poller.rs:99)
    CT->>RN: launch waits for a poll under 10 s old that reports it held, then create with egress (crates/stratum-controller/src/work/launch.rs:531-547)
    RN->>JC: mount the lease directory read-only at run stratum-egress (crates/stratum-runner/src/profile.rs:132-141)
    Note over JS,JC: a service restart replaces the stale socket in the same directory and the mount sees it (crates/stratum-egress/src/jobs/sockets.rs:69-71)
    RN->>RN: container removed, then socket and directory removed (crates/stratum-runner/src/service.rs:949-952)
    RN->>WC: workspace create mounts the parent directory of the proxy socket (crates/stratum-runner/src/profile.rs:549-559)
    Note over WC: a proxy restart unlinks and re-binds the inode and the directory mount follows it (crates/stratum-runner/src/profile.rs:652-659)
```

**What it shows.** The two mount shapes differ. A job gets `<bridge>/<lease>/` read-only at `/run/stratum-egress`, made by the runner, with the service placing only `egress.sock` inside it (`crates/stratum-work-wire/src/egress.rs:36-43`). A workspace gets the parent directory of the one proxy socket, at `/run/egress`, writable, so that a proxy restart which unlinks and re-binds the socket is visible to a container that is already running (`crates/stratum-runner/src/profile.rs:549-559`, `docs/workspace-defaults.md:239-244`). The in-container bridge opens the socket path anew for each connection, so it picks up a re-bound inode with no restart (`crates/stratum-egress/src/bin/stratum_ws_bridge.rs:148-152`). The service never makes, renames or removes a lease directory, and a restart sweeps only sockets of leases it does not serve (`crates/stratum-egress/src/jobs/sockets.rs:1-22`, `crates/stratum-egress/src/jobs/sockets.rs:192-205`). On a 409 from the controller it forgets its sockets and leaves the bridge as it is, so as not to unlink a newer service's sockets (`crates/stratum-egress/src/jobs/poller.rs:129-135`).

**Why it is this way.** The first design had the egress service make the lease directory. The review found that a compromised service could then choose what a job mounts, so the runner makes it, checks it through a descriptor, and the service has no write permission on the bridge root (`docs/expectations/step-4f.md:539`, `crates/stratum-runner/src/egress_dir.rs:1-34`). The runner refuses to start if the bridge root is missing, a symlink, owned by neither it nor root, or writable by its group or others (`crates/stratum-runner/src/egress_dir.rs:183-193`), and refuses an egress bridge that holds or lies inside the lease bridge (`crates/stratum-runner/src/cli.rs:934-946`).

**Invariant:** the source of a job's egress mount is built from the runner's own bridge and the validated lease identifier, never from the request (`crates/stratum-runner/src/egress_dir.rs:75-78`, `crates/stratum-runner/src/service.rs:628`).

**Invariant:** a create that asks for egress is refused when the runner has no bridge, so a job with approved egress is never started without its socket (`crates/stratum-runner/src/service.rs:615-620`).

**Invariant:** a workspace egress socket may not equal, contain or lie inside the lease bridge, the egress bridge or the runner bridge, nor may its parent directory (`crates/stratum-runner/src/cli.rs:255-296`).

**Tension:** the workspace proxy directory is mounted read-write, where the model gateway's directory is mounted read-only for the same reason that a workspace only needs to connect (`crates/stratum-runner/src/profile.rs:554-559`, `crates/stratum-runner/src/profile.rs:570-582`). The proxy socket defaults to mode 0666, and the proxy creates its directory with default permissions only when it is missing and sets none, so what a workspace may do there rests on the host directory's permissions (`crates/stratum-egress/src/bin/stratum_egress_proxy.rs:19-22`, `crates/stratum-egress/src/proxy.rs:33-40`).

**Debt:** when the socket path has no usable parent, `/` or none, the runner mounts the socket file itself, and a re-bound inode is then invisible to a running container (`crates/stratum-runner/src/profile.rs:652-658`).

**Debt:** the proxy takes no single-instance lock and removes whatever file is at its socket path before binding, where release alpha.18 added locks for the gateway and the hub (`crates/stratum-egress/src/proxy.rs:36-39`, `deploy/README.md:264`).

## NODE-14.7 Trust boundary

```mermaid
flowchart TB
    subgraph member["member side, untrusted"]
        WSP["workspace: no network, mounts the proxy socket directory<br/>crates/stratum-runner/src/profile.rs:549-560"]
        JOB["job: no network, mounts its own lease directory read-only<br/>crates/stratum-runner/src/profile.rs:132-141"]
    end
    subgraph node["node, no route out"]
        CTL["controller: egress.sock mode 0600 in its own directory<br/>deploy/compose.egress.yml:43-47"]
        RUN["runner: makes lease directories, mounts the bridge read-write<br/>deploy/tenant-compose.egress.yml:36-45"]
        WPX["workspace proxy: allowlist, public address, no per-member state<br/>crates/stratum-egress/src/policy.rs:60-97"]
    end
    subgraph edge["the one process with a route out"]
        EJS["egress-jobs: user 65532, read-only root, no capabilities<br/>deploy/compose.egress.yml:56-63"]
        MNT["mounts: controller socket read-only and the bridge read-write<br/>deploy/compose.egress.yml:69-75"]
        NET["network egress-out, the only one with a route out<br/>deploy/compose.egress.yml:76-83"]
    end
    OUT["external hosts and LAN devices"]
    WSP --> WPX
    JOB --> EJS
    CTL --> EJS
    RUN --> MNT
    EJS --> NET --> OUT
    WPX --> OUT
```

**What it shows.** The workspace proxy is a plain node daemon that dials out itself, and the job service is a separate container whose network is the only route out. The job service holds nothing but its network and two directories. It mounts the controller's egress socket directory read-only and the bridge read-write, and not the proxy's directory, the lease bridge, the run volume, the keys, the secrets or a signer socket (`deploy/compose.egress.yml:13-22`, `docs/expectations/step-4f.md:462`). The runner mounts the same bridge, read-write, at `/run/egress-bridge` (`deploy/tenant-compose.egress.yml:36-45`). The controller binds `egress.sock` in a directory of its own, apart from the pod proxy's, and serves only the egress route on it (`crates/stratum-controller/src/api/egress.rs:1-12`). A poll from a service that a newer boot identifier replaced gets 409, and the tracker keeps the last 65,536 replaced boots (`crates/stratum-controller/src/egress.rs:25-33`, `crates/stratum-controller/src/egress.rs:60`).

**Why it is this way.** Anything that touches the outside must not be able to touch a lease's secrets or choose what a job mounts, so the service is built to hold only what it must. An attacker who controls a job gains nothing beyond the destinations that lease may reach, with its caps. An attacker who controls the service gains a route out, but no key and no lease secret, and cannot make a job mount another path because the runner made the directory (`docs/expectations/step-4f.md:522`).

**Invariant:** the egress service holds no key, lease secret or secret value and has no code to reach the store or the signer (`deploy/compose.egress.yml:13-22`, `docs/expectations/step-4f.md:462`).

**Invariant:** the controller's view is the only source of what a lease may reach. The service applies a view whole and drops every lease the view does not list, closing its tunnels (`crates/stratum-egress/src/jobs/registry.rs:378-406`).

**Tension:** `egress-out` is an ordinary bridge with the host's default masquerading. The per-address policy lives in the service, and the host firewall that would narrow what the service itself can reach is host work not done by the overlay. At alpha.18 the host's own private ports were found reachable from this network (`deploy/compose.egress.yml:24-28`, `docs/expectations/step-4f.md:552`).

**Tension:** a compromised controller writes the egress view, so it can list any destination the service's own address rules allow (`docs/expectations/step-4f.md:546`).

**Open:** nothing in the shipped compose files or `deploy/host` starts the workspace proxy. The image target exists and `docs/workspace-defaults.md` says operators run it in a container or as a host service (`deploy/Dockerfile:305-312`, `docs/workspace-defaults.md:236-238`).

**Drift:** `docs/workspace-defaults.md` says an operator can extend or restrict the allowlist with `--allow` and `--allowlist-file`. Both flags only add to the defaults. Restricting needs `--no-defaults`, which the document does not name (`docs/workspace-defaults.md:179-181`, `crates/stratum-egress/src/bin/stratum_egress_proxy.rs:48-58`).
