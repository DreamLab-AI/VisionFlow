---
id: FLOW-06
title: The Step 3 system as built, processes, sockets, keys, the directory and two requests across it
area: stratum
governing: [../stratum/docs/expectations/step-3a.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D04, D05, D06, D14]
sources:
  - ../stratum/deploy/compose.yml
  - ../stratum/crates/stratum-controller/src/api/gate.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/directory.rs
  - ../stratum/crates/stratum-controller/src/signer_client.rs
  - ../stratum/crates/stratum-controller/src/keysync.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/crates/stratum-store/src/lifecycle.rs
  - ../stratum/crates/stratum-signer/src/server.rs
  - ../stratum/crates/stratum-signer/src/keymove.rs
  - ../stratum/crates/stratum-gate/src/lib.rs
  - ../stratum/crates/stratum-gate/src/directory.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-gate/src/poller.rs
  - ../stratum/crates/stratum-gate/src/ratelimit.rs
  - ../stratum/crates/stratum-node-core/src/profile.rs
  - ../stratum/crates/stratum-node-cli/src/gate.rs
  - ../stratum/crates/stratum-node-cli/src/lifecycle.rs
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/evidence/step-3/step-3b1-build.md
  - ../stratum/crates/stratum-controller/tests/step2/e3b1_signer.rs
  - ../stratum/crates/stratum-e2e/tests/e2e/step3b1.rs
  - ../stratum/crates/stratum-e2e/tests/e2e/compose.rs
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/estate/02-one-request-end-to-end.md` (ES-02) and `docs/diagrams/estate/03-trust-boundaries.md` (ES-03)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

Step 3 is split into 3a (suspension, removal, the profile document, a quota) and 3b, built in parts. This topic is the map of the system as 3b-1 (keys behind the signer) left it; FLOW-07 adds the Step 3b-2 processes, which are released in alpha.4 and exercised on the target host. It shows: which long-running processes and one-off services the Compose project runs (`deploy/compose.yml:62`), which networks and sockets join them, who holds which key, how the directory with its new `app_keys` list reaches the gate (`crates/stratum-controller/src/api/gate.rs:158`), and how one signed pod request and one lifecycle change cross it. It draws only what is built; what 3b-2 and 3b-3 promise appears as markers.

The contracts are `docs/expectations/step-3a.md` and the 3b-1 part of `docs/expectations/step-3b.md` (`docs/expectations/step-3b.md:779`): the deployment paragraph (`docs/expectations/step-3a.md:186`), the processes and networks table (`docs/expectations/step-3b.md:100`), custody (`docs/expectations/step-3b.md:321`), the gate's application-key rules and rate limits (`docs/expectations/step-3b.md:353`, `docs/expectations/step-3b.md:361`). ADR D04 owns the pod authority, D05 the sidecar contract, D06 the commit-then-effect order, D14 the post-quantum export (`docs/design/ADR.md:10`, `docs/design/ADR.md:11`, `docs/design/ADR.md:12`, `docs/design/ADR.md:39`).

Detail lives elsewhere: the member lifecycle in FLOW-04, key custody behind the signer in FLOW-05, the gate's full decision list in NODE-04, the controller in NODE-03, the signer in NODE-02, the container image and Compose project in DEP-01, admission and the backup pause in FLOW-03.

## For the business

The node runs four long-lived parts, each in its own locked-down container: the controller that holds the node's records, the signer that holds the node's keys, the gate that every tenant request passes through, and the storage server. None of them can reach the outside world, and the gate and the controller cannot reach each other except through two private sockets. The signer has no network at all and is the only long-lived part that can see a private key; the controller asks it for every signature. Four rarely used services (restore, purge, key move and setting the signer's backup recipients) run only when the operator starts them by hand, also without a network.

Two new protections apply to every tenant. Each key, and the node as a whole, may send only so many signed requests a second to the storage server, so no one tenant can exhaust the server's protection against replayed requests and lock everyone out; the operator's client waits and retries on its own. And a member's public profile card can be read by anyone without a signature, through one fixed address the gate checks byte for byte. Application keys can be created, listed and confined by the gate, but in this release only the test harness creates them; nothing in the running node uses them yet.

## FLOW-06.1 Processes, networks and published ports

> **Superseded** by FLOW-06.10 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    HOST["the host's loopback address only<br/>deploy/compose.yml:63"]
    subgraph edge["edge networks, masquerading off"]
        NEN["node-edge<br/>deploy/compose.yml:321"]
        NEG["gate-edge<br/>deploy/compose.yml:318"]
    end
    NODE["node: stratumd serve<br/>deploy/compose.yml:37"]
    GATE["gate: member listener port 7461,<br/>proxy listener port 7462<br/>deploy/compose.yml:108"]
    SIGN["signer: stratum-signer serve,<br/>network_mode none<br/>deploy/compose.yml:82"]
    POD["pod: launcher then pod server, port 3000,<br/>publishes nothing<br/>deploy/compose.yml:138"]
    subgraph internal["internal networks"]
        NNP["node-pod<br/>deploy/compose.yml:314"]
        NGP["gate-pod<br/>deploy/compose.yml:312"]
        NPG["proxy-gate, only the gate on it<br/>deploy/compose.yml:316"]
    end
    subgraph oneoff["one-off services, profile-gated, network_mode none"]
        RST["restore<br/>deploy/compose.yml:170"]
        PRG["purge<br/>deploy/compose.yml:260"]
        KMV["keymove<br/>deploy/compose.yml:231"]
        SRC["signer-recipients<br/>deploy/compose.yml:208"]
    end
    HOST -- "port 7460" --> NEN --> NODE
    HOST -- "port 7461" --> NEG --> GATE
    NODE --> NNP --> POD
    GATE --> NGP --> POD
    GATE --> NPG
```

**What it shows.** Four long-running services and four one-offs. The node and the gate each sit on one edge network that carries only their published port, and each reaches the pod server over its own internal network; the gate and the node share no network. The signer and every one-off have no network at all. The gate joins a third internal network, `proxy-gate`, on which nothing else sits yet.

**Why it is this way.** The Step 2 network split stands (`docs/expectations/step-2.md:215`) and 3b-1 adds the signer with no network and the gate's `proxy-gate` membership (`docs/expectations/step-3b.md:103`, `docs/expectations/step-3b.md:105`, `docs/expectations/step-3b.md:110`). Step 3a adds only the `purge` one-off (`docs/expectations/step-3a.md:186`). Both published ports bind `127.0.0.1` because public access is a later step (`deploy/compose.yml:93`, `deploy/compose.yml:179`).

**Invariant:** the pod server publishes no port and joins only the two internal networks (`deploy/compose.yml:250`, `deploy/compose.yml:251`, `deploy/compose.yml:252`, `deploy/compose.yml:415`, `deploy/compose.yml:417`).

**Invariant:** every service shares one hardening block: UID and GID 65532, read-only root, every capability dropped, no new privileges (`deploy/compose.yml:52`, `deploy/compose.yml:53`, `deploy/compose.yml:54`, `deploy/compose.yml:55`, `deploy/compose.yml:58`).

**Open:** `proxy-gate` exists for the pod proxy, which is 3b-2 and not built; the Compose file's own table marks it so (the proxy row of the network table in `deploy/compose.yml` at aff3114, `docs/expectations/step-3b.md:106`). Until then the proxy listener has no client in the deployment.

**Drift (contract vs compose):** the contract puts the gate's second listener "on `proxy-gate` only" (`docs/expectations/step-3b.md:356`). The gate binds both listeners on every interface of its container (the gate's `--listen` argument in `deploy/compose.yml` at aff3114, and `0.0.0.0` port 7462 in the gate's command in `deploy/compose.yml` at ba06669), so port 7462 is also reachable from `gate-pod`, where the pod server sits, and port 7461 from `proxy-gate`. The gate tells listeners apart by which socket accepted the connection, not by network (`ListenerKind::Member` in `start_resolved`, `crates/stratum-gate/src/lib.rs` at aff3114, and the proxy accept loop's `ListenerKind::Proxy` in `crates/stratum-gate/src/lib.rs` at ba06669), and E3b.33's Compose test checks that the gate runs with `--proxy-listen`, not the address it binds (the test in `crates/stratum-e2e/tests/e2e/step3b1.rs` at ba06669).

## FLOW-06.2 Volumes and sockets

> **Superseded** by FLOW-07.1 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    NODE["node, stratumd<br/>deploy/compose.yml:52"]
    GATE["gate<br/>deploy/compose.yml:126"]
    SIGN["signer<br/>deploy/compose.yml:100"]
    POD["pod<br/>deploy/compose.yml:162"]
    RUN["run volume: tenant.sock and gate.sock,<br/>bound by the controller<br/>deploy/compose.yml:85"]
    SA["signer-admin volume: signer-admin.sock<br/>deploy/compose.yml:123"]
    SP["signer-app volume: signer-app.sock<br/>deploy/compose.yml:124"]
    KEYS["keys volume: keystore version 2<br/>deploy/compose.yml:122"]
    STATE["state volume: store, state lock, backups<br/>deploy/compose.yml:84"]
    CTL["control volume: canonical origin, pod admin key<br/>deploy/compose.yml:86"]
    PODS["pods volume: pod data<br/>deploy/compose.yml:183"]
    ONE["restore, purge, keymove, signer-recipients<br/>deploy/compose.yml:225"]
    NODE -- "read-write, binds" --> RUN
    GATE -- "read-only" --> RUN
    SIGN -- "binds" --> SA
    NODE -- "read-only, connects" --> SA
    SIGN -- "binds" --> SP
    SIGN -- "read-write" --> KEYS
    NODE -- "read-write" --> STATE
    NODE -- "read-write" --> CTL
    POD -- "read-only" --> CTL
    POD -- "read-write" --> PODS
    NODE -- "read-only" --> PODS
    ONE -- "as each needs" --> STATE
    ONE -- "as each needs" --> KEYS
    ONE -- "restore and purge" --> PODS
```

**What it shows.** Three socket volumes and four data volumes. The controller binds `tenant.sock` and `gate.sock` in the run volume, which the gate mounts read-only; the signer binds `signer-admin.sock` and `signer-app.sock`, and of the long-running services only the controller connects to the first. The keys volume belongs to the signer; the controller never mounts it.

**Why it is this way.** Custody moves the node key from the state volume into a keys volume only the signer mounts, and gives the signer two sockets with disjoint routes (`docs/expectations/step-3b.md:323`, `docs/expectations/step-3b.md:324`). The signer's sockets are created mode 0600 (`crates/stratum-signer/src/server.rs:37`); every service runs as UID 65532, so the mount, not the mode, decides who connects (`deploy/compose.yml:53`).

**Invariant:** the gate has no mount that holds a key, the store, the pod admin key or pod data: its one volume is the run volume, read-only (`deploy/compose.yml:184`).

**Invariant:** the controller refuses to start while any version 1 key file, any other file that reads as key material, or a temporary secret remains in the state directory, so the key cannot be left behind where the node mounts it (`crates/stratum-controller/src/boot.rs:165`, `crates/stratum-controller/src/boot.rs:170`, `crates/stratum-controller/src/boot.rs:178`).

**Drift (comment vs file):** the node's pods mount says only the restore service writes pod data (`deploy/compose.yml:105`, `deploy/compose.yml:106`); the pod service and the purge one-off mount it read-write as well (`deploy/compose.yml:249`, `deploy/compose.yml:381`).

**Tension (E3b.33 vs custody):** E3b.33 says no service but the signer mounts `keys` (`docs/expectations/step-3b.md:621`). Three offline one-offs mount it too, `restore`, `signer-recipients` and `keymove` (`deploy/compose.yml:293`, `deploy/compose.yml:322`, `deploy/compose.yml:348`), as the custody section intends for the last two (`docs/expectations/step-3b.md:329`, `docs/expectations/step-3b.md:333`). The Compose test reads E3b.33 as covering always-on services only and asserts the one-offs' mounts from its own table (`crates/stratum-e2e/tests/e2e/compose.rs:922`, `crates/stratum-e2e/tests/e2e/compose.rs:609`).

**Open:** `signer-app.sock` is bound and serves its one route (`crates/stratum-signer/src/server.rs:384`), but no service in the deployment mounts the `signer-app` volume besides the signer; its client, the pod proxy, is 3b-2 (`docs/expectations/step-3b.md:91`).

## FLOW-06.3 Who holds which key

```mermaid
flowchart TB
    MK["member keys: only on each member's client,<br/>never sent to the node<br/>docs/expectations/step-3a.md:38"]
    NK["node key and every application key:<br/>the signer's keystore in the keys volume<br/>docs/expectations/step-3b.md:323"]
    AK["pod admin key: control volume,<br/>node read-write, pod read-only<br/>deploy/compose.yml:248"]
    CT["controller: no private key, asks the signer<br/>for every signature and the export<br/>crates/stratum-controller/src/signer_client.rs:365"]
    GT["gate: no key, no store, no state volume<br/>docs/expectations/step-3b.md:94"]
    SG["signer admin routes: keys, windows,<br/>node signatures, challenge, export<br/>crates/stratum-signer/src/server.rs:392"]
    SA["signer app route: NIP-98 as an application key<br/>crates/stratum-signer/src/server.rs:385"]
    KM["keymove: version 1 keystore from state<br/>to keys as version 2, offline<br/>crates/stratum-signer/src/keymove.rs:116"]
    NK --> SG
    NK --> SA
    CT -- "signer-admin.sock" --> SG
    KM --> NK
    AK -.-> CT
```

**What it shows.** An overview only; FLOW-05 is the topic for custody. Member keys never reach the node. Every signing key the node holds, the node key and each application key, sits in the signer's keystore, and the controller reaches them only through the signer's administration routes: backup and archive manifests and the keystore export are all requests to the signer (`crates/stratum-controller/src/signer_client.rs:365`, `crates/stratum-controller/src/signer_client.rs:374`, `crates/stratum-controller/src/signer_client.rs:385`). The gate holds none. The pod admin key stays where Step 2 put it, in the control volume shared read-only with the pod service.

**Why it is this way.** One process holds every node-held key (`docs/expectations/step-3b.md:323`); the administrator still cannot act as a member (`docs/expectations/step-3a.md:38`); the gate gains no key in 3b (`docs/expectations/step-3b.md:94`). The key move is a one-off with the controller stopped (`docs/expectations/step-3b.md:333`, `deploy/compose.yml:327`).

**Invariant:** no route on the application socket is served on the administration socket or the reverse: each socket's router lists its own routes and answers 404 to everything else (`crates/stratum-signer/src/server.rs:390`, `crates/stratum-signer/src/server.rs:446`).

## FLOW-06.4 The directory reaching the gate, with app_keys

```mermaid
sequenceDiagram
    autonumber
    participant GP as gate poller run<br/>crates/stratum-gate/src/poller.rs:110
    participant GD as gate directory route<br/>crates/stratum-controller/src/api/gate.rs:201
    participant DR as Directory visit<br/>crates/stratum-controller/src/directory.rs:518
    participant ST as Store directory_app_keys<br/>crates/stratum-store/src/app_key.rs:1128
    participant GS as gate State apply<br/>crates/stratum-gate/src/directory.rs:542
    GP->>GP: read the monotonic clock before sending (crates/stratum-gate/src/poller.rs:120)
    GP->>GD: GET directory, boot ID, epoch and revision, drained, tainted, wait
    GD->>DR: admit or refuse this gate, record its report (crates/stratum-controller/src/api/gate.rs:222)
    DR-->>GD: replaced gate is 409, renews no lease (crates/stratum-controller/src/api/gate.rs:224)
    GD->>GD: park until a newer revision, a takeover or the wait ends (crates/stratum-controller/src/api/gate.rs:233)
    GD->>ST: members provisioned, active, suspended with over_quota (crates/stratum-controller/src/api/gate.rs:166)
    GD->>ST: app_keys enabled, confirmed, owner active (crates/stratum-controller/src/api/gate.rs:173)
    GD->>DR: record the answer as sent (crates/stratum-controller/src/api/gate.rs:252)
    GD-->>GP: epoch, rev, lease 300 s, origin, pod_writes, members, app_keys, limits (crates/stratum-controller/src/api/gate.rs:185)
    GP->>GS: parse, then apply with the lease from the send time (crates/stratum-gate/src/poller.rs:129)
    GS->>GS: a key in both lists is refused in both roles (crates/stratum-gate/src/directory.rs:258)
```

**What it shows.** The one channel from the controller to the gate is the long-polled directory on `gate.sock`. Step 3a adds `suspended` members and the `over_quota` flag; 3b-1 adds `app_keys`, each with its owner. The gate's lease runs from the moment it sent the poll, and every request also reports whether the gate is drained and tainted, which backup and archive wait on.

**Why it is this way.** The directory wire shape (`docs/expectations/step-3a.md:117`, `docs/expectations/step-3b.md:485`). The controller lists a key only when it is enabled, has no disable reason, is confirmed enabled by the signer at its current revision and its owner is `active` in the key's generation, so a key appears to the gate only after the signer has acted (`crates/stratum-store/src/app_key.rs:1140`, `crates/stratum-store/src/app_key.rs:1145`, `crates/stratum-store/src/app_key.rs:1146`, `crates/stratum-store/src/app_key.rs:1147`).

**Invariant:** the members in an answer are never older than its revision: the revision is read before the members, and a change publishes its revision only after its commit, under the directory lock (`crates/stratum-controller/src/api/gate.rs:227`, `crates/stratum-controller/src/api/gate.rs:251`, `crates/stratum-controller/src/directory.rs:412`).

**Invariant:** an answer that lists a known never-listed state (`reserved`, `cancelled`, `removed`) is refused whole, while an unknown state refuses only that member (`crates/stratum-gate/src/directory.rs:224`, `crates/stratum-gate/src/directory.rs:230`).

**Invariant:** a key listed both as a member and as an application key is refused in both roles and the rest of the directory is kept (`crates/stratum-gate/src/directory.rs:257`, `crates/stratum-gate/src/directory.rs:260`, `crates/stratum-gate/src/directory.rs:281`).

## FLOW-06.5 One signed pod request across the system

```mermaid
sequenceDiagram
    autonumber
    participant CL as stratum client<br/>crates/stratum-node-cli/src/gate.rs:336
    participant GH as gate pod handler<br/>crates/stratum-gate/src/handler.rs:626
    participant GS as gate State take_permit_with_rate_limit<br/>crates/stratum-gate/src/directory.rs:580
    participant RL as PodRateLimiter try_take<br/>crates/stratum-gate/src/ratelimit.rs:227
    participant PS as pod server
    CL->>GH: PUT pods pk path, signed with a fresh nonce, member listener
    GH->>GH: lease, method, not the profile read (crates/stratum-gate/src/handler.rs:638, crates/stratum-gate/src/handler.rs:659)
    GH->>GH: decision 6, author by listener, app keys only on the proxy listener (crates/stratum-gate/src/handler.rs:682)
    GH->>GH: signature, then decision 8 the owner (crates/stratum-gate/src/handler.rs:715, crates/stratum-gate/src/handler.rs:723)
    GH->>RL: any bucket already empty? 429 before the body, no token taken (crates/stratum-gate/src/handler.rs:741)
    GH->>GH: size, over quota, body budget, read the body (crates/stratum-gate/src/handler.rs:757, crates/stratum-gate/src/handler.rs:787)
    GH->>GS: under one lock: lease, both ends again, pause, tokens, permit (crates/stratum-gate/src/handler.rs:801)
    GS->>RL: take one token from each bucket that applies (crates/stratum-gate/src/directory.rs:604)
    GS-->>GH: refused as 403, 503, 507 or 429 with Retry-After (crates/stratum-gate/src/handler.rs:802)
    GH->>GH: replay reservation, after the tokens (crates/stratum-gate/src/handler.rs:819)
    GH->>PS: forward once, Host the canonical origin (crates/stratum-gate/src/handler.rs:873)
    PS-->>CL: answer relayed (crates/stratum-gate/src/handler.rs:892)
    CL->>CL: on 429 wait Retry-After and resend signed afresh, at most 5 times (crates/stratum-node-cli/src/gate.rs:344)
```

**What it shows.** A tenant's signed request meets the gate's decisions in a fixed order. 3a adds the suspension refusals and the second membership test after the body (FLOW-04); 3b-1 adds the listener check at decision 6, a peek at the rate buckets when the head arrives, and the taking of tokens under the permit lock, immediately before the replay reservation. A request refused before the permit step, a 429 included, takes no token, reserves no replay entry and is not forwarded. The freshness and replay refusals come after the tokens are taken (`crates/stratum-gate/src/handler.rs:809`, `crates/stratum-gate/src/handler.rs:822`), so such a request has spent them; the contract fixes that order, and over-counting keeps the bound conservative (`docs/expectations/step-3b.md:373`).

**Why it is this way.** Tokens are taken at forwarding so the bound on the pod server's replay cache can be derived from the 60 s upstream deadline alone (`docs/expectations/step-3b.md:371`, `docs/expectations/step-3b.md:373`); the head-time peek saves a client from sending a body for nothing (`docs/expectations/step-3b.md:572`). Every signed pod request, a read included, spends a token and an event (`docs/expectations/step-3b.md:574`).

**Invariant:** the excess is never forwarded and never reserves a replay entry: the tokens are taken inside the permit step, and the replay reservation and the exchange come after it (`crates/stratum-gate/src/directory.rs:603`, `crates/stratum-gate/src/handler.rs:799`, `crates/stratum-gate/src/handler.rs:817`, `crates/stratum-gate/src/handler.rs:872`).

**Invariant:** the client retries a 429 only on a signed pod request, only with a `Retry-After`, at most 5 times and with each wait capped at 30 s, signing each attempt afresh (`crates/stratum-node-cli/src/gate.rs:284`, `crates/stratum-node-cli/src/gate.rs:344`, `crates/stratum-node-cli/src/gate.rs:348`, `crates/stratum-node-cli/src/gate.rs:355`).

## FLOW-06.6 Signed-pod rate limits and the proxy listener's share

```mermaid
flowchart TB
    ON["limits on by default in GateOptions<br/>crates/stratum-gate/src/lib.rs:488"]
    PP["per principal, member or application key:<br/>10 a second, burst 20<br/>crates/stratum-gate/src/ratelimit.rs:27"]
    AP["all application keys together,<br/>only on the proxy listener: 20 a second, burst 20<br/>crates/stratum-gate/src/ratelimit.rs:34"]
    ND["whole node: 40 a second, burst 40<br/>crates/stratum-gate/src/ratelimit.rs:40"]
    PK["at the head: peek, refuse 429 if any applicable<br/>bucket is empty, take nothing<br/>crates/stratum-gate/src/ratelimit.rs:209"]
    TK["at forwarding: take one from each applicable bucket<br/>or none, Retry-After at least 1 s<br/>crates/stratum-gate/src/ratelimit.rs:227"]
    GC["global: 256 connections<br/>crates/stratum-gate/src/lib.rs:229"]
    PC["proxy listener: at most 16 of them<br/>crates/stratum-gate/src/lib.rs:234"]
    PB["proxy listener body budget: 128 MiB,<br/>also counted in the global budget<br/>crates/stratum-gate/src/lib.rs:240"]
    ACC["proxy accept loops share one 16-permit semaphore,<br/>then take a global permit<br/>crates/stratum-gate/src/lib.rs:925"]
    RF["a proxy figure above its ceiling<br/>refuses start, StartError ProxyLimit<br/>crates/stratum-gate/src/lib.rs:974"]
    ON --> PP
    ON --> AP
    ON --> ND
    PP --> PK
    AP --> PK
    ND --> PK
    PK --> TK
    GC --> ACC
    PC --> ACC
    PB --> ACC
    PC -. "raised" .-> RF
    PB -. "raised" .-> RF
```

**What it shows.** Three token buckets guard the pod server's replay cache, and two caps confine the proxy listener inside the gate's global limits; a start that asks for a higher cap is refused rather than capped silently (`crates/stratum-gate/src/lib.rs:974`, `crates/stratum-gate/src/lib.rs:981`). The application-keys bucket applies only to requests on the proxy listener (`crates/stratum-gate/src/ratelimit.rs:244`). A connection on the proxy listener holds both a listener permit and a global one, so members always keep at least 240 connections (`crates/stratum-gate/src/lib.rs:1066`, `crates/stratum-gate/src/lib.rs:1075`).

**Why it is this way.** The pod server's replay guard refuses when full rather than evicting, so one client could otherwise lock out every member; with the node bucket at 40 a second the cache stays at most 73.2% full from gated traffic (`docs/expectations/step-3b.md:363`, `docs/expectations/step-3b.md:369`). The limits are constants of the gate, not node configuration (`docs/expectations/step-3b.md:379`). The scaled end-to-end run, with a negative control, is recorded in the build report (`docs/evidence/step-3/step-3b1-build.md:37`).

**Invariant:** a request is admitted only if every applicable bucket holds a token, and then takes one from each, all under one lock, so a 429 spends no bucket (`crates/stratum-gate/src/ratelimit.rs:233`, `crates/stratum-gate/src/ratelimit.rs:235`, `crates/stratum-gate/src/ratelimit.rs:243`).

**Tension (scope):** the node bucket gives no fairness beyond the per-principal limit: four principals at their own limit take the node's whole allowance and others are refused 429 until tokens return (`crates/stratum-gate/src/ratelimit.rs:40`, `crates/stratum-gate/src/ratelimit.rs:27`). The contract accepts this (`docs/expectations/step-3b.md:377`).

**Open:** the bound assumes the pod server reads and authenticates a request within the gate's 60 s upstream deadline; the contract says there is no bound for a pod server that sits on received requests longer (`docs/expectations/step-3b.md:371`).

## FLOW-06.7 The unsigned profile read

```mermaid
flowchart TB
    IN["request on the member listener, parser and<br/>decisions 1 to 4 passed, lease current<br/>crates/stratum-gate/src/handler.rs:638"]
    SEL{"GET or HEAD, no Authorization field at all,<br/>target byte for byte pods pk profile card?<br/>crates/stratum-gate/src/handler.rs:659"}
    PO["profile_owner: 64 lower-case hex, no query,<br/>no dot or empty segment, no percent<br/>crates/stratum-node-core/src/profile.rs:131"]
    SIG["signed processing, any Authorization field<br/>crates/stratum-gate/src/handler.rs:668"]
    CK{"owner provisioned, active or suspended<br/>in the directory held now?<br/>crates/stratum-gate/src/handler.rs:1002"}
    N404["404, same fields as a private card<br/>crates/stratum-gate/src/handler.rs:1003"]
    SL{"fewer than 32 unsigned reads in flight?<br/>crates/stratum-gate/src/handler.rs:1006"}
    B503["503 profile_busy<br/>crates/stratum-gate/src/handler.rs:1007"]
    UP["upstream: same target, Accept text/turtle,<br/>no Authorization, no body<br/>crates/stratum-gate/src/handler.rs:1159"]
    RC{"owner still served once the answer is in?<br/>crates/stratum-gate/src/handler.rs:1017"}
    OK["200 Turtle with the seven permitted fields,<br/>anything else from upstream is 404<br/>crates/stratum-gate/src/handler.rs:1022"]
    TO["10 s deadline over the whole exchange,<br/>past it the connection closes<br/>crates/stratum-gate/src/handler.rs:1000"]
    IN --> SEL
    SEL -- "no" --> SIG
    SEL -- "yes" --> PO --> CK
    CK -- "no" --> N404
    CK -- "yes" --> SL
    SL -- "no" --> B503
    SL -- "yes" --> UP --> RC
    RC -- "no" --> N404
    RC -- "yes" --> OK
    TO -.-> UP
```

**What it shows.** The one request the gate forwards without a signature. It is selected only by the absence of any `Authorization` field and an exact byte match of the target; it is judged against the directory before forwarding and again once the answer is in; and it reaches the pod server with no credentials, so the pod server serves it only if the owner's ACL makes the card public. It returns before decision 5, so it spends no rate token, no write permit and no replay entry.

**Why it is this way.** The pod server serves the same card under several equivalent paths and offers fields the gate must not pass on, measured in the profile spike (`docs/expectations/step-3a.md:84`, `docs/expectations/step-3a.md:243`). The unsigned read discloses membership to anyone, which the contract accepts as the purpose of a public profile (`docs/expectations/step-3a.md:40`). The rate limits do not count it because it spends no entry in the pod server's replay cache (`docs/expectations/step-3b.md:371`).

**Invariant:** the profile path is confined by the gate, not the pod server: only the member listener takes this branch, and only for exactly `/pods/<pk>/profile/card` (`crates/stratum-gate/src/handler.rs:659`, `crates/stratum-node-core/src/profile.rs:134`, `crates/stratum-node-core/src/profile.rs:137`), and at most 32 such reads run at once within 10 s each (`crates/stratum-gate/src/lib.rs:360`, `crates/stratum-gate/src/lib.rs:365`).

**Invariant:** a suspended owner's card stays readable; a removed owner's is 404, because the removed key is not in the directory (`crates/stratum-gate/src/directory.rs:347`, `crates/stratum-controller/src/api/gate.rs:166`).

## FLOW-06.8 One lifecycle change across the processes

> **Superseded** by NODE-09.10 at 7b9c652 (frozen at aff3114).

```mermaid
sequenceDiagram
    autonumber
    participant AD as stratum member suspend<br/>crates/stratum-node-cli/src/lifecycle.rs:212
    participant CT as controller suspend route<br/>crates/stratum-controller/src/api/lifecycle.rs:92
    participant SQ as store suspend_member<br/>crates/stratum-store/src/lifecycle.rs:435
    participant SG as signer admin socket<br/>crates/stratum-signer/src/server.rs:359
    participant GT as gate poller run<br/>crates/stratum-gate/src/poller.rs:110
    participant PS as pod server
    AD->>CT: signed POST over node-edge, port 7460
    CT->>SQ: one transaction, member and its application keys (crates/stratum-store/src/lifecycle.rs:467, crates/stratum-store/src/lifecycle.rs:487)
    CT->>CT: publish the revision under the directory lock (crates/stratum-controller/src/api/lifecycle.rs:122)
    CT->>SG: disable each key at its revision over signer-admin.sock (crates/stratum-controller/src/signer_client.rs:659)
    CT-->>AD: 200 suspended, enforcing (crates/stratum-controller/src/api/lifecycle.rs:139)
    GT->>CT: parked long poll on gate.sock answered with the revision (crates/stratum-controller/src/api/gate.rs:252)
    GT->>GT: refuse the member and their pod, 403 suspended (crates/stratum-gate/src/handler.rs:651)
    Note over PS: receives nothing for the suspension itself
```

**What it shows.** A lifecycle change touches the controller, its store, the signer and the gate, in that order, and never the pod server or the member. The administrator's client reaches the controller on the node's own edge port; the controller reaches the signer over a socket and the gate reaches the controller over a socket. FLOW-04 has the full sequence and the enforcement rule.

**Why it is this way.** Suspension is a change to the directory and needs no key and no pod write (`docs/expectations/step-3a.md:64`, `docs/expectations/step-3a.md:159`). In 3b-1 the gate already refuses a suspended member's application keys because it lists a key only while its owner is `active` (`crates/stratum-gate/src/directory.rs:288`, `crates/stratum-store/src/app_key.rs:1147`).

**Invariant:** nothing in the change depends on the signer being up: the store transaction and the revision come first, and a signer failure is logged without undoing them and wakes the key sync worker, which retries until the signer confirms (`crates/stratum-controller/src/api/lifecycle.rs:128`, `crates/stratum-controller/src/api/lifecycle.rs:140`, `crates/stratum-controller/src/api/lifecycle.rs:141`, `crates/stratum-controller/src/keysync.rs:10`).

**Open:** `enforced` in 3b-1 is the gate's acknowledgement alone; the contract's 3b-2 rule that `enforced` also waits for the keys to be disabled at the signer is not built (`docs/expectations/step-3b.md:315`, `crates/stratum-controller/src/directory.rs:580`).

## FLOW-06.9 How an application key comes to exist in 3b-1

> **Superseded** by FLOW-07.3 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    FX["Server create_and_enable_app_key,<br/>a public fixture helper, no route calls it<br/>crates/stratum-controller/src/server.rs:528"]
    CR["signer creates the key, disabled at revision 1<br/>crates/stratum-controller/src/server.rs:537"]
    RC["store records the key for owner and generation<br/>crates/stratum-controller/src/server.rs:548"]
    EN["store enables it at the next revision<br/>crates/stratum-controller/src/server.rs:560"]
    SE["signer enables it at that revision<br/>crates/stratum-controller/src/server.rs:568"]
    CF["store records the signer's confirmation<br/>crates/stratum-controller/src/server.rs:569"]
    DC["directory revision announced<br/>crates/stratum-controller/src/server.rs:578"]
    LS["listed in app_keys while enabled,<br/>confirmed and owner active<br/>crates/stratum-store/src/app_key.rs:937"]
    PL{"on the proxy listener, its owner's pod,<br/>not an ACL path?<br/>crates/stratum-gate/src/handler.rs:634"}
    OK["admitted, then every later decision<br/>crates/stratum-gate/src/handler.rs:665"]
    AF["403 app_forbidden<br/>crates/stratum-gate/src/handler.rs:636"]
    RECON["controller start and signer boot change:<br/>orphan keys at the signer destroyed<br/>crates/stratum-controller/src/signer_client.rs:464"]
    FX --> CR --> RC --> EN --> SE --> CF --> DC --> LS --> PL
    PL -- "yes" --> OK
    PL -- "no" --> AF
    RECON -.-> CR
```

**What it shows.** The whole life of an application key as 3b-1 builds it, end to end and in the D06 order: the signer creates the key, the store records it, both enable it, the signer's confirmation is stored, and only then does the directory list it. On the gate, a listed key is admitted only on the proxy listener, only on its owner's pod and never on an ACL path; on the member listener it is 403 `app_forbidden` (`crates/stratum-gate/src/handler.rs:693`).

**Why it is this way.** 3b-1 carries "a test-only fixture that writes `app_key` rows and creates and enables their keys through `signer-admin`, so keys can be listed without the installation flow of 3b-2" (`docs/expectations/step-3b.md:779`). The direct-signing harness that drives a key through the real gate and pod server is E3b.8a (`docs/expectations/step-3b.md:592`, `docs/evidence/step-3/step-3b1-build.md:35`).

**Invariant:** a key the signer holds that no store row names is destroyed by the key reconcile, which runs at every controller start that reaches the signer, otherwise in the key sync worker once it answers, and before a backup may begin (`crates/stratum-controller/src/keysync.rs:10`, `crates/stratum-controller/src/signer_client.rs:465`, `crates/stratum-controller/src/signer_client.rs:468`, `crates/stratum-controller/src/boot.rs:292`).

**Open:** in the deployed node nothing creates an application key: the only creator in the controller is a public method on its `Server` type that only the controller's own tests call (`crates/stratum-controller/src/server.rs:619`, `crates/stratum-controller/src/server.rs:626`, `crates/stratum-controller/tests/step2/e3b1_signer.rs:113`), and the end-to-end fixture writes the store directly with the controller stopped (`crates/stratum-e2e/tests/e2e/step3b1.rs:55`), so `app_keys` is empty and the proxy listener idle until 3b-2's installations exist (`docs/expectations/step-3b.md:779`).

**Drift (evidence vs contract):** the build report's row for E3b.2a describes the shared byte-exact ACL path check (`docs/evidence/step-3/step-3b1-build.md:32`), while the contract's E3b.2a is the signer sockets' bounds and administration not queueing behind signing (`docs/expectations/step-3b.md:585`). The socket bound itself is in the code (`crates/stratum-signer/src/server.rs:32`), but the evidence row does not trace the expectation it names.

## FLOW-06.10 Processes, networks and published ports, with the proxy listener on its own network

> **Superseded** by FLOW-07.1 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    HOST["the host's loopback address only<br/>deploy/compose.yml:78"]
    subgraph edge["edge networks, masquerading off"]
        NEN["node-edge<br/>deploy/compose.yml:353"]
        NEG["gate-edge<br/>deploy/compose.yml:350"]
    end
    NODE["node: stratumd serve<br/>deploy/compose.yml:52"]
    GATE["gate: member listener port 7461 on every interface<br/>deploy/compose.yml:136"]
    GPL["gate: proxy listener port 7462 on the alias<br/>gate-proxy-listener, proxy-gate only<br/>deploy/compose.yml:142"]
    SIGN["signer: own image, network_mode none<br/>deploy/compose.yml:105"]
    POD["pod: launcher then pod server, port 3000,<br/>publishes nothing<br/>deploy/compose.yml:162"]
    subgraph internal["internal networks"]
        NNP["node-pod<br/>deploy/compose.yml:346"]
        NGP["gate-pod<br/>deploy/compose.yml:344"]
        NPG["proxy-gate, only the gate on it<br/>deploy/compose.yml:348"]
    end
    subgraph oneoff["one-off services, profile-gated, network_mode none"]
        RST["restore<br/>deploy/compose.yml:198"]
        PRG["purge<br/>deploy/compose.yml:290"]
        KMV["keymove<br/>deploy/compose.yml:261"]
        SRC["signer-recipients<br/>deploy/compose.yml:238"]
    end
    HOST -- "port 7460" --> NEN --> NODE
    HOST -- "port 7461" --> NEG --> GATE
    NODE --> NNP --> POD
    GATE --> NGP --> POD
    NPG --> GPL
```

**What it shows.** The same four long-running services and four one-offs as before, with one change at the gate. The member listener still binds every interface of the gate container (`deploy/compose.yml` at aff3114). The proxy listener is now given as the host name `gate-proxy-listener`, an alias the gate carries on `proxy-gate` alone, and the gate binds only the addresses that name resolves to (`deploy/compose.yml:172`, `deploy/compose.yml:190`, `deploy/compose.yml:192`, `crates/stratum-gate/src/lib.rs:1002`, `crates/stratum-gate/src/lib.rs` at aff3114). The signer runs from its own image target (`deploy/compose.yml:132`; DEP-01.11).

**Why it is this way.** The contract puts the second listener "on `proxy-gate` only" (`docs/expectations/step-3b.md:356`); binding `0.0.0.0` had also opened port 7462 on `gate-pod` and `gate-edge` (`deploy/compose.yml` at aff3114). A Compose alias is scoped to its network, so from inside the gate it resolves to the gate's `proxy-gate` address alone. The Step 2 split stands (`docs/expectations/step-2.md:215`); both published ports bind `127.0.0.1` (`deploy/compose.yml:93`, `deploy/compose.yml:179`).

**Invariant:** the pod server publishes no port and joins only the two internal networks (`deploy/compose.yml:250`, `deploy/compose.yml:251`, `deploy/compose.yml:252`, `deploy/compose.yml:415`, `deploy/compose.yml:417`).

**Invariant:** the Compose file can be changed to bind the proxy listener another way only by failing E3b.33's Compose test, which requires the one alias in the project to be the gate's on `proxy-gate` and `--proxy-listen` to name it (`crates/stratum-e2e/tests/e2e/compose.rs` at aff3114, `crates/stratum-e2e/tests/e2e/compose.rs` at aff3114).

**Open:** port 7461, the member listener, is still bound on every interface, so it is reachable from `proxy-gate` as well (`deploy/compose.yml` at aff3114); the contract states where the second listener sits but not whether the member listener may be reached from that network. The gate tells the listeners apart by which socket accepted the connection (`crates/stratum-gate/src/lib.rs` at aff3114, `crates/stratum-gate/src/lib.rs:934`).

**Open:** `proxy-gate` exists for the pod proxy, which is 3b-2 and not built (`deploy/compose.yml` at aff3114, `docs/expectations/step-3b.md:106`). Until then the proxy listener has no client in the deployment, and that the listener is bound on the `proxy-gate` address alone under Docker is left to the host trial.
