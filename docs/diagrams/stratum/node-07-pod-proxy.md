---
id: NODE-07
title: The stratum-pod-proxy, one socket per lease
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D04, D05]
sources:
  - ../stratum/crates/stratum-pod-proxy/Cargo.toml
  - ../stratum/crates/stratum-pod-proxy/src/main.rs
  - ../stratum/crates/stratum-pod-proxy/src/lib.rs
  - ../stratum/crates/stratum-pod-proxy/src/poller.rs
  - ../stratum/crates/stratum-pod-proxy/src/view.rs
  - ../stratum/crates/stratum-pod-proxy/src/sockets.rs
  - ../stratum/crates/stratum-pod-proxy/src/handler.rs
  - ../stratum/crates/stratum-pod-proxy/src/limits.rs
  - ../stratum/crates/stratum-pod-proxy/src/respond.rs
  - ../stratum/crates/stratum-work-wire/src/proxy.rs
  - ../stratum/crates/stratum-work-wire/src/lease.rs
  - ../stratum/crates/stratum-work-wire/src/testing.rs
  - ../stratum/crates/stratum-gate/src/wire.rs
  - ../stratum/crates/stratum-gate/src/lib.rs
  - ../stratum/crates/stratum-node-core/src/error_code.rs
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 910c2fa
---

> Historical snapshot at `910c2fa`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-pod-proxy` is the unpublished crate and binary that stands between job containers and the gate (`crates/stratum-pod-proxy/Cargo.toml:4`). It listens on one Unix socket per lease, inside a directory the job's container mounts read-only, and on nothing else. A job's request on that socket is checked against the lease, its secret and its grant, signed by the lease's application key through the signer's application socket, and forwarded once to the gate's proxy listener (`crates/stratum-pod-proxy/src/handler.rs:3`). It holds nothing durable: a lease view it renews by long poll on the controller's `proxy.sock`, holding secret hashes and never secrets (`crates/stratum-work-wire/src/proxy.rs:205`).

The proxy reuses the gate's request grammar, upstream exchange and token buckets through the gate's public `wire` module, so a job is parsed exactly as the gate parses a remote caller (`crates/stratum-gate/src/wire.rs:5`, `crates/stratum-pod-proxy/Cargo.toml:19`). Its wire types for `proxy.sock` and the lease secret are in `stratum-work-wire` (`crates/stratum-work-wire/src/proxy.rs:90`, `crates/stratum-work-wire/src/lease.rs:71`).

Read this topic to learn: what the proxy touches; how the lease view is polled and when an answer renews it; when a lease socket is made and removed; the order a job's pod request is decided in; how signing and forwarding map the signer's and the gate's answers; the result route; and the limits each lease and the whole proxy run under.

The Wave 2 suites exercise the real binaries against a fake Docker engine. The [host trial](https://github.com/DreamLab-AI/stratum/blob/910c2fa/docs/evidence/step-3/step-3b2-host-trial.md) exercised the proxy on the real deployment. Not covered here: the controller's side of the view and of results (NODE-09), the gate's proxy listener (NODE-04), the signer's application socket (NODE-02, FLOW-05), the job library that talks to the lease socket (NODE-08), and the whole flow (FLOW-07).

## For the business

The proxy is the only way a running application reaches anyone's data. It gives each running job its own private door, which works only while the node says that job may run, only with the job's one-time secret, and only on the parts of the member's pod the member agreed to when they installed the application. It never lets a job change who may read a resource.

The job never holds a key. When a request is allowed, the proxy has the node's key service sign it with that application's key, and then sends it through the gate, which checks it again as it checks anyone from outside.

If the node withdraws a job, or the proxy loses touch with the controller for more than five minutes, the door stops working: a revoked job is refused at once, and a proxy that cannot confirm what it may do refuses everything. After a job ends, the door stays open for five more minutes for one thing only: handing in its result.

## NODE-07.1 What the proxy touches

```mermaid
flowchart TB
    subgraph flags["flags, defaults"]
        FC["controller socket /run/proxy/proxy.sock<br/>crates/stratum-pod-proxy/src/main.rs:26"]
        FS["signer socket /run/signer-app/signer-app.sock<br/>crates/stratum-pod-proxy/src/main.rs:29"]
        FG["gate gate-proxy-listener port 7462,<br/>resolved at each connection<br/>crates/stratum-pod-proxy/src/main.rs:32"]
        FL["lease dir /run/leases<br/>crates/stratum-pod-proxy/src/main.rs:35"]
    end
    ST["start: lease dir must be a directory,<br/>boot identifier drawn<br/>crates/stratum-pod-proxy/src/lib.rs:338"]
    PO["poller spawned, no socket bound yet<br/>crates/stratum-pod-proxy/src/lib.rs:359"]
    LS["one socket per listed lease,<br/>LEASE/pod.sock<br/>crates/stratum-pod-proxy/src/lib.rs:290"]
    CT["controller, view and results<br/>crates/stratum-pod-proxy/src/lib.rs:347"]
    SG["signer, AppClient.sign<br/>crates/stratum-pod-proxy/src/lib.rs:349"]
    GT["gate proxy listener over TCP<br/>crates/stratum-pod-proxy/src/lib.rs:348"]
    flags --> ST --> PO
    PO --> CT
    PO --> LS
    LS --> SG
    LS --> GT
    LS --> CT
```

**What it shows.** Four flags and no configuration file; clocks and limits are fixed in code (`crates/stratum-pod-proxy/src/main.rs:7`). `start` checks only the lease directory and draws a boot identifier; it binds nothing and contacts nothing until the poller's first answer lists a lease (`crates/stratum-pod-proxy/src/lib.rs:328`). Shutdown aborts the poller and the accept loops and leaves lease directories in place for the next process (`crates/stratum-pod-proxy/src/lib.rs:311`, `crates/stratum-pod-proxy/src/lib.rs:269`).

**Why it is this way.** The contract gives the proxy nothing durable: its lease view, the lease sockets and the application socket's client (`docs/expectations/step-3b.md:88`). The gate address is resolved per connection because the gate's address on `proxy-gate` may change across a gate restart (`crates/stratum-pod-proxy/src/main.rs:32`).

**Debt:** the proxy reports nothing of the signer's or the gate's reachability; `start` checks only the lease directory (`crates/stratum-pod-proxy/src/lib.rs:336`).

## NODE-07.2 The lease view long poll

```mermaid
sequenceDiagram
    participant PL as poller<br/>crates/stratum-pod-proxy/src/poller.rs:165
    participant CT as controller proxy.sock<br/>crates/stratum-work-wire/src/proxy.rs:25
    participant VW as ViewState.apply<br/>crates/stratum-pod-proxy/src/view.rs:115
    PL->>PL: monotonic reading taken before sending (crates/stratum-pod-proxy/src/poller.rs:180)
    PL->>CT: GET leases with proxy boot, epoch and after once applied, wait 30, pod_auth_refused (crates/stratum-work-wire/src/proxy.rs:110)
    CT-->>PL: LeaseView, epoch, rev, lease_secs, origin, leases (crates/stratum-work-wire/src/proxy.rs:227)
    PL->>PL: past the 45 s deadline, discarded and renews nothing (crates/stratum-pod-proxy/src/poller.rs:91)
    PL->>PL: origin well formed, no lease listed twice, lease_secs at most 300 (crates/stratum-pod-proxy/src/view.rs:50)
    PL->>VW: apply the held view (crates/stratum-pod-proxy/src/poller.rs:182)
    VW->>VW: replace when none, another epoch, or rev at or above (crates/stratum-pod-proxy/src/view.rs:120)
    VW->>VW: lease_until = sent + lease_secs (crates/stratum-pod-proxy/src/view.rs:122)
    PL->>PL: bind sockets for new leases, remove dropped ones, NODE-07.3 (crates/stratum-pod-proxy/src/poller.rs:191)
    PL->>PL: report the new revision only when every listed lease has its socket (crates/stratum-pod-proxy/src/poller.rs:196)
    PL->>PL: on failure back off from 100 ms doubling to 5 s (crates/stratum-pod-proxy/src/poller.rs:229)
```

**What it shows.** The view lease runs from the moment the poll was sent, on a monotonic clock, and an answer that arrives after the 45 s deadline renews nothing (`crates/stratum-pod-proxy/src/lib.rs:109`, `crates/stratum-pod-proxy/src/poller.rs:90`). An older revision in the same epoch is ignored and renews nothing (`crates/stratum-pod-proxy/src/view.rs:125`). A failed poll keeps the held view, whose lease simply runs down (`crates/stratum-pod-proxy/src/poller.rs:18`). The query reports the revision applied only after every lease it lists has a bound socket (`crates/stratum-pod-proxy/src/poller.rs:197`).

**Why it is this way.** The contract makes the view a long poll and a lease, with the gate's numbers: 30 s wait, one deadline covering head and body, a late answer renews nothing, 300 s lease from the send, 5 s backoff cap (`docs/expectations/step-3b.md:351`). Contract revision 2 defines "the proxy holds a lease" as a later poll carrying an applied revision at or above the one that listed it, and has the proxy create the socket before that poll (`docs/expectations/step-3b.md:808`), which the wire type states (`crates/stratum-work-wire/src/proxy.rs:61`). The cumulative `pod_auth_refused` count travels the same way (`crates/stratum-work-wire/src/proxy.rs:64`).

**Invariant:** with no view, or with `now` at or past `lease_until`, every lease is expired and every job request on it is 503 `lease_expired` (`crates/stratum-pod-proxy/src/view.rs:136`, `crates/stratum-pod-proxy/src/handler.rs:95`).

**Debt:** the 45 s deadline is enforced twice, by a timer and by a clock comparison, so only an injected test clock can produce a late answer (`crates/stratum-pod-proxy/src/poller.rs:87`, `crates/stratum-pod-proxy/src/poller.rs:90`).

## NODE-07.3 Lease sockets: made, served, removed

```mermaid
flowchart TB
    L["lease listed with no live accept task<br/>crates/stratum-pod-proxy/src/poller.rs:122"]
    D{"LEASE entry exists?<br/>crates/stratum-pod-proxy/src/sockets.rs:46"}
    DK["directory kept, it may be pinned by<br/>a running container's mount<br/>crates/stratum-pod-proxy/src/sockets.rs:46"]
    DN["not a directory: refused<br/>crates/stratum-pod-proxy/src/sockets.rs:47"]
    DC["mkdir, then chmod 0750<br/>crates/stratum-pod-proxy/src/sockets.rs:56"]
    SK["stale socket removed, other file refused,<br/>bind, chmod 0660<br/>crates/stratum-pod-proxy/src/sockets.rs:58"]
    AL["accept loop, 16 connections, one task each<br/>crates/stratum-pod-proxy/src/sockets.rs:126"]
    UN["lease no longer listed: accept task aborted<br/>crates/stratum-pod-proxy/src/poller.rs:142"]
    RM["unlink socket, rmdir, never recursive<br/>crates/stratum-pod-proxy/src/sockets.rs:80"]
    SW["first applied answer: also remove every<br/>canonical LEASE dir not listed<br/>crates/stratum-pod-proxy/src/poller.rs:147"]
    L --> D
    D -- "directory" --> DK --> SK
    D -- "other" --> DN
    D -- "none" --> DC --> SK
    SK --> AL
    UN --> RM
    SW --> RM
```

**What it shows.** Directory and socket are both re-moded after creation, because the umask is not trusted (`crates/stratum-pod-proxy/src/sockets.rs:31`, `crates/stratum-pod-proxy/src/sockets.rs:34`, `crates/stratum-pod-proxy/src/sockets.rs:60`). A connection beyond 16 on one socket is closed unread (`crates/stratum-pod-proxy/src/sockets.rs:140`). A lease that leaves the view loses its accept loop, its socket and its directory (`crates/stratum-pod-proxy/src/poller.rs:154`). At start, only directories named by a canonical lease identifier and absent from the first answer are removed (`crates/stratum-pod-proxy/src/sockets.rs:113`); later answers remove only what this process bound (`crates/stratum-pod-proxy/src/poller.rs:107`).

**Why it is this way.** The `chmod` after `bind()` is a contract requirement on the proxy and the runner (`docs/expectations/step-3b.md:119`). Contract revision 2 has the proxy remove a lease directory once the lease has left the view and, at start, only directories absent from its first successful answer, so a container still running across a proxy restart keeps its mount (`docs/expectations/step-3b.md:809`).

**Debt:** the start-up sweep is spent on the first applied answer even when a bind in that answer failed (`crates/stratum-pod-proxy/src/poller.rs:195`).

## NODE-07.4 The order a job's pod request is decided in

> **Superseded** by NODE-07.9 at 910c2fa (frozen at 7b9c652).

```mermaid
flowchart TB
    H{"head within 10 s, strict grammar?<br/>crates/stratum-pod-proxy/src/handler.rs:118"}
    LU{"lease in a current view?<br/>crates/stratum-pod-proxy/src/handler.rs:129"}
    SE{"Bearer secret, 64 hex, hash equal<br/>in constant time?<br/>crates/stratum-pod-proxy/src/handler.rs:107"}
    Q{"no query string?<br/>crates/stratum-pod-proxy/src/handler.rs:137"}
    RT{"POST result path, or under /pods/?<br/>crates/stratum-pod-proxy/src/handler.rs:143"}
    RS["result route, NODE-07.6<br/>crates/stratum-pod-proxy/src/handler.rs:401"]
    ST{"lease started and before its deadline?<br/>crates/stratum-pod-proxy/src/handler.rs:159"}
    ME{"GET, HEAD, PUT or DELETE?<br/>crates/stratum-pod-proxy/src/handler.rs:201"}
    GR{"owner's pod, not an ACL,<br/>inside a granted container?<br/>crates/stratum-pod-proxy/src/handler.rs:176"}
    GM{"method the container declares?<br/>crates/stratum-pod-proxy/src/handler.rs:203"}
    SZ{"declared length within max_body_bytes?<br/>crates/stratum-pod-proxy/src/handler.rs:207"}
    TK{"key and all-keys tokens?<br/>crates/stratum-pod-proxy/src/handler.rs:210"}
    RV{"per-lease, total and body budget reserved?<br/>crates/stratum-pod-proxy/src/handler.rs:217"}
    BD{"body read, 10 s stall, 60 s whole?<br/>crates/stratum-pod-proxy/src/handler.rs:219"}
    L2{"same secret hash, still started<br/>and in time on a fresh view?<br/>crates/stratum-pod-proxy/src/handler.rs:224"}
    SN["sign and forward, NODE-07.5<br/>crates/stratum-pod-proxy/src/handler.rs:230"]
    F400["400 bad_request<br/>crates/stratum-pod-proxy/src/respond.rs:62"]
    F503["503 lease_expired<br/>crates/stratum-pod-proxy/src/respond.rs:98"]
    F403["403 lease_revoked or outside_grant<br/>crates/stratum-node-core/src/error_code.rs:95"]
    F401["401 unauthorized<br/>crates/stratum-pod-proxy/src/respond.rs:78"]
    F404["404 not_found<br/>crates/stratum-pod-proxy/src/respond.rs:66"]
    F405["405<br/>crates/stratum-pod-proxy/src/respond.rs:71"]
    F413["413<br/>crates/stratum-pod-proxy/src/respond.rs:90"]
    F429["429 rate_limited, Retry-After<br/>crates/stratum-pod-proxy/src/respond.rs:117"]
    FBZ["503 busy, Retry-After 1<br/>crates/stratum-pod-proxy/src/respond.rs:114"]
    F408["408<br/>crates/stratum-pod-proxy/src/respond.rs:83"]
    H -- "no" --> F400
    H -- "yes" --> LU
    LU -- "expired" --> F503
    LU -- "absent" --> F403
    LU -- "yes" --> SE
    SE -- "no" --> F401
    SE -- "yes" --> Q
    Q -- "no" --> F400
    Q -- "yes" --> RT
    RT -- "result" --> RS
    RT -- "other" --> F404
    RT -- "pod" --> ST
    ST -- "no" --> F403
    ST -- "yes" --> ME
    ME -- "no" --> F405
    ME -- "yes" --> GR
    GR -- "no" --> F403
    GR -- "yes" --> GM
    GM -- "no" --> F405
    GM -- "yes" --> SZ
    SZ -- "no" --> F413
    SZ -- "yes" --> TK
    TK -- "no" --> F429
    TK -- "yes" --> RV
    RV -- "no" --> FBZ
    RV -- "yes" --> BD
    BD -- "no" --> F408
    BD -- "yes" --> L2
    L2 -- "no" --> F403
    L2 -- "yes" --> SN
```

**What it shows.** Each connection carries one request; a refusal is written, then the connection is closed after a 500 ms linger (`crates/stratum-pod-proxy/src/handler.rs:69`, `crates/stratum-pod-proxy/src/lib.rs:163`). The lease looked up is the one whose socket the request arrived on, so a secret is compared only with that lease's hash (`crates/stratum-pod-proxy/src/view.rs:4`, `crates/stratum-work-wire/src/lease.rs:126`). The longest matching container grant governs a path (`crates/stratum-pod-proxy/src/handler.rs:188`), and an ACL path or another owner's pod is refused whatever the grant says (`crates/stratum-pod-proxy/src/handler.rs:178`). The lease is checked again after the body, on the view held then (`crates/stratum-pod-proxy/src/handler.rs:225`, `crates/stratum-pod-proxy/src/handler.rs:228`). Every message is fixed text; nothing from the request is echoed (`crates/stratum-pod-proxy/src/respond.rs:3`).

**Why it is this way.** The contract's proxy section fixes the decisions and their codes (line 335 of `docs/expectations/step-3b.md` at 7b9c652); revision 2 added the proxy's own 401, 408, 413 and 400 to "What a job sees" and refused any query string on a lease socket's pod route (`docs/expectations/step-3b.md:820`, `docs/expectations/step-3b.md:812`). `max_body_bytes` in the view is already the smaller of the manifest's figure and the node's pod body limit, computed by the controller (`crates/stratum-work-wire/src/proxy.rs:220`).

**Tension (contract vs code):** the contract has the 429 checked when the head arrives, before the body (`docs/expectations/step-3b.md:347`); the code takes the tokens before the reservation, so a request then refused 503 `busy` has spent its tokens (`crates/stratum-pod-proxy/src/handler.rs:214`).

**Drift (doc vs code):** the shared error code's documentation says `lease_expired` also covers a lease whose deadline has passed (`crates/stratum-node-core/src/error_code.rs:112`); the proxy answers a passed deadline with 403 `lease_revoked` (`crates/stratum-pod-proxy/src/handler.rs:163`).

## NODE-07.5 Signing and forwarding, and what comes back

> **Superseded** by NODE-07.10 at 910c2fa (frozen at 7b9c652).

```mermaid
sequenceDiagram
    participant HD as pod_route<br/>crates/stratum-pod-proxy/src/handler.rs:230
    participant SG as signer AppClient.sign<br/>crates/stratum-pod-proxy/src/handler.rs:297
    participant GT as gate proxy listener<br/>crates/stratum-pod-proxy/src/handler.rs:232
    HD->>HD: URL = canonical origin + path, payload hash only for PUT (crates/stratum-pod-proxy/src/handler.rs:292)
    HD->>SG: sign with the lease's app key, on a blocking thread (crates/stratum-pod-proxy/src/handler.rs:296)
    SG-->>HD: key_disabled 403, no_window 503 lease_starting, outside_pod 403, else 502 (crates/stratum-pod-proxy/src/handler.rs:314)
    HD->>HD: request from parsed parts, signer's Authorization, Content-Type, If-Match, If-None-Match (crates/stratum-pod-proxy/src/handler.rs:342)
    HD->>GT: one exchange, 60 s, no retry (crates/stratum-pod-proxy/src/lib.rs:158)
    GT-->>HD: answer, or timeout 504, other failure 502 (crates/stratum-pod-proxy/src/handler.rs:362)
    HD->>HD: 401 with the pod server's challenge and empty body, counted, 503 pod_auth_refused (crates/stratum-pod-proxy/src/handler.rs:236)
    HD->>HD: relay content-type, content-length, etag, retry-after only, then close (crates/stratum-pod-proxy/src/handler.rs:48)
```

**What it shows.** The job's own `Authorization` is never forwarded, logged or formatted (`crates/stratum-pod-proxy/src/handler.rs:22`). `Host` is the node's canonical authority (`crates/stratum-pod-proxy/src/handler.rs:357`), and `Content-Length` is generated for a `PUT` only (`crates/stratum-pod-proxy/src/handler.rs:350`). A pod server 401, recognised by its `Nostr realm="Solid"` challenge, becomes a retryable 503 and raises the counter the controller reports in readiness (`crates/stratum-pod-proxy/src/handler.rs:51`, `crates/stratum-pod-proxy/src/handler.rs:238`); the gate's own 401 is relayed unchanged and logged as a fault (`crates/stratum-pod-proxy/src/handler.rs:242`). The reservation is released only after the relay ends (`crates/stratum-pod-proxy/src/handler.rs:394`).

**Why it is this way.** Revision 1 relays a pod server 401 as a retryable 503, because the pod server's replay guard answers 401 when it is full (`docs/expectations/step-3b.md:796`). The proxy reuses the gate's exchange and its 60 s upstream timeout so it never retries an upstream write (`crates/stratum-pod-proxy/src/lib.rs:31`).

**Tension (contract vs code):** the contract lists `no_window` as a 403 code (line 558 of `docs/expectations/step-3b.md` at 7b9c652); the proxy maps the signer's `no_window` to 503 `lease_starting`, retryable (`crates/stratum-pod-proxy/src/handler.rs:315`, `crates/stratum-pod-proxy/src/respond.rs:106`).

## NODE-07.6 The result route

```mermaid
sequenceDiagram
    participant JB as job
    participant HD as result_route<br/>crates/stratum-pod-proxy/src/handler.rs:401
    participant CT as controller proxy.sock<br/>crates/stratum-work-wire/src/proxy.rs:27
    JB->>HD: POST /_lease/v1/result with the secret (crates/stratum-work-wire/src/proxy.rs:29)
    HD->>HD: claimed, started or ended lease, no state or deadline check, no token (crates/stratum-pod-proxy/src/handler.rs:145)
    HD->>HD: Content-Length required, at most 64 KiB (crates/stratum-pod-proxy/src/handler.rs:410)
    HD->>HD: reservation, else 503 busy (crates/stratum-pod-proxy/src/handler.rs:413)
    HD->>HD: body within 10 s stall and 60 s, else 408 (crates/stratum-pod-proxy/src/handler.rs:417)
    HD->>HD: lease looked up again, unknown members refused 400 (crates/stratum-pod-proxy/src/handler.rs:421)
    HD->>CT: POST results, unsigned, lease taken from the socket (crates/stratum-pod-proxy/src/handler.rs:427)
    CT-->>HD: acknowledgement, relayed through the same filter (crates/stratum-pod-proxy/src/handler.rs:439)
    HD-->>JB: answer, then close
```

**What it shows.** The result carries the job's outcome, one of `created`, `existing`, `conflict`, `insufficient_storage` and `not_granted` (`crates/stratum-work-wire/src/proxy.rs:253`); the proxy adds the lease from the socket the report arrived on, so a job cannot report for another lease (`crates/stratum-pod-proxy/src/handler.rs:423`, `crates/stratum-work-wire/src/proxy.rs:337`). The controller's answer is relayed, not interpreted, and the route is not retried (`crates/stratum-pod-proxy/src/handler.rs:435`).

**Why it is this way.** Contract revision 2 has the view list leases ended in the last 300 s as `ended`, and the proxy serve only the result route on them, so a result resubmitted after a proxy restart still reaches the controller's stored acknowledgement (`docs/expectations/step-3b.md:809`, `crates/stratum-work-wire/src/proxy.rs:193`).

**Debt:** after the body, the result route looks the lease up again but does not compare the secret hash a second time, as the pod route does (`crates/stratum-pod-proxy/src/handler.rs:420`, `crates/stratum-pod-proxy/src/handler.rs:225`).

## NODE-07.7 Limits per lease and for the whole proxy

> **Superseded** by NODE-07.11 at 910c2fa (frozen at 7b9c652).

```mermaid
flowchart TB
    subgraph tokens["token buckets, all or nothing"]
        K["per application key, 10 a second, burst 20<br/>crates/stratum-pod-proxy/src/limits.rs:46"]
        A["all keys together, 20 a second, burst 20<br/>crates/stratum-pod-proxy/src/limits.rs:48"]
    end
    subgraph res["reservations, released after the relay"]
        PL["2 in flight per lease<br/>crates/stratum-pod-proxy/src/limits.rs:43"]
        TT["16 in flight in total<br/>crates/stratum-pod-proxy/src/limits.rs:44"]
        BB["128 MiB of bodies<br/>crates/stratum-pod-proxy/src/limits.rs:45"]
    end
    CS["16 connections per socket<br/>crates/stratum-pod-proxy/src/limits.rs:50"]
    FG["buckets of keys no longer in the view forgotten<br/>crates/stratum-pod-proxy/src/poller.rs:190"]
    CS --> tokens --> res
    FG -.-> tokens
```

**What it shows.** Neither bucket is charged unless both have a token (`crates/stratum-pod-proxy/src/limits.rs:101`). A reservation holds its lease's slot, a total slot and the declared body length until dropped (`crates/stratum-pod-proxy/src/limits.rs:118`, `crates/stratum-pod-proxy/src/limits.rs:156`). The figures are constants, not flags (`crates/stratum-pod-proxy/src/limits.rs:40`).

**Why it is this way.** Revision 1 moves rate limiting off the signer and onto the gate and the proxy, with the proxy limiting each application key (`docs/expectations/step-3b.md:796`). The proxy's body budget and connection count match the gate's proxy listener ceilings, 16 connections and 128 MiB, so the gate bounds a compromised proxy whatever the proxy does (`crates/stratum-gate/src/lib.rs:234`, `crates/stratum-gate/src/lib.rs:240`).

**Invariant:** a request is never signed before its body has been read in full within the bounds and the lease checked a second time (`crates/stratum-pod-proxy/src/handler.rs:224`, `crates/stratum-pod-proxy/src/handler.rs:230`).

## NODE-07.8 The test doubles for the internal sockets

```mermaid
flowchart TB
    TS["testing module behind a feature<br/>crates/stratum-work-wire/src/testing.rs:13"]
    SR["ScriptedRunner serves runner.sock<br/>from an in-memory model<br/>crates/stratum-work-wire/src/testing.rs:159"]
    SP["ScriptedProxy polls proxy.sock as the proxy does<br/>crates/stratum-work-wire/src/testing.rs:719"]
    AP["remembers each answer's epoch and rev<br/>as applied<br/>crates/stratum-work-wire/src/testing.rs:780"]
    RP["report posts a ResultReport<br/>crates/stratum-work-wire/src/testing.rs:808"]
    PL["ProxyLoop keeps polling in the background<br/>crates/stratum-work-wire/src/testing.rs:821"]
    TS --> SR
    TS --> SP --> AP
    SP --> RP
    SP --> PL
```

**What it shows.** Two doubles on plain threads let the controller's work engine be tested without the real runner or proxy: one answers the runner routes from a model, one polls the lease view and posts results (`crates/stratum-work-wire/src/testing.rs:13`).

**Why it is this way.** The wire crate is shared by the controller, the proxy and the runner, so its doubles test the controller against the same types the real processes speak (`docs/expectations/step-3b.md:816`).

**Debt:** the double applies a revision as soon as it is answered, unlike the real proxy, which reports it only after binding every listed socket (`crates/stratum-work-wire/src/testing.rs:780`, `crates/stratum-pod-proxy/src/poller.rs:196`); a test that needs the bind ordering must use the real proxy.

## NODE-07.9 The order a job's pod request is decided in

```mermaid
flowchart TB
    H{"head within 10 s, strict grammar?<br/>crates/stratum-pod-proxy/src/handler.rs:118"}
    LU{"lease in a current view?<br/>crates/stratum-pod-proxy/src/handler.rs:129"}
    SE{"Bearer secret, 64 hex, hash equal<br/>in constant time?<br/>crates/stratum-pod-proxy/src/handler.rs:107"}
    Q{"no query string?<br/>crates/stratum-pod-proxy/src/handler.rs:137"}
    RT{"POST result path, or under /pods/?<br/>crates/stratum-pod-proxy/src/handler.rs:143"}
    RS["result route, NODE-07.6<br/>crates/stratum-pod-proxy/src/handler.rs:401"]
    ST{"lease started and before its deadline?<br/>crates/stratum-pod-proxy/src/handler.rs:159"}
    ME{"GET, HEAD, PUT or DELETE?<br/>crates/stratum-pod-proxy/src/handler.rs:201"}
    GR{"owner's pod, not an ACL,<br/>inside a granted container?<br/>crates/stratum-pod-proxy/src/handler.rs:176"}
    GM{"method the container declares?<br/>crates/stratum-pod-proxy/src/handler.rs:203"}
    SZ{"declared length within max_body_bytes?<br/>crates/stratum-pod-proxy/src/handler.rs:207"}
    TK{"key and all-keys tokens?<br/>crates/stratum-pod-proxy/src/handler.rs:214"}
    RV{"per-lease, total and body budget reserved?<br/>crates/stratum-pod-proxy/src/handler.rs:212"}
    BD{"body read, 10 s stall, 60 s whole?<br/>crates/stratum-pod-proxy/src/handler.rs:219"}
    L2{"same secret hash, still started<br/>and in time on a fresh view?<br/>crates/stratum-pod-proxy/src/handler.rs:224"}
    SN["sign and forward, NODE-07.10<br/>crates/stratum-pod-proxy/src/handler.rs:230"]
    F400["400 bad_request<br/>crates/stratum-pod-proxy/src/respond.rs:62"]
    F503["503 lease_expired<br/>crates/stratum-pod-proxy/src/respond.rs:98"]
    F403["403 lease_revoked or outside_grant<br/>crates/stratum-node-core/src/error_code.rs:95"]
    F401["401 unauthorized<br/>crates/stratum-pod-proxy/src/respond.rs:78"]
    F404["404 not_found<br/>crates/stratum-pod-proxy/src/respond.rs:66"]
    F405["405<br/>crates/stratum-pod-proxy/src/respond.rs:71"]
    F413["413<br/>crates/stratum-pod-proxy/src/respond.rs:90"]
    F429["429 rate_limited, Retry-After<br/>crates/stratum-pod-proxy/src/respond.rs:117"]
    FBZ["503 busy, Retry-After 1<br/>crates/stratum-pod-proxy/src/respond.rs:114"]
    F408["408<br/>crates/stratum-pod-proxy/src/respond.rs:83"]
    H -- "no" --> F400
    H -- "yes" --> LU
    LU -- "expired" --> F503
    LU -- "absent" --> F403
    LU -- "yes" --> SE
    SE -- "no" --> F401
    SE -- "yes" --> Q
    Q -- "no" --> F400
    Q -- "yes" --> RT
    RT -- "result" --> RS
    RT -- "other" --> F404
    RT -- "pod" --> ST
    ST -- "ended or past deadline" --> F403
    ST -- "claimed" --> FSTART["503 lease_starting<br/>crates/stratum-pod-proxy/src/handler.rs:160"]
    ST -- "yes" --> ME
    ME -- "no" --> F405
    ME -- "yes" --> GR
    GR -- "no" --> F403
    GR -- "yes" --> GM
    GM -- "no" --> F405
    GM -- "yes" --> SZ
    SZ -- "no" --> F413
    SZ -- "yes" --> RV
    TK -- "no" --> F429
    TK -- "yes" --> BD
    RV -- "no" --> FBZ
    RV -- "yes" --> TK
    BD -- "no" --> F408
    BD -- "yes" --> L2
    L2 -- "no" --> F403
    L2 -- "yes" --> SN
```

**What it shows.** Each connection carries one request; a refusal is written, then the connection is closed after a 500 ms linger (`crates/stratum-pod-proxy/src/handler.rs:69`, `crates/stratum-pod-proxy/src/lib.rs:166`). The lease looked up is the one whose socket the request arrived on, so a secret is compared only with that lease's hash (`crates/stratum-pod-proxy/src/view.rs:4`, `crates/stratum-work-wire/src/lease.rs:126`). The longest matching container grant governs a path (`crates/stratum-pod-proxy/src/handler.rs:188`), and an ACL path or another owner's pod is refused whatever the grant says (`crates/stratum-pod-proxy/src/handler.rs:178`). The lease is checked again after the body, on the view held then (`crates/stratum-pod-proxy/src/handler.rs:225`, `crates/stratum-pod-proxy/src/handler.rs:228`). Every message is fixed text; nothing from the request is echoed (`crates/stratum-pod-proxy/src/respond.rs:3`).

**Why it is this way.** The contract's proxy section fixes the decisions and their codes (`docs/expectations/step-3b.md:336`); revision 2 added the proxy's own 401, 408, 413 and 400 to "What a job sees" and refused any query string on a lease socket's pod route (`docs/expectations/step-3b.md:821`, `docs/expectations/step-3b.md:813`). `max_body_bytes` in the view is already the smaller of the manifest's figure and the node's pod body limit, computed by the controller (`crates/stratum-work-wire/src/proxy.rs:220`).

**Invariant:** a request refused for lack of capacity spends no tokens. The proxy reserves capacity before charging either rate bucket (`crates/stratum-pod-proxy/src/handler.rs:212`, `crates/stratum-pod-proxy/src/handler.rs:216`).

## NODE-07.10 Signing and forwarding, and what comes back

```mermaid
sequenceDiagram
    participant HD as pod_route<br/>crates/stratum-pod-proxy/src/handler.rs:230
    participant SG as signer AppClient.sign<br/>crates/stratum-pod-proxy/src/handler.rs:297
    participant GT as gate proxy listener<br/>crates/stratum-pod-proxy/src/handler.rs:232
    HD->>HD: URL = canonical origin + path, payload hash only for PUT (crates/stratum-pod-proxy/src/handler.rs:292)
    HD->>SG: sign with the lease's app key, on a blocking thread (crates/stratum-pod-proxy/src/handler.rs:296)
    SG-->>HD: signed header or signer refusal (docs/expectations/step-3b.md:518)
    HD->>HD: map no_window to 503 lease_starting (crates/stratum-pod-proxy/src/handler.rs:315)
    HD->>HD: request from parsed parts, signer's Authorization, Content-Type, If-Match, If-None-Match (crates/stratum-pod-proxy/src/handler.rs:342)
    HD->>GT: one exchange, 60 s, no retry (crates/stratum-pod-proxy/src/lib.rs:161)
    GT-->>HD: answer, or timeout 504, other failure 502 (crates/stratum-pod-proxy/src/handler.rs:362)
    HD->>HD: 401 with the pod server's challenge and empty body, counted, 503 pod_auth_refused (crates/stratum-pod-proxy/src/handler.rs:236)
    HD->>HD: relay content-type, content-length, etag, retry-after only, then close (crates/stratum-pod-proxy/src/handler.rs:48)
```

**What it shows.** The job's own `Authorization` is never forwarded, logged or formatted (`crates/stratum-pod-proxy/src/handler.rs:22`). `Host` is the node's canonical authority (`crates/stratum-pod-proxy/src/handler.rs:357`), and `Content-Length` is generated for a `PUT` only (`crates/stratum-pod-proxy/src/handler.rs:350`). A pod server 401, recognised by its `Nostr realm="Solid"` challenge, becomes a retryable 503 and raises the counter the controller reports in readiness (`crates/stratum-pod-proxy/src/handler.rs:51`, `crates/stratum-pod-proxy/src/handler.rs:238`); the gate's own 401 is relayed unchanged and logged as a fault (`crates/stratum-pod-proxy/src/handler.rs:242`). The reservation is released only after the relay ends (`crates/stratum-pod-proxy/src/handler.rs:394`).

**Why it is this way.** Revision 1 relays a pod server 401 as a retryable 503, because the pod server's replay guard answers 401 when it is full (`docs/expectations/step-3b.md:797`). The proxy reuses the gate's exchange and its 60 s upstream timeout so it never retries an upstream write (`crates/stratum-pod-proxy/src/lib.rs:31`).

The contract specifies how the proxy translates the signer’s closed-window refusal into a retryable response (`docs/expectations/step-3b.md:825`).

## NODE-07.11 Limits per lease and for the whole proxy

```mermaid
flowchart TB
    subgraph tokens["token buckets, all or nothing"]
        K["per application key, 10 a second, burst 20<br/>crates/stratum-pod-proxy/src/limits.rs:46"]
        A["all keys together, 20 a second, burst 20<br/>crates/stratum-pod-proxy/src/limits.rs:48"]
    end
    subgraph res["reservations, released after the relay"]
        PL["2 in flight per lease<br/>crates/stratum-pod-proxy/src/limits.rs:43"]
        TT["16 in flight in total<br/>crates/stratum-pod-proxy/src/limits.rs:44"]
        BB["128 MiB of bodies<br/>crates/stratum-pod-proxy/src/limits.rs:45"]
    end
    CS["16 connections per socket<br/>crates/stratum-pod-proxy/src/limits.rs:50"]
    FG["buckets of keys no longer in the view forgotten<br/>crates/stratum-pod-proxy/src/poller.rs:190"]
    CS --> res --> tokens
    FG -.-> tokens
```

**What it shows.** Neither bucket is charged unless both have a token (`crates/stratum-pod-proxy/src/limits.rs:101`). A reservation holds its lease's slot, a total slot and the declared body length until dropped (`crates/stratum-pod-proxy/src/limits.rs:118`, `crates/stratum-pod-proxy/src/limits.rs:156`). The figures are constants, not flags (`crates/stratum-pod-proxy/src/limits.rs:40`).

**Why it is this way.** Revision 1 moves rate limiting off the signer and onto the gate and the proxy, with the proxy limiting each application key (`docs/expectations/step-3b.md:797`). The proxy's body budget and connection count match the gate's proxy listener ceilings, 16 connections and 128 MiB, so the gate bounds a compromised proxy whatever the proxy does (`crates/stratum-gate/src/lib.rs:234`, `crates/stratum-gate/src/lib.rs:240`).

**Invariant:** a request is never signed before its body has been read in full within the bounds and the lease checked a second time (`crates/stratum-pod-proxy/src/handler.rs:224`, `crates/stratum-pod-proxy/src/handler.rs:230`).
