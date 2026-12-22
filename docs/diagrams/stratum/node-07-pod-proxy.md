---
id: NODE-07
title: The stratum-pod-proxy, one socket per lease
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/expectations/step-4f.md, ../stratum/docs/design/ADR.md]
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
  - ../stratum/crates/stratum-work-wire/src/lib.rs
  - ../stratum/crates/stratum-signer/src/client.rs
  - ../stratum/crates/stratum-node-core/src/app_secrets.rs
  - ../stratum/crates/stratum-gate/src/wire.rs
  - ../stratum/crates/stratum-gate/src/lib.rs
  - ../stratum/crates/stratum-node-core/src/error_code.rs
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/expectations/step-4f.md
  - ../stratum/docs/crates/stratum-pod-proxy.md
  - ../stratum/docs/evidence/step-4f/alpha18-host-run.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/06-pod-proxy-and-job-sdk.md` (WK-06)."
---

## For developers

`stratum-pod-proxy` is the unpublished crate and binary that stands between job containers and the gate (`crates/stratum-pod-proxy/Cargo.toml:4`). It listens on one Unix socket per lease, inside a directory the job's container mounts read-only, and on nothing else. A job's pod request on that socket is checked against the lease, its secret and its grant, signed by the lease's application key through the signer's application socket, and forwarded once to the gate's proxy listener (`crates/stratum-pod-proxy/src/handler.rs:3`). The same socket carries two more routes: the job's result, which goes unsigned to the controller, and a declared secret, which the controller allows and the signer releases (`crates/stratum-pod-proxy/src/handler.rs:154`, `crates/stratum-pod-proxy/src/handler.rs:160`). It holds nothing durable: a lease view it renews by long poll on the controller's `proxy.sock`, holding secret hashes and never secrets (`crates/stratum-work-wire/src/proxy.rs:213`).

The proxy reuses the gate's request grammar, upstream exchange and token buckets through the gate's public `wire` module, so a job is parsed exactly as the gate parses a remote caller (`crates/stratum-gate/src/wire.rs:5`, `crates/stratum-pod-proxy/Cargo.toml:19`). Its wire types for `proxy.sock` and the lease secret are in `stratum-work-wire` (`crates/stratum-work-wire/src/proxy.rs:98`, `crates/stratum-work-wire/src/lease.rs:71`).

Read this topic to learn: what the proxy touches; how the lease view is polled and when an answer renews it; when a lease socket is made and removed; the order a job's pod request is decided in; how signing and forwarding map the signer's and the gate's answers; the result route with its own bucket and held answers; the secret route; who holds what; and the limits each lease and the whole proxy run under.

The Wave 2 suites exercise the real binaries against a fake Docker engine. The [host trial](https://github.com/DreamLab-AI/stratum/blob/9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62/docs/evidence/step-3/step-3b2-host-trial.md) exercised the proxy on the real deployment, and a [Step 4f host run](https://github.com/DreamLab-AI/stratum/blob/9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62/docs/evidence/step-4f/alpha18-host-run.md) read a secret through a real lease socket. Not covered here: the controller's side of the view, of results and of secret release (NODE-09), the gate's proxy listener (NODE-04), the signer's application socket (NODE-02, FLOW-05), the job library that talks to the lease socket (NODE-08), and the whole flow (FLOW-07).

## For the business

The proxy is the only way a running application reaches anyone's data. It gives each running job its own private door, which works only while the node says that job may run, only with the job's one-time secret, and only on the parts of the member's pod the member agreed to when they installed the application. It never lets a job change who may read a resource.

The job never holds a key. When a request is allowed, the proxy has the node's key service sign it with that application's key, and then sends it through the gate, which checks it again as it checks anyone from outside.

If the application declares a secret, such as a token for a service it needs, the same door hands it over once per run, after the node has recorded the release and only while the job is running. The door keeps no copy of the value.

If the node withdraws a job, or the proxy loses touch with the controller for more than five minutes, the door stops working: a revoked job is refused at once, and a proxy that cannot confirm what it may do refuses everything. After a job ends, the door stays open for five more minutes for one thing only: handing in its result, and a job that hands in results over and over is slowed down to a few at a time.

## NODE-07.1 What the proxy touches

```mermaid
flowchart TB
    subgraph flags["flags, defaults"]
        FC["controller socket /run/proxy/proxy.sock<br/>crates/stratum-pod-proxy/src/main.rs:26"]
        FS["signer socket /run/signer-app/signer-app.sock<br/>crates/stratum-pod-proxy/src/main.rs:29"]
        FG["gate gate-proxy-listener port 7462,<br/>resolved at each connection<br/>crates/stratum-pod-proxy/src/main.rs:32"]
        FL["lease dir /run/leases<br/>crates/stratum-pod-proxy/src/main.rs:35"]
    end
    SS["stop-signal handlers installed first<br/>crates/stratum-pod-proxy/src/main.rs:61"]
    ST["start: lease dir must be a directory,<br/>boot identifier drawn<br/>crates/stratum-pod-proxy/src/lib.rs:363"]
    PO["poller spawned, no socket bound yet<br/>crates/stratum-pod-proxy/src/lib.rs:385"]
    LS["one socket per listed lease,<br/>LEASE/pod.sock<br/>crates/stratum-pod-proxy/src/lib.rs:299"]
    CT["controller, view, results and secret release<br/>crates/stratum-pod-proxy/src/lib.rs:373"]
    SG["signer, AppClient sign and release_secret<br/>crates/stratum-pod-proxy/src/lib.rs:375"]
    GT["gate proxy listener over TCP<br/>crates/stratum-pod-proxy/src/lib.rs:374"]
    SD["on stop: ended leases' directories removed,<br/>running leases' kept<br/>crates/stratum-pod-proxy/src/lib.rs:324"]
    flags --> SS --> ST --> PO
    PO --> CT
    PO --> LS
    LS --> SG
    LS --> GT
    LS --> CT
    LS -.-> SD
```

**What it shows.** Four flags and no configuration file; clocks and limits are fixed in code (`crates/stratum-pod-proxy/src/main.rs:7`). `start` checks only the lease directory and draws a boot identifier; it binds nothing and contacts nothing until the poller's first answer lists a lease (`crates/stratum-pod-proxy/src/lib.rs:362`). The binary installs its SIGTERM and SIGINT handlers before it starts, so a stop that arrives at any later time is held until the wait and reaches the shutdown (`crates/stratum-pod-proxy/src/main.rs:59`, `crates/stratum-pod-proxy/src/main.rs:81`). Shutdown aborts the poller and the accept loops, removes the directory of each lease the view lists as `ended`, and leaves the directories of running leases for the next process (`crates/stratum-pod-proxy/src/lib.rs:337`, `crates/stratum-pod-proxy/src/lib.rs:324`). Dropping the handle only stops the tasks and removes nothing (`crates/stratum-pod-proxy/src/lib.rs:347`).

**Why it is this way.** The contract gives the proxy nothing durable: its lease view, the lease sockets and the application socket's client (`docs/expectations/step-3b.md:97`). The gate address is resolved per connection because the gate's address on `proxy-gate` may change across a gate restart (`crates/stratum-pod-proxy/src/main.rs:32`). Removing ended directories at stop came from the 3b-2 host trial, which found one left behind that blocked the host script's `undo` (`docs/expectations/step-3b.md:856`).

**Invariant:** a stop signal is never lost between process start and the proxy's wait, because the handlers exist before the proxy binds anything (`crates/stratum-pod-proxy/src/main.rs:61`, `crates/stratum-pod-proxy/src/main.rs:74`).

**Debt:** the proxy reports nothing of the signer's or the gate's reachability; `start` checks only the lease directory (`crates/stratum-pod-proxy/src/lib.rs:363`).

## NODE-07.2 The lease view long poll

```mermaid
sequenceDiagram
    participant PL as poller<br/>crates/stratum-pod-proxy/src/poller.rs:165
    participant CT as controller proxy.sock<br/>crates/stratum-work-wire/src/proxy.rs:25
    participant VW as ViewState.apply<br/>crates/stratum-pod-proxy/src/view.rs:115
    PL->>PL: monotonic reading taken before sending (crates/stratum-pod-proxy/src/poller.rs:180)
    PL->>CT: GET leases with proxy boot, epoch and after once applied, wait 30, pod_auth_refused (crates/stratum-work-wire/src/proxy.rs:110)
    CT-->>PL: LeaseView, epoch, rev, lease_secs, origin, leases with their secret names (crates/stratum-work-wire/src/proxy.rs:253)
    PL->>PL: past the 45 s deadline, discarded and renews nothing (crates/stratum-pod-proxy/src/poller.rs:90)
    PL->>PL: origin well formed, no lease listed twice, lease_secs at most 300 (crates/stratum-pod-proxy/src/view.rs:44)
    PL->>VW: apply the held view (crates/stratum-pod-proxy/src/poller.rs:190)
    VW->>VW: replace when none, another epoch, or rev at or above (crates/stratum-pod-proxy/src/view.rs:117)
    VW->>VW: lease_until = sent + lease_secs (crates/stratum-pod-proxy/src/view.rs:122)
    PL->>PL: bind sockets for new leases, remove dropped ones, NODE-07.3 (crates/stratum-pod-proxy/src/poller.rs:196)
    PL->>PL: report the new revision only when every listed lease has its socket (crates/stratum-pod-proxy/src/poller.rs:198)
    PL->>PL: on failure back off from 100 ms doubling to 5 s (crates/stratum-pod-proxy/src/poller.rs:230)
```

**What it shows.** The view lease runs from the moment the poll was sent, on a monotonic clock, and an answer that arrives after the 45 s deadline renews nothing (`crates/stratum-pod-proxy/src/lib.rs:124`, `crates/stratum-pod-proxy/src/poller.rs:90`). An older revision in the same epoch is ignored and renews nothing (`crates/stratum-pod-proxy/src/view.rs:120`). A failed poll keeps the held view, whose lease simply runs down (`crates/stratum-pod-proxy/src/poller.rs:18`). The query reports the revision applied only after every lease it lists has a bound socket (`crates/stratum-pod-proxy/src/poller.rs:198`). Each applied answer also prunes the per-key buckets and the per-lease result state of whatever the view no longer lists (`crates/stratum-pod-proxy/src/poller.rs:191`, `crates/stratum-pod-proxy/src/poller.rs:192`).

**Why it is this way.** The contract makes the view a long poll and a lease, with the gate's numbers: 30 s wait, one deadline covering head and body, a late answer renews nothing, 300 s lease from the send, 5 s backoff cap (`docs/expectations/step-3b.md:362`). Contract revision 2 defines "the proxy holds a lease" as a later poll carrying an applied revision at or above the one that listed it, and has the proxy create the socket before that poll (`docs/expectations/step-3b.md:821`), which the wire type states (`crates/stratum-work-wire/src/proxy.rs:70`). The cumulative `pod_auth_refused` count travels the same way (`crates/stratum-work-wire/src/proxy.rs:71`).

**Invariant:** with no view, or with `now` at or past `lease_until`, every lease is expired and every job request on it is 503 `lease_expired` (`crates/stratum-pod-proxy/src/view.rs:136`, `crates/stratum-pod-proxy/src/handler.rs:106`).

**Debt:** the 45 s deadline is enforced twice, by a timer and by a clock comparison, so only an injected test clock can produce a late answer (`crates/stratum-pod-proxy/src/poller.rs:87`, `crates/stratum-pod-proxy/src/poller.rs:90`).

**Drift (contract vs code):** the contract's table of the view's answer lists lease states `claimed` and `started` only and no secret names (`docs/expectations/step-3b.md:504`); the wire type has a third state, `ended`, and a `secrets` list (`crates/stratum-work-wire/src/proxy.rs:201`, `crates/stratum-work-wire/src/proxy.rs:235`). The `ended` state is in the contract's revision log (`docs/expectations/step-3b.md:822`).

## NODE-07.3 Lease sockets: made, served, removed

```mermaid
flowchart TB
    L["lease listed with no live accept task<br/>crates/stratum-pod-proxy/src/poller.rs:119"]
    D{"LEASE entry exists?<br/>crates/stratum-pod-proxy/src/sockets.rs:45"}
    DK["directory kept, it may be pinned by<br/>a running container's mount<br/>crates/stratum-pod-proxy/src/sockets.rs:46"]
    DN["not a directory: refused<br/>crates/stratum-pod-proxy/src/sockets.rs:47"]
    DC["mkdir, then chmod 0750<br/>crates/stratum-pod-proxy/src/sockets.rs:53"]
    SK["stale socket removed, other file refused,<br/>bind, chmod 0660<br/>crates/stratum-pod-proxy/src/sockets.rs:58"]
    AL["accept loop, 16 connections, one task each<br/>crates/stratum-pod-proxy/src/sockets.rs:125"]
    UN["lease no longer listed: accept task aborted<br/>crates/stratum-pod-proxy/src/poller.rs:142"]
    RM["unlink socket, rmdir, never recursive<br/>crates/stratum-pod-proxy/src/sockets.rs:80"]
    SW["first applied answer: also remove every<br/>canonical LEASE dir not listed<br/>crates/stratum-pod-proxy/src/poller.rs:147"]
    EN["at stop: each lease the view lists as ended<br/>crates/stratum-pod-proxy/src/lib.rs:325"]
    L --> D
    D -- "directory" --> DK --> SK
    D -- "other" --> DN
    D -- "none" --> DC --> SK
    SK --> AL
    UN --> RM
    SW --> RM
    EN --> RM
```

**What it shows.** Directory and socket are both re-moded after creation, because the umask is not trusted (`crates/stratum-pod-proxy/src/sockets.rs:31`, `crates/stratum-pod-proxy/src/sockets.rs:34`, `crates/stratum-pod-proxy/src/sockets.rs:60`). A connection beyond 16 on one socket is closed unread (`crates/stratum-pod-proxy/src/sockets.rs:139`). A lease that leaves the view loses its accept loop, its socket and its directory (`crates/stratum-pod-proxy/src/poller.rs:154`). At start, only directories named by a canonical lease identifier and absent from the first answer are removed (`crates/stratum-pod-proxy/src/sockets.rs:113`); later answers remove only what this process bound (`crates/stratum-pod-proxy/src/poller.rs:107`). At stop, the same removal runs for the leases the view still lists as `ended` and nothing else (`crates/stratum-pod-proxy/src/lib.rs:324`, `crates/stratum-pod-proxy/src/lib.rs:328`).

**Why it is this way.** The `chmod` after `bind()` is a contract requirement on the proxy and the runner (`docs/expectations/step-3b.md:128`). Contract revision 2 has the proxy remove a lease directory once the lease has left the view and, at start, only directories absent from its first successful answer, so a container still running across a proxy restart keeps its mount (`docs/expectations/step-3b.md:822`). Revision 3 adds the removal of ended leases' directories at stop (`docs/expectations/step-3b.md:856`).

**Debt:** the start-up sweep is spent on the first applied answer even when a bind in that answer failed (`crates/stratum-pod-proxy/src/poller.rs:197`).

## NODE-07.4 The order a job's pod request is decided in

> **Superseded** by NODE-07.9 at 9e4b109 (frozen at 7b9c652).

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

**What it shows.** Each connection carries one request; a refusal is written, then the connection is closed after a 500 ms linger (`crates/stratum-pod-proxy/src/handler.rs`, `crates/stratum-pod-proxy/src/lib.rs` at 7b9c652). The lease looked up is the one whose socket the request arrived on, so a secret is compared only with that lease's hash (`crates/stratum-pod-proxy/src/view.rs`, `crates/stratum-work-wire/src/lease.rs` at 7b9c652). The longest matching container grant governs a path (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652), and an ACL path or another owner's pod is refused whatever the grant says (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652). The lease is checked again after the body, on the view held then (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652). Every message is fixed text; nothing from the request is echoed (`crates/stratum-pod-proxy/src/respond.rs` at 7b9c652).

**Why it is this way.** The contract's proxy section fixes the decisions and their codes (line 335 of `docs/expectations/step-3b.md` at 7b9c652); revision 2 added the proxy's own 401, 408, 413 and 400 to "What a job sees" and refused any query string on a lease socket's pod route (`docs/expectations/step-3b.md` at 7b9c652). `max_body_bytes` in the view is already the smaller of the manifest's figure and the node's pod body limit, computed by the controller (`crates/stratum-work-wire/src/proxy.rs` at 7b9c652).

**Tension (contract vs code):** the contract has the 429 checked when the head arrives, before the body (`docs/expectations/step-3b.md` at 7b9c652); the code takes the tokens before the reservation, so a request then refused 503 `busy` has spent its tokens (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652).

**Drift (doc vs code):** the shared error code's documentation says `lease_expired` also covers a lease whose deadline has passed (`crates/stratum-node-core/src/error_code.rs` at 7b9c652); the proxy answers a passed deadline with 403 `lease_revoked` (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652).

## NODE-07.5 Signing and forwarding, and what comes back

> **Superseded** by NODE-07.10 at 9e4b109 (frozen at 7b9c652).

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

**What it shows.** The job's own `Authorization` is never forwarded, logged or formatted (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652). `Host` is the node's canonical authority (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652), and `Content-Length` is generated for a `PUT` only (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652). A pod server 401, recognised by its `Nostr realm="Solid"` challenge, becomes a retryable 503 and raises the counter the controller reports in readiness (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652); the gate's own 401 is relayed unchanged and logged as a fault (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652). The reservation is released only after the relay ends (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652).

**Why it is this way.** Revision 1 relays a pod server 401 as a retryable 503, because the pod server's replay guard answers 401 when it is full (`docs/expectations/step-3b.md` at 7b9c652). The proxy reuses the gate's exchange and its 60 s upstream timeout so it never retries an upstream write (`crates/stratum-pod-proxy/src/lib.rs` at 7b9c652).

**Tension (contract vs code):** the contract lists `no_window` as a 403 code (line 558 of `docs/expectations/step-3b.md` at 7b9c652); the proxy maps the signer's `no_window` to 503 `lease_starting`, retryable (`crates/stratum-pod-proxy/src/handler.rs`, `crates/stratum-pod-proxy/src/respond.rs` at 7b9c652).

## NODE-07.6 The result route

```mermaid
sequenceDiagram
    participant JB as job
    participant HD as result_route<br/>crates/stratum-pod-proxy/src/handler.rs:583
    participant LM as result bucket and held answers
    participant CT as controller proxy.sock<br/>crates/stratum-work-wire/src/proxy.rs:27
    JB->>HD: POST /_lease/v1/result with the secret (crates/stratum-work-wire/src/proxy.rs:29)
    HD->>HD: claimed, started or ended lease, no state or deadline check, no token (crates/stratum-pod-proxy/src/handler.rs:154)
    HD->>HD: Content-Length required, at most 64 KiB (crates/stratum-pod-proxy/src/handler.rs:589)
    HD->>HD: reservation, else 503 busy (crates/stratum-pod-proxy/src/handler.rs:595)
    HD->>LM: one token from this lease's result bucket, else 429 with Retry-After, before the body (crates/stratum-pod-proxy/src/handler.rs:599)
    HD->>HD: body within 10 s stall and 60 s, else 408 (crates/stratum-pod-proxy/src/handler.rs:603)
    HD->>HD: lease looked up again, body not a result is 400, resource over 1024 bytes is 400 (crates/stratum-pod-proxy/src/handler.rs:606)
    HD->>LM: a final answer already held for this very result (crates/stratum-pod-proxy/src/handler.rs:620)
    LM-->>HD: held, written again without asking the controller (crates/stratum-pod-proxy/src/handler.rs:622)
    HD->>CT: POST results, unsigned, lease taken from the socket (crates/stratum-pod-proxy/src/handler.rs:638)
    CT-->>HD: acknowledgement or refusal (crates/stratum-pod-proxy/src/handler.rs:641)
    HD->>LM: keep it when final and small, 200, or 409 once started or ended (crates/stratum-pod-proxy/src/handler.rs:643)
    HD-->>JB: answer, then close
```

**What it shows.** The result carries the job's outcome, one of `created`, `existing`, `conflict`, `insufficient_storage` and `not_granted` (`crates/stratum-work-wire/src/proxy.rs:279`); the proxy adds the lease from the socket the report arrived on, so a job cannot report for another lease (`crates/stratum-pod-proxy/src/handler.rs:618`, `crates/stratum-work-wire/src/proxy.rs:363`). Everything that can be refused for pressure is refused before the body is read: no length, an oversize one, no capacity, an empty bucket (`crates/stratum-pod-proxy/src/handler.rs:589`, `crates/stratum-pod-proxy/src/handler.rs:599`). The bucket holds 5 results and refills one every 10 s, and it outlives the lease by the 300 s an ended lease keeps its route, so one lease sends the controller at most 5 plus 30 results in that time (`crates/stratum-pod-proxy/src/limits.rs:23`, `crates/stratum-pod-proxy/src/limits.rs:31`, `crates/stratum-pod-proxy/src/limits.rs:350`). A repeat of a result the controller has already answered finally is answered by the proxy: 200 always, 409 only once the lease is `started` or `ended` in the view, and only for an answer of at most 4096 bytes, at most 4 answers a lease (`crates/stratum-pod-proxy/src/handler.rs:677`, `crates/stratum-pod-proxy/src/limits.rs:36`, `crates/stratum-pod-proxy/src/limits.rs:41`). A kept answer is dropped with its lease when the view stops listing it (`crates/stratum-pod-proxy/src/limits.rs:217`). Any other controller answer is relayed through the same field filter as a pod answer, and the route is not retried (`crates/stratum-pod-proxy/src/handler.rs:644`).

**Why it is this way.** Contract revision 2 has the view list leases ended in the last 300 s as `ended`, and the proxy serve only the result route on them, so a result resubmitted after a proxy restart still reaches the controller's stored acknowledgement (`docs/expectations/step-3b.md:822`, `crates/stratum-work-wire/src/proxy.rs:51`). Revision 3 adds the per-lease limit, the 1,024-byte bound on `resource` and the proxy's own repeat answers, after an outside review found that a hostile job could contend the store's write lock and put arbitrary text in the audit log (`docs/expectations/step-3b.md:858`). The bound on `resource` is the controller's own bound on a pod path it will record (`crates/stratum-pod-proxy/src/handler.rs:565`).

**Invariant:** a result that would be refused for lack of capacity, or for an empty result bucket, is refused before its body is read (`crates/stratum-pod-proxy/src/handler.rs:595`, `crates/stratum-pod-proxy/src/handler.rs:603`).

**Invariant:** the report sent to the controller always names the lease of the socket, whatever the body says, because the job's body has no lease member and refuses unknown ones (`crates/stratum-work-wire/src/proxy.rs:349`, `crates/stratum-work-wire/src/proxy.rs:363`).

**Debt:** after the body, the result route looks the lease up again but does not compare the secret hash a second time, as the pod route does (`crates/stratum-pod-proxy/src/handler.rs:606`, `crates/stratum-pod-proxy/src/handler.rs:239`).

**Drift (doc vs code):** the crate's guide describes the result route as needing the lease, the secret, a length of at most 64 KiB, a reservation and the body, and says nothing of the result bucket, the `resource` bound or the held answers (`docs/crates/stratum-pod-proxy.md:39`); the route's own documentation lists them (`crates/stratum-pod-proxy/src/handler.rs:575`).

## NODE-07.7 Limits per lease and for the whole proxy

> **Superseded** by NODE-07.11 at 9e4b109 (frozen at 7b9c652).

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

**What it shows.** Neither bucket is charged unless both have a token (`crates/stratum-pod-proxy/src/limits.rs` at 7b9c652). A reservation holds its lease's slot, a total slot and the declared body length until dropped (`crates/stratum-pod-proxy/src/limits.rs` at 7b9c652). The figures are constants, not flags (`crates/stratum-pod-proxy/src/limits.rs` at 7b9c652).

**Why it is this way.** Revision 1 moves rate limiting off the signer and onto the gate and the proxy, with the proxy limiting each application key (`docs/expectations/step-3b.md` at 7b9c652). The proxy's body budget and connection count match the gate's proxy listener ceilings, 16 connections and 128 MiB, so the gate bounds a compromised proxy whatever the proxy does (`crates/stratum-gate/src/lib.rs` at 7b9c652).

**Invariant:** a request is never signed before its body has been read in full within the bounds and the lease checked a second time (`crates/stratum-pod-proxy/src/handler.rs` at 7b9c652).

## NODE-07.8 The test doubles for the internal sockets

```mermaid
flowchart TB
    TS["testing module behind a feature<br/>crates/stratum-work-wire/src/lib.rs:33"]
    SR["ScriptedRunner serves runner.sock<br/>from an in-memory model<br/>crates/stratum-work-wire/src/testing.rs:231"]
    SP["ScriptedProxy polls proxy.sock as the proxy does<br/>crates/stratum-work-wire/src/testing.rs:1064"]
    AP["remembers each answer's epoch and rev<br/>as applied<br/>crates/stratum-work-wire/src/testing.rs:1134"]
    RP["report posts a ResultReport<br/>crates/stratum-work-wire/src/testing.rs:1153"]
    PL["ProxyLoop keeps polling in the background<br/>crates/stratum-work-wire/src/testing.rs:1166"]
    TS --> SR
    TS --> SP --> AP
    SP --> RP
    SP --> PL
```

**What it shows.** Two doubles on plain threads let the controller's work engine be tested without the real runner or proxy: one answers the runner routes from a model, one polls the lease view and posts results (`crates/stratum-work-wire/src/testing.rs:8`, `crates/stratum-work-wire/src/testing.rs:12`).

**Why it is this way.** The wire crate is shared by the controller, the proxy and the runner, so its doubles test the controller against the same types the real processes speak (`docs/expectations/step-3b.md:829`).

**Debt:** the double applies a revision as soon as it is answered, unlike the real proxy, which reports it only after binding every listed socket (`crates/stratum-work-wire/src/testing.rs:1134`, `crates/stratum-pod-proxy/src/poller.rs:198`); a test that needs the bind ordering must use the real proxy.

**Debt:** the double's report posts straight to the controller, so a test of a job's retries sees neither the real proxy's result bucket nor its held answers (`crates/stratum-work-wire/src/testing.rs:1153`, `crates/stratum-pod-proxy/src/handler.rs:599`, `crates/stratum-pod-proxy/src/handler.rs:620`).

## NODE-07.9 The order a job's pod request is decided in

```mermaid
flowchart TB
    H{"head within 10 s, strict grammar?<br/>crates/stratum-pod-proxy/src/handler.rs:129"}
    LU{"lease in a current view?<br/>crates/stratum-pod-proxy/src/handler.rs:140"}
    SE{"Bearer secret, 64 hex, hash equal<br/>in constant time?<br/>crates/stratum-pod-proxy/src/handler.rs:114"}
    Q{"no query string?<br/>crates/stratum-pod-proxy/src/handler.rs:148"}
    RT{"POST result path, secrets prefix,<br/>or under /pods/?<br/>crates/stratum-pod-proxy/src/handler.rs:154"}
    RS["result route, NODE-07.6<br/>crates/stratum-pod-proxy/src/handler.rs:583"]
    SR["secret route, NODE-07.12<br/>crates/stratum-pod-proxy/src/handler.rs:274"]
    ST{"lease started and before its deadline?<br/>crates/stratum-pod-proxy/src/handler.rs:171"}
    ME{"GET, HEAD, PUT or DELETE?<br/>crates/stratum-pod-proxy/src/handler.rs:215"}
    GR{"owner's pod, not an ACL,<br/>inside a granted container?<br/>crates/stratum-pod-proxy/src/handler.rs:216"}
    GM{"method the container declares?<br/>crates/stratum-pod-proxy/src/handler.rs:217"}
    SZ{"declared length within max_body_bytes?<br/>crates/stratum-pod-proxy/src/handler.rs:221"}
    TK{"key and all-keys tokens?<br/>crates/stratum-pod-proxy/src/handler.rs:228"}
    RV{"per-lease, total and body budget reserved?<br/>crates/stratum-pod-proxy/src/handler.rs:224"}
    BD{"body read, 10 s stall, 60 s whole?<br/>crates/stratum-pod-proxy/src/handler.rs:233"}
    L2{"same secret hash, still started<br/>and in time on a fresh view?<br/>crates/stratum-pod-proxy/src/handler.rs:238"}
    SN["sign and forward, NODE-07.10<br/>crates/stratum-pod-proxy/src/handler.rs:244"]
    F400["400 bad_request<br/>crates/stratum-pod-proxy/src/respond.rs:61"]
    F503["503 lease_expired<br/>crates/stratum-pod-proxy/src/respond.rs:93"]
    F403["403 lease_revoked or outside_grant<br/>crates/stratum-node-core/src/error_code.rs:97"]
    F401["401 unauthorized<br/>crates/stratum-pod-proxy/src/respond.rs:77"]
    F404["404 not_found<br/>crates/stratum-pod-proxy/src/respond.rs:65"]
    F405["405<br/>crates/stratum-pod-proxy/src/respond.rs:69"]
    F413["413<br/>crates/stratum-pod-proxy/src/respond.rs:89"]
    F429["429 rate_limited, Retry-After<br/>crates/stratum-pod-proxy/src/respond.rs:117"]
    FBZ["503 busy, Retry-After 1<br/>crates/stratum-pod-proxy/src/respond.rs:113"]
    F408["408<br/>crates/stratum-pod-proxy/src/respond.rs:81"]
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
    RT -- "secret" --> SR
    RT -- "other" --> F404
    RT -- "pod" --> ST
    ST -- "ended or past deadline" --> F403
    ST -- "claimed" --> FSTART["503 lease_starting<br/>crates/stratum-pod-proxy/src/handler.rs:174"]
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

**What it shows.** Each connection carries one request; a refusal is written, then the connection is closed after a 500 ms linger (`crates/stratum-pod-proxy/src/handler.rs:80`, `crates/stratum-pod-proxy/src/lib.rs:175`). The lease looked up is the one whose socket the request arrived on, so a secret is compared only with that lease's hash (`crates/stratum-pod-proxy/src/view.rs:4`, `crates/stratum-work-wire/src/lease.rs:126`). The longest matching container grant governs a path (`crates/stratum-pod-proxy/src/handler.rs:202`), and an ACL path or another owner's pod is refused whatever the grant says (`crates/stratum-pod-proxy/src/handler.rs:192`). The lease is checked again after the body, on the view held then (`crates/stratum-pod-proxy/src/handler.rs:238`, `crates/stratum-pod-proxy/src/handler.rs:239`). Every message is fixed text; nothing from the request is echoed (`crates/stratum-pod-proxy/src/respond.rs:3`). The dispatch now has three arms, the result route, the secret route and the pod route, and any other path is 404 (`crates/stratum-pod-proxy/src/handler.rs:154`, `crates/stratum-pod-proxy/src/handler.rs:166`).

**Why it is this way.** The contract's proxy section fixes the decisions and their codes (`docs/expectations/step-3b.md:347`); revision 2 added the proxy's own 401, 408, 413 and 400 to "What a job sees" and refused any query string on a lease socket's pod route (`docs/expectations/step-3b.md:834`, `docs/expectations/step-3b.md:826`). `max_body_bytes` in the view is already the smaller of the manifest's figure and the node's pod body limit, computed by the controller (`crates/stratum-work-wire/src/proxy.rs:226`).

**Invariant:** a request refused for lack of capacity spends no tokens. The proxy reserves capacity before charging either rate bucket (`crates/stratum-pod-proxy/src/handler.rs:224`, `crates/stratum-pod-proxy/src/handler.rs:228`), as the contract's revision 2 states (`docs/expectations/step-3b.md:838`).

**Drift (doc vs code):** the crate's guide lists the token check before the reservation and says in its known limits that a request refused `busy` has spent its tokens (`docs/crates/stratum-pod-proxy.md:59`); the code reserves first and takes tokens after (`crates/stratum-pod-proxy/src/handler.rs:224`, `crates/stratum-pod-proxy/src/handler.rs:228`).

**Drift (doc vs doc):** the crate's guide says the shared error code's documentation describes a passed lease deadline under `lease_expired` (`docs/crates/stratum-pod-proxy.md:60`); that documentation now describes `lease_expired` as the proxy holding no live view, and the proxy still answers a passed deadline 403 `lease_revoked` (`crates/stratum-node-core/src/error_code.rs:114`, `crates/stratum-pod-proxy/src/handler.rs:177`).

## NODE-07.10 Signing and forwarding, and what comes back

```mermaid
sequenceDiagram
    participant HD as pod_route<br/>crates/stratum-pod-proxy/src/handler.rs:206
    participant SG as signer AppClient.sign<br/>crates/stratum-pod-proxy/src/handler.rs:449
    participant GT as gate proxy listener<br/>crates/stratum-pod-proxy/src/handler.rs:246
    HD->>HD: URL = canonical origin + path, payload hash only for PUT (crates/stratum-pod-proxy/src/handler.rs:457)
    HD->>SG: sign with the lease's app key, on a blocking thread (crates/stratum-pod-proxy/src/handler.rs:464)
    SG-->>HD: signed header or signer refusal (docs/expectations/step-3b.md:530)
    HD->>HD: map no_window to 503 lease_starting (crates/stratum-pod-proxy/src/handler.rs:483)
    HD->>HD: request from parsed parts, signer's Authorization, Content-Type, If-Match, If-None-Match (crates/stratum-pod-proxy/src/handler.rs:500)
    HD->>GT: one exchange, 60 s, no retry (crates/stratum-pod-proxy/src/lib.rs:170)
    GT-->>HD: answer, or timeout 504, other failure 502 (crates/stratum-pod-proxy/src/handler.rs:530)
    HD->>HD: 401 with the pod server's challenge and empty body, counted, 503 pod_auth_refused (crates/stratum-pod-proxy/src/handler.rs:250)
    HD->>HD: relay content-type, content-length, etag, retry-after only, then close (crates/stratum-pod-proxy/src/handler.rs:59)
```

**What it shows.** The job's own `Authorization` is never forwarded, logged or formatted (`crates/stratum-pod-proxy/src/handler.rs:32`). `Host` is the node's canonical authority (`crates/stratum-pod-proxy/src/handler.rs:525`), and `Content-Length` is generated for a `PUT` only (`crates/stratum-pod-proxy/src/handler.rs:518`). A pod server 401, recognised by its `Nostr realm="Solid"` challenge, becomes a retryable 503 and raises the counter the controller reports in readiness (`crates/stratum-pod-proxy/src/handler.rs:62`, `crates/stratum-pod-proxy/src/handler.rs:252`); the gate's own 401 is relayed unchanged and logged as a fault (`crates/stratum-pod-proxy/src/handler.rs:256`). The reservation is released only after the relay ends (`crates/stratum-pod-proxy/src/handler.rs:562`).

**Why it is this way.** Revision 1 relays a pod server 401 as a retryable 503, because the pod server's replay guard answers 401 when it is full (`docs/expectations/step-3b.md:810`). The proxy reuses the gate's exchange and its 60 s upstream timeout so it never retries an upstream write (`crates/stratum-pod-proxy/src/lib.rs:36`).

The contract specifies how the proxy translates the signer's closed-window refusal into a retryable response (`docs/expectations/step-3b.md:838`), and its list of error codes now says so beside the code (`docs/expectations/step-3b.md:571`).

**Invariant:** nothing the job sends reaches the gate except the method, the path, the body and three named headers, because the upstream request is built from parsed parts only (`crates/stratum-pod-proxy/src/handler.rs:508`, `crates/stratum-pod-proxy/src/handler.rs:509`).

**Drift (doc vs code):** the crate's guide lists, as a known limit, that the contract has `no_window` as 403 where the proxy answers a retryable 503 (`docs/crates/stratum-pod-proxy.md:61`); the contract's list of error codes now records the mapping (`docs/expectations/step-3b.md:571`).

## NODE-07.11 Limits per lease and for the whole proxy

```mermaid
flowchart TB
    subgraph tokens["token buckets, all or nothing"]
        K["per application key, 10 a second, burst 20<br/>crates/stratum-pod-proxy/src/limits.rs:73"]
        A["all keys together, 20 a second, burst 20<br/>crates/stratum-pod-proxy/src/limits.rs:75"]
    end
    subgraph res["reservations, released after the relay"]
        PL["2 in flight per lease<br/>crates/stratum-pod-proxy/src/limits.rs:70"]
        TT["16 in flight in total<br/>crates/stratum-pod-proxy/src/limits.rs:71"]
        BB["128 MiB of bodies<br/>crates/stratum-pod-proxy/src/limits.rs:72"]
    end
    subgraph rr["result route, one set for each lease"]
        RB["result bucket, burst 5, one more every 10 s<br/>crates/stratum-pod-proxy/src/limits.rs:171"]
        HA["held answers, at most 4, each at most 4096 bytes<br/>crates/stratum-pod-proxy/src/limits.rs:204"]
    end
    CS["16 connections per socket<br/>crates/stratum-pod-proxy/src/limits.rs:77"]
    FG["buckets of keys no longer in the view forgotten<br/>crates/stratum-pod-proxy/src/poller.rs:191"]
    FL["result state of leases no longer in the view forgotten<br/>crates/stratum-pod-proxy/src/poller.rs:192"]
    CS --> res --> tokens
    res --> rr
    FG -.-> tokens
    FL -.-> rr
```

**What it shows.** Neither bucket is charged unless both have a token (`crates/stratum-pod-proxy/src/limits.rs:153`). A reservation holds its lease's slot, a total slot and the declared body length until dropped (`crates/stratum-pod-proxy/src/limits.rs:225`, `crates/stratum-pod-proxy/src/limits.rs:263`). The figures are constants, not flags (`crates/stratum-pod-proxy/src/limits.rs:43`). The result bucket is the gate's token bucket run at a tenth of its speed, by dividing the monotonic reading by the refill period, and a refusal states its wait rounded up to a whole period so a job is never told to return too early (`crates/stratum-pod-proxy/src/limits.rs:112`, `crates/stratum-pod-proxy/src/limits.rs:181`). A held answer is stored only for a lease that has already taken a result token (`crates/stratum-pod-proxy/src/limits.rs:206`).

**Why it is this way.** Revision 1 moves rate limiting off the signer and onto the gate and the proxy, with the proxy limiting each application key (`docs/expectations/step-3b.md:810`). The proxy's body budget and connection count match the gate's proxy listener ceilings, 16 connections and 128 MiB, so the gate bounds a compromised proxy whatever the proxy does (`crates/stratum-gate/src/lib.rs:388`, `crates/stratum-gate/src/lib.rs:394`). The result limits answer an outside review of the result route (`docs/expectations/step-3b.md:858`).

**Invariant:** a request is never signed before its body has been read in full within the bounds and the lease checked a second time (`crates/stratum-pod-proxy/src/handler.rs:238`, `crates/stratum-pod-proxy/src/handler.rs:244`).

**Invariant:** the most results one lease can send the controller in the 300 s an ended lease keeps its route is the burst plus one a refill period, however often the job asks (`crates/stratum-pod-proxy/src/limits.rs:350`).

## NODE-07.12 The secret route

```mermaid
sequenceDiagram
    participant JB as job
    participant HD as secret_route<br/>crates/stratum-pod-proxy/src/handler.rs:274
    participant CT as controller proxy.sock<br/>crates/stratum-work-wire/src/proxy.rs:33
    participant SG as signer application socket<br/>crates/stratum-signer/src/client.rs:481
    JB->>HD: GET /_lease/v1/secrets/name with the lease secret (crates/stratum-work-wire/src/proxy.rs:37)
    HD->>HD: a method other than GET is 405 (crates/stratum-pod-proxy/src/handler.rs:282)
    HD->>HD: lease started and in time, claimed is 503 lease_starting, ended or late is 403 (crates/stratum-pod-proxy/src/handler.rs:285)
    HD->>HD: name well formed and listed in the lease's view, else 404 (crates/stratum-pod-proxy/src/handler.rs:286)
    HD->>HD: one reservation with no body, one token of the key (crates/stratum-pod-proxy/src/handler.rs:291)
    HD->>HD: view looked up again, same secret hash, state again (crates/stratum-pod-proxy/src/handler.rs:301)
    HD->>CT: POST secrets release with lease and name (crates/stratum-pod-proxy/src/handler.rs:308)
    CT-->>HD: 200, 404, 409 secret_released, other 409 lease_revoked, else 503 secret_unavailable (crates/stratum-pod-proxy/src/handler.rs:342)
    HD->>SG: release_secret on a blocking thread, only after the controller said 200 (crates/stratum-pod-proxy/src/handler.rs:360)
    SG-->>HD: the value, or a refusal mapped for the job (crates/stratum-pod-proxy/src/handler.rs:395)
    HD-->>JB: 200 octet-stream, no-store, buffers cleared after writing (crates/stratum-pod-proxy/src/handler.rs:370)
```

**What it shows.** The proxy holds no secret and decides nothing about one: it checks what it can see, the lease state and a name its view lists, then asks the controller, which re-checks the lease and writes `secret.released` before it answers 200, and only then the signer (`crates/stratum-pod-proxy/src/handler.rs:265`, `crates/stratum-work-wire/src/proxy.rs:238`). The names in the view are the manifest's declared secrets, and a name must also have the manifest's syntax (`crates/stratum-work-wire/src/proxy.rs:231`, `crates/stratum-node-core/src/app_secrets.rs:66`). Once the controller has been asked, a failure of the exchange, of the answer's body or of an unexpected status is 503 `secret_unavailable`, not a code a job retries, because the controller has recorded the release and a second ask would be refused `secret_released` for a value never received (`crates/stratum-pod-proxy/src/handler.rs:323`, `crates/stratum-pod-proxy/src/respond.rs:166`). The signer's refusals are mapped alike, with `key_disabled` 403, `no_secret` 404 and `secret_released` 409 as the job's own refusals (`crates/stratum-pod-proxy/src/handler.rs:396`). The controller's 409 body is read, up to 1024 bytes, for its code, so a lease that has already been given the value is told apart from a lease that is over (`crates/stratum-pod-proxy/src/handler.rs:333`, `crates/stratum-pod-proxy/src/handler.rs:345`). The value and the response buffer are zeroising buffers, dropped after the write (`crates/stratum-pod-proxy/src/handler.rs:370`, `crates/stratum-pod-proxy/src/handler.rs:382`).

**Why it is this way.** The contract's cases fix the order, the controller first and the signer second, and the codes (`docs/expectations/step-4f.md:294`). Once per lease and name is kept by the controller, not by the signer's memory, so a signer restart cannot give a second copy, at the price that a failure after the controller agreed uses the name up for that lease (`docs/expectations/step-4f.md:157`, `docs/expectations/step-4f.md:166`). A host run read a secret through a real lease socket and was refused on the second ask with 409 `secret_released` (`docs/evidence/step-4f/alpha18-host-run.md:27`).

**Invariant:** the signer is asked for a value only after the controller has answered 200 for this lease and name (`crates/stratum-pod-proxy/src/handler.rs:342`, `crates/stratum-pod-proxy/src/handler.rs:360`).

**Invariant:** the proxy keeps no copy of a value after answering: the signer's buffer is dropped once copied and the written buffer is cleared on drop (`crates/stratum-pod-proxy/src/handler.rs:378`, `crates/stratum-pod-proxy/src/handler.rs:382`, `crates/stratum-pod-proxy/Cargo.toml:27`).

**Tension (contract vs code):** the contract has the proxy answer 503 `secret_unavailable` for every failure once the controller has been asked (`docs/expectations/step-4f.md:157`); a signer call that does not complete, as a task failure, is answered 502 `bad_gateway`, which a job retries and then meets 409 `secret_released` (`crates/stratum-pod-proxy/src/handler.rs:365`, `crates/stratum-pod-proxy/src/handler.rs:367`).

**Drift (doc vs code):** the crate's guide says a controller 409 is `lease_revoked` (`docs/crates/stratum-pod-proxy.md:68`); the code reads the 409's code and answers `secret_released` when the controller says so, `lease_revoked` otherwise (`crates/stratum-pod-proxy/src/handler.rs:345`, `crates/stratum-pod-proxy/src/handler.rs:348`).

## NODE-07.13 Who holds what

```mermaid
flowchart TB
    subgraph hostile["job container, hostile, no network"]
        JOB["holds its lease secret<br/>and no key<br/>docs/expectations/step-3b.md:101"]
    end
    subgraph proxy["stratum-pod-proxy, proxy-gate network only"]
        LSK["one socket per lease,<br/>compares a secret only with that lease's hash<br/>crates/stratum-pod-proxy/src/handler.rs:141"]
        VIEW["lease view, secret hashes<br/>and secret names, no secrets<br/>crates/stratum-work-wire/src/proxy.rs:213"]
    end
    subgraph keys["holders of what the proxy lacks"]
        SIGN["signer holds every application key<br/>and every secret value<br/>docs/expectations/step-3b.md:96"]
        CTL["controller holds the lease records<br/>and writes secret.released<br/>crates/stratum-pod-proxy/src/handler.rs:307"]
        GATE["gate re-checks every signed request,<br/>16 connections, 128 MiB<br/>crates/stratum-gate/src/lib.rs:388"]
    end
    JOB -- "own socket only" --> LSK
    LSK --> VIEW
    LSK --> SIGN
    LSK --> CTL
    LSK --> GATE
```

**What it shows.** A container is assumed to try everything its mounts, its socket and its lease secret allow, so what it sends is parsed like bytes arriving on the gate's listener (`docs/expectations/step-3b.md:80`). A socket is reached only by a process into which its directory is mounted, and on a lease socket the job also presents the secret (`docs/expectations/step-3b.md:82`). The proxy holds nothing durable, reaches the gate's proxy listener, the signer's application socket and the controller's proxy socket, and its compromise yields signing for open windows within the grant, false results and refusals, never a key (`docs/expectations/step-3b.md:97`). Only the proxy mounts the signer's application socket (`docs/expectations/step-3b.md:100`).

**Why it is this way.** Authentication across the two daemons rests on mounts and the lease secret, never on peer credentials, because the peer credentials of a socket across them identify nothing (`docs/expectations/step-3b.md:82`).

**Invariant:** a presented secret is compared only with the hash of the lease whose socket carried it, so a secret from another lease's socket is refused (`crates/stratum-pod-proxy/src/handler.rs:140`, `crates/stratum-pod-proxy/src/handler.rs:141`).

**Invariant:** the proxy's shared state holds no key and no secret value: its signer is a client of a socket path, and its lease view holds hashes (`crates/stratum-pod-proxy/src/lib.rs:256`, `crates/stratum-pod-proxy/src/lib.rs:375`).
