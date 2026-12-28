---
id: NODE-04
title: The stratum-gate request filter
area: stratum
governing: [../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D03, D04, D08]
sources:
  - ../stratum/crates/stratum-gate/src/lib.rs
  - ../stratum/crates/stratum-gate/src/main.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-gate/src/http.rs
  - ../stratum/crates/stratum-gate/src/directory.rs
  - ../stratum/crates/stratum-gate/src/poller.rs
  - ../stratum/crates/stratum-gate/src/replay.rs
  - ../stratum/crates/stratum-gate/src/budget.rs
  - ../stratum/crates/stratum-gate/src/upstream.rs
  - ../stratum/crates/stratum-gate/src/log.rs
  - ../stratum/crates/stratum-gate/src/ratelimit.rs
  - ../stratum/crates/stratum-gate/src/clock.rs
  - ../stratum/crates/stratum-gate/src/wire.rs
  - ../stratum/crates/stratum-node-core/src/profile.rs
  - ../stratum/crates/stratum-node-core/src/admission.rs
  - ../stratum/deploy/compose.yml
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/gate/01-request-pipeline.md` (GT-01) and `docs/diagrams/gate/02-replay-rate-budgets-streaming.md` (GT-02)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-gate` is the unpublished crate and binary that owns the only listener a remote caller reaches (`crates/stratum-gate/src/lib.rs:1`). It holds no key, no database and no state volume: an in-memory copy of the member directory, a replay cache and a random boot identifier (`crates/stratum-gate/src/lib.rs:861`, `crates/stratum-gate/src/lib.rs:884`, `crates/stratum-gate/src/lib.rs:885`). It is trusted for three things only: the membership check, confining callers to pod and admission routes, and filtering headers (`docs/expectations/step-2.md:34`). The pod server verifies every signature and access rule again, and ADR D04 gives the gate its own binary so that controller restarts never interrupt pod traffic (`docs/design/ADR.md:10`).

Step 3a and Step 3b-1 add five things to the Step 2 gate. A `suspended` member is refused 403 `suspended` as requester and as owner, and both ends are judged again after the body, under the write permit's lock (`docs/expectations/step-3a.md:70`). One unsigned request is served: a `GET` or `HEAD` of a member's profile card, confined byte for byte to one path (`docs/expectations/step-3a.md:84`). A `PUT` to an owner the directory marks `over_quota` is 507 (`docs/expectations/step-3a.md:111`). The directory lists enabled application keys, which the gate admits only on a second listener meant for the pod proxy (`docs/expectations/step-3b.md:355`, `docs/expectations/step-3b.md:356`). Signed pod requests pass through token buckets per principal, for application keys together and for the node (`crates/stratum-gate/src/ratelimit.rs:6`). Step 3b-2 adds two more. The tenant routes are forwarded to `tenant.sock` for an `active` member, with a method table, a 64 KiB body bound and the controller left to verify the signature (`crates/stratum-gate/src/handler.rs:545`, `crates/stratum-gate/src/handler.rs:572`); and the member listener, like the proxy listener, takes a host name resolved once at start (`crates/stratum-gate/src/lib.rs:995`). The request grammar, the upstream exchange and the token buckets are public in a `wire` module for the pod proxy (`crates/stratum-gate/src/wire.rs:1`; NODE-07). Step 3b-2 is released in alpha.4 and exercised on the target host; NODE-04.18 draws its gate changes.

Read this topic to learn: the order in which `pod` and `admission` in `crates/stratum-gate/src/handler.rs` take their decisions; what the strict HTTP/1.1 reader refuses before any decision; how the member directory arrives by long poll and what a lease and an epoch do to it; how each member state is judged as requester, as owner and for the profile; how write permits, the pause and the taint rule let a backup or an archive know the gate is quiet; what the replay cache, the body budget and the rate limits reserve and when they give it back; what leaves for the pod server and what comes back; how the unsigned profile read is confined; and what one request log line holds.

Each connection runs on its own task under a 256-permit accept loop shared by both listeners, with at most 16 of the permits on the proxy listener (`crates/stratum-gate/src/lib.rs:902`, `crates/stratum-gate/src/lib.rs:925`). A request that passes every decision is forwarded once and never retried (`crates/stratum-gate/src/upstream.rs:140`). The directory client runs on a separate task for the life of the process (`crates/stratum-gate/src/lib.rs:901`).

Not covered here: the controller side of the directory, enforcement tracking and the tenant routes (NODE-03), the member lifecycle end to end (FLOW-04), the pod server's entrypoint (NODE-05), the Compose wiring (DEP-01), and the whole-system pictures (FLOW-03 for Step 2, FLOW-06 for Step 3). Every time-dependent rule reads one injected clock, with the directory lease on its monotonic reading (`crates/stratum-gate/src/clock.rs:20`).

## For the business

The gate is the front door of a node that has members. Everything arriving from outside goes through it, and it assumes every request is hostile whether or not it carries a signature. It lets through only two kinds of request: those addressed to a member's pod, and the few admission routes a new member uses to join. Everything else the pod server might offer is invisible from outside.

For a pod request it asks, in order and cheaply first: is the request well formed, is it addressed to this node under the canonical name, does the gate currently know who the members are, is the sender a member in good standing, is the signature genuine and fresh, is the pod's owner a member in good standing, is the request too large or is the pod full, is the sender sending too fast, and has this exact signed message been used before. Only then does it pass the request to the pod server, which checks again. A message refused for being too busy, too large to hold or too fast is not spent, so an honest sender can send it again.

When the administrator suspends a member, the gate refuses everything that member signs and everything sent to their pod, within the time the gate takes to pick up the change, and an upload already arriving when the suspension lands is refused once it has arrived rather than stored. Anyone may read a member's public profile card without a signature, suspended members included; nothing else in a pod is readable without one. A pod over its storage limit refuses new uploads but still allows reads and deletions.

Applications (Step 3b-2, released in alpha.4) reach pods through a separate internal door that admits only application keys, each only on its owner's pod and never on access-control files, and that can never use more than a fixed share of the gate's connections and memory. Every key, and the node as a whole, is limited in how fast it may send signed requests, so no one member or application can exhaust the pod server's protection against replayed messages.

The gate keeps no records of its own beyond one log line per request. The line names who asked for what and what was decided, and never holds a password, a signature header, a query string or a body. If the controller is stopped, members' reads and writes carry on for up to five minutes on the last member list; after that the gate stops serving pods rather than trust a list that may be stale. When the operator takes a backup or an archive, the gate is what stops new writes and tells the controller when the last one has finished.

## NODE-04.1 The order a pod request is decided in

> **Superseded** by NODE-04.11 at ac0750d (frozen at 9137098).

```mermaid
flowchart TB
    AC["accept waits for one of 256 permits<br/>crates/stratum-gate/src/lib.rs:470"]
    HD["head read within 10 s of accept<br/>or of the previous response<br/>crates/stratum-gate/src/handler.rs:182"]
    GR{"head obeys the grammar?<br/>crates/stratum-gate/src/handler.rs:194"}
    CL{"path in the allow-list and well shaped?<br/>crates/stratum-gate/src/handler.rs:348"}
    DI{"a directory is held?<br/>crates/stratum-gate/src/handler.rs:354"}
    HO{"Host is the canonical authority,<br/>Origin absent or canonical?<br/>crates/stratum-gate/src/handler.rs:355"}
    RT{"pod or admission route?<br/>crates/stratum-gate/src/handler.rs:356"}
    ADM["admission path, NODE-04.3<br/>crates/stratum-gate/src/handler.rs:358"]
    LE{"lease current?<br/>crates/stratum-gate/src/handler.rs:376"}
    ME{"GET, HEAD, PUT or DELETE,<br/>and not DELETE of a root ACL?<br/>crates/stratum-gate/src/handler.rs:383"}
    SZ{"declared length within the directory limit<br/>and the whole body budget?<br/>crates/stratum-gate/src/handler.rs:399"}
    AU{"Authorization present and a<br/>well-formed event?<br/>crates/stratum-gate/src/handler.rs:408"}
    MB{"claimed author active, or a provisioned<br/>owner of this pod?<br/>crates/stratum-gate/src/handler.rs:420"}
    SG{"signature, id, kind, tags, URL,<br/>method and time verify?<br/>crates/stratum-gate/src/handler.rs:434"}
    OW{"owner in the path active, or the requester?<br/>crates/stratum-gate/src/handler.rs:440"}
    BS{"event dated before gate start<br/>in its first 60 s?<br/>crates/stratum-gate/src/handler.rs:445"}
    BU{"length fits the body budget now?<br/>crates/stratum-gate/src/handler.rs:459"}
    BD{"whole body in memory, stall under 10 s,<br/>total under 300 s?<br/>crates/stratum-gate/src/handler.rs:463"}
    WP{"write: not paused, not low on space?<br/>permit taken<br/>crates/stratum-gate/src/handler.rs:465"}
    RP{"event reserved in the replay cache?<br/>crates/stratum-gate/src/handler.rs:469"}
    UP["request built from parsed parts and sent<br/>once, in its own task<br/>crates/stratum-gate/src/handler.rs:518"]
    UR{"pod server answered in time?<br/>crates/stratum-gate/src/handler.rs:528"}
    RS["answer relayed, decision forwarded<br/>crates/stratum-gate/src/handler.rs:537"]
    FN["refusal written, logged, connection closed<br/>crates/stratum-gate/src/handler.rs:249"]
    AC --> HD --> GR
    GR -- "no, 400" --> FN
    GR -- "yes" --> CL
    CL -- "no, 404 or 400" --> FN
    CL -- "yes" --> DI
    DI -- "no, 503" --> FN
    DI -- "yes" --> HO
    HO -- "no, 421 or 403" --> FN
    HO -- "yes" --> RT
    RT -- "admission" --> ADM
    RT -- "pod" --> LE
    LE -- "no, 503" --> FN
    LE -- "yes" --> ME
    ME -- "no, 405" --> FN
    ME -- "yes" --> SZ
    SZ -- "no, 413" --> FN
    SZ -- "yes" --> AU
    AU -- "no, 401" --> FN
    AU -- "yes" --> MB
    MB -- "no, 403" --> FN
    MB -- "yes" --> SG
    SG -- "no, 401" --> FN
    SG -- "yes" --> OW
    OW -- "no, 404" --> FN
    OW -- "yes" --> BS
    BS -- "yes, 401" --> FN
    BS -- "no" --> BU
    BU -- "no, 503" --> FN
    BU -- "yes" --> BD
    BD -- "no, 408" --> FN
    BD -- "yes" --> WP
    WP -- "no, 503 or 507" --> FN
    WP -- "yes" --> RP
    RP -- "no, 401 or 503" --> FN
    RP -- "yes" --> UP --> UR
    UR -- "no, 502 or 504" --> FN
    UR -- "yes" --> RS
```

**What it shows.** The decisions in the order `pod` takes them, from the grammar to the relay. The listener, the head read and the allow-list run for every route; the lease and everything after it are pod-only. Every refusal is written in the Step 1 error shape and ends the connection (`crates/stratum-gate/src/handler.rs:314`, `crates/stratum-gate/src/handler.rs:360`); only a forwarded answer can keep the connection alive (`crates/stratum-gate/src/handler.rs:1279`). Without a directory the canonical origin is unknown, so the request is refused as no directory before `Host` can be tested (`crates/stratum-gate/src/handler.rs:518`).

**Why it is this way.** The contract lists eleven decisions, cheapest and least informative first, so that an unauthenticated caller learns as little as possible and no signature work is spent on a key that is not a member (`docs/expectations/step-2.md:115`, `docs/expectations/step-2.md:120`). An active member can learn that another key is an active member, because step 8 answers 404 where the pod server would answer 403 (`docs/expectations/step-2.md:129`). The write pause and the body budget are checked before the event is recorded so that a refused write does not spend its event (`docs/expectations/step-2.md:213`). Unsigned reads are refused outright, because the WebID profile and every read without a signature are a Step 3 behaviour (`docs/expectations/step-2.md:193`).

**Invariant:** no signature is verified for a key that is not in the directory: the membership match at `crates/stratum-gate/src/handler.rs:699` returns before `verify_without_body` at `crates/stratum-gate/src/handler.rs:716`.

**Drift (contract vs code):** the contract places the body-size 413 in step 9, after the signature, and only for a body larger than the whole budget (step 9 of the pod decisions in `docs/expectations/step-2.md` at 9137098). The code refuses by declared `Content-Length` before `Authorization` is read, and also against the directory's `max_pod_body_bytes` (`pod` in `crates/stratum-gate/src/handler.rs` at 9137098), so an unsigned caller declaring a large body gets 413 where the contract's order would give 401.

**Drift (contract vs code):** the contract groups "dated before the gate's start" with the replay check in step 10, after the body is read (step 10 of the pod decisions in `docs/expectations/step-2.md` at 9137098). The code takes it before the budget is reserved and before any body byte is read (decision 9 of `pod` in `crates/stratum-gate/src/handler.rs` at 9137098). The 401 is the same; the order of side effects differs.

**Debt:** the lease is tested once, before the body is read, and the `now` taken there is reused for the replay reservation (`pod` in `crates/stratum-gate/src/handler.rs` at 9137098). A body allowed to arrive over up to 300 s (`crates/stratum-gate/src/lib.rs:349`) can therefore be forwarded after the lease has run out.

## NODE-04.2 What the reader refuses before any decision

```mermaid
flowchart TB
    H1{"head over 16 KiB?<br/>crates/stratum-gate/src/http.rs:210"}
    H2{"a CR or LF outside a CRLF pair?<br/>crates/stratum-gate/src/http.rs:213"}
    H3{"request line: three parts, token method,<br/>HTTP/1.1, visible target?<br/>crates/stratum-gate/src/http.rs:259"}
    H4{"target in origin form,<br/>starting with a slash?<br/>crates/stratum-gate/src/http.rs:276"}
    H5{"folded line, or a malformed field?<br/>crates/stratum-gate/src/http.rs:218"}
    H6{"more than one of Host, Authorization,<br/>Content-Length, Content-Type, Origin?<br/>crates/stratum-gate/src/http.rs:288"}
    H7{"Transfer-Encoding present?<br/>crates/stratum-gate/src/http.rs:292"}
    H8{"Upgrade or Expect present?<br/>crates/stratum-gate/src/http.rs:295"}
    H9{"Connection names anything but<br/>keep-alive or close?<br/>crates/stratum-gate/src/http.rs:305"}
    H10{"no Host?<br/>crates/stratum-gate/src/http.rs:310"}
    H11{"Content-Length not 1 to 19 digits?<br/>crates/stratum-gate/src/http.rs:313"}
    H12{"PUT without Content-Length?<br/>crates/stratum-gate/src/http.rs:317"}
    H13{"GET, HEAD or DELETE with a positive length?<br/>crates/stratum-gate/src/http.rs:319"}
    H14{"query holds a character outside the path set<br/>and equals, ampersand, percent, plus?<br/>crates/stratum-gate/src/http.rs:325"}
    OK["RequestHead accepted, length and close recorded<br/>crates/stratum-gate/src/http.rs:329"]
    BAD["GrammarError, fixed text, answered 400<br/>crates/stratum-gate/src/handler.rs:346"]
    H1 -- "no" --> H2 -- "no" --> H3 -- "ok" --> H4 -- "yes" --> H5 -- "no" --> H6 -- "no" --> H7 -- "no" --> H8 -- "no" --> H9 -- "no" --> H10 -- "no" --> H11 -- "no" --> H12 -- "no" --> H13 -- "no" --> H14 -- "no" --> OK
    H1 -- "yes" --> BAD
    H2 -- "yes" --> BAD
    H3 -- "no" --> BAD
    H4 -- "no" --> BAD
    H5 -- "yes" --> BAD
    H6 -- "yes" --> BAD
    H7 -- "yes" --> BAD
    H8 -- "yes" --> BAD
    H9 -- "yes" --> BAD
    H10 -- "yes" --> BAD
    H11 -- "yes" --> BAD
    H12 -- "yes" --> BAD
    H13 -- "yes" --> BAD
    H14 -- "yes" --> BAD
```

**What it shows.** `parse_request_head` (`crates/stratum-gate/src/http.rs:209`) turns the bytes before the blank line into a `RequestHead`, or a `GrammarError` whose text is fixed and never taken from the request (`crates/stratum-gate/src/handler.rs:377`). The reader also refuses while still reading: a head that outgrows 16 KiB (`crates/stratum-gate/src/http.rs:428`) and a bare line feed seen mid-read (`crates/stratum-gate/src/http.rs:664`) are refused before the blank line arrives. A head that never completes, or a peer that closes, ends the connection without a response (`crates/stratum-gate/src/handler.rs:340`). The same reader serves both listeners: the proxy listener's connections run the same `serve_connection` (`crates/stratum-gate/src/lib.rs:1082`).

**Why it is this way.** The gate builds the upstream request from what it parsed and never relays the caller's bytes, so the parser's result must be the whole of what it acts on; a general HTTP library normalises exactly the duplicate fields, folded lines and alternative framings the grammar has to refuse (`crates/stratum-gate/src/http.rs:13`, `docs/expectations/step-2.md:201`). The grammar is the contract's, applied before any other decision (`docs/expectations/step-2.md:109`). The unsigned profile read adds no exception: the full parser runs first, as for any request (`docs/expectations/step-3a.md:143`).

**Invariant:** a duplicated `Host`, `Authorization`, `Content-Length`, `Content-Type` or `Origin` is refused rather than resolved by picking one (`crates/stratum-gate/src/http.rs:288`).

**Drift (contract vs code):** the code also refuses a missing `Host` (`crates/stratum-gate/src/http.rs:310`), a `Content-Length` that is not plain digits (`crates/stratum-gate/src/http.rs:313`), a head not made of CRLF pairs (`crates/stratum-gate/src/http.rs:213`), and a `GET`, `HEAD` or `DELETE` that declares a body (`crates/stratum-gate/src/http.rs:319`). The contract's grammar paragraph names none of these (`docs/expectations/step-2.md:109`).

## NODE-04.3 The admission path

```mermaid
flowchart TB
    CL{"path under the admission prefix,<br/>name of lowercase letters, digits, hyphen?<br/>crates/stratum-gate/src/handler.rs:450"}
    DH["directory held, Host and Origin checked<br/>crates/stratum-gate/src/handler.rs:524"]
    PX{"arrived on the member listener?<br/>crates/stratum-gate/src/handler.rs:528"}
    ME{"GET, HEAD or POST?<br/>crates/stratum-gate/src/handler.rs:903"}
    AK{"Authorization parses and names a listed<br/>or conflicted application key?<br/>crates/stratum-gate/src/handler.rs:907"}
    RD{"redeem: inside the per-minute window?<br/>crates/stratum-gate/src/handler.rs:918"}
    WN["fixed 60 s window counted for the whole gate<br/>crates/stratum-gate/src/ratelimit.rs:315"]
    SZ{"declared length at most 64 KiB?<br/>crates/stratum-gate/src/handler.rs:947"}
    BD{"body arrives with no stall over 10 s?<br/>crates/stratum-gate/src/handler.rs:955"}
    HD["Authorization, Content-Type, Content-Length only<br/>crates/stratum-gate/src/handler.rs:956"]
    TS["exchange with the controller tenant socket<br/>crates/stratum-gate/src/handler.rs:973"]
    OK["answer relayed unchanged<br/>crates/stratum-gate/src/handler.rs:977"]
    FN["refusal written, logged, connection closed<br/>crates/stratum-gate/src/handler.rs:401"]
    CC["connection closed, no response<br/>crates/stratum-gate/src/handler.rs:362"]
    CL -- "no, 404" --> FN
    CL -- "yes" --> DH --> PX
    PX -- "no, proxy listener, 403 app_forbidden" --> FN
    PX -- "yes" --> ME
    ME -- "no, 405" --> FN
    ME -- "yes" --> AK
    AK -- "yes, 403 app_forbidden" --> FN
    AK -- "no" --> RD
    RD -- "over, 429 with Retry-After" --> FN
    RD -.-> WN
    RD -- "yes" --> SZ
    SZ -- "no, 413" --> FN
    SZ -- "yes" --> BD
    BD -- "no" --> CC
    BD -- "yes" --> HD --> TS
    TS -- "no socket, 503" --> FN
    TS -- "answered" --> OK
```

**What it shows.** An admission request is classified before the directory is consulted, then shares the pod path's `Host` and `Origin` test (`crates/stratum-gate/src/handler.rs:524`). Admission routes are not served on the proxy listener (`crates/stratum-gate/src/handler.rs:528`). An `Authorization` that parses as an event whose claimed author is a listed or conflicted application key is refused 403 `app_forbidden` before the rate limit is counted (`crates/stratum-gate/src/handler.rs:907`, `crates/stratum-gate/src/handler.rs:910`). There is no membership check, no signature check and no replay reservation: the controller authenticates the request. The gate forwards three headers and the body, and nothing else the caller sent (`crates/stratum-gate/src/handler.rs:957`). A failed connection to the tenant socket is 503 `gate_unavailable`, where the same failure towards the pod server is 502 (`crates/stratum-gate/src/handler.rs:266`). The lease is not consulted on this path: `admission` never calls `lease_current` (`crates/stratum-gate/src/handler.rs:895`). A suspended key's `redeem` and `confirm` reach the controller, which refuses them (`docs/expectations/step-3a.md:74`).

**Why it is this way.** Admission has to work for a person who is not yet a member, so it cannot ask the directory who they are; ADR D03 keeps admission closed behind invitations that the controller owns (`docs/design/ADR.md:9`). The gate's only added protections are the rate limit on `redeem`, the 64 KiB body bound and confinement to a fixed route prefix (`docs/expectations/step-2.md:131`, `docs/expectations/step-2.md:80`). An application key is never admitted on an admission route, and the gate refuses it by the claimed author alone, since the signature is the controller's to check (`crates/stratum-gate/src/handler.rs:906`).

**Invariant:** only `Authorization`, `Content-Type` and `Content-Length` leave for the controller from an admission request: the header list is built from three explicit reads (`crates/stratum-gate/src/handler.rs:957`, `crates/stratum-gate/src/handler.rs:960`, `crates/stratum-gate/src/handler.rs:963`).

**Debt:** the admission body read has only the 10 s stall bound and no whole-body deadline (`crates/stratum-gate/src/handler.rs:1263`), where a pod body also has the 300 s total (`crates/stratum-gate/src/handler.rs:1230`). A caller that sends one byte every few seconds can hold an admission connection, though never more than 64 KiB of memory.

**Debt:** the rate limit is a fixed window that resets whole (`crates/stratum-gate/src/ratelimit.rs:315`), so up to twice the configured count can pass across a window boundary.

## NODE-04.4 The directory long poll

> **Superseded** by NODE-04.12 at ba06669 (frozen at ac0750d).

```mermaid
sequenceDiagram
    autonumber
    participant RN as run<br/>crates/stratum-gate/src/poller.rs:90
    participant ST as State<br/>crates/stratum-gate/src/directory.rs:190
    participant CT as controller gate socket<br/>crates/stratum-gate/src/poller.rs:62
    participant DR as Directory<br/>crates/stratum-gate/src/directory.rs:115
    RN->>ST: report drained and tainted for now (crates/stratum-gate/src/directory.rs:268)
    RN->>CT: GET directory with gate, wait 30, drained, tainted (crates/stratum-gate/src/poller.rs:44)
    Note over RN,CT: epoch and after are added only once a directory is held,<br/>crates/stratum-gate/src/poller.rs:48
    Note over CT: parks until the directory changes or the wait ends,<br/>answers at once for a new epoch or a newer revision,<br/>docs/expectations/step-2.md:172
    alt the report changes while parked
        ST-->>RN: report differs from the one sent (crates/stratum-gate/src/poller.rs:83)
        RN->>RN: drop the parked request and send a new one (crates/stratum-gate/src/poller.rs:100)
    else an answer arrives
        CT-->>RN: status 200 and the directory body (crates/stratum-gate/src/poller.rs:65)
        RN->>DR: parse and validate (crates/stratum-gate/src/poller.rs:104)
        RN->>ST: apply at the current time, lease renewed (crates/stratum-gate/src/poller.rs:106)
    else the request fails or the body is refused
        RN->>RN: wait, doubling up to the reconnect maximum (crates/stratum-gate/src/poller.rs:127)
    end
    Note over RN: a request waits at most the 30 s wait plus a 15 s grace,<br/>crates/stratum-gate/src/poller.rs:61
```

**What it shows.** One iteration of `run`: read the report, send a request on `gate.sock` that names this gate's boot identifier, ask for a 30 s wait and say whether the gate is drained and tainted, then either apply an answer, restart because the report changed, or back off (`crates/stratum-gate/src/poller.rs:110`). The request carries `Host: localhost` and no other header (`crates/stratum-gate/src/poller.rs:73`). A refused body (not valid JSON of the expected shape, an epoch that is not lowercase hex, an origin that is not an http or https origin, a member key that is not lowercase hex, a state other than `provisioned` or `active`, or a member listed twice) is treated as a failure and the gate keeps what it held (`crates/stratum-gate/src/directory.rs:202`, `crates/stratum-gate/src/directory.rs:230`, `crates/stratum-gate/src/directory.rs:237`).

**Why it is this way.** A change of membership has to reach the gate without a restart, and a backup waiting for `drained` has to learn of it without waiting out the poll, so a changed report drops the parked request (`docs/expectations/step-2.md:79`, `crates/stratum-gate/src/poller.rs:93`). The gate and controller share no network and talk only over the socket the gate mounts read-only (`docs/expectations/step-2.md:215`). The directory is a push in effect, built on a pull, so the gate never needs to be reachable from the controller.

**Invariant:** a directory answer that fails validation never replaces a held directory: `parse` returns an error before `apply` is called (`crates/stratum-gate/src/directory.rs:202`, `crates/stratum-gate/src/poller.rs:132`).

**Tension (poller comment vs apply):** the module comment says every answer renews the lease (module comment of `crates/stratum-gate/src/poller.rs` at ac0750d), but `apply` renews it only when it replaces the directory, and a same-epoch answer at an older revision is ignored with the lease untouched (`apply` in `crates/stratum-gate/src/directory.rs` at ac0750d).

## NODE-04.5 The directory, its lease and its replacement

```mermaid
stateDiagram-v2
    [*] --> NoDirectory
    NoDirectory --> Leased: first valid answer applied
    Leased --> Leased: same epoch and a revision not older replaces and renews
    Leased --> Leased: a different epoch replaces whatever the revision
    Leased --> Leased: same epoch and an older revision is ignored, lease not renewed
    Leased --> Expired: monotonic now reaches lease_until
    Expired --> Leased: next answer applied
    note right of NoDirectory
        every route answers 503 no directory
        crates/stratum-gate/src/handler.rs:523
    end note
    note right of Leased
        lease is the answer's lease_secs, at most 300
        crates/stratum-gate/src/directory.rs:273
        counted from the sending of the poll
        crates/stratum-gate/src/directory.rs:549
        pod routes served while now is below lease_until
        crates/stratum-gate/src/directory.rs:501
    end note
    note right of Expired
        pod routes and the profile read answer 503,
        the directory is kept
        crates/stratum-gate/src/handler.rs:638
        admission routes are not refused for the lease
        crates/stratum-gate/src/handler.rs:895
    end note
```

**What it shows.** `State` holds one directory and one `lease_until`, both under one mutex (`crates/stratum-gate/src/directory.rs:452`, `crates/stratum-gate/src/directory.rs:441`). `lease_until` is a reading of the monotonic clock, so a step of the wall clock neither lengthens nor shortens the lease (`crates/stratum-gate/src/directory.rs:444`, `crates/stratum-gate/src/clock.rs:17`). `apply` replaces the directory when none is held, when the epoch differs, or when the revision is not older (`crates/stratum-gate/src/directory.rs:546`), and then sets the lease to the poll's sending time plus the answer's `lease_secs`, capped at 300 s (`crates/stratum-gate/src/directory.rs:549`, `crates/stratum-gate/src/directory.rs:273`). At start there is no directory and the lease is zero (`crates/stratum-gate/src/directory.rs:465`). The lease is read after the lock is taken, so a wait for the lock cannot carry an old reading past the end of the lease (`crates/stratum-gate/src/directory.rs:500`). An expired directory is not dropped: `Host` and `Origin` are still tested against it (`crates/stratum-gate/src/handler.rs:524`).

**Why it is this way.** Each controller start has a new epoch, so a restarted or restored controller whose revision number is lower can still make the gate drop a stale directory, and a gate with no controller stops serving after five minutes instead of for ever (`docs/expectations/step-2.md:205`, `docs/expectations/step-2.md:79`). ADR D04's "controller restarts never interrupt pod traffic" is read as "for up to five minutes" (`docs/design/ADR.md:10`). Counting the lease from the sending of the poll, not from when the answer was applied, is what lets the controller derive its 310 s enforcement fallback: no lease can outlive the answer's sending by more than 300 s (`docs/expectations/step-3a.md:68`).

**Invariant:** a directory answer naming a longer lease is held only for 300 s: `lease_secs` is clamped with `min(MAX_LEASE_SECS)` when the answer is parsed (`crates/stratum-gate/src/directory.rs:273`, `crates/stratum-gate/src/directory.rs:30`).

**Invariant:** a new epoch always replaces the held directory, whatever its revision number (`crates/stratum-gate/src/directory.rs:546`).

**Invariant:** no lease outlives the sending of the poll it answers by more than 300 s: the poll's monotonic reading is taken before anything is sent and is the base `apply` adds the lease to (`crates/stratum-gate/src/poller.rs:120`, `crates/stratum-gate/src/directory.rs:549`).

## NODE-04.6 Write permits, the pause and the taint rule

```mermaid
flowchart TB
    BI["request whose body is in memory<br/>crates/stratum-gate/src/handler.rs:787"]
    LK["one lock taken, monotonic clock read under it<br/>crates/stratum-gate/src/directory.rs:588"]
    ND{"a directory held?<br/>crates/stratum-gate/src/directory.rs:589"}
    LE{"lease run out by that clock?<br/>crates/stratum-gate/src/directory.rs:592"}
    RC{"both ends and the owner's quota pass<br/>the re-test, NODE-04.16?<br/>crates/stratum-gate/src/directory.rs:595"}
    WR{"PUT or DELETE?<br/>crates/stratum-gate/src/directory.rs:596"}
    TP{"pod_writes<br/>crates/stratum-gate/src/directory.rs:597"}
    RL{"rate tokens taken, NODE-04.15?<br/>crates/stratum-gate/src/directory.rs:604"}
    RD["read: no permit<br/>crates/stratum-gate/src/directory.rs:609"]
    OP["write: permit count plus one<br/>crates/stratum-gate/src/directory.rs:611"]
    SP["request sent from its own task holding the permit<br/>crates/stratum-gate/src/handler.rs:872"]
    ER{"exchange ended with an error?<br/>crates/stratum-gate/src/handler.rs:874"}
    MU["unanswered time recorded<br/>crates/stratum-gate/src/directory.rs:628"]
    DP["permit dropped, count minus one, report may change<br/>crates/stratum-gate/src/directory.rs:649"]
    RPT["report: drained is paused with no permit,<br/>tainted is within 60 s of start or of an unanswered write<br/>crates/stratum-gate/src/directory.rs:568"]
    NO["503 no directory<br/>crates/stratum-gate/src/directory.rs:590"]
    EX5["503 lease expired, as decision 3<br/>crates/stratum-gate/src/directory.rs:593"]
    RF["403 suspended, 403, 403 app_forbidden,<br/>404 or 507<br/>crates/stratum-gate/src/handler.rs:237"]
    PA["paused, 503 with Retry-After 10<br/>crates/stratum-gate/src/directory.rs:598"]
    LS["low space, 507<br/>crates/stratum-gate/src/directory.rs:599"]
    R429["429 rate_limited with Retry-After<br/>crates/stratum-gate/src/directory.rs:605"]
    BI --> LK --> ND
    ND -- "no" --> NO
    ND -- "yes" --> LE
    LE -- "yes" --> EX5
    LE -- "no" --> RC
    RC -- "no" --> RF
    RC -- "yes" --> WR
    WR -- "no" --> RL
    WR -- "yes" --> TP
    TP -- "paused" --> PA
    TP -- "low_space" --> LS
    TP -- "open" --> RL
    RL -- "no" --> R429
    RL -- "yes, read" --> RD
    RL -- "yes, write" --> OP --> SP --> ER
    ER -- "yes" --> MU --> DP
    ER -- "no" --> DP
    DP --> RPT
    MU --> RPT
```

**What it shows.** The last step of decision 9 is one call, `take_permit_with_rate_limit`, made for every pod request once its body is in memory, reads included (`crates/stratum-gate/src/handler.rs:799`, `crates/stratum-gate/src/directory.rs:580`). Under one lock, with the monotonic clock read once the lock is held, it tests that a directory is held and its lease is current, re-tests both ends and the owner's quota against the directory held now, tests `pod_writes` for a write, takes the rate tokens, and takes a permit for a write; a read takes none (`crates/stratum-gate/src/directory.rs:586`, `crates/stratum-gate/src/directory.rs:608`). The permit is taken after the body is in memory, so a slow upload cannot keep the gate from reporting drained, and it is held until the pod server has answered or the exchange has failed (`crates/stratum-gate/src/handler.rs:880`). The exchange runs in a spawned task, so a caller that disconnects mid-write does not abandon the upstream request (`crates/stratum-gate/src/handler.rs:872`). When a write's exchange ends in an error the time is recorded, which keeps `tainted` true for 60 s (`crates/stratum-gate/src/handler.rs:875`, `crates/stratum-gate/src/directory.rs:34`). The report, built on each poll, is `drained` when writes are paused and no permit is held, and `tainted` when the gate started, or a write ended unanswered, within the last 60 s (`crates/stratum-gate/src/directory.rs:568`, `crates/stratum-gate/src/directory.rs:569`). `low_space` is not paused, so it never makes the gate report drained (`crates/stratum-gate/src/directory.rs:599`).

**Why it is this way.** A backup pauses writes at the gate and waits for it to report drained, and fails with 503 when the gate does not drain in 90 s, is not the gate that was paused, or is tainted (`docs/expectations/step-2.md:88`). An archive uses the same pause, because `enforced` does not mean earlier requests have ended (`docs/expectations/step-3a.md:71`). Holding the permit until the pod server answers, and counting an unanswered write as taint, stops a backup from treating an abandoned write as finished (`docs/expectations/step-2.md:206`). A write refused while paused must not have spent its event, so the pause is tested before the replay reservation (`docs/expectations/step-2.md:213`). The membership re-test sits under the same lock so that a suspension that lands while a body is arriving is not missed (`docs/expectations/step-3a.md:70`). ADR D08 requires the backup to be quiesced (`docs/design/ADR.md:14`).

**Invariant:** the lease test, the membership and quota re-test, the pause test, the rate tokens and the permit take happen under one lock, so neither a pause or a suspension applied by the directory client nor the end of the lease can fall between them (`crates/stratum-gate/src/directory.rs:586`, `crates/stratum-gate/src/directory.rs:592`, `crates/stratum-gate/src/directory.rs:595`, `crates/stratum-gate/src/directory.rs:597`, `crates/stratum-gate/src/directory.rs:611`).

**Invariant:** a permit is returned however the exchange ends: the task drops it after `exchange` returns, and `Drop` lowers the count and wakes the poller (`crates/stratum-gate/src/handler.rs:880`, `crates/stratum-gate/src/directory.rs:649`).

## NODE-04.7 The replay cache

```mermaid
flowchart TB
    CALL["reserve called with event id, created_at and a clock<br/>read just before it, after the permit, before the send<br/>crates/stratum-gate/src/handler.rs:817"]
    LK["one lock held for the whole check and insert<br/>crates/stratum-gate/src/replay.rs:76"]
    TM["cache time: that reading, raised to the last<br/>reservation's time by at most 1 s<br/>crates/stratum-gate/src/replay.rs:78"]
    PU["purge entries whose expiry is before the cache time<br/>crates/stratum-gate/src/replay.rs:82"]
    DU{"event id already held?<br/>crates/stratum-gate/src/replay.rs:88"}
    SL{"created_at plus 60 s already<br/>before the cache time?<br/>crates/stratum-gate/src/replay.rs:92"}
    FU{"held count at capacity 65536?<br/>crates/stratum-gate/src/replay.rs:95"}
    IN["insert id with expiry created_at plus 60 s<br/>crates/stratum-gate/src/replay.rs:98"]
    R401["401 event already used<br/>crates/stratum-gate/src/handler.rs:822"]
    R401S["401 signed request is no longer fresh<br/>crates/stratum-gate/src/handler.rs:828"]
    R503["503 replay cache is full<br/>crates/stratum-gate/src/handler.rs:834"]
    GO["send upstream<br/>crates/stratum-gate/src/handler.rs:872"]
    CALL --> LK --> TM --> PU --> DU
    DU -- "yes" --> R401
    DU -- "no" --> SL
    SL -- "yes" --> R401S
    SL -- "no" --> FU
    FU -- "yes" --> R503
    FU -- "no" --> IN --> GO
```

**What it shows.** An event is reserved after every refusal that could be retried and before the request leaves, so one that is refused for being paused, over budget, over quota, too fast or late has spent nothing in this cache (`crates/stratum-gate/src/handler.rs:803`). The clock it is given is read immediately before the call, not when the head arrived, because the body may have taken minutes (`crates/stratum-gate/src/handler.rs:807`, `crates/stratum-gate/src/replay.rs:66`). The entry stays until 60 s after the event's own `created_at`, which is the width of the signed-request window (`crates/stratum-gate/src/replay.rs:16`, `crates/stratum-gate/src/replay.rs:91`); it is live while the cache time is not past that expiry (`crates/stratum-gate/src/replay.rs:82`). The cache time is the caller's reading raised to the time of the last reservation, but by at most one second, so of two readings that straddle a second the earlier cannot undo the later one's purge, and a clock that jumped ahead and came back is forgotten after one reservation (`crates/stratum-gate/src/replay.rs:38`, `crates/stratum-gate/src/replay.rs:78`). Only requests that have passed the membership and signature checks reach the cache, so an unauthenticated caller cannot fill it, and the unsigned profile read never reaches it. The cache is memory only (`crates/stratum-gate/src/lib.rs:885`), so after a restart the start-time rule is what protects the first 60 s (`crates/stratum-gate/src/handler.rs:809`).

**Why it is this way.** Reserving before the send closes the window in which two copies of one event could both be forwarded, and refusing rather than evicting when the cache is full means a live event can never be spent twice (`docs/expectations/step-2.md:78`). The capacity is 65,536 live events by default (`crates/stratum-gate/src/replay.rs:19`). With the rate limits in front of it, at most 4,840 pod-route events are live at once (`docs/expectations/step-3b.md:375`).

**Invariant:** of two racing presentations of one event exactly one succeeds: the membership test and the insert are under the same guard (`crates/stratum-gate/src/replay.rs:76`, `crates/stratum-gate/src/replay.rs:88`, `crates/stratum-gate/src/replay.rs:98`).

**Invariant:** a live entry is never evicted to make room: a full cache refuses (`crates/stratum-gate/src/replay.rs:95`), and only entries past their expiry are removed (`crates/stratum-gate/src/replay.rs:82`).

**Invariant:** an event already outside its window is refused, never reserved, so a slow request cannot put back an event ID that another request has purged (`crates/stratum-gate/src/replay.rs:92`, `crates/stratum-gate/src/replay.rs:93`).

**Invariant:** an event dated before the gate started is refused during the gate's first 60 s, which covers the empty cache after a restart (`crates/stratum-gate/src/handler.rs:809`, `crates/stratum-gate/src/lib.rs:873`).

**Debt:** the reservation is made before the send and kept whatever the pod server then does, so an event whose exchange ends in 502 or 504 stays spent for 60 s and the caller must sign a new one (`crates/stratum-gate/src/handler.rs:817`, `crates/stratum-gate/src/handler.rs:884`).

## NODE-04.8 The body budget

```mermaid
flowchart TB
    LN["declared Content-Length, after decision 8<br/>crates/stratum-gate/src/handler.rs:751"]
    BG{"over max_pod_body_bytes, the whole budget<br/>or the listener's budget?<br/>crates/stratum-gate/src/handler.rs:757"}
    PL{"proxy listener: fits the proxy budget now?<br/>crates/stratum-gate/src/handler.rs:773"}
    RS{"fits the whole budget now?<br/>crates/stratum-gate/src/budget.rs:45"}
    HOLD["reservation or reservations held<br/>crates/stratum-gate/src/budget.rs:46"]
    BD["body read into one allocation of its length<br/>crates/stratum-gate/src/http.rs:580"]
    EX["request task ends, body freed first,<br/>then the reservations dropped<br/>crates/stratum-gate/src/handler.rs:877"]
    RET["bytes returned to the budget<br/>crates/stratum-gate/src/budget.rs:69"]
    R413["413 payload too large<br/>crates/stratum-gate/src/handler.rs:1245"]
    R503["503 with Retry-After 1<br/>crates/stratum-gate/src/handler.rs:770"]
    LN --> BG
    BG -- "yes" --> R413
    BG -- "no" --> PL
    PL -- "no" --> R503
    PL -- "yes, or member listener" --> RS
    RS -- "no" --> R503
    RS -- "yes" --> HOLD --> BD --> EX --> RET
```

**What it shows.** The gate buffers a pod body whole before sending it, so it reserves the declared length from one gate-wide total (512 MiB by default, set by `--body-budget-bytes`) before reading a byte (`crates/stratum-gate/src/budget.rs:12`, `crates/stratum-gate/src/main.rs:55`, `crates/stratum-gate/src/handler.rs:783`). A request on the proxy listener first reserves from the proxy listener's own budget, 128 MiB by default, never more than the whole budget, and refused at start if set higher (NODE-04.17), and then from the whole budget as well, so members always keep the rest (`crates/stratum-gate/src/handler.rs:773`, `crates/stratum-gate/src/lib.rs:240`, `crates/stratum-gate/src/lib.rs:877`). A body that cannot fit now is 503 with `Retry-After: 1`, and a body larger than either budget could ever hold is 413 (`crates/stratum-gate/src/handler.rs:35`, `crates/stratum-gate/src/handler.rs:757`). Both are decided only after the signature and owner checks (NODE-04.11). The body is read into one allocation of exactly its declared length, and each read asks only for the bytes still missing, so it never sits in a buffer that grew by doubling and bytes sent after it stay on the socket (`crates/stratum-gate/src/handler.rs:1232`, `crates/stratum-gate/src/http.rs:574`). A refusal after the reservation, such as a 408, a 403 at the re-test or a 429, returns the bytes when the reservation value drops (`crates/stratum-gate/src/budget.rs:66`). Admission bodies are outside the budget and bounded at 64 KiB each (`crates/stratum-gate/src/handler.rs:28`).

**Why it is this way.** Without the budget, 256 connections could each hold a body of up to `max_pod_body_bytes` (`docs/expectations/step-2.md:213`, `crates/stratum-gate/src/lib.rs:229`). The proxy listener's share bounds a compromised pod proxy by the gate's own accounting, not only by the proxy's limits (`docs/expectations/step-3b.md:356`).

**Invariant:** the budget never counts less than the memory held: the request, with its body, is dropped before the reservations (`crates/stratum-gate/src/handler.rs:877`, `crates/stratum-gate/src/handler.rs:878`, `crates/stratum-gate/src/handler.rs:879`).

**Invariant:** an upload is held once while it is sent: the bytes built for the upstream head do not include the body, which is written from the request itself as a second write (`crates/stratum-gate/src/upstream.rs:78`, `crates/stratum-gate/src/upstream.rs:157`).

**Invariant:** a reservation cannot overflow the total: the sum is checked, and a failed sum reserves nothing (`crates/stratum-gate/src/budget.rs:45`).

## NODE-04.9 What leaves for the pod server and what comes back

```mermaid
flowchart TB
    PT["method, validated path, query as received<br/>crates/stratum-gate/src/handler.rs:854"]
    HF["Authorization unchanged, plus Content-Type, Content-Length,<br/>Accept, If-Match, If-None-Match, Range<br/>crates/stratum-gate/src/handler.rs:75"]
    EN["head only: request line, gate-set Host,<br/>Connection close<br/>crates/stratum-gate/src/upstream.rs:78"]
    EX["connect, write the head then the body,<br/>read the head, under one 60 s deadline<br/>crates/stratum-gate/src/upstream.rs:140"]
    OC{"outcome<br/>crates/stratum-gate/src/handler.rs:264"}
    E504["timeout, 504 gateway_timeout<br/>crates/stratum-gate/src/handler.rs:269"]
    E502["connect, protocol or io failure, 502 bad_gateway<br/>crates/stratum-gate/src/handler.rs:275"]
    SK["1xx heads skipped, 101 refused<br/>crates/stratum-gate/src/upstream.rs:172"]
    CH["response head: hop-by-hop, framing, Set-Cookie,<br/>proxy and Access-Control fields dropped<br/>crates/stratum-gate/src/http.rs:800"]
    FR["gate sets its own framing<br/>crates/stratum-gate/src/upstream.rs:217"]
    RL["body relayed in pieces, each write<br/>to the caller within the 10 s stall<br/>crates/stratum-gate/src/upstream.rs:269"]
    PT --> HF --> EN --> EX --> OC
    EX --> SK
    OC -- "timeout" --> E504
    OC -- "failure" --> E502
    OC -- "answered" --> CH --> FR --> RL
```

**What it shows.** The upstream request for a signed pod request is built from the parsed method, the validated path and the query exactly as received, the `Authorization` value unchanged, and a fixed list of other fields; repeated values of a listed field are each forwarded, and `Content-Length` is rewritten from the parsed number (`crates/stratum-gate/src/handler.rs:842`, `crates/stratum-gate/src/handler.rs:850`). `Host` is the canonical authority (`crates/stratum-gate/src/handler.rs:862`), every request opens one connection and asks for it to close (`crates/stratum-gate/src/upstream.rs:92`), and nothing is retried (`crates/stratum-gate/src/upstream.rs:2`). On the way back, hop-by-hop fields, `Set-Cookie`, every `proxy-` field and every `access-control-` field are dropped (`crates/stratum-gate/src/http.rs:811`, `crates/stratum-gate/src/http.rs:813`, `crates/stratum-gate/src/http.rs:814`) and the gate states its own `Content-Length` or chunked framing (`crates/stratum-gate/src/upstream.rs:218`, `crates/stratum-gate/src/upstream.rs:220`). Each write to the caller, relayed or the gate's own refusal, must make progress within the body stall timeout of 10 s, so a caller that stops reading ends the relay and frees its connection slot (`crates/stratum-gate/src/upstream.rs:261`, `crates/stratum-gate/src/handler.rs:1293`, `crates/stratum-gate/src/handler.rs:411`, `crates/stratum-gate/src/lib.rs:345`). The unsigned profile read builds a different, smaller request and answer (NODE-04.13).

**Why it is this way.** Relaying bytes left room for the gate and the pod server to read one request two ways, and an allow-list of headers replaces a list of headers to strip, so `x-pod-admin-key`, `x-invite-token`, `Cookie` and forwarding headers cannot reach the pod server (`docs/expectations/step-2.md:201`, `docs/expectations/step-2.md:77`). ADR D04 first said the gate strips those two headers; the contract replaced that with the allow-list (`docs/design/ADR.md:10`).

**Invariant:** only the six listed fields, plus `Authorization`, are copied from the caller: the loop reads `POD_FORWARDED` and nothing else (`crates/stratum-gate/src/handler.rs:75`, `crates/stratum-gate/src/handler.rs:843`).

**Invariant:** the caller's framing is never relayed: `Content-Length` is dropped from the answer and re-stated, and `Transfer-Encoding` is dropped and re-stated only when the gate frames the body as chunked (`crates/stratum-gate/src/http.rs:808`, `crates/stratum-gate/src/upstream.rs:209`).

**Invariant:** no peer can hold a connection task by not reading: the gate writes to a connection only through `write_all_within`, which fails a write that makes no progress within its stall bound (`crates/stratum-gate/src/http.rs:606`, `crates/stratum-gate/src/http.rs:615`).

**Debt:** the log line takes its status from the upstream head before the body is relayed (`crates/stratum-gate/src/handler.rs:1285`). A body that fails mid-relay closes the caller's connection and records the upstream status with fewer bytes out (`crates/stratum-gate/src/handler.rs:1301`).

## NODE-04.10 The request log line

```mermaid
flowchart TB
    EN["Entry created per head, route unparsed<br/>crates/stratum-gate/src/handler.rs:342"]
    RT["route class and owner key from the path<br/>crates/stratum-gate/src/handler.rs:465"]
    RQ["requester set only after the signature verifies<br/>crates/stratum-gate/src/handler.rs:719"]
    DC["decision set by the refusal, the profile read<br/>or forwarded<br/>crates/stratum-gate/src/handler.rs:409"]
    ST["status and bytes out set when written<br/>crates/stratum-gate/src/handler.rs:415"]
    WR["one JSON line on standard output<br/>crates/stratum-gate/src/log.rs:84"]
    DR["a failed write is dropped, the gate still answers<br/>crates/stratum-gate/src/log.rs:89"]
    NL["connection closed with no response,<br/>no status, no line when no head arrived<br/>crates/stratum-gate/src/handler.rs:340"]
    EN --> RT --> RQ --> DC --> ST --> WR --> DR
    EN -.-> NL
```

**What it shows.** An `Entry` holds the time, the method, the route class, the owner key from the path, the verified requester key, the decision, the status and the byte counts (`crates/stratum-gate/src/log.rs:34`). It is written once per request, at the end of `finish` for a refusal or after `handle` returns for a forwarded answer or a profile read (`crates/stratum-gate/src/handler.rs:418`, `crates/stratum-gate/src/handler.rs:354`). The requester is the verified signer, not the claimed author, so a request refused before verification, and every unsigned profile read, logs it as null (`crates/stratum-gate/src/handler.rs:719`). A profile exchange that misses its deadline is logged as `profile_timeout` with no status (`crates/stratum-gate/src/handler.rs:1013`). Standard output carries the log alone; operational messages go to standard error (`crates/stratum-gate/src/main.rs:104`).

**Why it is this way.** The contract asks for one line per request holding no `Authorization` value, no query string and no body (`docs/expectations/step-2.md:81`). The type has no field that could carry one, so a later change cannot log them by accident. A refusal of a `HEAD` request carries no body, so its reason shows only as the status and in this line (`docs/expectations/step-3a.md:148`).

**Invariant:** no secret can reach the log: `Entry` has no field for an `Authorization` value, a query string or a body (`crates/stratum-gate/src/log.rs:34`).

**Tension (E2.16 vs code):** the contract says the gate writes one line per request (`docs/expectations/step-2.md:81`), but a connection that closes or times out before a head is complete is ended without a response and without a line (`crates/stratum-gate/src/handler.rs:340`).

## NODE-04.11 The order a pod request is decided in

```mermaid
flowchart TB
    AC["accept first, then a listener permit,<br/>then one of 256 global permits<br/>crates/stratum-gate/src/lib.rs:1046"]
    HD["head read within 10 s of accept<br/>or of the previous response<br/>crates/stratum-gate/src/handler.rs:332"]
    GR{"1. head obeys the grammar,<br/>path in the allow-list and well shaped?<br/>tenant routes go to NODE-04.17<br/>crates/stratum-gate/src/handler.rs:517"}
    DI{"a directory is held?<br/>crates/stratum-gate/src/handler.rs:523"}
    HO{"2. Host is the canonical authority,<br/>Origin absent or canonical?<br/>crates/stratum-gate/src/handler.rs:524"}
    RT{"pod or admission route?<br/>crates/stratum-gate/src/handler.rs:525"}
    ADM["admission path, NODE-04.3<br/>crates/stratum-gate/src/handler.rs:534"]
    LE{"3. lease current?<br/>crates/stratum-gate/src/handler.rs:638"}
    ME{"4. GET, HEAD, PUT or DELETE,<br/>and not DELETE of a root ACL?<br/>crates/stratum-gate/src/handler.rs:642"}
    PR{"member listener, read, no Authorization,<br/>target exactly the profile path?<br/>crates/stratum-gate/src/handler.rs:659"}
    PF["unsigned profile read, NODE-04.13<br/>crates/stratum-gate/src/handler.rs:664"]
    AU{"5. Authorization present and a<br/>well-formed event?<br/>crates/stratum-gate/src/handler.rs:668"}
    MB{"6. claimed author admitted on this listener,<br/>NODE-04.17 and NODE-04.16?<br/>crates/stratum-gate/src/handler.rs:682"}
    SG{"7. signature, id, kind, tags, URL,<br/>method and time verify?<br/>crates/stratum-gate/src/handler.rs:715"}
    OW{"8. owner in the path admitted?<br/>crates/stratum-gate/src/handler.rs:723"}
    PK{"rate buckets not already empty?<br/>crates/stratum-gate/src/handler.rs:739"}
    SZ{"9. declared length within the directory limit<br/>and every budget?<br/>crates/stratum-gate/src/handler.rs:757"}
    QU{"PUT to an owner over quota?<br/>crates/stratum-gate/src/handler.rs:766"}
    BU{"length fits the body budget now?<br/>crates/stratum-gate/src/handler.rs:783"}
    BD{"whole body in memory, stall under 10 s,<br/>total under 300 s?<br/>crates/stratum-gate/src/handler.rs:787"}
    TK{"under one lock: lease, both ends, quota,<br/>pause, rate tokens, permit, NODE-04.6<br/>crates/stratum-gate/src/handler.rs:799"}
    C2["10. clock read again<br/>crates/stratum-gate/src/handler.rs:807"]
    BS{"event dated before gate start<br/>in its first 60 s?<br/>crates/stratum-gate/src/handler.rs:809"}
    RP{"event not held, still inside its window,<br/>cache has room? reserved<br/>crates/stratum-gate/src/handler.rs:817"}
    UP["11. request built from parsed parts and sent<br/>once, in its own task<br/>crates/stratum-gate/src/handler.rs:872"]
    UR{"pod server answered in time?<br/>crates/stratum-gate/src/handler.rs:883"}
    RS["answer relayed, decision forwarded<br/>crates/stratum-gate/src/handler.rs:892"]
    FN["refusal written, logged, connection closed<br/>crates/stratum-gate/src/handler.rs:401"]
    AC --> HD --> GR
    GR -- "no, 400 or 404" --> FN
    GR -- "yes" --> DI
    DI -- "no, 503" --> FN
    DI -- "yes" --> HO
    HO -- "no, 421 or 403" --> FN
    HO -- "yes" --> RT
    RT -- "admission" --> ADM
    RT -- "pod" --> LE
    LE -- "no, 503" --> FN
    LE -- "yes" --> ME
    ME -- "no, 405" --> FN
    ME -- "yes" --> PR
    PR -- "yes" --> PF
    PR -- "no" --> AU
    AU -- "no, 401" --> FN
    AU -- "yes" --> MB
    MB -- "no, 403 suspended, 403 or 403 app_forbidden" --> FN
    MB -- "yes" --> SG
    SG -- "no, 401" --> FN
    SG -- "yes" --> OW
    OW -- "no, 403 suspended or 404" --> FN
    OW -- "yes" --> PK
    PK -- "no, 429" --> FN
    PK -- "yes" --> SZ
    SZ -- "no, 413" --> FN
    SZ -- "yes" --> QU
    QU -- "yes, 507" --> FN
    QU -- "no" --> BU
    BU -- "no, 503" --> FN
    BU -- "yes" --> BD
    BD -- "no, 408" --> FN
    BD -- "yes" --> TK
    TK -- "no, 503, 403, 404, 507 or 429" --> FN
    TK -- "yes" --> C2 --> BS
    BS -- "yes, 401" --> FN
    BS -- "no" --> RP
    RP -- "no, 401 or 503" --> FN
    RP -- "yes" --> UP --> UR
    UR -- "no, 502 or 504" --> FN
    UR -- "yes" --> RS
```

**What it shows.** The decisions in the order `pod` takes them, numbered as the contract numbers them (`docs/expectations/step-2.md:115`) and as the crate documentation lists them (`crates/stratum-gate/src/lib.rs:17`). The listener, the head read and the allow-list run for every route; the lease and everything after it are pod-only. Every refusal is written in the Step 1 error shape and ends the connection (`crates/stratum-gate/src/handler.rs:314`, `crates/stratum-gate/src/handler.rs:360`); only a forwarded answer or a served profile card can keep the connection alive (`crates/stratum-gate/src/handler.rs:1279`, `crates/stratum-gate/src/handler.rs:1066`). A refusal of `HEAD` carries the same fields and no body (`crates/stratum-gate/src/handler.rs:315`). Without a directory the canonical origin is unknown, so the request is refused as no directory before `Host` can be tested (`crates/stratum-gate/src/handler.rs:518`). Decisions 3 to 8 use the wall clock read when the head arrived for the signature's time window (`crates/stratum-gate/src/handler.rs:635`) and the monotonic clock for the lease (`crates/stratum-gate/src/directory.rs:500`). Once the body is in, the lease, both ends and the owner's quota are judged again by a clock read under the permit lock, and the wall clock is read once more immediately before the replay reservation (`crates/stratum-gate/src/directory.rs:588`, `crates/stratum-gate/src/handler.rs:807`). A `PUT` to an owner over quota is refused on the head alone, with nothing reserved and no body read (`crates/stratum-gate/src/handler.rs:763`).

**Why it is this way.** The contract lists eleven decisions, cheapest and least informative first, so that an unauthenticated caller learns as little as possible and no signature work is spent on a key that is not a member (`docs/expectations/step-2.md:115`, `docs/expectations/step-2.md:120`). The size refusal sits in step 9 and is decided from `Content-Length` with nothing read, so an unsigned or non-member caller declaring a large body gets its 401 or 403, not 413 (`docs/expectations/step-2.md:123`). Step 3a inserts the profile read between steps 4 and 5, the `suspended` refusals into steps 6 and 8, the quota refusal into step 9 before the body, and the second membership test after it (`docs/expectations/step-3a.md:143`, `docs/expectations/step-3a.md:144`, `docs/expectations/step-3a.md:145`, `docs/expectations/step-3a.md:146`, `docs/expectations/step-3a.md:147`). A suspended owner is 403 and a removed one 404, so a removed key is indistinguishable from a stranger (`docs/expectations/step-3a.md:72`). The rate tokens are taken at forwarding, after the body, and only checked at the head, because counting at the head would add the 300 s body deadline to the window the pod server's replay cache is sized for (`docs/expectations/step-3b.md:373`). Unsigned reads other than the profile card are refused at step 5 as before (`docs/expectations/step-3a.md:85`).

**Invariant:** no signature is verified for a key that is not in the directory: on the member listener the requester's standing at `crates/stratum-gate/src/handler.rs:699` and on the proxy listener the application-key match at `crates/stratum-gate/src/handler.rs:684` both return before `verify_without_body` at `crates/stratum-gate/src/handler.rs:716`.

**Invariant:** a declared length is judged only after authentication: the `Authorization` test, the membership match and the signature check all return before the 413 test (`crates/stratum-gate/src/handler.rs:670`, `crates/stratum-gate/src/handler.rs:708`, `crates/stratum-gate/src/handler.rs:717`, `crates/stratum-gate/src/handler.rs:757`).

**Invariant:** a request whose body finishes arriving after the lease has run out, or after its requester or owner was suspended, is never forwarded: reads and writes alike pass `take_permit_with_rate_limit`, which tests the lease and re-tests both ends against the directory held at that moment (`crates/stratum-gate/src/handler.rs:799`, `crates/stratum-gate/src/directory.rs:592`, `crates/stratum-gate/src/directory.rs:595`).

**Invariant:** nothing refused in step 9 has spent its event: the replay reservation is the last decision before the send (`crates/stratum-gate/src/handler.rs:803`, `crates/stratum-gate/src/handler.rs:817`).

**Debt:** a body is read for up to 300 s (`crates/stratum-gate/src/lib.rs:349`), but an event more than 60 s past its `created_at` is refused as stale once the body is in (`crates/stratum-gate/src/replay.rs:92`). An upload that takes longer than about a minute is therefore read in full, holding its share of the body budget, and then refused; the pod server checks the same window and would refuse it too.

## NODE-04.12 The directory long poll

```mermaid
sequenceDiagram
    autonumber
    participant RN as run<br/>crates/stratum-gate/src/poller.rs:110
    participant ST as State<br/>crates/stratum-gate/src/directory.rs:452
    participant CT as controller gate socket<br/>crates/stratum-gate/src/poller.rs:77
    participant DR as Directory<br/>crates/stratum-gate/src/directory.rs:202
    RN->>ST: report drained and tainted for now (crates/stratum-gate/src/directory.rs:560)
    RN->>RN: monotonic reading taken before anything is sent (crates/stratum-gate/src/poller.rs:120)
    RN->>CT: GET directory with gate, wait 30, drained, tainted (crates/stratum-gate/src/poller.rs:57)
    Note over RN,CT: epoch and after are added only once a directory is held,<br/>crates/stratum-gate/src/poller.rs:61
    Note over CT: parks until the directory changes or the wait ends,<br/>answers at once for a new epoch or a newer revision,<br/>docs/expectations/step-2.md:172
    alt the report changes while parked
        ST-->>RN: report differs from the one sent (crates/stratum-gate/src/poller.rs:103)
        RN->>RN: drop the parked request and send a new one (crates/stratum-gate/src/poller.rs:123)
    else an answer arrives within the one deadline
        CT-->>RN: status 200 and the whole body (crates/stratum-gate/src/poller.rs:85)
        RN->>DR: parse and validate (crates/stratum-gate/src/poller.rs:127)
        RN->>ST: apply with the sending time, lease counted from it (crates/stratum-gate/src/poller.rs:129)
    else the request fails, misses the deadline or the body is refused
        RN->>RN: wait, doubling up to the reconnect maximum (crates/stratum-gate/src/poller.rs:150)
    end
    Note over RN: one deadline, the 30 s wait plus 15 s, covers connect,<br/>send, head and body, crates/stratum-gate/src/poller.rs:37
```

**What it shows.** One iteration of `run`: read the report, take a monotonic reading, send a request on `gate.sock` that names this gate's boot identifier, asks for a 30 s wait and says whether the gate is drained and tainted, then either apply an answer, restart because the report changed, or back off (`crates/stratum-gate/src/poller.rs:110`). The request carries `Host: localhost` and no other header (`crates/stratum-gate/src/poller.rs:73`). The whole poll, head and body, runs under one deadline; an answer that misses it is abandoned and never applied (`crates/stratum-gate/src/poller.rs:82`). An answer body is at most 8 MiB (`crates/stratum-gate/src/poller.rs:53`). A refused body is treated as a failure and the gate keeps what it held: not valid JSON of the expected shape, an epoch that is not lowercase hex, an origin that is not an http or https origin, a member or application key that is not lowercase hex, a member listed twice, an application key listed twice, or a member in a state that is known and never listed (`reserved`, `cancelled`, `removed`) (`crates/stratum-gate/src/directory.rs:85`, `crates/stratum-gate/src/directory.rs:224`, `crates/stratum-gate/src/directory.rs:230`, `crates/stratum-gate/src/directory.rs:251`). A state name this gate does not know is kept, and only that member is refused (NODE-04.16).

**Why it is this way.** A change of membership has to reach the gate without a restart, and a backup or archive waiting for `drained` has to learn of it without waiting out the poll, so a changed report drops the parked request (`docs/expectations/step-2.md:79`, `crates/stratum-gate/src/poller.rs:93`). The gate and controller share no network and talk only over the socket the gate mounts read-only (`docs/expectations/step-2.md:215`). The controller tracks one gate by its boot identifier, a new identifier takes over at once, and the replaced one is refused, so a restarted gate has no outage and a surviving old one fails closed (`docs/expectations/step-3a.md:65`). The lease is counted from the sending, and one deadline covers the whole answer, so that the controller can bound how long a gate it can no longer reach keeps serving (`docs/expectations/step-3a.md:69`).

**Invariant:** a directory answer that fails validation never replaces a held directory: `parse` returns an error before `apply` is called (`crates/stratum-gate/src/directory.rs:202`, `crates/stratum-gate/src/poller.rs:132`).

**Invariant:** an answer that arrives after the poll's deadline renews nothing: the timeout wraps the exchange and the body read together, and only a completed body is parsed (`crates/stratum-gate/src/poller.rs:82`, `crates/stratum-gate/src/poller.rs:84`).

## NODE-04.13 The unsigned profile read

```mermaid
flowchart TB
    SE{"member listener, GET or HEAD,<br/>no Authorization field at all?<br/>crates/stratum-gate/src/handler.rs:659"}
    TG{"target as received byte for byte<br/>pods, 64 lowercase hex, profile, card?<br/>crates/stratum-node-core/src/profile.rs:131"}
    SIG["signed processing, decision 5: 401<br/>crates/stratum-gate/src/handler.rs:670"]
    DL["one 10 s deadline from here to the answer<br/>crates/stratum-gate/src/handler.rs:1000"]
    C1{"under the lock: directory, lease current,<br/>owner provisioned, active or suspended?<br/>crates/stratum-gate/src/directory.rs:509"}
    SL{"one of 32 slots free?<br/>crates/stratum-gate/src/handler.rs:1006"}
    FE["fixed request: no Authorization, no body,<br/>Accept text/turtle only<br/>crates/stratum-gate/src/handler.rs:1159"]
    UP{"pod server answered?<br/>crates/stratum-gate/src/handler.rs:1167"}
    JD{"200, exactly one text/turtle, at most one ETag<br/>and Last-Modified, body at most 64 KiB?<br/>crates/stratum-gate/src/handler.rs:1170"}
    C2{"checked again under the lock<br/>once the answer is in<br/>crates/stratum-gate/src/handler.rs:1017"}
    WC["200 with the seven permitted fields<br/>crates/stratum-gate/src/handler.rs:1103"]
    R404["404, the same as a private or missing card<br/>crates/stratum-gate/src/handler.rs:233"]
    R503["503 no directory, lease expired or busy<br/>crates/stratum-gate/src/handler.rs:228"]
    RPU["503 pod_unavailable<br/>crates/stratum-gate/src/handler.rs:219"]
    TO["deadline passed: closed with no answer<br/>crates/stratum-gate/src/handler.rs:1012"]
    SE -- "no" --> SIG
    SE -- "yes" --> TG
    TG -- "no" --> SIG
    TG -- "yes" --> DL --> C1
    C1 -- "owner not served" --> R404
    C1 -- "no directory or lease out" --> R503
    C1 -- "yes" --> SL
    SL -- "no" --> R503
    SL -- "yes" --> FE --> UP
    UP -- "no or broke off" --> RPU
    UP -- "yes" --> JD
    JD -- "no" --> R404
    JD -- "yes" --> C2
    C2 -- "no" --> R404
    C2 -- "yes" --> WC
    DL -.-> TO
```

**What it shows.** The one request the gate serves without a signature. It is selected between decisions 4 and 5, only on the member listener, only for `GET` or `HEAD`, only with no `Authorization` field at all, and only when the target as received equals the profile path with no decoding (`crates/stratum-gate/src/handler.rs:655`, `crates/stratum-gate/src/handler.rs:663`, `crates/stratum-node-core/src/profile.rs:131`). Anything else falls through to decision 5 and is 401 as in Step 2 (`crates/stratum-gate/src/handler.rs:670`). The owner and the lease are judged against the directory held at the time, under its lock, before forwarding and again once the answer is in (`crates/stratum-gate/src/handler.rs:1002`, `crates/stratum-gate/src/handler.rs:1017`). Upstream carries only `Host`, `Accept: text/turtle` and `Connection: close` (`crates/stratum-gate/src/handler.rs:1162`). Any upstream answer other than a small Turtle 200 becomes the gate's own 404 (`crates/stratum-gate/src/handler.rs:1155`, `crates/stratum-gate/src/handler.rs:1171`, `crates/stratum-gate/src/handler.rs:1178`); for `HEAD` the stated length must be present and at most 64 KiB (`crates/stratum-gate/src/handler.rs:1184`, `crates/stratum-node-core/src/profile.rs:49`). The answer is exactly `Content-Type`, `Content-Length`, `ETag` and `Last-Modified` when upstream sent one, `X-Content-Type-Options: nosniff`, `Content-Security-Policy: sandbox` and `Cache-Control: no-store` (`crates/stratum-gate/src/handler.rs:1103`, `crates/stratum-gate/src/handler.rs:1118`). The exchange takes no write permit, no body budget, no rate token and no replay entry, because it returns before any of them (`crates/stratum-gate/src/handler.rs:664`).

**Why it is this way.** A member's public profile is the purpose of Step 3a's one unsigned route, and suspension keeps it readable (`docs/expectations/step-3a.md:36`, `docs/expectations/step-3a.md:83`). The pod server serves the same document under several spellings, so the gate, not the pod server, confines the read by exact bytes (`docs/expectations/step-3a.md:84`). A caller without a key must not tell a private card from a missing one, nor see the pod server's `Link`, `Updates-Via` or `WAC-Allow` fields (`docs/expectations/step-3a.md:86`). Serving the card discloses to anyone that a key is a `provisioned`, `active` or `suspended` member; the contract accepts this (`docs/expectations/step-3a.md:40`). The 32 slots and the 10 s deadline bound what unauthenticated callers can hold (`docs/expectations/step-3a.md:87`).

**Invariant:** any `Authorization` field, even empty or malformed, selects signed processing: the branch tests that the field is absent, not that it is valid (`crates/stratum-gate/src/handler.rs:661`).

**Invariant:** a card is never relayed for an owner who left the served states, or after the lease ran out, while the exchange was in flight: the second check runs after the answer and before the write (`crates/stratum-gate/src/handler.rs:1017`, `crates/stratum-gate/src/handler.rs:1018`).

**Invariant:** every refused profile answer is written within the same deadline as a served one, and a write that misses it closes the connection with no status (`crates/stratum-gate/src/handler.rs:1041`, `crates/stratum-gate/src/handler.rs:1051`).

## NODE-04.14 Application keys and the proxy listener

> **Superseded** by NODE-04.17 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    PL["--proxy-listen binds a second listener<br/>crates/stratum-gate/src/lib.rs:630"]
    PP["at most 16 proxy connections, each also<br/>holding one of the 256 global permits<br/>crates/stratum-gate/src/lib.rs:687"]
    AKP["directory app_keys: key and owner,<br/>lowercase hex, no key listed twice<br/>crates/stratum-gate/src/directory.rs:242"]
    CF["a key in both members and app_keys:<br/>dropped from app_keys, member state unknown<br/>crates/stratum-gate/src/directory.rs:257"]
    LS{"which listener?<br/>crates/stratum-gate/src/handler.rs:562"}
    PX{"listed key, not conflicted, owner active,<br/>owner is the pod in the path, not an ACL?<br/>crates/stratum-gate/src/handler.rs:564"}
    MM{"a listed application key<br/>that is not conflicted?<br/>crates/stratum-gate/src/handler.rs:573"}
    MS["member rules, NODE-04.16<br/>crates/stratum-gate/src/handler.rs:579"]
    RT["after the body, under the permit lock:<br/>the same application-key test again<br/>crates/stratum-gate/src/directory.rs:362"]
    OK["signature, owner, size, budgets, rate,<br/>replay, as any signed request<br/>crates/stratum-gate/src/handler.rs:595"]
    AF["403 app_forbidden<br/>crates/stratum-gate/src/handler.rs:159"]
    PL --> PP --> LS
    AKP --> CF --> LS
    LS -- "proxy" --> PX
    LS -- "member" --> MM
    PX -- "no" --> AF
    PX -- "yes" --> OK --> RT
    RT -- "no longer" --> AF
    MM -- "yes" --> AF
    MM -- "no" --> MS
```

**What it shows.** The gate has a second listener, bound only when `--proxy-listen` is given (the `proxy_listen` option of `crates/stratum-gate/src/main.rs` and `start` in `crates/stratum-gate/src/lib.rs`, at ba06669). Its connections take a permit from a 16-permit semaphore and then one of the 256 global permits, so members keep at least 240 (`crates/stratum-gate/src/lib.rs:234`, `crates/stratum-gate/src/lib.rs:1063`, `crates/stratum-gate/src/lib.rs:1073`). On it, decision 6 admits a claimed author only when the directory lists it as an application key, the key is not conflicted, its owner is `active` and not conflicted, the owner is the pod in the path, and the path is not an ACL (`crates/stratum-gate/src/handler.rs:684`, `crates/stratum-gate/src/directory.rs:280`, `crates/stratum-gate/src/directory.rs:288`). On the member listener a listed application key is refused 403 `app_forbidden` before the member rules (`crates/stratum-gate/src/handler.rs:693`). A key listed in both roles is removed from `app_keys` and its member state set to unknown, so it is refused in both roles while the rest of the directory is kept (`crates/stratum-gate/src/directory.rs:257`, `crates/stratum-gate/src/directory.rs:260`). After the body the same test runs again under the permit lock (`crates/stratum-gate/src/directory.rs:362`). Admission routes and the unsigned profile read are not served on the proxy listener (`crates/stratum-gate/src/handler.rs:528`, `crates/stratum-gate/src/handler.rs:659`). The ACL test is the one shared function of `stratum-node-core` (PUB-01).

**Why it is this way.** A compromised pod proxy must be bound by the gate's own listener limits, not only by its own (`docs/expectations/step-3b.md:356`). The directory lists only enabled keys whose owner is `active`, and the gate refuses any key not listed, so a suspension or a disabled key takes effect at the gate when it applies the revision, before the signer acts (`docs/expectations/step-3b.md:355`). The application key is re-checked after the body as Step 3a's second test is (`docs/expectations/step-3b.md:358`). At this revision the pod proxy (Step 3b-2) is not built: the listener's only client is the 3b-1 direct-signing test harness (`docs/expectations/step-3b.md:356`).

**Invariant:** an application key is never admitted on the member listener and a member key never on the proxy listener: the member branch refuses any listed, non-conflicted application key, and `app_owner` returns nothing for a key that is not in `app_keys` (`crates/stratum-gate/src/handler.rs:693`, `crates/stratum-gate/src/directory.rs:284`).

**Invariant:** an application key reaches only its owner's pod and never an ACL: decision 6 on the proxy listener and the re-test after the body both demand `app_owner` equal to the path's owner and a non-ACL path (`crates/stratum-gate/src/handler.rs:684`, `crates/stratum-gate/src/directory.rs:362`).

**Drift (contract vs deploy):** the contract puts the second listener "on `proxy-gate` only" (`docs/expectations/step-3b.md:356`), but the Compose file binds it to every interface of the gate container (`0.0.0.0` port 7462 in the gate's command in `deploy/compose.yml` at ba06669), which also joins `gate-pod` and `gate-edge` (the gate's `networks:` list there), so the proxy listener is reachable from those networks too. Only the member port is published to the host (`deploy/compose.yml:179`).

## NODE-04.15 The signed pod-request rate limits

```mermaid
flowchart TB
    HDK{"head pre-check after decision 8:<br/>every applicable bucket holds a token?<br/>crates/stratum-gate/src/ratelimit.rs:209"}
    R429A["429 rate_limited with Retry-After,<br/>no token taken, no body read<br/>crates/stratum-gate/src/handler.rs:742"]
    BODY["size, quota, budget, body read<br/>crates/stratum-gate/src/handler.rs:757"]
    TK{"at forwarding, under the permit lock:<br/>every applicable bucket holds a token?<br/>crates/stratum-gate/src/ratelimit.rs:227"}
    PB["principal bucket, verified signer,<br/>10 a second, burst 20<br/>crates/stratum-gate/src/ratelimit.rs:27"]
    AB["application keys together, proxy listener only,<br/>20 a second, burst 20<br/>crates/stratum-gate/src/ratelimit.rs:244"]
    NB["the whole node, 40 a second, burst 40<br/>crates/stratum-gate/src/ratelimit.rs:252"]
    TAKE["one token taken from each<br/>crates/stratum-gate/src/ratelimit.rs:243"]
    R429B["429 with the longest Retry-After,<br/>nothing taken, budget returned<br/>crates/stratum-gate/src/ratelimit.rs:236"]
    NEXT["replay reservation, then the send<br/>crates/stratum-gate/src/handler.rs:807"]
    HDK -- "no" --> R429A
    HDK -- "yes" --> BODY --> TK
    TK -.-> PB
    TK -.-> AB
    TK -.-> NB
    TK -- "no" --> R429B
    TK -- "yes" --> TAKE --> NEXT
```

**What it shows.** Every signed pod request passes token buckets on the monotonic clock: one per principal, keyed on the verified signer; one for all application keys together, applied only on the proxy listener; and one for the whole node (`crates/stratum-gate/src/ratelimit.rs:6`, `crates/stratum-gate/src/handler.rs:741`, `crates/stratum-gate/src/directory.rs:604`). When the head has passed decision 8, the buckets are only looked at: if one is already empty the request is 429 then, so the client does not send a body for nothing (`crates/stratum-gate/src/handler.rs:735`, `crates/stratum-gate/src/ratelimit.rs:206`). The tokens are taken once the body is in, under the permit lock, after the re-test and the pause, all at once or not at all (`crates/stratum-gate/src/directory.rs:603`, `crates/stratum-gate/src/ratelimit.rs:224`). `Retry-After` is the longest wait among the short buckets, at least 1 s (`crates/stratum-gate/src/ratelimit.rs:172`, `crates/stratum-gate/src/handler.rs:204`). Full per-principal buckets are dropped once more than 256 are held (`crates/stratum-gate/src/ratelimit.rs:256`). The binary always uses the default limits; only tests replace them (`crates/stratum-gate/src/ratelimit.rs:47`, `crates/stratum-gate/src/lib.rs:488`). Admission and the unsigned profile read are not counted.

**Why it is this way.** The pod server's replay guard refuses rather than evicts when its 10,000-entry cache is full, so without a limit one client could make every member's signed requests fail with 401 (`docs/expectations/step-3b.md:363`). Tokens are taken at forwarding so that the 122 s the pod server keeps an entry plus the 60 s upstream deadline bound the window, and the node bucket keeps that cache at most about three quarters full from gated traffic (`docs/expectations/step-3b.md:371`, `docs/expectations/step-3b.md:373`). The limits are constants of the gate, not node configuration (`docs/expectations/step-3b.md:379`).

**Invariant:** a 429 reserves no replay entry and is not forwarded: the take happens inside the permit call, which returns before the replay reservation is reached (`crates/stratum-gate/src/directory.rs:605`, `crates/stratum-gate/src/handler.rs:802`, `crates/stratum-gate/src/handler.rs:817`).

**Invariant:** a refused take changes no bucket: every applicable bucket is refilled and tested before any is debited (`crates/stratum-gate/src/ratelimit.rs:234`, `crates/stratum-gate/src/ratelimit.rs:235`).

**Debt:** the tokens are taken before the start-time test, the replay reservation and the exchange, so a request then refused 401 or 503 at decision 10, or ending in 502 or 504, has spent its tokens without reaching the pod server's cache (`crates/stratum-gate/src/directory.rs:604`, `crates/stratum-gate/src/handler.rs:809`, `crates/stratum-gate/src/handler.rs:817`). The contract places the take immediately before the reservation and accepts this (`docs/expectations/step-3b.md:373`).

## NODE-04.16 How each member state is judged

```mermaid
flowchart TB
    LK["state of the key in the directory held<br/>crates/stratum-gate/src/directory.rs:307"]
    PA["provisioned: requester only on own pod,<br/>owner only to itself, profile served<br/>crates/stratum-gate/src/directory.rs:321"]
    AC["active: admitted as requester and owner,<br/>profile served<br/>crates/stratum-gate/src/directory.rs:320"]
    SU["suspended: 403 suspended as requester<br/>and as owner, profile served<br/>crates/stratum-gate/src/directory.rs:324"]
    NL["not listed, removed included: 403 as requester,<br/>404 as owner, profile 404<br/>crates/stratum-gate/src/directory.rs:325"]
    UN["a state this gate does not know:<br/>refused in both roles, profile 404<br/>crates/stratum-gate/src/directory.rs:326"]
    PS["profile served for provisioned, active, suspended<br/>crates/stratum-gate/src/directory.rs:347"]
    RQ["after the body: suspended or unknown at<br/>either end is 403 suspended<br/>crates/stratum-gate/src/directory.rs:372"]
    LK --> PA
    LK --> AC
    LK --> SU
    LK --> NL
    LK --> UN
    PA --> PS
    AC --> PS
    SU --> PS
    SU --> RQ
    UN --> RQ
```

**What it shows.** `requester` and `owner` turn a key's directory state into a standing for decisions 6 and 8, and `recheck` uses the same two functions after the body (`crates/stratum-gate/src/directory.rs:318`, `crates/stratum-gate/src/directory.rs:333`, `crates/stratum-gate/src/directory.rs:359`). A `suspended` requester is refused 403 `suspended` at decision 6, and a `suspended` owner 403 `suspended` at decision 8 whoever signs, the owner included (`crates/stratum-gate/src/handler.rs:702`, `crates/stratum-gate/src/handler.rs:726`). A key that is not listed, which covers `removed`, `cancelled` and `reserved`, is 403 as a requester and 404 as an owner, as a stranger is (`crates/stratum-gate/src/handler.rs:708`, `crates/stratum-gate/src/handler.rs:732`). The directory's members are `provisioned`, `active`, `suspended` or a name this build does not know; a known state that is never listed makes the whole answer invalid (`crates/stratum-gate/src/directory.rs:224`, `crates/stratum-node-core/src/admission.rs:480`). A suspended owner's profile card is still served (`crates/stratum-gate/src/directory.rs:347`).

**Why it is this way.** Suspension is a change to the directory: the controller commits the state and publishes a revision, and the gate needs no new channel or key to enforce it (`docs/expectations/step-3a.md:64`). 403 for a suspended owner and 404 for a removed one follow D04 and R07 (`docs/expectations/step-3a.md:72`). Unknown states fail closed one member at a time, so a newer controller cannot make an older gate drop the whole directory (`docs/expectations/step-3a.md:75`).

**Invariant:** a suspended key reaches no pod while the gate holds the revision: decision 6, decision 8 and the re-test after the body each refuse `suspended` at either end (`crates/stratum-gate/src/directory.rs:324`, `crates/stratum-gate/src/directory.rs:335`, `crates/stratum-gate/src/directory.rs:373`).

**Tension (code vs code):** a requester in a state this gate does not know is refused 403 `forbidden` (`not_member`) at decision 6 (`crates/stratum-gate/src/handler.rs:707`), but 403 `suspended` when the same state is met in the re-test after the body (`crates/stratum-gate/src/directory.rs:372`, `crates/stratum-gate/src/directory.rs:374`), so the error code for one state depends on when the gate read it. The contract specifies `suspended` only for the re-test (`docs/expectations/step-3a.md:147`).


## NODE-04.17 Application keys, the proxy listener and the tenant routes

> **Superseded** by NODE-04.18 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    PL["--proxy-listen IP:PORT or HOST:PORT<br/>crates/stratum-gate/src/main.rs:32"]
    LIM{"proxy connection limit above 16<br/>or body budget above 128 MiB?<br/>crates/stratum-gate/src/lib.rs:891"}
    PLR["start refused, StartError ProxyLimit<br/>crates/stratum-gate/src/lib.rs:648"]
    RES["a host name resolved once at start,<br/>every address it names kept<br/>crates/stratum-gate/src/lib.rs:914"]
    UNR["start refused, ProxyUnresolved<br/>crates/stratum-gate/src/lib.rs:926"]
    BND["each address bound, one accept loop each<br/>crates/stratum-gate/src/lib.rs:799"]
    PP["one 16-permit semaphore for all proxy addresses,<br/>each connection also holds a global permit<br/>crates/stratum-gate/src/lib.rs:853"]
    CL{"tenant route path, matched exactly?<br/>crates/stratum-gate/src/handler.rs:447"}
    TN{"proxy listener, or a listed or<br/>conflicted application key?<br/>crates/stratum-gate/src/handler.rs:552"}
    T404["404, nothing forwarded in 3b-1<br/>crates/stratum-gate/src/handler.rs:569"]
    LS{"which listener?<br/>crates/stratum-gate/src/handler.rs:632"}
    PX{"listed key on its owner's<br/>non-ACL pod path?<br/>crates/stratum-gate/src/handler.rs:634"}
    MM{"a listed application key<br/>that is not conflicted?<br/>crates/stratum-gate/src/handler.rs:643"}
    MS["member rules, NODE-04.16<br/>crates/stratum-gate/src/handler.rs:649"]
    RT["after the body, under the permit lock:<br/>the same application-key test again<br/>crates/stratum-gate/src/directory.rs:362"]
    AF["403 app_forbidden<br/>crates/stratum-gate/src/handler.rs:189"]
    PL --> LIM
    LIM -- "yes" --> PLR
    LIM -- "no" --> RES
    RES -- "no address" --> UNR
    RES --> BND --> PP --> CL
    CL -- "yes" --> TN
    TN -- "yes" --> AF
    TN -- "no" --> T404
    CL -- "pod route" --> LS
    LS -- "proxy" --> PX
    LS -- "member" --> MM
    PX -- "no" --> AF
    PX -- "yes" --> RT
    RT -- "no longer" --> AF
    MM -- "yes" --> AF
    MM -- "no" --> MS
```

**What it shows.** `--proxy-listen` now takes an address or a host name with a port (`crates/stratum-gate/src/main.rs:35`, `crates/stratum-gate/src/lib.rs:276`). Before anything is bound, `start` refuses a proxy connection limit above 16 or a proxy body budget above 128 MiB with `StartError::ProxyLimit`, where before a higher figure was silently capped (`crates/stratum-gate/src/lib.rs:830`, `crates/stratum-gate/src/lib.rs:974`, `crates/stratum-gate/src/lib.rs:981`, `crates/stratum-gate/src/lib.rs:234`, `crates/stratum-gate/src/lib.rs:240`). A host name is resolved once, duplicates dropped, and a name that resolves to nothing stops the gate (`crates/stratum-gate/src/lib.rs` at aff3114, `crates/stratum-gate/src/lib.rs:1011`). Every resolved address must pass the loopback rule and is bound with its own accept loop, all sharing one 16-permit semaphore (`crates/stratum-gate/src/lib.rs` at aff3114, `crates/stratum-gate/src/lib.rs` at aff3114, `crates/stratum-gate/src/lib.rs:925`). The Compose file passes `gate-proxy-listener` port 7462, an alias the gate carries on `proxy-gate` alone (`deploy/compose.yml:172`, `deploy/compose.yml:190`, `deploy/compose.yml:192`). Tenant route paths (`/api/v1/catalogue`, `/api/v1/installations` and its one- and two-segment children, no query) are recognised exactly and logged with route class `tenant` (`crates/stratum-gate/src/handler.rs:53`, `crates/stratum-gate/src/handler.rs:447`, `crates/stratum-gate/src/log.rs:27`). On the proxy listener, or from a claimed author that is a listed or conflicted application key, they get 403 `app_forbidden`; anyone else gets 404 and nothing is forwarded (`crates/stratum-gate/src/handler.rs:580`, `crates/stratum-gate/src/handler.rs` at aff3114, `crates/stratum-gate/src/handler.rs` at aff3114). Decision 6 on pod routes is as before (`crates/stratum-gate/src/handler.rs:684`, `crates/stratum-gate/src/handler.rs:693`, `crates/stratum-gate/src/directory.rs:280`), and admission routes are refused on the proxy listener (`crates/stratum-gate/src/handler.rs:528`).

**Why it is this way.** The contract puts the second listener "on `proxy-gate` only", at 16 connections and 128 MiB inside the gate's global limits (`docs/expectations/step-3b.md:356`). Binding `0.0.0.0` also bound it on `gate-pod` and `gate-edge`; a network alias exists only on its own network, so resolving it from inside the gate yields the `proxy-gate` address alone (`deploy/compose.yml` at aff3114). A limit above the ceiling would take headroom the contract promises members, so it is refused rather than capped (`crates/stratum-gate/src/lib.rs:970`). An application key is refused on a tenant route as the contract's decision 6 requires (`docs/expectations/step-3b.md:571`). Recorded in the Step 3b-1 review fixes, gate part.

**Invariant:** an application key is never admitted on the member listener and a member key never on the proxy listener: the member branch refuses any listed, non-conflicted application key, and `app_owner` returns nothing for a key that is not in `app_keys` (`crates/stratum-gate/src/handler.rs:693`, `crates/stratum-gate/src/directory.rs:284`).

**Invariant:** an application key reaches only its owner's pod and never an ACL or a tenant route: decision 6 on the proxy listener and the re-test after the body both demand `app_owner` equal to the path's owner and a non-ACL path, and a tenant route refuses the key before any forwarding (`crates/stratum-gate/src/handler.rs:684`, `crates/stratum-gate/src/directory.rs:362`, `crates/stratum-gate/src/handler.rs` at aff3114).

**Invariant:** however many addresses a proxy host name resolves to, the proxy listener serves at most 16 connections in all, because every proxy accept loop takes from one semaphore (`crates/stratum-gate/src/lib.rs:925`, `crates/stratum-gate/src/lib.rs:1063`).

**Invariant:** an idle listener holds no permit: each accept loop accepts a connection first and only then takes its listener permit and a global one, accepting nothing more until it has them, so several proxy addresses can together serve the whole 16 and at most one accepted connection per listener waits unread at the limit (`crates/stratum-gate/src/lib.rs:1046`, `crates/stratum-gate/src/lib.rs:1063`, `crates/stratum-gate/src/lib.rs:1073`, `crates/stratum-gate/src/lib.rs:1120`).

**Open:** the contract's allow-list forwards the tenant routes to `tenant.sock` (`docs/expectations/step-3b.md:570`); the 3b-1 gate forwards none and answers 404, which its own comment leaves to Step 3b-2 (`crates/stratum-gate/src/handler.rs` at aff3114). Whether the listener is bound on the `proxy-gate` address alone under Docker is not exercised in the repository's tests; the review's gate report leaves it to the host trial.

## NODE-04.18 The tenant routes forwarded, and both listeners by name

```mermaid
flowchart TB
    LN["--listen and --proxy-listen take IP:PORT or HOST:PORT<br/>crates/stratum-gate/src/main.rs:25"]
    RS["each name resolved once at start, every address bound,<br/>a name with no address refused<br/>crates/stratum-gate/src/lib.rs:995"]
    LB["every resolved address held to the loopback rule<br/>unless --bind-private-network<br/>crates/stratum-gate/src/lib.rs:855"]
    CL{"tenant route path, matched exactly, no query?<br/>crates/stratum-gate/src/handler.rs:446"}
    DI{"directory held, Host and Origin canonical?<br/>crates/stratum-gate/src/handler.rs:523"}
    T1{"proxy listener?<br/>crates/stratum-gate/src/handler.rs:580"}
    T2{"claimed author a listed or conflicted<br/>application key?<br/>crates/stratum-gate/src/handler.rs:591"}
    T3{"method in the table: GET on the catalogue,<br/>GET or POST elsewhere?<br/>crates/stratum-gate/src/handler.rs:545"}
    T4{"directory lease current?<br/>crates/stratum-gate/src/handler.rs:602"}
    T5{"claimed author an active member?<br/>crates/stratum-gate/src/handler.rs:609"}
    T6{"declared body at most 64 KiB?<br/>crates/stratum-gate/src/handler.rs:947"}
    FW["Authorization, Content-Type and Content-Length only,<br/>to tenant.sock, 60 s, answer relayed<br/>crates/stratum-gate/src/handler.rs:957"]
    AF["403 app_forbidden<br/>crates/stratum-gate/src/handler.rs:583"]
    M5["405 with Allow<br/>crates/stratum-gate/src/handler.rs:600"]
    GU["503 gate_unavailable<br/>crates/stratum-gate/src/handler.rs:153"]
    FB["403 suspended, or forbidden<br/>crates/stratum-gate/src/handler.rs:610"]
    TL["413<br/>crates/stratum-gate/src/handler.rs:947"]
    LN --> RS --> LB --> CL
    CL -- "yes" --> DI --> T1
    T1 -- "yes" --> AF
    T1 -- "no" --> T2
    T2 -- "yes" --> AF
    T2 -- "no" --> T3
    T3 -- "no" --> M5
    T3 -- "yes" --> T4
    T4 -- "no" --> GU
    T4 -- "yes" --> T5
    T5 -- "no" --> FB
    T5 -- "yes" --> T6
    T6 -- "no" --> TL
    T6 -- "yes" --> FW
```

**What it shows.** The tenant routes of Step 3b, `/api/v1/catalogue`, `/api/v1/installations` and its one- and two-segment children, now go to the controller's `tenant.sock` for an `active` member (`crates/stratum-gate/src/handler.rs:53`, `crates/stratum-gate/src/handler.rs:973`). The test runs on the target as received, so any query makes the path an ordinary 404 (`crates/stratum-gate/src/handler.rs:50`). The gate reads the claimed author from `Authorization` without verifying the signature; the controller verifies it (`crates/stratum-gate/src/handler.rs:568`). Forwarding shares the admission routes' tail, so the body bound and the header list are the same (`crates/stratum-gate/src/handler.rs:619`, `crates/stratum-gate/src/handler.rs:939`). A controller that cannot be reached is 503 `controller_unavailable` (`crates/stratum-gate/src/handler.rs:974`). The member listener now resolves a name the way the proxy listener does, and in Compose it is given an alias that exists on `gate-edge` alone (`crates/stratum-gate/src/lib.rs:831`, `deploy/compose.yml:169`).

**Why it is this way.** The contract's allow-list forwards the tenant routes with a method table, the 64 KiB limit and the `active`-member check (`docs/expectations/step-3b.md:570`, `docs/expectations/step-3b.md:545`). Contract revision 2 gave the member listener a name after the 3b-1 host trial found it bound on every interface, including `proxy-gate` (`docs/expectations/step-3b.md:817`). The request grammar, the exchange and the buckets used here are also the pod proxy's, through `wire` (`crates/stratum-gate/src/wire.rs:5`).

**Invariant:** an application key never reaches a tenant route: the proxy listener and a claimed application key are refused before the method or the membership is looked at (`crates/stratum-gate/src/handler.rs:580`, `crates/stratum-gate/src/handler.rs:591`).

**Drift (doc vs code):** the request log's `RouteClass::Tenant` documentation still says Step 3b-1 forwards no tenant route (`crates/stratum-gate/src/log.rs:25`).

**Debt:** a request with no well-formed `Authorization` passes the application-key test and is refused 403 only after the lease check, so an unsigned caller learns whether the gate's lease is current (`crates/stratum-gate/src/handler.rs:605`).
