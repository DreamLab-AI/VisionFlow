---
id: NODE-09
title: The controller's work engine, proxy view and enforcement
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D04, D06]
sources:
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-controller/src/sockets.rs
  - ../stratum/crates/stratum-controller/src/work/mod.rs
  - ../stratum/crates/stratum-controller/src/work/wake.rs
  - ../stratum/crates/stratum-controller/src/work/owners.rs
  - ../stratum/crates/stratum-controller/src/work/scheduler.rs
  - ../stratum/crates/stratum-controller/src/work/launch.rs
  - ../stratum/crates/stratum-controller/src/work/reconcile.rs
  - ../stratum/crates/stratum-controller/src/work/results.rs
  - ../stratum/crates/stratum-controller/src/work/runner.rs
  - ../stratum/crates/stratum-controller/src/work/parts.rs
  - ../stratum/crates/stratum-controller/src/work/enforce.rs
  - ../stratum/crates/stratum-controller/src/runner_client.rs
  - ../stratum/crates/stratum-controller/src/readiness_work.rs
  - ../stratum/crates/stratum-controller/src/proxyview.rs
  - ../stratum/crates/stratum-controller/src/api/proxy.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/convert.rs
  - ../stratum/crates/stratum-store/src/job.rs
  - ../stratum/crates/stratum-store/src/lease.rs
  - ../stratum/crates/stratum-store/src/installation.rs
  - ../stratum/crates/stratum-store/src/schema.rs
  - ../stratum/crates/stratum-node-config/src/config.rs
  - ../stratum/crates/stratum-node-core/src/schedule.rs
  - ../stratum/crates/stratum-work-wire/src/lease.rs
  - ../stratum/crates/stratum-work-wire/src/proxy.rs
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/02-schedules-jobs-and-leases.md` (WK-02) and `docs/diagrams/work/05-internal-wire-contracts.md` (WK-05)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

Step 3b-2 gives `stratumd` a second job: turning installations into containers. On a node started with `--runner-socket` and `--proxy-socket-dir` (which require each other and the pod flags), the controller binds `proxy.sock` in a directory of its own and starts three workers: a scheduler that makes and claims jobs, a reconcile worker that compares the runner's containers with the store, and an enforcement worker that stops work after a suspension, withdrawal or application disable (`crates/stratum-controller/src/main.rs:110`, `crates/stratum-controller/src/server.rs:1161`, `crates/stratum-controller/src/server.rs:973`). Without those flags each worker returns at once and the node behaves as in Step 3b-1 (`crates/stratum-controller/src/work/scheduler.rs:55`, `crates/stratum-controller/src/readiness_work.rs:147`).

The engine drives the store's job and lease rows (NODE-01), speaks to the runner through a blocking client on a blocking thread (`crates/stratum-controller/src/runner_client.rs:99`), opens and closes signing windows through the existing signer bridge (NODE-03), and publishes the lease view the proxy polls (`crates/stratum-controller/src/proxyview.rs:313`). Its lock order is the owner lock, then the writer lock, the directory reservation, `Core` and the signer bridge; a path holds one owner's lock at a time, and `Core` is never held across an `.await` (`crates/stratum-controller/src/work/mod.rs:6`, `crates/stratum-controller/src/work/mod.rs:9`, `crates/stratum-controller/src/work/mod.rs:16`).

Read this topic to learn: how the workers are woken; how a period becomes a job and a job a claimed lease; the order of a launch; what reconcile concludes from a list and when an empty list proves anything; the job and lease states the engine moves; how a result is recorded once; how the proxy view tracks one proxy and decides when it holds a lease; what `enforced` is made of; what the enforcement worker does for each cause; how a withdrawn key is destroyed; and what readiness adds.

Step 3b-2 is released in alpha.4 and exercised on the target host; the engine has been tested against the work-wire doubles and the fake engine. The rest of the controller is NODE-03; the processes on the other side are NODE-06 (runner) and NODE-07 (proxy); the flow end to end is FLOW-07.

## For the business

This is the part of the node that decides when an application runs for a member, and that makes sure it stops when it should. For each installation on a schedule, once a period has ended, the node creates one job for that period and no more; if the node was down for several periods, it runs the latest and records the rest as skipped. It runs a limited number of jobs at once, as the administrator configures.

A job gets three attempts. An attempt counts once its container has actually started; a failed attempt waits 30 seconds, then two minutes, before the next. Each attempt has a deadline set when it is claimed, after which the node ends it whatever it is doing.

When the administrator suspends a member, or a member withdraws an application, or the administrator disables one, the node stops the affected jobs and keys and reports progress in three parts: whether requests are already refused, whether the keys are confirmed off, and whether the containers are confirmed stopped. It does not report "stopped" on a guess: it waits until a list of containers taken after every uncertain start has passed shows nothing still able to run.

## NODE-09.1 Three workers and how they are woken

```mermaid
flowchart TB
    SV["server start spawns the work workers<br/>crates/stratum-controller/src/server.rs:967"]
    SC["scheduler, a pass each wake or 1 s<br/>crates/stratum-controller/src/work/scheduler.rs:46"]
    RC["reconcile, every 2 s while a lease is current,<br/>at least every 30 s<br/>crates/stratum-controller/src/work/reconcile.rs:57"]
    EN["enforcement, rounds every 5 s while work is pending<br/>crates/stratum-controller/src/work/enforce.rs:56"]
    WK["wake pushes one cause to all three queues<br/>crates/stratum-controller/src/work/wake.rs:135"]
    CS["causes: Suspension, Installation, Application,<br/>Lease, Jobs<br/>crates/stratum-controller/src/work/wake.rs:33"]
    QU["queue of 1024, a cause queued once,<br/>overflow means a full pass<br/>crates/stratum-controller/src/work/wake.rs:94"]
    API["routes and the workers themselves raise causes<br/>crates/stratum-controller/src/api/lifecycle.rs:144"]
    API --> WK
    CS --> WK
    WK --> QU
    QU --> SC
    QU --> RC
    QU --> EN
    SV --> SC
    SV --> RC
    SV --> EN
```

**What it shows.** One wake reaches every worker; each reads what it needs from the store rather than trusting the cause (`crates/stratum-controller/src/work/reconcile.rs:121`). A cause other than `Jobs` makes the scheduler publish a new lease view revision (`crates/stratum-controller/src/work/scheduler.rs:62`). Every store access from a worker runs on a blocking thread with one clock reading (`crates/stratum-controller/src/work/runner.rs:183`). What the workers learn in memory, launches in flight and settled leases, is keyed by the view's epoch and lost at restart (`crates/stratum-controller/src/work/runner.rs:89`).

**Why it is this way.** Contract revision 2 adds no schema: a container shown stopped, a closed window and a create of unknown outcome are held in memory and recomputed after a restart (`docs/expectations/step-3b.md:814`).

**Debt:** three files still carry wave 1's `dead_code` allowances marked "remove once they do" (`crates/stratum-controller/src/work/wake.rs:11`, `crates/stratum-controller/src/work/owners.rs:20`, `crates/stratum-controller/src/runner_client.rs:16`).

## NODE-09.2 From a period to a job

```mermaid
flowchart TB
    LS["scheduled installations: active, interval above 0,<br/>owner active in generation, application not disabled<br/>crates/stratum-store/src/installation.rs:1332"]
    AN["anchor = activation minus activation mod interval<br/>crates/stratum-node-core/src/schedule.rs:73"]
    LP["highest period that has a job<br/>crates/stratum-store/src/job.rs:731"]
    EP["latest ended period runs, earlier ones are skipped<br/>crates/stratum-node-core/src/schedule.rs:121"]
    SK["skips written in transactions of at most 512<br/>crates/stratum-controller/src/work/scheduler.rs:49"]
    SP["no job: new skipped job, pending never leased: skipped<br/>crates/stratum-store/src/job.rs:677"]
    CJ["create_job for the run period, actor system<br/>crates/stratum-controller/src/work/scheduler.rs:117"]
    UQ["an existing job for installation and period is returned<br/>crates/stratum-store/src/job.rs:568"]
    LS --> AN --> LP --> EP
    EP --> SK --> SP
    EP --> CJ --> UQ
```

**What it shows.** An installation's interval is 0 for manual runs or between 300 s and one week (`crates/stratum-node-core/src/schedule.rs:153`); period n runs from anchor plus n intervals (`crates/stratum-node-core/src/schedule.rs:96`). Only ended periods are run (`crates/stratum-node-core/src/schedule.rs:108`). A manual run is created by the tenant route, not the scheduler, and is claimed like any other job (`crates/stratum-store/src/job.rs:602`, `crates/stratum-controller/src/work/scheduler.rs:10`). Job identifiers are 32 hex characters from the operating system's generator (`crates/stratum-controller/src/work/scheduler.rs:133`).

**Why it is this way.** The contract allows one job per installation and period, which the schema's unique key enforces (`docs/expectations/step-3b.md:193`, `crates/stratum-store/src/schema.rs:355`).

**Invariant:** at most one job exists per installation and period: `create_job` returns the existing row instead of inserting (`crates/stratum-store/src/job.rs:568`).

## NODE-09.3 Claiming a job

```mermaid
sequenceDiagram
    participant SC as scheduler claims<br/>crates/stratum-controller/src/work/scheduler.rs:300
    participant RN as runner
    participant ST as store claim_lease<br/>crates/stratum-store/src/lease.rs:580
    participant PV as proxy view<br/>crates/stratum-controller/src/proxyview.rs:333
    SC->>SC: room = max_concurrent_jobs minus current leases (crates/stratum-controller/src/work/scheduler.rs:164)
    SC->>SC: eligible jobs, oldest first, twice the room (crates/stratum-controller/src/work/scheduler.rs:173)
    SC->>SC: manifest parsed again against the live ceilings (crates/stratum-controller/src/work/scheduler.rs:217)
    SC->>RN: GET /v1/info, the runner must answer for this node (crates/stratum-controller/src/work/runner.rs:136)
    SC->>SC: earlier leases of the job settled, NODE-09.5 (crates/stratum-controller/src/work/scheduler.rs:273)
    SC->>SC: lease ID and 32-byte secret drawn, SHA-256 kept (crates/stratum-controller/src/work/scheduler.rs:313)
    SC->>ST: claim, deadline = now + timeout (crates/stratum-controller/src/work/scheduler.rs:318)
    ST->>ST: capacity counted again in the transaction (crates/stratum-store/src/lease.rs:634)
    ST->>ST: lease claimed, job pending to running, lease.claimed (crates/stratum-store/src/lease.rs:663)
    SC->>PV: publish the revision that lists the lease (crates/stratum-controller/src/work/scheduler.rs:349)
    SC->>SC: launch task spawned with the secret (crates/stratum-controller/src/work/scheduler.rs:278)
```

**What it shows.** A job is eligible when `pending`, past its backoff, under three counted attempts, with an active installation in its generation, an active owner, an enabled key and an application not disabled (`crates/stratum-store/src/job.rs:766`, `crates/stratum-store/src/job.rs:769`). Nothing is claimed while the runner is silent or answers for another node (`crates/stratum-controller/src/work/runner.rs:143`, `crates/stratum-controller/src/work/runner.rs:147`). The attempt number is set at the claim; the counter moves only when the lease starts (`crates/stratum-store/src/lease.rs:641`). The secret exists in the launch and the create request only (`crates/stratum-controller/src/work/scheduler.rs:352`).

**Why it is this way.** Contract revision 2: the deadline is the claim time plus the manifest's timeout, and the signing window's `until` is the deadline, so claim to start counts against the timeout (`docs/expectations/step-3b.md:811`). The concurrency limit is node configuration, from 1 to 256 (`crates/stratum-node-config/src/config.rs:320`), enforced by the controller at claim rather than by the runner.

**Debt:** a manifest above a ceiling lowered after approval leaves its jobs `pending` for ever, logged on every pass (`crates/stratum-controller/src/work/scheduler.rs:217`).

## NODE-09.4 A launch, step by step

```mermaid
sequenceDiagram
    participant LN as launch steps<br/>crates/stratum-controller/src/work/launch.rs:127
    participant PV as proxy view
    participant RN as runner
    participant SG as signer bridge
    participant ST as store
    LN->>PV: wait with no lock until the proxy holds the lease (crates/stratum-controller/src/work/launch.rs:129)
    LN->>LN: owner lock, lease still launchable (crates/stratum-controller/src/work/launch.rs:133)
    LN->>RN: create with not_after = monotonic now + 30 s (crates/stratum-controller/src/work/launch.rs:139)
    RN-->>LN: unknown outcome, recorded under the lock, give up (crates/stratum-controller/src/work/launch.rs:147)
    RN-->>LN: 4xx refusal, lease expired, counted unless create_expired (crates/stratum-controller/src/work/launch.rs:151)
    RN-->>LN: limits_verified false, expired and counted (crates/stratum-controller/src/work/launch.rs:167)
    LN->>LN: still launchable, else wake enforcement (crates/stratum-controller/src/work/launch.rs:180)
    LN->>SG: open the window until the deadline, retry every 2 s (crates/stratum-controller/src/work/launch.rs:184)
    LN->>LN: still launchable, else close the window (crates/stratum-controller/src/work/launch.rs:189)
    LN->>ST: start_lease with the container name (crates/stratum-controller/src/work/launch.rs:197)
    ST-->>LN: claimed to started, attempts plus one, lease.started (crates/stratum-store/src/lease.rs:717)
    LN->>PV: publish a revision (crates/stratum-controller/src/work/launch.rs:203)
```

**What it shows.** The launch checks the lease four times under the owner lock, before the create, after it, after the window and in the store's own start (`crates/stratum-controller/src/work/launch.rs:1`). The proxy wait ends on the deadline or when the lease stops being current (`crates/stratum-controller/src/work/launch.rs:260`). A runner answer of 5xx, `daemon_unavailable` or `daemon_error`, or no answer, is an unknown outcome (`crates/stratum-controller/src/work/runner.rs:113`). The create is sent while the owner lock is held (`crates/stratum-controller/src/work/launch.rs:141`).

**Why it is this way.** The contract moves a lease to `started` after the proxy holds it, the runner reports the container running and the window is open (`docs/expectations/step-3b.md:195`), and opens the window only after the limits are verified (`docs/expectations/step-3b.md:416`). Rule 1 of "What stopped means": creates and stops for one owner are serialised in the controller (`docs/expectations/step-3b.md:285`).

**Tension (contract vs code):** E3b.19 counts an attempt only once the runner has recorded a start (`docs/expectations/step-3b.md:606`); a known 4xx create refusal such as `image_absent` is expired as a lost claim with `container_started` true and counts, although no container started (`crates/stratum-controller/src/work/launch.rs:159`, `crates/stratum-controller/src/work/launch.rs:241`).

**Debt:** an unknown outcome, or a launch that gives up waiting for the proxy or the signer, leaves the lease `claimed`; only reconcile's lost-claim judgement or the deadline ends it (`crates/stratum-controller/src/work/launch.rs:130`, `crates/stratum-controller/src/work/launch.rs:149`, `crates/stratum-controller/src/work/launch.rs:186`).

## NODE-09.5 When an empty list proves stopped

```mermaid
flowchart TB
    UC["unknown create recorded as lease and not_after,<br/>per owner, in memory<br/>crates/stratum-controller/src/work/owners.rs:93"]
    LB["list began, monotonic, read before the call<br/>crates/stratum-controller/src/work/scheduler.rs:378"]
    LC["a listed container resolves its lease's unknown create<br/>crates/stratum-controller/src/work/owners.rs:136"]
    P1{"list began 30 s or more after process start?<br/>crates/stratum-controller/src/work/owners.rs:160"}
    P2{"and after every unknown create's not_after?<br/>crates/stratum-controller/src/work/owners.rs:164"}
    YS["empty list proves stopped, passed unknowns forgotten<br/>crates/stratum-controller/src/work/owners.rs:173"]
    NO["proves nothing yet<br/>crates/stratum-controller/src/work/owners.rs:155"]
    UC --> LB --> LC --> P1
    P1 -- "no" --> NO
    P1 -- "yes" --> P2
    P2 -- "no" --> NO
    P2 -- "yes" --> YS
```

**What it shows.** After a restart every create of the earlier process is unknown, so for the first 30 s nothing can be proven absent (`crates/stratum-controller/src/work/owners.rs:57`). The same rule serves settling a job's earlier lease before its next claim (`crates/stratum-controller/src/work/scheduler.rs:380`), judging a lost claim (`crates/stratum-controller/src/work/reconcile.rs:96`) and the enforcement proof (`crates/stratum-controller/src/work/parts.rs:208`).

**Why it is this way.** Rule 3 of "What stopped means": a create of unknown outcome stays recorded under its owner, and `not_after` bounds how long it can still take effect (`docs/expectations/step-3b.md:287`, `crates/stratum-work-wire/src/lease.rs:254`).

**Debt:** settling cannot succeed in the first 30 s after a start, so a retried job waits at least that long after a restart (`crates/stratum-controller/src/work/scheduler.rs:384`).

## NODE-09.6 A reconcile pass

```mermaid
flowchart TB
    EX["expire leases past their deadline, no runner needed<br/>crates/stratum-controller/src/work/reconcile.rs:147"]
    NC{"runner answers for this node?<br/>crates/stratum-controller/src/work/reconcile.rs:148"}
    RW["first pass: reopen windows of started leases<br/>crates/stratum-controller/src/work/reconcile.rs:151"]
    LS["list every container, no owner filter<br/>crates/stratum-controller/src/work/reconcile.rs:158"]
    OW["per owner, under the owner lock, sorted<br/>crates/stratum-controller/src/work/reconcile.rs:177"]
    A1["started lease, exited container: end without result,<br/>exit code kept, container removed<br/>crates/stratum-controller/src/work/reconcile.rs:292"]
    A2["claimed lease not launching here: lost claim judged<br/>crates/stratum-controller/src/work/reconcile.rs:297"]
    A3["container of no current lease: stopped and removed<br/>crates/stratum-controller/src/work/reconcile.rs:314"]
    A4["started lease, no container: end without result<br/>crates/stratum-controller/src/work/reconcile.rs:325"]
    JG["started or running: expire counted, created never started:<br/>uncounted, absent: wait for rule 3<br/>crates/stratum-controller/src/work/reconcile.rs:92"]
    EX --> NC
    NC -- "no" --> STOP["pass ends<br/>crates/stratum-controller/src/work/reconcile.rs:161"]
    NC -- "yes" --> RW --> LS --> OW
    OW --> A1
    OW --> A2 --> JG
    OW --> A3
    OW --> A4
```

**What it shows.** Containers whose launch is in flight in this process are left alone (`crates/stratum-controller/src/work/reconcile.rs:283`). A container is removed only once shown stopped; a failure is left for the next pass (`crates/stratum-controller/src/work/reconcile.rs:379`, `crates/stratum-controller/src/work/reconcile.rs:394`). A result that arrived first is left alone (`crates/stratum-controller/src/work/reconcile.rs:366`).

**Why it is this way.** The contract has the controller list the runner's containers at every start and every 30 s, holding each owner's lifecycle lock (`docs/expectations/step-3b.md:224`); the build plan's 2 s poll while a lease is started bounds how late an exit is read (`crates/stratum-controller/src/work/reconcile.rs:57`). A signer restart closes every window, so the first pass reopens those of started leases (`docs/expectations/step-3b.md:330`).

**Debt:** a `started` lease whose container is listed as `created` is neither ended nor stopped (`crates/stratum-controller/src/work/reconcile.rs:291`); and while the runner check fails, windows are not reopened and lost claims are not judged (`crates/stratum-controller/src/work/reconcile.rs:148`).

## NODE-09.7 Job and lease states the engine moves

```mermaid
stateDiagram-v2
    [*] --> pending: create_job or a manual run, crates/stratum-store/src/job.rs:575
    pending --> skipped: a later period ended first, crates/stratum-store/src/job.rs:677
    pending --> running: claim, lease claimed, crates/stratum-store/src/lease.rs:663
    running --> succeeded: result created or existing, crates/stratum-store/src/job.rs:165
    running --> conflict: result conflict, crates/stratum-store/src/job.rs:165
    running --> failed: insufficient_storage, not_granted, or three attempts, crates/stratum-store/src/lease.rs:509
    running --> pending: attempt ended or expired, backoff 30 s then 120 s, crates/stratum-store/src/lease.rs:522
    pending --> cancelled: revocation, crates/stratum-store/src/lease.rs:411
    running --> cancelled: revocation, crates/stratum-store/src/lease.rs:411
```

**What it shows.** The job side of every lease transition, each made in one store transaction with its lease (`crates/stratum-store/src/lease.rs:981`). A lease is `claimed`, then `started`, then `ended` by a result or an exit, `expired` by its deadline or a lost claim, or `revoked` (`crates/stratum-store/src/lease.rs:709`, `crates/stratum-store/src/lease.rs:887`, `crates/stratum-store/src/lease.rs:955`). Only a deadline, or a lost claim whose container started, counts as an attempt on expiry (`crates/stratum-store/src/lease.rs:948`). The backoff is 30 s after one counted attempt and 120 s after two (`crates/stratum-store/src/job.rs:42`, `crates/stratum-store/src/job.rs:447`).

**Why it is this way.** The contract's job lifecycle: at most three attempts, 30 s then 120 s, and expiry with its job change in one transaction, `job.failed` when final (`docs/expectations/step-3b.md:197`, `docs/expectations/step-3b.md:198`).

**Tension (contract vs code):** the contract names `insufficient_storage` as the result that fails a job at once (`docs/expectations/step-3b.md:389`); the store fails it at once on `not_granted` as well (`crates/stratum-store/src/job.rs:169`).

## NODE-09.8 Recording a result once

```mermaid
sequenceDiagram
    participant PX as proxy
    participant RT as results route<br/>crates/stratum-controller/src/api/proxy.rs:174
    participant RC as results.record<br/>crates/stratum-controller/src/work/results.rs:67
    participant ST as store record_result<br/>crates/stratum-store/src/lease.rs:756
    PX->>RT: POST results, at most 64 KiB, else 413 (crates/stratum-controller/src/api/proxy.rs:175)
    RT->>RC: parsed report
    RC->>RC: key = lease + SHA-256 of the canonical body (crates/stratum-controller/src/work/results.rs:68)
    RC->>ST: record
    ST->>ST: same hash already stored, the stored acknowledgement (crates/stratum-store/src/lease.rs:769)
    ST->>ST: other hash, or lease not started, job not running, generation moved, conflict (crates/stratum-store/src/lease.rs:785)
    ST->>ST: job state from the outcome, lease ended with hash and acknowledgement (crates/stratum-store/src/lease.rs:820)
    RC->>RC: fresh record, listing forgotten, revision published, workers woken (crates/stratum-controller/src/work/results.rs:82)
    RT-->>PX: 200 stored bytes, 409 conflict, 400 invalid (crates/stratum-controller/src/api/proxy.rs:183)
```

**What it shows.** The acknowledgement is `{"job","state"}`, stored with the lease and returned byte for byte on an identical resubmission, which writes nothing (`crates/stratum-controller/src/work/results.rs:53`, `crates/stratum-controller/src/work/results.rs:89`). The audit records `job.succeeded`, `job.conflict`, or `lease.ended` then `job.failed` (`crates/stratum-store/src/lease.rs:842`, `crates/stratum-store/src/lease.rs:851`).

**Why it is this way.** The contract makes the result route idempotent by lease and canonical body hash (`docs/expectations/step-3b.md:492`), and revision 2 keeps ended leases in the view for 300 s so a resubmission still arrives (`crates/stratum-store/src/lease.rs:1177`).

**Debt:** a result for an unknown lease, a different body and a lease that is no longer current are all the same 409 with one message (`crates/stratum-controller/src/api/proxy.rs:185`).

## NODE-09.9 The proxy view: one proxy, newest wins

```mermaid
sequenceDiagram
    participant PX as proxy
    participant RT as leases route<br/>crates/stratum-controller/src/api/proxy.rs:69
    participant TR as ProxyView tracker<br/>crates/stratum-controller/src/proxyview.rs:389
    PX->>RT: GET leases, boot, epoch and after, wait, pod_auth_refused
    RT->>TR: visit at monotonic now (crates/stratum-controller/src/api/proxy.rs:83)
    TR->>TR: replaced boot, 409 (crates/stratum-controller/src/proxyview.rs:389)
    TR->>TR: unseen boot takes over at once, the old one's parked poll woken (crates/stratum-controller/src/proxyview.rs:393)
    TR->>TR: applied raised only upward, for this epoch only (crates/stratum-controller/src/proxyview.rs:409)
    RT->>RT: park only when after is this epoch's current revision (crates/stratum-controller/src/api/proxy.rs:90)
    RT->>RT: revision read first, then the view built from the store (crates/stratum-controller/src/api/proxy.rs:105)
    RT->>RT: max_body_bytes = smaller of manifest and node limit (crates/stratum-controller/src/convert.rs:442)
    RT->>TR: answered, unless replaced meanwhile (crates/stratum-controller/src/proxyview.rs:241)
    RT-->>PX: epoch, rev, lease_secs 300, origin, leases (crates/stratum-controller/src/api/proxy.rs:117)
```

**What it shows.** The view lists `claimed`, `started` and recently `ended` leases with secret hashes; a revoked or expired lease is never listed (`crates/stratum-controller/src/convert.rs:133`, `crates/stratum-controller/src/convert.rs:139`, `crates/stratum-controller/src/convert.rs:436`). The proxy holds a lease when the tracked boot's applied revision is at or above the revision that first listed it (`crates/stratum-controller/src/proxyview.rs:356`). Up to 65,536 replaced boots are remembered, after which new boots are refused (`crates/stratum-controller/src/proxyview.rs:95`, `crates/stratum-controller/src/proxyview.rs:394`). The epoch is drawn at each start (`crates/stratum-controller/src/server.rs:943`).

**Why it is this way.** Contract revision 2 replaced "refuse a second boot while one is live" with newest wins, because a restarted proxy must be served at once, and kept the 310 s interval after the replaced proxy's last answer across a controller restart (`docs/expectations/step-3b.md:806`); the tracker opens that window at process start (`crates/stratum-controller/src/proxyview.rs:281`).

**Open:** after a takeover the new boot must report a revision at or above the listing before it holds a lease, so a restarted proxy needs at least two polls before a launch proceeds (`crates/stratum-controller/src/proxyview.rs:356`).

## NODE-09.10 What `enforced` is made of

```mermaid
flowchart TB
    EF["enforced = all three parts complete<br/>crates/stratum-controller/src/work/parts.rs:268"]
    AU["authorisation = gate part and proxy part<br/>crates/stratum-controller/src/work/parts.rs:258"]
    GP["gate: polled at or after the floor revision,<br/>or 310 s fallback, Step 3a<br/>crates/stratum-controller/src/work/parts.rs:283"]
    PP["proxy: acknowledged at or after the floor,<br/>or 310 s since the last answer with none pending<br/>crates/stratum-controller/src/proxyview.rs:439"]
    KP["keys: every key destroyed, or confirmed not enabled<br/>at or after its revision, signer reconciled here<br/>crates/stratum-controller/src/work/parts.rs:227"]
    WP["work: a stopped proof recorded for the scope<br/>crates/stratum-controller/src/work/parts.rs:373"]
    AR["archive and remove wait on authorisation only<br/>crates/stratum-controller/src/api/lifecycle.rs:419"]
    EF --> AU
    EF --> KP
    EF --> WP
    AU --> GP
    AU --> PP
    AU -.-> AR
```

**What it shows.** Enforcement is not stored; it is recomputed after a start from the proofs and floors held in memory (`crates/stratum-controller/src/work/parts.rs:7`, `crates/stratum-controller/src/work/parts.rs:98`). A fresh suspension on a node with work answers `enforcing`, because no list has yet been taken (`crates/stratum-controller/src/api/lifecycle.rs:107`). On a node without work the member's enforcement is Step 3a's gate condition alone (`crates/stratum-controller/src/work/parts.rs:337`).

**Why it is this way.** The contract's "What `enforced` means": the gate and the proxy each acknowledge the revision or 310 s pass, the signer confirms the keys disabled and the windows closed, and the runner's list shows nothing that may run (`docs/expectations/step-3b.md:266`, `docs/expectations/step-3b.md:269`, `docs/expectations/step-3b.md:271`). Archive and remove wait for authorisation only (`docs/expectations/step-3b.md:275`).

**Tension (contract vs code):** condition 3 includes "its windows closed" (`docs/expectations/step-3b.md:271`); the keys part consults key confirmations only, and the windows are tracked by the enforcement worker's own step (`crates/stratum-controller/src/work/parts.rs:219`, `crates/stratum-controller/src/work/enforce.rs:412`).

## NODE-09.11 The enforcement worker, by cause

```mermaid
flowchart TB
    CA["cause taken; Jobs ignored<br/>crates/stratum-controller/src/work/enforce.rs:112"]
    subgraph susp["Suspension"]
        S1["owner lock, member read again, stale suspension: done<br/>crates/stratum-controller/src/work/enforce.rs:368"]
        S2["key sync requested, windows of non-current leases closed<br/>crates/stratum-controller/src/work/enforce.rs:376"]
        S3["stop every container of the owner, then list and judge<br/>crates/stratum-controller/src/work/enforce.rs:390"]
    end
    subgraph inst["Installation: withdrawn, removed or app disabled"]
        I1["owner lock, floor recorded once, key sync, windows<br/>crates/stratum-controller/src/work/enforce.rs:503"]
        I2["list, stop each of its containers, list again<br/>crates/stratum-controller/src/work/enforce.rs:544"]
        I3["withdrawn only: destroy the key, NODE-09.12<br/>crates/stratum-controller/src/work/enforce.rs:527"]
    end
    AP["Application disabled: the installation path<br/>for each installation, one owner at a time<br/>crates/stratum-controller/src/work/enforce.rs:644"]
    LE["Lease no longer current: window closed, container<br/>stopped if revoked or expired<br/>crates/stratum-controller/src/work/enforce.rs:680"]
    CA --> susp
    CA --> inst
    CA --> AP
    CA --> LE
    S1 --> S2 --> S3
    I1 --> I2 --> I3
```

**What it shows.** At start the worker queues every suspended member and every installation in an enforcement scope (`crates/stratum-controller/src/work/enforce.rs:292`, `crates/stratum-controller/src/work/enforce.rs:301`). Suspension work is done only when a stop is proven and the windows are closed (`crates/stratum-controller/src/work/enforce.rs:412`). Stops and lists use a 30 s client (`crates/stratum-controller/src/work/enforce.rs:240`). The member's resume takes the owner lock first, so it cannot land between the worker's cause check and its stop (`crates/stratum-controller/src/api/lifecycle.rs:163`).

**Why it is this way.** The contract's suspension steps: the same transaction revokes the member's leases and cancels pending jobs, then the worker disables the keys and stops the containers (`docs/expectations/step-3b.md:315`).

**Debt:** retries run every 5 s with no cap and no backoff while a cause is current (`crates/stratum-controller/src/work/enforce.rs:56`).

**Debt:** windows are closed only for leases whose deadline is within the last day, because the signer refuses an `until` more than a day ahead (`crates/stratum-controller/src/work/enforce.rs:61`, `crates/stratum-controller/src/work/enforce.rs:717`).

**Debt:** the start-up pass queues no application work; installations of a disabled application come back through installation work (`crates/stratum-controller/src/work/enforce.rs:300`).

## NODE-09.12 Destroying a withdrawn key

```mermaid
flowchart TB
    K0{"key attached, not already destroyed,<br/>reason withdrawal?<br/>crates/stratum-controller/src/work/enforce.rs:763"}
    K1{"store holds a disabled confirmation<br/>at or after the key revision?<br/>crates/stratum-controller/src/work/enforce.rs:770"}
    K2{"writer lock free?<br/>crates/stratum-controller/src/work/enforce.rs:778"}
    K3{"signer lists the key disabled,<br/>no open window?<br/>crates/stratum-controller/src/work/enforce.rs:791"}
    K4["destroy at max of both revisions plus one<br/>crates/stratum-controller/src/work/enforce.rs:800"]
    K5["destroyed confirmation recorded with<br/>the signer's revision and boot<br/>crates/stratum-controller/src/work/enforce.rs:812"]
    SY["ask for a key sync, retry<br/>crates/stratum-controller/src/work/enforce.rs:772"]
    RT["retry in 5 s<br/>crates/stratum-controller/src/work/enforce.rs:598"]
    GO["signer no longer holds it: recorded destroyed<br/>crates/stratum-controller/src/work/enforce.rs:788"]
    K0 -- "yes" --> K1
    K1 -- "no" --> SY
    K1 -- "yes" --> K2
    K2 -- "no" --> RT
    K2 -- "yes" --> K3
    K3 -- "key gone" --> GO
    K3 -- "no" --> RT
    K3 -- "yes" --> K4 --> K5
```

**What it shows.** A key is destroyed only after the signer has confirmed it disabled and reports no open window (`crates/stratum-controller/src/work/enforce.rs:797`). A `stale_revision` answer whose current state is destroyed, or a 404, counts as done (`crates/stratum-controller/src/work/enforce.rs:828`). The worker never asks the signer to enable a key (`crates/stratum-controller/src/work/enforce.rs:23`).

**Why it is this way.** Key changes are ordered by revision and a disable is confirmed, never assumed (`docs/expectations/step-3b.md:179`, `docs/expectations/step-3b.md:181`). The writer lock is taken without waiting so a destroy cannot run under a backup's key comparison (`crates/stratum-controller/src/work/enforce.rs:778`).

**Tension (contract vs code):** the worker destroys only keys of withdrawn installations; a removed member's keys are left to the key sync worker (`crates/stratum-controller/src/work/enforce.rs:527`), while the contract's key table lists removal beside withdrawal as a cause of destruction (`docs/expectations/step-3b.md:177`).

## NODE-09.13 What readiness adds on a node with work

```mermaid
flowchart TB
    RZ["/readyz body built, Core released<br/>crates/stratum-controller/src/readiness_work.rs:146"]
    NW{"runner configured?<br/>crates/stratum-controller/src/readiness_work.rs:147"}
    RN["runner: GET /v1/info, reachable, boot, node_matches,<br/>cgroup_version, live_restore<br/>crates/stratum-controller/src/readiness_work.rs:47"]
    PX["proxy: reachable, a poll parked or an answer within 35 s,<br/>pod_auth_refused as last reported<br/>crates/stratum-controller/src/readiness_work.rs:70"]
    DG{"runner unreachable or another node,<br/>or proxy unreachable?<br/>crates/stratum-controller/src/readiness_work.rs:156"}
    D5["503 degraded<br/>crates/stratum-controller/src/readiness_work.rs:157"]
    OK["answer with runner and proxy members<br/>crates/stratum-controller/src/readiness_work.rs:163"]
    SAME["answered exactly as before<br/>crates/stratum-controller/src/readiness_work.rs:147"]
    RZ --> NW
    NW -- "no" --> SAME
    NW -- "yes" --> RN --> PX --> DG
    DG -- "yes" --> D5 --> OK
    DG -- "no" --> OK
```

**What it shows.** The probe runs after the store lock is dropped (`crates/stratum-controller/src/readiness_work.rs:146`). `pod_auth_refused` is absent until a proxy has polled in this process (`crates/stratum-controller/src/proxyview.rs:499`). The proxy counts as reachable on the build plan's rule, a parked poll or an answer within 35 s (`crates/stratum-controller/src/proxyview.rs:90`, `crates/stratum-controller/src/proxyview.rs:487`).

**Why it is this way.** The contract has `/readyz` report the signer, the proxy and the runner, and the count of `pod_auth_refused` (`docs/expectations/step-3b.md:624`).
