---
id: NODE-08
title: The job library and the report and probe applications
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D05]
sources:
  - ../stratum/crates/stratum-node-sdk/Cargo.toml
  - ../stratum/crates/stratum-node-sdk/src/lib.rs
  - ../stratum/crates/stratum-node-sdk/src/env.rs
  - ../stratum/crates/stratum-node-sdk/src/client.rs
  - ../stratum/crates/stratum-node-sdk/src/http.rs
  - ../stratum/crates/stratum-node-sdk/src/clock.rs
  - ../stratum/crates/stratum-work-wire/src/lease.rs
  - ../stratum/crates/stratum-work-wire/src/proxy.rs
  - ../stratum/crates/stratum-report/src/lib.rs
  - ../stratum/crates/stratum-report/src/main.rs
  - ../stratum/crates/stratum-report/src/report.rs
  - ../stratum/crates/stratum-report/src/probe.rs
  - ../stratum/crates/stratum-report/src/bin/stratum-probe.rs
  - ../stratum/crates/stratum-report/manifests/report.json
  - ../stratum/crates/stratum-report/manifests/probe.json
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

Two crates run inside a job container. `stratum-node-sdk` is the library a job links: it reads the job's fixed environment, talks HTTP/1.1 to the lease socket at `/run/stratum/pod.sock`, applies the contract's retry table, and submits the job's result (`crates/stratum-node-sdk/src/client.rs:15`, `crates/stratum-work-wire/src/proxy.rs:31`). `stratum-report` builds two applications on it: `stratum-report`, the reference application the contract names, and `stratum-probe`, a test application whose every command probes one rule of the proxy or the container's confinement (`crates/stratum-report/src/lib.rs:26`, `crates/stratum-report/src/bin/stratum-probe.rs:30`). Both crates are unpublished (`crates/stratum-node-sdk/Cargo.toml:4`).

The SDK has no typed get, put or delete: a job builds a `Request` and calls `send`, which runs the retry table, or `send_once`, which does not; the result is the one typed call, `report` (`crates/stratum-node-sdk/src/client.rs:232`, `crates/stratum-node-sdk/src/client.rs:292`). It links neither the signer, the store nor `age`: the job holds no key and signs nothing (`crates/stratum-node-sdk/src/lib.rs:33`).

Read this topic to learn: which environment names a job reads and what it refuses; how one answer is classified; how retries are paced and when they stop; what the report does step by step and how it exits; what each probe checks; and what the two manifests grant.

Step 3b-2 is released in alpha.4 and exercised on the target host. Not covered here: the proxy behind the lease socket (NODE-07), the runner that sets the environment (NODE-06), and the flow that schedules the job (FLOW-07).

## For the business

The report application is the first application a node can run for a member. Once a period, it reads the list of what is in the member's `reports-input` folder and writes a small summary into their `reports` folder, named after the installation and the period. It never overwrites: if the summary is already there from an earlier attempt, it checks that it belongs to the same installation and period and says so, rather than writing again. If the folder it should write to is not shared with it, or the pod is full, it says so and stops.

Anything an application asks of a pod can be refused for a while, for instance during a backup, so the library behind every application waits and asks again on a fixed timetable, and gives up a minute before the job's time is up so the job can still report what happened.

The probe is not offered to members. It exists so the node's tests and the host trial can show, from inside a real job, that each refusal the contract promises actually happens.

## NODE-08.1 The job's environment and what it refuses

```mermaid
flowchart TB
    LK["from_process, through an injectable lookup<br/>crates/stratum-node-sdk/src/env.rs:82"]
    SC{"STRATUM_LEASE_SECRET, 32 bytes in hex?<br/>crates/stratum-node-sdk/src/env.rs:107"}
    DL{"STRATUM_LEASE_DEADLINE a canonical decimal?<br/>crates/stratum-node-sdk/src/env.rs:110"}
    PD{"STRATUM_POD exactly a pod root?<br/>crates/stratum-node-sdk/src/env.rs:115"}
    IN{"STRATUM_INSTALLATION 32 hex,<br/>STRATUM_PERIOD a decimal?<br/>crates/stratum-node-sdk/src/env.rs:119"}
    BD{"STRATUM_PERIOD_START and END:<br/>both or neither, start before end?<br/>crates/stratum-node-sdk/src/env.rs:132"}
    OK["JobEnvironment, owner taken from the pod path<br/>crates/stratum-node-sdk/src/env.rs:114"]
    ER["EnvError naming the variable, never its value<br/>crates/stratum-node-sdk/src/env.rs:250"]
    LK --> SC
    SC -- "no" --> ER
    SC -- "yes" --> DL
    DL -- "no" --> ER
    DL -- "yes" --> PD
    PD -- "no" --> ER
    PD -- "yes" --> IN
    IN -- "no" --> ER
    IN -- "yes" --> BD
    BD -- "no" --> ER
    BD -- "yes" --> OK
```

**What it shows.** Seven names, five required and two optional, checked in a fixed order (`crates/stratum-node-sdk/src/env.rs:10`, `crates/stratum-node-sdk/src/env.rs:19`, `crates/stratum-node-sdk/src/env.rs:22`). A decimal has no sign, no leading zero and no spaces (`crates/stratum-node-sdk/src/env.rs:218`). Neither bound means a manual-only installation; one bound without the other names the missing one (`crates/stratum-node-sdk/src/env.rs:140`, `crates/stratum-node-sdk/src/env.rs:146`). The secret's debug form is redacted (`crates/stratum-node-sdk/src/env.rs:64`, `crates/stratum-work-wire/src/lease.rs:143`).

**Why it is this way.** Contract revision 2 adds the two period bounds, set only for a scheduled installation, and makes `STRATUM_POD` the pod's root path, never a URL, because a job has no network to use an origin with (`docs/expectations/step-3b.md:810`).

**Drift (contract vs contract):** the contract's "What a job sees" still lists five environment names (`docs/expectations/step-3b.md:399`); revision 2's row adds two (`docs/expectations/step-3b.md:810`), and the code reads seven.

## NODE-08.2 How one answer is classified

```mermaid
flowchart TB
    A["answer from the lease socket<br/>crates/stratum-node-sdk/src/client.rs:100"]
    R1{"502, 504 or 429?<br/>crates/stratum-node-sdk/src/client.rs:106"}
    R2{"503 to a HEAD, or 503 with a listed code?<br/>crates/stratum-node-sdk/src/client.rs:107"}
    NG{"403 with an empty body, not a HEAD?<br/>crates/stratum-node-sdk/src/client.rs:112"}
    RF{"401, or any other 403?<br/>crates/stratum-node-sdk/src/client.rs:113"}
    IS{"507?<br/>crates/stratum-node-sdk/src/client.rs:114"}
    RT["retry<br/>crates/stratum-node-sdk/src/client.rs:109"]
    NGO["NotGranted, at once<br/>crates/stratum-node-sdk/src/client.rs:258"]
    RFO["Refused, at once<br/>crates/stratum-node-sdk/src/client.rs:253"]
    ISO["InsufficientStorage, at once<br/>crates/stratum-node-sdk/src/client.rs:259"]
    AN["answer to the caller: success, 404, 405,<br/>412, 413, 400, 408, 409, other 503<br/>crates/stratum-node-sdk/src/client.rs:115"]
    A --> R1
    R1 -- "yes" --> RT
    R1 -- "no" --> R2
    R2 -- "yes" --> RT
    R2 -- "no" --> NG
    NG -- "yes" --> NGO
    NG -- "no" --> RF
    RF -- "yes" --> RFO
    RF -- "no" --> IS
    IS -- "yes" --> ISO
    IS -- "no" --> AN
```

**What it shows.** Six 503 codes are retried: `gate_unavailable`, `busy`, `lease_starting`, `lease_expired`, `pod_unavailable` and `pod_auth_refused` (`crates/stratum-node-sdk/src/client.rs:35`). A 503 with any other code, or none, goes back to the caller (`crates/stratum-node-sdk/src/client.rs:110`). An empty 403 is the pod server refusing for want of a grant; a 403 with a body is a node refusal such as `lease_revoked` or `outside_grant` and ends the job (`crates/stratum-node-sdk/src/client.rs:112`, `crates/stratum-node-sdk/src/client.rs:113`).

**Why it is this way.** The contract's table of what a job sees, keyed by status and `error.code` (`docs/expectations/step-3b.md:387`, `docs/expectations/step-3b.md:388`, `docs/expectations/step-3b.md:389`, `docs/expectations/step-3b.md:390`, `docs/expectations/step-3b.md:391`).

**Open:** the contract does not say what a job does with the proxy's own 400, 408 or 413; the SDK hands them back, and the report then fails without a result (`crates/stratum-node-sdk/src/client.rs:115`, `crates/stratum-report/src/report.rs:236`).

## NODE-08.3 The retry loop and its cut-off

```mermaid
sequenceDiagram
    participant JB as job code
    participant LC as LeaseClient.send<br/>crates/stratum-node-sdk/src/client.rs:243
    participant PX as lease socket
    LC->>LC: cut-off = lease deadline minus 60 s (crates/stratum-node-sdk/src/client.rs:244)
    JB->>LC: a Request
    loop each attempt
        LC->>PX: the same request on a new connection, secret as Bearer (crates/stratum-node-sdk/src/http.rs:262)
        PX-->>LC: answer, or no answer
        LC->>LC: classify, NODE-08.2 (crates/stratum-node-sdk/src/client.rs:100)
        LC->>LC: a connection failure is retried like a retryable answer (crates/stratum-node-sdk/src/client.rs:272)
        LC->>LC: delay = 2, 4, 8, 16, 30 s, the last repeating, or a longer Retry-After (crates/stratum-node-sdk/src/client.rs:275)
        LC->>LC: now + delay past the cut-off, GaveUp with the last answer (crates/stratum-node-sdk/src/client.rs:276)
        LC->>LC: sleep on the clock (crates/stratum-node-sdk/src/client.rs:279)
    end
    LC-->>JB: answer, or JobError
```

**What it shows.** Every attempt is a new request on a new connection, so the proxy signs it afresh (`crates/stratum-node-sdk/src/client.rs:249`, `crates/stratum-node-sdk/src/lib.rs:19`). The secret is written into a request head held in zeroised memory (`crates/stratum-node-sdk/src/http.rs:257`). Only whole-second `Retry-After` values are read (`crates/stratum-node-sdk/src/http.rs:221`). The deadline is compared with the job's own wall clock, and the 60 s margin absorbs clock skew (`crates/stratum-node-sdk/src/clock.rs:3`).

**Why it is this way.** The contract fixes the timetable, 2, 4, 8, 16 and 30 s, and that no retry starts within 60 s of the deadline, so the job still has time to report (`docs/expectations/step-3b.md:387`).

**Debt:** nothing caps the number of retries but the cut-off (`crates/stratum-node-sdk/src/client.rs:280`); a lease with a long timeout can keep retrying for most of it.

**Debt:** a resend is the caller's request unchanged, so whether it is safe to repeat is the caller's business: the report uses `If-None-Match: *` (`crates/stratum-node-sdk/src/client.rs:270`, `crates/stratum-report/src/report.rs:208`).

## NODE-08.4 What the client accepts back

```mermaid
flowchart TB
    EX["one exchange: connect, write, read,<br/>one deadline of 120 s from connect<br/>crates/stratum-node-sdk/src/http.rs:237"]
    WB["write broken: read the answer waiting,<br/>else the write error stands<br/>crates/stratum-node-sdk/src/http.rs:245"]
    HD{"head at most 16 KiB, HTTP/1.1,<br/>three-digit status, UTF-8?<br/>crates/stratum-node-sdk/src/http.rs:494"}
    FR{"one framing: a single chunked, or one<br/>Content-Length, or to the close?<br/>crates/stratum-node-sdk/src/http.rs:364"}
    SZ{"body at most 16 MiB however framed?<br/>crates/stratum-node-sdk/src/http.rs:525"}
    OK["Response<br/>crates/stratum-node-sdk/src/http.rs:183"]
    PR["protocol error<br/>crates/stratum-node-sdk/src/http.rs:368"]
    EX --> WB --> HD
    HD -- "no" --> PR
    HD -- "yes" --> FR
    FR -- "no" --> PR
    FR -- "yes" --> SZ
    SZ -- "no" --> PR
    SZ -- "yes" --> OK
```

**What it shows.** Each read is given only the time left before the one deadline (`crates/stratum-node-sdk/src/http.rs:303`). A chunked body is checked against the 16 MiB cap before each chunk is read (`crates/stratum-node-sdk/src/http.rs:460`). When the proxy refuses before the job has finished writing a body, the client still reads the refusal it sent (`crates/stratum-node-sdk/src/http.rs:245`).

**Why it is this way.** The proxy closes a connection after one answer and may refuse a request on its head alone, before reading the body (NODE-07.4), so a job that only reported its own write error would never see the 413 or 429 that explains it.

## NODE-08.5 One run of the report

```mermaid
sequenceDiagram
    participant RP as report.run<br/>crates/stratum-report/src/report.rs:132
    participant LC as LeaseClient<br/>crates/stratum-node-sdk/src/client.rs:243
    participant PD as owner's pod through the proxy
    RP->>LC: GET reports-input/, the listing (crates/stratum-report/src/report.rs:170)
    LC->>PD: request
    PD-->>RP: 200, else unexpected (crates/stratum-report/src/report.rs:171)
    RP->>RP: wait while stratum-report.pause exists (crates/stratum-report/src/report.rs:176)
    RP->>RP: body: installation, period, bounds or null, listing SHA-256 and length (crates/stratum-report/src/report.rs:179)
    RP->>LC: PUT reports/INSTALLATION-PERIOD.json, If-None-Match star (crates/stratum-report/src/report.rs:208)
    LC->>PD: request
    PD-->>RP: 2xx created, or 412 (crates/stratum-report/src/report.rs:212)
    RP->>LC: on 412, GET the resource (crates/stratum-report/src/report.rs:214)
    PD-->>RP: same installation and period, existing, else conflict, 404 write again (crates/stratum-report/src/report.rs:225)
    RP->>RP: wait while stratum-report.pause-result exists (crates/stratum-report/src/report.rs:134)
    RP->>LC: report the result on the result route (crates/stratum-report/src/report.rs:138)
    LC-->>RP: 200 with the acknowledgement, else unexpected (crates/stratum-node-sdk/src/client.rs:298)
```

**What it shows.** The report reads one listing, writes one resource and never overwrites (`crates/stratum-report/src/report.rs:207`). A resource that vanishes between the 412 and the read is written again, at most twice (`crates/stratum-report/src/report.rs:195`, `crates/stratum-report/src/report.rs:201`). A missing grant or a full pod becomes a reported `not_granted` or `insufficient_storage` result with no resource (`crates/stratum-report/src/report.rs:157`, `crates/stratum-report/src/report.rs:158`). The pause flags are tested by `HEAD` each second and give up at the retry cut-off (`crates/stratum-report/src/report.rs:263`, `crates/stratum-report/src/report.rs:272`).

**Why it is this way.** The contract's report application: read the listing, write `reports/<installation>-<period>.json`, and on 412 read the existing resource and call it `existing` when installation and period match, whatever else it says (`docs/expectations/step-3b.md:466`, `docs/expectations/step-3b.md:467`). The first pause gives the tests a point between read and write to withdraw an installation (`crates/stratum-report/src/report.rs:252`).

**Debt:** the second pause flag, between the write and the result, is not in the contract; it exists for the crash point that restarts the proxy before a result is reported (`crates/stratum-report/src/report.rs:22`).

## NODE-08.6 How the report exits

```mermaid
flowchart TB
    AR{"arguments parse?<br/>crates/stratum-report/src/main.rs:26"}
    EV{"environment reads?<br/>crates/stratum-report/src/main.rs:32"}
    RN["run on LEASE-DIR/pod.sock<br/>crates/stratum-report/src/main.rs:36"]
    OC{"finished how?<br/>crates/stratum-report/src/report.rs:96"}
    E0["0: created, existing, conflict<br/>crates/stratum-report/src/report.rs:96"]
    E3["3: insufficient_storage or not_granted reported<br/>crates/stratum-report/src/report.rs:97"]
    E2["2: refused by the node<br/>crates/stratum-report/src/report.rs:99"]
    E1["1: anything else<br/>crates/stratum-report/src/report.rs:100"]
    E64["64<br/>crates/stratum-report/src/main.rs:26"]
    EE["1, error on stderr<br/>crates/stratum-report/src/main.rs:33"]
    AR -- "no" --> E64
    AR -- "yes" --> EV
    EV -- "no" --> EE
    EV -- "yes" --> RN --> OC
    OC --> E0
    OC --> E3
    OC --> E2
    OC --> E1
```

**What it shows.** One JSON line goes to standard output, the outcome with the resource, digest, length, job and state, or an error (`crates/stratum-report/src/report.rs:108`, `crates/stratum-report/src/report.rs:116`); progress goes to standard error (`crates/stratum-report/src/main.rs:37`).

**Why it is this way.** What the node records is the result the job reports on the result route, whose outcome is one of five values (`crates/stratum-work-wire/src/proxy.rs:253`); the exit code is not part of that report.

**Open:** the contract says the report "exits 0" after reporting and exits at once on a refusal, with no codes beyond that (`docs/expectations/step-3b.md:466`); 2 and 3 are the build's choice.

## NODE-08.7 The probe application

```mermaid
flowchart TB
    PB["stratum-probe, one command or a plan<br/>crates/stratum-report/src/bin/stratum-probe.rs:30"]
    PL["plan: GET reports-input/probe-plan.json,<br/>run each step, write each outcome to probe/<br/>crates/stratum-report/src/bin/stratum-probe.rs:196"]
    subgraph confine["confinement probes"]
        MI["mountinfo, net, cgroup files<br/>crates/stratum-report/src/probe.rs:44"]
        LM["limits: memory, pids, cpu, tmp<br/>crates/stratum-report/src/probe.rs:126"]
    end
    subgraph refuse["refusal probes, one request, never retried"]
        OG["outside-grant, acl, other-pod: 403 outside_grant<br/>crates/stratum-report/src/probe.rs:329"]
        RO["read-only, method: 405<br/>crates/stratum-report/src/probe.rs:330"]
        QB["query, body-on-get: 400<br/>crates/stratum-report/src/probe.rs:331"]
        OS["oversize 65537 bytes: 413<br/>crates/stratum-report/src/probe.rs:332"]
        BS["bad-secret: 401, not-a-route: 404<br/>crates/stratum-report/src/probe.rs:333"]
    end
    subgraph load["load probes"]
        HL["head-loop until 401 or 403<br/>crates/stratum-report/src/probe.rs:506"]
        FL["flood, counted by status<br/>crates/stratum-report/src/probe.rs:539"]
    end
    PB --> PL
    PB --> confine
    PB --> refuse
    PB --> load
```

**What it shows.** Each refusal probe records the expected status and code beside the observed ones and leaves the comparison to the test (`crates/stratum-report/src/probe.rs:419`, `crates/stratum-report/src/probe.rs:422`). Outcomes are written into the pod because a real tenant daemon keeps no job output (`crates/stratum-report/src/probe.rs:3`). A plan cannot run a plan (`crates/stratum-report/src/bin/stratum-probe.rs:229`).

**Why it is this way.** The build plan put the probe in the report crate with its own manifest, holding `Read` on `reports-input/` and `Read`, `Write` on `probe/`, so the outside-grant, read-only and ACL refusals each have a target (`crates/stratum-report/src/probe.rs:22`, `crates/stratum-report/src/probe.rs:25`).

**Open:** the contract names no code for a wrong lease secret; the probe expects the proxy's 401 `unauthorized` (`crates/stratum-report/src/probe.rs:334`).

## NODE-08.8 The two manifests

```mermaid
flowchart TB
    subgraph rep["report.json"]
        RN["stratum-report, profile job<br/>crates/stratum-report/manifests/report.json:2"]
        RC["reports-input/ Read, GET HEAD,<br/>reports/ Read Write, GET HEAD PUT<br/>crates/stratum-report/manifests/report.json:7"]
        RL["0.5 CPU, 128 MiB, 32 pids, 16 MiB tmp,<br/>600 s, max body 64 KiB<br/>crates/stratum-report/manifests/report.json:12"]
    end
    subgraph prb["probe.json"]
        PN["stratum-probe, profile job<br/>crates/stratum-report/manifests/probe.json:2"]
        PC["reports-input/ Read, GET HEAD,<br/>probe/ Read Write, GET HEAD PUT, no DELETE<br/>crates/stratum-report/manifests/probe.json:7"]
        PLM["1 CPU, 256 MiB, 64 pids, 32 MiB tmp,<br/>600 s, max body 64 KiB<br/>crates/stratum-report/manifests/probe.json:12"]
    end
    IM["image_id all zeros in both<br/>crates/stratum-report/manifests/report.json:4"]
    rep --> IM
    prb --> IM
```

**What it shows.** Each manifest has the contract's shape: name, version, image, the `job` profile, containers with modes and methods, workspace `none`, a body limit and limits (`docs/expectations/step-3b.md:434`, `crates/stratum-report/manifests/report.json:10`). The probe's body limit is 65,536 bytes, so its 65,537-byte upload is over it (`crates/stratum-report/manifests/probe.json:11`).

**Why it is this way.** The contract gives the report `Read` on `reports-input/` and `Read`, `Write` on `reports/`, with no workspace (`docs/expectations/step-3b.md:465`).

**Debt:** both manifests carry an all-zero image ID, a placeholder; the real image's ID has to be put in before the manifest is approved (`crates/stratum-report/manifests/report.json:4`, `crates/stratum-report/manifests/probe.json:4`).
