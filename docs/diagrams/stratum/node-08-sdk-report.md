---
id: NODE-08
title: The job library and the report and probe applications
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/expectations/step-4f.md, ../stratum/docs/design/ADR.md]
adrs: [D05]
sources:
  - ../stratum/crates/stratum-node-sdk/Cargo.toml
  - ../stratum/crates/stratum-node-sdk/src/lib.rs
  - ../stratum/crates/stratum-node-sdk/src/env.rs
  - ../stratum/crates/stratum-node-sdk/src/client.rs
  - ../stratum/crates/stratum-node-sdk/src/http.rs
  - ../stratum/crates/stratum-node-sdk/src/clock.rs
  - ../stratum/crates/stratum-node-sdk/src/egress.rs
  - ../stratum/crates/stratum-work-wire/src/lease.rs
  - ../stratum/crates/stratum-work-wire/src/proxy.rs
  - ../stratum/crates/stratum-work-wire/src/egress.rs
  - ../stratum/crates/stratum-report/Cargo.toml
  - ../stratum/crates/stratum-report/src/lib.rs
  - ../stratum/crates/stratum-report/src/main.rs
  - ../stratum/crates/stratum-report/src/report.rs
  - ../stratum/crates/stratum-report/src/probe.rs
  - ../stratum/crates/stratum-report/src/bin/stratum-probe.rs
  - ../stratum/crates/stratum-report/manifests/report.json
  - ../stratum/crates/stratum-report/manifests/probe.json
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/expectations/step-4f.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/06-pod-proxy-and-job-sdk.md` (WK-06) and `docs/diagrams/work/08-report-application-and-probe.md` (WK-08)."
---

## For developers

Two crates run inside a job container. `stratum-node-sdk` is the library a job links: it reads the job's fixed environment, talks HTTP/1.1 to the lease socket at `/run/stratum/pod.sock`, applies the contract's retry table, and submits the job's result (`crates/stratum-node-sdk/src/client.rs:15`, `crates/stratum-work-wire/src/proxy.rs:31`). `stratum-report` builds two applications on it: `stratum-report`, the reference application the contract names, and `stratum-probe`, a test application whose every command probes one rule of the proxy, the egress service or the container's confinement (`crates/stratum-report/src/lib.rs:6`, `crates/stratum-report/src/lib.rs:15`). Both crates are unpublished (`crates/stratum-node-sdk/Cargo.toml:4`, `crates/stratum-report/Cargo.toml:4`).

The SDK has no typed get, put or delete: a job builds a `Request` and calls `send`, which runs the retry table, or `send_once`, which does not (`crates/stratum-node-sdk/src/client.rs:270`, `crates/stratum-node-sdk/src/client.rs:259`). Two typed calls sit on `send`: `report`, the job's result, and `secret`, which asks for one named secret (`crates/stratum-node-sdk/src/client.rs:350`, `crates/stratum-node-sdk/src/client.rs:329`). A third, `egress_connect`, does not use the lease socket at all: it opens a tunnel through a second socket (`crates/stratum-node-sdk/src/client.rs:217`). The crate links neither the signer, the store nor `age`: the job holds no key and signs nothing (`crates/stratum-node-sdk/src/lib.rs:33`).

Read this topic to learn: which environment names a job reads and what it refuses; how one answer is classified; how retries are paced and when they stop; what the report does step by step and how it exits; what each probe checks, including the secret, egress and workspace probes; and what the two manifests grant.

This topic is read at the `0.1.0-alpha.20` release (`crates/stratum-report/manifests/report.json:3`). Not covered here: the proxy behind the lease socket (NODE-07), the runner that sets the environment (NODE-06), and the flow that schedules the job (FLOW-07).

## For the business

The report application is the first application a node can run for a member. Once a period, it reads the list of what is in the member's `reports-input` folder and writes a small summary into their `reports` folder, named after the installation and the period. It never overwrites: if the summary is already there from an earlier attempt, it checks that it belongs to the same installation and period and says so, rather than writing again. If the folder it should write to is not shared with it, or the pod is full, it says so and stops.

Anything an application asks of a pod can be refused for a while, for instance during a backup, so the library behind every application waits and asks again on a fixed timetable, and gives up a minute before the job's time is up so the job can still report what happened.

Since the secrets and egress work, the same library also lets an application ask the node for a secret the member has stored for it, once per run, and open a connection to an approved outside service through the node's egress service. The job still holds no signing key and still has no network of its own: the secret arrives over the lease socket, and the outside connection is a tunnel the node's egress service may refuse.

The probe is not offered to members. It exists so the node's tests and the host trial can show, from inside a real job, that each refusal the contract promises actually happens, and what a job sees of its workspace, its secrets and its egress.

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

**Why it is this way.** Contract revision 2 adds the two period bounds, set only for a scheduled installation, and makes `STRATUM_POD` the pod's root path, never a URL, because a job has no network to use an origin with (`docs/expectations/step-3b.md:824`). The runner's own list of the fixed environment names is the same seven (`docs/expectations/step-3b.md:411`), so the contract and the code agree on the set.

**Invariant:** an environment error carries the variable's name and the kind of problem, never a value, so a malformed secret cannot reach a log through it (`crates/stratum-node-sdk/src/env.rs:250`, `crates/stratum-node-sdk/src/env.rs:251`).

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
    NGO["NotGranted, at once<br/>crates/stratum-node-sdk/src/client.rs:285"]
    RFO["Refused, at once<br/>crates/stratum-node-sdk/src/client.rs:279"]
    ISO["InsufficientStorage, at once<br/>crates/stratum-node-sdk/src/client.rs:286"]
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

**What it shows.** Six 503 codes are retried: `gate_unavailable`, `busy`, `lease_starting`, `lease_expired`, `pod_unavailable` and `pod_auth_refused` (`crates/stratum-node-sdk/src/client.rs:34`). A 503 with any other code, or none, goes back to the caller (`crates/stratum-node-sdk/src/client.rs:110`); `secret_unavailable` is one such code (NODE-08.9). An empty 403 is the pod server refusing for want of a grant; a 403 with a body is a node refusal such as `lease_revoked` or `outside_grant` and ends the job (`crates/stratum-node-sdk/src/client.rs:112`, `crates/stratum-node-sdk/src/client.rs:113`).

**Why it is this way.** The contract's table of what a job sees, keyed by status and `error.code` (`docs/expectations/step-3b.md:399`, `docs/expectations/step-3b.md:400`, `docs/expectations/step-3b.md:401`, `docs/expectations/step-3b.md:402`, `docs/expectations/step-3b.md:403`). Its last row says the proxy's own 401, 408, 413 and 400 are the job's own fault: exit at once, job `failed`, never retried (`docs/expectations/step-3b.md:405`). The SDK hands 400, 408 and 413 back as answers and ends the job on a 401, and the report then fails without a result on an answer it does not expect (`crates/stratum-node-sdk/src/client.rs:115`, `crates/stratum-report/src/report.rs:236`), which is the row's outcome.

## NODE-08.3 The retry loop and its cut-off

```mermaid
sequenceDiagram
    participant JB as job code
    participant LC as LeaseClient.send<br/>crates/stratum-node-sdk/src/client.rs:270
    participant PX as lease socket
    LC->>LC: cut-off = lease deadline minus 60 s (crates/stratum-node-sdk/src/client.rs:271)
    JB->>LC: a Request
    loop each attempt
        LC->>PX: the same request on a new connection, secret as Bearer (crates/stratum-node-sdk/src/http.rs:262)
        PX-->>LC: answer, or no answer
        LC->>LC: classify, NODE-08.2 (crates/stratum-node-sdk/src/client.rs:100)
        LC->>LC: a connection failure is retried like a retryable answer (crates/stratum-node-sdk/src/client.rs:299)
        LC->>LC: delay = 2, 4, 8, 16, 30 s, the last repeating, or a longer Retry-After (crates/stratum-node-sdk/src/client.rs:301)
        LC->>LC: now + delay past the cut-off, GaveUp with the last answer (crates/stratum-node-sdk/src/client.rs:303)
        LC->>LC: sleep on the clock (crates/stratum-node-sdk/src/client.rs:306)
    end
    LC-->>JB: answer, or JobError
```

**What it shows.** Every attempt is a new request on a new connection, so the proxy signs it afresh (`crates/stratum-node-sdk/src/client.rs:276`, `crates/stratum-node-sdk/src/lib.rs:19`). The secret is written into a request head held in zeroised memory (`crates/stratum-node-sdk/src/http.rs:257`). Only whole-second `Retry-After` values are read (`crates/stratum-node-sdk/src/http.rs:221`). The deadline is compared with the job's own wall clock, and the 60 s margin absorbs clock skew (`crates/stratum-node-sdk/src/clock.rs:3`).

**Why it is this way.** The contract fixes the timetable, 2, 4, 8, 16 and 30 s, and that no retry starts within 60 s of the deadline, so the job still has time to report (`docs/expectations/step-3b.md:399`).

**Invariant:** the lease secret is written only into a zeroising request head, one per attempt, and the connection closes after the answer (`crates/stratum-node-sdk/src/http.rs:257`, `crates/stratum-node-sdk/src/http.rs:262`).

**Debt:** nothing caps the number of retries but the cut-off (`crates/stratum-node-sdk/src/client.rs:274`); a lease with a long timeout can keep retrying for most of it.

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
    participant LC as LeaseClient<br/>crates/stratum-node-sdk/src/client.rs:178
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
    LC-->>RP: 200 with the acknowledgement, else unexpected (crates/stratum-node-sdk/src/client.rs:356)
```

**What it shows.** The report reads one listing, writes one resource and never overwrites (`crates/stratum-report/src/report.rs:207`). A resource that vanishes between the 412 and the read is written again, at most twice (`crates/stratum-report/src/report.rs:195`, `crates/stratum-report/src/report.rs:201`). A missing grant or a full pod becomes a reported `not_granted` or `insufficient_storage` result with no resource (`crates/stratum-report/src/report.rs:157`, `crates/stratum-report/src/report.rs:158`). The pause flags are tested by `HEAD` each second and give up at the retry cut-off (`crates/stratum-report/src/report.rs:263`, `crates/stratum-report/src/report.rs:272`). The report touches no workspace: it accepts `--workspace-dir` and ignores it (`crates/stratum-report/src/main.rs:21`).

**Why it is this way.** The contract's report application: read the listing, write `reports/<installation>-<period>.json`, and on 412 read the existing resource and call it `existing` when installation and period match, whatever else it says (`docs/expectations/step-3b.md:479`, `docs/expectations/step-3b.md:480`). The first pause gives the tests a point between read and write to withdraw an installation (`docs/expectations/step-3b.md:481`, `crates/stratum-report/src/report.rs:252`).

**Debt:** the second pause flag, between the write and the result, is not in the contract; it exists for the crash point that restarts the proxy before a result is reported (`crates/stratum-report/src/report.rs:22`).

## NODE-08.6 How the report exits

```mermaid
flowchart TB
    AR{"arguments parse?<br/>crates/stratum-report/src/main.rs:28"}
    EV{"environment reads?<br/>crates/stratum-report/src/main.rs:36"}
    RN["run on LEASE-DIR/pod.sock<br/>crates/stratum-report/src/main.rs:43"]
    OC{"finished how?<br/>crates/stratum-report/src/report.rs:96"}
    E0["0: created, existing, conflict<br/>crates/stratum-report/src/report.rs:96"]
    E3["3: insufficient_storage or not_granted reported<br/>crates/stratum-report/src/report.rs:97"]
    E2["2: refused by the node<br/>crates/stratum-report/src/report.rs:99"]
    E1["1: anything else<br/>crates/stratum-report/src/report.rs:100"]
    E64["64 for a usage error, 0 for help or version<br/>crates/stratum-report/src/main.rs:33"]
    EE["1, error on stderr<br/>crates/stratum-report/src/main.rs:39"]
    AR -- "no" --> E64
    AR -- "yes" --> EV
    EV -- "no" --> EE
    EV -- "yes" --> RN --> OC
    OC --> E0
    OC --> E3
    OC --> E2
    OC --> E1
```

**What it shows.** One JSON line goes to standard output, the outcome with the resource, digest, length, job and state, or an error (`crates/stratum-report/src/report.rs:108`, `crates/stratum-report/src/report.rs:116`, `crates/stratum-report/src/main.rs:45`); progress goes to standard error (`crates/stratum-report/src/main.rs:44`). A help or version request is an answer, so it exits 0 and not 64 (`crates/stratum-report/src/main.rs:31`).

**Why it is this way.** What the node records is the result the job reports on the result route, whose outcome is one of five values (`crates/stratum-work-wire/src/proxy.rs:279`); the exit code is not part of that report.

**Open:** the contract says the report reports its outcome and then "exits 0", and that a refusal is "exit at once" (`docs/expectations/step-3b.md:480`, `docs/expectations/step-3b.md:402`); the codes 2 and 3 are the build's choice.

## NODE-08.7 The probe application

```mermaid
flowchart TB
    PB["stratum-probe, one command or a plan<br/>crates/stratum-report/src/bin/stratum-probe.rs:369"]
    PL["plan: GET reports-input/probe-plan.json,<br/>run each step, write each outcome to probe/<br/>crates/stratum-report/src/bin/stratum-probe.rs:298"]
    subgraph confine["confinement probes"]
        MI["mountinfo, net, cgroup files<br/>crates/stratum-report/src/probe.rs:113"]
        LM["limits: memory, pids, cpu, tmp<br/>crates/stratum-report/src/probe.rs:189"]
    end
    subgraph refuse["refusal probes, one request, never retried"]
        OG["outside-grant, acl, other-pod: 403 outside_grant<br/>crates/stratum-report/src/probe.rs:399"]
        RO["read-only, method: 405<br/>crates/stratum-report/src/probe.rs:400"]
        QB["query, body-on-get: 400<br/>crates/stratum-report/src/probe.rs:401"]
        OS["oversize 65537 bytes: 413<br/>crates/stratum-report/src/probe.rs:402"]
        BS["bad-secret: 401, not-a-route: 404<br/>crates/stratum-report/src/probe.rs:404"]
    end
    subgraph load["load probes"]
        HL["head-loop until 401 or 403<br/>crates/stratum-report/src/probe.rs:576"]
        FL["flood, counted by status<br/>crates/stratum-report/src/probe.rs:622"]
    end
    subgraph service["secret and egress probes, NODE-08.9"]
        SP["secret: status, length, SHA-256, never the value<br/>crates/stratum-report/src/probe.rs:38"]
        EP["egress: status and reason of one tunnel<br/>crates/stratum-report/src/probe.rs:74"]
    end
    WP["workspace probes, NODE-08.10<br/>crates/stratum-report/src/probe.rs:834"]
    PB --> PL
    PL --> confine
    confine --> refuse
    refuse --> load
    load --> service
    service --> WP
```

**What it shows.** Each refusal probe records the expected status and code beside the observed ones and leaves the comparison to the test (`crates/stratum-report/src/probe.rs:491`, `crates/stratum-report/src/probe.rs:492`). Outcomes are written into the pod because a real tenant daemon keeps no job output (`crates/stratum-report/src/probe.rs:2`). A plan cannot run a plan (`crates/stratum-report/src/bin/stratum-probe.rs:341`). A step in a plan that names its own `--workspace-dir` uses it, otherwise the process's (`crates/stratum-report/src/bin/stratum-probe.rs:350`). The probe also has a `pause`, bounded at 60,000 ms, and an `exit-with` that ends the run with a chosen code (`crates/stratum-report/src/bin/stratum-probe.rs:148`, `crates/stratum-report/src/bin/stratum-probe.rs:287`).

**Why it is this way.** The build plan put the probe in the report crate with its own manifest, holding `Read` on `reports-input/` and `Read`, `Write` on `probe/`, so the outside-grant, read-only and ACL refusals each have a target (`crates/stratum-report/src/probe.rs:92`, `crates/stratum-report/src/probe.rs:95`, `crates/stratum-report/manifests/probe.json:7`).

**Drift:** the contract's last row of "What a job sees" names `401 unauthorized` for the proxy's own refusal of a missing or wrong lease secret (`docs/expectations/step-3b.md:405`); the probe's comment still says the contract names no answer for a wrong secret and that the proxy fixes this one (`crates/stratum-report/src/probe.rs:393`, `crates/stratum-report/src/probe.rs:395`). The expected value, 401 `unauthorized`, agrees (`crates/stratum-report/src/probe.rs:404`).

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

**What it shows.** Each manifest has the contract's shape: name, version, image, the `job` profile, containers with modes and methods, workspace `none`, a body limit and limits (`docs/expectations/step-3b.md:446`, `crates/stratum-report/manifests/report.json:10`). The probe's body limit is 65,536 bytes, so its 65,537-byte upload is over it (`crates/stratum-report/manifests/probe.json:11`). The version is `0.1.0-alpha.20` in both (`crates/stratum-report/manifests/report.json:3`, `crates/stratum-report/manifests/probe.json:3`).

**Why it is this way.** The contract gives the report `Read` on `reports-input/` and `Read`, `Write` on `reports/`, with no workspace (`docs/expectations/step-3b.md:478`).

**Debt:** both manifests carry an all-zero image ID, a placeholder; the real image's ID has to be put in before the manifest is approved (`crates/stratum-report/manifests/report.json:4`, `crates/stratum-report/manifests/probe.json:4`).

**Open:** neither manifest declares a workspace, and the shipped files have no member for secrets or egress (`crates/stratum-report/manifests/probe.json:10`), yet the probe has workspace, secret and egress probes; what grants them in a test or trial is outside these two files.

## NODE-08.9 Secrets and egress from the job's side

```mermaid
flowchart TB
    subgraph job["job container, network none"]
        SD["LeaseClient.secret, one named secret<br/>crates/stratum-node-sdk/src/client.rs:329"]
        EG["LeaseClient.egress_connect, host and port<br/>crates/stratum-node-sdk/src/client.rs:217"]
    end
    subgraph lease["lease socket, the lease secret as Bearer"]
        RT["send under the retry table<br/>crates/stratum-node-sdk/src/client.rs:335"]
        RS["route prefix on the lease socket<br/>crates/stratum-work-wire/src/proxy.rs:37"]
    end
    subgraph egress["egress socket, no lease secret"]
        CN["one CONNECT line, nothing else written<br/>crates/stratum-node-sdk/src/egress.rs:92"]
        BD["host not plain or port 0: BadDestination,<br/>nothing sent<br/>crates/stratum-node-sdk/src/egress.rs:88"]
    end
    VAL["200: value in a zeroising buffer<br/>crates/stratum-node-sdk/src/client.rs:339"]
    UNX["any other answer: JobError Unexpected,<br/>404, 409 or 503 secret_unavailable<br/>crates/stratum-node-sdk/src/client.rs:337"]
    TUN["200: the UnixStream, timeouts cleared<br/>crates/stratum-node-sdk/src/egress.rs:113"]
    REF["refusal: status and reason<br/>crates/stratum-node-sdk/src/egress.rs:121"]
    SD --> RT --> RS
    RS --> VAL
    RS --> UNX
    EG --> BD
    EG --> CN
    CN --> TUN
    CN --> REF
```

**What it shows.** `secret` is a `GET` of the name under the lease socket's secret route, sent through `send`, so it has the retry table and the 60 s cut-off; anything but 200 is an unexpected answer, 404 for an undeclared name or no value and 409 for a secret already given to this lease (`crates/stratum-node-sdk/src/client.rs:329`, `crates/stratum-node-sdk/src/client.rs:326`). The value is given once per lease and name, so a job that needs it twice keeps it (`crates/stratum-node-sdk/src/client.rs:315`, `docs/expectations/step-4f.md:157`). A 503 `secret_unavailable` means the node recorded the release but the signer did not give the value; it is not in the retried list, so it comes back at once and the attempt should end (`crates/stratum-node-sdk/src/client.rs:317`, `crates/stratum-node-sdk/src/client.rs:34`). `egress_connect` writes one `CONNECT host:port` to a second socket, reads the answer a byte at a time so none of the tunnel is taken, and returns the stream on a 200 (`crates/stratum-node-sdk/src/egress.rs:94`, `crates/stratum-node-sdk/src/egress.rs:97`). After a 200 the SDK clears its own timeouts, so the idle limit is the egress service's (`crates/stratum-node-sdk/src/egress.rs:114`, `docs/expectations/step-4f.md:460`). The job speaks TLS over the tunnel with its own trust roots (`crates/stratum-node-sdk/src/egress.rs:6`).

**Why it is this way.** A job has no network, so a secret reaches it over the one socket it already authenticates to, and an outside connection reaches it over a second socket the node's egress service holds (`crates/stratum-work-wire/src/egress.rs:40`). The route and its status answers are fixed by the secrets contract (`docs/expectations/step-4f.md:294`); the SDK's egress call is SJ114 (`docs/expectations/step-4f.md:484`). The proxy asks the controller to allow a release before it asks the signer (`crates/stratum-work-wire/src/proxy.rs:33`), and a manifest names the secrets a lease may be given (`crates/stratum-work-wire/src/proxy.rs:235`).

**Invariant:** the egress socket takes no lease secret, so the process with a route outside is given none (`crates/stratum-node-sdk/src/egress.rs:10`, `crates/stratum-node-sdk/src/egress.rs:92`).

**Invariant:** a host that could end the `CONNECT` line is refused before anything is sent: letters, digits, hyphen and dot up to 253 bytes, or an IPv6 literal (`crates/stratum-node-sdk/src/egress.rs:47`, `crates/stratum-node-sdk/src/egress.rs:58`).

**Invariant:** the probe reports a secret's length and SHA-256 and never its value (`crates/stratum-report/src/probe.rs:50`, `crates/stratum-report/src/probe.rs:57`).

**Drift:** the secrets contract's table of tests says the SDK retries only the listed 503 codes and then that "every 503 is retried, `secret_unavailable` included" (`docs/expectations/step-4f.md:187`); the code retries the six listed codes and no other (`crates/stratum-node-sdk/src/client.rs:34`, `crates/stratum-node-sdk/src/client.rs:109`).

**Tension:** a secret's value is the job's own memory once returned; the library clears its buffer when dropped, but nothing in the SDK stops a job writing it into a result or a log, and the only guard is the doc comment (`crates/stratum-node-sdk/src/client.rs:321`).

## NODE-08.10 The workspace probes

```mermaid
flowchart TB
    CLI["--workspace-dir, default /workspace, per step in a plan<br/>crates/stratum-report/src/bin/stratum-probe.rs:34"]
    ST["workspace-stat: root owner and mode, entry count,<br/>filesystem flags, the mountinfo line<br/>crates/stratum-report/src/probe.rs:834"]
    WR["workspace-write and read: relative name, no dotdot,<br/>read reports length and SHA-256 of all of it<br/>crates/stratum-report/src/probe.rs:709"]
    LS["workspace-list: sorted, at most 1000 names<br/>crates/stratum-report/src/probe.rs:937"]
    FI["workspace-fill: 1 MiB blocks until refused or a limit,<br/>file removed unless keep<br/>crates/stratum-report/src/probe.rs:981"]
    PL["workspace-plant: a link, locked entries,<br/>a chain 50 deep, 58 entries in all<br/>crates/stratum-report/src/probe.rs:1053"]
    EX["workspace-exec: copy this binary, mode 755,<br/>run it with an empty environment, remove it<br/>crates/stratum-report/src/probe.rs:1134"]
    ER["each failed call as kind, OS error and errno name<br/>crates/stratum-report/src/probe.rs:687"]
    CLI --> ST
    ST --> WR
    WR --> LS
    LS --> FI
    FI --> PL
    PL --> EX
    EX --> ER
```

**What it shows.** The probes act on a directory given as a parameter, a job's slot mounted at `/workspace` by default (`crates/stratum-report/src/probe.rs:635`, `crates/stratum-report/src/probe.rs:7`). `workspace-stat` changes nothing and reports the filesystem's flags and the mount line, so a read-only or `noexec` slot shows (`crates/stratum-report/src/probe.rs:858`, `crates/stratum-report/src/probe.rs:859`). Names must be relative, with no `..` (`crates/stratum-report/src/probe.rs:713`). The fill ends with `stopped` as `refused` or `limit` and the refusal's errno, `ENOSPC` on a full slot (`crates/stratum-report/src/probe.rs:1032`, `crates/stratum-report/src/probe.rs:660`). The plant links to a file outside any workspace, `/etc/hostname`, so a wipe has something it must leave alone (`crates/stratum-report/src/probe.rs:648`, `crates/stratum-report/src/probe.rs:1058`). The exec probe is refused with `EACCES` on a `noexec` slot (`crates/stratum-report/src/probe.rs:1140`, `crates/stratum-report/src/probe.rs:1142`).

**Why it is this way.** A wipe of a workspace has to cope with unreadable entries, a link out and a deep chain, so a job that plants exactly those lets a test check the wipe from outside (`crates/stratum-report/src/lib.rs:18`, `crates/stratum-report/src/probe.rs:1049`). Failed calls are reported as data, never as a crash, so a read-only slot is an outcome, not an error of the probe (`crates/stratum-report/src/probe.rs:687`).

**Invariant:** the workspace probes touch only paths under the directory they are given, and refuse a name that is absolute or climbs out of it (`crates/stratum-report/src/probe.rs:709`, `crates/stratum-report/src/probe.rs:713`); the planted link only points outside, at a path the probe never opens (`crates/stratum-report/src/probe.rs:648`).

**Open:** the `stratum-report` binary accepts `--workspace-dir` and discards it, and both shipped manifests declare workspace `none` (`crates/stratum-report/src/main.rs:23`, `crates/stratum-report/manifests/report.json:10`); the contract's mode and slot come from the controller, not the manifest file in this crate (`docs/expectations/step-3b.md:411`).
