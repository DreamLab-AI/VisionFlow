---
id: FLOW-07
title: Step 3b-2 end to end, from an approved application to a stopped job
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/evidence/step-3/step-3b2-plan.md, ../stratum/docs/design/ADR.md]
adrs: [D04, D05, D06]
sources:
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/tenant-compose.yml
  - ../stratum/crates/stratum-controller/src/api/catalogue.rs
  - ../stratum/crates/stratum-controller/src/api/installations.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/api/proxy.rs
  - ../stratum/crates/stratum-controller/src/convert.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/crates/stratum-controller/src/work/scheduler.rs
  - ../stratum/crates/stratum-controller/src/work/launch.rs
  - ../stratum/crates/stratum-controller/src/work/results.rs
  - ../stratum/crates/stratum-controller/src/work/enforce.rs
  - ../stratum/crates/stratum-controller/src/work/parts.rs
  - ../stratum/crates/stratum-controller/src/proxyview.rs
  - ../stratum/crates/stratum-store/src/application.rs
  - ../stratum/crates/stratum-store/src/installation.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/crates/stratum-store/src/lease.rs
  - ../stratum/crates/stratum-store/src/lifecycle.rs
  - ../stratum/crates/stratum-node-core/src/grant.rs
  - ../stratum/crates/stratum-node-cli/src/app.rs
  - ../stratum/crates/stratum-node-cli/src/application.rs
  - ../stratum/crates/stratum-pod-proxy/src/handler.rs
  - ../stratum/crates/stratum-pod-proxy/src/poller.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-node-sdk/src/client.rs
  - ../stratum/crates/stratum-report/src/report.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/evidence/step-3/step-3b2-plan.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

This topic follows one application through the whole node as Step 3b-2 built it: the administrator approves it, a member installs it and consents to a grant, the scheduler makes a job, the proxy is told about the lease, the runner creates the container, the job reads and writes the pod through the proxy and reports a result. Then it follows the three ways work is taken away: the member is suspended, the member withdraws the installation, or the administrator disables the application. Restore, which brings every key back disabled, closes it.

Each panel names the crate that holds the step and its line, and points to the node topic that draws the step in detail: the controller's work engine and enforcement (NODE-09), the proxy (NODE-07), the runner (NODE-06), the job library and the report (NODE-08), the gate's forwarding of the tenant routes (NODE-04.18), the store's rows (NODE-01) and the client's commands (PUB-03). FLOW-06 is the Step 3 map before this part; DEP-02 is the deployment.

Step 3b-2 shipped in alpha.4 and ran on two rootless daemons in the [host trial](https://github.com/DreamLab-AI/stratum/blob/7b9c652/docs/evidence/step-3/step-3b2-host-trial.md). Workspaces are Step 3b-3, so every installation here uses workspace `none` (`crates/stratum-controller/src/api/installations.rs:448`).

## For the business

A node now runs applications for its members. The administrator chooses which applications the node offers, by approving each one's description and container image. A member picks one from the catalogue, sees exactly which folders of their pod it will be able to read or write, and agrees; their own tool then writes the matching sharing rules into their pod. From then on the application runs once per period, on its own, in a sealed container with no network, and the only thing it can reach is that member's pod, through the node, within what the member agreed to.

The member can take that agreement back at any time. Withdrawal stops future runs at once, refuses the running one's next request as soon as the node's front door and the application's door have heard, disables the application's key, stops its container and, once all that is confirmed, destroys the key for good. Suspending a member does the same for all their applications; disabling an application does it for every member who installed it. After a restore from backup, no application runs again until its member says so.

None of this has yet run on the real host. It has run in tests, with a fake container engine in place of the real one.

## FLOW-07.1 Processes, sockets and networks with the proxy and the runner

```mermaid
flowchart TB
    subgraph nodeproj["node project, stratum"]
        NODE["node: stratumd serve with --proxy-socket-dir<br/>and --runner-socket<br/>deploy/compose.yml:88"]
        SIGN["signer, network none<br/>deploy/compose.yml:135"]
        GATE["gate: member listener on gate-member-listener,<br/>proxy listener on gate-proxy-listener<br/>deploy/compose.yml:169"]
        PROXY["proxy: proxy-gate only, does not mount run<br/>deploy/compose.yml:197"]
        POD["pod server<br/>deploy/compose.yml:228"]
    end
    subgraph tenantproj["tenant project, stratum-tenant"]
        RUNNER["runner, UID 0 of the tenant daemon, network none<br/>deploy/tenant-compose.yml:53"]
        JOB["job containers, network none<br/>deploy/compose.yml:406"]
    end
    PRUN["proxy-run volume: proxy.sock, node rw, proxy ro<br/>deploy/compose.yml:110"]
    RBR["runner bridge bind: runner.sock, node ro<br/>deploy/compose.yml:115"]
    LBR["lease bridge bind: LEASE/pod.sock, proxy rw<br/>deploy/compose.yml:221"]
    SAPP["signer-app volume, proxy ro<br/>deploy/compose.yml:216"]
    PGN["proxy-gate, internal<br/>deploy/compose.yml:418"]
    NODE --- PRUN --- PROXY
    NODE --- RBR --- RUNNER
    PROXY --- LBR --- JOB
    PROXY --- SAPP --- SIGN
    PROXY --- PGN --- GATE
    GATE --> POD
    RUNNER --> JOB
```

**What it shows.** Two Compose projects on two container daemons meet only in two host directories: the runner bridge, where the runner makes `runner.sock` for the node, and the lease bridge, where the proxy makes one socket per lease for the job (`deploy/tenant-compose.yml:86`, `deploy/compose.yml:221`). Both binds are long-form with `create_host_path: false`, so a missing directory stops the container instead of being created empty (`deploy/compose.yml:119`). The proxy reaches the controller, the signer and the gate's proxy listener and nothing else (`deploy/compose.yml:207`, `deploy/compose.yml:209`, `deploy/compose.yml:211`). The member listener is bound to its alias on `gate-edge` alone (`deploy/compose.yml:169`, `deploy/compose.yml:190`).

**Why it is this way.** The contract's process and mount tables: the proxy on `proxy-gate` only, the runner on the tenant daemon with no network, and authentication across the two daemons resting on mounts, directory permissions and the lease secret, never on peer credentials (`docs/expectations/step-3b.md:102`, `docs/expectations/step-3b.md:107`, `docs/expectations/step-3b.md:110`, `docs/expectations/step-3b.md:795`). Contract revision 2 bound the member listener to `gate-edge` after the 3b-1 host trial found it on every interface (`docs/expectations/step-3b.md:817`).

**Invariant:** the proxy does not mount `run`, so it cannot reach `gate.sock` or `tenant.sock` (`deploy/compose.yml:197`).

## FLOW-07.2 The administrator approves an application

```mermaid
sequenceDiagram
    participant OP as stratum application add<br/>crates/stratum-node-cli/src/application.rs:159
    participant CT as approve route<br/>crates/stratum-controller/src/api/catalogue.rs:111
    participant RN as runner
    participant ST as store approve_application<br/>crates/stratum-store/src/application.rs:279
    OP->>OP: manifest at most 256 KiB, checked locally against the widest ceilings (crates/stratum-node-cli/src/application.rs:32)
    OP->>CT: signed POST applications with an operation ID
    CT->>CT: administrator, stored response, replay by operation ID (crates/stratum-controller/src/api/catalogue.rs:121)
    CT->>CT: manifest against the node's ceilings, else 400 invalid naming the field (crates/stratum-controller/src/api/catalogue.rs:130)
    CT->>RN: GET /v1/images/ID (crates/stratum-controller/src/api/catalogue.rs:137)
    RN-->>CT: absent 409 image_absent, volumes 409 image_has_volumes, error 503 (crates/stratum-controller/src/api/catalogue.rs:145)
    CT->>ST: insert approved, canonical manifest, random 32-hex ID (crates/stratum-store/src/application.rs:306)
    CT-->>OP: application, state, image_id (crates/stratum-controller/src/api/catalogue.rs:177)
    OP->>OP: an answer naming another image is refused (crates/stratum-node-cli/src/application.rs:160)
```

**What it shows.** Nothing is stored on a refusal (`crates/stratum-controller/src/api/catalogue.rs:108`). The store keeps the manifest as opaque text and never checks the image; the controller does both before it (`crates/stratum-store/src/application.rs:15`). An application is `approved`, `withdrawn` (re-approvable) or `disabled`, which is final (`crates/stratum-store/src/application.rs:49`, `crates/stratum-store/src/application.rs:10`).

**Why it is this way.** Contract revision 2 added the image route so approval can read an image's volumes, made an invalid manifest 400 `invalid` naming the rule, and refuses a memory limit the kernel could never apply (`docs/expectations/step-3b.md:809`, `docs/expectations/step-3b.md:812`, `docs/expectations/step-3b.md:818`).

**Tension (contract vs code):** E3b.28a refuses an image with volumes at approval and again at create (`docs/expectations/step-3b.md:616`); the controller asks only at approval, and the runner's own check at create is the second line (`crates/stratum-controller/src/api/catalogue.rs:147`, `crates/stratum-runner/src/service.rs:382`).

**Debt:** approval reads the image with no lock held and records it under a second lock, so the handler does not stop two approvals of the same manifest racing (`crates/stratum-controller/src/api/catalogue.rs:170`).

## FLOW-07.3 A member installs and consents

```mermaid
sequenceDiagram
    participant CL as stratum app install<br/>crates/stratum-node-cli/src/app.rs:831
    participant GT as gate tenant route
    participant CT as installations routes<br/>crates/stratum-controller/src/api/installations.rs:560
    participant SG as signer
    participant PD as member's pod
    CL->>GT: GET catalogue, then POST installations (crates/stratum-node-cli/src/app.rs:868)
    GT->>CT: forwarded for an active member, NODE-04.18
    CT->>CT: owner lock, writer lock, row committed with no key (crates/stratum-controller/src/api/installations.rs:526)
    CT->>SG: create the key for installation, owner, generation, origin (crates/stratum-controller/src/api/installations.rs:598)
    CT->>CT: offered grant, one rule per container, key and rows in one transaction (crates/stratum-controller/src/api/installations.rs:623)
    CT-->>CL: installation, app DID, grant, pending_consent
    CL->>CL: grant rendered again from the manifest, byte for byte (crates/stratum-node-cli/src/app.rs:882)
    CL->>CL: preview, confirmation (crates/stratum-node-cli/src/app.rs:964)
    CL->>PD: each container's ACL written conditionally and read back (crates/stratum-node-cli/src/app.rs:985)
    CL->>CT: consent with grant_sha256 and read_back true (crates/stratum-node-cli/src/app.rs:993)
    CT->>CT: combined hash recomputed from the rows, constant time (crates/stratum-store/src/installation.rs:908)
    CT->>CT: pending_consent to active, rows consented, key enabled if no reason (crates/stratum-store/src/installation.rs:936)
    CT->>SG: enable confirmed before the revision that lists the key (crates/stratum-controller/src/api/installations.rs:882)
    CT-->>CL: active, or 503 signer_unavailable with the consent kept (crates/stratum-controller/src/api/installations.rs:891)
```

**What it shows.** The installation is committed before the key exists, so a crash between leaves a row the next read finishes (`crates/stratum-store/src/installation.rs:15`, `crates/stratum-controller/src/api/installations.rs:378`). The combined grant is each container's rule in manifest order joined by one blank line, and its hash is what consent presents (`crates/stratum-node-core/src/grant.rs:75`, `crates/stratum-node-core/src/grant.rs:76`). A refused consent makes the client remove the ACLs it wrote and exit 42; a lost answer leaves them and tells the member how to check (`crates/stratum-node-cli/src/app.rs:999`, `crates/stratum-node-cli/src/app.rs:1013`).

**Why it is this way.** Revision 1 has the client materialise the offered rule only where it governs the container, and revision 2 fixed the combined grant and the per-container list in the answer (`docs/expectations/step-3b.md:798`, `docs/expectations/step-3b.md:813`). The verbatim consent request and its signature are stored with the installation as the member's record (`crates/stratum-controller/src/api/installations.rs:733`).

**Tension (contract vs code):** the contract has a restart finish every installation that never got its key (`docs/expectations/step-3b.md:146`); nothing calls the finishing step at start, so a keyless row is finished only when its owner next lists or shows it (`crates/stratum-controller/src/api/installations.rs:645`).

**Debt:** consent asks the signer to confirm the enable while holding the store lock (`crates/stratum-controller/src/api/installations.rs:859`).

## FLOW-07.4 From a period to a running job

```mermaid
sequenceDiagram
    participant SC as scheduler<br/>crates/stratum-controller/src/work/scheduler.rs:117
    participant PV as proxy view<br/>crates/stratum-controller/src/proxyview.rs:333
    participant PX as proxy poller<br/>crates/stratum-pod-proxy/src/poller.rs:191
    participant LN as launch<br/>crates/stratum-controller/src/work/launch.rs:127
    participant RN as runner<br/>crates/stratum-runner/src/service.rs:325
    participant SG as signer
    SC->>SC: job for the latest ended period, claimed, deadline = now + timeout (crates/stratum-controller/src/work/scheduler.rs:318)
    SC->>PV: revision that lists the lease (crates/stratum-controller/src/work/scheduler.rs:349)
    PV-->>PX: lease view with the lease and its secret hash (crates/stratum-controller/src/api/proxy.rs:117)
    PX->>PX: LEASE/pod.sock bound, then the next poll reports the revision (crates/stratum-pod-proxy/src/poller.rs:196)
    LN->>PV: wait until the proxy holds the lease (crates/stratum-controller/src/work/launch.rs:129)
    LN->>RN: create with the secret in the environment, not_after (crates/stratum-controller/src/work/launch.rs:141)
    RN-->>LN: running, limits verified on the cgroup (crates/stratum-runner/src/service.rs:404)
    LN->>SG: open the signing window until the deadline (crates/stratum-controller/src/work/launch.rs:184)
    LN->>LN: start_lease, attempts plus one (crates/stratum-controller/src/work/launch.rs:197)
```

**What it shows.** Three processes must agree before a job may act: the proxy has the lease's socket and hash, the runner has made a container whose limits match, and the signer will sign for the key until the deadline. Only then is the lease `started` and the attempt counted (NODE-09.4).

**Why it is this way.** The contract's order: `started` follows the proxy holding the lease, the runner reporting the container running and the window being open (`docs/expectations/step-3b.md:195`), and the window opens only after the limits are verified (`docs/expectations/step-3b.md:416`).

## FLOW-07.5 One request from the job to the pod, and the result

```mermaid
sequenceDiagram
    participant JB as report job<br/>crates/stratum-report/src/report.rs:132
    participant PX as proxy lease socket<br/>crates/stratum-pod-proxy/src/handler.rs:129
    participant SG as signer
    participant GT as gate proxy listener
    participant PD as pod server
    participant CT as controller results<br/>crates/stratum-controller/src/work/results.rs:67
    JB->>PX: PUT reports/I-P.json, Bearer secret, If-None-Match star (crates/stratum-report/src/report.rs:208)
    PX->>PX: lease, secret, grant, size, tokens, body, lease again, NODE-07.4 (crates/stratum-pod-proxy/src/handler.rs:224)
    PX->>SG: sign with the application key (crates/stratum-pod-proxy/src/handler.rs:297)
    PX->>GT: forward once (crates/stratum-pod-proxy/src/handler.rs:232)
    GT->>GT: application key, owner active, its own pod, not an ACL, NODE-04
    GT->>PD: forward
    PD-->>JB: 201 relayed, or 412 then a read, NODE-08.5
    JB->>PX: POST result with outcome, resource, digest, length (crates/stratum-node-sdk/src/client.rs:292)
    PX->>CT: unsigned, lease from the socket (crates/stratum-pod-proxy/src/handler.rs:427)
    CT-->>JB: job and state, stored, idempotent (crates/stratum-controller/src/work/results.rs:89)
```

**What it shows.** The job holds a secret, never a key; the proxy signs, the gate checks the signature and membership as for anyone, and the pod server checks the grant (`crates/stratum-pod-proxy/src/handler.rs:22`). The result reaches the controller through the proxy, which adds the lease from the socket the job used (`crates/stratum-pod-proxy/src/handler.rs:423`). A fresh result ends the lease and wakes the workers to close the window and remove the container (`crates/stratum-controller/src/work/results.rs:85`).

**Why it is this way.** The contract keeps the key in the signer and the job's only credential a lease secret compared by hash in constant time (`docs/expectations/step-3b.md:77`, `docs/expectations/step-3b.md:206`). The result route is idempotent by lease and body hash (`docs/expectations/step-3b.md:492`).

## FLOW-07.6 A suspension stops the member's work

```mermaid
sequenceDiagram
    participant AD as administrator
    participant LC as suspend route<br/>crates/stratum-controller/src/api/lifecycle.rs:95
    participant ST as store suspend_member<br/>crates/stratum-store/src/lifecycle.rs:448
    participant GT as gate and proxy
    participant EN as enforcement worker<br/>crates/stratum-controller/src/work/enforce.rs:359
    participant RN as runner
    AD->>LC: suspend
    LC->>ST: one transaction (crates/stratum-store/src/lifecycle.rs:500)
    ST->>ST: reason suspension on every key, leases revoked, jobs cancelled (crates/stratum-store/src/lifecycle.rs:517)
    LC->>LC: answer enforcing on a node with work (crates/stratum-controller/src/api/lifecycle.rs:107)
    LC->>GT: revision published, both refuse within 310 s (crates/stratum-controller/src/api/lifecycle.rs:128)
    LC->>EN: wake Suspension (crates/stratum-controller/src/api/lifecycle.rs:144)
    EN->>EN: key sync requested, windows closed (crates/stratum-controller/src/work/enforce.rs:376)
    EN->>RN: stop every container of the owner (crates/stratum-controller/src/work/enforce.rs:390)
    EN->>RN: list, and judge stopped by rule 3 (crates/stratum-controller/src/work/enforce.rs:393)
    EN->>EN: done when proven and windows closed (crates/stratum-controller/src/work/enforce.rs:412)
```

**What it shows.** The suspension's own transaction already revokes the member's leases, so the proxy refuses the job's next request with 403 `lease_revoked` once it holds the new view (`crates/stratum-store/src/lifecycle.rs:517`, `crates/stratum-pod-proxy/src/handler.rs:96`). The answer is `enforcing` until all three parts are complete (NODE-09.10). A resume takes the owner lock first and re-enables keys at the signer before the revision that lists them (`crates/stratum-controller/src/api/lifecycle.rs:163`, `crates/stratum-controller/src/api/lifecycle.rs:186`).

**Why it is this way.** The contract's "Suspension, the steps it gains" (`docs/expectations/step-3b.md:315`). The gate refuses the member's application keys as soon as it holds the revision, before the signer acts, because it admits an application key only while its owner is `active` (`docs/expectations/step-3b.md:315`).

## FLOW-07.7 A member withdraws an installation

```mermaid
sequenceDiagram
    participant CL as stratum app withdraw<br/>crates/stratum-node-cli/src/app.rs:425
    participant CT as withdraw route<br/>crates/stratum-controller/src/api/installations.rs:943
    participant ST as store withdraw_installation<br/>crates/stratum-store/src/installation.rs:973
    participant EN as enforcement worker<br/>crates/stratum-controller/src/work/enforce.rs:473
    participant PD as member's pod
    CL->>CT: signed withdraw
    CT->>CT: owner lock, Core, directory revision reserved as the floor (crates/stratum-controller/src/api/installations.rs:953)
    CT->>ST: withdrawn, reason withdrawal, leases revoked, jobs cancelled, grants to clean (crates/stratum-store/src/installation.rs:1026)
    CT->>EN: revision published, sync requested, wake Installation (crates/stratum-controller/src/api/installations.rs:970)
    CT-->>CL: withdrawn, authorisation, cleanup pending (crates/stratum-controller/src/api/installations.rs:983)
    EN->>EN: windows closed, containers stopped and proven (crates/stratum-controller/src/work/enforce.rs:516)
    EN->>EN: key destroyed once disabled and windowless, NODE-09.12 (crates/stratum-controller/src/work/enforce.rs:527)
    CL->>PD: remove the application's rule from each container, read back (crates/stratum-node-cli/src/app.rs:436)
    CL->>CT: cleanup reported per container (crates/stratum-node-cli/src/app.rs:1207)
```

**What it shows.** Withdrawal commits everything in one transaction and answers with `authorisation` computed from the floor it reserved (`crates/stratum-controller/src/api/installations.rs:985`, `crates/stratum-controller/src/work/parts.rs:511`). The route stops nothing itself; it records and wakes (`crates/stratum-controller/src/api/installations.rs:36`). The client removes only the rule it wrote for this installation, and anything left pending exits 43 (`crates/stratum-node-cli/src/app.rs:1239`, `crates/stratum-node-cli/src/app.rs:1320`).

**Why it is this way.** The contract's "Withdrawal, step by step" (`docs/expectations/step-3b.md:306`, `docs/expectations/step-3b.md:307`).

**Open:** withdrawal's key disable is not done in the route but by the key sync worker, so between the answer and that worker's confirmation the signer may still sign within an open window; the proxy's refusal of the revoked lease is what bounds it (`crates/stratum-controller/src/api/installations.rs:970`, `crates/stratum-pod-proxy/src/handler.rs:96`).

## FLOW-07.8 The administrator disables an application

```mermaid
flowchart TB
    DR["directory revision reserved before the transaction<br/>crates/stratum-controller/src/api/catalogue.rs:253"]
    DS["approved or withdrawn to disabled, final<br/>crates/stratum-store/src/application.rs:509"]
    KR["reason application on every undestroyed key<br/>of its installations<br/>crates/stratum-store/src/application.rs:537"]
    RV["leases revoked and jobs cancelled, scope application<br/>crates/stratum-store/src/application.rs:547"]
    FL["application floor recorded, revision published<br/>crates/stratum-controller/src/api/catalogue.rs:260"]
    WK["sync requested, wake Application<br/>crates/stratum-controller/src/api/catalogue.rs:266"]
    EN["installation path for each installation, no key destroyed<br/>crates/stratum-controller/src/work/enforce.rs:644"]
    DR --> DS --> KR --> RV --> FL --> WK --> EN
```

**What it shows.** Disable is the application-wide form of withdrawal, in one transaction, but it destroys no key (`crates/stratum-store/src/application.rs:554`, `crates/stratum-controller/src/work/enforce.rs:527`). The reason `application` can never be removed: the store refuses to clear it (`crates/stratum-store/src/app_key.rs:868`).

**Why it is this way.** The contract's key table lists application disable as a reason added, and the application lifecycle makes `disabled` terminal (`docs/expectations/step-3b.md:175`, `docs/expectations/step-3b.md:135`).

## FLOW-07.9 After a restore, every key back disabled

```mermaid
flowchart TB
    RS["staged store: challenges expired, keys marked restored,<br/>leases expired, restore record<br/>crates/stratum-controller/src/restore.rs:1166"]
    KR["reason restore on every undestroyed key, revision raised,<br/>confirmation cleared<br/>crates/stratum-store/src/app_key.rs:1053"]
    LX["every current lease expired, its job requeued or failed<br/>crates/stratum-controller/src/restore.rs:1186"]
    RU["owner's signed resume of an active installation<br/>removes restore only<br/>crates/stratum-store/src/installation.rs:1211"]
    SY["signer enable confirmed before the revision<br/>that lists the key<br/>crates/stratum-controller/src/api/installations.rs:1088"]
    RS --> KR
    RS --> LX
    KR --> RU --> SY
```

**What it shows.** A restored node runs nothing until each member resumes each installation; a resume of a key without the `restore` reason is 409 `not restored` (`crates/stratum-store/src/installation.rs:1197`). `verify-restore` checks the signer's keys against the store's and proves each by challenge (`crates/stratum-controller/src/restore.rs:1390`, `crates/stratum-controller/src/restore.rs:1395`).

**Why it is this way.** The contract's restore rule: keys come back disabled, and only the owner's signed resume, for an `active` member and an `active` installation, removes `restore` (`docs/expectations/step-3b.md:473`).
