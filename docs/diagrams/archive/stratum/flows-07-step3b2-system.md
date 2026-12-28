---
id: FLOW-07
title: Step 3b end to end, from an approved application to a stopped job
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/evidence/step-3/step-3b2-plan.md, ../stratum/docs/design/ADR.md]
adrs: [D04, D05, D06]
sources:
  - ../stratum/crates/stratum-controller/src/api/catalogue.rs
  - ../stratum/crates/stratum-controller/src/api/installations.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/convert.rs
  - ../stratum/crates/stratum-controller/src/proxyview.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/work/enforce.rs
  - ../stratum/crates/stratum-controller/src/work/launch.rs
  - ../stratum/crates/stratum-controller/src/work/parts.rs
  - ../stratum/crates/stratum-controller/src/work/results.rs
  - ../stratum/crates/stratum-controller/src/work/scheduler.rs
  - ../stratum/crates/stratum-node-cli/src/app.rs
  - ../stratum/crates/stratum-node-cli/src/application.rs
  - ../stratum/crates/stratum-node-cli/src/exit.rs
  - ../stratum/crates/stratum-node-core/src/grant.rs
  - ../stratum/crates/stratum-node-sdk/src/client.rs
  - ../stratum/crates/stratum-pod-proxy/src/handler.rs
  - ../stratum/crates/stratum-pod-proxy/src/poller.rs
  - ../stratum/crates/stratum-report/src/report.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/crates/stratum-store/src/application.rs
  - ../stratum/crates/stratum-store/src/installation.rs
  - ../stratum/crates/stratum-store/src/lifecycle.rs
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/tenant-compose.egress.yml
  - ../stratum/deploy/tenant-compose.yml
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/evidence/step-3/step-3b2-host-trial.md
  - ../stratum/docs/evidence/step-3/step-3b2-plan.md
  - ../stratum/docs/expectations/step-3b.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/01-applications-installations-grants.md` (WK-01), `docs/diagrams/work/02-schedules-jobs-and-leases.md` (WK-02) and `docs/diagrams/work/03-the-runner.md` (WK-03)."
---

## For developers

This topic follows one application through the whole node as Step 3b built it: the administrator approves it, a member installs it and consents to a grant, the scheduler makes a job, the proxy is told about the lease, the runner creates the container, the job reads and writes the pod through the proxy and reports a result. Then it follows the three ways work is taken away: the member is suspended, the member withdraws the installation, or the administrator disables the application. Restore, which brings every key back disabled, closes it.

Each panel names the crate that holds the step and its line, and points to the node topic that draws the step in detail: the controller's work engine and enforcement (NODE-09), the proxy (NODE-07), the runner (NODE-06), the job library and the report (NODE-08), the gate's forwarding of the tenant routes (NODE-04.18), the store's rows (NODE-01) and the client's commands (PUB-03). FLOW-06 is the Step 3 map before this part; DEP-02 is the deployment. Three things were added after this path was first drawn and are drawn elsewhere, so this topic names them and cites them by id: a schedule on a calendar and the scheduler's passes (FLOW-12), a secret released to one lease (FLOW-13.3) and approved egress for a job (FLOW-13.5 and FLOW-13.6).

Workspaces (Step 3b-3) are now built, so an installation may ask for one: the controller accepts the request only on a node with a runner and a recorded slot, reserves the slot at consent and the runner mounts it at create (`crates/stratum-controller/src/api/installations.rs:561`, `crates/stratum-controller/src/api/installations.rs:937`, `crates/stratum-runner/src/service.rs:636`). The panels below follow the job path with workspace `none`, which is what the report application uses.

## For the business

A node runs applications for its members. The administrator chooses which applications the node offers, by approving each one's description and container image, and may also approve, per application, what the application may reach outside the node. A member picks one from the catalogue, sees exactly which folders of their pod it will be able to read or write, and agrees; their own tool then writes the matching sharing rules into their pod. From then on the application runs on its schedule, on its own, in a sealed container with no network of its own, and the only thing it can reach is that member's pod, through the node, within what the member agreed to. Anything beyond that, a secret or a route out, is a separate agreement the member makes and is described in FLOW-13.

The member can take that agreement back at any time. Withdrawal stops future runs at once, refuses the running one's next request as soon as the node's front door and the application's door have heard, disables the application's key, stops its container and, once all that is confirmed, destroys the key for good. Suspending a member does the same for all their applications; disabling an application does it for every member who installed it. After a restore from backup, no application runs again until its member says so.

The first version of this path ran on a real host, on two rootless container daemons, in the Step 3b-2 trial of 5 December 2026 (`docs/evidence/step-3/step-3b2-host-trial.md:1`).

## FLOW-07.1 Processes, sockets and networks with the proxy and the runner

```mermaid
flowchart TB
    subgraph nodeproj["node project, stratum"]
        NODE["node: stratumd serve with --proxy-socket-dir<br/>and --runner-socket<br/>deploy/compose.yml:88"]
        SIGN["signer, network none, keys and secrets volumes<br/>deploy/compose.yml:135"]
        GATE["gate: member listener on gate-member-listener,<br/>proxy listener on gate-proxy-listener<br/>deploy/compose.yml:175"]
        PROXY["proxy: proxy-gate only, does not mount run<br/>deploy/compose.yml:203"]
        POD["pod server<br/>deploy/compose.yml:235"]
    end
    subgraph tenantproj["tenant project, stratum-tenant"]
        RUNNER["runner, UID 0 of the tenant daemon, network none<br/>deploy/tenant-compose.yml:59"]
        JOB["job containers, network none<br/>crates/stratum-runner/src/profile.rs:102"]
    end
    PRUN["proxy-run volume: proxy.sock, node rw, proxy ro<br/>deploy/compose.yml:110"]
    RBR["runner bridge bind: runner.sock, node ro<br/>deploy/compose.yml:115"]
    LBR["lease bridge bind: LEASE/pod.sock, proxy rw<br/>deploy/compose.yml:228"]
    SAPP["signer-app volume, proxy ro<br/>deploy/compose.yml:223"]
    PGN["proxy-gate, internal<br/>deploy/compose.yml:426"]
    NODE --- PRUN --- PROXY
    NODE --- RBR --- RUNNER
    PROXY --- LBR --- JOB
    PROXY --- SAPP --- SIGN
    PROXY --- PGN --- GATE
    GATE --> POD
    RUNNER --> JOB
```

**What it shows.** Two Compose projects on two container daemons meet only in two host directories: the runner bridge, where the runner makes `runner.sock` for the node, and the lease bridge, where the proxy makes one socket per lease for the job (`deploy/tenant-compose.yml:95`, `deploy/compose.yml:225`). The runner never mounts the lease bridge: it is given the host path and names it as the source of each job's read-only bind (`deploy/tenant-compose.yml:74`, `crates/stratum-runner/src/profile.rs:108`). Both binds on the node's side are long-form with `create_host_path: false`, so a missing directory stops the container instead of being created empty (`deploy/compose.yml:119`, `deploy/compose.yml:231`, `deploy/tenant-compose.yml:100`). The proxy reaches the controller, the signer and the gate's proxy listener and nothing else (`deploy/compose.yml:214`, `deploy/compose.yml:216`, `deploy/compose.yml:218`). The member listener is bound to its alias on `gate-edge` alone (`deploy/compose.yml:175`, `deploy/compose.yml:194`). The signer gained a volume since this was first drawn, for the members' secrets and its own identity, and no other service mounts it (`deploy/compose.yml:152`); the optional egress overlay adds a third bridge, drawn in FLOW-13.1 (`deploy/tenant-compose.egress.yml:1`).

**Why it is this way.** The contract's process and mount tables: the proxy on `proxy-gate` only, the runner on the tenant daemon with no network, and authentication across the two daemons resting on mounts, directory permissions and the lease secret, never on peer credentials (`docs/expectations/step-3b.md:115`, `docs/expectations/step-3b.md:116`, `docs/expectations/step-3b.md:82`, `docs/expectations/step-3b.md:809`). Contract revision 2 bound the member listener to `gate-edge` after the 3b-1 host trial found it on every interface (`docs/expectations/step-3b.md:831`).

**Invariant:** the proxy does not mount `run`, so it cannot reach `gate.sock` or `tenant.sock` (`deploy/compose.yml:222`).

**Invariant:** only the signer mounts the secrets volume, and the export and the backup carry nothing from it (`deploy/compose.yml:156`).

## FLOW-07.2 The administrator approves an application

```mermaid
sequenceDiagram
    participant OP as stratum application add<br/>crates/stratum-node-cli/src/application.rs:113
    participant CT as approve route<br/>crates/stratum-controller/src/api/catalogue.rs:131
    participant RN as runner
    participant ST as store approve_application<br/>crates/stratum-store/src/application.rs:284
    OP->>OP: manifest at most 256 KiB, checked locally against the widest ceilings (crates/stratum-node-cli/src/application.rs:122)
    OP->>CT: signed POST applications, body names the node and an operation ID, egress approval if any (crates/stratum-node-cli/src/application.rs:222)
    CT->>CT: administrator, this node, stored response replayed by operation ID (crates/stratum-controller/src/api/catalogue.rs:137)
    CT->>CT: manifest against the node's ceilings, else 400 invalid naming the field (crates/stratum-controller/src/api/catalogue.rs:152)
    CT->>RN: GET /v1/images/ID (crates/stratum-controller/src/api/catalogue.rs:159)
    RN-->>CT: absent 409 image_absent, volumes 409 image_has_volumes, error 503 (crates/stratum-controller/src/api/catalogue.rs:160)
    CT->>CT: an egress approval may name only what the manifest declares, else 400 (crates/stratum-controller/src/api/catalogue.rs:182)
    CT->>ST: insert approved, canonical manifest, random 32-hex ID, egress approval (crates/stratum-store/src/application.rs:310)
    CT-->>OP: application, state, image_id (crates/stratum-controller/src/api/catalogue.rs:221)
    OP->>OP: an answer naming another image is refused (crates/stratum-node-cli/src/application.rs:230)
```

**What it shows.** Nothing is stored on a refusal (`crates/stratum-controller/src/api/catalogue.rs:126`). The store keeps the manifest as opaque text and never checks the image; the controller does both before it (`crates/stratum-store/src/application.rs:14`). An application is `approved`, `withdrawn` (re-approvable) or `disabled`, which is final (`crates/stratum-store/src/application.rs:49`, `crates/stratum-store/src/application.rs:10`). The signed body names the node the client read from `/readyz`, so a captured approval is of no use against another node with the same administrator (`crates/stratum-node-cli/src/application.rs:98`, `crates/stratum-controller/src/api/lifecycle.rs:93`). What an approved application may reach outside the node is a second, separate approval recorded beside the manifest and drawn in FLOW-13.5.

**Why it is this way.** Contract revision 2 added the image route so approval can read an image's volumes, made an invalid manifest 400 `invalid` naming the rule, and refuses a memory limit the kernel could never apply (`docs/expectations/step-3b.md:823`, `docs/expectations/step-3b.md:826`, `docs/expectations/step-3b.md:832`). Revision 3 put the node in the signed body of approve, withdraw, reapprove and disable (`docs/expectations/step-3b.md:859`).

**Tension (contract vs code):** E3b.28a refuses an image with volumes at approval and again at create (`docs/expectations/step-3b.md:629`); the controller asks only at approval, and the runner's own check at create is the second line (`crates/stratum-controller/src/api/catalogue.rs:167`, `crates/stratum-runner/src/service.rs:666`).

**Debt:** approval reads the image with no lock held and records it under a second lock, so the handler does not stop two approvals of the same manifest racing (`crates/stratum-controller/src/api/catalogue.rs:150`, `crates/stratum-controller/src/api/catalogue.rs:213`).

## FLOW-07.3 A member installs and consents

> **Superseded** by FLOW-07.10 at 9e4b109 (frozen at 7b9c652).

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

**Why it is this way.** Revision 1 has the client materialise the offered rule only where it governs the container, and revision 2 fixed the combined grant and the per-container list in the answer (`docs/expectations/step-3b.md:812`, `docs/expectations/step-3b.md:827`). The verbatim consent request and its signature are stored with the installation as the member's record (`crates/stratum-controller/src/api/installations.rs:733`).

**Tension (contract vs code):** the contract has a restart finish every installation that never got its key (`docs/expectations/step-3b.md:146`); nothing calls the finishing step at start, so a keyless row is finished only when its owner next lists or shows it (`crates/stratum-controller/src/api/installations.rs:645`).

**Debt:** consent asks the signer to confirm the enable while holding the store lock (`crates/stratum-controller/src/api/installations.rs:859`).

## FLOW-07.4 From a period to a running job

```mermaid
sequenceDiagram
    participant SC as scheduler<br/>crates/stratum-controller/src/work/scheduler.rs:86
    participant PV as proxy view<br/>crates/stratum-controller/src/proxyview.rs:333
    participant PX as proxy poller<br/>crates/stratum-pod-proxy/src/poller.rs:165
    participant LN as launch<br/>crates/stratum-controller/src/work/launch.rs:139
    participant RN as runner<br/>crates/stratum-runner/src/service.rs:586
    participant SG as signer
    SC->>SC: job for the latest ended period, claimed, deadline = now + timeout (crates/stratum-controller/src/work/scheduler.rs:579)
    SC->>SC: a job whose manifest needs an unset secret is failed, never launched (crates/stratum-controller/src/work/scheduler.rs:409)
    SC->>PV: revision that lists the lease (crates/stratum-controller/src/work/scheduler.rs:611)
    PV-->>PX: lease view with the lease and its secret hash (crates/stratum-controller/src/convert.rs:461)
    PX->>PX: LEASE/pod.sock bound, then the next poll reports the revision (crates/stratum-pod-proxy/src/poller.rs:122)
    LN->>PV: wait until the proxy holds the lease (crates/stratum-controller/src/work/launch.rs:152)
    LN->>RN: create with the secret in the environment, not_after (crates/stratum-controller/src/work/launch.rs:185)
    RN-->>LN: running, limits verified on the cgroup (crates/stratum-runner/src/service.rs:720)
    LN->>SG: open the signing window until the deadline (crates/stratum-controller/src/work/launch.rs:587)
    LN->>LN: start_lease, attempts plus one (crates/stratum-controller/src/work/launch.rs:233)
```

**What it shows.** Three processes must agree before a job may act: the proxy has the lease's socket and hash, the runner has made a container whose limits match, and the signer will sign for the key until the deadline. Only then is the lease `started` and the attempt counted (NODE-09.4). Two waits were added since this was first drawn. A job whose application declares egress adds a step before the create: the runner makes the lease's directory of the egress bridge and the launch waits for the egress service to hold the lease (`crates/stratum-controller/src/work/launch.rs:155`, FLOW-13.6). A job on a calendar schedule is made by the scheduler's second pass instead of the first and a later claim waits until the installation's earlier lease is settled, drawn in FLOW-12.2 (`crates/stratum-controller/src/work/scheduler.rs:122`, `crates/stratum-controller/src/work/scheduler.rs:652`).

**Why it is this way.** The contract's order: `started` follows the proxy holding the lease, the runner reporting the container running and the window being open (`docs/expectations/step-3b.md:204`), and the window opens only after the limits are verified (`docs/expectations/step-3b.md:427`). The deadline is the claim time plus the timeout, and it is also the window's `until` (`docs/expectations/step-3b.md:825`).

**Invariant:** a lease whose checks fail under the owner lock sends nothing to the runner, because the launch re-reads `lease_launchable` before the create and again before and after the window (`crates/stratum-controller/src/work/launch.rs:168`, `crates/stratum-controller/src/work/launch.rs:217`, `crates/stratum-controller/src/work/launch.rs:226`).

## FLOW-07.5 One request from the job to the pod, and the result

```mermaid
sequenceDiagram
    participant JB as report job<br/>crates/stratum-report/src/report.rs:132
    participant PX as proxy lease socket<br/>crates/stratum-pod-proxy/src/handler.rs:122
    participant SG as signer
    participant GT as gate proxy listener
    participant PD as pod server
    participant CT as controller results<br/>crates/stratum-controller/src/work/results.rs:107
    JB->>PX: PUT reports/I-P.json, Bearer secret, If-None-Match star (crates/stratum-report/src/report.rs:207)
    PX->>PX: lease, secret, grant, size, tokens, body, lease again, NODE-07.4 (crates/stratum-pod-proxy/src/handler.rs:206)
    PX->>SG: sign with the application key (crates/stratum-pod-proxy/src/handler.rs:244)
    PX->>GT: forward once (crates/stratum-pod-proxy/src/handler.rs:246)
    GT->>GT: application key, owner active, its own pod, not an ACL, NODE-04
    GT->>PD: forward
    PD-->>JB: 201 relayed, or 412 then a read, NODE-08.5 (crates/stratum-report/src/report.rs:213)
    JB->>PX: POST result with outcome, resource, digest, length (crates/stratum-node-sdk/src/client.rs:352)
    PX->>CT: unsigned, lease from the socket (crates/stratum-pod-proxy/src/handler.rs:628)
    CT-->>JB: job and state, stored, idempotent (crates/stratum-controller/src/work/results.rs:115)
```

**What it shows.** The job holds a secret, never a key; the proxy signs, the gate checks the signature and membership as for anyone, and the pod server checks the grant (`crates/stratum-pod-proxy/src/handler.rs:32`). The result reaches the controller through the proxy, which adds the lease from the socket the job used (`crates/stratum-pod-proxy/src/handler.rs:618`). A fresh result ends the lease and wakes the workers to close the window and remove the container (`crates/stratum-controller/src/work/results.rs:122`). The result route has its own limits that the pod route does not: a token bucket per lease, a `resource` of at most 1,024 bytes and a final answer the proxy holds and gives again for an identical repeat (`crates/stratum-pod-proxy/src/handler.rs:599`, `crates/stratum-pod-proxy/src/handler.rs:609`, `crates/stratum-pod-proxy/src/handler.rs:620`). A third route on the same socket releases one named secret to the job once per lease, drawn in FLOW-13.3 (`crates/stratum-pod-proxy/src/handler.rs:160`).

**Why it is this way.** The contract keeps the key in the signer and the job's only credential a lease secret compared by hash in constant time (`docs/expectations/step-3b.md:335`, `docs/expectations/step-3b.md:350`). The result route is idempotent by lease and body hash (`docs/expectations/step-3b.md:363`).

**Invariant:** the lease secret is checked against that lease's hash alone, in constant time, before any route is chosen (`crates/stratum-pod-proxy/src/handler.rs:114`, `crates/stratum-pod-proxy/src/handler.rs:141`).

**Invariant:** a pod path is served only inside a container the lease's grant names and never an ACL, and the lease is checked again on a fresh view after the body, before the signer is asked (`crates/stratum-pod-proxy/src/handler.rs:190`, `crates/stratum-pod-proxy/src/handler.rs:238`).

## FLOW-07.6 A suspension stops the member's work

```mermaid
sequenceDiagram
    participant AD as administrator
    participant LC as suspend route<br/>crates/stratum-controller/src/api/lifecycle.rs:105
    participant ST as store suspend_member<br/>crates/stratum-store/src/lifecycle.rs:448
    participant GT as gate and proxy
    participant EN as enforcement worker<br/>crates/stratum-controller/src/work/enforce.rs:378
    participant RN as runner
    AD->>LC: suspend, the body names this node (crates/stratum-controller/src/api/lifecycle.rs:113)
    LC->>ST: one transaction (crates/stratum-controller/src/api/lifecycle.rs:125)
    ST->>ST: reason suspension on every key, leases revoked, jobs cancelled (crates/stratum-store/src/lifecycle.rs:515)
    LC->>LC: answer enforcing on a node with work (crates/stratum-controller/src/api/lifecycle.rs:119)
    LC->>GT: revision published, both refuse within 310 s (crates/stratum-controller/src/api/lifecycle.rs:140)
    LC->>EN: sessions revoked, wake Suspension, key sync with no lock held (crates/stratum-controller/src/api/lifecycle.rs:156)
    EN->>EN: key sync requested, windows closed (crates/stratum-controller/src/work/enforce.rs:415)
    EN->>RN: stop every container of the owner (crates/stratum-controller/src/work/enforce.rs:432)
    EN->>RN: list, and judge stopped by rule 3 (crates/stratum-controller/src/work/enforce.rs:435)
    EN->>EN: done when proven and windows closed (crates/stratum-controller/src/work/enforce.rs:454)
```

**What it shows.** The suspension's own transaction already revokes the member's leases, so the proxy refuses the job's next request with 403 `lease_revoked` once it holds the new view (`crates/stratum-store/src/lifecycle.rs:515`, `crates/stratum-pod-proxy/src/handler.rs:107`). The answer is `enforcing` until all three parts are complete (NODE-09.10). A resume takes the owner lock first and re-enables keys at the signer after the commit, with no store, directory or owner lock held (`crates/stratum-controller/src/api/lifecycle.rs:171`, `crates/stratum-controller/src/api/lifecycle.rs:208`). A calendar installation does not run what fell during the suspension: the occurrences are counted as missed and at most the latest is made, drawn in FLOW-12.5 (`crates/stratum-store/src/lifecycle.rs:542`). A job with approved egress loses its route at the egress service's next poll, drawn in FLOW-13.6.

**Why it is this way.** The contract's "Suspension, the steps it gains" (`docs/expectations/step-3b.md:327`). The gate refuses the member's application keys as soon as it holds the revision, before the signer acts, because it admits an application key only while its owner is `active` (`docs/expectations/step-3b.md:327`).

## FLOW-07.7 A member withdraws an installation

```mermaid
sequenceDiagram
    participant CL as stratum app withdraw<br/>crates/stratum-node-cli/src/app.rs:627
    participant CT as withdraw route<br/>crates/stratum-controller/src/api/installations.rs:1308
    participant ST as store withdraw_installation<br/>crates/stratum-store/src/installation.rs:1510
    participant EN as enforcement worker<br/>crates/stratum-controller/src/work/enforce.rs:508
    participant PD as member's pod
    CL->>CT: signed withdraw (crates/stratum-node-cli/src/app.rs:647)
    CT->>CT: owner lock, Core, directory revision reserved as the floor (crates/stratum-controller/src/api/installations.rs:1312)
    CT->>ST: withdrawn, reason withdrawal, leases revoked, jobs cancelled, grants to clean (crates/stratum-store/src/installation.rs:1562)
    CT->>EN: revision published, sync requested, wake Installation (crates/stratum-controller/src/api/installations.rs:1338)
    CT-->>CL: withdrawn, authorisation, cleanup pending (crates/stratum-controller/src/api/installations.rs:1349)
    EN->>EN: windows closed, containers stopped and proven (crates/stratum-controller/src/work/enforce.rs:547)
    EN->>EN: key destroyed once disabled and windowless, NODE-09.12 (crates/stratum-controller/src/work/enforce.rs:573)
    CL->>PD: remove the application's rule from each container, read back (crates/stratum-node-cli/src/app.rs:1887)
    CL->>CT: cleanup reported per container (crates/stratum-node-cli/src/app.rs:1865)
```

**What it shows.** Withdrawal commits everything in one transaction and answers with `authorisation` computed from the floor it reserved (`crates/stratum-controller/src/api/installations.rs:1353`, `crates/stratum-controller/src/work/parts.rs:521`). The route stops nothing itself; it records and wakes (`crates/stratum-controller/src/api/installations.rs:44`). The client removes only the rule it wrote for this installation, and anything left pending exits 43 (`crates/stratum-node-cli/src/app.rs:1904`, `crates/stratum-node-cli/src/exit.rs:219`). The cleanup route is refused while the owner is suspended (`crates/stratum-controller/src/api/installations.rs:1365`).

**Why it is this way.** The contract's "Withdrawal, step by step" (`docs/expectations/step-3b.md:318`, `docs/expectations/step-3b.md:320`).

**Open:** withdrawal's key disable is not done in the route but by the key sync worker, so between the answer and that worker's confirmation the signer may still sign within an open window; the proxy's refusal of the revoked lease is what bounds it (`crates/stratum-controller/src/api/installations.rs:1338`, `crates/stratum-pod-proxy/src/handler.rs:107`).

## FLOW-07.8 The administrator disables an application

```mermaid
flowchart TB
    DR["directory revision reserved before the transaction<br/>crates/stratum-controller/src/api/catalogue.rs:293"]
    DS["approved or withdrawn to disabled, final<br/>crates/stratum-store/src/application.rs:534"]
    KR["reason application on every undestroyed key<br/>of its installations<br/>crates/stratum-store/src/application.rs:560"]
    RV["leases revoked and jobs cancelled, scope application<br/>crates/stratum-store/src/application.rs:573"]
    FL["application floor recorded, revision published<br/>crates/stratum-controller/src/api/catalogue.rs:300"]
    WK["sync requested, wake Application<br/>crates/stratum-controller/src/api/catalogue.rs:306"]
    EN["installation path for each installation, no key destroyed<br/>crates/stratum-controller/src/work/enforce.rs:687"]
    DR --> DS --> KR --> RV --> FL --> WK --> EN
```

**What it shows.** Disable is the application-wide form of withdrawal, in one transaction, but it destroys no key: the enforcement worker destroys a key only for a `withdrawn` installation, and these stay `active` (`crates/stratum-store/src/application.rs:546`, `crates/stratum-controller/src/work/enforce.rs:573`). The reason `application` can never be removed: the store refuses to clear it (`crates/stratum-store/src/app_key.rs:864`).

**Why it is this way.** The contract's key table lists application disable as a reason added, and the application lifecycle makes `disabled` terminal (`docs/expectations/step-3b.md:184`, `docs/expectations/step-3b.md:140`).

## FLOW-07.9 After a restore, every key back disabled

```mermaid
flowchart TB
    RS["staged store: challenges expired, keys marked restored,<br/>leases expired, restore record<br/>crates/stratum-controller/src/restore.rs:1166"]
    KR["reason restore on every undestroyed key, revision raised,<br/>confirmation cleared<br/>crates/stratum-store/src/app_key.rs:1096"]
    LX["every current lease expired, its job requeued or failed<br/>crates/stratum-controller/src/restore.rs:1186"]
    RU["owner's signed resume of an active installation<br/>removes restore only<br/>crates/stratum-store/src/installation.rs:1754"]
    SY["signer enable confirmed before the revision<br/>that lists the key<br/>crates/stratum-controller/src/api/installations.rs:1455"]
    RS --> KR
    RS --> LX
    KR --> RU --> SY
```

**What it shows.** A restored node runs nothing until each member resumes each installation; a resume of a key without the `restore` reason is 409 `not restored` (`crates/stratum-store/src/installation.rs:1737`). A calendar schedule starts again from the moment of the resume, and nothing that fell while the key was disabled runs (`crates/stratum-store/src/installation.rs:1753`). `verify-restore` checks the signer's keys against the store's and proves each by challenge (`crates/stratum-controller/src/restore.rs:1394`, `crates/stratum-controller/src/restore.rs:1396`). The signer's secrets volume is in neither the export nor the backup, so a restore returns no secret value; FLOW-13.4 draws what the member then sees (`deploy/compose.yml:154`).

**Why it is this way.** The contract's restore rule: keys come back disabled, and only the owner's signed resume, for an `active` member and an `active` installation, removes `restore` (`docs/expectations/step-3b.md:486`). Leases do not survive a restore (`docs/expectations/step-3b.md:485`).

## FLOW-07.10 A member installs and consents, as the node does it now

```mermaid
sequenceDiagram
    participant CL as stratum app install<br/>crates/stratum-node-cli/src/app.rs:315
    participant GT as gate tenant route
    participant CT as installations routes<br/>crates/stratum-controller/src/api/installations.rs:690
    participant SG as signer
    participant PD as member's pod
    CL->>GT: GET catalogue, then POST installations with the schedule and workspace asked (crates/stratum-node-cli/src/app.rs:1286)
    GT->>CT: forwarded for an active member, NODE-04.18
    CT->>CT: owner lock, writer lock, workspace and schedule checked, row committed with no key (crates/stratum-controller/src/api/installations.rs:693)
    CT->>SG: create the key for installation, owner, generation, origin (crates/stratum-controller/src/api/installations.rs:727)
    CT->>CT: offered grant, one rule per container, key and rows in one transaction (crates/stratum-controller/src/api/installations.rs:751)
    CT-->>CL: installation, app DID, grant, pending_consent, egress terms if any (crates/stratum-controller/src/api/installations.rs:836)
    CL->>CL: grant rendered again from the manifest, byte for byte (crates/stratum-node-cli/src/app.rs:1307)
    CL->>CL: egress terms rebuilt and hashed by the client (crates/stratum-node-cli/src/app.rs:1324)
    CL->>CL: preview, confirmation (crates/stratum-node-cli/src/app.rs:1498)
    CL->>PD: each container's ACL written conditionally and read back (crates/stratum-node-cli/src/app.rs:1511)
    CL->>CT: consent with grant_sha256, egress terms hash and read_back true (crates/stratum-node-cli/src/app.rs:1560)
    CT->>CT: combined hash recomputed from the rows, constant time (crates/stratum-store/src/installation.rs:1283)
    CT->>CT: pending_consent to active, rows consented, slot reserved if a workspace (crates/stratum-store/src/installation.rs:1305)
    CT->>CT: Core and the owner lock released before the signer is asked (crates/stratum-controller/src/api/installations.rs:1083)
    CT->>SG: enable confirmed before the revision that lists the key (crates/stratum-controller/src/api/installations.rs:1107)
    CT-->>CL: active, or 503 signer_unavailable with the consent kept (crates/stratum-controller/src/api/installations.rs:1116)
```

**What it shows.** This is FLOW-07.3 at the release revision. The installation is committed before the key exists, and a row that never got its key is finished at server start, and again when its owner lists or shows it (`crates/stratum-controller/src/server.rs:1161`, `crates/stratum-controller/src/server.rs:1190`, `crates/stratum-controller/src/api/installations.rs:444`). The consent is committed first and the signer is asked afterwards with neither `Core`, the directory lock nor the owner's lock held, so a signer slow to answer one member's enable holds up no one else (`crates/stratum-controller/src/api/installations.rs:1040`). The answer still waits for the confirmation, and the key sync worker keeps trying meanwhile (`crates/stratum-controller/src/api/installations.rs:1113`). A workspace installation reserves a slot in the consent transaction and finishes it at the runner after the commit (`crates/stratum-store/src/installation.rs:1356`, `crates/stratum-controller/src/api/installations.rs:1142`). The consent carries a second hash when the application has egress terms, and a changed offer is 409 `terms_changed`, which makes the client remove the ACLs it wrote (`crates/stratum-store/src/installation.rs:1300`, `crates/stratum-node-cli/src/app.rs:1572`). A refused consent makes the client remove the ACLs it wrote and exit 42; a lost answer leaves them and tells the member how to check (`crates/stratum-node-cli/src/app.rs:1584`, `crates/stratum-node-cli/src/exit.rs:215`, `crates/stratum-node-cli/src/app.rs:1610`).

**Why it is this way.** Revision 1 has the client materialise the offered rule only where it governs the container, and revision 2 fixed the combined grant and the per-container list in the answer (`docs/expectations/step-3b.md:812`, `docs/expectations/step-3b.md:827`). Revision 3 forbids any lifecycle or consent route to hold the store's lock across a call to the signer, after a stalled signer froze readiness and every other route (`docs/expectations/step-3b.md:860`). The verbatim consent request and its signature are stored with the installation as the member's record (`crates/stratum-controller/src/api/installations.rs:958`).

**Invariant:** the client renders the grant again from the manifest and refuses an installation whose offered grant differs by a byte (`crates/stratum-node-cli/src/app.rs:1308`).

**Invariant:** consent holds only if the hash the member presents equals the hash recomputed from the stored rows, compared in constant time (`crates/stratum-store/src/installation.rs:1282`).

**Invariant:** no store lock is held across a call to the signer on the consent route (`crates/stratum-controller/src/api/installations.rs:1083`).
