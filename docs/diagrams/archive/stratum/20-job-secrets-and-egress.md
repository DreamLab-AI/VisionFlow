---
id: FLOW-13
title: Job secrets released per lease and approved egress for scheduled jobs
area: stratum
governing: [../stratum/docs/expectations/step-4f.md, ../stratum/docs/expectations/step-4f-zones.md, ../stratum/docs/scheduled-jobs.md, ../stratum/docs/design/ADR.md]
adrs: [D05, D12, D14]
sources:
  - ../stratum/crates/stratum-signer/src/server.rs
  - ../stratum/crates/stratum-signer/src/custody.rs
  - ../stratum/crates/stratum-signer/src/custody/secret_ops.rs
  - ../stratum/crates/stratum-signer/src/secrets.rs
  - ../stratum/crates/stratum-controller/src/api/installations.rs
  - ../stratum/crates/stratum-controller/src/api/installations/secrets.rs
  - ../stratum/crates/stratum-controller/src/api/installations/egress.rs
  - ../stratum/crates/stratum-controller/src/api/catalogue.rs
  - ../stratum/crates/stratum-controller/src/api/proxy.rs
  - ../stratum/crates/stratum-controller/src/api/egress.rs
  - ../stratum/crates/stratum-controller/src/egress.rs
  - ../stratum/crates/stratum-controller/src/work/scheduler.rs
  - ../stratum/crates/stratum-controller/src/work/launch.rs
  - ../stratum/crates/stratum-store/src/secret.rs
  - ../stratum/crates/stratum-store/src/application.rs
  - ../stratum/crates/stratum-store/src/installation.rs
  - ../stratum/crates/stratum-store/src/egress.rs
  - ../stratum/crates/stratum-store/src/job.rs
  - ../stratum/crates/stratum-pod-proxy/src/handler.rs
  - ../stratum/crates/stratum-runner/src/service.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/egress_dir.rs
  - ../stratum/crates/stratum-egress/src/jobs/mod.rs
  - ../stratum/crates/stratum-egress/src/jobs/poller.rs
  - ../stratum/crates/stratum-egress/src/jobs/registry.rs
  - ../stratum/crates/stratum-egress/src/jobs/sockets.rs
  - ../stratum/crates/stratum-egress/src/jobs/tunnel.rs
  - ../stratum/crates/stratum-node-cli/src/app/secret.rs
  - ../stratum/crates/stratum-node-cli/src/app.rs
  - ../stratum/crates/stratum-node-cli/src/exit.rs
  - ../stratum/crates/stratum-work-wire/src/egress.rs
  - ../stratum/docs/expectations/step-4f.md
  - ../stratum/docs/expectations/step-4f-zones.md
  - ../stratum/docs/scheduled-jobs.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/evidence/step-4f/alpha18-host-run.md
  - ../stratum/docs/evidence/step-4f/alpha19-host-run.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/work/07-egress-and-secrets.md` (WK-07)."
---

## For developers

A scheduled job may need a credential for a service outside the node and a route to that service. Stratum gives it neither by default. A **secret** is set by the member as an `age` file encrypted to a post-quantum recipient that only the signer holds (`crates/stratum-node-cli/src/app/secret.rs:182-198`). The signer verifies the member's signature itself and stores the request as received (`crates/stratum-signer/src/custody/secret_ops.rs:128-205`). The controller keeps a row of names and states and never a value (`docs/expectations/step-4f.md:259`). A running job asks its lease socket for one name and the signer releases the value once per lease and name (`crates/stratum-pod-proxy/src/handler.rs:274-390`, `crates/stratum-signer/src/custody/secret_ops.rs:305-352`).

**Egress** is separate. A job container has `network_mode: none` (`crates/stratum-runner/src/profile.rs:102`). When four things agree (the manifest, the administrator's approval of a class, the node's switch and the member's consent), the runner mounts one directory holding one Unix socket, and a job opens `CONNECT` tunnels through the egress service, the one process with a route out (`docs/expectations/step-4f.md:430`, `crates/stratum-egress/src/jobs/mod.rs:1-12`). There are two classes, external and LAN, both off by default (`docs/scheduled-jobs.md:320`). The order in which the service judges one tunnel (allowlist, resolve, classify, connect) is drawn in NODE-14, the egress proxy topic, and is not redrawn here; this topic covers how the policy arrives, how the job is attached, and what is audited.

Read this topic to learn: how the parts fit together; how a secret is set; what happens when a job asks for one; the states a secret can be in; how an approval and a consent become the view the service enforces; how the runner and the service attach a job to its socket; and which party holds what. Not covered: the schedule half of Step 4f (FLOW-12), the order of one tunnel's checks (NODE-14), and the pod proxy's pod routes.

The brief for this topic names `docs/expectations/step-4f-zones.md` as the home of the LAN class. That file is the time-zone half of slice 4 and says the LAN class is a separate contract (`docs/expectations/step-4f-zones.md:3`); the LAN class is specified in the slice 4b part of `docs/expectations/step-4f.md` (`docs/expectations/step-4f.md:679-690`).

## For the business

A member can give a scheduled application a password or API token without that token ever being readable by the gate, the tunnel provider or the node's controller program. The application receives it once for each run, while the run is live. If the node's secret store is lost, the member sees the secret listed as `missing` and sets it again. The node's operator can still read everything, because they hold root on the host (`docs/design/ADR.md:24`); the guide says so before the member sends a value.

An application can also be allowed to reach named outside services. The application's author lists them, the administrator approves the list for that application, the node's operator switches the class on, and the member consents to exactly those terms. Reaching a service on the member's own LAN is a separate class, with its own approval, its own switch and the operator's written address ranges. Withdrawing an approval takes effect within seconds and closes open connections. What this does not do is stop an application sending what it can read, secrets included, to a destination it is allowed to reach, and a compromised controller can widen the list it hands the egress service (`docs/expectations/step-4f.md:526`).

## FLOW-13.1 What the secrets and egress half is made of

```mermaid
flowchart TB
    subgraph member["member side"]
        CLI["stratum app secret set, encrypts here with age<br/>crates/stratum-node-cli/src/app/secret.rs:338"]
        CON["consent by hash, or a second consent<br/>crates/stratum-controller/src/api/installations.rs:901"]
    end
    subgraph ctl["controller, holds rows and policy, never a value"]
        SEC["secret routes: list, set, delete<br/>crates/stratum-controller/src/api/installations/secrets.rs:99"]
        REL["secret release gate for the proxy<br/>crates/stratum-controller/src/api/proxy.rs:217"]
        ADM["administrator approval per class<br/>crates/stratum-controller/src/api/catalogue.rs:317"]
        VIEW["egress view builder, the one function<br/>crates/stratum-controller/src/egress.rs:294"]
        WRK["scheduler check and launch wait<br/>crates/stratum-controller/src/work/launch.rs:150"]
    end
    ST[("store: installation_secret, secret_release,<br/>egress consent and usage rows<br/>crates/stratum-store/src/secret.rs:34")]
    subgraph sig["signer, holds every value"]
        SSET["admin socket: set, list, delete<br/>crates/stratum-signer/src/server.rs:505"]
        SREL["app socket: release once per lease<br/>crates/stratum-signer/src/server.rs:455"]
    end
    subgraph run["runner and job"]
        RUN["runner: job spec, egress mount<br/>crates/stratum-runner/src/service.rs:615"]
        PXY["pod proxy: lease socket, secret route<br/>crates/stratum-pod-proxy/src/handler.rs:274"]
        JOB["job container, network none"]
    end
    EGS["egress service, the one route out<br/>crates/stratum-egress/src/jobs/tunnel.rs:231"]
    CLI --> SEC --> SSET
    SEC --> ST
    CON --> ST
    ADM --> ST
    ST --> VIEW
    VIEW --> EGS
    WRK --> RUN
    RUN --> JOB
    JOB --> PXY
    PXY --> REL
    REL --> ST
    PXY --> SREL
    JOB --> EGS
```

**What it shows.** There are two independent paths from a member's decision to a job. The secret path ends at the signer, which is the only holder of a value. The egress path ends at the egress service, which holds no key, no lease secret and no secret value, and learns what a lease may reach from a view the controller builds from rows (`crates/stratum-egress/src/jobs/mod.rs:5-12`). The controller sits on both paths but touches ciphertext only on the first and writes policy only on the second. The scheduler fails a job whose required secret is not recorded `set` before it has a lease or a container (`crates/stratum-controller/src/work/scheduler.rs:391-411`, `crates/stratum-store/src/job.rs:996-998`).

**Why it is this way.** The signer already held every application key, so it also holds the secrets; the controller and the pod proxy are kept off the value (`docs/expectations/step-4f.md:259`). The egress service is the only process with an outside route, so it is given as little as possible and the policy point is the controller (`docs/expectations/step-4f.md:526`).

**Invariant:** the secret release route is on the signer's app socket only and the set, list and delete routes are on its admin socket only, each answering 404 on the other (`crates/stratum-signer/src/server.rs:448-458`, `crates/stratum-signer/src/server.rs:505-516`).

**Invariant:** the egress poll route is the only route on `egress.sock` and the proxy's secret release route is not on it, so the service can reach no secret route (`crates/stratum-controller/src/api/egress.rs:32-35`).

## FLOW-13.2 Setting a secret

```mermaid
sequenceDiagram
    participant M as Member client
    participant C as Controller
    participant SG as Signer
    participant DB as Store
    M->>C: GET secrets for the installation (crates/stratum-controller/src/api/installations/secrets.rs:99-132)
    C->>SG: sign the secret recipient under the node key (crates/stratum-controller/src/api/installations/secrets.rs:110)
    SG-->>M: recipient event signed by the node, via the controller
    M->>M: verify the signature against the DID the member named, then encrypt (crates/stratum-node-cli/src/app/secret.rs:228)
    M->>C: signed POST secret with the age file and node DID (crates/stratum-node-cli/src/app/secret.rs:382)
    C->>C: node must be this node, name must be declared (crates/stratum-controller/src/api/installations/secrets.rs:147)
    C->>SG: authorization header and exact body bytes (crates/stratum-controller/src/api/installations/secrets.rs:176)
    SG->>SG: verify owner, URL from its own record, payload hash, 60 s (crates/stratum-signer/src/custody/secret_ops.rs:172)
    SG->>SG: decrypt to check 1 to 4096 bytes, store the request whole (crates/stratum-signer/src/custody/secret_ops.rs:195)
    SG-->>C: event id and time, no value
    C->>DB: write row set and the secret.set record (crates/stratum-controller/src/api/installations/secrets.rs:185)
    C-->>M: name and state, never a value
```

**What it shows.** The member's client checks the node's signed recipient against a DID the member supplied out of band before it encrypts anything (`crates/stratum-node-cli/src/app/secret.rs:211-232`). The controller forwards the member's signed request as received and the signer re-verifies it, building the URL it expects from its own key record and never from the controller (`crates/stratum-signer/src/custody/secret_ops.rs:152-171`). A body naming another node, a name outside the grammar and a value of any size but 1 to 4,096 bytes are each refused `secret_invalid` (`crates/stratum-signer/src/custody/secret_ops.rs:177-188`). A request signed before the stored one is refused `secret_stale` (`crates/stratum-controller/src/api/installations/secrets.rs:85-90`). Delete is the same shape with the signer called first and the row written second (`crates/stratum-controller/src/api/installations/secrets.rs:230-240`).

**Why it is this way.** The member's signature is checked at the signer so that the gate and the controller need only forward ciphertext (`docs/expectations/step-4f.md:259`). The recipient is signed by the signer itself under its own purpose, so a controller cannot offer a recipient of its choosing (`docs/expectations/step-4f.md:263`).

**Invariant:** the signer takes the key record's owner and origin from its own record when it checks a secret request, so a controller cannot present a different signer's request as the owner's (`crates/stratum-signer/src/custody/secret_ops.rs:153-172`).

**Tension:** the signer is asked before the controller's row is written, so a crash between the two leaves a value the store has no row for; the controller reconciles it on its next key sync with `secret.set` and `reason = reconciled` (`crates/stratum-controller/src/api/installations/secrets.rs:176-186`, `crates/stratum-store/src/secret.rs:508-516`, `crates/stratum-store/src/secret.rs:545`).

**Tension:** a controller that is compromised can destroy an installation's key, make another with an owner whose key it holds and set its own value, so a job's secret is the member's only while the controller is honest. The attestation that would close it is recorded as open work (`docs/expectations/step-4f.md:263`).

**Tension:** a delete carries no member signature at the signer; the controller verifies the member and asks the signer to delete, so a compromised controller can delete a member's secret (`docs/expectations/step-4f.md:382`).

## FLOW-13.3 Releasing a secret to one lease

```mermaid
sequenceDiagram
    participant J as Job
    participant P as Pod proxy
    participant C as Controller
    participant DB as Store
    participant SG as Signer
    J->>P: GET secrets name on the lease socket with the lease secret (crates/stratum-pod-proxy/src/handler.rs:274-285)
    P->>P: lease started in the view, name listed, else 503 or 404 (crates/stratum-pod-proxy/src/handler.rs:286-289)
    P->>C: POST release request with lease and name (crates/stratum-pod-proxy/src/handler.rs:308-328)
    C->>DB: one transaction, lease started, job running, member and key current (crates/stratum-store/src/secret.rs:381-402)
    DB->>DB: insert lease and name row, else already released (crates/stratum-store/src/secret.rs:408)
    DB->>DB: write secret.released before the signer is asked (crates/stratum-store/src/secret.rs:421)
    DB-->>C: committed
    C-->>P: 200 empty, or 404, or 409 secret_released (crates/stratum-controller/src/api/proxy.rs:241-250)
    P->>SG: app socket, pk and lease and name (crates/stratum-pod-proxy/src/handler.rs:358-361)
    SG->>SG: key enabled and a window open for this lease (crates/stratum-signer/src/custody/secret_ops.rs:322-334)
    SG->>SG: not given before on this lease, then read and mark released (crates/stratum-signer/src/custody/secret_ops.rs:335-349)
    SG-->>P: value, cleared when dropped
    P-->>J: 200 octet-stream, no-store (crates/stratum-pod-proxy/src/handler.rs:371-376)
    Note over P,J: any failure after the controller recorded the release is 503 secret_unavailable and is not retried, crates/stratum-pod-proxy/src/handler.rs:323-326
```

**What it shows.** Three parties each re-check on their own. The proxy checks what it can see: the lease is `started` and the name is in the view's list of declared names (`crates/stratum-pod-proxy/src/handler.rs:286-289`). The controller re-checks in one transaction that the lease is `started`, its job running, its installation and owner `active` in the lease's generation, its key enabled, its application not disabled and its deadline not past, and that the manifest declares the name (`crates/stratum-store/src/secret.rs:381-405`). The signer re-checks that its key is enabled and a window is open for that lease (`crates/stratum-signer/src/custody/secret_ops.rs:322-334`). The window is opened by the controller at launch (`crates/stratum-controller/src/work/launch.rs:221`), and the signer's memory of what it released is dropped when the window closes (`crates/stratum-signer/src/custody.rs:737`).

**Why it is this way.** The release record is written before the signer is asked, so the log can say a secret was released that the signer then refused and never the other way round (`docs/expectations/step-4f.md:296`). Once per lease and name is kept in the store, so it holds across a signer restart and a window that closes and opens again, and it bounds the audit log to one record per lease and name (`docs/expectations/step-4f.md:157`). The signer also marks the value released before it returns it, so a lost answer costs that lease the value (`crates/stratum-signer/src/custody/secret_ops.rs:349`). A secret is never in an environment variable, the container's configuration or the runner's create request (`docs/expectations/step-4f.md:297`).

**Invariant:** at most one `secret.released` record per lease and name, because the `(lease, name)` row is inserted with `INSERT OR IGNORE` in the same transaction and a second ask finds it (`crates/stratum-store/src/secret.rs:408-420`).

**Invariant:** the controller never sees a value; the answer to the proxy is `{}` and the value travels only from the signer's app socket to the proxy to the job (`crates/stratum-controller/src/api/proxy.rs:241`, `crates/stratum-pod-proxy/src/handler.rs:358-376`).

**Invariant:** the signer releases nothing for the node key, a disabled, halted or destroyed key, or a lease with no open window (`crates/stratum-signer/src/custody/secret_ops.rs:317-334`).

**Tension:** because the controller records the release before the signer answers, a signer that restarts or does not answer after that point leaves the lease unable to retry, and the job is told 503 `secret_unavailable`, a code the SDK does not retry (`docs/scheduled-jobs.md:187`, `crates/stratum-pod-proxy/src/handler.rs:323-326`).

**Tension:** the signer takes no attestation from the controller, so anything that can reach the signer's app socket can release a value for any lease with an open window and no audit record is written (`docs/scheduled-jobs.md:227`).

## FLOW-13.4 States of one secret

```mermaid
stateDiagram-v2
    [*] --> Unset: no row, declared in the manifest only
    Unset --> Set: member sets, signer stored then row written, crates/stratum-store/src/secret.rs:310
    Set --> Set: a later request replaces it, effective for the next lease, crates/stratum-signer/src/secrets.rs:367
    Set --> Deleted: member deletes, signer first then row, crates/stratum-store/src/secret.rs:311
    Deleted --> Unset: shown to the member as unset, crates/stratum-controller/src/api/installations/secrets.rs:46-55
    Deleted --> Set: member sets again, crates/stratum-store/src/secret.rs:310
    Set --> Missing: key sync finds the signer no longer holds it, secret.lost, crates/stratum-store/src/secret.rs:484
    Missing --> Set: member sets again or sync finds the signer holds it, crates/stratum-store/src/secret.rs:500
    Set --> Withdrawn: key destroyed, signer removes the records first, crates/stratum-signer/src/custody.rs:575
    Withdrawn --> [*]: row stays and is not marked lost, crates/stratum-store/src/secret.rs:451
```

**What it shows.** The store has three states, `set`, `missing` and `deleted` (`crates/stratum-store/src/secret.rs:34-42`), and the member sees three, `set`, `missing` and `unset`, where `deleted` and no row both read as `unset` (`crates/stratum-controller/src/api/installations/secrets.rs:46-55`). `Withdrawn` is not a state anywhere in the code; it names what withdrawal or removal does at the signer, which destroys the key and removes every record of that key before the key's own record is unlinked, and sweeps records of keys it does not hold when it starts (`crates/stratum-signer/src/custody.rs:570-580`, `crates/stratum-signer/src/custody/secret_ops.rs:59`). Reconcile looks only at installations in `pending_consent` or `active`, so the rows of an ended installation are left as they were and are not reported lost (`crates/stratum-store/src/secret.rs:451-456`). A restore onto a node whose signer holds no secrets turns every `set` row `missing` and writes one `secret.lost` each (`docs/expectations/step-4f.md:313`).

Release is not a state of the secret. It is a per-lease marker, a `(lease, name)` row in the store and a `(lease, name)` entry in the signer's memory, so a secret can be `set` and have been released to many leases (`crates/stratum-store/src/secret.rs:408`, `crates/stratum-signer/src/custody.rs:126-129`).

**Why it is this way.** Rotation is a new set with a later request, and a running job keeps what it was given (`docs/expectations/step-4f.md:305`). A required secret that is not `set` fails the job at the candidate step with `secret_missing`, from the store alone and with no signer call (`crates/stratum-controller/src/work/scheduler.rs:391-411`). Suspension and disablement disable the key so no window opens, and nothing is deleted (`docs/expectations/step-4f.md:298`).

**Invariant:** a replacement is whole-file at the signer, so an earlier record stands intact if a write fails between writing and renaming (`docs/expectations/step-4f.md:288`).

**Debt:** the store's `missing` and `unset` come from different causes and look alike to a job; both fail a required secret. The `Withdrawn` condition has no row state, so an ended installation's rows keep reading `set` in the store though the signer holds nothing (`crates/stratum-store/src/secret.rs:451-456`).

**Open:** the guide and contract describe a restore onto the same node with the `secrets` volume intact as leaving secrets live, which was not run as a backup and restore round trip (`docs/expectations/step-4f.md:313`).

## FLOW-13.5 Approving egress and consenting to it

```mermaid
sequenceDiagram
    participant A as Administrator
    participant C as Controller
    participant DB as Store
    participant M as Member client
    participant E as Egress service
    A->>C: application add with egress_approval, or POST egress with three flags (crates/stratum-controller/src/api/catalogue.rs:317)
    C->>DB: set the approval per class and write application.egress_changed (crates/stratum-store/src/application.rs:619)
    Note over C,DB: a class the manifest does not declare cannot be approved, crates/stratum-controller/src/api/catalogue.rs:182-200
    M->>C: create installation, the answer carries terms and their hash (crates/stratum-controller/src/api/installations/egress.rs:187)
    M->>M: rebuild the terms from what is printed, refuse a different hash (crates/stratum-node-cli/src/app.rs:1327)
    M->>C: consent with only the hash (crates/stratum-controller/src/api/installations.rs:901)
    C->>DB: node recomputes terms in the transaction, constant time compare (crates/stratum-store/src/installation.rs:1283)
    DB-->>M: stored set is the node's own, or 409 terms_changed (crates/stratum-store/src/installation.rs:1301)
    loop once a second
        E->>C: poll with boot id, leases held, usage counters (crates/stratum-egress/src/jobs/poller.rs:94)
        C->>DB: record usage, then build the view from rows (crates/stratum-controller/src/api/egress.rs:106)
        C-->>E: view with each lease, destinations, cap, deadline (crates/stratum-controller/src/egress.rs:339)
    end
    Note over M,C: later widening is shown to the member and enforced only after a second consent, crates/stratum-controller/src/api/installations/egress.rs:138
```

**What it shows.** What a lease may reach is the intersection of four things: the manifest's list, the administrator's approval of the class, the node's switch and the member's consent (`docs/expectations/step-4f.md:430`). The node's switch counts only when an egress service is configured, and the LAN class counts only when at least one range is written (`crates/stratum-controller/src/egress.rs:210-222`). An application that says it acts on the outside reaches nothing unless its own approval, its own switch and the member's consent to that declaration are all present (`crates/stratum-controller/src/egress.rs:308-317`). The byte cap is the smallest of the manifest's ceiling, the per-lease limit and what the owner's day leaves (`crates/stratum-controller/src/egress.rs:273-288`). The consent body carries a hash and nothing a request says is stored (`docs/expectations/step-4f.md:438`), the client refuses with exit 67 if its recomputation differs (`crates/stratum-node-cli/src/exit.rs:428`), and an approval the administrator gives later does not widen an installation consented earlier (`docs/expectations/step-4f.md:439`). A second consent replaces the stored consent with the node's own computation and is audited with the hash it replaced (`docs/expectations/step-4f.md:739`).

**Why it is this way.** The consent is bound by a hash the client computes, not by a list, so a hand-made body cannot change what is enforced (`docs/expectations/step-4f.md:437`). The controller is the policy point, so nothing here defends a member against a compromised controller, which writes the view (`docs/expectations/step-4f.md:526`).

**Invariant:** consented destinations never grow on their own. The view is `egress_in_force` of the offer and the stored consent, so widening the approval or the switch adds nothing to an installation consented earlier (`crates/stratum-controller/src/egress.rs:319-320`).

**Invariant:** the egress service that is polled is the newest boot only; a poll from a replaced boot is answered 409 and the service closes everything (`crates/stratum-controller/src/egress.rs:136-168`, `crates/stratum-egress/src/jobs/poller.rs:129-135`).

**Drift:** the doc comment of the administrator's egress route describes the approval of "the external class, on or off" while the handler reads and stores all three flags, external, LAN and actuation (`crates/stratum-controller/src/api/catalogue.rs:312-316`, `crates/stratum-controller/src/api/catalogue.rs:329-336`).

**Drift:** `docs/expectations/step-4f-zones.md` is named as the home of the LAN class, but it is the time-zone contract and says the LAN class is a separate change (`docs/expectations/step-4f-zones.md:3`); the LAN contract is in the slice 4b part of `docs/expectations/step-4f.md`.

## FLOW-13.6 Attaching a job to its egress socket, and ending it

```mermaid
sequenceDiagram
    participant C as Controller launch
    participant R as Runner
    participant E as Egress service
    participant J as Job container
    participant DB as Store
    C->>R: prepare the lease directory under the egress bridge (crates/stratum-controller/src/work/launch.rs:159)
    R->>R: mkdir 0770 and check through a descriptor (crates/stratum-runner/src/egress_dir.rs:129)
    C->>C: wait until the service reports holding the lease (crates/stratum-controller/src/work/launch.rs:531)
    E->>C: next poll lists the lease, the view names it (crates/stratum-egress/src/jobs/poller.rs:120)
    E->>E: bind the lease socket in its directory (crates/stratum-egress/src/jobs/sockets.rs:176)
    E-->>C: held list in the following poll, reported within 10 s (crates/stratum-controller/src/egress.rs:195)
    C->>R: create with egress true (crates/stratum-controller/src/work/launch.rs:360)
    R->>J: mount lease directory read-only at the job egress path, network none (crates/stratum-runner/src/service.rs:628)
    J->>E: CONNECT through the socket, judged as in NODE-14 (crates/stratum-egress/src/jobs/tunnel.rs:231)
    E->>E: external tunnel must open with a TLS hello naming the host (crates/stratum-egress/src/jobs/tunnel.rs:317)
    E-->>C: counts and refusals in each poll (crates/stratum-egress/src/jobs/registry.rs:512)
    C->>DB: lease ended, one egress.used per destination and egress.refused per reason (crates/stratum-store/src/egress.rs:531-575)
    Note over E,J: a lease that leaves the view has its tunnels closed and its socket unlinked at the next poll, and a view older than 300 s closes everything, crates/stratum-egress/src/jobs/registry.rs:494-505
```

**What it shows.** The launch of a job with a non-empty egress set waits twice. The runner makes the lease's directory first, then the controller waits for the service to say it bound its socket there, and only then is the container created with `egress: true`; with no service the lease expires without a container (`crates/stratum-controller/src/work/launch.rs:155-166`, `crates/stratum-controller/src/work/launch.rs:526-545`). The runner builds the mount source from its own bridge and the validated lease id, never from the request, and a create asking for egress on a runner with no bridge is refused 409 (`crates/stratum-runner/src/service.rs:615-628`). The container's network mode stays `none` and its profile label becomes `job/2` (`crates/stratum-runner/src/profile.rs:132-141`). The job's only way out is the socket in that directory (`crates/stratum-work-wire/src/egress.rs:40`). Every poll carries the service's cumulative counters, and the controller writes the audit records once, when the lease has ended and without any byte of content (`crates/stratum-store/src/egress.rs:531-575`).

**Why it is this way.** The runner, not the service, makes each lease's directory, so a compromised service cannot choose what a job mounts (`docs/expectations/step-4f.md:501`). The service fails closed: it holds a lease only while its poll is fresh, and a missing view refuses every `CONNECT` (`crates/stratum-egress/src/jobs/registry.rs:482-505`).

**Invariant:** the job's egress mount is read-only, in that container alone, and exists only when the create carries `egress: true` (`crates/stratum-runner/src/profile.rs:132-141`, `crates/stratum-runner/src/service.rs:615`).

**Invariant:** the first byte of a tunnel is not forwarded for an external destination until a TLS hello naming the destination host has been read, and a stale view, a kill or the deadline ends the wait (`crates/stratum-egress/src/jobs/tunnel.rs:317-340`).

**Debt:** the server-name check reads only the first message, so later bytes, including a request addressed to another site behind the same front end, are forwarded unseen (`docs/scheduled-jobs.md:349`).

**Open:** the LAN class has not run on a host (SJ170, SJ171 and SJ174), and the network half of SJ173 showed two ports on the host's own private network reachable at network level, which is the host firewall's work (`docs/evidence/step-4f/alpha19-host-run.md:47`, `docs/evidence/step-4f/alpha18-host-run.md:72`).

**Open:** the job's own egress path was proved on one rootless host for real jobs fetching a listed host (SJ117) and for a TLS handshake through the tunnel (SJ172); no firewall rule was tested (`docs/evidence/step-4f/alpha18-host-run.md:30`, `docs/evidence/step-4f/alpha19-host-run.md:42`).

## FLOW-13.7 Trust boundary: who holds what

```mermaid
flowchart TB
    subgraph outside["outside the node"]
        MEM["member client: holds the plaintext value only while it encrypts"]
        DEST["listed destinations, public or LAN"]
    end
    subgraph hostside["node host, operator has root on all of it"]
        subgraph signer["signer: identity, secrets volume, every value"]
            SV["post quantum age identity, records 0600<br/>crates/stratum-signer/src/secrets.rs:207"]
        end
        subgraph control["controller: rows, ciphertext in transit, policy"]
            CP["no route returns a value, writes the egress view<br/>crates/stratum-controller/src/egress.rs:339"]
        end
        subgraph tenantside["tenant daemon"]
            PX["pod proxy: relays one value, holds none<br/>crates/stratum-pod-proxy/src/handler.rs:274"]
            JB["job: network none, one lease dir<br/>crates/stratum-runner/src/profile.rs:102"]
        end
        subgraph route["the one route out"]
            ES["egress service: no key, no lease secret, no value<br/>crates/stratum-egress/src/jobs/mod.rs:5-12"]
        end
    end
    MEM -->|"ciphertext only"| control
    control -->|"member signed request as received"| signer
    signer -->|"value, once per lease"| PX
    PX --> JB
    JB -->|"CONNECT on the lease socket"| ES
    ES -->|"tunnel to a classified address"| DEST
    control -->|"view, polled once a second"| ES
```

**What it shows.** The value exists in the clear in four places: the member's client while it encrypts, the signer when it decrypts to check and to release, the proxy's cleared buffer for one answer, and the job's own memory (`docs/expectations/step-4f.md:297`). It never passes through the controller, the gate or the egress service. The egress service holds neither a key nor a lease secret, cannot reach the store, the signer or a lease socket, and its mounts are the egress bridge and its own socket directory (`docs/expectations/step-4f.md:462`). The controller holds only ciphertext, in transit and at rest, but it chooses which key a job is given, sets a key's owner when it makes one, and writes the view the service enforces (`docs/expectations/step-4f.md:263`, `docs/expectations/step-4f.md:526`).

**Why it is this way.** The design states what is not defended: the operator reads everything, because they hold root, the signer's volume and the job's memory (`docs/expectations/step-4f.md:261`, `docs/design/ADR.md:24`). A job that leaks its secret leaks it, and the remedy is rotation at the outside service (`docs/expectations/step-4f.md:265`). The signer's secrets use the post-quantum `age` recipient of D14 (`crates/stratum-signer/src/secrets.rs:207`).

**Invariant:** an egress-service tunnel is made only to an address that was classified for the class its destination was listed in, never to the name, and one address that does not belong refuses the whole answer (`crates/stratum-egress/src/jobs/tunnel.rs:284-291`, `crates/stratum-egress/src/jobs/tunnel.rs:129`). The full order is NODE-14.

**Tension:** a compromised controller can plant or replace a value by re-keying, can open a window for a lease of its own making, and can have secrets released to a container of any image already on the tenant daemon, since the runner checks that an image is present and not whose it is (`docs/expectations/step-4f.md:263`, `docs/expectations/step-4f.md:265`).

**Tension:** the node's own address on the LAN is not excluded from a LAN range, so a job allowed to reach the range can reach every port the node publishes there unless the operator keeps the range off it (`docs/scheduled-jobs.md:348`).
