---
id: NODE-03
title: The stratumd controller
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D02, D03, D04, D06, D08, D12]
sources:
  - ../stratum/crates/stratum-controller/src/readiness_work.rs
  - ../stratum/crates/stratum-controller/src/lib.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/listener.rs
  - ../stratum/crates/stratum-controller/src/projection.rs
  - ../stratum/crates/stratum-controller/src/configs.rs
  - ../stratum/crates/stratum-controller/src/token.rs
  - ../stratum/crates/stratum-controller/src/api/mod.rs
  - ../stratum/crates/stratum-controller/src/api/policy.rs
  - ../stratum/crates/stratum-controller/src/api/context.rs
  - ../stratum/crates/stratum-controller/src/api/admin.rs
  - ../stratum/crates/stratum-controller/src/api/public.rs
  - ../stratum/crates/stratum-controller/src/api/bootstrap.rs
  - ../stratum/crates/stratum-controller/src/api/setup.rs
  - ../stratum/crates/stratum-controller/src/api/members.rs
  - ../stratum/crates/stratum-controller/src/api/gate.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/api/tenant.rs
  - ../stratum/crates/stratum-controller/src/api/error.rs
  - ../stratum/crates/stratum-controller/src/sockets.rs
  - ../stratum/crates/stratum-controller/src/control.rs
  - ../stratum/crates/stratum-controller/src/directory.rs
  - ../stratum/crates/stratum-controller/src/pod.rs
  - ../stratum/crates/stratum-controller/src/archive.rs
  - ../stratum/crates/stratum-controller/src/backup.rs
  - ../stratum/crates/stratum-controller/src/poddata.rs
  - ../stratum/crates/stratum-controller/src/purge.rs
  - ../stratum/crates/stratum-controller/src/quota.rs
  - ../stratum/crates/stratum-controller/src/reconcile.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/crates/stratum-controller/src/signer_client.rs
  - ../stratum/crates/stratum-controller/src/keysync.rs
  - ../stratum/crates/stratum-controller/src/statelock.rs
  - ../stratum/crates/stratum-node-config/src/schema.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/01-controller-composition-and-boot.md` (ND-01) and `docs/diagrams/node/08-controller-http-surface.md` (ND-08)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-controller` is the unpublished crate behind the `stratumd` binary. It composes the libraries (signed requests and claim bodies from `stratum-node-core`, schema and preview from `stratum-node-config`, the authoritative SQLite state from `stratum-store`, and a client for the administration socket of `stratum-signer`, which alone holds the node's keys) into a loopback HTTP API, an unauthenticated setup page and five offline commands (`crates/stratum-controller/src/lib.rs:3`). The binary is a thin `clap` front end over `start`, `restore_with_pods`, `verify_restore_with_pods`, `PurgeRun`, `verify_archive` and `audit_verify` (`crates/stratum-controller/src/main.rs:67`, `crates/stratum-controller/src/lib.rs:7`). Given `--run-dir`, `--control-dir`, `--pod-upstream` and `--pod-data-dir` together, it also runs with pods: two Unix sockets, the pod admin key, the member directory the gate long-polls, a reconciler, a free-space monitor, a quota measurer, the member lifecycle routes and pod-aware backups (`crates/stratum-controller/src/main.rs:93`, `crates/stratum-controller/src/lib.rs:13`). Without them it behaves as in Step 1.

Read this topic to learn: the order `stratumd serve` boots in and why each step sits where it does, the signer and the state directory lock included (NODE-03.14); what every request passes before a handler sees it; which routes need the administrator; the order a mutating request is checked in, compared with the contract; how an applied revision becomes active; what `/readyz` reports and when; how `stratum.toml` is kept a projection rather than a source of truth; and, on a node with pods, what start-up adds, which administrator routes manage invitations and members, how the directory answers the gate, how a suspension is enforced and an archive taken (NODE-03.15 to NODE-03.18), which tasks run and in what order its locks are taken (NODE-03.19), how a pod is measured (NODE-03.20), how keys are reconciled with the signer (NODE-03.21) and what the offline commands lock (NODE-03.22).

Every handler runs on a blocking thread (`crates/stratum-controller/src/api/mod.rs:45`) and takes one mutex that guards the store and the in-memory runtime together (`crates/stratum-controller/src/server.rs:422`, `crates/stratum-controller/src/server.rs:499`). Most handlers hold it for their whole run; a backup on a node with pods, an archive and the directory's long poll release it while they wait (NODE-03.13, NODE-03.18). Two more locks sit around it, the writer lock before and the directory lock after (NODE-03.19), and a fourth, on the state directory, is held for the life of the server (NODE-03.22).

Not covered here: the bootstrap claim end to end, including the token file and the client's local checks (FLOW-01); backup building, restore and `verify-restore` (FLOW-02); the container wiring, the `--bind-private-network` flag as deployed and `/readyz` image digests (DEP-01). The store's transaction semantics and the signer's keystore are NODE-01 and NODE-02. The gate is NODE-04 and the pod server's entrypoint NODE-05. Admission end to end, the reconciler, the quiesced backup with pods and the offline restore of pod data are FLOW-03. A member's life from invitation to purge is FLOW-04, key custody behind the signer is FLOW-05 and the system as a whole is FLOW-06.

Step 3b-2's additions to the controller, the catalogue and installation routes, the proxy socket, the work engine, enforcement and the readiness fields, are drawn in NODE-09 and FLOW-07; they are released in alpha.4 and exercised on the target host.

## For the business

This is the node itself: the program the operator starts on the host. On a fresh install it comes up "unconfigured", writes a one-time token that only someone with access to the machine can read, and waits to be claimed. After that it accepts configuration changes, backup requests, invitations and member changes only when they are signed by the one administrator key that claimed it.

The node does not hold its own signing key. A separate signer process does, and the node asks it to sign backups and archives and to switch members' application keys on and off. A brand-new node will not start without the signer. An established node starts without it, reports itself degraded, and keeps trying until the signer answers; the health endpoint reports the signer's state throughout.

On a node with pods it also answers two private channels that only processes on the same host can open: one through which the gate forwards a tenant's admission requests, and one from which the gate learns who is a member. It never lets a tenant reach the administrator's API.

The administrator can suspend a member, resume them, take an encrypted archive of a suspended member's data and remove them. A suspension is reported as "enforcing" until the gate is known to have received it, or until five minutes have passed with no word from it, and then as "enforced"; an archive is refused until then. A removed member's data stays on disk until the operator runs the separate offline purge command after the grace period. The node also measures each member's pod and tells the gate when one is over its limit.

It is reachable only from the machine it runs on. It refuses requests that arrive under any other host name, that come from a web page on another site, or that are too large or too slow, before it looks at who sent them. That is what stops a malicious web page in the operator's browser, or another program on the host, from driving it. Server, restore and purge refuse to run beside one another on the same state.

The configuration file on disk is a copy for people to read. Editing it by hand changes nothing: the node rewrites it from its database at the next start and records that it did. The health endpoint tells monitoring whether the node is ready, unclaimed or degraded, and whether it is running a restored backup.

## NODE-03.1 Boot order of `stratumd serve`

> **Superseded** by NODE-03.14 at ba06669 (frozen at ac0750d).

```mermaid
flowchart TB
    A["listen override checked first,<br/>loopback unless PrivateNetwork<br/>crates/stratum-controller/src/boot.rs:149"]
    B["state directory created,<br/>store opened<br/>crates/stratum-controller/src/boot.rs:154"]
    C["node key settled against the<br/>recorded node DID<br/>crates/stratum-controller/src/boot.rs:156"]
    D["key temporaries reported,<br/>never removed<br/>crates/stratum-controller/src/boot.rs:157"]
    E["audit chain verified,<br/>failure marks degraded audit<br/>crates/stratum-controller/src/boot.rs:160"]
    F["bootstrap token ensured while unbound,<br/>removed once bound<br/>crates/stratum-controller/src/boot.rs:164"]
    G["stratum.toml reconciled from the store,<br/>failure marks degraded projection<br/>crates/stratum-controller/src/boot.rs:165"]
    H["head activated if ahead of active<br/>crates/stratum-controller/src/boot.rs:172"]
    I["running document is the head,<br/>or the seed when none<br/>crates/stratum-controller/src/boot.rs:177"]
    J["restored flag derived from the audit log<br/>crates/stratum-controller/src/boot.rs:186"]
    K["configured listen.address must be loopback<br/>crates/stratum-controller/src/boot.rs:196"]
    L["exact-name backup staging removed<br/>crates/stratum-controller/src/boot.rs:199"]
    M["listener bound only after boot succeeds<br/>crates/stratum-controller/src/server.rs:514"]
    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L --> M
```

**What it shows.** The fixed order of `boot`, run on a blocking thread before any socket is bound, so a refused start binds nothing (`crates/stratum-controller/src/server.rs:813`). Fatal steps return a `BootError`; the audit check and projection reconcile only degrade readiness.

**Why it is this way.** The override is checked before anything is touched so that a non-loopback bind creates no state directory (E1.1, `docs/expectations/step-1.md:43`). The key is settled against the DID the store records, so a missing or different keystore refuses the start and generates nothing (E1.11, `crates/stratum-controller/src/boot.rs:273`). The state directory comes from `--state-dir` because the configuration lives in the store inside it (`docs/expectations/step-1.md:117`).

**Invariant:** a store that records a node DID never gets a new key: `settle_key` takes the `load_expecting` path and returns its error without falling through to creation (`settle_key` in `crates/stratum-controller/src/boot.rs` at ac0750d).

**Invariant:** a token file never outlives a binding: once an administrator is bound, boot removes any token file instead of installing it (`crates/stratum-controller/src/token.rs:119`), and a claim that lands between the check and the install also removes it (`crates/stratum-controller/src/token.rs:154`).

**Drift (schema vs controller):** the schema describes `storage.state_dir` as the directory holding the store, keystore and token (`crates/stratum-node-config/src/schema.rs:461`), but the controller never reads it; `--state-dir` is the only source (`crates/stratum-controller/src/main.rs:72`). The contract records this as a Step 1 limit (`docs/expectations/step-1.md:117`).

**Debt:** a crashed key creation leaves a temporary that boot only warns about (`report_key_temporaries` in `crates/stratum-controller/src/boot.rs` at ac0750d); removing it is left to the operator while no controller runs (`docs/expectations/step-1.md:99`).

**Tension (backup vs boot clean-up):** boot removes any directory named exactly like a backup's staging directory (`crates/stratum-controller/src/boot.rs:461`, `crates/stratum-controller/src/boot.rs:471`) with no lock shared with a running backup, so a second `stratumd` starting on the same state while the first is mid-backup can delete the live staging directory; the exact-name, owner and directory-mode checks (`crates/stratum-controller/src/boot.rs:449`) narrow this but do not exclude it.

## NODE-03.2 What every request passes before a handler

```mermaid
flowchart TB
    AC["accept waits for one of 64 permits<br/>crates/stratum-controller/src/listener.rs:136"]
    HD{"head within 10 s of accept<br/>or of the previous response?<br/>crates/stratum-controller/src/listener.rs:180"}
    CL["connection closed"]
    HO{"exactly one Host, a 127.0.0.0/8 literal,<br/>bracketed ::1 or localhost?<br/>crates/stratum-controller/src/api/policy.rs:86"}
    OR{"Origin absent or equal to<br/>http plus the Host?<br/>crates/stratum-controller/src/api/policy.rs:91"}
    MB{"method carries a body,<br/>anything but GET or HEAD?<br/>crates/stratum-controller/src/api/policy.rs:113"}
    CT{"Content-Type application/json?<br/>crates/stratum-controller/src/api/policy.rs:114"}
    LN{"declared length within max_body?<br/>crates/stratum-controller/src/api/policy.rs:122"}
    BD{"body read within the cap<br/>and within 10 s?<br/>crates/stratum-controller/src/api/policy.rs:127"}
    RT["router and handler<br/>crates/stratum-controller/src/api/policy.rs:183"]
    SH["security headers on every response<br/>crates/stratum-controller/src/api/policy.rs:189"]
    AC --> HD
    HD -- "no" --> CL
    HD -- "yes" --> HO
    HO -- "no, 400 or 403" --> SH
    HO -- "yes" --> OR
    OR -- "no, 403" --> SH
    OR -- "yes" --> MB
    MB -- "no" --> RT
    MB -- "yes" --> CT
    CT -- "no, 415" --> SH
    CT -- "yes" --> LN
    LN -- "no, 413" --> SH
    LN -- "yes" --> BD
    BD -- "413 or 408" --> SH
    BD -- "yes" --> RT --> SH
```

**What it shows.** The listener bounds connections and head time below hyper (`crates/stratum-controller/src/listener.rs:39`, `crates/stratum-controller/src/listener.rs:44`); the policy middleware is the outermost router layer, so refusals and unknown routes carry the same `Content-Security-Policy`, `nosniff`, `no-store` and `no-referrer` headers (`crates/stratum-controller/src/api/mod.rs:187`, `crates/stratum-controller/src/api/policy.rs:150`). `Forwarded` headers are never read.

**Why it is this way.** The loopback policy is the contract's defence against DNS rebinding and hostile web pages (`docs/expectations/step-1.md:34`); the 64-connection, 10 s head and 10 s body bounds were added after the round 3 review because a slow client could hold a connection before authentication (`docs/expectations/step-1.md:109`). The body cap is the running configuration's `limits.max_body_bytes`, read once at start (`crates/stratum-controller/src/server.rs:853`), which is why that field is restart-class (`crates/stratum-node-config/src/schema.rs:569`).

**Invariant:** a duplicated `Host`, `Origin`, `Authorization` or bootstrap-token header is refused rather than resolved by picking one (`crates/stratum-controller/src/api/policy.rs:55`).

**Debt:** a `GET` or `HEAD` that carries a body skips the content-type and size checks and its body is never read (`crates/stratum-controller/src/api/policy.rs:72`, `crates/stratum-controller/src/api/policy.rs:133`); handlers ignore it, so there is no effect, but the policy does not refuse it.

## NODE-03.3 Routes and who may call them

```mermaid
flowchart TB
    subgraph OPEN["open to any loopback caller"]
        HZ["GET /healthz<br/>crates/stratum-controller/src/api/mod.rs:155"]
        RZ["GET /readyz<br/>crates/stratum-controller/src/api/mod.rs:156"]
        SP["GET /setup with setup.js and setup.css<br/>crates/stratum-controller/src/api/mod.rs:157"]
        SC["GET /api/v1/config/schema<br/>crates/stratum-controller/src/api/mod.rs:160"]
    end
    subgraph GATED["open until bound, then administrator"]
        PV["POST /api/v1/config/preview<br/>crates/stratum-controller/src/api/public.rs:161"]
        CH["POST /api/v1/bootstrap/challenge<br/>409 to the administrator once bound<br/>crates/stratum-controller/src/api/bootstrap.rs:62"]
    end
    subgraph CLAIM["signed by the claimant, plus the token"]
        CM["POST /api/v1/bootstrap/claim<br/>crates/stratum-controller/src/api/bootstrap.rs:129"]
    end
    subgraph ADMIN["signed by the bound administrator"]
        CF["GET /api/v1/config<br/>crates/stratum-controller/src/api/admin.rs:52"]
        AP["POST /api/v1/config/apply<br/>crates/stratum-controller/src/api/admin.rs:80"]
        CK["GET /api/v1/audit/checkpoint<br/>crates/stratum-controller/src/api/admin.rs:143"]
        BK["POST /api/v1/backup<br/>crates/stratum-controller/src/api/admin.rs:189"]
    end
    OPEN --> GATED --> CLAIM --> ADMIN
    NF["anything else, or a wrong method, 404<br/>crates/stratum-controller/src/api/mod.rs:185"]
```

**What it shows.** The thirteen Step 1 routes in four authorisation classes; the Step 2 administrator routes are in NODE-03.10 and the Step 3a member routes in NODE-03.15. Reads by the administrator use `authenticate_admin`; mutations use `authenticate_mutation`, which adds the stored-response lookup (`crates/stratum-controller/src/api/context.rs:154`, `crates/stratum-controller/src/api/context.rs:99`). The arrows show the order of increasing authority, not a call path.

**Why it is this way.** E1.9 leaves only `/healthz`, `/readyz`, `/setup` and the schema open after binding (`docs/expectations/step-1.md:51`); the two same-origin setup assets were added so the content security policy needs no nonce (`docs/expectations/step-1.md:115`). The setup page is unauthenticated, so it shows the schema, the node DID, the status and the head revision number but no configured value and no absolute path (`crates/stratum-controller/src/api/setup.rs:7`).

**Invariant:** after binding, preview runs only for the administrator: `preview` calls `authenticate_admin` whenever the store holds an administrator (`crates/stratum-controller/src/api/public.rs:156`, `crates/stratum-controller/src/api/public.rs:161`).

## NODE-03.4 The order a configuration apply is checked in

```mermaid
sequenceDiagram
    autonumber
    participant CL as client
    participant AP as apply<br/>crates/stratum-controller/src/api/admin.rs:77
    participant AM as authenticate_mutation<br/>crates/stratum-controller/src/api/context.rs:99
    participant ST as store<br/>crates/stratum-controller/src/api/admin.rs:103
    CL->>AP: POST apply, signed (crates/stratum-controller/src/api/admin.rs:80)
    AP->>AM: verify signature, URL, method, payload (crates/stratum-controller/src/api/context.rs:110)
    AM->>AM: authorise, require_admin, 403 otherwise (crates/stratum-controller/src/api/context.rs:112)
    AM->>AM: stored response by event ID (crates/stratum-controller/src/api/context.rs:113)
    AM-->>AP: Stored returns the exact stored bytes (crates/stratum-controller/src/api/admin.rs:81)
    AP->>AP: body node must be this node, 403 (crates/stratum-controller/src/api/admin.rs:85)
    AP->>AP: preview on the request's own base, 422 if invalid (crates/stratum-controller/src/api/admin.rs:92)
    AP->>ST: apply_config decides staleness 409 and operation ID (crates/stratum-controller/src/api/admin.rs:104)
    ST-->>AP: Fresh, or Replayed with the stored response (crates/stratum-controller/src/api/admin.rs:135)
    Note over AM: a stale event with a stored response is re-verified<br/>at its own created_at and still authorised,<br/>crates/stratum-controller/src/api/context.rs:122
```

**What it shows.** Signature, administrator, stored response, `node`, preview against the request's base, then the store as the only judge of staleness and operation-ID reuse. A repeat outside the clock window gets its stored result only if everything but freshness still verifies and the signer still passes the administrator check.

**Why it is this way.** This is the contract's order (`docs/expectations/step-1.md:149`) and its replay rule (`docs/expectations/step-1.md:153`). The administrator check now runs inside `authenticate_mutation` before the lookup (`crates/stratum-controller/src/api/context.rs:112`), so the order the round 3 review observed as reversed holds at this revision. The claim passes `no_authorisation` instead, because there is no administrator yet (`crates/stratum-controller/src/api/context.rs:180`).

**Invariant:** an unseen request outside the ±60 s window is refused with the freshness error whoever signed it (`crates/stratum-controller/src/api/context.rs:129`).

**Open:** a `base_revision` that does not exist yet is answered 409 "base revision does not exist" before any preview (`crates/stratum-controller/src/api/admin.rs:90`), although the contract says a request that is both stale and invalid gets 422 (`docs/expectations/step-1.md:149`); is a future revision "stale" in the contract's sense?

**Debt:** a backup is built and published before the store admits its operation ID, so a crash between the rename and `record_operation` leaves a complete but unrecorded backup directory, and a retry with a fresh signature builds another and discards it (`crates/stratum-controller/src/api/admin.rs:165`, `crates/stratum-controller/src/api/admin.rs:411`). Detail is in FLOW-02.

## NODE-03.5 How an applied revision becomes active

> **Superseded** by NODE-03.12 at 9137098 (frozen at d93cefc).

```mermaid
flowchart TB
    CM["store commits the new revision<br/>crates/stratum-controller/src/api/admin.rs:102"]
    RS["restored flag cleared in memory<br/>crates/stratum-controller/src/api/admin.rs:117"]
    PJ["projection written, failure<br/>marks degraded projection<br/>crates/stratum-controller/src/api/bootstrap.rs:196"]
    DF{"every field differing from the running<br/>document is live?<br/>crates/stratum-controller/src/api/admin.rs:98"}
    SA["set_active_revision, outside<br/>the commit's transaction<br/>crates/stratum-controller/src/api/admin.rs:120"]
    OK["running document replaced<br/>crates/stratum-controller/src/api/admin.rs:125"]
    DG["degraded activation<br/>crates/stratum-controller/src/api/admin.rs:128"]
    RR["restart_required true, head becomes<br/>active at next start<br/>crates/stratum-controller/src/boot.rs:162"]
    CM --> RS --> PJ --> DF
    DF -- "yes" --> SA
    DF -- "no" --> RR
    SA -- "ok" --> OK
    SA -- "error" --> DG --> RR
```

**What it shows.** Activation is decided against the running document, not the base, using the strictest apply class among differing fields (`crates/stratum-controller/src/configs.rs:35`). A non-live change is committed but left inactive until the next start, when boot activates the head.

**Why it is this way.** The contract's activation rule (`docs/expectations/step-1.md:148`): comparing with the running document means a restart-class change still pending from an earlier apply is not silently carried live by a later live-only one. The claim follows the same pattern for revision 1 (`crates/stratum-controller/src/api/bootstrap.rs:169`).

**Tension (contract vs code):** the contract at `d93cefc` said the claim "activates revision 1 at once" and listed the claim, first revision, token consumption and audit record as one commit (rule and E1.8 in `docs/expectations/step-1.md` at that revision), but activation is a separate store call after the claim's transaction (`crates/stratum-controller/src/api/bootstrap.rs:169`); if it fails the node runs on the seed with `degraded` until a restart activates the head (`crates/stratum-controller/src/boot.rs:223`). Recorded as accepted in the round 3 fix report, not moved into the transaction.

**Debt:** the `activation` degraded reason is inserted on failure (`crates/stratum-controller/src/api/admin.rs:129`, `crates/stratum-controller/src/api/bootstrap.rs:177`) but nothing removes it; only `projection` is cleared on a later success (`crates/stratum-controller/src/api/bootstrap.rs:204`), so `/readyz` stays 503 until restart even after a later activation succeeds.

## NODE-03.6 Readiness

```mermaid
stateDiagram-v2
    [*] --> unconfigured
    unconfigured --> ready
    unconfigured --> degraded
    ready --> degraded
    degraded --> ready
    degraded --> unconfigured
    note right of unconfigured
        200, no administrator bound
        crates/stratum-controller/src/api/public.rs:124
    end note
    note right of ready
        200, administrator bound
        crates/stratum-controller/src/api/public.rs:122
    end note
    note right of degraded
        503 while any reason is held, audit,
        projection, activation, control or signer,
        or the signer is unreachable,
        or the pod server reports open
        registration or another version
        crates/stratum-controller/src/api/public.rs:119
    end note
```

**What it shows.** `/readyz` checks the degraded set first, then whether an administrator is bound. It always carries the node DID and API version, the head and active revisions, the public hash only once a revision is active, and the `restored` flag (`crates/stratum-controller/src/api/public.rs:126`, `crates/stratum-controller/src/api/public.rs:140`). Step 2 adds `pod`, `null` without pods and otherwise read from the pod server's NodeInfo and the pod volume's free space before the core lock is taken (`crates/stratum-controller/src/api/public.rs:27`, `crates/stratum-controller/src/api/public.rs:67`), and `build`, the crate version and the lock-file hash supplied at build time (`crates/stratum-controller/src/api/public.rs:23`, `crates/stratum-controller/src/api/public.rs:143`). Step 3b-1 adds `signer`, whether `stratum-signer` is reachable and its boot identifier, probed before the core lock is taken; a signer that cannot be reached, or whose key reconcile is not clean or not yet run for the signer's current boot, makes the node `degraded` (`crates/stratum-controller/src/api/public.rs:73`, `crates/stratum-controller/src/api/public.rs:93`, `crates/stratum-controller/src/api/public.rs:119`). When a reconcile is due, readiness runs one, but only tries the writer lock of a node with pods and otherwise leaves it to the key sync worker, so a running backup never stalls `/readyz` (`crates/stratum-controller/src/api/public.rs:77`, `crates/stratum-controller/src/keysync.rs:77`). Image digests are covered in DEP-01.

**Why it is this way.** E1.13 fixes the three statuses and fields (`docs/expectations/step-1.md:55`). `restored` is derived from the audit log, a `node.restored` record later than the last `config.applied` (`crates/stratum-controller/src/boot.rs:505`), so it survives restarts with no extra stored state (`docs/expectations/step-1.md:147`). Leaving `degraded` needs a restart for `audit` and `activation`; `projection` and `control` clear on the next successful write (`crates/stratum-controller/src/api/bootstrap.rs:204`, `crates/stratum-controller/src/api/bootstrap.rs:217`), and `signer` clears at the next clean key reconcile, whether readiness, the backup route or the key sync worker runs it (`crates/stratum-controller/src/keysync.rs:113`). E3b.35a has `/readyz` report the signer and its boot identifier (`docs/expectations/step-3b.md:624`). E2.19 makes open registration, or a reachable pod server whose version is not the pinned one, degrade the node (`docs/expectations/step-2.md:84`, `crates/stratum-controller/src/api/public.rs:51`, `crates/stratum-controller/src/pod.rs:25`); an unreachable pod server does not, and is reported only in `pod` (`docs/expectations/step-2.md:218`).

**Drift (diagram vs code):** the diagram and the text above leave out the Step 3b-2 work services. With a runner configured, an unreachable runner, another node's runner or an unreachable proxy also makes the answer `degraded`, and both are reported in the body (`crates/stratum-controller/src/readiness_work.rs:140`, `crates/stratum-controller/src/readiness_work.rs:156`). Since this topic's verified commit that rule has changed: neither work service degrades an `unconfigured` node, because the tenant project starts after the node project and a node that reported `degraded` could not be claimed (found in the Step 3b-2 host trial, `docs/evidence/step-3/step-3b2-host-trial.md`).

**Open:** ADR D08 keeps federation egress off on a restored node until `verify-restore` passes and the operator enables it (`docs/design/ADR.md:14`); the controller reports `restored` but never reads `federation.egress_enabled` (`crates/stratum-node-config/src/schema.rs:503`), and the flag clears on any apply (`crates/stratum-controller/src/api/admin.rs:118`), not on a verified restore. Which step wires egress to it?

## NODE-03.7 `stratum.toml` as a projection

```mermaid
flowchart TB
    H{"head revision is 0?<br/>crates/stratum-controller/src/projection.rs:51"}
    N["nothing to project"]
    R["read the file, regular,<br/>at most twice the document cap<br/>crates/stratum-controller/src/projection.rs:65"]
    EQ{"bytes equal the head text?<br/>crates/stratum-controller/src/projection.rs:66"}
    W["atomic write, temp file, fsync, rename<br/>crates/stratum-controller/src/projection.rs:71"]
    AU["audit config.projection_repaired<br/>with reason and revision<br/>crates/stratum-controller/src/projection.rs:76"]
    H -- "yes" --> N
    H -- "no" --> R --> EQ
    EQ -- "yes" --> N
    EQ -- "missing, differs or unreadable" --> W --> AU
```

**What it shows.** At boot the file is compared byte for byte with the head revision's stored text and rewritten when missing, different or unreadable, with an audit record naming why. After every commit the same text is written again (`crates/stratum-controller/src/api/bootstrap.rs:202`).

**Why it is this way.** SQLite is authoritative and the file is a projection (`docs/expectations/step-1.md:30`, ADR D02 at `docs/design/ADR.md:8`); E1.5 requires a crash between commit and projection, or a hand edit, to be repaired from the store and noted.

**Invariant:** the file is never read back as state: the only read compares it with the store's text, and an unbound node with no revision ignores it entirely, so a planted file cannot reopen bootstrap (`crates/stratum-controller/src/projection.rs:51`, `crates/stratum-controller/src/lib.rs:152`).

## NODE-03.8 What the server holds in memory

> **Superseded** by NODE-03.13 at 9137098 (frozen at d93cefc).

```mermaid
classDiagram
    class AppInner {
        core Mutex of Core
        signer NodeSigner
        node_did DidNostr
        state_dir PathBuf
        max_body usize
        server.rs:133
    }
    class Core {
        store Store
        runtime Runtime
        server.rs:126
    }
    class Runtime {
        running ConfigDocument
        degraded set of reasons
        restored bool
        boot.rs:88
    }
    AppInner *-- Core
    Core *-- Runtime
    note for AppInner "every handler locks core on a blocking thread<br/>crates/stratum-controller/src/server.rs:154"
```

**What it shows.** The store and the runtime (running document, degraded reasons, restored flag) sit behind one mutex, so every request sees one consistent view; the signer and node DID sit outside it. A poisoned lock is taken over because every write is one SQLite transaction (`crates/stratum-controller/src/server.rs:496`).

**Why it is this way.** One operator on loopback makes a single serialised writer cheap, and ADR D06 already constrains the controller to one writer (`docs/design/ADR.md:12`).

**Tension (ADR D08 vs code):** ADR D08 at `d93cefc` described the backup as a "brief write pause", but the backup handler built the snapshot, encrypted the key and signed the manifest while holding the core lock (`backup` in `crates/stratum-controller/src/api/admin.rs` at that revision), so reads, `/readyz` and the setup page also wait for the whole backup.

## NODE-03.9 What start-up adds on a node with pods

```mermaid
flowchart TB
    BT["state directory lock, then boot, run first<br/>crates/stratum-controller/src/server.rs:827"]
    CD["control directory created<br/>and canonicalised<br/>crates/stratum-controller/src/server.rs:1117"]
    EX{"control directory inside the pod data<br/>or backup directory?<br/>crates/stratum-controller/src/server.rs:1122"}
    RF["start refused, ControlDirExposed<br/>crates/stratum-controller/src/server.rs:1123"]
    AK["admin key created exclusively, mode 0600,<br/>only when absent<br/>crates/stratum-controller/src/control.rs:80"]
    MK["existing key read, malformed refuses<br/>the start and is never replaced<br/>crates/stratum-controller/src/control.rs:111"]
    CO["canonical-origin written when configured<br/>crates/stratum-controller/src/server.rs:1126"]
    SK["tenant.sock and gate.sock bound<br/>crates/stratum-controller/src/server.rs:1129"]
    TL["loopback listener bound<br/>crates/stratum-controller/src/server.rs:855"]
    TS["tenant socket served, 64 connections<br/>crates/stratum-controller/src/server.rs:1032"]
    GS["gate socket served, 64 connections<br/>crates/stratum-controller/src/server.rs:1038"]
    RC["reconciler, free-space monitor and quota measurer started<br/>crates/stratum-controller/src/server.rs:1046"]
    BT --> CD --> EX
    EX -- "yes" --> RF
    EX -- "no" --> AK --> MK --> CO --> SK --> TL --> TS --> GS --> RC
```

**What it shows.** With pods, `start` runs `prepare_pods` on a blocking thread after the Step 1 boot (NODE-03.14) and before any listener is bound (`crates/stratum-controller/src/server.rs:844`): a refused control directory, an unreadable or malformed admin key, or a socket that cannot be bound stops the start with a `BootError` naming the step (`crates/stratum-controller/src/boot.rs:93`, `crates/stratum-controller/src/boot.rs:96`, `crates/stratum-controller/src/boot.rs:100`). Both sockets get their own connection limit and the same head deadline as the loopback API (`crates/stratum-controller/src/server.rs:34`).

**Why it is this way.** E2.18 requires the admin key to be created in the control directory only when absent and never to reach a backup (`docs/expectations/step-2.md:83`); refusing a control directory inside the pod data or backup directory keeps the key out of both archives. The control directory is shared read-only with the pod container (`docs/expectations/step-2.md:174`), and the canonical origin it holds is rewritten after every commit that sets one (`crates/stratum-controller/src/api/bootstrap.rs:215`).

**Invariant:** a socket never exists under its final name with a wider mode: it is bound under a temporary name, set to `0600`, then renamed into place (`crates/stratum-controller/src/sockets.rs:55`, `crates/stratum-controller/src/sockets.rs:57`).

**Invariant:** only a stale socket at a socket's name is replaced; any other file there refuses the start (`crates/stratum-controller/src/sockets.rs:47`).

**Invariant:** an existing admin key is never rewritten: exclusive creation reports `AlreadyExists` and the existing file is read instead (`crates/stratum-controller/src/control.rs:84`, `crates/stratum-controller/src/control.rs:92`).

## NODE-03.10 Invitation and member routes

```mermaid
flowchart TB
    subgraph READS["signed by the administrator, read only"]
        LI["GET /api/v1/invitations<br/>crates/stratum-controller/src/api/members.rs:275"]
        LM["GET /api/v1/members<br/>crates/stratum-controller/src/api/members.rs:343"]
    end
    subgraph INV["signed by the administrator, mutating"]
        IS["POST /api/v1/invitations<br/>crates/stratum-controller/src/api/members.rs:209"]
        DIS{"invitations_enabled?<br/>crates/stratum-controller/src/api/members.rs:220"}
        RFD["refusal recorded as the<br/>operation's result, 403<br/>crates/stratum-controller/src/api/members.rs:229"]
        TTL{"expires_in within 60 s to 30 days?<br/>crates/stratum-controller/src/api/members.rs:238"}
        ISS["store issues a 16-byte identifier<br/>crates/stratum-controller/src/api/members.rs:258"]
        RV["POST /api/v1/invitations/id/revoke<br/>crates/stratum-controller/src/api/members.rs:299"]
    end
    subgraph MEM["signed by the administrator, under the writer lock"]
        CN["POST /api/v1/members/pk/cancel<br/>crates/stratum-controller/src/api/members.rs:416"]
        RP["POST /api/v1/members/pk/repair<br/>crates/stratum-controller/src/api/members.rs:443"]
        RR{"member read again under the writer lock:<br/>cancelled or suspended meanwhile?<br/>crates/stratum-controller/src/api/members.rs:484"}
        RX["409, no pod call<br/>crates/stratum-controller/src/api/members.rs:466"]
        PV["pod admin route called again<br/>crates/stratum-controller/src/api/members.rs:485"]
        PF["failure recorded as last error,<br/>503 pod_unavailable, nothing audited<br/>crates/stratum-controller/src/api/members.rs:491"]
    end
    IS --> DIS
    DIS -- "no" --> RFD
    DIS -- "yes" --> TTL --> ISS
    RP --> RR
    RR -- "yes" --> RX
    RR -- "no" --> PV
    PV -- "error" --> PF
    READS --> INV --> MEM
```

**What it shows.** The six administrator routes Step 2 adds to the loopback API (`crates/stratum-controller/src/api/mod.rs:169`, `crates/stratum-controller/src/api/mod.rs:176`). Every mutation follows the Step 1 order, signature, administrator, stored response, `node`, then the store (`crates/stratum-controller/src/api/members.rs:2`). Cancel and repair take the writer lock after authenticating, so they wait for a provisioning call in flight and for a backup (`crates/stratum-controller/src/api/members.rs:7`). A repair refuses a member that may not be provisioned, `cancelled`, `suspended` or `removed`, before it waits (`crates/stratum-controller/src/api/members.rs:465`), and reads the member again once it holds the lock, so a cancel that committed while it waited is refused with no pod call (`crates/stratum-controller/src/api/members.rs:436`, `crates/stratum-controller/src/api/members.rs:474`, `crates/stratum-controller/src/api/members.rs:484`). A repair of a `reserved` member moves it to `provisioned` and announces the change to the gate (`crates/stratum-controller/src/api/members.rs:502`); a repaired pod is queued for measurement (`crates/stratum-controller/src/api/members.rs:506`). The Step 3a routes that suspend, resume, archive and remove are NODE-03.15 and NODE-03.18.

**Why it is this way.** E2.1 fixes the invitation routes, the expiry bounds and the refusal while invitations are disabled (`docs/expectations/step-2.md:66`); E2.6 adds cancel and E2.25 repair (`docs/expectations/step-2.md:71`, `docs/expectations/step-2.md:90`). A disabled-invitations refusal is stored as the operation's result, the Step 1 pattern for refused backups, so a retry gets the same answer.

**Open:** an invitation issued while no canonical origin is configured carries an empty `origin` (`crates/stratum-controller/src/api/members.rs:243`); the contract's response shape gives `origin` as a string with no rule for that case (`docs/expectations/step-2.md:141`), and the tenant socket answers 503 until an origin is set.

## NODE-03.11 The directory on `gate.sock`

```mermaid
sequenceDiagram
    autonumber
    participant GT as stratum-gate
    participant DH as directory<br/>crates/stratum-controller/src/api/gate.rs:201
    participant DS as Directory<br/>crates/stratum-controller/src/directory.rs:208
    GT->>DH: GET /internal/v1/directory, gate, epoch, after, drained, tainted, wait (crates/stratum-controller/src/api/gate.rs:294)
    DH->>DH: unknown, repeated or malformed parameter, 400 (crates/stratum-controller/src/api/gate.rs:94)
    DH->>DS: report recorded in the step that admits or refuses the gate (crates/stratum-controller/src/api/gate.rs:222)
    alt epoch absent or not this start's, or rev already beyond after
        DH->>DH: answer at once (crates/stratum-controller/src/api/gate.rs:228)
    else gate is current
        DH->>DS: wait for a newer rev, at most 30 s (crates/stratum-controller/src/api/gate.rs:235)
    end
    DH->>DH: members read after the revision, provisioned, active and suspended (crates/stratum-controller/src/api/gate.rs:166)
    DH-->>GT: epoch, rev, lease_secs 300, canonical origin, pod_writes, members, app_keys, limits (crates/stratum-controller/src/api/gate.rs:185)
    Note over DS: a random 16-byte epoch per start, rev from 1,<br/>bumped after each committed change,<br/>crates/stratum-controller/src/directory.rs:447
```

**What it shows.** The controller's side of the long poll. The revision is held in memory and counts every change the gate must see: a member entering or leaving a listed state, `provisioned`, `active` or `suspended`, a change of a member's `over_quota`, a pause or resume, a low-space change and any applied configuration (`crates/stratum-controller/src/directory.rs:6`, `crates/stratum-controller/src/directory.rs:618`). `pod_writes` reports a pause in preference to low space (`crates/stratum-controller/src/directory.rs:172`). A node without pods answers 404 (`crates/stratum-controller/src/api/gate.rs:206`), and every other path on the socket is 404 (`crates/stratum-controller/src/api/gate.rs:295`). The route answers `GET` only: `HEAD`, which axum would otherwise route to the `GET` handler and so record a gate report, is 405 with `Allow: GET` (`crates/stratum-controller/src/api/gate.rs:271`, `crates/stratum-controller/src/api/gate.rs:294`); other methods on the path fall through to 404 (`crates/stratum-controller/src/api/gate.rs:296`). Each member carries `over_quota`, and `app_keys` lists the enabled application keys with their owners (`crates/stratum-controller/src/api/gate.rs:173`). The node serves one gate at a time and refuses a replaced one with 409 (NODE-03.17). The gate's side is NODE-04; how a backup reads the reports is FLOW-03.

**Why it is this way.** The epoch and lease answer the design review's finding that a restarted or restored controller could never make a gate drop a stale directory (`docs/expectations/step-2.md:52`, `docs/expectations/step-2.md:205`). A gate that names another epoch has its `after` ignored, so it is answered at once with the whole directory even when the new revision is lower (`crates/stratum-controller/src/api/gate.rs:214`). The head deadline is disarmed while a request is handled, so a 30 s poll is not cut off by the 10 s head limit (`crates/stratum-controller/src/api/gate.rs:304`).

**Invariant:** members are never older than the revision they are sent with: the state is read before `answer` takes the core lock and reads the members (`crates/stratum-controller/src/api/gate.rs:227`, `crates/stratum-controller/src/api/gate.rs:159`).

**Invariant:** the socket carries no `Host` or `Origin` policy and no signature; its only gate is the `0600` socket mode (`crates/stratum-controller/src/sockets.rs:31`) and the contract's read-only mount of the run volume into the gate (`docs/expectations/step-2.md:180`).

## NODE-03.12 How an applied revision becomes active

```mermaid
flowchart TB
    CM["store commits the new revision<br/>crates/stratum-controller/src/api/admin.rs:103"]
    RS["restored flag cleared in memory<br/>crates/stratum-controller/src/api/admin.rs:118"]
    PJ["projection written, failure<br/>marks degraded projection<br/>crates/stratum-controller/src/api/bootstrap.rs:201"]
    CO["with pods, canonical-origin written,<br/>failure marks degraded control<br/>crates/stratum-controller/src/api/bootstrap.rs:215"]
    BU["with pods, directory revision bumped<br/>crates/stratum-controller/src/api/bootstrap.rs:225"]
    DF{"every field differing from the running<br/>document is live?<br/>crates/stratum-controller/src/api/admin.rs:99"}
    SA["set_active_revision, outside<br/>the commit's transaction<br/>crates/stratum-controller/src/api/admin.rs:121"]
    OK["running document replaced<br/>crates/stratum-controller/src/api/admin.rs:126"]
    DG["degraded activation<br/>crates/stratum-controller/src/api/admin.rs:129"]
    RR["restart_required true, head becomes<br/>active at next start<br/>crates/stratum-controller/src/boot.rs:223"]
    CM --> RS --> PJ --> CO --> BU --> DF
    DF -- "yes" --> SA
    DF -- "no" --> RR
    SA -- "ok" --> OK
    SA -- "error" --> DG --> RR
```

**What it shows.** Activation is decided against the running document, not the base, using the strictest apply class among differing fields (`crates/stratum-controller/src/configs.rs:35`). A non-live change is committed but left inactive until the next start, when boot activates the head. On a node with pods every commit also rewrites `canonical-origin` and bumps the directory, because the limits the gate enforces may have changed (`crates/stratum-controller/src/api/bootstrap.rs:197`).

**Why it is this way.** The contract's activation rule (`docs/expectations/step-1.md:148`): comparing with the running document means a restart-class change still pending from an earlier apply is not silently carried live by a later live-only one. The contract now states that the claim activates revision 1 straight after its commit, as a separate step, and that a failure reports `degraded` until the next start repairs it (`docs/expectations/step-1.md:50`, `docs/expectations/step-1.md:148`), which is what the claim handler does (`crates/stratum-controller/src/api/bootstrap.rs:169`). The six Step 2 settings are all live (`docs/expectations/step-2.md:176`).

**Debt:** the `activation` degraded reason is inserted on failure (`crates/stratum-controller/src/api/admin.rs:129`, `crates/stratum-controller/src/api/bootstrap.rs:177`) but nothing removes it; only `projection` and `control` are cleared on a later success (`crates/stratum-controller/src/api/bootstrap.rs:204`, `crates/stratum-controller/src/api/bootstrap.rs:217`), so `/readyz` stays 503 until restart even after a later activation succeeds.

## NODE-03.13 What the server holds in memory

```mermaid
classDiagram
    class AppInner {
        core Mutex of Core
        signer SignerBridge
        node_did DidNostr
        state_dir PathBuf
        max_body usize
        pods Option of Pods
        clock Clock
        shutdown watch Sender
        state_lock Option of StateLock
        server.rs:400
    }
    class Core {
        store Store
        runtime Runtime
        server.rs:366
    }
    class Runtime {
        running ConfigDocument
        degraded set of reasons
        restored bool
        boot.rs:105
    }
    class Pods {
        client PodClient
        directory Directory
        writer async Mutex
        backup_running AtomicBool
        reconcile Notify
        measurer Measurer
        server.rs:373
    }
    AppInner *-- Core
    Core *-- Runtime
    AppInner *-- Pods
    note for Pods "writer lock taken before the core lock,<br/>never while holding it<br/>crates/stratum-controller/src/server.rs:435"
```

**What it shows.** The store and the runtime sit behind one mutex, so every request sees one consistent view; the signer bridge, node DID, clock and, on a node with pods, the pod client, directory, writer lock and quota measurer sit outside it. The state directory's own lock is held for the life of the server (`crates/stratum-controller/src/server.rs:488`); the lock order is NODE-03.19. A poisoned lock is taken over because every write is one SQLite transaction (`crates/stratum-controller/src/server.rs:496`). The writer lock serialises the reconciler's provisioning calls, repair, cancel and a backup (`crates/stratum-controller/src/server.rs:432`).

**Why it is this way.** One operator on loopback makes a single serialised writer cheap, and ADR D06 already constrains the controller to one writer (`docs/design/ADR.md:12`). On a node with pods a backup takes the writer lock and releases the core lock while it waits for the gate and builds the archive, taking the core lock again only for the snapshot and the record (`crates/stratum-controller/src/api/admin.rs:273`, `crates/stratum-controller/src/api/admin.rs:292`, `crates/stratum-controller/src/api/admin.rs:331`, `crates/stratum-controller/src/api/admin.rs:377`), so the directory keeps answering the gate meanwhile (`crates/stratum-controller/src/api/admin.rs:184`).

**Debt:** on a node without pods the backup handler still builds the snapshot, asks the signer for the encrypted key export and has the signer sign the manifest while holding the core lock (`crates/stratum-controller/src/api/admin.rs:187`, `crates/stratum-controller/src/api/admin.rs:243`), so reads, `/readyz` and the setup page wait for the whole backup.

## NODE-03.14 Boot order of `stratumd serve`, with the signer

```mermaid
flowchart TB
    A["listen override checked first,<br/>loopback unless PrivateNetwork<br/>crates/stratum-controller/src/server.rs:925"]
    B["state directory lock taken,<br/>refused while serve, restore or purge holds it<br/>crates/stratum-controller/src/server.rs:931"]
    C["state directory created<br/>crates/stratum-controller/src/boot.rs:162"]
    D["version 1 keystore material or any other<br/>key file in it refuses the start<br/>crates/stratum-controller/src/boot.rs:166"]
    E["store opened<br/>crates/stratum-controller/src/boot.rs:186"]
    F["signer asked for its key list,<br/>store's node DID checked against it<br/>crates/stratum-controller/src/boot.rs:270"]
    G["application keys reconciled with the signer,<br/>unclean marks degraded signer<br/>crates/stratum-controller/src/boot.rs:293"]
    G2["signer unreachable: refused on a first start,<br/>otherwise serve with degraded signer<br/>crates/stratum-controller/src/boot.rs:193"]
    H["audit chain verified,<br/>failure marks degraded audit<br/>crates/stratum-controller/src/boot.rs:211"]
    I["bootstrap token ensured while unbound,<br/>removed once bound<br/>crates/stratum-controller/src/boot.rs:215"]
    J["stratum.toml reconciled from the store,<br/>failure marks degraded projection<br/>crates/stratum-controller/src/boot.rs:216"]
    K["head activated if ahead of active<br/>crates/stratum-controller/src/boot.rs:223"]
    L["running document is the head,<br/>or the seed when none<br/>crates/stratum-controller/src/boot.rs:228"]
    M["restored flag derived from the audit log<br/>crates/stratum-controller/src/boot.rs:237"]
    N["configured listen.address must be loopback<br/>crates/stratum-controller/src/boot.rs:247"]
    O["backup and archive staging removed<br/>crates/stratum-controller/src/boot.rs:250"]
    P["with pods, control directory, admin key<br/>and sockets prepared, NODE-03.9<br/>crates/stratum-controller/src/server.rs:844"]
    Q["listener bound only after boot succeeds<br/>crates/stratum-controller/src/server.rs:855"]
    R["background tasks spawned, NODE-03.19<br/>crates/stratum-controller/src/server.rs:959"]
    A --> B --> C --> D --> E --> F --> G --> G2 --> H --> I --> J --> K --> L --> M --> N --> O --> P --> Q --> R
```

**What it shows.** The fixed order of `start`: the lock and the override check, then `boot` on a blocking thread, then the pod set-up, and only then the listener, so a refused start binds nothing (`crates/stratum-controller/src/server.rs:825`, `crates/stratum-controller/src/server.rs:855`). Fatal steps return a `BootError`; the audit check, the key reconcile and the projection reconcile only degrade readiness. The node holds no key: it asks `stratum-signer` for its key list over the administration socket (`crates/stratum-controller/src/boot.rs:270`). A signer that cannot be reached refuses only a first start (`crates/stratum-controller/src/boot.rs:204`); once the store names the node, the controller serves with `signer` degraded and the key sync worker, spawned with the other background tasks, reconciles when the signer answers (`crates/stratum-controller/src/boot.rs:193`, `crates/stratum-controller/src/boot.rs:209`, `crates/stratum-controller/src/server.rs:964`). Besides the signer's own check, boot refuses any entry in `state` named like the node key or a public key, and any regular file that starts with the keystore header or cannot be read; other unknown entries are only logged (`crates/stratum-controller/src/boot.rs:170`, `crates/stratum-controller/src/boot.rs:384`, `crates/stratum-controller/src/boot.rs:389`, `crates/stratum-controller/src/boot.rs:180`). Reconciling the signer's keys with the store is NODE-03.21; key custody is FLOW-05.

**Why it is this way.** The state lock comes before anything is read or created, so a second `serve`, a `restore` or a `purge` cannot touch a directory this process is starting on (E3a.18, `docs/expectations/step-3a.md:172`). A version 1 keystore beside the store refuses the start because only the signer may hold keys (E3b.3, E3b.4, `docs/expectations/step-3b.md:586`, `docs/expectations/step-3b.md:587`). The override is checked before the directory is created so that a non-loopback bind creates no state (E1.1, `docs/expectations/step-1.md:43`).

**Invariant:** a store that records a node DID never starts under a different signer key: `settle_key` returns `NodeDidConflict` when the recorded DID differs from the one the signer reports (`crates/stratum-controller/src/boot.rs:274`, `crates/stratum-controller/src/boot.rs:275`).

**Invariant:** a token file never outlives a binding: once an administrator is bound, boot removes any token file instead of installing it (`crates/stratum-controller/src/token.rs:119`), and a claim that lands between the check and the install also removes it (`crates/stratum-controller/src/token.rs:154`).

**Invariant:** the state directory's lock is taken before boot reads or creates anything (`crates/stratum-controller/src/server.rs:826`, `crates/stratum-controller/src/server.rs:827`).

**Drift (schema vs controller):** the schema describes `storage.state_dir` as the directory holding the store, keystore and bootstrap token (`crates/stratum-node-config/src/schema.rs:461`), but the controller never reads it and the keystore is not in that directory at all: `--state-dir` is the only source and a keystore found there refuses the start (`crates/stratum-controller/src/main.rs:72`, `crates/stratum-controller/src/boot.rs:166`). The contract records the first part as a Step 1 limit (`docs/expectations/step-1.md:117`).

## NODE-03.15 Member lifecycle routes and their lock order

```mermaid
sequenceDiagram
    autonumber
    participant CL as client
    participant HD as suspend<br/>crates/stratum-controller/src/api/lifecycle.rs:93
    participant DR as Directory<br/>crates/stratum-controller/src/directory.rs:208
    participant ST as store<br/>crates/stratum-controller/src/api/lifecycle.rs:113
    participant SG as sync_owner_keys<br/>crates/stratum-controller/src/signer_client.rs:619
    CL->>HD: POST suspend, signed, with node and operation_id (crates/stratum-controller/src/api/lifecycle.rs:97)
    HD->>HD: core lock held from here to the answer (crates/stratum-controller/src/api/lifecycle.rs:96)
    HD->>HD: signature, administrator, stored response, node (crates/stratum-controller/src/api/lifecycle.rs:101)
    HD->>DR: reserve takes the directory lock and reads the next revision (crates/stratum-controller/src/api/lifecycle.rs:103)
    HD->>ST: suspend_member, one transaction, operation bound to member and body (crates/stratum-controller/src/api/lifecycle.rs:113)
    ST-->>HD: Fresh with the answer, or the stored response of a resend (crates/stratum-controller/src/api/lifecycle.rs:127)
    HD->>DR: publish_suspension announces the revision, lock still held (crates/stratum-controller/src/api/lifecycle.rs:128)
    HD->>SG: the member's keys at this generation disabled at the signer (crates/stratum-controller/src/api/lifecycle.rs:133)
    Note over SG: a failure is logged as deferred and wakes<br/>the key sync worker, crates/stratum-controller/src/api/lifecycle.rs:141
    HD-->>CL: the stored response, enforcing and the revision that lists it (crates/stratum-controller/src/api/lifecycle.rs:151)
```

**What it shows.** The shape every lifecycle `POST` shares, drawn for `suspend`; the end-to-end sequence for a member is FLOW-04. All five routes need a node with pods and answer 503 `pod_unavailable` otherwise (`crates/stratum-controller/src/api/lifecycle.rs:59`). The `POST`s follow the Step 1 order and take the core lock first, then the directory lock; the revision a change announces is read before the transaction and published after it, while the lock is held, so no other change can publish that number first (`crates/stratum-controller/src/directory.rs:495`, `crates/stratum-controller/src/directory.rs:420`). `resume` re-enables the member's keys at the signer before it publishes, so `app_keys` lists them only once confirmed (`crates/stratum-controller/src/api/lifecycle.rs:186`, `crates/stratum-controller/src/api/lifecycle.rs:196`); `remove` publishes first and then destroys the keys (`crates/stratum-controller/src/api/lifecycle.rs:243`, `crates/stratum-controller/src/api/lifecycle.rs:244`). Each passes the member operation's identifier, which the destruction records name. `GET /api/v1/members/{pk}` is never stored and builds the view, enforcement included, under the core lock (`crates/stratum-controller/src/api/lifecycle.rs:285`, `crates/stratum-controller/src/api/lifecycle.rs:294`). Archive is NODE-03.18.

**Why it is this way.** E3a.1 fixes suspend, E3a.7 resume and E3a.17 remove, each audited and published in the same step (`docs/expectations/step-3a.md:155`, `docs/expectations/step-3a.md:161`, `docs/expectations/step-3a.md:171`). The store answers each refusal with a code the wire crate defines: `suspended` 403, `archive_required` and `pod_data_present` 409 (`crates/stratum-controller/src/api/members.rs:147`, `crates/stratum-controller/src/api/error.rs:56`, `crates/stratum-controller/src/api/error.rs:62`). Repair, the reconciler and the tenant routes refuse a `suspended` or `removed` key before any pod call (E3a.19, `docs/expectations/step-3a.md:173`, `crates/stratum-controller/src/api/members.rs:465`, `crates/stratum-controller/src/api/tenant.rs:172`).

**Invariant:** a directory revision is never visible before the change it announces is committed: the reservation is taken before the store transaction and `publish` runs after it with the lock still held (`crates/stratum-controller/src/api/lifecycle.rs:103`, `crates/stratum-controller/src/api/lifecycle.rs:128`).

**Invariant:** `redeem` and `confirm` refuse a signer who is a `suspended` member before any stored response is looked up, stale resends included (`crates/stratum-controller/src/api/tenant.rs:172`, `crates/stratum-controller/src/api/tenant.rs:264`, `crates/stratum-controller/src/api/context.rs:141`).

## NODE-03.16 Enforcement of a suspension

```mermaid
stateDiagram-v2
    [*] --> enforcing: suspend published
    enforcing --> enforced: gate acknowledged or fallback
    enforced --> [*]: resume or remove
    note right of enforcing
        listed by the revision published after the commit
        crates/stratum-controller/src/directory.rs:420
    end note
    note right of enforced
        a gate polled holding that revision, or 310 s since
        the later of the start and the last answer sent,
        with no answer being built
        crates/stratum-controller/src/directory.rs:580
    end note
```

**What it shows.** `enforcement_of` answers for a `suspended` member's current suspension and for nothing else; a node without pods has no gate to admit anyone, so there a suspension is `enforced` (`crates/stratum-controller/src/api/lifecycle.rs:302`, `crates/stratum-controller/src/api/lifecycle.rs:306`). With pods, `decide` compares the highest revision a gate has reported holding with the revision that first listed the suspension, and otherwise falls back to 310 s after the later of the start and the last answer sent, only while no admitted request is still waiting for its answer (`crates/stratum-controller/src/directory.rs:580`, `crates/stratum-controller/src/directory.rs:587`). A suspension already in the store at start was listed by revision 1 (`crates/stratum-controller/src/directory.rs:570`). While a replaced gate's lease may still run, only what had been acknowledged when the first takeover happened counts (`crates/stratum-controller/src/directory.rs:266`, `crates/stratum-controller/src/directory.rs:268`).

**Why it is this way.** E3a.2 defines `enforcing` and `enforced` in these terms, with the gate's lease running from the sending of the poll (`docs/expectations/step-3a.md:156`); the 310 s is the 300 s lease plus 10 s for clocks that run at different rates (`crates/stratum-controller/src/directory.rs:114`). The answer is recorded as sent before its bytes are written, so no lease outlives the recorded time by more than the lease (`crates/stratum-controller/src/directory.rs:368`).

**Invariant:** nothing about enforcement is stored: the revision that first listed each suspension lives in a map in memory, so a restart begins every suspension at `enforcing` until the gate polls in the new epoch or the fallback passes (`crates/stratum-controller/src/directory.rs:255`, `crates/stratum-controller/src/directory.rs:570`).

**Invariant:** the fallback cannot pass while an admitted request could still be answered: admission raises `pending` and `decide` requires it to be zero (`crates/stratum-controller/src/directory.rs:548`, `crates/stratum-controller/src/directory.rs:587`).

## NODE-03.17 One gate at a time

```mermaid
flowchart TB
    V["every directory request admitted or refused<br/>and its report recorded in one step<br/>crates/stratum-controller/src/directory.rs:518"]
    RP{"boot identifier already replaced<br/>in this epoch?<br/>crates/stratum-controller/src/directory.rs:525"}
    TR{"the tracked gate?<br/>crates/stratum-controller/src/directory.rs:529"}
    BD{"fewer than 65 536 gates replaced?<br/>crates/stratum-controller/src/directory.rs:530"}
    TO["takeover: the old gate is remembered as replaced,<br/>its parked polls are woken<br/>crates/stratum-controller/src/directory.rs:539"]
    AK["applied revision recorded as acknowledged<br/>crates/stratum-controller/src/directory.rs:543"]
    AN["answer built, then recorded as sent,<br/>Replaced if a takeover came meanwhile<br/>crates/stratum-controller/src/api/gate.rs:252"]
    RF["refused with 409, report kept as not accepted<br/>crates/stratum-controller/src/api/gate.rs:264"]
    V --> RP
    RP -- "yes" --> RF
    RP -- "no" --> TR
    TR -- "no" --> BD
    BD -- "no" --> RF
    BD -- "yes" --> TO --> AK
    TR -- "yes" --> AK
    AK --> AN
    AN -- "replaced meanwhile" --> RF
```

**What it shows.** The node serves one gate, tracked by the boot identifier it sends, and the newest wins: an identifier never seen takes over at once and is answered normally, and every identifier it replaced is refused 409 for the rest of the epoch, a parked long poll included (`crates/stratum-controller/src/directory.rs:20`, `crates/stratum-controller/src/directory.rs:540`). A refused request is still recorded as a report, marked not accepted, so a backup or archive waiting for the gate to drain fails as soon as another gate reports (`crates/stratum-controller/src/directory.rs:35`, `crates/stratum-controller/src/directory.rs:664`). The set of replaced identifiers holds 65 536; beyond that a new identifier is refused instead of taking over (`crates/stratum-controller/src/directory.rs:122`, `crates/stratum-controller/src/directory.rs:298`).

**Why it is this way.** E3a.2 requires that a new boot identifier take over and the replaced one be refused, and that polls by the new gate not mark a suspension enforced until 310 s after the last answer to the replaced one (`docs/expectations/step-3a.md:156`); the floor and window that implement it are in `Gates` (`crates/stratum-controller/src/directory.rs:258`, `crates/stratum-controller/src/directory.rs:260`). The handler wakes a parked poll of the replaced gate through `GateVisit::replaced` (`crates/stratum-controller/src/api/gate.rs:237`, `crates/stratum-controller/src/directory.rs:382`).

**Invariant:** the replaced set fails closed: once it is full a new gate is refused rather than letting a replaced one back in, and only a controller restart clears it (`crates/stratum-controller/src/directory.rs:298`, `crates/stratum-controller/src/directory.rs:530`).

**Debt:** a restart forgets which gates were replaced, and a backup does not wait out a replaced gate's lease the way an archive does; the module documentation records both as limits the contract accepts, because the deployment never runs two gates at once (`crates/stratum-controller/src/directory.rs:82`, `crates/stratum-controller/src/directory.rs:85`).

## NODE-03.18 Archive of a suspended member

```mermaid
flowchart TB
    S["POST archive, signed<br/>crates/stratum-controller/src/api/mod.rs:182"]
    A["stored operation answered before any work<br/>crates/stratum-controller/src/api/lifecycle.rs:398"]
    C{"member suspended and its authorisation enforced?<br/>crates/stratum-controller/src/api/lifecycle.rs:419"}
    E{"a replaced gate's lease run out?<br/>crates/stratum-controller/src/api/lifecycle.rs:424"}
    F{"a backup recipient configured?<br/>crates/stratum-controller/src/api/lifecycle.rs:428"}
    G{"no backup or archive running?<br/>crates/stratum-controller/src/api/lifecycle.rs:440"}
    R409["409 conflict or backup_refused,<br/>nothing written<br/>crates/stratum-controller/src/api/lifecycle.rs:425"]
    H["core lock released, writer lock taken,<br/>pod writes paused<br/>crates/stratum-controller/src/api/lifecycle.rs:444"]
    I{"gate drained and untainted<br/>within 90 s?<br/>crates/stratum-controller/src/api/lifecycle.rs:447"}
    J["only this member's pod data read and hashed,<br/>manifest signed by the signer<br/>crates/stratum-controller/src/archive.rs:203"]
    K{"gate still quiet, no lease in play,<br/>just before the rename?<br/>crates/stratum-controller/src/archive.rs:210"}
    L["directory renamed into place,<br/>writes resumed<br/>crates/stratum-controller/src/archive.rs:211"]
    M{"store records it against the generation<br/>and suspension?<br/>crates/stratum-controller/src/api/lifecycle.rs:521"}
    R503["503 gate_unavailable, writes resumed<br/>crates/stratum-controller/src/api/lifecycle.rs:457"]
    D["directory discarded<br/>crates/stratum-controller/src/api/lifecycle.rs:531"]
    OK["200, manifest event is the reference<br/>crates/stratum-controller/src/api/lifecycle.rs:528"]
    S --> A --> C
    C -- "no" --> R409
    C -- "yes" --> E
    E -- "no" --> R409
    E -- "yes" --> F
    F -- "no" --> R409
    F -- "yes" --> G
    G -- "no" --> R409
    G -- "yes" --> H --> I
    I -- "no" --> R503
    I -- "yes" --> J --> K
    K -- "no" --> R503
    K -- "yes" --> L --> M
    M -- "no" --> D
    M -- "yes" --> OK
```

**What it shows.** The administrator's archive of one member, taken only after the stored response, the `suspended` and `enforced` tests, the replaced-gate hold, the recipient check and the shared running flag, in that order; the core lock is dropped before the writer lock is taken, as for a backup with pods (`crates/stratum-controller/src/api/lifecycle.rs:438`, `crates/stratum-controller/src/api/lifecycle.rs:442`). The running flag is the backup's, so a backup refuses while an archive runs and the reverse (`crates/stratum-controller/src/api/admin.rs:423`, `crates/stratum-controller/src/api/lifecycle.rs:440`). The archive reads only that member's pod data through the one definition of pod data, signs a manifest with the signer's archive-manifest purpose and writes `archive-<time>-<hex>` beside the backups (`crates/stratum-controller/src/archive.rs:179`, `crates/stratum-controller/src/poddata.rs:61`, `crates/stratum-controller/src/archive.rs:203`). `stratumd verify-archive` checks one without writing to disk (`crates/stratum-controller/src/archive.rs:308`). The end-to-end sequence is FLOW-04.

**Why it is this way.** E3a.16 requires an enforced suspension, 409 while a backup or another archive runs, a drained gate and a signed manifest (`docs/expectations/step-3a.md:170`). The gate is checked a second time immediately before the rename, so a gate that drained and then took on work, or was replaced, cannot leave an archive that misses a write (`crates/stratum-controller/src/archive.rs:209`).

**Invariant:** an archive directory the store does not record is removed: a stored response or a refusal from `record_archive` discards the directory just written (`crates/stratum-controller/src/api/lifecycle.rs:531`, `crates/stratum-controller/src/api/lifecycle.rs:536`).

**Invariant:** pod writes resume on every path out of the handler, by a guard dropped on return (`crates/stratum-controller/src/api/lifecycle.rs:445`, `crates/stratum-controller/src/api/admin.rs:441`).

**Drift (rustdoc vs code):** the handler's documentation and the crate documentation say the replaced-gate hold counts from the controller's start as well as from the last answer to a replaced gate (`crates/stratum-controller/src/api/lifecycle.rs:374`, `crates/stratum-controller/src/lib.rs:121`); `archive_hold` counts only from the last answer sent to a replaced gate and answers `None` when no gate has been replaced (`crates/stratum-controller/src/directory.rs:599`, `crates/stratum-controller/src/directory.rs:601`). A fresh start is held back by the `enforced` test, not by this check.

## NODE-03.19 Background tasks and the lock order

```mermaid
flowchart TB
    subgraph TASKS["tasks of a node with pods"]
        LP["loopback API<br/>crates/stratum-controller/src/server.rs:902"]
        TN["tenant.sock, 64 connections<br/>crates/stratum-controller/src/server.rs:1032"]
        GT["gate.sock, 64 connections<br/>crates/stratum-controller/src/server.rs:1038"]
        RC["reconciler, one pass per wake or retry<br/>crates/stratum-controller/src/server.rs:1046"]
        FS["free-space monitor<br/>crates/stratum-controller/src/server.rs:1051"]
        QM["quota measurer<br/>crates/stratum-controller/src/server.rs:1056"]
    end
    subgraph LOCKS["lock order"]
        WR["writer lock, async mutex<br/>crates/stratum-controller/src/server.rs:435"]
        CR["core lock, one mutex over store and runtime<br/>crates/stratum-controller/src/server.rs:457"]
        DL["directory lock, taken as a reservation<br/>crates/stratum-controller/src/directory.rs:495"]
    end
    TASKS --> LOCKS
    WR --> CR --> DL
```

**What it shows.** The loopback server and, with pods, five more tasks: the two socket servers, the reconciler, the free-space monitor and the quota measurer; each stops when the shutdown signal changes (`crates/stratum-controller/src/server.rs:484`, `crates/stratum-controller/src/server.rs:796`). Handlers run on blocking threads (`crates/stratum-controller/src/api/mod.rs:49`). The reconciler takes the writer lock for each provisioning call and reads the member again under it (`crates/stratum-controller/src/reconcile.rs:152`, `crates/stratum-controller/src/reconcile.rs:156`); the monitor publishes `low_space` into the directory (`crates/stratum-controller/src/reconcile.rs:269`); the measurer walks a pod holding no lock and takes the core lock only to record (`crates/stratum-controller/src/quota.rs:163`, `crates/stratum-controller/src/quota.rs:193`). `wait` stops the tasks and releases the state directory's lock last, so `restore` or `purge` can start as soon as it returns (`crates/stratum-controller/src/server.rs:769`, `crates/stratum-controller/src/server.rs:780`).

**Why it is this way.** The writer lock serialises everything that changes pod data or provisions a pod, and is always taken before the core lock, never while holding it (`crates/stratum-controller/src/server.rs:432`); a membership change takes the core lock and then the directory lock (`crates/stratum-controller/src/directory.rs:492`). Archive drops the core lock before it takes the writer lock to keep that order (`crates/stratum-controller/src/api/lifecycle.rs:438`, `crates/stratum-controller/src/api/lifecycle.rs:442`).

**Invariant:** the lock order is writer, then core, then directory: cancel and repair take the writer lock first, a lifecycle `POST` takes the core lock and then the reservation, and the quota record does the same (`crates/stratum-controller/src/api/members.rs:416`, `crates/stratum-controller/src/api/members.rs:417`, `crates/stratum-controller/src/api/lifecycle.rs:96`, `crates/stratum-controller/src/api/lifecycle.rs:103`, `crates/stratum-controller/src/quota.rs:193`, `crates/stratum-controller/src/quota.rs:200`).

## NODE-03.20 Quota measurement

```mermaid
flowchart TB
    RQ["pods requested for measuring: after provisioning,<br/>after a repair<br/>crates/stratum-controller/src/quota.rs:55"]
    LM["a round lists every provisioned, active<br/>and suspended member<br/>crates/stratum-controller/src/quota.rs:128"]
    MO["one pod: generation read, then the walk<br/>crates/stratum-controller/src/quota.rs:145"]
    WK["walk on a blocking worker, no lock held,<br/>links not followed, hard links once<br/>crates/stratum-controller/src/quota.rs:163"]
    SL["a walk over 90 s is a warning,<br/>a failed walk records nothing<br/>crates/stratum-controller/src/quota.rs:167"]
    RE["measurement recorded under the core lock<br/>and the directory reservation<br/>crates/stratum-controller/src/quota.rs:188"]
    CH{"over_quota changed?<br/>crates/stratum-controller/src/quota.rs:201"}
    PB["directory revision published<br/>crates/stratum-controller/src/quota.rs:203"]
    WT["next round 60 s after this one ended,<br/>at most 8 requested pods between pods<br/>crates/stratum-controller/src/quota.rs:104"]
    LM --> MO --> WK --> SL --> RE --> CH
    CH -- "yes" --> PB --> WT
    CH -- "no" --> WT
    RQ --> MO
```

**What it shows.** One task measures one pod at a time. A round covers every member the gate serves and the next starts 60 s after the previous one ended; a pod provisioned or repaired is measured as soon as the task is free, but at most 8 requested pods are taken between two pods of a round (`crates/stratum-controller/src/quota.rs:37`, `crates/stratum-controller/src/quota.rs:44`, `crates/stratum-controller/src/reconcile.rs:239`, `crates/stratum-controller/src/api/members.rs:506`). `pod_bytes` is the sum of regular file lengths under the member's pod data names and each result carries the generation read before the walk (`crates/stratum-controller/src/poddata.rs:387`, `crates/stratum-controller/src/quota.rs:150`). A change of `over_quota` is audited by the store and published as a directory revision under the same reservation as the commit (`crates/stratum-controller/src/quota.rs:200`, `crates/stratum-controller/src/quota.rs:203`).

**Why it is this way.** E3a.21 defines the measurement, the flag and what the gate does with it; the walk holds no store or directory lock so that a suspension made during a long walk is not held up (`docs/expectations/step-3a.md:175`, `crates/stratum-controller/src/quota.rs:3`). Requested pods are served in bounded batches so a stream of requests cannot starve a round (`crates/stratum-controller/src/quota.rs:97`, `crates/stratum-controller/src/quota.rs:106`).

**Invariant:** a walk that fails records nothing and a measurement for another generation is ignored by the store, so a failed or stale walk never clears the flag (`crates/stratum-controller/src/quota.rs:170`, `crates/stratum-controller/src/quota.rs:21`).

**Debt:** the stored `over_quota` flag is not re-derived at start: it stands until the first walk of that pod, so the directory can carry a stale flag for up to a round after a restart (`crates/stratum-controller/src/quota.rs:23`).

## NODE-03.21 The signer bridge and key reconcile

> **Superseded** by NODE-03.23 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    subgraph BOOT["at start"]
        B1["key list read, node DID settled<br/>crates/stratum-controller/src/boot.rs:236"]
        R1["keys the store does not name are destroyed<br/>crates/stratum-controller/src/signer_client.rs:262"]
        R2["store rows driven to the signer,<br/>confirmation recorded<br/>crates/stratum-controller/src/signer_client.rs:282"]
        R3["remembered lease windows reopened<br/>crates/stratum-controller/src/signer_client.rs:354"]
        R4["reconciled boot recorded when nothing is<br/>missing or damaged<br/>crates/stratum-controller/src/signer_client.rs:373"]
    end
    subgraph SERVICE["while serving"]
        P1["readyz probes the signer and reconciles<br/>on a new boot identifier<br/>crates/stratum-controller/src/api/public.rs:73"]
        P2["backup refuses until reconciled, then compares<br/>the signer's export with the store snapshot<br/>crates/stratum-controller/src/backup.rs:269"]
        P3["backup and archive manifests are signed<br/>by the signer<br/>crates/stratum-controller/src/signer_client.rs:148"]
        P4["suspend, resume and remove sync the<br/>member's keys<br/>crates/stratum-controller/src/signer_client.rs:398"]
    end
    B1 --> R1 --> R2 --> R3 --> R4
    BOOT --> SERVICE
```

**What it shows.** The controller side of the signer's administration socket: the bridge tracks the signer's boot identifier and the lease windows the controller has opened, and a signer restart, which clears windows in memory, triggers a reopen on the next call (`crates/stratum-controller/src/signer_client.rs:92`, `crates/stratum-controller/src/signer_client.rs:401`). Reconcile has three phases, orphans, store rows and windows, and records the boot as reconciled only when no key is missing and no file is damaged (`crates/stratum-controller/src/signer_client.rs:446`, `reconcile_keys` in the same file at ba06669). `/readyz` reports `signer` with reachability and boot identifier and degrades the node when the signer is unreachable or unclean (`crates/stratum-controller/src/api/public.rs:73`, `crates/stratum-controller/src/api/public.rs:119`). A backup requests the signer's encrypted export, which the signer encrypts only to its own recipients, and refuses when the exported key set differs from the snapshot's (`crates/stratum-controller/src/signer_client.rs:385`, `crates/stratum-controller/src/backup.rs:434`, `crates/stratum-controller/src/backup.rs:440`). Key custody and the signer's own routes are FLOW-05.

**Why it is this way.** E3b.2 orders key changes by revision and reopens windows after a signer restart, E3b.4 makes the signer the only holder of keys and E3b.35a has `/readyz` report the signer (`docs/expectations/step-3b.md:584`, `docs/expectations/step-3b.md:587`, `docs/expectations/step-3b.md:624`).

**Invariant:** the controller holds no private key material: every node signature, the encrypted keystore export, restore challenges and application-key operations go through the signer (`crates/stratum-controller/src/signer_client.rs:4`).

**Invariant:** a backup whose snapshot names a key set the signer does not hold, or the reverse, is refused with 409 `keys_inconsistent` and nothing is published (`crates/stratum-controller/src/backup.rs:440`, `crates/stratum-controller/src/api/admin.rs:227`).

**Debt:** signer calls run inside the locks of the request that makes them: a lifecycle `POST` calls `sync_owner_keys` while it holds the core lock and the directory reservation, and each call may wait up to the bridge's 10 s timeout, so a stalled signer holds both for that long per key (the lifecycle routes in `crates/stratum-controller/src/api/lifecycle.rs` at ba06669, `crates/stratum-controller/src/signer_client.rs:32`).

**Open:** a key disable or destroy that fails after a suspension or removal is logged as deferred, and `reconcile_keys` runs only at start, in `/readyz` when the signer's boot identifier changed or no clean reconcile has happened, and in a backup only while no clean reconcile has happened; what retries a deferred disable while the signer stays up with an unchanged boot identifier is not drawn by any code (`suspend` and `remove` in `crates/stratum-controller/src/api/lifecycle.rs` at ba06669, `readyz` in `crates/stratum-controller/src/api/public.rs` at ba06669, `crates/stratum-controller/src/api/admin.rs:218`).

**Open:** the directory lists `app_keys`, but no route of the loopback API or the tenant socket creates an application key in this release; only the `ServerHandle` fixture helpers do (`crates/stratum-controller/src/api/gate.rs:173`, `crates/stratum-controller/src/server.rs:626`).

## NODE-03.22 Offline commands and the state directory lock

```mermaid
flowchart TB
    SV["stratumd serve<br/>crates/stratum-controller/src/server.rs:826"]
    RS["stratumd restore<br/>crates/stratum-controller/src/restore.rs:728"]
    PG["stratumd purge<br/>crates/stratum-controller/src/purge.rs:167"]
    LK["exclusive non-blocking flock on a file<br/>beside the state directory<br/>crates/stratum-controller/src/statelock.rs:106"]
    HL["refused: another serve, restore or purge holds it<br/>crates/stratum-controller/src/statelock.rs:110"]
    P1["begin_purge: removed or cancelled, grace passed,<br/>clock not behind the audit log<br/>crates/stratum-controller/src/purge.rs:173"]
    P2["basis printed before anything is deleted<br/>crates/stratum-controller/src/main.rs:401"]
    P3["pod data deleted by descriptor,<br/>no link followed, no mount crossed<br/>crates/stratum-controller/src/purge.rs:237"]
    P4["purge.done recorded<br/>crates/stratum-controller/src/purge.rs:250"]
    SV --> LK
    RS --> LK
    PG --> LK
    LK -- "held" --> HL
    LK -- "taken, purge" --> P1 --> P2 --> P3 --> P4
```

**What it shows.** `serve`, `restore` and `purge` each take the same exclusive lock on `<parent>/.<state directory name>.lock`, beside the directory rather than inside it, and refuse while another holds it (`crates/stratum-controller/src/statelock.rs:81`, `crates/stratum-controller/src/statelock.rs:97`). `purge` is offline and resumable: it prints what it rests on, records `purge.begun`, deletes exactly that key's pod data and records `purge.done`; a run killed between steps finishes when run again (`crates/stratum-controller/src/purge.rs:161`, `crates/stratum-controller/src/purge.rs:212`). `restore` decrypts the signer's export in memory, compares the key set with the store and installs the version 2 keystore into an empty keys directory, rolling it back if the install fails (`crates/stratum-controller/src/restore.rs:755`, `crates/stratum-controller/src/restore.rs:782`, `crates/stratum-controller/src/restore.rs:830`, `crates/stratum-controller/src/restore.rs:859`). `verify-restore` has the signer sign a fresh challenge and compares the signer's key list with the store (`crates/stratum-controller/src/restore.rs:1292`, `crates/stratum-controller/src/restore.rs:1390`); `verify-archive` takes no lock and writes nothing (`crates/stratum-controller/src/archive.rs:308`); `audit verify` reads the chain (`crates/stratum-controller/src/restore.rs:1475`). Backup, restore and verify-restore end to end are FLOW-02.

**Why it is this way.** E3a.18 requires purge to refuse while `serve` or `restore` holds the state lock and to delete nothing of any other key (`docs/expectations/step-3a.md:172`). The lock file sits beside the directory because restore needs the directory absent or empty and renames a staged directory onto it (`crates/stratum-controller/src/statelock.rs:7`).

**Invariant:** every spelling of one state directory takes the same lock: an existing directory is resolved in full, a missing one is named in its resolved parent, and a dangling link is refused (`crates/stratum-controller/src/statelock.rs:60`, `crates/stratum-controller/src/statelock.rs:69`).

**Invariant:** purge never crosses a mount point and never follows a link: where the kernel reports no mount ID it refuses with nothing deleted (`crates/stratum-controller/src/poddata.rs:578`, `crates/stratum-controller/src/poddata.rs:561`).

**Drift (rustdoc vs code):** the crate documentation describes the binary as a front end with "a setup page and three offline commands" (`crates/stratum-controller/src/lib.rs:6`), but `stratumd` has five offline commands, `restore`, `verify-restore`, `purge`, `verify-archive` and `audit verify` (`crates/stratum-controller/src/main.rs:124`, `crates/stratum-controller/src/main.rs:158`, `crates/stratum-controller/src/main.rs:180`, `crates/stratum-controller/src/main.rs:193`, `crates/stratum-controller/src/main.rs:208`).

**Debt:** the lock excludes another `serve`, `restore` or `purge` but not the signer, the gate or the pod server, which `restore` and `purge` are documented to run without (`crates/stratum-controller/src/restore.rs:691`, `crates/stratum-controller/src/restore.rs:728`, `crates/stratum-controller/src/main.rs:39`).

## NODE-03.23 The signer bridge, key reconcile and the key sync worker

> **Superseded** by FLOW-07.3 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph BOOT["at start"]
        B1["key list read, node DID settled<br/>crates/stratum-controller/src/boot.rs:270"]
        B2["signer unreachable and the store names the node:<br/>bridge with no boot, signer degraded<br/>crates/stratum-controller/src/boot.rs:193"]
        R1["keys the store does not name are destroyed<br/>crates/stratum-controller/src/signer_client.rs:464"]
        R2["store rows driven to the signer,<br/>checked answer recorded<br/>crates/stratum-controller/src/signer_client.rs:488"]
        R3["remembered windows reopened,<br/>all on the first pass for a boot<br/>crates/stratum-controller/src/signer_client.rs:567"]
        R4["reconciled for this boot only when nothing is<br/>missing or damaged and no other boot was seen<br/>crates/stratum-controller/src/signer_client.rs:590"]
    end
    subgraph SERVICE["while serving"]
        P1["readyz reconciles while not reconciled for the<br/>current boot or a key is unsettled, writer lock tried only<br/>crates/stratum-controller/src/api/public.rs:77"]
        P5["key sync worker, woken by a new boot or a deferred<br/>change, retries with a wait doubling to 30 s<br/>crates/stratum-controller/src/keysync.rs:155"]
        P2["backup refuses until reconciled, then compares<br/>the signer's export with the store snapshot<br/>crates/stratum-controller/src/backup.rs:385"]
        P3["backup and archive manifests are signed<br/>by the signer<br/>crates/stratum-controller/src/signer_client.rs:365"]
        P4["suspend, resume and remove sync the<br/>member's keys, a failure wakes the worker<br/>crates/stratum-controller/src/signer_client.rs:619"]
    end
    B1 --> R1 --> R2 --> R3 --> R4
    B2 -.-> P5
    BOOT --> SERVICE
    P4 -.-> P5
    P1 -.-> P5
```

**What it shows.** The controller side of the signer's administration socket. The bridge tracks the boot identifier of the signer's last answer, the boot it last reconciled clean, and the lease windows the controller has opened (`crates/stratum-controller/src/signer_client.rs:92`). Every answer that carries a boot goes through one check, and a new boot un-reconciles the bridge and wakes the key sync worker (`crates/stratum-controller/src/signer_client.rs:243`, `crates/stratum-controller/src/signer_client.rs:346`). The worker runs while the bridge is not reconciled for the current boot or any key is not settled, probes the signer before taking any lock, then takes the writer lock of a node with pods and the core lock, in that order (`crates/stratum-controller/src/keysync.rs:46`, `crates/stratum-controller/src/keysync.rs:69`, `crates/stratum-controller/src/keysync.rs:75`, `crates/stratum-controller/src/keysync.rs:85`). Each pass records the outcome in the readiness `degraded` set and announces a new directory revision when the `app_keys` list changed (`crates/stratum-controller/src/keysync.rs:99`, `crates/stratum-controller/src/keysync.rs:89`). `/readyz` reports `signer` with reachability and boot identifier and degrades the node when the signer is unreachable or not reconciled clean (`crates/stratum-controller/src/api/public.rs:73`, `crates/stratum-controller/src/api/public.rs:119`). A backup requests the signer's encrypted export, which the signer encrypts only to its own recipients, and refuses when the exported key set differs from the snapshot's (`crates/stratum-controller/src/signer_client.rs:385`, `crates/stratum-controller/src/backup.rs:434`, `crates/stratum-controller/src/backup.rs:440`). Key custody and the signer's own routes are FLOW-05.

**Why it is this way.** E3b.2 orders key changes by revision and reopens windows after a signer restart, E3b.4 makes the signer the only holder of keys and E3b.35a has `/readyz` report the signer (`docs/expectations/step-3b.md:584`, `docs/expectations/step-3b.md:587`, `docs/expectations/step-3b.md:624`). The contract has the controller retry the signer until a disable is confirmed (`docs/expectations/step-3b.md:181`); the worker and the start with the signer down came with the 3b-1 code review (`crates/stratum-controller/src/keysync.rs:1`).

**Invariant:** the controller holds no private key material: every node signature, the encrypted keystore export, restore challenges and application-key operations go through the signer (`crates/stratum-controller/src/signer_client.rs:4`).

**Invariant:** a backup whose snapshot names a key set the signer does not hold, or the reverse, is refused with 409 `keys_inconsistent` and nothing is published (`crates/stratum-controller/src/backup.rs:440`, `crates/stratum-controller/src/api/admin.rs:227`).

**Debt:** signer calls run inside the locks of the request that makes them: a lifecycle `POST` calls `sync_owner_keys` while it holds the core lock, and `resume` also the directory reservation since it syncs before it publishes; each call may wait up to the bridge's 10 s timeout, so a stalled signer holds them for that long per key (`crates/stratum-controller/src/api/lifecycle.rs:133`, `crates/stratum-controller/src/api/lifecycle.rs:186`, `crates/stratum-controller/src/signer_client.rs:32`). The worker's pass holds the writer and core locks across its signer calls in the same way (`crates/stratum-controller/src/keysync.rs:85`).

**Open:** the directory lists `app_keys`, but no route of the loopback API or the tenant socket creates an application key in this release; only the `ServerHandle` fixture helpers do (`crates/stratum-controller/src/api/gate.rs:173`, `crates/stratum-controller/src/server.rs:626`).
