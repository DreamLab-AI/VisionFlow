---
id: NODE-01
title: The store, one SQLite file holding every durable fact
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md, ../stratum/docs/design/DDD.md]
adrs: [D03, D04, D06, D08, D13]
sources:
  - ../stratum/crates/stratum-store/src/lib.rs
  - ../stratum/crates/stratum-store/src/store.rs
  - ../stratum/crates/stratum-controller/src/api/context.rs
  - ../stratum/crates/stratum-store/src/mutation.rs
  - ../stratum/crates/stratum-store/src/audit.rs
  - ../stratum/crates/stratum-store/src/schema.rs
  - ../stratum/crates/stratum-store/src/snapshot.rs
  - ../stratum/crates/stratum-store/src/membership.rs
  - ../stratum/crates/stratum-store/src/lifecycle.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/crates/stratum-store/src/application.rs
  - ../stratum/crates/stratum-store/src/installation.rs
  - ../stratum/crates/stratum-store/src/job.rs
  - ../stratum/crates/stratum-store/src/lease.rs
  - ../stratum/crates/stratum-store/src/error.rs
  - ../stratum/crates/stratum-node-core/src/admission.rs
  - ../stratum/crates/stratum-controller/src/api/bootstrap.rs
  - ../stratum/crates/stratum-controller/src/api/admin.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/evidence/step-3/review-fixes-store.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/04-durable-state.md` (ND-04)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-store` is the node's authority. The contract fixes that SQLite is authoritative and `stratum.toml` on disk is only a projection (`docs/expectations/step-1.md:30`), so everything the node must remember across a restart lives in one file: the node DID, the hash of the bootstrap token, outstanding challenges, the administrator binding, every config revision as exact text, the active-revision marker, the replay table and the hash-chained audit log (`crates/stratum-store/src/lib.rs:12`). Invitations and members arrived with schema 2, and schema 3 gave them generations, suspension, removal, purge progress and the quota flag (`crates/stratum-store/src/lib.rs:23`, `crates/stratum-store/src/lib.rs:24`). Schema 4 adds the tables Step 3b needs (`crates/stratum-store/src/schema.rs:38`). Step 3b-1 gave the application key its operations; Step 3b-2, released in alpha.4 and exercised on the target host, adds applications, installations with their grant rows, jobs and leases, with no schema change (`crates/stratum-store/src/application.rs:279`, `crates/stratum-store/src/installation.rs:652`, `crates/stratum-store/src/job.rs:559`, `crates/stratum-store/src/lease.rs:580`); NODE-01.21 and NODE-01.22 draw them. At the revision drawn here the workspace slot table has no operation (`crates/stratum-store/src/lib.rs:25`).

The crate is deliberately dumb about the outside world. It has no clock, no network, no key and no signature verification; the controller verifies a signed request with `stratum-node-core` and hands the verified facts in as a `Mutation` (`crates/stratum-store/src/lib.rs:3`, `crates/stratum-store/src/mutation.rs:34`). Config text is opaque here: the caller validates it first (`crates/stratum-store/src/lib.rs:8`). The same holds for the member lifecycle: whether pod data is on disk, the time, the grace and the quota decision are parameters, never read by the store (`crates/stratum-store/src/lib.rs:50`).

Read this topic to learn what each table holds and why most of the early ones are single-row, the fixed order inside every request-driven transaction, how the replay table tells a retry from a conflict and what an operation ID is bound to, how the audit chain is built and what it can and cannot detect, how a snapshot is published, what an open refuses and how a file at schema 1, 2 or 3 is migrated to schema 4, how a redemption commits in one transaction, which member transitions the store allows, how suspend, resume, archive and remove each commit, how purge and the quota measurement are bracketed, and how an application key record changes state and when it is listed. It does not cover how the controller maps store errors to HTTP (NODE-03), how backup and restore use snapshots end to end (FLOW-02, and FLOW-03 for nodes with pods), admission across the client, gate and controller (FLOW-03), the member lifecycle from request to enforcement (FLOW-04), key custody behind the signer (FLOW-05) or the Step 3 system as a whole (FLOW-06).

## For the business

Everything the node knows about who owns it, who has joined and how it is configured sits in one database file on the node's disk. That makes a backup a single consistent copy rather than a collection of files that might disagree, and it means a hand-edited configuration file can never quietly change what the node does.

The file also keeps a tamper-evident log of every change. Anyone who edits, deletes or reorders an entry is caught. Someone with full control of the disk can still rewrite the whole log from scratch; the protection against that is a checkpoint the owner keeps elsewhere, which the backup carries and the client prints on request. Requests that are retried after a lost response get the original answer back instead of doing the work twice.

The same file records who has been invited and who is a member, and what happened to each membership. A redemption either happens completely, using the invitation, taking a place and creating the membership, or not at all, so two people racing for the last place cannot both get it. An administrator can suspend a member, resume them, remove them and, after a waiting period, have their data deleted; each step is one all-or-nothing change with a record in the log, and a person who comes back later is a new membership that cannot inherit the old one's invitations or retried requests. A suspended member still holds their place; a removed one does not.

From the fourth version of the file the node also records the application keys it will use for installed applications: whether each is switched on, why it is switched off, and which keys the front door may list. An older node's database is upgraded in place the first time the new version opens it, in one step that either finishes or leaves the file as it was. The file also contains empty tables for applications, installations, grants, jobs, leases and workspaces that later work will fill; nothing writes to them yet.

## NODE-01.1 What the file holds

> **Superseded** by NODE-01.9 at 9137098 (frozen at d93cefc).

```mermaid
flowchart TB
    subgraph ID["identity and bootstrap"]
        NI["node_identity, one row<br/>the node DID, recorded once<br/>crates/stratum-store/src/schema.rs:46"]
        BT["bootstrap_token, one row<br/>SHA-256 of the token, never the token<br/>crates/stratum-store/src/schema.rs:52"]
        CH["challenge<br/>exact claim body bytes and initial config text<br/>crates/stratum-store/src/schema.rs:79"]
        AD["administrator, one row<br/>bound DID and its first revision<br/>crates/stratum-store/src/schema.rs:72"]
    end
    subgraph CF["configuration"]
        CR["config_revision from 1<br/>exact TOML text with SHA-256<br/>crates/stratum-store/src/schema.rs:58"]
        CS["config_state, one row<br/>active revision marker<br/>crates/stratum-store/src/schema.rs:67"]
    end
    subgraph RP["replay"]
        RQ["request<br/>event ID, unique operation ID,<br/>signer, body digest, action, stored response<br/>crates/stratum-store/src/schema.rs:88"]
    end
    subgraph AU["audit"]
        AL["audit<br/>exact record bytes, prev hash, hash<br/>crates/stratum-store/src/schema.rs:99"]
        MT["meta<br/>schema and audit encoding versions<br/>crates/stratum-store/src/schema.rs:41"]
    end
    ID --> CF --> RP --> AU
    AD -. "revision references" .-> CR
    CS -. "active revision references" .-> CR
```

**What it shows.** Nine strict tables. Four are constrained to a single row with `CHECK (id = 1)`, which turns "at most one node DID, one token, one administrator, one active marker" into schema facts rather than code paths. The head revision is not stored: it is the highest `config_revision` row (`crates/stratum-store/src/store.rs:1160`).

**Why it is this way.** The contract makes the store authoritative for config revisions, the administrator binding, challenges, replay and audit (`docs/expectations/step-1.md:30`). ADR D06 puts every transactional fact in one local SQLite database (`docs/design/ADR.md:12`).

**Invariant:** a second administrator binding is impossible at the schema level: the `administrator` table admits only the row with `id = 1` (`crates/stratum-store/src/schema.rs:105`).

**Drift (contract vs code):** the contract's scope row at `d93cefc` named "replay and operation tables" (`docs/expectations/step-1.md` at that revision); the code keeps one `request` table, where the operation ID is a unique column beside the event ID (`crates/stratum-store/src/schema.rs:122`).

## NODE-01.2 The fixed order inside one claim transaction

> **Superseded** by NODE-01.10 at 9137098 (frozen at d93cefc).

```mermaid
sequenceDiagram
    autonumber
    participant CT as controller claim handler<br/>crates/stratum-controller/src/api/bootstrap.rs:150
    participant ST as Store claim<br/>crates/stratum-store/src/store.rs:592
    participant MU as replay check<br/>crates/stratum-store/src/mutation.rs:222
    participant AU as audit append<br/>crates/stratum-store/src/audit.rs:400
    CT->>ST: verified mutation, claim body bytes, token
    ST->>ST: BEGIN IMMEDIATE (crates/stratum-store/src/store.rs:602)
    ST->>MU: seen event ID or retried operation ID?
    MU-->>ST: Replayed returns the stored response (crates/stratum-store/src/store.rs:603)
    ST->>ST: no administrator bound (crates/stratum-store/src/store.rs:609)
    ST->>ST: token digest matches in constant time (crates/stratum-store/src/store.rs:615)
    ST->>ST: challenge exists, unexpired, byte-identical body (crates/stratum-store/src/store.rs:622)
    ST->>ST: signer is the claimant, node and base match (crates/stratum-store/src/store.rs:626)
    ST->>ST: insert revision from the stored config text (crates/stratum-store/src/store.rs:647)
    ST->>ST: bind administrator, delete token and challenges (crates/stratum-store/src/store.rs:664)
    ST->>AU: bootstrap.administrator_bound (crates/stratum-store/src/store.rs:671)
    ST->>MU: record response against the event ID (crates/stratum-store/src/store.rs:685)
    ST->>ST: COMMIT (crates/stratum-store/src/store.rs:686)
    ST-->>CT: Fresh receipt and response
    CT->>ST: set_active_revision in a second transaction (crates/stratum-controller/src/api/bootstrap.rs:169)
```

**What it shows.** Every request-driven write runs the same three phases inside one immediate transaction: replay check, its own checks, then its writes plus the audit record plus the stored response. A failure anywhere rolls back all of it, including a failed audit or response insert. Activation of the first revision is a separate call made after the commit.

**Why it is this way.** E1.8 requires the claim, the first revision, token consumption and the audit record to commit together (`docs/expectations/step-1.md:50`), and the wire rules require a resend to be matched by event ID before any token, freshness or already-bound check (`docs/expectations/step-1.md:153`). Nothing committed comes from an unsigned parameter: the administrator and the config text are read back from the stored challenge (`crates/stratum-store/src/store.rs:695`, `crates/stratum-store/src/store.rs:701`).

**Invariant:** a repeat of a committed claim executes nothing and returns the stored bytes, because the replay check precedes every other check in the same transaction (`crates/stratum-store/src/store.rs:654`).

**Tension (contract vs store API):** the contract at `d93cefc` said the claim activates revision 1 at once (its activation rule in `docs/expectations/step-1.md` at that revision), but activation is not part of the claim transaction: the controller calls `set_active_revision` afterwards (`crates/stratum-controller/src/api/bootstrap.rs:169`), so a crash between the two leaves a bound node with no active revision until the next boot activates the head (`crates/stratum-controller/src/boot.rs:223`).

## NODE-01.3 Retry or conflict: the replay decision

```mermaid
flowchart TB
    S["mutation arrives inside the write transaction<br/>crates/stratum-store/src/mutation.rs:291"]
    E{"event ID already in request?<br/>crates/stratum-store/src/mutation.rs:296"}
    O{"operation ID present?<br/>crates/stratum-store/src/mutation.rs:328"}
    P{"operation ID already in request?<br/>crates/stratum-store/src/mutation.rs:346"}
    M{"same signer, same fingerprint,<br/>same action?<br/>crates/stratum-store/src/mutation.rs:355"}
    R1["Replayed, stored response<br/>crates/stratum-store/src/mutation.rs:297"]
    R2["record the retry's event ID against<br/>the same response, then Replayed<br/>crates/stratum-store/src/mutation.rs:301"]
    C["Conflict, the caller answers 409<br/>crates/stratum-store/src/mutation.rs:356"]
    F["Fresh, run the operation's own checks<br/>crates/stratum-store/src/mutation.rs:304"]
    S --> E
    E -- "yes" --> R1
    E -- "no" --> O
    O -- "no" --> F
    O -- "yes" --> P
    P -- "no" --> F
    P -- "yes" --> M
    M -- "yes" --> R2
    M -- "no" --> C
```

**What it shows.** An event ID seen before always replays. An operation ID seen before replays only for a re-signed retry of the same request by the same signer to the same action; any other reuse is a conflict. A missing body digest on either side never counts as a match (`crates/stratum-store/src/mutation.rs:350`, `crates/stratum-store/src/mutation.rs:352`). The fingerprint compared is the body digest, except where the target is named in the path rather than the body (`crates/stratum-store/src/mutation.rs:285`, `crates/stratum-store/src/mutation.rs:163`). An invitation revoke binds the invitation under one domain tag (`crates/stratum-store/src/membership.rs:578`, `crates/stratum-store/src/mutation.rs:55`). An invitation issue and every member operation (cancel, repair, suspend, resume, archive, remove) bind the member DID and its generation under a second tag, so one operation ID reused against another member, or against a later membership of the same key, is a conflict (`crates/stratum-store/src/mutation.rs:150`, `crates/stratum-store/src/membership.rs:497`, `crates/stratum-store/src/lifecycle.rs:387`). `peek` is the same lookup without the write, so a route can answer a resend before it repeats disruptive work (`crates/stratum-store/src/mutation.rs:310`, `crates/stratum-store/src/lifecycle.rs:419`).

**Why it is this way.** The round 2 contract change made an operation ID belong to one action, so reusing it for a different outcome is a 409 (`docs/expectations/step-1.md:121`); Step 2 extends that to an operation ID reused against a different invitation or member (`docs/expectations/step-2.md:222`), and Step 3a to the action, the generation and the body (`docs/expectations/step-3a.md:203`). Refused requests are not stored (`docs/expectations/step-1.md:103`, `crates/stratum-store/src/lib.rs:99`): only a commit writes a `request` row.

**Invariant:** the replay check cannot be separated from the write it guards, because every mutating method takes the `Mutation` and runs the check in its own transaction (`crates/stratum-store/src/mutation.rs:12`, `crates/stratum-store/src/store.rs:968`).

**Invariant:** an operation recorded under the version 1 target tag, before generations existed, never matches one fingerprinted under the member tag, so retrying it after the upgrade is a conflict and not a replay (`crates/stratum-store/src/mutation.rs:62`, `crates/stratum-store/src/mutation.rs:355`).

**Debt:** inside the store, `record_operation` and `apply_config` look up the stored response before they check the administrator (`crates/stratum-store/src/store.rs:968`, `crates/stratum-store/src/store.rs:972`, `crates/stratum-store/src/store.rs:794`, `crates/stratum-store/src/store.rs:800`), and so does every administrator operation on a member (`crates/stratum-store/src/lifecycle.rs:459`, `crates/stratum-store/src/lifecycle.rs:466`). That is the reverse of the contract's order (`docs/expectations/step-1.md:149`). The route order still holds, because the controller authorises before its own lookup and before it calls the store (`crates/stratum-controller/src/api/context.rs:112`, `crates/stratum-controller/src/api/context.rs:113`). The store's inner order therefore only matters to a caller that skips the controller. An event ID commits to its signer, so even then no other key can reach a stored response.

**Invariant:** the replay table is never pruned, including on restore, so a request recorded before a backup still replays after it (`crates/stratum-store/src/lib.rs:21`, `crates/stratum-store/src/store.rs:587`).

## NODE-01.4 The audit chain and what verification checks

```mermaid
flowchart TB
    subgraph APPEND["append, inside the caller's transaction"]
        T["read the tail, next sequence and prev hash<br/>genesis gets 32 zero bytes<br/>crates/stratum-store/src/audit.rs:584"]
        N["node DID from node_identity,<br/>null for genesis<br/>crates/stratum-store/src/audit.rs:595"]
        B["compact JSON in fixed field order<br/>v, seq, time, node, actor, action, detail<br/>crates/stratum-store/src/audit.rs:600"]
        H["hash = SHA-256 of domain, prev, record bytes<br/>crates/stratum-store/src/audit.rs:567"]
        I["store exact bytes, prev hash, hash<br/>crates/stratum-store/src/audit.rs:611"]
    end
    subgraph VERIFY["verify, walk from sequence 0"]
        V1["contiguous sequence<br/>crates/stratum-store/src/audit.rs:732"]
        V2["stored prev equals running prev<br/>crates/stratum-store/src/audit.rs:738"]
        V3["recomputed hash equals stored hash<br/>crates/stratum-store/src/audit.rs:742"]
        V4["record decodes with its own seq,<br/>chain rules hold<br/>crates/stratum-store/src/audit.rs:746"]
        V5["against a checkpoint: the record at that<br/>sequence must carry that hash<br/>crates/stratum-store/src/audit.rs:663"]
    end
    T --> N --> B --> H --> I
    V1 --> V2 --> V3 --> V4 --> V5
    I -. "re-read and re-hashed" .-> V1
```

**What it shows.** Each record is stored as the exact bytes that were hashed, so verification recomputes rather than re-encodes. Verification detects an edited, removed, inserted or reordered record; checking against a kept checkpoint adds detection of truncation and of a divergent rewrite of the prefix. A membership record the store wrote names its generation in its detail; `AuditRecord::generation` returns that value, returns 1 for a membership record written before schema 3 that carries none, and `None` for any other record (`crates/stratum-store/src/audit.rs:406`, `crates/stratum-store/src/audit.rs:410`, `crates/stratum-store/src/audit.rs:412`).

**Why it is this way.** The contract fixes the construction `SHA-256("stratum.audit.v1" ‖ prev_hash ‖ record_bytes)`, the genesis record and the checkpoint defence (`docs/expectations/step-1.md:35`); the domain constant is `crates/stratum-store/src/audit.rs:21`. ADR D13 adopts Agentbox's hash-chained audit log here (`docs/design/ADR.md:30`). Step 3a keeps earlier records byte for byte and reads them as generation 1 (`docs/expectations/step-3a.md:102`).

**Invariant:** the node DID enters the chain only through a single well-formed `node.did_recorded` record by `system` whose detail holds exactly that DID, and every later record must carry the same DID (`crates/stratum-store/src/audit.rs:697`, `crates/stratum-store/src/audit.rs:704`).

**Invariant:** sequence 0 is genesis by `system` with no node and time 0, and no other record may be genesis (`crates/stratum-store/src/audit.rs:688`, `crates/stratum-store/src/audit.rs:694`).

**Invariant:** callers cannot forge the store's own records: an action name the store reserves is refused from `append_audit` and `record_operation` (`crates/stratum-store/src/audit.rs:507`, `crates/stratum-store/src/store.rs:966`). The reserved list holds 46 names: the Step 1 names, `store.migrated`, `invitation.*` and `member.*`, the Step 3a `purge.*` and quota names, the Step 3b `key.*` names, and the Step 3b-2 application, installation, consent, grant clean-up, job and lease names (`crates/stratum-store/src/audit.rs:151`, `crates/stratum-store/src/audit.rs:79`).

**Open:** the chain is unkeyed (`crates/stratum-store/src/lib.rs:125`); between the operator's last kept checkpoint and the present, someone able to rewrite the file can replace the tail undetected. How often an operator is expected to take a checkpoint is not stated anywhere in the contract (`docs/expectations/step-1.md:35`).

## NODE-01.5 A bootstrap challenge's life

```mermaid
stateDiagram-v2
    [*] --> Outstanding: create_challenge
    Outstanding --> Consumed: claim commits
    Outstanding --> Expired: now reaches expires_at
    Expired --> Purged: next create or purge
    Outstanding --> Deleted: claim commits for another challenge
    Outstanding --> Deleted: restore expires all
    Consumed --> [*]
    Purged --> [*]
    Deleted --> [*]
    note right of Outstanding
        refused unless the body names the recorded node,
        commits to the config text, expires after now,
        is based on the head, and fewer than max are open
        crates/stratum-store/src/store.rs:498
        crates/stratum-store/src/store.rs:521
    end note
    note right of Expired
        refused at claim whether purged or not
        crates/stratum-store/src/store.rs:670
    end note
```

**What it shows.** A challenge is stored with the exact claim body and initial config it commits to, and ends either consumed by its claim, deleted by another claim (every challenge is removed when one claim commits, `crates/stratum-store/src/store.rs:716`), expired, or expired en bloc after a restore (`crates/stratum-store/src/store.rs:600`).

**Why it is this way.** Challenge creation is reachable without authentication, so it is capped and not audited; otherwise any local process could grow the log (`docs/expectations/step-1.md:102`, `crates/stratum-store/src/store.rs:483`). E1.16 requires a restore to expire every outstanding challenge while keeping the replay table (`docs/expectations/step-1.md:58`).

**Invariant:** the outstanding-challenge cap is enforced inside the same immediate transaction that inserts, after purging expired rows, so concurrent creators cannot exceed it (`crates/stratum-store/src/store.rs:520`, `crates/stratum-store/src/store.rs:521`).

**Debt:** a stored challenge is re-validated on every read: a body whose nonce or expiry disagrees with its row is reported as corruption (`crates/stratum-store/src/store.rs:1178`), and a stored config text whose digest no longer matches the issued body fails the claim as corruption rather than as a refusal (`crates/stratum-store/src/store.rs:692`).

## NODE-01.6 Publishing a snapshot

```mermaid
flowchart TB
    R["resolve destination, refuse file URI,<br/>memory name and NUL<br/>crates/stratum-store/src/snapshot.rs:65"]
    D{"directory closed to group<br/>and other entirely?<br/>crates/stratum-store/src/snapshot.rs:84"}
    X["refuse: destination exists<br/>crates/stratum-store/src/snapshot.rs:34"]
    SC["refuse: a -wal, -shm or -journal<br/>of the destination exists<br/>crates/stratum-store/src/snapshot.rs:97"]
    ST["create private staging file O_EXCL 0600<br/>crates/stratum-store/src/snapshot.rs:136"]
    OW{"directory owned by us or root?<br/>crates/stratum-store/src/snapshot.rs:174"}
    VI["VACUUM INTO the staging file<br/>crates/stratum-store/src/snapshot.rs:254"]
    JM["switch copy to rollback journal,<br/>quick_check must be ok<br/>crates/stratum-store/src/snapshot.rs:264"]
    SY["sync through the handle held since creation<br/>crates/stratum-store/src/snapshot.rs:201"]
    LN["hard link to destination, never replaces<br/>crates/stratum-store/src/snapshot.rs:205"]
    FN["same inode check, unlink staging,<br/>sync directory<br/>crates/stratum-store/src/snapshot.rs:220"]
    RF["refuse insecure directory<br/>crates/stratum-store/src/snapshot.rs:85"]
    R --> D
    D -- "no" --> RF
    D -- "yes" --> X --> SC --> ST --> OW
    OW -- "no" --> RF
    OW -- "yes" --> VI --> JM --> SY --> LN --> FN
```

**What it shows.** A snapshot appears at its destination name only when complete, checked and synced, and never by replacing a file. On failure the staging file and only the sidecars this call caused are removed (`crates/stratum-store/src/snapshot.rs:232`); after a failed finish the published link is removed again if it is still ours (`crates/stratum-store/src/snapshot.rs:213`).

**Why it is this way.** Because config and bindings live in the store, one `VACUUM INTO` is the whole snapshot boundary (`docs/expectations/step-1.md:36`); the members, their generations and the application key records are rows of the same file, so they travel in the same copy. The round 2 contract change requires snapshot directories closed to group and others (`docs/expectations/step-1.md:120`); the directory mode check masks `0o077`, not only the write bits (`crates/stratum-store/src/snapshot.rs:84`). A leftover sidecar beside the destination would make the published copy fail the store's own open checks or be read with a stale journal, so it is refused before and again just before linking (`crates/stratum-store/src/snapshot.rs:204`).

**Invariant:** the snapshot is switched out of WAL mode before publication, so it is one self-contained file with no sidecar (`crates/stratum-store/src/snapshot.rs:266`).

**Debt:** the directory checks read path metadata, not a held directory handle (`crates/stratum-store/src/snapshot.rs:83`, `crates/stratum-store/src/snapshot.rs:173`); the code comments state that a sidecar appearing in the last window is the directory owner's own doing (`crates/stratum-store/src/snapshot.rs:202`).

## NODE-01.7 What an open refuses before writing anything

```mermaid
flowchart TB
    A["resolve directory, keep final name<br/>crates/stratum-store/src/schema.rs:494"]
    C["create O_EXCL 0600 if missing,<br/>read-write only<br/>crates/stratum-store/src/schema.rs:496"]
    P["file and each sidecar: regular file,<br/>no group or other bits<br/>crates/stratum-store/src/schema.rs:549"]
    O["open with NOFOLLOW, busy timeout,<br/>foreign keys<br/>crates/stratum-store/src/schema.rs:430"]
    PR{"probe in one read transaction<br/>crates/stratum-store/src/schema.rs:590"}
    NS["NotStratumDatabase<br/>crates/stratum-store/src/schema.rs:783"]
    US["UnsupportedSchema or<br/>UnsupportedAuditEncoding<br/>crates/stratum-store/src/schema.rs:801"]
    W["switch to WAL, synchronous FULL<br/>crates/stratum-store/src/schema.rs:438"]
    G["immediate transaction, probe again<br/>crates/stratum-store/src/schema.rs:609"]
    FR["fresh file: version 1 schema and genesis,<br/>then every migration, no store.migrated<br/>crates/stratum-store/src/schema.rs:611"]
    MG["version 1, 2 or 3: the remaining migrations,<br/>one store.migrated record<br/>crates/stratum-store/src/schema.rs:638"]
    CM["foreign key check, then commit<br/>crates/stratum-store/src/schema.rs:655"]
    A --> C --> P --> O --> PR
    PR -- "foreign file" --> NS
    PR -- "other version" --> US
    PR -- "fresh, version 1, 2, 3 or 4" --> W --> G
    G -- "fresh" --> FR --> CM
    G -- "version 1, 2 or 3" --> MG --> CM
    G -- "version 4" --> CM
```

**What it shows.** Permissions, foreign files and version mismatches are refused before the journal-mode switch, which would rewrite the header (`crates/stratum-store/src/schema.rs:435`). A fresh file gets its schema and the genesis record exactly once even when two processes open it together, because creation re-probes inside an immediate transaction (`crates/stratum-store/src/schema.rs:609`). A fresh file gets the version 1 schema and genesis record and then every migration in that one transaction, so a new file and a migrated Step 1 file hold the same schema (`crates/stratum-store/src/schema.rs:634`, `crates/stratum-store/src/schema.rs:636`). A read-only open accepts the same four versions and migrates none of them (`crates/stratum-store/src/schema.rs:464`). The migration steps themselves are NODE-01.18.

**Why it is this way.** Every format carries its own version constant and an on-disk version the binary does not support refuses to start (`docs/expectations/step-1.md:37`); the store accepts its own version 4 and versions 3, 2 and 1, which it migrates, and refuses any other, newer or older (`crates/stratum-store/src/schema.rs:792`, `crates/stratum-store/src/schema.rs:801`). E2.26 requires the Step 1 migration in one transaction and a newer database still to refuse (`docs/expectations/step-2.md:91`); E3a.23 and E3b.31 repeat that for the upgrades to schema 3 and schema 4 (`docs/expectations/step-3a.md:177`, `docs/expectations/step-3b.md:619`). The round 2 contract change requires the database and its sidecars closed to group and others (`docs/expectations/step-1.md:120`).

**Invariant:** a failed migration leaves the file as it was: every schema change, the version update and the `store.migrated` record share one immediate transaction, a dangling foreign key stops the commit, and each version update must change exactly one row (`crates/stratum-store/src/schema.rs:606`, `crates/stratum-store/src/schema.rs:655`, `crates/stratum-store/src/schema.rs:703`).

**Invariant:** only a truly empty file counts as fresh: no schema objects and a zero `application_id` and `user_version` (`crates/stratum-store/src/schema.rs:780`), so a foreign SQLite file is never initialised as a store.

## NODE-01.8 Operations whose effect lives outside the store

```mermaid
sequenceDiagram
    autonumber
    participant AH as record_backup<br/>crates/stratum-controller/src/api/admin.rs:383
    participant ST as Store record_operation<br/>crates/stratum-store/src/store.rs:956
    participant AU as audit append<br/>crates/stratum-store/src/audit.rs:577
    Note over AH: the external effect is done first,<br/>synced and published
    AH->>ST: mutation, action backup.created, detail
    ST->>ST: reserved action names refused (crates/stratum-store/src/store.rs:966)
    ST->>ST: replay check, conflict or Replayed (crates/stratum-store/src/store.rs:968)
    ST->>ST: signer must be the administrator (crates/stratum-store/src/store.rs:973)
    ST->>AU: append with event and operation IDs (crates/stratum-store/src/store.rs:978)
    ST->>ST: store response and commit (crates/stratum-store/src/store.rs:986)
    ST-->>AH: Fresh checkpoint or Replayed response
    Note over AH,ST: DEBT: effect and record are never one atomic step,<br/>crates/stratum-store/src/store.rs:931
```

**What it shows.** `record_operation` makes an operation the store cannot see (a backup, or a refused backup recorded at `crates/stratum-controller/src/api/admin.rs:203`) audited and replayable. The audit record and stored response commit together; the effect does not.

**Why it is this way.** A refused backup is a recorded operation rather than a bare audit append, so a retried request returns the same refusal and grows nothing (`docs/expectations/step-1.md:101`). The method's documentation prescribes effect first, durable and recognisable by operation ID, then the record (`crates/stratum-store/src/store.rs:942`).

**Debt:** the crash window between an external effect and its record is accepted by design: effect first means a retry repeats the effect, record first means a retry replays a success that never happened (`crates/stratum-store/src/store.rs:935`, `crates/stratum-store/src/store.rs:938`); artefacts left between the two must be reconciled at restart (`crates/stratum-store/src/store.rs:948`).

**Debt:** restore expires challenges, marks every application key restored and appends its own `node.restored` record in three separate store transactions, all as `operator` (`crates/stratum-controller/src/restore.rs:1175`, `crates/stratum-controller/src/restore.rs:1181`, `crates/stratum-controller/src/restore.rs:1195`). Since the 3b-1 review the key records carry the restore's own identifier, the manifest event ID that `node.restored` also names, as their operation (`crates/stratum-controller/src/restore.rs:1179`).

## NODE-01.9 What the file holds

> **Superseded** by NODE-01.13 at ba06669 (frozen at ac0750d).

```mermaid
flowchart TB
    subgraph ID["identity and bootstrap"]
        NI["node_identity, one row<br/>the node DID, recorded once<br/>crates/stratum-store/src/schema.rs:65"]
        BT["bootstrap_token, one row<br/>SHA-256 of the token, never the token<br/>crates/stratum-store/src/schema.rs:71"]
        CH["challenge<br/>exact claim body bytes and initial config text<br/>crates/stratum-store/src/schema.rs:98"]
        AD["administrator, one row<br/>bound DID and its first revision<br/>crates/stratum-store/src/schema.rs:91"]
    end
    subgraph CF["configuration"]
        CR["config_revision from 1<br/>exact TOML text with SHA-256<br/>crates/stratum-store/src/schema.rs:77"]
        CS["config_state, one row<br/>active revision marker<br/>crates/stratum-store/src/schema.rs:86"]
    end
    subgraph RP["replay"]
        RQ["request<br/>event ID, unique operation ID,<br/>signer, body digest, action, stored response<br/>crates/stratum-store/src/schema.rs:107"]
    end
    subgraph AU["audit"]
        AL["audit<br/>exact record bytes, prev hash, hash<br/>crates/stratum-store/src/schema.rs:118"]
        MT["meta<br/>schema and audit encoding versions<br/>crates/stratum-store/src/schema.rs:60"]
    end
    subgraph MB["membership, since schema 2"]
        IV["invitation<br/>16-byte identifier, one subject DID,<br/>issued, redeemed or revoked<br/>crates/stratum-store/src/schema.rs:134"]
        ME["member, keyed by DID<br/>state, consumed invitation, operation ID,<br/>pod URL, times, last error<br/>crates/stratum-store/src/schema.rs:144"]
    end
    ID --> CF --> RP --> AU --> MB
    ME -. "invitation references, unique" .-> IV
    AD -. "revision references" .-> CR
    CS -. "active revision references" .-> CR
```

**What it shows.** Eleven strict tables: the nine of schema 1 and, since schema 2, `invitation` and `member` (`crates/stratum-store/src/schema.rs:139`). Four are constrained to a single row with `CHECK (id = 1)`, which turns "at most one node DID, one token, one administrator, one active marker" into schema facts rather than code paths. The head revision is not stored: it is the highest `config_revision` row (`crates/stratum-store/src/store.rs:1160`). An invitation's `expired` state is not stored either; it is derived from `expires_at` when read (`crates/stratum-store/src/schema.rs:141`).

**Why it is this way.** The contract makes the store authoritative for config revisions, the administrator binding, challenges, one request table for replay and operations, and audit (`docs/expectations/step-1.md:22`, `docs/expectations/step-1.md:30`). ADR D06 puts every transactional fact, memberships included, in one local SQLite database (`docs/design/ADR.md:12`).

**Invariant:** a second administrator binding is impossible at the schema level: the `administrator` table admits only the row with `id = 1` (`crates/stratum-store/src/schema.rs:105`).

**Invariant:** an identity holds at most one membership, whatever its state, and an invitation is consumed by at most one: `member` is keyed by DID and its `invitation` and `operation_id` columns are unique (`crates/stratum-store/src/schema.rs:199`, `crates/stratum-store/src/schema.rs:203`, `crates/stratum-store/src/schema.rs:204`). A cancelled identity therefore cannot be admitted again in Step 2 (`docs/expectations/step-2.md:219`).

## NODE-01.10 The fixed order inside one claim transaction

```mermaid
sequenceDiagram
    autonumber
    participant CT as controller claim handler<br/>crates/stratum-controller/src/api/bootstrap.rs:126
    participant ST as Store claim<br/>crates/stratum-store/src/store.rs:643
    participant MU as replay check<br/>crates/stratum-store/src/mutation.rs:291
    participant AU as audit append<br/>crates/stratum-store/src/audit.rs:577
    CT->>ST: verified mutation, claim body bytes, token
    ST->>ST: BEGIN IMMEDIATE (crates/stratum-store/src/store.rs:653)
    ST->>MU: seen event ID or retried operation ID?
    MU-->>ST: Replayed returns the stored response (crates/stratum-store/src/store.rs:654)
    ST->>ST: no administrator bound (crates/stratum-store/src/store.rs:660)
    ST->>ST: token digest matches in constant time (crates/stratum-store/src/store.rs:666)
    ST->>ST: challenge exists, unexpired, byte-identical body (crates/stratum-store/src/store.rs:673)
    ST->>ST: signer is the claimant, node and base match (crates/stratum-store/src/store.rs:677)
    ST->>ST: insert revision from the stored config text (crates/stratum-store/src/store.rs:698)
    ST->>ST: bind administrator, delete token and challenges (crates/stratum-store/src/store.rs:707)
    ST->>AU: bootstrap.administrator_bound (crates/stratum-store/src/store.rs:722)
    ST->>MU: record response against the event ID (crates/stratum-store/src/store.rs:736)
    ST->>ST: COMMIT (crates/stratum-store/src/store.rs:737)
    ST-->>CT: Fresh receipt and response
    CT->>ST: set_active_revision in a second transaction (crates/stratum-controller/src/api/bootstrap.rs:169)
```

**What it shows.** Every request-driven write runs the same three phases inside one immediate transaction: replay check, its own checks, then its writes plus the audit record plus the stored response. A failure anywhere rolls back all of it, including a failed audit or response insert. Activation of the first revision is a separate call made after the commit; the next start activates the head if that call never happened (`crates/stratum-controller/src/boot.rs:223`, `crates/stratum-controller/src/boot.rs:225`).

**Why it is this way.** E1.8 requires the claim, the first revision, token consumption and the audit record to commit together, and states that activating revision 1 is a separate step straight after the commit, repaired by the next start if it fails (`docs/expectations/step-1.md:50`). The wire rules require a resend to be matched by event ID before any token, freshness or already-bound check (`docs/expectations/step-1.md:153`). Nothing committed comes from an unsigned parameter: the administrator and the config text are read back from the stored challenge (`crates/stratum-store/src/store.rs:695`, `crates/stratum-store/src/store.rs:701`).

**Invariant:** a repeat of a committed claim executes nothing and returns the stored bytes, because the replay check precedes every other check in the same transaction (`crates/stratum-store/src/store.rs:654`).

## NODE-01.11 A redemption in one transaction

```mermaid
flowchart TB
    TX["BEGIN IMMEDIATE<br/>crates/stratum-store/src/membership.rs:701"]
    SU{"signer suspended?<br/>crates/stratum-store/src/membership.rs:704"}
    RE{"event ID seen?<br/>crates/stratum-store/src/membership.rs:710"}
    RP["Replayed, the stored response,<br/>whatever has changed since"]
    AM{"signer holds a slot as reserved,<br/>provisioned or active?<br/>crates/stratum-store/src/membership.rs:713"}
    AL["AlreadyMember, nothing consumed<br/>or stored"]
    IC{"intake closed?<br/>crates/stratum-store/src/membership.rs:719"}
    IV{"invitation exists, names the signer<br/>and is issued at the request time?<br/>crates/stratum-store/src/membership.rs:722"}
    GN{"invitation admits the next generation<br/>of this key?<br/>crates/stratum-store/src/membership.rs:740"}
    PD{"returning key: old pod data absent?<br/>crates/stratum-store/src/membership.rs:746"}
    CP{"fewer slot holders than max_tenants?<br/>crates/stratum-store/src/membership.rs:750"}
    RF["refusal, everything rolled back,<br/>the invitation stays issued"]
    WR["invitation redeemed, member inserted or its row<br/>reset under the next generation<br/>crates/stratum-store/src/membership.rs:756"]
    AU["member.reserved audit record, with the generation<br/>crates/stratum-store/src/membership.rs:781"]
    SR["response stored under the event ID<br/>crates/stratum-store/src/membership.rs:796"]
    CM["COMMIT<br/>crates/stratum-store/src/membership.rs:797"]
    TX --> SU
    SU -- "yes" --> RF
    SU -- "no" --> RE
    RE -- "yes" --> RP
    RE -- "no" --> AM
    AM -- "yes" --> AL
    AM -- "no" --> IC
    IC -- "yes" --> RF
    IC -- "no" --> IV
    IV -- "no" --> RF
    IV -- "yes" --> GN
    GN -- "no" --> RF
    GN -- "yes" --> PD
    PD -- "no" --> RF
    PD -- "yes" --> CP
    CP -- "no" --> RF
    CP -- "yes" --> WR --> AU --> SR --> CM
```

**What it shows.** `redeem` receives a request the controller has already verified, with the admission claim checked, and decides everything else in one immediate transaction (`crates/stratum-store/src/membership.rs:657`). A suspended signer is refused before any stored response is read (`crates/stratum-store/src/error.rs:408`); after that the replay check comes first, so a resent redemption gets its stored answer even after its invitation is used, and a second, different redemption by a member holding a slot returns that membership and consumes nothing. A `removed` or `cancelled` signer is a returning key: the invitation must admit exactly the previous generation plus one, and the old row is reset to `reserved` under it with every per-generation field cleared (`crates/stratum-store/src/membership.rs:733`, `crates/stratum-store/src/membership.rs:1305`). Slot holders are members in `reserved`, `provisioned`, `active` or `suspended` (`crates/stratum-store/src/membership.rs:1349`, `crates/stratum-node-core/src/admission.rs:430`).

**Why it is this way.** E2.2 lists the effects of one redemption and requires none after a failure (`docs/expectations/step-2.md:67`); E2.5 fixes the order, stored response before freshness, invitation and capacity (`docs/expectations/step-2.md:70`); Step 3a puts the suspended refusal first, counts `suspended` toward capacity and admits a departed key under a new generation (`docs/expectations/step-3a.md:74`, `docs/expectations/step-3a.md:200`, `docs/expectations/step-3a.md:199`). The immediate transaction serialises racing redemptions, so the capacity count cannot be overtaken and the loser's invitation stays issued (E2.4, `docs/expectations/step-2.md:69`, `crates/stratum-store/src/membership.rs:686`).

**Drift (contract vs code):** E2.2 lists "records the provisioning operation" among the transaction's effects (`docs/expectations/step-2.md:67`); the store records it as the member row's `operation_id` and stores the response under the event ID only, outside the operation-ID column the administrator's operations use (`crates/stratum-store/src/membership.rs:789`, `crates/stratum-store/src/membership.rs:791`).

**Invariant:** a capacity race yields one membership: the slot count and the insert run inside the same immediate transaction (`crates/stratum-store/src/store.rs:354`, `crates/stratum-store/src/membership.rs:749`).

**Invariant:** a returning key is admitted only when its old pod data is absent, tested at issue and again at redemption (`crates/stratum-store/src/membership.rs:512`, `crates/stratum-store/src/membership.rs:746`; `docs/expectations/step-3a.md:174`).

**Open:** the presence of pod data is a parameter the controller computes before the transaction, so a late write by the pod server that lands after the commit is invisible to the store, and no store change closes it; the review left the choice of remedy to the build lead (`crates/stratum-store/src/lib.rs:50`, `docs/evidence/step-3/review-fixes-store.md:67`).

## NODE-01.12 The member transitions the store allows

> **Superseded** by NODE-01.14 at ba06669 (frozen at ac0750d).

```mermaid
stateDiagram-v2
    [*] --> reserved : redeem
    reserved --> provisioned : mark_provisioned or repair_member
    provisioned --> active : confirm_member
    reserved --> cancelled : cancel_member
    provisioned --> provisioned : repair_member
    active --> active : confirm_member or repair_member
    note right of reserved
        holds a slot, refused by the gate
        crates/stratum-store/src/membership.rs:514
    end note
    note right of provisioned
        a repeat after a crash records nothing
        crates/stratum-store/src/membership.rs:630
    end note
    note right of active
        a second confirm is harmless, confirm from
        reserved or cancelled is refused
        crates/stratum-store/src/membership.rs:714
    end note
    note right of cancelled
        holds no slot, never left
        crates/stratum-store/src/membership.rs:762
    end note
```

**What it shows.** The four member states and the only transitions between them (`crates/stratum-store/src/membership.rs:4`). `mark_provisioned` checks the provisioning operation ID, so a late result for one membership cannot land on another (`crates/stratum-store/src/membership.rs:830`), and leaves a member already `provisioned` or `active` alone with no audit record (`crates/stratum-store/src/membership.rs:836`). Cancel and repair are administrator operations with the Step 1 replay check (`crates/stratum-store/src/membership.rs:996`, `crates/stratum-store/src/membership.rs:1090`). A provisioning failure is kept as the member's last error and is not audited (`crates/stratum-store/src/membership.rs:852`).

**Why it is this way.** The contract's membership states (`docs/expectations/step-2.md:96`) and E2.7: a controller killed after the pod server created the pod reaches `provisioned` once after restart, with one audit record (`docs/expectations/step-2.md:72`). Not auditing failures keeps a retrying reconciler from growing the log without bound.

**Invariant:** no transition leaves `cancelled`: `mark_provisioned` and `repair_member` refuse a cancelled member (`crates/stratum-store/src/membership.rs:838`, `crates/stratum-store/src/membership.rs:1101`).

## NODE-01.13 What the file holds at schema 4

> **Superseded** by NODE-01.21 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph ID["identity and bootstrap"]
        NI["node_identity, one row<br/>the node DID, recorded once<br/>crates/stratum-store/src/schema.rs:78"]
        BT["bootstrap_token, one row<br/>SHA-256 of the token, never the token<br/>crates/stratum-store/src/schema.rs:84"]
        CH["challenge<br/>exact claim body bytes and initial config text<br/>crates/stratum-store/src/schema.rs:111"]
        AD["administrator, one row<br/>bound DID and its first revision<br/>crates/stratum-store/src/schema.rs:104"]
    end
    subgraph CF["configuration"]
        CR["config_revision from 1<br/>exact TOML text with SHA-256<br/>crates/stratum-store/src/schema.rs:90"]
        CS["config_state, one row<br/>active revision marker<br/>crates/stratum-store/src/schema.rs:99"]
    end
    subgraph RP["replay, audit and versions"]
        RQ["request<br/>event ID, unique operation ID,<br/>signer, fingerprint, action, stored response<br/>crates/stratum-store/src/schema.rs:120"]
        AL["audit<br/>exact record bytes, prev hash, hash<br/>crates/stratum-store/src/schema.rs:131"]
        MT["meta<br/>schema and audit encoding versions<br/>crates/stratum-store/src/schema.rs:73"]
    end
    subgraph MB["membership, schema 2 and 3"]
        IV["invitation, plus generation it admits<br/>16-byte identifier, one subject DID<br/>crates/stratum-store/src/schema.rs:147"]
        ME["member, keyed by DID, six states<br/>generation, suspension number, remembered state,<br/>removal basis, archive claim, purge progress,<br/>over_quota and last measurement<br/>crates/stratum-store/src/schema.rs:198"]
    end
    subgraph KY["application keys, schema 4"]
        AK["app_key, keyed by public key<br/>owner, generation, origin, key revision,<br/>disable reasons, destroy flags, signer confirmation<br/>crates/stratum-store/src/schema.rs:312"]
    end
    subgraph WK["schema 4 tables with no store operation yet"]
        AP["application<br/>crates/stratum-store/src/schema.rs:269"]
        IN["installation<br/>crates/stratum-store/src/schema.rs:282"]
        GR["grant_record<br/>crates/stratum-store/src/schema.rs:299"]
        JB["job<br/>crates/stratum-store/src/schema.rs:339"]
        LE["lease<br/>crates/stratum-store/src/schema.rs:358"]
        WS["workspace_slot<br/>crates/stratum-store/src/schema.rs:376"]
    end
    ID --> CF --> RP --> MB --> KY --> WK
    ME -. "invitation references, unique" .-> IV
    AK -. "owner references" .-> ME
    IN -. "owner and application reference" .-> ME
    GR -. "installation references" .-> IN
    JB -. "installation references" .-> IN
    LE -. "job, installation and owner reference" .-> JB
    WS -. "owner references" .-> ME
    AD -. "revision references" .-> CR
    CS -. "active revision references" .-> CR
```

**What it shows.** Eighteen strict tables: the nine of schema 1, `invitation` and `member` from schema 2 (the member table rebuilt, and the invitation given a generation, in schema 3), and seven from schema 4 (`crates/stratum-store/src/schema.rs:139`, `crates/stratum-store/src/schema.rs:194`, `crates/stratum-store/src/schema.rs:265`). Four of the early tables are constrained to a single row with `CHECK (id = 1)`, which turns "at most one node DID, one token, one administrator, one active marker" into schema facts rather than code paths. The head revision is not stored: it is the highest `config_revision` row (`crates/stratum-store/src/store.rs:1160`). An invitation's `expired` state is not stored either; it is derived from `expires_at` when read (`crates/stratum-store/src/schema.rs:141`). Table-level checks on `member` fix what its columns mean together: the remembered state exists exactly while `suspended`, `purge_not_before` exactly while `removed` or `cancelled`, a removal records an archive or a waiver and never both, and purge progress cannot exist outside those two states (`crates/stratum-store/src/schema.rs:230`, `crates/stratum-store/src/schema.rs:232`, `crates/stratum-store/src/schema.rs:235`, `crates/stratum-store/src/schema.rs:244`). No table holds the enforcement state of a suspension: the contract keeps it out of storage, and the row carries only the suspension number and the remembered state (`docs/expectations/step-3a.md:69`, `crates/stratum-store/src/schema.rs:212`, `crates/stratum-store/src/schema.rs:213`).

**Why it is this way.** The contract makes the store authoritative for config revisions, the administrator binding, challenges, one request table for replay and operations, and audit (`docs/expectations/step-1.md:22`, `docs/expectations/step-1.md:30`). ADR D06 puts every transactional fact, memberships and application keys included, in one local SQLite database (`docs/design/ADR.md:12`). Schema 4 creates all seven Step 3b tables in 3b-1 so that the later parts need no migration of their own (`docs/expectations/step-3b.md:566`, `docs/expectations/step-3b.md:619`).

**Invariant:** a second administrator binding is impossible at the schema level: the `administrator` table admits only the row with `id = 1` (`crates/stratum-store/src/schema.rs:105`).

**Invariant:** an identity holds at most one membership, whatever its state, and an invitation is consumed by at most one: `member` is keyed by DID and its `invitation` and `operation_id` columns are unique (`crates/stratum-store/src/schema.rs:199`, `crates/stratum-store/src/schema.rs:203`, `crates/stratum-store/src/schema.rs:204`). A `removed` or `cancelled` identity is admitted again by reusing its row under the next generation (`crates/stratum-store/src/membership.rs:1305`).

**Invariant:** an application key row cannot say that a destroyed key is enabled, that a key with a disable reason is enabled, or that it holds a half-recorded signer confirmation (`crates/stratum-store/src/schema.rs:331`, `crates/stratum-store/src/schema.rs:332`, `crates/stratum-store/src/schema.rs:335`).

**Debt:** the crate documentation names schema 3 as current and its table list stops at the member table, while the schema constant is 4; the handle's version documentation likewise says a read-only handle may report 1 or 2 (`crates/stratum-store/src/lib.rs:30`, `crates/stratum-store/src/lib.rs:24`, `crates/stratum-store/src/schema.rs:38`, `crates/stratum-store/src/store.rs:73`, `crates/stratum-store/src/store.rs:74`).

**Open:** nothing in the store writes or reads `application`, `installation`, `grant_record`, `job`, `lease` or `workspace_slot`, apart from the two joins that list application keys, so their constraints are exercised by no operation; their operations belong to 3b-2 and 3b-3 (`crates/stratum-store/src/app_key.rs:1136`, `crates/stratum-store/src/app_key.rs:1137`, `docs/expectations/step-3b.md:779`). `app_key.installation_id` carries no foreign key to `installation`, which lets the 3b-1 test fixture write keys without the installation flow (`crates/stratum-store/src/schema.rs:314`, `docs/expectations/step-3b.md:779`); whether 3b-2 adds the reference is not stated.

## NODE-01.14 The member states and their transitions

```mermaid
stateDiagram-v2
    [*] --> reserved : redeem, generation 1
    reserved --> provisioned : mark_provisioned or repair_member
    provisioned --> active : confirm_member
    reserved --> cancelled : cancel_member
    provisioned --> suspended : suspend_member
    active --> suspended : suspend_member
    suspended --> provisioned : resume_member
    suspended --> active : resume_member
    suspended --> removed : remove_member
    removed --> reserved : redeem, next generation
    cancelled --> reserved : redeem, next generation
    note right of reserved
        holds a slot, created by redeem
        crates/stratum-node-core/src/admission.rs:430
        crates/stratum-store/src/membership.rs:692
    end note
    note right of provisioned
        a repeat after a crash records nothing
        crates/stratum-store/src/membership.rs:835
    end note
    note right of active
        a second confirm is harmless, confirm from
        reserved, cancelled, suspended or removed is refused
        crates/stratum-store/src/membership.rs:931
    end note
    note left of suspended
        holds a slot, remembers provisioned or active,
        the suspension number rises, no provisioning call
        crates/stratum-store/src/lifecycle.rs:476
        crates/stratum-node-core/src/admission.rs:430
    end note
    note left of removed
        frees the slot, purge_not_before fixed here
        crates/stratum-store/src/lifecycle.rs:749
    end note
    note left of cancelled
        frees the slot, purge_not_before fixed here
        crates/stratum-store/src/membership.rs:1012
    end note
```

**What it shows.** The six member states and the only transitions between them (`crates/stratum-store/src/membership.rs:6`, `crates/stratum-store/src/lifecycle.rs:6`). `mark_provisioned` checks the provisioning operation ID, so a late result for one membership cannot land on another (`crates/stratum-store/src/membership.rs:830`), and leaves a member already `provisioned` or `active` alone with no audit record (`crates/stratum-store/src/membership.rs:836`). Cancel and repair are administrator operations with the replay check (`crates/stratum-store/src/membership.rs:996`, `crates/stratum-store/src/membership.rs:1090`). A provisioning failure is kept as the member's last error and is not audited, and only states provisioning may act on accept it (`crates/stratum-store/src/membership.rs:863`, `crates/stratum-store/src/membership.rs:870`). Suspension remembers the state it left and raises the suspension number; resume returns to the remembered state and keeps the number, so the next suspension gets the next one (`crates/stratum-store/src/lifecycle.rs:480`, `crates/stratum-store/src/lifecycle.rs:571`). The generation rises by one on each re-admission (`crates/stratum-store/src/membership.rs:733`).

**Why it is this way.** The contract's membership states (`docs/expectations/step-2.md:96`) and the transitions Step 3a adds (`docs/expectations/step-3a.md:50`, `docs/expectations/step-3a.md:54`), and E2.7: a controller killed after the pod server created the pod reaches `provisioned` once after restart, with one audit record (`docs/expectations/step-2.md:72`). Not auditing failures keeps a retrying reconciler from growing the log without bound. A suspended member keeps its slot, so suspending does not let another join and removing does (`docs/expectations/step-3a.md:164`).

**Invariant:** `removed` is reachable only from `suspended`, and `suspended` only from `provisioned` or `active`: suspend, resume and remove each guard the state they act on, and `mark_provisioned` and `repair_member` refuse `suspended`, `removed` and `cancelled` members (`crates/stratum-store/src/lifecycle.rs:468`, `crates/stratum-store/src/lifecycle.rs:566`, `crates/stratum-store/src/lifecycle.rs:732`, `crates/stratum-store/src/membership.rs:838`, `crates/stratum-store/src/membership.rs:1101`).

**Invariant:** a `removed` or `cancelled` row leaves its state only by redemption of an invitation for the next generation, and the reset is conditional on the state and on the previous generation (`crates/stratum-store/src/membership.rs:740`, `crates/stratum-store/src/membership.rs:1323`).

**Invariant:** the capacity count and the code's rule for which states hold a slot are one definition: the SQL list is built from `MemberState::holds_slot` over every state (`crates/stratum-store/src/membership.rs:407`, `crates/stratum-store/src/membership.rs:1349`, `crates/stratum-node-core/src/admission.rs:430`).

## NODE-01.15 One member operation as a transaction

> **Superseded** by NODE-01.21 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    BD["read the member, bind the operation ID to action,<br/>member, generation and request digest<br/>crates/stratum-store/src/lifecycle.rs:374"]
    RC{"event or operation ID seen?<br/>crates/stratum-store/src/lifecycle.rs:375"}
    RP["Replayed, stored response, nothing written<br/>crates/stratum-store/src/lifecycle.rs:376"]
    AD["signer must be the bound administrator<br/>crates/stratum-store/src/lifecycle.rs:453"]
    SU["suspend: member provisioned or active,<br/>row becomes suspended, number plus one<br/>crates/stratum-store/src/lifecycle.rs:467"]
    RS["resume: member suspended,<br/>remembered state restored, archive claim dropped<br/>crates/stratum-store/src/lifecycle.rs:546"]
    AR["archive: member suspended and archive<br/>names its generation and suspension number<br/>crates/stratum-store/src/lifecycle.rs:628"]
    RM["remove: member suspended, archive or waiver,<br/>purge_not_before, unredeemed invitations revoked<br/>crates/stratum-store/src/lifecycle.rs:730"]
    KS["every undestroyed key of the member and generation<br/>gains the suspension reason, key.disabled each<br/>crates/stratum-store/src/lifecycle.rs:487"]
    KR["the suspension reason is removed from those keys,<br/>key.enabled when the set empties<br/>crates/stratum-store/src/lifecycle.rs:565"]
    KD["those keys are marked pending destruction, disabled<br/>crates/stratum-store/src/lifecycle.rs:743"]
    AU["audit record naming target, generation,<br/>suspension number, event and operation ID<br/>crates/stratum-store/src/lifecycle.rs:480"]
    TL["respond, store the response against the bound<br/>mutation, commit<br/>crates/stratum-store/src/lifecycle.rs:498"]
    BD --> RC
    RC -- "yes" --> RP
    RC -- "no" --> AD
    AD --> SU --> KS --> TL
    AD --> RS --> KR --> TL
    AD --> AR --> TL
    AD --> RM --> KD --> TL
    SU -.-> AU
    RS -.-> AU
    AR -.-> AU
    RM -.-> AU
```

**What it shows.** Suspend, resume, archive and remove share one shape inside one immediate transaction: bind and replay-check, administrator check, a guard on the member's state, the row update, the audit record, and the stored response (`crates/stratum-store/src/lifecycle.rs:380`, `crates/stratum-store/src/lifecycle.rs:448`, `crates/stratum-store/src/lifecycle.rs:546`, `crates/stratum-store/src/lifecycle.rs:627`, `crates/stratum-store/src/lifecycle.rs:711`). Suspend, resume and remove also change the member's application keys inside the same transaction, after the member's own audit record (`crates/stratum-store/src/app_key.rs:357`, `crates/stratum-store/src/app_key.rs:410`, `crates/stratum-store/src/app_key.rs:471`). The archive operation only records an archive the controller has already taken; it does not read or write pod data (`crates/stratum-store/src/lifecycle.rs:611`). The directory revision the gate must see is not stored: the caller reserves it while the transaction is open and announces it after the commit (`crates/stratum-store/src/lifecycle.rs:32`).

**Why it is this way.** E3a.1, E3a.7, E3a.16 and E3a.17 define the four operations; the archive counts only for the suspension it was taken in and resuming discards it (`docs/expectations/step-3a.md:155`, `docs/expectations/step-3a.md:161`, `docs/expectations/step-3a.md:170`, `docs/expectations/step-3a.md:171`). Removal and cancellation revoke every unredeemed invitation of the key so that nothing issued for one generation acts on another (`docs/expectations/step-3a.md:102`, `crates/stratum-store/src/membership.rs:1217`). The key effects follow the application key table of Step 3b, where suspension adds a disable reason, resume removes only that reason and removal marks the key for destruction (`docs/expectations/step-3b.md:175`, `docs/expectations/step-3b.md:176`, `docs/expectations/step-3b.md:149`).

**Invariant:** a refused guard writes nothing: each operation returns its error before the row update and the audit record, and the dropped transaction rolls back (`crates/stratum-store/src/lifecycle.rs:472`, `crates/stratum-store/src/lifecycle.rs:567`, `crates/stratum-store/src/lifecycle.rs:649`, `crates/stratum-store/src/lifecycle.rs:733`).

**Invariant:** an archive counts for `remove` only when its generation and suspension number are the member's current ones, and a resume clears the claim (`crates/stratum-store/src/lifecycle.rs:653`, `crates/stratum-store/src/lifecycle.rs:738`, `crates/stratum-store/src/lifecycle.rs:573`).

**Invariant:** the member and its keys change together: no committed state has a member newly suspended or removed whose undestroyed keys, at that generation, did not take the matching change in the same transaction (`crates/stratum-store/src/lifecycle.rs:500`, `crates/stratum-store/src/lifecycle.rs:768`).

**Open:** marking a key for destruction writes no `key.*` audit record and does not raise the key revision, unlike every other key transition. The contract names `installation.removed` for that step, which no 3b-1 code writes, so whether the removal record is enough is left to 3b-2 (`crates/stratum-store/src/app_key.rs:471`, `crates/stratum-store/src/app_key.rs:477`, `docs/expectations/step-3b.md:149`).

## NODE-01.16 Purge, bracketed by two audit records

```mermaid
stateDiagram-v2
    [*] --> NotStarted : row becomes removed or cancelled
    NotStarted --> Begun : begin_purge appends purge.begun
    Begun --> Begun : begin_purge returns Resumed, appends nothing
    Begun --> Done : finish_purge appends purge.done
    Done --> Done : finish_purge again changes nothing
    Done --> Begun : begin_purge again, a repeat run
    note right of NotStarted
        begin_purge refuses unless the row is removed or cancelled,
        now has reached purge_not_before and now is not
        before the last audit record
        crates/stratum-store/src/lifecycle.rs:1021
        crates/stratum-store/src/lifecycle.rs:1032
        crates/stratum-store/src/lifecycle.rs:1035
    end note
    note right of Begun
        the pod data is deleted offline by the caller
        between the two records, the store reads no
        filesystem
        crates/stratum-store/src/lifecycle.rs:853
    end note
    note right of Done
        finish_purge needs the generation the ticket carried
        crates/stratum-store/src/lifecycle.rs:890
    end note
```

**What it shows.** The store brackets the deletion of a removed or cancelled key's pod data with `purge.begun` before and `purge.done` after, and holds the progress in two nullable columns of the member row (`crates/stratum-store/src/lifecycle.rs:840`, `crates/stratum-store/src/lifecycle.rs:881`, `crates/stratum-store/src/schema.rs:223`). A run that finds a begun purge returns `Resumed` and appends nothing, so an interrupted deletion finishes on the next run (`crates/stratum-store/src/lifecycle.rs:853`). The ticket carries the basis the purge rests on: the archive taken, the administrator's waiver, or a cancellation (`crates/stratum-store/src/lifecycle.rs:1044`). Re-admission clears the progress, so the next generation starts at `NotStarted` (`crates/stratum-store/src/membership.rs:1320`).

**Why it is this way.** E3a.18 requires the two records, the refusals before the grace and with a clock behind the chain, and resumption after a kill; the contract makes the deletion a one-off offline command, never a background process (`docs/expectations/step-3a.md:172`, `docs/expectations/step-3a.md:97`, `docs/expectations/step-3a.md:98`).

**Invariant:** purge progress exists only on a `removed` or `cancelled` row, and a finished purge implies a begun one (`crates/stratum-store/src/schema.rs:243`, `crates/stratum-store/src/schema.rs:244`).

**Invariant:** the store appends a purge record only when the grace has elapsed and the supplied time is not earlier than the last audit record, so audit times never decrease (`crates/stratum-store/src/lifecycle.rs:1032`, `crates/stratum-store/src/lifecycle.rs:1035`).

**Open:** the store trusts the caller's actor and clock for both purge records; the offline command is the only contracted caller, and nothing in the store checks that it is (`crates/stratum-store/src/lifecycle.rs:840`, `docs/expectations/step-3a.md:97`).

## NODE-01.17 A pod measurement and the quota flag

```mermaid
flowchart TB
    M0["completed measurement arrives: generation, bytes,<br/>time, duration, and the caller's quota decision<br/>crates/stratum-store/src/lifecycle.rs:931"]
    ST{"member exists, measurement is for its<br/>generation and not older than the stored one?<br/>crates/stratum-store/src/lifecycle.rs:942"}
    SL["Stale, nothing written<br/>crates/stratum-store/src/lifecycle.rs:944"]
    UP["store size, time, duration and generation,<br/>set over_quota, only for that generation<br/>crates/stratum-store/src/lifecycle.rs:952"]
    CH{"flag changed?<br/>crates/stratum-store/src/lifecycle.rs:965"}
    UC["Unchanged, no audit record<br/>crates/stratum-store/src/lifecycle.rs:967"]
    AQ["member.quota_changed by system, stamped no<br/>earlier than the last audit record<br/>crates/stratum-store/src/lifecycle.rs:977"]
    RV["Changed, the caller announces a directory revision<br/>crates/stratum-store/src/lifecycle.rs:985"]
    M0 --> ST
    ST -- "no" --> SL
    ST -- "yes" --> UP --> CH
    CH -- "no" --> UC
    CH -- "yes" --> AQ --> RV
```

**What it shows.** `record_measurement` stores a completed walk and the flag the caller derived from it, and appends a record only when the flag flips, so periodic measuring does not grow the log (`crates/stratum-store/src/lifecycle.rs:914`, `crates/stratum-store/src/lifecycle.rs:965`). A walk that failed part way is not recorded at all (`crates/stratum-store/src/lifecycle.rs:289`). A size beyond the column's range is stored as the largest value so the flag still lands, and the audit record keeps the measured size (`crates/stratum-store/src/lifecycle.rs:951`, `crates/stratum-store/src/lifecycle.rs:972`).

**Why it is this way.** The quota is soft and sampled, and a stale or earlier-generation result cannot clear the flag (`docs/expectations/step-3a.md:108`, `docs/expectations/step-3a.md:110`); E3a.21 requires the flag to be stored and audited when it changes (`docs/expectations/step-3a.md:175`).

**Invariant:** a measurement for another generation, or completed earlier than the stored one, changes nothing, and the update itself is conditional on the generation (`crates/stratum-store/src/lifecycle.rs:942`, `crates/stratum-store/src/lifecycle.rs:954`).

**Open:** the store applies a measurement to a member in any state, including `removed` and `cancelled`; only the generation and age guard it (`crates/stratum-store/src/lifecycle.rs:938`).

## NODE-01.18 The migration chain from schema 1 to schema 4

```mermaid
flowchart TB
    S1["file at version 1<br/>crates/stratum-store/src/schema.rs:638"]
    S2["file at version 2<br/>crates/stratum-store/src/schema.rs:644"]
    S3["file at version 3<br/>crates/stratum-store/src/schema.rs:649"]
    FR["fresh file, after the version 1 schema and genesis<br/>crates/stratum-store/src/schema.rs:610"]
    M2["to version 2: invitation and member tables<br/>crates/stratum-store/src/schema.rs:711"]
    M3["to version 3: invitation gains generation, member renamed,<br/>rebuilt, rows copied with generation 1, old table dropped<br/>crates/stratum-store/src/schema.rs:722"]
    M4["to version 4: seven new tables<br/>crates/stratum-store/src/schema.rs:739"]
    RM["upgraded file only: one store.migrated record<br/>from the version found, to version 4<br/>crates/stratum-store/src/schema.rs:661"]
    FK["foreign key check, then commit<br/>crates/stratum-store/src/schema.rs:655"]
    S1 --> M2
    FR --> M2
    M2 --> M3
    S2 --> M3
    M3 --> M4
    S3 --> M4
    M4 --> RM --> FK
    M4 -- "fresh file, no record" --> FK
```

**What it shows.** Every migration runs inside the one immediate transaction of the open, in order, and an upgraded file gets exactly one `store.migrated` record naming the version it started from and the grace used (`crates/stratum-store/src/schema.rs:605`, `crates/stratum-store/src/schema.rs:661`). The version 3 step renames `member` to `member_v2`, creates the final table under its own name, copies each row with generation 1, suspension number 0 and the quota flag off, then drops the old table, because the state check is a table constraint that cannot be altered in place (`crates/stratum-store/src/schema.rs:196`, `crates/stratum-store/src/schema.rs:250`, `crates/stratum-store/src/schema.rs:261`). A row already `cancelled` gets `purge_not_before` from its cancellation time plus the grace given to the open, floored at the minimum grace (`crates/stratum-store/src/schema.rs:256`, `crates/stratum-store/src/store.rs:294`). The `store.migrated` record is stamped with the latest time already in the chain, so the chain's times stay non-decreasing (`crates/stratum-store/src/schema.rs:750`).

**Why it is this way.** E3a.23 and E3b.31 require an in-place upgrade to the schema a fresh file has, with the audit chain verifying from a checkpoint taken before it, rollback on failure and a second open changing nothing; Step 3a and Step 3b both require each step to write its own literal version (`docs/expectations/step-3a.md:177`, `docs/expectations/step-3a.md:139`, `docs/expectations/step-3b.md:566`, `docs/expectations/step-3b.md:619`).

**Invariant:** the chain cannot skip or repeat a step: each step moves `schema_version` from its own literal source to its own literal target, and the update must change exactly one row (`crates/stratum-store/src/schema.rs:716`, `crates/stratum-store/src/schema.rs:734`, `crates/stratum-store/src/schema.rs:744`, `crates/stratum-store/src/schema.rs:703`).

**Drift (contract vs code):** the contract gives a row already `cancelled` the grace configured at migration (`docs/expectations/step-3a.md:139`); the controller opens the store with `Store::open`, which uses the 30-day default and not `membership.removal_grace_days`, and `open_with_grace` has no caller there (`crates/stratum-store/src/store.rs:276`, `crates/stratum-store/src/store.rs:277`, `crates/stratum-store/src/lifecycle.rs:63`, `crates/stratum-controller/src/boot.rs:186`, `crates/stratum-controller/src/restore.rs:1172`).

## NODE-01.19 An application key record and its transitions

```mermaid
stateDiagram-v2
    [*] --> Created : record_app_key
    Created --> Enabled : enable_app_key
    Enabled --> Held : disable_app_key or suspension
    Created --> Held : disable_app_key
    Held --> Held : another reason added
    Held --> Enabled : last reason cleared
    Created --> PendingDestroy : member removal
    Enabled --> PendingDestroy : member removal
    Held --> PendingDestroy : member removal
    Created --> Destroyed : mark_app_key_destroyed
    Enabled --> Destroyed : mark_app_key_destroyed
    Held --> Destroyed : mark_app_key_destroyed
    PendingDestroy --> Destroyed : mark_app_key_destroyed
    Destroyed --> [*]
    note right of Created
        disabled at key revision 1, key.created,
        refused unless the owner holds that generation
        crates/stratum-store/src/app_key.rs:686
        crates/stratum-store/src/app_key.rs:704
    end note
    note right of Held
        reason set drawn from suspension, application,
        withdrawal and restore, each change raises the revision
        crates/stratum-store/src/app_key.rs:809
        crates/stratum-store/src/app_key.rs:883
    end note
    note right of PendingDestroy
        disabled and never re-enabled
        crates/stratum-store/src/app_key.rs:744
        crates/stratum-store/src/app_key.rs:477
    end note
    note right of Destroyed
        enabled cleared, revision raised, key.destroyed
        crates/stratum-store/src/app_key.rs:935
        crates/stratum-store/src/app_key.rs:950
    end note
```

**What it shows.** The store keeps the desired state of each application key and the signer's last confirmation of it; the signer itself knows only enabled or disabled at a revision (`crates/stratum-store/src/app_key.rs:1`). Every transition is one conditional update guarded by the key's state and generation, followed by its audit record in the same transaction; a failed guard returns an error before any write and appends nothing (`crates/stratum-store/src/app_key.rs:744`, `crates/stratum-store/src/app_key.rs:766`, `crates/stratum-store/src/app_key.rs:771`). Adding a reason disables the key and raises the key revision; clearing the last reason, with no destruction pending, enables it at the next revision and writes `key.enabled` (`crates/stratum-store/src/app_key.rs:803`, `crates/stratum-store/src/app_key.rs:871`, `crates/stratum-store/src/app_key.rs:899`). Only `suspension` and `restore` can be cleared: `withdrawal` ends in destruction and `application` is never lifted, so clearing either is `InvalidTransition` and writes nothing (`crates/stratum-store/src/app_key.rs:864`, `crates/stratum-store/src/app_key.rs:868`). Suspension and resume reach the same columns from inside the member transaction (`crates/stratum-store/src/app_key.rs:357`, `crates/stratum-store/src/app_key.rs:410`, NODE-01.15). A restore marks every undestroyed key with the reason `restore`, clears the cached confirmations and audits each as `operator`, naming the operation the caller passes; `mark_all_app_keys_restored_with_operation` is the only form, the one without an operation having been removed (`crates/stratum-store/src/app_key.rs:1023`, `crates/stratum-store/src/app_key.rs:1053`, `crates/stratum-store/src/app_key.rs:1064`). A confirmation is not overwritten by a lower revision from the same signer boot (`crates/stratum-store/src/app_key.rs:969`). The remote half, where the signer holds the key, is FLOW-05.

**Why it is this way.** The contract lists the key's stored fields and its four transitions, orders every change by revision and requires every transition to be audited and conditional (`docs/expectations/step-3b.md:168`, `docs/expectations/step-3b.md:174`, `docs/expectations/step-3b.md:618`). E3b.4 requires keys restored disabled with the reason `restore` (`docs/expectations/step-3b.md:587`).

**Invariant:** a transition whose guard fails changes nothing and writes no audit record: `enable_app_key`, `disable_app_key`, `clear_app_key_disable_reason` and `mark_app_key_destroyed` return `InvalidTransition` before the audit append, and each update repeats the guard in its `WHERE` clause (`crates/stratum-store/src/app_key.rs:749`, `crates/stratum-store/src/app_key.rs:757`, `crates/stratum-store/src/app_key.rs:821`, `crates/stratum-store/src/app_key.rs:896`, `crates/stratum-store/src/app_key.rs:946`).

**Invariant:** a key that is destroyed, or that carries any disable reason, is stored disabled, and a destroyed key is never re-enabled: the table check refuses the combination and `enable_app_key` refuses a destroyed or pending key (`crates/stratum-store/src/schema.rs:332`, `crates/stratum-store/src/schema.rs:333`, `crates/stratum-store/src/app_key.rs:744`).

**Open:** `record_app_key` and `enable_app_key` check the owner's generation or the key's own state but not the owner's member state, so a key created for a suspended owner has no `suspension` reason and could be enabled; only the directory's join on the owner being `active` keeps it from being listed (`crates/stratum-store/src/app_key.rs:686`, `crates/stratum-store/src/app_key.rs:744`, `crates/stratum-store/src/app_key.rs:1147`).

## NODE-01.20 Which application keys the directory lists

```mermaid
flowchart TB
    G0["handle holds schema 4, else no keys<br/>crates/stratum-store/src/app_key.rs:1129"]
    K1["undestroyed, not pending destruction, enabled<br/>crates/stratum-store/src/app_key.rs:1138"]
    K2["no disable reason of any of the four kinds<br/>crates/stratum-store/src/app_key.rs:1141"]
    K3["signer confirmed enabled at exactly the current key revision<br/>crates/stratum-store/src/app_key.rs:1145"]
    K4["owner is active, in the key's generation<br/>crates/stratum-store/src/app_key.rs:1147"]
    K5["its application, if a row exists, is not disabled<br/>crates/stratum-store/src/app_key.rs:1149"]
    LI["listed with its owner, ordered by public key<br/>crates/stratum-store/src/app_key.rs:1150"]
    G0 --> K1 --> K2 --> K3 --> K4 --> K5 --> LI
```

**What it shows.** `directory_app_keys` is one query: a key is listed only when every step above holds, so a key the signer has not yet confirmed at the current revision is not published even though the store holds it enabled (`crates/stratum-store/src/app_key.rs:1128`). The joins to `installation` and `application` are left joins, so a key whose installation row does not exist is judged on the other conditions (`crates/stratum-store/src/app_key.rs:1136`, `crates/stratum-store/src/app_key.rs:1137`). A read-only handle on an older file lists nothing, because the tables do not exist there (`crates/stratum-store/src/app_key.rs:1129`).

**Why it is this way.** The directory carries `app_keys` for enabled keys only, and a key is listed after the signer has enabled it and the enable is confirmed, never before (`docs/expectations/step-3b.md:485`, `docs/expectations/step-3b.md:176`). The gate side of the list is NODE-04 and the custody side is FLOW-05.

**Invariant:** the listing cannot include a key whose confirmation is for an older revision: the comparison is to the key's own `key_rev` in the same row (`crates/stratum-store/src/app_key.rs:1146`).

## NODE-01.21 The Step 3b tables and the operations that now write them

```mermaid
flowchart TB
    subgraph app["application.rs"]
        AP["approve, insert approved<br/>crates/stratum-store/src/application.rs:306"]
        AW["withdraw and re-approve, guarded by state<br/>crates/stratum-store/src/application.rs:431"]
        AD["disable, final: reason application on keys,<br/>leases revoked, jobs cancelled<br/>crates/stratum-store/src/application.rs:547"]
    end
    subgraph inst["installation.rs"]
        IC["create with no key, pending_consent<br/>crates/stratum-store/src/installation.rs:696"]
        IA["attach key and one offered grant row per container<br/>crates/stratum-store/src/installation.rs:810"]
        IK["consent, combined hash in constant time<br/>crates/stratum-store/src/installation.rs:908"]
        IW["withdraw, cleanup, resume after restore<br/>crates/stratum-store/src/installation.rs:1026"]
    end
    subgraph jl["job.rs and lease.rs"]
        JC["create_job, skip_periods, eligible_jobs<br/>crates/stratum-store/src/job.rs:559"]
        LC["claim, start, record_result, end, expire<br/>crates/stratum-store/src/lease.rs:580"]
        RC["revoke_and_cancel, one function for every scope<br/>crates/stratum-store/src/lease.rs:411"]
    end
    LF["suspend and remove call revoke_and_cancel<br/>in the member transaction<br/>crates/stratum-store/src/lifecycle.rs:517"]
    AD --> RC
    IW --> RC
    LF --> RC
```

**What it shows.** Every transition is guarded by its source state in SQL, and a concurrent change is refused as an invalid transition (`crates/stratum-store/src/application.rs:439`). An installation is committed before its key exists, and the key and grant rows are attached by a separate system transaction (`crates/stratum-store/src/installation.rs:15`, `crates/stratum-store/src/installation.rs:756`). Revocation is one function over three scopes, installation, owner and application, revoking current leases and cancelling pending and running jobs with an audit record each (`crates/stratum-store/src/lease.rs:315`, `crates/stratum-store/src/lease.rs:435`, `crates/stratum-store/src/lease.rs:468`). The store parses no manifest and checks no image (`crates/stratum-store/src/application.rs:15`). Twenty new audit names are reserved (`crates/stratum-store/src/audit.rs:88`, `crates/stratum-store/src/audit.rs:129`). A member's removal now writes `installation.removed` for each of its open installations in the same transaction (`crates/stratum-store/src/lifecycle.rs:781`, `crates/stratum-store/src/installation.rs:615`).

**Why it is this way.** Revision 1 guards every lifecycle transition by its source state and generation (`docs/expectations/step-3b.md:803`); revision 2 adds no schema (`docs/expectations/step-3b.md:814`). ADR D06 has the intent committed before the external effect, here the signer's key (`docs/design/ADR.md:12`).

**Debt:** the schedule bounds and the eight-container limit are defined in the store and again in `stratum-node-core` (`crates/stratum-store/src/installation.rs:48`, `crates/stratum-store/src/installation.rs:51`).

**Drift (doc vs code):** the crate documentation still names schema version 3 as the current version (`crates/stratum-store/src/lib.rs:30`); it is 4 (`crates/stratum-store/src/schema.rs:38`).

## NODE-01.22 An installation's states

```mermaid
stateDiagram-v2
    [*] --> pending_consent: create, owner active, application approved, crates/stratum-store/src/installation.rs:696
    pending_consent --> pending_consent: key attached, grant offered, crates/stratum-store/src/installation.rs:800
    pending_consent --> active: consent with the combined hash, crates/stratum-store/src/installation.rs:916
    pending_consent --> withdrawn: withdraw, crates/stratum-store/src/installation.rs:1000
    active --> withdrawn: withdraw, crates/stratum-store/src/installation.rs:1000
    pending_consent --> removed: member removed, crates/stratum-store/src/installation.rs:603
    active --> removed: member removed, crates/stratum-store/src/installation.rs:603
    withdrawn --> [*]
    removed --> [*]
```

**What it shows.** `withdrawn` and `removed` are final, and a withdrawn installation stays withdrawn when its member is removed (`crates/stratum-store/src/installation.rs:13`). Consent needs a key and grant rows and the owner active in the installation's generation (`crates/stratum-store/src/installation.rs:898`, `crates/stratum-store/src/installation.rs:902`). Each grant row moves on its own, `offered`, `consented`, `withdrawn`, `cleanup_reported` (`crates/stratum-store/src/installation.rs:142`, `crates/stratum-store/src/installation.rs:1119`). Resume after a restore keeps the installation `active` and removes only the key's `restore` reason (`crates/stratum-store/src/installation.rs:1211`).

**Why it is this way.** The contract's installation table (`docs/expectations/step-3b.md:146`).

**Open:** the store accepts any workspace mode at create; refusing all but `none` is the controller's, until Step 3b-3 reserves slots (`crates/stratum-store/src/installation.rs:703`).
