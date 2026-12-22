---
id: FLOW-02
title: Backup and restore end to end
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D06, D08, D12, D13, D14]
sources:
  - ../stratum/crates/stratum-controller/src/api/admin.rs
  - ../stratum/crates/stratum-controller/src/api/error.rs
  - ../stratum/crates/stratum-controller/src/backup.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/fsutil.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/signer_client.rs
  - ../stratum/crates/stratum-controller/src/api/public.rs
  - ../stratum/crates/stratum-store/src/store.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/crates/stratum-store/src/snapshot.rs
  - ../stratum/crates/stratum-signer/src/signer.rs
  - ../stratum/crates/stratum-signer/src/backup.rs
  - ../stratum/crates/stratum-signer/src/custody.rs
  - ../stratum/crates/stratum-signer/src/export.rs
  - ../stratum/crates/stratum-node-config/src/schema.rs
  - ../stratum/crates/stratum-node-cli/src/session.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/07-backup-restore-purge-and-archive.md` (ND-07)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

A backup is one directory holding a `VACUUM INTO` snapshot of the store and the head configuration text, both encrypted to the backup recipients since format 3, the keystore export encrypted to the signer's post-quantum `age` recipients, a manifest signed by the node key and, on a node with pods, the pod archive (`crates/stratum-controller/src/backup.rs:72`, `crates/stratum-controller/src/backup.rs:88`). The controller holds no private key. It asks the signer process, over the signer's administration socket, for the encrypted keystore export and for the manifest signature (`crates/stratum-controller/src/signer_client.rs:385`, `crates/stratum-controller/src/signer_client.rs:365`), and it compares the keys the export names with the application keys the snapshot records before anything is published (`crates/stratum-controller/src/backup.rs:440`). Because the configuration and the administrator binding live in the store, the snapshot is the whole state boundary (`docs/expectations/step-1.md:36`). Restore is offline, run by `stratumd` against an empty state directory and an empty keys directory, and `verify-restore` is a separate proof, made against a running signer, that the restored keystore holds the node key and every application key and that the restored audit chain extends the backup's checkpoint.

This topic follows one backup from the signed request to the renamed directory (`crates/stratum-controller/src/api/admin.rs:186`), the client's checks on what comes back (`crates/stratum-node-cli/src/session.rs:429`), then restore (`crates/stratum-controller/src/restore.rs:709`), verify-restore (`crates/stratum-controller/src/restore.rs:1343`), the `restored` readiness flag, and the start-up clean-up of interrupted backups. The contract rows are E1.15 and E1.16 (`docs/expectations/step-1.md:57`, `docs/expectations/step-1.md:58`) and the 3b-1 custody and restore rules (`docs/expectations/step-3b.md:587`, `docs/expectations/step-3b.md:470`); ADR D08 owns the operational decision and D14 the post-quantum recipient rule (`docs/design/ADR.md:14`, `docs/design/ADR.md:46`).

Not covered: the store's snapshot publication internals beyond the boundary used here (NODE-01), the signer's key records and custody rules (FLOW-05), the quiesced path, pod archive and pod restore (FLOW-03), the member states a restore reinstates (FLOW-04), the whole Step 3 process layout (FLOW-06) and the container run book for restore (DEP-01).

## For the business

The operator can take a backup on demand with one command, but only after the node has two lists of post-quantum encryption keys: one set on the node's configuration, for the node's records, settings and pod files, and one set held by the key-custody process, for the node's keys. With either missing, the node refuses and says so, and asking again changes nothing. No private key is ever copied out unencrypted. Every backup is signed by the node, so a backup that has been tampered with, swapped, or taken from another node is refused at restore. Before a backup is published the node also checks that the keys held by the custody process are exactly the keys its own records name; if they differ, it refuses rather than store a backup whose keys do not match its data.

Restoring is a deliberate offline act into empty directories. The operator must name the node they expect; a backup is never trusted to say whose it is. Every application key comes back switched off, and stays off until its owner resumes it. After restoring, a second command, run against the restarted custody process, proves the restored keys really are the node's and that no history was cut off. Two costs are known: on a node without pods, a backup pauses every other request while it runs, and a crash at exactly the wrong moment can leave a complete backup that the node has no record of making.

## FLOW-02.1 The backup route, in the order it decides

```mermaid
flowchart TB
    IN["POST backup, signed<br/>crates/stratum-controller/src/api/admin.rs:186"]
    A1{"signature valid and signer<br/>is the administrator?<br/>crates/stratum-controller/src/api/admin.rs:189"}
    A2{"event ID already stored?<br/>crates/stratum-controller/src/api/admin.rs:190"}
    A3{"body names this node?<br/>crates/stratum-controller/src/api/admin.rs:194"}
    A4{"running config has<br/>an age recipient?<br/>crates/stratum-controller/src/api/admin.rs:199"}
    RF["record backup.refused once as the<br/>operation's stored result, build nothing<br/>crates/stratum-controller/src/api/admin.rs:203"]
    PD{"node has pods?<br/>crates/stratum-controller/src/api/admin.rs:217"}
    QP["quiesced path, see FLOW-03.5<br/>crates/stratum-controller/src/api/admin.rs:282"]
    KR{"key reconcile finished since start,<br/>or runs now and succeeds?<br/>crates/stratum-controller/src/api/admin.rs:218"}
    BLD["build and publish the directory<br/>crates/stratum-controller/src/api/admin.rs:243"]
    SR["signer has no export recipient:<br/>record backup.refused, once<br/>crates/stratum-controller/src/api/admin.rs:251"]
    KI["signer keys differ from the snapshot:<br/>409 keys_inconsistent<br/>crates/stratum-controller/src/api/admin.rs:262"]
    REC["record backup.created against<br/>the operation ID<br/>crates/stratum-controller/src/api/admin.rs:402"]
    Q{"store outcome<br/>crates/stratum-controller/src/api/admin.rs:405"}
    OK["200 directory, manifest, checkpoint"]
    SUR["retry or conflict: remove the<br/>directory just built<br/>crates/stratum-controller/src/api/admin.rs:411"]
    E401["401 or 403"]
    ST["stored response"]
    E403["403 another node"]
    E409["409 keys_inconsistent<br/>crates/stratum-controller/src/api/admin.rs:227"]
    IN --> A1
    A1 -- "no" --> E401
    A1 -- "yes" --> A2
    A2 -- "yes" --> ST
    A2 -- "no" --> A3
    A3 -- "no" --> E403
    A3 -- "yes" --> A4
    A4 -- "no" --> RF
    A4 -- "yes" --> PD
    PD -- "yes" --> QP
    PD -- "no" --> KR
    KR -- "no" --> E409
    KR -- "yes" --> BLD
    BLD --> SR
    BLD --> KI
    BLD --> REC --> Q
    Q -- "Fresh" --> OK
    Q -- "Replayed or conflict" --> SUR
```

**What it shows.** Authentication and the replay lookup come first; a missing configured recipient is recorded as the operation's stored result, so a retry returns the same refusal and grows nothing. A node without pods then makes sure the controller's key reconciliation with the signer has completed, builds the directory, and only afterwards asks the store to admit the operation ID. The signer's own refusal for want of an export recipient is recorded the same way as the configured-recipient refusal.

**Why it is this way.** E1.15 requires the refusal to be recorded once (`docs/expectations/step-1.md:57`), made a recorded operation rather than a bare audit append by a contract change (`docs/expectations/step-1.md:101`). The 3b-1 contract adds that a backup does not start before the key reconcile has run and aborts with `keys_inconsistent` when the signer's keys and the store disagree (`docs/expectations/step-3b.md:587`); the status is 409 (`crates/stratum-controller/src/api/error.rs:150`). The recipient list is read from the running configuration, and the field is `live` class so an applied recipient takes effect at once (`crates/stratum-node-config/src/schema.rs:488`).

**Debt:** the backup directory is built and published before `record_operation` decides replay or conflict (`crates/stratum-controller/src/api/admin.rs:243`, `crates/stratum-controller/src/api/admin.rs:402`); a retry under a fresh signature wastes a full build, and a crash between publishing and recording leaves one complete, valid but unrecorded backup directory. The handler's own documentation names this as accepted (`crates/stratum-controller/src/api/admin.rs:165`); it is the store-wide limit that external effects are not atomic with the replay record.

**Open:** on a node without pods the whole controller core is locked from authentication to the record (`crates/stratum-controller/src/api/admin.rs:187`, `crates/stratum-controller/src/api/admin.rs:271`), which is the only "write pause" that path has, and it covers the snapshot, two calls to the signer and the hashing of the snapshot file; each signer call has a 10 second timeout (`crates/stratum-controller/src/signer_client.rs:32`), but nothing bounds how long the snapshot and hashing can take on a large store. A node with pods releases the core lock before the build and pauses the gate instead (`crates/stratum-controller/src/api/admin.rs:273`, FLOW-03.5). Is an unbounded pause acceptable for a node without pods?

## FLOW-02.2 Building the directory

> **Superseded** by FLOW-02.10 at a2ca3af (frozen at ba06669).

```mermaid
sequenceDiagram
    autonumber
    participant BK as backup create<br/>crates/stratum-controller/src/backup.rs:261
    participant SN as snapshot write<br/>crates/stratum-store/src/snapshot.rs:31
    participant SB as SignerBridge<br/>crates/stratum-controller/src/signer_client.rs:86
    participant CU as custody export<br/>crates/stratum-signer/src/custody.rs:851
    participant FS as backup directory<br/>crates/stratum-controller/src/backup.rs:278
    BK->>BK: refuse until the key reconcile has finished (crates/stratum-controller/src/backup.rs:269)
    BK->>FS: create staging, dot-staging-backup-time-8hex (crates/stratum-controller/src/backup.rs:284)
    BK->>SN: VACUUM INTO staging stratum.db (crates/stratum-controller/src/backup.rs:290)
    SN->>SN: fill and switch to rollback journal (crates/stratum-store/src/snapshot.rs:254)
    BK->>BK: read node, head, head text, verified audit tail and application keys from the snapshot (crates/stratum-controller/src/backup.rs:208)
    BK->>FS: write stratum.toml from the snapshot's head text (crates/stratum-controller/src/backup.rs:299)
    BK->>SB: export the keystore (crates/stratum-controller/src/backup.rs:303)
    SB->>CU: POST export on the administration socket, no recipients sent (crates/stratum-controller/src/signer_client.rs:168)
    CU-->>SB: one age file to the signer's own recipients, and the key list (crates/stratum-signer/src/custody.rs:892)
    SB-->>BK: ciphertext, node, keys (crates/stratum-controller/src/backup.rs:314)
    BK->>BK: node and key set must equal the snapshot's (crates/stratum-controller/src/backup.rs:309)
    BK->>FS: write node-key.age (crates/stratum-controller/src/backup.rs:316)
    BK->>BK: hash and size the data files (crates/stratum-controller/src/backup.rs:337)
    BK->>SB: sign the manifest JSON (crates/stratum-controller/src/backup.rs:363)
    SB->>CU: POST node sign, backup manifest (crates/stratum-controller/src/signer_client.rs:148)
    CU-->>BK: kind 30078 event, d tag stratum backup-manifest v1 (crates/stratum-signer/src/custody.rs:785)
    BK->>FS: write manifest.json, sync staging (crates/stratum-controller/src/backup.rs:366)
    BK->>FS: rename staging to backup-time-8hex, then sync the directory (crates/stratum-controller/src/backup.rs:375)
```

**What it shows.** Every file is written inside a staging directory guarded for removal on any error, and one rename publishes the finished backup. The manifest's facts (node, head revision, audit checkpoint) are read back from the snapshot, not from the live store. The two signer calls are the only places a key is touched: an export that arrives already encrypted, and a signature over a manifest the controller built. A node with pods adds the pod archive between the key file and the hashing (FLOW-03.6).

**Why it is this way.** The contract wants the audit tail hash "taken from the snapshot itself" and no partial directory after an interrupted run (`docs/expectations/step-1.md:57`). The keystore reaches a backup only as the signer's export, so a key file left by a crash is never copied (`docs/expectations/step-1.md:99`, `docs/expectations/step-3b.md:587`). The export takes no recipients from the caller: the signer reads its own list from its keys directory (`docs/expectations/step-3b.md:329`).

**Invariant:** the manifest checkpoint is the snapshot's own verified audit tail (`crates/stratum-controller/src/backup.rs:267`, `crates/stratum-controller/src/backup.rs:483`), so the signed manifest commits to exactly the history inside the snapshot.

**Invariant:** the configuration crate and the signer refuse recipient lists at the same size, enforced at compile time (`crates/stratum-controller/src/backup.rs:17`); the signer refuses more than 32 (`crates/stratum-signer/src/backup.rs:157`).

**Invariant:** only post-quantum hybrid recipients can be encrypted to: the recipient type wraps `age::pq::Recipient` and nothing else (`crates/stratum-signer/src/backup.rs:59`), as ADR D14 requires (`docs/design/ADR.md:46`).

**Invariant:** two lists of recipients exist and both must be set: the configuration's `backup.age_recipients` protects the pod archive (`crates/stratum-controller/src/backup.rs:459`), and the signer's own `recipients` file protects the keystore export (`crates/stratum-signer/src/custody.rs:931`); a node with only one of them refuses to back up (`crates/stratum-controller/src/api/admin.rs:199`, `crates/stratum-signer/src/custody.rs:935`).

**Drift (contract vs code):** the contract says the store and the configuration go to the backup recipients (`docs/expectations/step-3b.md:475`); the code wrote the database snapshot and the configuration text as plain files and encrypted only the pod archive to those recipients (`create` in `crates/stratum-controller/src/backup.rs` at ba06669).

**Drift (schema text vs code):** the field description says the keystore is encrypted to `backup.age_recipients` in each backup (`crates/stratum-node-config/src/schema.rs:483`); the keystore is encrypted to the signer's own list, and a node without pods does not use the configured list for any encryption at all (`crates/stratum-signer/src/custody.rs:931`, `crates/stratum-controller/src/backup.rs:380`), though an empty list still refuses the backup (`crates/stratum-controller/src/api/admin.rs:199`).

## FLOW-02.3 What the operator's client checks in the response

```mermaid
flowchart TB
    IN["stratum backup<br/>crates/stratum-node-cli/src/session.rs:429"]
    P{"readyz node equals<br/>the pin, if given?<br/>crates/stratum-node-cli/src/session.rs:438"}
    S["sign and POST node and operation ID<br/>crates/stratum-node-cli/src/session.rs:446"]
    E{"manifest is a validly<br/>signed event?<br/>crates/stratum-node-cli/src/session.rs:449"}
    A{"author is the node DID?<br/>crates/stratum-node-cli/src/session.rs:452"}
    K{"kind is 30078?<br/>crates/stratum-node-cli/src/session.rs:459"}
    F{"content is stratum-backup,<br/>format version 1 or 2?<br/>crates/stratum-node-cli/src/session.rs:747"}
    N{"manifest names this node?<br/>crates/stratum-node-cli/src/session.rs:775"}
    C{"signed checkpoint equals<br/>the response checkpoint?<br/>crates/stratum-node-cli/src/session.rs:781"}
    L{"lists exactly the data files<br/>in order, the pod archive last<br/>when format 2?<br/>crates/stratum-node-cli/src/session.rs:791"}
    R["refused"]
    OK["print directory, checkpoint,<br/>revision, pod facts, manifest event<br/>crates/stratum-node-cli/src/session.rs:483"]
    IN --> P
    P -- "no" --> R
    P -- "yes" --> S --> E
    E -- "no" --> R
    E -- "yes" --> A
    A -- "no" --> R
    A -- "yes" --> K
    K -- "no" --> R
    K -- "yes" --> F
    F -- "no" --> R
    F -- "yes" --> N
    N -- "no" --> R
    N -- "yes" --> C
    C -- "no" --> R
    C -- "yes" --> L
    L -- "no" --> R
    L -- "yes" --> OK
```

**What it shows.** The client prints nothing until the manifest is shown to be the node's signed statement and the printed checkpoint is the signed one. The directory path it prints is the only unsigned fact (`crates/stratum-node-cli/src/session.rs:419`). It reads three manifest formats: version 1 for an older node without pods, version 2, which carries the pod archive facts, for an older node with pods, and version 3, which every new backup is, with the store and configuration encrypted and the pod archive present when the manifest says so (PUB-03.6).

**Why it is this way.** The checkpoint the operator keeps is what protects the audit prefix against someone who can rewrite the whole database (`docs/expectations/step-1.md:35`). The equality check between the signed and the reported checkpoint was added after the round-3 review. The client allows 15 minutes for the response (`crates/stratum-node-cli/src/session.rs:46`).

**Debt:** the client checks author, kind and content but not the manifest's `d` tag (`crates/stratum-node-cli/src/session.rs:452`, `crates/stratum-node-cli/src/session.rs:459`), whereas restore requires exactly `["d", stratum/backup-manifest/v1]` (`crates/stratum-signer/src/signer.rs:265`); a node-signed kind-30078 event of another purpose is refused only because its content does not parse as a manifest (`crates/stratum-node-cli/src/session.rs:747`).

**Invariant:** a retry with the same explicit operation ID after the outcome changed is a conflict, not a replay: a stored operation matches only on the same signer, request digest and action (`docs/expectations/step-1.md:121`), so the client mints a fresh ID unless the operator passes one (`crates/stratum-node-cli/src/session.rs:434`).

## FLOW-02.4 What restore refuses

```mermaid
flowchart TB
    S["stratumd restore<br/>crates/stratum-controller/src/restore.rs:709"]
    LK{"state directory lock free?<br/>crates/stratum-controller/src/restore.rs:727"}
    D{"destination absent or empty,<br/>parent exists?<br/>crates/stratum-controller/src/restore.rs:446"}
    I{"both identity files 0600, regular,<br/>a PQ age identity?<br/>crates/stratum-controller/src/restore.rs:424"}
    L{"backup is a directory of exactly the four regular<br/>files of one format, 3 or older, and at most the pod archive?<br/>crates/stratum-controller/src/restore.rs:496"}
    CP{"each copied into staging without<br/>following links, size-bounded?<br/>crates/stratum-controller/src/restore.rs:889"}
    MS{"manifest signed by the expected DID,<br/>purpose tag, format, node?<br/>crates/stratum-controller/src/restore.rs:625"}
    MF{"manifest lists the data files once,<br/>sizes and hashes match the copies?<br/>crates/stratum-controller/src/restore.rs:922"}
    KD{"keystore export decrypts with the signer identity<br/>and the node key is the expected DID?<br/>crates/stratum-controller/src/restore.rs:754"}
    US{"format 3: store and configuration decrypt<br/>with the backup identity, size-bounded?<br/>crates/stratum-controller/src/restore.rs:764"}
    SC{"snapshot node, audit tail equals checkpoint,<br/>head equals revision, toml equals head text?<br/>crates/stratum-controller/src/restore.rs:1118"}
    KS{"keys in the keystore equal the<br/>snapshot's undestroyed keys?<br/>crates/stratum-controller/src/restore.rs:782"}
    OK["install, see FLOW-02.5 and FLOW-03.7"]
    R["refused, exit 1, destination untouched,<br/>staging removed<br/>crates/stratum-controller/src/main.rs:504"]
    S --> LK
    LK -- "no" --> R
    LK -- "yes" --> D
    D -- "no" --> R
    D -- "yes" --> I
    I -- "no" --> R
    I -- "yes" --> L
    L -- "no" --> R
    L -- "yes" --> CP
    CP -- "no" --> R
    CP -- "yes" --> MS
    MS -- "no" --> R
    MS -- "yes" --> MF
    MF -- "no" --> R
    MF -- "yes" --> KD
    KD -- "no" --> R
    KD -- "yes" --> US
    US -- "no" --> R
    US -- "yes" --> SC
    SC -- "no" --> R
    SC -- "yes" --> KS
    KS -- "no" --> R
    KS -- "yes" --> OK
```

**What it shows.** Every check runs on copies inside a private staging directory next to the destination, so the source can change during the copy without bypassing the hash check. The expected node DID comes from the operator's command line and is compared with the manifest signer, the manifest content, the decrypted node key and the snapshot. Restore takes two identity files and both are required, even when they are the same file: the backup identity decrypts the store, the configuration and the pod archive, and the signer identity decrypts the keystore export (`crates/stratum-controller/src/main.rs:138`, `crates/stratum-controller/src/main.rs:143`, `crates/stratum-controller/src/restore.rs:733`, `crates/stratum-controller/src/restore.rs:734`). Formats 1 and 2, with a plain store and configuration, are still read (`crates/stratum-controller/src/restore.rs:911`). The pod destination checks, the pod archive and the member count rule are FLOW-03.7.

**Why it is this way.** E1.16 lists the rejections and requires the destination untouched on failure (`docs/expectations/step-1.md:58`); the contract fixes that a DID read only from the backup proves nothing (`docs/expectations/step-1.md:36`). A restored snapshot's tail must equal the manifest checkpoint because the backup is exactly that state (`docs/expectations/step-1.md:118`). The 3b-1 contract takes the store and the keystore together: the keys the export names must be the keys the snapshot records, and restore takes an identity for each set of recipients (`docs/expectations/step-3b.md:474`, `docs/expectations/step-3b.md:475`). The state lock is the one `serve` and `purge` take, so none runs beside another (`docs/expectations/step-3a.md:172`).

**Invariant:** a symbolic link or a FIFO swapped into the backup cannot redirect or stall the copy: the source is opened with `O_NOFOLLOW` and `O_NONBLOCK` and checked on the descriptor (`crates/stratum-controller/src/fsutil.rs:164`, `crates/stratum-controller/src/fsutil.rs:175`).

**Invariant:** the encrypted keystore is bounded before `age` parses it, by length and by header stanza count (`crates/stratum-signer/src/export.rs:228`, `crates/stratum-signer/src/backup.rs:233`).

## FLOW-02.5 Installing the restored state

```mermaid
sequenceDiagram
    autonumber
    participant RS as restore with pods<br/>crates/stratum-controller/src/restore.rs:709
    participant KY as StagedKeystore install_into<br/>crates/stratum-signer/src/export.rs:152
    participant SS as finish_staged_store<br/>crates/stratum-controller/src/restore.rs:1166
    participant IN as install<br/>crates/stratum-controller/src/restore.rs:1100
    participant MN as stratumd main<br/>crates/stratum-controller/src/main.rs:471
    RS->>RS: move the snapshot into staging state as stratum.db (crates/stratum-controller/src/restore.rs:811)
    RS->>SS: open the staged store (crates/stratum-controller/src/restore.rs:816)
    SS->>SS: delete every challenge, audit the count (crates/stratum-store/src/store.rs:600)
    SS->>SS: disable every undestroyed application key with reason restore, revision plus one, each record naming the manifest event as its operation (crates/stratum-controller/src/restore.rs:1181)
    SS->>SS: append node.restored with manifest event and checkpoint (crates/stratum-controller/src/restore.rs:1195)
    RS->>RS: project stratum.toml, sync state, staging and parent (crates/stratum-controller/src/restore.rs:817)
    RS->>KY: install into the empty keys directory, keys disabled, node key, then marker (crates/stratum-controller/src/restore.rs:829)
    RS->>IN: rename staged state onto the destination, the commit point (crates/stratum-controller/src/restore.rs:842)
    IN->>IN: sync the parent directory (crates/stratum-controller/src/restore.rs:1108)
    IN-->>RS: Durable, or Unconfirmed if that sync failed (crates/stratum-controller/src/restore.rs:1110)
    RS-->>MN: report, or InstalledUnconfirmed (crates/stratum-controller/src/restore.rs:853)
    RS->>RS: on any other error remove the installed key files again (crates/stratum-controller/src/restore.rs:857)
    MN->>MN: exit 0, or exit 3 installed durability not confirmed (crates/stratum-controller/src/main.rs:502)
```

**What it shows.** The staged state is completed (challenges expired, application keys disabled in the store, restore record appended, projection written) before the keystore is written and before a single rename installs the state. The keystore install writes the application keys first, then the node key, then the version marker, so an interrupted install leaves no marker and the signer refuses to serve it (`crates/stratum-signer/src/export.rs:159`, `crates/stratum-signer/src/export.rs:176`). Only a failure of the sync after the rename produces the one exception to "destination untouched": exit status 3. If the commit fails before the rename, the key files just written are removed again.

**Why it is this way.** E1.16 requires challenges expired and the replay table kept (`docs/expectations/step-1.md:58`); expiring outstanding challenges closes any bootstrap state carried in the snapshot, and keeping the replay table means a request recorded before the backup still returns its stored response and executes nothing (`crates/stratum-store/src/store.rs:587`). Every restored application key carries the reason `restore` and stays disabled until its owner resumes it (`docs/expectations/step-3b.md:473`). The store method that does it now takes the restore's own identifier, the hex ID of the manifest event that `node.restored` also names, and writes it into every `key.disabled` record; the form without an operation is gone (`crates/stratum-controller/src/restore.rs:1179`, `crates/stratum-store/src/app_key.rs:1023`, `crates/stratum-store/src/app_key.rs:1059`); the store and the keystore apply the same revision step so they stay equal (`crates/stratum-signer/src/export.rs:161`). The round-3 review (A21) found the post-rename sync failure was reported as a refusal although the destination had changed; it is now its own outcome (`crates/stratum-controller/src/restore.rs:224`).

**Invariant:** the replay table survives restore: only the challenge table is cleared (`crates/stratum-store/src/store.rs:600`).

**Invariant:** the restored keystore can never be merged into an existing one: installation refuses any keys directory that holds a key, a marker or another entry besides a recipients file, and writes nothing then (`crates/stratum-signer/src/export.rs:154`, `crates/stratum-signer/src/export.rs:155`).

**Invariant:** no restored application key is enabled on arrival: the keystore writes each one `Disabled` (`crates/stratum-signer/src/export.rs:160`) and the store clears `enabled` for each (`crates/stratum-store/src/app_key.rs:1053`).

## FLOW-02.6 verify-restore

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator
    participant VR as verify restore with pods<br/>crates/stratum-controller/src/restore.rs:1343
    participant SG as custody answer_challenge<br/>crates/stratum-signer/src/custody.rs:894
    participant ST as Store<br/>crates/stratum-store/src/store.rs:1069
    OP->>VR: state dir, signer socket, expected node DID, backup, pod data dir (crates/stratum-controller/src/main.rs:338)
    VR->>SG: list keys, the node must be the expected DID, no damaged record (crates/stratum-controller/src/restore.rs:1351)
    VR->>VR: read and verify the backup manifest, take its checkpoint (crates/stratum-controller/src/restore.rs:1372)
    VR->>ST: store must record the expected node (crates/stratum-controller/src/restore.rs:1380)
    VR->>ST: audit chain must extend the checkpoint (crates/stratum-controller/src/restore.rs:1384)
    VR->>VR: store's undestroyed keys must equal the signer's list (crates/stratum-controller/src/restore.rs:1390)
    VR->>SG: challenge the node key, then every application key, with a fresh 32-byte value (crates/stratum-controller/src/restore.rs:1394)
    SG-->>VR: kind 30078 event with the restore-proof d tag (crates/stratum-signer/src/custody.rs:994)
    VR->>VR: reparse and verify each proof for its own DID (crates/stratum-controller/src/restore.rs:1304)
    VR-->>OP: verified, members, installations with state and reasons (crates/stratum-controller/src/main.rs:346)
```

**What it shows.** The running signer answers a random challenge with the node key and with each application key, under a purpose tag no manifest can carry, and the restored chain is checked to extend, not equal, the manifest checkpoint. The report lists every member with state and generation and every restored installation with its owner, state and reasons, so the administrator can see what the backup held (`crates/stratum-controller/src/main.rs:352`, `crates/stratum-controller/src/main.rs:353`). The pod directory checks that follow are FLOW-03.9.

**Why it is this way.** E1.16 asks for a fresh domain-separated challenge and an extends check, because restore itself appends records and equality would fail every valid restore (`docs/expectations/step-1.md:58`, `docs/expectations/step-1.md:100`). The 3b-1 contract extends the challenge to every application key and lets a disabled key still answer, so a restored keystore can prove it is present (`docs/expectations/step-3b.md:476`, `crates/stratum-signer/src/custody.rs:881`). Distinct `d` tags for manifests and proofs mean neither can be passed off as the other (`crates/stratum-signer/src/signer.rs:16`, `crates/stratum-signer/src/signer.rs:22`).

**Invariant:** the proof is made by the signer process and checked in the verify process, so it shows that the keystore the signer serves holds each expected key, not that any remote party holds it (`crates/stratum-signer/src/custody.rs:894`, `crates/stratum-controller/src/restore.rs:1304`).

**Invariant:** a destroyed key is never challenged and never compared with the signer's list: the store side takes only undestroyed keys and the signer answers an unknown key for a destroyed one (`crates/stratum-controller/src/restore.rs:1387`, `crates/stratum-signer/src/custody.rs:908`). Since the 3b-1 review (S08) the report still lists a destroyed key's installation, marked destroyed and never enabled, so the count of installations includes it (`crates/stratum-controller/src/restore.rs:1409`, `crates/stratum-controller/src/restore.rs:1420`).

**Open:** nothing in `stratumd serve` requires that `verify-restore` has passed before a restored state directory is served (`crates/stratum-controller/src/boot.rs:150`); ADR D08 makes passing it the condition for re-enabling federation egress (`docs/design/ADR.md:14`), which Step 1 does not have. Is running it before serving an operator duty only?

## FLOW-02.7 The `restored` readiness flag

```mermaid
stateDiagram-v2
    [*] --> NotRestored: fresh volume
    NotRestored --> Restored: restore appends node.restored
    Restored --> Restored: restart recomputes from the audit log
    Restored --> NotRestored: a configuration apply commits
    NotRestored --> NotRestored: restart recomputes from the audit log
    note right of Restored
        derived at boot, crates/stratum-controller/src/boot.rs:484
        reported, crates/stratum-controller/src/api/public.rs:140
        cleared on apply, crates/stratum-controller/src/api/admin.rs:118
    end note
```

**What it shows.** `/readyz` says `restored: true` from a restore until the next applied configuration. The value is recomputed at every start from the audit log, by comparing the last `node.restored` record with the last `config.applied` record.

**Why it is this way.** ADR D08 needs a restored node to say so, and deriving the flag from the audit log needs no new stored state (`docs/expectations/step-1.md:116`, `docs/expectations/step-1.md:147`).

**Invariant:** the flag survives restarts because it is computed from records in the hash-chained log, not held in memory (`crates/stratum-controller/src/boot.rs:237`).

## FLOW-02.8 Start-up clean-up of interrupted backups

> **Superseded** by FLOW-02.9 at ba06669 (frozen at d93cefc).

```mermaid
flowchart TB
    B["boot, after the store and key<br/>crates/stratum-controller/src/boot.rs:189"]
    O{"backup dir owned by this user<br/>and not group or other writable?<br/>crates/stratum-controller/src/boot.rs:282"}
    W["warn, remove nothing<br/>crates/stratum-controller/src/boot.rs:283"]
    E["each entry<br/>crates/stratum-controller/src/boot.rs:291"]
    N{"name is exactly dot-staging-backup-<br/>digits-8 hex?<br/>crates/stratum-controller/src/boot.rs:247"}
    K["skip"]
    D{"a directory, not a link,<br/>owned by this user?<br/>crates/stratum-controller/src/boot.rs:298"}
    RM["remove it<br/>crates/stratum-controller/src/boot.rs:304"]
    B --> O
    O -- "no" --> W
    O -- "yes" --> E --> N
    N -- "no" --> K
    N -- "yes" --> D
    D -- "no" --> K
    D -- "yes" --> RM
```

**What it shows.** At start the controller deletes only directories whose names match the exact staging pattern a backup creates, that it owns, inside a backup directory nobody else can write.

**Why it is this way.** The round-3 review (A22) found boot deleted every `.staging-` entry, including unrelated ones and, in a shared writable directory, an operator backup renamed by another user (`crates/stratum-controller/src/boot.rs:432`). The fix narrowed the match; the suggested lock between backup and clean-up was not added.

**Open:** there is still no lock between a running backup's staging directory (`crates/stratum-controller/src/backup.rs:400`) and the start-up clean-up (`crates/stratum-controller/src/boot.rs:438`); a second controller started on the same state while the first is mid-backup would delete the live staging directory and the first backup would fail. Is a second controller on one state directory a case Step 1 must survive, given E1.11 already tests concurrent starts?

**Drift (ADR D08 vs contract):** ADR D08 describes the backup as `stratum backup` with a brief write pause, the pod volume, public bindings and a `backup-manifest.json`, restored by `stratum restore` and checked by `stratum verify-restore` (`docs/design/ADR.md:14`); the contract and code have a `manifest.json` in a four-file directory (`docs/expectations/step-1.md:157`, `crates/stratum-controller/src/backup.rs:59`) and moved restore and verify-restore into `stratumd` (`docs/expectations/step-1.md:98`, `crates/stratum-controller/src/main.rs:124`).

## FLOW-02.9 Start-up clean-up of interrupted backups

```mermaid
flowchart TB
    LK["state directory lock taken before boot<br/>crates/stratum-controller/src/server.rs:826"]
    B["boot, after the store and signer<br/>crates/stratum-controller/src/boot.rs:250"]
    O{"backup dir owned by this user<br/>and not group or other writable?<br/>crates/stratum-controller/src/boot.rs:449"}
    W["warn, remove nothing<br/>crates/stratum-controller/src/boot.rs:450"]
    E["each entry<br/>crates/stratum-controller/src/boot.rs:458"]
    N{"name is exactly dot-staging-backup- or archive-<br/>digits-8 hex?<br/>crates/stratum-controller/src/boot.rs:414"}
    K["skip"]
    D{"a directory, not a link,<br/>owned by this user?<br/>crates/stratum-controller/src/boot.rs:465"}
    RM["remove it<br/>crates/stratum-controller/src/boot.rs:471"]
    SS["before the store opens: remove every regular file<br/>named dot-backup-snapshot in the state directory<br/>crates/stratum-controller/src/boot.rs:167"]
    LK --> SS --> B --> O
    O -- "no" --> W
    O -- "yes" --> E --> N
    N -- "no" --> K
    N -- "yes" --> D
    D -- "no" --> K
    D -- "yes" --> RM
```

**What it shows.** At start the controller deletes only directories whose names match the exact staging pattern a backup or an archive creates, that it owns, inside a backup directory nobody else can write. Since format 3 it also deletes the plaintext store snapshot an interrupted backup left in the state directory, matched by its prefix and only when it is a regular file (`crates/stratum-controller/src/backup.rs:316`, `crates/stratum-controller/src/backup.rs:83`). It runs after the state directory lock is held, before the node serves any request.

**Why it is this way.** The round-3 review (A22) found boot deleted every `.staging-` entry, including unrelated ones and, in a shared writable directory, an operator backup renamed by another user (`crates/stratum-controller/src/boot.rs:432`). The fix narrowed the match; the match now also covers the administrator's member archive, which stages in the same directory (`crates/stratum-controller/src/boot.rs:416`, `crates/stratum-controller/src/boot.rs:417`).

**Invariant:** a running backup's staging directory is never removed by a second controller on the same state: `serve`, `restore` and `purge` take one exclusive lock on the state directory, and the lock is taken before boot touches anything (`crates/stratum-controller/src/server.rs:920`, `crates/stratum-controller/src/server.rs:931`, `docs/expectations/step-3a.md:172`). The clean-up itself runs once, before the listeners start, so it cannot meet a backup of its own process (`crates/stratum-controller/src/server.rs:827`).

**Open:** the lock is per state directory, and the backup directory is a configured path (`crates/stratum-node-config/src/schema.rs:470`); two nodes whose configurations name one backup directory would each clean the other's staging at start, and nothing refuses that configuration. Is a shared backup directory a case to support?

**Drift (ADR D08 vs code):** ADR D08 lists the backup as the snapshot, `stratum.toml`, public bindings, the pod volume and the keystore export (`docs/design/ADR.md:14`); the backup directory holds the snapshot, the configuration text, the keystore export, the manifest and the pod archive, and no file of public bindings (`crates/stratum-controller/src/backup.rs:68`, `crates/stratum-controller/src/backup.rs:88`). D08 also calls the write pause brief; it lasts as long as the snapshot, the archive of every pod and the record (`docs/design/ADR.md:14`, `crates/stratum-controller/src/api/admin.rs:312`, FLOW-03.5).

## FLOW-02.10 Building the directory, backup format 3

```mermaid
sequenceDiagram
    autonumber
    participant BK as backup create<br/>crates/stratum-controller/src/backup.rs:377
    participant SN as snapshot write<br/>crates/stratum-store/src/snapshot.rs:31
    participant SD as state directory<br/>crates/stratum-controller/src/backup.rs:405
    participant SB as SignerBridge<br/>crates/stratum-controller/src/signer_client.rs:104
    participant CU as custody export<br/>crates/stratum-signer/src/custody.rs:930
    participant FS as backup directory<br/>crates/stratum-controller/src/backup.rs:394
    BK->>BK: refuse until the key reconcile has finished (crates/stratum-controller/src/backup.rs:385)
    BK->>FS: create staging, dot-staging-backup-time-8hex (crates/stratum-controller/src/backup.rs:400)
    BK->>SN: VACUUM INTO a dot-backup-snapshot file beside the live store (crates/stratum-controller/src/backup.rs:410)
    SN->>SD: plaintext snapshot, removed on any error by a guard (crates/stratum-controller/src/backup.rs:409)
    BK->>BK: read node, head, head text, verified audit tail and application keys from the snapshot (crates/stratum-controller/src/backup.rs:411)
    BK->>FS: encrypt the snapshot to the backup recipients as stratum.db.age (crates/stratum-controller/src/backup.rs:418)
    BK->>SD: remove the plaintext snapshot (crates/stratum-controller/src/backup.rs:424)
    BK->>FS: encrypt the head text to the backup recipients as stratum.toml.age (crates/stratum-controller/src/backup.rs:427)
    BK->>SB: export the keystore (crates/stratum-controller/src/backup.rs:434)
    SB->>CU: POST export on the administration socket, no recipients sent (crates/stratum-controller/src/signer_client.rs:385)
    CU-->>SB: one age file to the signer's own recipients, their public values and the key list (crates/stratum-signer/src/custody.rs:971)
    BK->>BK: node and key set must equal the snapshot's (crates/stratum-controller/src/backup.rs:440)
    BK->>FS: write node-key.age (crates/stratum-controller/src/backup.rs:447)
    BK->>BK: hash and size the data files (crates/stratum-controller/src/backup.rs:470)
    BK->>SB: sign the format 3 manifest, with keystore_recipients (crates/stratum-controller/src/backup.rs:479)
    SB->>CU: POST node sign, backup manifest (crates/stratum-controller/src/signer_client.rs:365)
    CU-->>BK: kind 30078 event, d tag stratum backup-manifest v1 (crates/stratum-signer/src/custody.rs:864)
    BK->>FS: write manifest.json, sync staging (crates/stratum-controller/src/backup.rs:494)
    BK->>FS: rename staging to backup-time-8hex, then sync the directory (crates/stratum-controller/src/backup.rs:503)
```

**What it shows.** A new backup is format 3. It holds `stratum.db.age`, `stratum.toml.age`, `node-key.age` and `manifest.json`, with `pods.tar.zst.age` added on a node with pods, and the manifest lists them in that order (`crates/stratum-controller/src/backup.rs:47`, `crates/stratum-controller/src/backup.rs:72`, `crates/stratum-controller/src/backup.rs:449`). The store snapshot is taken in the state directory, not the backup directory, read back there, encrypted into staging and removed. The backup volume therefore never holds the store unencrypted, at the cost of a second store copy on the state volume while a backup runs (`crates/stratum-controller/src/backup.rs:347`). The configuration text is encrypted the same way. Both use the signer crate's `age` stream writer, the one the pod archive already uses (`crates/stratum-controller/src/backup.rs:306`). The manifest now records the public values of the recipients the keystore export was sealed to (`crates/stratum-controller/src/backup.rs:489`, `crates/stratum-signer/src/custody.rs:973`).

**Why it is this way.** The contract sends the store, the configuration and the pod data to the backup recipients and the keystore to the signer's (`docs/expectations/step-3b.md:475`); the 3b-1 review found the store and configuration written in plain text and the code now follows the contract. The export still takes no recipients from the caller (`docs/expectations/step-3b.md:329`). A snapshot left by a crash between the snapshot and its removal is deleted at the next start (`crates/stratum-controller/src/boot.rs:167`, `crates/stratum-controller/src/backup.rs:316`).

**Invariant:** the manifest checkpoint is the snapshot's own verified audit tail (`crates/stratum-controller/src/backup.rs:267`, `crates/stratum-controller/src/backup.rs:483`), so the signed manifest commits to exactly the history inside the snapshot.

**Invariant:** two lists of recipients exist and both must be set: the configuration's `backup.age_recipients` protects the store, the configuration and the pod archive (`crates/stratum-controller/src/backup.rs:418`, `crates/stratum-controller/src/backup.rs:427`, `crates/stratum-controller/src/backup.rs:459`), and the signer's own `recipients` file protects the keystore export (`crates/stratum-signer/src/custody.rs:931`); a node with only one of them refuses to back up (`crates/stratum-controller/src/api/admin.rs:199`, `crates/stratum-signer/src/custody.rs:935`).

**Drift (schema text vs code):** the field description says `backup.age_recipients` are the keys "the keystore is encrypted to in each backup" (`crates/stratum-node-config/src/schema.rs:483`); the keystore goes to the signer's own list, and the configured list encrypts the store, the configuration and the pod archive (`crates/stratum-signer/src/custody.rs:931`, `crates/stratum-controller/src/backup.rs:418`).
