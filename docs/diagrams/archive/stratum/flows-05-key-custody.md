---
id: FLOW-05
title: Key custody behind the signer end to end
area: stratum
governing: [../stratum/docs/expectations/step-3b.md, ../stratum/docs/expectations/step-1.md, ../stratum/docs/design/ADR.md]
adrs: [D05, D08, D12, D14]
sources:
  - ../stratum/crates/stratum-signer/src/custody.rs
  - ../stratum/crates/stratum-signer/src/server.rs
  - ../stratum/crates/stratum-signer/src/wire.rs
  - ../stratum/crates/stratum-signer/src/export.rs
  - ../stratum/crates/stratum-signer/src/keys.rs
  - ../stratum/crates/stratum-signer/src/keymove.rs
  - ../stratum/crates/stratum-signer/src/main.rs
  - ../stratum/crates/stratum-controller/src/signer_client.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/backup.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/api/public.rs
  - ../stratum/crates/stratum-controller/src/api/admin.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/keysync.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/deploy/compose.yml
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/evidence/step-3/signer-build.md
  - ../stratum/docs/evidence/step-3/step-3b1-build.md
  - ../stratum/docs/evidence/step-3/review-fixes-3b1-controller.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/06-key-custody-the-signer.md` (ND-06) and `docs/diagrams/estate/07-keys-and-cryptography-inventory.md` (ES-07)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

In Step 3b-1 the controller holds no private key. Every node signature, the encrypted keystore export, every restore challenge and every application key operation goes over `signer-admin.sock` to `stratum-signer` (`crates/stratum-controller/src/signer_client.rs:4`). The store owns each application key's desired state, its disable reasons and its rising key revision, and caches the last state the signer confirmed; the signer knows only enabled or disabled at a revision (`crates/stratum-store/src/app_key.rs:5`). This topic follows custody across those three parts: who may reach which socket, how the controller settles the node identity and reconciles keys at start, how revisions and confirmations travel, how signing windows survive a signer restart, how a backup carries the keystore only as the signer's own export, how a restore brings every key back disabled, how `verify-restore` proves the keys are present, and how `keymove` moves a Step 3a node key out of the `state` volume.

The governing contract is the 3b-1 part of Step 3b: the application key lifecycle, the custody design choices and the restore rules (`docs/expectations/step-3b.md:168`, `docs/expectations/step-3b.md:321`, `docs/expectations/step-3b.md:470`), accepted by E3b.1 to E3b.4 (`docs/expectations/step-3b.md:584`, `docs/expectations/step-3b.md:587`). Only what 3b-1 builds is drawn. There is no pod proxy, no lease and no installation flow yet (`docs/expectations/step-3b.md:779`): keys are created and enabled only by a test fixture on the controller (`crates/stratum-controller/src/server.rs:619`), windows are opened only by the fixture helpers and reopened by the controller's signer bridge, and nothing in the deployment calls `signer-app.sock`.

Not covered here: the signer's internals, its sockets, keystore format, revision rules and `keymove` steps (NODE-02); the controller's boot order and server state (NODE-03); the store's `app_key` table and migrations (NODE-01); the backup directory, manifest and restore staging (FLOW-02); the gate's use of `app_keys` (NODE-04); and the Compose services in full (DEP-01).

## For the business

The keys that let the node and its applications act sit in one locked room, the signer, which the main service can only knock on. The main service records what each application key should be doing; the signer records what it is actually doing; and the node only advertises an application key once the signer has confirmed it is switched on at the latest instruction.

A backup holds the keys only in the form the signer chooses to hand out: encrypted to recovery keys the administrator set on the signer itself. The rest of the backup is encrypted to the backup's own recovery keys, which may be the same. After a restore every application key comes back switched off, and a check command proves the restored signer really holds the node key and every application key. In this part of Step 3b nobody can switch a restored key back on: that is the owner's action, which arrives with installations in the next part.

Moving an existing node to this design is a one-off step run with the node stopped. If the signer is started before that step, it makes a new identity and the move refuses until someone removes it by hand.

## FLOW-05.1 Who holds what and who may call which socket

> **Superseded** by FLOW-07.1 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph SIG["signer service, no network<br/>deploy/compose.yml:108"]
        S["stratum-signer serve<br/>deploy/compose.yml:112"]
    end
    KEYS[("keys volume<br/>deploy/compose.yml:122")]
    ADM[("signer-admin volume<br/>signer-admin.sock<br/>deploy/compose.yml:123")]
    APPV[("signer-app volume<br/>signer-app.sock<br/>deploy/compose.yml:124")]
    NODE["node service, the controller,<br/>signer-admin read-only, never keys<br/>deploy/compose.yml:89"]
    RCP["signer-recipients one-off, no network<br/>deploy/compose.yml:256"]
    KM["keymove one-off, state and keys<br/>deploy/compose.yml:282"]
    RST["restore one-off, state, keys, pods<br/>deploy/compose.yml:227"]
    NONE["no caller in 3b-1,<br/>the pod proxy joins in 3b-2"]
    S --> KEYS
    S --> ADM
    S --> APPV
    NODE -- "all node signatures, export, challenges, key operations" --> ADM
    RCP --> KEYS
    KM --> KEYS
    RST --> KEYS
    NONE -.-> APPV
```

**What it shows.** Only the signer and three offline one-offs mount `keys`; only the controller mounts `signer-admin` besides the signer, read-only, since a connect needs no write (`deploy/compose.yml:102`, `deploy/compose.yml:147`). Both sockets have mode `0600` and every node service runs as one user, so who may call a socket is decided by which volume a service mounts (`crates/stratum-signer/src/server.rs:34`). The routes each socket serves, and that each is 404 on the other, are NODE-02's (`crates/stratum-signer/src/server.rs:390`, `crates/stratum-signer/src/server.rs:446`).

**Why it is this way.** E3b.33 tables the mounts: no service but the signer mounts `keys`, none but the controller `signer-admin`, none but the proxy `signer-app` (`docs/expectations/step-3b.md:621`); E3b.4 makes custody "only the signer mounts `keys`" and no route returns private key material (`docs/expectations/step-3b.md:587`).

**Invariant:** no answer on either socket carries a private key: the largest, the export, carries ciphertext and public values only (`crates/stratum-signer/src/wire.rs:511`).

**Open:** the application socket is built and mounted by the signer alone in 3b-1 (`deploy/compose.yml:151`); its only intended caller, the pod proxy, is a 3b-2 service, so in this part the socket's checks are exercised by tests and the direct-signing harness, not by any deployed process (`docs/evidence/step-3/step-3b1-build.md:35`).

## FLOW-05.2 The node identity and the key reconcile at controller start

```mermaid
sequenceDiagram
    participant B as boot
    participant S as signer
    participant ST as store
    B->>B: legacy_key_material and the controller's own scan of state, refuse if any (crates/stratum-controller/src/boot.rs:165)
    B->>ST: open the store, read the recorded node DID (crates/stratum-controller/src/boot.rs:187)
    B->>S: GET /v1/keys over signer-admin.sock (crates/stratum-controller/src/boot.rs:270)
    S-->>B: boot, node, keys, damaged (crates/stratum-signer/src/custody.rs:721)
    alt recorded and different
        B->>B: NodeDidConflict, refuse to start (crates/stratum-controller/src/boot.rs:275)
    else none recorded
        B->>ST: set_node_did_if_absent with the signer's node key (crates/stratum-controller/src/boot.rs:279)
    end
    B->>B: SignerBridge with that node and boot (crates/stratum-controller/src/boot.rs:291)
    B->>S: reconcile_keys (crates/stratum-controller/src/boot.rs:292)
    alt signer unreachable or reconcile failed, and the store already names the node
        B->>B: bridge on the recorded DID with no boot, start anyway (crates/stratum-controller/src/boot.rs:193)
    else the same on a first start
        B->>B: refuse to start (crates/stratum-controller/src/boot.rs:204)
    end
    B->>B: not clean or not reached, mark degraded signer (crates/stratum-controller/src/boot.rs:209)
```

**What it shows.** The controller never opens a keystore. It refuses to start while any version 1 key file, temporary secret or other file that looks like key material remains in `state`, takes the node identity from the signer's key list, records it on a fresh store or compares it with the recorded one, then reconciles application keys. A signer that cannot be reached stops only a first start (`crates/stratum-controller/src/boot.rs:204`). Once the store names the node, the controller starts without the signer: the bridge holds the recorded DID and no boot identifier (`crates/stratum-controller/src/boot.rs:200`), `signer` stays in the readiness `degraded` set, and `/readyz` answers 503 `degraded` with the signer unreachable until the key sync worker reconciles (`crates/stratum-controller/src/api/public.rs:100`, `crates/stratum-controller/src/api/public.rs:120`). A different node key at the signer is still a refusal, since `NodeDidConflict` is not a signer error. A reconcile that leaves keys missing from the signer or damaged files only degrades readiness (`crates/stratum-controller/src/signer_client.rs:86`).

**Why it is this way.** E1.11 still holds, a store recording a node DID refuses a different key and generates nothing (`docs/expectations/step-1.md:53`); E3b.3 adds the start refusal (`docs/expectations/step-3b.md:586`); the contract has the controller reconcile against what the signer reports at every start (`docs/expectations/step-3b.md:181`); and E3b.35a has `/readyz` report whether the signer is reachable (`docs/expectations/step-3b.md:624`). Starting with the signer down came with review S02 of the 3b-1 code review (`docs/evidence/step-3/review-fixes-3b1-controller.md:78`).

**Invariant:** the bridge refuses any later key list naming another node key (`crates/stratum-controller/src/signer_client.rs:354`).

## FLOW-05.3 Desired state, key revisions and the signer's confirmation

> **Superseded** by FLOW-05.10 at a2ca3af (frozen at ba06669).

```mermaid
sequenceDiagram
    participant C as controller
    participant ST as store
    participant S as signer
    C->>S: POST /v1/keys, test fixture only in 3b-1 (crates/stratum-controller/src/server.rs:494)
    S-->>C: pk, rev 1, disabled (crates/stratum-signer/src/custody.rs:398)
    C->>ST: record_app_key at key_rev 1, disabled (crates/stratum-store/src/app_key.rs:515)
    C->>ST: a transition raises key_rev by one, audited (crates/stratum-store/src/app_key.rs:5)
    C->>S: enable or disable at the store's key_rev (crates/stratum-controller/src/signer_client.rs:424)
    S-->>C: state and rev after the record is synced (crates/stratum-signer/src/custody.rs:518)
    C->>ST: record_app_key_confirmation with rev and boot (crates/stratum-controller/src/signer_client.rs:435)
    ST->>ST: app_keys lists a key only when confirmed enabled at key_rev (crates/stratum-store/src/app_key.rs:909)
```

**What it shows.** The store decides; the signer confirms. Member suspend, resume and remove change the store's keys inside the member transaction and then drive the signer for that owner's keys (the lifecycle routes in `crates/stratum-controller/src/api/lifecycle.rs` at ba06669, `crates/stratum-controller/src/signer_client.rs:619`). The gate directory's `app_keys` lists a key only when it is undestroyed, enabled with no reason, confirmed enabled at exactly its current key revision, and its owner active in the key's generation (`crates/stratum-store/src/app_key.rs:1128`, `crates/stratum-store/src/app_key.rs:1145`). A confirmation from the same signer boot never overwrites one at a higher revision (`crates/stratum-store/src/app_key.rs:968`).

**Why it is this way.** The contract's application key lifecycle: a key revision raised on every change the controller asks of the signer, the confirmed state kept with its revision and boot, and a confirmation counting only for the revision it names (`docs/expectations/step-3b.md:170`, `docs/expectations/step-3b.md:179`).

**Invariant:** a delayed enable cannot undo a later disable: the signer refuses any change at or below its revision for another state, answering its current revision and state (`crates/stratum-signer/src/custody.rs:514`, `crates/stratum-signer/src/custody.rs:523`).

**Open:** on `stale_revision` the owner-key sync retries at the signer's revision plus one and records that revision as confirmed, and the reconcile drives a mismatched key at the larger of the two revisions (`sync_owner_keys` and `reconcile_keys` in `crates/stratum-controller/src/signer_client.rs` at ba06669); neither raises the store's `key_rev`, while `app_keys` requires the confirmed revision to equal it (`crates/stratum-store/src/app_key.rs:1146`). Whether a key confirmed above its store revision is meant to stay unlisted is not stated.

**Drift (contract vs code):** the contract has the controller retry the signer until it confirms a disable (`docs/expectations/step-3b.md:181`); after a suspension a failed disable is logged as deferred (`suspend` in `crates/stratum-controller/src/api/lifecycle.rs` at ba06669), and the next reconcile runs only on a new signer boot or before a reconcile has succeeded (`readyz` in `crates/stratum-controller/src/api/public.rs` at ba06669). The key leaves `app_keys` at once all the same, because the suspension clears `enabled` in the store (`crates/stratum-store/src/app_key.rs:385`) and `app_keys` requires it (`crates/stratum-store/src/app_key.rs:1140`).

## FLOW-05.4 The reconcile pass and when it runs

```mermaid
flowchart TB
    T1["controller start<br/>crates/stratum-controller/src/boot.rs:292"]
    T2["readiness probe: not reconciled for this boot,<br/>or a key unconfirmed at its revision<br/>crates/stratum-controller/src/api/public.rs:77"]
    T3["a backup before a clean pass<br/>crates/stratum-controller/src/api/admin.rs:218"]
    T4["key sync worker, woken or after its back-off<br/>crates/stratum-controller/src/keysync.rs:131"]
    L["list the signer's keys<br/>crates/stratum-controller/src/signer_client.rs:451"]
    P1["1. destroy every signer key no store row names,<br/>and damaged files named by an unrecorded key<br/>crates/stratum-controller/src/signer_client.rs:465"]
    P2["2. destroy keys the store marks destroyed or pending,<br/>drive the rest to enabled or disabled, record confirmations<br/>crates/stratum-controller/src/signer_client.rs:490"]
    MISS["a store key the signer lacks: counted missing<br/>crates/stratum-controller/src/signer_client.rs:521"]
    P3["3. reopen remembered live windows of enabled keys<br/>crates/stratum-controller/src/signer_client.rs:562"]
    CLEAN{"nothing missing, no damaged file left,<br/>no answer from another boot?<br/>crates/stratum-controller/src/signer_client.rs:590"}
    OK["reconciled for this boot"]
    DEG["readiness degraded, backup refused"]
    T1 --> L
    T2 --> L
    T3 --> L
    T4 --> L
    L --> P1 --> P2 --> P3 --> CLEAN
    P2 --> MISS
    CLEAN -- "yes" --> OK
    CLEAN -- "no" --> DEG
```

**What it shows.** One pass compares what the signer reports with every store row: keys the store does not know are destroyed, so a key created whose record was never written cannot linger (`crates/stratum-controller/src/signer_client.rs:466`); keys the store marks for destruction are destroyed and then marked destroyed in the store (`crates/stratum-controller/src/signer_client.rs:509`); every other key is driven to the store's desired state (`crates/stratum-controller/src/signer_client.rs:526`). Readiness, the backup route and the key sync worker all call one function, which records the outcome in the `degraded` set and announces a new directory revision when the pass changed the `app_keys` list (`crates/stratum-controller/src/keysync.rs:99`, `crates/stratum-controller/src/keysync.rs:118`, `crates/stratum-controller/src/keysync.rs:89`). Readiness only tries the writer lock of a node with pods and leaves the work to the worker when it is held (`crates/stratum-controller/src/keysync.rs:77`).

**Why it is this way.** The contract reconciles against what the signer actually reports, not the controller's cached confirmation, at every start and on a new boot identifier, and a backup does not begin before the reconcile since the last start has finished (`docs/expectations/step-3b.md:181`, `docs/expectations/step-3b.md:474`).

**Invariant:** a backup refuses to run before a clean pass: the route tries one and answers `keys_inconsistent` if it fails, and the backup builder checks again (`crates/stratum-controller/src/api/admin.rs:227`, `crates/stratum-controller/src/backup.rs:385`).

## FLOW-05.5 Signing windows across a signer restart

> **Superseded** by FLOW-05.11 at a2ca3af (frozen at ba06669).

```mermaid
sequenceDiagram
    participant C as controller bridge
    participant S as signer
    C->>S: POST /v1/keys/PK/window, lease and until (crates/stratum-controller/src/signer_client.rs:189)
    S-->>C: boot, window held in memory only (crates/stratum-signer/src/custody.rs:606)
    C->>C: remember lease and until (crates/stratum-controller/src/signer_client.rs:193)
    Note over S: signer restarts, every window gone, new boot identifier<br/>crates/stratum-signer/src/custody.rs:278
    C->>S: GET /v1/keys from the readiness probe (crates/stratum-controller/src/api/public.rs:70)
    S-->>C: a boot the bridge has not seen (crates/stratum-controller/src/api/public.rs:74)
    C->>S: reconcile, then reopen remembered unexpired windows of enabled keys (crates/stratum-controller/src/signer_client.rs:381)
```

**What it shows.** Windows live only in the signer's memory and a restart draws a fresh boot identifier, so a restarted signer signs nothing until windows are opened again. The bridge remembers every window it opened. The reconcile, run when the readiness probe sees a new boot, reopens the unexpired windows of confirmed-enabled keys (`crates/stratum-controller/src/signer_client.rs:566`, `crates/stratum-controller/src/signer_client.rs:572`); a window open that itself answers a new boot reopens every other remembered window with no expiry or state filter and ignores failures (`open_window` in `crates/stratum-controller/src/signer_client.rs` at ba06669). In 3b-1 windows are opened only through the fixture helper, since leases are 3b-2 (`crates/stratum-controller/src/server.rs:692`).

**Why it is this way.** Windows fail closed: a restart closes every window and the controller opens current leases' windows again on seeing the new boot identifier (`docs/expectations/step-3b.md:330`, `docs/expectations/step-3b.md:584`).

**Invariant:** a window opens only on an enabled key, and disable or destroy closes every window of the key before the write (`open_window` in `crates/stratum-signer/src/custody.rs` at ba06669, `crates/stratum-signer/src/custody.rs:530`).

**Drift (contract vs code):** the contract has the controller reconcile on seeing a new signer boot identifier (`docs/expectations/step-3b.md:181`). When a window open is the first call to see the new boot, the bridge records that boot without reconciling (`open_window` in `crates/stratum-controller/src/signer_client.rs` at ba06669), and `is_reconciled` tests only that some pass succeeded since the controller started, not for which boot (`is_reconciled` in the same file at ba06669), so the next readiness probe skips the reconcile (`readyz` in `crates/stratum-controller/src/api/public.rs` at ba06669). In 3b-1 only the fixture helper opens windows.

## FLOW-05.6 Backup: the keystore only as the signer's export

```mermaid
sequenceDiagram
    participant C as controller backup
    participant S as signer
    participant D as staging directory
    C->>C: refuse unless reconciled (crates/stratum-controller/src/backup.rs:385)
    C->>D: store snapshot and configuration
    C->>S: POST /v1/export with an empty body (crates/stratum-controller/src/backup.rs:434)
    S->>S: read the signer's own recipients afresh (crates/stratum-signer/src/custody.rs:933)
    alt no recipients configured
        S-->>C: 409 no_recipients, backup refused (crates/stratum-controller/src/backup.rs:436)
    else
        S-->>C: ciphertext, recipients, node, key list (crates/stratum-signer/src/custody.rs:971)
    end
    C->>C: node and key set must match the snapshot, else keys_inconsistent (crates/stratum-controller/src/backup.rs:440)
    C->>D: write node-key.age (crates/stratum-controller/src/backup.rs:447)
    C->>D: pod archive to the backup recipients from the configuration (crates/stratum-controller/src/backup.rs:459)
```

**What it shows.** The controller never names the export's recipients; the administrator sets them on the signer with the `signer-recipients` one-off (`crates/stratum-signer/src/main.rs:132`). The backup compares the export's own key list with the snapshot's undestroyed keys by installation, owner, generation and origin (`crates/stratum-controller/src/signer_client.rs:674`, `crates/stratum-controller/src/signer_client.rs:689`). The directory, manifest and signing are FLOW-02's.

**Why it is this way.** E3b.4: export only to the signer's configured post-quantum recipients, none taken from the caller, a backup holding the keystore only as that export, and `keys_inconsistent` when signer and store disagree (`docs/expectations/step-3b.md:587`, `docs/expectations/step-3b.md:329`). Two recipient sets are a fixed design choice: the keystore to the signer's recipients, the store, configuration and pod data to the backup recipients (`docs/expectations/step-3b.md:475`, `crates/stratum-controller/src/api/admin.rs:210`).

**Invariant:** an export request carrying any member, a `recipients` list included, is refused before the signer reads it (`crates/stratum-signer/src/wire.rs:483`).

**Open:** the consistency check compares attributes, not key state or revision (`crates/stratum-controller/src/signer_client.rs:689`), while a restore installs both sides at their own revision plus one (`crates/stratum-signer/src/export.rs:161`, `crates/stratum-store/src/app_key.rs:1053`); a backup taken while the signer's revision differs from the store's restores two different revisions.

## FLOW-05.7 Restore: every key comes back disabled

> **Superseded** by FLOW-05.12 at a2ca3af (frozen at ba06669).

```mermaid
sequenceDiagram
    participant R as stratumd restore
    participant K as keys directory
    participant T as staged store
    R->>R: read the backup identity and the signer identity (crates/stratum-controller/src/restore.rs:515)
    R->>R: import_keystore with the signer identity (crates/stratum-controller/src/restore.rs:539)
    R->>R: staged node key must be the expected node (crates/stratum-controller/src/restore.rs:541)
    R->>R: snapshot keys must match the staged key set (crates/stratum-controller/src/restore.rs:550)
    R->>T: every undestroyed key gets reason restore at key_rev plus one (crates/stratum-controller/src/restore.rs:936)
    R->>K: install_into, only into an empty directory (crates/stratum-controller/src/restore.rs:598)
    K-->>R: every key disabled at its revision plus one (crates/stratum-signer/src/export.rs:160)
    R->>R: commit the state, on failure remove the installed key files (crates/stratum-controller/src/restore.rs:626)
```

**What it shows.** Restore is offline, with the node and signer stopped (`crates/stratum-controller/src/restore.rs:691`). The keystore is decrypted with the signer identity, checked against the operator's expected node and the snapshot's key set, and installed into an empty `keys` directory; a recipients file already there is kept (`crates/stratum-controller/src/restore.rs:823`). The staged store gives every undestroyed key the reason `restore` at its revision plus one and clears its cached confirmation, so none is listed in `app_keys` (`crates/stratum-store/src/app_key.rs:1053`).

**Why it is this way.** Restore adds the reason `restore` to every key at a new key revision, and only the owner's signed `resume` of the installation removes it (`docs/expectations/step-3b.md:473`); E3b.4 requires every key after a restore to carry `restore` and be absent from `app_keys` (`docs/expectations/step-3b.md:587`).

**Drift (contract vs code):** the contract says restore takes an identity for each recipient set "and refuses to start without both" (`docs/expectations/step-3b.md:475`); the command line makes the signer identity optional and falls back to the backup identity (the `restore` command in `crates/stratum-controller/src/main.rs` at ba06669), and the Compose `restore` service passes only one identity file (`deploy/compose.yml` at ba06669).

**Open:** nothing outside tests removes the reason `restore` in 3b-1: the store's `clear_app_key_disable_reason` has no production caller (`crates/stratum-store/src/app_key.rs:850`), since the installation `resume` that should call it is a 3b-2 route. A restored key stays disabled until then.

## FLOW-05.8 verify-restore: every key proves it is present

```mermaid
sequenceDiagram
    participant V as stratumd verify-restore
    participant S as restored signer
    participant ST as restored store
    V->>S: GET /v1/keys, node must be the expected one (crates/stratum-controller/src/restore.rs:1350)
    V->>V: refuse any damaged key file (crates/stratum-controller/src/restore.rs:1358)
    V->>ST: audit chain extends the manifest checkpoint (crates/stratum-controller/src/restore.rs:1384)
    V->>V: store's undestroyed keys and signer's keys are one set (crates/stratum-controller/src/restore.rs:1390)
    V->>S: POST /v1/challenge as node, fresh random challenge (crates/stratum-controller/src/restore.rs:1394)
    loop every undestroyed application key
        V->>S: POST /v1/challenge as that key (crates/stratum-controller/src/restore.rs:1396)
        S-->>V: restore proof, answered though the key is disabled (crates/stratum-signer/src/custody.rs:911)
    end
    V->>V: list every installation, destroyed keys included, with owner, state and reasons (crates/stratum-controller/src/restore.rs:1412)
```

**What it shows.** `verify-restore` runs against a running signer over the restored `keys` directory and the restored state. Each proof is verified against the key it names with the key-free verifier (`crates/stratum-controller/src/restore.rs:1304`). The signer answers a challenge for an application key in any state but destroyed, so disabled restored keys can prove they are present (`crates/stratum-signer/src/custody.rs:881`). The installation list includes keys the store holds as destroyed, marked `destroyed`, so an installation whose key was destroyed before the backup is still printed (`crates/stratum-controller/src/restore.rs:282`, `crates/stratum-controller/src/restore.rs:1420`).

**Why it is this way.** `verify-restore` checks that the store's undestroyed keys and the restored keystore's are the same set, answers a challenge with the node key and every application key, and prints every installation (`docs/expectations/step-3b.md:476`, `docs/design/ADR.md:14`).

**Invariant:** an application key may sign only two things, NIP-98 requests on the application socket and restore challenges on the administration socket, and the node key never signs a NIP-98 request (`docs/expectations/step-3b.md:328`, `crates/stratum-signer/src/custody.rs:799`).

## FLOW-05.9 Moving a Step 3a node to the signer

```mermaid
sequenceDiagram
    participant O as operator
    participant KM as keymove one-off
    participant S as signer
    participant C as controller
    O->>KM: run with node and signer stopped, no network (deploy/compose.yml:337)
    KM->>KM: refuse any other file in state holding key material, OtherKeyMaterial (crates/stratum-signer/src/keymove.rs:126)
    KM->>KM: remove .node-key.tmp- from state (crates/stratum-signer/src/keymove.rs:129)
    KM->>KM: copy node-key into keys, compare bytes, marker, unlink source (crates/stratum-signer/src/keymove.rs:164)
    O->>S: start serve, keys holds one node key and the marker (crates/stratum-signer/src/keys.rs:643)
    O->>C: start, state holds no key material (crates/stratum-controller/src/boot.rs:176)
    C->>S: GET /v1/keys, node equals the recorded DID (crates/stratum-controller/src/boot.rs:274)
```

**What it shows.** The upgrade path is three steps in order: the one-off move, the signer, then the controller. Each refuses to proceed on the wrong state: `keymove` on a differing copy or on a key file under another name in `state`, the signer on a directory without a marker that is more than one node key, the controller on any key material left in `state` or a signer whose node is not the recorded one.

**Why it is this way.** The contract's one-off move, run with the controller stopped, and E3b.3 (`docs/expectations/step-3b.md:333`, `docs/expectations/step-3b.md:586`).

**Open:** if the signer is started before `keymove`, it finds an empty `keys` directory and makes a fresh node key (`crates/stratum-signer/src/keys.rs:630`); `keymove` then fails with `Conflict` and removes nothing (`crates/stratum-signer/src/keymove.rs:159`), and the controller refuses too because the recorded DID differs (`crates/stratum-controller/src/boot.rs:275`). Recovery is removing the minted file by hand; the build report leaves an explicit initialisation one-off to the lead (`docs/evidence/step-3/signer-build.md:246`).

## FLOW-05.10 Desired state, key revisions and the confirmation, retried until settled

```mermaid
sequenceDiagram
    participant C as controller
    participant ST as store
    participant S as signer
    participant W as key sync worker
    C->>S: POST /v1/keys, test fixture only in 3b-1 (crates/stratum-controller/src/server.rs:635)
    S-->>C: pk, rev 1, disabled (crates/stratum-signer/src/custody.rs:429)
    C->>ST: record_app_key at key_rev 1, disabled (crates/stratum-store/src/app_key.rs:706)
    C->>ST: a transition raises key_rev by one, audited (crates/stratum-store/src/app_key.rs:5)
    C->>S: enable or disable at the store's key_rev (crates/stratum-controller/src/signer_client.rs:659)
    alt stale_revision and the key not destroyed
        C->>S: once more at the signer's revision plus one (crates/stratum-controller/src/signer_client.rs:295)
    end
    S-->>C: state and rev after the record is synced (crates/stratum-signer/src/custody.rs:537)
    C->>C: the answer must name the key, the state and the revision asked (crates/stratum-controller/src/signer_client.rs:198)
    C->>ST: record_app_key_confirmation with the answered state, rev and boot (crates/stratum-controller/src/signer_client.rs:660)
    alt any error on the way
        C->>W: log deferred, request_sync (crates/stratum-controller/src/api/lifecycle.rs:141)
        W->>S: reconcile, doubling the wait up to 30 s, until every key is settled (crates/stratum-controller/src/keysync.rs:181)
    end
    ST->>ST: app_keys lists a key only when confirmed enabled at key_rev (crates/stratum-store/src/app_key.rs:1146)
```

**What it shows.** The store decides; the signer confirms; a confirmation that fails is retried. Member suspend, resume and remove change the store's keys inside the member transaction and then drive the signer for that owner's keys, passing the member operation's identifier (`crates/stratum-controller/src/api/lifecycle.rs:133`, `crates/stratum-controller/src/signer_client.rs:619`). An answer is recorded only after it is checked against the request, and the state recorded is the one the signer answered (`crates/stratum-controller/src/signer_client.rs:191`, `crates/stratum-controller/src/signer_client.rs:210`). On any failure the route still answers, logs the change as deferred and wakes the key sync worker (`crates/stratum-controller/src/api/lifecycle.rs:140`). The worker runs a reconcile while the bridge is not reconciled for the signer's current boot or any undestroyed key is pending destruction, unconfirmed, confirmed in another state or confirmed below its revision (`crates/stratum-controller/src/keysync.rs:46`, `crates/stratum-controller/src/signer_client.rs:171`). It waits one second after the first failure by default and doubles the wait up to 30 s, logging each attempt (`crates/stratum-controller/src/server.rs:49`, `crates/stratum-controller/src/keysync.rs:34`, `crates/stratum-controller/src/keysync.rs:179`). The gate directory's `app_keys` lists a key only when it is undestroyed, enabled with no reason, confirmed enabled at exactly its current key revision, and its owner active in the key's generation (`crates/stratum-store/src/app_key.rs:1128`, `crates/stratum-store/src/app_key.rs:1145`). A confirmation from the same signer boot never overwrites one at a higher revision (`crates/stratum-store/src/app_key.rs:968`).

**Why it is this way.** The contract's application key lifecycle: a key revision raised on every change the controller asks of the signer, the confirmed state kept with its revision and boot, a confirmation counting only for the revision it names, and disable confirmed, never assumed, with the controller retrying until the signer answers (`docs/expectations/step-3b.md:170`, `docs/expectations/step-3b.md:179`, `docs/expectations/step-3b.md:181`). The worker came with review findings S01 and S06 (`docs/evidence/step-3/review-fixes-3b1-controller.md:66`, `docs/evidence/step-3/review-fixes-3b1-controller.md:114`).

**Invariant:** a delayed enable cannot undo a later disable: the signer refuses any change at or below its revision for another state, answering its current revision and state (`crates/stratum-signer/src/custody.rs:514`, `crates/stratum-signer/src/custody.rs:523`).

**Invariant:** a suspended key leaves `app_keys` at once whether or not the signer answers, because the suspension clears `enabled` in the store (`crates/stratum-store/src/app_key.rs:385`) and `app_keys` requires it (`crates/stratum-store/src/app_key.rs:1140`).

**Open:** on `stale_revision` the owner-key sync retries at the signer's revision plus one and records that revision as confirmed, and the reconcile drives a mismatched key at the larger of the two revisions (`crates/stratum-controller/src/signer_client.rs:295`, `crates/stratum-controller/src/signer_client.rs:540`); neither raises the store's `key_rev`, while `app_keys` requires the confirmed revision to equal it (`crates/stratum-store/src/app_key.rs:1146`). The worker counts a confirmation above the store's revision as settled, so it stops retrying such a key (`crates/stratum-controller/src/signer_client.rs:184`), but whether that key is meant to stay unlisted is not stated; the review left it to the lead (`docs/evidence/step-3/review-fixes-3b1-controller.md:88`).

## FLOW-05.11 Signing windows across a signer restart, tied to the signer's boot

```mermaid
sequenceDiagram
    participant C as controller bridge
    participant W as key sync worker
    participant S as signer
    C->>S: POST /v1/keys/PK/window, lease and until (crates/stratum-controller/src/signer_client.rs:407)
    S-->>C: boot, window held in memory only (crates/stratum-signer/src/custody.rs:684)
    C->>C: remember lease and until (crates/stratum-controller/src/signer_client.rs:408)
    Note over S: signer restarts, every window gone, new boot identifier<br/>crates/stratum-signer/src/custody.rs:292
    C->>S: any call, a window open or a readiness probe (crates/stratum-controller/src/api/public.rs:73)
    S-->>C: a boot the bridge has not seen (crates/stratum-controller/src/signer_client.rs:246)
    C->>C: record the boot, no longer reconciled for it (crates/stratum-controller/src/signer_client.rs:348)
    C->>W: wake the worker (crates/stratum-controller/src/signer_client.rs:251)
    W->>S: reconcile, first pass for this boot reopens every unexpired window of an enabled key (crates/stratum-controller/src/signer_client.rs:567)
    W->>C: reconciled for this boot only if no answer carried another (crates/stratum-controller/src/signer_client.rs:590)
```

**What it shows.** Windows live only in the signer's memory and a restart draws a fresh boot identifier, so a restarted signer signs nothing until windows are opened again. The bridge remembers every window it opened. Every answer carrying a boot identifier goes through one check: a new one is recorded and wakes the key sync worker (`crates/stratum-controller/src/signer_client.rs:243`). The bridge counts as reconciled only while the boot of its last clean pass is the boot of the last answer (`crates/stratum-controller/src/signer_client.rs:346`), so a window open that is the first to see the new boot no longer hides the restart. The reconcile drops expired windows and, on its first pass for a boot, reopens the remembered windows of confirmed-enabled keys; on later passes it reopens only those the signer reports with no window (`crates/stratum-controller/src/signer_client.rs:566`, `crates/stratum-controller/src/signer_client.rs:574`). Readiness runs the same reconcile when the bridge is not reconciled (`crates/stratum-controller/src/api/public.rs:77`). In 3b-1 windows are opened only through the fixture helper, since leases are 3b-2 (`crates/stratum-controller/src/server.rs:692`); after a window call that saw a new boot, the helper also reconciles at once (`crates/stratum-controller/src/server.rs:700`).

**Why it is this way.** Windows fail closed: a restart closes every window and the controller opens current leases' windows again on seeing the new boot identifier, and reconciles on every new boot identifier (`docs/expectations/step-3b.md:330`, `docs/expectations/step-3b.md:181`, `docs/expectations/step-3b.md:584`). Tying the reconcile to the boot came with review findings S04 and D2 (`docs/evidence/step-3/review-fixes-3b1-controller.md:96`, `docs/evidence/step-3/review-fixes-3b1-controller.md:189`).

**Invariant:** a window opens only on an enabled key whose last disable or destroy did not fail its write, and disable or destroy closes every window of the key before the write (`crates/stratum-signer/src/custody.rs:661`, `crates/stratum-signer/src/custody.rs:530`).

## FLOW-05.12 Restore: both identities, every key back disabled under the restore's operation

> **Superseded** by FLOW-07.9 at 7b9c652 (frozen at aff3114).

```mermaid
sequenceDiagram
    participant R as stratumd restore
    participant K as keys directory
    participant T as staged store
    R->>R: both --identity-file and --signer-identity-file are required (crates/stratum-controller/src/main.rs:132)
    R->>R: read the backup identity, then the signer identity (crates/stratum-controller/src/restore.rs:655)
    R->>R: import_keystore with the signer identity (crates/stratum-controller/src/restore.rs:676)
    R->>R: staged node key must be the expected node (crates/stratum-controller/src/restore.rs:678)
    R->>R: snapshot keys must match the staged key set (crates/stratum-controller/src/restore.rs:703)
    R->>T: every undestroyed key gets reason restore at key_rev plus one, recorded under the restore's identifier (crates/stratum-controller/src/restore.rs:1102)
    R->>K: install_into, only into an empty directory (crates/stratum-controller/src/restore.rs:751)
    K-->>R: every key disabled at its revision plus one (crates/stratum-signer/src/export.rs:160)
    R->>R: commit the state, on failure remove the installed key files (crates/stratum-controller/src/restore.rs:779)
```

**What it shows.** Restore is offline, with the node and signer stopped (`crates/stratum-controller/src/restore.rs:691`). Both identity files are required by the command line, even when they are the same file; without the second, the command stops before anything is written (`crates/stratum-controller/src/main.rs:141`). The Compose `restore` service passes both (`deploy/compose.yml:279`, `deploy/compose.yml:281`). The keystore is decrypted with the signer identity, checked against the operator's expected node and the snapshot's key set, and installed into an empty `keys` directory; a recipients file already there is kept (`crates/stratum-controller/src/restore.rs:823`). The staged store gives every undestroyed key the reason `restore` at its revision plus one and clears its cached confirmation, so none is listed in `app_keys` (`crates/stratum-store/src/app_key.rs:1053`). Each of those audit records names the restore's identifier, the hex ID of the manifest event its `node.restored` record names (`crates/stratum-controller/src/restore.rs:1179`, `crates/stratum-store/src/app_key.rs:1059`).

**Why it is this way.** Restore adds the reason `restore` to every key at a new key revision, and only the owner's signed `resume` of the installation removes it (`docs/expectations/step-3b.md:473`); restore takes an identity for each recipient set and refuses to start without both (`docs/expectations/step-3b.md:475`); E3b.4 requires every key after a restore to carry `restore` and be absent from `app_keys` (`docs/expectations/step-3b.md:587`). The two required flags came with review finding D1 (`docs/evidence/step-3/review-fixes-3b1-controller.md:184`).

**Open:** nothing outside tests removes the reason `restore` in 3b-1: the store's `clear_app_key_disable_reason` has no production caller (`crates/stratum-store/src/app_key.rs:850`), since the installation `resume` that should call it is a 3b-2 route. A restored key stays disabled until then.
