---
id: NODE-02
title: The signer, custody of every node-held key
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D04, D08, D10, D12, D14]
sources:
  - ../stratum/crates/stratum-signer/src/lib.rs
  - ../stratum/crates/stratum-signer/src/main.rs
  - ../stratum/crates/stratum-signer/src/server.rs
  - ../stratum/crates/stratum-signer/src/http.rs
  - ../stratum/crates/stratum-signer/src/wire.rs
  - ../stratum/crates/stratum-signer/src/client.rs
  - ../stratum/crates/stratum-signer/src/custody.rs
  - ../stratum/crates/stratum-signer/src/keys.rs
  - ../stratum/crates/stratum-signer/src/export.rs
  - ../stratum/crates/stratum-signer/src/keymove.rs
  - ../stratum/crates/stratum-signer/src/keystore.rs
  - ../stratum/crates/stratum-signer/src/signer.rs
  - ../stratum/crates/stratum-signer/src/backup.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/backup.rs
  - ../stratum/crates/stratum-node-config/src/schema.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/evidence/step-3/signer-build.md
  - ../stratum/docs/evidence/step-3/review-fixes-3b1-signer.md
  - ../stratum/docs/evidence/step-3/review-fixes-3b1-followup.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/06-key-custody-the-signer.md` (ND-06)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-signer` holds every node-held secp256k1 key: the node key and one application key per installation, and it signs with them only for named purposes (`crates/stratum-signer/src/lib.rs:3`). It has two shapes. The signer process, `stratum-signer serve`, has no network and serves two Unix sockets: `signer-admin.sock` for the controller and `signer-app.sock` for the pod proxy, every route of one socket being 404 on the other (`crates/stratum-signer/src/lib.rs:7`). Its keys live in keystore version 2, a directory in the `keys` volume, moved there once from the `state` volume by `keymove` (`crates/stratum-signer/src/lib.rs:16`). The in-process library of Steps 1 to 3a, `NodeSigner` over a version 1 keystore file, stays for reading version 1 keystores during the move and a restore (`crates/stratum-signer/src/lib.rs:18`). The contract that governs the process is the 3b-1 part of Step 3b: one process holds every node-held key, two sockets for two purposes, keystore version 2, export only to the signer's own recipients, and the one-off move (`docs/expectations/step-3b.md:323`, `docs/expectations/step-3b.md:324`, `docs/expectations/step-3b.md:332`, `docs/expectations/step-3b.md:333`).

Read this topic to learn the version 1 library surface (NODE-02.1 to NODE-02.5), the process and its sockets (NODE-02.9), how keystore version 2 is laid out and opened (NODE-02.10, NODE-02.7), how an application key's state is ordered by revision (NODE-02.11), what the signer checks before it signs a request as an application (NODE-02.12), the version 2 export and its import for a restore (NODE-02.13), `keymove` (NODE-02.14), and what a crash leaves behind (NODE-02.8).

Not covered here: how the controller talks to the signer, settles the node identity at start and reconciles application keys (NODE-03, FLOW-05); key custody end to end across controller, store and signer, including backup export, restore with keys disabled and `verify-restore` (FLOW-05); the backup directory and manifest (FLOW-02); the store's `app_key` table (NODE-01); and the Compose services that mount each volume (DEP-01).

## For the business

The node's keys are its identity and, from Step 3b, each installed application's identity. One small process holds them all, apart from everything else, with no network connection. The node's main service asks it for signatures through a private door; a second door is reserved for the pod proxy of the next part of Step 3b, which is not built yet. Neither door hands out a key.

The signer only signs a few kinds of statement for the node ("this is my backup", "this is a member's archive", "I still hold my key"), each labelled so one cannot be passed off as another. It signs as an application only for that application's owner's pod, at its own address, while the application is switched on and a short signing window is open, and never on an access-control file. Switching an application key off is written to disk before the signer answers, and an old "switch on" request arriving late cannot undo a newer "switch off".

When keys leave the machine in a backup they are encrypted to post-quantum keys that the administrator configures on the signer itself; the main service cannot choose them. A key restored from a backup comes back switched off. Keys are plaintext on the signer's own volume; root on the host can read them, and the protection is against other users and other services.

## NODE-02.1 The version 1 library surface

```mermaid
classDiagram
    class NodeSigner {
        create_or_load(state_dir) NodeSigner
        load_expecting(state_dir, expected) NodeSigner
        node_did() DidNostr
        sign_backup_manifest(json, created_at) SignedEvent
        sign_archive_manifest(json, created_at) SignedEvent
        sign_restore_proof(challenge, created_at) SignedEvent
        export_encrypted(recipients) bytes
        crates/stratum-signer/src/signer.rs:49
    }
    class StagedKey {
        node_did() DidNostr
        install_into(state_dir) NodeSigner
        crates/stratum-signer/src/backup.rs:269
    }
    class PqRecipient {
        parse age1pq1 only
        crates/stratum-signer/src/backup.rs:59
    }
    class PqIdentity {
        parse AGE-SECRET-KEY-PQ-1 only
        recipient() PqRecipient
        crates/stratum-signer/src/backup.rs:111
    }
    class Verifiers {
        verify_backup_manifest(event, expected) str
        verify_archive_manifest(event, expected) str
        verify_restore_proof(event, expected, challenge)
        import_encrypted(ciphertext, identity) StagedKey
        crates/stratum-signer/src/signer.rs:261
    }
    NodeSigner ..> PqRecipient : encrypts to
    Verifiers ..> PqIdentity : decrypts with
    Verifiers ..> StagedKey : returns
    StagedKey ..> NodeSigner : installs as
```

**What it shows.** The library of Steps 1 to 3a: two secret-holding types, `NodeSigner` and `StagedKey`, plus the operator's `PqIdentity`; none has a method that signs an arbitrary event. Verifiers are free functions that need no key, so a client can run them (`crates/stratum-signer/src/signer.rs:252`); `verify_archive_manifest` is the third purpose, Step 3a's member archive (`crates/stratum-signer/src/signer.rs:285`). The process's own types, `Custody`, the socket server and the typed clients, are in NODE-02.9.

**Why it is this way.** The contract's secret rules require hand-written redacting `Debug`, zeroise on drop, and no `Clone` or `Serialize` (`docs/expectations/step-1.md:85`); each type carries a `compile_fail` doctest proving it is not `Clone` (`crates/stratum-signer/src/signer.rs:45`, `crates/stratum-signer/src/backup.rs:107`, `crates/stratum-signer/src/backup.rs:265`). The library stays because the version 2 keystore keeps the version 1 file format for the node key, and a Step 1 to 3a backup still holds a version 1 export (`crates/stratum-signer/src/export.rs:205`).

**Invariant:** `NodeSigner`'s `Debug` shows only the node DID (`crates/stratum-signer/src/signer.rs:235`) and `PqIdentity`'s shows nothing (`crates/stratum-signer/src/backup.rs:145`).

**Drift (crate docs vs code):** the crate documentation says the library "stays for the controller until it is wired to the sockets" (`crates/stratum-signer/src/lib.rs:19`), but the controller is wired: it settles the node identity from the signer's key list over `signer-admin.sock` and never opens a keystore (`crates/stratum-controller/src/boot.rs:270`, `crates/stratum-controller/src/boot.rs:291`).

## NODE-02.2 Creating a key so that exactly one exists

```mermaid
flowchart TB
    SD["open state dir O_NOFOLLOW, real dir,<br/>owned by euid, no group or other write<br/>crates/stratum-signer/src/keystore.rs:193"]
    GEN["32 bytes from getrandom, retry if out of range<br/>crates/stratum-signer/src/keystore.rs:71"]
    TMP["openat .node-key.tmp-pid-hex<br/>O_CREAT O_EXCL O_NOFOLLOW, mode 0600<br/>crates/stratum-signer/src/keystore.rs:410"]
    MODE["fchmod 0600 on the descriptor,<br/>verify mode is exactly 0600<br/>crates/stratum-signer/src/keystore.rs:431"]
    WR["write header and hex, fsync<br/>crates/stratum-signer/src/keystore.rs:436"]
    LK{"linkat to node-key<br/>crates/stratum-signer/src/keystore.rs:441"}
    INO["same inode as ours?<br/>crates/stratum-signer/src/keystore.rs:457"]
    AE["AlreadyExists, caller reads the winner<br/>crates/stratum-signer/src/keystore.rs:449"]
    RM["unlink temporary, sync directory<br/>crates/stratum-signer/src/keystore.rs:462"]
    RP["ReplacedDuringCreate<br/>crates/stratum-signer/src/keystore.rs:458"]
    SD --> GEN --> TMP --> MODE --> WR --> LK
    LK -- "linked" --> INO
    LK -- "name exists" --> AE --> RM
    INO -- "yes" --> RM
    INO -- "no" --> RP
```

**What it shows.** The version 1 key is written complete to a private temporary, then linked to its final name with `linkat`, which fails if the name already exists. A creator returns only after the directory sync, so a returned key is durable and its DID may be recorded (`crates/stratum-signer/src/lib.rs:85`). Keystore version 2 creates each new record the same way, temporary then hard link then directory sync (`crates/stratum-signer/src/keys.rs:460`), without the inode comparison.

**Why it is this way.** E1.11 requires the key created exclusively with mode `0600`, surviving restart, and two controllers started together on a fresh volume producing one key (`docs/expectations/step-1.md:53`). The round 2 contract change requires the state directory to be a real directory owned by the running user and closed to group and other writers (`docs/expectations/step-1.md:119`); the check masks only the write bits `0o022` (`crates/stratum-signer/src/keystore.rs:167`, `crates/stratum-signer/src/keystore.rs:267`). The `keys` directory is opened through the same check (`crates/stratum-signer/src/keys.rs:320`).

**Invariant:** two racing creators on one empty directory end with one key: the loser's `linkat` gets `EXIST` and it adopts the file on disk (`crates/stratum-signer/src/signer.rs:87`).

**Invariant:** a loaded key file must be a regular file owned by the effective user with no mode bit outside `0600` (`crates/stratum-signer/src/keystore.rs:286`), opened with `O_NOFOLLOW | O_NONBLOCK` so it never follows a symlink or blocks on a FIFO (`crates/stratum-signer/src/keystore.rs:315`). Every file of the version 2 directory is read under the same rule (`crates/stratum-signer/src/keys.rs:381`, `crates/stratum-signer/src/keys.rs:393`).

## NODE-02.3 Three ways in, chosen by what the node has recorded

> **Superseded** by NODE-02.7 at ba06669 (frozen at d93cefc).

```mermaid
flowchart TB
    Q{"what does the store record?"}
    C["create_or_load<br/>load if present, else create<br/>crates/stratum-signer/src/signer.rs:76"]
    L["load_expecting<br/>never creates anything<br/>crates/stratum-signer/src/signer.rs:102"]
    I["import_encrypted then install_into<br/>crates/stratum-signer/src/backup.rs:184"]
    MS["Missing<br/>crates/stratum-signer/src/signer.rs:104"]
    KM["KeyMismatch, expected and found<br/>crates/stratum-signer/src/signer.rs:107"]
    OK["signer for the recorded DID<br/>crates/stratum-signer/src/signer.rs:112"]
    NE["never overwrites: AlreadyExists<br/>crates/stratum-signer/src/backup.rs:283"]
    Q -- "no node DID yet" --> C
    Q -- "node DID recorded" --> L
    Q -- "restoring into an empty state dir" --> I
    L -- "no keystore" --> MS
    L -- "another key" --> KM
    L -- "same key" --> OK
    I -- "keystore present" --> NE
```

**What it shows.** The caller picks the constructor by the store's state: a fresh volume may create, a volume with a recorded DID may only load and compare, and a restore installs a decrypted key with the same exclusive creation and never replaces one.

**Why it is this way.** E1.11: if the store records a node DID and the keystore is missing or holds a different key, the controller refuses to start and generates nothing (`docs/expectations/step-1.md:53`). Keeping creation out of `load_expecting` makes that guarantee structural rather than a check the caller has to remember (`crates/stratum-signer/src/signer.rs:96`).

**Invariant:** a restore can never overwrite a live keystore: `install_into` maps the `linkat` `EXIST` result to an error instead of adopting the existing key (`crates/stratum-signer/src/backup.rs:304`).

**Open:** a key returned by `create_or_load` after a failed directory sync is complete on disk, and the caller is told not to record its DID (`crates/stratum-signer/src/signer.rs:64`); what tells the operator that the next start adopted that key rather than making a new one is left to the caller (`crates/stratum-signer/src/lib.rs:92`).

## NODE-02.4 Purpose separation

```mermaid
flowchart TB
    subgraph SIGN["signing, kind and tags fixed by the method"]
        BM["sign_backup_manifest<br/>kind 30078, d = stratum/backup-manifest/v1<br/>content = manifest JSON<br/>crates/stratum-signer/src/signer.rs:143"]
        AM["sign_archive_manifest<br/>kind 30078, d = stratum/archive-manifest/v1<br/>content = manifest JSON<br/>crates/stratum-signer/src/signer.rs:168"]
        RP["sign_restore_proof<br/>kind 30078, d = stratum/restore-proof/v1,<br/>challenge = hex, empty content<br/>crates/stratum-signer/src/signer.rs:191"]
        NS["process: POST /v1/node/sign builds the same events<br/>from a fixed schema per purpose, created_at from the signer's clock<br/>crates/stratum-signer/src/custody.rs:848"]
        AUX["fresh aux randomness per attempt,<br/>BIP-340 by stratum-node-core<br/>crates/stratum-signer/src/signer.rs:219"]
    end
    subgraph VER["verification, no key needed"]
        ENV["author is the expected DID, kind 30078,<br/>first tag exactly d and the domain<br/>crates/stratum-signer/src/signer.rs:331"]
        VBM["backup manifest: exactly one tag<br/>crates/stratum-signer/src/signer.rs:266"]
        VAM["archive manifest: exactly one tag<br/>crates/stratum-signer/src/signer.rs:290"]
        VRP["proof: exactly two tags, empty content,<br/>challenge hex equals expected<br/>crates/stratum-signer/src/signer.rs:318"]
    end
    BM --> AUX
    AM --> AUX
    RP --> AUX
    NS --> AUX
    AUX --> ENV
    ENV --> VBM
    ENV --> VAM
    ENV --> VRP
```

**What it shows.** Each operation fixes the NIP-78 kind and a domain tag, and each verifier demands exactly that kind and tag set, so a backup manifest fails as an archive manifest or a restore proof with `WrongPurpose`, and the reverse (`crates/stratum-signer/src/signer.rs:259`). The process signs node content through one route whose body names a purpose and carries content of that purpose's schema; the caller supplies no kind and no tags, a manifest must name this node, and the content is re-serialised from the parsed schema (`crates/stratum-signer/src/custody.rs:859`, `crates/stratum-signer/src/custody.rs:862`, `crates/stratum-signer/src/wire.rs:430`).

**Why it is this way.** The contract requires the backup manifest signed by the node key as a NIP-78 application-data event (`docs/expectations/step-1.md:36`) and `verify-restore` to have the restored key sign a fresh domain-separated challenge (`docs/expectations/step-1.md:58`). Step 3b keeps purpose separation and adds the archive manifest's row, and lets an application key sign restore challenges but never the node key a NIP-98 request (`docs/expectations/step-3b.md:328`).

**Invariant:** a restore challenge must be 16 to 256 bytes on both sides, so a proof cannot be guessed or answered for a trivially short challenge (`crates/stratum-signer/src/signer.rs:26`, `crates/stratum-signer/src/signer.rs:315`); the process applies the same bound to the hex it is sent (`crates/stratum-signer/src/custody.rs:983`).

**Invariant:** a restore proof's freshness comes only from the caller's single-use challenge; `verify_restore_proof` does not read the event's `created_at` (`crates/stratum-signer/src/signer.rs:298`).

## NODE-02.5 The post-quantum archive and its bounds

```mermaid
flowchart TB
    subgraph EXP["export"]
        PR["PqRecipient parses age1pq1 only,<br/>classical age1 is NotPostQuantum<br/>crates/stratum-signer/src/backup.rs:74"]
        N0{"0 recipients or more than 32?<br/>crates/stratum-signer/src/backup.rs:154"}
        EN["age Encryptor with pq recipients<br/>crates/stratum-signer/src/backup.rs:163"]
        RF["refused, nothing encrypted<br/>crates/stratum-signer/src/backup.rs:158"]
    end
    subgraph IMP["import"]
        SZ{"longer than the bound?<br/>32 x 2048 + 4096 for one key,<br/>larger for a version 2 export<br/>crates/stratum-signer/src/backup.rs:237"}
        HS{"more than 33 header stanzas?<br/>crates/stratum-signer/src/backup.rs:251"}
        DE["age decrypt with the PQ identity<br/>crates/stratum-signer/src/backup.rs:201"]
        DC["bounded read, decode,<br/>hold in memory only<br/>crates/stratum-signer/src/backup.rs:208"]
        TL["TooLarge or TooManyRecipients,<br/>before age parses anything<br/>crates/stratum-signer/src/backup.rs:239"]
    end
    PR --> N0
    N0 -- "yes" --> RF
    N0 -- "no" --> EN
    EN -. "node-key.age" .-> SZ
    SZ -- "yes" --> TL
    SZ -- "no" --> HS
    HS -- "yes" --> TL
    HS -- "no" --> DE --> DC
```

**What it shows.** Only post-quantum hybrid recipients can be constructed, so every archive is encrypted to ML-KEM-768 with X25519. The importer bounds the archive's length and stanza count before `age` sees it, so a substituted archive cannot force unbounded decapsulations (`crates/stratum-signer/src/backup.rs:22`); one extra stanza is allowed for the random grease stanza `age` writes (`crates/stratum-signer/src/backup.rs:216`). The version 2 keystore export goes through the same encryption and the same pre-parse check, under a length bound derived from the most application keys a keystore may hold (`crates/stratum-signer/src/export.rs:228`, `crates/stratum-signer/src/export.rs:42`).

**Why it is this way.** ADR D14 allows post-quantum hybrid `age` recipients only, never falling back to classical X25519 and never implementing the recipient type here (`docs/design/ADR.md:46`); its acceptance check ignores the grease stanza (`docs/design/ADR.md:55`). The 32-recipient limit came from the round 3 review, after the configuration accepted lists the signer then refused (`docs/expectations/step-1.md:106`).

**Invariant:** the configuration's and the signer's recipient limits are separate constants in separate crates (`crates/stratum-node-config/src/schema.rs:36`, `crates/stratum-signer/src/backup.rs:26`), and the controller build fails if they differ (`crates/stratum-controller/src/backup.rs:17`). The signer's own recipients file is held to the same limit (`crates/stratum-signer/src/keys.rs:704`).

**Debt:** the stanza count is a byte scan for `\n-> ` before the first `\n--- `, which depends on the binary `age` v1 header layout and on base64 bodies never containing a dash (`crates/stratum-signer/src/backup.rs:222`, `crates/stratum-signer/src/backup.rs:247`); a future `age` header format would need this scan revisited, and the version 2 export import depends on it too (`crates/stratum-signer/src/export.rs:228`).

## NODE-02.6 What a crash during key creation leaves behind

> **Superseded** by NODE-02.8 at ba06669 (frozen at d93cefc).

```mermaid
stateDiagram-v2
    [*] --> TempCreated: openat O_EXCL
    TempCreated --> Linked: linkat succeeds
    TempCreated --> Removed: error, guard unlinks
    Linked --> Removed: unlink after link
    TempCreated --> Orphan: process crashes
    Orphan --> Reported: next stratumd start warns
    Reported --> Reported: never swept
    Removed --> [*]
    note right of TempCreated
        guard armed only once this call created the file
        crates/stratum-signer/src/keystore.rs:361
    end note
    note right of Reported
        reported, not removed, a concurrent creator may own it
        crates/stratum-controller/src/boot.rs:226
    end note
```

**What it shows.** On an error path the temporary's guard unlinks it (`crates/stratum-signer/src/keystore.rs:493`). Only a crash between creation and unlink leaves a `0600` temporary holding a never-used key; the controller warns about it at every start and leaves it for the operator.

**Why it is this way.** A recorded contract change: such a file is never swept automatically, because a sweep could delete a concurrent creator's file, and it never enters a backup, because backups export the keystore through the signer rather than copying the directory (`docs/expectations/step-1.md:99`).

**Debt:** the temporary-name prefix is written twice, privately in the signer (`crates/stratum-signer/src/keystore.rs:171`) and again in the controller's start-up scan (`KEY_TEMP_PREFIX` in `crates/stratum-controller/src/boot.rs` at d93cefc), with nothing tying the two; a rename on one side silently stops the warning.

**Invariant:** the keystore format names its version and key suite, and a newer version or another suite is refused rather than guessed at (`crates/stratum-signer/src/keystore.rs:131`, `crates/stratum-signer/src/keystore.rs:137`), so a later key suite can sit beside this one as ADR D14 plans (`docs/design/ADR.md:48`).

## NODE-02.7 Opening keystore version 2 for serving

```mermaid
flowchart TB
    OPEN["Custody::open: check the keys directory,<br/>scan it, draw a fresh boot identifier<br/>crates/stratum-signer/src/custody.rs:288"]
    SCAN["scan: remove temporaries, check the marker,<br/>read every record<br/>crates/stratum-signer/src/keys.rs:520"]
    Q{"what did the scan find?<br/>crates/stratum-signer/src/keys.rs:628"}
    FIRST["nothing but a recipients file:<br/>generate a node key, write it, then the marker<br/>crates/stratum-signer/src/keys.rs:631"]
    HALF["no marker, exactly one node key, nothing else:<br/>interrupted first start or keymove, write the marker<br/>crates/stratum-signer/src/keys.rs:636"]
    NOM["any other directory without a marker:<br/>NoMarker, refused<br/>crates/stratum-signer/src/keys.rs:640"]
    COUNT{"exactly one node key?<br/>crates/stratum-signer/src/keys.rs:644"}
    BAD["NodeKeyMissing or MultipleNodeKeys<br/>crates/stratum-signer/src/keys.rs:645"]
    SERVE["serve: node key held apart,<br/>application keys each behind their own lock,<br/>no window open<br/>crates/stratum-signer/src/custody.rs:307"]
    OPEN --> SCAN --> Q
    Q -- "empty" --> FIRST --> COUNT
    Q -- "no marker" --> HALF --> COUNT
    Q -- "no marker, more" --> NOM
    Q -- "marker present" --> COUNT
    COUNT -- "no" --> BAD
    COUNT -- "yes" --> SERVE
```

**What it shows.** The process opens its keystore by what the `keys` directory holds, not by what the store records: an empty directory gets a fresh node key; a directory interrupted after its node key and before its marker is completed; anything else must carry the version 2 marker and exactly one node key. The node DID the store records is compared with the signer's node key by the controller at its own start, from the signer's key list (`crates/stratum-controller/src/boot.rs:270`, `crates/stratum-controller/src/boot.rs:273`); that comparison belongs to NODE-03 and FLOW-05.

**Why it is this way.** The contract has the node key move to a `keys` volume only the signer mounts, and the signer refuse a keystore version it does not know (`docs/expectations/step-3b.md:323`, `docs/expectations/step-3b.md:332`). Writing the node key before the marker lets an interrupted first start finish on the next one; an interrupted restore writes application keys before the node key and the marker, so it lands in the refused branch (`crates/stratum-signer/src/export.rs:142`).

**Invariant:** the marker's version must be exactly 2; any other is refused (`crates/stratum-signer/src/keys.rs:588`, `crates/stratum-signer/src/keys.rs:591`).

**Open:** a fresh node key is made on any `keys` directory holding nothing but a recipients file (`crates/stratum-signer/src/keys.rs:630`). On an upgrade where the signer is started before `keymove`, it mints a second identity; `keymove` then refuses with `Conflict` and removes neither copy (`crates/stratum-signer/src/keymove.rs:159`), and the minted file must be removed by hand. The build report leaves the choice of an explicit initialisation one-off to the lead (`docs/evidence/step-3/signer-build.md:246`).

## NODE-02.8 What a crash leaves behind, version 1 and version 2

```mermaid
stateDiagram-v2
    [*] --> TempCreated: exclusive create, mode 0600
    TempCreated --> Placed: link or rename succeeds
    TempCreated --> Removed: error, guard unlinks
    Placed --> Removed: temporary unlinked or renamed away
    TempCreated --> Orphan: process crashes
    Orphan --> SweptKeys: next signer start, keys directory
    Orphan --> SweptState: keymove, state directory
    Orphan --> Refused: controller start finds one in state
    Refused --> SweptState: operator runs keymove
    SweptKeys --> [*]
    SweptState --> [*]
    Removed --> [*]
    note right of SweptKeys
        both temporary prefixes are removed at every scan
        crates/stratum-signer/src/keys.rs:532
    end note
    note right of Refused
        boot refuses on node-key, .node-key.tmp- and any<br/>file headed as a key, plus its own name scan
        crates/stratum-controller/src/boot.rs:165
    end note
```

**What it shows.** Every write of keystore version 2 is a temporary created exclusively with mode `0600`, synced, then renamed over the record or hard-linked for a new one, then the directory synced (`crates/stratum-signer/src/keys.rs:442`, `crates/stratum-signer/src/keys.rs:460`), so a crash leaves the old record or the new one and at most a temporary. The signer removes leftover temporaries of both prefixes from `keys` at every start (`crates/stratum-signer/src/keys.rs:532`). Version 1 temporaries in `state` are removed by `keymove` (`crates/stratum-signer/src/keymove.rs:320`), and until then the controller refuses to start (`crates/stratum-controller/src/boot.rs:176`).

**Why it is this way.** E3b.2 requires a key record never half-written, and E3b.3 requires leftover temporary secrets removed from `state` and the controller refusing to start while any key file or temporary secret is there (`docs/expectations/step-3b.md:584`, `docs/expectations/step-3b.md:586`). Sweeping in `keys` is safe because only the signer writes there; in `state` the Step 1 rule against sweeping a shared directory (`docs/expectations/step-1.md:99`) leaves the sweep to the one-off move, run with the controller stopped (`crates/stratum-signer/src/main.rs:67`).

**Invariant:** the version 1 temporary prefix is one constant (`crates/stratum-signer/src/keystore.rs:171`), used by the one listing that both `keymove`'s sweep and the controller's start refusal read (`crates/stratum-signer/src/keymove.rs:249`, `crates/stratum-signer/src/keymove.rs:377`). That listing also counts any other regular file whose first bytes are the key-file header `stratum-keystore v`, now the public `KEYSTORE_HEADER_PREFIX`, so a key copied under another name keeps the controller from starting and stops `keymove` with `OtherKeyMaterial` before it changes anything (`crates/stratum-signer/src/keymove.rs:251`, `crates/stratum-signer/src/keymove.rs:315`, `crates/stratum-signer/src/keymove.rs:126`, `crates/stratum-signer/src/keystore.rs:44`).

**Invariant:** the keystore format names its version and key suite, and a newer version or another suite is refused rather than guessed at (`crates/stratum-signer/src/keystore.rs:131`, `crates/stratum-signer/src/keystore.rs:137`); a version 2 application record keeps the version 1 lines as its first two (`crates/stratum-signer/src/keys.rs:153`).

## NODE-02.9 The process and its two sockets

> **Superseded** by FLOW-07.1 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    MAIN["stratum-signer serve: open custody,<br/>warn on damaged entries, bind both sockets<br/>crates/stratum-signer/src/main.rs:151"]
    BIND["bind under a temporary name, chmod 0600,<br/>rename onto the path<br/>crates/stratum-signer/src/server.rs:93"]
    ACC["one accept thread per socket,<br/>at most 32 connections, the 33rd gets 503 busy<br/>crates/stratum-signer/src/server.rs:199"]
    READ["one request per connection,<br/>16 KiB and 5 s, else 413 or 408<br/>crates/stratum-signer/src/server.rs:230"]
    subgraph ADMIN["signer-admin.sock, for the controller"]
        A1["POST /v1/keys, GET /v1/keys<br/>crates/stratum-signer/src/server.rs:360"]
        A2["POST /v1/keys/PK/enable, disable, destroy, window<br/>crates/stratum-signer/src/server.rs:365"]
        A3["DELETE /v1/keys/PK/window/LEASE<br/>crates/stratum-signer/src/server.rs:390"]
        A4["POST /v1/node/sign, /v1/challenge, /v1/export<br/>crates/stratum-signer/src/server.rs:403"]
    end
    subgraph APP["signer-app.sock, for the pod proxy"]
        P1["POST /v1/nip98<br/>crates/stratum-signer/src/server.rs:352"]
    end
    NF["anything else on either socket: 404 not_found<br/>crates/stratum-signer/src/server.rs:413"]
    MAIN --> BIND --> ACC --> READ
    READ -- "on signer-admin.sock" --> ADMIN
    ADMIN -- "no route matched" --> NF
    READ -- "on signer-app.sock" --> APP
    APP -- "no route matched" --> NF
```

**What it shows.** `serve` opens the keystore, binds both sockets and starts one accept loop for each (`crates/stratum-signer/src/server.rs:136`); each connection runs on its own thread and carries one request (`crates/stratum-signer/src/server.rs:261`). Routing is one match per socket: the application socket has one route, the administration socket the rest, and every other method and path is 404 on both (`crates/stratum-signer/src/server.rs:390`). A body on one of the socket's own `GET` or `DELETE` routes is 400, judged only once that route has matched, so a body on an unknown route or one of the other socket's is 404 like any unlisted request (`crates/stratum-signer/src/server.rs:382`, `crates/stratum-signer/src/server.rs:396`, `crates/stratum-signer/src/server.rs:427`). On `POST /v1/nip98` an explicit `"payload_sha256": null` is 400 `payload_rule`, not read as absent (`crates/stratum-signer/src/server.rs:337`, `crates/stratum-signer/src/wire.rs:527`). The same binary carries the one-offs `recipients show|set` and `keymove` (`crates/stratum-signer/src/main.rs:60`, `crates/stratum-signer/src/main.rs:70`). `stratum_signer::client` holds a blocking `AdminClient` and `AppClient` (`crates/stratum-signer/src/client.rs:141`, `crates/stratum-signer/src/client.rs:353`).

**Why it is this way.** The contract fixes the two sockets and their routes, each 404 on the other (`docs/expectations/step-3b.md:324`, `docs/expectations/step-3b.md:502`), and bounds each socket at 32 connections, 16 KiB and 5 s, with its own accept loop so administration never queues behind signing (`docs/expectations/step-3b.md:331`); the bounds are the crate's constants (`crates/stratum-signer/src/server.rs:32`, `crates/stratum-signer/src/http.rs:15`, `crates/stratum-signer/src/http.rs:18`).

**Invariant:** a socket never exists at its path with a mode wider than `0600`: it is bound under a private name, set to its mode, then renamed into place (`crates/stratum-signer/src/server.rs:37`, `crates/stratum-signer/src/server.rs:94`). Who may connect rests on which volume a service mounts, since every node service runs as one user (`crates/stratum-signer/src/server.rs:34`).

**Drift (contract vs code):** `GET /v1/keys` answers a `node` member the contract's shape does not have, which the code itself records (`crates/stratum-signer/src/wire.rs:322`, `docs/expectations/step-3b.md:508`).

**Open:** `signer-app.sock` and `AppClient` are built, but in 3b-1 nothing in the deployment calls them; the proxy that is their only intended client arrives in 3b-2 (`crates/stratum-signer/src/client.rs:328`, `docs/expectations/step-3b.md:779`).

## NODE-02.10 Keystore version 2 on disk

```mermaid
flowchart TB
    subgraph DIR["keys directory, owned by the signer's user, no group or other write"]
        MK["keystore: the marker, stratum-keystore-dir v2<br/>crates/stratum-signer/src/keys.rs:5"]
        RC["recipients: one age1pq1 per line,<br/>written only by the recipients one-off<br/>crates/stratum-signer/src/keys.rs:6"]
        NK["node pk hex: the version 1 two lines<br/>crates/stratum-signer/src/keys.rs:9"]
        AK["app pk hex: version 1 lines, then installation, owner,<br/>generation, origin, rev, state<br/>crates/stratum-signer/src/keys.rs:10"]
    end
    DEC["decode: 2 lines is a node key, 8 lines an application record,<br/>anything else malformed<br/>crates/stratum-signer/src/keys.rs:149"]
    NAME["usable only when the file name is the<br/>public key of the secret inside<br/>crates/stratum-signer/src/keys.rs:574"]
    DMG["otherwise listed as damaged, never used<br/>crates/stratum-signer/src/keys.rs:558"]
    REP["every write: temporary 0600, sync,<br/>rename or link, directory sync<br/>crates/stratum-signer/src/keys.rs:442"]
    DIR --> DEC --> NAME
    NAME -- "no" --> DMG
    DIR --> REP
```

**What it shows.** One file per key, named by its public key, mode `0600`; the node key's file is byte-identical to a version 1 keystore, and an application key's file is one record holding the key and its state together (`crates/stratum-signer/src/keys.rs:8`). A record's values are checked on creation and again on load, so a newline cannot inject a line (`crates/stratum-signer/src/keys.rs:170`, `crates/stratum-signer/src/custody.rs:371`). Any name that is not the marker, the recipients file, a temporary or 64 lower-case hex digits is damaged (`crates/stratum-signer/src/keys.rs:561`). At most 4096 application keys are held (`crates/stratum-signer/src/keys.rs:59`). A `keys` directory listing more than that plus 64 entries is refused with `TooManyEntries` before any record is read, so the start scan is bounded (`crates/stratum-signer/src/keys.rs:65`, `crates/stratum-signer/src/keys.rs:362`).

**Why it is this way.** The contract's keystore version 2: a directory, one whole-file-replaced record per key, damaged files listed and never signed for, plaintext at rest with the volume and mode as the protection, and no new envelope (`docs/expectations/step-3b.md:332`). The marker file is the build's answer to a version the contract names but gives no place (`docs/evidence/step-3/signer-build.md:247`).

**Invariant:** a key and its state never disagree after a crash, because the state lives in the key's own file and every write replaces the file whole (`crates/stratum-signer/src/keys.rs:24`, `crates/stratum-signer/src/keys.rs:614`).

**Invariant:** the recipients file is never written through a socket: only `set_recipients`, which the `recipients set` one-off runs, writes it (`crates/stratum-signer/src/keys.rs:785`, `crates/stratum-signer/src/main.rs:132`), and an empty list is refused (`crates/stratum-signer/src/keys.rs:786`).

## NODE-02.11 An application key's state, ordered by revision

> **Superseded** by NODE-02.15 at a2ca3af (frozen at ba06669).

```mermaid
stateDiagram-v2
    [*] --> Disabled: create, revision 1
    Disabled --> Enabled: enable at a revision above the key's
    Enabled --> Disabled: disable at a revision above the key's
    Disabled --> Destroyed: destroy at a revision above the key's
    Enabled --> Destroyed: destroy at a revision above the key's
    Enabled --> Enabled: window opened or closed
    Destroyed --> [*]
    note right of Disabled
        create is idempotent by installation, disabled at revision 1
        crates/stratum-signer/src/custody.rs:398
    end note
    note right of Enabled
        same change at the same revision answers again, any other at or below is 409
        crates/stratum-signer/src/custody.rs:495
    end note
    note right of Destroyed
        record unlinked and directory synced before the answer
        crates/stratum-signer/src/custody.rs:527
    end note
```

**What it shows.** A key is created disabled at revision 1; a create for the same installation with the same owner, generation and origin returns the existing key, and other attributes are 409 `installation_conflict` (`crates/stratum-signer/src/custody.rs:397`, `crates/stratum-signer/src/custody.rs:407`). Enable, disable and destroy each carry a revision and apply only above the key's own (`crates/stratum-signer/src/custody.rs:491`). Disable and destroy stop the key signing and close its windows before the write and stay in effect if the write fails, the answer then being 500 with the revision unchanged so a retry applies; a failed enable is rolled back (`crates/stratum-signer/src/custody.rs:528`, `crates/stratum-signer/src/custody.rs:537`). Windows live in memory only, open only on an enabled key, at most 16 per key and at most a day ahead (`crates/stratum-signer/src/custody.rs:661`, `crates/stratum-signer/src/custody.rs:669`, `crates/stratum-signer/src/custody.rs:677`).

**Why it is this way.** E3b.2: disable written and synced before the answer, changes ordered by revision so a delayed enable cannot undo a later disable, and windows not surviving a restart (`docs/expectations/step-3b.md:584`, `docs/expectations/step-3b.md:179`). The build's answers to "idempotent at the same revision" against "refused at or below it", and to a destroy of a key the signer does not hold, are recorded as contract questions (`docs/evidence/step-3/signer-build.md:237`, `docs/evidence/step-3/signer-build.md:238`).

**Invariant:** the node key is never an application key: every key operation refuses it as `unknown_key`, signing refuses it as `key_disabled`, and a generated application key equal to it is refused (`crates/stratum-signer/src/custody.rs:497`, `crates/stratum-signer/src/custody.rs:799`, `crates/stratum-signer/src/custody.rs:422`).

**Invariant:** a destroy of a key the signer does not hold unlinks any record under that name, a damaged one included, and answers `destroyed` at the requested revision, so a retried destroy whose answer was lost succeeds (`crates/stratum-signer/src/custody.rs:608`, `crates/stratum-signer/src/custody.rs:612`).

**Open:** a destroyed key's revision is not remembered, because its record is gone (`crates/stratum-signer/src/custody.rs:547`); the contract's "the signer stores the highest revision it has applied, with the key" (`docs/expectations/step-3b.md:179`) is silent on what bounds a later request for that public key, which the signer answers `unknown_key` for an enable or disable (`change_key` in `crates/stratum-signer/src/custody.rs` at ba06669).

## NODE-02.12 What the signer checks before it signs as an application

```mermaid
flowchart TB
    M{"method GET, HEAD, PUT or DELETE?<br/>crates/stratum-signer/src/custody.rs:787"}
    P{"payload_sha256 64 lower hex for PUT only?<br/>crates/stratum-signer/src/custody.rs:794"}
    K{"an application key the signer holds,<br/>not the node key, not destroyed?<br/>crates/stratum-signer/src/custody.rs:799"}
    U{"URL is the key's origin, then a path in /pods/owner/,<br/>no query or fragment, not an ACL?<br/>crates/stratum-signer/src/custody.rs:999"}
    E{"under the key's lock: enabled and not halted?<br/>crates/stratum-signer/src/custody.rs:808"}
    W{"window for this lease open by the signer's clock?<br/>crates/stratum-signer/src/custody.rs:812"}
    B["build kind 27235: u, method, payload if a body,<br/>nonce of 16 random bytes, created_at from the signer's clock<br/>crates/stratum-signer/src/custody.rs:824"]
    S["Authorization: Nostr base64 event<br/>crates/stratum-signer/src/custody.rs:834"]
    R1["400 bad_method or payload_rule"]
    R2["403 key_disabled, outside_pod or no_window"]
    M -- "yes" --> P
    M -- "no" --> R1
    P -- "yes" --> K
    P -- "no" --> R1
    K -- "yes" --> U
    K -- "no" --> R2
    U -- "yes" --> E
    U -- "no" --> R2
    E -- "yes" --> W
    E -- "no" --> R2
    W -- "yes" --> B --> S
    W -- "no" --> R2
```

**What it shows.** The signer builds the event itself from the request's method, URL and body hash; the caller chooses no tag, kind or time (`crates/stratum-signer/src/custody.rs:822`). The path check parses the path with the gate's grammar, requires the key owner's pod and refuses an ACL through `stratum-node-core`'s single ACL test (`crates/stratum-signer/src/custody.rs:1007`, `crates/stratum-signer/src/custody.rs:1009`, `crates/stratum-signer/src/custody.rs:1013`). An unknown key and the node key answer the same `key_disabled` as a disabled one (`crates/stratum-signer/src/custody.rs:802`).

**Why it is this way.** The contract's signing checks, the event it must build and the body rule (`docs/expectations/step-3b.md:325`, `docs/expectations/step-3b.md:326`, `docs/expectations/step-3b.md:327`). The nonce tag stops two identical requests in one second having the same event ID, which the gate would refuse as a replay (`docs/expectations/step-3b.md:326`).

**Invariant:** key state and window are checked when the signature is made, under the key's lock, and the lock is held until the event is signed, so a disable that has answered is never followed by a signature (`crates/stratum-signer/src/custody.rs:803`, `crates/stratum-signer/src/custody.rs:831`).

## NODE-02.13 The keystore export and its import for a restore

> **Superseded** by NODE-02.16 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    subgraph OUT["export, POST /v1/export with an empty body"]
        RR["read the recipients file afresh<br/>crates/stratum-signer/src/custody.rs:854"]
        NR["none configured: 409 no_recipients<br/>crates/stratum-signer/src/custody.rs:856"]
        LK["lock every application key,<br/>build a deterministic ustar of marker and records<br/>crates/stratum-signer/src/custody.rs:870"]
        EN["age to the signer's own pq recipients,<br/>answer ciphertext, recipients, node, key list<br/>crates/stratum-signer/src/custody.rs:884"]
    end
    subgraph IN["import and install, offline restore"]
        IK["import_keystore: bounds, decrypt,<br/>version 2 ustar or a version 1 key<br/>crates/stratum-signer/src/export.rs:224"]
        ST["strict read: regular entries only, names checked,<br/>one node key, marker v2<br/>crates/stratum-signer/src/export.rs:243"]
        EM{"keys directory empty but for recipients?<br/>crates/stratum-signer/src/export.rs:154"}
        WR["write each application key disabled at rev + 1,<br/>then the node key, then the marker<br/>crates/stratum-signer/src/export.rs:159"]
        NE["NotEmpty, nothing written<br/>crates/stratum-signer/src/export.rs:155"]
    end
    RR --> NR
    RR --> LK --> EN
    EN -. "node-key.age in the backup" .-> IK
    IK --> ST --> EM
    EM -- "yes" --> WR
    EM -- "no" --> NE
```

**What it shows.** The export takes no recipients from the caller: an export request with any member is refused (`crates/stratum-signer/src/wire.rs:483`), and the recipients are the signer's own, read at each export so a running signer needs no restart (`crates/stratum-signer/src/custody.rs:916`). The plaintext is a plain `ustar` archive of the marker and key files, sorted and with fixed mode, owner and time, so it depends only on the keys (`crates/stratum-signer/src/export.rs:8`). A restore installs every application key disabled at its exported revision plus one, and the restored store records the same revision with the reason `restore` (`crates/stratum-signer/src/export.rs:139`). A version 1 export from a Step 1 to 3a backup restores as a keystore with no application keys (`crates/stratum-signer/src/export.rs:244`).

**Why it is this way.** The contract: export only to the signer's recipients, configured by a one-off the controller cannot reach, refused with none configured, and keys restored disabled at a new revision (`docs/expectations/step-3b.md:329`, `docs/expectations/step-3b.md:473`). The answer's `node` and `keys` members let the backup compare the export's own key set with the store without a second call (`docs/evidence/step-3/signer-build.md:248`).

**Invariant:** no route returns private key material: the export answer carries only ciphertext and public values (`crates/stratum-signer/src/wire.rs:511`), and the install writes the node key and marker last, so an install interrupted before its marker is refused at the next start unless it holds only the node key (`crates/stratum-signer/src/keys.rs:636`, `crates/stratum-signer/src/export.rs:170`, `crates/stratum-signer/src/export.rs:176`).

**Drift (contract vs code):** the contract says the export answer names the recipients' public values "so the backup manifest records them" (`docs/expectations/step-3b.md:329`); the signed backup-manifest schema has no recipients member (`crates/stratum-signer/src/wire.rs:359`), so the answer's recipients are returned and not recorded.

## NODE-02.14 keymove, the one-off move

```mermaid
flowchart TB
    CK["check both directories<br/>crates/stratum-signer/src/keymove.rs:117"]
    LS["list state: node-key, .node-key.tmp- files,<br/>any other file headed as a key<br/>crates/stratum-signer/src/keymove.rs:119"]
    OK{"a key file under another name?<br/>crates/stratum-signer/src/keymove.rs:125"}
    TM["remove .node-key.tmp- files from state, sync<br/>crates/stratum-signer/src/keymove.rs:128"]
    SC{"keys holds a damaged entry?<br/>crates/stratum-signer/src/keymove.rs:131"}
    RD{"state holds node-key?<br/>crates/stratum-signer/src/keymove.rs:141"}
    AM["keys holds one node key: AlreadyMoved,<br/>write the marker if missing<br/>crates/stratum-signer/src/keymove.rs:148"]
    CF{"keys holds another node key,<br/>or application keys and no node key?<br/>crates/stratum-signer/src/keymove.rs:156"}
    CR["create keys/PK exclusively<br/>from the source file's own bytes<br/>crates/stratum-signer/src/keymove.rs:164"]
    CMP{"read back, byte for byte equal?<br/>crates/stratum-signer/src/keymove.rs:172"}
    UL["marker, sync keys, unlink node-key from state,<br/>sync both directories<br/>crates/stratum-signer/src/keymove.rs:181"]
    X["OtherKeyMaterial, KeysDamaged or Conflict,<br/>nothing removed"]
    CK --> LS --> OK
    OK -- "yes" --> X
    OK -- "no" --> TM --> SC
    SC -- "yes" --> X
    SC -- "no" --> RD
    RD -- "no" --> AM
    RD -- "yes" --> CF
    CF -- "yes" --> X
    CF -- "no" --> CR --> CMP
    CMP -- "no" --> X
    CMP -- "yes" --> UL
```

**What it shows.** `keymove` first lists `state` by the rule the controller's start check uses, and stops with `OtherKeyMaterial`, changing nothing, if a key file sits there under another name; the operator moves that copy out (`crates/stratum-signer/src/keymove.rs:80`). It then copies the version 1 node key's own file bytes, not a re-encoding of the key, into `keys` under its public key's name (`crates/stratum-signer/src/keymove.rs:162`), compares the bytes, writes the marker and only then unlinks the source; with both copies present and identical it only removes the source (`crates/stratum-signer/src/keymove.rs:191`). Run again after success it reports `AlreadyMoved` and changes nothing; run after a crash at any step it finishes the move (`crates/stratum-signer/src/keymove.rs:103`).

**Why it is this way.** E3b.3 and the contract's one-off move: exclusive create, sync, compare, unlink, sync both, remove leftover temporaries from `state`, fail and remove neither copy when they differ (`docs/expectations/step-3b.md:333`, `docs/expectations/step-3b.md:586`).

**Invariant:** the source is unlinked only after the copy is read back equal and the marker and `keys` directory are synced (`crates/stratum-signer/src/keymove.rs:172`, `crates/stratum-signer/src/keymove.rs:180`), so no crash leaves the node key in neither directory.

## NODE-02.15 An application key's state, ordered by revision, with destroyed revisions remembered

```mermaid
stateDiagram-v2
    [*] --> Disabled: create, revision 1
    Disabled --> Enabled: enable at a revision above the key's
    Enabled --> Disabled: disable at a revision above the key's
    Disabled --> Destroyed: destroy at a revision above the key's
    Enabled --> Destroyed: destroy at a revision above the key's
    Enabled --> Enabled: window opened or closed
    Enabled --> Halted: disable or destroy whose write fails
    Halted --> Disabled: a retried disable is written
    Halted --> Destroyed: a retried destroy is written
    Destroyed --> Remembered: destroy revision kept in memory
    Remembered --> [*]: signer process ends
    note right of Disabled
        create is idempotent by installation, and a create whose
        record was linked but not synced is held, listed and returned on retry
        crates/stratum-signer/src/custody.rs:433
    end note
    note right of Halted
        signs nothing, opens no window, answers and the list
        keep the revision and state on disk
        crates/stratum-signer/src/custody.rs:541
    end note
    note right of Remembered
        a change at or below it is 409 stale_revision, state destroyed
        crates/stratum-signer/src/custody.rs:604
    end note
```

**What it shows.** The same ordering by revision as before, with three additions from the Step 3b-1 review. A create that fails after its record is linked is still answered 500, but the key is now held in memory and listed, and the retry for the same installation syncs the directory and returns it (`crates/stratum-signer/src/custody.rs:433`, `crates/stratum-signer/src/custody.rs:450`, `crates/stratum-signer/src/custody.rs:400`). A disable or destroy whose write fails leaves the key halted: it signs nothing and opens no window, while its revision and state stay those known to be on disk, so `GET /v1/keys` and a `stale_revision` answer never report a change that was not written (`crates/stratum-signer/src/custody.rs:120`, `crates/stratum-signer/src/custody.rs:541`, `crates/stratum-signer/src/custody.rs:661`, `crates/stratum-signer/src/custody.rs:808`). A key this process destroyed keeps its destroy revision in memory: the same destroy is answered again, a change at or below it is 409 `stale_revision` with state `destroyed`, and an enable or disable above it is 404 `unknown_key` (`crates/stratum-signer/src/custody.rs:603`, `crates/stratum-signer/src/custody.rs:604`, `crates/stratum-signer/src/custody.rs:629`).

**Why it is this way.** Review findings S09, S11 and S12 of the Step 3b-1 code review (`docs/evidence/step-3/review-fixes-3b1-signer.md:60`, `docs/evidence/step-3/review-fixes-3b1-signer.md:85`, `docs/evidence/step-3/review-fixes-3b1-signer.md:92`). The record of a destroyed key is unlinked, so keystore version 2 has nowhere on disk to keep its revision; the remembered set is bounded by the keys and damaged records this process held or found (`crates/stratum-signer/src/custody.rs:235`).

**Invariant:** a destroy of a key the signer does not hold and has no remembered revision for unlinks any record under that name, a damaged one included, syncs the directory and answers `destroyed` at the requested revision, so a retried destroy whose answer was lost succeeds (`crates/stratum-signer/src/custody.rs:608`, `crates/stratum-signer/src/custody.rs:612`).

**Open:** the remembered destroy revisions live in memory only (`crates/stratum-signer/src/custody.rs:240`), so after a signer restart a delayed enable or disable of a destroyed key is again 404 `unknown_key` and a delayed destroy unlinks nothing and answers `destroyed`; the contract's "the signer stores the highest revision it has applied, with the key" (`docs/expectations/step-3b.md:179`) does not say what bounds such a request across a restart.

## NODE-02.16 The keystore export, the recipients the manifest records, and the import for a restore

```mermaid
flowchart TB
    subgraph OUT["export, POST /v1/export with an empty body"]
        RR["read the recipients file afresh<br/>crates/stratum-signer/src/custody.rs:933"]
        NR["none configured: 409 no_recipients<br/>crates/stratum-signer/src/custody.rs:935"]
        LK["lock every application key,<br/>build a deterministic ustar of marker and records<br/>crates/stratum-signer/src/custody.rs:949"]
        EN["age to the signer's own pq recipients,<br/>answer ciphertext, recipients, node, key list<br/>crates/stratum-signer/src/custody.rs:963"]
    end
    MF["controller copies the answer's recipients into<br/>the signed manifest as keystore_recipients<br/>crates/stratum-controller/src/backup.rs:489"]
    subgraph IN["import and install, offline restore"]
        IK["import_keystore: bounds, decrypt,<br/>version 2 ustar or a version 1 key<br/>crates/stratum-signer/src/export.rs:224"]
        ST["strict read: regular entries only, names checked,<br/>one node key, marker v2<br/>crates/stratum-signer/src/export.rs:243"]
        EM{"keys directory empty but for recipients?<br/>crates/stratum-signer/src/export.rs:154"}
        WR["write each application key disabled at rev + 1,<br/>then the node key, then the marker<br/>crates/stratum-signer/src/export.rs:159"]
        NE["NotEmpty, nothing written<br/>crates/stratum-signer/src/export.rs:155"]
    end
    RR --> NR
    RR --> LK --> EN --> MF
    EN -. "node-key.age in the backup" .-> IK
    IK --> ST --> EM
    EM -- "yes" --> WR
    EM -- "no" --> NE
```

**What it shows.** The export is unchanged: no recipients from the caller, the signer's own read afresh at each export, a deterministic `ustar` of the marker and records, and an install that writes every application key disabled at its exported revision plus one and the node key and marker last (`crates/stratum-signer/src/custody.rs:916`, `crates/stratum-signer/src/export.rs:8`, `crates/stratum-signer/src/export.rs:139`). What the manifest records has changed: the signed backup-manifest schema now ends with `keystore_recipients`, and the controller fills it from the export answer's `recipients`, so every new backup names the post-quantum recipients its keystore is sealed to (`crates/stratum-signer/src/wire.rs:386`, `crates/stratum-controller/src/backup.rs:489`). The member is left out when empty, so a manifest written before Step 3b serialises, and so verifies, exactly as it did (`crates/stratum-signer/src/wire.rs:385`). A version 1 export is recognised by the key-file header, now the public constant `KEYSTORE_HEADER_PREFIX` (`crates/stratum-signer/src/export.rs:244`, `crates/stratum-signer/src/keystore.rs:44`).

**Why it is this way.** The contract has the export answer name the recipients' public values "so the backup manifest records them" (`docs/expectations/step-3b.md:329`); review finding S07 found the manifest did not, and the follow-up added the member (`docs/evidence/step-3/review-fixes-3b1-followup.md:8`).

**Invariant:** no route returns private key material: the export answer carries only ciphertext and public values (`crates/stratum-signer/src/wire.rs:511`), and the manifest gains only those public values, covered by the manifest's signature like every other member (`crates/stratum-signer/src/wire.rs:383`).

**Invariant:** an install interrupted before its marker is refused at the next start unless it holds only the node key (`crates/stratum-signer/src/keys.rs:636`, `crates/stratum-signer/src/export.rs:170`, `crates/stratum-signer/src/export.rs:176`).
