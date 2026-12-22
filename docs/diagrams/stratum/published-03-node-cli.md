---
id: PUB-03
title: The stratum operator client
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/design/ADR.md, ../stratum/crates/stratum-node-cli/README.md]
adrs: [D02, D03, D04, D08, D12, D14]
sources:
  - ../stratum/crates/stratum-node-cli/Cargo.toml
  - ../stratum/crates/stratum-node-cli/README.md
  - ../stratum/crates/stratum-node-cli/src/main.rs
  - ../stratum/crates/stratum-node-cli/src/lib.rs
  - ../stratum/crates/stratum-node-cli/src/exit.rs
  - ../stratum/crates/stratum-node-cli/src/error.rs
  - ../stratum/crates/stratum-node-cli/src/session.rs
  - ../stratum/crates/stratum-node-cli/src/setup.rs
  - ../stratum/crates/stratum-node-cli/src/client.rs
  - ../stratum/crates/stratum-node-cli/src/url.rs
  - ../stratum/crates/stratum-node-cli/src/wire.rs
  - ../stratum/crates/stratum-node-cli/src/key.rs
  - ../stratum/crates/stratum-node-cli/src/private_file.rs
  - ../stratum/crates/stratum-node-cli/src/token.rs
  - ../stratum/crates/stratum-node-cli/src/resume.rs
  - ../stratum/crates/stratum-node-cli/src/redact.rs
  - ../stratum/crates/stratum-node-cli/src/output.rs
  - ../stratum/crates/stratum-node-cli/src/changes.rs
  - ../stratum/crates/stratum-node-cli/src/admin.rs
  - ../stratum/crates/stratum-node-cli/src/join.rs
  - ../stratum/crates/stratum-node-cli/src/origin.rs
  - ../stratum/crates/stratum-node-cli/src/gate.rs
  - ../stratum/crates/stratum-node-cli/src/pod.rs
  - ../stratum/crates/stratum-node-cli/src/export.rs
  - ../stratum/crates/stratum-node-cli/src/listing.rs
  - ../stratum/crates/stratum-node-cli/src/lifecycle.rs
  - ../stratum/crates/stratum-node-cli/src/profile.rs
  - ../stratum/crates/stratum-node-cli/src/app.rs
  - ../stratum/crates/stratum-node-cli/src/application.rs
  - ../stratum/crates/stratum-node-cli/src/acl.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-controller/src/api/error.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/evidence/step-3/step-3b2-plan.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/operations/01-the-stratum-client.md` (OP-01) and `docs/diagrams/operations/02-the-operator-tui.md` (OP-02)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-node-cli` is the published crate that installs the `stratum` binary: the operator's client for a node's loopback API. It holds the operator's Nostr key and never the node key; the only node-side file it reads is the bootstrap token the operator points it at (`crates/stratum-node-cli/src/lib.rs:8`). It depends on exactly two sibling crates, `stratum-node-core` and `stratum-node-config` (`crates/stratum-node-cli/Cargo.toml:28`, `crates/stratum-node-cli/Cargo.toml:29`), which is what lets it install from crates.io on any Unix machine and why the offline commands that need the store and signer live in `stratumd` instead (`docs/expectations/step-1.md:98`).

`src/main.rs` only parses the command line with `clap` and hands each subcommand to a method on `Session` (`crates/stratum-node-cli/src/main.rs:883`); everything testable lives in the library. Every authenticated request is signed with `NostrSecretKey::sign_request_with_nonce` over the exact URL, method and body bytes sent, with the current time, a fresh 16-byte random nonce and fresh auxiliary randomness, so every signing is a new event and nothing waits for the clock (`crates/stratum-node-cli/src/client.rs:332`, `crates/stratum-node-cli/src/client.rs:339`, `crates/stratum-node-cli/src/client.rs:341`). A request that must be resent as the same event, the claim from a resume file or the single `join` resend, reuses the header it already has (`crates/stratum-node-cli/src/client.rs:329`). Each failure is a `CliError` that maps to a stable exit code (`crates/stratum-node-cli/src/error.rs:161`).

Step 2 adds administrator commands for invitations and members on the same loopback API, and the tenant commands, `join`, `pod`, `export`, `profile` and `app`, that reach the node's gate over plain HTTP on a loopback address while signing URLs on the node's canonical origin (`crates/stratum-node-cli/src/main.rs:61`).

Step 3a adds the administrator's `member suspend`, `resume`, `archive`, `remove` and `show`, and the tenant's `profile init` and `profile show`; `join` now also writes the member's public profile card before it confirms (`crates/stratum-node-cli/src/lifecycle.rs:212`, `crates/stratum-node-cli/src/lifecycle.rs:298`, `crates/stratum-node-cli/src/lifecycle.rs:367`, `crates/stratum-node-cli/src/lifecycle.rs:447`, `crates/stratum-node-cli/src/lifecycle.rs:548`, `crates/stratum-node-cli/src/profile.rs:398`, `crates/stratum-node-cli/src/profile.rs:474`, `crates/stratum-node-cli/src/join.rs:157`). The member bodies and answers are types from `stratum-node-core`, not from this crate's `wire.rs` (`crates/stratum-node-cli/src/lifecycle.rs:9`). Exit codes 34 to 38 name five more server codes, a server error can carry a `hint`, and a signed pod request refused with 429 is retried with a fresh signature (`crates/stratum-node-cli/src/exit.rs:152`, `crates/stratum-node-cli/src/error.rs:230`, `crates/stratum-node-cli/src/gate.rs:344`). Step 3b-1 adds no command here; the client's part of its contract is the 429 retry (`docs/expectations/step-3b.md:377`).

After reading this topic you should be able to say which local checks the client applies before it signs anything during setup, how a lost claim response is recovered, how a backup response is verified before it is printed, which hosts the client will dial, which of its guarantees rest on an unsigned `/readyz`, how a tenant command chooses where to connect, what `join` checks before it signs, which listed children `export` follows, how its archive and manifest are put in place, what each member command signs and checks in the answer, how `suspend --wait` decides a suspension is enforced, what `profile init` will and will not overwrite, and which refusals are retried.

Not covered here: the server side of each route (NODE-03, NODE-04), admission end to end (FLOW-03), the claim body and signed-request types themselves (PUB-01), the schema and preview engine the client embeds (PUB-02), and the end-to-end claim and backup flows (FLOW-01, FLOW-02), the member lifecycle across the controller, gate and store (FLOW-04), and the whole Step 3 system (FLOW-06).

## For the business

`stratum` is the tool an operator installs on the machine that administers a node. It creates the operator's key, claims a freshly started node, changes its configuration with a preview-and-confirm step, records a checkpoint of the audit log and asks for backups.

It is deliberately suspicious of the node it talks to. Before the operator signs the claim that makes them administrator, the client works out for itself what configuration is being agreed to and refuses if the node disagrees; it checks that a backup really was signed by the node before reporting it. What it cannot do in this release is prove it is talking to the genuine node rather than an impostor that knows the node's public identity, because there is no encrypted, authenticated connection yet. An operator who skips the node-identity pin during setup trusts whatever answers on the local port with the one-time token that confers ownership.

An administrator can also suspend a member, resume them, take an encrypted archive of their pod, remove them and read where a member stands. Suspending needs nothing from the member, and the tool can wait until the node reports the suspension as enforced. Removing without an archive is a choice the administrator makes on the command line, and the tool says so before it asks and signs it, so the node records who made it. A member has a public profile card the tool writes when they join, and anyone can read it with `stratum profile show`, with no key, even while the member is suspended.

Exit codes are stable and documented, so the tool can be scripted. Its output never shows the operator's secret key or the bootstrap token, even if a hostile node echoes the token back.

## PUB-03.1 What the crate is made of

```mermaid
flowchart TB
    MAIN["stratum binary, clap parsing only<br/>crates/stratum-node-cli/src/main.rs:864"]
    subgraph LIB["stratum_node_cli library"]
        SES["Session, one node, one key, one output<br/>crates/stratum-node-cli/src/session.rs:132"]
        SET["setup and its resume path<br/>crates/stratum-node-cli/src/setup.rs:77"]
        CLI["blocking HTTP client, client.rs"]
        GTC["gate client, canonical origin and<br/>loopback connect address<br/>crates/stratum-node-cli/src/origin.rs:257"]
        TEN["join, pod, export, invite, member<br/>crates/stratum-node-cli/src/join.rs:117"]
        LIF["member suspend, resume, archive, remove, show<br/>crates/stratum-node-cli/src/lifecycle.rs:212"]
        PRF["profile init and show, shared with join<br/>crates/stratum-node-cli/src/profile.rs:180"]
        URL["LoopbackUrl<br/>crates/stratum-node-cli/src/url.rs:51"]
        KEY["operator key files<br/>crates/stratum-node-cli/src/key.rs:58"]
        TOK["BootstrapToken<br/>crates/stratum-node-cli/src/token.rs:43"]
        OUT["Output, sanitise and redact<br/>crates/stratum-node-cli/src/output.rs:130"]
        CHG["parse_changes, typed by the schema<br/>crates/stratum-node-cli/src/changes.rs:50"]
        EXIT["exit code table<br/>crates/stratum-node-cli/src/exit.rs:248"]
    end
    subgraph DEPS["published siblings only"]
        CORE["stratum-node-core<br/>crates/stratum-node-cli/Cargo.toml:28"]
        CONF["stratum-node-config<br/>crates/stratum-node-cli/Cargo.toml:29"]
    end
    MAIN --> SES
    SES --> SET
    SES --> CLI --> URL
    SES --> KEY
    SET --> TOK
    SES --> OUT
    SES --> CHG
    SES --> EXIT
    SES --> TEN --> GTC
    SES --> LIF
    TEN --> PRF
    CHG --> CONF
    SET --> CONF
    KEY --> CORE
    CLI --> CORE
```

**What it shows.** A thin binary over a library whose only Stratum dependencies are the two other published crates. `stratum-node-config` is used twice: to type `--set` values by the schema, and to derive the initial configuration locally during setup.

**Why it is this way.** The contract change that made the CLI "a client only" (`docs/expectations/step-1.md:98`): a crate published to crates.io cannot depend on the unpublished store and signer. The crate refuses to build off Unix because key-file protection relies on Unix permission bits (`crates/stratum-node-cli/src/lib.rs:88`).

**Invariant:** the client and the node must be built on the same `stratum-node-config` version, because setup compares the node's preview with its own derivation byte for byte (`crates/stratum-node-cli/src/setup.rs:129`, `docs/expectations/step-1.md:108`).

## PUB-03.2 Commands and how each ends

> **Superseded** by PUB-03.10 at 9137098 (frozen at d93cefc).

```mermaid
flowchart TB
    P{"clap parse<br/>crates/stratum-node-cli/src/main.rs:242"}
    P -- "usage error" --> E64["exit 64, plain text even under --json<br/>crates/stratum-node-cli/src/main.rs:246"]
    P --> D["dispatch to Session<br/>crates/stratum-node-cli/src/main.rs:261"]
    D --> K["key generate, key show<br/>no network"]
    D --> ST["status<br/>crates/stratum-node-cli/src/session.rs:170"]
    D --> CF["config schema, show, preview, apply<br/>crates/stratum-node-cli/src/session.rs:311"]
    D --> SU["setup<br/>crates/stratum-node-cli/src/setup.rs:77"]
    D --> SC["sign-challenge, offline<br/>crates/stratum-node-cli/src/session.rs:510"]
    D --> AC["audit checkpoint<br/>crates/stratum-node-cli/src/session.rs:382"]
    D --> BK["backup<br/>crates/stratum-node-cli/src/session.rs:419"]
    ST --> SX["0 ready, 3 unconfigured, 4 degraded<br/>crates/stratum-node-cli/src/session.rs:175"]
    CF --> E6["6 previewed, not confirmed<br/>crates/stratum-node-cli/src/error.rs:141"]
    SU --> E7["7 a local check refused the answer<br/>crates/stratum-node-cli/src/error.rs:139"]
    BK --> E7
    D --> ERR["CliError to exit code<br/>crates/stratum-node-cli/src/error.rs:128"]
    ERR --> E1["1 local, 2 unreachable, 5 protocol"]
    ERR --> E10["10 to 20 one per server code<br/>21 unknown code<br/>crates/stratum-node-cli/src/exit.rs:94"]
```

**What it shows.** Seven command groups behind one `Session`; `status` encodes readiness in its exit code, and every failure path, local or remote, ends in one of a fixed set of codes. The `--json` flag shapes results and run-time errors but not `clap`'s own usage errors.

**Why it is this way.** The exit table is part of the public surface and "stable across releases" (`crates/stratum-node-cli/src/exit.rs:1`), so scripts can branch on it. The README states the `--json` limit for usage errors explicitly (`crates/stratum-node-cli/README.md:38`).

**Tension (contract vs CLI):** the contract's error-code list includes `request_timeout` 408 (`docs/expectations/step-1.md:140`), which the controller emits (`crates/stratum-controller/src/api/error.rs:111`), but the client's server-code table at `d93cefc` had no entry for it, so a timed-out request exited 21, "unknown server error code" (`for_server_code` in `crates/stratum-node-cli/src/exit.rs` at that revision).

**Invariant:** a command that needs the operator key fails with `MissingKeyFile` before touching the network (`crates/stratum-node-cli/src/session.rs:601`, exit 64 at `crates/stratum-node-cli/src/error.rs:163`).

## PUB-03.3 A fresh setup: what is checked before anything is signed

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator
    participant SU as fresh_setup<br/>crates/stratum-node-cli/src/setup.rs:91
    participant LC as local derivation<br/>crates/stratum-node-cli/src/setup.rs:328
    participant ND as node API
    OP->>SU: setup with token file, optional set, optional expect-node
    SU->>SU: read token, parse changes, empty list allowed (:107)
    SU->>ND: GET readyz, unsigned (:110)
    SU->>SU: node DID equals expect-node if given (:111)
    SU->>SU: status unconfigured at revision 0, else refuse (:118)
    SU->>LC: seed text plus changes (:127)
    SU->>ND: unsigned preview of the same changes (:128)
    SU->>SU: node text and diff equal the local ones byte for byte (:129)
    SU->>ND: POST challenge for this key DID (:157)
    SU->>SU: check claim body, URL, method, nonce, expiry, base, config hash (:159)
    SU->>OP: show claim fields, ask or take yes (:169)
    SU->>SU: sign body verbatim, save resume file before sending (:181)
    SU->>ND: POST claim with token header (:186)
    Note over SU,ND: INVARIANT: config_sha256 must hash the locally derived text,<br/>crates/stratum-node-cli/src/setup.rs:395
```

**What it shows.** The order the code fixes: identity pin, state check, local derivation and comparison, challenge, claim-body checks, confirmation, save, send. Nothing is signed until every check has passed, and the signed request is on disk before it leaves the machine.

**Why it is this way.** Two round-3 contract changes. The first made the client recompute the previewed configuration from the seed and refuse unless the node's preview matches byte for byte, because the operator had been shown a diff but signed a hash of text supplied by the same untrusted response (`docs/expectations/step-1.md:108`). The second added the optional `--expect-node` (`docs/expectations/step-1.md:107`). The claim-body checks implement the contract rule that `config_sha256` is the SHA-256 of exactly the previewed text (`docs/expectations/step-1.md:144`).

**Tension (contract vs CLI):** `--expect-node` is the only defence against a local impostor on the port, but it compares against an unsigned `/readyz` (`crates/stratum-node-cli/src/setup.rs:110`, `crates/stratum-node-cli/src/setup.rs:111`), so an impostor that has learned the node DID passes the pin and receives the bootstrap token; the contract accepts this because Step 1 has no TLS (`docs/expectations/step-1.md:107`).

**Debt:** the pin is optional for `setup` (`crates/stratum-node-cli/src/main.rs:766`); without it the token goes to whatever answers on the loopback port, which the help text states but does not prevent (`crates/stratum-node-cli/src/main.rs:762`).

## PUB-03.4 The resume file: recovering a lost claim response

```mermaid
stateDiagram-v2
    [*] --> NoFile
    NoFile --> Saved: signed claim and token written 0600, exclusive
    Saved --> Sent: POST claim
    Sent --> Deleted: 2xx with matching administrator and node
    Sent --> Deleted: any 4xx, cannot succeed later
    Sent --> Kept: transport failure, protocol error or 5xx
    Kept --> Resent: rerun the same command
    Resent --> Sent: identical bytes, same token header
    Deleted --> [*]
    note right of Saved
        crates/stratum-node-cli/src/resume.rs:47
        token kept because the node deletes
        its token file once the claim commits
        crates/stratum-node-cli/src/resume.rs:21
    end note
    note right of Kept
        crates/stratum-node-cli/src/setup.rs:270
        4xx discard at
        crates/stratum-node-cli/src/setup.rs:275
    end note
```

**What it shows.** The resume file holds everything needed to resend the identical claim request, token included. It survives exactly the failures after which the node may already have committed, and is removed after success or a definite refusal.

**Why it is this way.** E1.8 requires that a client whose response was lost can repeat the same signed request and receive the stored result (`docs/expectations/step-1.md:50`), and the contract matches a repeat by event ID before any token or already-bound check (`docs/expectations/step-1.md:153`). The presence of the file alone selects the resume path (`crates/stratum-node-cli/src/setup.rs:84`).

**Invariant:** a resend never mixes a saved claim with a different key or claim URL: the claimant must be this key (`crates/stratum-node-cli/src/setup.rs:216`) and the saved URL must equal this client's claim URL (`crates/stratum-node-cli/src/setup.rs:203`).

**Open:** on the resume path `/readyz` is consulted only when `--expect-node` is given (`crates/stratum-node-cli/src/setup.rs:223`); a resend without the pin carries the saved token to whatever answers on the port. Is the pin meant to be required for a resend, as it is for `sign-challenge`?

## PUB-03.5 Offline signing with sign-challenge

```mermaid
flowchart TB
    U{"--url is an origin, or ends in<br/>the claim path?<br/>crates/stratum-node-cli/src/session.rs:541"}
    U -- "other path" --> R64["usage error, nothing signed<br/>crates/stratum-node-cli/src/session.rs:546"]
    U --> F["read claim body file, any mode, 64 KiB cap<br/>crates/stratum-node-cli/src/session.rs:550"]
    F --> PB["ClaimBody parse<br/>crates/stratum-node-cli/src/session.rs:555"]
    PB --> CL{"claimant is this key?<br/>crates/stratum-node-cli/src/session.rs:564"}
    CL -- "no" --> RF["refused, exit 7"]
    CL --> CH{"names --expect-node and not expired?<br/>crates/stratum-node-cli/src/session.rs:571"}
    CH -- "no" --> RF
    CH --> SG["sign POST for the claim URL<br/>crates/stratum-node-cli/src/session.rs:573"]
    SG --> PR["print Authorization value"]
    OPEN["OPEN: config hash and base revision<br/>are signed as issued, unchecked offline<br/>crates/stratum-node-cli/src/session.rs:516"]
    CH -.-> OPEN
```

**What it shows.** The air-gapped path for an operator whose key never touches the node's host. The expected node DID is a required argument supplied by the operator, never read from the file, and only the claim route can be signed.

**Why it is this way.** Round 3 found that offline signing compared the claim's node with itself; the contract change made `--expect-node` mandatory for `sign-challenge` (`docs/expectations/step-1.md:107`, `crates/stratum-node-cli/src/main.rs:121`). The README directs the operator to review the challenge response or use `setup` instead (`crates/stratum-node-cli/README.md:236`).

**Debt:** a substituted claim file for the right node and claimant but a different configuration is signed: offline there is no seed comparison, so the configuration hash and base revision the operator signs are whatever the file says (`crates/stratum-node-cli/src/session.rs:516`, `crates/stratum-node-cli/src/session.rs:517`).

## PUB-03.6 Backup: verifying the answer before printing it

```mermaid
flowchart TB
    RZ["GET readyz, node DID<br/>crates/stratum-node-cli/src/session.rs:437"]
    EX{"--expect-node given and different?<br/>crates/stratum-node-cli/src/session.rs:438"}
    EX -- "yes" --> RF["refused, nothing signed"]
    EX --> POST["signed POST backup with node and operation id<br/>crates/stratum-node-cli/src/session.rs:447"]
    POST --> V1["manifest is a valid signed event<br/>crates/stratum-node-cli/src/session.rs:449"]
    V1 --> V2["author is the readyz node DID<br/>crates/stratum-node-cli/src/session.rs:452"]
    V2 --> V3["kind 30078, NIP-78<br/>crates/stratum-node-cli/src/session.rs:459"]
    V3 --> V4["checkpoint text shape seq and 64 hex<br/>crates/stratum-node-cli/src/session.rs:465"]
    V4 --> V5["content stratum-backup version 1, 2 or 3,<br/>any other refused, exit 7<br/>crates/stratum-node-cli/src/session.rs:755"]
    V5 --> V6["names this node<br/>crates/stratum-node-cli/src/session.rs:775"]
    V6 --> V7["signed audit_checkpoint equals response checkpoint<br/>crates/stratum-node-cli/src/session.rs:781"]
    V7 --> V8["files exactly stratum.db, stratum.toml, node-key.age,<br/>or the .age forms of the first two in version 3,<br/>then pods.tar.zst.age when pod_archive is present<br/>crates/stratum-node-cli/src/session.rs:787"]
    V8 --> PRT["print directory, checkpoint, revision, event id<br/>crates/stratum-node-cli/src/session.rs:482"]
    PRT --> KR["keystore sealed to N signer recipient(s),<br/>when the manifest lists them<br/>crates/stratum-node-cli/src/session.rs:494"]
```

**What it shows.** Eight checks stand between the node's backup response and the operator's terminal. Every printed fact except the directory path comes from the signed manifest; the directory is the node's unsigned statement of where it wrote the files.

**Why it is this way.** The contract makes the signed manifest one of the two checkpoints held outside the node (`docs/expectations/step-1.md:35`), so the value the operator copies down has to be the signed one. The rustdoc states the unsigned-directory exception (`crates/stratum-node-cli/src/session.rs:419`). A fresh random operation ID is minted unless the operator passes one, because reusing an ID for a different outcome is a 409 (`docs/expectations/step-1.md:121`, `crates/stratum-node-cli/src/session.rs:850`).

**Invariant:** the client reads manifest format versions 1, 2 and 3 and refuses any other before parsing the rest, with "this client reads versions 1, 2 and 3". A `pod_archive` member must be absent in version 1 and present in version 2; in version 3 it is optional and decides whether the pod archive is listed (`crates/stratum-node-cli/src/session.rs:755`, `crates/stratum-node-cli/src/session.rs:760`, `crates/stratum-node-cli/src/session.rs:771`, `crates/stratum-node-cli/src/session.rs:788`). The signed `keystore_recipients` list is accepted in any version; `--json` reports it whole and the text output prints only its count (`crates/stratum-node-cli/src/session.rs:478`, `crates/stratum-node-cli/src/wire.rs:187`). The backup request waits up to 15 minutes, because the node may wait 90 s for the gate to drain before it builds anything (`crates/stratum-node-cli/src/session.rs:46`, `docs/expectations/step-2.md:217`).

**Drift (doc vs code):** the rustdoc of `backup` still says the manifest must be version 1 and list the three backup files (`crates/stratum-node-cli/src/session.rs:417`), while the code accepts versions 2 and 3, with a fourth file and with sealed file names (`crates/stratum-node-cli/src/session.rs:756`, `crates/stratum-node-cli/src/session.rs:757`, `crates/stratum-node-cli/src/wire.rs:161`).

**Open:** the per-file `sha256` and `size` in the manifest are parsed but not checked by the client, which leaves that to `stratumd restore` (`crates/stratum-node-cli/src/wire.rs:205`); nothing in the client confirms the files at the printed directory match the manifest it verified.

## PUB-03.7 Which hosts the client dials, and how

```mermaid
flowchart TB
    IN["--url or STRATUM_URL<br/>default loopback, port 7460<br/>crates/stratum-node-cli/src/main.rs:71"]
    H{"host is canonical 127.0.0.0/8 IPv4,<br/>[::1] or localhost?<br/>crates/stratum-node-cli/src/url.rs:172"}
    IN --> PS["http only, no user info,<br/>printable path, no query<br/>crates/stratum-node-cli/src/url.rs:135"]
    PS --> H
    H -- "no" --> RJ["refused, exit 64"]
    H --> CN["connect host: localhost becomes 127.0.0.1,<br/>no name lookup<br/>crates/stratum-node-cli/src/url.rs:84"]
    CN --> AG["agent: no proxy, no redirects,<br/>no compression, 30 s, 4 MiB body cap<br/>crates/stratum-node-cli/src/client.rs:117"]
    AG --> HD["Host is host and port as written,<br/>signed URL keeps localhost<br/>crates/stratum-node-cli/src/client.rs:181"]
    HD --> SAME{"request URL on this origin?<br/>crates/stratum-node-cli/src/client.rs:142"}
    SAME -- "no" --> LF["local failure, never dialled"]
```

**What it shows.** The client refuses every host the node's `Host` policy would refuse, never resolves a name, and sends a `Host` header from which the node rebuilds exactly the URL that was signed.

**Why it is this way.** The node verifies the signed `u` tag against `http://<Host><path>` (`docs/expectations/step-1.md:34`), and the contract widened `Host` to any `127.0.0.0/8` literal (`docs/expectations/step-1.md:104`). Dialling `localhost` as a literal keeps `/etc/hosts` or a resolver from sending the token off the machine (`crates/stratum-node-cli/src/url.rs:67`).

**Invariant:** a signed request is never replayed to another URL: proxies are off and redirects are capped at zero (`crates/stratum-node-cli/src/client.rs:118`, `crates/stratum-node-cli/src/client.rs:119`).

## PUB-03.8 Wire shapes the client reads and writes

```mermaid
classDiagram
    class ChallengeRequest {
        did DidNostr
        base_revision u64
        changes list of Change
        crates/stratum-node-cli/src/wire.rs:24
    }
    class ChallengeResponse {
        challenge_id ChallengeId
        claim_body String
        url String
        method String
        expires_at UnixTime
        crates/stratum-node-cli/src/wire.rs:89
    }
    class ApplyRequest {
        node DidNostr
        operation_id OperationId
        base_revision u64
        changes list of Change
        crates/stratum-node-cli/src/wire.rs:32
    }
    class Readyz {
        status String
        head_revision u64
        node_did DidNostr
        api_version u64
        crates/stratum-node-cli/src/wire.rs:48
    }
    class BackupManifest {
        format String
        format_version u64
        node_did DidNostr
        audit_checkpoint String
        files list of ManifestFile
        pod_archive optional, format 2
        crates/stratum-node-cli/src/wire.rs:173
    }
    class ErrorEnvelope {
        error ErrorDetail
        errors list of ValidationEntry
        crates/stratum-node-cli/src/wire.rs:222
    }
    ChallengeRequest ..> ChallengeResponse : answered by
    ApplyRequest ..> Readyz : node taken from
```

**What it shows.** Requests are serialised once in a fixed field order and those exact bytes are signed and sent; responses ignore members they do not name, except the backup manifest, which refuses unknown fields. The `node` in every mutating request is the DID `/readyz` reported (`crates/stratum-node-cli/src/session.rs:354`).

**Why it is this way.** Signing the bytes sent avoids any re-serialisation mismatch (`crates/stratum-node-cli/src/wire.rs:4`); tolerating new response members keeps an older client readable against a node that adds one, such as `/readyz` `restored` and `image_digests`, which the client does not model (`docs/expectations/step-1.md:130`), and the Step 2 `pod` and `build` members, which it does not model either (`crates/stratum-node-cli/src/wire.rs:48`). The manifest's Step 2 `pod_archive` member is modelled and checked (`crates/stratum-node-cli/src/wire.rs:183`).

**Drift (wire.rs vs contract):** the client's comment says the contract does not say at which level an `invalid` error's `errors` sits, and reads both (`crates/stratum-node-cli/src/wire.rs:219`), while the contract now states that `errors` sits inside the `error` object (`docs/expectations/step-1.md:155`).

## PUB-03.9 Secret files and what the terminal can show

```mermaid
flowchart TB
    subgraph FILES["files read through one checked open"]
        RD["open once with O_NOFOLLOW, O_NONBLOCK, O_CLOEXEC,<br/>then type, mode, owner on the descriptor<br/>crates/stratum-node-cli/src/private_file.rs:87"]
        KF["key file and resume file: OwnerOnly<br/>crates/stratum-node-cli/src/key.rs:92"]
        TF["token file and claim body: any mode<br/>crates/stratum-node-cli/src/token.rs:59"]
        MB["mode check is group and other bits only<br/>crates/stratum-node-cli/src/private_file.rs:19"]
    end
    subgraph OUTP["everything written"]
        REG["token registered on read, hex any case<br/>and four base64 forms<br/>crates/stratum-node-cli/src/redact.rs:30"]
        SIG["every Authorization value signed is registered,<br/>kept as digests, never forgotten<br/>crates/stratum-node-cli/src/redact.rs:123"]
        SAN["node text has control characters escaped<br/>crates/stratum-node-cli/src/output.rs:184"]
        RED["every line passes redact<br/>crates/stratum-node-cli/src/output.rs:145"]
    end
    RD --> KF
    RD --> TF
    KF --> MB
    TF --> REG --> RED
    SIG --> RED
    SAN --> RED
```

**What it shows.** Secret-bearing files are opened once and checked on the open descriptor, so a symbolic link or FIFO swapped in at the path is refused without blocking. The token, once read, is replaced by `<redacted>` in everything the process writes, including text a hostile node sends back. Every `Authorization` value the process signs is registered too, for the life of the process however many follow; it is held only as digests of its first 64 characters and of the whole token, and an echoed header prints as `Nostr <redacted>` because the scheme word is not secret (`crates/stratum-node-cli/src/redact.rs:3`, `crates/stratum-node-cli/src/redact.rs:70`, `crates/stratum-node-cli/src/redact.rs:118`).

**Why it is this way.** E1.12 requires that secret bytes never appear in CLI output, including error paths (`docs/expectations/step-1.md:54`). The operator key is never sent to the node, so it cannot be reflected, and is not registered for redaction (`crates/stratum-node-cli/src/redact.rs:10`).

**Drift (key.rs vs private_file.rs):** the key loader's rustdoc and the error message both say a mode "wider than 0600" is refused (`crates/stratum-node-cli/src/key.rs:87`, `crates/stratum-node-cli/src/private_file.rs:37`), but the check clears only group and other bits, so an owner-executable `0700` key file is accepted (`crates/stratum-node-cli/src/private_file.rs:102`).

**Drift (README vs stratumd):** the README tells the operator to read the node DID from a log line shaped `stratumd listening … node=did:nostr:…` (`crates/stratum-node-cli/README.md:166`); `stratumd` prints `listening on http://<addr> node <did>` with no `node=` (`crates/stratum-controller/src/main.rs:295`).

**Invariant:** a new key or resume file is never readable by others and never replaces anything: its contents are written to a hidden temporary file created exclusively with mode `0600`, synced, and only then moved to the final name by a placement that refuses an existing target, so an existing file or link is never followed or overwritten and a process killed part-way leaves nothing under the final name (`crates/stratum-node-cli/src/private_file.rs:124`, `crates/stratum-node-cli/src/private_file.rs:152`, `crates/stratum-node-cli/src/private_file.rs:153`, `crates/stratum-node-cli/src/private_file.rs:161`, `crates/stratum-node-cli/src/private_file.rs:206`).

## PUB-03.10 Commands and how each ends

```mermaid
flowchart TB
    P{"clap parse<br/>crates/stratum-node-cli/src/main.rs:865"}
    P -- "usage error" --> E64["exit 64, plain text even under --json<br/>crates/stratum-node-cli/src/main.rs:869"]
    P --> D["dispatch to Session<br/>crates/stratum-node-cli/src/main.rs:884"]
    D --> K["key generate, key show<br/>no network"]
    D --> ST["status<br/>crates/stratum-node-cli/src/session.rs:180"]
    D --> CF["config schema, show, preview, apply<br/>crates/stratum-node-cli/src/session.rs:321"]
    D --> SU["setup<br/>crates/stratum-node-cli/src/setup.rs:77"]
    D --> SC["sign-challenge, offline<br/>crates/stratum-node-cli/src/session.rs:535"]
    D --> AC["audit checkpoint<br/>crates/stratum-node-cli/src/session.rs:392"]
    D --> BK["backup<br/>crates/stratum-node-cli/src/session.rs:429"]
    BK ~~~ D2["Step 2 and Step 3a commands"]
    D2 --> IV["invite create, list, revoke<br/>member list, repair, cancel<br/>crates/stratum-node-cli/src/main.rs:924"]
    D2 --> MV["member show, suspend, resume, archive, remove<br/>crates/stratum-node-cli/src/main.rs:989"]
    D2 --> PF["profile init, show<br/>crates/stratum-node-cli/src/main.rs:941"]
    D2 --> JN["join, through the gate<br/>crates/stratum-node-cli/src/main.rs:926"]
    D2 --> PD["pod ls, get, put, rm, acl<br/>crates/stratum-node-cli/src/main.rs:940"]
    D2 --> EX["export<br/>crates/stratum-node-cli/src/main.rs:945"]
    JN --> E8["8 a bounded wait ran out: join --wait-secs<br/>or member suspend --wait<br/>crates/stratum-node-cli/src/exit.rs:13"]
    EX --> E9["9 archive written, an entry changed,<br/>vanished or was skipped<br/>crates/stratum-node-cli/src/exit.rs:14"]
    MV --> E8
    JN --> E7
    PF --> E7
    ST --> SX["0 ready, 3 unconfigured, 4 degraded<br/>crates/stratum-node-cli/src/session.rs:185"]
    CF --> E6["6 previewed, not confirmed<br/>crates/stratum-node-cli/src/error.rs:174"]
    SU --> E7["7 a local check refused the answer<br/>crates/stratum-node-cli/src/error.rs:172"]
    BK --> E7
    D --> ERR["CliError to exit code<br/>crates/stratum-node-cli/src/error.rs:161"]
    ERR --> E1["1 local, 2 unreachable, 5 protocol"]
    ERR --> E10["10 to 38 one per server code,<br/>37 unassigned, 21 unknown code<br/>crates/stratum-node-cli/src/exit.rs:248"]
```

**What it shows.** The Step 1 command groups behind one `Session`, the Step 2 commands beside them, and the Step 3a commands: the administrator's invitation and member commands on the loopback API (`member` now also `show`, `suspend`, `resume`, `archive` and `remove`), and the tenant's `join`, `pod`, `export` and `profile` through the gate. `status` encodes readiness in its exit code, and every failure path, local or remote, ends in one of a fixed set of codes. The `--json` flag shapes results and run-time errors but not `clap`'s own usage errors.

**Why it is this way.** The exit table is part of the public surface and "stable across releases" (`crates/stratum-node-cli/src/exit.rs:1`), so scripts can branch on it; every Step 2 error code has its own exit status, `request_timeout` included (`crates/stratum-node-cli/src/exit.rs:261`), and Step 3a gives `suspended`, `archive_required`, `pod_data_present`, `lease_expired` and `pod_unavailable` the statuses 34 to 38 (`crates/stratum-node-cli/src/exit.rs:273`, `crates/stratum-node-cli/src/exit.rs:276`). The `app_forbidden` code shares the status of `forbidden` and `rate_limited` that of `too_many_requests` (`crates/stratum-node-cli/src/exit.rs:252`, `crates/stratum-node-cli/src/exit.rs:266`). Exit 8 now also ends `member suspend --wait` (`crates/stratum-node-cli/src/exit.rs:78`). E2.27 names the Step 2 commands (`docs/expectations/step-2.md:92`). The README states the `--json` limit for usage errors explicitly (`crates/stratum-node-cli/README.md:38`).

**Invariant:** a command that needs the operator key fails with `MissingKeyFile` before touching the network (`crates/stratum-node-cli/src/session.rs:601`, exit 64 at `crates/stratum-node-cli/src/error.rs:163`).

## PUB-03.11 Where a tenant command connects, and what it signs

```mermaid
flowchart TB
    OR["--origin, one spelling only: http or https,<br/>lowercase host, no default port, no path<br/>crates/stratum-node-cli/src/origin.rs:122"]
    CA["--connect host and port, a loopback literal,<br/>port written, canonical form<br/>crates/stratum-node-cli/src/origin.rs:341"]
    NT["GateTarget new<br/>crates/stratum-node-cli/src/origin.rs:271"]
    HS{"https origin without --connect?<br/>crates/stratum-node-cli/src/origin.rs:275"}
    RF["usage error: the remote transport<br/>arrives with the public origin"]
    HL{"http origin without --connect<br/>on a loopback address?<br/>crates/stratum-node-cli/src/origin.rs:282"}
    TG["requests sent to the connect address,<br/>Host is the origin's authority,<br/>URL signed is the origin plus path<br/>crates/stratum-node-cli/src/origin.rs:108"]
    OR --> NT
    CA --> NT
    NT --> HS
    HS -- "yes" --> RF
    HS -- "no" --> HL
    HL -- "no" --> RF
    HL -- "yes" --> TG
```

**What it shows.** A tenant command holds two addresses: the canonical origin it signs for and whose authority it sends as `Host`, and the loopback address it actually dials (`crates/stratum-node-cli/src/origin.rs:94`, `crates/stratum-node-cli/src/origin.rs:301`). The origin is kept in the single spelling the node's configuration allows, because the gate compares the signed URL and `Host` with it byte for byte (`crates/stratum-node-cli/src/origin.rs:43`).

**Why it is this way.** E2.27: tenant commands take the canonical origin and a `--connect` to reach it over plain HTTP on a local address, and refuse an `https://` origin without one (`docs/expectations/step-2.md:92`). The client has no TLS transport until the public origin step (`docs/expectations/step-2.md:22`).

**Invariant:** a signed tenant request never leaves the machine in clear text: the connect address must be a loopback literal, and `localhost` is dialled as `127.0.0.1` without a name lookup (`crates/stratum-node-cli/src/origin.rs:230`, `crates/stratum-node-cli/src/origin.rs:345`).

## PUB-03.12 What `join` checks before it signs

```mermaid
flowchart TB
    NO["GET the admission notice, unsigned<br/>crates/stratum-node-cli/src/join.rs:370"]
    N1{"notice names the node<br/>the invitation names?<br/>crates/stratum-node-cli/src/join.rs:374"}
    N2{"notice origin is the canonical origin?<br/>crates/stratum-node-cli/src/join.rs:381"}
    N3{"text hashes to the hash the node reports?<br/>crates/stratum-node-cli/src/join.rs:388"}
    N4{"and to the notice this client was built with?<br/>crates/stratum-node-cli/src/join.rs:395"}
    RF["refused, exit 7, nothing signed"]
    SH["notice shown, confirmation asked<br/>crates/stratum-node-cli/src/join.rs:132"]
    RD["redeem with the signed admission claim<br/>crates/stratum-node-cli/src/join.rs:230"]
    OW{"caller's own operation says suspended?<br/>crates/stratum-node-cli/src/join.rs:430"}
    PR["probe written, read back and deleted<br/>crates/stratum-node-cli/src/join.rs:316"]
    PO["profile card and its ACL written if missing<br/>crates/stratum-node-cli/src/profile.rs:180"]
    CF{"confirmation names this member<br/>at its own pod URL, active?<br/>crates/stratum-node-cli/src/join.rs:180"}
    NO --> N1
    N1 -- "no" --> RF
    N1 -- "yes" --> N2
    N2 -- "no" --> RF
    N2 -- "yes" --> N3
    N3 -- "no" --> RF
    N3 -- "yes" --> N4
    N4 -- "no" --> RF
    N4 -- "yes" --> OW
    OW -- "yes" --> RF
    OW -- "no" --> SH --> RD --> PR --> PO --> CF
    CF -- "no" --> RF
```

**What it shows.** The client-side half of admission. A caller who is already a member continues from where an earlier run stopped without redeeming again, and a lost redemption response is answered by resending the identical signed request once (`crates/stratum-node-cli/src/join.rs:76`, `crates/stratum-node-cli/src/join.rs:85`). A suspended caller is refused before the notice is shown, and a removed or cancelled key is treated as not yet a member, so the join goes on to redeem a new invitation and the node decides (`crates/stratum-node-cli/src/join.rs:307`, `crates/stratum-node-cli/src/join.rs:435`). After the probe the client writes the member's public profile and then confirms (`crates/stratum-node-cli/src/join.rs:157`). The whole exchange across the gate and the controller is FLOW-03.

**Why it is this way.** E2.27 requires `join` to show the notice, check that the node reached is the node the invitation names, and write and read the probe before it confirms (`docs/expectations/step-2.md:92`); `active` records that statement by the owner (`docs/expectations/step-2.md:56`). Step 3a has the owner's client write the card while the member is still `provisioned`, before it confirms, because the controller has no pod access over HTTP (`docs/expectations/step-3a.md:79`, `docs/expectations/step-3a.md:165`). Comparing the notice with the one built into the client means a node cannot have a tenant sign a different notice from the one the client shows.

**Invariant:** a suspended key signs nothing for redemption: the client reads its own operation first and stops on the `suspended` refusal, so no prompt is shown that the node would refuse after (`crates/stratum-node-cli/src/join.rs:418`, `docs/expectations/step-3a.md:74`).

**Debt:** a card that exists and does not name the member does not stop the join: the profile step reports the conflict, writes no ACL, and the join confirms anyway, leaving a pod with no public profile until `profile init --replace` (`crates/stratum-node-cli/src/profile.rs:189`, `crates/stratum-node-cli/src/join.rs:160`).

**Invariant:** every pod URL the node reports must be exactly the canonical origin, `/pods/`, the caller's key and a slash (`crates/stratum-node-cli/src/join.rs:104`, `crates/stratum-node-cli/src/join.rs:456`).

## PUB-03.13 Which listed children `export` follows

```mermaid
flowchart TB
    RA["root ACL fetched first<br/>crates/stratum-node-cli/src/export.rs:246"]
    LS["container listed, breadth first<br/>crates/stratum-node-cli/src/export.rs:249"]
    RD{"listing answered with a redirect?<br/>crates/stratum-node-cli/src/export.rs:314"}
    SK["recorded as skipped, never followed<br/>crates/stratum-node-cli/src/export.rs:322"]
    ID{"listed id: no query, fragment,<br/>percent-encoding or whitespace<br/>crates/stratum-node-cli/src/listing.rs:109"}
    AB{"absolute URL on exactly the canonical origin,<br/>root-relative, or relative?<br/>crates/stratum-node-cli/src/listing.rs:112"}
    PP{"parses as a PodPath<br/>crates/stratum-node-cli/src/listing.rs:131"}
    SP{"same pod as the container?<br/>crates/stratum-node-cli/src/listing.rs:132"}
    UN{"strictly under the container?<br/>crates/stratum-node-cli/src/listing.rs:138"}
    FT["fetched, and its sibling ACL asked for<br/>crates/stratum-node-cli/src/export.rs:283"]
    LM["stop at 100000 entries or 64 GiB<br/>crates/stratum-node-cli/src/export.rs:28"]
    RA --> LS --> RD
    RD -- "yes" --> SK
    RD -- "no" --> ID
    ID -- "no" --> SK
    ID -- "yes" --> AB
    AB -- "no" --> SK
    AB -- "yes" --> PP
    PP -- "no" --> SK
    PP -- "yes" --> SP
    SP -- "no" --> SK
    SP -- "yes" --> UN
    UN -- "no" --> SK
    UN -- "yes" --> FT --> LM
```

**What it shows.** `export` walks the caller's own pod over signed requests and follows a listed child only if it resolves onto the canonical origin, obeys the gate's path rules and lies under the container it was listed in (`crates/stratum-node-cli/src/listing.rs:91`). Each container's and resource's sibling ACL is asked for (`crates/stratum-node-cli/src/export.rs:254`). After the walk every entry is checked again, and what changed or vanished is reported rather than hidden (`crates/stratum-node-cli/src/export.rs:454`); the manifest is written beside the archive (`crates/stratum-node-cli/src/export.rs:41`), and the two are put in place as PUB-03.14 shows.

**Why it is this way.** E2.21 fixes the resolution rule, the refusal of redirects, the ACL walk and the limits (`docs/expectations/step-2.md:86`). The manifest sits beside the archive because a manifest inside it cannot hold the archive's hash (`docs/expectations/step-2.md:210`). The export is not a snapshot, an accepted limit (`docs/expectations/step-2.md:224`).

**Invariant:** no dot segment is resolved away: a child is parsed as a `PodPath` as written, so `..` is refused rather than normalised into another pod (`crates/stratum-node-cli/src/listing.rs:96`, `crates/stratum-node-cli/src/listing.rs:131`).

## PUB-03.14 How an export's two files are put in place

```mermaid
flowchart TB
    CA{"without --force: archive or manifest<br/>name already taken?<br/>crates/stratum-node-cli/src/export.rs:864"}
    TMP["archive and manifest written under hidden<br/>temporary names, mode 0600, synced<br/>crates/stratum-node-cli/src/export.rs:870"]
    MD{"--force?<br/>crates/stratum-node-cli/src/export.rs:723"}
    PA["archive placed by a rename that<br/>never replaces<br/>crates/stratum-node-cli/src/export.rs:747"]
    PM["manifest placed the same way, last<br/>crates/stratum-node-cli/src/export.rs:749"]
    WD["archive withdrawn if its name<br/>still holds the same file<br/>crates/stratum-node-cli/src/export.rs:752"]
    AS["old manifest moved aside,<br/>directory synced<br/>crates/stratum-node-cli/src/export.rs:763"]
    RA["archive renamed over the old one<br/>crates/stratum-node-cli/src/export.rs:776"]
    RB["old manifest moved back,<br/>old pair unchanged<br/>crates/stratum-node-cli/src/export.rs:777"]
    RM["old manifest discarded,<br/>new manifest renamed into place<br/>crates/stratum-node-cli/src/export.rs:794"]
    SY["directory synced<br/>crates/stratum-node-cli/src/export.rs:727"]
    RF["refused, exit with the name<br/>that already exists<br/>crates/stratum-node-cli/src/export.rs:735"]
    CA -- "yes" --> RF
    CA -- "no" --> TMP --> MD
    MD -- "no" --> PA
    PA -- "taken" --> RF
    PA -- "placed" --> PM
    PM -- "taken" --> WD --> RF
    PM -- "placed" --> SY
    MD -- "yes" --> AS --> RA
    RA -- "fails" --> RB
    RA -- "done" --> RM --> SY
```

**What it shows.** The manifest is the commit point: the archive is put in place first and the manifest last, so a manifest under its final name always describes the archive beside it, and an archive with no manifest is an export that did not finish (`crates/stratum-node-cli/src/export.rs:703`). Without `--force` both names are created by a placement that refuses an existing target, so a file that appears at either name after the early absence check is kept and the export fails; if the manifest's name was taken, the archive placed a moment before is removed only if its name still holds the same inode (`crates/stratum-node-cli/src/export.rs:707`, `crates/stratum-node-cli/src/private_file.rs:206`). With `--force` the old manifest is set aside before the archive is replaced and put back if the archive cannot be moved (`crates/stratum-node-cli/src/export.rs:713`).

**Why it is this way.** E2.21 states the order and that without `--force` neither name is ever replaced (`docs/expectations/step-2.md:86`). The placement is one `renameat2` with `RENAME_NOREPLACE` on Linux, and falls back to a hard link and unlink where that is unsupported, never to a plain rename (`crates/stratum-node-cli/src/private_file.rs:200`, `crates/stratum-node-cli/src/private_file.rs:210`, `crates/stratum-node-cli/src/private_file.rs:222`).

**Invariant:** no manifest is ever left beside an archive it does not describe: every path that places the archive either places the manifest after it, restores the old pair, or leaves the archive with no manifest (`crates/stratum-node-cli/src/export.rs:719`, `crates/stratum-node-cli/src/export.rs:796`).

**Debt:** two renames cannot be one atomic step, so a failure or crash between them leaves an archive with no manifest and, under `--force`, possibly a hidden set-aside manifest; concurrent forced exports to one name are not coordinated (`crates/stratum-node-cli/src/export.rs:719`, `crates/stratum-node-cli/src/export.rs:721`).

## PUB-03.15 The member commands: what is signed, what is checked in the answer

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator
    participant SA as send_action<br/>crates/stratum-node-cli/src/lifecycle.rs:562
    participant ND as node API
    participant WE as wait_enforced<br/>crates/stratum-node-cli/src/lifecycle.rs:600
    OP->>SA: member suspend did, optionally wait
    SA->>ND: GET readyz for the node DID (crates/stratum-node-cli/src/lifecycle.rs:573)
    SA->>OP: ask for confirmation, or take yes (crates/stratum-node-cli/src/lifecycle.rs:574)
    SA->>OP: print the operation id before sending (crates/stratum-node-cli/src/lifecycle.rs:577)
    SA->>ND: POST members pk suspend, signed, body is node and operation id (crates/stratum-node-cli/src/lifecycle.rs:583)
    ND-->>SA: state, enforcement, directory_rev, suspension
    SA->>SA: refuse unless the state is suspended (crates/stratum-node-cli/src/lifecycle.rs:226)
    SA->>WE: wait up to the limit for this suspension number (crates/stratum-node-cli/src/lifecycle.rs:242)
    loop every 2 seconds until the deadline
        WE->>ND: GET members pk, signed (crates/stratum-node-cli/src/lifecycle.rs:620)
        ND-->>WE: current MemberView
        WE->>WE: refuse if the state or the suspension number changed (crates/stratum-node-cli/src/lifecycle.rs:629)
    end
    WE-->>SA: enforced, or TimedOut which exits 8 (crates/stratum-node-cli/src/lifecycle.rs:610)
    Note over SA,ND: INVARIANT: remove sends require_archive in the signed body,<br/>and the answer is refused if it contradicts the request,<br/>crates/stratum-node-cli/src/lifecycle.rs:476
```

**What it shows.** `suspend`, `resume`, `archive` and `remove` share one path: read `/readyz` for the node DID, confirm, print the operation ID, sign and send one body, and parse the answer into the core types (`crates/stratum-node-cli/src/lifecycle.rs:562`, `crates/stratum-node-cli/src/lifecycle.rs:657`). `suspend --wait` then polls the single-member view until the node reports that suspension `enforced`. `archive` allows 15 minutes, because the node pauses writes while it reads the pod (`crates/stratum-node-cli/src/lifecycle.rs:48`, `crates/stratum-node-cli/src/lifecycle.rs:585`). `show` reads one member and refuses an answer about another DID (`crates/stratum-node-cli/src/lifecycle.rs:548`, `crates/stratum-node-cli/src/lifecycle.rs:695`).

**Why it is this way.** The routes, their bodies and the operation-ID binding are the contract's (`docs/expectations/step-3a.md:121`). Enforcement is per suspension and falls back to 310 seconds after the gate was last answered, so the default wait is 330 seconds, longer than that bound (`docs/expectations/step-3a.md:68`, `crates/stratum-node-cli/src/lifecycle.rs:35`). The operation ID is printed before the request so a retry after a lost response reuses it with the same request (`crates/stratum-node-cli/src/lifecycle.rs:577`). Archive is refused by the node unless the suspension is enforced (`docs/expectations/step-3a.md:170`).

**Invariant:** the waiver is explicit at every step: `--no-archive` prints the waiver notice before the question, is written into the signed body, and is checked against the node's answer, so an answer that records an archive for a waived request, or a waiver for a required archive, is refused with exit 7 (`crates/stratum-node-cli/src/lifecycle.rs:460`, `crates/stratum-node-cli/src/lifecycle.rs:663`, `crates/stratum-node-cli/src/lifecycle.rs:478`, `crates/stratum-node-cli/src/lifecycle.rs:484`, `docs/expectations/step-3a.md:95`).

**Invariant:** a wait never reports another suspension as enforced: it always reads the current view, since the stored answer of a resend may describe a suspension since resumed, and it stops with a refusal if the state is no longer `suspended` or the suspension number differs (`crates/stratum-node-cli/src/lifecycle.rs:232`, `crates/stratum-node-cli/src/lifecycle.rs:629`).

**Open:** `member suspend` without `--wait` exits 0 while the suspension is still `enforcing`, and says only in its output that the gate may still admit requests for up to 310 seconds (`crates/stratum-node-cli/src/lifecycle.rs:264`, `crates/stratum-node-cli/src/lifecycle.rs:718`). Is the exit status meant to say that the member is already refused?

**Debt:** the `directory` of an archive answer is the node's unsigned text, so it is escaped before printing and the reference the operator should keep is the manifest's event ID (`crates/stratum-node-cli/src/lifecycle.rs:395`, `crates/stratum-node-cli/src/lifecycle.rs:401`). Nothing in the command checks the archive's files; verification is `stratumd verify-archive` (`docs/expectations/step-3a.md:170`).

## PUB-03.16 `profile init`, `profile show` and the card `join` writes

```mermaid
flowchart TB
    G1["GET the card, signed<br/>crates/stratum-node-cli/src/profile.rs:215"]
    A404{"404?<br/>crates/stratum-node-cli/src/profile.rs:220"}
    PC["PUT the standard card, create only<br/>crates/stratum-node-cli/src/profile.rs:221"]
    P412{"412, it appeared meanwhile?<br/>crates/stratum-node-cli/src/profile.rs:222"}
    CP{"card_problem: stored as text/turtle,<br/>at most 64 KiB, names this owner?<br/>crates/stratum-node-cli/src/profile.rs:233"}
    KEPT["Kept, left as is<br/>crates/stratum-node-cli/src/profile.rs:234"]
    RPT{"--replace given?<br/>crates/stratum-node-cli/src/profile.rs:236"}
    CONF["Conflict, nothing written, no ACL, exit 7<br/>crates/stratum-node-cli/src/profile.rs:237"]
    ET{"the pod sent an entity tag?<br/>crates/stratum-node-cli/src/profile.rs:239"}
    PI["PUT the standard card, If-Match that tag<br/>crates/stratum-node-cli/src/profile.rs:245"]
    ACL["then the ACL: GET, create if 404, else keep<br/>crates/stratum-node-cli/src/profile.rs:272"]
    SH["profile show: unsigned GET, 404 reports no public profile, exit 13<br/>crates/stratum-node-cli/src/profile.rs:479"]
    G1 --> A404
    A404 -- "yes" --> PC --> P412
    P412 -- "yes, one more attempt" --> G1
    P412 -- "no" --> ACL
    A404 -- "no" --> CP
    CP -- "no problem" --> KEPT --> ACL
    CP -- "problem" --> RPT
    RPT -- "no" --> CONF
    RPT -- "yes" --> ET
    ET -- "yes" --> PI --> ACL
```

**What it shows.** The same routine, `ensure_profile`, serves `join` and `profile init`, with the conflict policy as the only difference: `join` reports a conflict and goes on, `profile init` stops with exit 7 unless `--replace` is given (`crates/stratum-node-cli/src/profile.rs:180`, `crates/stratum-node-cli/src/profile.rs:409`, `crates/stratum-node-cli/src/profile.rs:416`). It reads first and creates only what is missing, with at most two attempts, so a resumed run neither fails nor writes twice (`crates/stratum-node-cli/src/profile.rs:214`). `profile show` signs nothing: it sends an unsigned `GET` of the one public path (`crates/stratum-node-cli/src/profile.rs:474`, `crates/stratum-node-cli/src/profile.rs:481`).

**Why it is this way.** The contract has the owner's client write the card and ACL, never overwrite a card that names the owner, report one that does not unless `--replace` is given, and let `profile show` read any member's profile without a key (`docs/expectations/step-3a.md:82`, `docs/expectations/step-3a.md:165`). A card stored under another content type or over 64 KiB is never served publicly, so it counts as a problem even if it names the owner (`crates/stratum-node-cli/src/profile.rs:320`, `crates/stratum-node-cli/src/profile.rs:329`). The text and the owner check come from `stratum-node-core` (PUB-01.16).

**Invariant:** nothing is replaced without the pod's entity tag: `--replace` sends `If-Match`, and a `412` means the card changed meanwhile, so nothing is written and the command asks to be run again (`crates/stratum-node-cli/src/profile.rs:239`, `crates/stratum-node-cli/src/profile.rs:245`, `crates/stratum-node-cli/src/profile.rs:246`).

**Debt:** an existing ACL is kept whatever it says: it is compared with the standard text only to word the report, so a card whose ACL is private stays private and the command exits 0 (`crates/stratum-node-cli/src/profile.rs:290`, `crates/stratum-node-cli/src/profile.rs:153`).

**Open:** `profile show` exits 13 for a missing profile although the node does not say whether the key is not a member, never wrote a card, deleted it or made it private (`crates/stratum-node-cli/src/profile.rs:489`, `crates/stratum-node-cli/src/profile.rs:493`). Is exit 13 meant to be read as "not found" in the server-error sense?

## PUB-03.17 Which refusals are retried, and with what signature

```mermaid
flowchart TB
    RQ["a gate request is sent, signed afresh each time<br/>crates/stratum-node-cli/src/gate.rs:433"]
    S429{"signed, path under /pods/, status 429?<br/>crates/stratum-node-cli/src/gate.rs:344"}
    CAP{"already retried 5 times?<br/>crates/stratum-node-cli/src/gate.rs:345"}
    RA{"Retry-After present?<br/>crates/stratum-node-cli/src/gate.rs:348"}
    DL["wait that many seconds, a date form waits 5 s,<br/>never more than 30 s<br/>crates/stratum-node-cli/src/gate.rs:351"]
    S503{"busy retries on, status 503, Retry-After,<br/>fewer than 3 retries?<br/>crates/stratum-node-cli/src/gate.rs:370"}
    FIN["the refusal is final: 429 is exit 27 with a hint<br/>crates/stratum-node-cli/src/exit.rs:266"]
    RQ --> S429
    S429 -- "yes" --> CAP
    CAP -- "yes" --> FIN
    CAP -- "no" --> RA
    RA -- "no" --> FIN
    RA -- "yes" --> DL --> RQ
    S429 -- "no" --> S503
    S503 -- "yes" --> DL
    S503 -- "no" --> FIN
```

**What it shows.** A signed pod request refused with `429` and a `Retry-After` is sent again up to five times, each time with a new signature and nonce, and the wait is announced on the terminal (`crates/stratum-node-cli/src/gate.rs:284`, `crates/stratum-node-cli/src/gate.rs:358`). The older `503` retry, three attempts, is separate and applies where busy retries are enabled (`crates/stratum-node-cli/src/gate.rs:280`, `crates/stratum-node-cli/src/gate.rs:370`). Both loops sign inside the loop, so a retry is a new event and the gate's replay table does not refuse it (`crates/stratum-node-cli/src/gate.rs:433`, `crates/stratum-node-cli/src/gate.rs:484`).

**Why it is this way.** The gate limits each member, all application keys together and the whole node, to keep the pod server's replay cache from filling, and the contract has a member's client wait `Retry-After` and resend with a new signature at most five times, then report the refusal (`docs/expectations/step-3b.md:377`, `docs/expectations/step-3b.md:597`). A `429` that the wire code names `rate_limited` shares the exit status of `too_many_requests` (`crates/stratum-node-cli/src/exit.rs:266`).

**Invariant:** a retry never reuses a signed header: the signature is made at the top of each pass of the loop, and only the explicit resends of a claim and of a `join` redemption reuse one (`crates/stratum-node-cli/src/gate.rs:433`, `crates/stratum-node-cli/src/client.rs:329`).

**Debt:** a `429` without `Retry-After` is not retried, and neither is the redemption route's `429`, which is not under `/pods/` (`crates/stratum-node-cli/src/gate.rs:348`, `crates/stratum-node-cli/src/gate.rs:344`).

## PUB-03.18 Server codes added in Step 3a: exit status, hint and what the gate sends

> **Superseded** by PUB-03.19 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    subgraph WIRE["what the gate sends"]
        W1["suspended, 403<br/>crates/stratum-gate/src/handler.rs:143"]
        W2["a lease that has run out: 503 gate_unavailable,<br/>logged as the decision lease_expired<br/>crates/stratum-gate/src/handler.rs:128"]
        W3["pod_unavailable, 503, unsigned profile read<br/>crates/stratum-gate/src/handler.rs:191"]
    end
    subgraph CLIENT["what the client maps"]
        C1["suspended is exit 34, with a hint<br/>crates/stratum-node-cli/src/exit.rs:198"]
        C2["gate_unavailable is exit 26<br/>crates/stratum-node-cli/src/exit.rs:190"]
        C3["lease_expired is exit 37, with a hint<br/>crates/stratum-node-cli/src/exit.rs:201"]
        C4["pod_unavailable is exit 38, with a hint<br/>crates/stratum-node-cli/src/exit.rs:202"]
    end
    W1 --> C1
    W2 --> C2
    W3 --> C4
    W2 -.-> C3
```

**What it shows.** Five server codes have their own statuses, 34 to 38, and a `hint` line, also a member of the `--json` error object, for the codes that need advice (`crates/stratum-node-cli/src/exit.rs:152`, `crates/stratum-node-cli/src/error.rs:230`, `crates/stratum-node-cli/src/output.rs:139`). The `suspended` code comes from the core definition, which the client uses to recognise a suspended caller on the admission route (`crates/stratum-node-cli/src/gate.rs:179`, `crates/stratum-node-cli/src/gate.rs:183`).

**Why it is this way.** The three Step 3a codes are the contract's (`docs/expectations/step-3a.md:135`), and the others were exit 21 before they were named, as the README recorded (`crates/stratum-node-cli/README.md` at ba06669).

**Drift (contract vs code):** exit 37 and its hint describe a wire code `lease_expired` that the gate sends when its directory lease runs out (`LEASE_EXPIRED` in `crates/stratum-node-cli/src/exit.rs`, the hint in `crates/stratum-node-cli/src/error.rs` and the README, all at ba06669), but the contract says `lease_expired` was never a wire code, only the gate's name for the decision, and the gate answers 503 `gate_unavailable`, which exits 26 and has no hint (`docs/expectations/step-3a.md:257`, `crates/stratum-gate/src/handler.rs:152`, `crates/stratum-gate/src/handler.rs:159`, `crates/stratum-node-cli/src/exit.rs:265`).

**Open:** the contract's table of what a job sees lists `lease_expired` among the proxy's 503 codes (`docs/expectations/step-3b.md:388`); if the proxy of Step 3b-2 is the sender, exit 37 is early rather than wrong. Which sender is it meant for?

## PUB-03.19 Server codes added in Step 3a and 3b-1: exit status, hint and what the gate sends

> **Superseded** by PUB-03.20 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph WIRE["what the gate sends"]
        W1["suspended, 403<br/>crates/stratum-gate/src/handler.rs:173"]
        W2["a lease that has run out: 503 gate_unavailable,<br/>logged as the decision lease_expired<br/>crates/stratum-gate/src/handler.rs:158"]
        W3["pod_unavailable, 503, unsigned profile read<br/>crates/stratum-gate/src/handler.rs:221"]
        W4["app_forbidden, 403, an application key<br/>where it may not go<br/>crates/stratum-gate/src/handler.rs:190"]
    end
    subgraph CLIENT["what the client maps"]
        C1["suspended is exit 34, with a hint<br/>crates/stratum-node-cli/src/exit.rs:200"]
        C2["gate_unavailable is exit 26, with a hint<br/>crates/stratum-node-cli/src/exit.rs:192<br/>crates/stratum-node-cli/src/error.rs:223"]
        C4["pod_unavailable is exit 38, with a hint<br/>crates/stratum-node-cli/src/exit.rs:203"]
        C5["app_forbidden is exit 12, as forbidden<br/>crates/stratum-node-cli/src/exit.rs:179"]
        C6["any other code, lease_expired included,<br/>is exit 21<br/>crates/stratum-node-cli/src/exit.rs:204"]
    end
    W1 --> C1
    W2 --> C2
    W3 --> C4
    W4 --> C5
```

**What it shows.** The Step 3a codes keep their own statuses, 34 to 36 and 38, and a `hint` line for the codes that need advice, now including `gate_unavailable` (`crates/stratum-node-cli/src/exit.rs:152`, `crates/stratum-node-cli/src/exit.rs:164`, `crates/stratum-node-cli/src/error.rs:230`). Exit 37 is unassigned: `lease_expired` falls to the unknown-code status 21, as the crate's own example asserts (`crates/stratum-node-cli/src/exit.rs:246`), and 38 was not renumbered. The 3b-1 code `app_forbidden` shares exit 12 with `forbidden`.

**Why it is this way.** The 3b-1 review removed exit 37 because `lease_expired` was never a wire code, only the gate's name for the decision, and the gate sends 503 `gate_unavailable` for an expired lease (`docs/expectations/step-3a.md:257`, `crates/stratum-gate/src/handler.rs:152`). The README now records why 37 is empty (`crates/stratum-node-cli/README.md:502`) and that both 503 codes print a hint (`crates/stratum-node-cli/README.md:327`). `app_forbidden` is a 3b-1 contract code (`docs/expectations/step-3b.md:558`).

**Open:** the contract has the Step 3b-2 proxy refuse job requests with 503 `lease_expired` on the wire once its view lease runs out (`docs/expectations/step-3b.md:350`, `docs/expectations/step-3b.md:388`); the client maps that code to 21 with no hint today. Whether the 3b-2 job client is meant to give it a status of its own is not said.

## PUB-03.20 The application commands and exit codes 39 to 44

```mermaid
flowchart TB
    subgraph adm["administrator, on the loopback API"]
        AA["application add, list, withdraw, approve, disable<br/>crates/stratum-node-cli/src/main.rs:322"]
        AI["installations, every installation<br/>crates/stratum-node-cli/src/main.rs:191"]
    end
    subgraph ten["member, through the gate"]
        AP["app catalogue, install, list, show, jobs,<br/>run, withdraw, cleanup, resume<br/>crates/stratum-node-cli/src/main.rs:195"]
        INS["install: grant re-rendered and compared, preview,<br/>ACLs written and read back, consent<br/>crates/stratum-node-cli/src/app.rs:882"]
        WAC["restricted WAC: anything not evaluated refused<br/>crates/stratum-node-cli/src/acl.rs:21"]
    end
    subgraph ex["exit codes"]
        E39["39 workspace_unavailable<br/>crates/stratum-node-cli/src/exit.rs:168"]
        E40["40 application_unavailable<br/>crates/stratum-node-cli/src/exit.rs:171"]
        E41["41 image_absent or image_has_volumes<br/>crates/stratum-node-cli/src/exit.rs:175"]
        E42["42 grant not confirmed: consent refused,<br/>or ACL read back different<br/>crates/stratum-node-cli/src/exit.rs:181"]
        E43["43 cleanup pending<br/>crates/stratum-node-cli/src/exit.rs:185"]
        E44["44 an ACL the client does not evaluate<br/>crates/stratum-node-cli/src/exit.rs:190"]
    end
    AP --> INS --> WAC
    AA --> E41
    INS --> E39
    INS --> E40
    INS --> E42
    WAC --> E44
    AP --> E43
```

**What it shows.** The client writes the member's ACLs itself: it plans each container in manifest order, writes conditionally on the ETag it read, reads back and compares statements, and removes what it wrote if consent is refused (`crates/stratum-node-cli/src/app.rs:898`, `crates/stratum-node-cli/src/app.rs:1081`, `crates/stratum-node-cli/src/app.rs:1121`, `crates/stratum-node-cli/src/app.rs:999`). It never gives the application `Control`, nor `Control` to everyone (`crates/stratum-node-cli/src/acl.rs:531`). The server codes map to the new exits (`crates/stratum-node-cli/src/exit.rs:277`); 37 stays unassigned (`crates/stratum-node-cli/src/exit.rs:51`). Twelve job-only codes have no exit of their own and fall to 21 (`crates/stratum-node-cli/src/exit.rs:216`).

**Why it is this way.** The build plan numbered the new exits from 39 and named the commands `stratum app`, `stratum application` and `stratum installations` (`docs/evidence/step-3/step-3b2-plan.md:259`). Contract revision 2 has materialisation copy every inherited rule whose `acl:default` covers the container (`docs/expectations/step-3b.md:819`).

**Drift (doc vs code):** the exit-code documentation gives `invalid` as HTTP 422 (`crates/stratum-node-cli/src/exit.rs:98`), while an invalid manifest is 400 `invalid` (`docs/expectations/step-3b.md:812`).

**Open:** `application add` checks a manifest locally against the widest ceilings the schema allows, so a manifest the client accepts can still be refused by the node (`crates/stratum-node-cli/src/application.rs:32`).
