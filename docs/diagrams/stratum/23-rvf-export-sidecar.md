---
id: NODE-16
title: The RVF export sidecar, signed exports packed and verified offline
area: stratum
governing: [../stratum/docs/rvf-exports.md, ../stratum/docs/design/roadmap.md, ../stratum/docs/design/ADR.md]
adrs: [D05, D15]
sources:
  - ../stratum/sidecars/stratum-rvf/Cargo.toml
  - ../stratum/sidecars/stratum-rvf/README.md
  - ../stratum/sidecars/stratum-rvf/src/lib.rs
  - ../stratum/sidecars/stratum-rvf/src/main.rs
  - ../stratum/sidecars/stratum-rvf/src/record.rs
  - ../stratum/sidecars/stratum-rvf/src/pack.rs
  - ../stratum/sidecars/stratum-rvf/src/pin.rs
  - ../stratum/sidecars/stratum-rvf/src/verify.rs
  - ../stratum/sidecars/stratum-rvf/src/error.rs
  - ../stratum/sidecars/stratum-rvf/src/exit.rs
  - ../stratum/sidecars/stratum-rvf/src/confine.rs
  - ../stratum/sidecars/stratum-rvf/src/serve.rs
  - ../stratum/sidecars/stratum-rvf/tests/refusals.rs
  - ../stratum/.github/workflows/ci.yml
  - ../stratum/docs/rvf-exports.md
  - ../stratum/docs/design/roadmap.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/operations/07-the-rvf-sidecar.md` (OP-07)."
---

## For developers

`stratum-rvf` packs a set of JSON-lines records into one signed RuVector Format (RVF) store with a separate pin record, verifies a store against its pin record, and can serve both operations over a local MCP socket (`docs/rvf-exports.md:3-5`). It is a sidecar kept outside the product: one Cargo package with a library and one binary, in a workspace of its own with its own lock file, excluded from the root workspace, and `publish = false` (`sidecars/stratum-rvf/Cargo.toml:12`, `sidecars/stratum-rvf/Cargo.toml:17-21`, `sidecars/stratum-rvf/README.md:18`). The reason is supply chain: the RVF crates bring a Boost-licensed checksum crate and an advisory the root policy does not accept (`docs/rvf-exports.md:15`). The package is a lib plus a bin rather than several crates (`sidecars/stratum-rvf/src/lib.rs:44-57`).

No cryptography is written here. Signing and verification are the `rvf-runtime` crate's, the key comes from `getrandom`, and the digest is `sha2` (`sidecars/stratum-rvf/README.md:25`). What the sidecar adds is the discipline around them: one throw-away key per pack, a pin record that holds the facts a signature cannot (newest epoch, newest witness hash, whole-file digest), a fixed order of checks, and a stable table of exit codes (`sidecars/stratum-rvf/src/exit.rs:66-83`).

Read this topic to learn: how the package is laid out; what one pack does and what files it can leave behind; what `verify` checks and in what order; what each refusal is called; what the optional MCP socket exposes; and who signs what. Not covered: the `rvf-runtime` internals, which are outside this repository, and the hub's own configuration (see NODE-10).

## For the business

An operator can take a copy of records out of a system, keep it, and later show that the copy has not been changed, cut short or swapped for an older one. Everything runs on the operator's own machine: no node, no key file and no network are needed. This is a standalone tool beside Stratum. It is not part of any image, is started by nothing in the repository, is not published to crates.io, and has never been run on a node, so the roadmap box stays open (`docs/design/roadmap.md:22`).

Two things are worth knowing before relying on it. The pin record that proves a store is current is not itself signed, so it is only as trustworthy as the place it is kept: anyone who can replace both files can forge a pair, and the tool says so every time it verifies (`docs/rvf-exports.md:57`, `sidecars/stratum-rvf/src/main.rs:280`). And a pass means the file is the one that was packed, not that its records were true when packed (`docs/rvf-exports.md:131`).

## NODE-16.1 What the sidecar is made of

```mermaid
flowchart TB
    ROOT["root workspace excludes the sidecar<br/>sidecars/stratum-rvf/README.md:18"]
    WS["own workspace, own lock, own deny policy<br/>sidecars/stratum-rvf/Cargo.toml:17"]
    BIN["binary stratum-rvf: pack, verify, serve<br/>sidecars/stratum-rvf/src/main.rs:148-157"]
    LIB["library modules declared<br/>sidecars/stratum-rvf/src/lib.rs:44-51"]
    subgraph core["offline core, no network code"]
        REC["record: parse and bound JSON lines<br/>sidecars/stratum-rvf/src/record.rs:72-134"]
        PCK["pack: stage, sign, self-check, place<br/>sidecars/stratum-rvf/src/pack.rs:51-91"]
        PIN["pin: record and strict open<br/>sidecars/stratum-rvf/src/pin.rs:121-162"]
        VER["verify: ordered checks<br/>sidecars/stratum-rvf/src/verify.rs:36-78"]
        EXI["exit: refusal name and code<br/>sidecars/stratum-rvf/src/exit.rs:66-83"]
    end
    subgraph socket["optional local socket"]
        SRV["serve: JSON-RPC lines, two tools<br/>sidecars/stratum-rvf/src/serve.rs:89-135"]
        CON["confine: every path under one root<br/>sidecars/stratum-rvf/src/confine.rs:129-183"]
    end
    subgraph deps["pinned external crates"]
        RT["rvf-runtime 0.5.6, exact pin<br/>sidecars/stratum-rvf/Cargo.toml:31"]
        TY["rvf-types 0.3.1, ed25519<br/>sidecars/stratum-rvf/Cargo.toml:32"]
        SH["sha2 and getrandom<br/>sidecars/stratum-rvf/Cargo.toml:25"]
    end
    ROOT --> WS --> BIN --> LIB
    LIB --> REC --> PCK --> PIN --> VER --> EXI
    LIB --> SRV --> CON
    PCK --> RT
    PIN --> RT
    PCK --> TY
    PIN --> SH
```

**What it shows.** The binary has three subcommands, each handed to a function of the library (`sidecars/stratum-rvf/src/main.rs:148-157`). `pack` reads and checks every record, then writes (`sidecars/stratum-rvf/src/pack.rs:60`). `pack` itself ends by calling `verify` on what it wrote, so one path serves both (`sidecars/stratum-rvf/src/pack.rs:128`). The `serve` module reuses `pack` and `verify` unchanged and adds only path confinement and the wire (`sidecars/stratum-rvf/src/serve.rs:137-199`). The runtime and the key-handling crates are pinned exactly, because the format is young and one release shipped a writer its own verifier rejected (`sidecars/stratum-rvf/Cargo.toml:27-31`). Unsafe code is forbidden in both targets (`sidecars/stratum-rvf/src/lib.rs:42`, `sidecars/stratum-rvf/src/main.rs:4`).

**Why it is this way.** Loosening the root policy would also loosen it for the crates that are published, so the sidecar carries its own `[workspace]` and lock (`sidecars/stratum-rvf/README.md:16-21`).

**Invariant:** the sidecar never moves the root lock file. Every command names the sidecar manifest, and the root workspace lists the sidecar in `exclude` (`sidecars/stratum-rvf/README.md:18`, `sidecars/stratum-rvf/README.md:23`).

**Invariant:** the sidecar is not published to crates.io (`sidecars/stratum-rvf/Cargo.toml:12`).

**Drift:** the README names two CI jobs of its own, `rvf-sidecar` and `rvf-sidecar-supply-chain` (`sidecars/stratum-rvf/README.md:21`); the workflow file has a single job, `rvf-sidecar`, with the advisory and licence check as a step inside it (`.github/workflows/ci.yml:100`). The second job name was not found in the workflow.

**Drift:** decision D05 defines a sidecar as one digest-pinned OCI package with a manifest contract that declares health, grants, limits and a lifecycle (`docs/design/ADR.md:11`). This sidecar is a Cargo-built host binary with none of those; nothing in the repository packages, declares, starts or health-checks it (`sidecars/stratum-rvf/README.md:89`). The word sidecar here means a separate workspace, not a D05 package.

## NODE-16.2 One pack

```mermaid
sequenceDiagram
    participant OP as Operator
    participant PK as Pack
    participant RC as Records
    participant RT as RVF runtime
    participant FS as Disk
    OP->>PK: pack input and out, optional pin and force (sidecars/stratum-rvf/src/main.rs:220-235)
    PK->>PK: refuse when store and pin are one path (sidecars/stratum-rvf/src/pack.rs:57-59)
    PK->>RC: read every line before any file exists (sidecars/stratum-rvf/src/pack.rs:60)
    RC-->>PK: records, or a refusal naming the line (sidecars/stratum-rvf/src/record.rs:84-87)
    PK->>FS: refuse when a destination exists without force (sidecars/stratum-rvf/src/pack.rs:61-67)
    PK->>PK: make one random 32 byte key held in a zeroising buffer (sidecars/stratum-rvf/src/pack.rs:105-108)
    PK->>FS: clear leftover temporary names (sidecars/stratum-rvf/src/pack.rs:114-116)
    PK->>RT: create_signed, then one append per record, then close (sidecars/stratum-rvf/src/pack.rs:142-149)
    RT->>FS: store written to name.partial
    PK->>RT: describe the store under the strict open (sidecars/stratum-rvf/src/pack.rs:118)
    RT-->>PK: epoch, witness head, record count (sidecars/stratum-rvf/src/pin.rs:207-224)
    PK->>FS: pin record created new, written and synced (sidecars/stratum-rvf/src/pack.rs:119-127)
    PK->>PK: verify the pair just written, a defect if it fails (sidecars/stratum-rvf/src/pack.rs:128)
    PK->>FS: rename store then pin into place (sidecars/stratum-rvf/src/pack.rs:84)
    PK-->>OP: counts, digest, epoch, signer, and a note to keep the pin apart (sidecars/stratum-rvf/src/main.rs:245-258)
    Note over PK,FS: the key is dropped at the end of write_both and only its public half is kept in the pin record (sidecars/stratum-rvf/src/pack.rs:108)
```

**What it shows.** The whole input is parsed and bounded first, so an input refusal writes no file at all (`sidecars/stratum-rvf/src/error.rs:7-8`). A record is a namespace, a key and any JSON value. The runtime key is the namespace, a NUL byte and the key, at most 255 bytes, and a value is at most 16 MiB (`sidecars/stratum-rvf/src/record.rs:98-102`, `sidecars/stratum-rvf/src/record.rs:115-123`). A repeated namespace and key is refused rather than thinned (`sidecars/stratum-rvf/src/record.rs:124-129`), and more than 1,000 records is refused (`sidecars/stratum-rvf/src/record.rs:81-83`). The pin record is created with `create_new`, so a link left at that name is refused rather than written through (`sidecars/stratum-rvf/src/pack.rs:109-113`).

**Why it is this way.** The runtime has no batch append: each record is written and the whole manifest signed again, so the cost grows with the square of the count, which is why the cap is 1,000 (`docs/rvf-exports.md:40`). The runtime wants raw key bytes, so each pack makes its own key and no long-lived key exists (`sidecars/stratum-rvf/src/lib.rs:19-20`).

**Invariant:** a refused input leaves no file. `read_records` runs before any destination is touched (`sidecars/stratum-rvf/src/pack.rs:60`, `sidecars/stratum-rvf/src/pack.rs:68`).

**Invariant:** an existing store or pin record is never replaced unless `force` is given (`sidecars/stratum-rvf/src/pack.rs:61-67`).

**Invariant:** nothing is placed under its final name until the finished store has verified against its own pin record (`sidecars/stratum-rvf/src/pack.rs:128`, `sidecars/stratum-rvf/src/pack.rs:84`).

**Debt:** the runtime copies the secret key into its own memory for the length of the pack, and this crate cannot zero that copy (`sidecars/stratum-rvf/src/pack.rs:44-45`, `docs/rvf-exports.md:59`).

**Drift:** the guide says the namespace and key together take at most 255 bytes (`docs/rvf-exports.md:38`); the check counts the NUL separator as one of the 255 (`sidecars/stratum-rvf/src/record.rs:98-102`).

## NODE-16.3 What a pack leaves on disk

```mermaid
stateDiagram-v2
    [*] --> Requested: pack called, sidecars/stratum-rvf/src/pack.rs:51
    Requested --> Refused: bad input or destination exists, sidecars/stratum-rvf/src/pack.rs:60-67
    Requested --> Staging: temporary names beside the destinations, sidecars/stratum-rvf/src/pack.rs:68-70
    Staging --> Signed: store written and closed, sidecars/stratum-rvf/src/pack.rs:149
    Signed --> Pinned: pin record written and synced, sidecars/stratum-rvf/src/pack.rs:124-127
    Pinned --> SelfChecked: verify of the pair passes, sidecars/stratum-rvf/src/pack.rs:128
    Staging --> Cleaned: any failure removes temporaries and lock, sidecars/stratum-rvf/src/pack.rs:74-82
    Signed --> Cleaned: describe or write failure, sidecars/stratum-rvf/src/pack.rs:74-82
    Pinned --> Cleaned: self check fails, sidecars/stratum-rvf/src/pack.rs:74-82
    SelfChecked --> Placed: both renames succeed, sidecars/stratum-rvf/src/pack.rs:84
    SelfChecked --> HalfPlaced: pin rename fails after the store rename, sidecars/stratum-rvf/src/pack.rs:85-89
    Refused --> [*]
    Cleaned --> [*]
    Placed --> [*]
    HalfPlaced --> [*]
```

**What it shows.** The destinations are only ever touched by the two final renames. Everything before that is in `name.partial` files and a runtime lock file, all removed on failure (`sidecars/stratum-rvf/src/pack.rs:68-83`). A leftover from an earlier failed pack is removed first, and removing a name never follows a link (`sidecars/stratum-rvf/src/pack.rs:109-116`).

**Why it is this way.** The temporary names are fixed rather than random, so two packs to one destination would collide. The server serialises its own packs for that reason (`sidecars/stratum-rvf/src/serve.rs:162-166`).

**Invariant:** the final names never hold a half-written store. A failure before the renames removes the temporaries (`sidecars/stratum-rvf/src/pack.rs:74-82`).

**Debt:** the two renames are not one step. If the pin rename fails after the store rename, the code removes only the temporaries, so the new store stays in place, and with `force` it sits beside the old pin record (`sidecars/stratum-rvf/src/pack.rs:84-89`). No test for this path was found among the integration tests.

**Open:** the pack lock belongs to one `serve` process (`sidecars/stratum-rvf/src/serve.rs:163-166`); a command-line pack and a socket pack to the same destination share the temporary names and nothing in the repository covers that case.

## NODE-16.4 One verify

```mermaid
sequenceDiagram
    participant OP as Operator
    participant VF as Verify
    participant PN as Pin record
    participant RT as RVF runtime
    participant FS as Store file
    OP->>VF: store and pin path (sidecars/stratum-rvf/src/main.rs:261-263)
    VF->>PN: read and parse, unknown fields refused (sidecars/stratum-rvf/src/verify.rs:37-42)
    PN-->>VF: format and suite checked, key must be 64 hex digits (sidecars/stratum-rvf/src/pin.rs:77-94)
    VF->>RT: open read only, Strict, the pin key as the one trusted signer (sidecars/stratum-rvf/src/pin.rs:132-140)
    RT-->>VF: refusal mapped to signature, signer, tail or rollback (sidecars/stratum-rvf/src/pin.rs:165-178)
    VF->>RT: count record segments against distinct live keys (sidecars/stratum-rvf/src/pin.rs:143-156)
    VF->>VF: epoch, witness head and record count equal the pin (sidecars/stratum-rvf/src/verify.rs:56-69)
    VF->>FS: stream the whole file through SHA-256 (sidecars/stratum-rvf/src/pin.rs:182-196)
    FS-->>VF: digest and size equal the pin, or exit 65 (sidecars/stratum-rvf/src/verify.rs:70-76)
    VF-->>OP: verified, with a note that this is integrity against the pin only (sidecars/stratum-rvf/src/main.rs:272-280)
    Note over VF,FS: nothing is written and nothing leaves the machine (sidecars/stratum-rvf/src/verify.rs:31)
```

**What it shows.** The order is deliberate: the signed checks come first and the whole-file SHA-256 last, so the digest, which sees every byte, cannot hide which more specific check would have refused (`sidecars/stratum-rvf/src/verify.rs:18-28`). The open sets a floor on the epoch from the pin record, serves no unsigned tail, and trusts one key only (`sidecars/stratum-rvf/src/pin.rs:132-138`). A newer store than the pin passes the floor and is then refused as a pin mismatch on the epoch (`sidecars/stratum-rvf/src/verify.rs:56-58`, `sidecars/stratum-rvf/tests/refusals.rs:331`).

**Why it is this way.** A signature shows who wrote a store, not that it is the newest state or that its end is whole. The epoch, witness head and digest are kept in the pin record, outside the file, for that reason (`sidecars/stratum-rvf/src/pin.rs:32-35`).

**Invariant:** only the key named in the pin record is trusted, so a store re-signed under another key is refused. The strict open carries `trusted_signers` of that one key (`sidecars/stratum-rvf/src/pin.rs:133`, `sidecars/stratum-rvf/tests/refusals.rs:359`).

**Invariant:** a rollback is refused by the epoch floor, and an unsigned or extended tail is never served (`sidecars/stratum-rvf/src/pin.rs:134-135`, `sidecars/stratum-rvf/tests/refusals.rs:275`, `sidecars/stratum-rvf/tests/refusals.rs:263`).

**Invariant:** a pin record with an unknown field, format or key suite is refused rather than guessed at (`sidecars/stratum-rvf/src/pin.rs:41`, `sidecars/stratum-rvf/src/pin.rs:80-91`).

**Open:** the signature itself, and the exact checks of the `Strict` policy, are made inside `rvf-runtime`, whose source is not in this repository. This crate maps the runtime's refusals to names (`sidecars/stratum-rvf/src/pin.rs:165-178`); any runtime refusal it does not recognise falls through to the damaged-store refusal, exit 72 (`sidecars/stratum-rvf/src/pin.rs:177`).

## NODE-16.5 The refusals and their exit codes

```mermaid
flowchart TB
    OK["exit 0, verified<br/>sidecars/stratum-rvf/src/exit.rs:28"]
    subgraph signed["refused by the strict open"]
        SIG["66 rvf_bad_signature<br/>sidecars/stratum-rvf/src/pin.rs:167"]
        UNK["71 rvf_unknown_signer<br/>sidecars/stratum-rvf/src/pin.rs:168"]
        TAIL["68 rvf_unsigned_tail<br/>sidecars/stratum-rvf/src/pin.rs:169-175"]
        OLD["67 rvf_rolled_back<br/>sidecars/stratum-rvf/src/pin.rs:176"]
    end
    subgraph walk["refused by the record walk and the pin comparison"]
        DUP["70 rvf_duplicate_keys<br/>sidecars/stratum-rvf/src/pin.rs:151-156"]
        MIS["69 rvf_pin_mismatch, epoch head or count<br/>sidecars/stratum-rvf/src/verify.rs:56-69"]
    end
    DIG["65 rvf_digest_mismatch, last check<br/>sidecars/stratum-rvf/src/verify.rs:74-76"]
    PIV["73 rvf_pin_invalid<br/>sidecars/stratum-rvf/src/exit.rs:75-77"]
    DMG["72 rvf_damaged, everything else<br/>sidecars/stratum-rvf/src/exit.rs:78"]
    PIV --> signed --> walk --> DIG --> OK
    signed -.-> DMG
```

**What it shows.** Each refusal has its own variant, its own stable snake-case name and its own exit code, mapped in one place (`sidecars/stratum-rvf/src/exit.rs:66-83`, `sidecars/stratum-rvf/src/error.rs:56-135`). Codes 65 to 74 sit above the command line's usage code 64 so they cannot be mistaken for a local failure (`sidecars/stratum-rvf/src/exit.rs:3-7`). Under `--json` a refusal is one JSON object on standard error (`sidecars/stratum-rvf/src/main.rs:160-171`). The arrows show the order of the stages, with the pin record read first and the digest last. The order inside the strict open belongs to the runtime. The dotted arrow is the catch-all: a runtime refusal the crate does not name becomes exit 72. A pack input refusal is exit 74 and has no node here (`sidecars/stratum-rvf/src/exit.rs:52`).

**Why it is this way.** A script written against the numbers keeps working across releases (`sidecars/stratum-rvf/src/exit.rs:3-4`). Pack refusals never overlap with verify ones, so a caller can tell a refused input from a refused store by number alone.

**Invariant:** exit 0 is returned only when the pin is valid, the strict open succeeds, no key repeats, epoch, head and count equal the pin, and the digest and size equal the pin (`sidecars/stratum-rvf/src/verify.rs:36-78`).

## NODE-16.6 The optional MCP socket

```mermaid
sequenceDiagram
    participant OP as Operator
    participant SK as Unix socket
    participant CN as Connection thread
    participant SV as Server
    participant RT as Root
    OP->>SK: stratum-rvf serve with socket and root (sidecars/stratum-rvf/src/main.rs:283-294)
    SK->>SK: bind in a 0700 staging directory, chmod 0600, rename into place (sidecars/stratum-rvf/src/serve.rs:407-421)
    SK->>SK: refuse a socket inside the root or a live one (sidecars/stratum-rvf/src/serve.rs:392-399)
    CN->>SK: accept, at most eight at once, extras closed (sidecars/stratum-rvf/src/serve.rs:433-436)
    CN->>CN: idle timeout ten minutes, line over 64 KiB ends the connection (sidecars/stratum-rvf/src/serve.rs:459-474)
    CN->>SV: one JSON line, a notification gets no reply (sidecars/stratum-rvf/src/serve.rs:100)
    SV->>SV: only initialize, ping, tools/list and tools/call, else -32601 (sidecars/stratum-rvf/src/serve.rs:103-120)
    SV->>RT: input, out, pin and store resolved under the root (sidecars/stratum-rvf/src/serve.rs:138-144)
    RT-->>SV: canonical path inside the root, or a path refusal (sidecars/stratum-rvf/src/confine.rs:129-142)
    SV->>SV: input over 256 MiB refused, packs taken one at a time (sidecars/stratum-rvf/src/serve.rs:148-166)
    SV-->>CN: structuredContent with success, exit_code and refusal name (sidecars/stratum-rvf/src/serve.rs:210-239)
    Note over SV,RT: the root's own path is stripped from error text and replies use root relative paths (sidecars/stratum-rvf/src/serve.rs:218-221)
```

**What it shows.** The server is off unless the `serve` subcommand is started (`sidecars/stratum-rvf/src/main.rs:85-88`). It offers two tools, `rvf_pack` and `rvf_verify`, whose argument structs refuse unknown fields (`sidecars/stratum-rvf/src/serve.rs:243-261`). A failure is a tool error with `isError`, a `success` of false, an exit code and a refusal name, never a crash (`sidecars/stratum-rvf/src/serve.rs:217-228`, `sidecars/stratum-rvf/src/serve.rs:235-237`). The wire is `stratum-memory`'s, written by hand over `serde_json`, and the server answers any protocol revision it knows up to 2025-06-18 (`sidecars/stratum-rvf/src/serve.rs:52-54`, `sidecars/stratum-rvf/src/serve.rs:313-330`).

**Why it is this way.** A caller names paths, so every path is confined to one root: `..` is refused even where it would stay inside, an absolute path must already be inside, an existing file is canonicalised through links and must still be inside, and an output has its parent canonicalised and is never written through a link (`sidecars/stratum-rvf/src/confine.rs:103-120`, `sidecars/stratum-rvf/src/confine.rs:154-183`). The socket must be outside the root, or `rvf_pack` with `force` could be pointed at it (`sidecars/stratum-rvf/src/serve.rs:371-372`).

**Invariant:** the socket never exists under its name with a looser mode than 0600. It is created in a private staging directory, given its mode there, and only then renamed (`sidecars/stratum-rvf/src/serve.rs:407-417`).

**Invariant:** no path argument is joined to the process's working directory. A relative path is joined to the root and an absolute one outside the root is refused before the file system is asked (`sidecars/stratum-rvf/src/confine.rs:114-119`).

**Debt:** confinement checks a path and then uses it in two steps, and without `openat2` a process that can rename directories inside the root can race the check. The code states this limit and relies on the root being writable only by the operator and the sidecar (`sidecars/stratum-rvf/src/confine.rs:19-23`, `sidecars/stratum-rvf/README.md:93`).

**Debt:** the server handles no signal, so a crash leaves a socket file; it is replaced at the next start only if nothing answers on it (`sidecars/stratum-rvf/README.md:94`, `sidecars/stratum-rvf/src/serve.rs:396-402`).

**Open:** the guide registers the server with the hub as a `per_connection` entry that runs `socat` to the sidecar socket, and says the entry has not been run end to end; only the sidecar's own socket has been tested (`docs/rvf-exports.md:113-125`). Nothing in the repository starts or lists it (`sidecars/stratum-rvf/README.md:89`).

## NODE-16.7 Who signs what, and who can reach what

```mermaid
flowchart TB
    subgraph operator["operator machine only, no node and no network"]
        OPR["operator shell<br/>runs pack and verify<br/>sidecars/stratum-rvf/src/main.rs:148-157"]
        KEY["one-use Ed25519 key in process memory<br/>dropped when the pack ends<br/>sidecars/stratum-rvf/src/pack.rs:105-108"]
        STO["signed store, the signature is the runtime's<br/>sidecars/stratum-rvf/src/pack.rs:142"]
        PNR["pin record, unsigned JSON<br/>holds the public key and the facts<br/>sidecars/stratum-rvf/src/pin.rs:40-61"]
    end
    subgraph keep["the operator's custody, not enforced here"]
        APT["pin kept apart from the store<br/>docs/rvf-exports.md:57"]
    end
    subgraph sock["only if serve is started"]
        SKT["socket mode 0600, owner only<br/>sidecars/stratum-rvf/src/serve.rs:416"]
        ROO["root directory, every path confined<br/>sidecars/stratum-rvf/src/confine.rs:129-183"]
        TLS["two tools, no network code, never asserts attestation<br/>sidecars/stratum-rvf/src/serve.rs:193-198"]
    end
    subgraph hubside["not wired in, an operator step"]
        HUB["hub per_connection entry via socat<br/>docs/rvf-exports.md:113-125"]
    end
    OPR --> KEY --> STO
    STO --> PNR
    PNR --> APT
    OPR --> SKT --> ROO --> TLS
    HUB -.-> SKT
```

**What it shows.** The only signer is a key made for one pack and dropped; no key file is ever read or written, and only the public half lands in the pin record (`sidecars/stratum-rvf/src/pack.rs:105-108`, `sidecars/stratum-rvf/src/pin.rs:220`). The store is signed. The pin record is not signed and has no signature field, so a pass proves integrity against the pin only, and both the text and the JSON output say `attested: false` (`sidecars/stratum-rvf/src/pin.rs:40-61`, `sidecars/stratum-rvf/src/main.rs:269`, `sidecars/stratum-rvf/src/serve.rs:197`). Whoever can open the socket can pack and verify anything under the root and nothing outside it; the socket's mode is the only access control, and there is no per-caller identity (`sidecars/stratum-rvf/src/serve.rs:416`). The dotted edge is the hub route, which no file in the repository sets up (`sidecars/stratum-rvf/README.md:89`).

**Why it is this way.** Anyone who can replace both the store and the pin record can forge a pair, so the guide tells the operator to keep them apart (`docs/rvf-exports.md:57`). The tool's own advice is repeated on every pack and every verify (`sidecars/stratum-rvf/src/main.rs:255-258`, `sidecars/stratum-rvf/src/main.rs:280`).

**Invariant:** the sidecar contains no network or async-runtime code. The only listener is the Unix socket, and the dependency list has no network crate (`sidecars/stratum-rvf/src/serve.rs:14-15`, `sidecars/stratum-rvf/Cargo.toml:23-37`).

**Tension:** the guide says to keep the pin record apart from the store (`docs/rvf-exports.md:57`), but both defaults put it next to the store, as the store's path plus `.pin` (`sidecars/stratum-rvf/src/main.rs:176-180`). Through the socket a pin can only ever land inside the same root as its store, since every path is confined to it (`sidecars/stratum-rvf/src/serve.rs:140-144`).

**Tension:** `rvf_pack` with `force` replaces any existing non-link file under the root, because an output is refused only when it is a symbolic link (`sidecars/stratum-rvf/src/serve.rs:157-161`, `sidecars/stratum-rvf/src/confine.rs:176-182`). The socket's 0600 mode and the rule that the socket sits outside the root are what bound this.

**Open:** the sidecar has never been run on a node, and no host-run record for it exists under `docs/evidence`; the roadmap box stays open (`docs/design/roadmap.md:22`). There is no `docs/crates` page or `docs/expectations` contract for it, so its only governing text is the guide.

**Open:** two supply-chain exceptions carry a review date of 2027-03-10, and the claim that the open advisory is unreachable rests on a stable compiler and on the CI step that checks the build script output (`sidecars/stratum-rvf/README.md:29`, `sidecars/stratum-rvf/README.md:67`).
