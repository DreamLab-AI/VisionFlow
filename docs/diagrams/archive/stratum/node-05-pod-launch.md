---
id: NODE-05
title: stratum-pod-launch, the pod server's entrypoint
area: stratum
governing: [../stratum/docs/expectations/step-2.md, ../stratum/docs/design/ADR.md]
adrs: [D01, D03, D04]
sources:
  - ../stratum/crates/stratum-pod-launch/src/lib.rs
  - ../stratum/crates/stratum-pod-launch/src/main.rs
  - ../stratum/crates/stratum-pod-launch/src/control.rs
  - ../stratum/crates/stratum-pod-launch/src/origin.rs
  - ../stratum/crates/stratum-pod-launch/src/admin_key.rs
  - ../stratum/crates/stratum-pod-launch/src/server_env.rs
  - ../stratum/crates/stratum-pod-launch/src/error.rs
  - ../stratum/crates/stratum-controller/src/control.rs
  - ../stratum/crates/stratum-controller/src/fsutil.rs
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/Dockerfile
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/gate/03-pod-server-launcher.md` (GT-03)."
---

## For developers

`stratum-pod-launch` is the entrypoint of the pod container. It waits until the control directory holds the canonical origin and the pod admin key, validates both, builds an environment of exactly eight variables from nothing, and replaces itself with the pod server by `exec` (`crates/stratum-pod-launch/src/lib.rs:209`). It is Unix only (`crates/stratum-pod-launch/src/lib.rs:62`). The contract that governs it is E2.17 (`docs/expectations/step-2.md:82`), and the claim it exists to make true is that closed registration is structural, a property of how the pod server is started and not a setting anyone could change (`docs/expectations/step-2.md:53`).

Read this topic to learn the order of events from process start to `exec`, where each of the eight variables gets its value, why nothing the launcher inherited can reach the server, which command lines are refused, exactly what each control file must look like, and what each failure exits with.

What it does not cover: how the controller writes the two control files and the admin key (NODE-03), how the gate reaches the pod server, the container wiring around the pod service (DEP-01.11 for the image, DEP-01.8 for the mounts), or the Step 3 system as a whole (FLOW-06). The crate has no Step 3 behaviour of its own.

## For the business

The pod server is the part of the system that holds each tenant's data, and out of the box it can be told to let anyone create an account. Stratum's promise is that only the administrator's invitations admit people. This small program is how that promise is kept at the root: it is the only thing that ever starts the pod server, and it starts it with a fixed, short list of settings that it writes itself. Nothing the container was given, and nothing typed on a command line, can add a setting that opens signup.

It also stops the pod server starting before the node is ready. Until the node has been configured with its public name and has made the pod admin key, the launcher simply waits. If either of those two files is wrong, for example readable by other users on the host, it refuses to start rather than guess. Its messages never contain the admin key.

## NODE-05.1 From process start to exec

```mermaid
sequenceDiagram
    autonumber
    participant MN as main<br/>crates/stratum-pod-launch/src/main.rs:10
    participant RN as run<br/>crates/stratum-pod-launch/src/lib.rs:209
    participant WT as wait_for_control_files<br/>crates/stratum-pod-launch/src/control.rs:185
    participant PL as ControlWatcher poll<br/>crates/stratum-pod-launch/src/control.rs:117
    participant EV as ServerEnv<br/>crates/stratum-pod-launch/src/server_env.rs:151
    participant EX as exec_server<br/>crates/stratum-pod-launch/src/lib.rs:194
    MN->>RN: Args parsed by clap, unknown arguments refused (crates/stratum-pod-launch/src/main.rs:11)
    RN->>RN: validate settings, server and pod root absolute, port not 0 (crates/stratum-pod-launch/src/lib.rs:210)
    RN->>WT: control dir, optional deadline (crates/stratum-pod-launch/src/lib.rs:211)
    loop every second until both files are ready
        WT->>PL: one look at both files (crates/stratum-pod-launch/src/control.rs:196)
        PL-->>WT: NotReady with the missing names, or Ready (crates/stratum-pod-launch/src/control.rs:168)
    end
    WT-->>RN: ControlFiles holding the origin and the key (crates/stratum-pod-launch/src/control.rs:197)
    RN->>EV: build the eight variables (crates/stratum-pod-launch/src/lib.rs:224)
    RN->>RN: drop the control files, key memory wiped (crates/stratum-pod-launch/src/lib.rs:233)
    RN->>EX: exec the server with an empty base environment (crates/stratum-pod-launch/src/lib.rs:235)
    Note over EX: INVARIANT: env_clear then only the eight variables (crates/stratum-pod-launch/src/lib.rs:195)
    EX-->>RN: returns only if execve failed, exit status 126 (crates/stratum-pod-launch/src/lib.rs:234)
```

**What it shows.** The launcher does its whole job in one process and ends by becoming the pod server, so the container's main process is the pod server itself and the launcher leaves nothing behind. It polls rather than being told: the loop looks at the directory about once a second (`crates/stratum-pod-launch/src/control.rs:23`), forever unless a deadline was given (`crates/stratum-pod-launch/src/control.rs:216`). It writes one progress line when it first has to wait and one when it proceeds, to standard error, and the key is never written to either (`crates/stratum-pod-launch/src/lib.rs:199`).

**Why it is this way.** E2.17 requires the launcher to wait for both files and then replace itself with the pod server (`docs/expectations/step-2.md:82`). The control directory is shared between the controller, which writes it, and the pod container, which only reads it (`docs/expectations/step-2.md:174`), so the pod container cannot start with a half-written directory unless it waits. The Compose project gives the pod service the control volume it shares with the node service, read-only (`docs/expectations/step-2.md:180`, `deploy/compose.yml:255`), passes the launcher's flags as its command and no environment (`deploy/compose.yml:245`, `deploy/compose.yml:243`), and the image's entrypoint is the launcher (`deploy/Dockerfile:219`).

**Invariant:** the pod server's environment is the eight built variables and nothing else, because the base environment is cleared before they are applied (`crates/stratum-pod-launch/src/lib.rs:195`).

**Invariant:** the launcher treats a `canonical-origin` file with no trailing newline as invalid at once and does not retry it (`crates/stratum-pod-launch/src/origin.rs:92`), which is safe because the controller never leaves a partly written file: it writes the origin and its newline with an atomic replace (`crates/stratum-controller/src/control.rs:128`, `crates/stratum-controller/src/fsutil.rs:80`).

## NODE-05.2 The eight variables and where each value comes from

```mermaid
flowchart TB
    subgraph SRC["sources, nothing is read from the launcher's own environment"]
        F1["--listen-host, default 0.0.0.0<br/>crates/stratum-pod-launch/src/lib.rs:112"]
        F2["--listen-port, default 3000, never 0<br/>crates/stratum-pod-launch/src/server_env.rs:87"]
        F3["--pod-root, absolute and UTF-8<br/>crates/stratum-pod-launch/src/server_env.rs:90"]
        F4["canonical-origin file, validated<br/>crates/stratum-pod-launch/src/control.rs:125"]
        F5["admin-key file, validated<br/>crates/stratum-pod-launch/src/control.rs:142"]
        F6["--log-level, one of five, default info<br/>crates/stratum-pod-launch/src/lib.rs:124"]
    end
    subgraph ENV["ServerEnv::new, values paired with names by position"]
        V1["JSS_HOST<br/>crates/stratum-pod-launch/src/server_env.rs:157"]
        V2["JSS_PORT<br/>crates/stratum-pod-launch/src/server_env.rs:158"]
        V3["JSS_ROOT<br/>crates/stratum-pod-launch/src/server_env.rs:159"]
        V4["JSS_BASE_URL<br/>crates/stratum-pod-launch/src/server_env.rs:160"]
        V5["JSS_PUBLIC_BASE_URL<br/>crates/stratum-pod-launch/src/server_env.rs:161"]
        V6["SOLID_ADMIN_KEY<br/>crates/stratum-pod-launch/src/server_env.rs:162"]
        V7["SOLID_ALLOWED_ORIGINS<br/>crates/stratum-pod-launch/src/server_env.rs:163"]
        V8["RUST_LOG<br/>crates/stratum-pod-launch/src/server_env.rs:164"]
    end
    NM["SERVER_ENV_NAMES, eight names zipped with the values<br/>crates/stratum-pod-launch/src/server_env.rs:14"]
    CL["Command env_clear then envs, no arguments<br/>crates/stratum-pod-launch/src/lib.rs:195"]
    F1 --> V1
    F2 --> V2
    F3 --> V3
    F4 --> V4
    F4 --> V5
    F5 --> V6
    F4 --> V7
    F6 --> V8
    V1 --> NM
    V2 --> NM
    V3 --> NM
    V4 --> NM
    V5 --> NM
    V6 --> NM
    V7 --> NM
    V8 --> NM
    NM --> CL
```

**What it shows.** Three variables carry the canonical origin (`JSS_BASE_URL`, `JSS_PUBLIC_BASE_URL`, `SOLID_ALLOWED_ORIGINS`), one carries the admin key, and the other four come from launcher flags. The names are a fixed array of eight and the values are paired with them by position, so no variable can be added without changing that array (`crates/stratum-pod-launch/src/server_env.rs:166`). The `Debug` form of the environment prints the admin key as `<redacted>` (`crates/stratum-pod-launch/src/server_env.rs:192`).

**Why it is this way.** E2.17 names these eight variables and no others (`docs/expectations/step-2.md:82`). D03 requires the pod server to be started with neither of its registration-opening settings (`docs/design/ADR.md:9`), and D04 makes `SOLID_ADMIN_KEY` the pod server's pre-shared key for provisioning (`docs/design/ADR.md:10`).

**Invariant:** `JSS_OPEN_REGISTRATION`, `JSS_INVITE_ONLY` and `JSS_CONFIG` cannot be inherited, because they are not among the eight names and the base environment is cleared (`crates/stratum-pod-launch/src/server_env.rs:14`, `crates/stratum-pod-launch/src/lib.rs:195`). Not even `PATH` or `HOME` is passed, so the server path must be absolute (`crates/stratum-pod-launch/src/lib.rs:144`).

**Debt:** each value sits at the same position in the `values` array as its name in `SERVER_ENV_NAMES`, and nothing but that order ties them (`crates/stratum-pod-launch/src/server_env.rs:156`, `crates/stratum-pod-launch/src/server_env.rs:166`); reordering one side would hand a variable the wrong value without a compile error.

## NODE-05.3 Nothing on the command line reaches the server

```mermaid
flowchart TB
    CLI["launcher command line"]
    PARSE["Args derives clap Parser, seven flags and no positional argument<br/>crates/stratum-pod-launch/src/lib.rs:103"]
    UNK{"flag or argument not defined?"}
    USE["clap refuses, exit status 2<br/>crates/stratum-pod-launch/src/main.rs:11"]
    VAL{"settings valid?<br/>crates/stratum-pod-launch/src/lib.rs:143"}
    SA["server not absolute<br/>crates/stratum-pod-launch/src/lib.rs:144"]
    PZ["port 0<br/>crates/stratum-pod-launch/src/server_env.rs:87"]
    PR["pod root not absolute or not UTF-8<br/>crates/stratum-pod-launch/src/server_env.rs:90"]
    OK["Launch, holding the control dir, server path, settings and wait<br/>crates/stratum-pod-launch/src/lib.rs:153"]
    NOARG["exec with no arguments after argv0<br/>crates/stratum-pod-launch/src/lib.rs:195"]
    CLI --> PARSE --> UNK
    UNK -- "yes" --> USE
    UNK -- "no" --> VAL
    VAL -- "no" --> SA
    VAL -- "no" --> PZ
    VAL -- "no" --> PR
    VAL -- "yes" --> OK --> NOARG
```

**What it shows.** Every setting is a flag, and the only flags are the control directory, pod root, listen host, listen port, server path, wait time and log level. No flag reads an environment variable. A flag the launcher does not define, and any bare argument, is refused before anything else runs, so the server is never started with an argument the launcher did not construct. Even an accepted flag is not forwarded as an argument: the server gets no arguments at all (`crates/stratum-pod-launch/src/lib.rs:195`).

**Why it is this way.** E2.17 requires the launcher to refuse any flag it does not define so that nothing on its command line can reach the pod server (`docs/expectations/step-2.md:82`). The struct's own documentation states the rule: every setting is a flag, nothing is read from the environment, and any argument not listed is refused (`crates/stratum-pod-launch/src/lib.rs:95`).

**Invariant:** the launcher defines no positional argument and no `external_subcommand`, so clap's default refusal of unknown input is the whole mechanism (`crates/stratum-pod-launch/src/lib.rs:97`, `crates/stratum-pod-launch/src/lib.rs:103`).

**Debt:** the refusal of unknown arguments is clap's default behaviour, not a line written in this crate, so a later change to the parser derive or to clap's configuration is the only thing that could loosen it and no line in the launcher asserts it (`crates/stratum-pod-launch/src/lib.rs:97`).

## NODE-05.4 Reading a control file

```mermaid
flowchart TB
    OP["open read only<br/>O_NOFOLLOW, O_NONBLOCK, O_CLOEXEC, O_NOCTTY<br/>crates/stratum-pod-launch/src/control.rs:246"]
    AB["no such file: Absent, keep waiting<br/>crates/stratum-pod-launch/src/control.rs:250"]
    SY["symbolic link, refuse<br/>crates/stratum-pod-launch/src/control.rs:251"]
    RD["any other open error: Read, exit status 1<br/>crates/stratum-pod-launch/src/control.rs:252"]
    NR["not a regular file, FIFO or socket: refuse<br/>crates/stratum-pod-launch/src/control.rs:266"]
    MD["admin-key only: any group or other bit set, refuse<br/>crates/stratum-pod-launch/src/control.rs:270"]
    SZ["longer than 4096 bytes, refuse<br/>crates/stratum-pod-launch/src/control.rs:273"]
    BR["bounded read, 4097 bytes at most, wiped on drop<br/>crates/stratum-pod-launch/src/control.rs:281"]
    EM["zero bytes: Empty<br/>crates/stratum-pod-launch/src/control.rs:293"]
    GR["empty for 5 s or more, refuse StayedEmpty<br/>crates/stratum-pod-launch/src/control.rs:233"]
    BY["bytes: parse as origin or key<br/>crates/stratum-pod-launch/src/control.rs:296"]
    OP -- "ENOENT" --> AB
    OP -- "ELOOP" --> SY
    OP -- "other error" --> RD
    OP -- "opened" --> NR
    NR -- "regular file" --> MD
    MD -- "mode ok" --> SZ
    SZ -- "within the cap" --> BR
    BR -- "no bytes" --> EM
    EM -- "still empty" --> GR
    BR -- "some bytes" --> BY
```

**What it shows.** The type and mode are read from the open descriptor, not from the path, so the file that was checked is the file that was read, and `O_NONBLOCK` stops a FIFO from hanging the open. A file that is absent, or empty for less than five seconds, is waited for (`crates/stratum-pod-launch/src/control.rs:26`); everything else wrong with a file is a refusal and ends the launch at once. An invalid `canonical-origin` is refused immediately even while `admin-key` is still absent (`crates/stratum-pod-launch/src/control.rs:126`), and an absent control directory is treated as two absent files.

**Why it is this way.** E2.18 requires the admin key to exist in the control directory with mode `0600` (`docs/expectations/step-2.md:83`); the launcher refuses any group or other bit, read or write, because a key file others can write could be swapped (`crates/stratum-pod-launch/src/control.rs:34`). The origin file is not secret, so it carries no mode check (`crates/stratum-pod-launch/src/control.rs:118`).

**Invariant:** the admin key's file is accepted only when no group or other permission bit is set, `0600` or stricter (`crates/stratum-pod-launch/src/control.rs:270`), and its text is held in memory that is wiped when it is dropped (`crates/stratum-pod-launch/src/admin_key.rs:27`).

**Debt:** the owner of the admin-key file is not checked, only its mode (`crates/stratum-pod-launch/src/control.rs:270`); the contract runs every service as one non-root user, so the check would add nothing today, and it is a gap if the control volume were ever shared with another user.

## NODE-05.5 What a valid origin and a valid key look like

```mermaid
flowchart TB
    subgraph ORG["canonical-origin, one line then a newline"]
        O1["ASCII only<br/>crates/stratum-pod-launch/src/origin.rs:88"]
        O2["ends in exactly one newline, no carriage return<br/>crates/stratum-pod-launch/src/origin.rs:92"]
        O3["scheme https or http in lowercase<br/>crates/stratum-pod-launch/src/origin.rs:117"]
        O4["no user information<br/>crates/stratum-pod-launch/src/origin.rs:124"]
        O5["no slash, query, fragment or backslash<br/>crates/stratum-pod-launch/src/origin.rs:127"]
        O6["lowercase DNS name or dotted IPv4, no IPv6, labels within 63 and name within 253<br/>crates/stratum-pod-launch/src/origin.rs:159"]
        O7["port 1 to 65535, no leading zero, not the scheme default<br/>crates/stratum-pod-launch/src/origin.rs:192"]
    end
    subgraph KEY["admin-key, 64 characters and an optional newline"]
        K1["one trailing newline stripped<br/>crates/stratum-pod-launch/src/admin_key.rs:57"]
        K2["exactly 64 characters<br/>crates/stratum-pod-launch/src/admin_key.rs:58"]
        K3["lowercase hex only<br/>crates/stratum-pod-launch/src/admin_key.rs:61"]
    end
    O1 --> O2 --> O3 --> O4 --> O5 --> O6 --> O7
    K1 --> K2 --> K3
```

**What it shows.** The origin is accepted only in its canonical written form and is never normalised: the launcher stores the exact text it was given (`crates/stratum-pod-launch/src/origin.rs:138`). So `https://host:443` is refused where `http://host:443` is accepted (`crates/stratum-pod-launch/src/origin.rs:197`). A host whose last label is all digits must be a dotted IPv4 address written the way `Ipv4Addr` writes it (`crates/stratum-pod-launch/src/origin.rs:181`). The key has no whitespace allowance beyond the one trailing newline.

**Why it is this way.** The same origin text is handed to the pod server three times (`crates/stratum-pod-launch/src/server_env.rs:160`, `crates/stratum-pod-launch/src/server_env.rs:161`, `crates/stratum-pod-launch/src/server_env.rs:163`), and the gate and the pod server compare these bytes exactly, so a second spelling of the same origin would be a different origin to one of them. The admin key is 32 random bytes in hex (`docs/expectations/step-2.md:83`), which is 64 lowercase characters (`crates/stratum-pod-launch/src/admin_key.rs:8`).

**Invariant:** an origin with a path, a trailing slash, user information, an uppercase character, a default port or an IPv6 host never reaches the pod server (`crates/stratum-pod-launch/src/origin.rs:110`), and `AdminKey` has no `Display` and prints `AdminKey(<redacted>)` under `Debug` (`crates/stratum-pod-launch/src/admin_key.rs:80`).

**Tension (scope):** the contract describes the control file as "the origin and a newline" without a grammar (`docs/expectations/step-2.md:174`), while the launcher accepts one strict grammar (`crates/stratum-pod-launch/src/origin.rs:110`); the writer and the reader agree only if the controller writes exactly that form, which this crate cannot check.

## NODE-05.6 The error and exit shape

```mermaid
flowchart TB
    ERR["LaunchError, five variants, non-exhaustive<br/>crates/stratum-pod-launch/src/error.rs:25"]
    RF["Refused: a control file exists but may not be used<br/>crates/stratum-pod-launch/src/error.rs:28"]
    RE["Read: a control file could not be opened or read<br/>crates/stratum-pod-launch/src/error.rs:37"]
    ST["Setting: a flag value is invalid<br/>crates/stratum-pod-launch/src/error.rs:56"]
    TO["TimedOut: --wait-secs ran out<br/>crates/stratum-pod-launch/src/error.rs:46"]
    EXE["Exec: execve failed, server missing or not executable<br/>crates/stratum-pod-launch/src/error.rs:59"]
    X1["exit 1<br/>crates/stratum-pod-launch/src/error.rs:10"]
    X2["exit 2<br/>crates/stratum-pod-launch/src/error.rs:12"]
    X3["exit 3<br/>crates/stratum-pod-launch/src/error.rs:14"]
    X126["exit 126<br/>crates/stratum-pod-launch/src/error.rs:17"]
    MAP["exit_code maps variant to status<br/>crates/stratum-pod-launch/src/error.rs:71"]
    ERR --> RF
    ERR --> RE
    ERR --> ST
    ERR --> TO
    ERR --> EXE
    RF --> MAP
    RE --> MAP
    ST --> MAP
    TO --> MAP
    EXE --> MAP
    MAP --> X1
    MAP --> X2
    MAP --> X3
    MAP --> X126
```

**What it shows.** Refusals and read errors share status 1, bad settings are 2 (the status clap uses for a bad flag), a deadline that ran out is 3, and a server that could not be executed is 126. `main` prints the error to standard error once, prefixed with the program name, and exits with the mapped status (`crates/stratum-pod-launch/src/main.rs:16`, `crates/stratum-pod-launch/src/main.rs:17`). On success `run` never returns: its success type is `Infallible` (`crates/stratum-pod-launch/src/lib.rs:209`).

**Why it is this way.** A supervisor needs to tell "fix the files" from "fix the command" from "give it longer" from "the image is wrong", and the four statuses give it that without parsing text. A refusal exits at once and does not wait: a container restart policy then retries on the supervisor's schedule, not the launcher's.

**Invariant:** no message built from `LaunchError` contains the admin key or the contents of either control file; refusals name the file and, for a mode, the permission bits (`crates/stratum-pod-launch/src/error.rs:92`) but never the bytes read.

**Open:** the second half of E2.17, that the running pod server still reports `openRegistrations: false` (`docs/expectations/step-2.md:82`), is a property of the pod server and of what the launcher withholds from it (`crates/stratum-pod-launch/src/server_env.rs:14`); nothing in this crate observes it, and only the end-to-end suite does. The eight names and the refusal of unknown flags otherwise match the contract.
