---
id: ET-04
title: The NIP-98 replay guard in solid-pod-rs
area: estate-today
governing:
  - README.md
adrs: [solid-pod-rs:ADR-2006]
sources:
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/replay_guard.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/replay_store.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/main.rs
  - ../stratum/crates/stratum-pod-launch/src/lib.rs
  - ../stratum/deploy/Dockerfile
verified_commit: {visionflow: 37c338a, solid-pod-rs: 9c5391a, stratum: e4a13e0}
---

A NIP-98 event authorises one HTTP request. The guard remembers each accepted event id until the event can no longer be admitted and refuses a second sighting. It is merged to solid-pod-rs's default branch and **not yet released**: Stratum pins the released server `0.5.0-alpha.28`, which has the older single store. A release and Stratum's new pin are in progress.

## ET-04.1 What happens to one signed request

```mermaid
flowchart TD
    IN["Event already verified:<br/>signature, URL, method, time window"] --> SEEN{"Id already held?"}
    SEEN -->|"yes, a git session token from the same origin<br/>with uses left"| ADM
    SEEN -->|"yes, anything else"| REP["Refused: replayed"]
    SEEN -->|"no"| CLK{"Window end among the<br/>forgotten window ends?"}
    CLK -->|"yes"| WIN["Refused: window passed"]
    CLK -->|"no"| RST{"First window after a start, and dated<br/>more than a second before it?"}
    RST -->|"yes"| R1["429, scope restart"]
    RST -->|"no"| K{"Signing key at 1,024 live ids?"}
    K -->|"yes"| R2["429, that key only"]
    K -->|"no"| A{"Address at 2,048?<br/>IPv4 address or IPv6 /64"}
    A -->|"yes"| R3["429, that address only"]
    A -->|"no"| N{"Network at 8,192?<br/>IPv4 /24 or IPv6 /48"}
    N -->|"yes"| R4["429, that network only"]
    N -->|"no"| G{"65,536 live ids in all?"}
    G -->|"yes"| R5["429, everyone<br/>nothing is evicted"]
    G -->|"no"| ADM["Admitted, id kept until its window ends"]
```

| Element | Where | Symbol |
|---|---|---|
| The order of checks | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_guard.rs` | `admit_inner` |
| Refusal kinds and scopes | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_store.rs` | `Replayed`, `WindowPassed`, `RateLimited`, `ReplayScope` |
| Limits | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_guard.rs` | `DEFAULT_MAX_PER_KEY`, `DEFAULT_MAX_PER_ADDRESS`, `DEFAULT_MAX_PER_NETWORK`, `DEFAULT_MAX_ENTRIES` |
| Git session tokens, 32 uses | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_guard.rs` | `admit_session_origin`, `DEFAULT_SESSION_MAX_USES` |

## ET-04.2 Whose address counts: the proxy and local-client settings

```mermaid
flowchart TD
    REQ["Request arrives from a socket peer"] --> TP{"JSS_TRUST_PROXY on, and a usable<br/>forwarded address?"}
    TP -->|"yes"| ADDR["Address: the forwarded client<br/>key, address and network limits apply"]
    TP -->|"no"| PP{"Peer named in<br/>JSS_NIP98_PROXY_PEERS?"}
    PP -->|"yes"| UNF["Unforwarded peer<br/>only the key and global limits apply"]
    PP -->|"no"| LOC{"Peer is loopback or private, and<br/>JSS_NIP98_LOCAL_CLIENTS off?"}
    LOC -->|"yes"| UNF
    LOC -->|"no"| ADDR2["Address: the socket peer<br/>key, address and network limits apply"]
    UNF --> RISK["LIMIT: name the proxy in the settings,<br/>so that the limits apply per address"]
    ST["Stratum's pod launcher sets none of the three<br/>and the gate is a private peer"] -.-> UNF
```

The guard's own documentation gives the cost of each shape. At the defaults, one source behind an unnamed local proxy can refuse everyone's new credentials at about 542 requests a second; a proxy on a public address that is neither trusted nor named is worse, at about 17 a second.

| Element | Where | Symbol |
|---|---|---|
| Three settings | `solid-pod-rs:crates/solid-pod-rs-server/src/main.rs` | `JSS_TRUST_PROXY`, `JSS_NIP98_PROXY_PEERS`, `JSS_NIP98_LOCAL_CLIENTS` |
| Choice of origin | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_guard.rs` | `PeerPolicy`, `ClientOrigin`, `UnforwardedPeer`, `is_local_peer` |
| Widest proxy range accepted | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_guard.rs` | `MIN_PROXY_PREFIX_V4`, `MIN_PROXY_PREFIX_V6` |
| Stratum's launcher passes a fixed environment | `stratum:crates/stratum-pod-launch/src/lib.rs` | `JSS_BASE_URL` |
| Stratum's pinned server | `stratum:deploy/Dockerfile` | `SOLID_POD_RS_SERVER_VERSION=0.5.0-alpha.28` |

## ET-04.3 The clock rule and the restart rule

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Guard
    participant F as Forgotten window ends

    rect rgb(227,242,253)
    Note over C,F: clock rule
    C->>G: event, admitted, id held
    G->>F: window ends, record its end, then drop the id
    Note over F: a set of at most 64 ranges that never shrinks
    C->>G: the same event after the server clock steps back
    G->>F: is this window end in the set?
    F-->>G: yes
    G-->>C: refused, window passed
    end
    rect rgb(255,243,224)
    Note over C,F: restart rule
    Note over G: a restart clears the held ids and the set
    C->>G: event dated more than a second before the start
    G-->>C: 429, scope restart, sign a new event
    Note over G: ends after one window, 60 seconds at the default
    end
    Note over G: LIMIT: state is per process, so each replica<br/>allows a captured event one use
```

| Element | Where | Symbol |
|---|---|---|
| Record, then forget | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_guard.rs` | `forget`, `forgotten_through`, `join_closest_ranges` |
| Restart rule and its switch | `solid-pod-rs:crates/solid-pod-rs/src/auth/replay_guard.rs` | `refuse_before_start`, `START_GRACE_SECS`, `ENV_REFUSE_BEFORE_START` |
