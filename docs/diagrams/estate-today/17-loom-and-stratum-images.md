---
id: ET-17
title: The Loom's ledger rules and pins, and how Stratum's images are pinned
area: estate-today
aliases:
  LM-07.3: ET-17.2
  LM-06.3: ET-17.1
  LM-05.7: ET-17.2
  LM-02.8: ET-17.1
  LM-02.7: ET-17.1
  LM-02.6: ET-17.1
  LM-01.3: ET-17.2
  ES-90.4: ET-17.2
  ES-21.2: ET-17.3
governing:
  - docs/architecture/compatibility-matrix.md
adrs: []
sources:
  - ../loom/crates/loom-facade/src/routes/attest.rs
  - ../loom/crates/loom-facade/src/routes/decision_event.rs
  - ../loom/crates/loom-facade/src/config.rs
  - ../loom/Cargo.toml
  - ../loom/deploy/ontomark-release.env
  - ../loom/legacy/README.md
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/solid-pod-rs-server.sha256
verified_commit: {visionflow: 37c338a, loom: d2312dc, stratum: e4a13e0}
---

These panels replace older Loom panels and one on Stratum's image builds.

## ET-17.1 What the Loom's ledger accepts when signers are set

Replaces LM-02.6, LM-02.7, LM-02.8, LM-06.3.

```mermaid
flowchart TD
    P["Ledger entry offered"] --> E{"Outcome is expired<br/>and no signed decision?"}
    E -->|"no"| V{"Signed 31403 by a listed signer,<br/>bound to its case, not future-dated?"}
    V -->|"no"| X["Refused"]
    V -->|"yes"| OK["Added, signed"]
    E -->|"yes"| C{"Expiry callers listed,<br/>caller is one of them?"}
    C -->|"no, the default"| X
    C -->|"yes"| R{"Signed 31402 shown for the case,<br/>and its time has passed?"}
    R -->|"no"| X
    R -->|"yes"| UN["Added, unsigned<br/>a signed decision may replace it"]
    UN -.->|"after a signed entry: refused"| X
    READ["Ledger read"] --> F["Which decision is in force,<br/>by the relay's supersession rules"]
```

Nothing in the estate posts to this ledger today. The route's comment and the deployment file still name Agentbox as the sender. The binding check also refuses the case ids that `vault propose` makes; see [the golden thread](01-the-golden-thread.md).

| Element | Where | Symbol |
|---|---|---|
| Admission | `loom:crates/loom-facade/src/routes/attest.rs` | `admit_expiry`, `repeat_or_stale` |
| Signed decision | `loom:crates/loom-facade/src/routes/decision_event.rs` | `outcome_for_action`, `verify_case_request` |
| In force | `loom:crates/loom-facade/src/routes/attest.rs` | `standing_by_case` |
| Settings | `loom:crates/loom-facade/src/config.rs` | `LOOM_ATTEST_SIGNERS`, `LOOM_ATTEST_EXPIRY_CALLERS`, `LOOM_ATTEST_REQUESTERS` |

## ET-17.2 The Loom's ontomark pins and its fallback

Replaces LM-01.3, LM-05.7, LM-07.3, ES-90.4.

```mermaid
flowchart LR
    CT["Cargo: ontomark-compile 0.16.0,<br/>ontomark-parse 0.1.5"] --> LF["Loom facade"]
    CI["Generation built by CI"] -->|"preferred"| LF
    FB["Local fallback build:<br/>released ontomark v0.16.0"] -->|"when no CI generation can be used"| LF
    FB -.->|"LIMIT: nothing checks at run time that<br/>it can read the corpus it falls back on"| LF
```

| Element | Where | Symbol |
|---|---|---|
| Crates | `loom:Cargo.toml` | `ontomark-compile`, `ontomark-parse` |
| Fallback | `loom:deploy/ontomark-release.env` | `ONTOMARK_RELEASE_TAG=v0.16.0` |
| Compose files | `loom:legacy/README.md` | `deploy/` |

## ET-17.3 Stratum's images install system packages from a dated snapshot

Replaces ES-21.2.

```mermaid
flowchart LR
    BI["Base image by digest"] --> IM["Stratum image"]
    SN["Debian snapshot<br/>at a fixed date"] -->|"system packages"| IM
    CR["solid-pod-rs-server from crates.io,<br/>checked against a digest"] -->|"pod image"| IM
```

| Element | Where | Symbol |
|---|---|---|
| Snapshot | `stratum:deploy/Dockerfile` | `DEBIAN_SNAPSHOT` |
| Pod server | `stratum:deploy/solid-pod-rs-server.sha256` | |
