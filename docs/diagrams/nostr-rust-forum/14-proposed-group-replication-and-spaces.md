---
id: NF-14
title: Proposed group authority, replication and spatial descriptors
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: [ADR-2030, ADR-2031, ADR-2032]
sources:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/mesh.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
verified_commit: {nostr-rust-forum: 3edb99551e66458f3f299dad9d03cf5571e1c661}
---

## For developers

All feature nodes below are proposed. The [section audit](../../estate-review/2026-11-01-forum-spaces-and-replication.md) records missing implementation, rollback and parser requirements; voice and its publisher remain explicitly deferred.

## For the business

The intended benefit is one membership decision governing a shared space across clients. Signed freshness, replay protection and confidentiality during outages and rollback must hold together for that benefit to be dependable.

## NF-14.1 Proposed group membership has one source per group

```mermaid
flowchart TD
    COHORT["PROPOSED: zone cohort authors membership<br/>BASELINE-architecture.md:464 :465"] --> PROJECT["PROPOSED: route changes and project cohort<br/>BASELINE-architecture.md:465 :466"]
    STREAM["PROPOSED: standalone home admission stream<br/>BASELINE-architecture.md:467"] --> SIGN["PROPOSED: home signs 39002<br/>BASELINE-architecture.md:468"]
    PROJECT --> SIGN
    LAG["PROPOSED: projection lag denies access<br/>BASELINE-architecture.md:466"] --> STOP["PROPOSED: stop signing stale projection<br/>BASELINE-architecture.md:485 :486"]
    BRIDGE["PROPOSED: bridge reads under scoped grant<br/>separate from membership<br/>BASELINE-architecture.md:469"]
    SIGN --> BRIDGE
```

**What it shows.** Zone-backed and standalone groups have different membership sources; both produce a home-signed projection. **Why it is this way.** A second independently editable group roster would diverge from cohort authority. A read grant does not make its holder a member or writer.

## NF-14.2 Proposed mirrors need more than a valid signature

```mermaid
flowchart TD
    PIN["PROPOSED: operator-pinned home key<br/>BASELINE-architecture.md:472 :473"] --> COPY["PROPOSED: store signed state verbatim<br/>BASELINE-architecture.md:476"]
    COPY --> ORDER["PROPOSED: revision order and per-kind watermark<br/>BASELINE-architecture.md:476 :477"]
    ORDER --> FRESH["PROPOSED: lease freshness and 10-second rechecks<br/>BASELINE-architecture.md:479 :480"]
    FRESH --> DENY["PROPOSED: stale means deny and close sessions<br/>BASELINE-architecture.md:479 :481"]
    GAP["CURRENT: outbound connector remains a trait<br/>mesh.rs:139"]
    ALARM["CURRENT: alarm clears idle state<br/>relay_do/mod.rs:610 :612 :613"]
```

**What it shows.** Authority, order, freshness and ongoing enforcement are separate requirements. **Why it is this way.** The current connector and alarm do not implement this chain. The voice bound is separately disputed by the preceding issuer audit and is not a guarantee of this diagram.

**Drift:** the baseline's prerequisites still say both replaceable branches keep a late older row (`BASELINE-architecture.md:441`) and place the idle alarm at `relay_do/mod.rs:448` (`BASELINE-architecture.md:444`); the store now refuses a late older or same-second higher-id version for both branches (`storage.rs:59-74`, `storage.rs:38-54`), and the alarm is at `relay_do/mod.rs:544`. The `rev` ordering the proposal needs is still absent.

## NF-14.3 Proposed spatial descriptors do not themselves grant access

```mermaid
flowchart TD
    META["PROPOSED: home-signed 39000 descriptor<br/>BASELINE-architecture.md:497"] --> REFS["PROPOSED: closed content-reference set<br/>BASELINE-architecture.md:498 :499"]
    REFS --> PLACE["PROPOSED: consumer applies local placement<br/>BASELINE-architecture.md:500"]
    CLAIM["PROPOSED: 30078 claim by member<br/>home key in namespace<br/>BASELINE-architecture.md:502 :503"] --> DISPLAY["PROPOSED: advisory display state only<br/>BASELINE-architecture.md:502"]
    VOICE["PROPOSED and DEFERRED: 30312 media publisher<br/>BASELINE-architecture.md:546"] --> URL["PROPOSED: configured SFU URL must match<br/>BASELINE-architecture.md:501"]
```

**What it shows.** Layout, advisory claims and the deferred call publisher serve different purposes. **Why it is this way.** None supplies membership authority. The audit's encoded-dot example requires canonical path validation before the eventual descriptor fetcher is accepted.
