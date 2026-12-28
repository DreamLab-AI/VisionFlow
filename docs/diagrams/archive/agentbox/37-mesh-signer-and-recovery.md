---
id: AB-37
title: Proposed mesh signer and current recovery boundaries
area: agentbox
governing:
  - ../project/agentbox/docs/PROTOCOL-registry.md
adrs: [ADR-2162, ADR-2061, ADR-2101, ADR-2122, ADR-2027]
sources:
  - ../project/agentbox/docs/PROTOCOL-registry.md
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/schema/agentbox.toml.schema.json
  - ../project/agentbox/config/custody/identity-port-acl.json
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/port.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/server.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/receipts.rs
  - ../project/agentbox/services/secret-backup/src/main.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/envelope.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/transport.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/gift_wrap.rs
verified_commit: {agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af}
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (Stratum): node key custody, backup and peer trust; Stratum diagrams `docs/diagrams/node/06-key-custody-the-signer.md` (ND-06), `docs/diagrams/node/07-backup-restore-purge-and-archive.md` (ND-07) and `docs/diagrams/federation/02-federation-in-the-node.md` (FD-02). The proposed mesh signer was never built."
---

## For developers

The [mesh audit](../../estate-review/2026-11-01-mesh-signer-and-custody.md) records 65 isolated tests against its declared modules and library APIs. Proposed nodes describe requirements; no mesh service or production signer was activated.

## For the business

Sharing spaces across nodes still needs compatible configuration, limited signing authority and reliable recovery. A signed event or successful local socket call alone does not prove that a peer applied a change or removed an old link.

## AB-37.1 Current configuration and codec do not implement the proposed peer contract

```mermaid
flowchart TD
    MAN["Agentbox moderation is boolean<br/>agentbox.toml:281"] --> FAIL["Library honor_remote_moderation is a list of DIDs<br/>config.rs:67-69"]
    SCHEMA["Schema modes: standalone or client<br/>agentbox.toml.schema.json:2599-2601"]
    PEERS["PROPOSED pinned peer records and projection<br/>PROTOCOL-registry.md:253,254"] -.-> SCHEMA
    PEERS -.-> LIB["Current roster uses peer_relays<br/>transport.rs:644,645"]
    LIB --> CACHE["SeenIds is a bounded memory cache<br/>transport.rs:586,597,607"]
    TYPES["Current envelope has six variants<br/>envelope.rs:85,87,89,91,93,95,97"]
```

**What it shows.** Direct configuration reuse fails; current envelope parsing rejects all three proposed control types. **Why it is this way.** The proposal requires schema, codec and service integration beyond the existing library's relay roster and loop-prevention cache.

## AB-37.2 Current identity-port policy stops at account, operation, key and kind

```mermaid
flowchart TD
    SOCKET["Kernel peer credentials<br/>server.rs:106"] --> UID["Authorise uid and named operation<br/>port.rs:418,419,435"]
    UID --> GRANT["Kind must be in grant<br/>port.rs:618-620"]
    GRANT --> SIGN["Caller tags, content and timestamp passed through<br/>port.rs:643,646,647,648"]
    SIGN --> RECEIPT["Append receipt before returning result<br/>port.rs:377,383,385<br/>receipts.rs:132,136"]
    CLOSED["Checked-in grants omit kind 30078<br/>identity-port-acl.json:52-54"]
    REQUIRED["PROPOSED typed catalogue and control signer<br/>independent key, VisionClaw-only client<br/>PROTOCOL-registry.md:255"]
    SIGN -.-> REQUIRED
```

**What it shows.** A synthetic 30078 grant signs an unrelated namespace with no revision; the current checked-in grant refuses that kind. **Why it is this way.** A generic kind allowlist does not enforce catalogue semantics, and UID authorisation requires an exclusive account to identify one workload.

## AB-37.3 Current backup selection is narrower than role-key custody

```mermaid
flowchart TD
    ROLE["PROPOSED independent node key under role secrets<br/>PROTOCOL-registry.md:255"] -.-> ROOT["Current backup scans configured root<br/>main.rs:154,156"]
    ROOT --> FILTER["Fixed filename allowlist<br/>main.rs:58,66,178"]
    FILTER --> AGE["Selected files become encrypted tar stream<br/>main.rs:248,253,256,260,262"]
    FILTER --> OMIT["Other basenames are skipped<br/>main.rs:179"]
    AGE --> NAMES["Optional names-only sidecar<br/>main.rs:264,266,272"]
    AGE --> RESTORE["Decrypt, refuse unsafe paths, extract and harden each entry<br/>main.rs:309,362,369,372"]
```

**What it shows.** Synthetic federation-key filenames are omitted even inside the scan root; selected configuration files still round-trip. **Why it is this way.** The backup tool deliberately uses a small allowlist. The proposed key needs explicit inclusion, recovery-state inventory and an off-host restore rehearsal.

## AB-37.4 Proposed control authority must become a durable delivery protocol

```mermaid
flowchart TD
    PIN["PROPOSED operator-pinned node key<br/>PROTOCOL-registry.md:253,254"] -.-> SEAL["Current decoder admits only a kind-14 rumor<br/>and authenticates the seal author<br/>transport.rs:476,478,505,506"]
    SEAL --> TYPE["PROPOSED three typed controls<br/>and referenced catalogue validation<br/>PROTOCOL-registry.md:255"]
    TYPE -.-> JOURNAL["REQUIRED durable inbox and watermark<br/>gap recovery, acknowledgement, idempotent apply"]
    JOURNAL -.-> VC["PROPOSED VisionClaw application"]
    WRAP["Outer gift wrap uses a throwaway key<br/>gift_wrap.rs:426"] --> SEAL
    CACHE["Current deduplication is in-memory SeenIds<br/>transport.rs:639,649,666"] -.-> JOURNAL
```

**Changed by nostr-rust-forum 75e48b4:** the decoder unwraps with `unwrap_gift_kind` for kind 14 only, because the generic unwrap now admits reaction, deletion and file rumors (`transport.rs:474-477`).

**What it shows.** Seal identity and a pinned peer are only the beginning of control admission; the durable queue remains a requirement. **Why it is this way.** Advancing a watermark before a missing lower-sequence retraction arrives can lose that command. Restart, ordering and restore tests must establish the complete delivery contract.
