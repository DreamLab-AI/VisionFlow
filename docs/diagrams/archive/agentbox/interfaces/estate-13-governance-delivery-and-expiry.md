---
id: ES-13
title: Governance delivery — expiry, projection and restart checkpoints
area: estate
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2013-ontology-governance-panel-promote-demote-expiry.md
adrs: [nostr-rust-forum:ADR-2013, agentbox:ADR-2109]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/ontology_governance.rs
  - ../project/agentbox/mcp/nostr-bridge/relay-consumer.js
  - ../project/agentbox/management-api/adapters/orchestrator/local-process-manager.js
verified_commit: {nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-13.2 A checkpoint can include a later unfinished decision

```mermaid
sequenceDiagram
    participant IN as Forum event callback
    participant SEEN as Shared seen map
    participant Q as Serial handler chain
    participant DISK as Cursor checkpoint
    participant NEW as Restored consumer
    IN->>SEEN: Add event A before dispatch<br/>relay-consumer.js:471
    IN->>Q: Queue A handler<br/>relay-consumer.js:503
    IN->>SEEN: Add event B while A runs<br/>relay-consumer.js:471
    IN->>Q: Queue B handler<br/>relay-consumer.js:503
    Q->>DISK: A settles: serialise whole seen map, including B<br/>relay-consumer.js:477,402
    Q->>Q: B starts, fixture blocks it before completion
    DISK->>NEW: Restore A and B as seen<br/>relay-consumer.js:376,383
    IN->>NEW: Redeliver B
    NEW->>NEW: Reject duplicate, no handler runs<br/>relay-consumer.js:466
    Note over DISK,NEW: TENSION: persisted seen does not imply completed handler<br/>relay-consumer.js:471,402
```

**What it shows.** The checkpoint records shared receipt state, not just completed work. A deterministic snapshot/restore fixture reproduced suppression of B before its original handler completed.

**Why it is this way.** The consumer serialises handlers to avoid concurrent Git index operations, but marks delivery in a shared map before that serial boundary. Its completion callback persists all deliveries. Governance records remain on disk, but omit the original signature; recovery by another reconciler was not demonstrated. **Drift:** the comment above `settle` says a crash mid-apply leaves the decision re-deliverable (`../project/agentbox/mcp/nostr-bridge/relay-consumer.js:473-476`). That holds only for the event whose handler is running when the process stops. A later event already added to `seen` (`../project/agentbox/mcp/nostr-bridge/relay-consumer.js:471`) is persisted by the earlier event's `settle` (`../project/agentbox/mcp/nostr-bridge/relay-consumer.js:480,402`) and is lost on restart.
