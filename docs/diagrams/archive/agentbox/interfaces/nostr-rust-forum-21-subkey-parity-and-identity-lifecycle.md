---
id: NF-21
title: Subkey parity, consumer identity and rotation boundaries
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2003-derive-subkey-raw-hmac-js-parity.md
adrs: [ADR-2003, ADR-094, ADR-100]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/identity_subkey_vectors.rs
  - ../nostr-rust-forum/scripts/identity-vector-parity.mjs
  - ../nostr-rust-forum/.github/workflows/ci.yml
  - ../nostr-rust-forum/docs/archive/adr/ADR-100-key-lifecycle.md
  - ../project/agentbox/config/hooks/nostr-live-mirror.cjs
  - ../project/agentbox/config/nostr-gateway/nostr-send.cjs
  - ../project/agentbox/config/nostr-gateway/gateway.cjs
verified_commit: {nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## NF-21.3 Sender and gateway disagree on identity modes

```mermaid
flowchart TB
    %% Source: ../project/agentbox/config/nostr-gateway/nostr-send.cjs:39
    A["AGENTBOX_GATEWAY_IDENTITY"]
    %% Source: ../project/agentbox/config/nostr-gateway/nostr-send.cjs:41
    B["Sender: child selects derived key<br/>default tag agentbox-mirror-v1"]
    %% Source: ../project/agentbox/config/nostr-gateway/nostr-send.cjs:45
    C["Sender: gateway and default select root"]
    %% Source: ../project/agentbox/config/nostr-gateway/gateway.cjs:158
    P["Gateway with identity port selected: gateway asks the port for key gateway,<br/>child and default ask for core gateway.cjs:156; custom tag refused gateway.cjs:159-160"]
    %% Source: ../project/agentbox/config/nostr-gateway/gateway.cjs:172
    D["Gateway without port: gateway derives key locally<br/>default tag agentbox-gateway-v1"]
    %% Source: ../project/agentbox/config/nostr-gateway/gateway.cjs:174
    E["Gateway without port: child and default select root"]
    A --> B
    A --> C
    A --> P
    A --> D
    A --> E
```
