---
id: NF-28
title: NIP-171 owner recovery and ticket contracts
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md
  - ../nostr-rust-forum/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md
adrs: [ADR-2026, ADR-2027, ADR-2028, ADR-2040]
sources:
  - ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md
  - ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md
  - ../nostr-rust-forum/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md
  - ../nostr-rust-forum/docs/runbooks/deploy-phase-0-4.md
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/nip171.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/inbox_key.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_rotation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/recipient_keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admins.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/zone_rotation_sql.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/grants.rs
  - ../project/agentbox/management-api/lib/zone-keys.js
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

## For developers

This topic describes forum **main** at 9b551c1. The NIP-171 upgrade branch (Phases 0 to 4) was merged into main at a80c572 and is not described separately: its code is on main and ships dormant, and the client side moved to `nostr-bbs-client-core` under ADR-2036. Four flags keep it and its ADR-2040 successor off, each on only for the exact string "true" (NF-28.7); NF-28.8 records the state of ADR-2026, ADR-2028, ADR-2040 and the Phase 0-4 runbook. [The audit](../../estate-review/2026-11-01-forum-nip171-keyplane.md) (220 bounded native/Node tests) was run on the branch, not re-run on main. Owner flows and scratch migration remain incomplete. NF-27 draws the flag-off path.

Resolved at nostr-rust-forum 4a73a7a: ADR-2028 now records `implementation_status: partial`, its key plane on main behind the flag (`../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:6`).

## For the business

A recovery phrase and passing derivation tests do not yet constitute a recoverable zone. Owners need a verified restore workflow; ordinary members need the intended history without receiving owner authority. Conflicting keys must produce consistent behaviour across browsers and agents before activation.

## NF-28.1 Implemented primitives stop short of owner activation

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/nip171.rs:19
    P["Derivation, records and owner backup helpers<br/>owner consumers explicitly deferred"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs:580
    H["Register held group signer<br/>only a test caller on main"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs:611
    I["Ticket issuer requires held signer<br/>and matching authoritative binding"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/auto_grant.rs:657
    F["Otherwise issue legacy 21453 grant"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:153
    B["Owner-only numbered binding required<br/>keep ZONE_GROUPS_ENABLED off"]
    P -. missing owner workflow .-> H --> I
    I --> F
    B -. blocks activation .-> I
```

## NF-28.2 A refused multi-claim event can leave a reservation

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs:79
    C["Two zk claims<br/>same free epoch, different pubkeys"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3704
    P["Preflight reads stored rows<br/>both claims see no existing binding"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs:38
    A["First insert reserves key A"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs:118
    R["Second insert finds existing binding<br/>lookup returns A; key B is refused"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3720
    S["Event rejected; key A remains reserved<br/>SQLite algorithm fixture confirms"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/recipient_keys.rs:409
    O["Admin recipient registration<br/>has no epoch number or sole-owner check"]
    C --> P --> A --> R --> S
    O -. does not replace this reservation path .-> P
```

## NF-28.3 Browser conflict storage and historical lookup diverge

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:233
    S["Flag-on store id adds group and pubkey<br/>so competing keys for one epoch both persist"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:101
    W["Selected send epoch is contested<br/>send_key refuses"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:111
    L["Read lookup chooses one deterministic key<br/>message pubkey is not a lookup argument"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs:642
    R["Message encrypted under the other held key<br/>read path fails despite usable key in store"]
    S --> W
    S --> L --> R
```

## NF-28.4 Owner restore and member history require different delivery paths

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/nip171.rs:544
    C["Validate supplied recovery chain<br/>a valid older prefix can pass"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/nip171.rs:654
    B["Owner backup protects recovery master"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/nip171.rs:764
    I["Imported random epoch keys<br/>self-encrypted to group identity"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/nip171.rs:788
    O["Opening imported history requires<br/>group identity secret held by owner"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs:145
    M["Member ticket contains epoch secret<br/>does not convey group identity secret"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:76
    H["Promised member history still needs<br/>owner-mediated delivery of authorised old keys"]
    B -. owner workflow missing .-> C
    I --> O
    M -. cannot open imported owner backup .-> O
    O -. distribution workflow missing .-> H
```

## NF-28.5 Dormant deployment does not prove reader readiness

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/docs/runbooks/deploy-phase-0-4.md:9
    D["Deploy dormant code<br/>all new feature flags off"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs:502
    T["1014 arrives while browser flag is off<br/>route returns Ignore"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1735
    P["Wrap marked processed<br/>later activation needs explicit replay policy"]
    %% Source: ../nostr-rust-forum/docs/runbooks/deploy-phase-0-4.md:90
    R["Runbook starts 30-day clock<br/>when dormant deployment lands"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:128
    A["ADR starts clock at live Phase 4<br/>exact activation date still absent"]
    D --> T --> P
    D --> R
    A -. reconcile trigger before rollout .-> R
```

## NF-28.6 Dual readers do not yet share one conflict contract

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs:362
    B["Browser ticket reader<br/>bound group, member and usable epoch"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/grants.rs:178
    M["Migrator ticket reader<br/>explicit zone-to-group bindings"]
    %% Source: ../project/agentbox/management-api/lib/zone-keys.js:301
    A["Agentbox ticket reader<br/>configured zone-to-group bindings"]
    %% Source: ../project/agentbox/management-api/lib/zone-keys.js:506
    C["Competing valid ticket rejected<br/>first key retained without conflict marker"]
    %% Source: ../project/agentbox/management-api/lib/zone-keys.js:625
    W["writePlan still selects first key<br/>new probe encrypts successfully"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs:102
    X["Browser refuses contested send epoch<br/>cross-consumer policy remains inconsistent"]
    A --> C --> W
    B --> X
    M -. reader exists; not rollout proof .-> B
    W -. differs from .-> X
```

## NF-28.7 Four dormant flags on main: where each is read, declared and what it gates

> **Superseded** by ET-12.4 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    subgraph ZG["ZONE_GROUPS_ENABLED (ADR-2028)"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs:47
        ZG1["Relay reads the worker var, exact 'true' only"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3544
        ZG2["Declared in no wrangler template: absent means off"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/tickets.rs:51
        ZG3["Client reads window.__ENV__, same exact rule"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:1305
        ZG4["Gates zone_epoch_keys creation, the zone_group_gate,<br/>1014 tickets and the group-qualified key store id"]
        ZG1 --> ZG2 --> ZG3 --> ZG4
    end
    subgraph RK["RECIPIENT_KEYS_ENABLED (ADR-2027)"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml:76
        RK1["Auth template declares 'false'"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:3475
        RK2["Relay reads it too but its template omits it"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/inbox_key.rs:71
        RK3["Client reads window.__ENV__"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:1279
        RK4["Gates inbox-key routes and table,<br/>inbox-key grant targets, message requests"]
        RK1 --> RK2 --> RK3 --> RK4
    end
    subgraph GS["GRANT_SWEEP_ENABLED"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/inbox_key.rs:76
        GS1["Client-only, window.__ENV__, declared nowhere"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/store.rs:1802
        GS2["Gates the sweep of old identity-addressed grant wraps"]
        GS1 --> GS2
    end
    subgraph ZR["ZONE_ROTATION_ENABLED (ADR-2040)"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:64
        ZR1["Relay template declares 'false'"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml:66
        ZR2["Auth template declares 'false'; must match the relay"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/zone_rotation_sql.rs:27
        ZR3["Shared exact-'true' rule for both workers"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/inbox_key.rs:87
        ZR4["Client flag in window.__ENV__, declared nowhere"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:536
        ZR5["Gates rotation API routes, removal debts,<br/>auth demotion queue and the client grant gate"]
        %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:1317
        ZR6["Its tables are created whatever the flag says"]
        ZR1 --> ZR2 --> ZR3 --> ZR4 --> ZR5
        ZR3 -.-> ZR6
    end
```

Every flag defaults off in the kit; the shipped templates set two of them to "false" and leave the rest absent. Deployment overlays and live worker variables were not read here.

## NF-28.8 Decision records and the Phase 0-4 runbook against main

> **Superseded** by ET-12.4 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:5
    A28["ADR-2028: proposed, partial, inactive"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:142
    BL["Hard blocker still open: ADR-2040's claim endpoint<br/>registers epochs in its own table"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs:44
    GATE["zone_group_gate still reads zone_epoch_keys"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2026-zone-key-recovery-master.md:9
    A26["DRIFT: ADR-2026 says superseded_by ADR-2028,<br/>while ADR-2028 is only proposed"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md:5
    A40["ADR-2040: proposed, partial, inactive"]
    %% Source: ../nostr-rust-forum/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md:131
    A40B["DRIFT: its body says implemented and switched off;<br/>the header does not say what is unbuilt"]
    %% Source: ../nostr-rust-forum/docs/runbooks/deploy-phase-0-4.md:3
    RB["Runbook: readiness plan, nothing executed"]
    %% Source: ../nostr-rust-forum/docs/runbooks/deploy-phase-0-4.md:15
    RBF["DOC-DRIFT: its flag table lists three flags,<br/>not ZONE_ROTATION_ENABLED"]
    %% Source: ../nostr-rust-forum/docs/runbooks/deploy-phase-0-4.md:23
    RBS["DOC-DRIFT: cites the schema gate at lib.rs:860-899<br/>and says no new schema lands with flags off"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs:1269
    LIB["The gate is now relay lib.rs:1269-1314;<br/>the ADR-2040 tables are created regardless"]
    A28 --> BL --> GATE
    A26 -.-> A28
    A40 --> A40B
    BL -.-> A40
    RB --> RBF
    RB --> RBS --> LIB
```

Whether any deployment ran the runbook or applied migrations 0012 to 0014 is not recorded in the forum repository and was not checked here.
