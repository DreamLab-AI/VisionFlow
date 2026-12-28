---
id: NF-10
title: Invariants, the re-verified anomaly register and the doc-drift ledger
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
adrs: [ADR-2002, ADR-2003, ADR-2004, ADR-2005, ADR-2006, ADR-2007, ADR-2008, ADR-2009, ADR-2010, ADR-2014, ADR-2016, ADR-2017, ADR-2019, ADR-2029, ADR-2033, ADR-2034]
sources:
  - ../nostr-rust-forum/docs/archive/adr/ADR-100-key-lifecycle.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust_sweep.rs
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/SETUP.md
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0008_whitelist.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0009_events.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/governance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/filter.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/cron.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip42.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/trust.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admins.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/acl.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/src/ssrf.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/app.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/settings.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/mock.rs
  - ../nostr-rust-forum/crates/nostr-bbs-upstream-canary/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/upstream_vectors/mod.rs
  - ../nostr-rust-forum/docs/consumer-surface-map.md
  - ../nostr-rust-forum/.github/workflows/ci.yml
  - ../nostr-rust-forum/docs/security/known-findings.md
  - ../nostr-rust-forum/docs/security/advisory-exceptions.md
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/adr/ADR-2010-durable-governance-outcome-receipts.md
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/onboarding_modal.rs
  - ../nostr-rust-forum/.github/workflows/audit.yml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/receipts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/feature_gate.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/git_panel.rs
  - ../nostr-rust-forum/benchmarks/js-vs-wasm/bench.mjs
  - ../nostr-rust-forum/benchmarks/js-vs-wasm/package.json
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/wasm_bridge.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/upstream_vectors/all_fixtures.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/mesh.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/whitelist.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/moderation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/user_admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/admin_events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/thread.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/components/bookmarks_modal.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/pod_browser.rs
  - ../nostr-rust-forum/CONTRIBUTING.md
  - ../nostr-rust-forum/SECURITY.md
  - ../nostr-rust-forum/CHANGELOG.md
  - ../nostr-rust-forum/docs/architecture.md
  - ../nostr-rust-forum/docs/archive/adr/ADR-099-revocable-device-keys.md
  - ../nostr-rust-forum/docs/adr/ADR-2029-room-profile-deployment-type.md
  - ../nostr-rust-forum/docs/deployment-profiles.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/README.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/did.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/groups.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/nip11.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/http.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/webauthn.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/delegation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/transport.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/envelope.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/signup.rs
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/section.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/channels.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/lookup.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/tombstones.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/signer_admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/indexed_db.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/keyset.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/zone_crypto/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/stores/deletion_sync.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay/receipt.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/devices.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/utils/pod_client.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/wallet/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/wallet/parent.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/base.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/components.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/section_stats.rs
  - ../nostr-rust-forum/docs/adr/ADR-2045-stratum-node-replaces-native-pod-tier.md
verified_commit: {nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

**28 Dec 2026 · [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum/compare/9b551c1d4419f26fb6258607ea81ca5f2657216e...3edb99551e66)** An owner can establish the missing root policy. The browser waits for user action before prompting an extension.

## NF-10.2 The compliance surface — IDENTITY invariants

```mermaid
flowchart LR
    K1["1 derive_subkey is a byte-for-byte cross-stack contract with agentbox's JS mirror derivation<br/>raw HMAC, not HKDF nostr-bbs-core/src/keys.rs:254 | vector nostr-bbs-core/src/keys.rs:479 | digest keys.rs:484 - see NF-09.3"]
    K2["2 derive_from_prf and derive_subkey are DISTINCT and never substitutable<br/>HKDF path nostr-bbs-core/src/keys.rs:198 | contrast documented nostr-bbs-core/src/keys.rs:225"]
    K3["3 DEVICE_KEYS_ENABLED enables only on the exact string true, checked in both workers<br/>shared rule nostr-bbs-core/src/feature_gate.rs:65 | auth delegates nostr-bbs-auth-worker/src/devices.rs:112 | asserted nostr-bbs-auth-worker/src/devices.rs:988 - see NF-02.7"]
    K4["4 gift-wrap admission keys on the recipient p tag, never the ephemeral author<br/>nip_handlers.rs:187 - see NF-03.5"]
    K5["5 TL3 is never auto-demoted; demotion stays time-driven on cron, never inline on admission<br/>nostr-bbs-relay-worker/src/trust.rs:333 - see NF-03.8"]
    K6["6 root possession recovers derived children<br/>nostr-bbs-core/src/keys.rs:241<br/>Child-only exposure is a separate case; see N1"]

    K1 --> K2 --> K3
    K4 --> K5 --> K6

    %% Source: ../nostr-rust-forum/docs/archive/adr/ADR-100-key-lifecycle.md:78
    %% Source: ../nostr-rust-forum/docs/archive/adr/ADR-100-key-lifecycle.md:85
    N1["Root exposure and isolated child exposure<br/>need different responses.<br/>A tag bump does not revoke old signatures<br/>or registry grants. See NF-20 and NF-21."]
    N2["K1 and K4 are the two invariants that cross a repo boundary - EXTERNAL: see AB-11 and ES-04 for the<br/>agentbox side of the derivation contract"]
```

## NF-10.3 Anomaly register — closed and still live

```mermaid
flowchart TB
    subgraph closed["Confirmed CLOSED at this commit"]
        O1["O1 TL1 promotion and demotion unwired - CLOSED.<br/>Reads tally then check_promotion nip_handlers.rs:3747; demotion is cron-driven. See NF-03.8."]
        O3["O3 KV ACL fast-path masks R2 delegation - CLOSED.<br/>R2 authoritative, KV miss-fallback only nostr-bbs-pod-worker/src/acl.rs:372, rationale acl.rs:294. See NF-04.4."]
        O11b["O11 /api/native-pod/provision and its placeholder vars - GONE with the native pod tier: the route,<br/>NATIVE_POD_URL and NATIVE_POD_ADMIN_KEY bindings and the admin provisioning tab were removed by ADR-2045 slice 1<br/>docs/adr/ADR-2045-stratum-node-replaces-native-pod-tier.md:33-34; the auth template keeps POD_BASE_URL only<br/>nostr-bbs-auth-worker/wrangler.toml:71-72. See NF-02.2."]
        O5["O5 deleting a kind-40 destroyed the is_channel_creator lookup, locking a TL2 author out of their own<br/>channel metadata - CLOSED at 66ca8d8. The creator is persisted at creation, relay_do/storage.rs:290, and read<br/>first, nip_handlers.rs:4934, so the kind-5 path nip_handlers.rs:4731 no longer changes the answer.<br/>Residual: a failed write and a pre-existing channel fall back to the kind-40 event, nip_handlers.rs:4935. See NF-03.7."]
    end
    subgraph live["Confirmed STILL LIVE"]
        O2["O2 NIP-29 group metadata 39000-39002 accepted from admin CLIENTS rather than relay-key-signed.<br/>Acknowledged TODO nip_handlers.rs:1413, admin gate nip_handlers.rs:1420. Spec drift. See NF-03.4 step 11."]
        O11a["O11 KV and SESSIONS bind the SAME physical namespace id - nostr-bbs-auth-worker/wrangler.toml:28 and nostr-bbs-auth-worker/wrangler.toml:44.<br/>Now documented as deliberate, with disjoint key prefixes, and guarded by a unit test nostr-bbs-auth-worker/wrangler.toml:22<br/>nostr-bbs-auth-worker/src/admins.rs:407. See NF-08.4 and NF-02.2."]
        O8a["O8 qr_svg is still defined TWICE with no shared helper - client-core nostr-bbs-client-core/src/utils/devices.rs:246<br/>and the BBS client nostr-bbs-bbs-client/src/components.rs:189. The recovery-sheet copy went with that file, but the<br/>client-core doc still says it mirrors the recovery-sheet helper nostr-bbs-client-core/src/utils/devices.rs:243. See NF-05.4."]
        O8b["O8 a per-page kind-0 subscription still duplicates the app-root ProfileCache subscription -<br/>root sub app.rs:827, page sub settings.rs:472. It is now closed on unmount settings.rs:494 and generation-guarded;<br/>the 5 s timer only flags a slow relay and the subscription stays open settings.rs:503-511. See NF-05.6."]
        O8c["O8 provision_pod has THREE near-identical copies - signup.rs:152-188, settings.rs:2079-2107 and<br/>provision_pod_signer nostr-bbs-client-core/src/utils/pod_client.rs:70-99; the signup copy now also reads the WebID from the reply signup.rs:177-185.<br/>The settings avatar path provisions again on a 403 or 404 settings.rs:673-674 after upload_to_pod_signer has already<br/>provisioned and retried on either nostr-bbs-client-core/src/utils/pod_client.rs:38-40, nostr-bbs-client-core/src/utils/pod_client.rs:57-61. See NF-05.8."]
    end
```

## NF-10.10 Trust conflicts cannot create an audit fact for an unchanged row

```mermaid
sequenceDiagram
    participant S as Sweep snapshot
    participant D as D1 transactional batch
    participant O as Outcome counters
    S->>D: UPDATE matching level, admin, timestamps and activity counters
    alt exact observed snapshot still matches
        D->>D: One changed row
        D->>D: INSERT audit SELECT WHERE changes equals 1
        D-->>O: Both statements changed one row
        O->>O: Count confirmed demotion
    else concurrent policy input changed or row disappeared
        D->>D: Zero changed rows
        D->>D: Conditional audit SELECT inserts zero rows
        D-->>O: Conflict, no false audit fact
    end
    Note over S,O: SQL failure aborts the batch. Local SQLite tests execute the<br/>production SQL constants, deployed D1 remains a separate receipt.
```

Execution update, 2026-09-07: `trust_sweep.rs` compares every observed policy input using null-safe timestamp/admin predicates. The audit INSERT is conditional inside the transaction; both result counts must equal one. Five exact-SQL trust tests cover concurrent level/activity/admin edits, missing rows, nullable snapshots, rollback and idempotency. The earlier false-audit probe remains in the [audit](../../estate-review/2026-09-07-federation-audit.md); it is not a current-code claim.

## NF-10.12 New invariant — DecisionOutcome gains Demote, still uncovered downstream

```mermaid
flowchart LR
    ENUM["DecisionOutcome adds Demote iri alongside Promote iri<br/>enum def governance.rs:1580 | Promote governance.rs:1591 | Demote governance.rs:1597"]
    STATE["Demote maps to CaseState.Decided, NOT a dedicated Demoted state - only<br/>Promoted predates this enum's first consumer governance.rs:1864-1869 | Promote maps Promoted governance.rs:1871"]
    GATE["Both variants stay ADMIN-ONLY: 31403 admission already established the<br/>signer is admin or a delegated reviewer response_admission nip_handlers.rs:1470"]
    RATIONALE["Since d5f6308: promote and demote on an ontology case now carry the<br/>SAME rationale rule as approve - outcome_requires_rationale names both<br/>governance.rs:792-795, so a scripted 31403 cannot skip what the UI enforces"]

    ENUM --> STATE --> GATE --> RATIONALE

    N1["OPEN: Demote is no longer brand new (ADR-2013 ontology promotion/demotion) but still has no confirmed<br/>consumer downstream - this repo is a producer.<br/>EXTERNAL: VisionClaw's elevation actor is the candidate consumer, see VC-24"]
```

## NF-10.13 New invariants at af4f0d5 — deletion, sealed originals, zone keys and absence

```mermaid
flowchart TB
    T1["INVARIANT: a tombstone is keyed (id, author), never the id alone - PRIMARY KEY nostr-bbs-relay-worker/src/lib.rs:899,<br/>matched on both nostr-bbs-relay-worker/src/lib.rs:926; ingest refuses a tombstoned event before save_event nip_handlers.rs:1930.<br/>Limits: the lookup fails open nip_handlers.rs:4695; retention and NIP-40 expiry record none cron.rs:454."]
    T2["INVARIANT: below TL3 a kind-5 is accepted only if every e target is canonical and is the signer's own stored event,<br/>a wrap to their recipient key, or an id with no row and an (id, signer) tombstone - gate nip_handlers.rs:4570, classes nip_handlers.rs:4266.<br/>One bad target refuses the whole event; a D1 failure refuses too. Admins skip the block nip_handlers.rs:1319, TL3+ skip the gate nip_handlers.rs:1403.<br/>Exceptions: pre-gate claims satisfy the no-row case nip_handlers.rs:4276 (O13); a kind-5 with no e target passes nip_handlers.rs:4572 (O14)."]
    T3["INVARIANT: the client honours a deletion of a restored sealed original only from its author or a pubkey the relay vouches<br/>is an admin nostr-bbs-client-core/src/stores/tombstones.rs:123; for an ordinary post every tombstone counts nostr-bbs-client-core/src/stores/tombstones.rs:121.<br/>Vouching is check-whitelist isAdmin nostr-bbs-client-core/src/stores/signer_admin.rs:128, the D1 whitelist row alone<br/>nostr-bbs-relay-worker/src/whitelist.rs:140-142 - static ADMIN_PUBKEYS admins and TL3 moderators are not recognised (O25)."]
    T4["INVARIANT (client): no second key is accepted or minted for a zone epoch already held - the slot guard reads and writes<br/>in one IndexedDB transaction nostr-bbs-client-core/src/stores/indexed_db.rs:470, and plan_mint waits for the sync and mints above<br/>the highest believable epoch nostr-bbs-client-core/src/zone_crypto/keyset.rs:169. Limits: a post more than MAX_EPOCH_SKIP ahead is<br/>ignored nostr-bbs-client-core/src/zone_crypto/keyset.rs:125; with ZONE_GROUPS_ENABLED on the pubkey joins the store id, so the slot guard cannot fire nostr-bbs-client-core/src/zone_crypto/mod.rs:216."]
    T5["INVARIANT: a deep-linked page reports not found only on a receipt - Lookup::decide nostr-bbs-client-core/src/utils/lookup.rs:104;<br/>for a gated zone only an EOSE the REQ ledger calls authenticated settles it nostr-bbs-client-core/src/utils/lookup.rs:63, ledger nostr-bbs-client-core/src/relay/receipt.rs:71;<br/>no receipt by the 15 s deadline is TimedOut, not NotFound nostr-bbs-client-core/src/utils/lookup.rs:38. Since kit #98 an encrypted zone also waits on<br/>the member's zone keys before NotFound nostr-bbs-client-core/src/utils/lookup.rs:137-154, and stalled keys read KeysTimedOut, not NotFound<br/>nostr-bbs-client-core/src/utils/lookup.rs:152 - O21 closed, NF-10.15."]
    T1 --> T2 --> T3
    T4 --> T5
```

## NF-10.17 Open — the room-dialect sequence this corpus still owes (ADR-2029)

```mermaid
flowchart LR
    ADR["ADR-2029 room profile: proposed, implementation none<br/>docs/adr/ADR-2029-room-profile-deployment-type.md:5-6"]
    DESIGN["Three design-level diagrams only - wire shape, who reads what, choosing<br/>docs/deployment-profiles.md:41 docs/deployment-profiles.md:69 docs/deployment-profiles.md:105<br/>not citation-verified, so NOT copied into this corpus"]
    CODE["Code today: the h-scoped group builders are deprecated with no caller,<br/>citing ADR-2029 nostr-bbs-core/src/groups.rs:124"]
    OWED["OPEN: when ADR-2029 is implemented, this VisionFlow area gains a room-dialect topic -<br/>kind 34550 definition publish, kind 9 post and q reply, edit by the Anagram convention,<br/>kind 7 and 5 with h and k, the relay's dialect-selected ban gate and trust counters,<br/>each cited to the lines that implement them"]
    ADR --> DESIGN --> OWED
    CODE -.-> OWED
```
