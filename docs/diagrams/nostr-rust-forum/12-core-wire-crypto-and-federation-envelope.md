---
id: NF-12
title: nostr-bbs-core wire and crypto primitives, and the nostr-bbs-mesh federation envelope
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: [ADR-2002, ADR-2003, ADR-2005, ADR-2017, ADR-2023, ADR-2025]
sources:
  - ../nostr-rust-forum/docs/archive/adr/ADR-100-key-lifecycle.md
  - ../nostr-rust-forum/scripts/identity-vector-parity.mjs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/event.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/signer.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/nip19.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/nip04.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/nip44.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/gift_wrap.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/did.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/deletion.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/groups.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/calendar.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/moderation_events.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/thread.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/wasm_bridge.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/feature_gate.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/boot_profile.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/identity_subkey_vectors.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/envelope.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/jcs.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/delegation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/config.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/transport.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/src/mock.rs
  - ../nostr-rust-forum/crates/nostr-bbs-mesh/tests/federation.rs
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/push.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/Cargo.toml
  - ../nostr-rust-forum/benchmarks/js-vs-wasm/bench.mjs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/mesh.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip42.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/relay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/replay.rs
  - ../nostr-rust-forum/docs/adr/ADR-2027-nip17-overlay-for-nostr-chat-interop.md
  - ../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/dm/requests.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

## NF-12.1 Module map — what the workers and clients all link

> **Superseded** by ET-13.1 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart LR
    subgraph wire["Wire primitives"]
        EV["event nostr-bbs-core/src/lib.rs:31"]
        SG["signer nostr-bbs-core/src/lib.rs:43"]
        TY["types nostr-bbs-core/src/lib.rs:45"]
        N19["nip19 bech32 nostr-bbs-core/src/lib.rs:37"]
    end
    subgraph crypto["Encryption and auth"]
        N04["nip04 nostr-bbs-core/src/lib.rs:36"]
        N44["nip44 nostr-bbs-core/src/lib.rs:38"]
        GW["gift_wrap NIP-59 nostr-bbs-core/src/lib.rs:32"]
        N98["nip98 HTTP auth nostr-bbs-core/src/lib.rs:39"]
        KY["keys nostr-bbs-core/src/lib.rs:34"]
        SEL["sealed zone-history migration ADR-2017 nostr-bbs-core/src/lib.rs:42 - see NF-12.12"]
    end
    subgraph domain["Domain kinds"]
        CAL["calendar NIP-52 nostr-bbs-core/src/lib.rs:29"]
        DEL["deletion NIP-09 nostr-bbs-core/src/lib.rs:30"]
        GRP["groups NIP-29 nostr-bbs-core/src/lib.rs:33"]
        MOD["moderation_events nostr-bbs-core/src/lib.rs:35"]
        THR["thread NIP-28 nostr-bbs-core/src/lib.rs:44"]
        GOV["governance nostr-bbs-core/src/lib.rs:54 - see NF-06"]
        ONT["ontology_governance ACSP profile nostr-bbs-core/src/lib.rs:40 - see NF-06"]
        KAN["kanban nostr-bbs-core/src/lib.rs:55"]
        PSH["push - Web Push preference wire types shared by relay and client, ADR-2023 nostr-bbs-core/src/lib.rs:41"]
    end
    subgraph glue["Runtime glue"]
        DID["did - behind the off-by-default did feature nostr-bbs-core/src/lib.rs:51 nostr-bbs-core/src/lib.rs:52"]
        COR["cors nostr-bbs-core/src/lib.rs:49"]
        FG["feature_gate nostr-bbs-core/src/lib.rs:53"]
        BP["boot_profile nostr-bbs-core/src/lib.rs:48"]
        D1H["d1_helpers nostr-bbs-core/src/lib.rs:50"]
        ASH["admin_shared nostr-bbs-core/src/lib.rs:47 - see NF-08.7"]
        WB["wasm_bridge - wasm32 only nostr-bbs-core/src/lib.rs:59"]
        PL["pod_layout - recorded WebID layout, did feature only nostr-bbs-core/src/lib.rs:57"]
        ZR["zone_rotation_sql - ADR-2040 rotation-debt pieces both workers share nostr-bbs-core/src/lib.rs:61"]
    end

    N1["INVARIANT ADR-2002: this layer is what the upstream nostr absorption would REPLACE. Nothing here has<br/>been deleted - the canary gates that, see NF-01.5"]
    N2["wasm_bridge is compiled ONLY for wasm32 nostr-bbs-core/src/lib.rs:58 and exports NIP-44, subkey<br/>derivation and Schnorr signing to JS - nostr-bbs-core/src/wasm_bridge.rs:20 wasm_bridge.rs:88<br/>wasm_bridge.rs:228. ANOMALY O10 re-verified: no production JS consumer - the only importer in this repo is<br/>the js-vs-wasm benchmark, through the @dreamlab/nostr-core-wasm package benchmarks/js-vs-wasm/bench.mjs:32-39"]
    N3["did wraps solid_pod_rs::did_nostr_types rather than re-encoding nostr-bbs-core/src/did.rs:27 and<br/>re-exports its full-key encoder did.rs:30 - EXTERNAL: the encoder of record is the solid-pod-rs<br/>area (SP-*), see NF-02.2 and ES-04"]
    N8["INVARIANT: the default build is MIT OR Apache-2.0 end to end; enabling the did feature pulls solid-pod-rs,<br/>which is AGPL-3.0-only, so a build with it on is AGPL as a whole nostr-bbs-core/Cargo.toml:6,<br/>nostr-bbs-core/Cargo.toml:23-28. The pod-worker enables it nostr-bbs-pod-worker/Cargo.toml:32"]
    N7["did:nostr parity model, did-nostr#145: decoding accepts both fe70102 and fe70103 Multikey<br/>prefixes and returns the same x-only key nostr-bbs-core/src/did.rs:109; read as a point a Multikey<br/>keeps its own parity did.rs:121, while a bare identifier denotes the even-y lift did.rs:74.<br/>Every forum route renders from the D1 identifier, so it only ever emits fe70102 did.rs:15"]
    N4["feature_gate is why the two workers cannot disagree on what DEVICE_KEYS_ENABLED means - each reads its<br/>OWN binding nostr-bbs-core/src/feature_gate.rs:42 but shares the PARSE rule<br/>nostr-bbs-core/src/feature_gate.rs:64, so ADR-2004's lockstep requirement holds by construction rather<br/>than by review - see NF-02.7 and NF-08.8"]
    N5["boot_profile's BOOTPROFILE_MODE nostr-bbs-core/src/boot_profile.rs:41 and is_pwa_boot<br/>nostr-bbs-core/src/boot_profile.rs:115 gate the BBS client's zone-bound one-shot PWA boot - see NF-31.1"]
    N6["nip19 is the only place bech32 npub nostr-bbs-core/src/nip19.rs:77, nsec nip19.rs:84, nprofile<br/>nip19.rs:178 and naddr nip19.rs:230 are encoded in production code - the shared client core's own raw bech32 encode calls sit<br/>under cfg(test) nostr-bbs-client-core/src/auth/mod.rs:1271; the recovery sheet's QR codes carry its output -<br/>see NF-05.8"]
```

## NF-12.2 Event identity and the signing path

```mermaid
sequenceDiagram
    autonumber
    participant A as Author
    participant U as UnsignedEvent<br/>nostr-bbs-core/src/event.rs:77
    participant ID as compute_event_id<br/>nostr-bbs-core/src/event.rs:93
    participant S as sign_event<br/>nostr-bbs-core/src/event.rs:137
    participant R as Relay
    participant V as verify_event_strict<br/>nostr-bbs-core/src/event.rs:220

    A->>U: kind, tags, content, created_at
    U->>ID: canonical serialisation
    ID->>ID: SHA-256 nostr-bbs-core/src/event.rs:103
    ID-->>S: 32-byte id
    S->>S: BIP-340 Schnorr sign nostr-bbs-core/src/event.rs:156
    S-->>R: NostrEvent nostr-bbs-core/src/event.rs:65
    R->>V: on admission
    V->>V: rebuild the id and compare, then Schnorr verify nostr-bbs-core/src/event.rs:225 nostr-bbs-core/src/event.rs:256

    Note over V: The single verification the WHOLE estate leans on - verify_event is a thin wrapper over it nostr-bbs-core/src/event.rs:212-213. The relay calls it before any side effect nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1166 (NF-03.4 step 4)
    Note over V: NIP-42 AUTH calls it nostr-bbs-relay-worker/src/relay_do/nip42.rs:208 (NF-03.2), and the shared client core re-runs it on every new inbound event rather than trusting the relay nostr-bbs-client-core/src/relay.rs:1809 (NF-05.5)
    Note over V: Since 9e3a175 the client keeps a per-session verified set, so an exact re-delivery<br/>of an event it already verified skips only the Schnorr check nostr-bbs-client-core/src/relay.rs:1807-1808.<br/>Any field that differs means a full verify
    Note over V: Since 7df61ae an AUTH whose relay tag cannot be checked,<br/>because neither RELAY_URL nor RELAY_URL_ALIASES is set,<br/>is REFUSED, never skipped nostr-bbs-relay-worker/src/relay_do/nip42.rs:226-228.<br/>RESOLVED at 4a73a7a: the evaluate_auth_event doc comment now<br/>says the caller builds the set from those vars only, never<br/>from the request host nostr-bbs-relay-worker/src/relay_do/nip42.rs:190-193
    Note over S: sign_event_deterministic nostr-bbs-core/src/event.rs:175 exists for test vectors
    Note over S: sign_event_upstream nostr-bbs-core/src/event.rs:334 is the absorption seam onto the upstream nostr crate
    Note over U: The Signer trait nostr-bbs-core/src/signer.rs:78 lets a NIP-07 extension, a passkey key or a pasted nsec share one call site - see NF-05.4
```

## NF-12.3 The two key derivations, side by side

> **Superseded** by ET-13.3 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:198
    P1["PRF root: HKDF Extract with client salt"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:202
    P2["Expand Podkey info plus counter<br/>try 0 through 255 for a valid scalar"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:254
    S1["Purpose child: HMAC-SHA256<br/>key = root bytes, message = exact UTF-8 tag"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:263
    S2["Validate raw child bytes as a scalar<br/>reject invalid output; no reduction or retry"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/tests/identity_subkey_vectors.rs:151
    V["Shared vectors test compatibility<br/>for fixed valid roots and exact tags"]
    %% Source: ../nostr-rust-forum/scripts/identity-vector-parity.mjs:205
    J["JS runner mirrors the expression<br/>source substring check is not consumer execution"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:241
    R["Root possession recovers each known-tag child"]
    %% Source: ../nostr-rust-forum/docs/archive/adr/ADR-100-key-lifecycle.md:78
    C["Child-only and root exposure are separate cases<br/>tag changes do not revoke old authority"]
    P1 --> P2
    S1 --> S2 --> V
    J --> V
    S1 --> R
    R -. lifecycle policy .-> C
```

**Drift:** `derive_subkey`'s doc comment says the HMAC output is "validated/reduced" into a scalar (`../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:223`, again at `../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:262`), but `SecretKey::from_bytes` only validates and rejects (`../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs:51`). The panel draws the code: no reduction and no retry.

## NF-12.4 NIP-59 gift wrap — three layers, and what each hides

```mermaid
sequenceDiagram
    autonumber
    participant SD as Sender
    participant RU as rumor kind 14<br/>nostr-bbs-core/src/gift_wrap.rs:316
    participant SE as seal kind 13<br/>nostr-bbs-core/src/gift_wrap.rs:373
    participant WR as wrap kind 1059<br/>nostr-bbs-core/src/gift_wrap.rs:424
    participant RC as Recipient

    SD->>RU: create_rumor - UNSIGNED, carries the recipient p tag gift_wrap.rs:335
    RU->>SE: seal_rumor - signed by the sender's REAL key, NIP-44 encrypted
    SE->>WR: wrap_seal - a fresh THROWAWAY keypair gift_wrap.rs:426
    WR->>WR: NIP-44 encrypt the seal JSON, throwaway sk to recipient pk gift_wrap.rs:445
    WR->>WR: outer p tag names the recipient gift_wrap.rs:453
    WR-->>RC: kind 1059
    RC->>RC: unwrap_gift gift_wrap.rs:526
    RC->>RC: verify the OUTER wrap's own id and signature BEFORE any decrypt, ADR-2025 gift_wrap.rs:564
    RC->>RC: verify the SEAL's Schnorr signature before trusting seal.pubkey gift_wrap.rs:587
    RC->>RC: rumor.pubkey MUST equal the verified seal.pubkey gift_wrap.rs:609
    RC->>RC: rumor kind must be a NIP-17 RumorKind - 14 chat, 7 reaction, 5 deletion or 15 file, since 75e48b4 gift_wrap.rs:531 gift_wrap.rs:599

    Note over RC: INVARIANT every parse and decrypt error is a fixed string, never serde text,<br/>because serde quotes the offending value and that would copy decrypted bytes<br/>into a log line gift_wrap.rs:288-289. Kind numbers and the two pubkeys still<br/>appear in InvalidKind and AuthorMismatch gift_wrap.rs:54 gift_wrap.rs:90.<br/>A signed rumor is tolerated rather than refused, since wraps from foreign<br/>clients are already stored, and the author binding above is what protects<br/>the recipient gift_wrap.rs:303
    Note over WR: The ephemeral author is why relay admission cannot key on the author - it keys on the outer p tag instead, see NF-03.5, and delivery keys on the AUTHENTICATED session, see NF-11.5
    Note over RC: INVARIANT author binding: the rumor's claimed author must match the signature-verified seal author gift_wrap.rs:606-609 - without this check a seal could carry any rumor
    Note over RU: create_rumor still mints kind 14 only. A caller-built<br/>rumor of another kind goes through gift_wrap_rumor_with_signer,<br/>which refuses a rumor whose pubkey is not the signer's<br/>gift_wrap.rs:831 gift_wrap.rs:838. An exact-kind unwrap remains<br/>for callers that need one gift_wrap.rs:537 - the mesh uses it, see NF-12.8
    Note over SE: Kind constants: seal 13 gift_wrap.rs:31, wrap 1059 gift_wrap.rs:34. NIP-44 wire format is version || nonce 32 || ciphertext || mac 32 nostr-bbs-core/src/nip44.rs:11
    Note over WR: INVARIANT the wrap timestamp is backdated PAST ONLY,<br/>never the future gift_wrap.rs:260. The wrap created_at is<br/>the only timestamp a relay can see, and relays refuse events<br/>dated ahead, so the old symmetric jitter silently dropped<br/>about half of all outbound DMs at admission gift_wrap.rs:250
    Note over WR: The throwaway secret is held in Zeroizing so it scrubs<br/>on drop and on every early return gift_wrap.rs:434. The previous<br/>copy-then-zeroize left the original binding live, so that<br/>defence-in-depth scrub was a no-op
```

**Debt:** the seal's plaintext is not reproducible across builds. `rumor_json_with_id` turns the rumor into a JSON value, inserts `id` and serialises it, so where `id` lands depends on whether serde_json's `preserve_order` feature is unified into the build (`../nostr-rust-forum/crates/nostr-bbs-core/src/gift_wrap.rs:342-356`). Receivers parse the JSON, so interop holds; the agent-intent path fixed the same class of fault (NF-06).

**Open:** ADR-2027 (NIP-17 overlay for nostr.chat interop) is accepted, partial and inactive, and ADR-2028 (NIP-171 key plane for zones, superseding ADR-2026) is proposed, partial and inactive, so none of that DM or zone-key routing is drawn as live here (`../nostr-rust-forum/docs/adr/ADR-2027-nip17-overlay-for-nostr-chat-interop.md:5-7`, `../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:5-7`). The core primitives the overlay needs (NIP-17 rumor kinds and caller-built rumors, NF-12.4) are present at the beta.20 release commit d423833 whether or not the overlay is switched on; the crates.io artefact was not inspected.

**Resolved (ADR records, 4a73a7a):** both records now describe what is on main, built and off. ADR-2027's 2026-11-22 note withdraws the earlier "not built" note and names the Phase 3 overlay modules behind `RECIPIENT_KEYS_ENABLED` (`../nostr-rust-forum/docs/adr/ADR-2027-nip17-overlay-for-nostr-chat-interop.md:33-40`, `../nostr-rust-forum/crates/nostr-bbs-client-core/src/dm/requests.rs:1`, which ADR-2036 moved out of the forum client while the record still names the old path at `../nostr-rust-forum/docs/adr/ADR-2027-nip17-overlay-for-nostr-chat-interop.md:37`); ADR-2028 moves to implementation partial (`../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:6`), with steps 1 to 3 behind `ZONE_GROUPS_ENABLED` and the owner-only epoch binding of step 4 not landed (`../nostr-rust-forum/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md:36-45`, `../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/zone_groups.rs:1-4`).

## NF-12.5 NIP-98 — the ten checks every authenticated REST call passes

```mermaid
flowchart TB
    T["verify_token_full<br/>nostr-bbs-core/src/nip98.rs:417"]
    C1["Authorization must start with the Nostr prefix<br/>nostr-bbs-core/src/nip98.rs:427 constant nip98.rs:77"]
    C2["token and decoded JSON both capped at 64 KiB<br/>nostr-bbs-core/src/nip98.rs:432 nip98.rs:438 constant nip98.rs:74"]
    C3["kind must be 27235<br/>nostr-bbs-core/src/nip98.rs:444 constant nip98.rs:62"]
    C4["pubkey must be 64 LOWER-case hex nostr-bbs-core/src/nip98.rs:453<br/>then created_at within the tolerance window<br/>nostr-bbs-core/src/nip98.rs:458, default 60 s nip98.rs:65"]
    C5["Schnorr signature and id integrity<br/>nostr-bbs-core/src/nip98.rs:467"]
    C6["u tag present and EXACTLY equal to the expected URL<br/>nostr-bbs-core/src/nip98.rs:472 nip98.rs:473"]
    C7["method tag present, compared case-insensitively<br/>nostr-bbs-core/src/nip98.rs:482 nip98.rs:483"]
    C8["payload tag REQUIRED when a body is present<br/>nostr-bbs-core/src/nip98.rs:496"]
    C9["payload hash must equal SHA-256 of the body<br/>nostr-bbs-core/src/nip98.rs:498"]

    T --> C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7 --> C8 --> C9

    N1["INVARIANT: the URL and method are bound into the SIGNATURE, so a token minted for one endpoint cannot<br/>be replayed against another. The payload hash extends that binding to the body."]
    N2["Replay is a SEPARATE concern layered on top: REPLAY_CACHE_TTL_SECS is twice the tolerance, a safe<br/>upper bound for cache entries nostr-bbs-core/src/nip98.rs:71. The single-use INSERT OR IGNORE lives in<br/>nostr-bbs-rate-limit - see NF-02.5 and NF-07.8"]
    N3["The ten checks live once, in verify_token_full: verify_nip98 nostr-bbs-core/src/nip98.rs:314 and the<br/>replay path nostr-bbs-core/src/nip98.rs:580 both call it. Workers enter through<br/>nostr_bbs_rate_limit::verify_nip98, which delegates to that replay path nostr-bbs-rate-limit/src/replay.rs:165. EXTERNAL: agentbox terminates NIP-98 at its own proxy with an independent<br/>single-use cache - see AB-10"]
    N4["INVARIANT one key, one spelling: NIP-01 allows only lower-case hex, and every consumer compares<br/>verified pubkeys as strings, so an upper-case spelling of a real, correctly signed key is refused rather<br/>than becoming a second identity nostr-bbs-core/src/nip98.rs:448-454. The same rule is exported as<br/>is_canonical_pubkey for callers that take a key from a path or body nostr-bbs-core/src/nip98.rs:608"]
```

## NF-12.6 Domain kinds this crate owns

```mermaid
classDiagram
    class Moderation {
        BAN 30910 : moderation_events.rs:27
        MUTE 30911 : moderation_events.rs:31
        WARNING 30912 : moderation_events.rs:36
        REPORT 30913 : moderation_events.rs:39
        MODERATION_ACTION 30914 : moderation_events.rs:42
        REPORT_NIP56 1984 : moderation_events.rs:53
        ADMIN_ONLY_MOD_KINDS : moderation_events.rs:67
        enforcement : moderation_events.rs:261
    }
    class Calendar {
        DATE_EVENT 31922 : calendar.rs:34
        EVENT 31923 : calendar.rs:36
        RSVP 31925 : calendar.rs:38
        create_calendar_event : calendar.rs:207
        create_rsvp : calendar.rs:390
    }
    class Groups {
        GROUP_METADATA 39000 : groups.rs:30
        GROUP_ADMINS 39001 : groups.rs:31
        GROUP_MEMBERS 39002 : groups.rs:32
        build_group_metadata : groups.rs:262
    }
    class Deletion {
        KIND_DELETION 5 : deletion.rs:13
        create_deletion_event : deletion.rs:48
        target ids must be 64-hex : deletion.rs:59
    }
    class Thread {
        MAX_PARENT_HOPS 64 : thread.rs:40
        reply_parent NIP-10 : thread.rs:82
        group_threads : thread.rs:171
    }

    note for Moderation "REPORT is DELIBERATELY absent from<br/>ADMIN_ONLY_MOD_KINDS - members may report,<br/>only admins may act moderation_events.rs:67.<br/>The relay ban gate is the enforcement twin,<br/>see NF-03.6"
    note for Groups "The relay requires h on admin-submitted 39000-39002.<br/>The legacy metadata builder emits h, the newer builder d.<br/>Every group builder is now deprecated as having no caller,<br/>the room dialect being a-scoped groups.rs:261.<br/>See the current NF-13 audit and anomaly O2,<br/>see NF-03.4 and NF-10.3"
    note for Thread "MAX_PARENT_HOPS caps the reply walk so a<br/>malicious cycle cannot hang the client thread.rs:40"
```

## NF-12.7 The IS-Envelope — a published cross-repo wire contract

```mermaid
classDiagram
    class Envelope {
        from : canonical did:nostr hex, REQUIRED even under delegation — envelope.rs:168
        to : canonical did:nostr hex, REQUIRED — envelope.rs:166
        kind : EnvelopeKind — envelope.rs:85
        body : Value
        new : envelope.rs:201
        to_jcs_string : envelope.rs:352
    }
    class EnvelopeKind {
        Chat maps to Create
        ToolInvoke maps to Offer
        ToolResult maps to Add
        KnowledgeLink maps to Announce
        Moderation maps to Block
        MeshPing maps to View
    }
    class Delegation {
        DelegationToken : delegation.rs:49
        Conditions : delegation.rs:197
    }
    Envelope --> EnvelopeKind
    Envelope --> Delegation

    note for EnvelopeKind "Each kind declares the ActivityStreams 2.0 outer activity it maps to at the LDN boundary — the mapping table is at nostr-bbs-mesh/src/envelope.rs:101-110, kinds enumerated from envelope.rs:85"
    note for Envelope "Structural validation checks required fields, DID canonicality and the chain nostr-bbs-mesh/src/envelope.rs:259; a DID must be canonical did:nostr with 64 lowercase hex nostr-bbs-mesh/src/envelope.rs:467, normalised by nostr-bbs-mesh/src/envelope.rs:462"
    note for Delegation "EXTERNAL: this is a PUBLISHED contract other repos must match byte-for-byte, even though no transport ships here - see NF-12.8 and AB-13"
```

## NF-12.8 Why JCS — and why federation is still not wired

```mermaid
flowchart TB
    JCS["jcs::canonicalize - RFC 8785 subset<br/>nostr-bbs-mesh/src/jcs.rs:55"]
    WHY["Every envelope is JCS-serialised BEFORE becoming the content of a kind-14 rumor<br/>nostr-bbs-mesh/src/jcs.rs:4-6"]
    ID["so the outer kind-1059 event id - SHA-256 over canonical event JSON - is STABLE<br/>across independent encoders nostr-bbs-mesh/src/jcs.rs:6-7"]
    DEDUP["Two encoders producing semantically identical envelopes MUST emit byte-identical content,<br/>or the dedup primitive breaks nostr-bbs-mesh/src/jcs.rs:7-8"]
    HONEST["Declared a FAITHFUL SUBSET of RFC 8785, not the whole specification<br/>nostr-bbs-mesh/src/jcs.rs:11-12"]
    TRANS["MeshSocket nostr-bbs-mesh/src/transport.rs:238 | MeshTransport nostr-bbs-mesh/src/transport.rs:251<br/>RelayTransport generic over any socket nostr-bbs-mesh/src/transport.rs:325"]
    ONLY["The ONLY MeshSocket implementation in the tree is the in-memory MockSocket<br/>nostr-bbs-mesh/src/mock.rs:249, public on purpose for loopback tests, not cfg-gated nostr-bbs-mesh/src/mock.rs:11"]
    TEST["End-to-end federation tests DO exercise the full crypto stack<br/>nostr-bbs-mesh/tests/federation.rs:1"]
    CFG["MeshConfig nostr-bbs-mesh/src/config.rs:53 | MeshMode nostr-bbs-mesh/src/config.rs:98<br/>mesh_anchor_tags nostr-bbs-mesh/src/lib.rs:69"]

    JCS --> WHY --> ID --> DEDUP
    JCS --> HONEST
    TRANS --> ONLY --> TEST
    CFG --> TRANS

    N1["This is the crate's real value today: the envelope, its DID canonicality rules and its JCS encoding are<br/>a CONTRACT another repo can implement against, independent of whether this repo ships a transport."]
    N2["The transport half is genuinely absent - see NF-03.13 and NF-09.8. The relay declares the dependency<br/>nostr-bbs-relay-worker/Cargo.toml:27 but its own wiring is allow(dead_code) nostr-bbs-relay-worker/src/mesh.rs:48."]
    N3["EXTERNAL: agentbox speaks the same gift-wrap envelope shape on its own relay - see AB-13 and ES-03"]
    N4["The mesh unwraps an incoming envelope with the EXACT kind-14 unwrap, because the generic unwrap now<br/>also admits reaction, deletion and file rumors nostr-bbs-mesh/src/transport.rs:474-476"]
    N5["Kind 30033 is one constant with two meanings, the service list and the mesh-anchor broadcast,<br/>told apart by their tags nostr-bbs-mesh/src/envelope.rs:75-78"]
```

## NF-12.10 The second gift wrap — why the sender keeps a copy

```mermaid
sequenceDiagram
    autonumber
    participant SD as gift_wrap_pair_with_signer<br/>nostr-bbs-core/src/gift_wrap.rs:769
    participant RU as create_rumor<br/>nostr-bbs-core/src/gift_wrap.rs:316
    participant SR as seal_rumor_with_signer<br/>nostr-bbs-core/src/gift_wrap.rs:680
    participant WS as wrap_seal<br/>nostr-bbs-core/src/gift_wrap.rs:424
    participant RL as relay

    SD->>RU: ONE rumor, shared by both seals gift_wrap.rs:779
    SD->>SR: seal encrypted to the recipient gift_wrap.rs:782
    SR->>WS: wrap it under a fresh throwaway key gift_wrap.rs:783
    SD->>SR: seal encrypted to the SENDER's own pubkey gift_wrap.rs:789
    SR->>WS: wrap that one under a different throwaway key gift_wrap.rs:790
    SD-->>RL: publish BOTH kind 1059 events gift_wrap.rs:760

    Note over SD: With one wrap everything you send is write-only - encrypted to the recipient, authored by a throwaway key, p-tagged to the recipient alone, so neither an authors nor a p filter ever finds it gift_wrap.rs:743-745
    Note over SD: INVARIANT one rumor, two seals - calling the single-wrap path twice would mint two rumors with two created_at values and the sender's copy would drift from the recipient's gift_wrap.rs:766-768
    Note over RL: The two wraps are independent events with distinct ids and distinct throwaway authors, by design, so an observer cannot link them to each other or to the sender gift_wrap.rs:760-762
```

## NF-12.11 Sealed originals — zone-history migration envelope (ADR-2017)

> **Superseded** by NF-12.12 at 9b551c1 (frozen at de31aaa).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:312
    O["Signed plaintext original<br/>kind 42, valid signature, no zk and a channel"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:462
    E["Encrypt full original JSON with NIP-44<br/>outer author is the migrator"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:483
    M["Public outer tags: channel, zone key and original ID<br/>time retained; old IDs permit correlation"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1470
    R["Relay: admin and encrypted-zone gates<br/>ciphertext shape check"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1793
    T["Past-only timestamp exemption<br/>future bound still applies"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:375
    D["Reader: version 1 and strict inner JSON<br/>decrypt with zone secret and outer author key"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:393
    C["Six checks: kind, signature, marker ID,<br/>no inner zk, matching channel and timestamp"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:416
    I["Return original signed event<br/>any failed check refuses restoration"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:71
    B["Caller must verify outer signature<br/>and bind the chosen key to zk"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:564
    G["Migrator verifies outer signature<br/>key-tag binding gap remains: NF-26.2"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:224
    A["Before sealing, since 7df61ae: the zone's current key must be the highest epoch<br/>and the single key its live encrypted posts name, else nothing is sealed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:604-609
    AG["DEBT: a zone with no live encrypted post is refused, which also blocks<br/>the first encryption of an all-plaintext zone - a follow-up flag is proposed"]
    A --> E
    A -.-> AG
    O --> E --> M --> R --> T --> D --> C --> I
    B --> G
    B -. caller duty .-> D
```

The [1 November audit](../../estate-review/2026-11-01-forum-spaces-and-replication.md) verifies both metadata signatures and their incompatible address tags. Builders are not evidence of the proposed group engine or membership authority.

The [sealed-history audit](../../estate-review/2026-11-01-forum-sealed-history.md) reassesses NF-12.11 only in this topic. NF-26 records migration, reader-parity and purge-completion gaps.

## NF-12.12 Sealed originals — envelope, topic tags and the seven open checks (ADR-2017)

> **Superseded** by ET-13.1 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:464
    O["Signed plaintext original<br/>kind 42, valid signature, no zk and a channel"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:504-505
    E["Encrypt full original JSON with NIP-44<br/>outer author is the migrator"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:424
    K["Bulk path: OriginalSealer derives the conversation key once<br/>same checks and tags, fresh nonce per envelope"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:510
    M["Public outer tags: channel, zk and the sealed original ID<br/>plus a reply's topic root, or the topic marker on a root"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1532
    RS["Relay: a sealed tag only on kind 42, never a topic marker<br/>beside a reply tag"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:1614
    R["Relay: admin and encrypted-zone gates<br/>ciphertext shape check"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2174
    T["Past-only timestamp exemption<br/>future bound still applies"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:625
    D["Reader: version 1 and strict inner JSON<br/>zone secret, or a conversation key bound to the outer author"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:644-664
    C["Six checks: kind, signature, marker ID,<br/>no inner zk, matching channel and timestamp"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:668-690
    C7["Check 7: exact outer tag shape, the topic tag equals the inner reply root,<br/>a topic marker only on a root-shaped inner event"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:691
    I["Return original signed event<br/>any failed check refuses restoration"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:81-86
    B["Caller must verify outer signature<br/>and bind the chosen key to zk"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:736
    G["Migrator verifies outer signature<br/>key-tag binding gap remains: NF-26.2"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:787
    A["Before sealing: the zone's current key must be the highest epoch<br/>and the single key its live encrypted posts name, else nothing is sealed"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:283
    U["Opt-in first encryption of an all-plaintext zone: authenticated session,<br/>expected key named, a grant from another admin, no other event in the zone"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:957
    UP["Purge stays refused until a member, not the sealer,<br/>posts encrypted at the sealed epoch and key"]
    A --> E
    A -. refused .-> U --> E
    U -.-> UP
    O --> E --> M --> RS --> R --> T --> D --> C --> C7 --> I
    K --> M
    B --> G
    B -. caller duty .-> D
```

NF-12.11's debt is closed: `--allow-unanchored-first-encryption` admits the first encryption only under the conditions of `first_encryption_refusal` (`../nostr-rust-forum/crates/nostr-bbs-zone-migrate/src/engine.rs:850-867`). **Drift:** the format now runs seven open checks, but the module doc still lists six (`../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:41-49`) and `open_sealed` promises "all six checks" (`../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:531`); check 7 is in the code (`../nostr-rust-forum/crates/nostr-bbs-core/src/sealed.rs:668`).

**Tension:** this project-specific envelope is public API of the published `nostr-bbs-core` crate, declared at `../nostr-rust-forum/crates/nostr-bbs-core/src/lib.rs:42` and re-exported at `../nostr-rust-forum/crates/nostr-bbs-core/src/lib.rs:146-148`, at version 1.0.0-beta.23 (`../nostr-rust-forum/crates/nostr-bbs-core/Cargo.toml:3`). It builds on the upstream NIP-44, so no primitive is hand-rolled; the December 2026 audit recommends moving it to a private crate.
