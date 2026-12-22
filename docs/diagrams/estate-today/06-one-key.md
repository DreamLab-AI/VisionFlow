---
id: ET-06
title: One Nostr key across the forum, pods, Stratum, VisionClaw and the headset
area: estate-today
governing:
  - docs/protocol/identity-spine.md
adrs: [visionflow:ADR-2026]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip07.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/passkey.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/nip98.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/auth.rs
  - ../stratum/crates/stratum-web/src/nostr.rs
  - ../stratum/crates/stratum-node-core/src/request.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/nip98.rs
  - ../project/client/src/services/nostrAuthService.ts
  - ../project/client/src/services/passkeyService.ts
  - ../project/src/services/headset_signer.rs
  - ../project/src/utils/nip98.rs
verified_commit: {visionflow: 37c338a, visionclaw: 57e2960d6, nostr-rust-forum: 6ca6ce7b, stratum: e4a13e0, solid-pod-rs: 9c5391a}
---

A person holds one Nostr key, and each service recognises it by checking a signature. This is one key with a sign-in at each origin. It is not single sign-on: no service passes a session to another.

NIP-07 is a browser extension that signs without giving the page the key. NIP-46 is a signer on another device, reached through a relay. NIP-98 is a signed event that authorises one HTTP request.

## ET-06.1 Where the key is used today

```mermaid
flowchart LR
    subgraph HOLD["Where the person's key is held"]
        EXT["Browser extension<br/>NIP-07"]
        PK["Passkey<br/>derives a key in the page"]
        REM["Remote signer<br/>NIP-46"]
    end
    DEV["Headset device key<br/>never a person's key"]
    subgraph USE["Who recognises it"]
        FO["Forum client"]
        VW["VisionClaw web client"]
        SW["Stratum web page"]
        VS["VisionClaw server"]
    end
    subgraph CHECK["Who verifies the signature"]
        FA["Forum auth and pod workers"]
        SG["Stratum gate, then controller"]
        SP["solid-pod-rs server"]
    end
    EXT --> FO
    EXT --> VW
    EXT --> SW
    PK --> FO
    PK -->|"onboarding only, derives another key"| VW
    FO -->|"NIP-98 per request"| FA
    SW -->|"NIP-98 per request"| SG
    SG -->|"pod request, same header"| SP
    VW -->|"NIP-98"| VS
    DEV -->|"NIP-98 as the device"| VS
    VS -->|"asks for a signed decision"| REM
    REM -->|"signed kind 31403"| VS
    classDef review fill:#d9edf7,stroke:#31708f,color:#1b1b1b
    class REM,DEV review
```

The NIP-46 path (blue) is on VisionClaw's review branch. The server acts as the client of the person's signer, on the headset's behalf. The headset client has never been run with it.

| Element | Where | Symbol |
|---|---|---|
| Forum, extension | `nostr-rust-forum:crates/nostr-bbs-client-core/src/auth/nip07.rs` | `nostr` |
| Forum, passkey | `nostr-rust-forum:crates/nostr-bbs-client-core/src/auth/passkey.rs`, `nostr-rust-forum:crates/nostr-bbs-core/src/keys.rs` | `derive_from_prf` |
| Forum workers verify | `nostr-rust-forum:crates/nostr-bbs-auth-worker/src/auth.rs`, `nostr-rust-forum:crates/nostr-bbs-pod-worker/src/auth.rs` | `verify_nip98_replay` |
| Stratum page, extension | `stratum:crates/stratum-web/src/nostr.rs` | `provider` |
| Stratum gate and controller | `stratum:crates/stratum-gate/src/handler.rs`, `stratum:crates/stratum-node-core/src/request.rs` | `verify_without_body`, `verify_request` |
| Pod server verifies | `solid-pod-rs:crates/solid-pod-rs/src/auth/nip98.rs` | `Nip98Verified` |
| VisionClaw web, extension | `visionclaw:client/src/services/nostrAuthService.ts` | `signEvent` |
| VisionClaw web, passkey in onboarding | `visionclaw:client/src/services/passkeyService.ts`, `visionclaw:client/src/components/OnboardingWizard.tsx` | `deriveNostrKey` |
| VisionClaw server verifies | `visionclaw:src/utils/nip98.rs` | `validate_nip98_token` |
| Headset pairing and decision | `visionclaw:src/services/headset_signer.rs` | `PairingStore`, `confirm_and_build` |

## ET-06.2 Where one key does not yet reach

```mermaid
flowchart TB
    P["One passkey"] -->|"HKDF info podkey/nostr-secret/v1<br/>with a stored salt"| K1["Key A<br/>forum, and Podkey"]
    P -->|"HKDF info nostr-secp256k1-v1<br/>with a zero salt"| K2["Key B<br/>VisionClaw onboarding"]
    K1 -.->|"different keys, so<br/>two identities"| K2
    G1["Forum: no NIP-46 client<br/>the signer trait leaves room for one"]
    G2["Stratum page: extension only<br/>no passkey, no NIP-46"]
    G3["VisionClaw web: no NIP-46<br/>for its own sign-in"]
    G4["Agents: each has its own key<br/>none acts under a person's key"]
```

A person who uses an extension has one identity everywhere. A person who relies on a passkey does not, until VisionClaw adopts the forum's derivation.

| Element | Where | Symbol |
|---|---|---|
| Key A | `nostr-rust-forum:crates/nostr-bbs-core/src/keys.rs` | `podkey/nostr-secret/v1` |
| Key B | `visionclaw:client/src/services/passkeyService.ts` | `nostr-secp256k1-v1` |
| Forum signer trait | `nostr-rust-forum:crates/nostr-bbs-core/src/signer.rs` | `Signer` |
| Stratum page | `stratum:crates/stratum-web/src/nostr.rs` | `window.nostr` |
| VisionClaw web sign-in | `visionclaw:client/src/services/nostrAuthService.ts` | `window.nostr` |
| Agents refused as approvers by default | `visionclaw:src/services/signed_decision.rs` | `custodial_guard` |
