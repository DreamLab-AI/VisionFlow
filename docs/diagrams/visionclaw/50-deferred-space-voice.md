---
id: VC-50
title: Deferred space voice and the scope of its authority proof
area: visionclaw
governing:
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/docs/XR-client.md
adrs: [ADR-2157, ADR-2160]
sources:
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/docs/XR-client.md
  - ../project/xr-client/rust/src/webrtc_audio.rs
  - ../project/crates/visionclaw-domain/src/config/services.rs
  - ../project/src/services/audio_router.rs
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/4900ec60bc1ba9075343fe848c62e64434126c7e...955f9744d959)** Room sign-in binds server and room. Keep the hold-to-talk proposal separate from the confirmed task path in VC-35.16.

## For developers

ADR-2160 explicitly defers voice. The [audit](../../estate-review/2026-11-01-room-admission-and-voice.md) tests existing state code and identifies a missing dependency issuer in the proposed deadline argument; it does not run or activate a call.

## For the business

Voice configuration and position tracking are present. A membership-controlled spatial call still needs media integration and a revocation contract covering all reconnect credentials.

## VC-50.1 Current code stores voice state without the proposed call authority

```mermaid
flowchart TD
    CONFIG["LiveKit URL, API key and secret fields<br/>services.rs:159,162,165,168"]
    ROUTER["Audio router stores optional participant id<br/>audio_router.rs:39,160,420"]
    TRACKS["Voice core: track positions and mute flags<br/>webrtc_audio.rs:43,62,88,99"] --> SNAP["Return track snapshot<br/>webrtc_audio.rs:113,115"]
    LISTENER["Store listener transform<br/>webrtc_audio.rs:103,105"] --> READ["Return listener snapshot<br/>webrtc_audio.rs:120,123"]
    GAP["Documented media transport gap<br/>XR-client.md:1035-1038"]
```

**What it shows.** These are existing fields and state operations, not a connected media pipeline. **Why it is this way.** The native media transport remains unwired; passing state tests do not establish HRTF, microphone capture or a server token issuer.

## VC-50.2 The proposal makes room admission a prerequisite for application minting

```mermaid
flowchart TD
    AUTH["PROPOSED: verified identity and RoomAdmission<br/>IDENTITY-authority-chain.md:272,274"] --> BOUND["PROPOSED: bound registered rooms only<br/>IDENTITY-authority-chain.md:274"]
    BOUND --> MINT["PROPOSED: room-scoped grant, TTL at most 60 seconds<br/>IDENTITY-authority-chain.md:274"]
    MINT --> KEY["PROPOSED: per-SFU signing key custody<br/>IDENTITY-authority-chain.md:274"]
    REFRESH["PROPOSED: refuse removed members a refresh<br/>IDENTITY-authority-chain.md:274"] --> AUTH
```

**What it shows.** The intended application credential path is specified but absent from current source. **Why it is this way.** The authority document describes a proposal; the audit identifies an additional dependency refresh path that its system-wide argument must cover.

## VC-50.3 Proposed leave and removal paths have different deadlines

```mermaid
flowchart TD
    VOL["PROPOSED: voluntary leave<br/>IDENTITY-authority-chain.md:274"] --> GRACE["PROPOSED: 25-second grace<br/>IDENTITY-authority-chain.md:274"]
    KICK["PROPOSED: membership removal or staleness<br/>IDENTITY-authority-chain.md:272,274"] --> REMOVE["PROPOSED: RemoveParticipant<br/>IDENTITY-authority-chain.md:274"]
    GRACE --> REMOVE
    LOOP["PROPOSED: participant reconciler every 10 seconds<br/>IDENTITY-authority-chain.md:274"] --> REMOVE
    PART["PROPOSED: API unreachable beyond 90 seconds<br/>IDENTITY-authority-chain.md:274"] --> ALARM["PROPOSED: stop minting and alarm<br/>connected window remains unenforced<br/>IDENTITY-authority-chain.md:274"]
```

**What it shows.** The proposal distinguishes voluntary reconnect grace, removal and an API-partition exception. **Why it is this way.** Token expiry does not disconnect an active participant; the separate 150-second rejoin claim is undercut by the issuer gap documented in the audit and must not be read as a current guarantee.

**Debt (loose end):** `set_livekit_participant` (`audio_router.rs:421`) has no caller in `src/` or `crates/` at this stamp, so `livekit_participant_id` (`audio_router.rs:40`) is written nowhere else and read nowhere.
