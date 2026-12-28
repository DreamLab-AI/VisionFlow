---
id: VC-69
title: XR beat clocks, microphone analysis and memory effects
area: visionclaw
governing:
  - ../project/docs/XR-client.md
adrs: [ADR-2107, ADR-2133, ADR-2134, ADR-2135, ADR-2136]
sources:
  - ../project/xr-client/rust/src/beat.rs
  - ../project/xr-client/rust/src/semantic.rs
  - ../project/xr-client/rust/src/pulse.rs
  - ../project/xr-client/rust/src/binary_protocol.rs
  - ../project/xr-client/rust/src/render_store.rs
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/scripts/memory_cloud_layer.gd
  - ../project/xr-client/scripts/beat_pulse.gd
  - ../project/xr-client/scripts/memory_bursts.gd
  - ../project/src/handlers/socket_flow_handler/message_routing.rs
verified_commit: {visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201}
aliases:
  VC-38.14: VC-69.1
  VC-38.15: VC-69.2
  VC-38.16: VC-69.3
  VC-38.17: VC-69.4
  VC-38.18: VC-69.5
  VC-38.19: VC-69.6
---

## VC-69.1 Beat clock frames - ping, pong and the relayed clock

```mermaid
sequenceDiagram
    autonumber
    participant GS as _on_graph_text<br/>xr-client/scripts/graph_scene.gd:5933
    participant BG as BeatPulse script on_text<br/>xr-client/scripts/beat_pulse.gd:98
    participant BP as BeatPulse handle_text<br/>xr-client/rust/src/pulse.rs:65
    participant BS as BeatSync and ClockOffset<br/>xr-client/rust/src/beat.rs:397
    participant SV as server relay

    BG->>BP: make_ping every 2 s xr-client/scripts/beat_pulse.gd:33
    BP-->>BG: ping JSON stamped with local epoch ms xr-client/rust/src/beat.rs:265
    BG->>SV: send_text(ping) on the graph socket xr-client/rust/src/binary_protocol.rs:1576
    SV-->>GS: pong echoing the timestamp with serverTime
    GS->>BG: _beat.on_text(json, type) after the settings router xr-client/scripts/graph_scene.gd:5943
    BG->>BP: handle_text(json) for beatClock and pong only xr-client/scripts/beat_pulse.gd:102
    alt beatClock frame
        BP->>BS: parse_beat_clock_frame then on_remote(frame, now) xr-client/rust/src/beat.rs:236 xr-client/rust/src/beat.rs:433
        Note over BS: bpm 40 to 220, phaseAt at least 0, confidence 0 to 1, source off, file, tap or spotify, mic is refused<br/>xr-client/rust/src/beat.rs:245 xr-client/rust/src/beat.rs:33
        BS->>BS: first frame with serverTime and no offset calls seed_provisional, a one-way estimate kept OUT of the sample window, no rtt xr-client/rust/src/beat.rs:435, xr-client/rust/src/beat.rs:333
    else pong frame
        BP->>BS: parse_pong then offset.add_sample(sent, server, now), which also clears any provisional seed xr-client/rust/src/beat.rs:274 xr-client/rust/src/beat.rs:308
        Note over BS: rtt must be finite, non-negative and at most 2000 ms<br/>offset is the sample with the smallest rtt of the last 8, server minus the trip midpoint<br/>xr-client/rust/src/beat.rs:313 xr-client/rust/src/beat.rs:326
    end
    BP-->>BG: the frame type consumed, or an empty string so the scene routes it on
```

**What it shows.** Two text frames are consumed by the beat module and the rest fall through. The offset estimator is the NTP minimum-delay filter: the least-delayed of the last eight round trips alone sets the clock. **Why it is this way.** ADR-2134 relays the desktop explorer's beat clock to the same user's sessions at up to 4 Hz (src/handlers/socket_flow_handler/message_routing.rs:66); the headset keeps its own offset because its wall clock and the server's differ.

The provisional seed from the first relayed frame is a separate one-way offset, not a window sample: `seed_provisional` is refused once any round trip has landed, the first real pong discards it, and `rtt_ms` stays unset until then (xr-client/rust/src/beat.rs:333, xr-client/rust/src/beat.rs:348). Stored in the window with `rtt 0` it would have won the minimum-delay filter over every real ping for eight pongs, roughly sixteen seconds (VisionClaw `6ca5ff4b2`, estate register ER-26).

## VC-69.2 BeatSync arbitration - which clock drives the pulse

```mermaid
flowchart TB
    ST["active(local_ms) picks one clock and converts its phase to local time<br/>xr-client/rust/src/beat.rs:504"]
    M{"mic listening and locked?"}
    MIC["Mic clock, phase already local<br/>xr-client/rust/src/beat.rs:507"]
    T{"a tap clock exists and the last tap is not older than the last change of the relayed clock?"}
    TAP["Tap clock<br/>xr-client/rust/src/beat.rs:510"]
    R{"relayed clock fresh: source not off and received within 6500 ms?"}
    REM["Remote clock, phase minus the ping offset when one exists and phaseAt is positive<br/>xr-client/rust/src/beat.rs:498 xr-client/rust/src/beat.rs:368 xr-client/rust/src/beat.rs:517"]
    TL["last tap clock, even stale<br/>xr-client/rust/src/beat.rs:528"]
    NONE["None, OFF_BEAT, pulse 0"]
    ST --> M
    M -->|yes| MIC
    M -->|no| T
    T -->|yes| TAP
    T -->|no| R
    R -->|yes| REM
    R -->|no| TL
    TL -->|no tap clock| NONE
    OUT["beat_at evaluates the clock: pulse is exp of minus 6 times beat phase, bar pulse only on every fourth beat<br/>xr-client/rust/src/beat.rs:191 xr-client/rust/src/beat.rs:204"]
    MIC --> OUT
    TAP --> OUT
    REM --> OUT
    TL --> OUT
    RED["pulse_intensity is exactly 0 under reduced motion<br/>xr-client/rust/src/beat.rs:543"]
    OUT --> RED
```

**What it shows.** The precedence: mic, then tap, then the desktop's clock, then a stale tap clock, then nothing. A tap wins until the desktop's clock actually changes (a different source, a different bpm, or a phase shifted by more than half a millisecond); a heartbeat that repeats the same clock does not count as a change. **Why it is this way.** A listening mic that has locked is the strongest evidence of what the room is playing; a tap is a person's deliberate act; the desktop is the default. A relayed clock with source `off` is stored but never fresh.

**Invariant:** a tap sequence resets after 2 500 ms, keeps nine timestamps, yields no tempo under three taps, and clamps the reading to 40..220 bpm (xr-client/rust/src/beat.rs:74, xr-client/rust/src/beat.rs:75, xr-client/rust/src/beat.rs:76).

**Open:** on the first one or two taps ever, the tap clock falls back to the default 120 bpm at confidence 0 (xr-client/rust/src/beat.rs:466); after an earlier reading it keeps that bpm and confidence with the phase reset (xr-client/rust/src/beat.rs:471), and a tap clock keeps winning arbitration until the desktop's clock changes; nothing records whether that is intended.

## VC-69.3 Mic tempo state - off, listening, searching, locked

```mermaid
stateDiagram-v2
    [*] --> Off
    Off --> Listening: set_mic_enabled true
    Listening --> Searching: first tempo estimate lands
    Searching --> Locked: two consecutive estimates at confidence 0.6 or more within 2 bpm
    Locked --> Searching: no confirming estimate for 8 seconds
    Listening --> Off: set_mic_enabled false
    Searching --> Off: set_mic_enabled false
    Locked --> Off: set_mic_enabled false
    note right of Locked
        phase_at is window start plus offset plus latency, local epoch ms,
        latency_ms is never set outside beat.rs
    end note
```

**What it shows.** The four states the HUD can report for the opt-in mic; `Locked` needs two agreeing confident estimates and lapses eight seconds after the last confirmation. **Why it is this way.** A single confident estimate could be a coincidence in a noisy room, so the lock requires the previous estimate to agree (xr-client/rust/src/beat.rs:820, xr-client/rust/src/beat.rs:975).

## VC-69.4 Mic analysis path - window, worker thread, lock

```mermaid
sequenceDiagram
    autonumber
    participant GD as beat_pulse.gd _process<br/>xr-client/scripts/beat_pulse.gd:266
    participant BP as BeatPulse process<br/>xr-client/rust/src/pulse.rs:125
    participant MB as MicBeat<br/>xr-client/rust/src/beat.rs:854
    participant W as worker thread<br/>xr-client/rust/src/pulse.rs:137

    GD->>BP: push_mic_frames(stereo frames, mix_rate) xr-client/rust/src/pulse.rs:110
    BP->>MB: mono is half of left plus right, push(mono, rate, now) xr-client/rust/src/pulse.rs:117
    MB->>MB: box-decimate to about 11025 Hz, rolling window of 8 s, in memory only xr-client/rust/src/beat.rs:822 xr-client/rust/src/beat.rs:558
    GD->>BP: process() every frame xr-client/scripts/beat_pulse.gd:280
    BP->>BP: collect a finished analysis with try_recv, apply_estimate xr-client/rust/src/pulse.rs:128
    alt nothing pending and the window holds 4 s and 2 s have passed
        BP->>MB: take_snapshot xr-client/rust/src/beat.rs:957
        BP->>W: spawn, move the samples in xr-client/rust/src/pulse.rs:136
        W-->>BP: analyse_window result over mpsc, detached, a dropped receiver fails the send silently xr-client/rust/src/beat.rs:1033 xr-client/rust/src/pulse.rs:138
    end
    BP->>MB: lock(now), then sync.set_mic_clock xr-client/rust/src/pulse.rs:143
    Note over MB,W: onset envelope of 256-sample frames hopping 128, positive flux, local-mean removal<br/>then autocorrelation with a log-normal prior at 118 bpm, comb fit and phase refinement<br/>70 to 180 bpm xr-client/rust/src/beat.rs:573 xr-client/rust/src/beat.rs:665 xr-client/rust/src/beat.rs:795
```

**What it shows.** The privacy-relevant half of the beat (the state machine is VC-38.16). Samples live in one rolling window of at most eight seconds and one analysis snapshot; turning the mic off clears the window, the accumulator, the estimate and the lock at once (xr-client/rust/src/beat.rs:896), and drops the pending receiver (xr-client/rust/src/pulse.rs:104). **Why it is this way.** Mic samples exist only in memory and are never written or sent (`xr-client/rust/src/pulse.rs:12-13`); analysis runs off the main thread because the autocorrelation search is the one expensive step.

**Invariant:** `MicBeat::push` is a no-op when disabled, empty, or given a NaN or non-positive rate (xr-client/rust/src/beat.rs:921).

**Debt:** the worker is detached with no handle and no cancellation, so a disabled mic costs one finished analysis before its result is discarded (xr-client/rust/src/pulse.rs:142); `decimate` is public with only test callers while `push` re-implements it inline (xr-client/rust/src/beat.rs:800, xr-client/rust/src/beat.rs:933); `last_pong_ms` is written and never read (xr-client/rust/src/pulse.rs:74).
## VC-69.5 memory_flash - from a text frame to a burst on the right point

```mermaid
sequenceDiagram
    autonumber
    participant BG as BeatPulse script on_memory_flash<br/>xr-client/scripts/beat_pulse.gd:110
    participant FC as MemoryFlashCodec parse<br/>xr-client/rust/src/pulse.rs:213
    participant SM as semantic parse_memory_flash<br/>xr-client/rust/src/semantic.rs:358
    participant BC as BinaryProtocolClient<br/>xr-client/rust/src/binary_protocol.rs:1926
    participant CL as MemoryCloudLayer<br/>xr-client/scripts/memory_cloud_layer.gd:412
    participant MB as MemoryBursts<br/>xr-client/scripts/memory_bursts.gd:121

    BG->>FC: parse(json) xr-client/scripts/beat_pulse.gd:111
    FC->>SM: parse_memory_flash(text) xr-client/rust/src/pulse.rs:215
    Note over SM: type must be memory_flash, data is one event or an array<br/>a non-object event is dropped, an event with empty key and empty namespace is dropped<br/>a string over 512 bytes becomes empty, at most 64 events kept after filtering<br/>xr-client/rust/src/semantic.rs:371 xr-client/rust/src/semantic.rs:392 xr-client/rust/src/semantic.rs:345
    SM-->>FC: key, namespace, action, timestamp, optional agentId
    FC->>FC: profile by action, hue-shifted colour by namespace xr-client/rust/src/pulse.rs:216
    FC-->>BG: descriptors with key, namespace, action, color, max_scale, duration, implode, rings, agent_id xr-client/rust/src/pulse.rs:229
    BG->>BC: record_memory_flash(agent_id) for every descriptor, whether or not bursts draw, minus one pulls every agent xr-client/scripts/beat_pulse.gd:116
    alt bursts off
        BG-->>BG: return xr-client/scripts/beat_pulse.gd:119
    else cloud shown and loaded
        BG->>CL: resolve_flash(key, namespace) xr-client/scripts/beat_pulse.gd:135
        CL-->>BG: rows by key, else up to 3 of the namespace, else none, an unmatched flash draws nothing
        BG->>MB: spawn_rows(rows, descriptor), restyles existing sprites, no new geometry xr-client/scripts/memory_bursts.gd:121
    else no cloud on screen
        BG->>MB: spawn at ambient_position(key, namespace, centre), a stable stand-in point xr-client/scripts/memory_bursts.gd:207
    end
```

**What it shows.** One flash, end to end. The colour and size say which verb it was (store green and wide, delete red and imploding, search cyan with three rings); the position says which memory. **Why it is this way.** The tables are hand copies of the desktop's `semanticEncoding.ts`; three tests guard drift, one parsing the TypeScript source, one comparing a parity fixture and one parsing the beam shader's colour uniforms (xr-client/rust/src/semantic.rs:12).

**Invariant:** the agent drift credit is applied before the bursts-enabled check, so a muted burst layer still moves the agent toward the memory vertex of the separated layout (xr-client/scripts/beat_pulse.gd:113, ADR-2135).

**Drift:** the doc comment on `MemoryFlashCodec::parse` lists the descriptor as `{key, namespace, action, color, max_scale, duration, implode, rings}` (xr-client/rust/src/pulse.rs:216) while the code also sets `agent_id` (xr-client/rust/src/pulse.rs:234).

**Debt:** `MemoryFlash.timestamp` is parsed and carried but never read downstream (xr-client/rust/src/semantic.rs:333); the string cap measures bytes, so a long non-ASCII key is refused sooner than 512 characters (xr-client/rust/src/semantic.rs:343).

## VC-69.6 semantic encoding tables - burst profile, hue shift, beam shape

```mermaid
flowchart TB
    subgraph verbs["MEMORY_ACTIONS, case-insensitive, unknown or empty falls back to access"]
        V0["store 0x39ff14, scale 4.6, 1.6 s, expand, 2 rings"]
        V1["retrieve 0x4fc3f7, scale 3.4, 1.8 s, expand, 1 ring"]
        V2["search 0x00fff7, scale 5.8, 2.2 s, expand, 3 rings"]
        V3["list 0xffd54f, scale 3.0, 1.4 s, expand, 1 ring"]
        V4["delete 0xff4444, scale 4.0, 1.4 s, implode, 1 ring"]
        V5["access 0x9ad6ff, scale 3.2, 1.6 s, expand, 1 ring"]
    end
    SRC["profile table xr-client/rust/src/semantic.rs:42 lookup xr-client/rust/src/semantic.rs:91"]
    HUE["namespace hue shift: hash of the UTF-16 code units, h times 31 plus unit, wrapping u32<br/>norm is h mod 1000 over 1000, shift is between minus 0.06 and plus 0.06 turns, empty namespace 0<br/>xr-client/rust/src/semantic.rs:118 xr-client/rust/src/semantic.rs:121"]
    COL["semantic_burst_color: sRGB to linear to HSL, add the shift to hue, back<br/>a zero shift returns the base colour unchanged<br/>xr-client/rust/src/semantic.rs:218"]
    subgraph beams["agent action beams, wire action type 0 to 5"]
        B0["Query r 0.5 to 0.5, 8 segments"]
        B1["Update r 1.0 to 1.0, 10"]
        B2["Create r 1.8 to 0.4, 12"]
        B3["Delete r 0.3 to 1.6, 10"]
        B4["Link r 1.3 to 1.3, 12"]
        B5["Transform r 0.9 to 0.9, 16"]
    end
    BEAM["beam_custom_rgb: code is the action type or 6 for unknown, then the two radii<br/>INSTANCE_CUSTOM alpha stays the agent status so the stride stays 16<br/>xr-client/rust/src/semantic.rs:314 consumed xr-client/rust/src/render_store.rs:2242"]
    verbs --> SRC --> HUE --> COL
    beams --> BEAM
    N1["Unknown shape falls back to Query, unknown colour to white<br/>xr-client/rust/src/semantic.rs:300 xr-client/rust/src/semantic.rs:249"]
    BEAM --> N1
```

**What it shows.** Every burst constant, the beam radii and the beam colour order (blue, yellow, green, red, purple, cyan, then white for unknown, xr-client/rust/src/semantic.rs:245). The verb picks colour, size, duration, direction and ring count; the namespace nudges the hue by a deterministic amount so two namespaces doing the same verb are told apart without losing the verb's colour. **Why it is this way.** The hash is the desktop's `charCodeAt` hash, taken over UTF-16 code units so non-ASCII namespaces match the desktop bit for bit (xr-client/rust/src/semantic.rs:105).

**Debt:** `AGENT_ACTION_NAMES`, `agent_action_color` and `MEMORY_ACTIONS` outside the module have no callers; the GPU counterpart of the beam colours is the shader's uniforms, not Rust (xr-client/rust/src/semantic.rs:241, xr-client/rust/src/semantic.rs:304).
