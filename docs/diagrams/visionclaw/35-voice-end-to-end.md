---
id: VC-35
title: Speech socket, recognition, listener isolation and confirmed tasks
area: visionclaw
aliases:
  VC-35.12: VC-35.15
  VC-05.16: VC-35.4
  VC-35.14: VC-35.4
  VC-35.13: VC-35.9
governing:
  - ../project/docs/adr/ADR-2238-retired-code-is-deleted-and-indexed-by-commit.md
adrs: [ADR-2075, ADR-2238, ADR-2247]
sources:
  - ../project/src/api_routes.rs
  - ../project/src/handlers/speech_socket_handler.rs
  - ../project/src/services/speech_service.rs
  - ../project/src/services/speech_recogniser.rs
  - ../project/src/services/spoken_reply.rs
  - ../project/src/services/voice_authority.rs
  - ../project/src/services/voice_task.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/voice_interface_actor.rs
  - ../project/scripts/launch.sh
  - ../project/voice-stack/README.md
verified_commit: {visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201}
---

## For developers

Trace a signed session from admission to one of two recognition paths. The task gate consumes a separate signed confirmation.

## For the business

A recording can produce text. Giving an agent work requires a separate approval. Engine selection alone gives no evidence that a provider is available.

## VC-35.4 Socket admission, identity scope and liveness
```mermaid
flowchart TB
    GET["GET /ws/speech • api_routes.rs:74-75"] --> A{"ws_upgrade::admit<br/>speech_socket_handler.rs:1614-1635"}
    A -->|refused| R["Return refusal before upgrade"]
    A -->|accepted| S["SpeechSocket stores standing and request URL<br/>5 s heartbeat, stop after more than 10 s idle<br/>speech_socket_handler.rs:35-39 and speech_socket_handler.rs:1298-1305"]
    S -->|unsigned| C{"Signed in within 10 s?<br/>speech_socket_handler.rs:1356-1363"}
    C -->|no| X["Close"]
    C -->|challenge answer| B["Only utterance status, start, end, cancel and speak, speak_stop<br/>speech_socket_handler.rs:65-72 and speech_socket_handler.rs:194-196"]
    S -->|signed| F["Subscribe once to audio and transcript broadcasts<br/>speech_socket_handler.rs:392-404"]
    F --> USER["Forward only matching pubkey, exclude challenge sessions<br/>speech_socket_handler.rs:436-439 and speech_socket_handler.rs:1391-1411"]
    F --> LIMIT
    B --> LIMIT["WriteGraph checked again per frame, current role<br/>1 MiB frame, 200 frames and 4 MiB per 10 s window<br/>speech_socket_handler.rs:42-51 and speech_socket_handler.rs:200-204<br/>speech_socket_handler.rs:230-236"]
```

## VC-35.6 Held utterance versus uploaded recording
```mermaid
flowchart TB
    A["Socket audio"] --> H["Held PCM • 24 kHz mono signed 16-bit little endian<br/>12 s maximum, 576000 bytes<br/>speech_recogniser.rs:32-36 and speech_recogniser.rs:216-220"]
    H --> END{"End ID matches open utterance?<br/>speech_socket_handler.rs:546-565"}
    END -->|no| IGN["Ignore late end"]
    END -->|yes| REC["Cancel deadline, tell socket recognising<br/>recogniser.words then drop permit<br/>speech_socket_handler.rs:569-588"]
    REC --> ONLY["heard with text or refusal to requesting socket only<br/>No transcript broadcast • speech_service.rs:612-614"]
    A --> U["Uploaded recording • queue per pubkey off command loop<br/>4 pending limit, excess dropped with notice<br/>speech_service.rs:55 and speech_service.rs:477-508"]
    U --> P{"Whisper configuration or OpenAI key?<br/>speech_service.rs:576-588"}
    P -->|missing or upload error| N["Notice to caller"]
    P -->|empty words| D["Stop"]
    P -->|words| T["Publish spoken line with caller<br/>speech_service.rs:589-596"]
    T -->|Whisper command only| V["Parse VoiceCommand, execute with caller, emit response notice<br/>speech_service.rs:599-608 and speech_service.rs:873-885"]
    T --> ACT["Transcript consumers • VC-35.10"]
```

## VC-35.9 Speech output, cancellation and backpressure
```mermaid
flowchart TB
    T["TextToSpeech • PocketTts default<br/>speech_service.rs:133"] --> M["Map listener to Playback, prune finished tasks<br/>replace prior entry for this listener<br/>speech_service.rs:344-359 and speech_service.rs:402"]
    M --> P["HTTP response must succeed and carry raw sound<br/>speech_service.rs:522-550"]
    P --> F["Socket filters listener before binary delivery<br/>speech_socket_handler.rs:1391-1398"]
    C["cancel_tts • speech_socket_handler.rs:912-918"] --> STOP["StopSpeech removes one listener, Close drains all<br/>speech_service.rs:323-332"]
    STOP -.-> M
    S["Socket-local speak • speech_socket_handler.rs:602-632"] --> B["At most 600 characters, 90 s audio, 120 s deadline<br/>200 ms pieces, preserve whole samples<br/>spoken_reply.rs:21-25 and spoken_reply.rs:127-163"]
    B --> W["Wait for client capacity, account for pong receipts<br/>speech_socket_handler.rs:258-280 and speech_socket_handler.rs:1511"]
    S -->|speak_stop| X["Stop this socket's reply<br/>speech_socket_handler.rs:657-661"]
```

## VC-35.10 What transcript listeners may do
```mermaid
flowchart TB
    L["Transcript carries speaker and text"] --> I["VoiceInterfaceActor subscribes, skips lagged items<br/>voice_interface_actor.rs:127-142"]
    I --> P{"Interface intent?<br/>voice_interface_actor.rs:152-160"}
    P -->|yes| S["Check ChangeSettings, speak refusal to speaker<br/>No settings write in this handler"]
    L --> E["ElevationActor • elevation_actor.rs:1471-1480"]
    E -->|ambient mentions| A["Require RankElevation before harvesting concept labels<br/>record excerpt and time for next proposal cycle<br/>elevation_actor.rs:1580-1588 and elevation_actor.rs:1703"]
    S -.-> G
    A -.-> G["Voice authority maps actions to equivalent HTTP requests<br/>No route → NotOffered, unsafe demo write → ReadOnlyDemo<br/>check role for each route, agent work → NeedsConfirmation<br/>voice_authority.rs:136-159"]
```

## VC-35.15 Engine ownership and startup
```mermaid
flowchart TB
    L{"STRATUM_SPEECH<br/>launch.sh:797-806"} -->|external default| E["Leave providers running without availability check<br/>voice-stack/README.md:3"]
    L -->|tts| T["pocket-tts • CPU"]
    L -->|asr| A["speech-to-text • nemotron-asr on one NVIDIA GPU"]
    L -->|both| B["Select both • voice-stack/README.md:7-10"]
    L -->|other| X["Fail startup"]
    T --> O
    A --> O
    B --> O{"Existing names owned by stratum-speech and expected service?<br/>launch.sh:808-819"}
    O -->|conflict| X
    O -->|absent or matched| C["Compose base plus VisionClaw overrides<br/>up -d --wait --no-recreate • launch.sh:820-822"]
    C --> N["Trusted external network • VisionClaw HTTP synthesis<br/>Codescape uses ASR streaming and Pocket, web console separate<br/>voice-stack/README.md:12-16"]
```

## VC-35.16 Proposing and confirming an agent task
```mermaid
sequenceDiagram
    participant C as Signed caller
    participant S as SpeechSocket
    participant G as Proposal gate
    participant R as Task receiver
    C->>S: Propose task for roster entry
    S->>S: Check ProposeTask permission and look up agent on server roster<br/>speech_socket_handler.rs:670-695 and speech_socket_handler.rs:783-802
    S-->>C: Show proposal and recipient (speech_socket_handler.rs:732-748)
    C->>S: Proposal ID and signed Nostr event (speech_socket_handler.rs:154-160)
    S->>S: Recheck permission before confirmation (speech_socket_handler.rs:870-873)
    S->>G: ID, caller key, signature, connection URL and clocks
    Note over G: Take matching proposal once, then check asker, lifetime and signature<br/>voice_task.rs:239-271
    alt unknown, another asker, expired or mismatched
        G-->>S: NotSent with reason
        S-->>C: Task standing (speech_socket_handler.rs:881-884)
    else accepted
        Note over S,R: Detached send survives socket loss (speech_socket_handler.rs:885-900)
        S->>R: Fresh task sends after AwaitingSigner, retry calls again with kept ID
        R-->>S: TaskTold with standing
    end
```
