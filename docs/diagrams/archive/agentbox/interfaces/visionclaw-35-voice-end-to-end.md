---
id: VC-35
title: Voice end to end — PTT, STT, intent, TTS
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/IDENTITY-authority-chain.md
adrs: [ADR-2002, ADR-2039, ADR-2075, ADR-2151, ADR-2148]
sources:
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/docker-compose.speech.yml
  - ../project/agentbox/voice/compose.web.yml
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md
  - ../project/docker-compose.unified.yml
  - ../project/docs/reference/configuration.md
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/adr/ADR-2148-enable-local-typed-decisions.md
  - ../project/src/handlers/socket_flow_handler/http_handler.rs
  - ../project/client/src/services/PushToTalkService.ts
  - ../project/client/src/features/voice/pttAgentBinding.ts
  - ../project/client/src/features/voice/usePushToTalkAgentBinding.ts
  - ../project/client/src/services/AudioContextManager.ts
  - ../project/client/src/services/AudioInputService.ts
  - ../project/client/src/services/AudioOutputService.ts
  - ../project/client/src/services/VoiceWebSocketService.ts
  - ../project/client/src/services/LiveKitVoiceService.ts
  - ../project/client/src/hooks/useVoiceInteraction.ts
  - ../project/client/src/services/WebSocketRegistry.ts
  - ../project/src/handlers/speech_socket_handler.rs
  - ../project/src/services/jev_voice.rs
  - ../project/src/services/speech_service.rs
  - ../project/src/services/audio_router.rs
  - ../project/src/services/voice_intent_client.rs
  - ../project/src/actors/voice_interface_actor.rs
  - ../project/src/actors/voice_commands.rs
  - ../project/src/actors/elevation_voice.rs
  - ../project/src/types/speech.rs
  - ../project/crates/visionclaw-domain/src/config/services.rs
  - ../project/src/bin/generate_types.rs
  - ../project/voice-stack/README.md
  - ../project/voice-stack/unmute/docker-compose.yml
  - ../project/xr-client/rust/src/webrtc_audio.rs
  - ../project/client/src/services/WebSocketEventBus.ts
  - ../project/src/actors/elevation_actor.rs
  - ../project/client/src/components/VoiceButton.tsx
verified_commit: {visionclaw: c6cc081d5ae2c4501d847fded65b5b91576dd721, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, unmute: e348e567c7020d40020412024f7aa03c38a3bc3e}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## VC-35.12 The external voice estate (Track A) after the 2026-09-13 re-ownership

```mermaid
flowchart TB
    subgraph owned["Speech synthesis, owned by agentbox"]
        P1["pocket-tts, one warm CPU-only service on visionclaw_network<br/>started by BOTH the Agentbox and VisionClaw launchers<br/>voice-stack/README.md:3, :4"]
        P2["HTTP /v1/audio/speech serves narration and VisionClaw<br/>incremental MessagePack /api/tts_streaming serves the web backend<br/>voice-stack/README.md:5, :6"]
        P3["agentbox/docker-compose.speech.yml, container pocket-tts<br/>loopback publish on port 8898 to container port 8000<br/>agentbox/docker-compose.speech.yml:39, :43, :44"]
    end
    subgraph web["Web stack, maintained definitions"]
        W1["agentbox/voice/compose.web.yml is the maintained definition set<br/>launched by agentbox/agentbox.sh voice up<br/>voice-stack/README.md:10, :11"]
        W2["traefik v3.3.1, unmute-frontend, unmute-backend<br/>agentbox/voice/compose.web.yml:4, :20, :35"]
        W3["backend env KYUTAI_STT_URL ws to speech-to-text<br/>KYUTAI_TTS_URL ws to pocket-tts<br/>KYUTAI_LLM_URL http to agentbox tab0-bridge<br/>agentbox/voice/compose.web.yml:43, :44, :45"]
    end
    subgraph legacy["voice-stack/unmute checkout"]
        U1["source context for the web frontend, backend and the existing STT<br/>NO LONGER owns a speech-synthesis container<br/>voice-stack/README.md:8, :9"]
        U2["unmute/docker-compose.yml is the UPSTREAM file: services traefik,<br/>frontend, backend, tts, stt and llm<br/>unmute/docker-compose.yml:3, :18, :32, :55, :78, :101"]
    end
    P1 --> P2 --> P3
    W1 --> W2 --> W3
    W3 --> P1
    U1 --> W1
    U2 -.-> INV
    INV["INVARIANT: the upstream Compose file must NOT be launched<br/>independently. It is read as source context only; the maintained<br/>definitions are the agentbox ones above.<br/>voice-stack/README.md:11, :12"]
    U2 -.-> UNPIN
    UNPIN["DEBT: voice-stack/unmute is a NESTED checkout that the VisionClaw repo<br/>does not track, so a citation into it can only be pinned through its own<br/>revision. This topic carries an unmute key in verified_commit for exactly<br/>that reason, and its working tree is dirty: read the declared revision,<br/>never the files on disk.<br/>unmute/docker-compose.yml:3"]
    legacy --> SEP
    VL["TENSION: ADR-2151 (VoiceLink, voice at the client edge over the ssh attach chain) is decision_status proposed, activation inactive, and implementation partial<br/>since its 2026-11-02 reconciliation (was none; source and bake exist), agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md:5-7, :21, while the live manifest has the [voicelink] slot enabled = true, agentbox/agentbox.toml:2335.<br/>It is a per-connection voice-paned process, not part of Track A or the VisionClaw voice loop"]
    SEP -.-> VL
    SEP["SEPARATE SUBSYSTEM: this is the agentbox tmux voice plane (Track A),<br/>not the VisionClaw graph voice loop of VC-35.1 to VC-35.11. Its LLM is<br/>the tab0-bridge reached as KYUTAI_LLM_URL, its STT is the Kyutai<br/>service, and its TTS is now the SAME pocket-tts VisionClaw uses.<br/>agentbox/voice/compose.web.yml:45, :44. see AB-06 for the console boundary"]
    owned --> CONV
    CONV["DRIFT CLOSED 2026-09-13 (ab5724422): the two tracks used to run<br/>different synthesisers - Kokoro for the VisionClaw visualiser and<br/>Kyutai TTS for the web stack. One pocket-tts service now serves both,<br/>and voice-stack/unmute-override.yml was deleted with the split.<br/>voice-stack/README.md:3, :8"]
    DIV["Kokoros, Whisper-WebUI and xinference are UNTRACKED symlinks at the repo root,<br/>gitignored at .gitignore lines 240-242 and absent from .gitmodules - NOT submodules.<br/>All three dangle in this container. git ls-files returns nothing for any of them.<br/>Kokoros and Whisper-WebUI are now doubly stale: the Kokoro TTS branch was<br/>deleted from the server on 2026-09-13. xinference is DIFFERENT - it has live<br/>compose consumers (docker-compose.unified.yml:178, :428, agentbox/docker-compose.yml:87),<br/>so Xinference is a runtime endpoint dependency. Those URL consumers do not prove<br/>the dangling checkout link is used. see ES-01.6"]
    legacy --> DIV
    HIST["Historical engine benchmarks and their retired harness live under<br/>docs/gap-close-evidence/voice-latency-2026-09-10/ and are NOT<br/>deployment files. voice-stack/README.md:14, :15"]
    CONV --> HIST
```
