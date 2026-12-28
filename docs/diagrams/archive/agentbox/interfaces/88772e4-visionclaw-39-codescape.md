---
id: VC-39
title: Codescape - the separate code-graph section, its crates, wire reuse, voice and proxy trust
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/codescape/docs/BASELINE-codescape.md
  - ../project/docs/PROTOCOL-registry.md
adrs: [ADR-2143, ADR-2018, ADR-2019, ADR-2024, ADR-2141, ADR-2148, ADR-0001]
sources:
  - ../project/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md
  - ../project/codescape/Cargo.toml
  - ../project/codescape/crates/codescape-model/Cargo.toml
  - ../project/codescape/crates/codescape-ingest/Cargo.toml
  - ../project/codescape/crates/codescape-layout/Cargo.toml
  - ../project/codescape/crates/codescape-collab/Cargo.toml
  - ../project/codescape/crates/codescape-server/Cargo.toml
  - ../project/crates/visionclaw-wire/src/lib.rs
  - ../project/codescape/docs/BASELINE-codescape.md
  - ../project/codescape/crates/codescape-layout/src/ptx_source.rs
  - ../project/codescape/crates/codescape-server/tests/isolation.rs
  - ../project/codescape/crates/codescape-model/src/lib.rs
  - ../project/codescape/crates/codescape-ingest/src/lib.rs
  - ../project/codescape/crates/codescape-layout/src/lib.rs
  - ../project/codescape/crates/codescape-collab/src/lib.rs
  - ../project/codescape/crates/codescape-server/src/lib.rs
  - ../project/codescape/crates/codescape-model/src/wire.rs
  - ../project/codescape/crates/codescape-model/src/ids.rs
  - ../project/crates/visionclaw-protocol/src/wire_fixtures.rs
  - ../project/codescape/crates/codescape-collab/src/floor.rs
  - ../project/codescape/crates/codescape-collab/src/grammar.rs
  - ../project/codescape/crates/codescape-collab/src/llm.rs
  - ../project/codescape/crates/codescape-server/src/main.rs
  - ../project/codescape/crates/codescape-server/src/state.rs
  - ../project/codescape/crates/codescape-server/src/engine.rs
  - ../project/codescape/crates/codescape-server/src/frames.rs
  - ../project/codescape/crates/codescape-server/src/wire.rs
  - ../project/codescape/crates/codescape-server/src/proxy.rs
  - ../project/codescape/crates/codescape-server/src/config.rs
  - ../project/codescape/crates/codescape-server/src/auth.rs
  - ../project/codescape/crates/codescape-server/src/http.rs
  - ../project/codescape/crates/codescape-server/src/egress.rs
  - ../project/codescape/crates/codescape-server/src/ingest_api.rs
  - ../project/codescape/crates/codescape-server/src/ingest_sink.rs
  - ../project/codescape/crates/codescape-server/src/xr_presence.rs
  - ../project/codescape/crates/codescape-server/src/routes/mod.rs
  - ../project/codescape/crates/codescape-server/src/routes/ws.rs
  - ../project/codescape/crates/codescape-server/src/routes/voice.rs
  - ../project/codescape/crates/codescape-server/src/voice/asr.rs
  - ../project/codescape/crates/codescape-server/src/voice/tts.rs
  - ../project/codescape/crates/codescape-server/src/voice/loom.rs
  - ../project/codescape/crates/codescape-server/src/voice/jev.rs
  - ../project/codescape/README.md
  - ../project/docs/BASELINE-architecture.md
  - ../project/agentbox/docker-compose.system-one.yml
  - ../project/agentbox/agentbox.toml
  - ../project/nginx.dev.conf
  - ../project/docker-compose.unified.yml
  - ../project/codescape/client/src/net/config.ts
  - ../project/xr-client/scripts/graph_scene.gd
  - ../project/xr-client/scripts/backend_connection.gd
  - ../project/docs/adr/ADR-2148-enable-local-typed-decisions.md
  - ../project/agentbox/config/hooks/activity-sink.cjs
  - ../project/codescape/crates/codescape-layout/src/abi.rs
  - ../project/codescape/docs/adr/ADR-0001-extraction-from-visionclaw.md
  - ../project/crates/visionclaw-gpu/src/ptx_policy.rs
  - ../project/crates/visionclaw-gpu/src/cuda_sources/visionclaw_unified.cu
  - ../project/src/utils/unified_gpu_compute/execution.rs
  - ../project/src/utils/binary_protocol.rs
  - ../project/crates/visionclaw-protocol/Cargo.toml
  - ../project/docs/XR-client.md
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, agentbox: ca07b59603137ca76159634cf664a622c34ab9ec, codescape: a9c407af4fc556b8b054be8858601ed3bdf37ff7}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox ca07b59) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## VC-39.7 Register: tensions, debt, drift and open questions at codescape e3b76f6
> **Superseded** by VC-39.9 at bc6ac309e (frozen at 4900ec60b).

```mermaid
flowchart TB
    subgraph SEC["OPEN: auth"]
        direction TB
        R1["OPEN until P6: the main port runs OpenAccess, reported honestly as auth open, while<br/>port 3001 /codescape/ is LAN-published in dev by owner decision<br/>codescape-server/src/auth.rs:120-124 codescape-server/src/routes/mod.rs:71 nginx.dev.conf:63-65"]
        R2["OPEN: /ws/presence shim accepts the Schnorr signature unverified, the claimed DID is only a label,<br/>bounds 64 members per room, 256 rooms<br/>codescape-server/src/xr_presence.rs:20-23 codescape-server/src/xr_presence.rs:65-67"]
        R3["TENSION: I8a egress allowlist and no-/vault are REJECTED as invariants, compose non-publication<br/>is not an egress boundary, open until P2 ships an egress test<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:82 ADR-2143-codescape-section-separate-workspace-and-port.md:144"]
        R1 --- R2 --- R3
    end
    subgraph JEVG["OPEN: Jev option and estate scene"]
        direction TB
        J1["TENSION: enabled in compose with the threshold left empty, so it defaults to 1.0, which accepts a valid offered command at confidence exactly 1.0;<br/>README states wiring and fallback tests only, no measured uplift; VisionClaw ADR-2148 is accepted / complete / live (docs/adr/ADR-2148-enable-local-typed-decisions.md:5-7)<br/>codescape-server/src/voice/jev.rs:166-171 codescape-server/src/voice/jev.rs:349-354 docker-compose.unified.yml:527 docker-compose.unified.yml:530-531 codescape/README.md:296<br/>CHANGED: the 2026-11-16 owner ruling set CODESCAPE_JEV_ALLOW_CLOUD to default 0 (docker-compose.unified.yml:528, docs/adr/ADR-2148-enable-local-typed-decisions.md:114),<br/>so under the compose defaults no utterance leaves (VC-39.2). DRIFT: the VisionClaw baseline still describes activation with the cloud path enabled by<br/>VISIONCLAW_JEV_ALLOW_CLOUD=1, docs/BASELINE-architecture.md:56-58"]
        J2["DEBT: the estate mounts default to an absolute host volume path, overridable only by CODESCAPE_ESTATE_ROOT<br/>docker-compose.unified.yml:587"]
        J1 --- J2
    end
    subgraph PERF["DEBT: scale targets"]
        direction TB
        P1["MISSED: GPU step at 100k nodes 7.8 ms against 5 ms, kernels only 1.7 ms<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:133"]
        P2["MISSED: cold settle at 100k 13.7 s on GPU against 10 s, CPU 56.6 s, cause host-side work per step<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:134-136"]
        P3["OPEN: I7a GPU-vs-CPU conformance is an opt-in ignored test, not an invariant, required at P2<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:80 ADR-2143-codescape-section-separate-workspace-and-port.md:140-143"]
        P1 --- P2 --- P3
    end
    subgraph XRG["OPEN: XR"]
        direction TB
        X1["OPEN: empty agent hover label in the headset, actor ids carry AGENT_FLAG but the headset<br/>names agents from its label table, else a demo role, else agent N<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:114 xr-client/scripts/graph_scene.gd:4193-4203"]
        X2["P4 records partly landed XR support, including the registered /ws/presence shim<br/>A4.5 describes its handshake<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:114 codescape-server/src/routes/mod.rs:454 ADR-2143-codescape-section-separate-workspace-and-port.md:217-218"]
        X3["OPEN: /wss ignores nodePin, nodeUnpin and nodeDrag and there is no physics write, so the headset greys<br/>those controls (see VC-40.1); whether Codescape should honour drag and pin is undecided"]
        X1 --- X2 --- X3
    end
    subgraph EXT["OPEN: A5 extraction to DreamLab-AI/codescape, done in code, last step open"]
        direction TB
        E1["BLOCKER for crates.io: graphicle is a git dependency and crates.io refuses git dependencies, so codescape-ingest cannot be published until graphicle is<br/>codescape/Cargo.toml:53"]
        E2["OPEN: the last A5 step is unticked, Decision 1, Decision 7 and I2 are not yet amended and the governing docs are not updated, so the ADR text still describes crates/codescape and the build-compiled PTX<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:282"]
        E3["DONE: licence split, visionclaw-wire extracted, PTX from CODESCAPE_PTX_DIR, submodule mounted, I10 enforced, three crates published at 0.1.0<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:274-281"]
        E4["Resolved: the activity-sink hook is on agentbox main, now ADR-2146<br/>activity-sink.cjs:5"]
        E1 --- E2 --- E3 --- E4
    end
    subgraph DR["DOC-DRIFT: ADR-2143 text"]
        direction TB
        D1["A2 item 6 now says crates/codescape was untracked only at the time of A2 and has since been committed, then moved to the submodule<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:167"]
        D2["client import allowlist is wider than decision 8 states<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:149"]
        D3["I7 accepts a hand-authored manifest saying provenance=compiled, I3 and I4 are helper-level tests<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:153-154"]
        D1 --- D2 --- D3
    end
```

**What it shows.** Every known gap at the stamp, each anchored to the code or the ADR line that records it; ADR-2143 is `implementation_status: partial` and `activation_status: inactive` (ADR-2143-codescape-section-separate-workspace-and-port.md:6-7), with P0 done and P2 to P6 open (ADR-2143-codescape-section-separate-workspace-and-port.md:296). **Verified.** First re-read on 2026-11-06 at visionclaw `ec785afa9`, agentbox `0b287d7c` and codescape `e3b76f6` (the gitlink `ec785afa9` records, one documentation commit behind the previous stamp `13e056d`); the frontmatter now declares visionclaw `4900ec60b`, agentbox `59b1aca1c` and codescape `e3b76f63e`, and the codescape revision is the submodule pin at that visionclaw revision. The `/codescape/` prod path is untouched and prod's SPA fallback answers 200 there, not 404 (ADR-2143-codescape-section-separate-workspace-and-port.md:196-198).

**Drift (31 October audit):** The historical source already returned explicit endpoints before the locality gate and accepted confidence exactly one. Those policy labels are corrected here; [VC-42](42-codescape-command-policy-and-runtime-artefacts.md) and the [dated audit](../../estate-review/2026-10-31-codescape-boundaries.md) record current probes. Unrelated mechanisms retain this topic's historical pins.
