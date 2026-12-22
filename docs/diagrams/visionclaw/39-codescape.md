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

## For developers

Consumer scope checked on 16 November 2026: VisionClaw main `d2780e26f870ce21fa92bccb29fa47f001015b16` still pins Codescape gitlink `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`. This topic retains that producer revision; the standalone Codescape area describes newer source. No deployment was requalified by this pin check. Re-checked on 21 November 2026: `git ls-tree HEAD codescape` at VisionClaw main `13a1e84a7` still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`, the same revision as this stamp's `codescape` key, so the stamp matches the submodule pin. Re-checked on 23 November 2026: `git ls-tree` at VisionClaw `4900ec60bc1ba9075343fe848c62e64434126c7e` still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`, so the `codescape` key stays at the submodule pin although standalone Codescape is at `a9c407af4fc556b8b054be8858601ed3bdf37ff7`; only the VisionClaw and agentbox keys moved. The other Codescape revisions this topic names are not pins: `13e056d` is an earlier stamp and an earlier standalone `main` (VC-39.7), and `58108c0` is not named here. Re-checked on 24 November 2026: `git ls-tree` at VisionClaw `bc6ac309e0c9e6c415b24d98a9ba1b7fdfd050f8` still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`; the VisionClaw and agentbox keys moved to `bc6ac309e` and `ca07b59`. Re-checked on 20 December 2026: `git ls-tree` at VisionClaw local `main` `a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301` (not yet on the remote) still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`; only the VisionClaw key moved. Re-verified on 21 December 2026 against standalone Codescape `origin/main` `a9c407af4fc556b8b054be8858601ed3bdf37ff7`: the `codescape` key now names that tip, not the VisionClaw gitlink, which `git ls-tree` at `3105227a63aa4f6ce8226af5844e504ad4e14bb1` still gives as `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`. Anchors into Codescape therefore describe standalone source, which is ahead of what VisionClaw consumes; no deployment was requalified. The agentbox key stays at `ca07b59`: Agentbox is retired, Stratum is now the runtime, and the Agentbox side of this topic is frozen there.

Codescape is a separate section: a near-real-time 3D view of a codebase that humans and agents share by voice, with its own Cargo workspace, its own compose service and tested dependency-isolation checks (ADR-2143). It reuses the frozen V3/V5 position wire and is intended to exclude corpus access, RuVector access and signing keys; the [runtime-boundary assessment](../../estate-review/2026-11-01-codescape-runtime-boundary.md) separates verified mount and port metadata from the still-open filesystem and network guarantees. Every Codescape citation here is at standalone `main` `a9c407af4`, re-verified on 21 December 2026; the submodule commit VisionClaw records, `e3b76f6`, is behind it (see VC-43 and VC-45). The agentbox hook is on agentbox `main` at the frozen agentbox stamp (ADR-2146, activity-sink.cjs:5); whether anything on a Stratum node posts to the ingest listener was not checked. VC-39.8 lists what Codescape still copies from VisionClaw by hand, and what holds each copy in step.

## For the business

Codescape lets people and agents walk a live map of the code together and steer it by voice. It runs beside VisionClaw, never inside it. The main VisionClaw server on port 4000 never routes to it: from the LAN or a headset the way in is the development web front door on port 3001, unless an operator publishes Codescape's own port 4100. A headset pointed only at the main server does not find it.

## VC-39.1 Crate DAG, licences and the isolation fence (Codescape is its own repository since ADR-2143 A5)

```mermaid
flowchart TB
    subgraph REPO["DreamLab-AI/codescape, a git submodule at codescape/ in VisionClaw, own [workspace] and own Cargo.lock, never a member of another workspace<br/>codescape/Cargo.toml:17-28"]
        direction TB
        LIC["licence split: the workspace default is AGPL-3.0-only (codescape-ingest, codescape-layout, codescape-server inherit it),<br/>codescape-model and codescape-collab override it with MIT OR Apache-2.0 and publish = true<br/>codescape/Cargo.toml:34 codescape-model/Cargo.toml:7 codescape-model/Cargo.toml:15 codescape-collab/Cargo.toml:7"]
        M["codescape-model: nodes, interned 26-bit ids, LOD, V3 mapping, I/O-free<br/>codescape-model/src/lib.rs:1-8 deps serde, serde_json, thiserror and visionclaw-wire codescape-model/Cargo.toml:17-21"]
        I["codescape-ingest: the only graphicle consumer, no graphicle type crosses its API<br/>codescape-ingest/src/lib.rs:1-9 codescape-ingest/Cargo.toml:14"]
        L["codescape-layout: CPU Barnes-Hut oracle, cuda feature drives the visionclaw-gpu PTX loaded at run time<br/>codescape-layout/src/lib.rs:1-26 codescape-layout/Cargo.toml:14"]
        C["codescape-collab: actors, heat, floor, grammar, I/O-free<br/>codescape-collab/src/lib.rs:1-5 codescape-collab/Cargo.toml:17"]
        S["codescape-server: actix, every network adapter, the binary<br/>codescape-server/src/lib.rs:1-12 codescape-server/Cargo.toml:22-24"]
        I --> M
        L --> M
        C --> M
        S --> M
        S --> I
        S --> L
        S --> C
    end
    G["graphicle, Apache-2.0, git dependency pinned to rev 003f936<br/>codescape/Cargo.toml:53"]
    PINS["exact pins graphicle forces: smallvec 1.16.1, unicode-normalization 0.1.22<br/>codescape/Cargo.toml:75-76"]
    WIRE["visionclaw-wire 0.1.0 from crates.io, dependency-free, MIT OR Apache-2.0: the frozen V3/V5 record and fixtures<br/>codescape/Cargo.toml:48 visionclaw-wire/src/lib.rs:83 codescape-model/src/wire.rs:17"]
    PTX["PTX and ptx-build-manifest.txt read at run time from CODESCAPE_PTX_DIR, no link to visionclaw-gpu<br/>codescape-layout/src/ptx_source.rs:1-25"]
    I --> G
    G --- PINS
    M --> WIRE
    L -.->|"feature cuda, cust only"| PTX
    WHY["INVARIANT I6: separate lock because graphicle turns on serde_json arbitrary_precision,<br/>which would unify into any crate sharing the resolution<br/>codescape/Cargo.toml:12-16"]
    REPO --- WHY
    BAN["INVARIANT I1 and I1a: no ontology, memory-cloud, vault, Oxigraph, Postgres, RuVector, Solid or VisionClaw-server crate in the build graph, and visionclaw-wire is the ONLY visionclaw-* crate, both feature sets<br/>codescape-server/tests/isolation.rs:121 codescape-server/tests/isolation.rs:139"]
    REPO --- BAN
    NOGIT["INVARIANT I10 and I11: no git+ source naming the VisionClaw repository, and no permissive crate depends on an AGPL crate<br/>codescape-server/tests/isolation.rs:215 codescape-server/tests/isolation.rs:324"]
    REPO --- NOGIT
```

**What it shows.** Five crates cut by I/O: model, collab and the CPU layout compile with no graphicle, network or GPU; ingest alone sees graphicle; the server alone does network I/O. The two former edges into the VisionClaw monorepo, the optional `visionclaw-gpu` path dependency and the path-attribute fixture include, are gone: the wire comes from the crates.io crate `visionclaw-wire` and the PTX arrives as a run-time artefact. **Why it is this way.** ADR-2143 A5 extracted the workspace to its own repository so it is reusable outside VisionClaw without a 72 GB git history; the licence split lets the two I/O-free crates be published permissively (`codescape/Cargo.toml:34`).

## VC-39.2 Runtime topology: compose peer, shared port, clients, hook ingest and voice egress

```mermaid
flowchart TB
    subgraph HOST["host"]
        LAN["laptop or headset on the LAN"]
        LOOP["host loopback, port 4100 published to 127.0.0.1 by default<br/>docker-compose.unified.yml:652"]
    end
    subgraph NET["visionclaw_network"]
        subgraph VC["visionclaw_container, mounts /vault, never hosts the Codescape service"]
            NGX["dev nginx port 3001, location ^~ /codescape/, upstream resolved lazily by Docker DNS<br/>nginx.dev.conf:66 nginx.dev.conf:74-77"]
        end
        subgraph CS["codescape service, profile codescape, runs the standalone submodule mounted read-only at /app/codescape through its own deploy/codescape-entrypoint.sh, plus read-only views of the estate scene and ten member repositories, the Stratum extensions from the untracked stratum/ checkout in agentbox's former place<br/>docker-compose.unified.yml:476 docker-compose.unified.yml:486 docker-compose.unified.yml:541 docker-compose.unified.yml:505 docker-compose.unified.yml:551-630 docker-compose.unified.yml:560-567 docker-compose.unified.yml:670-671"]
            MAIN["main listener port 4100: REST, /ws/positions, /ws/events, /wss, /ws/voice, /ws/presence<br/>codescape-server/src/routes/mod.rs:443-456"]
            ING["ingest listener port 4101, only when a token file is configured, never published<br/>codescape-server/src/main.rs:175-189 docker-compose.unified.yml:648"]
            ENG["RepoEngine per repo: ingest thread, layout thread up to 240 Hz, publish every 16 ms<br/>codescape-server/src/engine.rs:33-37 codescape-server/src/engine.rs:783 codescape-server/src/engine.rs:837"]
            MAIN --> ENG
            ING --> ENG
        end
        AB["agentbox container: activity-sink hook, fail-open, Bearer token, 1 s budget<br/>activity-sink.cjs:4-23 activity-sink.cjs:276 activity-sink.cjs:306<br/>frozen at agentbox ca07b59: Agentbox is retired and Stratum is now the runtime"]
        ASR["nemotron-asr, streaming ASR websocket<br/>codescape-server/src/config.rs:129-134"]
        TTS["pocket-tts<br/>codescape-server/src/config.rs:137-142"]
        LOOM["Loom door, optional out-of-grammar fallback<br/>docker-compose.unified.yml:524"]
        JEV["System One through the shared agentbox proxy agentbox:8094, never published, opt-in CODESCAPE_JEV=1.<br/>The proxy and API branches need a local or cloud permission, and compose now grants neither:<br/>CODESCAPE_JEV_ALLOW_CLOUD defaults to 0 and AGENTBOX_SYSTEM_ONE_BACKEND_LOCAL to 0, so under the defaults resolve answers NoEndpoint<br/>docker-compose.unified.yml:11 docker-compose.unified.yml:517-521 voice/jev.rs:171-228 voice/jev.rs:187-189 voice/jev.rs:200-202<br/>an explicit CODESCAPE_JEV_ENDPOINT still returns before that check, voice/jev.rs:190-199<br/>the proxy's selected backend is now laya, the keyless LAN facade, agentbox.toml:914, agentbox.toml:999-1005,<br/>agentbox docker-compose.system-one.yml:3 and :111"]
    end
    LAN -->|"http port 3001 /codescape/"| NGX
    LAN -.->|"direct, only with CODESCAPE_PUBLISH_ADDR set"| LOOP
    LOOP --> MAIN
    NGX -->|"rewrite strips /codescape, forwards X-Forwarded-*"| MAIN
    AB -->|"POST /ingest/v1/activity"| ING
    ENG -->|"egress allowlist checked per URL<br/>codescape-server/src/egress.rs:77"| ASR
    ENG --> TTS
    ENG -.-> LOOM
    ENG -.->|"Jev URL joins the allowlist only when enabled and resolved<br/>codescape-server/src/config.rs:281-282"| JEV
    DESK["desktop client: base from a /codescape first path segment; the ?server= override is honoured only for the page's own origin, loopback from a loopback page, or a build-time VITE_CODESCAPE_SERVER_ALLOW host, else ignored and reported as rejectedServer (W4COVC-F1)<br/>codescape/client/src/net/config.ts:30-33 codescape/client/src/net/config.ts:82-114"]
    XR["Godot XR client: no Backend toggle at this pin - GraphScene opens a second BackendConnection for Codescape at start (ADR-2159), and _cs_base takes XR_CODESCAPE_WS else XR_BACKEND_WS and appends /codescape once<br/>xr-client/scripts/graph_scene.gd:1375-1388 xr-client/scripts/graph_scene.gd:2973-2978 xr-client/scripts/backend_connection.gd:25 xr-client/scripts/backend_connection.gd:84-89"]
    XRN["see VC-40.1 - the XR client gates every server-bound request on the connection's capability table (ADR-2143 A6); the switch-and-abandon path of VC-40.2 no longer exists at this pin, both connections stay open<br/>xr-client/scripts/backend_connection.gd:200-208"]
    DESK --- LAN
    XR --- LAN
    XR -.- XRN
    REF["INVARIANT I8: RUVECTOR_PG_CONNINFO in the environment exits 2 before argument parsing<br/>codescape-server/src/main.rs:47-51 codescape-server/src/config.rs:15"]
    CS --- REF
```

**What it shows.** Codescape is a network peer of VisionClaw, never a co-tenant: nginx reaches it by service name and answers 502 when it is down, the hook reaches port 4101 only across the compose network, and voice egress goes only to the configured ASR, TTS and Loom URLs plus the P6 voice-intent URL and, when enabled, the Jev URL (codescape-server/src/config.rs:265-283); the compose peer maps the estate scene and ten member repositories read-only (docker-compose.unified.yml:505), and since a33927b16 the Stratum extensions take agentbox's place in that list and in the source mounts (docker-compose.unified.yml:560-567). **Why it is this way.** `visionclaw_container` mounts `/vault` and carries the RuVector connection string, so running Codescape there would make isolation a convention (ADR-2143-codescape-section-separate-workspace-and-port.md:187-193); `/codescape/` on port 3001 is the owner's dev-only waiver of A2 gap 4 (nginx.dev.conf:63-65).

## VC-39.3 One position socket tick: admission, base records, selection, V5, ack

```mermaid
sequenceDiagram
    autonumber
    participant CL as client, desktop or XR
    participant PL as position_loop<br/>codescape-server/src/routes/ws.rs:307
    participant PS as PositionStream.tick<br/>codescape-server/src/frames.rs:106
    participant AW as AckWindow<br/>codescape-server/src/wire.rs:146
    participant EN as RepoEngine.base_records<br/>codescape-server/src/engine.rs:578
    participant FS as FrameSelector.select<br/>codescape-server/src/wire.rs:234
    CL->>PL: open /wss, XR gets initialGraphLoad text first, then a forced keyframe (codescape-server/src/routes/ws.rs:325)
    Note over PL: ticker at frame_hz, default 10, range 1 to 30 (codescape-server/src/config.rs:117)
    PL->>PS: tick(now) on each ticker beat (codescape-server/src/routes/ws.rs:402)
    PS->>AW: admit(now) (codescape-server/src/frames.rs:107)
    alt client never acked, or fewer than 2 frames in flight
        AW-->>PS: Send (codescape-server/src/wire.rs:147-149)
    else 2 in flight and oldest under 2 s
        AW-->>PS: Skip, lag recorded, no frame this tick (codescape-server/src/wire.rs:157-161)
    else oldest unacked for 2 s or more
        AW-->>PS: Recover, window cleared, keyframe forced (codescape-server/src/wire.rs:152-155)
    end
    PS->>EN: base_records(now), one shared build per key of positions version, revision, 250 ms heat bucket, actors (codescape-server/src/engine.rs:590-600)
    EN-->>PS: code records via record_for plus actor records hovering 4 units above their focus (codescape-server/src/engine.rs:616 codescape-server/src/engine.rs:633)
    Note over PS: overlay per-client SSSP hops and parent from the focus (codescape-server/src/frames.rs:134-137)
    PS->>FS: select(current, now, 16384) (codescape-server/src/frames.rs:141-143)
    Note over FS: keyframe when forced or every 10 s clears the baseline, else only movers beyond 0.01 or changed fields (codescape-server/src/wire.rs:35 codescape-server/src/wire.rs:238-243 codescape-server/src/wire.rs:45-67)
    FS-->>PS: at most 16384 records, the rest deferred to the next tick (codescape-server/src/wire.rs:254-259)
    PS->>PS: seq advance, on_sent, v5_frame(seq, records) (codescape-server/src/frames.rs:147-150)
    PS-->>PL: V5 frame bytes
    PL->>CL: binary V5, 1 + 8 + 52n bytes (visionclaw-wire/src/lib.rs:183)
    CL->>PL: 0x34 ack, 21 bytes, cumulative (codescape-model/src/wire.rs:88-91)
    PL->>AW: on_ack(seq) switches pacing on and drops every frame up to seq (codescape-server/src/wire.rs:176-182)
    Note over PL: XR only, 0x23 agent actions and a topology resend at most every 2 s after deltas (codescape-server/src/routes/ws.rs:37 codescape-server/src/routes/ws.rs:395-401 codescape-server/src/routes/ws.rs:413-418)
```

**What it shows.** The whole per-client frame pipeline: admission by the ack window, a base shared by every client of the tick, a per-client projection and SSSP overlay, a diff against what was actually sent, and the budget that spreads a large keyframe over several sequenced frames. **Why it is this way.** A desktop that never acks is never paced, so it cannot stall, and the XR freshness gate silently drops stale frames without acking, so the timeout must recover rather than wait (codescape-server/src/wire.rs:7-12); velocity is ignored in the diff because it changes every step (codescape-server/src/wire.rs:44).

## VC-39.4 The frozen V3 record and what each field means for a code graph

```mermaid
classDiagram
    class NodeRecord {
        frozen 52 bytes, little-endian : visionclaw-wire/src/lib.rs:83
        struct : visionclaw-wire/src/lib.rs:107-125
        serialiser : visionclaw-wire/src/lib.rs:147
        u32 wire_id at 0, node id masked to 26 bits
        f32x3 position at 4, velocity at 16
        f32 sssp_distance at 28, i32 sssp_parent at 32
        u32 cluster_id at 36
        f32 anomaly at 40
        u32 community_id at 44
        f32 centrality at 48
    }
    class CodeNodeMapping {
        record_for : codescape-model/src/wire.rs:28-46
        wire_id is node.id and NODE_ID_MASK, no flag bits
        cluster_id is the crate or top-level directory
        community_id is the stable-matched Leiden community
        centrality is importance clamped 0 to 1
        anomaly is activity heat clamped 0 to 1
        sssp is BFS hops and parent from the focus
    }
    class ActorMapping {
        actor_record : codescape-model/src/wire.rs:49-53
        wire_id carries AGENT_FLAG 0x80000000
        flag constant : codescape-model/src/wire.rs:25
        anomaly fixed by the caller to 1.0
    }
    class IdSpace {
        NODE_ID_MASK 0x03FFFFFF : ids.rs:16
        interned monotonic per epoch, never hashed
    }
    class V5Frame {
        opcode 0x05 then u64 sequence then n records
        builder : visionclaw-wire/src/lib.rs:183
    }
    class AckFrame {
        0x34, u64 seq, u32 nodes, u64 client ts, 21 bytes
        decode_ack : codescape-model/src/wire.rs:88
    }
    class AgentActionFrame {
        0x23, u16 count, bodies of agent, node, type, ts, duration
        builder : codescape-model/src/wire.rs:115-127
        types Query 0, Update 1, Create 2, Delete 3
    }
    CodeNodeMapping ..> NodeRecord : fills
    ActorMapping ..> NodeRecord : fills
    CodeNodeMapping ..> IdSpace : masks with
    V5Frame o-- NodeRecord : carries
    AckFrame ..> V5Frame : acknowledges
```

**What it shows.** Codescape claims no tag byte and no flag bit: it re-reads the five semantic slots of the shared record as code-graph meanings and marks actors with the existing agent flag, so both clients decode it with their own parsers. **Why it is this way.** A new wire format would fork three decoders, which ADR-2018 and ADR-2019 exist to prevent (ADR-2143-codescape-section-separate-workspace-and-port.md:101); ids are interned, not hashed, because 100k symbol keys hashed into 26 bits would collide (ADR-2143-codescape-section-separate-workspace-and-port.md:27, ADR-2143-codescape-section-separate-workspace-and-port.md:45).

## VC-39.5 Voice: one floor, ASR, grammar or Loom, executor, spoken answer

```mermaid
sequenceDiagram
    autonumber
    participant B as browser, push-to-talk
    participant V as voice_loop<br/>codescape-server/src/routes/voice.rs:192
    participant F as FloorGate over FloorArbiter<br/>codescape-server/src/state.rs:182
    participant A as AsrSession, nemotron<br/>codescape-server/src/voice/asr.rs:256
    participant R as run_command_inner<br/>codescape-server/src/routes/mod.rs:297
    participant G as parse_command<br/>grammar.rs:484
    participant JV as Jev pick, after_grammar<br/>codescape-server/src/voice/jev.rs:435
    participant LM as Loom ask<br/>codescape-server/src/voice/loom.rs:148
    participant T as pocket-tts speak<br/>codescape-server/src/voice/tts.rs:78
    B->>V: text type start, button down (codescape-server/src/routes/voice.rs:238-245)
    V->>F: request(actor, conn), delegating to FloorArbiter.request, broadcast floor state (codescape-server/src/state.rs:182 floor.rs:91)
    F-->>V: Held by this actor arrives on the event subscription (codescape-server/src/routes/voice.rs:298-300)
    V->>A: start, the egress allowlist checks the ASR URL first (codescape-server/src/voice/asr.rs:261)
    B->>V: binary f32 PCM at 24 kHz, buffered as preroll until the floor is held (codescape-server/src/routes/voice.rs:278-290)
    A-->>V: Partial captions, broadcast on /ws/events (codescape-server/src/routes/voice.rs:337-338)
    B->>V: text type stop, finish (codescape-server/src/routes/voice.rs:247-250)
    A-->>V: Final transcript, floor released (codescape-server/src/routes/voice.rs:340-343)
    Note over V: one command at a time per socket, a second is answered busy (codescape-server/src/routes/voice.rs:347-349)
    V->>R: run_command, text cut to 512 characters (codescape-server/src/routes/mod.rs:295)
    R->>G: parse_command(text), wrapped by after_grammar (codescape-server/src/routes/mod.rs:305-306)
    alt grammar match
        G-->>R: typed Command
    else no match and Jev enabled and it picks an offered argument-free command
        R->>JV: NoMatch only, never a grammar hit, empty or invalid<br/>(codescape-server/src/voice/jev.rs:440-446)
        JV-->>R: typed Command, validated, confidence at or above the threshold<br/>(codescape-server/src/voice/jev.rs:401-414)
        Note over JV: none, timeout, transport, non-2xx, malformed or low confidence<br/>all fall through to Loom (codescape-server/src/voice/jev.rs:377-411)
    else no match and Loom configured
        R->>LM: ask with LOOM_SYSTEM and command_schema (codescape-server/src/routes/mod.rs:317)
        LM-->>R: JSON, then command_from_llm validates it and caps the answer at 600 characters (llm.rs:231, llm.rs:23, llm.rs:238)
        Note over R: INVARIANT: a reply that fails validation is never executed and none of its text is spoken,<br/>only the fixed string I could not interpret that (codescape-server/src/routes/mod.rs:329-339,<br/>codescape-server/src/routes/mod.rs:290)
    else no match, no Loom
        R-->>V: error naming the normalised text (codescape-server/src/routes/mod.rs:312-315)
    end
    R->>R: execute(Command) on a blocking thread (codescape-server/src/routes/mod.rs:356-359)
    R-->>V: QueryResult and a Focus effect, view and layout burst follow (codescape-server/src/routes/voice.rs:359-366)
    V->>T: speak(answer), to the speaker only (codescape-server/src/routes/voice.rs:372)
    T-->>B: tts_start, s16le chunks, tts_end (codescape-server/src/routes/voice.rs:112-117)
    Note over F: claim per connection, hold cap 30 s, ticked every second by main (codescape-server/src/state.rs:139 floor.rs:13 codescape-server/src/main.rs:239-250)
```

**What it shows.** A single floor gates the single-stream ASR, the final transcript goes through the same executor as typed commands, Jev may pick one of ten argument-free commands only when the grammar fails (off by default, README.md:289), and the Loom is consulted only when both miss. **Why it is this way.** Every action must be a typed `Command` before it runs and LLM output that fails the schema is never executed and, since W4COVC-F2, not even echoed, while a valid reply's spoken answer is capped at 600 characters; agent dispatch is deferred to a browser-signed kind-31402 relay in P6 because Codescape holds no signing key (ADR-2143-codescape-section-separate-workspace-and-port.md:65).

## VC-39.6 Proxy trust: whose forwarded headers are believed

```mermaid
flowchart TB
    REQ["request reaches port 4100, TCP peer p, headers h"]
    CFG["boot: --trust-proxy-from without --trust-proxy is a boot error<br/>codescape-server/src/config.rs:237-239"]
    EN{"trust enabled?<br/>proxy.rs:268"}
    LIST{"peer list empty?<br/>proxy.rs:271"}
    MATCH{"p inside a listed address or CIDR,<br/>or among the resolved hostnames?<br/>proxy.rs:274-278"}
    REFRESH["hostname entries resolved at boot and every 60 s, a name that stops resolving trusts no peer<br/>proxy.rs:115 proxy.rs:243-262 codescape-server/src/main.rs:198-237"]
    OFF["trust does not apply: Host for same-origin, TCP peer for rate limits, configured or bind origin for NIP-98 URLs<br/>proxy.rs:289-290 proxy.rs:307"]
    ON["trust applies"]
    HOST["same-origin host: first X-Forwarded-Host if a bare authority, else Host<br/>proxy.rs:283-291"]
    IP["rate-limit key: LAST X-Forwarded-For hop, the one nginx appended<br/>proxy.rs:295-308"]
    ORIG["public origin: explicit --public-origin wins, else proto://forwarded-host plus prefix<br/>proxy.rs:368-375 proxy.rs:313-326"]
    PFX["prefix: a well-formed X-Forwarded-Prefix, else --public-path-prefix<br/>proxy.rs:322-324 proxy.rs:78-95"]
    USE["NIP-98 URL for /wss and every verify is rebuilt from that origin, never from Host<br/>codescape-server/src/routes/mod.rs:465-468 codescape-server/src/routes/ws.rs:263-266"]
    REQ --> EN
    CFG -.-> EN
    EN -->|no| OFF
    EN -->|yes| LIST
    LIST -->|"yes, any peer"| ON
    LIST -->|no| MATCH
    REFRESH -.-> MATCH
    MATCH -->|"no, or peer unknown"| OFF
    MATCH -->|yes| ON
    ON --> HOST
    ON --> IP
    ON --> ORIG
    ORIG --> PFX
    ORIG --> USE
    OFF --> USE
    COMPOSE["compose sets trust on, narrowed to the VisionClaw service alias, prefix /codescape<br/>docker-compose.unified.yml:527 docker-compose.unified.yml:531-532"]
    NG["nginx sends Host, X-Forwarded-For appended, Proto, Host, Prefix, hides upstream COOP/COEP/CORP<br/>nginx.dev.conf:81-86 nginx.dev.conf:94-96"]
    COMPOSE -.-> EN
    NG -.-> REQ
```

**What it shows.** A sibling container on the compose network that sends the same headers as nginx is treated exactly as trust off, because trust needs both the switch and a matching peer; only the last forwarded-for hop is believed, since the leftmost entries are client-supplied. **Why it is this way.** ADR-2143 A4.4 (ADR-2143-codescape-section-separate-workspace-and-port.md:205-213); the duplicate isolation headers are hidden because two copies parse as `unsafe-none` and defeat cross-origin isolation (nginx.dev.conf:92-93).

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

## VC-39.8 What Codescape still copies from VisionClaw, and what holds each copy in step

```mermaid
flowchart TB
    subgraph WIREG["position wire"]
        direction TB
        W1["visionclaw-wire 0.1.0, in-tree workspace member, published to crates.io<br/>crates/visionclaw-wire/src/lib.rs:83 codescape/Cargo.toml:48"]
        W2["VisionClaw takes it by path plus version, Codescape by version only<br/>visionclaw-protocol/Cargo.toml:18 visionclaw-protocol/src/wire_fixtures.rs:6"]
        W3["the VisionClaw server encodes V3 with its own struct, held to the crate only by tests and a 52-byte const assert<br/>src/utils/binary_protocol.rs:43 src/utils/binary_protocol.rs:90-93 src/utils/binary_protocol.rs:925"]
        W1 --> W2 --> W3
    end
    subgraph PTXG["GPU runtime artefact"]
        direction TB
        P1["content_tag copied verbatim from ptx_policy into ptx_source<br/>codescape-layout/src/ptx_source.rs:126-128 codescape-layout/src/ptx_source.rs:142 crates/visionclaw-gpu/src/ptx_policy.rs:295"]
        P2["Codescape's expected c_params 212 bytes and kernel arities 30, 13, 24<br/>codescape-layout/src/abi.rs:34 codescape-layout/src/abi.rs:40-43"]
        P3["VisionClaw mirrors those numbers in its own test, with its own .entry arity parser<br/>src/utils/unified_gpu_compute/execution.rs:3169-3177 src/utils/unified_gpu_compute/execution.rs:3180-3189 codescape-layout/src/abi.rs:87-95"]
        P4["the source of truth: SimParams static_assert and the kernel signatures<br/>visionclaw_unified.cu:118 visionclaw_unified.cu:460 visionclaw_unified.cu:918 visionclaw_unified.cu:981"]
        P1 --> P2 --> P3 --> P4
    end
    subgraph ROUTE["reachability"]
        direction TB
        R1["only the port 3001 nginx server has a /codescape/ location, upstream codescape port 4100<br/>nginx.dev.conf:56 nginx.dev.conf:74-77"]
        R2["the rust_backend upstream is port 4000 and src/ has no Codescape route<br/>nginx.dev.conf:44-45"]
        R3["the headset default base is port 4000, and _cs_base appends /codescape to it without XR_CODESCAPE_WS<br/>xr-client/scripts/graph_scene.gd:83 xr-client/scripts/graph_scene.gd:2973-2978"]
        R4["the live launch therefore sets XR_CODESCAPE_WS to port 3001 for Codescape alone<br/>docs/XR-client.md:307"]
        R1 --> R2 --> R3 --> R4
    end
    WIREG --> PTXG --> ROUTE
```

**What it shows.** Three couplings survive the extraction as hand-held copies: the wire (one crate, but a second encoder in the server), the PTX ABI (numbers and a parser on both sides), and the route (one nginx location). **Why it is this way.** ADR-0001 accepted a two-repository change for any V3 or PTX change as the cost of independence (`ADR-0001-extraction-from-visionclaw.md:77`).
**Debt (parallel):** `content_tag` exists twice byte for byte (`codescape-layout/src/ptx_source.rs:142`, `crates/visionclaw-gpu/src/ptx_policy.rs:295`) and the `.entry` arity parser twice (`codescape-layout/src/abi.rs:87`, `src/utils/unified_gpu_compute/execution.rs:3169`); only the FNV test vectors (`ptx_source.rs:138`) and VisionClaw's mirror test (`execution.rs:3184`) keep them aligned.
**Debt (parallel):** The VisionClaw server's V3 encoder `WireNodeDataItemV3` (`src/utils/binary_protocol.rs:43`) is a second implementation of the record `visionclaw-wire` publishes; it is checked against the crate's fixtures in tests (`src/utils/binary_protocol.rs:925`), not built from it.
**Open (risk):** VisionClaw uses `visionclaw-wire` by path (`visionclaw-protocol/Cargo.toml:18`), so an in-tree edit without a version bump would change VisionClaw's view of the "frozen" wire while Codescape keeps resolving the published 0.1.0 (`codescape/Cargo.toml:48`).
**Open (risk):** With only `XR_BACKEND_WS` set to port 4000, the headset's Codescape connection dials a path the Rust backend never routes (`xr-client/scripts/graph_scene.gd:2978`; `nginx.dev.conf:74`), so the LAN route is port 3001 unless port 4100 is published (`docker-compose.unified.yml:652`).
**Debt (loose end):** The submodule pin lags standalone Codescape: at `e3b76f6` ADR-0001 still reads `activation_status: inactive` (`ADR-0001-extraction-from-visionclaw.md:6`), while standalone `13e056d` records activation as live (so does standalone `main` `8401ff8` on 2026-11-21, at line 7 of its `docs/adr/ADR-0001-extraction-from-visionclaw.md`) and `d2c3c3b` carries the presence and provenance fixes VC-43 and VC-45 depend on.


## VC-39.9 Register at codescape e3b76f6, re-read at visionclaw bc6ac309e — the baseline's Jev cloud text now matches compose
```mermaid
flowchart TB
    subgraph SEC["OPEN: auth"]
        direction TB
        R1["OPEN until P6: the main port runs OpenAccess, reported honestly as auth open, while<br/>port 3001 /codescape/ is LAN-published in dev by owner decision<br/>codescape-server/src/auth.rs:120-124 codescape-server/src/routes/mod.rs:71 nginx.dev.conf:63-65"]
        R2["OPEN: /ws/presence shim accepts the Schnorr signature unverified, the claimed DID is only a label,<br/>bounds 64 members per room, 256 rooms<br/>codescape-server/src/xr_presence.rs:20-23 codescape-server/src/xr_presence.rs:67-69"]
        R3["TENSION: I8a egress allowlist and no-/vault are REJECTED as invariants, compose non-publication<br/>is not an egress boundary, open until P2 ships an egress test<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:82 ADR-2143-codescape-section-separate-workspace-and-port.md:144"]
        R1 --- R2 --- R3
    end
    subgraph JEVG["OPEN: Jev option and estate scene"]
        direction TB
        J1["TENSION: enabled in compose with the threshold left empty, so it defaults to 1.0, which accepts a valid offered command at confidence exactly 1.0;<br/>README states wiring and fallback tests only, no measured uplift; VisionClaw ADR-2148 is accepted / complete / live (docs/adr/ADR-2148-enable-local-typed-decisions.md:5-7)<br/>codescape-server/src/voice/jev.rs:181-186 codescape-server/src/voice/jev.rs:409-414 docker-compose.unified.yml:517 docker-compose.unified.yml:520-521 codescape/README.md:296<br/>CHANGED: the 2026-11-16 owner ruling set CODESCAPE_JEV_ALLOW_CLOUD to default 0 (docker-compose.unified.yml:518, docs/adr/ADR-2148-enable-local-typed-decisions.md:114),<br/>so under the compose defaults no utterance leaves (VC-39.2). The VisionClaw baseline now says the same, VISIONCLAW_JEV_ALLOW_CLOUD defaults to 0,<br/>docs/BASELINE-architecture.md:57-63"]
        J2["DEBT: the estate mounts default to an absolute host volume path, overridable only by CODESCAPE_ESTATE_ROOT<br/>docker-compose.unified.yml:575"]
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
        X2["P4 records partly landed XR support, including the registered /ws/presence shim<br/>A4.5 describes its handshake<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:114 codescape-server/src/routes/mod.rs:456 ADR-2143-codescape-section-separate-workspace-and-port.md:217-218"]
        X3["OPEN: /wss ignores nodePin, nodeUnpin and nodeDrag and there is no physics write, so the headset greys<br/>those controls (see VC-40.1); whether Codescape should honour drag and pin is undecided"]
        X1 --- X2 --- X3
    end
    subgraph EXT["OPEN: A5 extraction to DreamLab-AI/codescape, done in code, last step open"]
        direction TB
        E1["BLOCKER for crates.io: graphicle is a git dependency and crates.io refuses git dependencies, so codescape-ingest cannot be published until graphicle is<br/>codescape/Cargo.toml:53"]
        E2["OPEN: the last A5 step is unticked, Decision 1, Decision 7 and I2 are not yet amended and the governing docs are not updated, so the ADR text still describes crates/codescape and the build-compiled PTX<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:282"]
        E3["DONE: licence split, visionclaw-wire extracted, PTX from CODESCAPE_PTX_DIR, submodule mounted, I10 enforced, three crates published at 0.1.0<br/>ADR-2143-codescape-section-separate-workspace-and-port.md:274-281"]
        E4["DONE: the activity-sink hook is on agentbox main, ADR-2146<br/>activity-sink.cjs:5"]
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

**What it shows.** Successor to the frozen VC-39.7, re-read at visionclaw bc6ac309e and agentbox ca07b59, and at visionclaw a33927b16, where only line numbers moved; the codescape gitlink is still `e3b76f63e`, so every codescape anchor then was unchanged; at codescape `a9c407af4` (21 December 2026) the `jev.rs`, `routes/mod.rs`, `config.ts`, `llm.rs` and `xr_presence.rs` anchors are renumbered (`jev.rs` by formatting only) and the Loom and `?server=` entries of VC-39.2 and VC-39.5 describe the W4COVC-F1 and F2 hardening. The DRIFT in J1 is closed: VisionClaw PR #50 changed the baseline to say that `VISIONCLAW_JEV_ALLOW_CLOUD` defaults to 0 (`../project/docs/BASELINE-architecture.md:57-63`), as the compose defaults already did. Every other entry stands as recorded.
