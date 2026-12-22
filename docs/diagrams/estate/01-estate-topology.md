---
id: ES-01
title: Estate topology — substrates, network fabric, service ports, compose networks
area: estate
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [agentbox:ADR-2139, agentbox:ADR-2151, agentbox:ADR-2023, agentbox:ADR-2013, visionclaw:ADR-2027, visionclaw:ADR-2119, visionclaw:ADR-2025, agentbox:ADR-2009, agentbox:ADR-2012, agentbox:ADR-2062, agentbox:ADR-2034, agentbox:ADR-2104, agentbox:ADR-2096, agentbox:ADR-2098, agentbox:ADR-2140, agentbox:ADR-2149, visionclaw:ADR-2143]
sources:
  - ../project/.gitmodules
  - ../project/.gitignore
  - ../project/Cargo.toml
  - ../project/docker-compose.unified.yml
  - ../project/docker-compose.cloudflared.yml
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/docker-compose.override.yml
  - ../project/agentbox/docker-compose.browsercontainer.yml
  - ../project/agentbox/docker-compose.gui-tools.yml
  - ../project/agentbox/docker-compose.solid-pods.yml
  - ../project/agentbox/docker-compose.voice.yml
  - ../project/agentbox/docker-compose.xr-runtime.yml
  - ../project/agentbox/docker-compose.isaac-sim.yml
  - ../project/agentbox/docker-compose.speech-ming.yml
  - ../project/agentbox/docker-compose.android.yml
  - ../project/agentbox/docker-compose.openmed.yml
  - ../project/nginx.conf
  - ../project/nginx.dev.conf
  - ../project/nginx.production.conf
  - ../project/supervisord.dev.conf
  - ../project/supervisord.production.conf
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/CLAUDE.md
  - ../project/agentbox/skills/email-search/SKILL.md
  - ../project/agentbox/skills/browser/SKILL.md
  - ../project/agentbox/docs/adr/ADR-2140-vault-canonical-here-hp-is-a-loom-host.md
  - ../project/agentbox/docs/adr/ADR-2149-isaac-sim-sidecar.md
  - ../project/agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md
  - ../project/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md
  - ../project/agentbox/docs/developer/ecosystem.md
  - ../project/agentbox/docs/developer/native-pod-mesh.md
  - ../project/loom/README.md
  - ../project/loom/app/ontology-mcp/README.md
  - ../project/agentbox/docs/adr/ADR-2023-loom-facade.md
  - ../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md
  - ../project/agentbox/docs/adr/ADR-2013-loopback-publish-except-9096.md
  - ../project/docs/adr/ADR-2027-three-deployment-profiles.md
  - ../project/docs/adr/ADR-2025-cross-from-agentbox-closed-map.md
  - ../project/agentbox/lib/solid-pod-rs.nix
  - ../project/agentbox/flake.nix
  - ../project/agentbox/services/agentbox-mcp/src/main.rs
  - ../project/agentbox/services/agentbox-mcp/src/hub/mod.rs
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/agentbox/docs/GOVERNANCE-capabilities.md
  - ../project/agentbox/docs/PROTOCOL-registry.md
  - ../project/agentbox/docs/developer/economy-loop.md
  - ../project/agentbox/docs/proposals/sovereign-settlement.md
  - ../project/agentbox/scripts/ci/check-ports-loopback.mjs
  - ../project/agentbox/config/entrypoint-unified.sh
  - scripts/estate-health/roster.json
frozen: "2026-12-20. Estate topology was drawn around Agentbox's compose overlays, and Stratum replaced Agentbox as the agent runtime, so this topic is kept as a record at its stamps. Current equivalent: ES-16 (docs/diagrams/estate/16-estate-topology-stratum.md)."
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 06c2f701130aa94edf24a20f9f86de2131a0bcf4, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb}
---
## ES-01.1 Substrate map — the VisionClaw checkout's neighbourhood, not the whole estate
> **Superseded** by ES-16.1 at b192b4d (frozen at 4900ec6).

```mermaid
flowchart TB
    subgraph ONDISK["On disk in this checkout"]
        VC["VisionClaw (this repo)<br/>root: Cargo.toml, docker-compose.unified.yml"]
        AB["agentbox<br/>git submodule at agentbox/<br/>.gitmodules: url=github.com/DreamLab-AI/agentbox.git"]
        CS["codescape<br/>git submodule at codescape/ (ADR-2143 A5)<br/>.gitmodules:4-6: url=github.com/DreamLab-AI/codescape"]
    end
    VC -->|"embeds as submodule<br/>path=agentbox, .gitmodules:1-3<br/>no branch key — the pin is a bare gitlink"| AB
    VC -->|"second submodule, own repository and own Cargo workspace<br/>path=codescape, .gitmodules:4-6"| CS
    AB -.->|"VisionClaw gitlink at the stamp: 59b1aca1c, ten commits behind the agentbox stamp 06c2f7011<br/>81 files differ (git rev-list and git diff between the two)<br/>git ls-tree at the stamp; codescape gitlink: e3b76f63e"| ABPIN["submodule pin"]

    subgraph CRATE["Embedded as a Cargo dependency, not a checkout"]
        SPR["solid-pod-rs 0.5.0-alpha.22<br/>crates.io version, Cargo.toml:243<br/>feature solid-pod-embed (ADR-032 M3)"]
        SPRN["solid-pod-rs 0.5.0-alpha.24 workspace<br/>agentbox Nix pin, solid-pod-rs.nix:66<br/>rev eb22d216, actix-http and quinn-udp fixes on alpha.23, Jev gate kept<br/>solid-pod-rs.nix:68-72"]
    end
    VC -->|"Cargo dep: fs-backend, nip98-schnorr,<br/>did-nostr, quota, rate-limit"| SPR
    AB -->|"lib/solid-pod-rs.nix pin<br/>supervised solid-pod program on port 8484<br/>native-pod-mesh.md:3"| SPRN

    DIVSP["DIVERGENCE — CONSUMER PINS SPLIT AGAIN: VisionClaw compiles crates.io alpha.22<br/>(Cargo.toml:243-246), Agentbox builds alpha.24 from the workspace at eb22d216<br/>(solid-pod-rs.nix:66-72) for its supervised pod.<br/>Two delivery routes (registry crate, Nix git rev) still make two separate consumers;<br/>a source release does not prove activation.<br/>native-pod-mesh.md:3-4 still names alpha.15 and alpha.9,<br/>and its figure says alpha.17 (native-pod-mesh.md:30). See ES-08.1."]
    SPRN --> DIVSP
    SPR --> DIVSP

    subgraph EXTERNAL1["EXTERNAL: not checked out at repo root"]
        VF["EXTERNAL: VisionFlow<br/>Umbrella coordination canon<br/>ecosystem.md: pure canon, does NOT sign the relay"]
        NRF["EXTERNAL: nostr-rust-forum<br/>Forum kit — peer on relay mesh<br/>ecosystem.md: receives IS-Envelope, renders ACSP panels"]
        DAW["EXTERNAL: dreamlab-ai-website<br/>Branded deployment<br/>ecosystem.md: downstream consumer of forum kit"]
    end
    VC -->|"peer on relay mesh<br/>renders embodied agent loop (GPU/XR graph)"| NRF
    AB -->|"hosts code-as-harness<br/>NOT double-counted in identity mesh"| NRF
    NRF -.->|"operator overlay"| DAW
    VF -.->|"documentation/positioning only<br/>agentbox/docs/developer/ecosystem.md table"| VC
    VF -.-> AB

    NOTE1["SCOPE — the ecosystem document enumerates six repositories and five<br/>did:nostr mesh signers (VisionFlow is pure canon). This map also shows<br/>the separately extracted Codescape gitlink.<br/>agentbox/docs/developer/ecosystem.md and .gitmodules:4-6"]
    NOTE2["DIVERGENCE — six is NOT the estate. The enumeration the tree<br/>treats as canonical is scripts/estate-health/roster.json, which<br/>carries TWENTY-ONE rows and is the only one walked row by row<br/>(roster.json:3, rows at roster.json:5-25); sidestr-rs is row nine<br/>(roster.json:13). This map omits knowledgeGraph, sidestr-rs,<br/>visionGraph, vowl-wasm, loom, WasmVOWL, ontomark, ontomark-obsidian,<br/>visiontouch-rs, prose-sanitiser, diagram-ir, dream-engine, sealmap and visioncraft.<br/>Those edges are drawn in ES-11; the full<br/>enumeration conflict is catalogued in VF-08. This diagram concerns<br/>the dependencies and neighbourhood of the VisionClaw<br/>checkout, which is a different question from what the estate is."]
    NOTE1 -.-> VF
    NOTE2 -.-> VF
```

## ES-01.2 Network / compute fabric — gateway host, Loom-only connected node, retired-address trap
> **Superseded** by ES-16.8 at 7350f79 (frozen at 06c2f70).

```mermaid
flowchart LR
    subgraph ML["The gateway host (on the LAN)"]
        MLHOST["gateway host<br/>agentbox/skills/email-search/SKILL.md:98"]
        RECON["scripts/hp-loom-reconcile.sh, started in the background at every boot<br/>builds the committed vault HEAD and pushes the BUILT bundle<br/>agentbox/config/entrypoint-unified.sh:1222-1232<br/>agentbox/agentbox.toml:1230-1238"]
    end
    subgraph HP["The connected node (downstream, no LAN IP) — a Loom host only"]
        HPHOST["connected node<br/>agentbox/skills/email-search/SKILL.md:80"]
        LOOMFACADE["Loom façade port 8084<br/>colocated with the model on the connected node<br/>agentbox/skills/email-search/SKILL.md:80"]
        LOOMMODEL["loom-model container port 8085<br/>model swappable behind the façade<br/>the cited skill documents Qwen3.8-27B, not a live probe<br/>agentbox/skills/email-search/SKILL.md:95"]
    end
    MLHOST -->|"point-to-point 25 G rail, the gateway's NAT service DNATs the façade<br/>agentbox/skills/email-search/SKILL.md:98"| HPHOST
    HPHOST --> LOOMFACADE
    LOOMFACADE -->|"port 8085 HTTP delegates to the model<br/>agentbox/skills/email-search/SKILL.md:81"| LOOMMODEL
    MLHOST -->|"embeddings port 9997 on the gateway host<br/>bge models on xinference<br/>agentbox/skills/email-search/SKILL.md:112"| XINF["xinference port 9997"]
    RECON -->|"ssh push of a verified generation, never the vault<br/>docs/adr/ADR-2140-vault-canonical-here-hp-is-a-loom-host.md:121-132"| LOOMFACADE

    DEAD["RETIRED-ADDRESS TRAP — the old model host is dead<br/>agentbox/docs/adr/ADR-2023-loom-facade.md:100<br/>agentbox/skills/email-search/SKILL.md:98,212"]
    DEAD -.->|"never target — black-holes every synthesis<br/>while GET /health still answers"| LOOMFACADE

    GONE["RETIRED — the second agentbox that ran on the connected node, its docker-compose.hp.yml<br/>overlay and docs/developer/hp-peer-node.md were deleted by ADR-2140 D5, and its volumes<br/>and agentbox-core identity destroyed on 2026-10-13. No agentbox mesh peer remains.<br/>agentbox/docs/adr/ADR-2140-vault-canonical-here-hp-is-a-loom-host.md:139-145"]
    GONE -.-> HPHOST

    GEN["DOC-DRIFT re-opened — commit 2899b3b7e generalised the literal estate addresses out of<br/>the prose, e.g. the dead host written as a retired address at ADR-2023-loom-facade.md:100,<br/>but NOT out of every cited source: the manifest still states the Loom door address and the<br/>rail ssh target as literals (agentbox.toml:1239-1240), and ADR-2023's own re-verification<br/>log names the retired host (ADR-2023-loom-facade.md:399). This map uses placeholders only."]
    GEN -.-> HPHOST
```

**What it shows:** the gateway host and the connected node after the node was cut back to a single role, serving the Loom. The model container sits behind the façade, a boot-time reconcile pushes a built vault generation to it, and the dead model address stays the trap.

**Why it is this way:** ADR-2140 keeps the vault canonical on the gateway host and lets the connected node hold only a built generation, so nothing there can drift from the vault (`../project/agentbox/docs/adr/ADR-2140-vault-canonical-here-hp-is-a-loom-host.md:121-124`). The earlier second agentbox, with its own `did:nostr` identity, is gone.

**Drift:** the generalisation of literal estate addresses is incomplete. `[vault].loom_url` and `loom_host` are literal values (`../project/agentbox/agentbox.toml:1239-1240`), and the ADR-2023 re-verification log names the retired model host (`../project/agentbox/docs/adr/ADR-2023-loom-facade.md:399`). Closing it means projecting those values from the gitignored local layer and rewording the log entry.

## ES-01.3 Service and port map — publishes in the reviewed compose files
> **Superseded** by ES-16.2 at 1cef320 (frozen at 4900ec6).

```mermaid
flowchart TB
    subgraph vcstack["VisionClaw stack — docker-compose.unified.yml"]
        VCD["visionclaw_container<br/>profiles development, dev<br/>docker-compose.unified.yml:76,265-267"]
        VCP["visionclaw_prod_container<br/>profiles production, prod<br/>docker-compose.unified.yml:271,355-357"]
        LOOMB["loom-sidecar<br/>profile loom, docker-compose.unified.yml:406,476-477"]
        CFT["cloudflared-tunnel<br/>profile tunnel ONLY (ADR-2119)<br/>docker-compose.unified.yml:363,381-382"]
        CSV["codescape (ADR-2143 A5, standalone repository)<br/>profile codescape, opt-in with CODESCAPE=1<br/>docker-compose.unified.yml:487,682-683"]
    end
    subgraph abstack["agentbox stack — agentbox/docker-compose.yml"]
        ABC["agentbox container<br/>agentbox/docker-compose.yml:33"]
        RPG["ruvector-postgres<br/>agentbox/docker-compose.yml:13"]
    end
    subgraph sidecars["agentbox sidecar overlays"]
        BC["browsercontainer"]
        GT["gui-tools-service"]
        VCON["voice-console"]
        XRR["xr-runtime"]
        AND["agentbox-android"]
        OM["openmed"]
        ISA["isaac-sim (ADR-2149, staged)<br/>agentbox/docker-compose.isaac-sim.yml:20"]
        MING["ming-tts / ming-asr (experimental)<br/>agentbox/docker-compose.speech-ming.yml:41,75"]
    end

    VCD -->|"port 3001 nginx, host loopback by default<br/>docker-compose.unified.yml:247"| LOOPBACK
    VCD -->|"port 4000 Rust backend, host loopback by default<br/>VISIONCLAW_BIND=0.0.0.0 restores the LAN, docker-compose.unified.yml:246-248"| LOOPBACK
    VCP -->|"port 3001 only<br/>docker-compose.unified.yml:331"| EXT1["host"]
    LOOMB -->|"host port 8090 to container port 8080<br/>docker-compose.unified.yml:461"| EXT1
    CSV -->|"host loopback 127.0.0.1 port 4100 by default; port 4101 hook ingest stays on the compose network<br/>docker-compose.unified.yml:660-664"| LOOPBACK
    ABC -->|"port 9096 LAN — the ONLY 0.0.0.0 publish<br/>agentbox/docker-compose.yml:48"| EXT1
    ABC -->|"loopback ports 9090 9700 9091 8484 8888 5901 8080<br/>agentbox/docker-compose.yml:49-55"| LOOPBACK["loopback only"]
    RPG -->|"5432 internal"| ABC
    BC -->|"loopback by default: 5903 VNC / 8931 MCP SSE / host 9222 to container 9223 CDP<br/>AGENTBOX_SIDECAR_BIND moves all three, docker-compose.browsercontainer.yml:54-60"| LOOPBACK
    GT -->|"loopback by default: 5905 / 9876 / 9877, plus port 9881 DCC gateway on the container network only<br/>agentbox/docker-compose.gui-tools.yml:46-55"| LOOPBACK
    VCON -->|"0.0.0.0 8443 / 8444"| EXT1
    XRR -->|"loopback by default: 5904<br/>docker-compose.xr-runtime.yml:64"| LOOPBACK
    ISA -->|"no ports: block, port 9890 expose only<br/>agentbox/docker-compose.isaac-sim.yml:54-55"| LOOPBACK
    MING -->|"127.0.0.1 8911 and 127.0.0.1 8912<br/>agentbox/docker-compose.speech-ming.yml:47,81"| LOOPBACK
    AND -->|"127.0.0.1 5555"| LOOPBACK
    OM -->|"127.0.0.1 9093"| LOOPBACK

    INV["INVARIANT ADR-2013 — every compose publish binds 127.0.0.1<br/>unless it is on the SANCTIONED list, which now holds only port 9096<br/>and the two voice doors (check-ports-loopback.mjs:100-104).<br/>The System One proxy binds 0.0.0.0:8094 inside the container<br/>for the docker networks and publishes nothing (agentbox.toml:915-916,<br/>sanctioned at check-ports-loopback.mjs:749-754). The three unauthenticated<br/>sidecars left SANCTIONED: their host address may come only from<br/>AGENTBOX_SIDECAR_BIND with a loopback default (check-ports-loopback.mjs:97-98).<br/>DEBT: CI proves that default, not the deployed address<br/>(ADR-2013-loopback-publish-except-9096.md:558). see ES-10.8"]
    D1["NOT A DEFECT — browsercontainer maps host 9222 to container 9223<br/>by design (docker-compose.browsercontainer.yml:57-60, CDP proxy<br/>host 9222 to cdp-proxy.js 9223 to Chrome 9222, ADR-2207 D3). The host side<br/>is loopback 9222 by default and the browser skill names browsercontainer:9223<br/>in-network (browser/SKILL.md:33,38)<br/>— both correct, easy to misread as a conflict."]
    D2["EXTERNAL — Loom port 8084 façade and loom-model port 8085 run on<br/>the connected node, NOT in either compose file. xinference port 9997 and<br/>email-mcp-gateway port 8765 are likewise separate services on<br/>visionclaw_network, while the System One route is the agentbox proxy on port 8094, never published: the shared<br/>x-system-one-environment anchor gives VisionClaw, Loom and Codescape agentbox:8094<br/>(docker-compose.unified.yml:9,14,410,498), and since the 2026-11-16 owner ruling each<br/>JEV_ALLOW_CLOUD defaults to 0 (docker-compose.unified.yml:25,418,528); the laya systemone:8097 pins are gone.<br/>CONFIGURED: it takes effect when the new agentbox image is activated and those services are recreated. see ES-01.2 and ES-06.1"]

    LOOPBACK --> INV
    BC --> D1
    LOOMB --> D2
```

**Open:** the System One proxy bind (`0.0.0.0:8094`, `network = true`) is configured in the manifest (`../project/agentbox/agentbox.toml:915-916`) and the host services are pointed at it (`../project/docker-compose.unified.yml:9,410,498`), but it takes effect only when the new agentbox image is activated and those services are recreated; this source review does not establish the current running bind.

## ES-01.4 Docker networks and volumes — one external bridge joins both stacks
> **Superseded** by ES-16.6 at a33927b (frozen at 4900ec6).

```mermaid
flowchart TB
    subgraph net["visionclaw_network — external bridge, declared in BOTH stacks"]
        N1["docker-compose.unified.yml:694-697<br/>external true, name ${EXTERNAL_NETWORK:-visionclaw_network}"]
        N2["agentbox/docker-compose.override.yml:168-170<br/>alias visionclaw, external true"]
    end
    subgraph vcvol["VisionClaw volumes — docker-compose.unified.yml:699-747"]
        V1["loom-data — mirrored corpus generation<br/>docker-compose.unified.yml:707-708"]
        V2["visionclaw-data / visionclaw-logs<br/>docker-compose.unified.yml:711,718<br/>visionclaw-checkpoints, live Oxigraph checkpoints<br/>visionclaw-solid, the legacy dev Solid root<br/>docker-compose.unified.yml:713,715"]
        V3["npm-cache / cargo-cache / cargo-git-cache / cargo-target-cache<br/>docker-compose.unified.yml:722,725,728,731<br/>codescape-target / -cargo-cache / -cargo-git / -data, kept apart<br/>docker-compose.unified.yml:736-745"]
    end
    subgraph abvol["agentbox volumes"]
        W1["ruvector-pg-data / ruvector-data<br/>agentbox/docker-compose.yml:177,179"]
        W2["solid-data / sovereign-identities / agentbox-secrets<br/>agentbox/docker-compose.yml:181,183,185"]
        W3["code-harness-data / agentbox-events / consultations-data<br/>agentbox/docker-compose.yml:187,189,191"]
        W4["hf-cache / codeserver-config / telemetry-data<br/>agentbox/docker-compose.yml:195,207,193"]
        W5["nostr-relay-data / tailscale-state / opencode-store / local-home<br/>agentbox/docker-compose.yml:209,211,199,197<br/>AoE profile mount removed after archival<br/>(ADR-2153-session-plane-replaces-aoe.md:93-97),<br/>host-volume deletion is a post-rebuild operator step"]
        W6["codex-home (the whole ~/.codex, replacing a 512M tmpfs)<br/>and codex-packages, mounted at agentbox/docker-compose.yml:147-148,<br/>declared docker-compose.yml:201-204<br/>antigravity-state replaces the ~/.gemini tmpfs<br/>docker-compose.yml:149, declared :205-206"]
    end
    subgraph shared["Cross-container shared volumes"]
        S1["gui-tools-exchange — declared by the override AND by<br/>browsercontainer and gui-tools overlays, one pinned name<br/>(ADR-2207 D2), docker-compose.override.yml:192-193.<br/>Mounted at /home/devuser/exchange, the path every<br/>sidecar uses, gui-tools kept as an alias,<br/>docker-compose.override.yml:130-131. This is how the<br/>browser sidecar reads files this container writes."]
        S2["mad-workspace — EXTERNAL alias to<br/>multi-agent-docker_workspace, from the deprecated MAD stack"]
        S3["agent-workspace — EXTERNAL alias to the SAME<br/>multi-agent-docker_workspace volume, ADR-2114<br/>docker-compose.unified.yml:703-705. Mounted read-only at<br/>/vault in visionclaw_container, docker-compose.unified.yml:243,<br/>so CorpusSource::LocalDirectory ingest reads the vault without GitHub creds"]
    end

    N1 --- N2
    net --> vcvol
    net --> abvol
    net --> shared

    D1["DIVERGENCE — mad-workspace and agent-workspace are TWO local<br/>aliases for the SAME external volume, multi-agent-docker_workspace<br/>(deprecated MAD stack). agentbox mounts it read-write for the full<br/>project tree; VisionClaw's own compose now mounts the identical<br/>volume read-only at /vault (ADR-2114). Migration path off the<br/>legacy name is agentbox.sh migrate-workspace, after which the<br/>override should reference agentbox-workspace instead (Q43)."]
    INV["INVARIANT — the cargo-target-cache and cargo-*-cache volumes are<br/>why the DEV container can compile Rust on startup rather than<br/>in the image build. see ES-09"]

    S2 --> D1
    S3 --> D1
    V3 --> INV
```

## ES-01.5 Compose overlay composition — which file adds what
> **Superseded** by ES-16.3 at 1cef320 (frozen at 06c2f70).

```mermaid
flowchart LR
    BASE["agentbox/docker-compose.yml<br/>agentbox + ruvector-postgres"]
    OV["docker-compose.override.yml<br/>auto-applied — joins visionclaw_network,<br/>group_add 965 for the docker socket,<br/>mounts mad-workspace + gui-tools-exchange"]
    ISF["docker-compose.isaac-sim.yml<br/>opt-in headless physics sidecar, no ports (ADR-2149)"]
    SMF["docker-compose.speech-ming.yml<br/>experimental speech candidate, own compose project"]
    BCF["docker-compose.browsercontainer.yml<br/>GPU Chrome sidecar"]
    GTF["docker-compose.gui-tools.yml<br/>FHS GUI sidecar"]
    VF["docker-compose.voice.yml<br/>voice-console Caddy origin"]
    XF["docker-compose.xr-runtime.yml<br/>XR runtime + gdext build volumes"]
    SPF["docker-compose.solid-pods.yml<br/>cloudflared-pod tunnel"]
    ANF["docker-compose.android.yml"]
    OMF["docker-compose.openmed.yml"]

    BASE --> OV
    OV --> BCF
    OV --> GTF
    OV --> VF
    OV --> XF
    OV --> SPF
    OV --> ANF
    OV --> OMF
    OV --> ISF
    OV --> SMF

    N1["Every overlay declares the same external network under the<br/>local alias visionclaw, so all sidecars share one bridge."]
    N2["group_add 965 is the docker socket gid, docker-compose.override.yml:159-165.<br/>It reaches PID 1 and processes Docker starts directly; supervisord programs that<br/>drop to devuser do NOT get it — their access is the entrypoint chmod on the socket,<br/>which role_isolation turns off."]
    D1["resolved ADR-2013 — the voice overlay publishes port 8443 and<br/>port 8444 on 0.0.0.0 while the main compose publishes only port<br/>9096. Both voice doors sit on the CI-enforced SANCTIONED list<br/>(check-ports-loopback.mjs:102-103), beside the port 9096 ingress<br/>(check-ports-loopback.mjs:101) — decided exposures, not a breach. The browser,<br/>gui-tools and xr-runtime doors are no longer on that list and default to<br/>loopback (check-ports-loopback.mjs:97). see ES-10.8"]
    D3["DECLARED STATE — the manifest enables the voice plane.<br/>This source review does not establish current service health. agentbox.toml:2318-2319 sets [voice] enabled = true<br/>and calls it sidecar state with its own lifecycle; the two doors that<br/>stack publishes are sanctioned in CI (check-ports-loopback.mjs:102-103).<br/>The earlier revision of this node recorded the opposite tension — the<br/>manifest then declared the plane OFF while the doors stayed sanctioned."]
    D2["TRAP — a build launched from INSIDE this container resolves bind<br/>paths against the HOST filesystem and silently bakes stale code.<br/>Build only from the host shell. see ES-09"]

    VL["NO OVERLAY — Voicelink (ADR-2151) adds no compose file, port or supervisor program:<br/>voice-paned is a per-connection process reached over the operator's ssh login<br/>agentbox/agentbox.toml:2324-2329"]

    OV --> N1
    OV --> N2
    VF --> D1
    VF --> D3
    BASE --> D2
    VF -.-> VL
```

**Tension (status moved 2026-11-02):** at the previous agentbox stamp (`c57d9c0`) ADR-2151 read `decision_status: proposed`, `implementation_status: none`, `activation_status: inactive`. Its 2026-11-02 external review reconciliation moves implementation to `partial` because the source and the bake exist (`../project/agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md:5-7`, `../project/agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md:21`); the decision stays proposed and activation inactive, and the ADR says acceptance is not inferred from the enabled flag (`../project/agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md:21`), while the committed manifest sets `[voicelink] enabled = true` and `record_events = true` (`../project/agentbox/agentbox.toml:2335,2342`).

**Open:** Isaac Sim (ADR-2149) is `proposed`, `partial`, `staged`: the overlay exists but publishes no port and is gated by environment variables, not by the manifest (`../project/agentbox/docs/adr/ADR-2149-isaac-sim-sidecar.md:5-7,37`).

## ES-01.6 Repositories on disk — what is a checkout, what is a stub, what is external
> **Superseded** by ES-16.9 at b192b4d (frozen at 4900ec6).

```mermaid
flowchart TB
    subgraph real["Tracked WITH content at the repo root (git ls-tree at the stamp)"]
        R3["voice-stack/ — 2 tracked entries, README.md and console/<br/>git ls-tree at the stamp"]
        R4["loom/ — README.md + app/ontology-mcp/<br/>README says deployment notes only, no implementation (loom/README.md:3-4),<br/>yet app/ontology-mcp/ is a standalone stdio MCP server<br/>(ontology-mcp/README.md:3) with its npm cache committed beside it.<br/>The Rust loom-facade lives in the separate loom repo."]
        R5["vircadia-world/ — server/ only"]
        R6["codescape/ — a submodule gitlink, not tracked files<br/>.gitmodules:4-6, ADR-2143 A5"]
    end
    subgraph gone["Gitignored, not in the tracked tree at the stamp"]
        G1["JavaScriptSolidServer/ — .gitignore:22. legacy JS Solid server. see ES-08"]
        G2["nntp-stack/ — .gitignore:244"]
    end
    subgraph stub["Gitignored symlinks — .gitignore:240-242, NOT submodules"]
        S1["Kokoros symlink, dangling here, .gitignore:240"]
        S2["Whisper-WebUI symlink, dangling here, .gitignore:241"]
        S3["xinference symlink, dangling in this container<br/>live consumers: docker-compose.unified.yml:428,<br/>agentbox/docker-compose.yml:87"]
    end
    subgraph ext["EXTERNAL — not on disk in any form"]
        E1["EXTERNAL: nostr-rust-forum"]
        E2["EXTERNAL: dreamlab-ai-website"]
        E3["EXTERNAL: VisionFlow canon"]
        E4["EXTERNAL: solid-pod-rs — consumed as a crates.io pin<br/>and as an agentbox Nix pin, never as a checkout"]
    end

    WARN["INVARIANT for this diagram tree — a claim about an EXTERNAL<br/>repo may only assert what THIS repo's code or docs state.<br/>Nothing about their internals is asserted here."]
    D1["DOC-DRIFT — these three are NOT submodules and are absent from<br/>.gitmodules. They are untracked symlinks to host paths<br/>(.gitignore:240-242), dangling in this container. git ls-files<br/>returns nothing for any of them. xinference nonetheless has live<br/>compose consumers, so its absence is a broken link, not an<br/>unused stub. see VC-35.12 for the Kokoros/Whisper half."]
    D2["DIVERGENCE — loom/README.md records that a second Python<br/>implementation (app/{loom_facade,ontology_proxy,<br/>ontology_scaffold,loom_graph}.py, 1,727 lines) was DELETED<br/>2026-09-03 as a dead twin of the Rust facade. see ES-06.6"]

    stub --> D1
    R4 --> D2
    ext --> WARN
```

**Drift:** `loom/README.md` says the directory "no longer contains an implementation" (`../project/loom/README.md:3-4`), but the tracked tree still holds `loom/app/ontology-mcp/`, a standalone stdio MCP server for the ontology (`../project/loom/app/ontology-mcp/README.md:3`), with its `.npm-cache` committed beside it. Closing it means moving or deleting that server and untracking the cache, or saying in the README that it remains.

## ES-01.7 The MCP hub is a boot-order dependency, and ADR-2104 closed the false-RUNNING gap
> **Superseded** by ES-16.10 at 1cef320 (frozen at 06c2f70).

```mermaid
sequenceDiagram
    autonumber
    participant SUP as supervisord program block<br/>agentbox/flake.nix:3563
    participant MAIN as Hub subcommand<br/>agentbox/services/agentbox-mcp/src/main.rs:46
    participant WAIT as wait_for_config<br/>agentbox/services/agentbox-mcp/src/hub/mod.rs:252
    participant SERVE as serve<br/>agentbox/services/agentbox-mcp/src/hub/mod.rs:292
    participant MAN as agentbox.toml resources.mcp_hub, projected to mcp-hub.json<br/>agentbox/agentbox.toml:1691

    SUP->>MAIN: agentbox-mcp hub --config /run/agentbox/mcp-hub.json<br/>--bind --wait-config-secs 120, flake.nix:3564
    MAIN->>SERVE: hand the wait budget over, main.rs:101
    Note over MAIN: The budget is a CLI argument, default 120 seconds,<br/>main.rs:59-60, and the supervisor block passes 120<br/>explicitly, flake.nix:3564. A BOUNDED wait, not indefinite.
    SERVE->>WAIT: poll for the projection, hub/mod.rs:297
    loop every 500 ms until the file exists
        WAIT->>WAIT: log progress every 15 s, hub/mod.rs:283-285
    end
    alt the projection never arrives
        WAIT-->>SERVE: bail naming the path and asking whether the<br/>bootstrap program is projecting it, hub/mod.rs:275-281
    else the projection is there
        SERVE->>MAN: load the config and read the server list
        MAN-->>SERVE: eight hub-routed servers, agentbox.toml:1695-1698
        SERVE->>SERVE: refuse any non-loopback bind, hub/mod.rs:300-301
        SERVE->>SERVE: log each registered server, hub/mod.rs:305-307,<br/>then bind the listener, hub/mod.rs:308
    end
    Note over SUP,MAN: INVARIANT — the hub is loopback only and refuses to<br/>start on any other bind, hub/mod.rs:300-301 (ADR-2034 §2).
    Note over SUP,WAIT: resolved ADR-2104 — startsecs=130, flake.nix:3570, is<br/>deliberately LONGER than the 120s wait budget, so a missing<br/>projection is now a FAILED START: autorestart=unexpected and<br/>startretries=2, flake.nix:3569,3571, park the program FATAL<br/>instead of the old autorestart=true + startsecs=2 reading<br/>RUNNING for days over an unbound port, flake.nix:3557-3562.
    Note over MAN: Eight servers ride the hub (was nine at an earlier<br/>revision), so this one program is the first check when<br/>several MCP servers refuse connections at once,<br/>agentbox.toml:1695-1698. see AB-09
```

## ES-01.8 The four governing documents and the proposed settlement sections they now carry
> **Superseded** by ES-16.11 at 1cef320 (frozen at 06c2f70).

```mermaid
flowchart TB
    subgraph LIVE["Live compliance surface — unchanged by the settlement pack"]
        BC["BASELINE-container 0.5.20<br/>agentbox/docs/BASELINE-container.md:4"]
        IG["INGRESS-identity 0.2.9<br/>agentbox/docs/INGRESS-identity.md:4"]
        GC["GOVERNANCE-capabilities 0.6.20<br/>agentbox/docs/GOVERNANCE-capabilities.md:4"]
        PR["PROTOCOL-registry, proposed governing surface<br/>agentbox/docs/PROTOCOL-registry.md:3"]
    end

    PRD["PROPOSED — PRD-024 sovereign settlement<br/>agentbox/docs/developer/economy-loop.md:249<br/>the chain is the sole value instrument"]

    PRD -->|"sidechain manifest block, sidestr programs,<br/>rust-bitcoin accepted, three proposed invariants<br/>BASELINE-container.md:32"| BC
    PRD -->|"three domain-separated keys, kind 38420,<br/>a second Multikey in the DID document<br/>INGRESS-identity.md:18"| IG
    PRD -->|"every settlement passes payment_settlement,<br/>durable budget, fail-closed, anchor-not-seal<br/>GOVERNANCE-capabilities.md:28"| GC
    PRD -.->|"the kind table gains the chain-plane kinds"| PR

    FED["PROPOSED 2026-10-30 — ADR-2162 data-space federation section<br/>(VisionClaw ADR-2161): [mesh] sole reader, pinned peers,<br/>a node federation key and the dataspace URN crossing, not live<br/>agentbox/docs/PROTOCOL-registry.md:247"]
    FED -.->|"a second proposed section; the rows above it are unchanged,<br/>agentbox/docs/PROTOCOL-registry.md:249"| PR

    RET["RETIRED — Lightning-first is superseded. x402 and l402<br/>classify but stay payable false permanently, and Lightning<br/>may return only as a bridge on-ramp<br/>agentbox/docs/developer/economy-loop.md:143"]
    PRD --> RET

    INV["INVARIANT — every one of these amendments is recorded in a<br/>clearly marked PROPOSED section and the Invariants compliance<br/>surface above it is unchanged. BASELINE-container.md:32,<br/>INGRESS-identity.md:18 and GOVERNANCE-capabilities.md:28 each<br/>say so in their own changelog entry. The proposed sections<br/>are not live; only the interim testnet producer, mirror and<br/>faucet are now supervised under the sidechain gates,<br/>BASELINE-container.md:27,284, with no sidestr-node, bridge<br/>or port 9097 bind. The ADR-2097 sidestr pay402 rail is accepted<br/>and staged, economy-loop.md:143."]
    BC --> INV
    IG --> INV
    GC --> INV

    LEDG["DIVERGENCE as recorded — the settlement pack enumerates THREE independent<br/>did:nostr-keyed sats ledgers, none synced, sovereign-settlement.md:61.<br/>That row is the pack's starting state, not a current count; what each<br/>ledger has since become is traced in ES-03.9 and ES-08"]
    PRD --> LEDG
```
