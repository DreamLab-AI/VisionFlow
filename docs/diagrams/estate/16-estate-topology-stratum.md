---
id: ES-16
title: Estate topology after Agentbox — the Stratum node, VisionClaw's stack, the forum on Workers, the Loom, the roster
area: estate
governing:
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - ../stratum/docs/design/ADR.md
  - ../project/docs/BASELINE-architecture.md
adrs: [visionflow:ADR-2026, visionclaw:ADR-2027, visionclaw:ADR-2114, visionclaw:ADR-2119, visionclaw:ADR-2143]
sources:
  - scripts/estate-health/roster.json
  - docs/architecture/repository-map.md
  - docs/diagrams/agentbox-to-stratum.md
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/compose.egress.yml
  - ../stratum/deploy/compose.memory.yml
  - ../stratum/deploy/compose.federation.yml
  - ../stratum/deploy/compose.pods-only.yml
  - ../stratum/deploy/tenant-compose.yml
  - ../stratum/deploy/tenant-compose.workspace.yml
  - ../stratum/deploy/tenant-compose.egress.yml
  - ../stratum/deploy/tenant-compose.projects.yml
  - ../stratum/deploy/host/stratum-hub.service
  - ../stratum/deploy/host/stratum-gateway.service
  - ../stratum/deploy/host/stratum-egress-proxy@.service
  - ../stratum/deploy/examples/hub.example.toml
  - ../stratum/deploy/gcpu/loom-routes.toml
  - ../stratum/deploy/gcpu/loom-tools.profile.inc.toml
  - ../stratum/deploy/gcpu/README.md
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-hub/src/main.rs
  - ../stratum/crates/stratum-hub/src/hub.rs
  - ../stratum/crates/stratum-hub/src/lib.rs
  - ../stratum/crates/stratum-skills/src/project.rs
  - ../stratum/crates/stratum-skills/src/hub.rs
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/design/agentbox-retirement.md
  - ../project/.gitmodules
  - ../project/.gitignore
  - ../project/docker-compose.unified.yml
  - ../project/docker-compose.cloudflared.yml
  - ../project/docs/BASELINE-architecture.md
  - ../project/loom/README.md
  - ../project/loom/app/ontology-mcp/README.md
  - ../loom/README.md
  - ../loom/deploy/compose.profile-a.yml
  - ../loom/deploy/compose.profile-b.yml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/auth-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/pod-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/preview-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/relay-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/search-worker.wrangler.toml
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
verified_commit: {stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379, visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, loom: 7350f79ca6f12aa4619b9114796c1a92ec48f5d9, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
---
## ES-16.1 Substrate map — the repositories the estate topology draws today
```mermaid
flowchart TB
    ROST["Estate roster: 21 repository rows<br/>scripts/estate-health/roster.json:5-25<br/>surfaces :27-61, registries :62-89<br/>Agentbox is not on it, repository-map.md:40"]
    VF["VisionFlow: canon, release machinery<br/>roster.json:5, repository-map.md:20"]
    ST["Stratum: the agent runtime, public<br/>roster.json:25, repository-map.md:22<br/>ADR-2026-agentbox-to-stratum.md:34"]
    DS["dreamlab-stratum: DreamLab's own node profile,<br/>providers, sidecars, jobs. Private, not on the roster<br/>repository-map.md:23, ADR-2026-agentbox-to-stratum.md:77"]
    SE["sidestr-estate: chain operations, private<br/>took over Agentbox config/sidechain<br/>repository-map.md:34, agentbox-to-stratum.md:39"]
    VC["VisionClaw: GPU engine, reasoner, broker<br/>roster.json:6, repository-map.md:21<br/>own compose stack, see ES-16.5"]
    NRF["nostr-rust-forum: forum kit on Cloudflare Workers<br/>roster.json:8, repository-map.md:25<br/>see ES-16.7"]
    DAW["dreamlab-ai-website: branded deployment<br/>roster.json:9, repository-map.md:26"]
    LOOM["loom: grounding facade<br/>roster.json:10, repository-map.md:32<br/>see ES-16.8"]
    AB["agentbox: retired runtime, private, history<br/>repository-map.md:36<br/>agentbox-to-stratum.md:7 counts 47 topics frozen"]
    CS["codescape: extracted code-graph view<br/>roster.json:22, repository-map.md:47"]

    ST -->|"published node crates in the forum client core<br/>repository-map.md:25"| NRF
    DS -.->|"DreamLab's deployment of Stratum<br/>repository-map.md:23"| ST
    NRF -->|"kit built at a pinned sha by the website<br/>workers-deploy.yml:42, deploy.yml:139"| DAW
    VC -->|"hosts the loom sidecar profile<br/>docker-compose.unified.yml:395,466-467"| LOOM
    ST -->|"gateway route to the Loom, member grant<br/>deploy/gcpu/loom-routes.toml:11-13,31-34"| LOOM
    VC -->|"codescape submodule, .gitmodules:4-6"| CS
    VC -.->|"agentbox submodule still declared, .gitmodules:1-3"| AB
    AB -.->|"replaced by"| ST
    SE -.->|"chain operations left Agentbox"| AB
    VF -.->|"enumerates the estate in roster order"| ROST

    D1["DOC-DRIFT: the roster describes dream-engine as a fork of<br/>ruvnet/dream-machine (roster.json:20) while the repository map<br/>says it is not a fork and the roster wording is wrong<br/>(repository-map.md:44). see ES-11"]
    D2["EXTERNAL: dreamlab-stratum and sidestr-estate have no<br/>repository key in the diagram generator, so they are named here<br/>and located by the mapping table, agentbox-to-stratum.md:31,39-43"]
    ROST --> D1
    DS --> D2
```

**Drift:** the roster row for dream-engine still says "fork of ruvnet/dream-machine" (`scripts/estate-health/roster.json:20`); the repository map records that it is not a fork and calls that wording wrong (`docs/architecture/repository-map.md:44`). The roster is the file the nightly collector reads, so the published snapshot carries the wrong role text.

## ES-16.2 A Stratum node project — services, ports and networks in deploy/compose.yml
```mermaid
flowchart TB
    subgraph HOST["host loopback only"]
        P1["port 7460 administrator<br/>deploy/compose.yml:99"]
        P2["port 7461 tenants<br/>deploy/compose.yml:194"]
    end
    subgraph EDGE["edge networks, no masquerade"]
        NE["node-edge<br/>deploy/compose.yml:451-453"]
        GE["gate-edge<br/>deploy/compose.yml:448-450"]
    end
    subgraph INT["internal networks"]
        NP["node-pod<br/>deploy/compose.yml:444"]
        GP["gate-pod<br/>deploy/compose.yml:442"]
        PG["proxy-gate<br/>deploy/compose.yml:446"]
    end
    NODE["node, the controller<br/>deploy/compose.yml:63<br/>listener alias node-admin-listener port 7460, :84"]
    GATE["gate<br/>deploy/compose.yml:168<br/>member listener port 7461, :184<br/>proxy listener port 7462, :187"]
    PROXY["proxy, the pod proxy<br/>deploy/compose.yml:213, network :241"]
    POD["pod, the Solid pod server, no published port<br/>deploy/compose.yml:243, listens port 3000, :261"]
    SIGNER["signer, no network at all<br/>deploy/compose.yml:135, network_mode none :143<br/>admin socket :153, app socket :155"]
    RUNNER["runner, other project and other daemon<br/>deploy/tenant-compose.yml:42-45<br/>network_mode none, :65"]
    ONES["one-offs behind profiles: restore, signer-recipients,<br/>keymove, purge<br/>deploy/compose.yml:281,321,344,373"]

    P1 --> NE --> NODE
    P2 --> GE --> GATE
    NODE -->|"dials pod, never the reverse<br/>deploy/compose.yml:90-91"| NP --> POD
    GATE --> GP --> POD
    PROXY --> PG --> GATE
    NODE -.->|"unix sockets in the run volume, gate mounts it read-only<br/>deploy/compose.yml:106,199"| GATE
    NODE -.->|"signer-admin volume, read-only in the node<br/>deploy/compose.yml:110,165"| SIGNER
    PROXY -.->|"signer-app socket<br/>deploy/compose.yml:231"| SIGNER
    NODE -.->|"runner bridge, read-only bind<br/>deploy/compose.yml:120-125"| RUNNER

    INV["INVARIANT: ports are published on 127.0.0.1 only and the<br/>comment forbids changing the prefix (deploy/compose.yml:7-9).<br/>The controller refuses a non-loopback listen address unless<br/>--bind-private-network is given (stratum-controller/src/main.rs:96-97).<br/>Gate and node share no network, so the gate cannot reach the<br/>administrator API (deploy/compose.yml:431-433).<br/>No depends_on, so stopping the node leaves gate and pod up<br/>(deploy/compose.yml:30-38)."]
    HARD["INVARIANT: node, signer, gate, proxy and pod share one hardening anchor:<br/>read-only root, cap_drop ALL, no-new-privileges<br/>deploy/compose.yml:52-60"]
    INV -.-> NODE
    HARD -.-> GATE
```

**Invariant:** the node's ports bind loopback and the networks are split so each pair of services that has no reason to talk shares none (`../stratum/deploy/compose.yml:409-436`). This replaces the Agentbox rule that every publish is loopback except port 9096 (frozen in ES-01.3).

## ES-16.3 Overlays and the tenant project — which file adds what
```mermaid
flowchart LR
    BASE["deploy/compose.yml<br/>node, signer, gate, proxy, pod"]
    TEN["deploy/tenant-compose.yml:42-45<br/>runner only, tenant daemon"]
    EGR["deploy/compose.egress.yml:53<br/>egress-jobs, target :57<br/>the one service with a route out<br/>network egress-out :89,94-95"]
    MEM["deploy/compose.memory.yml:7<br/>ruvector-postgres, image pinned by digest :8<br/>memory-net internal :28-29"]
    FED["deploy/compose.federation.yml:42-43<br/>CA flag, federation bridge :71-73<br/>administrator alias moved there :64-69"]
    PO["deploy/compose.pods-only.yml:34<br/>node command replaced<br/>proxy parked behind a profile :75-77"]
    TW["deploy/tenant-compose.workspace.yml:62-67<br/>workspace root and slots"]
    TE["deploy/tenant-compose.egress.yml:37-45<br/>egress bridge for the runner"]
    TP["deploy/tenant-compose.projects.yml:37-44<br/>project mounts file, read-only"]

    BASE --> EGR
    BASE --> MEM
    BASE --> FED
    BASE --> PO
    TEN --> TW
    TEN --> TE
    TEN --> TP

    INV["INVARIANT: with the egress overlay absent no node process has<br/>a route out (compose.egress.yml:7-11), and the overlay mounts<br/>no key, signer socket or lease bridge (compose.egress.yml:13-22)"]
    GONE["GAP: the Agentbox sidecar overlays (browser, gui-tools, voice,<br/>XR, Android, OpenMed, Isaac Sim, speech) are not Stratum overlays.<br/>Media and GPU providers moved to dreamlab-stratum<br/>agentbox-to-stratum.md:35, overlays to Stratum at :16"]
    DEBT["DEBT: the pods-only node command and volumes are hand copies<br/>of the base file, kept in step by a cargo test<br/>deploy/compose.pods-only.yml:27-30"]
    EGR -.-> INV
    PO -.-> DEBT
    BASE -.-> GONE
```

## ES-16.4 Workspace container and the host services it reaches by socket
```mermaid
flowchart TB
    subgraph TD["tenant daemon, rootless"]
        RUN["runner builds each container itself<br/>deploy/tenant-compose.yml:7-10<br/>daemon socket bind :90-94"]
        WS["workspace container, one per member<br/>workspace_spec, stratum-runner/src/profile.rs:504<br/>network none :563, cap_drop ALL :561, read-only root :560<br/>name stratum-node-ws-owner-generation :334-341"]
    end
    subgraph HOSTSVC["host services, systemd units"]
        HUB["stratum-hub, root, sockets for stdio MCP servers<br/>deploy/host/stratum-hub.service:42,49<br/>config /etc/stratum/hub.toml, host only :4"]
        GW["stratum-gateway, holds model keys, per-member socket<br/>deploy/host/stratum-gateway.service:31-32,64<br/>outbound only to hosts its routes name :24"]
        EGP["stratum-egress-proxy per instance, allowlisting CONNECT<br/>deploy/host/stratum-egress-proxy@.service:4-7,35"]
        MEMS["memory: RuVector Postgres, tenant database,<br/>reached only through that tenant's memory socket<br/>deploy/compose.memory.yml:2-4"]
    end
    SOCKS["WorkspaceSockets: egress :439, memory :442,<br/>gateway :446, sidecar dir :453, cdi_devices :483 (opt-in GPU, none by default),<br/>project mounts :487<br/>stratum-runner/src/profile.rs:436"]

    RUN --> WS
    SOCKS --> WS
    WS -->|"hub sockets, socket_dir<br/>deploy/examples/hub.example.toml:15"| HUB
    WS -->|"/run/gateway, profile.rs:360"| GW
    WS -->|"egress socket"| EGP
    WS -->|"memory socket"| MEMS
    RUN -.->|"project mounts named to the daemon, never mounted in the runner<br/>deploy/tenant-compose.projects.yml:10-12"| WS

    TEN1["TENSION: hub resident children are shared by every client<br/>stratum-hub/src/lib.rs:10-11, yet the retirement plan allows file<br/>credentials in hub servers only while the node has one member<br/>agentbox-retirement.md:46. The controller never refers to the hub<br/>(git grep hub in stratum-controller/src at the stamp finds nothing)"]
    HUB --> TEN1
```

**Tension:** a second member could be admitted to a node whose hub servers hold file credentials; the rule against it (`../stratum/docs/design/agentbox-retirement.md:46`) is a procedure, not a check in the controller. Agentbox's single supervisord tree has no counterpart to these separate services (`docs/diagrams/agentbox-to-stratum.md:12`).

## ES-16.5 VisionClaw's compose stack — services, profiles and published ports at a33927b
```mermaid
flowchart TB
    subgraph VCS["docker-compose.unified.yml, network visionclaw_network"]
        DEV["visionclaw, container visionclaw_container<br/>profiles development, dev<br/>docker-compose.unified.yml:76,255-257"]
        PROD["visionclaw-production, visionclaw_prod_container<br/>profiles production, prod<br/>docker-compose.unified.yml:260-261,345-347"]
        TUN["cloudflared, only under profile tunnel<br/>docker-compose.unified.yml:352,371-372<br/>no published port"]
        LM["loom, image loom:rust, profile loom<br/>docker-compose.unified.yml:395-397,466-467"]
        CSC["codescape, profile codescape<br/>docker-compose.unified.yml:476,670-671"]
    end
    HL["host loopback by default"]
    HA["host, every interface (no bind prefix)"]

    DEV -->|"port 3001 nginx and port 4000 API,<br/>VISIONCLAW_BIND defaults 127.0.0.1<br/>docker-compose.unified.yml:236-238"| HL
    PROD -->|"port 3001 only<br/>docker-compose.unified.yml:319-321"| HA
    LM -->|"host port 8090 to container port 8080, LOOM_BIND defaults 127.0.0.1<br/>docker-compose.unified.yml:451"| HL
    CSC -->|"port 4100, CODESCAPE_PUBLISH_ADDR defaults 127.0.0.1<br/>docker-compose.unified.yml:652<br/>ingest port 4101 is env only, :490"| HL
    TUN -->|"reaches the container by alias visionclaw-server<br/>docker-compose.cloudflared.yml:3-8"| PROD

    INV["INVARIANT: the tunnel profile is the only start of cloudflared in<br/>this file, and a LAN-only host never starts it<br/>(docker-compose.unified.yml:349-351). The standalone file does the<br/>same job outside profiles (docker-compose.cloudflared.yml:14-23)."]
    NOTE["DIVERGENCE: dev publishes loopback by default (docker-compose.unified.yml:236-238)<br/>but the production service writes its port with no bind prefix<br/>(docker-compose.unified.yml:321), so it listens on every host<br/>interface unless a firewall or the tunnel decision<br/>(docker-compose.unified.yml:349-351) narrows it. ADR-2119, ADR-2027"]
    TUN --> INV
    PROD --> NOTE
```

## ES-16.6 VisionClaw's network and volumes — and the Agentbox names it still carries
```mermaid
flowchart TB
    NET["visionclaw_network, external bridge<br/>name from EXTERNAL_NETWORK<br/>docker-compose.unified.yml:683-685<br/>declared once in this stack, and by the standalone tunnel file<br/>docker-compose.cloudflared.yml:30-33"]
    subgraph VOL["named volumes"]
        V1["visionclaw-data, -checkpoints, -solid, -logs<br/>docker-compose.unified.yml:699-708"]
        V2["loom-data<br/>docker-compose.unified.yml:695-697"]
        V3["npm, cargo and cargo-target caches<br/>docker-compose.unified.yml:710-721"]
        V4["codescape-target, -cargo-cache, -cargo-git, -data<br/>docker-compose.unified.yml:724-735"]
    end
    AW["agent-workspace, external, named multi-agent-docker_workspace<br/>docker-compose.unified.yml:691-693<br/>mounted read-only at /vault in the dev service, :233 (ADR-2114)"]
    SO["System One endpoint defaults to http://agentbox port 8094<br/>docker-compose.unified.yml:8-9, shared by loom :400 and codescape :488"]
    MCP["MCP and orchestrator hosts default to agentic-workstation<br/>docker-compose.unified.yml:37-38,46-47"]
    PM["codescape path map keeps /home/devuser/workspace paths<br/>docker-compose.unified.yml:512<br/>and mounts stratum/ subdirectories, :562-567,<br/>but the tracked tree at the stamp has no stratum/ directory"]

    NET --- VOL
    NET --- AW

    D1["DOC-DRIFT: the stack still names Agentbox and the old multi-agent stack.<br/>Agentbox is retired and private (repository-map.md:36),<br/>/home/devuser/workspace was an Agentbox container path that does not<br/>exist in a Stratum workspace (repository-map.md:14), and System One moved<br/>to dreamlab-stratum providers/system-one (agentbox-to-stratum.md:57)"]
    O1["OPEN: nothing recorded says which Stratum component now fills the<br/>agent-workspace volume that VisionClaw reads at /vault.<br/>This diagram shows only the read side (docker-compose.unified.yml:233)"]
    SO --> D1
    MCP --> D1
    PM --> D1
    AW --> O1
```

**Drift:** the stack still defaults to retired Agentbox hosts and paths (`../project/docker-compose.unified.yml:9,37-38,512`); Closing it means retargeting the System One endpoint and the MCP hosts, or removing them.

**Open:** the compose build instructions for the Loom still use the Agentbox build context `/home/devuser/workspace` (`../project/docker-compose.unified.yml:393`, and `../loom/deploy/compose.profile-a.yml:7`), a path `docs/architecture/repository-map.md:14` says does not exist in a Stratum workspace.

## ES-16.7 The forum on Cloudflare Workers — kit workers, DreamLab overrides and who deploys them

> **Superseded** by ET-15.1 at 275c02b (frozen at 3eb8575c485e).

```mermaid
flowchart LR
    subgraph KIT["nostr-rust-forum, kit wrangler files (placeholder values)"]
        KA["nostr-bbs-auth-api<br/>nostr-bbs-auth-worker/wrangler.toml:1<br/>D1 DB :8-10, RELAY_DB :17-18, KV SESSIONS :26-27,<br/>POD_META :33-34, R2 PODS :46-48"]
        KP["nostr-bbs-pod-api<br/>nostr-bbs-pod-worker/wrangler.toml:1<br/>R2 PODS :8-10, KV POD_META :15-17,<br/>cron hourly :53"]
        KV["nostr-bbs-link-preview<br/>nostr-bbs-preview-worker/wrangler.toml:1<br/>KV RATE_LIMIT :8-9"]
        KR["nostr-bbs-relay<br/>nostr-bbs-relay-worker/wrangler.toml:1<br/>Durable Object NostrRelayDO :153-155, D1 :138-140,<br/>cron every five minutes :163, mesh standalone :133"]
        KS["nostr-bbs-search-api<br/>nostr-bbs-search-worker/wrangler.toml:1<br/>AI :11-12, R2 VECTORS :14-16, KV SEARCH_CONFIG :18-19"]
    end
    subgraph DL["dreamlab-ai-website, forum-config/deploy overrides"]
        OA["dreamlab-auth-api-v2<br/>auth-worker.wrangler.toml:4"]
        OP["dreamlab-pod-api-v2<br/>pod-worker.wrangler.toml:3"]
        OV["dreamlab-link-preview-v2, service bindings to pod :26-28<br/>and relay :30-32<br/>preview-worker.wrangler.toml:2"]
        OR["dreamlab-nostr-relay-v2<br/>relay-worker.wrangler.toml:4, Durable Object :59-60"]
        OS["dreamlab-search-api-v2<br/>search-worker.wrangler.toml:9"]
    end
    WD["workers-deploy.yml:16-18 manual dispatch only<br/>matrix auth, pod, preview :67-75<br/>copies the override over the kit file :93<br/>kit pinned by KIT_REF :42"]
    PG["deploy.yml:1-8 builds the React site and the Leptos forum client<br/>to GitHub Pages under /community/, KIT_REF :139"]
    HAND["relay: deployed by hand from a container with a scoped token<br/>workers-deploy.yml:10-11, relay-worker.wrangler.toml:1-2"]
    NONE["search: not provisioned on v2, not deployed<br/>workers-deploy.yml:12-14"]

    KA --> OA
    KP --> OP
    KV --> OV
    KR --> OR
    KS --> OS
    OA --> WD
    OP --> WD
    OV --> WD
    OR --> HAND
    OS --> NONE
    OV -->|"POD_V2 and PREVIEW_RELAY"| OP
    OV --> OR

    INV["INVARIANT: the kit sha in the workers workflow (workers-deploy.yml:42)<br/>and the Pages workflow (deploy.yml:139) is the same sha, and it is the<br/>nostr-rust-forum stamp of this topic, 9b551c1"]
    WD -.-> INV
    PG -.-> INV
```

**Open:** the relay worker's wrangler header says it is deployed "from this container" with a scoped token and never by the workflow (`../dreamlab-ai-website/forum-config/deploy/relay-worker.wrangler.toml:1-2`); the container is not named, and Agentbox, the container that role was written in, is retired (`docs/architecture/repository-map.md:36`). Where the relay is deployed from under Stratum is not recorded.

## ES-16.8 The Loom and its model path — façade ports and the Stratum gateway routes
```mermaid
flowchart LR
    subgraph LOOMREPO["loom repository, deployment profiles"]
        PA["profile A: host network, façade port 8084<br/>deploy/compose.profile-a.yml:21,23<br/>model behind it on host loopback port 8085, :70"]
        PB["profile B: sidecar on visionclaw_network, port 8080<br/>deploy/compose.profile-b.yml:17-20,22<br/>model service loom-model port 8085, :40"]
    end
    VCL["VisionClaw loom service is the profile B shape<br/>docker-compose.unified.yml:401 LOOM_FACADE_PORT 8080, :402 profile b<br/>image built on the host, :389-393"]
    subgraph GWR["Stratum gateway routes, deploy/gcpu/loom-routes.toml"]
        R1["loom-routes.toml:2-4 route house to loopback port 8085"]
        R2["loom-routes.toml:11-13 route loom to loopback port 8084"]
        R3["loom-routes.toml:31-34 route loom-tools, api mcp, port 8084 path /mcp<br/>five corpus tools listed :41"]
    end
    MEMB["member workspace, no network<br/>gateway socket mounted at /run/gateway<br/>stratum-runner/src/profile.rs:362"]
    FEAT["profile feature loom-tools requires the gateway socket<br/>and writes one http MCP server into each harness<br/>deploy/gcpu/loom-tools.profile.inc.toml:10-12,20-24"]

    PB --- VCL
    PA --> R2
    PB -.-> R3
    MEMB -->|"granted per member and per route<br/>deploy/gcpu/loom-routes.toml:25-28"| R2
    MEMB --> R3
    FEAT --> MEMB

    GAP["GAP: Agentbox pushed a built vault generation to the Loom host at<br/>every boot (frozen in ES-01.2). Boot-time reconciliation of outside<br/>state is on the list Stratum deliberately does not carry<br/>(ADR-2026-agentbox-to-stratum.md:47). The Loom README leaves promotion<br/>and reload to a runbook and warns that a healthy /health does not prove<br/>a corpus is loaded (../loom/README.md:33,42)"]
    STALE["DOC-DRIFT: profile A still names its model as Qwen3.8-27B<br/>(compose.profile-a.yml:10) while the gateway README records Qwen4 on<br/>both local ports since 16 December (deploy/gcpu/README.md:28)"]
    R2 --> GAP
    PA --> STALE
```

**Open:** no Stratum job or step promotes a verified corpus generation to the Loom; the Agentbox boot reconcile has no successor (`docs/adr/ADR-2026-agentbox-to-stratum.md:47`, `../loom/README.md:33`). The retired-address trap of ES-01.2 is not redrawn: the gateway routes name loopback ports only (`../stratum/deploy/gcpu/loom-routes.toml:4,13`).

## ES-16.9 Repositories on disk — the /projects layout, what is a submodule, what is a stub
```mermaid
flowchart TB
    subgraph WSP["Inside a Stratum workspace"]
        P1["operator mounts selected checkouts at /projects/name<br/>repository-map.md:12, ADR-2026-agentbox-to-stratum.md:34"]
        P2["VisionClaw is mounted as /projects/AR-AI-Knowledge-Graph<br/>its former repository name, repository-map.md:12"]
        P3["which repositories are mounted is the operator's choice per node,<br/>so absence from /projects is not absence from the estate<br/>repository-map.md:12"]
        P4["host path lists come from the project mounts file<br/>tenant-compose.projects.yml:2-3,10-12"]
    end
    subgraph NAMES["Names the diagrams cite"]
        N1["../project/ is VisionClaw, ../project/agentbox/ is Agentbox,<br/>../name/ is every other repository: logical names, not paths<br/>repository-map.md:13"]
        N2["~/workspace/repo and /home/devuser/workspace were Agentbox<br/>container paths and do not exist in a Stratum workspace<br/>repository-map.md:14"]
    end
    subgraph VCT["VisionClaw checkout at a33927b"]
        G1["agentbox submodule, a bare gitlink, still declared<br/>.gitmodules:1-3, repository-map.md:36 says mounted only as a clone here"]
        G2["codescape submodule, .gitmodules:4-6"]
        G3["loom/ tracked: README plus app/ontology-mcp<br/>../project/loom/README.md:3-4, ../project/loom/app/ontology-mcp/README.md:3"]
        G4["gitignored: JavaScriptSolidServer ../project/.gitignore:22,<br/>nntp-stack ../project/.gitignore:244,<br/>symlinks Kokoros, Whisper-WebUI, xinference ../project/.gitignore:240-242"]
    end
    P1 --> P2
    P1 --> P3
    P1 --> P4
    N1 --> P1
    N2 -.-> P1

    D1["DOC-DRIFT: the README says the directory no longer contains an<br/>implementation (../project/loom/README.md:3-4), yet app/ontology-mcp is a<br/>standalone stdio MCP server (../project/loom/app/ontology-mcp/README.md:3)<br/>with an npm cache committed beside it. Unchanged since ES-01.6"]
    D2["EXTERNAL: dreamlab-stratum and sidestr-estate are private, have no<br/>repository key in the generator and are not on the roster<br/>repository-map.md:23,34, roster.json:5-25"]
    G3 --> D1
    P1 --> D2
```

**Drift:** the VisionClaw Loom directory README still says it holds no implementation while a standalone MCP server and its committed npm cache sit under it (`../project/loom/README.md:3-4`, `../project/loom/app/ontology-mcp/README.md:3`). Closing it means moving or deleting that server, or saying in the README that it remains.

## ES-16.10 The MCP hub is not a boot-order dependency — the dependency now runs from the projector to the hub
```mermaid
sequenceDiagram
    autonumber
    participant SYSD as systemd unit<br/>deploy/host/stratum-hub.service:42
    participant MAIN as hub main<br/>stratum-hub/src/main.rs:37
    participant START as Hub start<br/>stratum-hub/src/hub.rs:65
    participant PROJ as judge_features<br/>stratum-skills/src/project.rs:340
    participant SNAP as Snapshot require<br/>stratum-skills/src/hub.rs:91

    SYSD->>MAIN: ExecStart stratum-hub with config /etc/stratum/hub.toml,<br/>after network-online and docker (:38,42)
    MAIN->>MAIN: load the config and fail at once if it is invalid (:37)
    MAIN->>START: start the hub (:81)
    START->>START: refuse before any socket if a server cannot run as its user (:71-76)
    START-->>MAIN: return once the sockets are listening (:56)
    Note over START: Resident children start in the background. A child that fails<br/>to start shows in healthz and is retried with back-off (stratum-hub/src/hub.rs:56-58).<br/>There is no wait for a projection file and no startsecs budget.
    alt the hub exits
        SYSD->>MAIN: Restart on-failure after two seconds (deploy/host/stratum-hub.service:33-34)
    end
    PROJ->>SNAP: for each hub requirement of each feature (:356-360)
    SNAP->>SNAP: GET healthz over the hub socket, one second limit (:60-73)
    alt resident absent or stopped
        SNAP-->>PROJ: error naming the resident (:94)
        PROJ->>PROJ: feature omitted whole, applied again on the next run (stratum-skills/src/project.rs:375)
    else resident running
        SNAP-->>PROJ: ok (:93)
        PROJ->>PROJ: feature applied (stratum-skills/src/project.rs:370)
    end
    Note over SYSD,SNAP: INVARIANT: the hub waits for nothing. The workspace profile<br/>waits for the hub, and only at projection time (stratum-skills/src/project.rs:42-45).
    Note over START,SYSD: TENSION: a bound hub whose resident child cannot start is still<br/>active to systemd, so the gap surfaces only in healthz and the<br/>omitted feature. The unbound-port false RUNNING of the frozen<br/>ES-01.7 is closed, the silent child is not. (stratum-hub/src/hub.rs:56-58)
```

## ES-16.11 Governing documents — what governs the estate topology now
```mermaid
flowchart TB
    subgraph NOW["Current records"]
        ADR2026["VisionFlow ADR-2026: Stratum is the runtime, Agentbox retired<br/>decision_status proposed, awaiting ratification<br/>docs/adr/ADR-2026-agentbox-to-stratum.md:5,23"]
        SADR["Stratum decision register, D13 Agentbox capability disposition<br/>../stratum/docs/design/ADR.md:44, D15 workspace profile :75"]
        RET["Stratum agentbox-retirement: D22 transfer<br/>../stratum/docs/design/agentbox-retirement.md:7,<br/>interim hub file credentials :41, D23 host retirement :59"]
        VCB["VisionClaw baseline, draft for ratification<br/>../project/docs/BASELINE-architecture.md:4-5"]
    end
    subgraph FROZEN["Frozen with the Agentbox area"]
        F1["BASELINE-container: container topology"]
        F2["INGRESS-identity and GOVERNANCE-capabilities"]
        F3["PROTOCOL-registry and the settlement sections"]
    end
    F1 -->|"images, compose, apply classes: Stratum<br/>agentbox-to-stratum.md:11,16"| SADR
    F2 -->|"door and identity: Stratum, :20-21<br/>gating and spend: Stratum :25, journal and approvals: none :24"| SADR
    F3 -->|"settlement and sidechain records: sidestr-estate<br/>agentbox-to-stratum.md:39-43"| SE["sidestr-estate (private)"]
    ADR2026 --> SADR
    SADR --> RET

    O1["OPEN: no single Stratum document plays the Agentbox invariants<br/>role. Stratum's design directory holds one decision register and<br/>topic notes, and the mapping table has no row for a<br/>governing document, only for diagram topics<br/>(agentbox-to-stratum.md:5). ADR-2026 is itself unratified"]
    NOW --> O1
```

**Open:** the owner has not ratified ADR-2026, so every statement in this topic that routes agent work through Stratum rests on a `proposed` record (`docs/adr/ADR-2026-agentbox-to-stratum.md:5,23`); VisionClaw's own baseline is also a draft (`../project/docs/BASELINE-architecture.md:5`).
