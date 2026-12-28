---
id: ES-06
title: Ontology Loom and the email privacy path
area: estate
governing:
  - ../project/agentbox/docs/GOVERNANCE-capabilities.md
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [agentbox:ADR-2139, agentbox:ADR-2140, loom:ADR-140, agentbox:ADR-2153, agentbox:ADR-2023, agentbox:ADR-2079, agentbox:ADR-2080, agentbox:ADR-2084, loom:ADR-139, loom:ADR-141, loom:ADR-142, agentbox:ADR-051]
sources:
  - ../project/agentbox/skills/email-search/SKILL.md
  - ../project/agentbox/docs/adr/ADR-2023-loom-facade.md
  - ../project/loom/README.md
  - ../loom/crates/loom-facade/src/reload.rs
  - ../loom/crates/loom-facade/src/routes/mod.rs
  - ../loom/crates/loom-facade/src/jev.rs
  - ../loom/docs/jev-option.md
  - ../loom/docs/design/ADR-140-loom-v2-agent-drivable-grounding.md
  - ../project/agentbox/docs/adr/ADR-2140-vault-canonical-here-hp-is-a-loom-host.md
  - ../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md
  - ../loom/crates/loom-facade/src/bin/reload_published_generation.rs
  - ../loom/docs/design/ADR-142-consume-versioned-shared-ontology-contracts.md
  - ../loom/deploy/loom-generation-reload.service
  - ../loom/crates/loom-facade/src/config.rs
  - ../loom/crates/loom-facade/src/lib.rs
  - ../loom/deploy/entrypoint.sh
  - ../loom/deploy/compose.profile-b.yml
  - ../project/docker-compose.unified.yml
  - ../project/docs/BASELINE-architecture.md
  - ../project/agentbox/flake.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/config/model-router/artefacts.json
  - ../project/agentbox/docs/adr/ADR-2080-metaharness-router-console-under-aoe.md
  - ../project/agentbox/docs/adr/ADR-2084-one-published-loom-client-for-every-facade-caller.md
  - ../project/agentbox/lib/explainer-tools.nix
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, loom: 355946dd2deacfdef21171d53eafd025887e447e}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-06.7 The black-hole hang — health green, every reasoning call stalls
```mermaid
sequenceDiagram
    autonumber
    participant A as agent
    participant G as email-mcp-gateway:8765
    participant H as GET /health
    participant DEAD as the retired model-host address<br/>agentbox/docs/adr/ADR-2023-loom-facade.md:100
    participant GOOD as the gateway-host DNAT to the facade, port 8084<br/>agentbox/skills/email-search/SKILL.md:79

    rect rgb(240,230,230)
    Note over A,DEAD: BROKEN STATE — the stale-route trap, agentbox/skills/email-search/SKILL.md:210-216
    A->>H: GET /health
    H-->>A: 200, container healthy on visionclaw_network,<br/>safeguard plus embedder ready
    A->>G: ask_email or refresh_inbox
    G->>DEAD: POST /v1/chat/completions (stale REASONER_BASE_URL)
    Note over G,DEAD: BLACK HOLE — packets are routed nowhere. Every<br/>synthesis stalls to timeout while /health still answers.
    DEAD--xG: no response
    G-->>A: 180 s timeout / whole-session tool loss
    end
    Note over A,DEAD: FINGERPRINT is exactly that split — health GREEN,<br/>all reasoning calls stall. The fix is the ROUTE, not<br/>the container. Do not restart the gateway.
    rect rgb(230,240,230)
    Note over A,GOOD: FIXED STATE
    A->>G: ask_email
    G->>GOOD: REASONER_BASE_URL is the Loom base URL, not a raw model port<br/>agentbox/skills/email-search/SKILL.md:79
    GOOD-->>G: completion from the current loom-model
    G-->>A: answer
    end
    Note over GOOD: VERIFY — ask the facade for its model list on port 8084 and<br/>check that health reports backend_reachable true, then match the<br/>CURRENT backend rather than a fixed string and recreate the<br/>container. agentbox/skills/email-search/SKILL.md:109
```

## ES-06.11 One published loom-client — every facade caller, one place that knows the traps
```mermaid
flowchart TB
    BEFORE["BEFORE — five callers of the facade grew up independently and<br/>each hand-rolled chat completions, each having learned a<br/>different subset of the same lessons<br/>agentbox/docs/adr/ADR-2084-one-published-loom-client-for-every-facade-caller.md:31-38"]

    subgraph LESSONS["The three lessons, each known by exactly one caller"]
        L1["a facade can answer HTTP 200 with ontology prose and never<br/>call the model at all, :35-36"]
        L2["a truncated reasoning model returns EMPTY content, not a<br/>short answer, so max_tokens needs a floor, :37-38"]
        L3["the ADR-139 passthrough assertion, and truncation retries,<br/>known only to loom-draft, :36"]
    end
    BEFORE --> LESSONS

    DEC["DECISION — every facade caller uses the published loom-client<br/>crate; hand-rolled chat-completions construction against a<br/>facade is PROHIBITED<br/>ADR-2084-one-published-loom-client-for-every-facade-caller.md:47-49"]
    LESSONS --> DEC

    OWNS["The crate owns four things no caller reimplements: the<br/>max_tokens floor, truncation retry on a doubled budget, the<br/>refusal of scaffold-only responses, and the passthrough<br/>assertion. ADR-2084-one-published-loom-client-for-every-facade-caller.md:51-53"]
    DEC --> OWNS

    OPT["TWO INDEPENDENT PER-REQUEST SWITCHES — verbatim and scaffold.<br/>LoomOptions exposes them as separate constructors,<br/>declining_verbatim for a subject the ontology covers and<br/>passthrough for one it does not, so the choice is explicit<br/>rather than copied from a neighbour.<br/>ADR-2084-one-published-loom-client-for-every-facade-caller.md:53-55"]
    OWNS --> OPT

    SCAF["scaffold false makes the facade a PLAIN PROXY for that one<br/>request. It is the supported way to send a non-ontology subject,<br/>a codebase or a document, through the same door. Conflating the<br/>two switches is what left a page-summary request open to being<br/>answered from the ontology without the page being read at all.<br/>ADR-2084-one-published-loom-client-for-every-facade-caller.md:41-43"]
    OPT --> SCAF

    NIX["The Nix packaging says the same thing: the facade protocol is<br/>NOT reimplemented in agentbox, it comes from the published crate<br/>that dream-engine and podcast-ingest also use.<br/>agentbox/lib/explainer-tools.nix:11-16"]
    DEC --> NIX

    BARE["INVARIANT — a facade that reports no loom telemetry is treated<br/>as passthrough by nature, so the crate works unchanged against a<br/>bare OpenAI-compatible server.<br/>ADR-2084-one-published-loom-client-for-every-facade-caller.md:57-58"]
    OWNS --> BARE

    LIC["The loom repository was relicensed from AGPL-3.0-only to<br/>MIT OR Apache-2.0, which is what made publication possible.<br/>ADR-2084-one-published-loom-client-for-every-facade-caller.md:62-64. see ES-12"]
    DEC --> LIC
```

## ES-06.10 Two model-selection planes, and the privacy line between them
```mermaid
flowchart TB
    subgraph PRIV["Plane 1 — the Loom façade: PRIVATE work, LAN-only"]
        FAC["Loom façade, the stable door<br/>ADR-2023-loom-facade.md:100<br/>consumers hold this URL, never a model port"]
        MDL["deployed model behind DISTILL_BACKEND_URL<br/>Qwen3.8-27B in the loom-model container<br/>email-search/SKILL.md:95"]
        MAIL["email-mcp-gateway port 8765<br/>REASONER_BASE_URL points at the façade"]
        FAC --> MDL
        MAIL --> FAC
    end

    subgraph PUB["Plane 2 — ADR-2080 metaharness router console: PUBLIC work only"]
        GATE["[model_routing.neural] gate<br/>agentbox.toml:1845-1846"]
        ART["pinned artefacts baked at rebuild<br/>config/model-router/artefacts.json<br/>flake.nix:281-287, installed flake.nix:2446-2448"]
        ENV["entrypoint exports AGENTBOX_MODEL_ROUTER_*<br/>entrypoint-unified.sh:2305-2325<br/>assets_dir resolved at entrypoint-unified.sh:2308,<br/>fallback entrypoint-unified.sh:2309-2312"]
        CON["router session console, a seed on agentbox-sessions (agentbox.toml:2295)<br/>embeds the task offline, asks the router for the<br/>cheapest OpenRouter model above the quality bar,<br/>executes it, writes a labelled receipt"]
        GATE --> ART --> ENV --> CON
    end

    INV1["INVARIANT ADR-2079 section 4 — privacy_tier is pinned to public<br/>(agentbox.toml:1853) and the console EXITS on any other value.<br/>Private corpora never reach an OpenRouter model; that is what<br/>keeps plane 2 disjoint from plane 1."]
    INV2["INVARIANT — the router env is SESSION-SCOPED. The entrypoint<br/>exports AGENTBOX_MODEL_ROUTER_* for the router seed only and<br/>never exports CLAUDE_FLOW_ROUTER_* globally (agentbox.toml:1843),<br/>so no other agent silently inherits a cost-optimal route."]
    INV3["INVARIANT ADR-2023 — plane 1 swaps its model behind the façade with<br/>zero consumer change. Plane 2 swaps its model PER TASK by price.<br/>Neither plane may name the other's endpoint: a raw model port in<br/>consumer config re-creates the coupling ADR-2023 removed<br/>(ADR-2023-loom-facade.md:100-101)."]
    DEG["DIVERGENCE — the gate can be on with no artefacts present. The<br/>entrypoint then prints the fetch instruction rather than failing<br/>(entrypoint-unified.sh:2329), so an operator sees a console<br/>that is enabled-but-inert until ./agentbox.sh model-router fetch<br/>or a rebuild lands the pinned set. see AB-15 and AB-28."]

    NOPIN["INVARIANT 2026-10-01, 878f23311 — no agentbox default names the<br/>Loom's model any more. dream_machine loom_model is empty<br/>(agentbox.toml:2681), the dream-engine supervisor passes an empty<br/>LOOM_MODEL (flake.nix:3143) and the generated compose defaults<br/>LOOM_MODEL empty (flake.nix:4200). Empty means use the single<br/>model the facade advertises at /models, so a swap behind the<br/>facade no longer breaks a seeder that asked for a stale alias."]
    MDL --> NOPIN
    PRIV --> INV3
    PUB --> INV3
    GATE --> INV1
    ENV --> INV2
    ENV --> DEG
```

**Resolved:** ADR-2153 is live, so the router console of plane 2 is an ordinary `[[interaction_plane.session_seeds]]` entry (`slug = "router"`, `../project/agentbox/agentbox.toml:2295`) on the owned session plane, not an Agent of Empires session; ADR-2080 (`../project/agentbox/docs/adr/ADR-2080-metaharness-router-console-under-aoe.md`) keeps its scope rules and its AoE-era title (`../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md:5-7`, `../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md:221`).

**Tension (ADR-2080 acceptance item 3, recorded 2026-10-30):** the public-only invariant above holds for the console, which exits on any other tier, but the router wrapper pins the tier to `public` before it starts the console, so setting `AGENTBOX_MODEL_ROUTER_PRIVACY_TIER=private` cannot make the wrapper exit non-zero as the acceptance text asks (`../project/agentbox/docs/adr/ADR-2080-metaharness-router-console-under-aoe.md:129-132`). The record's `review_trigger` says items 1, 2 and 4 passed on the running image on 2026-10-30 and leaves item 3 to an owner ruling, so ADR-2080 stays `accepted` / `partial` / `staged` (`../project/agentbox/docs/adr/ADR-2080-metaharness-router-console-under-aoe.md:5-7,13`).
