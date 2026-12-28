---
id: ES-17
title: Ontology Loom behind the Stratum gateway, and the email path that has no successor
area: estate
aliases:
  ES-06.11: ES-17.8
  ES-06.10: ES-17.1
  ES-06.9: ES-17.6
  ES-06.8: ES-17.7
  ES-06.7: ES-17.7
  ES-06.6: ES-17.4
  ES-06.5: ES-17.3
  ES-06.4: ES-17.7
  ES-06.3: ES-17.7
  ES-06.2: ES-17.7
  ES-06.1: ES-17.1
governing:
  - ../stratum/docs/design/gateway-tools.md
  - ../loom/docs/design/ADR-140-loom-v2-agent-drivable-grounding.md
adrs: [stratum:D27, loom:ADR-140, loom:ADR-142]
sources:
  - docs/diagrams/agentbox-to-stratum.md
  - ../stratum/crates/stratum-gateway/src/server/mcp.rs
  - ../stratum/crates/stratum-gateway/src/ledger.rs
  - ../stratum/deploy/gcpu/loom-routes.toml
  - ../stratum/docs/design/gateway-tools.md
  - ../stratum/deploy/README.md
  - ../stratum/deploy/skills/catalogue.toml
  - ../loom/crates/loom-facade/src/routes/mod.rs
  - ../loom/crates/loom-facade/src/routes/guard.rs
  - ../loom/crates/loom-facade/src/access.rs
  - ../loom/crates/loom-facade/src/config.rs
  - ../loom/crates/loom-facade/src/error.rs
  - ../loom/crates/loom-facade/src/lib.rs
  - ../loom/crates/loom-facade/src/jev.rs
  - ../loom/crates/loom-facade/src/reload.rs
  - ../loom/crates/loom-facade/src/bin/reload_published_generation.rs
  - ../loom/crates/loom-scaffold/src/policy.rs
  - ../loom/crates/loom-client/src/lib.rs
  - ../loom/crates/loom-client/src/client.rs
  - ../loom/docs/jev-option.md
  - ../loom/docs/design/ADR-140-loom-v2-agent-drivable-grounding.md
  - ../loom/docs/design/ADR-142-consume-versioned-shared-ontology-contracts.md
  - ../loom/deploy/model-swap.sh
  - ../loom/deploy/entrypoint.sh
  - ../loom/deploy/compose.profile-b.yml
  - ../loom/deploy/loom-generation-reload.service
  - ../project/docker-compose.unified.yml
  - ../project/loom/README.md
verified_commit: {stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379, loom: 7350f79ca6f12aa4619b9114796c1a92ec48f5d9, visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
---

**28 Dec 2026 · [loom](https://github.com/DreamLab-AI/loom/compare/7350f79ca6f12aa4619b9114796c1a92ec48f5d9...a5413c1ea342), [stratum](https://github.com/DreamLab-AI/stratum/compare/76de8fc0bb927991114d760a21ddc57ab3edd379...c164cb2aed42)** The gateway bounds the response it will hold from an upstream. Memory pressure explains the SPARQL restriction.

## ES-17.1 Topology — the Loom is reached through the Stratum gateway, not through an Agentbox gateway
```mermaid
flowchart LR
    subgraph ws["Stratum workspace (member)"]
        AG["member agent<br/>MCP client pointed at the gateway socket"]
    end
    subgraph gw["stratum-gateway (node side, holds the credential)"]
        TOOLS["POST /mcp/loom-tools<br/>api mcp, tools allowlist<br/>gateway-tools.md:20 and loom-routes.toml:31-41"]
        CHAT["route loom, api openai<br/>base_url 127.0.0.1 port 8084 /v1<br/>loom-routes.toml:11-18"]
    end
    subgraph loom["Loom facade (port 8084 on the model host)"]
        MCPR["POST /mcp, the agentic plane<br/>mod.rs:73"]
        CCR["POST /v1/chat/completions<br/>mod.rs:74"]
        BACK["DISTILL_BACKEND_URL<br/>config.rs:28"]
    end
    subgraph vc["VisionClaw compose, profile loom, not started by default"]
        LS["loom service, hostname loom<br/>docker-compose.unified.yml:395-398<br/>published on LOOM_BIND, default 127.0.0.1, :451<br/>profile loom :466-467"]
    end

    AG --> TOOLS
    AG --> CHAT
    TOOLS --> MCPR
    CHAT --> CCR
    CCR --> BACK
    LS -. "same facade image, Deployment B" .-> CCR

    GAP1["GAP — the Agentbox email gateway that held REASONER_BASE_URL<br/>has no Stratum counterpart, see ES-17.7.<br/>VisionClaw compose still describes it as a required consumer<br/>docker-compose.unified.yml:377-378 and loom/README.md:20"]
    GAP2["GAP — plane 2, the metaharness router console, has no successor:<br/>route selection is only planned in Stratum<br/>agentbox-to-stratum.md:37"]
    INV1["INVARIANT — the model stays a URL behind the facade<br/>so a swap never touches a consumer<br/>loom/README.md:23-24 and config.rs:28"]
    INV2["INVARIANT — the facade serves private corpus content and is<br/>local-only for any Jev endpoint: a non-local URL is refused<br/>unless LOOM_JEV_ALLOW_CLOUD is set, jev.rs:222-223<br/>and the route is class internal, locality local, loom-routes.toml:35-36"]

    CHAT --> INV1
    MCPR --> INV2
    AG --> GAP1
    AG --> GAP2
```

**Drift:** the VisionClaw loom service still defaults its Jev proxy to `http://agentbox:8094/v1/systemone` (`../project/docker-compose.unified.yml:9`), a host name that belongs to the retired runtime, and the Loom's own resolver still reads the `AGENTBOX_SYSTEM_ONE_*` names (`../loom/crates/loom-facade/src/jev.rs:231-235`); with `AGENTBOX_SYSTEM_ONE_BACKEND_LOCAL` at 0 (`../project/docker-compose.unified.yml:11`) the arm is refused and falls back (`../loom/crates/loom-facade/src/jev.rs:234-235`).

## ES-17.2 Gateway tool route — what the gateway lets through to the Loom
```mermaid
sequenceDiagram
    autonumber
    participant A as member agent
    participant G as stratum-gateway<br/>mcp.rs
    participant L as Loom POST /mcp<br/>mod.rs:133
    participant D as ledger<br/>ledger.rs

    A->>G: POST /mcp/loom-tools, one JSON-RPC 2.0 object
    Note over G: a batch is refused 400, the gateway does not carry batches<br/>mcp.rs:90-95 (the Loom itself accepts a batch, mod.rs:138)
    alt notification without id
        G-->>A: 202, notifications/initialized and cancelled answered here<br/>mcp.rs:26,102-113
    else method outside initialize, ping, tools/list, tools/call
        G-->>A: 200 with JSON-RPC error -32601 method_not_allowed<br/>mcp.rs:22,121-127
    else tools/call naming a tool not on the route
        G-->>A: 200 with -32601 tool_not_allowed<br/>mcp.rs:136-142
        Note over G: loom.sparql is left off the shipped list because the Loom runs<br/>a query with no deadline and one member could stall it for all<br/>loom-routes.toml:37-41 and gateway-tools.md:41
    else allowed call
        G->>L: body rebuilt from the fields that were checked<br/>mcp.rs:87-88,144,149
        L-->>G: JSON-RPC answer
        alt answer is not a response to this id, or has both or neither of result and error
            G-->>A: 502 upstream_error<br/>mcp.rs:177-191 and gateway-tools.md:22
        else valid
            G-->>A: answer passed on, a tools/list result cut to the route's tools<br/>mcp.rs:205-226
            G->>D: one request under member, day, route and tool, no tokens, no cost<br/>gateway-tools.md:23 and ledger.rs:1454-1470
        end
    end
    Note over G,L: the Loom sees one caller for every member, so the ledger is the<br/>only per-member record. Per-member identity at the Loom is not provided<br/>gateway-tools.md:35 and gateway-tools.md:13
```

**Open:** D27 has not run against the real Loom or a stock MCP client; its tests use a stand-in tool server, and the decision record says so (`../stratum/docs/design/gateway-tools.md:47`).

## ES-17.3 Loom chat path — scaffold-inject, gate and delegation at 7350f79
```mermaid
sequenceDiagram
    autonumber
    participant C as consumer
    participant F as loom-facade<br/>mod.rs:382
    participant IX as scaffold and prose index
    participant B as DISTILL_BACKEND_URL

    C->>F: POST /v1/chat/completions
    alt passthrough and streaming
        F->>B: opaque SSE proxy, no retrieval, no token floor<br/>mod.rs:399-400,559-573
    else scaffold path
        F->>IX: build_scaffold from the LAST user message<br/>mod.rs:407-423
        IX-->>F: scaffold block and fusion path
        Note over F,IX: budget is the request ontology_budget or ONTOLOGY_BUDGET 1500<br/>mod.rs:580-584 and config.rs:34. Semantic fallback LOOM_SEMANTIC_FALLBACK<br/>is OFF by default, config.rs:40,202
        Note over F: confidence gate, master switch LOOM_CONFIDENCE_INJECTION<br/>strong match, min score and min fraction from the policy<br/>policy.rs:22-25
        opt LOOM_JEV on, code default off
            F->>F: jev_stages, gate may withhold then rank may reorder<br/>mod.rs:427-431,539-557
        end
        alt LOOM_VERBATIM_MODE on, delivery-shaped, not opted out
            F-->>C: scaffold served as the answer, no backend call<br/>mod.rs:453-465 and config.rs:50
        else delegate
            F->>B: scaffold merged into messages, thinking controls on an engaged request<br/>mod.rs:479-497
            alt DISTILL_BACKEND_URL blank
                F-->>C: 503 no_backend, retrieval-only node<br/>error.rs:58-59 and loom-facade/src/lib.rs:250
            else backend answers
                B-->>F: completion
                F-->>C: grounded completion, plus a jev block when Jev is on<br/>mod.rs:504-523
            end
        end
    end
    Note over F: LOOM_MIN_MAX_TOKENS floors max_tokens at 1536 in the backend adapter<br/>config.rs:29,195. The think-token floor is a separate knob, default 0<br/>config.rs:86
```

**Drift (corrected at loom 7350f79):** the frozen ES-06.5 drew the Jev stages at `mod.rs:389-390` and `:501-518` and the resolver refusal at `jev.rs:355`; at this revision the stages are called at `../loom/crates/loom-facade/src/routes/mod.rs:427-431`, the support check at `:514-521` and the refusal at `../loom/crates/loom-facade/src/jev.rs:222-235`. The verbatim path, the streaming passthrough and the think-token floor are new to the picture.

## ES-17.4 Endpoint map, the generation reload and the empty floor
```mermaid
flowchart TB
    subgraph nomodel["Retrieval only, no model needed"]
        E1["GET /health, GET /loom/generation, POST /loom/scaffold<br/>POST /loom/sparql, POST /loom/search<br/>mod.rs:62-70 (each with an alias)"]
        E2["POST /loom/search/semantic, debug surface, off by default<br/>mod.rs:71 and config.rs:93"]
        E3["POST /mcp, GET answers 405 so no SSE stream is held open<br/>mod.rs:73,162"]
        E4["POST /loom/attest, needs the attest scope, and GET /loom/attest/verify<br/>mod.rs:80-90"]
    end
    subgraph needsmodel["Delegates to DISTILL_BACKEND_URL"]
        E5["POST /v1/chat/completions and GET /v1/models<br/>mod.rs:74-75"]
    end
    T1["TRAP the empty floor — with a missing or mis-pointed index the<br/>facade STILL starts and /health STILL answers, but it logs<br/>lexical index NOT loaded and serves on an empty floor<br/>loom-facade/src/lib.rs:190-192. Check the mount before the process."]
    T2["The rvdb is mounted read-only but opening it mutates the redb file,<br/>so the entrypoint copies it to a writable tmpfs first, entrypoint.sh:46,<br/>and the tmpfs uid and gid must stay 65532, compose.profile-b.yml:79"]
    RL["RELOAD — the Rust binary reload_published_generation, main at<br/>reload_published_generation.rs:185, one tick at a time by try_lock :161,<br/>run by loom-generation-reload.service:6.<br/>reconcile reload.rs:409 takes verified_bundle reload.rs:219:<br/>six REQUIRED artefacts reload.rs:36, strict marker, per-file sha256.<br/>It writes reload-pending reload.rs:428 and served only after the live identity<br/>matches reload.rs:441. A start-up fallback is never taken as served<br/>reload.rs:295-299,447"]
    PUB["ADR-142 records the first served Ontomark bundle<br/>ADR-142-consume-versioned-shared-ontology-contracts.md:54-56<br/>and that a stale 23 September generation was the host unit<br/>still calling the deleted script, :58"]
    OPS["DRIFT — VisionClaw loom/README.md endpoint table omits /mcp,<br/>/loom/search/semantic and the attest routes<br/>loom/README.md:26-34 against mod.rs:71-90"]

    nomodel --> T1
    nomodel --> T2
    nomodel --> RL
    needsmodel --> T1
    RL --> PUB
    nomodel --> OPS
```

**Tension:** loom ADR-140 is `Status: Proposed` (`../loom/docs/design/ADR-140-loom-v2-agent-drivable-grounding.md:3`) yet its P0 is in service: the facade routes `/mcp` (`../loom/crates/loom-facade/src/routes/mod.rs:73`), and the 13 October note records that a consumer already grounds through it (`../loom/docs/design/ADR-140-loom-v2-agent-drivable-grounding.md:632-634`). Whether that consumer is still an Agentbox skill is not readable here: Agentbox is retired, and the Stratum route in ES-17.2 is the door the estate now documents.

**Open:** the Jev option is a proposed research candidate with no measured uplift; the code default is off (`../loom/docs/jev-option.md:3-6`) and the VisionClaw compose arms it with cloud refused (`../project/docker-compose.unified.yml:404-408`), so whether it serves anywhere cannot be read from source because the loom service sits behind the `loom` profile (`../project/docker-compose.unified.yml:466-467`).

## ES-17.5 Caller guard — an opt-in token layer the gateway route does not yet use
```mermaid
flowchart TB
    CFG["LOOM_AUTH_TOKENS_FILE unset, so open<br/>config.rs:121 and mod.rs:116<br/>LOOM_CORS_ORIGINS and LOOM_ATTEST_SIGNERS, config.rs:125,128"]
    OPEN["CallerPolicy Open — every route served, CORS permissive<br/>guard.rs:37 and mod.rs:116"]
    REQ["CallerPolicy Required — every route but GET /health needs<br/>Authorization Bearer, else 401<br/>guard.rs:46-52 and guard.rs:103-113"]
    UNL["CallerPolicy Unloaded — path set but tokens never loaded:<br/>503 caller_tokens_not_loaded, refuses rather than serve open<br/>guard.rs:39-44,124-134"]
    SC["scope read, or attest which implies read<br/>access.rs:25-31"]
    ATT["POST /loom/attest needs attest, a read token gets 403<br/>guard.rs:78-83"]
    CORS["CORS only for LOOM_CORS_ORIGINS once tokens are on<br/>mod.rs:110-121"]
    GWN["The gateway route is documented to take its own read token and key_file<br/>apart from the chat route, loom-routes.toml:29-30"]

    CFG --> OPEN
    CFG --> REQ
    CFG --> UNL
    REQ --> SC
    SC --> ATT
    REQ --> CORS
    REQ --> GWN
```

**Debt:** the gateway route is the Loom's only documented per-node caller, so every member shares one token and the Loom cannot tell members apart; the decision record accepts this while the corpus is shared (`../stratum/docs/design/gateway-tools.md:35`).

## ES-17.6 Model swap on the Loom side — the script that replaces the stop-park-promote runbook
```mermaid
stateDiagram-v2
    [*] --> Resolve
    Resolve --> InFlight
    InFlight --> Recreate
    Recreate --> WaitHealthy
    WaitHealthy --> Smoke
    Smoke --> Serving
    Smoke --> Restore
    WaitHealthy --> Restore
    Restore --> Serving
    Serving --> [*]

    note right of Resolve
        profile hemmingway is the base compose file alone
        any other name layers compose.model-NAME.yml over it
        an unknown profile is a visible failure
        model-swap.sh:32-39 and model-swap.sh:125
    end note
    note right of InFlight
        refuses while a request is in flight unless force
        a snapshot, so warn consumers first
        model-swap.sh:132-134
    end note
    note right of Recreate
        docker compose up force-recreate model
        one model fits the two GPUs so a swap is an outage
        model-swap.sh:116 and model-swap.sh:9-11
    end note
    note right of Smoke
        a plain completion and a tool call at max_tokens 1536
        each profile with its own thinking default
        model-swap.sh:96-111
    end note
    note right of Restore
        on any failure bring the previous profile back
        else fall to the default and say which one serves
        model-swap.sh:144-157
    end note
```

**Drift:** the frozen ES-06.9 runbook asked for `max_tokens >= 2048` at the model port while the facade floor is 1536; the script now probes with 1536 (`../loom/deploy/model-swap.sh:104`), the same number as `LOOM_MIN_MAX_TOKENS` (`../loom/crates/loom-facade/src/config.rs:195`), so the two numbers no longer disagree.

## ES-17.7 Email privacy path — no Stratum successor
```mermaid
flowchart TB
    subgraph was["Frozen in ES-06.1 to ES-06.4, ES-06.7 and ES-06.8 (Agentbox)"]
        W1["ask_email tier 1 with an egress filter"]
        W2["break-glass raw tools behind a pubkey allow-list"]
        W3["refresh_inbox across two Proton accounts"]
        W4["gateway REASONER_BASE_URL points at the Loom facade"]
    end
    subgraph now["What Stratum 1cef320 holds"]
        N1["no crate provides the email tools:<br/>the default registry omits the legacy email gateway and<br/>mail credentials stay on the operator service<br/>deploy/README.md:1385"]
        N2["the email-search skill is an overlay entry: the base catalogue<br/>ships no workflow, only a reviewed project replacement<br/>catalogue.toml:378-381"]
        N3["no mapping row names the email gateway<br/>agentbox-to-stratum.md:32"]
    end
    OPEN["OPEN — the tools the member's session still shows as an email gateway<br/>come from the operator service and the dreamlab-stratum profile, which<br/>has no repository key in this corpus, so the tiers, the break-glass gate<br/>and the refresh path cannot be drawn from readable code"]
    W1 --> OPEN
    W2 --> OPEN
    W3 --> OPEN
    W4 --> N1
    N1 --> OPEN
    N2 --> OPEN
    N3 --> OPEN
```

**Open:** the email privacy path (ask_email egress filter, break-glass tier, refresh_inbox) has no successor in Stratum or in any repository this corpus can cite; Stratum states only that mail credentials stay on the operator service and that a replacement must be a reviewed project overlay (`../stratum/deploy/README.md:1385`, `../stratum/deploy/skills/catalogue.toml:378-381`), and the mapping table has no email row (`docs/diagrams/agentbox-to-stratum.md:32`). The frozen panels remain the only record of the tiers and must not be read as current.

## ES-17.8 loom-client — the published client that knows the three success-shaped failures
```mermaid
flowchart TB
    IN["chat request with LoomOptions<br/>client.rs:347"]
    FLOOR["max_tokens raised to the floor, default 1536<br/>client.rs:348-351,384 and loom-client/src/lib.rs:22-27"]
    SEND["POST base /chat/completions<br/>client.rs:387-392"]
    TRUNC["finish_reason length: budget doubles and it retries<br/>client.rs:357-359,436-437"]
    TRANS["transient: wait retry_backoff then retry<br/>client.rs:360-363"]
    SO["content carries the no-generation marker:<br/>Error ScaffoldOnly, never returned as an answer<br/>client.rs:448-452 and loom-client/src/lib.rs:18-21"]
    PT["passthrough asked but the facade reported another served mode:<br/>Error PassthroughRefused<br/>client.rs:457-465 and loom-client/src/lib.rs:28-31"]
    OK["ChatOutcome<br/>client.rs:467"]
    BARE["INVARIANT — a server that reports no served mode is treated as<br/>passthrough by nature, so the client works against a bare<br/>OpenAI-compatible server, client.rs:455-459 and loom-client/src/lib.rs:9-11"]

    IN --> FLOOR --> SEND
    SEND --> TRUNC
    SEND --> TRANS
    SEND --> SO
    SEND --> PT
    SEND --> OK
    PT --> BARE
```

**Debt:** whether every facade caller now uses this crate cannot be checked from the Loom side; the rule that none may hand-roll chat-completions requests was an Agentbox decision (frozen ES-06.11) and no Stratum or Loom document at these revisions restates it.
