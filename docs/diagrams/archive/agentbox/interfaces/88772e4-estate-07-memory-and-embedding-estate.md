---
id: ES-07
title: RuVector memory and embedding estate
area: estate
governing:
  - ../stratum/docs/design/single-owner-memory-pool.md
  - ../project/agentbox/docs/LEARNING-memory.md
  - ../project/docs/DATA-authority-erasure.md
adrs: [agentbox:ADR-2201, visionclaw:ADR-2133, agentbox:ADR-2014, agentbox:ADR-2015, agentbox:ADR-2016, agentbox:ADR-2082]
sources:
  - ../project/agentbox/mcp/servers/lib/memory-tools.js
  - ../project/agentbox/mcp/servers/lib/memory-reads.js
  - ../project/agentbox/mcp/servers/ruvector-mcp.cjs
  - ../project/agentbox/scripts/ruvector-recall-harness.mjs
  - ../project/agentbox/scripts/ruvector-sona-feeder.mjs
  - ../project/agentbox/scripts/ruvector-aggregate-sweep.mjs
  - ../project/agentbox/scripts/ruvector-pattern-distill.mjs
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/README.md
  - ../project/agentbox/tests/contract/ruvector-gates.contract.spec.js
  - ../project/agentbox/docs/adr/ADR-2014-memory-mcp-only-fail-closed.md
  - ../project/src/handlers/memory_flash_handler.rs
  - ../project/src/actors/agent_monitor_actor.rs
  - ../project/src/services/memory_cloud_service.rs
  - ../project/src/handlers/memory_cloud_handler.rs
  - ../project/docs/adr/ADR-2133-live-memory-cloud-serves-a-stratified-sidecar-snapshot.md
  - ../project/agentbox/docs/LEARNING-memory.md
  - ../project/agentbox/services/agentbox-manifest/src/system_one.rs
  - ../project/agentbox/mcp/servers/lib/memory-jev-rerank.js
  - ../project/agentbox/config/hooks/lib/jev-option.cjs
  - ../project/agentbox/management-api/lib/pg-config.js
  - docs/diagrams/agentbox-to-stratum.md
  - ../project/docker-compose.unified.yml
  - ../stratum/crates/stratum-memory/src/main.rs
  - ../stratum/crates/stratum-memory/src/guard.rs
  - ../stratum/docs/design/single-owner-memory-pool.md
  - ../stratum/docs/design/agent-runtime.md
  - ../stratum/docs/design/archive/inventory.md
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, stratum: 1cef32058feffe5a6c69add38b68809b861247d9, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## ES-07.1 Every RuVector client and the one shared embedder

> **Superseded** by ES-07.12 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    subgraph clients["Clients — all writes MUST go through the MCP surface"]
        MCP["agentbox/mcp/servers/ruvector-mcp.cjs<br/>memory_store / memory_retrieve / memory_list / memory_search<br/>ruvector-mcp.cjs:257,271,283,294"]
        HOOKS["agentbox hooks + skills<br/>route via the same MCP server"]
        SWEEP["ruvector-aggregate-sweep.mjs"]
        DISTILL["ruvector-pattern-distill.mjs"]
        SONA["ruvector-sona-feeder.mjs"]
        HARNESS["ruvector-recall-harness.mjs"]
        VCMF["VisionClaw memory_flash_handler<br/>src/handlers/memory_flash_handler.rs:50<br/>OBSERVER ONLY — broadcasts access events, optional agentId relayed"]
        MCL["VisionClaw memory cloud (ADR-2133, accepted / complete / live<br/>since the 2026-10-30 close-out, ADR-2133-live-memory-cloud-serves-a-stratified-sidecar-snapshot.md:5-7), READ-ONLY<br/>src/services/memory_cloud_service.rs:6-13<br/>session option default_transaction_read_only=on, :58"]
        AMA["agent_monitor_actor.rs:558-564<br/>narrates RuVector Memory Specialist activity"]
    end
    subgraph store["ruvector-postgres"]
        PG["host=ruvector-postgres port=5432<br/>dbname=ruvector user=ruvector (pg-config.js:34-37)<br/>RUVECTOR_PG_HOST/PORT/DATABASE/USER plus a 0600<br/>RUVECTOR_PG_PASSWORD_FILE — ruvector-mcp.cjs:52-55"]
        HNSW["HNSW index over 384-dim vectors"]
    end
    subgraph embed["Shared embedder"]
        XI["xinference /v1/embeddings<br/>$XINFERENCE_ENDPOINT default http://xinference:9997<br/>ruvector-mcp.cjs:86"]
        MODEL["bge-small-en-v1.5<br/>EMBEDDING_DIM = 384 — ruvector-mcp.cjs:87-88"]
    end

    MCP --> PG
    HOOKS --> MCP
    SWEEP --> PG
    DISTILL --> PG
    SONA --> PG
    HARNESS --> PG
    MCL -- "read-only sample and HNSW query, RUVECTOR_PG_CONNINFO<br/>memory_cloud_service.rs:43" --> PG
    MCL -- "embeds each query itself, MEMORY_CLOUD_EMBED_URL<br/>memory_cloud_service.rs:593-595" --> XI
    PG --> HNSW
    MCP -- "client-side embed before write" --> XI
    XI --> MODEL

    INV1["INVARIANT — agent access is the governed memory MCP ONLY.<br/>This container exposes agentbox-memory; server aliases differ.<br/>The claude-flow CLI and raw SQL INSERT bypass the embedding<br/>pipeline, so rows written that way are INVISIBLE to HNSW search."]
    INV2["INVARIANT — ruvector-mcp.cjs FAILS CLOSED with no sql.js<br/>fallback: cannot reach ruvector-postgres is FATAL<br/>(ruvector-mcp.cjs:152)"]
    DIV1["DIVERGENCE — VisionClaw has NO RuVector write client. Its<br/>touchpoints are the memory-flash WS broadcast (src/handlers/<br/>memory_flash_handler.rs:50, observational, never embeds) and the<br/>memory cloud, a read-only reader that samples the store and<br/>queries its HNSW index (src/services/memory_cloud_service.rs:6-13).<br/>There is no RuVectorAdapter type in src/ or crates/ (verified by grep)."]
    SCOPE["INVARIANT — pubkey scoping: NIP-98 callers are scoped to their<br/>own pubkey namespace (user:&lt;pubkey&gt;:proj:&lt;repo-slug&gt;:&lt;ns&gt;); a<br/>session cannot read another session's per-project namespace<br/>— agentbox.toml:378-392"]
    NS5["code-harness-lessons namespace — expel_lesson_extraction distils<br/>0-N rules per completed trajectory as ex:DistilledLesson<br/>(memory_type=semantic, durable) — agentbox.toml:708-713"]
    DIV3["DIVERGENCE — the harness's file-based auto-memory<br/>(~/.claude/projects/.../memory/, MEMORY.md) is INVISIBLE to this<br/>path and to every other agent in the mesh."]

    MCP --> INV1
    PG --> INV2
    VCMF --> DIV1
    MCP --> SCOPE
    HOOKS --> NS5
    MCP --> DIV3
```
