---
id: ES-07
title: RuVector memory and embedding estate
area: estate
aliases:
  ES-07.11: ES-07.16
  ES-07.10: ES-07.12
  ES-07.9: ES-07.15
  ES-07.7: ES-07.16
  ES-07.3: ES-07.14
  ES-07.2: ES-07.13
  ES-07.1: ES-07.12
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
verified_commit: {visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, stratum: c164cb2aed42ae4207ba0bafa2a6151f1bcd039f, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## ES-07.12 Successor topology — stratum-memory, schema modes and the single-owner pool
```mermaid
flowchart TB
    subgraph clients["Clients"]
        WSA["workspace agents, same memory_* tools<br/>memory_store, memory_search, memory_retrieve, memory_list, memory_delete, memory_health<br/>main.rs:993-998"]
        GR["node controller on the grant socket, memory_search and memory_retrieve only<br/>namespace required, never star<br/>main.rs:32-39 and guard.rs:247"]
        VCM["VisionClaw memory cloud, read-only, see ES-07.17"]
    end
    subgraph srv["stratum-memory, one process per member, Unix socket"]
        ADM["admit before any argument is read, a refused write never reaches a query<br/>main.rs:986 and guard.rs:94"]
        MODE{"schema mode<br/>main.rs:685-694"}
        ST["stratum mode, own table, writes allowed<br/>main.rs:12"]
        AB["agentbox mode, table shared with a governed server<br/>memory_store and memory_delete REFUSED, success false<br/>main.rs:13-17 and guard.rs:61-70"]
        OWN["--own-database states the database is this server's own<br/>writes allowed, one writer, D16 holds<br/>main.rs:201-210 and guard.rs:82-86"]
        LOCK["instance lock per socket, a second instance exits<br/>main.rs:303 and main.rs:502-510"]
    end
    subgraph store["Postgres with the RuVector extension"]
        PG["default host ruvector-postgres port 5432<br/>main.rs:156"]
    end
    subgraph emb["Embedder, optional"]
        XI["OpenAI-compatible /v1/embeddings, model bge-small-en-v1.5<br/>main.rs:177 and main.rs:185"]
    end
    WSA --> ADM
    GR --> ADM
    ADM --> MODE
    MODE --> ST
    MODE --> AB
    AB --> OWN
    ST --> PG
    AB --> PG
    OWN --> PG
    ADM --> XI
    LOCK --> ADM

    POOL["SINGLE-OWNER POOL — on a single-owner node the governed server may be the<br/>only memory: the member's stratum-memory is NOT STARTED, its server is not offered<br/>to any harness, and the profile appends one pool include<br/>single-owner-memory-pool.md:19-22. D16 still holds, one writer implementation,<br/>and stratum-memory writes nothing anywhere, :28"]
    ORCH["a governed server may also proxy swarm or agent tools on one condition:<br/>none is named memory_star, so the pool stays the only memory<br/>single-owner-memory-pool.md:32"]
    PROT["protected namespaces ruvnet-kb and governance-precedents are excluded<br/>from a star search and still readable by name<br/>guard.rs:15,406-420 and main.rs:23-27"]
    SUC["Agentbox successor for AB-20, the same memory tools over a governed store<br/>agentbox-to-stratum.md:28"]
    ST --> POOL
    AB --> POOL
    POOL --> ORCH
    AB --> PROT
    PG --> SUC
```

**Open:** the node's live pool is the governed RuVector server that the single-owner amendment leaves running; which software serves it on this node is outside the repositories this corpus can cite, so the panel draws the contract Stratum states (`../stratum/docs/design/single-owner-memory-pool.md:19-28`) and not the server.

## ES-07.13 memory_store in stratum-memory — embed-then-write, refuse when a configured embedder fails
```mermaid
sequenceDiagram
    autonumber
    participant A as agent
    participant H as call_tool<br/>main.rs:984
    participant G as admit<br/>guard.rs:94
    participant S as tool_store<br/>main.rs:1019
    participant X as embedder
    participant P as Postgres

    A->>H: memory_store namespace key value
    H->>G: admit mode, shared-writes state, tool name<br/>main.rs:986
    alt shared agentbox table, read-only
        G-->>A: Refusal naming the governed service, success false, no SQL has run<br/>guard.rs:61-70,94-101
    else writes enabled
        G-->>S: ok
        alt agentbox mode with an embedder
            S->>X: embed namespace key value<br/>main.rs:1065
            alt embedder fails
                X--xS: error
                S-->>A: embedding failed, nothing was stored<br/>guard.rs:488-494
            else vector returned
                S->>P: upsert id source_type metadata and ruvector 384 embedding<br/>main.rs:1069-1084
                S-->>A: stored true, embedded true<br/>main.rs:1100-1105
            end
        else no embedder configured
            S->>P: upsert without a vector, which a semantic search never finds<br/>main.rs:1085-1095
            S-->>A: stored true, embedded false
        end
    end
    Note over S,P: DIVERGENCE from the frozen ES-07.2 — there is no repair-pending mode, a failed<br/>embedder is a plain refusal. The 512-token embed cap is the model's and is not restated here.<br/>The file header lists the unclosed gaps against the governed server, main.rs:45-51
```

## ES-07.14 memory_search in stratum-memory — vector path and a keyword fallback
```mermaid
sequenceDiagram
    autonumber
    participant A as agent
    participant T as tool_search<br/>main.rs:1172
    participant E as maybe_embed<br/>main.rs:1520
    participant P as Postgres

    A->>T: memory_search query namespace limit
    Note over T: limit clamped 1 to 50, a star namespace excludes the protected list<br/>main.rs:1191-1195 and guard.rs:406-420
    T->>E: embed the query
    alt vector returned
        E-->>T: vector
        T->>P: namespace-scoped vector search, expired rows hidden<br/>main.rs:1258-1291 and guard.rs:431-435
        P-->>A: mode vector-hnsw
    else embedder error with no fingerprint pin
        E-->>T: none, logged as a fall back to keyword mode<br/>main.rs:1524-1527
        T->>P: ILIKE over key and value<br/>main.rs:1295-1322
        P-->>A: mode keyword-fallback
    else embedder error with a fingerprint pin
        E-->>T: error, search fails rather than degrade<br/>main.rs:1524
        T-->>A: error
    end
    Note over T,P: DIVERGENCE from the frozen ES-07.3 — the pin turns the silent ILIKE<br/>degradation into a failure. No Jev rerank step exists here.
```

## ES-07.15 Learning loop — no successor
```mermaid
flowchart TB
    subgraph was["Frozen in ES-07.9 (Agentbox)"]
        W1["sona feeder, aggregate sweep, pattern distiller, gates in agentbox.toml"]
    end
    subgraph now["Stratum 1cef320"]
        N1["no trajectory recorder, aggregate sweep or pattern distiller in this release<br/>agent-runtime.md:121"]
        N2["a later package may add capture, opt-in per tenant, to a stated contract:<br/>rollups derived from stored rows, depend only on store and search<br/>agent-runtime.md:123-127"]
        N3["mapping row: AB-21 successor None<br/>agentbox-to-stratum.md:29"]
    end
    OPEN["OPEN — the learning loop has no successor. What stays live is the stored corpus<br/>that VisionClaw reads, ES-07.17, and the memory tools of ES-07.12"]
    W1 --> N1
    N1 --> OPEN
    N2 --> OPEN
    N3 --> OPEN
```

**Open:** the capture, judge, distil and consume loop of ES-07.9 has no successor; Stratum says it carries no recorder, sweep or distiller and defers capture to an opt-in package (`../stratum/docs/design/agent-runtime.md:121`, `docs/diagrams/agentbox-to-stratum.md:29`). The audit qualification and the D5 erasure hole in the frozen panels describe the retired runtime's corpus and are not evidence about any successor.

## ES-07.16 Recall gate and read counters — nothing replaces them in stratum-memory
```mermaid
flowchart TB
    G1["Agentbox recall harness gate, ES-07.7:<br/>self-recall and true-recall bands before and after a retrieval change"]
    G2["Agentbox read counters, ES-07.11:<br/>a side table of search hits and retrievals"]
    S1["stratum-memory tools: store, search, retrieve, list, delete, health<br/>main.rs:993-998 — no recall measurement and no read counter among them"]
    S2["the search path reports a mode, vector-hnsw or keyword-fallback,<br/>which is the only retrieval-quality signal the server returns<br/>main.rs:1291 :1322"]
    OPEN["OPEN — no recall gate and no read counters exist in stratum-memory at 1cef320,<br/>and the mapping row names the tools but not these gates<br/>agentbox-to-stratum.md:28"]
    G1 --> S1
    G2 --> S1
    S1 --> S2
    S2 --> OPEN
```

**Open:** a retrieval change to the pool or to `stratum-memory` has no recall band to hold; the gate in ES-07.7 measured the retired server's index and nothing in `../stratum/crates/stratum-memory/src/main.rs` reproduces it (`docs/diagrams/agentbox-to-stratum.md:28`).

## ES-07.17 VisionClaw memory cloud at a33927b — still reads the RuVector Postgres, and the flash producer is gone
```mermaid
flowchart TB
    subgraph vc["VisionClaw a33927b"]
        MCS["memory_cloud_service, read-only pool to the RuVector sidecar<br/>memory_cloud_service.rs:6-13<br/>session option default_transaction_read_only=on :58"]
        CONN["connection string only from RUVECTOR_PG_CONNINFO, empty disables it<br/>memory_cloud_service.rs:43 and docker-compose.unified.yml:172-174"]
        EMB["embeds each query itself, MEMORY_CLOUD_EMBED_URL default xinference<br/>memory_cloud_service.rs:593-595 and docker-compose.unified.yml:178"]
        RT["routes under /memory-cloud, health and query<br/>memory_cloud_handler.rs:263-273"]
        MF["POST /memory-flash and /memory-flash/batch broadcast a memory_flash frame<br/>memory_flash_handler.rs:152-155"]
    end
    PG["ruvector-postgres, the same database stratum-memory defaults to<br/>main.rs:156 — the store is not retired, only its writer changed"]
    NOPROD["GAP — the flash producer was an Agentbox management service<br/>memory-flash-notifier.js, inventory.md:91.<br/>No Stratum code posts to the endpoint, a git grep for memory-flash at 1cef320<br/>finds only that archived inventory line"]
    SIDE["ADR-2133 still names the sidecar's owner as agentbox<br/>ADR-2133-live-memory-cloud-serves-a-stratified-sidecar-snapshot.md:60"]
    MCS --> CONN --> PG
    MCS --> EMB
    RT --> MCS
    MF --> NOPROD
    PG --> SIDE
```

**Drift:** the memory cloud reads a Postgres that survives (`../project/src/services/memory_cloud_service.rs:43`), so that source is not retired; but ADR-2133 still says the read-only role is provisioned by agentbox (`../project/docs/adr/ADR-2133-live-memory-cloud-serves-a-stratified-sidecar-snapshot.md:58`), and its not-expired rule is copied from an Agentbox file that no longer ships (`../project/src/services/memory_cloud_service.rs:61`).

**Drift:** `/api/memory-flash` is live in VisionClaw (`../project/src/handlers/memory_flash_handler.rs:145-148`) but its producer was an Agentbox service (`../stratum/docs/design/archive/inventory.md:91`) and nothing in Stratum at 1cef320 posts to it, so the memory cloud's access animation has no readable source on a Stratum node.
