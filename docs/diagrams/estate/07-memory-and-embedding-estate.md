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
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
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

## ES-07.2 memory_store — embed-then-write, fail-closed when the embedder is down

> **Superseded** by ES-07.13 at 1cef320 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant A as agent
    participant M as ruvector-mcp.cjs<br/>ruvector-mcp.cjs:257
    participant X as xinference port 9997<br/>bge-small-en-v1.5
    participant P as ruvector-postgres port 5432
    participant H as HNSW index

    A->>M: memory_store{namespace, key, value, ttl}
    Note over M: entryId = `${WRITE_SOURCE_TYPE}:${namespace}:${key}`<br/>ruvector-mcp.cjs:124 — namespace defaults to "default"
    M->>X: POST /v1/embeddings (client-side embed)
    alt xinference reachable
        X-->>M: 384-dim vector
        M->>P: upsert row + vector
        P->>H: index insert
        H-->>P: ok
        P-->>M: stored
        M-->>A: ok
    else xinference unavailable
        X--xM: connect error
        Note over M,P: ADR-2014 FAIL-CLOSED — the store is REJECTED.<br/>A row without an embedding would be permanently<br/>invisible to semantic search (ruvector-mcp.cjs:160)
        alt RUVECTOR_EMBED_REPAIR=true
            M->>P: accept as a repairable PENDING write
            P-->>M: pending, awaiting later repair
            M-->>A: accepted pending
        else default
            M-->>A: REJECT — store refused until xinference returns
        end
    end
    Note over A,H: EMBED CAP — bge-small embeds only the first ~512 tokens<br/>(~2,500 chars) of a value. The tail is invisible to search.<br/>Keep values under ~2,000 chars and front-load the facts.<br/>Retrieve-by-key still returns the WHOLE value.
```

## ES-07.3 memory_search — HNSW semantic path with an ILIKE degradation

> **Superseded** by ES-07.14 at 1cef320 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant A as agent
    participant M as ruvector-mcp.cjs<br/>ruvector-mcp.cjs:294
    participant X as xinference port 9997
    participant P as ruvector-postgres
    participant H as HNSW index

    A->>M: memory_search{query, namespace, limit}
    M->>X: embed(query)
    alt embedder healthy
        X-->>M: 384-dim query vector
        M->>P: namespace-scoped pgvector search
        P->>H: HNSW top-k
        H-->>P: candidates
        P-->>M: ranked rows
        opt AGENTBOX_JEV_MEMORY_RERANK=1 (Jev option, off in the code, the manifest sets memory_rerank = true at agentbox.toml:963 and system_one.rs:460 exports it, staged until the new agentbox image is activated, ADR-2155)
            M->>M: the local laya route (memory_rerank is listed local_only, agentbox.toml:929, so the adapter dials AGENTBOX_SYSTEM_ONE_LOCAL_ENDPOINT, not the proxy, jev-option.cjs:72-77) reorders the already access-permitted shortlist, score stays the cosine, every miss returns the rows unchanged<br/>ruvector-mcp.cjs:239-243, local-only only when AGENTBOX_JEV_MEMORY_LOCAL_ONLY=1 (default 0), memory-jev-rerank.js:16-18,107
        end
        M-->>A: semantic results (~100ms typical)
    else embedder down
        X--xM: error
        Note over M,P: DEGRADED — search falls back to ILIKE<br/>(substring match, no semantics) — ruvector-mcp.cjs:160
        M->>P: ILIKE scan
        P-->>M: literal matches only
        M-->>A: degraded results
    end
    opt reconnect probe
        M->>X: getEmbedding("reconnect probe")
        Note over M,X: recall-harness mirrors this probe at<br/>ruvector-recall-harness.mjs:163-164 — one probe<br/>flips xinferenceOk back to true
    end
    Note over A,H: namespace "*" performs a global cross-namespace search.<br/>AVOID memory_hybrid_search on large namespaces — it<br/>materialises the whole namespace (~72s on ruvnet-kb).
```

**Drift (resolved in the manifest at agentbox 59b1aca):** the call site describes the reranker as a LOCAL judge (`../project/agentbox/mcp/servers/ruvector-mcp.cjs:239-240`) while the code makes local-only an opt-in (`AGENTBOX_JEV_MEMORY_LOCAL_ONLY`, default 0, `../project/agentbox/mcp/servers/lib/memory-jev-rerank.js:16-18,107`). The manifest now lists `memory_rerank` under `[system_one].local_only` (`../project/agentbox/agentbox.toml:924-929`), which the projector turns into `AGENTBOX_JEV_MEMORY_LOCAL_ONLY=1` (`../project/agentbox/services/agentbox-manifest/src/system_one.rs:543,578-592`). With that flag the shared adapter sends the shortlist to the keyless `local_backend` URL the projector exports, the laya façade, and never to the proxy or the cloud (`../project/agentbox/config/hooks/lib/jev-option.cjs:72-77`, `../project/agentbox/services/agentbox-manifest/src/system_one.rs:409-420`); the selected proxy backend is laya as well (`../project/agentbox/agentbox.toml:914`).

## ES-07.7 Recall gate — the band that must hold before and after any retrieval change

> **Superseded** by ES-07.16 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    RUN["./agentbox.sh ruvector recall<br/>ruvector-recall-harness.mjs"]
    SELF["self-recall@10 — 200 rows<br/>the row's OWN stored embedding is the query<br/>SELF_NS_MIN_ROWS = 50 eligible rows per namespace<br/>agentbox/scripts/ruvector-recall-harness.mjs:15-17,81"]
    TRUE["true-recall@10 — 120 rows vs a forced exact<br/>brute-force scan as ground truth<br/>TRUE_TOTAL = 120, TRUE_NS_MIN_ROWS = 20<br/>agentbox/scripts/ruvector-recall-harness.mjs:18-20,83-84"]
    GATE["PASS iff median(self) >= 175/200<br/>AND median(true) >= 102/120 AND exactOk<br/>agentbox/scripts/ruvector-recall-harness.mjs:32, evaluated at agentbox/scripts/ruvector-recall-harness.mjs:217-226"]
    NSB["Per-namespace self-recall breakdown is surfaced<br/>but NOT gated — agentbox/scripts/ruvector-recall-harness.mjs:34"]
    D3["DIVERGENCE D3 (LEARNING-memory.md) — the harness gates<br/>true at >= 102/120 (agentbox/scripts/ruvector-recall-harness.mjs:32) while agentbox/CLAUDE.md<br/>and the reference doc quote >= 107/120.<br/>CODE IS AUTHORITATIVE for the gate; the prose band is a<br/>tighter operational target. self >= 175/200 agrees in both."]

    RUN --> SELF
    RUN --> TRUE
    SELF --> GATE
    TRUE --> GATE
    GATE --> NSB
    GATE --> D3
```

## ES-07.9 Learning loop — the gates that are off, and why

> **Superseded** by ES-07.15 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    subgraph feeder["ruvector-sona-feeder.mjs"]
        F1["streams judged trajectories into<br/>ruvector_sona_learn under fixed 384-dim<br/>scope agentbox_memory"]
    end
    subgraph gates["agentbox.toml gates"]
        G1["sona_learn_enabled = OFF<br/>sona_apply_enabled = OFF<br/>agentbox.toml:493-494"]
        G2["attention_rerank = OFF<br/>agentbox.toml:492"]
        G3["pattern_distillation = true<br/>ENABLED 2026-07-21, 13 patterns live<br/>provenance judge:trajectory<br/>agentbox.toml:491"]
        G4["allow_namespace_repair = false<br/>agentbox.toml:503"]
        G5["allow_pattern_graduation = false RESERVED<br/>agentbox.toml:509"]
    end
    D1["DIVERGENCE D1 — SONA is INERT. The prebuilt<br/>@ruvector/sona@0.1.5 NAPI binary hardcodes<br/>embedding_dim = 256, so 384-dim learns return<br/>status:learned but accumulate NOTHING (verified live).<br/>The feeder's fed count is that status:learned count, not proof of accumulation<br/>(this stamp adds engine_accumulating beside it, ruvector-sona-feeder.mjs:558).<br/>Both gates stay off until a 384-dim-capable binary."]
    D1B["attention_rerank is OFF BY MEASUREMENT, not caution —<br/>on an L2-normalised corpus the attention blend is a<br/>mathematical identity (max diff 4e-7)."]
    D2["DIVERGENCE D2 — aggregate-count drift. agentbox.toml:478<br/>cites 78 aggregates >=20 samples (2026-08-31); the<br/>reference doc records 12 from the 2026-07-21 sweep.<br/>The toml is the running config and the newer number."]
    D4["DOC-DRIFT D4 — the README no longer carries the learning-loop row that<br/>listed feed_retrieval and feed_routing as open gates (agentbox/README.md:89 is<br/>its only memory row), but the governing LEARNING-memory.md still tells the<br/>reader to update the README learning-loop table (LEARNING-memory.md:309-312). The running<br/>manifest has feed_retrieval = true since 2026-08-31 (agentbox.toml:478)<br/>and only feed_routing is still false (agentbox.toml:479)."]
    D5["DIVERGENCE D5 — pod-sync deletion has NO reverse<br/>tombstone. deleteAgentMemory() in the Pod does not revoke<br/>the RuVector-held agent memory: the embedding row persists<br/>and stays semantically searchable. Largest erasure hole.<br/>No point-in-time RuVector backup exists, so there is no<br/>cross-store consistent restore, RPO or RTO."]

    F1 --> G1
    G1 --> D1
    G2 --> D1B
    G3 --> D2
    G3 --> D4
    G4 --> D5
    G5 --> D5
```

**Drift (resolved by agentbox 6500582, still holds at c57d9c0):** the feeder's `fed` counts calls whose result was `status:"learned"` (`agentbox/scripts/ruvector-sona-feeder.mjs:517-518`), which D1 shows the 256-dim binary also returns for a 384-dim learn it keeps nowhere, so `fed` was never evidence of accumulation. That revision added `engine_accumulating` to the `SonaRunCompleted` event, derived from the post-batch `trajectories_buffered + patterns_stored` and null when the stats are unreadable (`agentbox/scripts/ruvector-sona-feeder.mjs:327-331,558`), and rewords the human lines to "accepted by learn ... engine accumulating: yes/no/unknown" (`agentbox/scripts/ruvector-sona-feeder.mjs:637`). `fed` is kept for the cursor and the event contract. Both SONA gates stay off, so the loop's shipped state is unchanged.

**Drift:** the governing LEARNING-memory.md D4 says the README learning-loop table lags the toml (`agentbox/docs/LEARNING-memory.md:309-312`), but the README at agentbox c57d9c0 has no such row (`agentbox/README.md:89`).

## Audit qualification — 2026-09-07

The 2026-09-05 Agentbox recall closeout records self 189/200 and true 115/120 after a **serial** rebuild, versus self 151/200 after parallel rebuilding. These are historical receipts, not a fresh benchmark. The local RuVector source contains `hnsw_bulkdelete` and deleted-node flags; neither proves a deployed bulk-delete recall regression. Keep cross-store reverse tombstones (ADR-2060) distinct from index tombstones. No database mutation or reindex was performed. See [audit](../../estate-review/2026-09-07-agentbox-audit.md).

## ES-07.10 The governed server also fronts the orchestration tools, and memory is denied on that side

> **Superseded** by ES-07.12 at 1cef320 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant AG as an agent session
    participant RV as ruvector-mcp.cjs<br/>agentbox/mcp/servers/ruvector-mcp.cjs:32
    participant PROXY as createOrchestrationProxy<br/>agentbox/mcp/servers/ruvector-mcp.cjs:567
    participant MAN as agentbox.toml orchestration gate<br/>agentbox/agentbox.toml:453

    AG->>RV: memory_store / memory_search / memory_list / memory_retrieve
    RV-->>AG: served locally against ruvector-postgres,<br/>ruvector-mcp.cjs:593,642,645,648

    AG->>RV: swarm / agent / task / coordination tools
    RV->>MAN: is orchestration_proxy on
    MAN-->>RV: true, and the forwarded categories are swarm, agent and rure<br/>(ruRE static analysis) — task and coordination were dropped<br/>2026-09-25 (unused, ~185 tok/tool), agentbox.toml:454
    RV->>PROXY: forward a swarm/agent/rure call to ONE filtered<br/>ruflo child per session — task/coordination stay stubs
    alt the child is reachable
        PROXY-->>AG: the real ruflo result
    else the child is unavailable or times out
        PROXY-->>AG: the proxy's own honest error (timeout, child gone),<br/>ruvector-mcp.cjs:674-677
    end
    AG->>RV: task / coordination, or any orchestration tool with the gate off
    RV-->>AG: a local honest stub, ok false and error unimplemented,<br/>ruvector-mcp.cjs:686-688

    Note over RV,PROXY: INVARIANT — memory_* is NEVER forwarded to the proxy child.<br/>This server backs the memory tools itself and says so in the<br/>stub descriptions it ships, ruvector-mcp.cjs:310-315.<br/>The ADR-2014 access invariant is therefore unchanged.
    Note over RV: INVARIANT — the server replaces claude-flow mcp start so that<br/>every memory call goes through the embedding pipeline rather<br/>than round the side of it, ruvector-mcp.cjs:6. see AB-09
    Note over MAN: DEBT — the gate is a manifest boolean with no runtime probe,<br/>so an operator reading agentbox.toml:453 learns the intent and<br/>not whether a ruflo child is actually answering. The honest<br/>stub is the only signal, and it looks the same as a tool that<br/>was never implemented.
```


## ES-07.11 Read counters observe returned rows without updating the indexed entries

> **Superseded** by ES-07.16 at 1cef320 (frozen at 59b1aca).

```mermaid
flowchart TB
    CFG["Manifest: read_counts true, evidence_refs false<br/>agentbox.toml:436-437"] --> SEARCH
    SEARCH["Search shapes results after reranking,<br/>floor and limit<br/>ruvector-mcp.cjs:244-248"] --> HIT["Record search_hit for returned rows only<br/>ruvector-mcp.cjs:248"]
    FETCH["Successful retrieve returns the whole value<br/>memory-tools.js:499-513"] --> READ["Record retrieve without awaiting<br/>memory-tools.js:511"]
    HIT --> GATE["Recorder gate, valid action and distinct namespace/key pairs<br/>memory-reads.js:98-109"]
    READ --> GATE
    GATE --> QUEUE["Serial, bounded queue: drop counters at capacity,<br/>log failures and retain the read response<br/>memory-reads.js:49,81-89"]
    QUEUE --> SIDE["UPSERT memory_reads by namespace, key and action<br/>memory-reads.js:30-43,112-115"]
    SIDE -.-> INDEX["No read counter UPDATE to memory_entries.<br/>Its access_count stays unmaintained<br/>memory-reads.js:6-17"]
```

**What it shows.** A returned search hit and a whole-value retrieve are separate observations, recorded in a side table. Counting may drop observations under pressure and cannot certify comprehension. **Why it is this way.** Updating the indexed memory row for every read would cause HNSW write traffic; the recorder is gated, bounded and not awaited. The manifest declares it enabled, which alone does not prove the deployed process has the flag.

**Evidence boundary (ADR-2201):** the evidence-reference schema is advertised only when its gate is enabled (`../project/agentbox/mcp/servers/ruvector-mcp.cjs:431-451`); the manifest keeps it off (`../project/agentbox/agentbox.toml:436`). When enabled, malformed or unresolved references refuse the whole write (`../project/agentbox/mcp/servers/lib/memory-tools.js:267-270`, `../project/agentbox/mcp/servers/lib/memory-tools.js:351-356`). Deletion withdraws existing references regardless of the gate, but cannot recall a summary's text or material that already left the container (`../project/agentbox/mcp/servers/lib/memory-tools.js:745-752`). This does not close the cross-store erasure finding in ES-07.9.

The registered 13 November answer experiment is a dated receipt: one search scored 15/80, iterative reading 39/80 and iterative reading with topic entries 44/80. The last comparison was inconclusive, so no consolidation job was built (`../project/agentbox/docs/LEARNING-memory.md:236-274`). Its protocol and limitations remain separate from the retrieval-geometry gate; this diagram review did not rerun it.

## ES-07.12 Successor topology — stratum-memory, schema modes and the single-owner pool
```mermaid
flowchart TB
    subgraph clients["Clients"]
        WSA["workspace agents, same memory_* tools<br/>memory_store, memory_search, memory_retrieve, memory_list, memory_delete, memory_health<br/>main.rs:960-965"]
        GR["node controller on the grant socket, memory_search and memory_retrieve only<br/>namespace required, never star<br/>main.rs:32-39 and guard.rs:247"]
        VCM["VisionClaw memory cloud, read-only, see ES-07.17"]
    end
    subgraph srv["stratum-memory, one process per member, Unix socket"]
        ADM["admit before any argument is read, a refused write never reaches a query<br/>main.rs:953 and guard.rs:94"]
        MODE{"schema mode<br/>main.rs:652-661"}
        ST["stratum mode, own table, writes allowed<br/>main.rs:12"]
        AB["agentbox mode, table shared with a governed server<br/>memory_store and memory_delete REFUSED, success false<br/>main.rs:13-17 and guard.rs:61-70"]
        OWN["--own-database states the database is this server's own<br/>writes allowed, one writer, D16 holds<br/>main.rs:189-198 and guard.rs:82-86"]
        LOCK["instance lock per socket, a second instance exits<br/>main.rs:281 and main.rs:469-477"]
    end
    subgraph store["Postgres with the RuVector extension"]
        PG["default host ruvector-postgres port 5432<br/>main.rs:144"]
    end
    subgraph emb["Embedder, optional"]
        XI["OpenAI-compatible /v1/embeddings, model bge-small-en-v1.5<br/>main.rs:165 and main.rs:173"]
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
    participant H as call_tool<br/>main.rs:951
    participant G as admit<br/>guard.rs:94
    participant S as tool_store<br/>main.rs:986
    participant X as embedder
    participant P as Postgres

    A->>H: memory_store namespace key value
    H->>G: admit mode, shared-writes state, tool name<br/>main.rs:953
    alt shared agentbox table, read-only
        G-->>A: Refusal naming the governed service, success false, no SQL has run<br/>guard.rs:61-70,94-101
    else writes enabled
        G-->>S: ok
        alt agentbox mode with an embedder
            S->>X: embed namespace key value<br/>main.rs:1032
            alt embedder fails
                X--xS: error
                S-->>A: embedding failed, nothing was stored<br/>guard.rs:488-494
            else vector returned
                S->>P: upsert id source_type metadata and ruvector 384 embedding<br/>main.rs:1036-1051
                S-->>A: stored true, embedded true<br/>main.rs:1067-1072
            end
        else no embedder configured
            S->>P: upsert without a vector, which a semantic search never finds<br/>main.rs:1052-1062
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
    participant T as tool_search<br/>main.rs:1139
    participant E as maybe_embed<br/>main.rs:1487
    participant P as Postgres

    A->>T: memory_search query namespace limit
    Note over T: limit clamped 1 to 50, a star namespace excludes the protected list<br/>main.rs:1158-1162 and guard.rs:406-420
    T->>E: embed the query
    alt vector returned
        E-->>T: vector
        T->>P: namespace-scoped vector search, expired rows hidden<br/>main.rs:1225-1258 and guard.rs:431-435
        P-->>A: mode vector-hnsw
    else embedder error with no fingerprint pin
        E-->>T: none, logged as a fall back to keyword mode<br/>main.rs:1491-1494
        T->>P: ILIKE over key and value<br/>main.rs:1262-1289
        P-->>A: mode keyword-fallback
    else embedder error with a fingerprint pin
        E-->>T: error, search fails rather than degrade<br/>main.rs:1491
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
    S1["stratum-memory tools: store, search, retrieve, list, delete, health<br/>main.rs:960-965 — no recall measurement and no read counter among them"]
    S2["the search path reports a mode, vector-hnsw or keyword-fallback,<br/>which is the only retrieval-quality signal the server returns<br/>main.rs:1258,1289"]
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
        MF["POST /memory-flash and /memory-flash/batch broadcast a memory_flash frame<br/>memory_flash_handler.rs:145-148"]
    end
    PG["ruvector-postgres, the same database stratum-memory defaults to<br/>main.rs:144 — the store is not retired, only its writer changed"]
    NOPROD["GAP — the flash producer was an Agentbox management service<br/>memory-flash-notifier.js, inventory.md:91.<br/>No Stratum code posts to the endpoint, a git grep for memory-flash at 1cef320<br/>finds only that archived inventory line"]
    SIDE["ADR-2133 still names the sidecar's owner as agentbox<br/>ADR-2133-live-memory-cloud-serves-a-stratified-sidecar-snapshot.md:58"]
    MCS --> CONN --> PG
    MCS --> EMB
    RT --> MCS
    MF --> NOPROD
    PG --> SIDE
```

**Drift:** the memory cloud reads a Postgres that survives (`../project/src/services/memory_cloud_service.rs:43`), so that source is not retired; but ADR-2133 still says the read-only role is provisioned by agentbox (`../project/docs/adr/ADR-2133-live-memory-cloud-serves-a-stratified-sidecar-snapshot.md:58`), and its not-expired rule is copied from an Agentbox file that no longer ships (`../project/src/services/memory_cloud_service.rs:61`).

**Drift:** `/api/memory-flash` is live in VisionClaw (`../project/src/handlers/memory_flash_handler.rs:145-148`) but its producer was an Agentbox service (`../stratum/docs/design/archive/inventory.md:91`) and nothing in Stratum at 1cef320 posts to it, so the memory cloud's access animation has no readable source on a Stratum node.
