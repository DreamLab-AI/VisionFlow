---
id: AB-20
title: RuVector memory path — every MCP memory tool end to end
area: agentbox
governing:
  - ../project/agentbox/docs/LEARNING-memory.md
adrs: [ADR-2014, ADR-2018, ADR-2019, ADR-2051, ADR-2082]
sources:
  - ../project/agentbox/mcp/servers/ruvector-mcp.cjs
  - ../project/agentbox/mcp/servers/lib/memory-tools.js
  - ../project/agentbox/mcp/servers/lib/memory-hybrid.js
  - ../project/agentbox/mcp/servers/lib/memory-jev-rerank.js
  - ../project/agentbox/mcp/servers/lib/memory-health.js
  - ../project/agentbox/mcp/servers/lib/memory-metadata.js
  - ../project/agentbox/mcp/servers/lib/embedding-identity.js
  - ../project/agentbox/mcp/servers/lib/ruvector-gates.js
  - ../project/agentbox/mcp/servers/lib/orchestration-proxy.js
  - ../project/agentbox/management-api/lib/system-manifest.js
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/services/agentbox-manifest/src/mcp.rs
  - ../project/agentbox/services/agentbox-manifest/src/system_one.rs
  - ../project/agentbox/config/hooks/lib/jev-option.cjs
  - ../project/agentbox/docs/adr/ADR-2082-orchestration-proxy-behind-governed-memory-server.md
  - ../project/agentbox/scripts/ruvector-recall-harness.mjs
  - ../project/agentbox/scripts/ruvector-sona-feeder.mjs
  - ../project/agentbox/scripts/recall-fixtures/recall-fixture.v1.json
  - ../project/agentbox/agentbox.sh
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/docs/reference/claude-context/ruvector-memory-state.md
  - ../project/agentbox/docs/LEARNING-memory.md
  - ../project/agentbox/scripts/ruvector-pattern-distill.mjs
  - ../project/agentbox/management-api/lib/trajectory-store.js
verified_commit: 59b1aca1cc3541b767872ecbc161c89e65d6ebca
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (Stratum): the memory server `crates/stratum-memory` (the same `memory_*` MCP tools over a governed store); Stratum diagram `docs/diagrams/workspace/06-memory.md` (WS-06)."
---

## AB-20.1 Server boot — fail-closed on Postgres, advisory on Xinference

```mermaid
sequenceDiagram
    autonumber
    participant SUP as supervisord / MCP host
    participant SRV as ruvector-mcp.cjs<br/>agentbox/mcp/servers/ruvector-mcp.cjs:1
    participant PG as ruvector-postgres<br/>RUVECTOR_PG_HOST/PORT/DATABASE/USER
    participant XI as Xinference bge-small-en-v1.5<br/>XINFERENCE_URL
    participant EI as verifyEmbeddingIdentity<br/>agentbox/mcp/servers/lib/embedding-identity.js
    participant MT as createMemoryTools<br/>agentbox/mcp/servers/ruvector-mcp.cjs:199

    SUP->>SRV: start
    SRV->>SRV: build the pool from pgPoolConfig() — connection parts plus the password read from the one 0600<br/>RUVECTOR_PG_PASSWORD_FILE, a missing file is FATAL at load, and no conninfo string is read (mcp/servers/ruvector-mcp.cjs:52-59)
    Note over SUP,SRV: REGISTRATION has two routes, both written at boot: the entrypoint writes $WORKSPACE/.mcp.json<br/>(config/entrypoint-unified.sh:1529), found only by walking up from the cwd, and then<br/>`agentbox-manifest mcp-mirror-server` copies the final claude-flow entry into the user-level<br/>~/.claude/.claude.json (config/entrypoint-unified.sh:3466, services/agentbox-manifest/src/mcp.rs:275)<br/>so a session started outside the workspace, for example in $HOME, still loads memory
    SRV->>PG: SELECT 1 (mcp/servers/ruvector-mcp.cjs:149)
    alt unreachable
        PG--xSRV: error
        SRV-->>SUP: [FATAL] cannot reach ruvector-postgres then process.exit(1) (mcp/servers/ruvector-mcp.cjs:152-153)
        Note over SRV: INVARIANT ADR-2014: FAIL-CLOSED. There is NO sql.js fallback — the server replaces<br/>`claude-flow mcp start` precisely so memory routes to ruvector-postgres instead of the<br/>bundled sql.js store (mcp/servers/ruvector-mcp.cjs:6-7)
    else connected
        PG-->>SRV: ok
        SRV->>XI: getEmbedding("startup probe") (mcp/servers/ruvector-mcp.cjs:156)
        alt unavailable
            XI--xSRV: error
            SRV->>SRV: log WARN — search will use ILIKE fallback, and ADR-2014 fail-closed will REJECT stores<br/>until it returns (mcp/servers/ruvector-mcp.cjs:160)
            Note over SRV: set RUVECTOR_EMBED_REPAIR=true to accept repairable PENDING writes instead
        else connected
            XI-->>SRV: 384-dim vector
            SRV->>EI: verifyEmbeddingIdentity(getEmbedding) (mcp/servers/ruvector-mcp.cjs:172)
            Note over EI: ADR-2019 closeout — DIMENSION AGREEMENT IS NOT COMPATIBILITY. Probe the live transport,<br/>compute the effective identity fingerprint, compare with the checked-in pin (mcp/servers/ruvector-mcp.cjs:163-169)
            alt verdict not ok
                EI-->>SRV: incompatible same-dimension swap
                SRV-->>SUP: [FATAL] then process.exit(1) (mcp/servers/ruvector-mcp.cjs:175-176)
                Note over EI: continuing would write vectors into a corpus whose GEOMETRY they do not share, producing<br/>confidently wrong recall with NO error anywhere
            else unpinned or override
                EI-->>SRV: advisory WARN — we refuse a KNOWN-bad identity, we do not invent a pin (mcp/servers/ruvector-mcp.cjs:178-180)
            else matches the pin
                EI-->>SRV: INFO fingerprint matches
            end
        end
    end
    SRV->>MT: createMemoryTools({backend: 'external-pg', deps: {pool, getEmbedding, xinfEnsure,<br/>vecToSql, entryId, ...}}) (mcp/servers/ruvector-mcp.cjs:199-200)
    Note over MT: the ADR-015 mandated external-pg path — this server injects its pool, embedding<br/>transport, notifier and helpers so the extracted logic behaves byte-for-byte as before<br/>(mcp/servers/ruvector-mcp.cjs:195-197)
    Note over SRV: serverInfo is name "claude-flow" (mcp/servers/ruvector-mcp.cjs:714) — the server impersonates the claude-flow MCP<br/>identity so tool names stay byte-identical
```

## AB-20.2 memory_store — the write path

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant SRV as ruvector-mcp memory_store<br/>agentbox/mcp/servers/ruvector-mcp.cjs:257
    participant MS as memStore<br/>agentbox/mcp/servers/lib/memory-tools.js:254
    participant PROT as checkProtectedNamespace<br/>agentbox/mcp/servers/lib/memory-tools.js:217
    participant XI as Xinference bge-small-en-v1.5 384-dim
    participant MD as memory-metadata<br/>agentbox/mcp/servers/lib/memory-metadata.js
    participant PG as memory_entries + HNSW
    participant NOT as memory-flash-notifier

    AG->>SRV: memory_store(key, value, namespace)
    SRV->>MS: memStore(key, value, namespace, options)
    MS->>PROT: checkProtectedNamespace(namespace)
    alt namespace is protected and RUVECTOR_ADMIN_WRITE is not "true"
        PROT-->>AG: write-protected (IR2 mandate-at-grant) storage none (memory-tools.js:220)
        Note over PROT: RUVECTOR_PROTECTED_NAMESPACES default governance-precedents — prevents agents<br/>injecting synthetic records into governance-critical stores, e.g. precedent namespace<br/>poisoning via memory_store (memory-tools.js:202-206). Boot protects ruvnet-kb too, only when ENABLE_RUVNET_BRAIN is true — see AB-20.3
    else allowed
        MS->>MS: with evidence_refs on, normalise evidence first,<br/>reject malformed references before embedding memory-tools.js:262-270
        MS->>MS: id = entryId(namespace, key) (memory-tools.js:272)
        MS->>XI: embed the value
        alt embedding succeeds
            XI-->>MS: 384-dim vector
            MS->>MS: embeddingClause = $6::ruvector(384) (memory-tools.js:286)
        else embedding fails or xinference unavailable
            XI--xMS: error
            MS->>MS: embedFailure set (memory-tools.js:289-293)
            alt RUVECTOR_EMBED_REPAIR not true — the DEFAULT
                MS-->>AG: REJECTED reason embedding-unavailable, remedy "restore the embedding service, or set<br/>RUVECTOR_EMBED_REPAIR=true" (memory-tools.js:299-313)
                Note over MS: INVARIANT ADR-2014 FAIL-CLOSED: the store no longer degrades silently. Nothing is<br/>written — NO UNSEARCHABLE ROW is created (memory-tools.js:296-298)
            else repair mode on
                MS->>MS: metadata.embedding_state = 'pending' plus embedding_pending_since / _reason (memory-tools.js:337-339)
                Note over MS: an explicit, REPAIRABLE pending write — recoverable later by memory_repair_embeddings
            end
        end
        MS->>MD: build metadata when the typed gate is on OR the row is pending — importance, tags, memory_type (memory-tools.js:322-326)
        MS->>MD: on an embedded row with metadata, embedding_state = 'embedded' plus embed_digest, set BEFORE the insert (memory-tools.js:333)
        MS->>PG: resolve evidence immediately before INSERT, reject the write if unresolved<br/>memory-tools.js:347-356
        MS->>PG: INSERT ... ON CONFLICT DO UPDATE
        Note over MS,PG: every rewrite replaces previous evidence references,<br/>even with the evidence gate off memory-tools.js:370-381
        Note over MS,PG: the ON CONFLICT clause assigns EXCLUDED.embedding rather than<br/>COALESCE(EXCLUDED.embedding, memory_entries.embedding), so the stored vector always<br/>tracks the stored value (memory-tools.js:366, memory-tools.js:381)
        MS->>NOT: notifyMemoryFlash (memory-tools.js:385)
        MS-->>AG: success
    end
    Note over XI: INVARIANT: bge-small embeds only the first EMBED_PREFIX_CHARS (2000) of a value<br/>(memory-tools.js:59,memory-tools.js:277) — THE TAIL IS INVISIBLE TO SEARCH. Keep values under ~2,000<br/>chars, front-load the searchable facts, split long detail into linked entries.<br/>Retrieve-by-key still returns the whole value
    Note over MS: RESOLVED ADR-2051: LEARNING-memory Invariant 1 states the enforced rule — embedding<br/>failure REJECTS the write by default (ADR-2014 fail-closed, memory-tools.js:296-313),<br/>with RUVECTOR_EMBED_REPAIR=true the only route to an explicit repairable pending row.
```

## AB-20.3 memory_search — vector ANN, wildcard namespace exclusion, output shaping and the degraded fallback

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant SRV as ruvector-mcp shapedSearch<br/>agentbox/mcp/servers/ruvector-mcp.cjs:235
    participant MS as memSearch<br/>agentbox/mcp/servers/lib/memory-tools.js:538
    participant XI as Xinference
    participant PG as memory_entries HNSW
    participant SH as shapeSearchResponse<br/>agentbox/mcp/servers/lib/memory-tools.js:156

    AG->>SRV: memory_search(query, namespace, limit, min_score, full, snippet_chars, sourceType)
    SRV->>MS: memSearch(query, namespace, jevPool, sourceType), jevPool is resolveSearchLimit(limit) unless the Jev option widens it (ruvector-mcp.cjs:236,241-242, memory-jev-rerank.js:69)
    MS->>MS: excluded = namespace=="*" ? wildcardExcludedNamespaces() : [] (memory-tools.js:541)
    Note over MS: namespace "*" now EXCLUDES the protected namespaces (default governance-precedents, plus<br/>ruvnet-kb when boot protects it under ENABLE_RUVNET_BRAIN, entrypoint-unified.sh:2630) — they supplied 68% of prior wildcard hits, crowding out<br/>the operator's own memory (memory-tools.js:210-215). Naming one explicitly still searches it.
    MS->>XI: embed the query
    alt embedding available
        XI-->>MS: 384-dim query vector
        alt namespace is "*" and excluded is non-empty
            MS->>PG: AND NOT (namespace = ANY($excluded)) over a MATERIALIZED exact-rank scan (memory-tools.js:578)
            Note over MS,PG: the raw HNSW scan post-filters its candidate set, so a WHERE on it returns almost<br/>nothing when the protected corpus dominates (0 of 120 candidates, measured) — the<br/>exclusion rides the same MATERIALIZED btree-then-rank branch as a named namespace
        else namespace scoped
            MS->>PG: AND namespace = $n (memory-tools.js:572)
        else namespace "*" with no exclusions configured
            MS->>PG: no namespace clause — GLOBAL CROSS-NAMESPACE search (memory-tools.js:589-605)
        end
        PG->>PG: ORDER BY embedding <=> $1::ruvector(384) (memory-tools.js:598, memory-tools.js:604)
        Note over PG: score = 1.0 - (embedding <=> query) — cosine distance operator on the RuVector HNSW<br/>access method (memory-tools.js:596, memory-tools.js:601)
        PG-->>MS: top-k rows, expired rows excluded by NOT_EXPIRED (memory-tools.js:72)
        MS-->>SRV: {results, excluded_namespaces?} (memory-tools.js:708)
    else vector search unavailable or failed
        MS->>MS: log WARN "DEGRADED: falling back to ILIKE text search" (memory-tools.js:715)
        MS->>PG: WHERE (namespace = $1 OR $1='*') AND NOT (namespace = ANY($excluded)) AND (key ILIKE $2<br/>OR value::text ILIKE $2) (memory-tools.js:717-725)
        PG-->>MS: literal matches only, score flat 0.5, degraded true (memory-tools.js:732)
        Note over MS: still DEGRADED, NOT NORMAL — and still respects the wildcard exclusion
    end
    MS-->>SRV: raw ranked/degraded response
    SRV->>SRV: memoryJevRerank.rerank(query, raw), off unless AGENTBOX_JEV_MEMORY_RERANK=1,<br/>which the manifest now projects from consumers.memory_rerank = true (source, ADR-2155 staged),<br/>the judge takes the proxy unless AGENTBOX_JEV_MEMORY_LOCAL_ONLY=1,<br/>default 0 in code (memory-jev-rerank.js:16-18,107), which pins it to the LAN laya route (jev-option.cjs:72-77).<br/>The manifest now lists memory_rerank in [system_one].local_only (agentbox.toml:929), so the flag is projected 1,<br/>and the selected backend is laya as well (agentbox.toml:914), live once the new image is activated<br/>(ruvector-mcp.cjs:243, memory-jev-rerank.js:100-102, agentbox.toml:963, system_one.rs:459-465, :534-593, entrypoint-unified.sh:1272-1276)
    Note over SRV: Jev option: a Jev judge, local only on request, reorders the shortlist the cosine search already returned, `score` stays the cosine<br/>and the input comes back untouched on a flag-off, a degraded result, fewer than two rows, a transport error<br/>or a best relevance below AGENTBOX_JEV_MEMORY_MIN_RELEVANCE, default 0.5 (memory-jev-rerank.js:20-25,105-106,119)
    SRV->>SH: shapeSearchResponse(res, {full, minScore, snippetChars, limit}) (ruvector-mcp.cjs:244)
    Note over SRV,SH: returned rows counted as search_hit after shaping, not awaited<br/>ruvector-mcp.cjs:245-250, separate table and gate in ES-07.11
    SH->>SH: sort best-first unless _attention or the Jev option _reranked already ordered it (memory-tools.js:165-169)
    SH->>SH: drop rows below min_score (default 0.55, RUVECTOR_SEARCH_MIN_SCORE) — not applied to<br/>the degraded ILIKE flat score (memory-tools.js:171-176)
    SH->>SH: cap to snippet_chars (default 300, RUVECTOR_SEARCH_SNIPPET_CHARS) unless full:true<br/>(memory-tools.js:179-187)
    Note over SH: replaces the removed headroom smartCrush compressor (PRD-016/ADR-034) — smartCrush<br/>silently dropped relevant hits on 64/66 audited searches and its `<<ccr:hash>>` markers<br/>were never expandable. shapeSearchResponse is pure and bounded instead (memory-tools.js:89-100)
    SH-->>AG: {results, count, min_score, snippet_chars, below_min_score?, hint?}
    Note over AG: the whole value is one memory_retrieve {key, namespace} away, or search again with full:true
```

## AB-20.4 memory_retrieve and memory_list

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant SRV as ruvector-mcp<br/>agentbox/mcp/servers/ruvector-mcp.cjs
    participant MT as memory-tools<br/>agentbox/mcp/servers/lib/memory-tools.js
    participant PG as memory_entries

    alt memory_retrieve (declared mcp/servers/ruvector-mcp.cjs:271)
        AG->>SRV: memory_retrieve(key, namespace)
        SRV->>MT: memRetrieve(key, namespace) (mcp/servers/lib/memory-tools.js:499)
        MT->>PG: SELECT key, value, source_type and evidence metadata WHERE namespace = $1 AND key = $2 AND NOT_EXPIRED ORDER<br/>BY updated_at DESC LIMIT 1 (mcp/servers/lib/memory-tools.js:502-506)
        PG-->>AG: the newest non-expired row for that exact key
        Note over MT: retrieve-by-key is EXACT, not semantic — it returns the WHOLE value, so it is unaffected<br/>by shapeSearchResponse's snippet cap (see AB-20.3) and by the 2000-char embed prefix
    else memory_list (declared mcp/servers/ruvector-mcp.cjs:283)
        AG->>SRV: memory_list(namespace, limit)
        SRV->>MT: memList(namespace, limit) (mcp/servers/lib/memory-tools.js:523)
        MT->>PG: SELECT key, value, source_type WHERE namespace = $1 AND NOT_EXPIRED ORDER BY created_at<br/>DESC LIMIT $2 (mcp/servers/lib/memory-tools.js:526-528)
        PG-->>AG: newest-first page, default limit 100
        Note over MT: memList takes a LITERAL namespace — unlike memSearch it has no "*" global branch and<br/>no wildcard namespace exclusion (see AB-20.3)
    end
    Note over SRV: the same server also registers the non-memory claude-flow surface — swarm_init mcp/servers/ruvector-mcp.cjs:322,<br/>agent_spawn mcp/servers/ruvector-mcp.cjs:327, task_orchestrate mcp/servers/ruvector-mcp.cjs:332, swarm_status mcp/servers/ruvector-mcp.cjs:337, neural_patterns mcp/servers/ruvector-mcp.cjs:342,<br/>coordination_sync mcp/servers/ruvector-mcp.cjs:361, load_balance mcp/servers/ruvector-mcp.cjs:366, performance_report mcp/servers/ruvector-mcp.cjs:371, bottleneck_analyze<br/>mcp/servers/ruvector-mcp.cjs:376, github_repo_analyze mcp/servers/ruvector-mcp.cjs:381, github_pr_manage mcp/servers/ruvector-mcp.cjs:386, workflow_create mcp/servers/ruvector-mcp.cjs:391,<br/>workflow_execute mcp/servers/ruvector-mcp.cjs:396, parallel_execute mcp/servers/ruvector-mcp.cjs:401, sparc_mode mcp/servers/ruvector-mcp.cjs:406<br/>ADR-2082 can replace these stubs with the real ruflo implementations at tools/list, narrowed to swarm,agent,rure — see AB-20.13
```

**Invariant:** a row whose `metadata.expires_at` is not a valid timestamp is neither hidden nor swept: the visibility predicate treats it as not expired and the sweep predicate as never expired, because `pg_input_is_valid` guards the cast after the prefix test (`../project/agentbox/mcp/servers/lib/memory-metadata.js:44`, `../project/agentbox/mcp/servers/lib/memory-metadata.js:61`). A value such as `2026-99-99T00` passes the prefix check, and before this guard one such row failed every read and the sweep that should delete it threw too (`../project/agentbox/mcp/servers/lib/memory-metadata.js:32-36`).

## AB-20.5 memory_hybrid_search

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant SRV as ruvector-mcp memory_hybrid_search<br/>agentbox/mcp/servers/ruvector-mcp.cjs:473
    participant HY as memHybridSearch<br/>agentbox/mcp/servers/lib/memory-hybrid.js:201
    participant XI as Xinference
    participant PG as memory_entries
    participant AGG as memory-learning-aggregates

    AG->>SRV: memory_hybrid_search(query, namespace, limit, alpha, source_type)
    Note over SRV: registered and dispatched only when RUVECTOR_HYBRID_SEARCH is on (ruvector-mcp.cjs:471, ruvector-mcp.cjs:606)
    SRV->>HY: memHybridSearch(query, namespace, limit, {alpha, sourceType})
    HY->>XI: embed the query
    alt namespace named — scoped (HYBRID GUARD, memory-hybrid.js:26-31)
        alt RUVECTOR_HYBRID_FUSION=rrf
            HY->>PG: MATERIALIZED namespace scan, two rank lists: vector by cosine, FTS rows with kw > 0 by ts_rank
            HY->>HY: fuseRrf — score = sum 1/(60 + rank), raw scores never mixed (memory-hybrid.js:88-112)
        else blend, the default
            HY->>PG: composite 0.6 cos + 0.2 importance + 0.2 recency, fused with ts_rank<br/>by ruvector_hybrid_score(alpha) (memory-hybrid.js:7-13)
        end
    else namespace absent or "*"
        HY->>PG: HNSW candidate prefetch, vector + importance + recency only, NO keyword term (memory-hybrid.js:309-339)
    end
    opt the ADR-2017 feed_retrieval admission is not refused outright, and fusion is not rrf
        HY->>AGG: ONE bounded read, LIMIT 500 (memory-hybrid.js:139-148)
        AGG-->>HY: action:<pattern> to max wilson map
        HY->>HY: re-decide admission on the observed corpus, then add 0.1 * wilson to rows whose metadata.tags intersect<br/>(memory-hybrid.js:156-167, :181-193)
        Note over HY: fail-open — any error leaves the base ranking untouched. Under rrf the bonus is WITHHELD and marked<br/>on each row, since an absolute delta would swamp a rank-fused score (memory-hybrid.js:356-362). Full producer chain in AB-21
    end
    alt any error in the fused query
        HY->>HY: degrade to memSearch, marked degraded_from hybrid_search (memory-hybrid.js:373-381)
    end
    HY-->>AG: fused results, method hybrid-fusion, hybrid-rrf or hybrid-fusion-vectoronly
    Note over HY,PG: PERF WARNING (operator measurement, not in source): memory_hybrid_search on a large namespace is slow — about<br/>72 s on ruvnet-kb — because the scoped path MATERIALIZES the whole namespace before ranking. Plain memory_search is about 100 ms
    Note over PG: the recall harness exact-token class exists to prove hybrid never trades exact-token<br/>recall for semantic gains — see AB-20.9
```

## AB-20.6 memory_orient — the OODA cold-start bundle

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant SRV as ruvector-mcp memory_orient<br/>agentbox/mcp/servers/ruvector-mcp.cjs:491
    participant G as ruvector-gates<br/>agentbox/mcp/servers/lib/ruvector-gates.js
    participant OR as memOrient
    participant PG as memory_entries
    participant AGG as memory-learning-aggregates

    AG->>SRV: memory_orient {task, namespace, semantic_limit, aggregate_limit, episodic_limit}
    Note over SRV: defaults namespace "default", semantic_limit 8, aggregate_limit 10, episodic_limit 10<br/>(mcp/servers/ruvector-mcp.cjs:497-500)
    SRV->>G: gates.memoryOrient()
    alt gate off
        G-->>AG: unknownTool — the tool is not merely disabled, it is INVISIBLE: never pushed onto TOOLS<br/>(mcp/servers/ruvector-mcp.cjs:489) and refused at dispatch (mcp/servers/ruvector-mcp.cjs:612)
    else gate on
        SRV->>OR: memOrient(task, namespace, {semanticLimit, aggregateLimit, episodicLimit}) (mcp/servers/ruvector-mcp.cjs:613-615)
        par
            OR->>PG: top-k SEMANTIC memories for the task, episodic rows excluded (memory-hybrid.js:411-420)
        and
            OR->>AGG: effectiveness AGGREGATES only when the ADR-2017 feed_routing admission lets them through,<br/>else an empty bucket plus aggregates_note (memory-hybrid.js:394-396, :464-466) — see AB-21
        and
            OR->>PG: recent EPISODIC entries for the session namespace
        end
        OR-->>AG: one cold-start bundle
    end
    Note over OR: read-only and FAIL-OPEN — any error returns an empty bundle marked degraded<br/>(mcp/servers/lib/memory-hybrid.js:49-55, mcp/servers/lib/memory-hybrid.js:473-476)
    Note over G: every gated tool follows this shape — a gate-off tool returns unknownTool rather than an<br/>error, so a disabled feature leaves no runtime trace (byte-identical-when-off)
```

## AB-20.7 memory_sweep_episodic and memory_repair_embeddings

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator or scheduler
    participant SRV as ruvector-mcp<br/>agentbox/mcp/servers/ruvector-mcp.cjs
    participant SW as memSweepEpisodic<br/>agentbox/mcp/servers/lib/memory-tools.js:768
    participant RP as memRepairEmbeddings<br/>agentbox/mcp/servers/lib/memory-tools.js:411
    participant XI as Xinference
    participant PG as memory_entries

    alt memory_sweep_episodic (declared mcp/servers/ruvector-mcp.cjs:526)
        OP->>SRV: memory_sweep_episodic(namespace, {types})
        SRV->>SW: memSweepEpisodic(namespace, opts)
        alt pg unavailable
            SW-->>OP: pg unavailable (memory-tools.js:769)
        else namespace protected and not admin
            SW-->>OP: write-protected, swept 0 (memory-tools.js:771-773)
        else types contains an unknown memory_type
            SW-->>OP: error naming the valid set from VALID_TYPES (memory-tools.js:774-782)
            Note over SW: the type filter is validated against VALID_TYPES BEFORE any delete — an unknown type<br/>never silently sweeps everything
        else valid
            SW->>PG: delete expired rows matching the type and protected-namespace clauses (memory-tools.js:796-801)
            Note over SW,PG: reconcile withdrawn references after delete even with gate off,<br/>record reconcile errors separately and forget orphan counters asynchronously<br/>memory-tools.js:802-818
            PG-->>OP: swept count
            Note over PG: INDEX LAW consequence — a bulk delete degrades the HNSW graph silently. See AB-20.10
        end
    else memory_repair_embeddings (declared mcp/servers/ruvector-mcp.cjs:458, under the SAME episodic_ttl_sweep gate)
        OP->>SRV: memory_repair_embeddings(namespace, limit, dry_run)
        SRV->>RP: memRepairEmbeddings(opts)
        RP->>RP: namespace "*" collapses to null = all namespaces, limit 1..1000 default 100 (memory-tools.js:413-414)
        RP->>PG: SELECT count(*) WHERE embedding IS NULL (memory-tools.js:420-425)
        alt dry_run
            RP-->>OP: the pending census only, repaired 0 (memory-tools.js:429-434)
        else xinference unavailable
            RP-->>OP: success false, repair cannot run (memory-tools.js:436-441)
        else repair
            RP->>PG: SELECT id, namespace, key, value WHERE embedding IS NULL ORDER BY updated_at ASC<br/>(memory-tools.js:447-451)
            loop each pending row
                RP->>XI: embed the value
                RP->>PG: UPDATE the embedding
            end
            RP-->>OP: repaired, failed, pending_before and pending after (memory-tools.js:484-496)
            Note over RP: this is the recovery path for rows admitted under RUVECTOR_EMBED_REPAIR — it is how a<br/>pending write becomes searchable
        end
    end
    Note over PG: DIVERGENCE D5 — the VisionClaw Solid Pod deleteAgentMemory() has NO REVERSE TOMBSTONE<br/>into RuVector, so deleting the pod copy does not revoke the RuVector-held agent memory.<br/>No point-in-time RuVector backup exists (SQLite-only backup-sqlite.sh), so there is no<br/>cross-store consistent restore, RPO or RTO for memory today. Cross-reference<br/>docs/DATA-authority-erasure.md before designing any right-to-erasure flow
```

## AB-20.8 The FORBIDDEN write paths

```mermaid
flowchart TB
    subgraph ok["THE ONLY SANCTIONED PATH"]
        A["Agent"] --> B["mcp__claude-flow__memory_* MCP tools"]
        B --> C["createMemoryTools backend external-pg<br/>agentbox/mcp/servers/lib/memory-tools.js:231"]
        C --> D["Xinference bge-small-en-v1.5 384-dim"]
        D --> E["INSERT with a real ruvector(384) vector"]
        E --> F["row is VISIBLE to HNSW search"]
    end
    subgraph bad["FORBIDDEN — bypasses the embedding pipeline"]
        G["claude-flow memory * CLI"] --> I["INSERT with NULL embedding"]
        H["raw SQL INSERT INTO memory_entries"] --> I
        I --> J["row is INVISIBLE to HNSW search"]
        J --> K["the write appears to succeed and the data is unfindable"]
    end
    subgraph idx["FORBIDDEN — index maintenance"]
        L["CREATE INDEX CONCURRENTLY on the RuVector HNSW AM"] --> M["VERIFIED DOUBLE-INSERTION —<br/>every tuple indexed twice"]
    end
    subgraph notes["Invariants and drift"]
        direction TB
        N1["INVARIANT ADR-2014 / DDD-016 I03: memory is written and read ONLY through the<br/>mcp__claude-flow__memory_* tools. Every learning component honours this — aggregates and<br/>cursors upsert through the governed memStore path, never raw SQL (see AB-21)"]
        N2["The governed server FAILS CLOSED on an unreachable Postgres (process.exit(1),<br/>ruvector-mcp.cjs:152-153) and there is NO sql.js fallback — so the CLI path is not a<br/>degraded mode of the same store, it is a DIFFERENT and broken store"]
        N3["Recovery from a NULL-embedding row is memory_repair_embeddings (see AB-20.7). Recovery<br/>from a degraded HNSW graph is a NON-CONCURRENT rebuild (see AB-20.10)"]
        N1 ~~~ N2 ~~~ N3
    end
```

## AB-20.9 The recall harness — the geometry merge gate

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator
    participant SH as agentbox.sh ruvector recall<br/>agentbox/agentbox.sh
    participant H as ruvector-recall-harness.mjs<br/>agentbox/scripts/ruvector-recall-harness.mjs:1
    participant FIX as recall-fixture.v1.json<br/>agentbox/scripts/recall-fixtures/recall-fixture.v1.json
    participant PG as live HNSW index
    participant EX as forced exact brute-force scan
    participant ART as backups/ruvector-sidecar/recall-runs/

    OP->>SH: ./agentbox.sh ruvector recall
    Note over SH: recall is one of the ./agentbox.sh ruvector subcommands, beside status, check, update,<br/>rollback, reindex and the gated hygiene ops (agentbox.sh:104)
    SH->>H: run the frozen fixture
    H->>FIX: load the checked-in QuerySetFixture
    loop 3 runs — median of 3 absorbs HNSW ef_search entry-point jitter (scripts/ruvector-recall-harness.mjs:30-31)
        par self-recall@10 — 200 rows (scripts/ruvector-recall-harness.mjs:15-17)
            H->>PG: the row's OWN stored embedding is the query
            PG-->>H: pass iff the row's own id survives its own top-10
            Note over H: stratified across the >=50-row namespaces, ruvnet-kb capped at about 40 percent
        and true-recall@10 — 120 rows (scripts/ruvector-recall-harness.mjs:18-22)
            H->>EX: ground truth
            H->>PG: HNSW top-10
            PG-->>H: gated score counts queries whose own row survives the top-10 (the 119/120 framing)
            Note over H: the intersection recall |HNSW n exact| / min(10,|exact|) is SURFACED ALONGSIDE but is<br/>not the gated number. Restricted to >=20-row namespaces
        and exact-token — about 20-30 literal tokens (scripts/ruvector-recall-harness.mjs:23-28)
            H->>PG: pure-vector then hybrid
            PG-->>H: literal tokens known verbatim in a bounded namespace — error codes, CUDA_ARCH, HNSW,<br/>filenames, function names
            Note over H: requirement hybrid recall >= pure-vector recall (delta >= 0) — hybrid must NEVER trade<br/>exact-token recall for semantic gains
        end
    end
    H->>H: take the MEDIAN of the 3 runs
    alt median(self) >= 175/200 AND median(true) >= 102/120 AND median(exact-token hybrid delta) >= 0 (scripts/ruvector-recall-harness.mjs:32-33)
        H-->>OP: PASS — the gate opens
    else
        H-->>OP: FAIL — the consumer may not flip its gate
    end
    H->>ART: write the per-run evidence artifact <utc>.json (scripts/ruvector-recall-harness.mjs:40-42)
    Note over H,PG: INVARIANT: the harness is READ-ONLY against the DB — no memory_store, no schema change.<br/>Classes 1 and 2 issue only kNN SELECTs, class 3 calls the governed memSearch /<br/>memHybridSearch read paths. It NEVER writes an aggregate or a fixture row (scripts/ruvector-recall-harness.mjs:37-39)
    Note over H: INVARIANT I14 / ADR-2018: no consumer that ALTERS WHAT A QUERY RETURNS may flip its gate<br/>without a passing run here — SONA apply, attention re-rank, param tuning, feed_retrieval<br/>re-rank, an embedding-model cutover, a graph-augmented orient (scripts/ruvector-recall-harness.mjs:4-9)
    Note over H: a per-namespace self-recall breakdown is surfaced but NOT gated — it catches a<br/>regression localised to one namespace that a corpus-wide average would hide (scripts/ruvector-recall-harness.mjs:34-35)
    Note over H: a fixture whose schema is ruvector-recall-fixture/v2 runs a separate harness (negatives, min_docs,<br/>stale-gold exclusion) and writes latest-receipt.v2.json, never the v1 receipt the gate reads<br/>(scripts/ruvector-recall-harness.mjs:811-845). No v2 fixture is checked in at this stamp.
    Note over OP: RESOLVED D3: the reference now separates the enforced true >= 102/120 floor<br/>from the 107/120 operational target (ruvector-memory-state.md:8).<br/>The harness still gates at >= 102/120 and self >= 175/200 (scripts/ruvector-recall-harness.mjs:32-33)
```

## AB-20.10 The index law

```mermaid
stateDiagram-v2
    [*] --> Healthy
    Healthy --> Degraded : bulk ingest
    Healthy --> Degraded : bulk deletion, e.g. memory_sweep_episodic
    note right of Degraded
        HNSW recall can fall after maintenance. Latest incident was parallel build, not proven churn. Recall drops with
        no error anywhere — nothing in the query path reports it, which is
        why the harness is the only detector.
    end note
    Degraded --> Rebuilding : SERIAL, non-concurrent rebuild; max_parallel_maintenance_workers=0
    note right of Rebuilding
        Takes about 5 minutes. This is the ONLY sanctioned recovery. It is now one command,
        ./agentbox.sh ruvector reindex --yes (ADR-2133, agentbox.sh:105): serial build beside the
        live index, one-transaction swap, recall measured before and after.
    end note
    Rebuilding --> Verifying : rebuild complete
    Verifying --> Healthy : recall harness PASSES the band (see AB-20.9)
    Verifying --> Degraded : harness FAILS
    Corrupted --> [*]
    Degraded --> Corrupted : CREATE INDEX CONCURRENTLY
    note right of Corrupted
        FORBIDDEN on the RuVector HNSW access method — VERIFIED
        DOUBLE-INSERTION, every tuple indexed twice. Never do this.
        agentbox/docs/reference/claude-context/ruvector-memory-state.md
    end note
    Healthy --> [*]
```

## AB-20.11 384-dim freeze and the inert SONA branch

```mermaid
sequenceDiagram
    autonumber
    participant SW as ruvector-sona-feeder.mjs<br/>agentbox/scripts/ruvector-sona-feeder.mjs
    participant G as gates<br/>agentbox/mcp/servers/lib/ruvector-gates.js
    participant TR as judged trajectories<br/>see AB-21
    participant SONA as ruvector_sona_learn scope agentbox_memory
    participant BIN as "@ruvector/sona@0.1.5 NAPI binary"
    participant SH as sona_health<br/>agentbox/mcp/servers/ruvector-mcp.cjs:518

    SW->>G: read sona_learn / sona_apply
    alt both OFF — the shipped state
        G-->>SW: gates off, fast exit
        Note over G: byte-identical-when-off — a default-off manifest is indistinguishable from the<br/>pre-learning product
    else hypothetically on
        SW->>TR: stream judged trajectories
        SW->>SONA: learn under a FIXED 384-dim scope
        SONA->>BIN: forward
        BIN-->>SONA: status "learned"
        Note over SW: the feeder counts fed on status learned alone (ruvector-sona-feeder.mjs:517-518), which is acceptance by learn and NOT proof of accumulation<br/>it also reports engine_accumulating, from buffered plus stored in the stats read after the batch, null when unreadable (ruvector-sona-feeder.mjs:332-335,568)
        Note over BIN: DIVERGENCE D1: the prebuilt binary HARDCODES embedding_dim = 256. A 384-dim learn<br/>returns status "learned" but ACCUMULATES NOTHING — verified live. Both gates stay off<br/>until a 384-dim-capable binary ships (agentbox.toml sona keys)
    end
    SH-->>SH: surfaces the SONA verdict for an operator
    Note over G: attention_rerank is OFF BY MEASUREMENT, not caution — on an L2-normalised corpus the<br/>attention blend is a MATHEMATICAL IDENTITY, max diff 4e-7. att = cos/sqrt(dim) on<br/>L2-normalised bge embeddings (memory-tools.js:80-85)
    Note over SONA: INVARIANT ADR-2019: one FIXED GLOBAL SONA scope, never per-namespace, dimension-tagged<br/>(D4 / I22, memory-tools.js:78). A dimension migration mints a FRESH scope and never<br/>reuses agentbox_memory
    Note over SW: DIVERGENCE D6: the v2 model-lifecycle keys embedding_dual_write,<br/>embedding_active_column, graph_backbone, param_tuning_enabled and the m3 / legacy-mining<br/>hygiene ops are DECLARED AND DEFAULT-OFF, gated on a passing recall harness run before<br/>any may flip
    Note over BIN: DIVERGENCE D2: agentbox.toml justifies the feed_retrieval flip with "78 aggregates >=20<br/>samples (2026-08-31)" while<br/>agentbox/docs/reference/claude-context/ruvector-memory-state.md records 12 from the<br/>2026-07-21 sweep. The toml is the running config and the more recent number
```

**Drift (resolved at this stamp):** the previous stamp's feeder reported only `fed`, the count of `ruvector_sona_learn` calls that returned `status:"learned"` (`agentbox/scripts/ruvector-sona-feeder.mjs:517-518`). That figure is not proof the engine kept anything: the 256-dim surface answers `learned` for a 384-dim learn it buffers nowhere (header note, `agentbox/scripts/ruvector-sona-feeder.mjs:55-56`). At this stamp `fed` still drives the cursor and the event contract, and `engineAccumulating` is added, true only when `trajectories_buffered + patterns_stored` is above zero in the post-batch stats and null when they could not be read (`agentbox/scripts/ruvector-sona-feeder.mjs:332-335`). `SonaRunCompleted` carries it as `engine_accumulating` (`agentbox/scripts/ruvector-sona-feeder.mjs:558`), and the human line now reads "N accepted by learn, M failed, engine accumulating: yes/no/unknown" (`agentbox/scripts/ruvector-sona-feeder.mjs:637`). A high `fed` beside `engine accumulating: no` therefore means the D1 binary kept nothing.

**Open:** once a 384-dim-capable binary ships, is `engine_accumulating` true or the recall harness the reading that flips the SONA gates, given the reseed guard still treats `buffered + stored == 0` as the steady state of a healthy 384-dim scope (`agentbox/scripts/ruvector-sona-feeder.mjs:55-60`)?

## AB-20.12 memory_health and the store schema

```mermaid
erDiagram
    memory_entries {
        text id PK "entryId(namespace, key)"
        text namespace "'*' means global at search time"
        text key
        jsonb value
        ruvector_384 embedding "NULL = invisible to HNSW"
        text source_type
        jsonb metadata "importance, tags, memory_type, expires_at, embedding_state, embedding_pending_since, embedding_pending_reason"
        timestamptz created_at "memList orders by this"
        timestamptz updated_at "memRetrieve and repair order by this"
    }
    patterns {
        text id PK "distilled-sha256-12-<hash(action)>"
        text type
        text pattern
        real confidence
        text source_db
        ruvector_384 embedding "embedded BEFORE insert, never NULL"
        jsonb metadata "provenance judge:trajectory"
    }
    trajectories {
        text id PK
        text task
        text agent
        text status
        timestamptz started_at
        timestamptz ended_at "set by the rollup UPDATE"
        bool success
        jsonb metadata
    }
    trajectory_steps {
        text id PK
        text trajectory_id FK
        text action "low-cardinality command pattern"
        jsonb result "outcome, signal, failure_mode, token_count, duration_ms when no column"
        real quality "1.0 clean, 0.85 stderr noise, 0.0 failure"
        int step_order
        float duration_ms "added by migration, may legitimately be 0 or NULL"
    }
    trajectories ||--o{ trajectory_steps : "has"
    trajectory_steps ||--o{ patterns : "distilled into"
    trajectory_steps ||--o{ memory_entries : "aggregated into ns memory-learning-aggregates"
```

**What it shows.** `expires_at` is a key inside `metadata`, not a column: every read path filters on `metadata->>'expires_at'` through `pg_input_is_valid` (`../project/agentbox/mcp/servers/lib/memory-metadata.js:44`). A distilled pattern is upserted with `type`, `pattern`, `confidence`, `metadata`, `source_db` and a 384-dim vector (`../project/agentbox/scripts/ruvector-pattern-distill.mjs:371-379`), and a cluster whose embedding fails is skipped rather than inserted with a NULL vector (`../project/agentbox/scripts/ruvector-pattern-distill.mjs:445-456`). A step row carries `duration_ms` as a column only when the migration added it; otherwise the duration rides in `result` (`../project/agentbox/management-api/lib/trajectory-store.js:144-164`). The `memory_entries` DDL lives in the sidecar image, not this repository, so its column types are read from the queries, not from a schema file.

## AB-20.13 ADR-2082 — one pinned Ruflo capability, orchestration forwarded to a filtered child, memory never

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant SRV as ruvector-mcp.cjs<br/>agentbox/mcp/servers/ruvector-mcp.cjs:1
    participant G as gates.orchestrationProxy<br/>agentbox/mcp/servers/lib/ruvector-gates.js:42
    participant OP as createOrchestrationProxy<br/>agentbox/mcp/servers/lib/orchestration-proxy.js:216
    participant CH as ruflo mcp start child
    participant PG as ruvector-postgres

    Note over G: gate is projected at boot from the manifest, agentbox.toml:453<br/>into RUVECTOR_ORCHESTRATION_PROXY by entrypoint-unified.sh:1633<br/>apply class boot, management-api/lib/system-manifest.js:257
    SRV->>G: orchestrationProxy()
    alt gate off
        G-->>SRV: false, orchestration stays null
        Note over SRV: no orchestration child or child tools.<br/>Memory schemas keep their own gates, including evidence references. See AB-20.4
    else gate on
        G-->>SRV: true
        SRV->>OP: createOrchestrationProxy({log}) — nothing is spawned yet
        AG->>SRV: tools/list
        SRV->>OP: advertise(TOOLS) (mcp/servers/lib/orchestration-proxy.js:354)
        OP->>CH: lazy spawn, CLAUDE_FLOW_MCP_TOOLS = categories from RUVECTOR_ORCHESTRATION_TOOLS<br/>(mcp/servers/lib/orchestration-proxy.js:224,:289)
        Note over CH: running config narrowed 2026-09-25 to swarm,agent, then widened by the 2026-10-26 ADR amendment:<br/>orchestration_tools = swarm,agent,rure (agentbox.toml:454), task and coordination stay dropped (~185 tok/tool).<br/>swarm_init / agent_spawn and the eight ruRE static-analysis tools forward, task_orchestrate / coordination_sync<br/>stay honest stubs. The ADR body still calls the ruRE widening source-verified and STAGED (ADR-2082-orchestration-proxy-behind-governed-memory-server.md:73-74), but its close-out of 2026-10-30 records activation staged to live after a tools/list on the running image returned 56 tools including the rure set (ADR-2082-orchestration-proxy-behind-governed-memory-server.md:296-298)
        CH-->>OP: its tools/list
        OP->>OP: drop every denied name before merging (mcp/servers/lib/orchestration-proxy.js:125)
        Note over OP: INVARIANT ADR-2014 — DENIED_PREFIXES memory_, agentdb_, embeddings_,<br/>hooks_, agentic_flow_, ruvllm_, agenticow_ are enforced on the PROXY side<br/>whatever filter the child honours, so ruflo SQLite memory is unreachable<br/>through this server (mcp/servers/lib/orchestration-proxy.js:43)
        OP-->>SRV: merged list, legacy v2 names kept as shimmed aliases (mcp/servers/lib/orchestration-proxy.js:162)
        AG->>SRV: tools/call swarm_init
        SRV->>OP: handles(name) then call(name, args) (mcp/servers/ruvector-mcp.cjs:676-678)
        OP->>CH: forwarded tools/call with the shimmed target and arguments
        alt child answers
            CH-->>OP: content blocks, unwrapped to the upstream payload
            OP-->>AG: payload plus _proxied_as when the name was an alias (mcp/servers/lib/orchestration-proxy.js:378)
        else child absent, slow or dead
            OP-->>AG: ok false, error orchestration_unavailable (mcp/servers/lib/orchestration-proxy.js:382)
            Note over OP,AG: FAIL-OPEN FOR ORCHESTRATION ONLY — advertise() returns the local stub list<br/>unchanged on any failure (mcp/servers/lib/orchestration-proxy.js:363-365)
        end
    end
    AG->>SRV: memory_store / memory_search
    SRV->>PG: always ruvector-postgres, never the child
    Note over SRV,PG: INVARIANT — memory_* is never forwarded. The decision is recorded in<br/>docs/adr/ADR-2082-orchestration-proxy-behind-governed-memory-server.md:138-141<br/>and the manifest note repeats it at agentbox.toml:453
    Note over SRV,PG: DOC-DRIFT: the ADR's Decision prose says the category default is "swarm,agent,task,coordination"<br/>(ADR-2082-orchestration-proxy-behind-governed-memory-server.md:134, still the code default, orchestration-proxy.js:46) and its<br/>"Deployment narrowed" paragraph says the running manifest sets "swarm,agent" (ADR-2082-orchestration-proxy-behind-governed-memory-server.md:209),<br/>but agentbox.toml:454 now reads "swarm,agent,rure" — CODE is authoritative
    Note over SRV: DEBT — the close handler drains in-flight requests for up to 30 s because a slow<br/>first tools/list can outlive stdin (mcp/servers/ruvector-mcp.cjs:765-801)
```

**What it shows.** The governed server is the only registered MCP entry; the orchestration families it forwards come from one lazily spawned, allowlisted Ruflo child, and the proxy drops every `memory_*` and sibling prefix before merging the child's list, whatever the child honours.

**Why it is this way.** ADR-2082 was amended on 2026-10-23 to treat Ruflo as one pinned capability projected differently per host (`../project/agentbox/docs/adr/ADR-2082-orchestration-proxy-behind-governed-memory-server.md:76-82`), and on 2026-10-26 to add the `rure` category to the same child rather than register a second server (`../project/agentbox/docs/adr/ADR-2082-orchestration-proxy-behind-governed-memory-server.md:61-68`).

**Tension (ADR-2082 vs manifest) - RESOLVED 2026-10-30:** the ADR was `activation_status: staged` and required an image build and a live tool-list/call check before claiming activation (`../project/agentbox/docs/adr/ADR-2082-orchestration-proxy-behind-governed-memory-server.md:73-74`) while the running manifest already listed `rure` in `orchestration_tools` (`../project/agentbox/agentbox.toml:454`). The ADR is now `accepted` / `complete` / `live` (`../project/agentbox/docs/adr/ADR-2082-orchestration-proxy-behind-governed-memory-server.md:5-7`): the close-out ran `initialize` then `tools/list` against the baked server and got 56 tools, the projected `agent_*`, `swarm_*` and eight `rure_*` tools among them and no forwarded `memory_*` tool (`../project/agentbox/docs/adr/ADR-2082-orchestration-proxy-behind-governed-memory-server.md:296-298`). The proxy's denial of a forwarded `memory_*` call was not re-exercised.

**Invariant:** the ruRE widening does not touch the deny list; `DENIED_PREFIXES` is enforced on the proxy side whatever categories the child is given (`../project/agentbox/mcp/servers/lib/orchestration-proxy.js:43`).

## Audit qualification — 2026-09-07

The 2026-09-05 Agentbox recall closeout records self 189/200 and true 115/120 after a **serial** rebuild, versus self 151/200 after parallel rebuilding. These are historical receipts, not a fresh benchmark. The local RuVector source contains `hnsw_bulkdelete` and deleted-node flags; neither proves a deployed bulk-delete recall regression. Keep cross-store reverse tombstones (ADR-2060) distinct from index tombstones. No database mutation or reindex was performed. See [audit](../../estate-review/2026-09-07-agentbox-audit.md).


Reviewed at agentbox e458b308: the memory evidence and read-count additions are drawn in [ES-07.11](../estate/07-memory-and-embedding-estate.md#es-0711-read-counters-observe-returned-rows-without-updating-the-indexed-entries). The registered answer experiment is separate from the recall geometry gate; no recall run, consolidation job or runtime activation is performed by this review. Historical measurements retain their dates.
