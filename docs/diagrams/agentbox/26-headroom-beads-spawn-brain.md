---
id: AB-26
title: Headroom compression, the beads work-DAG, typed spawn and RuvNet grounding
area: agentbox
governing:
  - ../project/agentbox/docs/GOVERNANCE-capabilities.md
  - ../project/agentbox/docs/LEARNING-memory.md
adrs: [ADR-2004, ADR-2005, ADR-2020]
sources:
  - ../project/agentbox/crates/headroom-napi/src/lib.rs
  - ../project/agentbox/crates/headroom-napi/src/types.rs
  - ../project/agentbox/crates/headroom-napi/src/smart_crusher.rs
  - ../project/agentbox/crates/headroom-napi/src/log_compressor.rs
  - ../project/agentbox/crates/headroom-napi/src/diff_compressor.rs
  - ../project/agentbox/crates/headroom-napi/src/content_router.rs
  - ../project/agentbox/crates/headroom-napi/src/ccr_store.rs
  - ../project/agentbox/management-api/lib/headroom.js
  - ../project/agentbox/management-api/lib/headroom-mcp-tools.js
  - ../project/agentbox/management-api/adapters/beads/local-sqlite.js
  - ../project/agentbox/management-api/adapters/beads/external.js
  - ../project/agentbox/management-api/adapters/beads/off.js
  - ../project/agentbox/management-api/adapters/beads/placeholder.js
  - ../project/agentbox/management-api/adapters/index.js
  - ../project/agentbox/mcp/servers/lib/typed-spawn.js
  - ../project/agentbox/mcp/servers/lib/typed-spawn.test.js
  - ../project/agentbox/docs/archive/prd/PRD-016-context-compression-caching.md
  - ../project/agentbox/mcp/servers/substrate-tools.js
  - ../project/agentbox/mcp/ruvnet-brain/server.js
  - ../project/agentbox/config/hooks/ruvnet-brain-ground.cjs
  - ../project/agentbox/tests/contract/beads.contract.spec.js
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/mcp/servers/lib/ontology-local.js
  - ../project/agentbox/management-api/lib/headroom-evidence.js
  - ../project/agentbox/services/agentbox-manifest/src/system_one.rs
  - ../project/agentbox/management-api/routes/memory.js
  - ../project/agentbox/management-api/server.js
  - ../project/agentbox/mcp/mcp.json
  - ../project/agentbox/management-api/adapters/contract-versions.js
verified_commit: 76ad253ae575d61eb43a2bdefeb163f8247cabb8
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (none): headroom, beads, typed spawn and RuvNet grounding have no Stratum counterpart; a Rust Headroom compactor is only planned (Step 4d in Stratum's `docs/design/roadmap.md`)."
---

## AB-26.1 headroom — lazy native load and slot gating

```mermaid
sequenceDiagram
    autonumber
    participant MW as memory search route, the ONLY compress#40;#41; caller<br/>agentbox/management-api/routes/memory.js:276
    participant H as headroom.compress<br/>agentbox/management-api/lib/headroom.js:193
    participant LN as _loadNative<br/>agentbox/management-api/lib/headroom.js:40
    participant CFG as _readManifestConfig<br/>agentbox/management-api/lib/headroom.js:56
    participant ADDON as headroom_napi.node<br/>/opt/agentbox/lib/headroom/headroom_napi.node
    participant CR as _detectContentType (JS-local)<br/>agentbox/management-api/lib/headroom.js:159

    Note over MW,H: init#40;#41; runs once at management-api boot (management-api/server.js:1531-1532), until it succeeds compress#40;#41;<br/>passes through (headroom.js:206)
    MW->>H: compress(JSON of the ranked results, "memory", opts)
    alt slot == events
        H-->>MW: input UNCHANGED
        Note over H: HARD-CODED regardless of manifest config — the AUDIT TRAIL MUST NEVER BE COMPRESSED<br/>(headroom.js:15-17). agentbox.toml:2579 events = false agrees, but the code does not<br/>trust it
    else slot not enabled in [compression.slots]
        H->>CFG: read the manifest
        Note over CFG: agentbox.toml:2576-2581 — memory true, pods true, events false, beads true, orchestrator<br/>false
        H-->>MW: input UNCHANGED — fail-open
    else compression.enabled false (agentbox.toml:2570)
        H-->>MW: input UNCHANGED — fail-open
    else enabled and slot on
        H->>LN: load the addon on FIRST CALL, not at require() time
        Note over LN: lazy so management-api startup is unaffected when the addon is not installed. Sentinels<br/>— null not yet attempted, false unavailable, object loaded (headroom.js:29-32)
        alt addon absent
            LN-->>H: false
            H-->>MW: input UNCHANGED — fail-open (headroom.js:12-14)
        else loaded
            LN->>ADDON: bind the N-API surface
            H->>CR: _detectContentType(input)
            Note over CR: DOC-DRIFT: a SEPARATE, simpler JS-local heuristic (headroom.js:159-179) — NOT the native<br/>content_router::detect used by headroom.detectContentType() / AB-26.3. Different label set:<br/>json_array | diff | log | text, not json_array | unified_diff | log_output | unknown
            CR-->>H: json_array | diff | log | text
            H->>ADDON: the matching compressor — see AB-26.2
            ADDON-->>H: CompressResult with CCR sentinels
            H-->>MW: compressed payload
        end
    end
    Note over H: INVARIANT: fail-open everywhere — when the native addon is absent or compression is off,<br/>compress() returns the input unchanged (headroom.js:12-14)
```

**Open:** since this stamp `headroom.js` also exports `compressSelected`, a lazy-loaded Jev option (off in code, opted in by `[system_one.consumers].headroom_evidence` at `../project/agentbox/agentbox.toml:970`, staged until a rebuild, so not live; local-only on request, `AGENTBOX_JEV_HEADROOM_LOCAL_ONLY` is exported 1 only when the consumer is listed in `[system_one].local_only`, and the shipped manifest now lists `headroom_evidence` there (`../project/agentbox/agentbox.toml:930`), so it stays on the LAN laya route: `../project/agentbox/management-api/lib/headroom-evidence.js:27-29,116`, `../project/agentbox/services/agentbox-manifest/src/system_one.rs:544,580-593`) that ranks authorised excerpts for the task before running the same `compress()` over them (`../project/agentbox/management-api/lib/headroom.js:407-409`, `../project/agentbox/management-api/lib/headroom-evidence.js:3-8`); it reorders and never drops, and is not drawn here.

**Tension:** `[compression.slots]` enables `pods` and `beads` (`../project/agentbox/agentbox.toml:2578`, `../project/agentbox/agentbox.toml:2580`), and `headroom.js` describes slot gating for every adapter slot (`../project/agentbox/management-api/lib/headroom.js:13-14`), but the only caller of `compress()` in management-api is the memory search route (`../project/agentbox/management-api/routes/memory.js:269-280`). No adapter middleware compresses pod writes or bead payloads, so those two switches have nothing to switch.

## AB-26.2 The three content-aware compressors and the CCR store

```mermaid
sequenceDiagram
    autonumber
    participant JS as headroom.detectContentType<br/>agentbox/management-api/lib/headroom.js:341
    participant ROUTE as detect_content_type<br/>agentbox/crates/headroom-napi/src/lib.rs:54
    participant SC as smart_crush<br/>agentbox/crates/headroom-napi/src/lib.rs:22
    participant LC as compress_log<br/>agentbox/crates/headroom-napi/src/lib.rs:33
    participant DC as compress_diff<br/>agentbox/crates/headroom-napi/src/lib.rs:44
    participant CCR as ccr_store<br/>agentbox/crates/headroom-napi/src/ccr_store.rs
    participant DB as SQLite CCR store

    JS->>ROUTE: detect_content_type(input)
    Note over ROUTE: regex probes — ISO-8601, syslog, CLF and kernel dmesg timestamp shapes identify<br/>log_output (content_router.rs:6-13)
    Note over JS,ROUTE: DOC-DRIFT: this Rust router is reached ONLY through the exported headroom.detectContentType()<br/>(headroom.js:341) — the tool path in AB-26.3. The adapter-dispatch compress() in AB-26.1 does NOT<br/>call it: compress() routes on its own simpler JS-local _detectContentType (headroom.js:159-179,<br/>labels json_array/diff/log/text) before reaching the SAME native smartCrush/compressLog/compressDiff<br/>below — two detectors, one set of compressors
    alt json_array
        JS->>SC: smart_crush(input, SmartCrushOptions)
        SC->>SC: analyse the schema, preserve ANCHORS and OUTLIERS, sample the rest
        Note over SC: target_ratio default 0.3 in-crate (smart_crusher.rs:11), min_items default 2.<br/>agentbox.toml:2574 sets an aggressive target_ratio = 0.15 — keep about 15 percent
        SC->>CCR: emit a CCR sentinel per DROPPED row
    else log_output
        JS->>LC: compress_log(input, LogCompressOptions)
        LC->>LC: normalise variable runs — NUMBER_RE 2+ digits, UUID_RE — then fold repeats
    else unified_diff
        JS->>DC: compress_diff(input, DiffCompressOptions)
        DC->>DC: sample context lines when the context-to-changes ratio exceeds context_ratio default 3.0<br/>(diff_compressor.rs:6)
        alt input empty
            DC-->>JS: empty CompressResult, original_bytes 0
        end
    end
    CCR->>DB: ccr_store_entry(hash, original) — lib.rs:61
    Note over CCR,DB: BLAKE3 hash prefix, 24 hex chars, identifies the stored content (types.rs:5-12).<br/>Process-global singleton via OnceLock (ccr_store.rs:11-12), DashMap over a rusqlite<br/>Connection
    Note over DB: backend sqlite (memory also supported, redis DEFERRED), ttl_minutes 30, max_entries 1000<br/>with LRU eviction (agentbox.toml:2571-2573)
    JS-->>JS: CompressResult {compressed, original_bytes, ...}
```

## AB-26.3 headroom MCP tools

> **Superseded** by AB-26.10 at 1d26ebe (frozen at 59b1aca).

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant T as headroom-mcp-tools<br/>agentbox/management-api/lib/headroom-mcp-tools.js
    participant H as headroom.js
    participant N as headroom-napi
    participant DB as CCR store

    alt headroom_compress (headroom-mcp-tools.js:65)
        AG->>T: headroom_compress {content, content_type}
        Note over T: content_type enum json_array | log_output | unified_diff | auto
        T->>H: smartCrush / compressLog / compressDiff directly, never compress#40;#41;, so no slot gate applies (headroom.js:355,365,375)
        Note over T,H: auto routes on the native detectContentType, and unknown, code and prose fall to smartCrush<br/>(headroom-mcp-tools.js:166-186)
        H->>N: the matching compressor
        N->>DB: originals stored in the CCR cache for later retrieval
        N-->>AG: compressed payload with CCR sentinels
    else headroom_retrieve (headroom-mcp-tools.js:34)
        AG->>T: headroom_retrieve {hash}
        Note over T: hash is the BLAKE3 prefix, 24 hex chars
        T->>H: retrieve(hash) (headroom.js:286)
        H->>N: ccr_retrieve(hash) (lib.rs:70)
        N->>DB: lookup
        alt entry expired or evicted
            DB-->>N: None
            N-->>AG: error — the entry has expired or was evicted
        else present
            DB-->>N: Some(Buffer)
            N-->>AG: decompressed content and size
        end
    else headroom_stats (headroom-mcp-tools.js:53)
        AG->>T: headroom_stats {}
        T->>H: stats() (headroom.js:305)
        H->>N: ccr_stats() (lib.rs:78)
        N-->>AG: CcrStoreStats — entry count, bytes stored, hit and miss counts, hit rate
    end
    Note over H,N: init_compression(CompressionConfig) (lib.rs:87) is called from headroom.js init<br/>(headroom.js:118, headroom.js:141) with the manifest overrides. retrieve#40;#41; answers null until init has run,<br/>which the tool reports as expired (headroom.js:287, headroom-mcp-tools.js:124-125)
```

**Debt:** the three headroom tools are defined and exported, but no MCP server or route loads `headroom-mcp-tools.js` at this revision: the only reference to it outside the file is an archived ADR. An agent cannot reach `headroom_retrieve`, so a CCR sentinel in a compressed memory result has no agent-facing way back to its original (`../project/agentbox/management-api/lib/headroom-mcp-tools.js:89-93`, `../project/agentbox/management-api/lib/headroom-mcp-tools.js:111`). Closing it means registering the tools on a served MCP surface, or deleting the module.

## AB-26.4 The beads adapter contract

```mermaid
classDiagram
    class BeadsAdapter {
        <<interface>>
        +CONTRACT_VERSION
        +createEpic(opts) Epic
        +createChild(opts) Child
        +claim(id, actor) Bead
        +close(id, outcome) Bead
        +addDependency(childId, blockerId, type) void
        +getReady(filter) List~Bead~
        +show(id) Bead
    }
    class LocalSqliteBeadsAdapter {
        createEpic management-api/adapters/beads/local-sqlite.js:78
        createChild management-api/adapters/beads/local-sqlite.js:113
        claim management-api/adapters/beads/local-sqlite.js:145
        close management-api/adapters/beads/local-sqlite.js:168
        addDependency management-api/adapters/beads/local-sqlite.js:195
        getReady management-api/adapters/beads/local-sqlite.js:236
        show management-api/adapters/beads/local-sqlite.js:259
    }
    class ExternalBeadsAdapter {
        addDependency management-api/adapters/beads/external.js:48
        getReady management-api/adapters/beads/external.js:52
    }
    class OffBeadsAdapter {
        addDependency management-api/adapters/beads/off.js:23 throws AdapterDisabled
        getReady management-api/adapters/beads/off.js:24 throws AdapterDisabled
    }
    class BeadsAdapterPlaceholder {
        getReady management-api/adapters/beads/placeholder.js:18 throws AdapterDisabled
    }
    BeadsAdapter <|.. LocalSqliteBeadsAdapter
    BeadsAdapter <|.. ExternalBeadsAdapter
    BeadsAdapter <|.. OffBeadsAdapter
    BeadsAdapter <|.. BeadsAdapterPlaceholder
    note for BeadsAdapter "One of the FIVE adapter slots (beads, pods, memory, events, orchestrator — legacy<br/>ADR-005). Every slot resolves to local-*, external or off, and tests/contract must pass<br/>for ALL THREE implementation classes per slot. Never a client-only or standalone-only<br/>feature"
    note for LocalSqliteBeadsAdapter "CONTRACT_VERSIONS.beads is asserted valid semver AND matched against a canonical fixture<br/>value by the contract spec (beads.contract.spec.js:70-79). addDependency/dep-aware<br/>getReady were resurrected in beads 1.1.0"
    note for OffBeadsAdapter "the off class raises AdapterDisabled on EVERY method — asserted by<br/>beads.contract.spec.js:81"
    note for BeadsAdapterPlaceholder "DOC-DRIFT: this is the GENERIC cross-slot 'off' fallback (adapters/index.js:120-134), not a<br/>beads-specific class — requireImpl only reaches placeholder.js when off.js is absent for a<br/>slot. Since beads/off.js exists, this class is DEAD for the beads slot today"
```

## AB-26.5 Work-DAG readiness semantics

```mermaid
stateDiagram-v2
    [*] --> Open : createEpic or createChild
    Open --> Blocked : addDependency(childId, blockerId, "blocks")
    note right of Blocked
        getReady WITHHOLDS childId until EVERY blocker is closed
        (local-sqlite.js:181, :195, :236). Asserted by
        beads.contract.spec.js:141 — "addDependency gates readiness:
        a blocked bead is withheld until its blocker closes".
    end note
    Blocked --> Ready : every blocker closed
    Open --> Ready : no dependencies
    note right of Ready
        getReady returns only UNCLAIMED children (actor IS NULL) —
        beads.contract.spec.js:128. With no filter it returns all
        unclaimed open beads (:205).
    end note
    Ready --> Claimed : claim(id, actor)
    Claimed --> Claimed : re-claim by the SAME actor is a no-op
    note right of Claimed
        claim is IDEMPOTENT for the same actor
        (beads.contract.spec.js:110) and throws a typed AlreadyClaimed
        when ANOTHER actor holds the bead (:183).
    end note
    Claimed --> Closed : close(id, outcome)
    Ready --> Closed : close(id, outcome)
    Closed --> Closed : close is idempotent, returns closed status
    note right of Closed
        close sets status=closed and records the outcome
        (beads.contract.spec.js:120). Closing an already-closed bead
        returns closed status rather than throwing (:198).
        claim then close preserves the ORIGINAL actor (:219).
    end note
    Closed --> [*]
    note right of Open
        Typed failures: show throws NotFound for an unknown id
        (beads.contract.spec.js:176) and createChild throws NotFound
        when parent_id is unknown (:192). createEpic assigns unique
        ids across calls (:213). SLO — createEpic p95 under 200 ms,
        the in-process local-sqlite floor for the 50 req/s SLO (:235).
        Dispatch middleware for this slot is AB-04.
    end note
```

## AB-26.6 typed-spawn — typed, DID-owned recursive spawn

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant ST as substrate-tools spawn_child<br/>agentbox/mcp/servers/substrate-tools.js:108
    participant CTX as createSpawnContext<br/>agentbox/mcp/servers/lib/typed-spawn.js:74
    participant VAL as validateIris<br/>agentbox/mcp/servers/lib/typed-spawn.js:52
    participant ONT as local ontology<br/>agentbox/mcp/servers/lib/ontology-local.js — see AB-25
    participant BEADS as beads adapter<br/>agentbox/management-api/adapters/beads/local-sqlite.js

    AG->>ST: spawn_child {title, skill, input_iris, blocked_by, epic_id, epic_title, owner}
    Note over ST: only `title` is required (substrate-tools.js:121)
    ST->>CTX: createSpawnContext(opts)
    CTX->>CTX: owner = opts.owner or AGENTBOX_REFINE_OPERATOR or did:nostr:jjohare (:76)
    alt no epicId supplied
        CTX->>BEADS: createEpic({title, tags: ["owner:<did>"]})
        Note over CTX,BEADS: OWNERSHIP is an axis distinct from `actor`, which is the CLAIM — who WORKS the bead. The<br/>owner DID rides in tags so getReady (actor IS NULL) still treats children as runnable,<br/>and a worker can claim-and-run WITHOUT taking ownership. This is the<br/>sovereign-ownership-vs-claim separation (:79-83)
    end
    CTX->>VAL: validateIris(ontology, inputIris, "input")
    loop each IRI
        VAL->>ONT: classGet({iri})
        alt unknown
            ONT-->>VAL: error
            VAL-->>AG: throw "input references unknown ontology IRIs: ..."
            Note over VAL: INVARIANT: an unknown IRI is REJECTED BEFORE ANY WORK IS SPAWNED (:15-16, :95)
        else known
            ONT-->>VAL: canonical IRI
        end
    end
    CTX->>BEADS: createChild({title, parent_id: epicId, tags: [owner:<did>, skill:<skill>, in:<iri>...]})
    Note over CTX,BEADS: actor is left NULL so the child stays runnable in getReady until a worker claims it<br/>(:100-101)
    loop each blocker in blockedBy
        CTX->>BEADS: addDependency(child.id, blocker) — a work-DAG edge (:104)
    end
    CTX-->>AG: {beadId, epicId, owner, skill, typedInput, status}
    Note over AG,CTX: prime-agent's rlm() spawns ANONYMOUS, UNTYPED children — the adoptable here is the<br/>CONTRACT prime lacks: a child bead under the parent epic, typed IRIs, and inherited DID<br/>ownership (:7-20)
    Note over CTX: the heavy lifting — retrieval, reasoning, actual agent execution — stays with the<br/>ORCHESTRATOR. This is a thin typing+attribution+ownership skin over a spawn (:20-21).<br/>Dispatch is AB-04
```

**Drift:** the module header still says the child "inherits the parent's DID/Nostr identity as its actor" (`../project/agentbox/mcp/servers/lib/typed-spawn.js:17-18`), while the code deliberately leaves `actor` null and carries the owner in tags (`../project/agentbox/mcp/servers/lib/typed-spawn.js:80-84`, `../project/agentbox/mcp/servers/lib/typed-spawn.js:99-101`). The code is the intended design; the header predates it.

## AB-26.7 spawn_ready and spawn_complete

> **Superseded** by AB-26.11 at 1d26ebe (frozen at 59b1aca).

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant ST as substrate-tools<br/>agentbox/mcp/servers/substrate-tools.js
    participant CTX as spawn context<br/>agentbox/mcp/servers/lib/typed-spawn.js
    participant VAL as validateIris<br/>agentbox/mcp/servers/lib/typed-spawn.js:40
    participant BEADS as beads adapter

    alt spawn_ready (substrate-tools.js:125)
        AG->>ST: spawn_ready {epic_id, owner}
        Note over ST: epic_id is REQUIRED
        ST->>CTX: ready() (typed-spawn.js:108)
        CTX->>BEADS: getReady({parent_id: epicId})
        BEADS-->>CTX: only children whose blockers are ALL closed and whose actor IS NULL
        CTX-->>AG: [{beadId, title, actor}]
    else spawn_complete (substrate-tools.js:130)
        AG->>ST: spawn_complete {bead_id, epic_id, output_iris, outcome}, both ids required (substrate-tools.js:141)
        ST->>CTX: completeChild(beadId, {outputIris, outcome})
        CTX->>VAL: validateIris(ontology, outputIris, "output")
        alt any unknown output IRI
            VAL-->>AG: throw "output references unknown ontology IRIs: ..."
            Note over VAL: the bead is NOT closed — typing is enforced on the way OUT as well as in (:101-102)
        else all known
            CTX->>BEADS: close(beadId, outcome or "done")
            BEADS-->>CTX: closed
            CTX-->>AG: {beadId, owner, typedOutput, status}
        end
    end
    Note over ST: the substrate-tools server also exposes refine mcp/servers/substrate-tools.js:34, refine_validate mcp/servers/substrate-tools.js:51, refine_rollback<br/>mcp/servers/substrate-tools.js:56, refine_history mcp/servers/substrate-tools.js:61, refine_list mcp/servers/substrate-tools.js:70 and the working-set family ws_note mcp/servers/substrate-tools.js:77, ws_get<br/>mcp/servers/substrate-tools.js:86, ws_list mcp/servers/substrate-tools.js:91, ws_drop mcp/servers/substrate-tools.js:96, ws_revalidate mcp/servers/substrate-tools.js:101 — see AB-22 and AB-25
    Note over ST,BEADS: every call builds a NEW spawn context with dbPath AGENTBOX_BEADS_DB (substrate-tools.js:169,174,178)<br/>mcp.json:224 defaults it to empty, and typed-spawn.js:34 turns empty into :memory: — see the Tension below
    Note over ST: REJECTED ADR-2074 (decision_status rejected): the ADR-051 distillation tools are not to become a discrete MCP server<br/>holding the harness signing key - none of D2 or D3 exists, so there is<br/>no distill tool, no job URN kind and no job_urn field. See AB-24
```

**Tension:** the handler comment says the spawn tools use a "persistent beads.db so ready/complete see prior state" (`../project/agentbox/mcp/servers/substrate-tools.js:167`), but the MCP registration passes `AGENTBOX_BEADS_DB` through with an empty default (`../project/agentbox/mcp/mcp.json:224`) and `loadDeps` maps an empty path to `:memory:` before the adapter's own `$WORKSPACE/beads.db` default can apply (`../project/agentbox/mcp/servers/lib/typed-spawn.js:31-35`, `../project/agentbox/management-api/adapters/beads/local-sqlite.js:63-64`). Each tool call opens a fresh connection, so with the shipped default `spawn_ready` sees no children and `spawn_complete` cannot find the bead `spawn_child` made. Source tracing only; no runtime call was made. Closing it means defaulting the path to the workspace database in `loadDeps`, or setting `AGENTBOX_BEADS_DB` in the registration.

## AB-26.8 RuvNet Brain grounding — three-tier trigger and sentence scope

```mermaid
sequenceDiagram
    autonumber
    participant U as User prompt
    participant CC as Claude Code UserPromptSubmit
    participant HK as analyse<br/>agentbox/config/hooks/ruvnet-brain-ground.cjs:90
    participant MCP as ruvnet-brain server<br/>agentbox/mcp/ruvnet-brain/server.js:193
    participant KB as ruvnet-kb namespace<br/>see AB-20

    U->>CC: prompt text
    CC->>HK: main() reads hook.userInput or hook.prompt (:121)
    HK->>HK: sentences(text) — split on sentence end or newline (:85-87)
    HK->>HK: DISTINCTIVE_RE test on the WHOLE text (:96)
    Note over HK: DISTINCTIVE names fire alone — only ever mean upstream: ruvnet, ruv-net,<br/>github.com/ruvnet, @ruvector/*, @ruflo/*, qudag, ruv-fann, ruv-swarm, synthlang,<br/>dspy.ts, rulake, agenticow, rupixel, ruview, safla, agent-harness-generator,<br/>cve-bench (:37-42)
    alt no distinctive match
        HK->>HK: per sentence, ESTATE_RE AND CUE_RE both true (:97)
        Note over HK: ESTATE names — ruvector, claude-flow, ruflo, agentdb, agentic-flow, agentic-qe,<br/>reasoningbank, sona, rvf (:44-48) — need an UPSTREAM_CUE in the SAME sentence:<br/>upstream, internals, source code, npm, crate, release notes, "how does X work" (:50-57)
    end
    HK->>HK: for each CLASSICAL_SUBS pattern, sentence match AND SELECTION intent (:101-109)
    Note over HK: pinecone/pgvector/chromadb/weaviate to ruvector-agentdb — langchain/llamaindex to<br/>ruflo-agentic-flow — hnswlib to @ruvector/rvf (:59-67) — SELECTION requires use/adopt/<br/>switch/migrate/replace/vs/recommend/choose in the SAME sentence (:70)
    HK->>HK: join parts, truncate at MAX_CONTEXT_CHARS 1200 with an ellipsis (:111-112)
    alt no parts
        HK-->>CC: analyse returns '' — main() returns, NO injection (:121-122)
    else parts non-empty
        HK->>HK: emitContext(ctx) — lib/hook-output.cjs (:123-124)
        HK-->>CC: hookSpecificOutput.additionalContext — a GROUNDING directive to call search_ruvnet<br/>before asserting, plus up to two REDIRECT lines for classical substitutes
        CC->>MCP: search_ruvnet (ruvnet-brain/server.js:201)
        MCP->>KB: semantic search over the reference corpus
        KB-->>MCP: hits
        MCP-->>CC: grounded evidence
        opt status probe
            CC->>MCP: ruvnet_brain_status (ruvnet-brain/server.js:217)
        end
        Note over MCP: status now also reports ingest release provenance — content_addressed,<br/>archive/receipt sha256, sig presence and verification (ruvnet-brain/server.js:175-185).<br/>Pre-2026-10-03 ingests carry none
    end
    Note over HK: FAIL-OPEN: unparseable stdin JSON returns before analyse runs (:120) — main() always<br/>exits 0 via .finally (:128)
    Note over HK: INVARIANT: an ESTATE name or a CLASSICAL_SUBS term only counts alongside its cue in the<br/>SAME sentence — a long pasted log cannot pair words from unrelated lines (:85-87)
    Note over KB: DIVERGENCE: ruvnet-kb and the knowledge-* namespaces are LOW-RECALL — scoped R@10 about<br/>9-11 percent — until candidate-bounded hybrid lands. ruvnet-kb is also a PROTECTED<br/>reference corpus with ingest-only writes, and it is capped at about 40 percent of the<br/>recall harness self-recall stratification (see AB-20)
    Note over KB: DIVERGENCE: memory_hybrid_search materialises the whole namespace and measured about 72<br/>s on ruvnet-kb — avoid it on this namespace
```

## AB-26.9 Compression slot topology

```mermaid
flowchart TB
    subgraph man["[compression]<br/>agentbox.toml:2569"]
        E["enabled = true agentbox.toml:2570<br/>compression enabled in source manifest"]
        B["backend = sqlite agentbox.toml:2571<br/>sqlite or memory, redis DEFERRED"]
        T["ttl_minutes = 30 agentbox.toml:2572"]
        M["max_entries = 1000 agentbox.toml:2573<br/>LRU eviction"]
        R["target_ratio = 0.15 agentbox.toml:2574<br/>aggressive default, keep about 15 percent"]
    end
    subgraph slots["[compression.slots]<br/>agentbox.toml:2576"]
        S1["memory = true agentbox.toml:2577<br/>compress memory search results"]
        S2["pods = true agentbox.toml:2578<br/>compress pod writes"]
        S3["events = false agentbox.toml:2579<br/>NEVER compress audit trail"]
        S4["beads = true agentbox.toml:2580<br/>compress bead payloads"]
        S5["orchestrator = false agentbox.toml:2581<br/>skip orchestrator coordination"]
    end
    subgraph adapters["The five adapter slots (legacy ADR-005) — dispatch in AB-04"]
        A1["memory → RuVector, see AB-20"]
        A2["pods → Solid Pod"]
        A3["events → audit trail"]
        A4["beads → work-DAG, see AB-26.4"]
        A5["orchestrator"]
    end
    E --> slots
    S1 --> A1
    S2 --> A2
    S3 --> A3
    S4 --> A4
    S5 --> A5
    B --> CCR["CCR store<br/>agentbox/crates/headroom-napi/src/ccr_store.rs"]
    T --> CCR
    M --> CCR
    R --> SC["smart_crush<br/>agentbox/crates/headroom-napi/src/smart_crusher.rs"]
    subgraph notes["Invariants and drift"]
        direction TB
        N1["INVARIANT: the events slot ALWAYS returns input unchanged regardless of manifest config<br/>— hard-coded in agentbox/management-api/lib/headroom.js:15-17. The manifest value is<br/>belt-and-braces, not the control"]
        N2["The addon is loaded from /opt/agentbox/lib/headroom/headroom_napi.node (headroom.js:27),<br/>built from agentbox/crates/headroom-napi and packaged by<br/>agentbox/lib/headroom-compress.nix. Absent addon = fail-open passthrough, so a disabled<br/>build leaves no runtime trace"]
        N3["Compression is NOT in the adapter middleware chain: no management-api/middleware file<br/>references headroom. Only the memory search route compresses, slot memory<br/>(management-api/routes/memory.js:276), so the pods and beads switches have no caller"]
        N1 ~~~ N2 ~~~ N3
    end
```

## AB-26.10 headroom after the dead tool module was deleted — compress is wired, retrieve has no agent-facing route

```mermaid
flowchart TB
    BOOT["server boot: headroom.init then app.decorate headroom, or null when init fails<br/>../project/agentbox/management-api/server.js:1531-1537"]
    MEM["POST memory search: compress the ranked results through fastify.headroom when more than two came back<br/>../project/agentbox/management-api/routes/memory.js:269-277"]
    EV["compressSelected: Jev-ranked excerpts then compress, flag off by default<br/>../project/agentbox/management-api/lib/headroom.js:407-408"]
    API["headroom.js exports compress, retrieve, stats and the camelCase aliases ccrRetrieve and ccrStats<br/>../project/agentbox/management-api/lib/headroom.js:411-415"]
    RET["retrieve(hash): null until init has run, otherwise the native CCR store lookup<br/>../project/agentbox/management-api/lib/headroom.js:286-288"]
    NAPI["ccr_retrieve over the process-global CCR store<br/>../project/agentbox/crates/headroom-napi/src/lib.rs:70"]
    GONE["management-api/lib/headroom-mcp-tools.js is deleted: no MCP server, route or test loads headroom_retrieve, headroom_stats or headroom_compress"]
    BOOT --> MEM
    BOOT --> API
    EV --> API
    MEM --> API
    API --> RET --> NAPI
    N1["DEBT: the CCR originals are still written on compress, but nothing agent-facing calls retrieve, so a compression sentinel in a memory search result has no route back to its original<br/>../project/agentbox/management-api/lib/headroom.js:383-387"]
    RET -.-> N1
    GONE -.-> N1
```

- **What it shows:** the dead module that the frozen AB-26.3 recorded as unreachable was deleted in 1d26ebe, so the only live headroom surface is in-process: the memory-search route and the Jev option. The alias comment still says `ccrRetrieve` is "expected by MCP tools" (`../project/agentbox/management-api/lib/headroom.js:383-384`), and no such tool exists.
- **Why it is this way:** the triage batch chose deletion over registering the tools on a served MCP surface, because the module had no caller (commit message of 1d26ebe).
- **Debt:** `retrieve` and `stats` are exported and unused outside tests, and the PRD-016 `headroom_retrieve` tool is archived only (`docs/archive/prd/PRD-016-context-compression-caching.md:116`, read at the stamp).

## AB-26.11 spawn_ready and spawn_complete — an empty AGENTBOX_BEADS_DB falls through to the persistent database

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent
    participant ST as substrate-tools<br/>../project/agentbox/mcp/servers/substrate-tools.js
    participant CFG as mcp registration<br/>../project/agentbox/mcp/mcp.json:224
    participant DEP as loadDeps<br/>../project/agentbox/mcp/servers/lib/typed-spawn.js:37
    participant RES as resolveDbPath<br/>../project/agentbox/mcp/servers/lib/typed-spawn.js:32
    participant BEADS as LocalSqliteBeadsAdapter<br/>../project/agentbox/management-api/adapters/beads/local-sqlite.js:61

    AG->>ST: spawn_ready or spawn_complete, each call builds a new spawn context<br/>../project/agentbox/mcp/servers/substrate-tools.js:174-178
    ST->>CFG: process.env.AGENTBOX_BEADS_DB, empty string when unset
    ST->>DEP: createSpawnContext with dbPath, the empty string included
    DEP->>RES: resolveDbPath(opts.dbPath)<br/>../project/agentbox/mcp/servers/lib/typed-spawn.js:46
    RES-->>DEP: undefined for unset, empty or whitespace, the value otherwise, :memory: only if passed explicitly
    DEP->>BEADS: new LocalSqliteBeadsAdapter with dbPath undefined
    Note over BEADS: opts.dbPath or the workspace beads.db default, so state persists across calls<br/>../project/agentbox/management-api/adapters/beads/local-sqlite.js:63-64
```

- **What it shows:** the shipped empty default no longer becomes `:memory:`, so `spawn_ready` sees the children that `spawn_child` created in an earlier call and `spawn_complete` can find the bead. The fix is the whole of `resolveDbPath` (`../project/agentbox/mcp/servers/lib/typed-spawn.js:32-34`).
- **Why it is this way:** commit 1d26ebe took the first of the two closures the frozen AB-26.7 named, defaulting inside `loadDeps`, and left `mcp.json` passing an empty string. The contract is asserted by `../project/agentbox/mcp/servers/lib/typed-spawn.test.js:6-10`.
- **Invariant:** a test or caller that wants an in-memory database must pass `:memory:` explicitly (`../project/agentbox/mcp/servers/lib/typed-spawn.js:27-28`). Read at the stamp only: no spawn call was made.
