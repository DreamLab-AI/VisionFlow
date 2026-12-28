---
id: AB-09
title: MCP registry, boot projector and the server catalogue
area: agentbox
governing:
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [ADR-2008, ADR-2003, ADR-2039, ADR-2034, ADR-2082, ADR-2085, ADR-2086]
sources:
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/skills/mcp.json
  - ../project/agentbox/mcp/mcp.json
  - ../project/agentbox/scripts/project-mcp-servers.mjs
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/mcp/aci-shell/server.js
  - ../project/agentbox/mcp/ruvnet-brain/server.js
  - ../project/agentbox/mcp/servers/harness-bridge.js
  - ../project/agentbox/mcp/servers/governance-bridge.js
  - ../project/agentbox/mcp/servers/decision-tools.js
  - ../project/agentbox/mcp/servers/substrate-tools.js
  - ../project/agentbox/mcp/servers/ruvector-mcp.cjs
  - ../project/agentbox/mcp/servers/lib/orchestration-proxy.js
  - ../project/agentbox/mcp/servers/lib/memory-jev-rerank.js
  - ../project/agentbox/crates/colloquy/colloquy-mcp/src/server.rs
  - ../project/agentbox/crates/colloquy/colloquy-mcp/src/main.rs
  - ../project/agentbox/crates/colloquy/colloquy-core/src/cluster.rs
  - ../project/agentbox/services/agentbox-mcp/src/main.rs
  - ../project/agentbox/services/agentbox-mcp/src/hub/mod.rs
  - ../project/agentbox/services/agentbox-manifest/src/mcp.rs
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/flake.nix
  - ../project/agentbox/docs/adr/ADR-2085-colloquy-knowledge-units-on-the-forum.md
  - ../project/agentbox/docs/adr/ADR-2086-confirmation-weight-follows-authorising-principals.md
verified_commit: 59b1aca1cc3541b767872ecbc161c89e65d6ebca
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (Stratum): the profile projector and its ownership ledger (`crates/stratum-skills`) and the MCP hub (`crates/stratum-hub`); Stratum diagrams `docs/diagrams/workspace/02-the-projector.md` (WS-02) and `docs/diagrams/workspace/05-the-mcp-hub.md` (WS-05)."
---

## AB-09.1 Registry ownership classes — what the projector may touch
```mermaid
flowchart TD
    REG["skills/mcp.json v2.0.0<br/>CANONICAL BOOT-PROJECTION SOURCE<br/>24 servers total"] --> CLS{"x-agentbox-managed-by<br/>MANAGED_BY_VALUES project-mcp-servers.mjs:101"}
    CLS -->|projector — 9| PJ["aci-shell, code-interpreter, codebase-memory,<br/>consultant-codex, consultant-antigravity, consultant-zai,<br/>consultant-perplexity, consultant-deepseek, web-researcher"]
    CLS -->|bespoke — 3| BS["claude-flow, browser-gpu, perplexity"]
    CLS -->|reference — 12| RF["ruv-swarm, imagemagick, qgis, web-summary, comfyui, blender,<br/>gemini-url-context, linkedin, reddit,<br/>meta-xr-sdk, unreal-engine, context7"]
    PJ --> ACT["gate-evaluated, requires-checked, ${VAR} expanded,<br/>UPSERTED into .mcp.json — reconcile not append<br/>project-mcp-servers.mjs:13-20"]
    BS --> NEVER["hand-written entrypoint blocks with health probes,<br/>secret handling and warmup — NEVER touched here, so the<br/>live set stays byte-identical (project-mcp-servers.mjs:22-24)"]
    RF --> DOC["GPU-sidecar skill wrappers whose mcp-server lives under a skill dir,<br/>or npx/uvx network-installer servers that cannot run on the<br/>read-only rootfs — documented, not auto-projected (:25-27)"]
    REG -.-> D1["Historical counts differ: BASELINE-container.md:35 records 28.<br/>The current registry has 24: nine projector, three bespoke, twelve reference.<br/>NotebookLM, defense-security, clipcannon and scrapling entries were removed."]
    REG -.-> D2["separate file agentbox/mcp/mcp.json is a DIFFERENT 16-entry map<br/>and is not the projection source"]
```

## AB-09.2 Gate and requirement grammar
```mermaid
flowchart TD
    E["projector-managed entry"] --> G["gateOpen(gate)<br/>project-mcp-servers.mjs:234"]
    G --> G0{"gate falsy or 'never'?<br/>:235"}
    G0 -->|yes| CLOSED["false — documentation-only entry"]
    G0 -->|no| G1{"gate === 'requires'?<br/>:236"}
    G1 -->|yes| OPEN["true — gate rests ENTIRELY on x-agentbox-requires.<br/>Package-gated: the nix build only bakes the binary<br/>when its manifest gate is on (:231-232)"]
    G1 -->|no| G2["split on ':' into kind and name — :237"]
    G2 --> G3{"kind === 'envset'?<br/>:239"}
    G3 -->|yes| G3A["true when env VAR is non-empty"]
    G3 -->|no| G4{"kind === 'env'?<br/>:240"}
    G4 -->|yes| G4A["true when VAR lowercased is true, 1, yes or on"]
    G4 -->|no| CLOSED
    OPEN --> R["requiresMet(reqs)<br/>project-mcp-servers.mjs:248"]
    G3A --> R
    G4A --> R
    R --> R0{"reqs undefined or null?<br/>:249"}
    R0 -->|yes| ROK["ok true, explicit false — the EMPTY requirement set"]
    R0 -->|no| R1{"reqs is an Array?<br/>:250"}
    R1 -->|no| RBAD["ok false — x-agentbox-requires is not an array"]
    R1 -->|yes| R2["for each requirement"]
    R2 --> RB{"r.bin — any of the names on PATH?<br/>:252-254"}
    RB -->|no| RF1["ok false, why missing bin A|B"]
    R2 --> RFI{"r.file — exists after ${VAR} expansion?<br/>:256"}
    RFI -->|no| RF2["ok false, why missing file PATH"]
    R2 --> RE{"r.envset — env var set and non-empty?<br/>:257"}
    RE -->|no| RF3["ok false, why unset VAR"]
    RB -->|yes| ROK2["ok true, explicit true"]
    RFI -->|yes| ROK2
    RE -->|yes| ROK2
    ROK -.-> D4["ADR-2008 closeout D4 — requiresMet is now TOTAL and always returns {ok, why}.<br/>Previously it returned a bare boolean true for a non-array, so req.ok was undefined,<br/>falsy, and the gated-ON server was reconciled OUT (project-mcp-servers.mjs:51-55)"]
    ROK2 --> WRITE["expand ${VAR} and ${VAR:-default} in command, args, env and headers (:18)"]
```

## AB-09.3 Boot projection — reconcile with an ownership ledger
```mermaid
sequenceDiagram
    autonumber
    participant EP as config/entrypoint-unified.sh
    participant P as project-mcp-servers.mjs<br/>agentbox/scripts/project-mcp-servers.mjs:2
    participant REG as MCP_REGISTRY<br/>default SKILLS_TREE/mcp.json
    participant LED as ownership ledger<br/>MCP_PROJECTION_STATE
    participant T as MCP_JSON target<br/>default WORKSPACE/.mcp.json

    EP->>P: run the projector, piped through sed and appended with || true
    P->>REG: read registry
    alt unreadable, unparseable or schema-invalid
        P->>P: validateRegistry() enumerates every failure before anything is written (:43-44)
        P-->>EP: FAIL, exit 2 — target untouched (:73)
    end
    P->>T: read current target
    alt target unreadable or unparseable
        P-->>EP: FAIL, exit 3 (:74)
    end
    P->>LED: readLedger() (:268)
    alt ledger file missing
        LED-->>P: emptyLedger — first run or ledger removed (:271)
    else ledger unparseable
        LED-->>P: WARN then emptyLedger — a corrupt ledger must not licence deleting live entries (:275-278)
    else parsed
        LED-->>P: owned map and bounded history (:281-284)
    end
    loop for each projector-managed registry definition
        P->>P: gateOpen then requiresMet
        alt both pass
            P->>T: UPSERT the expanded definition
            P->>LED: record the name and its definition hash as owned
        else either fails
            P->>T: REMOVE the entry — closing the add-only rot of MCP-6 (:19-20)
        end
    end
    loop for each name the ledger says this projector owns
        alt no longer a projector-managed registry definition
            P->>T: REMOVE it
            P->>LED: append to the deletion history (:36-39)
        end
    end
    P->>T: atomicWriteJson — temp in the SAME directory, fsync, rename(2), preserving mode (:66-69 and :299)
    P->>LED: writeLedger with mode 0600, history capped at HISTORY_LIMIT 200 (:287-293 and :100)
    P-->>EP: exit 0 — projection applied or a clean no-op (:72)
    Note over P,T: INVARIANT — a target entry ABSENT from the ledger is treated as bespoke and is never<br/>touched, so adopting this revision cannot delete a hand-written server (:61-64)
    Note over LED: the ledger is deliberately NOT stored inside .mcp.json — that file is read by the Claude Code harness and must carry no agentbox-private keys (project-mcp-servers.mjs:59-61)
    Note over EP,P: boot is NOT blocked — a non-zero exit surfaces as a loud [mcp] FAIL line in the boot log without aborting the entrypoint (:76-79)
    Note over P: DOC-DRIFT — BASELINE "Configuration projection qualification 2026-09-04" says<br/>ADR-2008 is partial because the reconciliation loop cannot remove deleted registry<br/>definitions and unreadable input leaves stale state with exit zero. The ADR-2008<br/>closeout dated 2026-09-05 fixes both as D1 and D3 (project-mcp-servers.mjs:30-49)
    Note over P: RESOLVED ADR-2039: BASELINE-container.md:348 marks this qualification<br/>resolved with the D1/D3 evidence — ownership-ledger removal<br/>project-mcp-servers.mjs:33-39, non-zero exit on malformed input :46-49, exit codes :71-74
```

## AB-09.4 The four ADR-2008 closeout defects and their fixes
```mermaid
flowchart LR
    subgraph OLD["previous revision — reproduced by the estate review"]
        O1["D1 deleted definition leaked —<br/>the loop only iterated the REGISTRY, so a managed entry whose<br/>definition was deleted or renamed stayed in .mcp.json forever"]
        O2["D2 no schema validation —<br/>any JSON shape accepted, a mistyped args string or bogus gate<br/>silently projected a broken server"]
        O3["D3 malformed input exited ZERO —<br/>an unparseable registry logged a line and exited 0,<br/>so a truncated file looked like a successful no-op"]
        O4["D4 missing x-agentbox-requires REMOVED the entry —<br/>requiresMet returned bare true for a non-array,<br/>req.ok undefined, falsy, gated-ON server reconciled OUT"]
    end
    subgraph NEW["closeout 2026-09-05"]
        N1["ownership ledger — projection records which names it owns,<br/>any owned name no longer projector-managed is removed<br/>and recorded in the deletion history (project-mcp-servers.mjs:36-39)"]
        N2["validateRegistry() — a total explicit schema check whose<br/>failures are ENUMERATED before anything is written (:43-44 and :161)"]
        N3["malformed input exits NON-ZERO and the previous target<br/>is retained byte-for-byte (:46-49)"]
        N4["requiresMet is TOTAL, always returns {ok, explicit, why}<br/>an absent array is the empty requirement set (:51-55 and :248)"]
    end
    O1 --> N1
    O2 --> N2
    O3 --> N3
    O4 --> N4
    N2 --> V["validated keys — x-agentbox-managed-by in projector|bespoke|reference (:174-176)<br/>x-agentbox-gate matching requires|never|env:VAR|envset:VAR (:180-182)<br/>x-agentbox-requires an array of objects keyed bin, file or envset only (:185-203)"]
    N3 --> EC["EXIT CODES 0 applied or clean no-op, 2 registry bad target untouched,<br/>3 target unreadable or atomic replacement failed (:71-74)"]
```

## AB-09.5 In-image MCP servers and their tool surfaces
```mermaid
flowchart TB
    subgraph CODE["code-as-harness"]
        A["aci-shell mcp/aci-shell/server.js:560<br/>server name aci-shell v0.1.0"]
        A --> AT["aci.view_file :495 — bounded window, hard cap 150 lines<br/>aci.edit_file :508 — atomic tmp/fsync/rename, compact unified diff<br/>aci.search_repo :522 — rg preferred, grep fallback, reports total_found<br/>aci.run_tests, aci.submit — TOOL_LIST :493"]
    end
    subgraph GOV["governance and decisions"]
        D["governance-bridge mcp/servers/governance-bridge.js:137"] --> DT["governance_publish_panel :139, governance_request_action :180,<br/>governance_manual_continue :219 — ADR-2087, see AB-14,<br/>governance_update_panel :238, governance_retire_panel :255,<br/>governance_list_decisions :268"]
        E["decision-tools mcp/servers/decision-tools.js:195"] --> ET["record_decision :195, trace_decision_chain :219,<br/>analyze_decision_impact :236, find_similar_decisions :253,<br/>check_decision_rules :270"]
        F["colloquy-mcp — the Rust replacement for precedent-bridge<br/>crates/colloquy/colloquy-mcp/src/server.rs:116"] --> FT["six verbs over stdio — query crates/colloquy/colloquy-mcp/src/server.rs:29,<br/>propose :43, confirm :59, flag :71, reflect :83, status :107<br/>tier chosen by COLLOQUY_TIER (crates/colloquy/colloquy-mcp/src/main.rs:134)"]
        FT --> FR["DEBT — precedent-bridge.js and precedent-service.js were DELETED, not migrated:<br/>the governance-precedents namespace was empty and nothing called the tools<br/>(commit 70d017a3b, docs/adr/ADR-2085-colloquy-knowledge-units-on-the-forum.md:75-79)"]
        FT --> FI["INVARIANT ADR-2086 — confidence counts AUTHORISING PRINCIPALS, never accounts,<br/>so an operator's fifty agents are one voice<br/>(crates/colloquy/colloquy-core/src/cluster.rs:49)"]
    end
    subgraph HARN["harness and substrate"]
        G["harness-bridge mcp/servers/harness-bridge.js:195"] --> GT["harness_list :197, harness_inspect :212,<br/>harness_validate :227, harness_audit :246"]
        H["substrate-tools mcp/servers/substrate-tools.js:31"] --> HT["13 tools — refine :34, refine_validate :51, refine_rollback :56,<br/>refine_history :61, refine_list :70, ws_note :77, ws_get :86,<br/>ws_list :91, ws_drop :96, ws_revalidate :101, spawn_child :108,<br/>spawn_ready :125, spawn_complete :130"]
    end
    subgraph KB["corpus and memory"]
        I["ruvnet-brain mcp/ruvnet-brain/server.js:194 v0.2.0"] --> IT["search_ruvnet :201, ruvnet_brain_status :217 —<br/>status also surfaces release provenance :176-185:<br/>archive digest, signature present/verified, receipt digest, shipped runtime"]
        J["ruvector-mcp.cjs — 26 tools = 20 base ruvector-mcp.cjs:255<br/>+ 6 pushed only when their gate is on ruvector-mcp.cjs:457-541<br/>ADVERTISED_TOOLS set built from the final list ruvector-mcp.cjs:561"] --> JT["memory_store, memory_search, memory_retrieve, memory_list, memory_usage,<br/>memory_health, memory_orient, memory_hybrid_search, memory_sweep_episodic,<br/>memory_repair_embeddings, swarm_init, swarm_status, agent_spawn,<br/>task_orchestrate, coordination_sync, load_balance, parallel_execute,<br/>neural_patterns, sona_health, sparc_mode, performance_report,<br/>bottleneck_analyze, workflow_create, workflow_execute,<br/>github_pr_manage, github_repo_analyze"]
        J -.-> JS["shapedSearch(query, namespace, sourceType) wraps memory_search —<br/>bounds output via min_score / snippet_chars;<br/>counts only returned hits asynchronously after floor and limit (ruvector-mcp.cjs:244-250); internal callers (hybrid,<br/>orient) still call memSearch directly for whole values (ruvector-mcp.cjs:232-234).<br/>It first widens the pool and passes it through memory-jev-rerank,<br/>an optional Jev judge, local-only only when AGENTBOX_JEV_MEMORY_LOCAL_ONLY=1 (projected 1, memory_rerank is in [system_one].local_only agentbox.toml:929), off in code unless AGENTBOX_JEV_MEMORY_RERANK=1<br/>(ruvector-mcp.cjs:239-243, memory-jev-rerank.js:16, :31, :107), opted in by [system_one.consumers].memory_rerank (agentbox.toml:963) and staged until a rebuild (agentbox.toml:956)"]
    end
    J -.-> RVO["ADR-2082 — with the gate on, the stub orchestration half of this list is<br/>replaced at tools/list by a filtered ruflo child limited to the categories<br/>swarm, agent and rure (agentbox.toml:454); memory_* is denied on the<br/>proxy side (mcp/servers/lib/orchestration-proxy.js:43). see AB-20.13"]
    J -.-> RVB["memory boundary — the retrieval geometry, embedding pipeline and<br/>recall gate belong to AB-20. ruvector-mcp.cjs fails CLOSED with no<br/>sql.js fallback, so the ruvector-postgres sidecar is mandatory.<br/>The pool now takes RUVECTOR_PG_HOST/PORT/DATABASE/USER and reads the password only<br/>from the 0600 RUVECTOR_PG_PASSWORD_FILE, no conninfo string (ruvector-mcp.cjs:52-55, :61-62)"]
    A -.-> AB["consultant tier consultant-codex, consultant-antigravity, consultant-zai,<br/>consultant-perplexity, consultant-deepseek all live under<br/>mcp/consultants/ and are projector-managed"]
```

## AB-09.7 A tool call through the harness to a projected server
```mermaid
sequenceDiagram
    autonumber
    participant M as model
    participant H as Claude Code harness
    participant J as .mcp.json<br/>projected at boot
    participant S as MCP server process<br/>stdio transport
    participant B as backing resource

    H->>J: read server definitions at session start
    J-->>H: command, args, env, type stdio
    H->>S: spawn the server process with the expanded env
    S-->>H: initialize response
    H->>S: ListToolsRequestSchema handler (mcp/aci-shell/server.js:565)
    S-->>H: tools TOOL_LIST (mcp/aci-shell/server.js:493)
    H-->>M: tool names surfaced as mcp__<server>__<tool>
    M->>H: call mcp__aci-shell__aci_view_file with path and start_line
    H->>S: CallToolRequestSchema handler (mcp/aci-shell/server.js:567)
    S->>S: _safeResolvePath(inputPath) rejects .. segments and paths outside<br/>ACI_WORKSPACE_ROOT (aci-shell/server.js:146-163)
    alt path escapes the workspace root
        S-->>H: error, refused
    else path accepted
        S->>B: read a bounded window, max_lines capped at 150 (aci-shell/server.js:185-191)
        B-->>S: content
        S-->>H: content, total line count, truncation flag
    end
    H-->>M: tool result
    Note over S: aci-shell records agentbox_aci_calls_total and agentbox_aci_duration_ms — the server is instrumented like the adapter spine
    Note over H,J: a server whose gate or requires failed at boot is ABSENT from .mcp.json, so the harness never offers its tools rather than offering a dead entry
    Note over H,J: .mcp.json is found only by walking up from the cwd, so a session started outside WORKSPACE saw none of it, boot therefore also mirrors the final claude-flow entry (RuVector memory) into the user-level ~/.claude/.claude.json via agentbox-manifest mcp-mirror-server (entrypoint-unified.sh:3460-3468, mcp.rs:275), after the hub projection
    Note over M,H: bespoke servers claude-flow, browser-gpu and perplexity reach the harness through hand-written entrypoint blocks, not through this projection
```

## AB-09.8 The shared MCP hub — a bounded wait that parks FATAL (ADR-2104)
```mermaid
stateDiagram-v2
    [*] --> Starting
    Starting --> Waiting : supervisord runs agentbox-mcp hub, flake.nix:3564
    Waiting --> Serving : /run/agentbox/mcp-hub.json exists
    Waiting --> Waiting : re-check every 500 ms, log every 15 s
    Waiting --> FailedLoud : 120 s elapsed, hub/mod.rs:259
    Serving --> BindRefused : bind is not loopback, hub/mod.rs:301
    FailedLoud --> Fatal : startsecs 130 exceeds the wait, startretries 2
    BindRefused --> Fatal
    Serving --> [*]
    note right of Waiting
        the projection is written late in boot by
        agentbox-manifest mcp-hub-project, so SOME
        wait is required. services/agentbox-mcp/src/main.rs:59
    end note
    note right of FailedLoud
        the error names the projection, the gate and the
        seconds waited. hub/mod.rs:265-274
        INVARIANT: a hub with no config serves nothing, so it
        refuses to idle. hub/mod.rs:275-281
    end note
    note right of Serving
        BASELINE-container.md:324 carries the amended rule -
        a bounded wait, a loud exit naming the projection, and
        a startsecs above that wait so the exit is a failed
        START. ADR-2063 as amended by ADR-2104.
    end note
    note right of Fatal
        DEBT: eight servers are hub-routed (agentbox.toml:1695-1698,
        down from nine at ADR-2104) and all refuse connections
        while this program is down, so supervisorctl status
        agentbox-mcp-hub is the first check.
    end note
```
