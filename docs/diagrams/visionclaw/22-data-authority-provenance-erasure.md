---
id: VC-22
title: Data authority, provenance and erasure
area: visionclaw
governing:
  - ../project/docs/DATA-authority-erasure.md
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2004, ADR-2015, ADR-2016, ADR-2017, ADR-2069, ADR-2070, ADR-2219]
sources:
  - ../project/docs/DATA-authority-erasure.md
  - ../project/Cargo.toml
  - ../project/src/services/nostr_service.rs
  - ../project/src/handlers/nostr_handler.rs
  - ../project/src/adapters/sqlite_settings_repository.rs
  - ../project/src/adapters/sqlite_canary_repository.rs
  - ../project/src/adapters/sqlite_kpi_repository.rs
  - ../project/src/adapters/sqlite_enrichment_repository.rs
  - ../project/src/adapters/oxigraph_graph_repository.rs
  - ../project/crates/visionclaw-adapters/src/oxigraph_ontology_repository.rs
  - ../project/crates/visionclaw-adapters/src/provenance_emitter.rs
  - ../project/src/services/provenance_writer.rs
  - ../project/src/services/provenance_trace.rs
  - ../project/src/services/intent_match.rs
  - ../project/migrations/sqlite/0006_kpi_agent_event_intent.sql
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/trace_handler.rs
  - ../project/src/services/github_sync_service.rs
  - ../project/src/services/corpus_source/mod.rs
  - ../project/src/services/corpus_source/local.rs
  - ../project/src/services/role_store.rs
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/main.rs
  - ../project/src/handlers/socket_flow_handler/position_updates.rs
  - ../project/crates/visionclaw-domain/src/utils/visibility_filter.rs
  - ../project/src/handlers/graph_access.rs
  - ../project/src/handlers/socket_flow_handler/types.rs
  - ../project/src/handlers/api_handler/graph/mod.rs
  - ../project/src/services/corpus_history.rs
  - ../project/crates/visionclaw-adapters/src/corpus_history.rs
  - ../project/crates/visionclaw-adapters/src/provenance_writer.rs
  - ../project/client/src/services/solidPod/agentMemory.ts
  - ../project/client/src/services/solidPod/ldpClient.ts
  - ../project/client/src/services/SolidPodService.ts
  - ../project/scripts/backup-sqlite.sh
  - ../project/src/services/ontology_checkpoint.rs
  - ../project/src/adapters/sqlite_share_repository.rs
  - ../project/src/handlers/graph_export_handler.rs
  - ../project/agentbox/management-api/routes/git-bridge.js
  - ../project/docker-compose.unified.yml
  - ../project/src/app_state.rs
  - ../project/src/actors/graph_state_actor.rs
  - ../project/src/services/ontology_mutation_service.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-28. Agentbox is fully retired. Its pinned interfaces explain historical dependencies."
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959)** A partial listing cannot delete missing pages. Explicitly withheld pages leave the projection. Opening a share rechecks current page identity and visibility.

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

This topic records which store is the write master for each data class: four SQLite databases, Oxigraph named graphs, the Solid pod and RuVector. It also covers how provenance is appended, how erasure reaches each store, and how a caller's view of the graph is cut. At ec785afa9 two mechanisms were added: the visible subgraph now scrubs hidden page names out of visible metadata (VC-22.12), and full syncs append public corpus history to the provenance graph (VC-22.13). At 809a859aa graph shares became a fifth durable SQLite store, `data/shares.sqlite3`, backed up as a required member but not reached by per-user erasure (VC-22.14), and the corpus-history writer now takes its public test from `NodeVisibility::of_node`. The governing document also now separates source review from compiler provenance (2026-11-15): a human review stamp is assessed against the exact source through Ontomark and goes stale when a bound value changes, and a compiler identity can neither certify content nor grant governance admission (`docs/DATA-authority-erasure.md:288-303`). At a33927b16 the provenance writer and the corpus-history core moved into `visionclaw-adapters` (the `src/services` modules are re-export shims) and adopted `estate-temporal-v3`: a version never carries an end, and the corpus sync closes a gone triple by appending a closure record instead of adding `dl:validTo` (VC-22.4, VC-22.13). Corpus history now also stays off, logged at boot, while the store holds an earlier temporal form, and each sync instant is strictly later than the last; other citations were re-anchored.

## For the business

Every piece of data has one authoritative home, so a correction or a deletion has a known place to land. Private pages must not leak through the names other pages mention, and the history kept for audit contains only what was already public, because that history cannot yet be deleted.

## VC-22.1 Write-master per data class

```mermaid
flowchart LR
    AuthContent["Authored content<br/>public: true / owl-class markdown"] --> CorpusSrc["CorpusSource port (ADR-2114)<br/>local vault default (VAULT_ROOT set), GitHub opt-in<br/>corpus_source/mod.rs:203 corpus_source_kind<br/>github_sync_service.rs:1894 ingest"]
    CorpusSrc -->|"github_sync_service.rs:1066, :1123 rebuild_assert_graph CLEAR+INSERT"| AssertGraph["GRAPH_ONTOLOGY :assert<br/>oxigraph_ontology_repository.rs:48"]
    CorpusSrc -->|"oxigraph_graph_repository.rs:1227 clear_graph drops knowledge and agent graphs"| KnowledgeGraph["GRAPH_KNOWLEDGE<br/>oxigraph_ontology_repository.rs:50"]

    VisIntent["Visibility intent<br/>visibility + owner_pubkey"] --> SettingsDB["settings.sqlite3 settings table<br/>sqlite_settings_repository.rs:61-68"]
    SettingsDB -->|"projected by"| VisFilter["is_dropped_for, private nodes fail closed<br/>visibility_filter.rs:127<br/>filter_enabled visibility_filter.rs:46, PUBKEY_VISIBILITY_FILTER default ON (:34)<br/>position stream position_updates.rs:10"]
    GraphActor["GraphStateActor snapshot<br/>private_nodes from node metadata public and owner_pubkey<br/>graph_state_actor.rs:186-192"] -->|"feeds"| VisFilter

    AssertGraph -.->|"reasoner run: store_inference_results DELETE+INSERT oxigraph_ontology_repository.rs:2749, :2843-2848"| InferredGraph["GRAPH_ONTOLOGY_INFERRED<br/>oxigraph_ontology_repository.rs:49 derived, never primary"]

    OpState["Operational state"] --> SqliteFour["4x SQLite WAL: settings/enrichment/kpi/liveness<br/>src/adapters/sqlite_*_repository.rs"]

    VectorMem["Vector / agent memory"] --> RuVector["RuVector external Postgres<br/>mcp__claude-flow__memory_* -> ruvector-postgres:5432"]

    EventJournal["Event journal / provenance"] --> ProvGraph["GRAPH_PROVENANCE append-only<br/>oxigraph_ontology_repository.rs:57"]

    AuditRBAC["Audit evidence RBAC/auth"] --> RoleTable["user_roles table in settings.sqlite3<br/>role_store.rs:46-52"]

    Sessions["Session cache<br/>NostrService users map"] --> RedisGate{"redis feature AND REDIS_URL?<br/>Cargo.toml:280, nostr_service.rs:266"}
    RedisGate -->|yes| Redis["Optional Redis session persistence<br/>SETEX (set_ex) with token-expiry TTL<br/>nostr_service.rs:410"]
    RedisGate -->|no| Memory["In-memory sessions only<br/>nostr_service.rs:281"]
    Redis -.->|"restore at initialisation"| Sessions
    RedisScope["Not enabled by default; deployment not verified<br/>ADR-2004 all-non-triple-state wording needs scope"] -.-> Redis

    Credentials["Credentials"] --> DotEnv[".env plaintext filesystem"]

    DerivedWB["Derived write-back only<br/>append_derived_quads oxigraph_ontology_repository.rs:741"] --> SummaryGraph["GRAPH_ONTOLOGY_SUMMARY<br/>oxigraph_ontology_repository.rs:63"]
    DerivedWB --> ObservedGraph["GRAPH_ONTOLOGY_OBSERVED<br/>oxigraph_ontology_repository.rs:64"]

    DivLegacy["DIVERGENCE: legacy ADRs assign primacy to Oxigraph 132 / Pod 050-052 / GitHub 051 / RuVector 030 / provenance 033-034-124-128<br/>code resolves as this matrix, legacy prose not reconciled<br/>docs/DATA-authority-erasure.md:100"]
    AssertGraph -.-> DivLegacy
    RuVector -.-> DivLegacy

    DivCreds["PROPOSED ADR-2104: execute the SOPS rollout or formally withdraw ADR-109 - plaintext .env is documented as the interim state either way<br/>a 43MB scripts/sops binary dated 2026-05-09 is present and gitignored, but no .sops.yaml, secrets.enc.yaml or sops-env.sh exists<br/>docs/DATA-authority-erasure.md:149"]
    DotEnv -.-> DivCreds

    DebtClear["CORRECTED: clear_inferred_graph oxigraph_ontology_repository.rs:704 does have a production caller,<br/>forget_inference when the stored reasoning switch is off, ADR-2192<br/>github_sync_service.rs:1602, :1610"]
    InferredGraph -.-> DebtClear

    DivWorkspace["OPEN: which row of this matrix moves, and when, if ADR-2137 (proposed, implementation none, activation inactive) makes<br/>Oxigraph and the other query stores optional rebuildable projections of authored Markdown?<br/>docs/DATA-authority-erasure.md:281"]
    AssertGraph -.-> DivWorkspace
```

## VC-22.4 Provenance write — two producers, one append-only graph (ADR-2016)

**Source update.** [1cbb1adfd](https://github.com/DreamLab-AI/VisionClaw/commit/1cbb1adfd) (`ontology_mutation_service.rs`) — The mutation service had no callers and was removed.

```mermaid
sequenceDiagram
    autonumber
    participant MUT as emit_proposal_provenance<br/>src/services/ontology_mutation_service.rs:174
    participant EMITTER as reify_activity<br/>crates/visionclaw-adapters/src/provenance_emitter.rs:328
    participant WRITER as build_assertion_version<br/>crates/visionclaw-adapters/src/provenance_writer.rs:504
    participant T2 as caller transaction spine<br/>crates/visionclaw-adapters/src/provenance_writer.rs:7-9
    participant STORE as GRAPH_PROVENANCE urn:ngm:graph:provenance<br/>oxigraph_ontology_repository.rs:57

    par Activity-record path (ADR-127 / ADR-2016)
        MUT->>EMITTER: emit_activity_nonfatal(store, record) (provenance_emitter.rs:467, called at ontology_mutation_service.rs:216)
        EMITTER->>EMITTER: build quads Activity/Agent/Entity triad (provenance_emitter.rs:149-272)
        EMITTER->>STORE: store.insert(Quad) x n, INSERT only (provenance_emitter.rs:32-35 header invariant)
    and Assertion-version path (ADR-049, reconciled PRD-022 WS-2)
        WRITER->>WRITER: build_assertion_version pure builder, no store I/O (visionclaw-adapters/src/provenance_writer.rs:504-617)<br/>moved from src/services/provenance_writer.rs, now a re-export shim (src/services/provenance_writer.rs:5)
        WRITER-->>T2: AssertionVersionQuads.provenance_quads (re-exports GRAPH_PROVENANCE at visionclaw-adapters/src/provenance_writer.rs:105)
        T2->>STORE: execute quads in one atomic transaction (caller-owned, T2 per module doc)
    end
    Note over STORE: INVARIANT: append-only in operation - no runtime path issues DELETE, DROP or CLEAR against this graph (ADR-2016, ADR-2219,<br/>provenance_emitter.rs:32-35), verified by append_only_verified test (provenance_emitter.rs:990). An offline contract refit is the one exception
    Note over WRITER: estate-temporal-v3 - a version never carries an end. Ending or withdrawing it ADDS a closure record (build_closure visionclaw-adapters/src/provenance_writer.rs:633,<br/>build_correction :759) naming the version and the clock it closes, so history is never removed (visionclaw-adapters/src/provenance_writer.rs:22-34)
    Note over EMITTER,WRITER: PROPOSED ADR-2102: keep the append-only invariant and satisfy erasure by crypto-shredding the per-subject key so<br/>quad structure and hash chain survive while plaintext does not - the alternative is to declare provenance out of erasure<br/>scope explicitly - ADR-2102 exists to force that choice rather than leave it to omission
```

## VC-22.5 Unified provenance trace read path (`GET /api/trace`)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant TH as unified_trace<br/>src/handlers/trace_handler.rs:35
    participant SVC as ProvenanceTraceService<br/>src/services/provenance_trace.rs:308
    participant KPI as trajectories_since<br/>src/adapters/sqlite_kpi_repository.rs:368
    participant ENR as provenance_decisions_since<br/>src/adapters/sqlite_enrichment_repository.rs:970
    participant JOIN as build_trace<br/>src/services/provenance_trace.rs:186
    participant LH as LivenessHarness<br/>src/handlers/trace_handler.rs:64

    C->>TH: GET /api/trace agent window_ms (trace_handler.rs:76)
    TH->>SVC: ProvenanceTraceService::new(enrichment_repo, kpi_repo) (trace_handler.rs:39-42)
    TH->>SVC: query(window, agent_did) (trace_handler.rs:44)
    SVC->>KPI: trajectories_since(cutoff) (provenance_trace.rs:339)
    SVC->>ENR: provenance_decisions_since(cutoff) (provenance_trace.rs:344)
    opt agent filter present
        SVC->>SVC: retain rows where agent_did matches (provenance_trace.rs:349, :350)
    end
    SVC->>JOIN: build_trace(trajectories, decisions, pod_marks empty, pod_source_available false) (provenance_trace.rs:354)
    JOIN-->>SVC: ProvenanceTrace sources_present sources_absent joins
    alt joins_multiple_source_kinds true
        TH->>LH: observe(CANARY_REC11_TRACE, evidence) (trace_handler.rs:63-65)
    else single source or none
        Note over TH: no canary fire, only one live source kind
    end
    TH-->>C: 200 JSON ProvenanceTrace
    Note over SVC,ENR: this trace reads only the two SQLite-backed sources - it does NOT query the Oxigraph GRAPH_PROVENANCE<br/>append-only graph ADR-2016 covers (ADR-2016 consumer closeout 2026-09-05)
    JOIN->>JOIN: intent_match(declared intent, action type, target urn)<br/>src/services/intent_match.rs:221
    Note over JOIN: ADR-2110 FR5.2: an agent-event record now carries the DECLARED<br/>intent verbatim and a three-valued verdict. null means NO CLAIM WAS MADE,<br/>which is not the same as a failed claim. Decision and git-mark records<br/>carry neither. provenance_trace.rs:206-211, :222-223, :234-235
    Note over KPI: INVARIANT: the declaration is persisted verbatim on kpi_agent_events<br/>rather than re-derived at read time, so a later reading cannot soften it.<br/>migrations/sqlite/0006_kpi_agent_event_intent.sql:5-9, :16, row field at<br/>src/adapters/sqlite_kpi_repository.rs:245
    Note over JOIN: pod_git_mark source is hardcoded pod_source_available false (provenance_trace.rs:357-358), always reported sources_absent here (:243)
```

## VC-22.10 Full-sync corpus rebuild, ontology-typed filter and decision re-materialisation (ADR-2114, ADR-050)

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator (force_full_sync)
    participant SYNC as GitHubSyncService.sync_graphs<br/>src/services/github_sync_service.rs:301
    participant KGREPO as kg_repo.clear_graph<br/>src/adapters/oxigraph_graph_repository.rs:1227
    participant REBUILD as rebuild_assert_graph<br/>src/services/github_sync_service.rs:1066
    participant AG as GRAPH_ONTOLOGY assert
    participant DECREB as rematerialise_decisions<br/>src/services/github_sync_service.rs:1212
    participant DIRECT as add_owl_class/add_axiom<br/>application/ontology/directives.rs (governed write door)

    OP->>SYNC: FORCE_FULL_SYNC=1
    alt force_full_sync true (github_sync_service.rs:430, :708)
        SYNC->>KGREPO: clear_graph() drops GRAPH_KNOWLEDGE and GRAPH_AGENT (github_sync_service.rs:480-484, oxigraph_graph_repository.rs:1230-1231)
        SYNC->>REBUILD: rebuild_assert_graph(stats) (github_sync_service.rs:708-710)
        REBUILD->>REBUILD: filter KG nodes to ontology-typed only, ONTOLOGY_TYPE_KEY metadata (github_sync_service.rs:1082)
        REBUILD->>AG: CLEAR GRAPH assert then INSERT DATA class nodes + class-relation edges (save_ontology_graph, atomic) (github_sync_service.rs:1123)
        Note over REBUILD,AG: this CLEAR wipes the ENTIRE assert graph including runtime OWL classes/axioms<br/>added via the governed write door (github_sync_service.rs:1049-1051)
        REBUILD->>DECREB: rematerialise_decisions() ADR-050 read-half, called AFTER the class CLEAR+INSERT (github_sync_service.rs:1139)
        DECREB->>DECREB: list_pages_under(DECISIONS_DIR), decision_page_quads_logged per page (github_sync_service.rs:1213, :1241)
        DECREB->>AG: insert_quads_to_store re-derived dl:DecisionRecord quads, non-fatal on failure (github_sync_service.rs:1252, :1139-1145)
    else incremental sync (SHA1 filter narrowed file list)
        SYNC->>SYNC: clear_graph guard not entered, existing data left intact (github_sync_service.rs:480)
    end
    Note over DIRECT,AG: a class added via add_owl_class/add_axiom between full-syncs is NOT itself in GRAPH_PROVENANCE-protected history for the<br/>assert graph - only re-derivation from the corpus (the visionGraph vault via CorpusSource, ADR-2114) restores it after the next rebuild
    Note over DECREB,AG: attribution is deliberately NOT re-materialised here - the signed PROV-O attribution stays in GRAPH_PROVENANCE (ADR-049)<br/>the corpus decision page carries only the summary (github_sync_service.rs:1131-1138)
    Note over SYNC,AG: PROPOSED ADR-2102: one durable erasure record, five store acknowledgements, and a partial erasure that is recorded<br/>and retryable rather than a silent success - agentbox ADR-2060 is the RuVector-side half and is referenced, not superseded
```

## VC-22.12 Visible subgraph and hidden page-name scrub (ADR-060 M1)

<!-- 2026-11-06 restamp ec785afa9: new. dc7fd3858 gates REST graph reads with the /wss policy, 395b62924 and efec9b27d scrub hidden page names -->
```mermaid
flowchart TB
    CALL["Callers: caller_view_for graph_access.rs:36-41,<br/>REST graph read api_handler/graph/mod.rs:383,<br/>/wss initialGraphLoad socket_flow_handler/types.rs:548"] --> VS["visible_subgraph(graph, pubkey, filter_on)<br/>visibility_filter.rs:171"]
    VS -->|filter off| SAME["graph returned unchanged<br/>visibility_filter.rs:176-178"]
    VS --> KEPT["keep nodes where of_node(n).is_visible_to(caller)<br/>visibility_filter.rs:179-183, of_node :101-115"]
    KEPT -->|"nothing removed"| SAME2["same Arc, no scrub needed<br/>visibility_filter.rs:185-196"]
    KEPT --> PN["PageNames: hidden = removed nodes' metadata_id, label, owl_class_iri,<br/>file_name, page_iri, class_iri, plus orphan metadata rows<br/>visibility_filter.rs:258-276"]
    PN --> IH["is_hidden: in hidden and not shared with a visible page<br/>visibility_filter.rs:282-285"]
    IH --> SN["scrub_node: is_subclass_of and tags only<br/>visibility_filter.rs:367-372, :381-386"]
    IH --> SR["scrub_row: is_subclass_of, belongs_to_domain<br/>visibility_filter.rs:291-292"]
    PN --> TC["topic_counts kept only for VISIBLE page names (allow-list)<br/>visibility_filter.rs:289-290"]
    SN --> OUT["nodes, edges with both ends kept, metadata rows of kept nodes<br/>visibility_filter.rs:200-231"]
    SR --> OUT
    TC --> OUT
    SN -.-> NOT["domain and source_domain left alone by design<br/>visibility_filter.rs:362-366"]
    OUT --> T["test hidden_page_names_are_scrubbed_from_visible_rows_and_nodes<br/>visibility_filter.rs:806"]
```

**Invariant:** a visible node or metadata row never names a removed page in a page-reference key. `scrub_node` covers `is_subclass_of` and `tags` (`crates/visionclaw-domain/src/utils/visibility_filter.rs:372`), and `scrub_row` covers `is_subclass_of`, `belongs_to_domain` and `topic_counts` (`crates/visionclaw-domain/src/utils/visibility_filter.rs:289-292`).

**Tension (risk):** plain `domain` and `source_domain` text is not scrubbed, by design: these keys are frontmatter text, not links, and removing a value that matches a hidden page name would itself reveal the page (`crates/visionclaw-domain/src/utils/visibility_filter.rs:362-366`). A visible page whose `domain` text equals a hidden page's name still shows that name.

**Debt (parallel):** the scrub uses two rules. `topic_counts` keeps only names on the visible allow-list (`crates/visionclaw-domain/src/utils/visibility_filter.rs:289-290`). Every other key removes only names on the hidden block-list (`crates/visionclaw-domain/src/utils/visibility_filter.rs:291-292`, `:379`), so a dangling reference to a page that does not exist survives everywhere except `topic_counts`.

## VC-22.13 Corpus history in the provenance graph (VisionFlow ADR-2022 P2 and P4)

<!-- 2026-11-06 restamp ec785afa9: new. 9fd0e85cc and ab1e636ff record full-sync corpus changes as assertion-versions. ADR-2022 here is the VisionFlow record. VisionClaw's own ADR-2022 is did:nostr hex identity, so it is not listed in adrs -->
```mermaid
sequenceDiagram
    autonumber
    participant RB as rebuild_assert_graph tail<br/>src/services/github_sync_service.rs:1150
    participant VR as verify_and_record_corpus_history<br/>src/services/github_sync_service.rs:1157
    participant CH as corpus_history.verify_and_record<br/>crates/visionclaw-adapters/src/corpus_history.rs:562
    participant AG as GRAPH_ASSERT
    participant PG as GRAPH_PROVENANCE
    RB->>VR: after the class CLEAR+INSERT and rematerialise_decisions (github_sync_service.rs:1139-1146)
    VR->>VR: resolve_corpus_agent - kill switch, then panel key as did:nostr (src/services/corpus_history.rs:12-26)
    VR->>CH: spawn_blocking verify_and_record(store, graph, agent, now), re-exported (src/services/corpus_history.rs:9)
    CH->>AG: P4 - digest of what the rebuild meant to write vs what assert holds (visionclaw-adapters/src/corpus_history.rs:570-586)
    alt agent Disabled, NoIdentity or Misconfigured
        CH-->>VR: not_recorded_reason set, nothing written (visionclaw-adapters/src/corpus_history.rs:589-604)
    else store still in an earlier temporal form (v1 dl:validTo, v2 placeholder IRIs)
        CH-->>VR: not_recorded_reason names the form, nothing written until the offline refit runs (visionclaw-adapters/src/corpus_history.rs:608-619, legacy_forms :232)
    else Ready
        CH->>CH: sync instant made strictly later than the last sync (monotonic_sync_instant visionclaw-adapters/src/corpus_history.rs:297, :622)
        CH->>CH: public_subgraph - NodeVisibility.of_node public only, IRI triples only (visionclaw-adapters/src/corpus_history.rs:125-129, :630)
        CH->>PG: diff against open versions this writer owns, open = no closure record (visionclaw-adapters/src/corpus_history.rs:308, :324, :631-632)
        CH->>PG: apply_history - new versions plus a closure record for each gone triple, inserts only (visionclaw-adapters/src/corpus_history.rs:444, :523, :649)
        CH->>PG: re-read open versions, digest vs public set (visionclaw-adapters/src/corpus_history.rs:657-665)
    end
    CH-->>VR: report - digest, opened, closed, errors, all non-fatal
    Note over CH,PG: INVARIANT private content never enters - the store cannot erase until ADR-2102 lands (visionclaw-adapters/src/corpus_history.rs:34-37)
```

**Invariant:** the corpus-history writer and the wire paths share one public test: `public_subgraph` keeps the nodes `NodeVisibility::of_node` calls public (`crates/visionclaw-adapters/src/corpus_history.rs:129`, `crates/visionclaw-domain/src/utils/visibility_filter.rs:101`), so private content cannot enter the unerasable provenance graph by a second, diverging rule.

**Open (risk):** the writer records nothing when no panel key is configured (`crates/visionclaw-adapters/src/corpus_history.rs:595-597`), and surfaces that only as `SyncStatistics.corpus_history_not_recorded` and a warn. Any deployment without an ACSP panel key therefore keeps no corpus history.

**Open (gap):** valid time and recorded time are both the sync instant; the writer does not use page commit history or a page's authored clock (`crates/visionclaw-adapters/src/corpus_history.rs:44-48`), so corpus history starts at the first full sync with the writer enabled and has full-sync granularity. A store still in the v1 or v2 temporal form records no history at all until an operator runs the offline refit, which boot only logs (`src/app_state.rs:415-424`).

## VC-22.14 Graph shares: one durable store, outside erasure

<!-- 2026-11-06 restamp 809a859aa: new. 3a23f4fa5 moves shares from a map per actix worker into data/shares.sqlite3; bcadfb6a5 requires a creator -->
```mermaid
flowchart TB
    subgraph WRITE["Create: POST /api/graph-export/share"]
        SH["share_graph: rate limit only, no sign-in check of its own<br/>src/handlers/graph_export_handler.rs:165, :178-186"]
        SH --> VIEW["snapshot of the caller's own view, private nodes included<br/>src/handlers/graph_export_handler.rs:188"]
        VIEW --> FILE["share file written under data/shared/ first<br/>src/handlers/graph_export_handler.rs:197"]
        FILE --> ROW["row inserted, the file removed if the insert fails<br/>src/handlers/graph_export_handler.rs:204-211"]
        ROW -.->|"no creator"| NC["store refuses: NoCreator, answered as 500<br/>src/adapters/sqlite_share_repository.rs:110-113"]
    end
    subgraph STORE["SqliteShareRepository, data/shares.sqlite3"]
        OPEN["opened once in AppState.new<br/>src/app_state.rs:493-499"]
        TBL["shared_graphs: creator_id, expires_at_ms, access_count<br/>src/adapters/sqlite_share_repository.rs:41-50"]
        CLAIM["claim_access and delete_owned are single statements,<br/>so workers cannot race<br/>src/adapters/sqlite_share_repository.rs:164, :193, :210"]
        OPEN --> TBL --> CLAIM
    end
    ROW --> TBL
    subgraph LIFE["Retention"]
        GONE["expired: answered 410, row and file kept<br/>src/handlers/graph_export_handler.rs:235-238"]
        SWEEP["removed with their files only at the next start-up<br/>src/main.rs:967-983, sqlite_share_repository.rs:243"]
        GONE --> SWEEP
    end
    TBL --> GONE
    TBL --> BK["backup-sqlite.sh backs up shares.sqlite3 as REQUIRED<br/>scripts/backup-sqlite.sh:75"]
    BK -.-> NOFILES["OPEN: data/shared/ files are not in the backup<br/>docs/DATA-authority-erasure.md:146-148"]
    TBL -.-> NOERASE["OPEN: no per-user erasure path reaches shares<br/>docs/DATA-authority-erasure.md:144-146"]
```

**Open (risk):** a share is a copy of its creator's view and can hold the creator's private nodes (`src/handlers/graph_export_handler.rs:188`), it now survives restarts, and no per-user erasure path reaches it, so erasing a user leaves the shares they created and their files (`docs/DATA-authority-erasure.md:129-130`, `:144-146`). A share made without an expiry is kept until its creator deletes it (`docs/DATA-authority-erasure.md:137-138`).

**Debt (loose end):** the refusal worded "Sharing a graph requires a signed-in caller" sits in the plain export handler (`src/handlers/graph_export_handler.rs:142-146`), while `share_graph` has no sign-in check: an anonymous share request snapshots the graph and writes the file before the store refuses it (`src/adapters/sqlite_share_repository.rs:110-113`) and is answered 500, not 401 (`src/handlers/graph_export_handler.rs:205-210`).

**Debt (loose end):** an expired share is refused with 410 but its row and file stay until the next start-up sweep (`src/handlers/graph_export_handler.rs:235-238`, `src/main.rs:967-983`); a long-running server keeps every expired share's private snapshot on disk.

**Drift:** `docs/DATA-authority-erasure.md:135` places the share store at `app_state.rs` lines 475-482; at this commit line 475 closes the KPI store opening, and the share store is opened at `src/app_state.rs:493-499`.
