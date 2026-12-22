---
id: VC-21
title: Corpus ingest (CorpusSource port, ADR-2114) and the frontmatter inclusion gate
area: visionclaw
governing:
  - ../project/docs/VAULT-corpus-format.md
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2014, ADR-2040, ADR-2070, ADR-2112, ADR-2113, ADR-2114, ADR-2184, ADR-2185, ADR-2221]
sources:
  - ../project/crates/visionclaw-ontology/src/services/jsonld_validator/mod.rs
  - ../project/src/services/github_sync_service.rs
  - ../project/src/services/jev_ingest.rs
  - ../project/docs/VAULT-corpus-format.md
  - ../project/src/services/github/content_enhanced.rs
  - ../project/src/services/corpus_source/mod.rs
  - ../project/src/services/corpus_source/github.rs
  - ../project/src/services/corpus_source/local.rs
  - ../project/src/services/page_parser.rs
  - ../project/src/services/parsers/knowledge_graph_parser.rs
  - ../project/src/handlers/admin_sync_handler.rs
  - ../project/src/app_state.rs
  - ../project/src/bin/sync_corpus.rs
  - ../project/src/bin/validate_md.rs
  - ../project/src/actors/graph_state_actor.rs
  - ../project/crates/visionclaw-domain/src/vault/mod.rs
  - ../project/crates/visionclaw-domain/src/vault/link.rs
  - ../project/crates/vault-core/src/page.rs
  - ../project/crates/vault-core/src/visibility.rs
  - ../project/crates/visionclaw-domain/src/models/node.rs
  - ../project/scripts/pre-commit-validate.sh
  - ../project/Cargo.toml
  - ../project/src/services/corpus_source/history.rs
  - ../project/crates/visionclaw-domain/src/models/metadata.rs
  - ../project/src/services/file_service.rs
  - ../project/src/handlers/api_handler/files/mod.rs
  - ../project/src/services/corpus_history.rs
  - ../project/crates/visionclaw-adapters/src/corpus_history.rs
  - ../project/docker-compose.unified.yml
  - ../project/docs/PROTOCOL-registry.md
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

## For developers

Corpus sync reads pages through the `CorpusSource` port (local vault or GitHub), applies one frontmatter inclusion gate and builds nodes and edges in Oxigraph. Each sync also reads real commit history for the pages it rebuilds and stamps `last_modified`, `last_commit` and `change_count` (VC-21.13). Since 809a859aa every path that sets those keys, the sync and the `metadata.json` loader alike, goes through one writer, `TemporalKeys::write`, with one rule: a present value writes its key, an absent one removes it (VC-21.14). Every source also prunes its listing with one exclusion rule, `is_excluded_from_ingest`, so `_misc/` is now ingested locally as it already was from GitHub (ADR-2114 amendment 2026-11-06). Outside the sync path, `vault_core::Page` now keeps its exact parsed source (`crates/vault-core/src/page.rs:168-169`) so that `review_assessment` and `review_summary` (`crates/vault-core/src/page.rs:206-222`) can ask Ontomark whether a human review stamp is current, stale or unbound against that source; the only non-test callers are in the legacy vault builder, not in corpus sync. At a33927b16 the inclusion gate became vocabulary-aware (ADR-2221): `vault::parse` takes the `Rules` of the page's path and the corpus vocabulary version, so a `working/` page under vocabulary 3 is public by `visibility: public` and a conflicting `public`/`visibility` pair fails closed (VC-21.2), and a vocabulary that exists but will not load now stops the sync instead of being logged (VC-21.1). The corpus-history writer moved into `visionclaw-adapters`, re-exported from `src/services/corpus_history.rs` (VC-21.14); other citations were re-anchored.

## For the business

This is how the team's notes become the knowledge graph. Only pages marked public, or declared as ontology classes, are included. Working notes can now also be marked public in the newer vocabulary 3 form, and a page whose two markers disagree stays out. Pages now carry when they last changed and how often, so the graph can show recent and busy areas. Production reads the notes from GitHub, and that path has not yet been exercised live.

## VC-21.1 Corpus sync entry points and the CorpusSource ingest path

<!-- 2026-09-29: rewritten for ADR-2114 - GitHubSyncService now reads through the CorpusSource port (GitHubSource / LocalDirectorySource) instead of calling the GitHub API directly, and the sync_github/sync_local binaries and local_file_sync_service.rs are gone, replaced by one sync_corpus.rs binary plus a boot task and an HTTP admin endpoint that all call the same sync_graphs(_with) -->
```mermaid
sequenceDiagram
    autonumber
    participant Admin as admin_sync_handler::trigger_sync<br/>src/handlers/admin_sync_handler.rs:66
    participant Boot as boot sync task<br/>src/app_state.rs:580
    participant Bin as sync_corpus.rs::main<br/>src/bin/sync_corpus.rs:25
    participant Svc as GitHubSyncService::sync_graphs_with<br/>src/services/github_sync_service.rs:309
    participant Src as CorpusSource::list_pages<br/>src/services/corpus_source/mod.rs:108
    participant SHA as filter_changed_files<br/>src/services/github_sync_service.rs:2303
    participant Batch as process_batch_incremental<br/>src/services/github_sync_service.rs:1782
    participant File as process_fetched_file<br/>src/services/github_sync_service.rs:1962
    participant KG as kg_repo (Oxigraph)<br/>src/services/github_sync_service.rs:1894

    Admin->>Svc: sync_graphs_with(force_full) - POST /api/admin/sync
    Boot->>Svc: sync_graphs() - spawned at server boot
    Bin->>Svc: sync_graphs() - sync_corpus binary
    Note over Bin: CORPUS_SOURCE=local or github selects LocalDirectorySource /<br/>GitHubSource - sync_corpus.rs:56-64
    Svc->>Src: list_pages()
    Note over Src: shared-corpus-layout, a DEFAULT feature (Cargo.toml:275, :277): the local source validates its roots<br/>through ontomark_compile::profile::resolve_roots (local.rs:120-124, :231-232), skips child symlinks<br/>(local.rs:175-182) and refuses to fetch a page whose canonical path leaves the roots (local.rs:264-279)
    Note over Src: GitHubSource delegates to the Trees API with a Contents API fallback<br/>(corpus_source/github.rs:60)<br/>LocalDirectorySource walks base_paths on disk, default<br/>knowledge,working with no pages/ folder (corpus_source/local.rs:230,<br/>local.rs:21)
    Note over Src: every listing prunes with the one rule is_repo_path_excluded_from_ingest:<br/>GitHub tree files content_enhanced.rs:128, Contents-API dirs :244,<br/>local walk local.rs:195 - furniture at the first component, any dot-folder,<br/>bak/ at any depth (vault/mod.rs:510-515), _misc/ ingested (:507)<br/>Path authority: VAULT_ROOT is the single root (agentbox vault<br/>manifest, see AB-05)
    Svc->>Svc: keep only listed files that resolve to a V1 identity:<br/>page_name_from_repo_path is Some - github_sync_service.rs:357-369<br/>under a configured base and not excluded from ingest,<br/>the same rule again - vault/mod.rs:548, :558
    Note over Svc: identity = path under the base without .md, nested folders kept,<br/>legacy Namespace___Title and %2F/%2f folded to / -<br/>vault::page_name_from_path vault/mod.rs:573
    Svc->>Svc: VaultIndex::from_identities(files) - full filtered listing,<br/>github_sync_service.rs:382
    Note over Svc: INVARIANT: index built before the change-marker filter, or an<br/>incremental sync mints phantom stubs for unchanged pages
    Svc->>Src: vocabulary() - github_sync_service.rs:396, None reads as vocabulary 2
    Note over Svc: a vocabulary that exists but will not load now STOPS the sync with Err before<br/>anything is cleared or written (github_sync_service.rs:410-416). Which key publishes a<br/>working page depends on its version, so the sync no longer guesses
    alt FORCE_FULL_SYNC=1/true env, or ?force_full=true query
        Note over Svc: bypasses the SHA1 filter entirely
        Svc->>Svc: files_to_process = files.clone()
    else incremental
        Svc->>SHA: filter_changed_files(files) - call :443
        SHA-->>Svc: files whose change_marker differs from stored metadata
    end
    opt force_full_sync
        Svc->>KG: clear_graph()
    end
    loop chunks(BATCH_SIZE=50) - const at github_sync_service.rs:60, chunks at :492
        Svc->>Batch: process_batch_incremental(batch, deferred_edges, scope)
        loop PARALLEL_FETCHES=8 concurrent - :1798
            Batch->>Src: fetch_page(file)
        end
        Batch->>File: process_fetched_file(file, content, scope)
        File->>File: page_parser::parse_page(content, path, base_paths) -<br/>src/services/page_parser.rs:73, Err when the path is not a page under<br/>the bases
        alt Ok(Some(parsed)) - under knowledge/ AND frontmatter type is Class or Property or Individual
            File->>File: page_is_kg_included(content, scope.rules_for(path)) - the same gate as the plain path, :2464, rules :2511
            Note over File: DRIFT: ADR-2014's "formal data ingests unconditionally, bypasses the<br/>publish gate" no longer holds post-ADR-2114 - both paths share one<br/>gate
            File->>File: build_node_from_entity + enrich_node_from_frontmatter - :103,2527
        else Ok(None) - plain vault page
            File->>File: process_plain_vault_file(file, content, scope) - :2200, identity_of<br/>None skips with a warn - :2223
            Note over File: see VC-21.2 for the inclusion gate applied here<br/>opt-in Jev draft suggestion for an admitted page with no type, never<br/>read back, off unless VISIONCLAW_JEV_INGEST_SUGGEST=1 -<br/>github_sync_service.rs:1978-1992, jev_ingest.rs:26
        else Err(invalid frontmatter YAML)
            File->>File: skip (warn log, fail-closed)
        end
        Batch->>KG: batch_add_nodes(real_nodes) / batch_add_nodes_if_absent(stub_nodes) -<br/>:1894,1905
        Batch->>KG: batch_add_edges(immediate_edges) - :1928 same-batch endpoints only
    end
    Svc->>Svc: deferred_edges partition: resolvable vs dangling - :547
    Svc->>KG: batch_add_edges(resolvable)
    Note over Svc,KG: DIVERGENCE: dangling wikilinks mint no stub - they fold into<br/>wikilink_count weight plus co-citation springs (FANOUT_NODE_THRESHOLD,<br/>default 3)
    Svc->>Svc: update_file_metadata(all_files_to_process) - call :732, defn :2339
    Svc-->>Admin: SyncStatistics{total_files,kg_files_processed,total_nodes,total_edges,errors}
```

## VC-21.2 Frontmatter inclusion gate — one gate, both ingest paths

> **Superseded** by ET-11.4 at 57e2960 (frozen at a33927b16f6c).

<!-- Resolved 2026-09-29: the ADR-2040 D3 legacy Logseq `key:: value` tolerance is deleted - the vault/mod.rs module doc now states such lines are body text and never the publish gate -->
```mermaid
sequenceDiagram
    autonumber
    participant Caller as process_fetched_file / process_plain_vault_file<br/>src/services/github_sync_service.rs:1962,2200
    participant Gate as page_is_kg_included<br/>src/services/github_sync_service.rs:2464
    participant Vault as vault::parse<br/>crates/visionclaw-domain/src/vault/mod.rs:402
    participant Vis as visibility::read<br/>crates/vault-core/src/visibility.rs:177
    participant PM as PageMeta::is_kg_included<br/>crates/visionclaw-domain/src/vault/mod.rs:200

    Caller->>Gate: page_is_kg_included(content, scope.rules_for(file.path))
    Note over Caller: SyncScope::rules_for (github_sync_service.rs:2511) calls Rules::for_path (visibility.rs:69) -<br/>Visibility only for a working/ page under vocabulary 3 or later, PublicFlag otherwise
    Gate->>Vault: vault::parse(content, rules) -> PageMeta{public,owl_class,...}
    Vault->>Vis: read(mapping, rules), meta.public = reading.public (vault/mod.rs:660-661)
    alt Rules::PublicFlag - public is the YAML boolean true, visibility ignored (visibility.rs:188-191)
        Vis-->>Vault: public
    else Rules::Visibility - visibility: public and no public: false (visibility.rs:218, :226)
        Vis-->>Vault: public, a conflicting pair fails closed with Problem::Conflict
    end
    Vault->>PM: is_kg_included()
    alt public under the page's rules (a real YAML boolean, not the string "true")
        PM-->>Gate: true
    else frontmatter owl-class satisfies is_class_marker (see VC-21.12)
        PM-->>Gate: true
        Note over Vault: ADR-2040 D2: owl-class in frontmatter satisfies the gate directly
    else public:: true or owl:class:: written anywhere in the body (Logseq-style)
        PM-->>Gate: false
        Note over Vault: Resolved - the ADR-2040 D3 bounded legacy tolerance is deleted<br/>key:: value lines are body text everywhere now (vault/mod.rs:26-29)
    else absent both public and owl-class
        PM-->>Gate: false
        Note over PM: INVARIANT: fail-closed - no frontmatter, or public absent/false and no owl-class, means private (vault/mod.rs:198-201)
    end
    alt Gate returns false
        Caller-->>Caller: skip page (debug/warn log, no node or edge emitted)
    else Gate returns true
        Caller-->>Caller: node ingested - page, linked_page or ontology-typed per VC-21.3
    end
    Note over Gate: the governing VAULT doc carries no line citation for this fn at this stamp, ADR-2070 records its location (github_sync_service.rs:2464)
    Note over Caller: DRIFT: ADR-2014's ontology bypass is superseded post-ADR-2114 - an ontology-declaring page (VC-21.1) is gated here too, not exempted
```

**Drift:** `docs/VAULT-corpus-format.md:255-259` (V4) says every `knowledge/` page with valid frontmatter is a KG node with "no `owl-class` bypass and no OR", while the gate the sync runs is still the disjunction `self.public || self.owl_class.is_some()` (`crates/visionclaw-domain/src/vault/mod.rs:200-201`, reached through `src/services/github_sync_service.rs:2464`). What `self.public` means now depends on the page's vault and vocabulary version (`crates/vault-core/src/visibility.rs:69`), but the disjunction is unchanged.

**Drift:** `docs/VAULT-corpus-format.md:265` says `working/` is never ingested into the governed graph, while the local source's default base paths are `knowledge,working` (`src/services/corpus_source/local.rs:21`) and the sync keeps a working page as its own node unless a knowledge page owns the same id (`src/services/github_sync_service.rs:2518`). The same document's V10 now gives working pages their own publication rule (`docs/VAULT-corpus-format.md:369`), and the sync applies it (`src/services/github_sync_service.rs:2511`), so the doc contradicts itself as well as the code.

## VC-21.3 Node-type derivation: file to page / linked_page / ontology-typed

<!-- 2026-09-29: the JSON-LD Page/Class fence entry is gone (ADR-2112/2113); ontology classification now reads frontmatter `type: Class|Property|Individual` under knowledge/ via page_parser::parse_page. The downstream classify/population-type path (knowledge_graph_parser.rs, graph_state_actor.rs, node.rs, vault/link.rs) was unchanged at that date; 2026-11-02 restamp moved classify_node to line 253 -->
```mermaid
flowchart TD
    F["markdown file (post source fetch)"] --> PP{"page_parser::parse_page<br/>src/services/page_parser.rs:73"}
    PP -->|Ok Some - knowledge/ path AND type is Class/Property/Individual| GATE1{"page_is_kg_included under rules_for(path)?<br/>github_sync_service.rs:2464"}
    GATE1 -->|true| PN["build_node_from_entity<br/>github_sync_service.rs:103<br/>metadata ontology_type=Class/Property/Individual"]
    GATE1 -->|false| SKIP1["page skipped - see VC-21.2"]
    PP -->|Ok None - plain vault page| KP["KnowledgeGraphParser::create_page_node<br/>knowledge_graph_parser.rs:146"]
    KP --> OC{"meta.owl_class.is_some()?<br/>vault::parse(content).owl_class"}
    OC -->|yes| ON["node_type = ontology_node<br/>owl_class_iri set<br/>knowledge_graph_parser.rs:201<br/>but metadata type stays page, knowledge_graph_parser.rs:152"]
    OC -->|no| PG["node_type = page<br/>metadata public=true"]
    KP --> WL["outbound [[wikilink]] targets"]
    WL --> VR{"VaultContext::resolve target<br/>crates/visionclaw-domain/src/vault/link.rs:222"}
    VR -->|exact identity match, target has slash| RES1["resolves to real page identity"]
    VR -->|bare target, exactly one basename match| RES2["resolves to that page's full identity"]
    VR -->|bare target, several matches| RES3["same-folder wins, else first in sorted path order"]
    VR -->|no match anywhere| STUB["linked_page stub id"]
    STUB -.->|DIVERGENCE| DROP["dropped at ingest - stub nodes never materialise, fold into wikilink_count plus co-citation weight instead"]
    PN --> CLS["GraphStateActor::classify_node<br/>src/actors/graph_state_actor.rs:225"]
    ON --> CLS
    PG --> CLS
    CLS --> POP["Node::population_type()<br/>crates/visionclaw-domain/src/models/node.rs:271"]
    POP -->|page or linked_page| KGSET["knowledge_node_ids"]
    POP -->|owl_class or ontology_node| OCSET["ontology_class_ids"]
    POP -->|owl_individual| OISET["ontology_individual_ids"]
    POP -->|owl_property| OPSET["ontology_property_ids"]
    POP -->|agent or bot| AGSET["agent_node_ids"]
    POP -->|unknown, owl_class_iri set| OCSET
    POP -->|unknown, no owl_class_iri| KGSET
    ON -.->|"TENSION: population_type reads metadata type first (node.rs:271-276)"| KGSET
```

**Tension:** a plain vault page carrying a valid `owl-class` is built with `node_type = ontology_node` (`src/services/parsers/knowledge_graph_parser.rs:201-205`) but `metadata["type"] = "page"` (`src/services/parsers/knowledge_graph_parser.rs:152`), and `Node::population_type()` returns `metadata["type"]` before `node_type` (`crates/visionclaw-domain/src/models/node.rs:271-276`), so `classify_node` puts it in `knowledge_node_ids` (`src/actors/graph_state_actor.rs:233-237`), not `ontology_class_ids`. The comment that such pages are reclassified as ontology nodes downstream (`src/services/parsers/knowledge_graph_parser.rs:167-168`) describes the `owl_class_iri` fallback arm, which a page whose metadata type is `page` never reaches. Source tracing only: whether the persisted metadata keeps `type = page` after the Oxigraph round trip was not checked at runtime.

## VC-21.6 validate_md binary (JSON-LD validator CLI)
```mermaid
sequenceDiagram
    autonumber
    participant Main as validate_md.rs::main<br/>src/bin/validate_md.rs:27
    participant V as Validator::new<br/>crates/visionclaw-ontology/src/services/jsonld_validator/mod.rs:233
    participant VF as Validator::validate_markdown_file<br/>crates/visionclaw-ontology/src/services/jsonld_validator/mod.rs:243

    Main->>Main: args = env::args().skip(1)
    alt args empty
        Main-->>Main: eprintln usage, ExitCode::from(2)
    end
    Main->>V: Validator::new() - CanonicalContext::v1 + OwlProfile::default
    alt validator init fails
        Main-->>Main: eprintln error, ExitCode::from(2)
    end
    loop for each path argument
        Main->>VF: validate_markdown_file(path)
        VF->>VF: extract_jsonld_blocks(markdown)
        alt blocks empty and contains_unfenced_jsonld(markdown)
            VF-->>Main: ValidationIssue::error(MissingCodeFenceMarker)
        end
        loop for each fenced json-ld block
            VF->>VF: serde_json::from_str + validate_jsonld_block
        end
        VF-->>Main: Vec~ValidationIssue~
        alt issues empty
            Main->>Main: print path OK
        else has issues
            loop each issue
                alt severity Error
                    Main->>Main: total_errors+=1, print_issue
                else severity Warning
                    Main->>Main: total_warnings+=1, print_issue
                end
            end
        end
    end
    Main->>Main: print_summary(total_files, total_errors, total_warnings, failed_files)
    alt total_errors > 0
        Main-->>Main: ExitCode::from(1)
    else
        Main-->>Main: ExitCode::from(0)
    end
    Note over Main: INVARIANT: exit 1 on any Error-severity issue is the contract pre-commit-validate.sh depends on (validate_md.rs:10-12)
```

## VC-21.12 `owl-class` class-marker grammar — the typed inclusion half
```mermaid
sequenceDiagram
    autonumber
    participant Y as frontmatter scalar<br/>crates/visionclaw-domain/src/vault/mod.rs:751
    participant CM as is_class_marker<br/>crates/visionclaw-domain/src/vault/mod.rs:719
    participant PM as PageMeta<br/>crates/visionclaw-domain/src/vault/mod.rs:55
    participant G as is_kg_included<br/>crates/visionclaw-domain/src/vault/mod.rs:200
    Y->>CM: candidate value for owl-class or owl:class (vault/mod.rs:623-627, yaml_class_marker :751)
    CM->>CM: trim, reject any whitespace or control character (vault/mod.rs:721)
    alt absolute IRI beginning http:// https:// or urn:nid:nss
        CM-->>PM: accepted, meta.owl_class = Some(v) (vault/mod.rs:625, :763-764)
    else CURIE prefix:local - prefix starts with a letter then letters digits _ - . and local non-empty
        CM-->>PM: accepted, meta.owl_class = Some(v) (vault/mod.rs:625, :763-764)
    else bare word with no colon, or a coerced YAML boolean or number
        CM-->>PM: rejected, meta.owl_class_rejected = Some(v) retained verbatim (vault/mod.rs:626, :765-766, non-string YAML at :754-758)
    end
    PM->>G: is_kg_included()
    alt public (under the parse rules, see VC-21.2) or owl_class is Some
        G-->>PM: true - page becomes a KG node (vault/mod.rs:200-201)
    else public false or absent and owl_class None
        G-->>PM: false - fail-closed, a rejected marker does NOT open the gate (vault/mod.rs:198-201)
    end
    Note over CM,G: INVARIANT the class marker is a policy, not any scalar that renders to a non-empty string -<br/>owl_class_rejected keeps the offending value so an author can be told why (vault/mod.rs:69-76)
    Note over CM: RESOLVED ADR-2070 the VAULT Inclusion closeout qualification records this as closed -<br/>is_class_marker (vault/mod.rs:719) enforces an absolute IRI or prefix:local CURIE grammar and rejects into<br/>owl_class_rejected (vault/mod.rs:69-76), so owl-class true and owl-class 42 shut the gate
    Note over G: DIVERGENCE that same closeout also records that an explicit public false plus a class marker<br/>remains included by policy - is_kg_included is an OR, so a valid owl-class overrides public false (vault/mod.rs:200-201)
```

## VC-21.13 Page commit history: temporal node keys from the corpus source

<!-- 2026-11-06 restamp ec785afa9: new. bfb6d4b7b, 464792f08 and 4b4c09c30 add last_modified, last_commit and change_count to corpus-sync nodes -->
<!-- 2026-11-06 restamp 809a859aa: redrawn. 1e5b739a0 - one writer (TemporalKeys::write), and a 200 GraphQL reply carrying only errors is a failed batch with a warning -->
```mermaid
flowchart TB
    subgraph SYNC["sync_graphs_with, one history read per sync"]
        FF{"force_full_sync?<br/>src/services/github_sync_service.rs:430-434"}
        FF -->|no| INC["filter_changed_files keeps changed pages only<br/>src/services/github_sync_service.rs:443"]
        FF -->|yes| ALL["every listed page<br/>src/services/github_sync_service.rs:441"]
        INC --> HR["page_history(files_to_process), skipped when empty<br/>src/services/github_sync_service.rs:462-466"]
        ALL --> HR
        HR --> SC["SyncScope.history<br/>src/services/github_sync_service.rs:2502"]
    end
    SC --> W1["typed page node: write when the path has history<br/>src/services/github_sync_service.rs:2024-2026"]
    SC --> W2["plain vault node: same<br/>src/services/github_sync_service.rs:2253-2255"]
    W1 --> PK["PageHistory.temporal_keys: last_modified = last_commit = newest commit,<br/>change_count = commits touching the path<br/>src/services/corpus_source/history.rs:29-35"]
    W2 --> PK
    PK --> TW["TemporalKeys.write, the one writer: present writes, absent removes<br/>crates/visionclaw-domain/src/models/metadata.rs:99"]
    HR --> PORT{"CorpusSource.page_history<br/>default returns an empty map<br/>src/services/corpus_source/mod.rs:132-135"}
    PORT -->|LocalDirectorySource| GL["one git log over the vault, 120 s cap, no rename following<br/>src/services/corpus_source/local.rs:301, history.rs:42, :77, :88"]
    PORT -->|GitHubSource| GH["ContentAPI.commit_history<br/>src/services/corpus_source/github.rs:95-97"]
    GH --> GQ["GraphQL batches of 100 paths, 4 in flight, 60 s timeout each<br/>src/services/github/content_enhanced.rs:320, :339, :384, history.rs:110"]
    GQ --> GP["parse_github_history returns Result: no commits or a missing alias gives no entry<br/>src/services/corpus_source/history.rs:165, :176-178"]
    GP -->|"errors and no repository object"| GE["Err naming graphql_errors: a failed batch<br/>src/services/corpus_source/history.rs:169-173, :143"]
    GP -->|"partial reply"| PR["keeps its aliases, warns with the errors<br/>src/services/github/content_enhanced.rs:366-375"]
    GE --> FO["warn, pages of that batch get no keys<br/>src/services/github/content_enhanced.rs:377-380"]
    GQ -.->|"transport, non-200 or unreadable 200 body"| FO1["warn, batch contributes nothing<br/>src/services/github/content_enhanced.rs:349, :354, :358"]
    GL -.->|"no git or not a repository"| FO2["warn, empty map, keys omitted<br/>src/services/corpus_source/local.rs:307-310"]
    INC -.-> LOOSE["DEBT: unchanged pages are never re-read,<br/>so existing nodes get keys only at the next full sync"]
    SEL["Source selection: local when VAULT_ROOT is set, else GitHub<br/>src/services/corpus_source/mod.rs:200-206"] --> PORT
    DEV["dev service sets CORPUS_SOURCE local and VAULT_ROOT<br/>docker-compose.unified.yml:131-132"] --> SEL
    PROD["production service environment sets neither, so it falls back to GitHub<br/>docker-compose.unified.yml:278-282"] --> SEL
```

**Debt (loose end):** history is read only for the pages a sync rebuilds (`src/services/github_sync_service.rs:462-466`), and an incremental sync rebuilds changed pages only (`src/services/github_sync_service.rs:443`), so nodes that existed before this change carry no temporal keys until a forced full sync (`src/services/github_sync_service.rs:430-434`). A failed GraphQL batch is not retried either; its pages wait for their next rebuild (`src/services/github/content_enhanced.rs:343-344`).

**Open (risk):** production compose sets neither `CORPUS_SOURCE` nor `VAULT_ROOT` (`docker-compose.unified.yml:278-282`; only the dev service sets them at `:131-132`), so production takes the GitHub GraphQL history path (`src/services/github/content_enhanced.rs:310`). That path has not been run inside a deployed container, and its only live test is `#[ignore]` (`src/services/corpus_source/history.rs:317`).

**Debt (loose end):** nodes persisted before this change keep `last_modified` in the old chrono `Display` form until they are rebuilt, so one key carries two timestamp formats on the wire (`docs/PROTOCOL-registry.md:422`).

## VC-21.14 Three ingest paths write node metadata through one temporal-key writer

<!-- 2026-11-06 restamp ec785afa9: new. Catalogues the parallel ingest paths the temporal-key change touched -->
<!-- 2026-11-06 restamp 809a859aa: redrawn. 1e5b739a0 deletes Metadata::write_temporal_keys and PageHistory::write_keys; Metadata::last_modified becomes Option with no load-time fallback. 7a7ba414b corrects the corpus_history Clocks doc -->
```mermaid
flowchart TB
    subgraph CS["Corpus sync: CorpusSource port"]
        LOC["LocalDirectorySource, vault on disk<br/>src/services/corpus_source/local.rs:301"]
        GHS["GitHubSource, Trees and Contents API<br/>src/services/corpus_source/github.rs:95"]
        LOC --> PH["PageHistory.temporal_keys, all three Some<br/>src/services/corpus_source/history.rs:29-35"]
        GHS --> PH
    end
    subgraph MJ["metadata.json loader"]
        SEED["FileService.load_graph_from_files, seed only when the store is empty<br/>src/services/file_service.rs:1097, :1103-1110"]
        API["files API sends AddNodesFromMetadata<br/>src/handlers/api_handler/files/mod.rs:84"]
        API --> ACT["GraphStateActor builders<br/>src/actors/graph_state_actor.rs:574, :674, :698"]
        SEED --> MK["Metadata.temporal_keys copies the three Option fields<br/>crates/visionclaw-domain/src/models/metadata.rs:122-128"]
        ACT --> MK
        OPT["last_modified is Option, serde default, skipped when None:<br/>no load-time fallback<br/>crates/visionclaw-domain/src/models/metadata.rs:20-23"] --> MK
    end
    PH --> TW["TemporalKeys.write: a present value writes its key, an absent one removes it<br/>crates/visionclaw-domain/src/models/metadata.rs:96-117"]
    MK --> TW
    SEED -.->|"src/services/file_service.rs:1155"| TW
    TW --> NODE["node.metadata keys last_modified, last_commit, change_count<br/>crates/visionclaw-domain/src/models/metadata.rs:68-71"]
    NODE --> PROV["Corpus history provenance stamps valid time = sync instant,<br/>and its doc says it does not use page history<br/>crates/visionclaw-adapters/src/corpus_history.rs:44-48,<br/>re-exported by src/services/corpus_history.rs:9"]
    ACT -.-> OPEN["OPEN: an update for an existing node with an absent field<br/>removes a key the sync wrote, graph_state_actor.rs:674"]
```

**Open (risk):** the "absent removes" rule now applies to the `UpdateMetadata` paths too (`src/actors/graph_state_actor.rs:674`, `:698`), which rewrite an existing node in place. A `metadata.json` row without a commit history landing on a node the corpus sync stamped would remove that node's `last_commit` and `change_count` (`crates/visionclaw-domain/src/models/metadata.rs:104-106`). Whether a sync-built node and a `Metadata` row ever share a `metadata_id` was not checked at runtime.

**Debt (parallel):** the exclusion rule is one function now (`crates/visionclaw-domain/src/vault/mod.rs:510`), but its furniture list restates `vault_core::page::FURNITURE_DIRS` by hand, "kept equal" with no test linking the two (`crates/visionclaw-domain/src/vault/mod.rs:456-458`, `crates/vault-core/src/page.rs:50`). The copies agree at this commit.

**Debt (loose end):** the comment above the sync's page filter still lists the furniture folders and says the local source "already declines to walk those folders" without naming `bak/` or the shared rule (`src/services/github_sync_service.rs:352-356`). The code it describes calls the shared rule through `page_name_from_repo_path` (`src/services/github_sync_service.rs:362`).
