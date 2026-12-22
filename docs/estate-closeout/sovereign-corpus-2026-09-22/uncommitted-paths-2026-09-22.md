# Sovereign Corpus — uncommitted paths held by the coordinator session (2026-09-22 20:06)

All work is uncommitted on `main` in each primary checkout; no branches or worktrees. Large directory trees are collapsed to their top two levels.

## project
```
?? .dream-standby
?? crates/vault/tests/…
D crates/visionclaw-ontology/src/…
D src/services/jsonld_ingest/…
D src/services/parsers/…
D tests/integration/ontology_pipeline_e2e_test.rs
D tests/jsonld_ingest_test.rs
D tests/ontology_parser_test.rs
M .github/workflows/ontology-publish.yml
M Cargo.lock
M Cargo.toml
M README.md
M Testing.md"
M agentbox
M client/src/api/…
M client/src/features/…
M client/src/store/…
M crates/vault-core/src/…
M crates/vault/README.md
M crates/vault/src/…
M crates/vault/tests/…
M crates/visionclaw-actors/src/…
M crates/visionclaw-adapters/src/…
M crates/visionclaw-domain/src/…
M crates/visionclaw-domain/tests/…
M crates/visionclaw-ontology/src/…
M data/schema/settings_db.sql
M docs/BASELINE-architecture.md
M docs/VAULT-corpus-format.md
M docs/explanation/ontology-pipeline.md
M docs/how-to/agent-orchestration.md
M docs/how-to/features/…
M docs/how-to/operations/…
M docs/reference/agents-catalog.md
M docs/reference/configuration.md
M docs/reference/graph-schema.md
M docs/tutorials/promote-note-to-ontology.md
M scripts/ontology/pack-pod-resources.py
M scripts/provision.sh
M sdk/visionflow-contracts/bindings/…
M src/adapters/oxigraph_graph_repository.rs
M src/bin/load_ontology.rs
M src/handlers/socket_flow_handler/…
M src/services/corpus_source/…
M src/services/decision_elevation.rs
M src/services/file_service.rs
M src/services/github/…
M src/services/github_sync_service.rs
M src/services/mod.rs
M src/services/ontology_conflict_gate.rs
M src/services/ontology_query_service.rs
M src/services/page_parser.rs
M src/services/parsers/…
M tests/corpus_local_sync.rs
M tests/fixtures/data-model/…
M tests/fixtures/vault/…
M tests/integration/mod.rs
M tests/ontology_agent_integration_test.rs
M tests/vault_gate_test.rs
```

## project/agentbox
```
?? .dream-standby
?? docs/adr/ADR-2109-governance-decisions-apply-through-vault-edit.md
D docs/adr/ADR-2106-governance-decisions-apply-through-vault-edit.md
M .env.example
M agentbox.toml
M config/entrypoint-unified.sh
M docs/BASELINE-container.md
M docs/user/configuration.md
M docs/user/quickstart.md
M flake.nix
M management-api/adapters/orchestrator/…
M management-api/lib/ontology-apply.js
M management-api/lib/ontology-propose.js
M management-api/tests/ontology-apply.test.js
M management-api/tests/ontology-propose-vault.test.js
M schema/agentbox.toml.schema.json
M scripts/ontology-condense-scheduler.mjs
M services/ontology-tools/src/…
M services/podcast-ingest/src/…
M setup/agentbox.default.toml
M skills/ontology-core/SKILL.md
M skills/ontology-enrich/SKILL.md
M skills/playwright/references/…
M skills/skill-router/references/…
M tests/config/semantic-rules.test.js
M tests/sovereign/ontology-propose-live.smoke.test.js
```

## VisionFlow
```
?? .dream-standby
?? docs/PRD-sovereign-corpus.md
?? docs/adr/ADR-2013-sovereign-corpus-is-ecosystem-canon.md
?? docs/engineering/sovereign-corpus-contracts.md
?? docs/estate-closeout/sovereign-corpus-2026-09-22/…
?? scripts/_tmp_extract_citations.cjs
M README.md
M docs/BASELINE-visionflow.md
M docs/README.md
M docs/adr/README.md
M docs/diagrams/agentbox/…
M docs/diagrams/estate/…
M docs/diagrams/visionclaw/…
M docs/dream-cycle/LEDGER.md
M docs/ecosystem-map.md
M docs/terminology.md
M pitch/visionflow-ecosystem.html
M presentation/google-analysis.md
M presentation/report/chapters/…
M scripts/generate-release-manifest.sh
M website/static/css/…
M website/static/index.html
```

## loom
```
?? .claude/settings.local.json
?? .dream-standby
?? crates/loom-domain/src/…
?? crates/loom-facade/src/…
?? crates/loom-facade/tests/…
?? docs/design/ADR-141-loom-consumes-the-vault-build.md
A crates/loom-mcp/Cargo.toml
A crates/loom-mcp/src/…
AD crates/loom-facade/src/…
AM crates/loom-domain/src/…
AM crates/loom-facade/src/…
AM crates/loom-facade/tests/…
AM crates/loom-mcp/src/…
AM crates/loom-scaffold/src/…
AM docs/design/ADR-140-loom-v2-agent-drivable-grounding.md
D app/ontology-mcp/README.md
D app/ontology-mcp/index.js
D app/ontology-mcp/package-lock.json
D app/ontology-mcp/package.json
D app/ontology-mcp/test.js
M .gitignore
M Cargo.toml
M crates/loom-attest-proofgate/src/…
M crates/loom-domain/src/…
M crates/loom-facade/src/…
M crates/loom-facade/tests/…
M crates/loom-scaffold/benches/…
M crates/loom-scaffold/src/…
M crates/loom-vector-ruvector/src/…
M docs/design/DOC-REENGINEERING-PLAN.md
M docs/design/ONTOLOGY-LOOM-PIPELINE.md
M docs/design/PRD-025-ontology-loom-and-connector-platform.md
M docs/design/PRD-026-loom-consolidation.md
M docs/design/PRD-027-rust-loom-reengineering.md
M docs/design/RUST-ARCHITECTURE.md
M docs/design/ddd-ontology-loom-context.md
M docs/published-generation-reload.md
M scripts/reload-published-generation.py
M tests/test_reload_published_generation.py
MM Cargo.lock
MM README.md
MM crates/loom-domain/src/…
MM crates/loom-facade/Cargo.toml
MM crates/loom-facade/src/…
MM crates/loom-facade/tests/…
MM crates/loom-scaffold/src/…
MM docs/README.md
MM scripts/dream-build.sh
```

## nostr-rust-forum
```
?? .dream-standby
?? crates/nostr-bbs-core/examples/…
?? crates/nostr-bbs-core/src/…
?? crates/nostr-bbs-relay-worker/migrations/…
?? docs/adr/ADR-2013-ontology-governance-panel-promote-demote-expiry.md
?? docs/governance/
?? scripts/e2e-ontology-promotion.sh
M crates/nostr-bbs-core/src/…
M crates/nostr-bbs-relay-worker/src/…
M docs/adr/README.md
```

## visionGraph
```
?? docs/fence-census-2026-09-22.md
?? docs/migration-2026-09-22/
?? docs/source-repair-plan-2026-09-22.md
?? knowledge/.obsidian/community-plugins.json
?? knowledge/.obsidian/types.json
?? knowledge/bases/
?? ontology/
?? publishing-tools/WasmVOWL/modern/…
?? quartz/
?? scripts/
?? transcripts/test_weekly_ingest.py
?? transcripts/vault_validate_stub.py
?? vault.toml
?? working/.obsidian/community-plugins.json
?? working/.obsidian/templates.json
?? working/.obsidian/types.json
?? working/bases/
?? working/templates/
AM (variant).md"
AM Conference.md"
AM Page.md"
AM Prompt.md"
AM Standard.md"
AM Testing.md"
AM Ultra.md"
AM knowledge/pages/ETSI_Domain_Governance___Society.md
AM knowledge/pages/ETSI_Domain_Human_Interface___UX.md
AM knowledge/pages/ETSI_Domain_Infrastructure___Interop.md
AM knowledge/pages/TCP-IP.md
AM pages.md"
AM v6.md"
AM working/pages/misc/…
D Agentics.md"
D Conference.md"
D Page.md"
D Prompt.md"
D Standard.md"
D Testing.md"
D Ultra.md"
D knowledge/.obsidian/daily-notes.json
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
D knowledge/journals/<private page>.md
```

## knowledgeGraph
```
A archive/logseq-era-2026-09-22/README.md
M .gitignore
M README.md
R (AI-0068).md"
R (AR).md"
R (Artefact).md"
R (CBDC).md"
R (CDN).md"
R (DEX).md"
R (DID).md"
R (DLT).md"
R (DToS).md"
R (DeFi).md"
R (Extended).md"
R (HAL).md"
R (HIL).md"
R (IdP).md"
R (MR).md"
R (NFT).md"
R (OECD).md"
R (P2E).md"
R (PEC).md"
R (PIA).md"
R (PROV-O).md"
R (ROV).md"
R (SIA).md"
R (SSI).md"
R (SXP).md"
R (VC).md"
R (VP).md"
R (VR).md"
R (VSO).md"
R (XR).md"
R (ZKP).md"
R (ZTA).md"
R 0.md"
R 003.md"
R 007.md"
R 008.md"
R 010.md"
R 032.md"
R 1.0.md"
R 1.1.md"
R 1.3.md"
R 1.md"
R 101.md"
R 10218-1.md"
R 10218.md"
R 10816.md"
R 11179.md"
R 12100.md"
R 1270.md"
R 13482.md"
R 13849.md"
R 140-3.md"
R 14001.md"
R 14040.md"
R 14064.md"
R 14067.md"
R 1451.md"
R 14721.md"
R 14888.md"
R 15066.md"
R 16.md"
R 17.md"
R 17820.md"
R 18033.md"
R 18039.md"
R 186-5.md"
R 186.md"
R 1872.md"
R 1933.md"
R 1934.md"
R 2.0.md"
R 2.2.md"
R 2.md"
R 20022.md"
R 2017.md"
R 2018.md"
R 2021.md"
```

Note (22 December 2026): names of private pages were replaced with "<private page>" before publication.
