---
id: ES-91
title: Tooling, data products and execution boundaries across supporting packages
area: estate
governing: []
adrs: []
sources:
  - ../THG-world-record-attempt/src/vfx_pipeline/pipeline.py
  - ../codescape/crates/codescape-hook/src/lib.rs
  - ../codescape/crates/codescape-hook/src/main.rs
  - ../dream-machine/packages/ledger/src/index.ts
  - ../dream-machine/packages/memory/src/index.ts
  - ../dream-machine/packages/schedule/src/index.ts
  - ../dream-machine/packages/witness/src/index.ts
  - ../dreamlab-ai-website/marketing/clickthrough-residential/build.mjs
  - ../dreamlab-ai-website/public/spa-redirect.js
  - ../loom/bench/kramabench-ontology-arms/analysis/analyse2.py
  - ../loom/tools/grounded-task/src/main.rs
  - ../loom/tools/routing-eval/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-agent-signer/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bulk-import/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-emoji-gen/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-jev/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-fetcher/src/main.rs
  - ../nostr-rust-forum/crates/nostr-bbs-sealed-original/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-build/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-sidestr-admin/src/lib.rs
  - ../ontomark/conformance/parity.sh
  - ../ontomark/crates/ontomark-ingest-bench/src/lib.rs
  - ../ontomark/profiles/estate/src/lib.rs
  - ../ontomark/scripts/build-plugin-engine.mjs
  - ../project/crates/hooke-memory/src/lib.rs
  - ../project/crates/oxigraph/src/lib.rs
  - ../project/crates/relational-field/src/lib.rs
  - ../project/crates/visionclaw-backup/src/lib.rs
  - ../project/crates/visionclaw-integration-tests/src/lib.rs
  - ../project/crates/visionclaw-memory-cloud/src/lib.rs
  - ../project/loom/app/ontology-mcp/index.js
  - ../project/sdk/visionflow-contracts/bindings/AgentActionEnvelope.ts
  - ../prose-sanitiser/crates/uk/src/lib.rs
  - ../prose-sanitiser/crates/unicode/src/lib.rs
  - ../sealmap/bench/e0/src/main.rs
  - ../sidestr-rs/sidestr-header/src/lib.rs
  - ../sidestr-rs/sidestr-nostr/src/lib.rs
  - ../sidestr-rs/sidestr-round/src/lib.rs
  - ../sidestr-rs/sidestr-wallet/src/lib.rs
  - ../visionGraph/planning/space-science-and-geo-sensing/research/audit-eo-staged.py
  - ../visionGraph/static/contact/nostr-contact.js
  - ../visionGraph/transcripts/apply_enrichment.py
  - ../visioncraft/tools/skill-eval/run_eval.py
  - ../visiontouch-rs/apps/workspace-viewer/geometry.mjs
  - ../visiontouch-rs/tools/audio-analysis/test_motor_audio.py
verified_commit: {visioncraft: 515da140833cdf04cd913b42ee5a16bc544346c9, sealmap: 815fe0133b731b7ff77b2340fc797f3710ecdb2f, visiongraph: cbb486f97fb1215db36dd3339651a61c97a5ab6e, dreamlab-ai-website: 2ddf2e7598da3d07675cb5fbed74c4c92453e4ba, codescape: 9c4881087cc5d1cedc519ce9b43c02235f9fce94, dream-machine: b77093e564ef689923fb523b0e0b18d2bb4a21a4, loom: a5413c1ea342e051be0390e23993b95fd117c1b4, nostr-rust-forum: 3edb99551e66458f3f299dad9d03cf5571e1c661, ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, prose-sanitiser: b70fc4f5cb64cbc2dd0121ab09bed3fdd3270635, sidestr-rs: a11ebaa67323e35cb2e32f40fc98707952f1bda6, thg-world-record-attempt: 9647b5e92c8fc386b8238688319df07dee4c1da6, visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201, visiontouch-rs: de27e9a43a6728326ba6f06395fdb1eb3e079c14}
---

## ES-91.1 Forum tools and sidechain boundaries

```mermaid
flowchart TB
    subgraph Build["Build and import"]
        Config["Validate forum TOML"] -->|valid| Env["Emit JSON or merge into<br/>browser environment"]
        Config -->|invalid| Halt["Exit 1 with empty<br/>standard output"]
        Zone["Check deployed zone<br/>JSON"] -->|read or validation failure| Refuse["Exit 1 for validation,<br/>2 for input errors"]
        Import["Offline chat archive → forum deployment<br/>../nostr-rust-forum/crates/nostr-bbs-bulk-import/src/lib.rs:1-9"]
        Index["Harvest encrypted zone posts → sealed search index<br/>../nostr-rust-forum/crates/nostr-bbs-search-build/src/lib.rs:1-9"]
        Emoji["Emojibase → on-demand catalogue outside client WASM<br/>../nostr-rust-forum/crates/nostr-bbs-emoji-gen/src/lib.rs:1-9"]
    end
    subgraph Service["Service boundaries"]
        Signer --> Pending["Persist pending request<br/>for owner review"]
        Pending --> Check["Compare owner approval<br/>with the event ID<br/>recomputed from stored<br/>request"]
        Check -->|match| Signed["Sign the approved event"]
        Draft["Agent draft"] --> Signer["NIP-46 process keeps key and applies signing policy<br/>../nostr-rust-forum/crates/nostr-bbs-agent-signer/src/lib.rs:1-9"]
        Worker["Forum Workers"] --> Jev["Opt-in semantic choices over System One<br/>../nostr-rust-forum/crates/nostr-bbs-jev/src/lib.rs:1-9"]
        Worker --> Preview["Isolated link preview fetcher<br/>../nostr-rust-forum/crates/nostr-bbs-preview-fetcher/src/main.rs:1-9"]
        Envelope["Zone envelope preserves a complete signed original<br/>../nostr-rust-forum/crates/nostr-bbs-sealed-original/src/lib.rs:1-9"]
    end
    subgraph Native["Native forum launchers"]
        Citizen["Poker citizen starts a single-thread runtime"] -->|startup or run error| Fail["Print diagnostic and exit 1"]
        Migrate["Encrypted zone history migration"] --> Delegate["Return migration CLI status"]
    end
    Build ~~~ Service ~~~ Native
    subgraph Chain["Sidechain<br/>responsibilities"]
        Admin["Operator wallet for pinned kit chains<br/>../nostr-rust-forum/crates/nostr-bbs-sidestr-admin/src/lib.rs:1-9"] -.-> Wallet["Coin selection, spends and peg-out burns<br/>../sidestr-rs/sidestr-wallet/src/lib.rs:1-9"]
        Round["Threshold co-signing round for peg-outs<br/>../sidestr-rs/sidestr-round/src/lib.rs:1-9"] --> Relay["Nostr event transport and relay trust rules<br/>../sidestr-rs/sidestr-nostr/src/lib.rs:1-9"]
        Header["Interpret parent headers by family<br/>../sidestr-rs/sidestr-header/src/lib.rs:1-9"]
    end
```

[Native launcher contracts](../../estate-review/2026-12-28-core-reverse-coverage.md#entry-point-review) · [Browser settings](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/crates/nostr-bbs-config/src/bin/forum-env.rs#L1-L38) · [Forum validation](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/crates/nostr-bbs-config/src/bin/validate-forum-config.rs#L1-L18) · [Channel pins](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/crates/nostr-bbs-config/src/bin/validate-zone-config.rs#L10-L39)

[Owner approval records](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/crates/nostr-bbs-agent-signer/src/approvals.rs#L1-L9)


## ES-91.2 Runtime storage, models and observable outputs

```mermaid
flowchart TB
    subgraph Memory["Distinct inputs and<br/>outputs"]
        Triples["Collection triples"] --> Slots["Latent memory slots for a frozen model<br/>../project/crates/hooke-memory/src/lib.rs:1-9"]
        Sample["RuVector memory_entries"] --> Cloud["Sample projection to 3D and neighbour queries<br/>../project/crates/visionclaw-memory-cloud/src/lib.rs:1-9"]
        Typed["Relation types"] --> Eval["Learned layout forces with evaluation harness<br/>../project/crates/relational-field/src/lib.rs:1-9"]
    end
    subgraph Persist["Recovery and external<br/>checks"]
        Store --> Refit["Temporal rewrite<br/>defaults to dry run"]
        Refit -->|apply requires expected version and closure counts| Change["Rewrite provenance from<br/>v2 to v3"]
        Store -->|live lock| Checkpoint["Use a checkpoint for<br/>backup and enforce age<br/>limit"]
        Checkpoint --> Backup
        Store["Oxigraph store<br/>../project/crates/oxigraph/src/lib.rs:1-9"] --> Backup["Named graphs in N-Quads plus SQLite snapshots<br/>../project/crates/visionclaw-backup/src/lib.rs:1-9"]
        Probe["Network probes require a running VisionClaw server<br/>../project/crates/visionclaw-integration-tests/src/lib.rs:1-9"]
    end
    Persist ~~~ Clients
    subgraph Clients["Client boundaries"]
        Root{"Codescape page has a<br/>root element?"}
        Root -->|yes| Session["Create one session<br/>outside React and mount<br/>App"]
        Root -->|no| Missing["Throw before opening a<br/>session"]
        Graph["WasmVOWL registers<br/>isolation worker and<br/>starts search"] --> Router["Mount router with query<br/>cache"]
        Graph -->|search init fails| Log["Log error while UI<br/>mounts"]
        Action["Generated typed agent action envelope<br/>../project/sdk/visionflow-contracts/bindings/AgentActionEnvelope.ts:1-9"]
        Hook["Codescape agent hook allowlists fields for network display<br/>../codescape/crates/codescape-hook/src/lib.rs:1-9"]
        Input["Timestamp event and drain stdin, buffering at most 32 MiB<br/>../codescape/crates/codescape-hook/src/main.rs:36-47"] --> Hook
        Hook --> Send["Send one activity POST to configured TCP or Unix target, without redirects<br/>../codescape/crates/codescape-hook/src/main.rs:64-98"]
        Send --> Exit["Exit 0 on finish, panic or 900 ms deadline<br/>../codescape/crates/codescape-hook/src/main.rs:17-34"]
        Arm["Workspace viewer uses reference arm geometry, not calibration<br/>../visiontouch-rs/apps/workspace-viewer/geometry.mjs:1-9"]
        Image["Screenshot or GLB"] --> Film["Model import, video tracking and compositing<br/>../THG-world-record-attempt/src/vfx_pipeline/pipeline.py:1-9"]
    end
```

[Codescape startup](https://github.com/DreamLab-AI/codescape/blob/9c4881087cc5d1cedc519ce9b43c02235f9fce94/client/src/main.tsx#L1-L15) · [WasmVOWL startup](https://github.com/DreamLab-AI/visionGraph/blob/dc2d5690e6a600a6416fff4a5c37530df299ef89/publishing-tools/WasmVOWL/modern/src/main.tsx#L10-L34)

[Temporal migration](https://github.com/DreamLab-AI/VisionClaw/blob/4399b3b51149ce88a818fc28f31d035b7637585e/crates/visionclaw-adapters/src/bin/temporal-refit.rs#L1-L23) · [Backup inputs](https://github.com/DreamLab-AI/VisionClaw/blob/4399b3b51149ce88a818fc28f31d035b7637585e/crates/visionclaw-backup/src/main.rs#L16-L61)

## ES-91.3 Scheduled work, text policy and evaluation

```mermaid
flowchart TB
    subgraph Night["Dream Machine"]
        Schedule["Compiled prompt → schedule body for manual submission<br/>../dream-machine/packages/schedule/src/index.ts:1-9"] --> Nightly["Nightly run"]
        Nightly --> Ledger["Append one durable row to LEDGER.md<br/>../dream-machine/packages/ledger/src/index.ts:1-9"]
        Nightly --> Witness["Bind report bytes to the source commit<br/>../dream-machine/packages/witness/src/index.ts:1-9"]
        Earlier["Earlier nights"] --> Recall["Optional semantic recall<br/>../dream-machine/packages/memory/src/index.ts:1-9"]
    end
    subgraph Language["Text and extraction"]
        Unicode["Invisible characters and homoglyphs<br/>../prose-sanitiser/crates/unicode/src/lib.rs:1-9"]
        UK["Sense-aware British spelling<br/>../prose-sanitiser/crates/uk/src/lib.rs:1-9"]
        Rules["Estate profile as versioned rules<br/>../ontomark/profiles/estate/src/lib.rs:1-9"]
        Cases["Labelled note extraction benchmark<br/>../ontomark/crates/ontomark-ingest-bench/src/lib.rs:1-9"]
    end
    subgraph Evaluation["Offline measurement"]
        Routing["Labelled routing cases → backend evaluation<br/>../loom/tools/routing-eval/src/lib.rs:1-9"]
        Task["Local Loom generation → deterministic analytical tasks<br/>../loom/tools/grounded-task/src/main.rs:1-9"]
    end
```

## ES-91.4 What the tools build and what the checks establish

```mermaid
flowchart LR
    Release["Ontomark release builds CLI and plugin engine assets"]
    Release --> Sums["Attach SHA-256 checksums beside release assets"]
    Proof["VisionGraph workflow verifies Lean archive checksum"]
    Proof --> BuildProof["Build AxiomAudit and oo-cert"]
    subgraph Publishing["Publication and local tooling"]
        Flyer["Residential campaign build<br/>../dreamlab-ai-website/marketing/clickthrough-residential/build.mjs:1-9"] --> QR["QR artwork and A4 flyer"]
        Error["404 page stores requested path"] --> Restore["Restore SPA deep link from session storage<br/>../dreamlab-ai-website/public/spa-redirect.js:1-8"]
        Contact["Website Nostr client"] --> Embed["Vendored contact embed<br/>../visionGraph/static/contact/nostr-contact.js:1-5"]
        Transcript["Transcript enrichment"] --> Tables["Add Sources Mentioned tables to Markdown<br/>../visionGraph/transcripts/apply_enrichment.py:1-7"]
        Ontology["Local ontology"] --> MCP["Standalone stdio MCP server<br/>../project/loom/app/ontology-mcp/index.js:1-9"]
    end
    subgraph Checks["Evidence produced by each check"]
        Rollup["Browser and physics worker module IDs"] --> Notices["Resolve licences and notices or fail the build"]
        Ingest["Score labelled ingestion cases"] -->|model selected without endpoint| Usage["Usage error, exit 2"]
        Ingest -->|oracle or configured model| Scores["JSON score report"]
        Asset["Splat manifest and source"] --> Variants["Build SPZ variants on GPU host"]
        Variants --> Admit["Admit to cache and verify against manifest"]
        WASM["Release WASM → web worker and Node test bindings<br/>../ontomark/scripts/build-plugin-engine.mjs:1-7"]
        Golden["Golden capture vs current engine output<br/>../ontomark/conformance/parity.sh:1-9"]
        Bench["KramaBench · compare arms with paired bootstrap within lake<br/>../loom/bench/kramabench-ontology-arms/analysis/analyse2.py:1-6"]
        E0["Replay pinned history → count stale diagram topics per commit<br/>../sealmap/bench/e0/src/main.rs:1-8"]
        Skill["Frozen skill comparison → aggregate results only<br/>../visioncraft/tools/skill-eval/run_eval.py:1-8"]
        EO["Research pages → current and staged YAML review<br/>../visionGraph/planning/space-science-and-geo-sensing/research/audit-eo-staged.py:1-5"]
        Motor["Synthetic audio → acoustic feature checks only<br/>../visiontouch-rs/tools/audio-analysis/test_motor_audio.py:1-6"]
    end
```

[Attribution](https://github.com/DreamLab-AI/visionGraph/blob/dc2d5690e6a600a6416fff4a5c37530df299ef89/publishing-tools/WasmVOWL/modern/tools/runtime-notices/src/main.rs#L1-L6) · [Ingestion benchmark](https://github.com/DreamLab-AI/ontomark/blob/8389f7ede1f68be57aa7fa8f58b4a43cfad785c3/crates/ontomark-ingest-bench/src/main.rs#L27-L58) · [Splat admission](https://github.com/DreamLab-AI/VisionClaw/blob/4399b3b51149ce88a818fc28f31d035b7637585e/crates/visionclaw-splat/src/bin/splat_admit.rs#L1-L19)

[Release workflow](https://github.com/DreamLab-AI/ontomark/blob/8389f7ede1f68be57aa7fa8f58b4a43cfad785c3/.github/workflows/release.yml#L47-L64) · [Lean build](https://github.com/DreamLab-AI/visionGraph/blob/dc2d5690e6a600a6416fff4a5c37530df299ef89/.github/workflows/proofs.yml#L30-L38)

## ES-91.5 Stratum workspace commands and their execution boundaries

```mermaid
flowchart TB
    Member["Member chooses a workspace tool"] --> Local["Local analysis, planning and conversion"]
    Local -->|validate selected inputs| File["Return a report, model or evidence file"]
    Local -->|invalid input| Stop["Return diagnostic to caller"]
    Member --> Run["Candidate execution, diagram dispatch or private chain"]
    Run --> Review{"Reviewed action or handoff still matches?"}
    Review -->|yes| Action["Run the selected step or approved batch"]
    Review -->|stale| Stop
    Member --> Sandbox["Simulation and model rendering"]
    Sandbox --> Spice["Run netlist in sandbox"]
    Sandbox --> Shape["Write image only on matching geometry"]
    Member --> Tools["URL context, ImageMagick, Reddit and web summary"]
    Tools --> Stdio["Serve MCP over stdio and wait for completion"]
    Stdio -->|startup or service error| Stop
    Member --> Archive["Transcript archive delegates collection to its own command"]
    Skills["Operator reviews skill dependencies"] --> Build["Build content-addressed store"]
    Build --> Check["Check workspace capabilities and serve discoverable skills"]
    Skills -->|member store full on add| Full["Exit 3"]
```

The [entry point review](../../estate-review/2026-12-28-core-reverse-coverage.md#entry-point-review) links each command to its pinned source and records its inputs, outputs and refusal conditions.
