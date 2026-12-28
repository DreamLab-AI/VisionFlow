---
id: OM-06
title: Machine scope, the records emitter and the ingest plan/accept contract
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-003, ADR-OM-005, ADR-OM-008, ADR-2136, ADR-2137]
sources:
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/build/records.rs
  - ../ontomark/crates/ontomark-compile/src/build/redact.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/build/graph_tiers.rs
  - ../ontomark/crates/ontomark-compile/src/build/turtle.rs
  - ../ontomark/crates/ontomark-compile/tests/machine_scope.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-cli/src/embed.rs
  - ../ontomark/crates/ontomark-cli/tests/machine_scope_cli.rs
  - ../ontomark/crates/ontomark-wasm/src/engine.rs
  - ../ontomark/crates/ontomark-wasm/src/lib.rs
  - ../ontomark/crates/ontomark-ingest/src/lib.rs
  - ../ontomark/crates/ontomark-ingest/src/contract.rs
  - ../ontomark/crates/ontomark-ingest/src/accept.rs
  - ../ontomark/crates/ontomark-ingest/src/judge.rs
  - ../ontomark/crates/ontomark-ingest/src/error.rs
  - ../ontomark/crates/ontomark-ngg1/src/lib.rs
  - ../ontomark/docs/DEPRECATION.md
  - ../ontomark/docs/design/machine-bundle-brief.md
  - ../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md
  - ../loom/crates/loom-facade/src/mirror.rs
  - ../loom/crates/loom-vector-ruvector/src/artifact.rs
  - ../project/agentbox/docs/adr/ADR-2136-pin-the-shared-ontology-toolchain.md
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, loom: 355946dd2deacfdef21171d53eafd025887e447e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## OM-06.5 Open items carried by the machine scope and the ingest contract

> **Superseded** by ET-14.5 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TB
    subgraph NGG["NGG1 per-predicate collapse — KEEP"]
        N1["twelve relation keys all become EDGE_RELATION, and the dedup key merges two relations between one pair<br/>ontomark-compile/src/build/graph_tiers.rs:283, ontomark-compile/src/build/graph_tiers.rs:306-316"]
        N2["EDGE_RELATION is a published wire byte; per-relation edge types need an NGG2 format bump, a per-edge property IRI left undecided in ADR-OM-005<br/>ontomark-ngg1/src/lib.rs:142-144"]
        N3["the TTL keeps every relation, so only the explorer tiers lose the distinction<br/>ontomark-compile/src/build/turtle.rs:352-356"]
        N1 --> N2
        N1 -.- N3
    end
    subgraph LOOMR["Loom marker reader tolerance of scope — VERIFIED field by field"]
        L1["vault_build_generation reads named fields by key with Value::get: generated_at, commit, promoted_at, promoted_by, previous_generation, artifacts, class_count, content_digest, page_count, vocabulary_version, stale_after, and the optional built_by compiler identity, which is kept when present and never inferred when absent; scope is never read, so it is ignored<br/>loom-facade/src/mirror.rs:278-301"]
        L2["parse_marker_strict gates on id, dirty, commit, content_digest, class_count, page_count, vocabulary_version and artifacts; an unknown key is not a refusal<br/>loom-facade/src/mirror.rs:411-454"]
        L3["promote_vault_build reads id and artifacts and rewrites the marker as a Value, so scope survives the rewrite<br/>loom-vector-ruvector/src/artifact.rs:168-175, loom-vector-ruvector/src/artifact.rs:255-260"]
        L4["INVARIANT: C3 records that Loom tolerates the field, verified live 2026-10-12, and that a consumer cache keyed on ontology_digest must also key on scope<br/>sovereign-corpus-contracts.md:148-152"]
        L1 --> L2 --> L3 --> L4
    end
    subgraph ABP6["AB-P6 — DECIDED: the --scope machine flag on build; ADR-2136 now says so"]
        A1["ontomark names the producer as build --scope machine, with --vault all the public publish's value<br/>DEPRECATION.md:468"]
        A2["agentbox ADR-2136 names AB-P6 as the same released-CLI build --scope machine, no separate verb<br/>ADR-2136-pin-the-shared-ontology-toolchain.md:106"]
        A3["the only verb split ADR-2136 states is elsewhere: the released ontomark CLI versus a thin AGPL adapter for propose, apply and panel publish<br/>ADR-2136-pin-the-shared-ontology-toolchain.md:102"]
        A4["DECIDED 2026-10-12 (owner, via ADR-OM-005 decision 4): AB-P6 is `build --scope machine`, no separate verb<br/>ontomark-cli/src/main.rs:215-216"]
        A5["DRIFT: the DEPRECATION input-set bullet still names `ontomark build --vault all --private-machine-bundle` (name provisional), a flag that does not exist<br/>DEPRECATION.md:470"]
        A1 --> A4
        A2 --> A4
        A3 -.-> A4
        A5 -.->|DOC-DRIFT| A4
    end
```
- DIVERGENCE: the phrase "AB-P6 verb split" appears in no document at these revisions; the entry records what the sources do say: the scope flag (`DEPRECATION.md:468`), ADR-2136's matching `build --scope machine` wording (`ADR-2136-pin-the-shared-ontology-toolchain.md:106`) and the CLI-versus-adapter verb division (`ADR-2136-pin-the-shared-ontology-toolchain.md:102`).
- STATUS (ADR-2136, 2026-10-30): the record is `proposed` / `partial` / `inactive` (`ADR-2136-pin-the-shared-ontology-toolchain.md:5-7`). Its close-out found the released `ontomark` 0.6.0 baked into the running image beside `vault`, but not Decision 1's repin of the `vault` source, so the `build --scope machine` wording above is still a decision and not an implemented repin (`ADR-2136-pin-the-shared-ontology-toolchain.md:119-124`). Later records in the same ADR pin Ontomark 0.9.0 for the release binary and the Jev source build and record the rebuilt image passing `ontomark --version` after activation, while leaving the three status axes unchanged and stating that this is adoption of the pinned CLI, not the broader migration (`ADR-2136-pin-the-shared-ontology-toolchain.md:135-149`).
- INVARIANT: of the three rows, AB-P6 is decided (the scope flag) and the Loom tolerance is verified (C3 corrected at VisionFlow HEAD); only the NGG1 collapse stays open, pending a format bump.
- NOTE: the Agentbox citations in this topic (ADR-2136) are frozen at the Agentbox stamp: Agentbox is retired and private, and Stratum is now the agent runtime. They are not re-read here, and the ADR text may have moved on in its own repository.
- **Drift:** ADR-OM-005 is titled "one producer" and records `implementation_status: none` (`ADR-OM-005-estate-alignment-one-producer-explicit-projections.md:5-7`), but the producer side is built in ontomark and the estate still has two producers of the shared context files. Ontomark writes `ns/v2.jsonld` as the closed v2 context and `context/v3.jsonld` as v2 plus `reviewBinding` (`ontomark-compile/src/build/mod.rs:1020`, `ontomark-compile/src/build/mod.rs:1023-1024`). VisionClaw `crates/vault/src/build/mod.rs` still writes `ns/v2.jsonld` from the v1 context bytes and its own v3 (lines 442 and 452-453 at VisionClaw a33927b16, not a source of this topic), so the two producers serve different bytes under one URL.


**Open (host persistence and index recovery, audited 2026-10-31):** OM-06.4 establishes an engine preview and a separate index update, not an atomic file-write/index transaction. The Obsidian host compares the complete base text, rather than rehashing the file, and a later index failure can reject after persistence. See the [plugin boundary review](../../estate-review/2026-10-31-obsidian-boundaries.md). The 2026-11-02 restamp re-read the engine ownership statement at 4b9d15d (`ontomark-wasm/src/engine.rs:14-15`); the host side is outside this topic's pins.
