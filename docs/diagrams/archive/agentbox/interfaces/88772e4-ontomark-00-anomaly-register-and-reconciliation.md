---
id: OM-00
title: Anomaly register — duplicated rules, ranked faults, outcomes at 07f4c1c, canonical run()
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-013, ADR-2024, ADR-2137]
sources:
  - ../ontomark/crates/ontomark-compile/src/input/page.rs
  - ../ontomark/crates/ontomark-compile/src/input/okf.rs
  - ../ontomark/crates/ontomark-ingest/src/certification.rs
  - ../ontomark/crates/ontomark-compile/src/input/frontmatter.rs
  - ../ontomark/crates/ontomark-compile/src/input/slug.rs
  - ../ontomark/crates/ontomark-compile/src/input/secrets.rs
  - ../ontomark/crates/ontomark-compile/src/input/consistency.rs
  - ../ontomark/crates/ontomark-compile/src/input/promotion.rs
  - ../ontomark/crates/ontomark-compile/src/ir/model.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/ir/closure.rs
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/okf.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/build/redact.rs
  - ../ontomark/crates/ontomark-compile/src/build/turtle.rs
  - ../ontomark/crates/ontomark-compile/src/build/indexes.rs
  - ../ontomark/crates/ontomark-compile/src/build/page_api.rs
  - ../ontomark/crates/ontomark-compile/src/build/webvowl.rs
  - ../ontomark/crates/ontomark-compile/src/build/graph_tiers.rs
  - ../ontomark/crates/ontomark-compile/src/check/validate.rs
  - ../ontomark/crates/ontomark-compile/src/check/gate.rs
  - ../ontomark/crates/ontomark-compile/src/check/conflicts.rs
  - ../ontomark/crates/ontomark-compile/src/shacl.rs
  - ../ontomark/crates/ontomark-compile/src/reason.rs
  - ../ontomark/crates/ontomark-compile/src/migrate/compile.rs
  - ../ontomark/crates/ontomark-model/src/profile.rs
  - ../ontomark/crates/ontomark-model/src/mint.rs
  - ../ontomark/crates/ontomark-model/tests/adr2015.rs
  - ../ontomark/crates/ontomark-wasm/src/profile.rs
  - ../ontomark/crates/ontomark-ngg1/src/lib.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-cli/src/migrate_cmd.rs
  - ../ontomark/crates/ontomark-compile/src/build/records.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/write/create.rs
  - ../ontomark/crates/ontomark-compile/src/write/apply.rs
  - ../ontomark/crates/ontomark-compile/tests/register_sev1.rs
  - ../ontomark/crates/ontomark-compile/tests/register_sev2.rs
  - ../ontomark/crates/ontomark-compile/tests/register_sev3.rs
  - ../ontomark/crates/ontomark-cli/tests/register_sev1_cli.rs
  - ../ontomark/crates/ontomark-cli/tests/register_sev2_cli.rs
  - ../ontomark/crates/ontomark-cli/tests/conformance.rs
  - ../ontomark/crates/ontomark-cli/src/embed.rs
  - ../ontomark/docs/HANDOFF.md
  - ../ontomark/docs/DEPRECATION.md
  - ../ontomark/docs/adr/ADR-OM-013-content-bound-review-and-build-provenance.md
  - ../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md
  - ../ontomark/conformance/evidence/standards.md
  - ../project/crates/vault/src/main.rs
  - ../project/crates/vault/src/projection.rs
  - ../project/crates/vault/src/build/publish.rs
  - ../project/crates/vault/src/build/mod.rs
  - ../project/crates/vault/src/build/graph_tiers.rs
  - ../project/crates/vault/src/gate.rs
  - ../project/crates/vault/src/conflicts.rs
  - ../project/crates/vault-core/src/frontmatter.rs
  - ../project/crates/vault-core/src/page.rs
  - ../project/scripts/ontology/build-local-release.sh
  - ../project/agentbox/docs/adr/ADR-2136-pin-the-shared-ontology-toolchain.md
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, visionflow: fdeab5dc36a859b3b881d7d587af067c88795217, agentbox: 3a2c59764028e1fd8475abfda61bb3bcefab46d5}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 3a2c597) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## OM-00.5 Open items carried out of the register

> **Superseded** by ET-14.2 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TB
    PH3["Phase 3: 19 red reproduction tests, commit 93c78a8<br/>register_sev1/2/3.rs and register_sev1_cli/2_cli.rs; two passing controls"]
    PH4["Phase 4: one fix commit 8d654d1; the amendments cd93750 and the machine scope cd2ff4b, ee9e04a followed"]
    PH3 --> PH4
    OPEN1["OPEN S3.1: per-predicate NGG1 collapse. KEEP at v1 because EDGE_RELATION is a published wire byte; closing it is an NGG2 format bump, a per-edge property IRI left undecided in ADR-OM-005<br/>ontomark-compile/src/build/graph_tiers.rs:313-315, ontomark-ngg1/src/lib.rs:144"]
    OPEN2["OPEN S3.4: the compat projection. KEEP, the explicit parity flag, default builds take the redacted path<br/>ontomark-compile/src/build/mod.rs:794-805"]
    OPEN3["OPEN ADR D-name: ADR-OM-005 decision 4 named the private mode --vault all; resolved by a separate flag, build --scope machine, see OM-06.1<br/>ontomark-cli/src/main.rs:215-233"]
    OPEN4["AB-P6 wording: the pod-resource pack is produced from build --scope machine, and agentbox ADR-2136 now says so; only the provisional DEPRECATION input-set recipe still names a flag that does not exist<br/>DEPRECATION.md:468, ADR-2136-pin-the-shared-ontology-toolchain.md:106, DEPRECATION.md:470, see OM-06.5"]
    PH4 --> OPEN1 & OPEN2 & OPEN3 & OPEN4
    PAR["Parity: estate-small golden retains its legacy bytes; the two generation markers compare structurally, and only the named ADR-2024 additions are admitted (built_by, api/v3, context v3, review_binding, generated and verified attestations)<br/>ontomark-cli/tests/conformance.rs:228, ontomark-cli/tests/conformance.rs:275"]
    PH4 --> PAR
```
- INVARIANT: every register row is closed or carries a KEEP with its pinning test; the rows still open are S3.1 and S3.4; the AB-P6 wording is settled in ADR-2136 and survives only as the stale DEPRECATION recipe.
- **Open (ADR-OM-005 reconciliation, 2026-11-02, after this register closed):** the record now names acceptance gaps outside the S-rows: the single-page amendment path did not compare old and new resource IRIs, and grouped-proposal compatibility and digest checks belong to the governance consumers (`../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md:27`). Its 2026-11-03 repair entry closes the first: `prepare` now refuses an amendment whose parsed resource IRI differs from the page's original identity with `IRI_MISMATCH` (`../ontomark/crates/ontomark-compile/src/write/apply.rs:309-316`, regression `../ontomark/crates/ontomark-compile/src/write/apply.rs:642`), and says grouped signing, admission and digest checks remain consumer contracts not implemented by this guard (`{ADR}:21`). So the register's "still open are S3.1 and S3.4" holds for its own rows only.
