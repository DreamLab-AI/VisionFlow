---
id: VG-04
title: Downstream publication, pod loading and distinct generation identities
area: visiongraph
governing:
  - ../visionGraph/docs/PUBLICATION-contract.md
adrs: [ADR-VG-002, visionclaw:ADR-2106]
sources:
  - ../visionGraph/docs/PUBLICATION-contract.md
  - ../visionGraph/.github/workflows/publish.yml
  - ../project/.github/workflows/ontology-publish.yml
  - ../project/scripts/ontology/pack-pod-resources.py
  - ../project/scripts/ontology/build-local-release.sh
  - ../project/docker-compose.unified.yml
  - ../project/src/services/ontology_pull.rs
  - ../project/src/services/ontology_generation.rs
  - ../project/src/main.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../project/crates/vault/src/build/mod.rs
verified_commit: {visiongraph: cbb486f97fb1215db36dd3339651a61c97a5ab6e, visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201, ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55}
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

Distinguish the configured pod-release workflow from its server-side loader and the separate Markdown/Loom consumers in KG-06; the [identity review](../../estate-review/2026-11-01-visiongraph-publication-and-identity.md) reproduces a source-refresh failure in the pod loader. The agentbox side of the local release route is frozen at the stamp it was last verified at; Stratum is now the agent runtime, and this topic does not re-verify the agentbox build host.

## For the business

Publishing the website and delivering a refresh request do not establish that the pod has activated the same corpus; source identity, built bytes and loaded generation need separate evidence.

## VG-04.3 Source, bundle, deployment and loaded identity differ

```mermaid
flowchart TB
    SOURCE["Authored source revision"]
    SITE["Site compiler marker<br/>source commit, content and ontology digests<br/>output hashes, scope, vocabulary version<br/>and compiler identity (built_by, absent in legacy bundles)"]
    PUBLIC["Distribution commit and served site bytes<br/>post-build transformations require their own receipt"]
    POD["Pod index records sourceSha separately<br/>buildSha comes from GITHUB_SHA: the workflow commit,<br/>or the local identity of source, vault version and binary hash"]
    CHECK["Puller compares stored buildSha and sourceSha<br/>and requires an existing atomic generation"]
    SKIP["DEBT: RESOLVED at visionclaw 46edc196 — a same build SHA with a new source SHA<br/>no longer skips, both must match before the checksum manifest is skipped"]
    ACTIVATE["Changed build SHA: verify five files<br/>publish an immutable local generation"]
    SOURCE --> SITE --> PUBLIC
    SOURCE --> POD --> CHECK
    CHECK -->|"same build and source"| SKIP
    CHECK -->|"different build or source"| ACTIVATE
    %% Source: docs/PUBLICATION-contract.md:14
    %% Source: crates/ontomark-compile/src/build/generation.rs:92
    %% Source: crates/ontomark-compile/src/build/generation.rs:95
    %% Source: visionGraph/.github/workflows/publish.yml:522
    %% Source: scripts/ontology/pack-pod-resources.py:116
    %% Source: scripts/ontology/build-local-release.sh:84
    %% Source: src/services/ontology_pull.rs:250
    %% Source: src/services/ontology_pull.rs:368-370
    %% Source: src/services/ontology_pull.rs:869
    %% Source: src/services/ontology_pull.rs:377
    %% Source: src/services/ontology_pull.rs:395-396
    %% Source: src/services/ontology_pull.rs:435
    %% Source: src/services/ontology_generation.rs:147
```

**What it shows:** the source and build axes are both recorded and the puller compares both; a manifest with the same build SHA but a different source SHA is not treated as current (`pack-pod-resources.py:117`, `ontology_pull.rs:368-370`, test `ontology_pull.rs:869`). **Why it is this way:** the shortcut now skips a download only when build and source SHAs both match, so an unchanged consumer-code commit no longer hides new corpus bytes; generation publication and this freshness decision remain separate mechanisms (`ontology_pull.rs:368-370`, `ontology_pull.rs:435`).
