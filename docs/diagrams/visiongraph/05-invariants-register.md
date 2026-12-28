---
id: VG-05
title: Publication policies and the still-proposed generation acceptance contract
area: visiongraph
governing:
  - ../visionGraph/docs/PUBLICATION-contract.md
adrs: [ADR-VG-001, ADR-VG-002]
sources:
  - ../project/crates/visionclaw-domain/src/vault/mod.rs
  - ../visionGraph/docs/PUBLICATION-contract.md
  - ../visionGraph/docs/adr/ADR-VG-001-publication-policy-boundaries.md
  - ../visionGraph/docs/adr/ADR-VG-002-generation-and-consumer-identity.md
  - ../visionGraph/.github/workflows/publish.yml
  - ../ontomark/crates/ontomark-compile/src/input/page.rs
  - ../ontomark/crates/ontomark-compile/src/check/v3/state.rs
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
verified_commit: {visiongraph: 29d6a86dcda466977aeeb3d4faefaeba5f387c0a, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55}
---

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

**28 Dec 2026 · [visiongraph](https://github.com/DreamLab-AI/visionGraph/compare/29d6a86dcda466977aeeb3d4faefaeba5f387c0a...cbb486f97fb1)** The publish workflow selects Ontomark 0.17.2. The earlier 0.16 pin records the previous build.<br/>Keep current consumer policies, compiler evidence and historical acceptance requirements distinct; the [section-by-section ADR assessment](../../estate-review/2026-11-01-visiongraph-publication-and-identity.md) records what these mechanisms do and what remains unproved.

## For the business

A public website, a local graph and a pod can intentionally contain different views, but users need clear policy and freshness information rather than one success label for all of them.

## VG-05.2 Proposed acceptance requirements remain open

```mermaid
flowchart TB
    P1["ADR-VG-001<br/>explicit included, excluded or invalid dispositions<br/>typed flags and intentional consumer policies"]
    P2["Visibility fixtures across every export<br/>private ancestry, namespaces, held paths<br/>conflicting flags and duplicate identity"]
    G1["ADR-VG-002<br/>source, corpus, compiler, explorer<br/>dependency and policy identity plus output hashes"]
    G2["Deletion and equal-count replacement<br/>namespace moves, interrupted activation, rollback<br/>independent browser and consumer acceptance"]
    STATUS["Both proposed, partial, inactive<br/>not a deployment certification"]
    P1 --> P2 --> STATUS
    G1 --> G2 --> STATUS
    %% Source: docs/adr/ADR-VG-001-publication-policy-boundaries.md:5
    %% Source: docs/adr/ADR-VG-001-publication-policy-boundaries.md:32
    %% Source: docs/adr/ADR-VG-001-publication-policy-boundaries.md:36
    %% Source: docs/adr/ADR-VG-002-generation-and-consumer-identity.md:49
    %% Source: docs/adr/ADR-VG-002-generation-and-consumer-identity.md:53
```

**What it shows:** the proposed end-to-end acceptance boundary, not the status of whether the existing site is online (`ADR-VG-001-publication-policy-boundaries.md:36`).
**Why it is this way:** the records explicitly preserve incomplete consumer acceptance despite component implementation and historical fixes (`ADR-VG-002-generation-and-consumer-identity.md:53`).

## VG-05.4 Historical failures, repairs and successor boundaries

```mermaid
flowchart TB
    OLD["September synthetic probes<br/>old Python flag and private-ancestor defects"]
    FIX["September execution qualification<br/>projection before inference and rollback repairs"]
    RETIRE["October historical banner<br/>Python retired, notes now current Obsidian pages"]
    NOW["Current workflow invokes released ontomark<br/>old findings require successor-specific evidence"]
    KEEP["Keep broader acceptance obligations open<br/>historical repair is not live consumer acceptance"]
    OLD --> FIX --> RETIRE --> NOW --> KEEP
    %% Source: docs/adr/ADR-VG-002-generation-and-consumer-identity.md:63
    %% Source: docs/adr/ADR-VG-002-generation-and-consumer-identity.md:71
    %% Source: docs/PUBLICATION-contract.md:3
    %% Source: docs/PUBLICATION-contract.md:8
    %% Source: .github/workflows/publish.yml:61
    %% Source: docs/adr/ADR-VG-001-publication-policy-boundaries.md:36
```

**What it shows:** dated succession instead of presenting retired-parser counterexamples as current behaviour; the historical banner's reference to vault also lags the workflow's ontomark pin (`PUBLICATION-contract.md:3`, `publish.yml:61`).
**Why it is this way:** generation identity cannot certify privacy, and implementation changes do not automatically close the proposed acceptance contract (`ADR-VG-002-generation-and-consumer-identity.md:65`, `ADR-VG-001-publication-policy-boundaries.md:36`).
