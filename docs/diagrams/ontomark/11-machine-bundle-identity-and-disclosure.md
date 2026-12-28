---
id: OM-11
title: Machine bundle identity and disclosure boundaries
area: ontomark
governing:
  - ../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md
adrs: [ADR-OM-005]
sources:
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/build/redact.rs
  - ../ontomark/crates/ontomark-compile/src/build/page_api.rs
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55}
---

## For developers

Machine scope adds public working notes as plain records while preserving the knowledge projection. The [ADR and probe review](../../estate-review/2026-11-01-ontomark-machine-bundle-contract.md) checks its collision gate, redaction boundary and generation fields. Existing byte hashes identify outputs, but the source label and content digest do not describe every effective build input.

## For the business

A working note can be visible to the internal graph without becoming an ontology class. That separation needs an explicit disclosure policy and a receipt identifying the files the reader received. A successful build does not establish that every private name has disappeared from public prose.

## OM-11.1 A short folder hash can collide; the publication gate refuses it

```mermaid
flowchart TD
    PATH["Working page path<br/>projection.rs:722"] --> SEG["Slugify each path segment<br/>projection.rs:723,732"]
    SEG --> EMPTY{"ASCII slug empty?<br/>projection.rs:734"}
    EMPTY -->|no| KEEP["Keep normalised slug<br/>projection.rs:735"]
    EMPTY -->|yes| HASH["x- plus first four SHA-256 bytes<br/>projection.rs:738-740"]
    KEEP --> CHECK["Check final working slugs among surviving public records<br/>projection.rs:943-948"]
    HASH --> CHECK
    CHECK --> BAD["Duplicate slug returns PublicationBlocked::Collision<br/>projection.rs:949-953"]
    CHECK --> OK["Accepted record gets working prefix and page IRI<br/>projection.rs:964-969"]
    HASH -.-> LIMIT["TENSION: 32-bit suffix is not unique<br/>two distinct non-ASCII paths can share it<br/>projection.rs:739"]
```

**What it shows.** Two synthetic non-ASCII folder names mapped to `working/x-24f80a23/foo`. The real build refused the duplicate before creating output. The gate, rather than collision-free naming, protects against overwrite. **Why it is this way.** ADR-OM-005 requires path-based working identities. Normalisation and finite hash suffixes need a separate collision check; the implementation has one.
