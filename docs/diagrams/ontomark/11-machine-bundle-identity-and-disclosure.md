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

**What it shows.** Two synthetic non-ASCII folder names mapped to `working/x-24f80a23/foo`. The real build refused the duplicate before creating output. The gate, rather than collision-free naming, protects against overwrite.

**Why it is this way.** ADR-OM-005 requires path-based working identities. Normalisation and finite hash suffixes need a separate collision check; the implementation has one.

## OM-11.2 Knowledge and working records use different private-name marker sets

> **Superseded** by ET-14.2 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    LINKS["Cross-vault private-link resolver<br/>mod.rs:727-732"] --> K["Project knowledge first through its own record set<br/>projection.rs:831,832"]
    K --> KP["Knowledge projection supplies ontology outputs and page records<br/>mod.rs:808,815,916"]
    LINKS --> W["Clean working links and build records<br/>projection.rs:865-867"]
    W --> UNION["Union record set builds a private prose-marker redactor<br/>projection.rs:925-938"]
    UNION --> WP["Apply union redactor only to surviving working records<br/>projection.rs:957-963"]
    KP --> API["Merge knowledge and plain working records for page API<br/>projection.rs:765-771; mod.rs:970-974"]
    WP --> API
    API --> TITLE["Page title comes from the projected record<br/>page_api.rs:172"]
    WP -.-> V3GAP["TENSION: under vocabulary 3 the record v3 facts are cloned, not marker-masked,<br/>and the page API publishes a source locator as written<br/>projection.rs:419; page_api.rs:128,129"]
    K -.-> GAP["TENSION: bare private working name can survive<br/>in a public knowledge title<br/>knowledge redactor is not the union redactor<br/>projection.rs:831,938,977"]
```

**What it shows.** The same private working-note title was masked in a public working title and retained in a public knowledge title. Both public and machine builds retained the latter; the private body's canary stayed absent.

**Why it is this way.** D4 preserves the knowledge projection across scopes. Cross-vault link cleaning and plain-text marker masking are different operations; the union marker set is applied after the knowledge projection has already been produced. Explicit `generated` and `verified` attestations travel on the record as JSON and pass through the same `clean_record`, which masks every string and key inside them (`projection.rs:374-388`, `projection.rs:412-416`, `projection.rs:962`). Under vocabulary 3 the record's `v3` facts (statement values, source locators) are cloned unmasked by the same function (`projection.rs:419`) and the page API publishes the locator as written (`page_api.rs:128-129`); that is a source reading, not a probe.

## OM-11.3 Source labels, content digests and output hashes have distinct jobs

> **Superseded** by ET-14.4 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    SOURCE["Caller source override or discovered Git state<br/>mod.rs:1132-1149"] --> ID["Generation prefix plus commit and dirty suffix<br/>mod.rs:1150,1151; generation.rs:168"]
    PAGES["Hashes of loaded pages and journals<br/>mod.rs:1170-1185"] --> CONTENT["content_digest<br/>mod.rs:1192"]
    VOCAB["Hash of reserialised parsed vocabulary<br/>mod.rs:1186-1189"] --> CONTENT
    PROFILE["Profile influences emitted context, page IRIs and graph<br/>mod.rs:815,1012; projection.rs:965"] --> OUTPUT["Staged outputs carry per-file SHA-256 and byte counts<br/>generation.rs:39-45"]
    PROFILE -.-> MISS["TENSION: profile is absent from content_digest inputs<br/>same digest can accompany changed output<br/>mod.rs:1170-1192"]
    ID --> MARK["Root and data markers carry identity, scope and artefacts<br/>mod.rs:1198-1225"]
    CONTENT --> MARK
    OUTPUT --> MARK
    SOURCE -.-> TRUST["Caller-provided commit and dirty flag are accepted directly<br/>mod.rs:1132,1133"]
```

**What it shows.** A changed page namespace preserved generation ID and content digest while changing page IRIs and artefact hashes. A vocabulary comment changed input bytes without changing the digest, because the vocabulary is reserialised. An arbitrary caller-supplied commit label was retained.

**Why it is this way.** The build exposes reproducibility controls to its host. ADR-OM-005's generation loop needs the host to verify source assertions and retain the effective configuration and output receipt; these fields are not interchangeable evidence.
