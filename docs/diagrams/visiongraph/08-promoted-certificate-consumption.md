---
id: VG-08
title: Publisher consumes the promoted certificate generation
area: visiongraph
governing: []
adrs: [ADR-VG-002]
sources:
  - ../visionGraph/.github/workflows/publish.yml
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
verified_commit: {visiongraph: 29d6a86dcda466977aeeb3d4faefaeba5f387c0a, ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55}
---

## For developers

This scoped successor covers the certificate destination in VG-03.5. The workflow pins Ontomark v0.16.0 with its released binary checksum and uses an output-child certificate path compatible with the transactional compiler; the explorer's renderer and codec pins are covered in VG-06. The compiler cuts the certificate from the same graph the reasoner reads, with deprecated classes removed under vocabulary 3 (`crates/ontomark-compile/src/build/mod.rs:822`, `crates/ontomark-compile/src/build/mod.rs:831`). No workflow deployment is inferred here.

## For the business

The verifier, review artefact and published site all take the certificate from the ontology generation's own output directory. Publication includes the full certificate, with its two large tables stored compressed to stay inside the site size limit.

## VG-08.1 Verify and publish the certificate from the promoted bundle

```mermaid
flowchart TB
    BUILD["certificate below site-data output<br/>publish.yml:323"] --> VERIFY["Lean checker reads promoted files<br/>publish.yml:372"]
    VERIFY --> REPORT["checker report beside certificate<br/>publish.yml:374"]
    REPORT --> REVIEW["retain complete review artefact<br/>publish.yml:381"]
    REPORT --> SITE["copy whole generation to site<br/>publish.yml:490"]
    SITE --> GZ["two tables stored gzipped after the check<br/>publish.yml:523"]
```

**What it shows:** the checker and downstream copies use one certificate location within the compiler output. **Why it is this way:** the new compiler refuses external certificate directories so its generation and warrant share one promotion point. Formal checking establishes the declared proof fragment, not the factual truth of every authored statement. **Invariant:** verification reads the certificate under the same `site-data` tree that is published (`publish.yml:372`); the published copy of `derivations.tsv` and `asserted.tsv` is gzipped after that check, and `asserted.sha256` still names the inflated file (`publish.yml:520`).
