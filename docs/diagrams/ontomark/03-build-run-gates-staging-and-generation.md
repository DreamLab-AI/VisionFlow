---
id: OM-03
title: vault build — run() gates, staging, promotion and generation identity
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2124, ADR-2125, ADR-2128]
sources:
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/build/page_api.rs
  - ../ontomark/docs/adr/ADR-OM-013-content-bound-review-and-build-provenance.md
  - ../ontomark/crates/ontomark-compile/src/build/attribution.rs
  - ../ontomark/crates/ontomark-compile/src/build/turtle.rs
  - ../ontomark/crates/ontomark-compile/src/input/page.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/reason.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-cli/src/migrate_cmd.rs
  - ../ontomark/crates/ontomark-cli/src/embed.rs
  - ../ontomark/crates/ontomark-compile/src/build/records.rs
  - ../ontomark/crates/ontomark-compile/src/certificate.rs
  - ../ontomark/crates/ontomark-compile/src/check/v3/state.rs
  - ../ontomark/docs/adr/ADR-OM-014-vocabulary-3-the-write-engine-and-estate-temporal-v2.md
  - ../ontomark/crates/ontomark-compile/src/profile.rs
  - ../ontomark/crates/ontomark-compile/src/profile/layout.rs
  - ../ontomark/docs/adr/ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, VisionFlow: fdeab5dc36a859b3b881d7d587af067c88795217}
---

## OM-03.5 Staged write-once and the promote

```mermaid
flowchart TD
    ADD["Staged.add(path, bytes): owner is the build<br/>build/mod.rs:366-368<br/>build/mod.rs:333"]
    ADDFOR["Staged.add_for(path, bytes, owner): owners map entry<br/>build/mod.rs:372-388"]
    OCC{"path already owned?<br/>build/mod.rs:379"}
    CLASH["recorded in clashes, NOT applied: first writer wins the bytes<br/>build/mod.rs:381"]
    SLOT["owner stored, file pushed to files<br/>build/mod.rs:384-385"]
    CHK1["ensure_single_claims 1: after every emitter, before the stamp<br/>build/mod.rs:1164"]
    ART["artifacts(): sha256 + bytes of every file staged so far, plus the external ones recorded for publish_out<br/>build/mod.rs:361-363, build/mod.rs:401-407<br/>build/generation.rs:40-46"]
    MARK["markers staged AFTER artifacts: data marker, then the root marker that lists it<br/>build/mod.rs:1224-1225"]
    CHK2["ensure_single_claims 2: the only new claims are the two markers<br/>build/mod.rs:1226"]
    ERRC["Err(OutputCollision): CLI exit 2, every clash named<br/>build/mod.rs:395<br/>ontomark-cli/src/main.rs:944-946"]
    PRO["promote(out): write all files into parent/.publication-PID<br/>build/mod.rs:415-430"]
    RET["swap_in: clear a stale retired directory, rename out to .publication-retired-PID if it exists<br/>build/mod.rs:306-312"]
    SWAP["rename stage to out; on error restore retired and delete stage<br/>build/mod.rs:313-327"]
    DEL["retired directory deleted, so no obsolete export survives<br/>build/mod.rs:315-317"]
    WT["write_to(publish_out): files written beside dir in .publish-staging-PID, then the same swap_in<br/>build/publish.rs:355-370<br/>build/mod.rs:1228-1230"]
    N1["INVARIANT: swap_in is two renames, not one: between them out does not exist, and any<br/>pre-existing content of out is replaced wholesale, not merged, the old tree being restored on failure<br/>build/mod.rs:310-313<br/>build/mod.rs:320-327"]
    N2["DIVERGENCE: write_to runs AFTER promote, so a failure there leaves the NEW bundle beside the PREVIOUS<br/>publication tree that swap_in kept, the two no longer one generation<br/>build/publish.rs:370<br/>build/mod.rs:1227-1229"]
    N3["INVARIANT: no marker lists itself, the root marker lists data/.generation.json,<br/>and publish_out files ARE stamped as external artefacts<br/>build/mod.rs:1218-1222<br/>build/mod.rs:361-363"]
    ADD --> ADDFOR --> OCC
    OCC -- yes --> CLASH
    OCC -- no --> SLOT
    SLOT --> CHK1
    CLASH --> CHK1
    CHK1 -- clashes --> ERRC
    CHK1 -- ok --> ART --> MARK --> CHK2
    CHK2 -- clashes --> ERRC
    CHK2 -- ok --> PRO --> RET --> SWAP --> DEL
    DEL --> WT
    RET -.-> N1
    WT -.-> N2
    MARK -.-> N3
```
- INVARIANT: `Staged` is the only writer path for the bundle and holds bytes in memory (`build/mod.rs:340-347`); no emitter can overwrite another silently, a clash names both claimants (`mod.rs:198-209`).
- DOC-DRIFT: the module doc calls step 6 an atomic promotion (`build/mod.rs:12`); the two-rename swap in `mod.rs:310-313` is rolled back on failure but is not a single atomic operation, and the `promote` doc no longer claims it (`mod.rs:409-410`).

## OM-03.8 Derivation certificate — the optional warrant for the published closure (ADR-OM-009)

```mermaid
flowchart TD
    FLAG["ontomark build --certificate-out DIR → Options.certificate_out<br/>ontomark-cli/src/main.rs:439, ontomark-cli/src/main.rs:918<br/>build/mod.rs:89-95"]
    GRAPH["the asserted graph that is reasoned and published<br/>build/mod.rs:815"]
    REASON["reason::reason graph, classifier → Reasoning.inferred<br/>build/mod.rs:822-824"]
    SPELL["certificate::spell — every triple as N-Triples terms<br/>ontomark-compile/src/certificate.rs:27"]
    CERT["certificate::certify — rdfs-certificate over the spelled triples, oo-cert/1<br/>ontomark-compile/src/certificate.rs:51"]
    PAR{"certificate::parity — certified named subClassOf closure equals the classifier's?<br/>ontomark-compile/src/certificate.rs:63"}
    REFUSE["Err CertificateParity, CLI exit 2, no bundle written<br/>build/mod.rs:98-118<br/>ontomark-cli/src/main.rs:968-971"]
    WRITE["cert.write DIR, generation label from the same prefix and commit as the stamp<br/>build/mod.rs:851-872"]
    REP["Report.certificate: files, digest, certify_ms, counts, the oo-cert command that re-checks it<br/>build/mod.rs:183-185, build/mod.rs:1272"]
    NONE["certificate_out is None → nothing written, nothing checked<br/>build/mod.rs:886"]
    FLAG --> GRAPH --> REASON --> SPELL --> CERT --> PAR
    PAR -- no --> REFUSE
    PAR -- yes --> WRITE --> REP
    FLAG -. unset .-> NONE
    n1["INVARIANT: a generation is never published with a closure its certificate does not cover — parity is enforced inside the build,<br/>ontomark-compile/src/certificate.rs:1-12<br/>build/mod.rs:832-837"]
    n2["INVARIANT: the certificate is an RDFS warrant for the named closure only, and parity is structural because restrictions are emitted on the superclass side of subClassOf; a future emitter that puts one on the subclass side would trip the refusal rather than weaken it,<br/>ontomark-compile/src/certificate.rs:7-12"]
    PAR --- n1
    CERT --- n2
```
**What it shows.** The one new gate between reasoning and the unsatisfiable check: with `--certificate-out`, the build spells the graph it is about to publish, certifies it under the RDFS rule table, compares the certified named subsumptions with the classifier's, and refuses on any difference before writing anything.

**Why it is this way.** ADR-OM-009 (Accepted, owner request of 20 October 2026, active from v0.6.0) makes ontomark, the sole producer of published bundles (ADR-OM-005), also the writer of the warrant a Lean 4 checker can re-verify, instead of leaving that to the `vault` path (`docs/adr/ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md:19-21`).

**Open:** is a bundle published without `--certificate-out` meant to carry no warrant at all? `certificate_out` defaults to absent and the build writes and checks nothing then (`ontomark-compile/src/build/mod.rs:886`, `ontomark-cli/src/main.rs:439`).
