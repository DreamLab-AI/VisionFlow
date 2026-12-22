---
id: ET-09
title: The shared test corpora, and who runs them
area: estate-today
governing:
  - docs/architecture/compatibility-matrix.md
adrs: []
sources:
  - ../nostr-rust-forum/contracts/governance/v1/manifest.json
  - ../nostr-rust-forum/contracts/nip98/v1/vectors.json
  - ../nostr-rust-forum/contracts/nip59/v1/vectors.json
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/governance_contract_golden.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/nip98_conformance.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/tests/nip59_conformance.rs
  - ../stratum/crates/stratum-node-core/tests/nip98_conformance.rs
  - ../solid-pod-rs/crates/solid-pod-rs/tests/nip98_conformance_corpus.rs
  - ../dreamlab-ai-website/src/lib/__tests__/fixtures/nip59-v1/vectors.json
  - ../project/crates/vault-core/tests/ontomark_adversarial.rs
  - ../project/crates/vault-core/tests/visibility_rule.rs
  - ../project/src/services/acsp/events.rs
  - ../loom/crates/loom-facade/tests/ontomark_adversarial_bundle.rs
verified_commit: {visionflow: 37c338a, visionclaw: 57e2960d6, nostr-rust-forum: 6ca6ce7b, loom: d2312dc, dreamlab-ai-website: 275c02bf, stratum: e4a13e0, solid-pod-rs: 9c5391a}
---

When two repositories implement the same rule, one of them owns a file of worked cases and the others run it. A copy is vendored with its digest, so a consumer does not follow the owner until somebody takes the new copy.

## ET-09.1 Corpora, owners and consumers

```mermaid
flowchart LR
    subgraph NF["Owned by nostr-rust-forum"]
        G["Governance contract v1<br/>31400 to 31405, supersession, appeal"]
        N98["NIP-98 vectors v1"]
        N59["NIP-59 vectors v1"]
    end
    subgraph OM["Owned by ontomark, review branch"]
        AD["Adversarial corpus<br/>what a public build may contain"]
        VIS["Visibility table<br/>38 cases"]
    end
    G --> FC["forum core"]
    G -->|"golden events only"| VC["VisionClaw"]
    N98 --> FC
    N98 -->|"same bytes"| ST["Stratum"]
    N98 -->|"same bytes"| SP["solid-pod-rs"]
    N98 -.->|"in progress"| VC
    N59 --> FC
    N59 -->|"same bytes"| WEB["dreamlab-ai-website"]
    AD --> OC["ontomark CLI"]
    AD -->|"older copy"| VC
    AD -->|"older copy, two tests wait for a release"| LO["Ontology Loom"]
    VIS --> OC
    VIS --> OW["ontomark build and Obsidian engine"]
    VIS -.->|"in progress, a hand copy of the rule today"| VC
```

"Same bytes" and "older copy" were checked by comparing file digests at the stamps above. The ontomark rows were read on its review branch, which is not published yet. Whether the tests pass was not checked here; each repository's own CI runs its own copy.

| Element | Where | Symbol |
|---|---|---|
| Governance contract, forum | `nostr-rust-forum:crates/nostr-bbs-core/tests/governance_contract_golden.rs` | `contracts/governance` |
| Governance contract, VisionClaw | `visionclaw:src/services/acsp/events.rs`, `visionclaw:src/services/signed_decision.rs` | `governance-contract-v1` |
| NIP-98, forum | `nostr-rust-forum:crates/nostr-bbs-core/tests/nip98_conformance.rs` | `nip98` |
| NIP-98, Stratum | `stratum:crates/stratum-node-core/tests/nip98_conformance.rs` | `vectors/nip98` |
| NIP-98, pods | `solid-pod-rs:crates/solid-pod-rs/tests/nip98_conformance_corpus.rs` | `vectors/nip98` |
| NIP-59, forum | `nostr-rust-forum:crates/nostr-bbs-core/tests/nip59_conformance.rs` | `nip59` |
| NIP-59, website | `dreamlab-ai-website:src/lib/__tests__/fixtures/nip59-v1/vectors.json` | |
| Adversarial corpus, ontomark | `ontomark:crates/ontomark-cli/tests/adversarial_bundle.rs` | `conformance/adversarial` |
| Adversarial corpus, VisionClaw | `visionclaw:crates/vault-core/tests/ontomark_adversarial.rs` | `ontomark-adversarial` |
| Adversarial corpus, Loom | `loom:crates/loom-facade/tests/ontomark_adversarial_bundle.rs` | `MANIFEST_SHA256`, `#[ignore` |
| Visibility table | `ontomark:conformance/visibility/cases.json`, `ontomark:crates/ontomark-cli/src/ingest_profile.rs`, `ontomark:crates/ontomark-wasm/src/profile.rs` | `conformance/visibility` |
| VisionClaw's hand copy of the rule | `visionclaw:crates/vault-core/tests/visibility_rule.rs` | `fn ontomark` |
