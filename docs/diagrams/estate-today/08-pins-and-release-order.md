---
id: ET-08
title: Which release each repository pins, and the order a release must travel
area: estate-today
governing:
  - docs/architecture/compatibility-matrix.md
adrs: []
sources:
  - ../project/Cargo.toml
  - ../project/crates/vault/Cargo.toml
  - ../project/crates/vault-core/Cargo.toml
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-core/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/Cargo.toml
  - ../loom/Cargo.toml
  - ../loom/crates/loom-facade/Cargo.toml
  - ../loom/deploy/ontomark-release.env
  - ../dreamlab-ai-website/forum-config/Cargo.toml
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../stratum/deploy/Dockerfile
  - ../stratum/deploy/solid-pod-rs-server.sha256
verified_commit: {visionflow: 37c338a, visionclaw: 57e2960d6, nostr-rust-forum: 6ca6ce7b, loom: d2312dc, dreamlab-ai-website: 275c02bf, stratum: e4a13e0}
---

Each repository names the exact version of what it uses, so nothing in the estate moves until somebody moves a pin. The versions here are those on 21 December 2026: the default branches of the forum, website, Stratum and solid-pod-rs, and the review branches of the others.

## ET-08.1 Who pins what

```mermaid
flowchart LR
    subgraph SUP["Released by"]
        FK["nostr-rust-forum<br/>nostr-bbs crates, beta.23 released"]
        OM["ontomark<br/>0.16.0 released"]
        SP["solid-pod-rs<br/>0.5.0-alpha.28 released"]
        ST["Stratum<br/>0.1.0-alpha.30 released"]
    end
    subgraph CON["Pinned by"]
        VC["VisionClaw"]
        WEB["dreamlab-ai-website"]
        DI["DreamLab's Stratum deployment"]
        LO["Ontology Loom"]
        CO["Corpus repository"]
        FO["nostr-rust-forum"]
        SN["Stratum's pod image"]
    end
    FK -->|"beta.23"| VC
    FK -->|"beta.23 crates, and KIT_REF, one commit"| WEB
    FK -->|"beta.19, beta.23 in review"| DI
    OM -->|"crates 0.6.3 and 0.1.4"| VC
    OM -->|"crates 0.16.0 and 0.1.5"| LO
    OM -->|"release v0.16.0 by digest, needs 0.17.0"| CO
    SP -->|"alpha.26"| VC
    SP -->|"alpha.27"| FO
    SP -->|"server alpha.28 by digest"| SN
    ST -->|"two crates, alpha.30"| FO
```

| Arrow | Where | Symbol |
|---|---|---|
| Forum crates to VisionClaw | `visionclaw:Cargo.toml`, `visionclaw:crates/vault/Cargo.toml` | `nostr-bbs-core = "1.0.0-beta.23"` |
| Forum crates to the website | `dreamlab-ai-website:forum-config/Cargo.toml` | `nostr-bbs-core = "=1.0.0-beta.23"` |
| Forum source to the website | `dreamlab-ai-website:.github/workflows/workers-deploy.yml` | `KIT_REF` |
| Forum crate to DreamLab's deployment | private repository; read, not cited | |
| ontomark crates to VisionClaw | `visionclaw:Cargo.toml`, `visionclaw:crates/vault-core/Cargo.toml` | `ontomark-compile = { version = "0.6.3"`, `ontomark-parse = { version = "0.1.4"` |
| ontomark crates to the Loom | `loom:Cargo.toml` | `ontomark-compile = { version = "0.16.0"`, `ontomark-parse = { version = "0.1.5"` |
| ontomark release to the Loom's fallback build | `loom:deploy/ontomark-release.env` | `ONTOMARK_RELEASE_TAG=v0.16.0` |
| ontomark release to the corpus | corpus repository (private): its publish workflow | |
| Pod library to VisionClaw | `visionclaw:Cargo.toml` | `solid-pod-rs = { version = "0.5.0-alpha.26"` |
| Pod library to the forum | `nostr-rust-forum:Cargo.toml` | `solid-pod-rs = { version = "0.5.0-alpha.27"` |
| Pod server to Stratum | `stratum:deploy/Dockerfile` | `SOLID_POD_RS_SERVER_VERSION=0.5.0-alpha.28` |
| Stratum crates to the forum | `nostr-rust-forum:crates/nostr-bbs-client-core/Cargo.toml` | `stratum-node-core = "=0.1.0-alpha.30"` |

## ET-08.2 The order the waiting releases must travel

```mermaid
flowchart TD
    subgraph F["Forum"]
        F1["Deploy the forum's relay<br/>and auth workers, code merged"] --> F2["Release nostr-bbs 1.0.0-beta.24"]
        F2 --> F3["Website moves KIT_REF<br/>and its crate pins together"]
        F2 --> F4["VisionClaw moves its forum pin"]
    end
    subgraph V["VisionClaw"]
        V1["Merge the golden thread branch"] --> V2["Restart with the approver roster<br/>and the forum API address set"]
        V2 --> V3["Give each agent key its case prefix"]
        V3 --> V4["Forum starts to enforce case prefixes"]
    end
    subgraph O["ontomark"]
        O1["Merge, then release 0.17.0"] --> O2["Corpus moves its pin"] --> O3["Corpus is pushed and publishes"]
        O1 --> O4["Loom moves its pin and<br/>takes the new fixture"]
        O1 --> O5["Stratum workspace bundles<br/>take the new CLI"]
    end
    subgraph S["Pods and team memory"]
        S1["Release solid-pod-rs 0.5.0-alpha.29"] --> S2["Stratum moves its pod server pin"] --> S3["Release Stratum"]
        S4["Provider broker forwards<br/>the attestation"] --> S5["Team store requires it"]
    end
    F1 --> V1
```

This is a plan. The forum's and the website's code is merged. No step has been taken yet, though solid-pod-rs alpha.29 and Stratum's new pin are being prepared. The forum goes before VisionClaw because VisionClaw asks the forum's decisions API before it applies anything. Pushing a solid-pod-rs release tag publishes the crates with no further approval, so the tag is the decision.

| Arrow | Why, in the code | Symbol |
|---|---|---|
| Forum before VisionClaw | `visionclaw:src/services/acsp/forum_confirmation.rs` | `/api/governance/decisions` |
| Website moves both pins together | `dreamlab-ai-website:.github/workflows/kit-pin-guard.yml` | `KIT_REF` |
| Prefixes before enforcement | `nostr-rust-forum:crates/nostr-bbs-relay-worker/src/relay_do/case_namespace.rs` | `GOVERNANCE_CASE_NAMESPACE` |
| Approver roster | `visionclaw:src/services/signed_decision.rs` | `VISIONCLAW_DECISION_APPROVERS` |
| ontomark before the Loom's fixture | `loom:crates/loom-facade/tests/ontomark_adversarial_bundle.rs` | `#[ignore` |
| Pod release before Stratum's pin | `stratum:deploy/solid-pod-rs-server.sha256` | |
| Broker before the store requires it | `stratum:crates/stratum-memory/src/team.rs` | `attestation` |
