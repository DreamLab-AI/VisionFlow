---
id: VF-08
title: Compatibility matrix and dependency direction across the estate
area: visionflow
governing:
  - docs/architecture/compatibility-matrix.md
  - docs/architecture/repository-map.md
  - docs/BASELINE-visionflow.md
adrs: [ADR-2006, ADR-2007]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/mesh.rs
  - ../project/src/utils/nip98.rs
  - ../project/src/domain/broker/mod.rs
  - ../project/agentbox/management-api/lib/agent-identity.js
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/flake.nix
  - ../project/agentbox/lib/ontomark.nix
  - ../project/agentbox/management-api/lib/ontology-apply.js
  - scripts/diagram-index-gen.cjs
  - ../project/crates/vault/src/main.rs
  - ../project/AGENTS.md
  - docs/estate-review/2026-09-07-imported-adr-scope.md
  - docs/estate-review/2026-09-07-visionclaw-audit.md
  - docs/estate-review/2026-09-07-federation-audit.md
  - docs/estate-review/2026-09-07-agentbox-audit.md
  - docs/estate-review/2026-09-07-estate-audit.md
  - docs/architecture/compatibility-matrix.md
  - docs/architecture/repository-map.md
  - docs/architecture/pod-tier-matrix.md
  - docs/adr/ADR-2026-agentbox-to-stratum.md
  - docs/architecture/status-reconciliation.md
  - docs/adr/ADR-2006-canon-owns-crossrepo-view-not-implementation.md
  - docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md
  - docs/BASELINE-visionflow.md
  - ./README.md
verified_commit: {visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, nostr-rust-forum: 4a73a7a94bfb4d92fea03f04926cccd38c14e9af}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## VF-08.1 Dependency direction without a fictional complete mesh

> **Superseded** by VF-08.12 at 3eb8575 (frozen at e2ba627).

```mermaid
flowchart TB
    VF["VisionFlow: canon and evidence"] -.-> VC["VisionClaw: graph, GPU, XR, broker kernel"]
    VF -.-> AB["Agentbox: agent runtime"]
    SPR["solid-pod-rs source and selected packages"] --> VC
    SPR --> AB
    NRF["Forum kit: relay, auth, governance"] --> DLW["DreamLab deployment overlay"]
    AB -->|agent-event producer to ingest| VC
    AB <-->|broker REST and ACSP integration| VC
    VC <-->|configured governance paths| NRF
    AB <-->|configured relay and inbox paths| NRF
    LOOM["Loom: ontology facade, HTTP only"] -->|configured retrieval| AB
    RV["RuVector: selected core or image"] --> LOOM
    RV -->|MCP and Postgres boundary| AB
    CLI["Ontomark corpus operations, pin 0.9.0<br/>lib/ontomark.nix:48<br/>ontology-apply.js:157"] --> AB
    VAULT["vault governance transport: propose and panel<br/>ontology-apply.js:154"] --> AB
    GATE["Both packages share vaultCliActive<br/>flake.nix:1062 and flake.nix:1080"] --> CLI
    GATE --> VAULT
    SCOPE["Arrows identify implemented source seams, not a verified complete mesh"]
    VF -.-> SCOPE
    ST["Stratum: operator-run nodes for agent workspaces and member-owned Solid pods,<br/>now the agent runtime in place of Agentbox<br/>docs/architecture/repository-map.md:29"]
    VF -.-> ST
    FROZEN["FROZEN: every Agentbox node and citation in this topic, VF-08.1 to VF-08.7, is read at the agentbox stamp 59b1aca and is not re-verified.<br/>Agentbox is now a private repository and Stratum is the runtime, so these Agentbox seams are history, not current wiring"]
    AB -.- FROZEN
    D1["DOC-DRIFT: the repository map now lists Stratum, docs/architecture/repository-map.md:29, but still describes agentbox<br/>as the sovereign agent runtime, docs/architecture/repository-map.md:12, and its map draws agentbox as the agent runtime<br/>with no Stratum node, docs/architecture/repository-map.md:52"]
    ST -.- D1
```

**Agentbox corpus dispatch, 2026-10-31 (frozen at agentbox 59b1aca; Stratum has since replaced Agentbox as the runtime):** `binFor` routes `propose` and `panel` through `vault`, and other corpus verbs through `ontomark` (`../project/agentbox/management-api/lib/ontology-apply.js:154-158`). Both are selected under the same Nix gate (`../project/agentbox/flake.nix:1062`, `../project/agentbox/flake.nix:1080`). The old vault-only statement did not describe the migrated consumer. This source trace is not a universal absence claim about every estate MCP adapter.

**INVARIANT: `verified_commit` is a `{repo: sha}` map, not one sha, for any topic whose `sources:` span more than one repo (`scripts/diagram-index-gen.cjs:245-255`).** A missing repository pin can fall back to working-tree bytes, but the current checker reports that as unverified (`scripts/diagram-index-gen.cjs:619`) and strict mode rejects warnings (`scripts/diagram-index-gen.cjs:1010`). Such a fallback must not be presented as revision-backed verification.

Evidence: `repository-map.md`, the Agentbox audit and imported-scope review. This interaction view is not an exhaustive repository count.
