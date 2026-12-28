# Diagram source audit, 28 December 2026

## Second pass against VisionFlow `9be9d8a` and the [listed source tips](../diagrams/DRIFT.md#tips-measured-against)

The [index](../diagrams/README.md) contains **1,652 active diagrams in 305 topics**. All rendered and matched the bytes in their Mermaid blocks. No topic exceeds the size limits. The 506 direct aliases include moves to narrower topics and redirects to shared diagrams.

The second pass removed references to deleted files, including unreferenced source declarations. The [verification record](../diagrams/VERIFICATION.md) covers 26,390 citations at their declared revisions, with no fallback or waiver. The live comparison excludes 89 historical citations in mixed topics. The archived files did not change.

| Measured source range | Occurrences |
|---|---:|
| Same bytes at the same lines | 16,196 |
| Same bytes at different lines | 8,189 |
| Edited since the declared revision | 1,916 |
| File deleted | 0 |

The automatic patches touched 69 topic files. The planner checks source bytes and skips a repository stamp when any of its cited ranges changed. All remaining moves occur in the same topic and repository as at least one edited range. Their 8,189 destinations across 144 topics are available through `--locations`. Edited ranges have no automatic destination. Use `python3 scripts/diagram-restamp.py REPORT --review` to export their panel IDs, diagram lines, pinned evidence and comparison links. REPORT is the JSON file produced by `--drift-json`.

### Behaviour and ownership

- [Room admission](../diagrams/visionclaw/49-room-admission.md) now covers sign-in, explicit roles, private lists and revocation. [Presence](../diagrams/visionclaw/17-xr-presence-crate.md) separates the sender, the 30 Hz room clock and backpressure.
- [Semantic analysis](../diagrams/visionclaw/25-insight-kpi-nlq-semantics.md) computes on the caller’s graph. [Browser features](../diagrams/visionclaw/34-client-features.md) trace report retrieval and validation completion. The withdrawn endpoints have [one owner](../diagrams/visionclaw/63-withdrawn-addresses.md).
- [Forum trust](../diagrams/nostr-rust-forum/24-trust-transition-and-sweep-contracts.md) compares the observed row before recording promotion. [Pod identity](../diagrams/solid-pod-rs/05-identity-nip98-did-oidc.md) distinguishes the partitioned replay guard and single-cache tier.
- [Supporting code](../diagrams/estate/91-supporting-code-boundaries.md) groups 44 source entry points into four diagrams. The [review workflow](../../.agents/skills/visionflow-diagram-audit/SKILL.md) describes how to repeat the checks.

### Coverage and limits

The inventory found 242 source groups across 24 measured repositories. 214 groups have at least one declared file. A group is a top-level directory, a package under a recognised workspace directory, or files in the repository root. The scan uses selected source extensions and skips vendored dependencies, generated directories, archived code and common test directories. This measures discoverability. It cannot establish complete behavioural coverage.

Of the 28 groups without a local declaration, 24 belong to Stratum. Its [own corpus](https://github.com/DreamLab-AI/stratum/tree/c164cb2aed42ae4207ba0bafa2a6151f1bcd039f/docs/diagrams) names 22 of those paths. Its [workspace commands](https://github.com/DreamLab-AI/stratum/blob/c164cb2aed42ae4207ba0bafa2a6151f1bcd039f/commands/README.md) ship with the skills that use them. Its [responder](https://github.com/DreamLab-AI/stratum/blob/c164cb2aed42ae4207ba0bafa2a6151f1bcd039f/crates/stratum-responder/src/lib.rs) is a simulation library. The other four groups are Dream Machine’s root test and lint configuration, Loom’s legacy and experiment output directories, and the retired Agentbox voice console in VisionClaw.

**Semantic review remains distinct from citation verification.** 154 topics retain edited evidence across 518 panels and cited prose. Some descriptions still depend on dated topic notes. The comparison includes documentation, tests and repeated citations. It cannot determine which individual claims remain true at the tip. No runtime deployment was tested.

The greatest concentrations of edited citations are [GPU analytics](../diagrams/visionclaw/15-gpu-analytics.md) (81), [broadcast and WebSocket delivery](../diagrams/visionclaw/13-broadcast-pipeline-and-websocket.md) (72), [forum Kanban and register evidence](../diagrams/nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md) (63) and [browser features](../diagrams/visionclaw/34-client-features.md) (59). These are occurrence counts, including repeats.

## First pass at `9be9d8a`

The first pass left 1,659 diagrams in 296 topics. The starting point was 2,924 diagrams in 385 topics at VisionFlow `88772e4`. The change left 439 direct panel aliases. All active diagrams rendered and matched the source bytes used for rendering. Ten topics exceeded a size guideline.

The [archive](../diagrams/archive/) holds 959 rendered diagrams. That includes all 47 Agentbox topics, 82 interface extracts from two revisions, six superseded estate topics and the previous Stratum corpus. The [Agentbox mapping](../diagrams/agentbox-to-stratum.md) records the replacements. Stratum maintains [its current diagrams](https://github.com/DreamLab-AI/stratum/tree/main/docs/diagrams) in its own repository.

### First-pass checks

[Verification](../diagrams/VERIFICATION.md) resolved all 26,733 active citation occurrences against declared revisions across VisionFlow and 24 other repositories. No citation required a working-tree fallback or waiver. The [drift report](../diagrams/DRIFT.md) compared all 296 topics with the listed branch tips. It excludes historical Agentbox references in mixed topics.

For each unchanged or moved range, the audit also compared the original lines with the destination bytes. Moved ranges retain their original coordinates in the pinned diagrams. Running the generator with `--drift-json` produces the corresponding `from` and `to` coordinates under `relocations`.

### First-pass outcome

The initial comparison found 2,492 edited citations and 84 citations to removed files across 152 topics, affecting 554 panels and surrounding prose. The review grouped the source diffs by topic and checked the changes against commit history. The browser visibility, startup and transport topics were rewritten. Other affected topics carry dated corrections linked to the source comparisons. The XR menu, label selection and request signing panels also changed. The retired V4 header and deleted website seeders were removed.

The table counts citation occurrences after repair, including repetitions. 149 topics cited older evidence across 520 panels plus cited prose. These are pinned descriptions with updates. The comparison checks source text and cannot establish runtime behaviour or recertify every historical claim at the branch tip. DRIFT counts each distinct range once per topic and repository.

| Area | Same lines | Moved intact | Changed | File gone | Historical |
|---|---:|---:|---:|---:|---:|
| visionclaw | 2549 | 4825 | 1383 | 48 | 27 |
| nostr-rust-forum | 1189 | 1671 | 310 | 13 | 8 |
| solid-pod-rs | 1101 | 1069 | 84 | 0 | 2 |
| estate | 948 | 371 | 76 | 0 | 6 |
| dreamlab-ai-website | 286 | 115 | 53 | 0 | 2 |
| visionflow | 661 | 173 | 35 | 0 | 2 |
| knowledgegraph | 69 | 45 | 22 | 0 | 4 |
| codescape | 274 | 212 | 21 | 0 | 0 |
| ontomark-obsidian | 826 | 2 | 14 | 0 | 0 |
| diagram-ir | 412 | 3 | 7 | 0 | 0 |
| loom | 862 | 343 | 7 | 0 | 0 |
| visiontouch-rs | 584 | 13 | 2 | 3 | 0 |
| dream-engine | 429 | 7 | 4 | 0 | 14 |
| visiongraph | 133 | 47 | 3 | 0 | 0 |
| visioncraft | 203 | 81 | 2 | 0 | 7 |
| thg-world-record-attempt | 576 | 20 | 1 | 0 | 0 |
| vitrine-object-sidecar | 877 | 10 | 1 | 0 | 0 |
| wasmvowl | 294 | 7 | 1 | 0 | 0 |
| ontomark | 931 | 9 | 0 | 0 | 13 |
| prose-sanitiser | 414 | 18 | 0 | 0 | 0 |
| sealmap | 1460 | 21 | 0 | 0 | 0 |
| sidestr-rs | 96 | 0 | 0 | 0 | 4 |
| vowl-wasm | 311 | 7 | 0 | 0 | 0 |
| **Total** | 15485 | 9069 | 2026 | 64 | 89 |


### Original reviewed topics

Panel numbers refer to the initial comparison, before consolidation. Follow each topic for the current diagrams and corrections.

| Topic | Original affected panels | Review outcome |
|---|---|---|
| [codescape/02-ingest-model-layout-pipeline](../diagrams/codescape/02-ingest-model-layout-pipeline.md) | 1, 2, 3 | Updated |
| [codescape/03-server-listeners-and-presence](../diagrams/codescape/03-server-listeners-and-presence.md) | 3 | Updated |
| [codescape/04-deploy-contract-and-ci](../diagrams/codescape/04-deploy-contract-and-ci.md) | 6 | Updated |
| [diagram-ir/01-the-ir-and-its-input-parsers](../diagrams/diagram-ir/01-the-ir-and-its-input-parsers.md) | prose | Updated |
| [diagram-ir/04-semantic-support-review](../diagrams/diagram-ir/04-semantic-support-review.md) | prose | Updated |
| [dream-engine/01-crates-licence-boundary-and-estate-status](../diagrams/dream-engine/01-crates-licence-boundary-and-estate-status.md) | 3 | Updated |
| [dream-engine/04-forge-and-seam-contracts](../diagrams/dream-engine/04-forge-and-seam-contracts.md) | 4 | Updated |
| [dream-engine/05-migration-and-package-boundaries](../diagrams/dream-engine/05-migration-and-package-boundaries.md) | 2 | Updated |
| [dream-engine/11-crate-dependency-dag-and-the-licence-boundary](../diagrams/dream-engine/11-crate-dependency-dag-and-the-licence-boundary.md) | 1 | Updated |
| [dreamlab-ai-website/01-repo-composition-and-deploy-topology](../diagrams/dreamlab-ai-website/01-repo-composition-and-deploy-topology.md) | 1, 2, 3, 10, 11 | Updated |
| [dreamlab-ai-website/03-forum-config-overlay-zones-admin-kv-sync](../diagrams/dreamlab-ai-website/03-forum-config-overlay-zones-admin-kv-sync.md) | 5, 7, 9 | Updated |
| [dreamlab-ai-website/04-identity-zones-and-security-posture](../diagrams/dreamlab-ai-website/04-identity-zones-and-security-posture.md) | 5, 6 | Updated |
| [dreamlab-ai-website/05-ci-gates-rust-ci-kit-pin-playwright](../diagrams/dreamlab-ai-website/05-ci-gates-rust-ci-kit-pin-playwright.md) | 2, 12 | Updated |
| [dreamlab-ai-website/06-content-pipeline-and-invariants-register](../diagrams/dreamlab-ai-website/06-content-pipeline-and-invariants-register.md) | 13 | Updated |
| [dreamlab-ai-website/07-forum-provisioning-and-seeding](../diagrams/dreamlab-ai-website/07-forum-provisioning-and-seeding.md) | 8 | Updated |
| [dreamlab-ai-website/09-information-identity-and-inbox](../diagrams/dreamlab-ai-website/09-information-identity-and-inbox.md) | 3 | Updated |
| [dreamlab-ai-website/13-poker-operator-alerts-and-the-de31aaa-pin](../diagrams/dreamlab-ai-website/13-poker-operator-alerts-and-the-de31aaa-pin.md) | 2 | Updated |
| [estate/04-identity-mesh-did-nostr](../diagrams/estate/04-identity-mesh-did-nostr.md) | 3 | Updated |
| [estate/08-solid-pod-estate](../diagrams/estate/08-solid-pod-estate.md) | 3, 4, 5, 6, 14, 16 | Updated |
| [estate/09-build-deploy-and-ci-estate](../diagrams/estate/09-build-deploy-and-ci-estate.md) | 9, 13 | Updated |
| [estate/10-deployment-and-security-profiles](../diagrams/estate/10-deployment-and-security-profiles.md) | 3, 4, 6 | Updated |
| [estate/11-publishing-axis](../diagrams/estate/11-publishing-axis.md) | 4, 5, 6 | Updated |
| [estate/14-agent-events-visionclaw-ingest-no-producer](../diagrams/estate/14-agent-events-visionclaw-ingest-no-producer.md) | 1, 5 | Updated |
| [estate/15-federation-contract-visionclaw-forum-stratum](../diagrams/estate/15-federation-contract-visionclaw-forum-stratum.md) | 3, 5 | Updated |
| [estate/16-estate-topology-stratum](../diagrams/estate/16-estate-topology-stratum.md) | 1, 8, 9, 11 | Updated |
| [estate/17-ontology-loom-and-the-stratum-door](../diagrams/estate/17-ontology-loom-and-the-stratum-door.md) | 1, 2, 8 | Updated |
| [estate/21-stratum-build-images-and-ci](../diagrams/estate/21-stratum-build-images-and-ci.md) | 1, 3, 5 | Updated |
| [estate/23-governed-change-across-the-estate](../diagrams/estate/23-governed-change-across-the-estate.md) | 6, 9 | Updated |
| [estate/90-evidence-and-supporting-repositories](../diagrams/estate/90-evidence-and-supporting-repositories.md) | 1, 5 | Updated |
| [knowledgegraph/01-repo-composition-and-licensing](../diagrams/knowledgegraph/01-repo-composition-and-licensing.md) | 1 | Updated |
| [knowledgegraph/04-explorer-and-site-build](../diagrams/knowledgegraph/04-explorer-and-site-build.md) | 1, 3 | Updated |
| [knowledgegraph/05-ci-cd-and-publish](../diagrams/knowledgegraph/05-ci-cd-and-publish.md) | 3, 5 | Updated |
| [knowledgegraph/06-consumers-and-integration](../diagrams/knowledgegraph/06-consumers-and-integration.md) | 1, 2 | Updated |
| [knowledgegraph/07-invariants-register](../diagrams/knowledgegraph/07-invariants-register.md) | 1, 2, 4 | Updated |
| [loom/02-facade-boot-activation-and-routes](../diagrams/loom/02-facade-boot-activation-and-routes.md) | 1, 3 | Updated |
| [loom/05-generation-build-promote-reload-and-fallback](../diagrams/loom/05-generation-build-promote-reload-and-fallback.md) | 1, 2 | Updated |
| [nostr-rust-forum/02-auth-worker-passkey-nip98-and-membership](../diagrams/nostr-rust-forum/02-auth-worker-passkey-nip98-and-membership.md) | 1, 6, 7, 8, 10, 11, 12 | Updated |
| [nostr-rust-forum/03-relay-worker-admission-auth-and-trust](../diagrams/nostr-rust-forum/03-relay-worker-admission-auth-and-trust.md) | 5, 6, 7, 8, 9, 12, 14, 16 | Updated |
| [nostr-rust-forum/04-pod-worker-ldp-wac-and-delegation](../diagrams/nostr-rust-forum/04-pod-worker-ldp-wac-and-delegation.md) | 1, 2, 3, 4, 7, 12 | Updated |
| [nostr-rust-forum/05-leptos-clients-onboarding-messaging-governance](../diagrams/nostr-rust-forum/05-leptos-clients-onboarding-messaging-governance.md) | 4, 5, 6 | Updated |
| [nostr-rust-forum/06-agent-control-surface-31400-31405](../diagrams/nostr-rust-forum/06-agent-control-surface-31400-31405.md) | 8, 10, 17, 19, 20 | Updated |
| [nostr-rust-forum/07-search-preview-and-shared-worker-utilities](../diagrams/nostr-rust-forum/07-search-preview-and-shared-worker-utilities.md) | 1, 2, 3, 10 | Updated |
| [nostr-rust-forum/08-config-zones-stores-and-admin-authority](../diagrams/nostr-rust-forum/08-config-zones-stores-and-admin-authority.md) | 2, 4, 7, 14 | Updated |
| [nostr-rust-forum/09-ci-deploy-canary-and-validation](../diagrams/nostr-rust-forum/09-ci-deploy-canary-and-validation.md) | 2 | Updated |
| [nostr-rust-forum/10-invariants-and-anomaly-register](../diagrams/nostr-rust-forum/10-invariants-and-anomaly-register.md) | 3, 12, 17 | Updated |
| [nostr-rust-forum/11-relay-durable-object-internals](../diagrams/nostr-rust-forum/11-relay-durable-object-internals.md) | 5, 7, 12, 14, 15, 16, 17, 20 | Updated |
| [nostr-rust-forum/13-group-admission-and-replacement](../diagrams/nostr-rust-forum/13-group-admission-and-replacement.md) | 2 | Updated |
| [nostr-rust-forum/17-relay-read-cache-and-activity-boundaries](../diagrams/nostr-rust-forum/17-relay-read-cache-and-activity-boundaries.md) | 6, 7, 9 | Updated |
| [nostr-rust-forum/18-web-push-delivery-and-account-boundaries](../diagrams/nostr-rust-forum/18-web-push-delivery-and-account-boundaries.md) | 2 | Updated |
| [nostr-rust-forum/19-bbs-signer-adoption-and-custody](../diagrams/nostr-rust-forum/19-bbs-signer-adoption-and-custody.md) | 8 | Updated |
| [nostr-rust-forum/20-device-keys-contracts-and-revocation](../diagrams/nostr-rust-forum/20-device-keys-contracts-and-revocation.md) | 3, 4, 5, 6 | Updated |
| [nostr-rust-forum/22-recovery-sheet-and-phone-import](../diagrams/nostr-rust-forum/22-recovery-sheet-and-phone-import.md) | 5 | Updated |
| [nostr-rust-forum/24-trust-transition-and-sweep-contracts](../diagrams/nostr-rust-forum/24-trust-transition-and-sweep-contracts.md) | 1, 3 | Updated |
| [nostr-rust-forum/25-membership-lifecycle-and-admin-consistency](../diagrams/nostr-rust-forum/25-membership-lifecycle-and-admin-consistency.md) | 3, 6, 8 | Updated |
| [nostr-rust-forum/26-sealed-history-migration-and-reader-contracts](../diagrams/nostr-rust-forum/26-sealed-history-migration-and-reader-contracts.md) | 4, 5, 9, 11 | Updated |
| [nostr-rust-forum/27-zone-key-distribution-and-recovery](../diagrams/nostr-rust-forum/27-zone-key-distribution-and-recovery.md) | 5, 6, 7, 8, 10 | Updated |
| [nostr-rust-forum/29-external-review-repairs](../diagrams/nostr-rust-forum/29-external-review-repairs.md) | 2 | Updated |
| [nostr-rust-forum/30-client-messaging-search-notifications-and-sync](../diagrams/nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md) | 1, 6, 10, 11 | Updated |
| [nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push](../diagrams/nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md) | 3, 5, 6 | Updated |
| [nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents](../diagrams/nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md) | 1, 2, 3, 5, 8, 10, 11, 12, 13, 14, 15 | Updated |
| [ontomark-obsidian/05-network-boundary-and-jev](../diagrams/ontomark-obsidian/05-network-boundary-and-jev.md) | 3 | Updated |
| [ontomark-obsidian/06-build-test-ci-and-release](../diagrams/ontomark-obsidian/06-build-test-ci-and-release.md) | 1, 4 | Updated |
| [solid-pod-rs/01-workspace-composition](../diagrams/solid-pod-rs/01-workspace-composition.md) | 5, 6, 7 | Updated |
| [solid-pod-rs/02-server-boot-and-routes](../diagrams/solid-pod-rs/02-server-boot-and-routes.md) | 8, 14 | Updated |
| [solid-pod-rs/03-ldp-request-lifecycle](../diagrams/solid-pod-rs/03-ldp-request-lifecycle.md) | 1, 8, 9, 15 | Updated |
| [solid-pod-rs/04-wac-authorisation](../diagrams/solid-pod-rs/04-wac-authorisation.md) | 8, 13 | Updated |
| [solid-pod-rs/05-identity-nip98-did-oidc](../diagrams/solid-pod-rs/05-identity-nip98-did-oidc.md) | 1, 2, 3, 8, 23 | Updated |
| [solid-pod-rs/06-storage-quota-and-git-pods](../diagrams/solid-pod-rs/06-storage-quota-and-git-pods.md) | 8, 9, 11, 12, 13 | Updated |
| [solid-pod-rs/07-provenance-and-payments](../diagrams/solid-pod-rs/07-provenance-and-payments.md) | 6, 15 | Updated |
| [solid-pod-rs/08-federation-notifications-forge-mcp](../diagrams/solid-pod-rs/08-federation-notifications-forge-mcp.md) | 6, 9, 20 | Updated |
| [solid-pod-rs/09-ci-release-and-consumer-pins](../diagrams/solid-pod-rs/09-ci-release-and-consumer-pins.md) | 7, 8 | Updated |
| [solid-pod-rs/10-failure-modes-and-invariants](../diagrams/solid-pod-rs/10-failure-modes-and-invariants.md) | 2, 4, 7, 9, 13 | Updated |
| [solid-pod-rs/11-empty-body-binding](../diagrams/solid-pod-rs/11-empty-body-binding.md) | 1 | Updated |
| [solid-pod-rs/12-oidc-admission-and-fetching](../diagrams/solid-pod-rs/12-oidc-admission-and-fetching.md) | 2 | Updated |
| [solid-pod-rs/14-git-export-boundaries](../diagrams/solid-pod-rs/14-git-export-boundaries.md) | 3 | Updated |
| [solid-pod-rs/15-authority-and-payment-repairs](../diagrams/solid-pod-rs/15-authority-and-payment-repairs.md) | 5 | Updated |
| [solid-pod-rs/16-solid-notifications-and-the-legacy-adapters](../diagrams/solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md) | 6, 7 | Updated |
| [solid-pod-rs/17-forge-and-mcp-tool-surface](../diagrams/solid-pod-rs/17-forge-and-mcp-tool-surface.md) | 1, 6, 7, 8 | Updated |
| [thg-world-record-attempt/02-campaign-phase-record-versus-code](../diagrams/thg-world-record-attempt/02-campaign-phase-record-versus-code.md) | 2 | Updated |
| [visionclaw/01-boot-and-app-state](../diagrams/visionclaw/01-boot-and-app-state.md) | 1, 4, 5, 12, 14 | Updated |
| [visionclaw/02-actor-supervision](../diagrams/visionclaw/02-actor-supervision.md) | 12, 19 | Updated |
| [visionclaw/03-request-lifecycle-and-rbac](../diagrams/visionclaw/03-request-lifecycle-and-rbac.md) | 3, 4, 5, 6, 8, 9, 11, 12, 16, 17, 18 | Updated |
| [visionclaw/04-handlers-graph-and-state](../diagrams/visionclaw/04-handlers-graph-and-state.md) | 1, 3, 4, 5, 6, 7, 11, 12, 14, 17, 22, 25, 27, 29 | Updated |
| [visionclaw/05-handlers-governance-and-identity](../diagrams/visionclaw/05-handlers-governance-and-identity.md) | 1, 3, 4, 5, 6, 8, 12, 15 | Updated |
| [visionclaw/06-settings-round-trip](../diagrams/visionclaw/06-settings-round-trip.md) | 1, 2, 3, 4, 8, 10 | Updated |
| [visionclaw/07-hexagonal-ports-and-crates](../diagrams/visionclaw/07-hexagonal-ports-and-crates.md) | 2, 13 | Updated |
| [visionclaw/08-observability-health-and-dev-loop](../diagrams/visionclaw/08-observability-health-and-dev-loop.md) | 4 | Updated |
| [visionclaw/09-config-and-env-flags](../diagrams/visionclaw/09-config-and-env-flags.md) | 1, 2, 3, 4, 6, 8, 11, 13, 14, 15, 16 | Updated |
| [visionclaw/10-gpu-supervision-and-context-bus](../diagrams/visionclaw/10-gpu-supervision-and-context-bus.md) | 1, 6, 7, 10 | Updated |
| [visionclaw/11-physics-step-and-force-channels](../diagrams/visionclaw/11-physics-step-and-force-channels.md) | 1, 2, 5, 7, 9, 10, 11 | Updated |
| [visionclaw/12-simparams-abi-and-ptx](../diagrams/visionclaw/12-simparams-abi-and-ptx.md) | 3, 4, 5, 6, 7 | Updated |
| [visionclaw/13-broadcast-pipeline-and-websocket](../diagrams/visionclaw/13-broadcast-pipeline-and-websocket.md) | 3, 4, 6, 7, 9, 10 | Updated |
| [visionclaw/14-wire-frames-and-tag-registry](../diagrams/visionclaw/14-wire-frames-and-tag-registry.md) | 3, 6, 7, 8, 9, 10 | Updated |
| [visionclaw/15-gpu-analytics](../diagrams/visionclaw/15-gpu-analytics.md) | 2, 3, 4, 5, 6, 8, 9, 10, 13 | Updated |
| [visionclaw/16-interaction-drag-pin-layout](../diagrams/visionclaw/16-interaction-drag-pin-layout.md) | 2, 3, 5, 6, 8 | Updated |
| [visionclaw/17-xr-presence-crate](../diagrams/visionclaw/17-xr-presence-crate.md) | 1, 2, 3, 6 | Updated |
| [visionclaw/18-analytics-support-handlers](../diagrams/visionclaw/18-analytics-support-handlers.md) | 1, 3, 4, 6, 7 | Updated |
| [visionclaw/19-visibility-gate-and-metadata-scrub](../diagrams/visionclaw/19-visibility-gate-and-metadata-scrub.md) | 1, 2, 3, 4, 5, 6, 7 | Rewritten |
| [visionclaw/20-ontology-pipeline-oxigraph-whelk](../diagrams/visionclaw/20-ontology-pipeline-oxigraph-whelk.md) | 6, 8, 16 | Updated |
| [visionclaw/21-corpus-ingest-and-vault](../diagrams/visionclaw/21-corpus-ingest-and-vault.md) | 1, 3, 13, 14 | Updated |
| [visionclaw/22-data-authority-provenance-erasure](../diagrams/visionclaw/22-data-authority-provenance-erasure.md) | 1, 4, 5, 10, 12, 13, 14 | Updated |
| [visionclaw/23-identifiers-urn-did-sha12](../diagrams/visionclaw/23-identifiers-urn-did-sha12.md) | 2, 4, 7, 9, 10 | Updated |
| [visionclaw/24-acsp-decision-elevation](../diagrams/visionclaw/24-acsp-decision-elevation.md) | 12, 14 | Updated |
| [visionclaw/25-insight-kpi-nlq-semantics](../diagrams/visionclaw/25-insight-kpi-nlq-semantics.md) | 2, 4, 13, 14 | Updated |
| [visionclaw/26-solid-pod-and-jss](../diagrams/visionclaw/26-solid-pod-and-jss.md) | 1, 2, 3, 4, 5, 7, 9, 12 | Updated |
| [visionclaw/27-agent-integration-mcp-relay](../diagrams/visionclaw/27-agent-integration-mcp-relay.md) | 3, 5, 11, 13 | Updated |
| [visionclaw/28-external-services](../diagrams/visionclaw/28-external-services.md) | 2, 5 | Updated |
| [visionclaw/30-client-boot-and-state](../diagrams/visionclaw/30-client-boot-and-state.md) | 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13 | Rewritten |
| [visionclaw/31-client-graph-render-pipeline](../diagrams/visionclaw/31-client-graph-render-pipeline.md) | 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15 | Updated |
| [visionclaw/32-client-websocket-and-binary](../diagrams/visionclaw/32-client-websocket-and-binary.md) | 1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 15, 16, 17 | Rewritten |
| [visionclaw/33-client-auth-and-identity](../diagrams/visionclaw/33-client-auth-and-identity.md) | 1, 2, 3, 5, 8, 9 | Updated |
| [visionclaw/34-client-features](../diagrams/visionclaw/34-client-features.md) | 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 18, 19 | Updated |
| [visionclaw/36-godot-xr-client](../diagrams/visionclaw/36-godot-xr-client.md) | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 18, 19, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31 | Updated |
| [visionclaw/37-browser-xr-and-desktop-input](../diagrams/visionclaw/37-browser-xr-and-desktop-input.md) | 8, 11 | Updated |
| [visionclaw/38-xr-memory-cloud-internals](../diagrams/visionclaw/38-xr-memory-cloud-internals.md) | 6, 9 | Updated |
| [visionclaw/39-codescape](../diagrams/visionclaw/39-codescape.md) | 1, 2, 5, 8, 9 | Updated |
| [visionclaw/40-xr-two-backends-capability-gating](../diagrams/visionclaw/40-xr-two-backends-capability-gating.md) | 1, 2, 3 | Updated |
| [visionclaw/41-proposal-construction-and-consumer-scope](../diagrams/visionclaw/41-proposal-construction-and-consumer-scope.md) | 2, 4 | Updated |
| [visionclaw/42-codescape-command-policy-and-runtime-artefacts](../diagrams/visionclaw/42-codescape-command-policy-and-runtime-artefacts.md) | 3 | Updated |
| [visionclaw/44-xr-concurrent-backend-connections](../diagrams/visionclaw/44-xr-concurrent-backend-connections.md) | 1, 4 | Updated |
| [visionclaw/46-spatial-volume-fit-and-link-budget](../diagrams/visionclaw/46-spatial-volume-fit-and-link-budget.md) | 2 | Updated |
| [visionclaw/47-portal-entry-and-scaled-walkthrough](../diagrams/visionclaw/47-portal-entry-and-scaled-walkthrough.md) | 1, 3 | Updated |
| [visionclaw/48-dataspace-federation-prerequisites](../diagrams/visionclaw/48-dataspace-federation-prerequisites.md) | 1, 2 | Updated |
| [visionclaw/49-room-admission](../diagrams/visionclaw/49-room-admission.md) | 1, 2, 3 | Updated |
| [visionclaw/50-deferred-space-voice](../diagrams/visionclaw/50-deferred-space-voice.md) | 1, 2, 3 | Updated |
| [visionclaw/51-xr-visual-budget-and-engine-gates](../diagrams/visionclaw/51-xr-visual-budget-and-engine-gates.md) | 2, 5, 7, 8 | Updated |
| [visionclaw/52-drag-holds-and-observation-gates](../diagrams/visionclaw/52-drag-holds-and-observation-gates.md) | 1, 2, 3, 5, 6, 7 | Updated |
| [visionclaw/53-xr-grab-lifetimes-and-input](../diagrams/visionclaw/53-xr-grab-lifetimes-and-input.md) | 1, 3, 4, 5, 6 | Updated |
| [visionclaw/54-layout-mode-step-cadence-and-settle](../diagrams/visionclaw/54-layout-mode-step-cadence-and-settle.md) | 1, 4, 5 | Updated |
| [visionclaw/55-payment-authentication](../diagrams/visionclaw/55-payment-authentication.md) | 1, 2 | Updated |
| [visionclaw/56-client-explore-layer](../diagrams/visionclaw/56-client-explore-layer.md) | 1, 2, 5, 6, 7, 8, 9, 10, 11 | Updated |
| [visionclaw/57-control-centre-ia-and-drawer](../diagrams/visionclaw/57-control-centre-ia-and-drawer.md) | 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12 | Updated |
| [visionclaw/58-corpus-page-to-gpu-edge](../diagrams/visionclaw/58-corpus-page-to-gpu-edge.md) | 3 | Updated |
| [visionclaw/59-force-terms-and-where-configured](../diagrams/visionclaw/59-force-terms-and-where-configured.md) | 1, 2 | Updated |
| [visionclaw/60-gpu-buffer-lifecycle-and-kernel-harness](../diagrams/visionclaw/60-gpu-buffer-lifecycle-and-kernel-harness.md) | 1, 2, 4, 5 | Updated |
| [visionclaw/61-reasoner-and-node-thinning-switches](../diagrams/visionclaw/61-reasoner-and-node-thinning-switches.md) | 3 | Updated |
| [visionclaw/62-sqlite-and-oxigraph-backup-at-bc6ac309e](../diagrams/visionclaw/62-sqlite-and-oxigraph-backup-at-bc6ac309e.md) | 1, 2 | Updated |
| [visioncraft/02-method-lifecycle-expectation-to-gate](../diagrams/visioncraft/02-method-lifecycle-expectation-to-gate.md) | 3 | Updated |
| [visioncraft/04-ci-release-and-diagram-gates](../diagrams/visioncraft/04-ci-release-and-diagram-gates.md) | 3 | Updated |
| [visionflow/01-repo-composition-and-canon](../diagrams/visionflow/01-repo-composition-and-canon.md) | 6, 13, 14 | Updated |
| [visionflow/02-website-build-and-deploy](../diagrams/visionflow/02-website-build-and-deploy.md) | 3, 10 | Updated |
| [visionflow/03-estate-health](../diagrams/visionflow/03-estate-health.md) | 13 | Updated |
| [visionflow/04-dream-cycle-integration](../diagrams/visionflow/04-dream-cycle-integration.md) | 1, 5, 9 | Updated |
| [visionflow/05-governance-gates](../diagrams/visionflow/05-governance-gates.md) | 9, 13 | Updated |
| [visionflow/06-diagram-tooling](../diagrams/visionflow/06-diagram-tooling.md) | 8, 9, 16 | Updated |
| [visionflow/07-pitch-presentation-reports](../diagrams/visionflow/07-pitch-presentation-reports.md) | 1 | Updated |
| [visiongraph/01-vault-structure-and-contract](../diagrams/visiongraph/01-vault-structure-and-contract.md) | 5 | Updated |
| [visiongraph/05-invariants-register](../diagrams/visiongraph/05-invariants-register.md) | 4 | Updated |
| [visiongraph/06-shipping-explorer-duplication](../diagrams/visiongraph/06-shipping-explorer-duplication.md) | 3 | Updated |
| [visiontouch-rs/07-estate-position-and-future-visionclaw-grab-path](../diagrams/visiontouch-rs/07-estate-position-and-future-visionclaw-grab-path.md) | 1, 3 | Updated |
| [vitrine-object-sidecar/01-boundary-file-contract-and-code-map](../diagrams/vitrine-object-sidecar/01-boundary-file-contract-and-code-map.md) | 1 | Updated |
| [wasmvowl/04-build-test-ci-and-deploy](../diagrams/wasmvowl/04-build-test-ci-and-deploy.md) | 2 | Updated |
