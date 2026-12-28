# Agentbox archive

Agentbox is fully retired. The diagrams here document historical implementations and their old integration contracts. They do not describe a running service. Use [active coverage](../../COVERAGE.md) for the current catalogue.

The 47 original topic files below retain their exact bytes from VisionFlow `88772e4`. The accompanying 52 interface panels retain the exact Mermaid text from `cd913ef`. These 484 diagrams are outside active diagram counts. Original relative references assume the former topic locations. The local `docs/diagrams/agentbox` path remains available as a compatibility link.

## Original topics

| ID | Topic | Diagrams |
|---|---|---:|
| [AB-01](01-nix-flake-composition.md) | Nix flake composition and apply-class gates | 10 |
| [AB-02](02-boot-sequence-and-readiness.md) | Boot sequence, supervision tree and readiness | 6 |
| [AB-03](03-management-api-request-lifecycle.md) | Management API request lifecycle and route table | 19 |
| [AB-04](04-adapter-spine.md) | Five-slot adapter spine, dispatch middleware and connect lifecycle | 17 |
| [AB-05](05-manifest-gates-and-cli.md) | Manifest gate catalogue, vault path authority and the agentbox.sh CLI | 13 |
| [AB-06](06-sidecars-and-compose-overlays.md) | Compose overlays, sidecar topology and the loopback-publish invariant | 14 |
| [AB-07](07-daemons-reapers-cron-backups.md) | Daemon classes, argv-boundary reaping, cron and backups | 11 |
| [AB-08](08-hooks-pipeline.md) | Claude Code hook pipeline and its handlers | 7 |
| [AB-09](09-mcp-servers-catalogue.md) | MCP registry, boot projector and the server catalogue | 7 |
| [AB-10](10-ingress-nip98-proxy-and-aoe.md) | Ingress — nip98-proxy named operator routes and the session socket | 13 |
| [AB-11](11-identity-did-mandate-authority.md) | Identity — DID, URN, mandate, authority | 16 |
| [AB-12](12-tab0-bridge-and-interaction-plane.md) | tab0-bridge and the interaction plane | 12 |
| [AB-13](13-nostr-relay-gateway-bridge-mirror.md) | Nostr — relay, gateway, pod bridge, session mirror | 16 |
| [AB-14](14-governance-journal-actions-approvals.md) | Governance — journal, action pipeline, approvals | 15 |
| [AB-15](15-capability-gating-spend-consultants.md) | Capability gating, spend caps and consultants | 17 |
| [AB-16](16-secrets-custody-seccomp-profiles.md) | Secrets custody, seccomp and runtime profiles | 15 |
| [AB-17](17-agent-events-and-provenance-bridge.md) | Agent events and the BC20 provenance bridge | 8 |
| [AB-20](20-ruvector-memory-path.md) | RuVector memory path — every MCP memory tool end to end | 13 |
| [AB-21](21-learning-loop.md) | Learning loop — capture, judge, distil, consume | 10 |
| [AB-22](22-skills-and-routing.md) | Skills estate — discovery, lint gate, the live router, harness and colloquy MCP bridges | 12 |
| [AB-23](23-dream-engine.md) | Dream machine — the adapter, the extracted core and the nightly path | 14 |
| [AB-24](24-loom-facade.md) | Ontology Loom facade and the model-swap seam | 14 |
| [AB-25](25-ontology-tools-and-governed-writes.md) | Ontology tools and governed writes | 5 |
| [AB-26](26-headroom-beads-spawn-brain.md) | Headroom compression, the beads work-DAG, typed spawn and RuvNet grounding | 11 |
| [AB-27](27-media-gpu-capability-services.md) | Media and GPU capability services — manifest-gated dispatch | 14 |
| [AB-28](28-agentbox-services-and-manifest-binary.md) | Agentbox service crates and the manifest binary | 11 |
| [AB-29](29-metaharness-router-console.md) | Metaharness router console — phase 0 on the agentbox-sessions plane | 9 |
| [AB-30](30-supporting-services-secret-backup-setup-https-bridge.md) | Supporting services — secret-backup, setup server, https-bridge | 3 |
| [AB-31](31-sovereign-settlement.md) | Sovereign settlement over sidestr sidechains — the PRD-024 design and its eight decisions | 7 |
| [AB-32](32-sidechain-root-seal.md) | The first seal — sidestr:dreamlab, its sealed document, key custody, block file and parent node | 6 |
| [AB-33](33-sidestr-crates.md) | sidestr crates moved to sidestr-rs — the pointer, the AGPL consumption boundary, and the chain instance agentbox keeps | 2 |
| [AB-34](34-sidestr-interim-producer-and-mirror.md) | The supervised producer, mirror and faucet — announce, the mirror trust rule, and relays as the registry | 7 |
| [AB-35](35-sidestr-level-2-consensus.md) | Level 2 — q against k, authorise then finalise, and the signer service outside the restore domain | 5 |
| [AB-36](36-role-isolation-and-identity-port.md) | Role isolation and the identity port | 9 |
| [AB-37](37-mesh-signer-and-recovery.md) | Proposed mesh signer and current recovery boundaries | 4 |
| [AB-38](38-video-measurements-and-provider-boundaries.md) | Video measurements and provider qualification boundaries | 4 |
| [AB-39](39-session-reconciliation-and-delivery.md) | Session reconciliation and delivery boundaries | 6 |
| [AB-40](40-relay-signature-rejection.md) | Relay signature rejection and governance dispatch | 1 |
| [AB-41](41-process-governance-and-dream-repairs.md) | Process identity, promotion and Dream adapter repairs | 3 |
| [AB-42](42-custody-callers-and-consumer-pins.md) | Typed custody callers and immutable consumer sources | 3 |
| [AB-43](43-dream-night-archive-and-review-record.md) | Dream night archive and the human review record — durable artefacts, review import, locked ledger fills | 4 |
| [AB-44](44-dream-adapter-selection-decisions-and-delivery-limits.md) | Dream adapter — finding selection, providers, forum decisions, signing and delivery limits | 12 |
| [AB-45](45-boot-readiness-lifecycle-profiles-and-seccomp.md) | Boot readiness, program lifecycle, tmux layout, profile isolation and seccomp | 7 |
| [AB-46](46-boot-mcp-hub-session-plane-and-role-isolation.md) | Boot — PID1 and bootstrap seal, shared MCP hub, session plane, launch contract, reconciliation and role isolation | 8 |
| [AB-47](47-agentbox-sh-cli-dispatch-ruvector-health-and-model-router.md) | The agentbox.sh CLI — dispatch, ruvector, health and model-router | 4 |
| [AB-48](48-hook-handler-scripts-and-shared-helpers.md) | Hook handler scripts — adapter, trust-seed, brain-ground, publishers, trajectory recorder and shared helpers | 6 |
| [AB-49](49-manifest-gate-families-at-ca07b59.md) | Manifest gate families at agentbox ca07b59 — successors to AB-05.13 and AB-05.17 | 2 |

## Historical interfaces

These extracts retain the originating topic's source list and revision context. Read IDs at the archived revision. In particular, the old VC-35.12 describes Agentbox speech hosting. VC-35.15 describes the current engine launcher.

| Original topic | Archived IDs |
|---|---|
| [estate/01-estate-topology.md](interfaces/estate-01-estate-topology.md) | ES-01.7, ES-01.5, ES-01.8 |
| [estate/02-agent-events-agentbox-to-visionclaw.md](interfaces/estate-02-agent-events-agentbox-to-visionclaw.md) | ES-02.1, ES-02.7, ES-02.10, ES-02.11 |
| [estate/03-cross-repo-federation-contract.md](interfaces/estate-03-cross-repo-federation-contract.md) | ES-03.3, ES-03.5, ES-03.7, ES-03.8, ES-03.9 |
| [estate/04-identity-mesh-did-nostr.md](interfaces/estate-04-identity-mesh-did-nostr.md) | ES-04.4, ES-04.6, ES-04.5, ES-04.7 |
| [estate/05-governance-loop-across-estate.md](interfaces/estate-05-governance-loop-across-estate.md) | ES-05.6, ES-05.7, ES-05.9, ES-05.11, ES-05.15 |
| [estate/06-loom-and-email-privacy-path.md](interfaces/estate-06-loom-and-email-privacy-path.md) | ES-06.7, ES-06.11, ES-06.10 |
| [estate/07-memory-and-embedding-estate.md](interfaces/estate-07-memory-and-embedding-estate.md) | ES-07.2, ES-07.3, ES-07.7, ES-07.9, ES-07.10, ES-07.11 |
| [estate/08-solid-pod-estate.md](interfaces/estate-08-solid-pod-estate.md) | ES-08.2, ES-08.8, ES-08.10 |
| [estate/09-build-deploy-and-ci-estate.md](interfaces/estate-09-build-deploy-and-ci-estate.md) | ES-09.10, ES-09.15, ES-09.16, ES-09.17, ES-09.22, ES-09.24, ES-09.18, ES-09.20 |
| [estate/10-deployment-and-security-profiles.md](interfaces/estate-10-deployment-and-security-profiles.md) | ES-10.8, ES-10.10, ES-10.12, ES-10.11 |
| [estate/13-governance-delivery-and-expiry.md](interfaces/estate-13-governance-delivery-and-expiry.md) | ES-13.2 |
| [nostr-rust-forum/21-subkey-parity-and-identity-lifecycle.md](interfaces/nostr-rust-forum-21-subkey-parity-and-identity-lifecycle.md) | NF-21.3 |
| [ontomark/07-governed-create-and-amend.md](interfaces/ontomark-07-governed-create-and-amend.md) | OM-07.1 |
| [sidestr-rs/01-workspace-oracles-and-live-boundary.md](interfaces/sidestr-rs-01-workspace-oracles-and-live-boundary.md) | SR-01.4 |
| [visionclaw/35-voice-end-to-end.md](interfaces/visionclaw-35-voice-end-to-end.md) | VC-35.12 |
| [visioncraft/05-browser-wasm-default-and-agentbox-consumption.md](interfaces/visioncraft-05-browser-wasm-default-and-agentbox-consumption.md) | VK-05.1, VK-05.2 |

## Additional records

These interfaces from `88772e4` carry Agentbox citations and have different Mermaid text from the extracts above. The [six estate topics](../estate/) preserve their original integration diagrams in full.

| Original topic | Archived IDs |
|---|---|
| [dream-engine/01-crates-licence-boundary-and-estate-status.md](interfaces/88772e4-dream-engine-01-crates-licence-boundary-and-estate-status.md) | DE-01.2 |
| [dreamlab-ai-website/08-nightly-seo-watch.md](interfaces/88772e4-dreamlab-ai-website-08-nightly-seo-watch.md) | DW-08.1 |
| [dreamlab-ai-website/10-poker-tables-credit-and-recovery.md](interfaces/88772e4-dreamlab-ai-website-10-poker-tables-credit-and-recovery.md) | DW-10.1 |
| [dreamlab-ai-website/12-poker-settlement-repairs.md](interfaces/88772e4-dreamlab-ai-website-12-poker-settlement-repairs.md) | DW-12.1 |
| [dreamlab-ai-website/13-poker-operator-alerts-and-the-de31aaa-pin.md](interfaces/88772e4-dreamlab-ai-website-13-poker-operator-alerts-and-the-de31aaa-pin.md) | DW-13.1, DW-13.3 |
| [estate/04-identity-mesh-did-nostr.md](interfaces/88772e4-estate-04-identity-mesh-did-nostr.md) | ES-04.1, ES-04.5 |
| [estate/07-memory-and-embedding-estate.md](interfaces/88772e4-estate-07-memory-and-embedding-estate.md) | ES-07.1 |
| [estate/08-solid-pod-estate.md](interfaces/88772e4-estate-08-solid-pod-estate.md) | ES-08.1, ES-08.2, ES-08.12, ES-08.13 |
| [estate/09-build-deploy-and-ci-estate.md](interfaces/88772e4-estate-09-build-deploy-and-ci-estate.md) | ES-09.16, ES-09.18 |
| [estate/10-deployment-and-security-profiles.md](interfaces/88772e4-estate-10-deployment-and-security-profiles.md) | ES-10.8, ES-10.10, ES-10.11 |
| [nostr-rust-forum/26-sealed-history-migration-and-reader-contracts.md](interfaces/88772e4-nostr-rust-forum-26-sealed-history-migration-and-reader-contracts.md) | NF-26.6 |
| [ontomark/00-anomaly-register-and-reconciliation.md](interfaces/88772e4-ontomark-00-anomaly-register-and-reconciliation.md) | OM-00.5 |
| [ontomark/06-machine-scope-and-ingest-contract.md](interfaces/88772e4-ontomark-06-machine-scope-and-ingest-contract.md) | OM-06.5 |
| [visionclaw/05-handlers-governance-and-identity.md](interfaces/88772e4-visionclaw-05-handlers-governance-and-identity.md) | VC-05.7 |
| [visionclaw/22-data-authority-provenance-erasure.md](interfaces/88772e4-visionclaw-22-data-authority-provenance-erasure.md) | VC-22.3 |
| [visionclaw/23-identifiers-urn-did-sha12.md](interfaces/88772e4-visionclaw-23-identifiers-urn-did-sha12.md) | VC-23.6 |
| [visionclaw/24-acsp-decision-elevation.md](interfaces/88772e4-visionclaw-24-acsp-decision-elevation.md) | VC-24.13 |
| [visionclaw/28-external-services.md](interfaces/88772e4-visionclaw-28-external-services.md) | VC-28.7, VC-28.9, VC-28.10 |
| [visionclaw/39-codescape.md](interfaces/88772e4-visionclaw-39-codescape.md) | VC-39.7 |
| [visionflow/08-compatibility-and-dependency-direction.md](interfaces/88772e4-visionflow-08-compatibility-and-dependency-direction.md) | VF-08.1 |
