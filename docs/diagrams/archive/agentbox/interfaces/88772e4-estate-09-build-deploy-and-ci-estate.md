---
id: ES-09
title: Build, deploy and CI estate — source to running container, every gate
area: estate
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [agentbox:ADR-2153, visionclaw:ADR-2148, visionclaw:ADR-2147, visionclaw:ADR-2143, visionclaw:ADR-2008, visionclaw:ADR-2037, agentbox:ADR-2013, agentbox:ADR-2028, agentbox:ADR-2039, agentbox:ADR-2056, agentbox:ADR-2082, agentbox:ADR-2083, agentbox:ADR-2085, agentbox:ADR-2091, agentbox:ADR-2092, agentbox:ADR-2093, agentbox:ADR-2094, visionclaw:ADR-2086, visionclaw:ADR-2119, agentbox:ADR-2122]
sources:
  - ../project/Dockerfile.unified
  - ../project/Dockerfile.production
  - ../project/supervisord.dev.conf
  - ../project/supervisord.production.conf
  - ../project/docker-compose.unified.yml
  - ../project/docker-compose.cloudflared.yml
  - ../project/nginx.dev.conf
  - ../project/nginx.production.conf
  - ../project/nginx.conf
  - ../project/scripts/dev-entrypoint.sh
  - ../project/scripts/rust-backend-wrapper.sh
  - ../project/scripts/prod-entrypoint.sh
  - ../project/scripts/production-startup.sh
  - ../project/docs/adr/ADR-2037-production-build-excludes-dev-auth.md
  - ../project/docs/adr/ADR-2086-ci-gate-dev-auth-excluded-from-release.md
  - ../project/src/main.rs
  - ../project/src/utils/auth.rs
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/docs/adr/ADR-2119-prod-ingress-is-declared-lan-or-tunnel.md
  - ../project/.gitmodules
  - ../project/agentbox/flake.nix
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/management-api/lib/system-manifest.js
  - ../project/.github/workflows/ci.yml
  - ../project/.github/workflows/docs-ci.yml
  - ../project/.github/workflows/ontology-publish.yml
  - ../project/.github/workflows/xr-godot-ci.yml
  - ../project/agentbox/.github/workflows/invariants.yml
  - ../project/agentbox/.github/workflows/ci.yml
  - ../project/agentbox/.github/workflows/contract-tests.yml
  - ../project/agentbox/.github/workflows/manifest-validate.yml
  - ../project/agentbox/.github/workflows/flake-check.yml
  - ../project/agentbox/.github/workflows/secret-scan.yml
  - ../project/agentbox/.github/workflows/shellcheck.yml
  - ../project/agentbox/.github/workflows/image-scan.yml
  - ../project/agentbox/.github/workflows/deepsec.yml
  - ../project/agentbox/.github/workflows/tui-tests.yml
  - ../project/agentbox/.github/workflows/build-multi-arch.yml
  - ../project/agentbox/.github/workflows/nix-flake-update.yml
  - ../project/agentbox/.github/workflows/release.yml
  - ../project/agentbox/.github/workflows/adr-checker.yml
  - ../project/agentbox/.github/workflows/security-vex.yml
  - ../project/build.rs
  - ../project/src/uri/mod.rs
  - ../project/src/uri/federation-kinds.json
  - docs/diagrams/agentbox-to-stratum.md
  - ../project/agentbox/scripts/ci/check-ports-loopback.sh
  - ../project/agentbox/scripts/ci/check-ports-loopback.mjs
  - ../project/agentbox/scripts/ci/check-no-logseq-paths.sh
  - ../project/scripts/adr-index-gen.js
  - ../project/scripts/adr-ratchet.sh
  - ../project/agentbox/scripts/adr-ratchet.sh
  - ../project/scripts/ontology/pack-pod-resources.py
  - ../project/scripts/launch.sh
  - ../project/scripts/start.sh
  - ../project/agentbox/.github/workflows/browsercontainer.yml
  - ../project/agentbox/tests/runtime-contract/README.md
  - ../project/agentbox/tests/sovereign/identity-port.node-test.js
  - ../project/agentbox/tests/sovereign/g5-key-split.node-test.js
  - ../project/agentbox/tests/sovereign/role-secret.node-test.js
  - ../project/agentbox/tests/config/role-isolation-rehearsal.test.sh
  - ../project/agentbox/tests/config/sidechain-producer-baked.test.sh
  - ../project/agentbox/services/nostr-pod-bridge/tests/identity_port.rs
  - ../project/agentbox/services/nostr-pod-bridge/tests/role_isolation.rs
  - ../project/agentbox/scripts/ci/env-secret-inventory.js
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
  - ../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md
  - ../project/agentbox/docs/adr/ADR-2013-loopback-publish-except-9096.md
  - ../project/agentbox/docker-compose.system-one.yml
aliases:
  ES-09.20: ES-09.25
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## ES-09.16 agentbox contract-tests.yml — adapter contract suites
> **Superseded** by ES-21.3 at 1cef320 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant GH as PR touching adapters, the sovereign signer,<br/>role-secret and sidechain paths<br/>contract-tests.yml:5-55
    participant C as contract job<br/>contract-tests.yml:117
    participant CU as custody job (ADR-2122)<br/>contract-tests.yml:197

    GH->>C: setup Node 22 (matches runtime image) :125-130
    C->>C: npm ci in management-api/ contract-tests.yml:134<br/>and repo-root npm ci --ignore-scripts contract-tests.yml:141
    C->>C: npx jest ../tests/contract/ --testPathPatterns contract filename filter<br/>contract-tests.yml:145 (plural since jest 30 dropped the singular flag, 23e5818a6)
    C->>C: node:test - chain identity route, pods signer as the sovereign identity,<br/>the ROLE-SECRET loader and its consumers (custody W2), the sidestr<br/>rail, sidechain tip-age and witness - contract-tests.yml:149-181
    C->>C: upload contract-test-results artifact contract-tests.yml:183-189
    Note over C: every durable-state integration rides one of five<br/>adapter slots (beads, pods, memory, events, orchestrator)<br/>and must pass tests/contract/ for all implementation classes
    GH->>CU: nostr-pod-bridge, custody config, role-accounts, the<br/>rehearsal and the identity-port test are trigger paths :42-55
    CU->>CU: rebuilds the layout lib/nostr-pod-bridge.nix pins: agentbox<br/>plus the nostr-rust-forum and solid-pod-rs siblings at their<br/>forumRev/solidRev revisions :210-229
    CU->>CU: cargo test --locked services/nostr-pod-bridge - the identity port<br/>(transport, SO_PEERCRED ACL, receipts) and the Rust role-isolation<br/>readers - contract-tests.yml:255-257
    CU->>CU: builds the bridge binary and runs the JS identity-port end to end,<br/>failing on any skip :259-270
    CU->>CU: role-isolation rehearsal decides correctly against a scratch root<br/>with fake /proc, supervisorctl, stat, docker, sudo and curl :276-277
    Note over C,CU: resolved 2026-10-03 (by 6466e3931): the role-secret loader suite<br/>that invariants.yml points at now runs here - contract-tests.yml:163-165<br/>- and the custody job executes the identity port and the rehearsal<br/>that previously ran only on a developer's box. see ES-09.24
```

## ES-09.18 agentbox ci.yml aggregate gate, and the structurally-identical workflow family
> **Superseded** by ES-21.3 at 1cef320 (frozen at 59b1aca).
```mermaid
sequenceDiagram
    autonumber
    participant GH as PR / push main<br/>agentbox/.github/workflows/ci.yml:15-20
    participant AGG as ci-passed job<br/>agentbox/.github/workflows/ci.yml:31

    GH->>AGG: wait-on-check-action, poll every 20s :40-44
    AGG->>AGG: require ShellCheck error, gitleaks,<br/>agentbox config validate + TUI round-trip :50
    alt all required checks succeed or skipped
        AGG->>GH: CI passed :53-56
    else any required check fails
        AGG->>GH: aggregate gate fails, branch protection blocks merge
    end
    Note over AGG: structurally-identical family (each is its own workflow<br/>file, one job, checkout+setup+run+upload pattern) —<br/>flake-check.yml (Nix eval x86_64/aarch64, statix lint)<br/>secret-scan.yml (gitleaks), shellcheck.yml (severity matrix)<br/>image-scan.yml (Trivy HIGH/CRITICAL gate + SBOM CycloneDX/SPDX)<br/>deepsec.yml (deepsec-gate against PR diff, Anthropic route)<br/>tui-tests.yml (cargo clippy+test services/agentbox-manifest)<br/>build-multi-arch.yml (Nix image build, GHCR push, manifest list)<br/>nix-flake-update.yml (scheduled flake update, branch always pushed with<br/>GITHUB_TOKEN, PR opened only if NIX_FLAKE_UPDATE_TOKEN is set, else a<br/>tracking issue — org disallows Actions-created PR approval)<br/>release.yml (CHANGELOG-derived GitHub Release body)
    Note over AGG: resolved: the stale copy of the pre-2026-09-06 VisionClaw ontology-publish.yml<br/>is deleted (agentbox 7b2811272) and absent at this stamp. Two workflows<br/>outside this family are new: adr-checker.yml (the canonical ledger checker's<br/>consumer contract) and security-vex.yml (VEX contracts, pull requests only)
```
