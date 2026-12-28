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
  - ../project/env.example
  - ../project/src/uri/mod.rs
  - ../project/agentbox/schema/federation-kinds.json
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
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-09.10 agentbox flake rebuild gate, and the submodule pointer-bump flow
```mermaid
flowchart TB
    subgraph FLAKE["agentbox/flake.nix — image composition"]
        NIXPKG["Nix package set<br/>e.g. toolchains.ruflo gate agentbox/flake.nix:583"]
        SUPTEXT["supervisorText string<br/>agentbox/flake.nix:2861, agentbox/flake.nix:2892,<br/>agentbox/flake.nix:2908<br/>program blocks e.g. management-api, bootstrap-seal"]
        SUPWRITE["writeText supervisord.conf, asserting no JSS_ variable leaked<br/>agentbox/flake.nix:4244-4249"]
    end
    subgraph TOML["agentbox/agentbox.toml — RUNNING config, not a template"]
        GATEKEY["gate key e.g. interaction_plane.enabled, now rebuild-class (ADR-2153)<br/>agentbox.toml:2190-2191, catalogue entry system-manifest.js:74-75"]
    end
    subgraph MANIFEST["agentbox/management-api/lib/system-manifest.js"]
        CATALOGUE["CATALOGUE entry<br/>system-manifest.js:39<br/>gate, service, apply_class"]
        APPLYCLASS["APPLY_CLASSES:<br/>live system-manifest.js:28, boot system-manifest.js:29,<br/>rebuild system-manifest.js:30<br/>ADR-039 apply-class taxonomy"]
    end

    GATEKEY -->|"read at eval time"| NIXPKG
    GATEKEY -->|"read at eval time"| SUPTEXT
    NIXPKG --> SUPWRITE
    SUPTEXT --> SUPWRITE
    GATEKEY -.->|"catalogue entry documents the SAME gate"| CATALOGUE
    CATALOGUE --> APPLYCLASS

    RULE["rule (agentbox CLAUDE.md, project CLAUDE.md):<br/>adding a gate means gating BOTH the Nix package<br/>set AND the supervisor block, plus a catalogue<br/>entry with an honest apply-class"]
    NIXPKG -.-> RULE
    SUPTEXT -.-> RULE
    CATALOGUE -.-> RULE

    REBUILD["./agentbox.sh rebuild (host tmux tab 6 only)"]
    SUPWRITE --> REBUILD
    REBUILD --> IMAGE["new agentbox image, apply_class rebuild changes take effect"]

    subgraph SUBMOD["VisionClaw submodule pointer-bump"]
        GITMODULES[".gitmodules:1-3<br/>submodule agentbox<br/>url github.com/DreamLab-AI/agentbox.git<br/>.gitmodules:4-6<br/>submodule codescape (ADR-2143 A5, its own repository)<br/>url github.com/DreamLab-AI/codescape"]
        SUBSTATUS["git submodule status<br/>ca5b4152a agentbox and e3b76f63e codescape at the stamped gitlinks<br/>a + prefix means the checkout differs from the index"]
        SUBUPDATE["cd agentbox and git checkout NEW_SHA<br/>then git add agentbox (records gitlink)"]
        SUBCOMMIT["git commit records new gitlink SHA<br/>in the VisionClaw superproject tree"]
    end
    GITMODULES --> SUBSTATUS
    SUBSTATUS --> SUBUPDATE
    SUBUPDATE --> SUBCOMMIT
    IMAGE -.->|"agentbox image built from the checked-out<br/>submodule commit, independent pin"| SUBSTATUS
    SKEW["DRIFT: the gitlink ca5b4152a at the VisionClaw stamp is 133 commits behind<br/>the agentbox stamp 3a2c5976 this topic reads agentbox files at, so what VisionClaw<br/>pins is older than what these panels describe"]
    SUBSTATUS -.-> SKEW
```

**Drift (submodule pin skew):** `.gitmodules` names the agentbox and codescape submodules (`../project/.gitmodules:1-6`). At the VisionClaw stamp the agentbox gitlink is `ca5b4152a`, 133 commits behind the agentbox stamp `3a2c5976` that this topic reads agentbox files at. A claim here about agentbox therefore describes a revision newer than the one VisionClaw checks out.

## ES-09.15 agentbox invariants.yml — security invariant gates including loopback-publish
```mermaid
sequenceDiagram
    autonumber
    participant GH as push or pull request touching compose, ADRs, the egress policy, entrypoint,<br/>management-api, lib, scripts, tests/security, flake, skills, mcp,<br/>schema or the manifest invariants.yml:6-118
    participant J as invariants job<br/>invariants.yml:128

    GH->>J: checkout fetch-depth 0 invariants.yml:135
    J->>J: runtime-delivery.test.cjs, non-disruptive preparation<br/>and scoped activation (ADR-2132) invariants.yml:146
    J->>J: check-seccomp.sh invariants.yml:149
    J->>J: check-nnp.sh (no-new-privileges) invariants.yml:152
    J->>J: check-ports-loopback.sh invariants.yml:155
    Note over J: ADR-2013: sweeps EVERY docker-compose*.yml via a real<br/>YAML parser (check-ports-loopback.mjs), replacing an<br/>awk line-walker that missed nested-mapping publishes
    Note over J: SANCTIONED allowlist: 9096 sovereign ingress and voice 8443/8444 only,<br/>check-ports-loopback.mjs:100-104. CHANGED 2026-11-17 (ADR-2013 amendment,<br/>ADR-2013-loopback-publish-except-9096.md:553): the seven browsercontainer, gui-tools and xr-runtime<br/>ports left the list and publish as AGENTBOX_SIDECAR_BIND defaulting to 127.0.0.1,<br/>check-ports-loopback.mjs:97-98. see ES-10.8
    Note over J: ADR-2013 remains partial for effective deployment and active-listener acceptance.<br/>Its current Decision covers normalised short and long syntax,<br/>aliases and merges, with unsupported forms refused.<br/>ADR-2013-loopback-publish-except-9096.md:36,149-152
    J->>J: check-listeners.test.mjs invariants.yml:158, the tests/security/**<br/>trigger path guards this gate's own unit tests
    J->>J: session-plane retirement test, AoE removed and no script attaches<br/>the operator client (scripts-never-switch-operator-tmux.test.mjs) invariants.yml:160-161
    J->>J: session-launch-contract (ADR-2153, live) invariants.yml:163-164, session-plane notify invariants.yml:166-167,<br/>then trust-seed invariants.yml:169-170, every seed resolves to a launch the pinned CLIs accept and every Claude config<br/>store a session reads is trusted
    J->>J: check-db-password.sh invariants.yml:173
    J->>J: check-secret-not-in-env.sh invariants.yml:176
    J->>J: custody W2 - env-secret-inventory --check and its unit<br/>tests, plus compose-role-env (W10) invariants.yml:183, invariants.yml:188, invariants.yml:190 - see ES-09.24
    J->>J: RC-X1-01 to RC-X1-07 runtime contracts, the real entrypoint<br/>functions against a scratch root - invariants.yml:197, invariants.yml:199, invariants.yml:201, invariants.yml:203,<br/>invariants.yml:205, invariants.yml:207, invariants.yml:209 - see ES-09.24
    J->>J: check-single-metrics.js invariants.yml:212
    J->>J: check-no-npx-latest.sh (ratchet) invariants.yml:215
    J->>J: lint-skills.sh invariants.yml:218
    J->>J: VisionCraft release source and host contract, which now also runs the visioncraft-deepsec, cutover and aqe config tests (the build-with-quality deepsec-gate unit test step is gone) invariants.yml:229-238
    J->>J: check-manifest-catalogue.js (ADR-039 gate-path parity) invariants.yml:245
    J->>J: ruflo-console bake + boot projection test invariants.yml:248
    J->>J: check-declared-vs-running against the dated runtime snapshot,<br/>plus its unit tests invariants.yml:255, invariants.yml:257
    J->>J: check-no-logseq-paths.sh invariants.yml:260
    Note over J: ADR-2028: vault.root is the single corpus path<br/>authority, greps for hard-coded workspace/logseq<br/>outside docs/archive and docs/adr exemptions
    J->>J: federation-fixture-check (ADR-2025) invariants.yml:267
    J->>J: protocol-registry-lint and its unit tests, kind rows<br/>owned and no collisions (ADR-2105) invariants.yml:272, invariants.yml:274
    J->>J: adr-index-gen.js docs/adr --check invariants.yml:282
    J->>J: adr-index-gen.js docs/adr --check-index (ADR-2001) invariants.yml:290
    J->>J: N-7 render-egress-register.js --check invariants.yml:297 - see ES-09.24
    J->>J: adr-ratchet self-test invariants.yml:300, evidence-gate self-test (VisionFlow ADR-2007) invariants.yml:303,<br/>then adr-ratchet.sh over the push range invariants.yml:305-308
    Note over J: the ratchet script is byte-identical to the host copy at both stamps<br/>(same sha256, agentbox/scripts/adr-ratchet.sh:45 carries the same 2026-10-20<br/>end date) so both ledgers run one rule. The copy at VisionClaw's agentbox<br/>gitlink ca5b4152a is byte-identical too. see ES-09.12
    J->>J: check-crate-licensing.sh invariants.yml:311
    Note over J: DRIFT resolved — the vault-frontmatter unit test step<br/>(node --test mcp/servers/lib/__tests__/*.test.js) is GONE:<br/>ADR-2107/ADR-2108 deleted the V2 frontmatter writer it gated<br/>along with the ontology write path. The workflow comment now names<br/>ontomark validate as the successor contract check, run against the<br/>corpus not a helper (invariants.yml:276-279).
```

**Open:** ADR-2153 has replaced Agent of Empires and is live, with implementation still recorded partial (`../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md:5-7`): the supervisor runs `[program:agentbox-sessions]` and no longer `aoe serve` (`../project/agentbox/flake.nix:3153`), and the invariants job runs the contract and notify steps (`../project/agentbox/.github/workflows/invariants.yml:163-167`) and the generalised regression guard is now named `scripts-never-switch-operator-tmux.test.mjs` (`../project/agentbox/.github/workflows/invariants.yml:160-161`).

## ES-09.16 agentbox contract-tests.yml — adapter contract suites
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
    Note over C,CU: RESOLVED 2026-10-03 (by 6466e3931): the role-secret loader suite<br/>that invariants.yml points at now runs here - contract-tests.yml:163-165<br/>- and the custody job executes the identity port and the rehearsal<br/>that previously ran only on a developer's box. see ES-09.24
```

## ES-09.17 agentbox manifest-validate.yml — config validator and TUI round-trip
```mermaid
sequenceDiagram
    autonumber
    participant GH as PR touching agentbox.toml, schema, the manifest crate, tests/config,<br/>config/sidechain, config/role-accounts.json, config/lib, the entrypoint<br/>manifest-validate.yml:18-32
    participant V as validate job<br/>manifest-validate.yml:64

    GH->>V: setup Node 20, Python 3.11, Rust stable manifest-validate.yml:71-89
    V->>V: cargo build --release services/agentbox-manifest manifest-validate.yml:92
    V->>V: node agentbox-config-validate.js agentbox.toml manifest-validate.yml:98
    loop each tests/tui/fixtures/valid-*.toml
        V->>V: agentbox-manifest tui-read fixture -> state.json manifest-validate.yml:109
        V->>V: agentbox-manifest tui-write state.json -> out.toml manifest-validate.yml:110
        V->>V: agentbox-config-validate.js out.toml manifest-validate.yml:111
    end
    loop each tests/tui/fixtures/invalid-*.toml
        V->>V: assert failure with the expected E-code manifest-validate.yml:115-130
    end
    V->>V: assert JSON Schema well-formed manifest-validate.yml:133
    V->>V: CAD launcher policy and wheel lock, then supervised Python path<br/>static runner checks, image-dependent behaviour skips<br/>manifest-validate.yml:135-141
    V->>V: ADR-2122 - the two supervisor configs cannot drift, the /run/secrets<br/>delivery tree, at-rest custody migrate/revert, and flag off boots as<br/>today manifest-validate.yml:143-166 - see ES-09.24.<br/>Between them, new: the NIP-98 door fails closed without its boot config (W3-05, ADR-2210) :150-153
    V->>V: sidechain-genesis.test.sh — document invariants, P21<br/>mainnet gate, no-key-in-git (ADR-2103) manifest-validate.yml:168-171
    V->>V: mirror chain-event, producer parent gates, catalogue gates and<br/>mirror retry, the dream-inbox reminder manifest-validate.yml:173-188
    V->>V: assert all W-codes route to warnings manifest-validate.yml:190-202
    V->>V: assert E021 fires when exception block missing manifest-validate.yml:204-222
    Note over V: same validator the TUI runs on every section<br/>transition and the flake evaluator runs at build time
```

## ES-09.22 The agentbox invariants gate grew six checks, and each one names the record it enforces
```mermaid
flowchart TB
    TRIG["push or PR touching compose, ADRs, entrypoint, management-api,<br/>lib, scripts, tests/security, flake.nix, skills, mcp, schema<br/>or the manifest<br/>agentbox/.github/workflows/invariants.yml:6-118"]
    JOB["the single invariants job<br/>agentbox/.github/workflows/invariants.yml:128"]
    TRIG --> JOB

    subgraph SKILLS["Skill-estate gates — required before a rebuild"]
        S1["lint-skills.sh, the structure gate<br/>agentbox/.github/workflows/invariants.yml:218"]
        S2["skill-count-check, the SINGLE count authority<br/>agentbox/.github/workflows/invariants.yml:219-220"]
        S3["gen-routing-table --check, routing-table freshness<br/>generated from frontmatter<br/>agentbox/.github/workflows/invariants.yml:222"]
    end
    JOB --> SKILLS

    subgraph CONTRACT["Contract gates"]
        C1["research-gates tests, the deep-research quote, citation<br/>and independence contract<br/>agentbox/.github/workflows/invariants.yml:241-242"]
        C2["check-manifest-catalogue, ADR-039 gate-path parity<br/>agentbox/.github/workflows/invariants.yml:245"]
        C3["federation-fixture-check, the cross-repo identifier<br/>contract from the agentbox side<br/>agentbox/.github/workflows/invariants.yml:266-267"]
    end
    JOB --> CONTRACT

    DEBT["DEBT the workflow records against itself — skill-count-check was<br/>RED and UNWIRED, and the federation fixture check was governed by<br/>a record but never run by anything, found in a script audit. The<br/>fixture's whole point is that both repositories assert the SAME<br/>table rather than two tables that happen to agree, which an<br/>ungated check cannot deliver.<br/>agentbox/.github/workflows/invariants.yml:219,<br/>agentbox/.github/workflows/invariants.yml:262-265"]
    S2 --> DEBT
    C3 --> DEBT

    CAT["INVARIANT ADR-039 — a new manifest gate must arrive with a<br/>CATALOGUE entry carrying an honest apply class, and the parity<br/>check above is what enforces it. Recent module entries: Claude Code<br/>permissions (ADR-2116) and instruction tiers (ADR-2118) and the<br/>collaboration floor (ADR-2144) at boot, claude-cred-sync at<br/>rebuild, skill-router-cascade (ADR-2095) and<br/>routing-teacher-labels (ADR-2110, proposed) at boot, vault-cli<br/>(ADR-2107/2108) at rebuild<br/>agentbox/management-api/lib/system-manifest.js:262, system-manifest.js:268, system-manifest.js:271, system-manifest.js:274, system-manifest.js:357, system-manifest.js:360, system-manifest.js:415"]
    HONEST["2026-10-02 — two entries show the honesty rule working. jev-compaction<br/>moved from boot to REBUILD when factrail landed (ADR-2121), because<br/>the binary and plugin are now gated in flake.nix,<br/>agentbox/management-api/lib/system-manifest.js:277-278. A new sidechain<br/>entry is rebuild-class with three gates,<br/>agentbox/management-api/lib/system-manifest.js:394-395, and stateOf<br/>lets a false parent gate dominate its child gates,<br/>agentbox/management-api/lib/system-manifest.js:474-476. 2026-10-29: interaction-plane moved from boot to REBUILD with ADR-2153,<br/>agentbox/management-api/lib/system-manifest.js:74-76, and nineteen System One consumer entries arrived,<br/>sixteen boot and three rebuild (solid pod, ontomark, vault rank), agentbox/management-api/lib/system-manifest.js:297-353. 2026-10-30: system-one-network arrived at BOOT,<br/>agentbox/management-api/lib/system-manifest.js:286-288. 2026-10-03: the<br/>role-isolation entry first arrived at BOOT, because both supervisor configs<br/>ship in every image; it is now rebuild-class, because the devuser sudo route is<br/>removed at build, agentbox/management-api/lib/system-manifest.js:97-99"]
    CAT --> HONEST
    C2 --> CAT

    CLASS["A boot-class entry is projected by the entrypoint, so a flip takes effect<br/>on the next container restart with no image rebuild. A rebuild-class entry,<br/>such as claude-cred-sync or vault-cli above, needs ./agentbox.sh rebuild.<br/>The three classes are defined at system-manifest.js:28-30."]
    CAT --> CLASS
```

## ES-09.24 Custody X-1 step 1 in agentbox CI — what is gated, and the two suites nothing runs

```mermaid
flowchart TB
    subgraph INV["invariants.yml, every push touching scripts, lib, the entrypoint or the egress policy"]
        I1["env-secret-inventory --check: every env name the boot path and the<br/>role-secret consumers read sits in exactly one class, names only<br/>agentbox/.github/workflows/invariants.yml:182-183"]
        I2["its unit tests, compose-role-env W10, then the RC-X1-01..07<br/>runtime contracts - the real entrypoint functions against a<br/>scratch root, no Docker, no root<br/>agentbox/.github/workflows/invariants.yml:187-209"]
        I3["N-7: the SECURITY-profiles egress table must match egress-policy.json,<br/>and an unmarked gap fails - agentbox/.github/workflows/invariants.yml:296-297"]
    end
    subgraph MV["manifest-validate.yml, on the role table, config/lib or the entrypoint"]
        M1["the two supervisor configs cannot drift: only role programs' user=<br/>and environment= differ - agentbox/.github/workflows/manifest-validate.yml:143-148"]
        M2["/run/secrets delivery builds the right owner and mode tree, chown stubbed,<br/>plus at-rest custody migrate/revert - agentbox/.github/workflows/manifest-validate.yml:154-163"]
        M3["with role_isolation off the boot is today's<br/>agentbox/.github/workflows/manifest-validate.yml:165-166"]
    end
    subgraph TUI["tui-tests.yml, on services/agentbox-manifest and services/agentbox-sessions"]
        T1["cargo test agentbox-manifest, which carries the role_accounts unit tests<br/>agentbox/.github/workflows/tui-tests.yml:77"]
        T2["NEW with ADR-2153: clippy and cargo test agentbox-sessions on a private tmux server,<br/>then the Node/Rust launch-contract parity<br/>agentbox/.github/workflows/tui-tests.yml:105-122"]
        T3["NEW 2026-10-30: the tab0-bridge follows the session plane, readiness against a fake daemon on a unix socket<br/>agentbox/.github/workflows/tui-tests.yml:124-147"]
        T1 --> T2
        T2 --> T3
    end
    subgraph CT["contract-tests.yml custody job, NEW 2026-10 for ADR-2122"]
        C1["cargo test nostr-pod-bridge: the identity port's transport, SO_PEERCRED<br/>ACL and receipts, and the Rust role-isolation readers<br/>agentbox/.github/workflows/contract-tests.yml:255-257"]
        C2["identity port end to end, JS client against the built bridge binary,<br/>a skip fails the job - agentbox/.github/workflows/contract-tests.yml:265-270"]
        C3["role-isolation rehearsal decides correctly against a scratch root<br/>agentbox/.github/workflows/contract-tests.yml:276-277"]
        C1 --> C2
    end
    subgraph BC["browsercontainer.yml, for W9"]
        B1["best-effort fetch of the pinned Podkey artefact, continue-on-error<br/>agentbox/.github/workflows/browsercontainer.yml:59-63"]
        B2["fetch-podkey pin, sha256 and content, launch flags, podkey-ctl<br/>load-once, the profile volume - agentbox/.github/workflows/browsercontainer.yml:65-75"]
        B1 --> B2
    end
    subgraph NONE["Custody tests no workflow runs at this revision"]
        N1["the G-5 dual-admit key-split suite<br/>agentbox/tests/sovereign/g5-key-split.node-test.js:3"]
        N2["the baked-producer test, the producer runs the bake<br/>agentbox/tests/config/sidechain-producer-baked.test.sh:2"]
    end
    INV ~~~ MV
    MV ~~~ TUI
    TUI ~~~ CT
    CT ~~~ BC
    BC ~~~ NONE
    NONE --> D["RESIDUAL DEBT: the G-5 dual-admit and the baked-producer bake have<br/>no CI step; everything else custody needs - the port's uid admission,<br/>the role-only reads, PATH and the one-shot Stage B - is now executed<br/>by invariants and the custody job"]
```

**Debt (custody tests vs CI), RESOLVED at agentbox 6466e3931 except two suites:** through 2026-10-03 only the env-class inventory, RC-X1-06, the supervisor-drift, delivery and flag-off boot tests, the manifest crate's unit tests and the browsercontainer tests were wired. Now the RC-X1-01..07 runtime contracts run in invariants (`../project/agentbox/.github/workflows/invariants.yml:196-209`), and a `custody` job in contract-tests builds the bridge and runs the identity port's Rust and JS suites plus the rehearsal, failing on skips (`../project/agentbox/.github/workflows/contract-tests.yml:255-277`). The G-5 dual-admit key-split suite (`../project/agentbox/tests/sovereign/g5-key-split.node-test.js:3`) and the baked-producer test (`../project/agentbox/tests/config/sidechain-producer-baked.test.sh:2`) still have no step.

**Drift (invariants.yml comment vs contract-tests.yml), RESOLVED:** the invariants job's env-secret-inventory label used to claim the role-secret loader "runs in contract-tests" with no such step existing — the workflow now records that honestly (`../project/agentbox/.github/workflows/invariants.yml:184-186`), and the step it names is real: contract-tests runs the loader and its consumers (`../project/agentbox/.github/workflows/contract-tests.yml:163-165`).


**Drift (31 October audit):** Unset thresholds do not imply that every consumer accepts nothing. Codescape accepts an offered view command at confidence exactly one; see [VC-42](../visionclaw/42-codescape-command-policy-and-runtime-artefacts.md). The deployment topology retains its historical pins.

## ES-09.18 agentbox ci.yml aggregate gate, and the structurally-identical workflow family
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
    Note over AGG: RESOLVED: the stale copy of the pre-2026-09-06 VisionClaw ontology-publish.yml<br/>is deleted (agentbox 7b2811272) and absent at this stamp. Two workflows<br/>outside this family are new: adr-checker.yml (the canonical ledger checker's<br/>consumer contract) and security-vex.yml (VEX contracts, pull requests only)
```

## ES-09.20 The compile-time submodule input — why the dev image mounts agentbox/schema
```mermaid
sequenceDiagram
    autonumber
    participant CB as "cargo build (dev container)"<br/>rust-backend-wrapper.sh:66
    participant URI as visionclaw-server src/uri<br/>src/uri/mod.rs:665
    participant FK as federation-kinds artefact<br/>agentbox/schema/federation-kinds.json:2-4
    participant CMP as dev compose mounts<br/>docker-compose.unified.yml:224
    participant BR as "BC20 bridge (agentbox, JS)"

    Note over URI,FK: ADR-2061 — federation-kinds.json is the SINGLE versioned<br/>authority for which urn:agentbox kinds cross the boundary.<br/>cross_from_agentbox derives its closed map from it — the JS bridge<br/>reads the same bytes at load. Neither side transcribes the list.
    URI->>FK: "const FEDERATION_KINDS_JSON = include_str!(\"../../agentbox/schema/federation-kinds.json\")"<br/>src/uri/mod.rs:665
    Note over URI: include_str! is COMPILE time, so the file must exist under /app<br/>or the lib cannot build at all — not a runtime read.
    CMP->>CB: "bind ${HOST_PROJECT_ROOT}/agentbox/schema -> /app/agentbox/schema:ro"<br/>docker-compose.unified.yml:224
    CB->>URI: compiles, artefact bytes baked into the binary
    FK-->>BR: EXTERNAL — the same file is read at load by the agentbox<br/>management-api bridge. see AB-17 and ES-03.1
    Note over CMP: INVARIANT — mount schema/ ONLY, never the whole submodule.<br/>agentbox carries 262 files ADR-2008 counts as build inputs, so a<br/>full mount would turn every agentbox bump into a spurious ~12 min<br/>visionclaw rebuild — schema/ is JSON alone and matches no input glob<br/>(docker-compose.unified.yml:215-223)
    Note over CB: RESOLVED 2026-09 — before this mount the dev image (which carries<br/>no source of its own) failed every build with<br/>the missing federation-kinds.json include<br/>docker-compose.unified.yml:224
```
