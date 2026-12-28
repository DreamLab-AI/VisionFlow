---
id: ES-10
title: Deployment and security profiles across the estate
area: estate
aliases:
  ES-10.11: ES-10.13
  ES-10.12: ES-10.14
  ES-10.10: ES-10.14
  ES-10.8: ES-10.13
governing:
  - ../project/docs/SECURITY-profiles.md
  - ../project/agentbox/docs/SECURITY-profiles.md
  - ../stratum/docs/design/agentbox-retirement.md
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/docs/IDENTITY-authority-chain.md
adrs: [agentbox:ADR-2139, agentbox:ADR-2098, agentbox:ADR-2101, agentbox:ADR-2122, agentbox:ADR-2153, visionclaw:ADR-2003, visionclaw:ADR-2010, visionclaw:ADR-2012, agentbox:ADR-2012, agentbox:ADR-2013, visionclaw:ADR-2026, visionclaw:ADR-2027, agentbox:ADR-2027, visionclaw:ADR-2037, visionclaw:ADR-2038, visionclaw:ADR-2039, agentbox:ADR-2062, visionclaw:ADR-2086, visionclaw:ADR-2087, visionclaw:ADR-2119]
sources:
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/main.rs
  - ../project/src/utils/auth.rs
  - ../project/src/settings/auth_extractor.rs
  - ../project/src/handlers/socket_flow_handler/filter_auth.rs
  - ../project/crates/visionclaw-domain/src/utils/visibility_filter.rs
  - ../project/src/handlers/socket_flow_handler/position_updates.rs
  - ../project/src/services/role_store.rs
  - ../project/src/models/rbac.rs
  - ../project/docker-compose.unified.yml
  - ../project/docker-compose.cloudflared.yml
  - ../project/docs/adr/ADR-2027-three-deployment-profiles.md
  - ../project/docs/adr/ADR-2037-production-build-excludes-dev-auth.md
  - ../project/docs/adr/ADR-2038-boot-time-profile-assertion.md
  - ../project/docs/adr/ADR-2039-visionclaw-dev-mode-lan-local-bypass.md
  - ../project/docs/adr/ADR-2119-prod-ingress-is-declared-lan-or-tunnel.md
  - ../project/scripts/launch.sh
  - ../project/agentbox/docs/adr/ADR-2013-loopback-publish-except-9096.md
  - ../project/agentbox/docs/adr/ADR-2062-container-internal-bind-surface.md
  - ../project/agentbox/docs/adr/ADR-2139-system-one-judge-as-a-vendor-slot.md
  - ../project/agentbox/crates/system-one/system-one-proxy/src/server.rs
  - ../project/agentbox/scripts/ci/check-ports-loopback.mjs
  - ../project/agentbox/docker-compose.browsercontainer.yml
  - ../project/agentbox/docker-compose.gui-tools.yml
  - ../project/agentbox/docker-compose.xr-runtime.yml
  - ../project/agentbox/flake.nix
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/agentbox.toml
  - ../project/src/config/security_profile.rs
  - ../project/agentbox/.github/workflows/invariants.yml
  - ../project/scripts/backup-secrets.sh
  - ../project/agentbox/config/nip98-proxy/proxy.mjs
  - ../project/agentbox/config/lib/nip98-config.sh
  - ../project/agentbox/services/secret-backup/src/main.rs
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/docs/adr/ADR-2098-chain-and-asset-urn-kinds-and-the-chain-nostr-plane.md
  - ../project/agentbox/config/role-accounts.json
  - ../project/agentbox/docker-compose.override.yml
  - ../project/agentbox/config/docker-read-proxy.cjs
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/config/egress-policy.json
  - ../project/agentbox/scripts/ci/render-egress-register.js
  - ../project/agentbox/config/custody/g5-key-split.json
  - ../project/agentbox/docs/SECURITY-profiles.md
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
  - ../project/agentbox/docs/adr/ADR-2153-session-plane-replaces-aoe.md
  - ../project/agentbox/config/custody/session-plane-acl.json
  - ../stratum/deploy/compose.yml
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-signer/src/lib.rs
  - ../stratum/crates/stratum-hub/src/config.rs
  - ../stratum/docs/crates/stratum-hub.md
  - ../stratum/docs/design/agentbox-retirement.md
  - docs/diagrams/agentbox-to-stratum.md
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, stratum: c164cb2aed42ae4207ba0bafa2a6151f1bcd039f, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** Stored roles govern access. A request signature binds server and body, and socket upgrades share the admission check. See VC-63.2 for the route mount order.

## ES-10.2 Boot gate order — every check before the listener binds
```mermaid
sequenceDiagram
    autonumber
    participant OS as docker entrypoint
    participant M as main<br/>project/src/main.rs:172
    participant EH as enforce_release_env_hygiene<br/>project/src/main.rs:118
    participant EV as env validation<br/>project/src/main.rs:59-85
    participant RS as RoleStore bootstrap<br/>project/src/main.rs:768
    participant L as HTTP listener

    OS->>M: exec visionclaw binary
    rect rgb(240,230,230)
    M->>EH: enforce_release_env_hygiene()
    Note over EH: Compiled ONLY when neither debug_assertions<br/>nor feature dev-auth holds. Dev builds get the<br/>no-op stub at project/src/main.rs:169 (ADR-2037)
    alt argv contains --allow-skip-auth
        EH-->>M: FATAL exit — project/src/main.rs:120-125
    else env has SETTINGS_AUTH_BYPASS or ALLOW_INSECURE_DEFAULTS or VISIONCLAW_DEV_MODE
        EH-->>M: FATAL exit 2 — project/src/main.rs:161
    else NODE_ENV=development AND DOCKER_ENV both set
        EH-->>M: FATAL exit — project/src/main.rs:148-161
    else clean
        EH-->>M: ok
    end
    end
    M->>EV: read APP_ENV — project/src/main.rs:85
    Note over EV: DOC-DRIFT resolved in code — the case-sensitive<br/>APP_ENV=production runtime guard was REMOVED as a T2<br/>anti-pattern (APP_ENV=Production defeated it). The<br/>fence moved to the binary level (project/src/main.rs:76-79)
    alt is_production
        EV-->>M: missing required vars are a hard failure
    else non-production
        EV-->>M: permissive
    end
    M->>RS: bootstrap_owner_from_env(RBAC_OWNER_PUBKEY)
    alt an Owner is assigned
        RS-->>M: ok
    else no Owner and RBAC_ALLOW_OWNERLESS=1
        RS-->>M: warn and continue — project/src/main.rs:789-795
    else no Owner and flag unset
        RS-->>M: FATAL PermissionDenied — project/src/main.rs:796-806
    end
    M->>L: bind
    Note over M,L: RESOLVED — ADR-2038 has LANDED. assert_effective_profile_or_exit is called<br/>at project/src/main.rs:946 BEFORE HttpServer::new and .bind,<br/>exiting 2 on any finding in a non-debug artefact, including release/dev-auth<br/>(security_profile.rs:654). Only a debug build<br/>logs and continues (security_profile.rs:657-661). src/config/security_profile.rs<br/>is tracked and the call site is in HEAD, so the record now reads<br/>decision_status accepted / activation_status live. Boot receipt logged<br/>project/src/main.rs:952-956. see ES-10.7 and VC-09.4
```

## ES-10.3 Shipped compose inverts two fail-closed code defaults
```mermaid
flowchart LR
    subgraph codeside["src/ — fail-closed defaults"]
        A1["public_reads_enabled()<br/>.unwrap_or(false)<br/>rbac_gate.rs:141"]
        A2["RBAC_ALLOW_OWNERLESS_ENV absent<br/>refuse to start<br/>project/src/main.rs:798"]
        A3["parse_visibility_flag<br/>defaults ON<br/>visibility_filter.rs:34"]
    end
    subgraph composeside["docker-compose.unified.yml — shipped"]
        B1["RBAC_PUBLIC_READS: ${RBAC_PUBLIC_READS:-1}<br/>docker-compose.unified.yml:150"]
        B2["RBAC_ALLOW_OWNERLESS: ${RBAC_ALLOW_OWNERLESS:-1}<br/>docker-compose.unified.yml:151"]
        B3["PUBKEY_VISIBILITY_FILTER: ${PUBKEY_VISIBILITY_FILTER:-1}<br/>docker-compose.unified.yml:164"]
        B4["RBAC_DEFAULT_ROLE: ${RBAC_DEFAULT_ROLE:-editor}<br/>docker-compose.unified.yml:158"]
        B5["VISIONCLAW_DEV_MODE: ${VISIONCLAW_DEV_MODE:-0}<br/>docker-compose.unified.yml:126"]
        B6["dev ports 3001 and 4000 on ${VISIONCLAW_BIND:-127.0.0.1}<br/>docker-compose.unified.yml:236-238"]
    end
    NET["Net shipped posture (visionclaw dev service) = demo-open flags,<br/>anonymous /api reads ON, owner-less boot permitted, but on loopback only by default.<br/>CHANGED 2026-11-17 (ADR-2039 owner ruling): VISIONCLAW_DEV_MODE defaults to 0 again,<br/>reversing ADR-2108, and the dev ports bind 127.0.0.1 unless VISIONCLAW_BIND is set,<br/>docker-compose.unified.yml:111-115. Scoped to THIS service only, never visionclaw-production; see ES-10.6"]
    DRIFT1["Compose defaults describe demo-open flags, but release now<br/>requires explicit VISIONCLAW_SECURITY_PROFILE intent.<br/>Missing intent or unnamed flags refuse listener bind (ADR-2038).<br/>Corpus-ingest source (CORPUS_SOURCE, VAULT_ROOT) is a separate axis<br/>added to this same file — see VC-21"]
    DRIFT2["RESOLVED ADR-2087: docs/SECURITY-profiles.md and<br/>docs/DATA-authority-erasure.md now both cite the code default<br/>and the compose default as two SEPARATE facts — fail-closed at<br/>rbac_gate.rs:135-141 (unwrap_or(false)) vs the demo-open<br/>override at docker-compose.unified.yml:150-151. The earlier<br/>DATA-authority-erasure 'default ON' phrasing is gone."]
    CFT["Standalone cloudflared (docker-compose.cloudflared.yml) fronts<br/>WHATEVER profile the backend booted — with this demo-open posture,<br/>anonymous /api reads reach the public internet via the<br/>Cloudflare tunnel, not just the LAN (docker-compose.cloudflared.yml:3-8). Route is configured<br/>as a Cloudflare dashboard Public Hostname — no local config.yml,<br/>so the exposed mapping is NOT reviewable from this repo (docker-compose.cloudflared.yml:5-6).<br/>Outbound-initiated and needs no published port, so it reaches<br/>nginx port 3001 as an ordinary network peer and is invisible to<br/>the ADR-2013 compose port-audit (see ES-10.8) that only sweeps<br/>published ports (docker-compose.cloudflared.yml:6-8, image pinned by<br/>sha256 digest docker-compose.cloudflared.yml:16)."]

    A1 -- "inverted by" --> B1
    A2 -- "inverted by" --> B2
    A3 -- "matched by" --> B3
    B1 --> NET
    B2 --> NET
    B3 --> NET
    B4 --> NET
    B5 --> NET
    B6 --> NET
    NET --> DRIFT1
    NET --> CFT
    LANGAP["OPEN — ADR-2119 makes the unified file's cloudflared opt-in<br/>under its own tunnel profile, but leaves this standalone file<br/>unaffected, ADR-2119-prod-ingress-is-declared-lan-or-tunnel.md:64-66.<br/>VISIONCLAW_INGRESS=lan therefore does not stop a hand-started<br/>standalone tunnel fronting a LAN-declared host."]
    CFT --> LANGAP
    A1 --> DRIFT2
```

## ES-10.4 Illegal combinations and where each is actually enforced
```mermaid
flowchart TB
    subgraph hard["Machine-enforced — hard-fail at boot"]
        H1["SETTINGS_AUTH_BYPASS or VISIONCLAW_DEV_MODE or<br/>ALLOW_INSECURE_DEFAULTS set in a release build"]
        H1E["exit 2 — project/src/main.rs:161"]
        H2["--allow-skip-auth argv in release"]
        H2E["FATAL — project/src/main.rs:125"]
        H3["NODE_ENV=development plus DOCKER_ENV"]
        H3E["FATAL — project/src/main.rs:140-146"]
        H4["RBAC_ALLOW_OWNERLESS=0 with no RBAC_OWNER_PUBKEY<br/>and no prior Owner"]
        H4E["PermissionDenied, refuses to start<br/>project/src/main.rs:798"]
    end
    subgraph launcher["Launcher pre-flight — launch.sh up prod, before docker is touched"]
        P1[".env.prod defines SETTINGS_AUTH_BYPASS, ALLOW_INSECURE_DEFAULTS,<br/>VISIONCLAW_DEV_MODE or DEV_AUTH_LOOPBACK, even as false"]
        P1E["exit 1, in LAN and tunnel ingress alike<br/>project/scripts/launch.sh:205-208"]
        P2["VISIONCLAW_INGRESS neither lan nor tunnel (ADR-2119)"]
        P2E["exit 1 — project/scripts/launch.sh:181-187"]
        P3["tunnel without CLOUDFLARE_TUNNEL_TOKEN, or<br/>lan without CORS_ALLOWED_ORIGINS"]
        P3E["exit 1 — project/scripts/launch.sh:215-230"]
    end
    subgraph soft["Refuses to activate — falls back to safe value"]
        S1["RBAC_GATE_MODE=report in a DEBUG build whose<br/>report_acknowledged() is false; a release build<br/>never reaches the gate, see N3"]
        S1E["refuses to disable auth, stays enforce<br/>rbac_gate.rs:104-110 — see ES-10.5"]
    end
    subgraph none["Effective-profile enforcement before bind"]
        N1["RBAC_PUBLIC_READS=1 with PUBKEY_VISIBILITY_FILTER=0"]
        N1E["Illegal pair has an explicit finding<br/>evaluate_effective_profile security_profile.rs:485<br/>Non-debug builds refuse binding"]
        N2["VISIONCLAW_SECURITY_PROFILE unset"]
        N2E["MissingDeclaredProfile finding<br/>Non-debug builds refuse binding"]
        N3["RBAC_GATE_MODE=report in a release build,<br/>acknowledged or not"]
        N3E["ReportModeRequested finding, security_profile.rs:523-526<br/>exit 2 before RbacGate::from_env runs at project/src/main.rs:1155"]
    end

    H1 --> H1E
    H2 --> H2E
    H3 --> H3E
    H4 --> H4E
    S1 --> S1E
    P1 --> P1E
    P2 --> P2E
    P3 --> P3E
    N1 --> N1E
    N2 --> N2E
    N3 --> N3E
```

## ES-10.5 RBAC_GATE_MODE=report — dated acknowledgement or refuse
```mermaid
sequenceDiagram
    autonumber
    participant B as boot
    participant RG as RbacGate::from_env<br/>src/middleware/rbac_gate.rs:201
    participant RA as report_acknowledged<br/>src/middleware/rbac_gate.rs:114-120
    participant REQ as inbound /api request

    B->>RG: construct from env
    RG->>RG: read RBAC_GATE_MODE (default enforce)
    alt RBAC_GATE_MODE=report
        RG->>RA: report_mode_acknowledged(env, build, today)
        Note over RA: today = Utc::now().format("%Y-%m-%d")<br/>ack must equal TODAY's UTC date — a stale ack<br/>from yesterday silently stops working. CORRECTED at visionclaw 86cdd76:<br/>the ack can no longer enable report in a release build, because<br/>requesting report at all is a production finding (ADR-2012)
        alt debug build
            RA-->>RG: true
            RG-->>B: warn RBAC_GATE_MODE=report is ACTIVE — denials LOGGED not enforced<br/>rbac_gate.rs:99
        else release build, dated ack or not
            RA-->>RG: unreachable in practice
            RG-->>B: the boot assertion already exited 2 on ReportModeRequested,<br/>which fires acknowledged or not. The gate is built later, inside<br/>HttpServer new. Refusal and enforce fallback at rbac_gate.rs:104-107<br/>are defence in depth
        end
    else enforce
        RG-->>B: enforce
    end
    RG->>RG: public_reads_enabled() — rbac_gate.rs:135
    alt RBAC_PUBLIC_READS is "1" or "true"
        RG-->>B: log anonymous /api reads ENABLED — rbac_gate.rs:210
    else absent or any other value
        RG-->>B: fail closed, reads require auth — rbac_gate.rs:141
    end
    REQ->>RG: method + path
    RG->>RG: routed_path(req), the path the router matches, percent-decoded — rbac_gate.rs:69-70
    RG->>RG: required_level(method, routed path, public_reads) — rbac_gate.rs:147, called at rbac_gate.rs:262
    Note over RG: INVARIANT — absence of a security flag must never<br/>widen access. RBAC_PUBLIC_READS may only widen reads<br/>when EXPLICITLY set (public_reads_enabled rbac_gate.rs:130-141,<br/>unwrap_or(false) at rbac_gate.rs:141)
```

**Drift (corrected 2026-11-02):** ES-10.4 and ES-10.5 used to show a release build entering report mode with a same-day `RBAC_REPORT_MODE_ACK`. At visionclaw `86cdd76` the boot assertion records `ReportModeRequested` whenever report mode is requested, acknowledged or not (`../project/src/config/security_profile.rs:523-526`), and a release artefact exits 2 on any finding (`../project/src/config/security_profile.rs:645-654`) before `RbacGate::from_env` is built (`../project/src/main.rs:1155`). The ES-10.3 compose labels also named lines 105–135, which do not hold those flags at this revision. The flags are at `../project/docker-compose.unified.yml:126,150,151,158,164`.

## ES-10.6 VISIONCLAW_DEV_MODE — peer-agnostic LAN-local full bypass (ADR-2039)
```mermaid
sequenceDiagram
    autonumber
    participant HP as Godot client on HP-Desktop<br/>ws to the host LAN address port 4000
    participant DK as Docker bridge SNAT
    participant AX as AuthenticatedUser extractor<br/>src/settings/auth_extractor.rs
    participant DB as dev_full_bypass_active<br/>src/utils/auth.rs:116
    participant VA as verify_access<br/>src/utils/auth.rs:260
    participant WS as WS handshake<br/>src/handlers/socket_flow_handler/filter_auth.rs

    Note over HP,DK: CONTEXT ADR-2039 — Docker port-publishing SNATs the<br/>source, so the backend sees the bridge gateway not the<br/>real HP. Neither a loopback check nor a LAN-CIDR<br/>allow-list can express trust my headset.
    HP->>DK: graph write (layout-DAG trigger, node drag, settings)
    DK->>AX: request with rewritten source address
    AX->>DB: dev_full_bypass_active()
    rect rgb(240,230,230)
    alt release build
        DB-->>AX: false — codepath cfg-stripped, and mere presence<br/>of VISIONCLAW_DEV_MODE hard-fails boot (see ES-10.2)
    else dev or dev-auth build with VISIONCLAW_DEV_MODE unset or 0
        DB-->>AX: false — src/utils/auth.rs:116
    else dev or dev-auth build with VISIONCLAW_DEV_MODE=1 or true
        DB-->>AX: true (whitespace and case insensitive)
        AX->>VA: grant dev-admin identity dev-mode-local-admin
        Note over VA: BYPASS IS TOTAL — no NIP-98, no token, no peer check,<br/>across REST verify_access, the settings extractor and<br/>the WS handshake. Peer-agnostic BY DESIGN.
        VA-->>AX: authorised
        AX->>WS: same bypass on WS upgrade
    end
    end
    Note over HP,WS: RESOLVED 2026-11-17 — ADR-2039 is now decision_status accepted,<br/>implementation complete, activation staged, superseding ADR-2108,<br/>ADR-2039-visionclaw-dev-mode-lan-local-bypass.md:5-8. Accepted on two conditions now in source:<br/>off unless VISIONCLAW_DEV_MODE=1, dev ports on loopback unless a bind address is set,<br/>ADR-2039-visionclaw-dev-mode-lan-local-bypass.md:147-149. Staged until the dev container is recreated
    Note over HP,WS: CORRECTED 2026-10-02 (e7e6b61d8) — the record's premise, a client-side<br/>u-tag bug, was wrong. The headset signs correctly. The prod nginx dropped<br/>the port, so a LAN-signed host:3001 URL failed urls_match. One<br/>nip98_request_url now rebuilds the URL from X-Forwarded-Host for<br/>verify_access and the settings extractor, auth.rs:239-258,291 and<br/>auth_extractor.rs:149. The bypass now serves the dev rig only,<br/>ADR-2039-visionclaw-dev-mode-lan-local-bypass.md:142-144
```

## ES-10.7 Boot-time profile assertion and remaining decision divergence

```mermaid
stateDiagram-v2
    [*] --> Evaluate
    Evaluate --> Named: declared supported flags
    Evaluate --> Findings: missing intent or unnamed flags
    Evaluate --> Findings: forbidden build or environment
    Named --> Bind: no findings
    Findings --> Abort: non-debug build
    Findings --> Report: debug build only
    Report --> Bind
    Abort --> [*]
    Bind --> [*]
    note right of Evaluate
        evaluate_effective_profile security_profile.rs:485
        validates explicit intent and effective flags.
        The illegal disclosure pair is explicitly checked.
    end note
    note right of Abort
        assert_effective_profile_or_exit security_profile.rs:624
        refuses before listener binding, including release/dev-auth.
        Actual release negative probes return exit 2.
    end note
    note right of Named
        ADR-2038 still proposes an implicit locked selector.
        Implementation requires explicit intent instead.
        Partial status retains that decision divergence;
        deployment activation is separately evidenced.
    end note
```

## Custody audit qualification — 2026-09-07

ES-10.10 follows `proxy.mjs::verifyIdentity`, `breakGlassNotExpired` and `breakGlassScopeAllows`, the existing VisionClaw ZIP script, and Agentbox `services/secret-backup/src/main.rs::backup`. The encrypted implementation and legacy script coexist. No actual credential, backup, deployed configuration or restoration was inspected or exercised. Lifecycle acceptance remains open; see the [Agentbox audit](../../estate-review/2026-09-07-agentbox-audit.md).


The source closeout adds findings for missing profile intent and unnamed effective
flags, and refuses every finding in non-debug builds. Explicit intent is required;
no implicit locked profile is selected. That differs from ADR-2038's original
production-selector proposal, so the record remains partial pending owner decision.
Actual default release artefact probes rejected forbidden variables even when set
to zero; the receipt identifies that artefact and does not certify every image.
## ES-10.13 Stratum exposure policy — loopback publish, and the controller refuses a non-loopback listen
```mermaid
flowchart TB
    RULE["compose rule: ports published on the host's loopback address only,<br/>the 127.0.0.1 prefixes must not change, the pod server publishes nothing<br/>deploy/compose.yml:7-9"]
    NODEP["node: 127.0.0.1 port 7460<br/>deploy/compose.yml:99"]
    GATEP["gate: 127.0.0.1 port 7461<br/>deploy/compose.yml:194"]
    FLAG["both pass --bind-private-network and listen on one network alias<br/>deploy/compose.yml:85, deploy/compose.yml:188"]
    subgraph CTRL["controller listen resolution, crates/stratum-controller/src/main.rs"]
        ARG["--listen must be loopback unless --bind-private-network is given<br/>stratum-controller/src/main.rs:75-79"]
        SCOPE["serve picks PrivateNetwork when the flag is set, otherwise LoopbackOnly<br/>stratum-controller/src/main.rs:457-462"]
        REFUSE["a non-loopback address under LoopbackOnly is an error<br/>stratum-controller/src/main.rs:389-394"]
        WARN["an unspecified address 0.0.0.0 or :: binds every network and is warned about<br/>stratum-controller/src/main.rs:90-94, requests must still name a loopback Host :94"]
        ARG --> SCOPE --> REFUSE
        SCOPE --> WARN
    end
    RULE --> NODEP
    RULE --> GATEP
    NODEP --> FLAG
    GATEP --> FLAG
    FLAG --> ARG
    CLAIM["the flag states that the namespace is private and the port is published only on loopback<br/>stratum-controller/src/main.rs:82-89, the controller cannot check the second half"]
    FLAG -.-> CLAIM
    GAP["GAP: no CI step checks the compose ports, see ES-21.4. Agentbox's sanctioned<br/>LAN doors, 9096 and the voice ports, have no counterpart: Stratum sanctions none in this file"]
    CLAIM -.-> GAP
    MAP["mapping: compose overlays and the loopback invariant move to deploy/<br/>docs/diagrams/agentbox-to-stratum.md:16"]
    RULE -.-> MAP
```

**Tension:** the refusal protects the controller's listen address, but whether the published port really is loopback-only rests on the compose prefix, which the controller states it cannot verify (`../stratum/crates/stratum-controller/src/main.rs:82-89`, `../stratum/deploy/compose.yml:99`). The Agentbox CI gate that parsed every compose file for this (frozen at ES-10.8) has no Stratum successor.

## ES-10.14 Stratum credential custody — the signer, the hub's interim file credentials, and the second-member rule
```mermaid
flowchart TB
    subgraph SIG["signer: node and application keys"]
        S1["no network, two Unix sockets: signer-admin for the controller,<br/>signer-app for the pod proxy<br/>crates/stratum-signer/src/lib.rs:7-16"]
        S2["keys are plaintext at rest, mode 0600, protection is the volume and the mode,<br/>the export is age to post-quantum recipients<br/>lib.rs:30, lib.rs:38-39"]
        S3["compose: network_mode none, keys and secrets volumes mounted by the signer alone<br/>deploy/compose.yml:143, deploy/compose.yml:157-164"]
        S1 --> S2 --> S3
    end
    subgraph HUB["stratum-hub resident servers: interim file credentials (D22)"]
        H1["each server may name an env_file<br/>crates/stratum-hub/src/config.rs:245"]
        H2["read_env_file refuses a group or other readable file<br/>config.rs:1164-1171 and one owned by neither root nor the hub user :1172-1178"]
        H3["the hub runs as root, node-shared, so every member reaches every server<br/>docs/crates/stratum-hub.md:118"]
        H1 --> H2
        H2 --> H3
    end
    subgraph RETIRE["docs/design/agentbox-retirement.md"]
        R1["file credentials are root-readable, absent from the audit log, not scoped to a member<br/>agentbox-retirement.md:47"]
        R2["every member shares the hub's tools, acceptable only with one member<br/>agentbox-retirement.md:48"]
        R3["RULE: a node may not admit a second member while any hub server holds a file credential<br/>agentbox-retirement.md:51"]
        R1 --> R2 --> R3
    end
    CTRL["the controller admits members<br/>crates/stratum-controller/src/main.rs"]
    NOREF["GAP: no code path joins the two. The controller crate source never mentions the hub,<br/>and stratum-host.sh has no hub check"]
    H3 --> R1
    R3 -.->|"stated, not enforced"| CTRL
    CTRL --> NOREF
    TARGET["target, not built: per-installation applications with a secret set through stratum app secret,<br/>encrypted to the node signer<br/>agentbox-retirement.md:47, :51"]
    R3 --> TARGET
    MAP["Agentbox secrets custody maps to the signer, job secrets and egress<br/>docs/diagrams/agentbox-to-stratum.md:26"]
    SIG -.-> MAP
```

**Open:** the second-member rule is not enforced. `git grep -i hub -- crates/stratum-controller/src` at 1cef320 has no hits and `deploy/host/stratum-host.sh` names no hub check, while the hub accepts `env_file` credentials (`../stratum/crates/stratum-hub/src/config.rs:208`, `../stratum/crates/stratum-hub/src/config.rs:657-679`) and the rule itself is recorded as outstanding work (`../stratum/docs/design/agentbox-retirement.md:49`). A node can therefore admit a second member with file credentials still in the hub; a host-script refusal, or relabelling the rule as procedure, is owed (verified).

**Tension:** the hub's credentials sit outside the signer's custody: the signer protects keys by a socket pair and a private volume (`../stratum/crates/stratum-signer/src/lib.rs:7-16`), but a hub `env_file` is held by root on the host with only a mode check (`../stratum/crates/stratum-hub/src/config.rs:665-679`), and the interim design accepts that (`../stratum/docs/design/agentbox-retirement.md:45`).
