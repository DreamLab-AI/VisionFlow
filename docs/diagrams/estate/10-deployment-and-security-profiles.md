---
id: ES-10
title: Deployment and security profiles across the estate
area: estate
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
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379, visionflow: 3eb8575c485ec76fba91ab0a0e5f096e8f0d5fab, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---
## ES-10.1 Three named profiles — exact flag set per profile vs the fail-closed code default

> **Superseded** by ET-11.2 at 57e2960 (frozen at 3eb8575c485e).

```mermaid
flowchart TB
    subgraph code["Code defaults (ADR-2026) — fail-closed except the role default"]
        CD1["RBAC_PUBLIC_READS<br/>unwrap_or(false) = OFF<br/>rbac_gate.rs:135-141"]
        CD2["RBAC_ALLOW_OWNERLESS<br/>absent = refuse boot<br/>project/src/main.rs:796-806"]
        CD3["PUBKEY_VISIBILITY_FILTER<br/>parse_visibility_flag = ON<br/>visibility_filter.rs:34-51"]
        CD4["RBAC_DEFAULT_ROLE, NOT fail-closed: unset or empty = Editor<br/>RBAC_DEFAULT_ROLE_ENV role_store.rs:41<br/>parse_default_role :195-198 returns the compatibility default Editor, rbac.rs:68-70<br/>only an unknown value falls to viewer :202-207"]
        CD5["RBAC_GATE_MODE<br/>enforce<br/>rbac_gate.rs:90-111"]
    end
    subgraph demo["demo-open — public read-only kiosk"]
        D1["RBAC_PUBLIC_READS=1"]
        D2["RBAC_ALLOW_OWNERLESS=1"]
        D3["RBAC_OWNER_PUBKEY unset"]
        D4["RBAC_DEFAULT_ROLE=editor"]
        D5["PUBKEY_VISIBILITY_FILTER=1"]
    end
    subgraph single["single-tenant — one operator, private graph"]
        S1["RBAC_PUBLIC_READS=0"]
        S2["RBAC_ALLOW_OWNERLESS=1"]
        S3["RBAC_OWNER_PUBKEY set 64-hex"]
        S4["RBAC_DEFAULT_ROLE=editor"]
        S5["PUBKEY_VISIBILITY_FILTER=1"]
    end
    subgraph locked["multi-user-locked — hardened multi-tenant"]
        L1["RBAC_PUBLIC_READS=0"]
        L2["RBAC_ALLOW_OWNERLESS=0"]
        L3["RBAC_OWNER_PUBKEY set 64-hex"]
        L4["RBAC_DEFAULT_ROLE=viewer"]
        L5["PUBKEY_VISIBILITY_FILTER=1"]
    end
    ALL["All three profiles pin<br/>APP_ENV=production<br/>RBAC_GATE_MODE=enforce<br/>SETTINGS_AUTH_BYPASS unset"]
    INV["INVARIANT ADR-2027 — a flag left unlisted takes its<br/>fail-closed code default. Any combination outside<br/>these three rows is UNSUPPORTED, a defect not a variant."]
    DRIFT["ADR-2038 HAS LANDED — profiles are machine-selected by<br/>src/config/security_profile.rs via VISIONCLAW_SECURITY_PROFILE (security_profile.rs:54),<br/>missing intent now refuses non-debug startup. The file is now tracked<br/>and the call site is in HEAD (project/src/main.rs:938), so the record reads<br/>decision_status accepted / activation_status live. NOTE the table above<br/>is SIX flags, not four — PROFILE_FLAGS (security_profile.rs:72) adds RBAC_OWNER_PUBKEY<br/>and RBAC_GATE_MODE. ADR-2027 corrected. see ES-10.7"]

    code --> demo
    code --> single
    code --> locked
    demo --> ALL
    single --> ALL
    locked --> ALL
    ALL --> INV
    INV --> DRIFT
```

**Tension:** the unassigned-signer default is Editor, not a fail-closed value: `parse_default_role` returns `UserRole::default_authenticated()`, which is Editor, for an unset or empty variable (`../project/src/services/role_store.rs:195-198`, `../project/src/models/rbac.rs:68-70`), so any valid signer can write until an Admin assigns Viewer. The dev service sets it explicitly to `editor` (`../project/docker-compose.unified.yml:158`); the production service sets none of the RBAC flags, so the same code default applies there. Only `multi-user-locked` sets `viewer`.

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

## ES-10.8 agentbox exposure policy — loopback-by-default with a sanctioned list (ADR-2013)
> **Superseded** by ES-10.13 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    subgraph ci["CI gate — agentbox/.github/workflows/invariants.yml"]
        SC["check-ports-loopback.sh<br/>sweeps EVERY docker-compose*.yml"]
    end
    subgraph rule["Rule"]
        R1["A publish must bind 127.0.0.1:<br/>OR appear on the in-script SANCTIONED list"]
        R2["Short and long syntax share the same normalised tuple.<br/>Unsupported syntax, interpolation and port ranges fail closed.<br/>ADR-2013-loopback-publish-except-9096.md:149-152"]
    end
    subgraph sanctioned["SANCTIONED LAN doors — each cites its rationale"]
        P1[" port 9096 nip98-proxy — sovereign ingress (ADR-045)"]
        P2[" port 8443 and  port 8444 voice cockpit TLS door"]
        P3["no sidecar door - browsercontainer, gui-tools and xr-runtime ports publish as<br/>AGENTBOX_SIDECAR_BIND defaulting to 127.0.0.1, check-ports-loopback.mjs:97-98"]
    end
    FAIL["Anything else FAILS CI"]
    INV["INVARIANT — ADR-2153 is LIVE: the port 9095 AoE listener and its aoe-serve program are gone. Session control has no TCP listener, only a 0660 unix socket in group ab-sessions<br/>authorised by SO_PEERCRED (agentbox/docs/INGRESS-identity.md:244). port 9096 stays the one identity-gated door, proxy_port at agentbox/flake.nix:522,<br/>published 9096 port 9096 at agentbox/docker-compose.yml:48 (the exception is explained at flake.nix:3776-3778).<br/>That door fails closed, ADR-2210: while its boot config file is absent or unreadable it refuses every identity, and a validly signed key off a non-empty allowlist is refused, proxy.mjs:183-185.<br/>DEBT the previous boot's allow-list is served until the config is re-projected, and indefinitely if projection fails, nip98-config.sh:26-27. Under role_isolation the proxy runs as ab-ingress and the file is 1000:1000 mode 0600, so the door stays pending, nip98-config.sh:33."]
    D1["resolved ADR-2013, amended 2026-11-17 — the estate has THREE sanctioned LAN publishes,<br/>not one front door and not two. the main compose publishes only  port 9096<br/>(agentbox/docker-compose.yml:48) and the voice overlay adds the other two, each with a<br/>cited rationale on the SANCTIONED list (check-ports-loopback.mjs:100-104)<br/>and CI-enforced. The seven sidecar ports that were once sanctioned left the list: they carry no authentication.<br/>DEBT: the gate proves the loopback default, not the deployed address (AGENTBOX_SIDECAR_BIND=0.0.0.0 still passes)."]
    D2["resolved ADR-2013 closeout 2026-09-05 — the scanner is now a<br/>strict YAML PARSER, not an awk line-walker<br/>(check-ports-loopback.mjs:8-24). It rejects the flow-mapping<br/>and JSON-flow bypasses that previously passed, plus IPv6<br/>binds and non-sequence ports values (:39-41)."]
    D3["resolved ADR-2040 — code-server still binds 0.0.0.0:8080 inside the<br/>container while compose publishes 127.0.0.1:8080:8080<br/>(agentbox/docker-compose.yml:55), and a loopback PUBLISH constrains the<br/>HOST only: agentbox also joins visionclaw_network, so a PEER CONTAINER<br/>still reaches it. The hole was closed by AUTHENTICATION, not by<br/>rebinding — the flag is now --auth password, not --auth none<br/>(agentbox/flake.nix:3100), with the password minted 0600 at boot by<br/>entrypoint-unified.sh and never baked into the generated supervisor<br/>text (agentbox/flake.nix:3093-3099)."]
    D5["IMPLEMENTED ADR-2062: a separate declared-listener rule reads<br/>supervisor bind flags alongside the compose publish rule.<br/>Implicit or file-configured binds retain limits.<br/>ADR-2062-container-internal-bind-surface.md:61-74,<br/>check-ports-loopback.mjs:744-754"]
    D4["resolved — the stale --auth none COMMENT that used to survive at<br/>agentbox/docker-compose.yml near the port list is GONE from the<br/>generated artefact at HEAD; only the AUTO-GENERATED, do not edit by<br/>hand header remains (agentbox/docker-compose.yml:1). The generator<br/>(agentbox/flake.nix:3100 emits --auth password) and the committed<br/>artefact now agree, confirming the self-heal-on-regenerate DECISION."]

    D6["LISTENER, not a publish — the System One proxy binds 0.0.0.0 inside the container when network is true (agentbox.toml:915-916),<br/>never published, so any container on visionclaw_network can reach it and, when a cloud backend is selected, spend the vendor key, an accepted consequence<br/>(ADR-2139-system-one-judge-as-a-vendor-slot.md:362). CHANGED 2026-11-15: the shipped backend is the keyless local laya, agentbox.toml:913-914. It is on the listener list, check-ports-loopback.mjs:749-754, and refuses an Origin<br/>header or a non-JSON content type with 403 (server.rs:151-169). CONFIGURED: effective when the new agentbox image is activated"]

    SC --> R1
    SC --> R2
    R1 --> sanctioned
    R1 --> FAIL
    sanctioned --> INV
    P2 --> D1
    SC --> D2
    R1 --> D3
    INV --> D4
    D3 --> D5
    D5 --> D6
```

**Resolved:** ADR-2153 remains accepted and live with partial implementation. The port-9095 listener is retired, and port 9096 retains named operator routes. The old profile files were archived and checksum-verified before the mount was removed from compose and the flake. Removing the host volume is a separate operator step after a rebuild (`docs/adr/ADR-2153-session-plane-replaces-aoe.md:93-97`).

## ES-10.10 agentbox credential custody register — roles and open acceptance evidence
> **Superseded** by ES-10.14 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    subgraph reg["Provisional custody register — agentbox/docs/SECURITY-profiles.md 2026-09-04"]
        C1["Bridge identity / unwrap key<br/>AGENTBOX_BRIDGE_SK_FILE default /run/secrets/nostr.key<br/>under role_isolation held by ab-identity, agentbox/config/role-accounts.json:22-26<br/>legacy env fallback only while the flag is off"]
        C2["Shared server publisher identity<br/>ADR-2012 per-consumer split PENDING<br/>relay key list is build-projected"]
        C3["Proxy break-glass bearer<br/>NIP98_PROXY_ALLOW_BEARER read at process start<br/>under role_isolation a file of ab-ingress, role-accounts.json:47-52"]
        C4["Proxy browser-session signing secret<br/>NIP98_PROXY_SESSION_SECRET or per-boot random<br/>under role_isolation a file of ab-ingress"]
        C5["Session-plane socket authority (ADR-2153)<br/>no token: SO_PEERCRED ACL, uids 1000 and 961<br/>agentbox/config/custody/session-plane-acl.json:8-11"]
        C6["Dream remote-execution identity<br/>ssh/scp uses AMBIENT ssh config, no explicit identity file"]
        C7["VisionClaw legacy backup<br/>scripts/backup-secrets.sh: ZIP plus manifest"]
        C8["Agentbox Rust backup source<br/>services/secret-backup: tar inside age, owner-only output"]
        C9["Claude Code session permission posture (ADR-2116)<br/>agentbox.toml:720-735 [claude_code] bypassPermissions default<br/>plus deny rules (docker run/compose, ssh to machinelearn)"]
    end
    ST["STATUS — proposed governing surface. Every custodian,<br/>deployed location, rotation cadence and incident response<br/>time is UNCONFIRMED. No cadence is invented."]
    D1["PARTIAL — break-glass checks optional expiry and method/path scope.<br/>Unset bounds allow unbounded use. Acceptance/refusal logs include<br/>a fingerprint and counters, but durable per-use audit is unproven."]
    D2["TWO SOURCE PATHS — VisionClaw backup-secrets.sh still writes<br/>ordinary ZIP with an integrity check, without explicit encryption<br/>or permission hardening. Agentbox Rust backup refuses missing<br/>encryption authority and hardens output to 0600. Its existence<br/>does not replace the legacy script or prove deployed adoption."]
    D3["resolved Q15 2026-10-03 — agentbox/agentbox.toml:160 now names b4165401 (beema) the operator's<br/>NIP-07 signer for 31403 decisions, not visionclaw-server, which signs 31402<br/>as the house key; the older, lost beema key left the allowlist on 2026-11-21. The house key's own split is STAGED: K_browser and K_broker<br/>have null pubkeys and no use is withdrawn yet,<br/>agentbox/config/custody/g5-key-split.json:13-32"]
    D4["resolved ADR-2153 — the AoE daemon token and the proxy last-good cache<br/>retired with port 9095, so there is no daemon token to rotate. The ACL<br/>names uids, not secrets, session-plane-acl.json:8-11. The legacy register row<br/>still lists it, agentbox/docs/SECURITY-profiles.md:25."]
    D5["DIVERGENCE SOPS never executed (legacy ADR-109, accepted<br/>2026-05-09) — VisionClaw .env is PLAINTEXT today, no SOPS<br/>artifacts in tree."]
    D6["SCOPED OUT — ADR-2116 permission posture governs WHO can run<br/>tools inside a Claude Code session, not custody of a secret<br/>value. Deny rules (agentbox.toml:735) are pattern matches a<br/>sh -c wrapper evades, so it is access control, not a vault entry."]

    reg --> ST
    C3 --> D1
    C7 --> D2
    C8 --> D2
    C2 --> D3
    C5 --> D4
    ST --> D5
    C9 --> D6
```

## ES-10.12 agentbox custody step 1 — who can reach a credential, flag off versus role_isolation
> **Superseded** by ES-10.14 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    subgraph OFF["role_isolation = false, the shipped default"]
        direction TB
        O1["the entrypoint widens the host Docker socket o+rw for devuser<br/>agentbox/config/entrypoint-unified.sh:606-610"]
        O2["every program but bootstrap and tailscale runs as devuser, and PID 1's<br/>environment, .env included, reaches all of them"]
        O1 --> O2
    end
    subgraph ON["role_isolation = true"]
        direction TB
        A1["role programs run under their own uids 960-972, one per secret-bearing role<br/>agentbox/config/role-accounts.json:20-121"]
        A2["the socket is NOT widened, and a degraded:docker-socket state is written<br/>with a grep-able marker when devuser can still reach it<br/>agentbox/config/entrypoint-unified.sh:613-629"]
        A3["devuser's docker CLI points at the GET-only proxy /run/docker-ro.sock<br/>entrypoint-unified.sh:4081"]
        A4["the proxy allows GET and HEAD on ping, version, info, container list,<br/>inspect and logs only, refuses every upgrade with 403, and drops to uid 65534<br/>holding only the socket's group, agentbox/config/docker-read-proxy.cjs:39,<br/>docker-read-proxy.cjs:120-123, docker-read-proxy.cjs:130-139"]
        A1 --> A2 --> A3 --> A4
    end
    OFF --> ON
    GR["INVARIANT, unconditional — devuser is no longer a member of group root;<br/>the baked group file lists root with no members, agentbox/flake.nix:4277-4282.<br/>Baked, so undoing it needs a rebuild"]
    ON --> GR
    EG["The prompt egress register: 46 routes, each with what leaves, its destination class,<br/>its gate and its accepted-egress record, agentbox/config/egress-policy.json:48-72,<br/>rendered into SECURITY-profiles and validated by<br/>agentbox/scripts/ci/render-egress-register.js:84-100"]
    GR --> EG
    A2 -.-> OPEN2["R2, registered in AB-36: the socket is the HOST inode, already widened by earlier boots. Skipping the chmod<br/>does not narrow it; only a host-side chmod does, owner question Q2 and risk R2.<br/>agentbox/config/entrypoint-unified.sh:606-629"]
    EG -.-> DR["DRIFT: the register's nostr-gateway row says the operator key is in the gateway's<br/>environment, agentbox/config/egress-policy.json:447. True with the flag off only:<br/>under the flag the gateway reads the key file-only and, holding none, exits"]
```

**What it shows.** The agentbox half of the estate's custody posture after step 1. The flag-independent change is that devuser leaves group root. The flag-dependent changes are per-role accounts and the end of devuser's raw Docker socket, replaced by a read-only proxy. The prompt egress register is the companion catalogue of what can leave the container and on what authority.

**Why it is this way.** The custody design found three bypasses that voided any in-container boundary: host Docker access, root running devuser-influenced code, and secrets in PID 1's environment. Group-root membership was baked into the image, so its removal is unconditional. The rest ships behind `[security].role_isolation`, off by default and rebuild-class since ER-9 (the privilege change is baked, `../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:709`), until the owner's boot rehearsal (agentbox AB-36).

**Invariant:** devuser is not a member of group root in any image built at this revision, flag on or off (`../project/agentbox/flake.nix:4277-4282`).

**Open:** under `role_isolation` the entrypoint stops widening the Docker socket but cannot narrow it: the socket is the host's inode and earlier boots left it `o+rw`, so the boot records `degraded:docker-socket` and a host-side `chmod` is owed (`../project/agentbox/config/entrypoint-unified.sh:613-629`, `../project/agentbox/docker-compose.override.yml:114-116`).

**Drift (egress register vs role isolation):** the `nostr-gateway` row states that the operator key is in the process environment (`../project/agentbox/config/egress-policy.json:447`); that holds only with the flag off, since under the flag the gateway takes the key from a role-secret file it does not hold (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:337-338`).

## Custody audit qualification — 2026-09-07

ES-10.10 follows `proxy.mjs::verifyIdentity`, `breakGlassNotExpired` and `breakGlassScopeAllows`, the existing VisionClaw ZIP script, and Agentbox `services/secret-backup/src/main.rs::backup`. The encrypted implementation and legacy script coexist. No actual credential, backup, deployed configuration or restoration was inspected or exercised. Lifecycle acceptance remains open; see the [Agentbox audit](../../estate-review/2026-09-07-agentbox-audit.md).


The source closeout adds findings for missing profile intent and unnamed effective
flags, and refuses every finding in non-debug builds. Explicit intent is required;
no implicit locked profile is selected. That differs from ADR-2038's original
production-selector proposal, so the record remains partial pending owner decision.
Actual default release artefact probes rejected forbidden variables even when set
to zero; the receipt identifies that artefact and does not certify every image.

## ES-10.11 The sanctioned door list at this revision, and the one PROPOSED addition
> **Superseded** by ES-10.13 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    GATE["The ADR-2013 gate is a PARSER, not a line walker<br/>agentbox/scripts/ci/check-ports-loopback.mjs:8-20"]
    LIST["const SANCTIONED — the whole list, in one place<br/>agentbox/scripts/ci/check-ports-loopback.mjs:100-104"]
    GATE --> LIST

    subgraph DOORS["Three sanctioned non-loopback publishes"]
        D0["the sovereign ingress, port 9096<br/>check-ports-loopback.mjs:101"]
        D1["voice cockpit, ports 8443 and 8444<br/>check-ports-loopback.mjs:102-103"]
        D2["sidecar ports are not doors - browsercontainer 5903, 8931 and 9222 onto 9223, gui-tools 5905, 9876 and 9877,<br/>xr-runtime 5904 publish as AGENTBOX_SIDECAR_BIND defaulting to 127.0.0.1<br/>docker-compose.browsercontainer.yml:54,docker-compose.gui-tools.yml:46,docker-compose.xr-runtime.yml:64<br/>accepted only in those three files, check-ports-loopback.mjs:97-98,check-ports-loopback.mjs:657-660"]
    end
    LIST --> DOORS

    INV["INVARIANT — a publish that is not on this list, in any compose<br/>file, fails CI. The parser rewrite exists because the previous<br/>walker armed only on a line whose first token was ports, so the<br/>same port written as a nested flow mapping passed.<br/>agentbox/scripts/ci/check-ports-loopback.mjs:10-18"]
    DOORS --> INV

    PROP["PARTLY BUILT 2026-09-30 (d0fa1b80b) — the sidechain manifest block now<br/>gates three supervised programs, sidestr-producer, sidestr-mirror and<br/>sidestr-faucet, agentbox/flake.nix:3374,3392,3409 and agentbox/agentbox.toml:2028-2035.<br/>The chain plane is still NOT a door: no sidestr-node, no sidestr-bridge<br/>and no loopback port 9097 bind behind the nip98-proxy exist,<br/>agentbox/docs/BASELINE-container.md:284. The planned program is still<br/>agentbox/docs/adr/ADR-2098-chain-and-asset-urn-kinds-and-the-chain-nostr-plane.md:48-51"]
    INV --> PROP
    GATEDRIFT["DRIFT — ADR-2098 gates a validator-and-mirror sidestr-node on the<br/>sidechain enabled key and the producer on a separate signer key,<br/>agentbox/docs/adr/ADR-2098-chain-and-asset-urn-kinds-and-the-chain-nostr-plane.md:48-50.<br/>The build has no sidestr-node and gates the producer on the<br/>enabled key itself, agentbox/flake.nix:424,3363 and agentbox/agentbox.toml:2030, where it is now true again after the validated prefixes were recovered from the ENOSPC block-persistence failure (agentbox/agentbox.toml:2029); the key dominates mirrors, faucets and poker citizens, and a second sealed chain, dreamlab-txbt4, bakes its own per-chain programs when enabled (agentbox/agentbox.toml:2046, agentbox/flake.nix:3479)."]
    PROP --> GATEDRIFT

    NARROW["PROPOSED scope change to Invariant 6 — the relay allowlist governs<br/>IDENTITY ingress; chain ingress would be authenticated by consensus<br/>instead. Recorded as a proposed note, with the live compliance<br/>surface unchanged.<br/>agentbox/docs/INGRESS-identity.md:255"]
    PROP --> NARROW

    TENSION["resolved at this revision — two of the three doors, ports 8443 and 8444, are<br/>permanently sanctioned, and the manifest now records the voice plane ON<br/>(agentbox/agentbox.toml:2319), so the two no longer contradict. That key is<br/>descriptive sidecar state, flipped by voice up and down, not a boot gate,<br/>so neither answers whether voice is running. see ES-01.5"]
    D1 --> TENSION
```

## ES-10.13 Stratum exposure policy — loopback publish, and the controller refuses a non-loopback listen
```mermaid
flowchart TB
    RULE["compose rule: ports published on the host's loopback address only,<br/>the 127.0.0.1 prefixes must not change, the pod server publishes nothing<br/>deploy/compose.yml:7-9"]
    NODEP["node: 127.0.0.1 port 7460<br/>deploy/compose.yml:99"]
    GATEP["gate: 127.0.0.1 port 7461<br/>deploy/compose.yml:194"]
    FLAG["both pass --bind-private-network and listen on one network alias<br/>deploy/compose.yml:85, deploy/compose.yml:188"]
    subgraph CTRL["controller listen resolution, crates/stratum-controller/src/main.rs"]
        ARG["--listen must be loopback unless --bind-private-network is given<br/>stratum-controller/src/main.rs:75-79"]
        SCOPE["serve picks PrivateNetwork when the flag is set, otherwise LoopbackOnly<br/>stratum-controller/src/main.rs:431-436"]
        REFUSE["a non-loopback address under LoopbackOnly is an error<br/>stratum-controller/src/main.rs:363-368"]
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
        H1["each server may name an env_file<br/>crates/stratum-hub/src/config.rs:208"]
        H2["read_env_file refuses a group or other readable file<br/>config.rs:665-672 and one owned by neither root nor the hub user :673-679"]
        H3["the hub runs as root, node-shared, so every member reaches every server<br/>docs/crates/stratum-hub.md:115"]
        H1 --> H2
        H2 --> H3
    end
    subgraph RETIRE["docs/design/agentbox-retirement.md"]
        R1["file credentials are root-readable, absent from the audit log, not scoped to a member<br/>agentbox-retirement.md:45"]
        R2["every member shares the hub's tools, acceptable only with one member<br/>agentbox-retirement.md:46"]
        R3["RULE: a node may not admit a second member while any hub server holds a file credential<br/>agentbox-retirement.md:49"]
        R1 --> R2 --> R3
    end
    CTRL["the controller admits members<br/>crates/stratum-controller/src/main.rs"]
    NOREF["GAP: no code path joins the two. The controller crate source never mentions the hub,<br/>and stratum-host.sh has no hub check"]
    H3 --> R1
    R3 -.->|"stated, not enforced"| CTRL
    CTRL --> NOREF
    TARGET["target, not built: per-installation applications with a secret set through stratum app secret,<br/>encrypted to the node signer<br/>agentbox-retirement.md:45, :49"]
    R3 --> TARGET
    MAP["Agentbox secrets custody maps to the signer, job secrets and egress<br/>docs/diagrams/agentbox-to-stratum.md:26"]
    SIG -.-> MAP
```

**Open:** the second-member rule is not enforced. `git grep -i hub -- crates/stratum-controller/src` at 1cef320 has no hits and `deploy/host/stratum-host.sh` names no hub check, while the hub accepts `env_file` credentials (`../stratum/crates/stratum-hub/src/config.rs:208`, `../stratum/crates/stratum-hub/src/config.rs:657-679`) and the rule itself is recorded as outstanding work (`../stratum/docs/design/agentbox-retirement.md:49`). A node can therefore admit a second member with file credentials still in the hub; a host-script refusal, or relabelling the rule as procedure, is owed (verified).

**Tension:** the hub's credentials sit outside the signer's custody: the signer protects keys by a socket pair and a private volume (`../stratum/crates/stratum-signer/src/lib.rs:7-16`), but a hub `env_file` is held by root on the host with only a mode check (`../stratum/crates/stratum-hub/src/config.rs:665-679`), and the interim design accepts that (`../stratum/docs/design/agentbox-retirement.md:45`).
