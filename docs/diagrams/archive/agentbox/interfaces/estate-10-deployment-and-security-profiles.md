---
id: ES-10
title: Deployment and security profiles across the estate
area: estate
governing:
  - ../project/docs/SECURITY-profiles.md
  - ../project/agentbox/docs/SECURITY-profiles.md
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
verified_commit: {visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## ES-10.8 agentbox exposure policy — loopback-by-default with a sanctioned list (ADR-2013)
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
    D1["RESOLVED ADR-2013, amended 2026-11-17 — the estate has THREE sanctioned LAN publishes,<br/>not one front door and not two. the main compose publishes only  port 9096<br/>(agentbox/docker-compose.yml:48) and the voice overlay adds the other two, each with a<br/>cited rationale on the SANCTIONED list (check-ports-loopback.mjs:100-104)<br/>and CI-enforced. The seven sidecar ports that were once sanctioned left the list: they carry no authentication.<br/>DEBT: the gate proves the loopback default, not the deployed address (AGENTBOX_SIDECAR_BIND=0.0.0.0 still passes)."]
    D2["RESOLVED ADR-2013 closeout 2026-09-05 — the scanner is now a<br/>strict YAML PARSER, not an awk line-walker<br/>(check-ports-loopback.mjs:8-24). It rejects the flow-mapping<br/>and JSON-flow bypasses that previously passed, plus IPv6<br/>binds and non-sequence ports values (:39-41)."]
    D3["RESOLVED ADR-2040 — code-server still binds 0.0.0.0:8080 inside the<br/>container while compose publishes 127.0.0.1:8080:8080<br/>(agentbox/docker-compose.yml:55), and a loopback PUBLISH constrains the<br/>HOST only: agentbox also joins visionclaw_network, so a PEER CONTAINER<br/>still reaches it. The hole was closed by AUTHENTICATION, not by<br/>rebinding — the flag is now --auth password, not --auth none<br/>(agentbox/flake.nix:3100), with the password minted 0600 at boot by<br/>entrypoint-unified.sh and never baked into the generated supervisor<br/>text (agentbox/flake.nix:3093-3099)."]
    D5["IMPLEMENTED ADR-2062: a separate declared-listener rule reads<br/>supervisor bind flags alongside the compose publish rule.<br/>Implicit or file-configured binds retain limits.<br/>ADR-2062-container-internal-bind-surface.md:61-74,<br/>check-ports-loopback.mjs:744-754"]
    D4["RESOLVED — the stale --auth none COMMENT that used to survive at<br/>agentbox/docker-compose.yml near the port list is GONE from the<br/>generated artefact at HEAD; only the AUTO-GENERATED, do not edit by<br/>hand header remains (agentbox/docker-compose.yml:1). The generator<br/>(agentbox/flake.nix:3100 emits --auth password) and the committed<br/>artefact now agree, confirming the self-heal-on-regenerate DECISION."]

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
    D3["RESOLVED Q15 2026-10-03 — agentbox/agentbox.toml:160 now names b4165401 (beema) the operator's<br/>NIP-07 signer for 31403 decisions, not visionclaw-server, which signs 31402<br/>as the house key; the older, lost beema key left the allowlist on 2026-11-21. The house key's own split is STAGED: K_browser and K_broker<br/>have null pubkeys and no use is withdrawn yet,<br/>agentbox/config/custody/g5-key-split.json:13-32"]
    D4["RESOLVED ADR-2153 — the AoE daemon token and the proxy last-good cache<br/>retired with port 9095, so there is no daemon token to rotate. The ACL<br/>names uids, not secrets, session-plane-acl.json:8-11. The legacy register row<br/>still lists it, agentbox/docs/SECURITY-profiles.md:25."]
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

## ES-10.11 The sanctioned door list at this revision, and the one PROPOSED addition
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

    TENSION["RESOLVED at this revision — two of the three doors, ports 8443 and 8444, are<br/>permanently sanctioned, and the manifest now records the voice plane ON<br/>(agentbox/agentbox.toml:2319), so the two no longer contradict. That key is<br/>descriptive sidecar state, flipped by voice up and down, not a boot gate,<br/>so neither answers whether voice is running. see ES-01.5"]
    D1 --> TENSION
```
