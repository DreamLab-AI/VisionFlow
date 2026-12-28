---
id: AB-36
title: Role isolation and the identity port
area: agentbox
governing:
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
  - ../project/agentbox/docs/SECURITY-profiles.md
adrs: [ADR-2122, ADR-2027, ADR-2101, ADR-2078, ADR-2064]
sources:
  - ../project/agentbox/management-api/lib/junkiejarvis-agent.js
  - ../project/agentbox/config/nostr-gateway/gateway.cjs
  - ../project/agentbox/config/hooks/nostr-live-mirror.cjs
  - ../project/agentbox/scripts/dream-forum-suggestions.mjs
  - ../project/agentbox/services/dream-engine/src/relay.rs
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
  - ../project/agentbox/config/role-accounts.json
  - ../project/agentbox/config/lib/nip98-config.sh
  - ../project/agentbox/config/nip98-proxy/proxy.mjs
  - ../project/agentbox/config/nip98-proxy/config-path.mjs
  - ../project/agentbox/services/agentbox-manifest/src/role_accounts.rs
  - ../project/agentbox/flake.nix
  - ../project/agentbox/config/bake-devuser-privilege.sh
  - ../project/agentbox/management-api/lib/system-manifest.js
  - ../project/agentbox/docs/adr/ADR-2101-federation-topology-and-key-separation.md
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/docker-compose.override.yml
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/config/lib/role-custody.sh
  - ../project/agentbox/config/custody/identity-port-acl.json
  - ../project/agentbox/config/custody/env-classes.json
  - ../project/agentbox/scripts/ci/env-secret-inventory.js
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/mod.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/server.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/port.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/receipts.rs
  - ../project/agentbox/scripts/activation/role-isolation-rehearsal.sh
  - ../project/agentbox/scripts/activation/role-isolation-rehearsal.host.sh
  - ../project/agentbox/tests/config/role-isolation-rehearsal.test.sh
  - ../project/agentbox/tests/config/role-isolation-supervisor.test.sh
  - ../project/agentbox/docs/estate-closeout/x1-rehearsal-20261003T090708Z.json
verified_commit: 1ea5494a1a9eca5e8da62a3f7db7354970b1c0f2
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (Stratum): one workspace container and slot per member and the signer's two sockets; Stratum diagrams `docs/diagrams/work/04-slots-wipe-and-workspace-containers.md` (WK-04) and `docs/diagrams/node/06-key-custody-the-signer.md` (ND-06). The in-container identity port has no counterpart."
---

## For developers

**Source repair — 2026-11-03:** [AB-42](42-custody-callers-and-consumer-pins.md) records the later typed-consumer wiring and exact dependency acceptance; this topic is stamped at the same revision and keeps the activation limits. Until this change every secret in the container reached every process. Compose feeds `.env` to PID 1, supervisord passes its environment to every child, and every long-running program ran as devuser (uid 1000), so a 0600 key file protected nothing from a co-resident agent (AB-16.1, AB-16.7). ADR-2122 is X-1 step 1 of the custody programme (swarm `custody-isolation-2026-10-03`). It gives each secret-bearing role its own Unix account, delivers that role's secrets into a root-owned `/run/secrets/<role>/`, and moves the sovereign, operator and JunkieJarvis keys behind one process. That process, `nostr-pod-bridge serve-identity`, signs a closed set of named operations for callers it authorises by kernel peer uid. All of it sits behind `[security].role_isolation` (`agentbox.toml:2616`), which ships **false**. The flag was specified as boot-class and is catalogued rebuild-class, because the devuser sudo route is fixed at image build (`management-api/lib/system-manifest.js:97-98`, ER-9 in the ADR). The image always carries both supervisor configs, the accounts, the delivery plan and the port, and the entrypoint picks a shape at its final `exec`. With the flag off the boot is today's. Three changes ship unconditionally, because they close bypasses that would void any boundary: devuser leaves group `root`, the root boot `PATH` drops workspace paths and Stage B runs once per container start (AB-02), and `/run/secrets` becomes its own mount. A fourth bypass, the host Docker socket, only closes under the flag, and only fully once the host narrows the socket's mode (see the Open on AB-36.7). This topic covers the accounts table, the two supervisor configs, the `/run/secrets` delivery, the identity port's transport, authorisation and receipts, the environment classes, and the activation rehearsal. Boot ordering is in AB-02, the manifest key in AB-05, the compose mount and the browser sidecar's own key (Podkey, K_browser) in AB-06, the secrets inventory and the mirror child key in AB-16, governance signing in AB-14, and the baked producer upstream in AB-34. Not read here: the per-op signing code inside `port.rs` beyond its dispatch. The design (custody design §2, the swarm's working document) is recorded in ADR-2122, which is `proposed` with `implementation_status: partial` and `activation_status: inactive`. It may move only on a flag-on rehearsal receipt from the owner's rebuild.

## For the business

The assistant container holds keys that speak for the organisation: its Nostr identity, the forum house account, the payment chain's signing keys and the door's emergency credential. Until now any program in the container, including any AI agent's tool, could read all of them. One mistaken or compromised tool could therefore impersonate the organisation or move value. This change gives each of those keys a single owner. Only the program that needs a key can read it, and the identity keys never leave one dedicated signing service. Everyone else asks that service to sign for them. It signs only a fixed list of kinds of action and keeps a receipt of every decision. The agents keep working as before; they just no longer hold the keys. It is switched off today. It switches on only after the owner rebuilds the container and a rehearsal script proves every boundary from both sides. Two things remain outside its reach. Provider credentials (model APIs, GitHub and similar) stay with the agents by deliberate exception, because the agents are their users. And the host machine's Docker control socket has to be tightened on the host itself.

## AB-36.1 The accounts table: one uid per secret-bearing role, baked into the image

> **Superseded** by AB-36.8 at 11b9f26 (frozen at 59b1aca).

```mermaid
flowchart TB
    subgraph TABLE["config/role-accounts.json — the single source (schema line 3)"]
        RANGE["uid_range 960-979 (config/role-accounts.json:4)<br/>965 reserved: the host docker group (config/role-accounts.json:6)"]
        subgraph ROLES["roles — uid = gid, shell /sbin/nologin"]
            ID["ab-identity 960 (config/role-accounts.json:22-23)<br/>programs nostr-relay, serve-identity (config/role-accounts.json:25)<br/>sole holder of sovereign, JunkieJarvis, concierge keys"]
            GW["ab-gateway 961 (config/role-accounts.json:40-41)<br/>holds no key, signs through the port and reaches the session socket as an ab-sessions member (config/role-accounts.json:42)"]
            IN["ab-ingress 962 (config/role-accounts.json:47-48)<br/>break-glass bearer and session secret (config/role-accounts.json:52-53)"]
            SP["ab-spend 963 (config/role-accounts.json:57-58)<br/>account only, no program: Q6 defers the spend port (config/role-accounts.json:59-60)"]
            CH["ab-sidestr-dreamlab 964, ab-faucet-dreamlab 966<br/>ab-sidestr-dreamlab-txbt4 967, ab-faucet-dreamlab-txbt4 968<br/>(config/role-accounts.json:64, config/role-accounts.json:74, config/role-accounts.json:83, config/role-accounts.json:93)"]
            PK["ab-poker-citizen 970 (config/role-accounts.json:102-103)<br/>program poker-citizen, the forum poker house key (config/role-accounts.json:105)"]
            PK2["ab-poker-citizen-dreamlab-txbt4 971, ab-poker-coach 972<br/>(config/role-accounts.json:111-112, config/role-accounts.json:120-121)<br/>the BLAKES7 house seat and the practice coach, added 2026-10-03"]
            PK -.-> N2["INVARIANT: each poker seat's house key is delivered to its own uid; the programs are<br/>secret-bearing (config/role-accounts.json:16), each source the volume copy with the<br/>workspace file as legacy twin (config/role-accounts.json:107), each ledger a role-owned<br/>2750 dir seeded once (config/role-accounts.json:198-205)"]
            IN -.-> N7["DEBT ADR-2210, ADR-2122 amendment: under the flag the proxy runs as this uid, but the config file it reads is projected 1000:1000 mode 0600<br/>(config/lib/nip98-config.sh:33) and the proxy reads EACCES as an absent file (config/nip98-proxy/proxy.mjs:274-277), so the door stays pending<br/>and refuses every identity until a grant outside this tree makes the file readable. Activation prerequisite, not verified at runtime"]
        end
        GRP["group ab-identity-port 969<br/>members devuser, ab-identity, ab-gateway (config/role-accounts.json:131-134)"]
        GRP2["group ab-sessions 973, owner devuser (ADR-2153)<br/>members devuser, ab-gateway: the session plane socket group (config/role-accounts.json:139-144)<br/>the image build throws if it is missing (flake.nix:1966)"]
        DIR["dir /var/lib/agentbox/events/sign<br/>ab-identity:devuser 2750 (config/role-accounts.json:152-156)"]
    end
    subgraph BUILD["image build — flake.nix"]
        PW["agentbox-manifest role-accounts passwd >> /etc/passwd (flake.nix:4275)"]
        GR["agentbox-manifest role-accounts group >> /etc/group (flake.nix:4288)"]
        ROOTG["root:x:0: — devuser is no longer in group root (flake.nix:4282)<br/>UNCONDITIONAL, both modes, reversed only by a rebuild"]
        ROOTG -.-> N1["INVARIANT: devuser is not in group root in either mode (flake.nix:4282),<br/>probed from devuser by rehearsal check (f) (role-isolation-rehearsal.sh:25-26)"]
    end
    subgraph RUST["services/agentbox-manifest/src/role_accounts.rs"]
        VAL["validate (role_accounts.rs:297)<br/>a reserved uid is refused (role_accounts.rs:359)<br/>root, devuser, wheel, nobody are not role names (role_accounts.rs:584)<br/>a devuser-owned group must list devuser (role_accounts.rs:496-501)"]
        LINES["passwd_lines (role_accounts.rs:607)<br/>group_lines: role groups have NO members (role_accounts.rs:624)"]
    end
    TABLE --> VAL --> LINES
    LINES --> PW
    LINES --> GR
    GR --> ROOTG
```

**What it shows.** One JSON table names every role, its uid, its programs and its secrets, and the image build turns it into `/etc/passwd` and `/etc/group` lines through a Rust subcommand that validates it first. The table declares shared socket groups for the identity port and session plane (`config/role-accounts.json:129-144`). Role groups have no members, devuser included. **Why it is this way.** The rootfs is read-only and users are baked by Nix, so accounts cannot be switched at boot. They ship in both modes and are inert while the flag is off (ADR-2122 §1). uid 965 is skipped because a role with gid 965 would sit in the host Docker socket's group, and the Docker daemon is root on the host (`config/role-accounts.json:6`). Removing devuser from group `root` went first and alone, because no program documented a reason for the membership and only a rebuild reverses it.

## AB-36.2 Two supervisor configs from one transform, picked by the flag at exec

```mermaid
flowchart TB
    subgraph BUILD["image build"]
        TODAY["/etc/supervisord.conf — today's, rendered by flake.nix"]
        ISO["agentbox-manifest role-accounts isolate (flake.nix:4259)<br/>writes /etc/supervisord.roles.conf and /etc/agentbox/role-secrets.tsv"]
        TODAY --> ISO
        ISO --> R1["user=devuser becomes user=role (role_accounts.rs:967)"]
        ISO --> R2["environment= gains the role's /run/secrets paths (role_accounts.rs:1011)"]
        ISO --> F1["REFUSE: a role program not starting as devuser (role_accounts.rs:959)"]
        ISO --> F2["REFUSE: a secret-bearing program no role runs — the build fails (role_accounts.rs:908)"]
        ISO --> F3["INVARIANT: a user=devuser program outside secret_bearing_programs whose environment<br/>names a key variable fails the build (role_accounts.rs:918-927). Key variable = suffix<br/>_PRIVKEY_HEX, _SK or _KEY_FILE (role_accounts.rs:817) or a ROLE-class name or its file twin<br/>(role_accounts.rs:846-854, role_accounts.rs:821-843); the build passes env-classes.json<br/>to isolate (flake.nix:4259); unit test role_accounts.rs:1296-1309"]
        T["drift test: with user= and environment= removed<br/>the two configs are identical (tests/config/role-isolation-supervisor.test.sh:11-13)"]
        R1 --> T
        R2 --> T
    end
    subgraph BOOT["Stage A, config/entrypoint-unified.sh"]
        FLAG["AGENTBOX_ROLE_ISOLATION from [security].role_isolation (entrypoint-unified.sh:317)"]
        READY{"ab_role_isolation_ready<br/>roles config and plan present (role-custody.sh:59)"}
        UN["ROLE-ISOLATION-UNAVAILABLE: boot as flag off (entrypoint-unified.sh:328)"]
        PICK["ab_supervisord_conf_pick (role-custody.sh:48)<br/>called at entrypoint-unified.sh:1293"]
        EXEC["exec supervisord -c the picked config (entrypoint-unified.sh:1299)"]
        FLAG -->|"flag on"| READY
        READY -->|"no"| UN --> EXEC
        READY -->|"yes"| PICK --> EXEC
        FLAG -->|"flag off: /etc/supervisord.conf (entrypoint-unified.sh:1284)"| EXEC
    end
    BUILD --> BOOT
```

**What it shows.** The isolated config is a pure function of today's rendered config and the role table, computed at build time. It differs only in the role programs' `user=` and `environment=` lines, and the entrypoint chooses between the two configs at its last line. An image that lacks either artefact boots as if the flag were off, and says so loudly. **Why it is this way.** The design made the flag boot-class so the owner could flip it and roll it back with a restart (ADR-2122 §2); the catalogue now says rebuild-class, because the secrets, scrub and supervisor pick are read at boot but the devuser sudo route is baked at build, and a boot-only flip ends in `degraded:devuser-sudo` (`management-api/lib/system-manifest.js:97-98`). Deriving the second config instead of hand-writing it means the two cannot drift, and the build itself refuses a new secret-bearing program that has no role, so a new chain cannot ship without an account.

**Debt:** the design's `role-exec` launcher (environment clear, store-only `PATH`, umask 077) does not exist yet. The `only user= and environment= differ` contract is what keeps this step reviewable without it (`ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:327-329`).

## AB-36.3 /run/secrets: its own root mount, one sealed directory per role

```mermaid
flowchart TB
    MNT["/run/secrets tmpfs mode=711 uid=0 gid=0 noexec nosuid nodev<br/>docker-compose.yml:112, flake.nix:3973<br/>its OWN mount: devuser owns /run but cannot rename a mount point"]
    MNT --> MODE{"[security].role_isolation"}
    MODE -->|"off"| OFF["chown 1000:1000, chmod 0700 as before (entrypoint-unified.sh:359)<br/>devuser's /run/secrets/nostr.key is written as today"]
    MODE -->|"on"| PREP["ab_secrets_root_prepare: root 0711 (role-custody.sh:89)<br/>not a mount point: ROLE-ISOLATION-DEGRADED secrets-mount (role-custody.sh:99)"]
    PREP --> CAP["_ab_role_env_capture: each ROLE variable to /run/secrets/role/NAME 0400,<br/>then unset from PID 1 (entrypoint-unified.sh:460, list at entrypoint-unified.sh:382)"]
    CAP --> DEL["ab_role_secrets_deliver runs the plan (entrypoint-unified.sh:1287, role-custody.sh:218)"]
    subgraph PLAN["plan rows written by isolate"]
        P1["root (role_accounts.rs:1034)"]
        P2["role: dir 0500 plus home 0700 (role_accounts.rs:1036)"]
        P3["env: write PID 1's VAR, 0400, unset (role_accounts.rs:1039)"]
        P4["file: copy an at-rest source, 0400 (role_accounts.rs:1041)"]
        P5["sockdir ab-identity-port 0750, devuser-owned ab-sessions skipped (role_accounts.rs:1048-1050)"]
        P6["dir: receipts dir outside the mount (role_accounts.rs:1057)"]
        P1 --> P2 --> P3 --> P4 --> P5 --> P6
    end
    DEL --> PLAN
    PLAN --> SEAL["seal each role dir last: 0500 owned by the role (role-custody.sh:351-353)"]
    SEAL --> SCRUB["_ab_role_env_scrub: any ROLE variable still present is a LEAK, unset (entrypoint-unified.sh:1298)"]
    SCRUB --> X["exec supervisord (entrypoint-unified.sh:1299)"]
    MNT --> PG["BOTH modes, outside the role plan: _ab_pg_credential_prepare makes a devuser-owned<br/>ruvector-pg/ 0700 with the RuVector password 0600 inside this mount<br/>(entrypoint-unified.sh:473-475, entrypoint-unified.sh:486-488, entrypoint-unified.sh:507)<br/>OPEN: the rehearsal was not re-run with it present<br/>(ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:849)"]
```

**What it shows.** Under the flag, Stage A turns every role secret into a 0400 file in a 0500 directory owned by its role, inside a mount only root can write. The variables it came from leave PID 1's environment before supervisord starts, so no child inherits them. With the flag off, the same mount is handed to devuser as before. **Why it is this way.** `/run` is a tmpfs owned by uid 1000, so devuser can rename anything directly under it, root's entries included. Only a separate mount point is safe (ADR-2122's correction, `ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:434-441`). Delivery runs before supervisord, so no devuser process exists yet to race it, and it fails open with a counted, grep-able marker, leaving a role program with no secret to fail closed under supervisord (`config/lib/role-custody.sh:11-14`).

**Invariant:** under role_isolation, the runtime copy of each role secret is readable only by its role. The directory is sealed `0500` to the role (`config/lib/role-custody.sh:353`) inside a root `0711` mount (`docker-compose.yml:112`).

**Invariant (role_isolation vs the at-rest volume):** the flag confines the at-rest copies as well as the runtime ones. Under it the boot skips the devuser chown of the `agentbox-secrets` volume root (`config/entrypoint-unified.sh:565`) and calls `ab_custody_migrate` on the baked plan (`config/entrypoint-unified.sh:740`). The plan's `atrest` rows are every resolved file source plus each role's `at_rest` entries, and its `atrestdir` rows the table's `at_rest_dirs` (`role_accounts.rs:1066-1083`, `config/role-accounts.json:147-150`). `ab_custody_migrate` (`config/lib/role-custody.sh:447`) copies a missing canonical copy once from its legacy twin, hands every copy to its role at 0400 (`config/lib/role-custody.sh:556`) and each volume dir to root (`config/lib/role-custody.sh:567`); with the flag off `ab_custody_revert` (`config/lib/role-custody.sh:586`) hands them back (`config/entrypoint-unified.sh:742`). The faucets' sources are now the volume copies, the workspace files their legacy twins (`config/role-accounts.json:79`). Those twins are never deleted and stay devuser-readable by design until a manual purge (`ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:318-321`).

## AB-36.4 The identity port: one request's life

```mermaid
sequenceDiagram
    autonumber
    participant C as caller (devuser 1000 or ab-gateway 961)
    participant S as connection<br/>identity_port/server.rs:104
    participant P as Port.handle<br/>identity_port/port.rs:366
    participant A as Acl.grant<br/>identity_port/acl.rs:299
    participant R as Receipts.write<br/>identity_port/receipts.rs:124
    Note over S: serve-identity binds /run/secrets/ab-identity-port/identity.sock (identity_port/mod.rs:54)<br/>refuses a parent world-writable without sticky (identity_port/server.rs:47)<br/>or owned by neither root nor itself (identity_port/server.rs:64)<br/>socket chgrp ab-identity-port, mode 0660 (identity_port/server.rs:70-73)
    C->>S: one line of JSON, op and params
    S->>S: peer_cred, the kernel's SO_PEERCRED uid (identity_port/server.rs:106)
    S->>P: handle(peer, line) (identity_port/server.rs:137)
    P->>P: uid not in the ACL, refused (identity_port/port.rs:422)
    P->>P: op not in the closed list, refused (identity_port/port.rs:429)
    P->>A: is this op granted to this uid
    A-->>P: grant or none, none is refused (identity_port/port.rs:435)
    P->>P: sign with the held key for the named op only
    P->>R: one JSONL line, admit or refuse, no content and no secret
    R-->>P: written to a 0640 file (identity_port/receipts.rs:133)
    Note over P,R: INVARIANT: an admitted request whose receipt cannot be written<br/>is answered as a refusal and the signed result is withheld (identity_port/port.rs:381)
    P-->>C: one JSON response, the result or refused with a reason
```

**What it shows.** A caller writes one JSON line to a unix socket. The port takes the caller's uid from the kernel, not from anything the caller says, checks it against a static ACL and a closed operation list, signs only what the grant allows, and writes a receipt before it answers. A receipt that cannot be written turns an admission into a refusal. **Why it is this way.** ADR-2101 rules out a generic "sign this payload" port as a bypass, so the port offers named operations only. NIP-98 to a loopback HTTP port was rejected because the caller would need a key to sign the request, which brings back the key it must not hold (ADR-2122 §4). The existing Rust relay daemon became the service because it already loads the key and signs through an allowlist. The [1 November mesh audit](../../estate-review/2026-11-01-mesh-signer-and-custody.md) qualifies this boundary: UID identifies an account, ordinary event signing checks kind rather than catalogue semantics, and appended receipts are not a crash-durable protocol inbox. The earlier source pin is retained.

**Invariant:** authorisation is the peer uid from `SO_PEERCRED` (`services/nostr-pod-bridge/src/identity_port/server.rs:106`), never the socket mode. The socket group only narrows who can connect (`config/role-accounts.json:133`).

**Open (consumer cutover):** RESOLVED at source at agentbox 720e0d8 — beside the pods signer, JunkieJarvis (`../project/agentbox/management-api/lib/junkiejarvis-agent.js:1254-1262`), the gateway (`../project/agentbox/config/nostr-gateway/gateway.cjs:153-166`), the live-mirror hook (`../project/agentbox/config/hooks/nostr-live-mirror.cjs:417-418`), the nightly suggestions script (`../project/agentbox/scripts/dream-forum-suggestions.mjs:216-231`) and dream-engine (`../project/agentbox/services/dream-engine/src/relay.rs:150-168`) request purpose-bound operations when the flag is on and do not fall back to a key file on refusal; the flag-off path keeps the local key. ADR-2122 records this as source readiness only, not a flag-on or deployed result (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:860-868`).

## AB-36.5 What each caller may ask for

```mermaid
flowchart TB
    subgraph KEYS["keys held by ab-identity — config/custody/identity-port-acl.json"]
        CORE["core = file AGENTBOX_PRIVKEY_HEX, required, mirror root<br/>nip98 only to manifest:integrations.solid_pod_rs.base_url<br/>relays: loopback port 7777 and the workers relay (identity-port-acl.json:19-29)"]
        JJ["junkiejarvis = file JUNKIEJARVIS_PRIVKEY_HEX, optional (identity-port-acl.json:30-34)"]
        GK["gateway = the fixed legacy gateway child, derived inside the port from the mirror root, its file name is never opened (identity-port-acl.json:35-39, acl.rs:166-169)"]
        AG["agent_governance = file DREAM_GOVERNANCE_PRIVKEY_HEX, optional, marked agent_governance (identity-port-acl.json:40-45)"]
    end
    subgraph DEV["caller uid 1000 devuser (identity-port-acl.json:48-64)"]
        D1["pubkey: core, junkiejarvis, agent_governance (identity-port-acl.json:51)"]
        D2["nip98: core (identity-port-acl.json:52)"]
        D3["sign_event: core, kinds 38410-38413, 38415, 30840, 30841 and, since agentbox 2bc3fbc, 30078 (identity-port-acl.json:53)<br/>30078 only as the exact agent-mandate envelope, checked in check_mandate_envelope (port.rs:620, port.rs:926)<br/>and grantable only to sign_event on core, or the ACL fails to load (acl.rs:364-369)"]
        D4["forum_event: junkiejarvis, kinds 0, 1, 42, 31923 (identity-port-acl.json:54)"]
        D5["governance_event: agent_governance, kinds 31400, 31402, 5 (identity-port-acl.json:55)"]
        D6["nip42_auth: core, junkiejarvis, agent_governance (identity-port-acl.json:56)"]
        D7["nip17_wrap, nip17_unwrap, forum_grant_unwrap: junkiejarvis. forum_seal: junkiejarvis, kind 42 (identity-port-acl.json:57-60)"]
        D8["mirror_key, public identity only, and mirror_wrap, a self-DM signed inside custody (identity-port-acl.json:61-62, identity-port-acl.json:15)"]
    end
    subgraph GWC["caller uid 961 ab-gateway (identity-port-acl.json:65-74)"]
        G1["pubkey and nip42_auth: core, gateway (identity-port-acl.json:68-69)"]
        G2["nip17_wrap and nip17_unwrap: core, gateway (identity-port-acl.json:70-71)"]
        G3["mirror_key, public only (identity-port-acl.json:72)"]
    end
    NEVER["INVARIANT: NEVER_GRANTABLE_KINDS 27235, 22242, 31400-31405, 38414 (acl.rs:89-91)<br/>an ACL granting one fails to load (acl.rs:359-362)<br/>human governance decisions and graduations never carry the container key"]
    AGENTK["EXCEPTION, ER-6 (owner decision 2026-10-18): AGENT_GOVERNANCE_KINDS 31400 panel, 31402 case and kind 5 withdrawal (acl.rs:102)<br/>grantable only on forum_event or governance_event, only to a key declared agent_governance, never the mirror_root or the gateway child,<br/>never mixed with an ordinary key in one grant (acl.rs:241-243, acl.rs:330-356)<br/>OPEN: the shipped ACL declares that key and grants devuser governance_event on it, but the key is optional and the owner has to provision it (ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:860-868)"]
    NEVER --> AGENTK
    CORE --> DEV
    JJ --> DEV
    AG --> DEV
    CORE --> GWC
    GK --> GWC
    NEVER -.->|"checked at load"| DEV
    NEVER -.->|"checked at load"| GWC
    GWC -.-> DR2101["DRIFT: the ADR-2101 amendment still records the mirror_key<br/>secret export as standing, ADR-2101-federation-topology-and-key-separation.md:230-234<br/>but the shipped ACL and loader have retired it"]
```

**What it shows.** Two callers, each with an explicit list of operations, keys and, for raw event signing, kinds. Every other uid is refused before any parsing of the operation. Human governance kinds, NIP-98 and NIP-42 kinds can never be reached through `sign_event`, because their dedicated operations carry URL and relay checks that a raw signature would bypass. **Why it is this way.** The ACL is keyed by numeric uid and loaded once at start, and a manifest reference that does not resolve grants nothing (`config/custody/identity-port-acl.json:12`). Direct-message decryption is now a port operation: `nip17_unwrap` opens only a verified kind-14 envelope and `forum_grant_unwrap` only a zone-key grant or epoch ticket (`services/nostr-pod-bridge/src/identity_port/acl.rs:70-77`). The live-mirror child secret no longer leaves the port: a grant with `secret: true` is refused at load and `mirror_wrap` replaces it (`services/nostr-pod-bridge/src/identity_port/acl.rs:373-375`, `config/custody/identity-port-acl.json:15`).

## AB-36.6 Environment classes: what leaves PID 1 and what stays by exception

> **Superseded** by AB-36.9 at 1ea5494 (frozen at 06c2f70).

```mermaid
flowchart TB
    TAB["config/custody/env-classes.json — every env NAME the boot path and the role-secret readers use,<br/>in exactly one class, names only (env-classes.json:2)"]
    TAB --> ROLE["ROLE, 12 names (env-classes.json:36)<br/>sovereign, operator, bridge, JunkieJarvis, agent-governance, concierge, agent keys to ab-identity,<br/>break-glass bearer and session secret to ab-ingress, TAILSCALE_AUTHKEY to root"]
    TAB --> DC["DEVUSER_CLASS, 38 names at this revision (env-classes.json:98)<br/>each carries an exception, the Q8 default (env-classes.json:100)"]
    TAB --> NS["NON_SECRET (env-classes.json:252)"]
    ROLE --> EP["_AB_ROLE_ENV_VARS, NAME:role pairs (entrypoint-unified.sh:382)<br/>captured to files and unset under the flag only"]
    DC --> STAY["stay in devuser's ambient environment in BOTH modes"]
    CI["scripts/ci/env-secret-inventory.js --check"]
    CI -->|"entrypoint list must equal the ROLE set (env-secret-inventory.js:270-271)"| EP
    CI -->|"a DEVUSER_CLASS entry must name its exception (env-secret-inventory.js:262)"| DC
```

**What it shows.** The scrub is a denylist of role secrets, not an allowlist of the environment. Twelve names leave PID 1 under the flag. Thirty-eight names stay in the devuser class by recorded exception; since ADR-2164's amendment one of them, `RUVECTOR_PG_PASSWORD`, stays as a devuser file rather than an ambient variable. A CI check keeps the entrypoint's list and the table equal and refuses an exception without a reason. **Why it is this way.** A denylist leaves agent tooling working when the flag flips. The agents are the users of provider keys, so hiding those keys from devuser would break the agents and protect nothing (custody design §1, C8). Which of them should leave the ambient environment is owner question Q8, defaulted to "stay" for this step.

**Debt:** 38 DEVUSER_CLASS names (ADR-2122's own list still says 35), among them provider API keys, `BRIDGE_TOKEN`, `MANAGEMENT_API_KEY`, the System One vendor keys (SubQ and Typesafe, although the selected backend is now the keyless LAN route laya, `agentbox.toml:914`) and the ssh-agent socket path that grants use of every key the agent holds, remain in the agent environment by exception Q8 (`config/custody/env-classes.json:207`, `config/custody/env-classes.json:215`, `config/custody/env-classes.json:223`, `config/custody/env-classes.json:98`, `config/custody/env-classes.json:100`, `ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:264-265`).

**Invariant:** an environment name the gate finds read in its sources but in no class fails CI (`../project/agentbox/scripts/ci/env-secret-inventory.js:244`); the System One and Jev-checkpoints boot locals and the secret-shaped `FACTRAIL_API_KEY` are among the names it has to classify (`../project/agentbox/config/entrypoint-unified.sh:3130`, `../project/agentbox/config/entrypoint-unified.sh:2690`, `../project/agentbox/config/entrypoint-unified.sh:3275`). At this revision the table holds ROLE 12, DEVUSER_CLASS 38 and 714 NON_SECRET names, counted from the JSON at `0693c761c`; the gate itself was not re-run for this review, so the earlier recorded pass (715 names, at `6500582`) is not re-established here.

## AB-36.7 The activation rehearsal: two halves, one receipt, flag still off

```mermaid
flowchart TB
    subgraph IN["container half, as devuser (role-isolation-rehearsal.sh:4-7)"]
        A["(a) role secrets refused to devuser, /run/secrets a root 0711 mount (role-isolation-rehearsal.sh:10-12)"]
        A2["(a) socket dir: devuser can neither rename it nor create beside it (role-isolation-rehearsal.sh:284-291), checked only for role-owned groups, the devuser-owned ab-sessions has none (role-isolation-rehearsal.sh:175-178)"]
        B["(b) role programs RUNNING as their uid, environ unreadable (role-isolation-rehearsal.sh:13-14)"]
        C["(c) signing through the port verifies, refusals receipted (role-isolation-rehearsal.sh:15-18)"]
        D["(d) each chain's producer makes a block as its role (role-isolation-rehearsal.sh:19-21)"]
        E["(e) no role secret ambient, by NAME only (role-isolation-rehearsal.sh:22-23)"]
        F["(f) not in group 0, no docker socket, no sudo (role-isolation-rehearsal.sh:25-26)"]
    end
    subgraph HOST["host half, root on the host shell (role-isolation-rehearsal.host.sh:4-6)"]
        H1["root's view of (a), (b), (e)"]
        H2["h-socket: host socket mode RECORDED, not a gate (role-isolation-rehearsal.host.sh:18-19)"]
    end
    V{"verdict (role-isolation-rehearsal.sh:27-32)"}
    IN --> V
    HOST --> V
    V -->|"flag off"| ST["2 STAGED, every row not_applicable"]
    V -->|"flag on, all pass"| PA["0 PASS"]
    V -->|"any row fails"| FA["1 FAIL"]
    ST --> REC["committed receipt: verdict STAGED, flag false<br/>(x1-rehearsal-20261003T090708Z.json:4, x1-rehearsal-20261003T090708Z.json:8)"]
    PA --> ACC["ADR-2122 accepted and activated only on a flag-on PASS receipt<br/>from the owner's rebuild (ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:241-249)"]
```

**What it shows.** The rehearsal decides whether the flag may stay on. Its container half probes as devuser and its host half probes as root. A flag-off run is STAGED, not PASS. The only receipt in the repository is a STAGED run with the flag off. **Why it is this way.** The flag removes root's view from inside the container, so positive probes (a role can read its own file) need the host, and negative probes (devuser cannot) need devuser. Rebuilds and activation belong to the owner. Agents stop at "staged", and peer agent messages are not approval (`ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:248-249`).

**Open:** `role_isolation` ships off (`agentbox.toml:2616`) and is live only after the owner's boot rehearsal receipt. The decision is accepted only when both halves pass on a rebuilt image with the flag on, and `activation_status` moves only on that receipt (`ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:241-249`). The committed receipt is STAGED with the flag false (`docs/estate-closeout/x1-rehearsal-20261003T090708Z.json:4`, `docs/estate-closeout/x1-rehearsal-20261003T090708Z.json:8`).

**Open (R2):** the host Docker socket inode stays world-accessible until the host chmods it. The socket is a bind of the host inode that earlier boots widened, and skipping the chmod under the flag does not narrow it (`docker-compose.override.yml:115-116`). The flag-on boot can only detect and record `degraded:docker-socket` (`config/entrypoint-unified.sh:622`). The host half records the mode for the owner without gating on it (`scripts/activation/role-isolation-rehearsal.host.sh:18-19`), while ADR-2122 counts `degraded:docker-socket` as a failure (`ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:248`).

**Invariant:** the identity socket's directory cannot be renamed by devuser. It sits inside the root-owned `/run/secrets` mount (`docker-compose.yml:112`). Check (a) attempts the rename and a create beside it as devuser and passes only if both are refused (`scripts/activation/role-isolation-rehearsal.sh:284-291`). Test case 17 puts the directory under a devuser-writable parent, the `/run/agentbox` case, and shows (a) failing with the directory restored (`tests/config/role-isolation-rehearsal.test.sh:29-30`, `tests/config/role-isolation-rehearsal.test.sh:322`).

**Tension (sudoers vs the no-runtime-sudo design):** the sudo route now follows the BUILD-time flag, not the boot-time one. Built with `role_isolation` off, which is how it ships, the image keeps devuser in `wheel` (`../project/agentbox/flake.nix:4287`) and bakes a `NOPASSWD: ALL` drop-in (`../project/agentbox/config/bake-devuser-privilege.sh:44-47`, called at `../project/agentbox/flake.nix:4301`); built with it on, devuser leaves `wheel` and `root` and gets no drop-in (`../project/agentbox/config/bake-devuser-privilege.sh:29-39`). The same flake says the setuid wrapper is gone and there is no runtime escalation path (`../project/agentbox/flake.nix:4049-4053`). In the shipped image the grant is inert only because `no-new-privileges` is set (`../project/agentbox/docker-compose.yml:128`) and no setuid sudo ships, and an image built off but booted on records `degraded:devuser-sudo` rather than repairing it (`../project/agentbox/config/entrypoint-unified.sh:659`); check (f) probes `sudo -n true` (`../project/agentbox/scripts/activation/role-isolation-rehearsal.sh:593-594`). Reverting either guard on a flag-off build turns devuser back into root, past every role boundary in this topic.

**Drift (committed receipt vs rehearsal):** the committed receipt's uid table is "derived from /etc/agentbox.toml (design §2.2 numbering)" (`docs/estate-closeout/x1-rehearsal-20261003T090708Z.json:26`), from a run at an earlier commit (`docs/estate-closeout/x1-rehearsal-20261003T090708Z.json:16`). The rehearsal at this revision requires the baked table and plan, with no derived numbering (`scripts/activation/role-isolation-rehearsal.sh:41-43`). The receipt predates the rule it would now fail.

## AB-36.8 The ab-ingress door config: staged by root, read from the role's own directory

```mermaid
flowchart TB
    ENT["entrypoint Stage B calls ab_nip98_project with the workspace path as the flag-off destination<br/>../project/agentbox/config/entrypoint-unified.sh:2346"]
    ROLE{"ab_nip98_role_gid: AGENTBOX_ROLE_ISOLATION is 1 and ab-ingress resolves<br/>../project/agentbox/config/lib/nip98-config.sh:116-119"}
    PREP["ab_nip98_role_dir_prepare: refuses a symlinked or non-root /run/secrets or role dir, else install -d root:ab-ingress 0750<br/>../project/agentbox/config/lib/nip98-config.sh:135-145"]
    STAGE["projector writes into a staging dir under the root-only secrets root, then one mv -fT into place<br/>../project/agentbox/config/lib/nip98-config.sh:78"]
    OWN["ab_nip98_own: chmod 440 then chown root:ab-ingress<br/>../project/agentbox/config/lib/nip98-config.sh:156-159"]
    OFF["flag off: the whole projection runs as devuser through ab_nip98_as_devuser, env cleared, fds above 2 closed, so root touches nothing in the workspace<br/>../project/agentbox/config/lib/nip98-config.sh:89-105"]
    PATH["proxy picks its file by uid: uid 1000 the workspace copy, any other uid only AGENTBOX_SECRETS_DIR/nip98-proxy-config.json, no fallback<br/>../project/agentbox/config/nip98-proxy/config-path.mjs:22-31"]
    RD["proxy reads CONFIG_FILE, a null path is the same as an absent file: pending, every identity refused<br/>../project/agentbox/config/nip98-proxy/proxy.mjs:254, ../project/agentbox/config/nip98-proxy/proxy.mjs:274"]
    ENV["the role render injects AGENTBOX_SECRETS_DIR into the program environment, so the path is fixed before Stage B has run<br/>../project/agentbox/services/agentbox-manifest/src/role_accounts.rs:1007"]
    ENT --> ROLE
    ROLE -- yes --> PREP --> STAGE --> OWN
    ROLE -- no --> OFF --> STAGE
    ENV --> PATH --> RD
    OWN --> RD
    N1["INVARIANT: under the flag the file the door reads is root-written 0440 in a root-controlled directory, never the devuser-writable workspace copy<br/>../project/agentbox/config/nip98-proxy/config-path.mjs:4-7"]
    PATH -.-> N1
    N2["DEBT: the fallback in the entrypoint, used only when the lib is unreadable, still leaves 1000:1000 0600, so under the flag that path keeps the door closed rather than open<br/>../project/agentbox/config/entrypoint-unified.sh:2353-2356"]
    ENT -.-> N2
```

- **What it shows:** the frozen AB-36.1 note recorded that the ab-ingress proxy could not read a config file projected 1000:1000 mode 0600. The file now lands in `/run/secrets/ab-ingress` as root:ab-ingress 0440 and the proxy reads only that path when it is not uid 1000.
- **Why it is this way:** commit 11b9f26. A non-1000 uid must not reload whatever sits in the devuser-writable workspace directory (`../project/agentbox/config/nip98-proxy/config-path.mjs:4-6`), and root must not perform file operations there either.
- **Open:** the rehearsal in AB-36.7 was not re-run against this change, so the flag-on door reading its projected file is source-traced and covered by `tests/config/nip98-config-path.test.mjs`, not a runtime receipt.

## AB-36.9 Environment class counts — the record now carries the registry and the gate figures

```mermaid
flowchart TB
    REG["config/custody/env-classes.json at this stamp"]
    REG --> R["ROLE, 12 names<br/>../project/agentbox/config/custody/env-classes.json:36"]
    REG --> D["DEVUSER_CLASS, 38 names, each with an exception, Q8 by default<br/>../project/agentbox/config/custody/env-classes.json:98, ../project/agentbox/config/custody/env-classes.json:100"]
    REG --> N["NON_SECRET, 718 exact names, empty patterns list<br/>../project/agentbox/config/custody/env-classes.json:252"]
    DEC["ADR-2122 Decision list: DEVUSER_CLASS (35), kept as the 2026-10-03 figure<br/>../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:264"]
    NOTE["ADR-2122 class-count note, 2026-11-23: registry 38 and 12; the gate prints DEVUSER_CLASS 37<br/>because no scanned source reads SUBQ_API_KEY<br/>../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:945-947"]
    DEC -.-> NOTE
    D -.-> NOTE
    DEBT["DEBT: the 38 still stay in devuser's environment by exception Q8, owner disposition pending"]
    D -.-> DEBT
```

- **What it shows:** the frozen AB-36.6 recorded ADR-2122's list as still saying 35 against 38 in the registry. Agentbox 21fca7ea (PR #52) added a dated class-count note: the Decision's figures are historical and not rewritten, and the note states both the registry count (38) and the gate's count of names read (37). NON_SECRET has grown to 718 names; the counts were taken from the JSON at this stamp and the inventory gate was not re-run here.
- **Why it is this way:** the record is append-only, so the correction is a dated note beside the original list rather than an edit to it; the Q8 exception itself is unchanged.
