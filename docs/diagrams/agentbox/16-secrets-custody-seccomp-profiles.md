---
id: AB-16
title: Secrets custody, seccomp and runtime profiles
area: agentbox
governing:
  - ../project/agentbox/docs/SECURITY-profiles.md
  - ../project/agentbox/docs/INGRESS-identity.md
adrs: [ADR-2007, ADR-2026, ADR-2027, ADR-2033, ADR-2046, ADR-2122]
sources:
  - ../project/agentbox/docs/SECURITY-profiles.md
  - ../project/agentbox/config/seccomp-agentbox.json
  - ../project/agentbox/docs/GOVERNANCE-capabilities.md
  - ../project/agentbox/docker-compose.yml
  - ../project/agentbox/scripts/ci/check-seccomp.sh
  - ../project/agentbox/config/hooks/trust-seed.cjs
  - ../project/agentbox/config/hooks/nostr-live-mirror.cjs
  - ../project/agentbox/config/hooks/lib/egress-policy.cjs
  - ../project/agentbox/services/nostr-pod-bridge/src/egress_policy.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/session_summary.rs
  - ../project/agentbox/docs/adr/ADR-2026-session-mirror-egress-boundary.md
  - ../project/agentbox/config/nostr-gateway/gateway.cjs
  - ../project/agentbox/config/nip98-proxy/proxy.mjs
  - ../project/agentbox/management-api/lib/agent-identity.js
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/skills/email-search/SKILL.md
  - ../project/agentbox/docs/adr/ADR-2027-secret-custody-rotation-break-glass.md
  - ../project/scripts/backup-secrets.sh
  - ../project/agentbox/services/secret-backup/src/main.rs
  - ../project/agentbox/services/secret-backup/README.md
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/management-api/lib/system-manifest.js
  - ../project/agentbox/config/lib/role-custody.sh
  - ../project/agentbox/config/role-accounts.json
  - ../project/agentbox/services/agentbox-manifest/src/role_accounts.rs
  - ../project/agentbox/config/custody/env-classes.json
  - ../project/agentbox/config/custody/identity-port-acl.json
  - ../project/agentbox/config/custody/session-plane-acl.json
  - ../project/agentbox/services/agentbox-sessions/src/api.rs
  - ../project/agentbox/scripts/ci/env-secret-inventory.js
  - ../project/agentbox/config/hooks/lib/operator-key.cjs
  - ../project/agentbox/management-api/lib/role-secret.js
  - ../project/agentbox/services/nostr-pod-bridge/src/role_secret.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/bootstrap.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/lib.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/mirror_key.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/port.rs
  - ../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
  - ../project/agentbox/tests/runtime-contract/RC-X1-06.sh
  - ../project/agentbox/docs/adr/ADR-2101-federation-topology-and-key-separation.md
verified_commit: {agentbox: 3f66d51ff7614db0e6fac23f6d3d4350bccd4bd4, visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e}
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (Stratum): key custody in `crates/stratum-signer`, job secrets and egress, and the container boundaries; Stratum diagrams `docs/diagrams/node/06-key-custody-the-signer.md` (ND-06), `docs/diagrams/work/07-egress-and-secrets.md` (WK-07), `docs/diagrams/estate/03-trust-boundaries.md` (ES-03) and `docs/diagrams/estate/07-keys-and-cryptography-inventory.md` (ES-07)."
---

## AB-16.1 Container hardening posture — what actually confines the box

```mermaid
flowchart TB
    subgraph HOST["docker host"]
        CMP["docker-compose.yml:89-173"]
    end
    subgraph CTR["agentbox container"]
        SUP["supervisord PID 1 as ROOT<br/>required at boot for tmpfs subdirs, cert gen, chown to uid 1000"]
        PROG["every long-running program<br/>user=devuser uid 1000, except role programs<br/>under role_isolation, which run as their own uid 960-970"]
    end
    CMP -->|"read_only: true (docker-compose.yml:95)"| CTR
    CMP -->|"cap_drop: ALL (docker-compose.yml:96-97)"| CTR
    CMP -->|"cap_add: CHOWN FOWNER DAC_OVERRIDE AUDIT_WRITE KILL SETUID SETGID NET_ADMIN (docker-compose.yml:98-106)"| CTR
    CMP -->|"security_opt: no-new-privileges:true (docker-compose.yml:128)"| CTR
    CMP -->|"security_opt: seccomp=./config/seccomp-agentbox.json (docker-compose.yml:129)"| CTR
    CMP -->|"tmpfs: /tmp 8G, /run 256M, /etc/claude-code 1M root noexec for the managed floor file (docker-compose.yml:110), /run/secrets 8M root 0711 own mount, /var/log 128M, ~/.cache 4G, ~/.npm 4G, /usr/local/bin 8M exec+suid … (docker-compose.yml:108-126)"| CTR
    CMP -->|"deploy.resources: cpus 56 / memory 256G / pids 32768 limits, nvidia GPU count all reservation (docker-compose.yml:158-170)"| CTR
    SUP -->|"setgroups + setuid demotion"| PROG
    CMP -.-> N1["INVARIANT docker-compose.yml:89-94 — no runtime sudo.<br/>Root-at-boot via supervisord PID 1 is the ONLY elevation.<br/>No agent-facing process runs as root after bootstrap."]
    CMP -.-> N2["SETUID and SETGID are cap_add'ed for privilege DROPPING, not gaining.<br/>supervisord needs CAP_SETGID/CAP_SETUID to demote children to devuser.<br/>no-new-privileges:true neuters setuid FILE BITS at execve, which is a different axis and does not replace these caps."]
    CTR -.-> N3["DIVERGENCE — ADR-2007 governs configuration separation only.<br/>Profile isolation replaced Linux pseudo-user isolation, so profiles are NOT an OS boundary.<br/>SECURITY-profiles states this explicitly. Every profile shares uid 1000."]
    PROG -.-> N4["role_isolation OFF, the shipped default — a same-uid boundary. Every supervised program, MCP server, skill and agent runs as devuser,<br/>so each can read every other's 0600 key file and the mirror key, and uid 1000 is admitted to the session socket by design. see AB-16.7"]
    PROG -.-> N6["INVARIANT under role_isolation — each role's runtime secrets sit in /run/secrets/role, a 0500 dir of 0400 files<br/>owned by that role, config/lib/role-custody.sh:107-114, role-custody.sh:352-356. Under the flag the at-rest volume<br/>is skipped by the devuser chown, entrypoint-unified.sh:565, and made root 0700 by ab_custody_migrate, role-custody.sh:567. see AB-16.13, AB-36"]
    CMP -.-> N5["The GPU/CPU resource envelope (docker-compose.yml:158-170) is a scheduling ceiling,<br/>not a security boundary — it widens the pids limit and grants a whole GPU;<br/>the confinement posture is entirely the caps/read_only/seccomp lines above. see AB-06"]
```

## AB-16.2 The seccomp profile is a supplemental denylist, not a sandbox

```mermaid
classDiagram
    class SeccompProfile {
        <<agentbox/config/seccomp-agentbox.json>>
        +string defaultAction
        +List~string~ architectures
        +List~SyscallRule~ syscalls
    }
    class RuleAfAlg {
        <<syscalls[0]>>
        +names socket
        +action SCMP_ACT_ERRNO
        +errnoRet 1
        +arg index 0 value 38 op SCMP_CMP_EQ
    }
    class RuleHighRisk {
        <<syscalls[1] — 46 names>>
        +action SCMP_ACT_ERRNO
        +errnoRet 1
        +args empty
    }
    class DockerDefault {
        <<overridden by explicit profile selection>>
        +not implicitly stacked
    }
    SeccompProfile --> RuleAfAlg
    SeccompProfile --> RuleHighRisk
    SeccompProfile ..> DockerDefault : explicit security_opt overrides default
    note for SeccompProfile "defaultAction = SCMP_ACT_ALLOW. This is INTENTIONALLY allow-by-default.<br/>The file calls itself supplemental, but explicit Docker security_opt selects it IN PLACE OF the default profile.<br/>An allowlist was REJECTED deliberately — the workload surface (Chromium, CUDA, Godot) is too wide to enumerate safely without breakage.<br/>architectures: SCMP_ARCH_X86_64, X86, AARCH64, ARM."
    note for RuleAfAlg "CVE-2026-31431 'Copy Fail' — blocks AF_ALG (family 38) socket creation,<br/>the algif_aead local privesc via splice(). Arg-indexed, so other socket families are unaffected."
    note for RuleHighRisk "add_key bpf clock_adjtime clock_settime create_module delete_module finit_module get_kernel_syms get_mempolicy<br/>init_module ioperm iopl kcmp kexec_file_load kexec_load keyctl lookup_dcookie mbind mount move_pages nfsservctl<br/>perf_event_open pivot_root process_vm_readv process_vm_writev ptrace query_module quotactl reboot request_key<br/>set_mempolicy setns settimeofday stime swapon swapoff sysfs _sysctl umount umount2 unshare uselib userfaultfd ustat vm86 vm86old"
    note for DockerDefault "DIVERGENCE — reading this file as the confinement boundary is wrong.<br/>Confinement comes from the COMBINATION: cap_drop ALL, read_only root, uid 1000, no-new-privileges,<br/>plus the selected custom seccomp profile and any independently configured host controls. Docker's default is not automatically stacked. see AB-16.1"
```

## AB-16.3 check-seccomp.sh — the invariant gate

```mermaid
sequenceDiagram
    autonumber
    participant CI as CI / pre-rebuild
    participant SH as check-seccomp.sh<br/>agentbox/scripts/ci/check-seccomp.sh
    participant F as seccomp-agentbox.json<br/>agentbox/config/seccomp-agentbox.json
    participant NODE as embedded node heredoc

    CI->>SH: sh scripts/ci/check-seccomp.sh
    SH->>SH: set -eu then ROOT resolve then FILE = $ROOT/config/seccomp-agentbox.json
    alt file missing
        SH-->>CI: fail "missing $FILE" then exit 1
    end
    SH->>NODE: node - FILE BASELINE (all 46 syscall names)
    NODE->>F: JSON.parse(readFileSync)
    alt parse throws
        NODE-->>CI: FAIL — the profile no longer parses
    end
    NODE->>NODE: assert doc.defaultAction === 'SCMP_ACT_ALLOW'
    Note over NODE: the gate asserts the profile STAYS allow-by-default — a well-meaning switch to a denylist default would FAIL this check,<br/>because that would silently turn a supplemental layer into a broken half-allowlist
    loop for each REQUIRED syscall
        NODE->>F: find an SCMP_ACT_ERRNO rule whose names include it
        alt not found
            NODE-->>CI: FAIL — a denial was dropped
        end
    end
    NODE-->>CI: exit 0
    Note over SH,NODE: RESOLVED ADR-2046 — all 46 unconditional syscall denials are gate-protected.<br/>The gate separately verifies socket / argument index 0 / AF_ALG 38 / SCMP_CMP_EQ.<br/>This is a structural source gate, not an attestation of a running container filter.
```

## AB-16.4 Boot privilege drop and the trust-seed hook

```mermaid
sequenceDiagram
    autonumber
    participant D as docker run
    participant SUP as supervisord PID 1 (root)
    participant EP as entrypoint-unified.sh<br/>agentbox/config/entrypoint-unified.sh
    participant TS as trust-seed.cjs<br/>agentbox/config/hooks/trust-seed.cjs
    participant CFG as ~/.claude.json
    participant CC as unattended claude sessions
    participant OP as operator, post-boot worktree

    D->>SUP: PID 1 as root — tmpfs subdir creation, cert generation, chown runtime dirs to uid 1000
    SUP->>EP: run bootstrap
    rect rgb(255,248,235)
    Note over EP,TS: trust pre-acceptance, ONCE at boot — entrypoint-unified.sh:1807-1820
    EP->>TS: node /opt/agentbox/config/hooks/trust-seed.cjs, gated on AGENTBOX_TRUST_SEED != 0 (entrypoint-unified.sh:1818-1819)
    Note over EP: DRIFT (resolved) — trust-seed is deliberately NOT a SessionStart hook any more.<br/>entrypoint-unified.sh:1813-1815: the old registration walked ~1,170 paths (avg 3.2s) per session start<br/>and raced Claude Code's own writes to ~/.claude.json — hooks-reconcile prunes any stale registration.
    end
    TS->>TS: parseArgs — depth default 5, --dry-run, extra paths
    TS->>CFG: store list is ~/.claude.json plus every wrapper-profile store whose profiles/slug/.claude/.claude.json already exists (trust-seed.cjs:78-86, :91)
    TS->>CFG: per store, read projects.<abs path> (trust-seed.cjs:98)
    loop per store: workspace root plus every git checkout or worktree under it, bounded by depth
        TS->>CFG: mark trusted, SKIP node_modules target .tmp .cache .venv venv .git dist build
    end
    Note over TS,CFG: INVARIANT trust-seed.cjs:18 — never removes or overwrites other per-project state. Idempotent, safe to run at any time.
    alt any error
        TS-->>EP: one line to stderr then exit 0 — FAIL-OPEN so hooks and boot never stall (trust-seed.cjs:129)
    end
    SUP->>CC: start every long-running program with user=devuser
    CC-->>CC: no "Do you trust the files in this folder?" dialog, for every checkout that existed at boot
    OP->>TS: node /opt/agentbox/config/hooks/trust-seed.cjs <path> — manual, for a worktree made AFTER boot (entrypoint-unified.sh:1816)
    Note over TS,CC: rationale trust-seed.cjs:23 — observed 2026-09-02, ten Opus worker panes sat dead for an hour behind the trust gate.<br/>DIVERGENCE — this pre-accepts a SECURITY prompt for unattended agents. It is a deliberate availability-over-confirmation trade, not a hardening measure.
```

## AB-16.5 Derived keys — HMAC-SHA256 domain separation

```mermaid
sequenceDiagram
    autonumber
    participant ENV as operatorKeyHex<br/>agentbox/config/hooks/lib/operator-key.cjs:55
    participant GW as gateway.cjs<br/>agentbox/config/nostr-gateway/gateway.cjs:153-176
    participant MIR as deriveChildKey<br/>agentbox/config/hooks/nostr-live-mirror.cjs:212
    participant PORT as identity port KeyRing<br/>agentbox/services/nostr-pod-bridge/src/identity_port/port.rs:99
    participant PHONE as operator phone (Amethyst)
    participant RELAY as relays

    rect rgb(235,245,255)
    Note over ENV,GW: gateway identity — gateway.cjs:153-176
    alt role_isolation on, the port is selected
        GW->>PORT: pubkey of core and of the gateway key, a custom derivation tag is refused (gateway.cjs:156-164)
        Note over PORT: the port derives the gateway child itself from the mirror root with the fixed tag agentbox-gateway-v1 and never opens a file for it (port.rs:142-159, acl.rs:155-158)
        alt port unavailable or answers a non-hex key
            GW-->>GW: log "identity port unavailable" then process.exit(0) (gateway.cjs:166)
        end
        Note over GW: as ab-gateway it holds no key file and signs and unwraps only through the port
    else role_isolation off
        GW->>ENV: operatorKeyHex (gateway.cjs:168)
        ENV-->>GW: first non-empty of AGENTBOX_PRIVKEY_HEX, AGENTBOX_BRIDGE_SK, OPERATOR_NOSTR_PRIVKEY (operator-key.cjs:58)
        alt not 64-hex
            GW-->>GW: log "no operator key (AGENTBOX_PRIVKEY_HEX) — exiting" then process.exit(0) (gateway.cjs:169)
            Note over GW: FAIL-CLOSED by exit — the gateway refuses to run keyless rather than degrading
        end
        GW->>GW: adminPub = getPublicKey(rawSk) — the ONLY pubkey allowed to command (gateway.cjs:170-171)
        alt AGENTBOX_GATEWAY_IDENTITY === 'gateway'
            GW->>GW: sk = HMAC-SHA256(operator_sk, AGENTBOX_GATEWAY_KEY_TAG or 'agentbox-gateway-v1') (gateway.cjs:172-173)
        else default 'operator'
            GW->>GW: sk = rawSk — the gateway signs AS the operator (gateway.cjs:174)
            Note over GW: DIVERGENCE — the DEFAULT identity is 'operator', so out of the box the gateway holds and signs with the ROOT operator key.<br/>The derived-child mode exists but is opt-in via env.
        end
    end
    GW->>RELAY: auth and receive as the gateway pubkey, reply to AGENTBOX_GATEWAY_REPLY_TO or adminPub (gateway.cjs:178)
    end
    rect rgb(240,255,240)
    Note over MIR,PHONE: mirror child key — nostr-live-mirror.cjs:212-223, operator hex from operatorKeyHex (nostr-live-mirror.cjs:215)
    alt role_isolation on
        MIR->>PORT: mirror_key for the public identity, mirror_wrap for the wrapped self-DM (nostr-live-mirror.cjs:417-418, nostr-live-mirror.cjs:489)
        PORT-->>MIR: public key and npub only, the child secret never leaves the port (port.rs:877-884, port.rs:767-780)
    else role_isolation off
        MIR->>MIR: cached in _childCache, computed once per process
        alt AGENTBOX_MIRROR_CHILD === '0'
            MIR-->>MIR: null — child mode off, LEGACY operator-self-DM path is used instead
        else operator key not 64-hex
            MIR-->>MIR: null — same legacy fallback, sealed under a throwaway sender when no operator key is readable (nostr-live-mirror.cjs:226-234)
        else
            MIR->>MIR: child_sk = HMAC-SHA256(operator_sk, AGENTBOX_MIRROR_KEY_TAG or 'agentbox-mirror-v1')
            MIR->>PHONE: only the CHILD nsec is imported to the device — the root operator key stays off the phone
            Note over MIR,PHONE: rotatable by bumping the tag. The mirror is a self-DM on the child identity, and the child signs nothing of consequence. see AB-13
        end
    end
    end
    Note over MIR,PHONE: TENSION RESOLVED at agentbox 720e0d8 — the port used to grant devuser mirror_key with secret true and return the child secret.<br/>The loader now refuses secret true (acl.rs:353-355), mirror_key returns the public identity only (port.rs:877-884) and the hook signs through mirror_wrap (nostr-live-mirror.cjs:489),<br/>so under the flag the phone's key stays in ab-identity. ADR-2101 calls a generic sign-this-payload port a bypass (ADR-2101:110-111)
    Note over GW,MIR: DIVERGENCE ADR-2027 — neither derived key appears in the SECURITY-profiles provisional custody register.<br/>Both are bespoke HMAC-SHA256 constructions rather than a standard KDF (HKDF), and rotation is "bump the env tag" with no revocation of the previously derived child at any relay.
```

## AB-16.6 Break-glass — the least governed credential

```mermaid
sequenceDiagram
    autonumber
    participant ATK as any LAN client
    participant PX as nip98-proxy verifyIdentity<br/>agentbox/config/nip98-proxy/proxy.mjs:543
    participant CT as constantTimeEqual<br/>agentbox/config/nip98-proxy/proxy.mjs:457
    participant UP as upstream (named routes or mgmt-api)
    participant ADR as ADR-2027 requirement<br/>agentbox/docs/adr/ADR-2027-secret-custody-rotation-break-glass.md

    ATK->>PX: Authorization Bearer <token> on port 9096 over the LAN
    alt BREAK_GLASS unset or unreadable (proxy.mjs:53 roleSecret NIP98_PROXY_ALLOW_BEARER, file-only under role_isolation, proxy.mjs:38-52)
        PX-->>ATK: branch skipped entirely — break-glass disabled
    else configured
        PX->>CT: constantTimeEqual(token, BREAK_GLASS) (proxy.mjs:553)
        alt no match
            PX-->>ATK: fall through to the NIP-98 branch. see AB-10.3
        else match
            CT-->>PX: true
            PX->>PX: breakGlassNotExpired() (proxy.mjs:554) — ADR-2027: matching the token alone is not sufficient
            alt expired
                PX->>PX: breakGlassUse.refused++, log warn break-glass REFUSED (proxy.mjs:555-562)
                PX-->>ATK: ok false, break_glass_expired
            else not expired
                PX->>PX: breakGlassScopeAllows(req.method, req.url) (proxy.mjs:564)
                alt out of scope
                    PX->>PX: breakGlassUse.refused++, log warn break-glass REFUSED (proxy.mjs:565-572)
                    PX-->>ATK: ok false, break_glass_out_of_scope
                else in scope
                    PX->>PX: breakGlassUse.accepted++, log warn break-glass USED with fingerprint, NOT the token (proxy.mjs:574-586)
                    PX->>PX: ok true, pubkey BREAK_GLASS_PUBKEY, mode "break-glass" (proxy.mjs:587)
                    PX->>UP: forward with X-Agentbox-Pubkey = the sentinel
                    Note over PX,UP: the sentinel identity is NOT a real pubkey, so every downstream attribution for this request is a placeholder
                end
            end
        end
    end
    rect rgb(255,240,240)
    Note over ADR,PX: ADR-2027 lifecycle acceptance remains open
    ADR-->>PX: expiry check exists — unset expiry permits unbounded lifetime
    ADR-->>PX: method and path scope checks exist — unset scope is unrestricted
    ADR-->>PX: fingerprinted acceptance/refusal logs exist — durable per-use receipt is unproven
    ADR-->>PX: full lifecycle needs configured bounds, custodians and tested revocation
    end
    Note over ADR: OPEN — ADR-2027 sets verified_paths to the empty list, the record's own escape<br/>hatch for an assertion that is not mechanically checkable, and leaves verified_commit<br/>pinned at an older sha as a provenance pointer rather than bumping it<br/>(docs/adr/ADR-2027-secret-custody-rotation-break-glass.md:199-204).<br/>So the custody claims this diagram leans on are attested by reading, not by a gate
    Note over ATK,PX: DIVERGENCE INGRESS-identity "Break-glass bearer over the LAN" — accepted on port 9096 AND via ?access_token= / ?bearer= on WS upgrades.<br/>A single shared secret bypasses NIP-98 entirely. Documented opt-in, but a full identity bypass while enabled. see AB-10.9
    Note over ADR: ADR-2027 record status: decision proposed, implementation none, activation inactive.<br/>Policy status remains proposed for the complete lifecycle.<br/>Optional bounds and fingerprint logs ARE implemented — lifecycle completion and deployed configuration are not certified.
```

## AB-16.7 Key files at 0600 — what that boundary is and is not

```mermaid
sequenceDiagram
    autonumber
    participant AI as agent-identity loadOrMint<br/>agentbox/management-api/lib/agent-identity.js:128
    participant KF as profile key file
    participant SOCK as session-plane socket<br/>agentbox/services/agentbox-sessions/src/api.rs:37
    participant BSK as bridge key<br/>AGENTBOX_BRIDGE_SK_FILE default /run/secrets/nostr.key
    participant PEER as any co-resident devuser process

    AI->>KF: writeFileSync(privHex, mode 0o600) then chmodSync 0o600 (agent-identity.js:165-166)
    Note over AI,KF: comment at agent-identity.js:160-161 — "Persist with 0600 so the key survives a restart of this profile and no other uid can read it"
    SOCK-->>SOCK: bind() chgrps to ab-sessions and chmods 0660 (api.rs:47-49), authorisation is the SO_PEERCRED uid against the ACL, never the mode (api.rs:70-74)
    BSK-->>BSK: loaded by load_agent_sk, the legacy environment fallback honoured only while role_isolation is off (lib.rs:179-181)
    rect rgb(255,240,240)
    alt role_isolation off, the shipped default
        Note over PEER,BSK: the residual limit, stated in the governing docs
        PEER->>KF: read — SUCCEEDS, same uid
        PEER->>SOCK: connect — ADMITTED, uid 1000 is in allowed_uids (session-plane-acl.json:8-11)
        PEER->>BSK: read — SUCCEEDS, the boot writes it 0400 devuser (entrypoint-unified.sh:1124-1133)
    else role_isolation on
        PEER->>BSK: read — REFUSED, the runtime copy is /run/secrets/ab-identity/nostr.key, 0400 ab-identity in a 0500 dir (role-accounts.json:27)
        PEER->>KF: read — still SUCCEEDS, per-agent DID keys stay devuser files and are not in the port's keyring (identity-port-acl.json:18-45)
        PEER->>SOCK: connect — still ADMITTED for uid 1000, and ab-gateway uid 961 joins it (session-plane-acl.json:10), session control is devuser-class by design
    end
    end
    Note over PEER: DIVERGENCE GOVERNANCE-capabilities item 5 (docs/GOVERNANCE-capabilities.md:418-419) now says<br/>"Session control is peer-authorised (ADR-2153)": the token file that "raises the bar but does not isolate same-uid peers" is gone,<br/>but uid 1000 is admitted to the socket by design, so same-uid control of sessions remains.<br/>With the flag off the old sentence still applies verbatim to the agent key and the bridge key. see AB-16.1
    Note over PEER,BSK: INVARIANT — under role_isolation the AT-REST copies are role-only too: the boot skips the devuser chown of /var/lib/agentbox/secrets<br/>(entrypoint-unified.sh:565) and calls ab_custody_migrate (entrypoint-unified.sh:740), which hands each registry copy to its role 0400<br/>(role-custody.sh:556) and the volume dir to root (role-custody.sh:567). Legacy workspace twins stay devuser-readable by design (ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:318-321)
    Note over AI,KF: DIVERGENCE SECURITY-profiles custody row — persistence failure is NON-FATAL (agent-identity.js:168-171),<br/>so a container can run a whole session on an in-memory key that vanishes at restart. "Key persistence failure can produce a valid but unstable identity." see AB-11.2
```

## AB-16.8 A secret's lifecycle — implemented versus proposed

```mermaid
stateDiagram-v2
    [*] --> Provisioned
    Provisioned --> InUse : loaded at boot from env, key file or daemon state file
    InUse --> InUse : used per request with no per-use receipt
    InUse --> Derived : HMAC-SHA256 with a domain tag produces a child (gateway, mirror)
    Derived --> InUse
    InUse --> BackedUp : scripts/backup-secrets.sh collects selected config names into a ZIP
    BackedUp --> InUse
    InUse --> RotatedProposed : ADR-2027 rotation cadence
    InUse --> RevokedProposed : ADR-2027 revocation path
    RotatedProposed --> [*]
    RevokedProposed --> [*]
    note right of Provisioned
        IMPLEMENTED. Storage interfaces exist and are source-verified:
        0600 profile key file, /run/secrets/nostr.key,
        NIP98_PROXY_ALLOW_BEARER and NIP98_PROXY_SESSION_SECRET
        captured at process start. Under role_isolation the root boot
        copies each role's secrets into its own /run/secrets subdirectory
        at 0400 and unsets the variables before supervisord. see AB-16.13
    end note
    note right of BackedUp
        PARTIAL and unverified. SECURITY-profiles: the backup script invokes
        ordinary zip and unzip integrity testing with NO encryption flags and
        no explicit umask or chmod. Final permissions depend on the invoking
        environment. Integrity testing is not a recovery exercise. The script
        was not run and no backup contents were inspected.
    end note
    note right of RotatedProposed
        NOT IMPLEMENTED. ADR-2027 is proposed / none / inactive.
        No cadence, no custodian, no incident window, no revocation
        procedure and no dated failure-recovery receipt exists for
        any of the seven register rows.
    end note
    note right of RevokedProposed
        NOT IMPLEMENTED, and structurally expensive. The relay allowlist
        is baked at nix build (relayAllowedPubkeysCsv), so publisher
        revocation needs a full rebuild — the compromise window is one
        build-deploy cycle. ADR-2027 Context. see AB-13.3
    end note
```

## AB-16.9 Provisional custody register — seven roles, zero confirmed custodians

```mermaid
flowchart LR
    R["SECURITY-profiles.md<br/>Provisional custody register 2026-09-04"]
    R --> C1["Bridge identity / unwrap key<br/>src: AGENTBOX_BRIDGE_SK_FILE default /run/secrets/nostr.key<br/>under role_isolation held by ab-identity uid 960, role-accounts.json:20-35<br/>legacy env fallback only while the flag is off"]
    R --> C2["Shared server publisher identity<br/>src: relay key list, build-projected<br/>ADR-2012 per-consumer split PENDING"]
    R --> C3["Proxy break-glass bearer<br/>src: NIP98_PROXY_ALLOW_BEARER read at process start, proxy.mjs:53<br/>under role_isolation a file of ab-ingress uid 962, role-accounts.json:47-54<br/>still the same value as BRIDGE_TOKEN until Q4, see AB-16.6"]
    R --> C4["Proxy browser-session signing secret<br/>src: NIP98_PROXY_SESSION_SECRET or per-boot random, proxy.mjs:166-167<br/>under role_isolation a file of ab-ingress, see AB-10.8"]
    R --> C5["AoE daemon token (RETIRED by ADR-2153)<br/>register row only: the daemon and its serve.url state file no longer exist"]
    R --> C6["Dream remote-execution identity<br/>src: ssh/scp dispatch on AMBIENT ssh config<br/>no explicit identity file in the inspected calls"]
    R --> C7["Secret backup artefact and recovery access<br/>src: scripts/backup-secrets.sh to workspace/secret-backups ZIP + manifest"]
    C1 --> U["EVERY ROW: custodian UNCONFIRMED, deployed location UNCONFIRMED,<br/>rotation cadence UNCONFIRMED, incident response window UNCONFIRMED"]
    C2 --> U
    C3 --> U
    C4 --> U
    C5 --> U
    C6 --> U
    C7 --> U
    U --> N1["DIVERGENCE — 'Suggested responsible role' in the register is a role TO ASSIGN,<br/>not an assertion that anyone has accepted custody. 'No cadence is invented here.'"]
    U --> N2["DIVERGENCE — these seven rows are a STARTING SET, not completeness certification.<br/>Provider credentials and other estate identities are not yet inventoried.<br/>The two derived HMAC keys in AB-16.5 are absent from the register entirely."]
    R -.-> N4["ROLE ACCOUNTS 2026-10-03, config/role-accounts.json:20-128 — a holder uid per secret-bearing role:<br/>ab-identity 960, ab-gateway 961 holding no key, ab-ingress 962, ab-spend 963 account only,<br/>ab-sidestr-dreamlab 964, ab-faucet-dreamlab 966, txbt4 producer 967 and faucet 968,<br/>ab-poker-citizen 970 (role-accounts.json:102-103), the txbt4 house seat 971<br/>and the poker-coach identity-only key 972 (role-accounts.json:105-127).<br/>965 is reserved for the host docker group, role-accounts.json:5-7.<br/>A holder uid is not a custodian: every row above stays UNCONFIRMED"]
    R -.-> N3["Refer to secret identifiers and custodian ROLES, never secret values.<br/>Do not copy secrets into this register. SECURITY-profiles preamble."]
```

**Drift:** `../project/agentbox/docs/SECURITY-profiles.md:25` and `:48` still list the AoE daemon token as a custody row, and `:320` still describes the AoE share as an open W2 residual, although ADR-2153 retired the daemon and its `serve.url` (`../project/agentbox/config/role-accounts.json:139-144`); the register is dated 2026-09 and was not amended.

## AB-16.10 email-search — the owner-authorised break-glass tier

```mermaid
sequenceDiagram
    autonumber
    participant AG as agent turn
    participant SK as email-search skill<br/>agentbox/skills/email-search/SKILL.md
    participant GW as email-mcp-gateway:8765<br/>visionclaw_network
    participant IDX as privacy-filtered index
    participant MAIL as raw Proton mail (2 accounts via one Bridge)

    rect rgb(235,245,255)
    Note over AG,GW: TIER 1 — transport bearer, gates ANY call
    AG->>GW: Authorization Bearer <AGENTBOX_EMAIL_GATEWAY_TOKEN>
    alt token absent or wrong
        GW-->>AG: rejected — no tool reachable
    end
    end
    AG->>SK: ask_email(query)
    SK->>GW: ask_email
    GW->>IDX: semantic search
    IDX-->>GW: sanitised evidence[] with ref_id, no real headers
    GW-->>AG: schema-abstracted answer — ALWAYS sanitised regardless of any pubkey passed
    rect rgb(255,240,240)
    Note over AG,MAIL: TIER 2 — capability pubkey, gates the RAW tools on top of tier 1
    AG->>AG: read the operator pubkey from AGENTBOX_X_ONLY_PUBKEY_HEX at call time, never hardcoded in skill source
    AG->>GW: fetch_email_by_ref(ref_id, nostr_pubkey) or fetch_email_raw(query, nostr_pubkey)
    GW->>GW: is nostr_pubkey on PRIVILEGED_NOSTR_PUBKEYS
    Note over GW: accepts bare 64-hex, 0x-prefixed or nostr:-prefixed, case-insensitive. npub1 bech32 is NOT accepted.
    alt not on the allow-list
        GW-->>AG: {"authorized": false, "error": "Nostr pubkey not authorized for raw (unfiltered) access. Use ask_email …"}
        Note over GW: every attempt is logged with an 8-char pubkey fingerprint
    else authorised
        GW->>MAIL: bypass the privacy filter
        MAIL-->>GW: real headers, sender, date, folder, full text
        GW-->>AG: {"authorized":true,"mode":"raw", …} — verbatim mail
    end
    end
    Note over AG,GW: INVARIANT — a Nostr PUBLIC key is the publishable half, an identity/capability token, not a secret.<br/>Passing it as a tool argument is the intended design. The bearer token and the Nostr PRIVATE key are what never leave the box.
    Note over AG,MAIL: DIVERGENCE — this is a real, working break-glass tier with an allow-list, a fingerprinted audit line and a default-sanitised posture,<br/>which is MORE governed than the proxy break-glass bearer in AB-16.6. Neither appears in the ADR-2027 register as an implemented control.
```

## AB-16.11 Egress profiles — mirror versus digest have different contracts
> **Superseded** by AB-16.15 at 3f66d51 (frozen at 59b1aca).

```mermaid
flowchart TB
    S["session content"]
    S --> M["nostr-live-mirror.cjs per-turn hook<br/>agentbox/config/hooks/nostr-live-mirror.cjs"]
    S --> D["kind-30840 SessionEnd digest<br/>[sovereign_mesh.mobile_bridge]"]
    M --> M1["composes UNREDACTED selected text"]
    M1 --> M2["NIP-59 gift-wrap to the derived child identity<br/>see AB-16.5 and AB-13.9"]
    M2 --> M3["cloud worker relay<br/>wss://dreamlab-nostr-relay.solitary-paper-764d.workers.dev"]
    D --> D1["flattens input and sends it to the configured summarisation provider"]
    D1 --> D2["publishes a SEPARATELY SIGNED digest"]
    M3 --> OFF["off switch AGENTBOX_LIVE_MIRROR=0 — fail-open on any publish error"]
    D2 --> OFF2["gated by its own manifest block, different switch"]
    OFF --> X["DIVERGENCE ADR-2026 — proposed / partial / INACTIVE for the complete egress policy.<br/>SECURITY-profiles: 'Their configuration gates and encryption differ.<br/>A shared off/redaction/recipient/retention contract remains open.'"]
    OFF2 --> X
    X --> Y["Consequence: there is no single answer to 'is session content leaving this box, and redacted how'.<br/>Two paths, two gates, two encryption postures, one of them unredacted before wrapping."]
    M3 -.-> Z["TRUST BOUNDARY — this is the only agentbox egress to a NON-LAN destination in this domain.<br/>The email gateway, the Loom and the relay are all LAN or loopback. see AB-13.9"]
```

## Audit qualification — 2026-09-07

AB-16.2 corrects an upstream comment as well as the previous drawing: Docker explicitly selected seccomp profiles override the default; they are not automatically stacked ([Docker seccomp documentation](https://docs.docker.com/engine/security/seccomp/)). No running filter or credential contents were inspected. AB-16.3 passed `check-seccomp.sh` against the current source. The same-UID custody limitation remains. See [audit](../../estate-review/2026-09-07-agentbox-audit.md).


## AB-16.12 agentbox-secret-backup — an age-encrypted archive tool packaged for explicit invocation

```mermaid
flowchart TB
    subgraph cli["agentbox-secret-backup — standalone Cargo bin, services/secret-backup"]
        BACKUP["Backup #123;root, out, recipients, manifest#125;<br/>services/secret-backup/src/main.rs:107-120"]
        RESTORE["Restore #123;archive, dest, identity#125;<br/>services/secret-backup/src/main.rs:123-132"]
        PLAN["Plan #123;root#125;<br/>services/secret-backup/src/main.rs:135-138 — list only, reads no content"]
        SELFTEST["SelfTest<br/>services/secret-backup/src/main.rs:139-143 — round trip on SYNTHETIC data"]
    end
    ENCRYPTOR --> COLLECT["collect#40;root#41; — walks the tree; exclusions apply relative to the requested root<br/>services/secret-backup/src/main.rs:154-167"]
    BACKUP --> ENCRYPTOR["encryptor#40;recipients, passphrase#41;<br/>services/secret-backup/src/main.rs:191 — age::x25519 recipients OR scrypt passphrase, never both silently"]
    COLLECT --> ARCHIVE["tar stream, age-encrypted<br/>services/secret-backup/src/main.rs:224 backup#40;#41;"]
    ARCHIVE --> MANIFEST["optional manifest: file names plus root/archive/encryption/count metadata<br/>services/secret-backup/src/main.rs:264-275 — NEVER file contents"]
    RESTORE --> DECRYPT["age::Decryptor::new_buffered<br/>services/secret-backup/src/main.rs:322 — branches on is_scrypt#40;#41; vs identity file"]
    DECRYPT --> UNSAFE["is_unsafe_entry_path#40;#41; guard<br/>services/secret-backup/src/main.rs:298-307 — rejects absolute paths and .. components<br/>a hand-crafted hostile archive could still carry"]
    UNSAFE --> HARDEN["harden#40;path#41; — chmod 0600 on every extracted file<br/>services/secret-backup/src/main.rs:283-291"]
    subgraph notes["Invariants and drift"]
        direction TB
        N1["INVARIANT: the tool CANNOT write a plaintext archive — age encryption is<br/>mandatory on every Backup path, not optional (README.md)"]
        N2["G17 source closeout: lib/secret-backup.nix packages the locked Rust CLI with checks.<br/>flake.nix includes secretBackupPkg in knowledgeToolPackages.<br/>Explicit operator invocation remains required. Eight synthetic tests pass locally and in the standalone Nix package.<br/>No real-key rotation or recovery is implied.<br/>The active container has not been rebuilt with this source change."]
        N3["ADR-2030: AGPL-3.0-only, publish#61;false, NOT dual-licensed like the sibling<br/>services/ crates #40;MIT OR Apache-2.0#41; — an operator-internal tool, never published"]
        N4["ADR-2027 acceptance gap: retention, off-host placement and the recovery-authority<br/>test remain the operator's responsibility — SelfTest proves restore works on<br/>synthetic data only, never on a real secret"]
        N1 ~~~ N2 ~~~ N3 ~~~ N4
    end
```

## AB-16.13 Role secret delivery — the shipped default versus role_isolation

```mermaid
flowchart TB
    subgraph OFF["role_isolation = false, the shipped default: today's boot, unchanged"]
        direction TB
        O1["/run/secrets handed to devuser at 0700<br/>config/entrypoint-unified.sh:359-362"]
        O2["the bridge key written 0400 devuser and AGENTBOX_BRIDGE_SK unset<br/>entrypoint-unified.sh:1124-1133"]
        O3["capture and scrub return at their first line, so every other ROLE variable stays in PID 1<br/>and reaches every child, entrypoint-unified.sh:395, entrypoint-unified.sh:439"]
        O4["exec supervisord with /etc/supervisord.conf and a byte-identical environment<br/>entrypoint-unified.sh:1284, tests/runtime-contract/RC-X1-06.sh:12"]
        O1 --> O2 --> O3 --> O4
    end
    subgraph ON["role_isolation = true: per-role files under a root-owned mount"]
        direction TB
        N1["/run/secrets is its own root tmpfs, prepared root 0711, a mount point devuser cannot rename<br/>config/lib/role-custody.sh:89-103, entrypoint-unified.sh:323-326"]
        N2["each ROLE variable from the twelve-name list goes to /run/secrets/role/NAME at 0400 and is unset,<br/>before the identity bootstrap runs, entrypoint-unified.sh:382, entrypoint-unified.sh:460"]
        N3["identity.env is rendered public-only: no AGENTBOX_NSEC, no AGENTBOX_BRIDGE_SK,<br/>only the key file's path, services/nostr-pod-bridge/src/bootstrap.rs:230-250"]
        N4["the baked plan /etc/agentbox/role-secrets.tsv is executed row by row<br/>entrypoint-unified.sh:1287, role-custody.sh:218-359"]
        N5["each file lands via a 0400 temp owned by the role, then a rename, role-custody.sh:107-114.<br/>Role dirs are sealed 0500 and role-owned last, role-custody.sh:352-356"]
        N6["final scrub: a ROLE variable still present is logged ROLE-ISOLATION-LEAK and unset,<br/>entrypoint-unified.sh:1298, then exec the roles config, entrypoint-unified.sh:1299"]
        N7["readers take NAME_FILE, then AGENTBOX_SECRETS_DIR/NAME, then a default file,<br/>and the bare variable only with the flag off<br/>services/nostr-pod-bridge/src/role_secret.rs:9-22, management-api/lib/role-secret.js:13-25"]
        N1 --> N2 --> N3 --> N4 --> N5 --> N6 --> N7
    end
    OFF --> ON
    N6 -.-> INV1["INVARIANT under role_isolation: no ROLE variable reaches supervisord's environment.<br/>Captured at entrypoint-unified.sh:460, scrubbed at entrypoint-unified.sh:1298"]
    N5 -.-> INV2["Each chain's signer key and parent credential are delivered to that chain's producer uid only,<br/>role-accounts.json:67-68, role-accounts.json:86-87. The treasury source is now the volume copy,<br/>role-accounts.json:77, its workspace twin a legacy copy migrate never deletes, ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:318-321"]
    N3 -.-> TEN1["INVARIANT: role-accounts.json:22-24 calls ab-identity the sole holder of the sovereign key;<br/>under role_isolation the identity file, which carries private_key_hex (identity.rs:71),<br/>is ab-identity 0400, entrypoint-unified.sh:774-775, role-accounts.json:35.<br/>Flag off it stays devuser 0600, entrypoint-unified.sh:776-778"]
    N4 -.-> TEN2["INVARIANT: under the flag the at-rest volume /var/lib/agentbox/secrets is never handed to devuser,<br/>entrypoint-unified.sh:565; ab_custody_migrate, role-custody.sh:447, called at entrypoint-unified.sh:740,<br/>makes it root 0700, role-custody.sh:567. Flag off, ab_custody_revert hands it back, entrypoint-unified.sh:742"]
```

**What it shows.** With the flag off the boot is unchanged and every ROLE secret is ambient. With it on the root boot moves each role's secrets into its own 0500 directory of 0400 files under a root-owned mount, writes a public-only `identity.env`, and scrubs the environment twice before `supervisord` starts, so no role program and no devuser process inherits a signing key from PID 1.

**Why it is this way.** ADR-2122 chose per-role Unix accounts over a separate signing container because supervisord already drops privilege per program; the secrets, scrub and supervisor pick are read at boot, but the flag is catalogued rebuild-class (ADR-2122 ER-9) because the devuser sudo route is removed at build from the build-time flag, so a boot-time flip alone leaves a degraded devuser-sudo state (`../project/agentbox/management-api/lib/system-manifest.js:98`, `../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:709`; see AB-36). The runtime copies are only half of custody: the at-rest volumes are W2's, and until that lands the flag's confidentiality claim is about the environment and `/run/secrets`, not the disk.

## AB-16.14 Environment classes — every secret-shaped name in exactly one class

```mermaid
flowchart TB
    T["config/custody/env-classes.json<br/>names only, never values, env-classes.json:2"]
    T --> ROLE["ROLE, 12 names, env-classes.json:36<br/>a signing, join or session key owned by one role:<br/>ab-identity, ab-ingress, or root for TAILSCALE_AUTHKEY"]
    T --> DEV["DEVUSER_CLASS, 38 names, env-classes.json:98<br/>provider and devuser credentials kept in devuser's environment,<br/>each with a reason and the Q8 exception; SSH_AUTH_SOCK, SUBQ_API_KEY and FACTRAIL_API_KEY joined in 2026-10 (env-classes.json:207, :215, :143),<br/>AGENTBOX_HOST_WS_TOKEN and ISAAC_RUNNER_TOKEN in 2026-11 (env-classes.json:107, :171)"]
    T --> NS["NON_SECRET, 714 exact names and no patterns, env-classes.json:252<br/>a secret-shaped name can never land here by pattern"]
    ROLE --> EP["must equal the entrypoint's scrub list, entrypoint-unified.sh:382<br/>scripts/ci/env-secret-inventory.js:268-271"]
    ROLE --> W1["must match W1's delivery plan, every from_env with the same role<br/>env-secret-inventory.js:215-233"]
    T --> CHK["node scripts/ci/env-secret-inventory.js --check fails CI on an unclassified,<br/>ambiguous or secret-shaped-by-pattern name, env-secret-inventory.js:236-247"]
    DEV -.-> DEBT["DEBT: the 38 DEVUSER_CLASS credentials stay in every agent process by exception,<br/>owner disposition Q8 pending, env-classes.json:100. see AB-36"]
```

**What it shows.** One table classifies every environment name the boot path and the role-secret consumers read. Only the ROLE class leaves PID 1 under the flag; the CI inventory keeps that set equal to the entrypoint's scrub list and to the role table's delivery plan, so a new key cannot be added to one and forgotten in another.

**Why it is this way.** Bypass 3 of the custody design was that `.env` reached every process through PID 1. A denylist of role secrets, rather than an allowlist of the environment, lets the flag ship without breaking agent tooling; the price is the DEVUSER_CLASS exception, which the owner has not yet ruled on.

**Drift (counts, reconciled at agentbox `0693c761c`):** this panel used to say 38 DEVUSER_CLASS and 691 NON_SECRET names, then 36 and 704 at `e458b308` after `RUVECTOR_PG_CONNINFO` and `_PG_PW_ESC` left custody with the single RuVector password source (agentbox `32434ce83`). At this pin DEVUSER_CLASS holds 38 again, the 36 plus `AGENTBOX_HOST_WS_TOKEN` and `ISAAC_RUNNER_TOKEN` (`../project/agentbox/config/custody/env-classes.json:107`, `../project/agentbox/config/custody/env-classes.json:171`), and NON_SECRET lists 714 exact names with an empty `patterns` list, ten more than at `e458b308`, among them `NIP98_PROXY_REQUIRE_CONFIG` (`../project/agentbox/config/custody/env-classes.json:98`, `../project/agentbox/config/custody/env-classes.json:252`). Both counts were taken from the JSON `classes` object at that revision; the inventory gate was not re-run.

**Invariant (under role_isolation):** the runtime copy of every role secret is readable only by its role — each file is `0400` and role-owned inside a `0500` role-owned directory (`../project/agentbox/config/lib/role-custody.sh:107-114`, `../project/agentbox/config/lib/role-custody.sh:352-356`) on a root-owned mount devuser cannot rename (`../project/agentbox/config/lib/role-custody.sh:89-103`). With the flag off, `/run/secrets` is devuser's as before (`../project/agentbox/config/entrypoint-unified.sh:359-362`).

**Invariant (under role_isolation):** no ROLE variable is in PID 1's environment when `supervisord` starts (`../project/agentbox/config/entrypoint-unified.sh:460`, `../project/agentbox/config/entrypoint-unified.sh:1298`); with the flag off both functions return at their first line and the environment is today's (`../project/agentbox/config/entrypoint-unified.sh:395`, `../project/agentbox/config/entrypoint-unified.sh:439`).

**Invariant (role isolation vs the at-rest volumes):** under `[security].role_isolation` the at-rest copies are role-only as well as the runtime ones. The boot skips the devuser chown of `/var/lib/agentbox/secrets` when the flag is on (`../project/agentbox/config/entrypoint-unified.sh:565`) and calls `ab_custody_migrate` on the baked plan (`../project/agentbox/config/entrypoint-unified.sh:740`), whose `atrest`/`atrestdir` rows `agentbox-manifest role-accounts isolate` derives from the role table (`../project/agentbox/services/agentbox-manifest/src/role_accounts.rs:1066-1068`). `ab_custody_migrate` (`../project/agentbox/config/lib/role-custody.sh:447`) hands each registry copy to its role at 0400 (`../project/agentbox/config/lib/role-custody.sh:556`) and each volume dir to root (`../project/agentbox/config/lib/role-custody.sh:567`); with the flag off `ab_custody_revert` hands them back (`../project/agentbox/config/entrypoint-unified.sh:742`). The legacy workspace twins are copied once and never deleted, so they stay devuser-readable by design until a manual purge (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:318-321`).

**Invariant (role table vs the identity file):** the role table names `ab-identity` the sole holder of the sovereign key (`../project/agentbox/config/role-accounts.json:22-24`) and registers the identity JSON carrying `private_key_hex` (`../project/agentbox/services/nostr-pod-bridge/src/identity.rs:71`) as its at-rest copy (`../project/agentbox/config/role-accounts.json:35`). Under the flag the boot hands that file to `ab-identity` at 0400 after the bootstrap rewrites it (`../project/agentbox/config/entrypoint-unified.sh:774-775`); with the flag off, which is how it ships, it stays `devuser 0600` for the pods signer (`../project/agentbox/config/entrypoint-unified.sh:776-778`).

**Tension (mirror key export):** RESOLVED at agentbox 720e0d8 — the port no longer hands devuser the live-mirror child secret. The loader refuses a `secret: true` grant (`../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:353-355`), `mirror_key` answers with the public identity only (`../project/agentbox/services/nostr-pod-bridge/src/identity_port/port.rs:877-884`) and the hook signs the self-DM through the port's `mirror_wrap` (`../project/agentbox/config/hooks/nostr-live-mirror.cjs:489`, `../project/agentbox/services/nostr-pod-bridge/src/identity_port/port.rs:767-780`; the ACL note records the change, `../project/agentbox/config/custody/identity-port-acl.json:15`). The ADR-2101 amendment of 2026-10-18 still records the grant as its one named export exception (`../project/agentbox/docs/adr/ADR-2101-federation-topology-and-key-separation.md:230-234`), so that amendment is out of date.

**Open:** RESOLVED at source at agentbox 720e0d8 — under the flag the live-mirror hook asks the port for `mirror_key` and `mirror_wrap` instead of reading an operator key (`../project/agentbox/config/hooks/nostr-live-mirror.cjs:417-418`, `../project/agentbox/config/hooks/nostr-live-mirror.cjs:489`), so it no longer falls back to a throwaway sender; the flag-off path still reads the key (`../project/agentbox/config/hooks/nostr-live-mirror.cjs:215`, `../project/agentbox/config/hooks/lib/operator-key.cjs:59-69`). ADR-2122 records the consumer cutover as source readiness only (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:860-868`).

**Invariant (identity port ACL):** the loader refuses any grant naming a never-grantable kind (`NEVER_GRANTABLE_KINDS`, `../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:89`) except kinds 31400 and 31402 and the withdrawal kind 5 (`AGENT_GOVERNANCE_KINDS`, `../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:102`), which only a key marked `agent_governance` may hold and only on `forum_event` or `governance_event` (`../project/agentbox/services/nostr-pod-bridge/src/identity_port/acl.rs:348-351`); ADR-2122 ER-6 records the owner's choice, and the shipped ACL declares that key as optional (`../project/agentbox/config/custody/identity-port-acl.json:39-44`) while the owner still has to provision it (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:868`).

**Drift (resolved 2026-10-03, secrets inventory vs the sealed chain):** this topic used to omit two files in the `agentbox-secrets` volume — the sidestr signer key at mode 0400, which ADR-2101 D3 requires be neither in `identity.env` nor derived from the identity key, and the parent node's testnet4 RPC cookie. The role table now names both as deliveries to the producer uid (`../project/agentbox/config/role-accounts.json:67-68`, `../project/agentbox/config/role-accounts.json:86-87`) and AB-16.13 draws them. Both are still read by path rather than passed as arguments (see AB-32.4, AB-32.3, AB-34.1).

**Tension (custody boundary vs the faucet key):** since the sidechain faucet became a supervised program (2026-09-30), its treasury signing key is read from the workspace bind, not the `agentbox-secrets` volume — the manifest points at `/home/devuser/workspace/sidestr/agents/treasury.key` (`../project/agentbox/agentbox.toml:2035`), which is also the schema's default when the key is empty — so a spend-capable key sits on a host-visible bind, outside the `agentbox-secrets` volume this topic's custody model inventories. Narrowed again at `8f55d9a43`: the role table now sources the treasury key from the volume copy and names the workspace file only as its legacy twin (`../project/agentbox/config/role-accounts.json:79`), so under the flag the faucet uid reads a role-owned copy; but the migrate step copies the legacy file once and never deletes it (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:318-321`), and with the flag off the manifest still points the faucet at the bind.

## AB-16.15 Egress profiles — one policy contract, redaction before the wrap or the provider request

```mermaid
flowchart TB
    S["session content"]
    S --> M["nostr-live-mirror.cjs per-turn hook"]
    S --> D["session_summary.rs SessionEnd digest, kind 30840"]
    M --> MP["egressDecision live-mirror<br/>nostr-live-mirror.cjs:410"]
    MP --> MS["refuses on global AGENTBOX_EGRESS=0, per-path AGENTBOX_LIVE_MIRROR=0,<br/>AGENTBOX_EGRESS_REDACTION=0 or no identity<br/>egress-policy.cjs:145-158"]
    MP --> MA["recipient allowlist AGENTBOX_MIRROR_RECIPIENTS must be set and hex<br/>else skipped recipient-allowlist-missing-or-invalid<br/>nostr-live-mirror.cjs:412-416, egress-policy.cjs:46-53"]
    MA --> MR["recipient resolved, checked again against the allowlist<br/>nostr-live-mirror.cjs:433-440"]
    MR --> MX["redactForEgress on the composed body, a null result is a skip<br/>nothing sent<br/>nostr-live-mirror.cjs:456-461, egress-policy.cjs:118-127"]
    MX --> MW["NIP-59 gift-wrap to the derived child identity, see AB-16.5 and AB-13.9"]
    MW --> MC["cloud worker relay, the only non-LAN destination in this domain<br/>wss://dreamlab-nostr-relay.solitary-paper-764d.workers.dev"]
    D --> DD["egress_decision<br/>egress_policy.rs:77, session_summary.rs:401"]
    DD --> DS["same global AGENTBOX_EGRESS switch, own AGENTBOX_SESSION_DIGEST switch,<br/>refuses when redaction is disabled<br/>egress_policy.rs:80-102"]
    DS --> DX["redact_for_egress on the transcript before the provider request is built<br/>session_summary.rs:363, egress_policy.rs:428"]
    DX --> DP["flattened redacted input to the summarisation provider,<br/>then a separately signed public digest"]
    MX -.-> FX["both redactors satisfy one fixture<br/>tests/fixtures/egress-redaction.v1.json<br/>egress_policy.rs:444-449"]
    DX -.-> FX
    MC -.-> OPEN["OPEN ADR-2026 decision_status proposed, implementation partial, activation inactive<br/>ADR-2026-session-mirror-egress-boundary.md:5-7 - live delivery and remote retention unverified"]
    DP -.-> OPEN
    OPEN -.-> DRIFT["DRIFT SECURITY-profiles.md:11 still says the live hook composes unredacted text before wrapping,<br/>which nostr-live-mirror.cjs:456-461 contradicts"]
```

**What it shows.** At agentbox 3f66d51ff both egress paths read one decision table and redact the exact bytes they are about to send: the mirror before composing and wrapping (`nostr-live-mirror.cjs:456-461`), the digest before it builds the provider request (`session_summary.rs:363`). There is no configuration that sends unredacted text, because disabling the redactor disables the path (`egress-policy.cjs:154-156`). The paths still differ in what they enforce on recipients: the mirror requires an enumerated recipient allowlist, while the digest is published as public kind 30840.

**Why it is this way.** ADR-2026 asked for a governed boundary with default-redact content scope, a fail-closed off switch and a recipient allowlist. The 2026-09-05 closeout implemented it twice and tied the copies to one fixture, which AB-13.9 and AB-13.17 draw in sequence form. AB-16.11 recorded the state before that closeout.

**Invariant:** redaction runs before any transport on both paths, and a redaction failure is a skip with nothing sent (`nostr-live-mirror.cjs:457-460`).

**Open:** ADR-2026 keeps `decision_status: proposed`, `implementation_status: partial` and `activation_status: inactive` (`ADR-2026-session-mirror-egress-boundary.md:5-7`), because deployed configuration, live delivery and remote retention were not exercised.

**Drift:** `SECURITY-profiles.md:11` still carries the pre-closeout sentence that the live hook composes unredacted text, while the same file records redaction before egress at `SECURITY-profiles.md:69`.
