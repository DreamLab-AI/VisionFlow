---
id: DW-03
title: forum-config overlay — zones, admin, KV and the hand-synced mirror set
area: dreamlab-ai-website
governing:
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
adrs: [ADR-2005, ADR-2007, ADR-2011]
sources:
  - ../dreamlab-ai-website/forum-config/dreamlab.toml
  - ../dreamlab-ai-website/forum-config/src/branding.rs
  - ../dreamlab-ai-website/forum-config/src/deploy_config.rs
  - ../dreamlab-ai-website/forum-config/src/workers.rs
  - ../dreamlab-ai-website/forum-config/README.md
  - ../dreamlab-ai-website/README.md
  - ../dreamlab-ai-website/CLOSEOUT-SECURITY-AUDIT.md
  - ../dreamlab-ai-website/scripts/lib/config-mirrors.mjs
  - ../dreamlab-ai-website/scripts/check-config-mirrors.mjs
  - ../dreamlab-ai-website/scripts/__tests__/operator-var-mirrors.test.mjs
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../dreamlab-ai-website/docs/IDENTITY-zones.md
  - ../dreamlab-ai-website/docs/adr/ADR-2011-website-information-identity.md
  - ../dreamlab-ai-website/forum-config/tests/ingress_mirror.rs
  - ../dreamlab-ai-website/.github/workflows/set-worker-secrets.yml
  - ../dreamlab-ai-website/forum-config/deploy/auth-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/SYSTEM-ONE.md
  - ../dreamlab-ai-website/forum-config/deploy/pod-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/relay-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/search-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/preview-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/migrations/001_init.sql
  - ../dreamlab-ai-website/docs/adr/ADR-2002-split-hosting-pages-workers.md
  - ../nostr-rust-forum/crates/nostr-bbs-forum-client/src/pages/pod_browser.rs
  - ../nostr-rust-forum/crates/nostr-bbs-config/src/schema.rs
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

## DW-03.1 The five-zone model plus the encryption master gate
```mermaid
flowchart TB
    TOML["forum-config/dreamlab.toml [[zones]]<br/>dreamlab.toml:75-146"] --> Z1["zone1 welcome<br/>public, no cohorts, unencrypted<br/>write_cohorts members, agent, minimoonoir, family, dreamlab (:82)"]
    TOML --> Z2["zone2 minimoonoir<br/>locked, cohorts zone2+minimoonoir<br/>ENCRYPTED, section_order pins zone2-rants,<br/>history_from_epoch 5 (:96-107)"]
    TOML --> Z3["zone3 family<br/>locked, cohorts zone3+family<br/>ENCRYPTED, kanban 30301/30302"]
    TOML --> Z4["zone4 dreamlab<br/>locked, cohorts zone4+dreamlab<br/>ENCRYPTED, agent_keys=true, kanban 30301/30302"]
    TOML --> Z5["chat-with-agents<br/>locked, single cohort chat-with-agents<br/>ENCRYPTED, agent_keys=true, channels pins one kind-40 section<br/>dreamlab.toml:132-146"]
    TOML --> ENC["[encryption] enabled=true<br/>dreamlab.toml:35-39 — master E2EE gate"]
    ENC -.->|"false suppresses every zone's flag<br/>(keys already held still decrypt)"| Z2
    TOML -.->|projected| RELAY["relay ZONE_CONFIG + ENCRYPTION_ENABLED [vars]<br/>server enforcement"]
    TOML -.->|projected| CLIENT["client window.__ENV__.ZONE_CONFIG<br/>rendering"]
```
- INVARIANT (`IDENTITY-zones.md:187-188`): `required_cohorts` must stay dual-accept (zone id + legacy slug) until every legacy slug grant is migrated, or locked-zone members lose access (`dreamlab.toml:92-95` comment, 2026-07-20 regression). The fifth zone has no legacy slug and one cohort (`dreamlab.toml:140`); posts made in its section before the 2026-11-28 pin stay under the zone4 key (`dreamlab.toml:132-135`).
- **Drift:** `IDENTITY-zones.md` still describes "four zones" (`IDENTITY-zones.md:58-69`), says only `zone4` gives agents its key (`IDENTITY-zones.md:78-79`) and keeps the invariant "Only `zone3` (Family) is encrypted" (`IDENTITY-zones.md:189-190`). The config has five zones, four of them encrypted, and `chat-with-agents` also sets `agent_keys = true` (`dreamlab.toml:99,116,127-128,143-144`). Its anchors `dreamlab.toml:101-149` and `deploy.yml:73-75` now point at other text (the latter is the DM-recipient comment). The same stale count sits in the TOML comment (`dreamlab.toml:67`), the mirror check's label (`config-mirrors.mjs:260`) and the README (`dreamlab-ai-website/README.md:69`).
- **Drift:** `IDENTITY-zones.md` still records that the README markets a locked "Friends" zone and a "Public MiniMooNoir landing" (`IDENTITY-zones.md:163-170`). The README now lists Welcome, Minimoonoir, Family and DreamLab (`dreamlab-ai-website/README.md:69`) and mentions Friends only in captions of earlier screenshots (`dreamlab-ai-website/README.md:99-101`), so the entry outlives the text it describes; `minimoonoir` is still `visibility = "locked"` (`dreamlab.toml:90,97`).
- DOC-DRIFT: `dreamlab_zone_names()` (`branding.rs:40-42`) documents a legacy 3-zone naming scheme (`home`/`members`/`private` displayed as `Lobby`/`DreamLab`/`MiniMooNoir`); its only caller is its own unit test (`branding.rs:65-71`), so it is dead code describing a superseded scheme.
- The branding overlay matches the authored TOML: `dreamlab_branding()` sets `logo_url` to `/brand/mark.svg` and `node_name` to `MINIMOONOIR` (`branding.rs:17,28`), the values `dreamlab.toml:56,60` author, and a unit test pins them (`branding.rs:54-63`). The BBS receives `BBS_LOGO_URL` as an absolute URL (`deploy.yml:128`, injected as `LOGO_URL` at `deploy.yml:430`) and `BBS_NODE_NAME` (`deploy.yml:124`), which agree in asset and value.

## DW-03.3 Admin roster — four trust domains, one static admin

> **Superseded** by ET-15.2 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    subgraph Operator["Trust domain: Operator"]
        OP["operator-jjohare<br/>6407eed8...425a, human, authorises every agent<br/>forum-config/README.md:47"]
        BM["beema, v2 operator key bfcf20d4...a452<br/>the ONLY static admin<br/>dreamlab.toml:41-46"]
    end
    subgraph Agents["Trust domain: Agents (11)"]
        MB["moderation-bot"]
        WB["welcome-bot"]
        CB["calendar-bot"]
        SI["search-indexer"]
        MA["marketplace-agent"]
        KE["knowledge-enrichment-agent"]
        JJ["junkiejarvis — Talk-to-AI recipient<br/>see DW-04"]
        PC["poker-citizen — house seat, DREAM table<br/>dreamlab.toml:433-438"]
        PCK["poker-coach — practice-table advice DMs<br/>dreamlab.toml:440-445"]
        PCB["poker-citizen-blakes7 — house seat,<br/>BLAKES7 table, dreamlab.toml:447-452"]
        WI["website-info — monitor copy recipient,<br/>cohorts = [], dreamlab.toml:454-459"]
    end
    subgraph TestUsers["Trust domain: Test users (3)"]
        TA["test-trainer-alice"]
        TB2["test-trainee-bob"]
        TC["test-private-carol"]
    end
    subgraph VC["Trust domain: VisionClaw server"]
        VS["visionclaw-server<br/>11ed6422...663c<br/>governance publisher only<br/>dreamlab.toml:280-282"]
    end
    BM -.->|"same key: site-inbox ingress, VITE_ADMIN_PUBKEY"| OP
```
- **Drift:** `forum-config/README.md:18` says "Three trust domains" while its diagram draws four (`forum-config/README.md:20-41`), and its table marks `operator-jjohare` and `moderation-bot` as admins (`forum-config/README.md:47-48`); the static admin set is beema alone (`dreamlab.toml:41-46`), a key no README trust domain names. beema and `operator-jjohare` are the two default Stratum delegates (`dreamlab.toml:252-256`).
- The old unsplit key is gone from every admin site: beema is `[admin].static_pubkeys`, `VITE_ADMIN_PUBKEY` and the relay, search and pod `ADMIN_PUBKEYS` (`dreamlab.toml:45`, `deploy.yml:81`, `relay-worker.wrangler.toml:30`, `search-worker.wrangler.toml:38`, `pod-worker.wrangler.toml:38`); the secret push refuses a value that differs from the TOML (`set-worker-secrets.yml:86-99`), though the live auth-worker secret is not readable here. `visionclaw-server` stays only under `[governance].agent_pubkeys`. DW-03.4 is therefore historical.
- **Drift:** the records still describe the split as staged: `IDENTITY-zones.md:100-106` and `IDENTITY-zones.md:174-176`, and the comment over `VITE_ADMIN_PUBKEY` still calls it the INTERIM visionclaw-server key that the runbook must re-point (`deploy.yml:76-80`). `IDENTITY-zones.md:96` still reads "Seven agents", and `IDENTITY-zones.md:145-148` names three ingress recipients where the TOML declares six (`dreamlab.toml:468-494,516-528`), which `ingress_mirror.rs:24-57` asserts and `ingress_mirror.rs:59-72` holds equal to the relay's `INGRESS_RECIPIENTS`.
- DOC-DRIFT: `authorised_by` is authored in `[[agents]]` but not rendered: the kit reads D1 `agent_registry.registered_by`, and `ForumConfig` does not parse `[[agents]]` (`IDENTITY-zones.md:177-180`, `dreamlab.toml:374-383`).

## DW-03.4 Open, staged: the admin/governance key split
> **Superseded** by DW-03.3 at 4673039 (frozen at 5dc4c64).

```mermaid
stateDiagram-v2
    [*] --> Unsplit
    Unsplit: visionclaw-server (11ed6422...663c) is BOTH\nprimary admin AND [governance].agent_pubkeys publisher
    Unsplit --> Staged: operator mints a distinct operator/admin key\ndocumented in admin-key-split-runbook.md
    Staged --> Split: FOUR-location atomic change executed by an operator
    Split --> [*]
    note right of Unsplit
      dreamlab.toml:39-72 comment; legacy ADR-040 D3.
      Held deliberately: the auth-worker ADMIN_PUBKEYS
      CF secret cannot be rotated from this repo or CI.
    end note
```
- The four locations the split must move together: `[admin].static_pubkeys` in `dreamlab.toml`, the relay/search worker `ADMIN_PUBKEYS` `[vars]`, and the auth-worker `ADMIN_PUBKEYS` Cloudflare secret (`docs/deployment/admin-key-split-runbook.md`, referenced `dreamlab.toml:54-55`).
- `deploy.yml:62-73` marks `VITE_ADMIN_PUBKEY` as INTERIM per legacy ADR-041: the operator's current working admin key, already relay-whitelisted so signup DMs deliver with no runbook step; the ADR-040 D3 runbook must re-point it when executed, extending the split to a five-location atomic change (adding the client mirror).

## DW-03.5 The hand-synced mirror set (1/2) — admin, jarvis, zone-model
```mermaid
flowchart TB
    T["forum-config/dreamlab.toml<br/>authored source"] --> M1
    subgraph M1["admin-pubkeys — 4 readable sites + 1 secret<br/>config-mirrors.mjs:163-202"]
        direction LR
        A1["[admin].static_pubkeys"] --- A2["relay wrangler [vars].ADMIN_PUBKEYS"] --- A3["search wrangler [vars].ADMIN_PUBKEYS"] --- A5["pod wrangler [vars].ADMIN_PUBKEYS<br/>compared when present"]
        A4["auth-worker CF secret ADMIN_PUBKEYS<br/>verifiable: false, pushed by set-worker-secrets.yml"]
    end
    T --> M2
    subgraph M2["agent-jarvis-pubkey — 3 sites"]
        direction LR
        J1["[[agents]] junkiejarvis"] --- J2["deploy.yml VITE_JARVIS_PUBKEY"] --- J3["deploy.yml BBS __ENV__.JARVIS_PUBKEY (by reference)"]
    end
    T --> M3
    subgraph M3["zone-model — 5 sites<br/>config-mirrors.mjs:237-260"]
        direction LR
        Z1["[[zones]]"] --- Z2["deploy.yml ZONE_CONFIG_JSON"] --- Z3["relay wrangler [vars].ZONE_CONFIG"] --- Z4["auth wrangler [vars].ZONE_CONFIG"] --- Z6["pod wrangler [vars].ZONE_CONFIG<br/>compared when present"]
    end
```
- `scripts/lib/config-mirrors.mjs:1-19` frames the mechanism: ADR-2005 accepts hand-synced mirrors in place of a deferred single-source generator, which is safe only while every mirror is enumerated and compared. The pod worker gained its own `ADMIN_PUBKEYS` and `ZONE_CONFIG` for zone-restricted media (`pod-worker.wrangler.toml:35-38`), and both are compared only when present (`config-mirrors.mjs:174,249`).
- INVARIANT (`config-mirrors.mjs:189-195`): a plaintext `ADMIN_PUBKEYS` entry in the auth-worker's `[vars]` is itself an error, because it would shadow the Cloudflare secret; the manifest header repeats the rule (`auth-worker.wrangler.toml:1-3`).

## DW-03.6 The hand-synced mirror set (2/2) — pod, client-admin, relay, encryption, preview
```mermaid
flowchart TB
    T["forum-config/dreamlab.toml<br/>authored source"] --> M4
    subgraph M4["pod-base-url — 4 sites"]
        direction LR
        P1["[pod].base_url<br/>dreamlab.toml:23"] --- P2["deploy.yml VITE_POD_API_URL<br/>deploy.yml:67"] --- P3["pod wrangler [vars].POD_BASE_URL<br/>pod-worker.wrangler.toml:34"] --- P4["auth wrangler [vars].POD_BASE_URL<br/>auth-worker.wrangler.toml:51"]
    end
    T --> M5["client-admin-pubkey — 2 sites<br/>deploy.yml:81 VITE_ADMIN_PUBKEY must be a MEMBER of<br/>[admin].static_pubkeys, dreamlab.toml:43-46"]
    T --> M6["relay-url — 3 sites<br/>[relay].url dreamlab.toml:29, deploy.yml:65 VITE_RELAY_URL,<br/>relay wrangler [vars].RELAY_URL relay-worker.wrangler.toml:21"]
    T --> M7
    subgraph M7["encryption-enabled — 3 sites (ADR-2016)"]
        direction LR
        E1["[encryption].enabled<br/>dreamlab.toml:39"] --- E2["deploy.yml env.ENCRYPTION_ENABLED<br/>deploy.yml:114"] --- E3["relay wrangler [vars].ENCRYPTION_ENABLED<br/>relay-worker.wrangler.toml:18"]
    end
    T --> M8["preview-allowed-hosts — 2 sites, bare hostnames only<br/>[preview].allowed_hosts dreamlab.toml:345-367,<br/>preview wrangler PREVIEW_ALLOWED_HOSTS preview-worker.wrangler.toml:16<br/>config-mirrors.mjs:473-498"]
```
- `checkConfigMirrors` still compares seven governed data points plus the unreadable auth secret (DW-03.5/DW-03.6). `checkOperatorVarMirrors` adds `[webauthn]`, `[mesh]`, the preview allow-list and the poker pair (`config-mirrors.mjs:372-540`), and `checkOperationalMirrors` adds the surfaces the v2 cutover left on v1 with every gate green: inbox-watch and contact-embed defaults, the backup resource set and cron timeout, and the worker names and deploy matrix in two workflows (`config-mirrors.mjs:583-740`). The CLI runs all three and fails on any (`check-config-mirrors.mjs:32-43`).
- The poker pair is compared as key-sorted JSON against `deploy.yml` `POKER`/`POKER_CONFIG_JSON` (`deploy.yml:109-110`, injected at `deploy.yml:322,430`; `config-mirrors.mjs:500-537`); it is not one of the `MIRROR_BEARING_KEYS` the DW-03.7 sweep scans (`config-mirrors.mjs:41-48`, wrangler `[vars]` only).
- **Debt:** `[nip05]` is still not compared (`config-mirrors.mjs:365-366`); the overlay README's example `pod_base_url` (`forum-config/README.md:215`) is not the value the TOML authors (`dreamlab.toml:211`).

## DW-03.7 Completeness sweep — catching an unenumerated mirror
```mermaid
sequenceDiagram
    autonumber
    participant CI as check-config-mirrors.mjs --github<br/>test-and-lint.yml gate step "Config mirror parity"
    participant LIB as checkConfigMirrors()<br/>config-mirrors.mjs:111
    participant W as five deploy/*.wrangler.toml files
    CI->>LIB: run the named mirror comparisons (DW-03.5/DW-03.6), then the operator-var and operational checks<br/>check-config-mirrors.mjs:32-36, tomlZones() also extracts agent_keys, history_from_epoch, channels, config-mirrors.mjs:80,95-97
    LIB->>LIB: build `covered` set of every {mirror site} string<br/>config-mirrors.mjs:320-321
    LIB->>W: scan every [vars] key against MIRROR_BEARING_KEYS<br/>ADMIN_PUBKEYS, ZONE_CONFIG, POD_BASE_URL, RELAY_URL, JARVIS_PUBKEY, ENCRYPTION_ENABLED<br/>config-mirrors.mjs:41-48
    W-->>LIB: any governed key present but NOT in `covered`
    LIB-->>CI: error "unenumerated mirror: ... add it to MIRRORS"<br/>config-mirrors.mjs:326-331
    CI->>CI: print MIRRORS-OK or MIRROR-DRIFT, exit 0/1<br/>check-config-mirrors.mjs:60-61
```
- This is the second half of the ADR-2005 mitigation: enumerating the mirrors is only safe if the sweep also proves nothing else governed exists unchecked. The pod worker's `ADMIN_PUBKEYS` and `ZONE_CONFIG` pass the sweep only because the compare lists add those sites when present (`config-mirrors.mjs:174,249`).

## DW-03.8 KV placeholder and required-secret fail-closed gates
> **Superseded** by DW-03.13 at 5dc4c64 (frozen at e255b2b).

```mermaid
flowchart TB
    KVID["ADMIN_KV id = REPLACE_WITH_NEW_ADMIN_KV_ID<br/>shipped in auth-worker + pod-worker wrangler.toml"] --> SCAN["collect_placeholder_ids()<br/>deploy_config.rs:151-179<br/>walks every TOML table/array"]
    SCAN --> DETECT["validate_deploy_dir(deploy_dir)<br/>deploy_config.rs:192-215"]
    DETECT -->|placeholder present| FAIL1["DeployConfigError::UnresolvedPlaceholder<br/>unit test EXPECTS >= 2 (auth + pod) to remain<br/>deploy_config.rs:271-296"]
    SECRETS["REQUIRED_AUTH_SECRETS: PRF_SERVER_SECRET, ADMIN_PUBKEYS,<br/>NATIVE_POD_ADMIN_KEY, NATIVE_POD_URL<br/>deploy_config.rs:73-78"] --> CHECK["validate_required_secrets(configured)<br/>deploy_config.rs:232-253<br/>called only from this crate's unit tests"]
    CHECK -->|missing| FAIL2["DeployConfigError::MissingSecret"]
    DEPLOYSTEP["workers-deploy.yml 'Validate required auth-worker secrets are set'<br/>bash: PRF_SERVER_SECRET, ADMIN_PUBKEYS required, NATIVE_POD_* warn only<br/>workers-deploy.yml:302-338, fails the deploy job"]
    SECRETS -.->|"Tension: four required here, two at deploy"| DEPLOYSTEP
    SUBQ["TYPESAFE_API_KEY: job set-system-one-secrets runs after set-secrets and set-push-secret (Cloudflare 409 on concurrent writes, retried up to five times) and pushes the GH secret to dreamlab-search-api, dreamlab-nostr-relay and dreamlab-auth-api, failing when it is empty<br/>.github/workflows/set-worker-secrets.yml:146-184"] --> SUBQCHK["workers-deploy.yml 'Validate public System One credential', search and relay only (the auth worker is not checked): fails the deploy when the Worker secret name is absent<br/>.github/workflows/workers-deploy.yml:288-298"]
    OPTIN["OPEN: the overlay is configured to opt in JEV_TRIAGE, JEV_SEARCH_RERANK and JEV_RATIONALE_CHECK, with a 5-minute relay cron for the triage sweep, deployed by the Cloudflare Workers run 41028875471 (success, 2026-10-30, kit 9c36b60) whose credential check covered search and relay only, so the auth worker's secret has no receipt; all three reach TypeSafe jev-latest directly, and the auth worker's rationale check is cloud by default and private only when JEV_RATIONALE_CHECK_LOCAL_ONLY=1<br/>forum-config/deploy/SYSTEM-ONE.md:3-5, forum-config/deploy/relay-worker.wrangler.toml:16, forum-config/deploy/search-worker.wrangler.toml:33, forum-config/deploy/auth-worker.wrangler.toml:61-66, forum-config/deploy/relay-worker.wrangler.toml:99-100"]
```
- The `provision-kv` pre-job in `workers-deploy.yml` (`workers-deploy.yml:61`) resolves or creates a SINGLE shared `dreamlab-admin-kv` namespace before the per-worker matrix runs, specifically so the auth-worker's `ADMIN_KV` (read/write) and pod-worker's `ADMIN_KV_RO` (read-only) bind the same namespace — a per-worker title would split it and silently drop bans/mutes.
- `NATIVE_POD_ADMIN_KEY`/`NATIVE_POD_URL` are OPTIONAL secrets (`workers-deploy.yml:313-319`): absent, `/api/native-pod/provision` 503s "native pod not configured" rather than crashing — the deploy step warns but does not block on these two.
- **Tension:** the Rust validator lists all four as required and says `NATIVE_POD_URL` is "gated here so a fresh deploy without it fails fast" (`deploy_config.rs:67-78`), but no workflow calls `validate_required_secrets` or `validate_deploy_dir`; the deploy gate is the bash step, which requires two and warns on two (`workers-deploy.yml:319-337`), and the placeholder test asserts the placeholders are still present rather than failing on them (`deploy_config.rs:271-296`). The repo's own security closeout records the validator as test-only (`CLOSEOUT-SECURITY-AUDIT.md:148-152`). Closing it means either invoking the validator in the deploy job or deleting it and treating the bash as canonical.

## DW-03.9 Per-worker wrangler bindings (1/2) — auth-worker and pod-worker
```mermaid
flowchart TB
    subgraph AUTHW["auth-worker: dreamlab-auth-api-v2<br/>auth-worker.wrangler.toml:4"]
        A_DB["D1 DB: dreamlab-auth-v2, migrations_dir<br/>:11-15"]
        A_RDB["D1 RELAY_DB: dreamlab-relay-v2 (cross-worker read)<br/>:17-20"]
        A_SESS["KV SESSIONS and KV KV<br/>one namespace id bound twice, :22-28"]
        A_PODM["KV POD_META<br/>:30-32"]
        A_ADMIN["KV ADMIN_KV — resolved id<br/>:34-36"]
        A_R2["R2 PODS: dreamlab-pods-v2<br/>:38-40"]
        A_VARS["[vars] JEV_RATIONALE_CHECK :43, RP_ID :44, EXPECTED_ORIGIN :48,<br/>ZONE_CONFIG :49, POD_BASE_URL :51, RECIPIENT_KEYS_ENABLED false :53"]
    end
    subgraph PODW["pod-worker: dreamlab-pod-api-v2<br/>pod-worker.wrangler.toml:3"]
        P_R2["R2 PODS: dreamlab-pods-v2 (shared)<br/>:10-12"]
        P_KVRO["KV ADMIN_KV_RO — same namespace id<br/>:14-16"]
        P_PODM["KV POD_META (shared)<br/>:18-20"]
        P_RDB["D1 REPLAY_DB: dreamlab-auth-v2 (shared)<br/>:22-25"]
        P_RELDB["D1 RELAY_DB: dreamlab-relay-v2 (shared)<br/>:27-30"]
        P_VARS["[vars] POD_BASE_URL :34, ZONE_CONFIG :37, ADMIN_PUBKEYS :38,<br/>zone media and payments :44-51, hourly expiry cron :54-55"]
    end
    A_DB -.->|"shared physical D1"| P_RDB
    A_R2 -.->|"shared physical R2"| P_R2
    A_ADMIN -.->|"same namespace, RO here"| P_KVRO
```
- `ADMIN_KV` (auth, read/write) and `ADMIN_KV_RO` (pod, read-only) now carry the same resolved namespace id in the checked-in manifests (`auth-worker.wrangler.toml:34-36`, `pod-worker.wrangler.toml:14-16`). The `provision-kv` job and its `sed` substitution are gone; instead `workers-deploy.yml` refuses any manifest that still carries a placeholder (`workers-deploy.yml:94-99`) and deploys only the auth, pod and preview workers, by manual dispatch (`workers-deploy.yml:16-18,63-75`).

## DW-03.10 Per-worker wrangler bindings (2/2) — relay, search, preview

> **Superseded** by ET-15.1 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    subgraph RELAYW["relay-worker: dreamlab-nostr-relay-v2<br/>relay-worker.wrangler.toml:4, deployed by hand, never by CI :1-2"]
        R_DB["D1 DB: dreamlab-relay-v2 (canonical)<br/>:49-52"]
        R_DO["Durable Object RELAY: NostrRelayDO<br/>:59-61, new_sqlite_classes :63-65"]
        R_RDB["D1 REPLAY_DB: dreamlab-auth-v2 (shared)<br/>:54-57"]
        R_VARS["[vars] JEV_TRIAGE and TypeSafe endpoint :13-16 + ENCRYPTION_ENABLED :18 + RELAY_URL :21 + ZONE_CONFIG :28<br/>+ ADMIN_PUBKEYS :30 + INGRESS_RECIPIENTS :32 + PUSH_ENABLED/VAPID_* :40-43<br/>+ MESH_* :44-47, five-minute cron :68-69 — server enforcement, see DW-03.5/03.6"]
    end
    subgraph SEARCHW["search-worker: dreamlab-search-api-v2<br/>search-worker.wrangler.toml:9, NOT provisioned :1-5"]
        S_R2["R2 VECTORS: dreamlab-vectors-v2<br/>:16-18"]
        S_KV["KV SEARCH_CONFIG — placeholder id<br/>:20-22"]
        S_RDB["D1 REPLAY_DB: dreamlab-auth-v2 (shared)<br/>:24-27"]
        S_ADMIN["[vars] ADMIN_PUBKEYS :38, own copy<br/>JEV_SEARCH_RERANK and TypeSafe endpoint :30-33"]
    end
    subgraph PREVIEWW["preview-worker: dreamlab-link-preview-v2<br/>preview-worker.wrangler.toml:2"]
        PR_VARS["[vars] fetcher pubkey :10, relay URL :11,<br/>PREVIEW_ALLOWED_HOSTS :16"]
        PR_KV["KV RATE_LIMIT<br/>:22-24"]
        PR_SVC["service bindings POD_V2 and PREVIEW_RELAY<br/>:26-32"]
    end
    R_RDB -.->|"both bind dreamlab-auth-v2,<br/>the auth-worker DB, see DW-03.9"| S_RDB
```
- INVARIANT (corrected): `dreamlab-auth-v2` hosts the `nip98_replay` table (`001_init.sql:78`), bound as `DB` by the auth worker (`auth-worker.wrangler.toml:11-15`) and as `REPLAY_DB` by the pod, search and relay workers (`pod-worker.wrangler.toml:22-25`, `search-worker.wrangler.toml:24-27`, `relay-worker.wrangler.toml:54-57`). The relay's own `DB` is `dreamlab-relay-v2` (`relay-worker.wrangler.toml:49-52`), which the auth and pod workers bind as `RELAY_DB` (`auth-worker.wrangler.toml:17-20`, `pod-worker.wrangler.toml:27-30`).
- `preview-worker` still has no D1 or R2 binding, but it is no longer a lone fetcher: for public sites outside `[preview].allowed_hosts` it sends the URL over the forum relay as a NIP-59 request to a VPS fetcher and takes the reply back the same way (`forum-config/README.md:153-157`), which is why it binds the relay and pod workers as services.
- The search worker's manifest is a placeholder for an optional worker that does not exist on v2; its separate `ADMIN_PUBKEYS` copy (the gap DW-04.6 notes) matters only if it is provisioned.

## DW-03.11 The forum's only D1 DDL — `migrations/001_init.sql`
```mermaid
flowchart TB
    MIG["migrations/001_init.sql:1<br/>476 lines, forum-config/deploy/migrations/001_init.sql"] --> IDENTITY["Identity/auth:<br/>challenges :46, webauthn_credentials :56,<br/>nip98_replay :78, members :160,<br/>username_reservations :246, whitelist :266"]
    MIG --> MOD["Moderation/trust:<br/>moderation_actions :89, mod_reports :107,<br/>nip1984_reports :128, wot_entries :144,<br/>reports :382, hidden_events :408"]
    MIG --> INVITE["Invites/onboarding:<br/>invitations :169, invitation_redemptions :188,<br/>welcome_messages :201"]
    MIG --> ADMIN["Admin/settings:<br/>instance_settings :218, admin_log :332,<br/>settings :374, channel_zones :367"]
    MIG --> PAY["Payments/quota:<br/>webledger_accounts :295, txo_deposits :303,<br/>quota_usage :320"]
    MIG --> MISC["profiles :416, agent_jobs :448"]
```
- 24 `CREATE TABLE IF NOT EXISTS` statements, run against the `dreamlab-auth-v2` D1 database via `migrations_dir = "migrations"` (`auth-worker.wrangler.toml:15`); this file is still the only `.sql` file in the repository.
- **Open:** the relay worker's own D1, `dreamlab-relay-v2` (`relay-worker.wrangler.toml:49-52`), declares no `migrations_dir` in this overlay, so its schema is authored in kit code this repository does not carry; the `NostrRelayDO` Durable Object is a separate SQLite-backed class (`relay-worker.wrangler.toml:63-65`).
- `whitelist` (`001_init.sql:266`) and `members` (`001_init.sql:160`) are created in `dreamlab-auth-v2`, while the relay manifest says `/api/check-whitelist` reads D1 and that the imported dump carries beema's row with `is_admin=1` (`relay-worker.wrangler.toml:29`) — **Open:** which database the kit's admin resolution reads cannot be settled from this repository; `nip98_replay` backs the replay-protection binding shared across the four HTTP workers (DW-03.9/DW-03.10).

## DW-03.12 Native pod tier retired — private storage on the Stratum node
```mermaid
flowchart TB
    TOML["[stratum] origin + node DID, mesh_nodes, default_delegated_pubkeys<br/>dreamlab.toml:249-263"]
    SCHEMA["kit config crate parses an optional Stratum section<br/>nostr-bbs-config/src/schema.rs:56-58, struct :651-670"]
    ENV["deploy.yml runs the kit's forum-env on dreamlab.toml and merges<br/>STRATUM_* into the forum window.__ENV__, deploy.yml:347-368,<br/>and into the BBS window.__ENV__, deploy.yml:432-435"]
    CARD["Pod page Private storage card<br/>renders nothing unless __ENV__ names a node<br/>pod_browser.rs:953-955"]
    NODE["Stratum node decides membership,<br/>the browser signs every request with the member's key<br/>dreamlab.toml:236-248"]
    GONE["Retired by kit 1.0.0-beta.21 (ADR-2045): [native_pod],<br/>NATIVE_POD_* secrets, the auth-worker provision route<br/>ADR-2002-split-hosting-pages-workers.md:171-175"]
    TOML --> SCHEMA --> ENV --> CARD --> NODE
    GONE -.->|"replaced by"| TOML
```
- The tier this panel described (an advertised native pod host with no DNS record) is gone, closed by removal on 2026-12-09 (`ADR-2002-split-hosting-pages-workers.md:171-175`). Neither workflow handles `NATIVE_POD_*` any longer (`workers-deploy.yml:204-207`, `set-worker-secrets.yml:23-25`) and the Rust list no longer requires them (`deploy_config.rs:70-74`). Whether the old secrets were deleted from the auth worker, as its header asks (`auth-worker.wrangler.toml:3`), is not visible from the repository.
- Unlike every other projection in DW-03.5/DW-03.6, the `[stratum]` values are not hand-copied: the kit's `forum-env` validates `dreamlab.toml`, fails the deploy if it does not validate, and prints the merge script (`deploy.yml:338-346`).
- DOC-DRIFT: the step comment says only the forum client reads the pair and the BBS does not (`deploy.yml:345`), but a later step merges the same output into the BBS for delegated Stratum sessions (`deploy.yml:432-435`).

## DW-03.13 KV placeholder and required-secret gates, with the credential check covering all three System One consumers
> **Superseded** by DW-03.14 at 4673039 (frozen at 5dc4c64).

```mermaid
flowchart TB
    KVID["ADMIN_KV id = REPLACE_WITH_NEW_ADMIN_KV_ID<br/>shipped in auth-worker + pod-worker wrangler.toml"] --> SCAN["collect_placeholder_ids()<br/>deploy_config.rs:151-179<br/>walks every TOML table/array"]
    SCAN --> DETECT["validate_deploy_dir(deploy_dir)<br/>deploy_config.rs:192-215"]
    DETECT -->|placeholder present| FAIL1["DeployConfigError::UnresolvedPlaceholder<br/>unit test EXPECTS >= 2 (auth + pod) to remain<br/>deploy_config.rs:271-296"]
    SECRETS["REQUIRED_AUTH_SECRETS: PRF_SERVER_SECRET, ADMIN_PUBKEYS,<br/>NATIVE_POD_ADMIN_KEY, NATIVE_POD_URL<br/>deploy_config.rs:73-78"] --> CHECK["validate_required_secrets(configured)<br/>deploy_config.rs:232-253<br/>called only from this crate's unit tests"]
    CHECK -->|missing| FAIL2["DeployConfigError::MissingSecret"]
    DEPLOYSTEP["workers-deploy.yml 'Validate required auth-worker secrets are set'<br/>bash: PRF_SERVER_SECRET, ADMIN_PUBKEYS required, NATIVE_POD_* warn only<br/>workers-deploy.yml:302-338, fails the deploy job"]
    SECRETS -.->|"Tension: four required here, two at deploy"| DEPLOYSTEP
    SUBQ["TYPESAFE_API_KEY: job set-system-one-secrets runs after set-secrets and set-push-secret (Cloudflare 409 on concurrent writes, retried up to five times) and pushes the GH secret to dreamlab-search-api, dreamlab-nostr-relay and dreamlab-auth-api, failing when it is empty<br/>.github/workflows/set-worker-secrets.yml:146-184"] --> SUBQCHK["workers-deploy.yml 'Validate public System One credential', now search, relay AND auth worker: fails the deploy when the Worker secret name is absent<br/>.github/workflows/workers-deploy.yml:288-298"]
    OPTIN["OPEN: the overlay is configured to opt in JEV_TRIAGE, JEV_SEARCH_RERANK and JEV_RATIONALE_CHECK, with a 5-minute relay cron for the triage sweep, deployed by the Cloudflare Workers run 41028875471 (success, 2026-10-30, kit 9c36b60) whose credential check then covered search and relay only - no later run receipt was read in this pass; all three reach TypeSafe jev-latest directly, and the auth worker's rationale check is cloud by default and private only when JEV_RATIONALE_CHECK_LOCAL_ONLY=1<br/>forum-config/deploy/SYSTEM-ONE.md:3-5, forum-config/deploy/relay-worker.wrangler.toml:16, forum-config/deploy/search-worker.wrangler.toml:33, forum-config/deploy/auth-worker.wrangler.toml:61-66, forum-config/deploy/relay-worker.wrangler.toml:99-100"]
```
- The deploy-time `TYPESAFE_API_KEY` presence check now runs for the auth worker as well as search and relay (`.github/workflows/workers-deploy.yml:289`), closing the gap DW-03.8 recorded; it checks the secret name only, never its value.
- The Rust validator tension is unchanged: `validate_required_secrets` and `validate_deploy_dir` still have no workflow caller (`deploy_config.rs:232-253`, `deploy_config.rs:192-215`).

## DW-03.14 Deploy gates at the v2 manifests — placeholder guard, two required secrets, System One check on the auth worker

> **Superseded** by ET-15.1 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    MAN["five wrangler manifests<br/>deploy_config.rs:49-55"] --> SCAN["scan_manifest_value(): REPLACE_WITH_* and angle-bracket placeholders,<br/>KV ids 32 hex, D1 ids lower-case UUID<br/>deploy_config.rs:164-169, collect_malformed_ids :194-246"]
    SCAN --> DIR["validate_deploy_dir(deploy_dir)<br/>deploy_config.rs:290-322"]
    DIR --> TEST["unit test expects exactly one defect:<br/>search-worker SEARCH_CONFIG placeholder<br/>deploy_config.rs:370-385"]
    SECRETS["REQUIRED_AUTH_SECRETS: PRF_SERVER_SECRET, ADMIN_PUBKEYS<br/>deploy_config.rs:74"] --> CHECK["validate_required_secrets(configured)<br/>deploy_config.rs:330-356<br/>called only from this crate's unit tests"]
    GREP["workers-deploy.yml grep refuses any REPLACE_WITH_ or angle-bracket id<br/>workers-deploy.yml:94-99"]
    BASH["workers-deploy.yml bash secret gate: the same two names<br/>workers-deploy.yml:193-220"]
    SECRETS -.->|"same rule, second implementation"| BASH
    SCAN -.->|"same rule, second implementation"| GREP
    PUSH["set-system-one-secrets pushes TYPESAFE_API_KEY to relay and auth,<br/>retrying a Cloudflare 409 up to five times<br/>set-worker-secrets.yml:111-149"] --> SYS["Validate public System One credential: auth worker only<br/>workers-deploy.yml:179-191"]
```
- DW-03.13's four-versus-two tension is gone: the Rust list and the bash step both require `PRF_SERVER_SECRET` and `ADMIN_PUBKEYS` (`deploy_config.rs:74`, `workers-deploy.yml:208`), and a test pins that the retired `NATIVE_POD_*` names are not required (`deploy_config.rs:581-595`). The validator now fails only on the unprovisioned search worker, which is outside the deploy matrix (`workers-deploy.yml:12-14`).
- **Tension:** `validate_deploy_dir` and `validate_required_secrets` still have no workflow caller, so the deploy job re-implements both rules in shell (`workers-deploy.yml:94-99,193-220`), as the security closeout recorded (`CLOSEOUT-SECURITY-AUDIT.md:148-152`). DOC-DRIFT: the module doc still says the auth and pod manifests ship the `ADMIN_KV` placeholder (`deploy_config.rs:8-12`); both now carry a resolved id (`auth-worker.wrangler.toml:34-36`, `pod-worker.wrangler.toml:14-16`).
- **Drift:** the auth-worker header says "No TYPESAFE_API_KEY (no JEV)" (`auth-worker.wrangler.toml:3`), but its `[vars]` turn `JEV_RATIONALE_CHECK` on and say the cloud route needs that secret (`auth-worker.wrangler.toml:43`), the secrets workflow pushes it to the auth worker (`set-worker-secrets.yml:122`), and the deploy refuses to proceed without it (`workers-deploy.yml:179-191`). The relay, the other System One consumer, is deployed by hand, so no CI credential check covers it (`relay-worker.wrangler.toml:1-2`).
