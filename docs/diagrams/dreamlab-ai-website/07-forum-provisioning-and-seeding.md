---
id: DW-07
title: Forum provisioning, seeding, embeddings, backup and migration tooling
area: dreamlab-ai-website
governing:
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
adrs: [ADR-2005]
sources:
  - ../dreamlab-ai-website/CLOSEOUT-SECURITY-AUDIT.md
  - ../dreamlab-ai-website/scripts/seed/seed-forum-zones.mjs
  - ../dreamlab-ai-website/scripts/seed/provision-carol-agent.mjs
  - ../dreamlab-ai-website/scripts/seed/provision-junkiejarvis-relay.mjs
  - ../dreamlab-ai-website/scripts/seed/whitelist-admin-recipient.mjs
  - ../dreamlab-ai-website/scripts/seed/provision-website-info.mjs
  - ../dreamlab-ai-website/scripts/seed/dm-carol-agent.mjs
  - ../dreamlab-ai-website/scripts/seed/probe-users.mjs
  - ../dreamlab-ai-website/scripts/seed/lib/endpoints.mjs
  - ../dreamlab-ai-website/scripts/seed/cleanup-qa-foreign.mjs
  - ../dreamlab-ai-website/scripts/seed/reseed-minimoonoir.mjs
  - ../dreamlab-ai-website/scripts/embeddings/batch-embedding-sync.ts
  - ../dreamlab-ai-website/scripts/embeddings/mcp-embedding-sync.ts
  - ../dreamlab-ai-website/scripts/embeddings/postgres-embedding-sync.ts
  - ../dreamlab-ai-website/scripts/backup/forum-backup.sh
  - ../dreamlab-ai-website/scripts/backup/crontab
  - ../dreamlab-ai-website/scripts/seo-watch/crontab
  - ../dreamlab-ai-website/scripts/inbox-watch/run.mjs
  - ../dreamlab-ai-website/scripts/keybase-migration/server.mjs
  - ../dreamlab-ai-website/scripts/keybase-migration/package.json
  - ../dreamlab-ai-website/tests/rvf-validation/test-rvf-dreamlab.mjs
  - ../dreamlab-ai-website/tests/rvf-validation/test-search-api-e2e.mjs
  - ../dreamlab-ai-website/.gitignore
  - ../dreamlab-ai-website/README.md
  - ../dreamlab-ai-website/forum-config/deploy/search-worker.wrangler.toml
  - ../dreamlab-ai-website/forum-config/deploy/SYSTEM-ONE.md
  - ../dreamlab-ai-website/scripts/lib/enquiry-topic.mjs
  - ../dreamlab-ai-website/scripts/lib/digest.mjs
  - ../dreamlab-ai-website/scripts/lib/website-info.mjs
verified_commit: 46730393c543b832f7b379ab4dc3cb4144b266e2
---

## DW-07.2 Root-level seeders — deleted 2026-10-07 (historical)
```mermaid
flowchart TB
    OLD["three root-level seed scripts<br/>HISTORICAL, absent at HEAD<br/>CLOSEOUT-SECURITY-AUDIT.md:113"] --> KEY["each imported nostr-tools from an absolute path in another project<br/>CLOSEOUT-SECURITY-AUDIT.md:113-114"]
    KEY --> GONE["deleted as dead operator code, 2026-10-07"]
    GONE --> LIVE["live seeding is scripts/seed/, key read from ADMIN_PRIVKEY_HEX in the environment<br/>see DW-07.3"]
```
- **Drift:** this topic previously described the three root-level seeders as live code; they were deleted on 2026-10-07. They are no longer cited. The seeding they once did is not relocated one-for-one: live seeding is `scripts/seed/`, and nothing there replaces the semantic-seed or cohort-assignment scripts by name.
- **Debt:** credentials were found in a published history; see the private register detail.
- Contrast with `scripts/seed/` (DW-07.3): every script there reads its signing key from the environment or an external `.env`, never embeds one. `scripts/seed/` holds **31** tracked files at the stamped revision (`git ls-tree -r --name-only 46730393 scripts/seed`): the earlier 37 lost seven probes (`probe42`, `probe-admin42`, `probe-calendar`, `probe-etag`, `probe-family`, `probe-kind0`, `probe-panel-response`, deleted by `6150ae70`, 2026-12-01, "retire v1 worker endpoints") and gained `lib/endpoints.mjs`. `probe-users.mjs` does not replace the two deleted probes: they read channel events as a member and as the admin, whereas it dumps the relay whitelist and registrations over NIP-98 (`probe-users.mjs:1-3`).

## DW-07.3 `scripts/seed/` — keys sourced externally, not embedded

> **Superseded** by ET-15.4 at 275c02b (frozen at 46730393c543).

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator, node scripts/seed/<script>.mjs
    participant ENV as agentbox/.env<br/>EXTERNAL, see AB-*
    participant KEYS as scripts/seed/.test-keys.json<br/>gitignored, .gitignore:77
    participant RELAY as dreamlab-nostr-relay-v2<br/>RELAY_URL, lib/endpoints.mjs:18
    OP->>ENV: readFileSync agentbox/.env<br/>provision-junkiejarvis-relay.mjs:5, probe-users.mjs:9
    ENV-->>OP: match JUNKIEJARVIS_PRIVKEY_HEX / AGENTBOX_PRIVKEY_HEX
    OP->>KEYS: readFileSync .test-keys.json<br/>provision-carol-agent.mjs:6, dm-carol-agent.mjs:7
    KEYS-->>OP: per-role test privkeys (friends-carol, ...)
    OP->>RELAY: finalizeEvent + publish, NIP-98 admin auth where required
```
- Seed scripts take the worker hosts from `scripts/seed/lib/endpoints.mjs:18`, never a literal host, because the retired v1 workers still accept writes and show nothing (`scripts/seed/lib/endpoints.mjs:1-8`); each is overridable from the environment. `scripts/seed/probes/` is also gitignored (`.gitignore:78`) — ad hoc probe output/scratch state never lands in the tree. `whitelist-admin-recipient.mjs:1-6` documents its own no-op status as of 2026-07-14: the interim contact-DM recipient is already whitelisted, so the script is a safety check pending ADR-041 Decision 5's key-split cutover (cross-reference DW-03.4); a header note now adds that a recipient declared under `[[ingress]]` is admitted without this row and survives `reset-db`, so the script is only for an undeclared recipient (`whitelist-admin-recipient.mjs:19-21`, DW-04.9). `provision-website-info.mjs:1-19` is the newest seeder: idempotent, it publishes a kind-0 profile, then registers without cohorts only when public disclosure does not list the key. Configuration-backed disclosure can suppress that registration; see DW-09.1.
- `reseed-minimoonoir.mjs:1-6` records an in-repo migration note: the `friends`→`minimoonoir` zone-id rename orphaned `friends-*` channels (kind-40 section tags are immutable), requiring a delete-and-recreate rather than an in-place rename — direct evidence for the "Friends zone does not exist" DOC-DRIFT already flagged in DW-03.1.
- Contrast with the standalone `scripts/keybase-migration/` tool (`server.mjs:7-10`): the keybase paper key and relay admin key it handles live in process memory for a request/job's duration and are never logged or written to disk, but the generated per-user output keys it produces ARE deliberately persisted to `work/keys.json` (gitignored) — that persisted file is the tool's actual deliverable, handed to the friend being migrated.

## DW-07.4 `scripts/embeddings/*` — a different pipeline than the site's search worker
```mermaid
flowchart LR
    SITE["the site's semantic search"] -.->|"declared in"| KITWORKER["search-worker v2: not provisioned, no [ai] binding<br/>search-worker.wrangler.toml:1-8, see DW-03.10<br/>upstream kit code, not in this repo"]
    BATCH["batch-embedding-sync.ts:1-5<br/>header: 'Batch Embedding Sync for RuVector PostgreSQL'"] --> MCP["claude-flow MCP embeddings_generate tool<br/>via direct library import, batch-embedding-sync.ts:5"]
    PG["postgres-embedding-sync.ts"] --> RUVECTOR["RuVector Postgres, the agentbox-era memory store<br/>EXTERNAL, unrelated repo concern"]
    RVFTEST["tests/rvf-validation/test-rvf-dreamlab.mjs:1-9<br/>'matching DreamLab's all-MiniLM-L6-v2 model output'"] --> RVFLIB["@ruvector/rvf Node SDK, local tmp files<br/>not Workers AI, not R2"]
```
- Nothing in `scripts/embeddings/*` or `tests/rvf-validation/*` builds the site's search index: `batch-embedding-sync.ts` and `mcp-embedding-sync.ts` sync **RuVector Postgres memory entries** via the **claude-flow MCP** toolchain named in their headers (`scripts/embeddings/batch-embedding-sync.ts:5`, `scripts/embeddings/mcp-embedding-sync.ts:4`), and the two `tests/rvf-validation/*` suites validate the `@ruvector/rvf` Node SDK against a **384-dim `all-MiniLM-L6-v2`** model over local JSON/tmp files. The search worker itself is now declared as an optional, **not provisioned** v2 worker with a placeholder `SEARCH_CONFIG` id, out of the CI deploy matrix and the nightly backup, no `[ai]` binding and no `EMBED_URL`, so it falls back to its hash backend; the client no longer calls `/embed` or `/search` (`forum-config/deploy/search-worker.wrangler.toml:1-8`). The earlier Workers AI `bge-small-en-v1.5` binding is gone from that file.
- **Drift:** `search-worker.wrangler.toml:29-34` still sets `JEV_SEARCH_RERANK` and the TypeSafe `jev-latest` variables, and `forum-config/deploy/SYSTEM-ONE.md:3-8` still says search and relay use Typesafe Jev and that the secret is provisioned into the search Worker, while the same manifest says the worker is not deployed (`search-worker.wrangler.toml:1-8`). **Open:** `SYSTEM-ONE.md:3-5` also says an Agentbox rebuild does not deploy Workers. The agentbox has been replaced by Stratum, and no source in this topic establishes where the embedding tools or the cron jobs below now run.
- This resolves the audit's "index-build path has no home" gap: the path exists upstream, and the tooling in this repo is a separate concern that happens to share the word "embedding".

## DW-07.5 Nightly Cloudflare-to-NAS backup

> **Superseded** by ET-15.4 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    CRON["crontab comment names agentbox [program:forum-backup-cron]<br/>crontab:1-2, 03:10 UTC nightly, timeout 7200, crontab:10"] --> SCRIPT["forum-backup.sh<br/>forum-backup.sh:4-12"]
    SCRIPT --> AUTH["CLOUDFLARE_API_TOKEN / ACCOUNT_ID<br/>from env or ENV_FILE, forum-backup.sh:41, :92-94<br/>EXTERNAL, see AB-*"]
    SCRIPT --> D1["D1 dreamlab-relay-v2, dreamlab-auth-v2<br/>critical, forum-backup.sh:47-50"]
    SCRIPT --> R2["R2 dreamlab-pods-v2 (critical)<br/>forum-backup.sh:51"]
    SCRIPT --> KV["KV sessions, pod-meta (rebuildable), admin-kv (critical)<br/>forum-backup.sh:54-58"]
    D1 & R2 & KV --> DEST["work dir, renamed to DEST_ROOT/YYYY-MM-DD only on success<br/>forum-backup.sh:40, :262-266, KEEP_NIGHTS=14 at :42"]
```
- INVARIANT: missing Cloudflare credentials exit the script with code 2 rather than silently succeeding, "so the cron surface shows the gap instead of silently succeeding" (`forum-backup.sh:96-100`). A failed run is kept as `failed-<stamp>` and retention runs only after a clean one (`forum-backup.sh:250-259`). Overlap is stopped by an atomic `mkdir` lock because `flock` is not on the cron program's PATH (`forum-backup.sh:62-75`, `crontab:6-9`).
- Content-sensitivity note in the script header: kind-1059 DMs are E2E encrypted at rest, but kind-40/42/0 events are signed plaintext and SESSIONS holds live session tokens, so the NAS copy is readable content, written owner-only: "keep it on the trusted segment only" (`forum-backup.sh:33-36`). The resource ids are hand-mirrored from the worker manifests and CI-checked by `scripts/check-config-mirrors.mjs` (`forum-backup.sh:14-19`). No restore script exists in this repo, only the raw D1, R2 and KV export.
- **Open:** the crontab still says the agentbox supervises this job (`crontab:1-2`) and the script's default `ENV_FILE` is an agentbox `.env` path (`forum-backup.sh:41`), but the agentbox has been replaced by Stratum. No source in this topic establishes where the job runs at the target.

## DW-07.7 `tests/rvf-validation/` — RVF library validation, not a forum test
```mermaid
flowchart LR
    T1["test-rvf-dreamlab.mjs:1-9<br/>413 lines, full lifecycle test"] --> LIB["@ruvector/rvf Node SDK<br/>384-dim, cosine metric"]
    T2["test-search-api-e2e.mjs:1-14<br/>258 lines"] --> SIM["simulates 500 embeddings,<br/>ingest to mock R2 (local JSON file),<br/>compares JSON brute-force vs RVF HNSW"]
    LIB --> DIM["DIM=384 test-rvf-dreamlab.mjs:19,<br/>METRIC=cosine test-rvf-dreamlab.mjs:20<br/>matches all-MiniLM-L6-v2, not bge-small-en-v1.5"]
```
- Both suites run as plain Node scripts (`node test-rvf-dreamlab.mjs`), not through Playwright or Vitest — they are not wired into `playwright.config.ts`'s `testDir` discovery (DW-05) or any `npm test` script (DW-02.3), and are absent from every CI workflow (DW-05.1-05.4). They validate the `@ruvector/rvf` library itself against a simulated workload, not this repo's live search-worker.
- Together with DW-07.4, these confirm the audit's "MISSING" finding was really two gaps in one: the site's search feature has no in-repo build path (it's upstream-kit code), and the *tests* named after it validate unrelated tooling.
- `scripts/keybase-migration/` (own `package.json:1-4`) is likewise a fully standalone Node app nested inside the main repo's `scripts/` tree, not wired into any CI workflow or the main `npm` scripts (DW-02.3) — a local-only Keybase-to-Nostr identity importer (`http.createServer`, `server.mjs:209`, bound to `127.0.0.1` only, `server.mjs:350`), operator-run and out-of-band, the same shape of untested/unintegrated tooling as the RVF suites above.

## DW-07.8 Nightly inbox watch — the monitor key reads its own copies
```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/scripts/seo-watch/crontab:17
    A["07:15 UTC, flock and 300-second timeout"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:292
    A --> B["Check effective ingress for three keys<br/>merged disclosure and deployed bundle strings"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:301
    B --> C["Publish labelled probe to monitor<br/>read it back with the monitor inbox"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:189
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:318
    C --> D["Three-day window, verify seal and author<br/>deduplicate by outer wrap ID"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:355
    D --> E["New mail or problems trigger one digest<br/>optional Jev enquiry tags, operator DM"]
```
- It exists because the relay rewrites every kind-1059 read to the viewer's own `#p`, so the admin inbox is unreadable to anyone else; each submission is therefore also wrapped to the monitor key (`scripts/inbox-watch/run.mjs:4-11`, DW-04.9). The digest is written to the operator and, when the DM never reached the relay, state is deliberately not persisted so the same messages surface again next run (`scripts/inbox-watch/run.mjs:382-388`). When `DREAMLAB_JEV=1` (default off) fresh enquiries also get an advisory Jev topic tag (`scripts/inbox-watch/run.mjs:360-362`), which is local-only with no switch to widen it (audit 2026-11-26 C-1): never the TypeSafe endpoint or the agentbox proxy, an explicit endpoint only with `DREAMLAB_JEV_LOCAL=1` and a loopback or RFC 1918 host, and `privacy` enquiries never sent (`scripts/lib/enquiry-topic.mjs:18-30`, `scripts/lib/enquiry-topic.mjs:62-67`, `scripts/lib/enquiry-topic.mjs:120`).
- It judges channel health with `ingressProblem` and `disclosureProblem` from `scripts/lib/website-info.mjs` (`scripts/inbox-watch/run.mjs:35`), and `disclosureProblem` now needs the relay's `registered` flag (`scripts/lib/website-info.mjs:88-91`), which only a registry row sets, while `ingressProblem` checks only that the ingress declaration is effective (`scripts/lib/website-info.mjs:118-122`), so the reset-db detection claim in ADR-2011 now holds for the registry row while ingress health only proves the declaration is effective; DW-09 and the [dated review](../../estate-review/2026-11-01-website-information-and-inbox.md) record the counterexamples.

- **Debt:** RESOLVED at dreamlab-ai-website f934e26 — the digest itemises at most 25 messages (`scripts/lib/digest.mjs:13`), but only the itemised ones are now marked seen after relay acceptance (`scripts/lib/digest.mjs:15-18`, `scripts/inbox-watch/run.mjs:389`), so undisplayed messages roll forward. **Debt:** a sender-controlled probe phrase can still suppress classification (`scripts/inbox-watch/run.mjs:202`). The dated review executes both paths with synthetic encrypted messages.
