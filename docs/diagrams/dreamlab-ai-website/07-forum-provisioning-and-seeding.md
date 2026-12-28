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

**28 Dec 2026 · [dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website/compare/46730393c543b832f7b379ab4dc3cb4144b266e2...2ddf2e7598da)** Both gift-wrap readers follow the kit’s NIP-59 test vectors. The earlier inline unwrap implementation was removed.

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

## DW-07.7 `tests/rvf-validation/` — RVF library validation, not a forum test
```mermaid
flowchart LR
    T1["test-rvf-dreamlab.mjs:1-9<br/>413 lines, full lifecycle test"] --> LIB["@ruvector/rvf Node SDK<br/>384-dim, cosine metric"]
    T2["test-search-api-e2e.mjs:1-14<br/>258 lines"] --> SIM["simulates 500 embeddings,<br/>ingest to mock R2 (local JSON file),<br/>compares JSON brute-force vs RVF HNSW"]
    LIB --> DIM["DIM=384 test-rvf-dreamlab.mjs:19,<br/>METRIC=cosine test-rvf-dreamlab.mjs:20<br/>matches all-MiniLM-L6-v2, not bge-small-en-v1.5"]
```
- Both suites run as plain Node scripts (`node test-rvf-dreamlab.mjs`), not through Playwright or Vitest — they are not wired into `playwright.config.ts`'s `testDir` discovery (DW-05) or any `npm test` script (DW-02.3), and are absent from every CI workflow (DW-05.1-05.4). They validate the `@ruvector/rvf` library itself against a simulated workload, not this repo's live search-worker.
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
