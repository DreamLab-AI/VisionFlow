---
id: DW-06
title: Content pipeline, ADR/security-doc inventory and the invariants register
area: dreamlab-ai-website
governing:
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
  - ../dreamlab-ai-website/docs/IDENTITY-zones.md
adrs: [ADR-2001, ADR-2002, ADR-2003, ADR-2004, ADR-2005, ADR-2006, ADR-2007, ADR-2008, ADR-2011]
sources:
  - ../dreamlab-ai-website/CLAUDE.md
  - ../dreamlab-ai-website/README.md
  - ../dreamlab-ai-website/docs/BASELINE-architecture.md
  - ../dreamlab-ai-website/docs/IDENTITY-zones.md
  - ../dreamlab-ai-website/forum-config/dreamlab.toml
  - ../dreamlab-ai-website/.github/workflows/rust-ci.yml
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
  - ../dreamlab-ai-website/docs/architecture/kit-compatibility-record.md
  - ../dreamlab-ai-website/package.json
  - ../dreamlab-ai-website/scripts/check-claims.mjs
  - ../dreamlab-ai-website/scripts/lib/claims.mjs
  - ../dreamlab-ai-website/docs/claims-register.json
  - ../dreamlab-ai-website/.github/workflows/workers-deploy.yml
  - ../dreamlab-ai-website/scripts/generate-workshop-list.mjs
  - ../dreamlab-ai-website/scripts/generate-testimonials.mjs
  - ../dreamlab-ai-website/scripts/lib/content-generators.mjs
  - ../dreamlab-ai-website/docs/security/SECURITY_OVERVIEW.md
  - ../dreamlab-ai-website/docs/api/AUTH_API.md
  - ../dreamlab-ai-website/docs/api/POD_API.md
  - ../dreamlab-ai-website/docs/api/NOSTR_RELAY.md
  - ../dreamlab-ai-website/docs/api/SEARCH_API.md
  - ../dreamlab-ai-website/docs/api/MODERATION_API.md
  - ../dreamlab-ai-website/forum-config/src/branding.rs
  - ../dreamlab-ai-website/forum-config/README.md
  - ../dreamlab-ai-website/docs/adr/ADR-2002-split-hosting-pages-workers.md
  - ../dreamlab-ai-website/forum-config/Cargo.toml
  - ../dreamlab-ai-website/.github/workflows/test-and-lint.yml
  - ../dreamlab-ai-website/docs/adr/ADR-2004-kit-pin-version-and-sha-lockstep.md
  - ../nostr-rust-forum/docs/adr/ADR-2016-end-to-end-encrypted-zones.md
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

## DW-06.1 Pre-build content pipeline — two generators, run before every dev/build
```mermaid
sequenceDiagram
    autonumber
    participant NPM as npm run dev / npm run build
    participant WS as generate-workshop-list.mjs
    participant WD as public/data/workshops/
    participant TS as generate-testimonials.mjs
    participant YAML as content/site-content.yaml
    participant OUT as src/data/*.json
    NPM->>WS: predev/prebuild step
    WS->>WD: readdir(workshopsBaseDir)<br/>generate-workshop-list.mjs:5,33
    WD-->>WS: per-workshop dirs, .md files
    WS->>WS: extractTitleFromMd: first H1, fallback to<br/>Title Cased filename<br/>generate-workshop-list.mjs:8-25
    WS->>WD: queue the manifest, then write manifest.json per workshop dir<br/>{title, pages: [{slug, title, pageTitle?}]}<br/>generate-workshop-list.mjs:87-91, 112
    WS->>OUT: write src/data/workshop-list.json<br/>generate-workshop-list.mjs:118-119
    NPM->>TS: predev/prebuild step
    TS->>YAML: parseYaml(site-content.yaml)<br/>generate-testimonials.mjs:11-12
    TS->>TS: data.pages.testimonials.items<br/>generate-testimonials.mjs:14
    TS->>OUT: write src/data/testimonials.json<br/>generate-testimonials.mjs:18
```
- Both generators fail soft: a missing `public/data/workshops/` writes an empty `workshop-list.json` instead of failing the build (`generate-workshop-list.mjs:122-125`), and a YAML parse error writes an empty `testimonials.json` (`generate-testimonials.mjs:22-25`) — CLAUDE.md's Data directory note explicitly marks these two JSON files as GENERATED, do-not-hand-edit.

## DW-06.2 Workshop manifest generation — page ordering rules
```mermaid
flowchart TB
    FILES["workshop dir .md files"] --> SORT["pageItems.sort<br/>generate-workshop-list.mjs:74-85"]
    SORT --> R1{"slug === readme.md?"}
    R1 -->|yes| FIRST["sorts first, always"]
    R1 -->|no| R2{"both slugs match ^(digits)[_.]?"}
    R2 -->|yes| NUMERIC["numeric prefix order<br/>e.g. 00_intro.md before 01_setup.md"]
    R2 -->|no| ALPHA["localeCompare fallback"]
    FIRST --> MANIFEST["workshopManifest {title, pages}<br/>written to <workshop>/manifest.json"]
    NUMERIC --> MANIFEST
    ALPHA --> MANIFEST
```
- The workshop id itself is reformatted for display: `workshop-01-foo` becomes `01 - Foo` via a regex that splits the leading number from the rest and title-cases each word (`generate-workshop-list.mjs:41-47`).
- Manifests are now written in a second pass: every workshop's manifest is queued first (`generate-workshop-list.mjs:87-91`), then lessons whose title duplicates another lesson's, or repeats their own workshop's title, gain a `pageTitle` (`generate-workshop-list.mjs:99-111`) before the write (`generate-workshop-list.mjs:113`). The ordering rules above are unchanged. Content correctness is also checked by `scripts/lib/content-generators.mjs`, which re-derives counts from the generators' inputs (`scripts/lib/content-generators.mjs:7-11`), because both JSON artefacts are committed yet rebuilt by `prebuild`; it also now fails when a workshop's `path` is not `/workshops/<id>` (`scripts/lib/content-generators.mjs:88-99`), since prerender and the discovery check both re-read that field.

## DW-06.5 API and security documentation inventory
```mermaid
flowchart TB
    DOCS["docs/"] --> API["api/"]
    DOCS --> SEC["security/"]
    API --> A1["AUTH_API.md — auth-worker: WebAuthn, NIP-98, D1 schema"]
    API --> A2["POD_API.md — pod-worker: WAC access control, R2 layout"]
    API --> A3["NOSTR_RELAY.md — relay-worker: WebSocket protocol, NIP-11, Durable Objects"]
    API --> A4["SEARCH_API.md — search-worker: WASM RVF search flow"]
    API --> A5["MODERATION_API.md — auth-worker: moderation/WoT/invites, kinds 30910-30914"]
    SEC --> S1["SECURITY_OVERVIEW.md — threat model, trust boundaries, CORS, SSRF"]
    SEC --> S2["AUTHENTICATION.md — auth flows"]
    SEC --> S3["QE_AUDIT_FORUM_CLIENT.md"]
    SEC --> S4["QE_AUDIT_FORUM_MESH_2026-06-07.md"]
    SEC --> S5["QE_AUDIT_NOSTR_CORE.md"]
    SEC --> S6["QE_AUDIT_WORKERS.md"]
    SEC --> S7["QE_COVERAGE_REPORT.md"]
```
- `MODERATION_API.md`'s four endpoint families are backed by Nostr parameterised-replaceable event kinds **30910-30914** (`docs/api/MODERATION_API.md:15`), with D1 projections into `moderation_actions`/`reports` for fast querying; every mutating endpoint requires a NIP-98 header binding method, URL and body-SHA256 to prevent replay (`docs/api/MODERATION_API.md:9`).

## DW-06.6 Invariants register — consolidated from both governing docs

> **Superseded** by ET-15.2 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    I1["1. KIT_REF identical at three sites and equal to CANONICAL_KIT_SHA,<br/>crates move only on a kit release, BASELINE-architecture.md:177-183<br/>Resolved 2026-11-22: rewritten to the SHA and crate split, see DW-01.10"]
    I2["2. Privileged deploy downloads nothing unverified<br/>BASELINE-architecture.md:184-186 — see DW-01.6"]
    I3["3. window.__ENV__ vs Vite build vars, validate every endpoint<br/>BASELINE-architecture.md:187-189"]
    I4["4. GitHub Pages is origin of record until DNS re-cut<br/>BASELINE-architecture.md:190-192 — see DW-01.3"]
    I5["5. Identity stays raw 64-hex pubkey, no silent DID move<br/>IDENTITY-zones.md:184-186 — see DW-04.1"]
    I6["6. Zone required_cohorts stays dual-accept<br/>IDENTITY-zones.md:187-188 — see DW-03.1"]
    I7["7. BREACHED at HEAD: doc says only zone3 is encrypted<br/>IDENTITY-zones.md:189-190, but dreamlab.toml has zone2/3/4 and<br/>chat-with-agents encrypted=true (dreamlab.toml:99,116,127,143);<br/>the toml's own [encryption] gate + zone4.agent_keys cite 'ADR-2016'<br/>(dreamlab.toml:36,128): a KIT ADR, not this repo's docs/adr/<br/>ADR-2016-end-to-end-encrypted-zones.md:1-4<br/>see DW-03.1"]
    I8["8. Talk-to-AI reply relays subset of of agent publish fan-out<br/>IDENTITY-zones.md:191-192 — see DW-04.3"]
    I9["9. Admin/Jarvis pubkeys + ZONE_CONFIG hand-mirrored, rotation touches every mirror<br/>IDENTITY-zones.md:193-195 — see DW-03.3/DW-03.5"]
    I10["10. website-info holds no cohort, never agent, no admin or zone key;<br/>monitor key and [[ingress]] entries equal across mirrors<br/>IDENTITY-zones.md:196-200 — see DW-04.9"]
```
- These ten invariants are the compliance surface for this area: any change touching them requires a governing-doc update plus a thin ADR under `docs/adr/`, per each doc's own Change-process section — the pack itself is a **thin ledger** amending `BASELINE-architecture.md` / `IDENTITY-zones.md` (the living docs are normative); the pre-2026-08-31 legacy corpus (numbered 013+) is frozen under `docs/archive/adr/` as evidence, not authority (`CLAUDE.md:21-23`). Its ADR-2xxx numbering overlaps VisionFlow/agentbox's own ADR-2xxx space by design — each area's ids are area-scoped, resolved by directory, not globally unique across repos.

## DW-06.7 Known divergences / DOC-DRIFT register — this area's open items

> **Superseded** by ET-15.2 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    D1["BASELINE divergence: README said two SPAs, now says three<br/>dreamlab-ai-website/README.md:54, CLAUDE.md:14 still dual-SPA, see DW-01.2"]
    D2["BASELINE divergence: Cloudflare-edge vs GitHub Pages origin<br/>README now says one GitHub Pages origin, dreamlab-ai-website/README.md:43, see DW-01.3"]
    D3["Resolved 2026-11-22: forum-config/README.md named the exact<br/>crates.io pins and KIT_REF, forum-config/README.md:10, BASELINE dropped the entry;<br/>at 4673039 that line says =1.0.0-beta.22 against =1.0.0-beta.23 in Cargo.toml, see DW-06.13"]
    D4["Branded worker custom domains undeployed, workers.dev is shipped reality<br/>see DW-01.3"]
    D5["dreamlab.toml README: 'Friends' zone does not exist<br/>see DW-03.1"]
    D6["DID/Multikey convergence is documentation-only<br/>see DW-04.1"]
    D7["dreamlab.toml now lists one static admin, beema, so the key is split in code,<br/>but IDENTITY-zones.md:174-176 still says unsplit, see DW-03.3 and DW-06.13"]
    D8["Roster authorised_by authored but not rendered by the kit<br/>see DW-03.3"]
```

## DW-06.9 Known divergences / DOC-DRIFT register — continued (D9-D16)

> **Superseded** by DW-06.11 at 389a644 (frozen at e255b2b).
```mermaid
flowchart TB
    D9["Closed 2026-11-22: BASELINE-architecture.md now records KIT_REF fd31193<br/>and the beta.20 crates, BASELINE-architecture.md:110,118, see DW-01.5"]
    D10["branding.rs dead code: dreamlab_zone_names() keeps a superseded<br/>3-zone naming, branding.rs:40-42; branding values now match<br/>dreamlab.toml, see DW-03.1"]
    D11["BASELINE-architecture.md estate-closeout note predates the 2026-09-05 gate fix<br/>see DW-05.3"]
    D12["Closed 2026-11-22: dreamlab-ai-website/README.md:65 names no kit SHA,<br/>it points at KIT_REF and CANONICAL_KIT_SHA — see DW-06.8"]
    D13["Closed 2026-10-07: root-level seed scripts deleted, historical — see DW-07.2"]
    D14["embeddings/ tooling targets RuVector Postgres + all-MiniLM-L6-v2,<br/>unrelated to the search worker; the README claim was removed — see DW-07.4"]
    D15["IDENTITY-zones.md I7 breached: zone2/zone4 now encrypted=true too<br/>(dreamlab.toml:123,148), master gate [encryption].enabled added<br/>(dreamlab.toml:33-37) citing kit ADR-2016; DW-03.1 records the<br/>breach, the governing doc is still unrevised<br/>see DW-06.6 I7"]
    D16["BASELINE divergence: native pod tier advertised but unreachable,<br/>its host has no DNS record, card gated by the NATIVE_POD_URL secret,<br/>BASELINE-architecture.md:156-161<br/>open item ADR-2002-split-hosting-pages-workers.md:130, see DW-03.12"]
```
- D9 and D11 are findings from this diagram-authoring pass, not pre-existing entries in either governing doc's own Known-divergences section — both are consequences of the governing docs' own `verified_commit` lagging this repo (`BASELINE-architecture.md:6` declares `e02c95d0`, `IDENTITY-zones.md:6` declares `d852f61`) and the estate-closeout note's own explicit 2026-09-04 dating.
- D12/D13/D14 are Wave 2 findings, closing the material gaps the estate audit (`reports/audit-web.md`) identified for this area (D12 reopened at the 2026-10-30 repin and closed by `faf572d8`); D15 is a Wave 3 finding — see DW-06.6 and DW-06.9 for the full evidence. **Drift (corrected):** I7 and D15 once said ADR-2016 was never written; it is the kit's ADR (`ADR-2016-end-to-end-encrypted-zones.md:1-4`), which this repo's config cites across the repository boundary.

## DW-06.8 README feature claims — checked against a claims register, not a feature list

> **Superseded** by DW-06.10 at 389a644 (frozen at e255b2b).
```mermaid
flowchart TB
    CLI["npm run check:claims, package.json:31<br/>advisory, always exits 0, scripts/check-claims.mjs:2-3,33"] --> EXTRACT["extractClaims: list items of five or more words<br/>outside code fences, scripts/lib/claims.mjs:28-45"]
    README["README.md list items, default input<br/>scripts/check-claims.mjs:19"] --> EXTRACT
    EXTRACT --> CLASS["classifyDeterministic: first register match wins,<br/>else unclassified, scripts/lib/claims.mjs:48-56"]
    REG["docs/claims-register.json<br/>3 feature notes, 2 claims, docs/claims-register.json:3-40"] --> CLASS
    CLASS --> REPORT["formatReport lists only stale and unsupported<br/>scripts/lib/claims.mjs:135-142"]
    CLASS -.->|"DREAMLAB_JEV=1 and feature notes present"| JEV["advisory notes, never a verdict<br/>scripts/lib/claims.mjs:89-131"]
```
- The earlier nine-bullet README feature list this diagram once classified is gone with the README rewrite; the register is seeded only with README claims that cite a concrete in-repo `file:line` (web push in the operator overlay, declared recipients and an inbox-watch path), so uncited README claims report `unclassified` by design (`docs/claims-register.json:2`).
- **Tension (closed):** the README no longer says "no register file"; it now says the source-grounded register ships in this repository, that its evidence paths are checked in the test suite, and that the checker runs at the end of `postbuild` (`../dreamlab-ai-website/README.md:125`). `docs/claims-register.json` carries two claims and three feature notes, each now with an `evidence` path (`docs/claims-register.json:3-40`), and `checkClaims` still skips Jev only when no feature notes exist (`scripts/lib/claims.mjs:98-101`).
- **Drift (closed):** `../dreamlab-ai-website/README.md:65` no longer states a kit SHA (it had said `8a5cf81…` while the pins moved on); it now names `KIT_REF` and defers the current value to `CANONICAL_KIT_SHA`, which the pin sites carry as `fd31193090a29471972bd408e07a7e5b8654f087` (`.github/workflows/rust-ci.yml:20`, `.github/workflows/workers-deploy.yml:45`).

## DW-06.10 README feature claims and the kit pin the README defers to, after the 2026-11-23 repin
> **Superseded** by DW-06.14 at 4673039 (frozen at 5dc4c64).

```mermaid
flowchart TB
    CLI["npm run check:claims, package.json:31<br/>advisory, always exits 0, scripts/check-claims.mjs:2-3,33"] --> EXTRACT["extractClaims: list items of five or more words<br/>outside code fences, scripts/lib/claims.mjs:28-45"]
    README["README.md list items, default input<br/>scripts/check-claims.mjs:19"] --> EXTRACT
    EXTRACT --> CLASS["classifyDeterministic: first register match wins,<br/>else unclassified, scripts/lib/claims.mjs:48-56"]
    REG["docs/claims-register.json<br/>3 feature notes, 2 claims, docs/claims-register.json:3-40"] --> CLASS
    CLASS --> REPORT["formatReport lists only stale and unsupported<br/>scripts/lib/claims.mjs:135-142"]
    CLASS -.->|"DREAMLAB_JEV=1 and feature notes present"| JEV["advisory notes, never a verdict<br/>scripts/lib/claims.mjs:89-131"]
```
- The earlier nine-bullet README feature list this diagram once classified is gone with the README rewrite; the register is seeded only with README claims that cite a concrete in-repo `file:line` (web push in the operator overlay, declared recipients and an inbox-watch path), so uncited README claims report `unclassified` by design (`docs/claims-register.json:2`).
- **Tension (closed):** the README no longer says "no register file"; it now says the source-grounded register ships in this repository, that its evidence paths are checked in the test suite, and that the checker runs at the end of `postbuild` (`../dreamlab-ai-website/README.md:125`). `docs/claims-register.json` carries two claims and three feature notes, each now with an `evidence` path (`docs/claims-register.json:3-40`), and `checkClaims` still skips Jev only when no feature notes exist (`scripts/lib/claims.mjs:98-101`).
- **Drift (closed):** `../dreamlab-ai-website/README.md:65` no longer states a kit SHA (it had said `8a5cf81…` while the pins moved on); it now names `KIT_REF` and defers the current value to `CANONICAL_KIT_SHA`, which the pin sites carry as `de31aaa6e6c6b672cc310a2659cf33fd4887602c` at this stamp (`.github/workflows/rust-ci.yml:20`, `.github/workflows/workers-deploy.yml:45`). The README stays correct across repins because it names no SHA; the documents that do name one are DW-06.12 D9.

## DW-06.11 Known divergences / DOC-DRIFT register after the 2026-11-23 repin (D9-D16)
> **Superseded** by DW-06.12 at 5dc4c64 (frozen at 389a644).

```mermaid
flowchart TB
    D9["DRIFT, reopened by the 2026-11-23 repin: BASELINE-architecture.md:118 still records KIT_REF fd31193,<br/>the three pin sites and CANONICAL_KIT_SHA carry 8a0ca41, deploy.yml:131<br/>docs/architecture/kit-compatibility-record.md:30, and no gate reads the document, see DW-05.10"]
    D10["branding.rs dead code: dreamlab_zone_names() keeps a superseded<br/>3-zone naming, branding.rs:40-42; branding values now match<br/>dreamlab.toml, see DW-03.1"]
    D11["BASELINE-architecture.md estate-closeout note predates the 2026-09-05 gate fix<br/>see DW-05.3"]
    D12["Closed 2026-11-22: dreamlab-ai-website/README.md:65 names no kit SHA,<br/>it points at KIT_REF and CANONICAL_KIT_SHA — see DW-06.10"]
    D13["Closed 2026-10-07: root-level seed scripts deleted, historical — see DW-07.2"]
    D14["embeddings/ tooling targets RuVector Postgres + all-MiniLM-L6-v2,<br/>unrelated to the search worker; the README claim was removed — see DW-07.4"]
    D15["IDENTITY-zones.md I7 breached: zone2/zone4 now encrypted=true too<br/>(dreamlab.toml:123,148), master gate [encryption].enabled added<br/>(dreamlab.toml:33-37) citing kit ADR-2016; DW-03.1 records the<br/>breach, the governing doc is still unrevised<br/>see DW-06.6 I7"]
    D16["BASELINE divergence: native pod tier advertised but unreachable,<br/>its host has no DNS record, card gated by the NATIVE_POD_URL secret,<br/>BASELINE-architecture.md:156-161<br/>open item ADR-2002-split-hosting-pages-workers.md:130, see DW-03.12"]
```
- D9 and D11 are findings from this diagram-authoring pass, not pre-existing entries in either governing doc's own Known-divergences section — both are consequences of the governing docs' own `verified_commit` lagging this repo (`BASELINE-architecture.md:6` declares `e02c95d0`, `IDENTITY-zones.md:6` declares `d852f61`) and the estate-closeout note's own explicit 2026-09-04 dating.
- D12/D13/D14 are Wave 2 findings, closing the material gaps the estate audit (`reports/audit-web.md`) identified for this area (D12 reopened at the 2026-10-30 repin and closed by `faf572d8`); D15 is a Wave 3 finding — see DW-06.6 and DW-06.11 for the full evidence. **Drift (corrected):** I7 and D15 once said ADR-2016 was never written; it is the kit's ADR (`ADR-2016-end-to-end-encrypted-zones.md:1-4`), which this repo's config cites across the repository boundary.

## DW-06.12 Known divergences / DOC-DRIFT register after the 2026-11-24 repin (D9-D16)
> **Superseded** by DW-06.13 at 4673039 (frozen at 5dc4c64).

```mermaid
flowchart TB
    D9["DRIFT, unchanged by the 2026-11-24 repin: BASELINE-architecture.md:118 still records KIT_REF fd31193,<br/>the three pin sites and CANONICAL_KIT_SHA carry de31aaa, deploy.yml:131<br/>docs/architecture/kit-compatibility-record.md:30, and no gate reads the document, see DW-05.11"]
    D10["branding.rs dead code: dreamlab_zone_names() keeps a superseded<br/>3-zone naming, branding.rs:40-42; branding values now match<br/>dreamlab.toml, see DW-03.1"]
    D11["BASELINE-architecture.md estate-closeout note predates the 2026-09-05 gate fix<br/>see DW-05.3"]
    D12["Closed 2026-11-22: dreamlab-ai-website/README.md:65 names no kit SHA,<br/>it points at KIT_REF and CANONICAL_KIT_SHA — see DW-06.10"]
    D13["Closed 2026-10-07: root-level seed scripts deleted, historical — see DW-07.2"]
    D14["embeddings/ tooling targets RuVector Postgres + all-MiniLM-L6-v2,<br/>unrelated to the search worker; the README claim was removed — see DW-07.4"]
    D15["IDENTITY-zones.md I7 breached: zone2/zone4 now encrypted=true too<br/>(dreamlab.toml:123,148), master gate [encryption].enabled added<br/>(dreamlab.toml:33-37) citing kit ADR-2016; DW-03.1 records the<br/>breach, the governing doc is still unrevised<br/>see DW-06.6 I7"]
    D16["BASELINE divergence: native pod tier advertised but unreachable,<br/>its host has no DNS record, card gated by the NATIVE_POD_URL secret,<br/>BASELINE-architecture.md:156-161<br/>open item ADR-2002-split-hosting-pages-workers.md:130, see DW-03.12"]
```
- Only D9 moved: the 2026-11-24 repin to kit `de31aaa` (website `5dc4c64`) changed the pin sites and the record again (`.github/workflows/deploy.yml:131`, `docs/architecture/kit-compatibility-record.md:30`) and left the BASELINE paragraph at `fd31193` (`docs/BASELINE-architecture.md:118`), so the prose record is now three pins behind.
- D10 to D16 were re-read at `5dc4c64`; none of their cited files changed since `389a644`, so each holds as drawn in DW-06.11.

## DW-06.13 Known divergences / DOC-DRIFT register at 4673039 (D9-D22)
```mermaid
flowchart TB
    D9["DOC-DRIFT: BASELINE-architecture.md:110,118 and ADR-2004:130-135 record =1.0.0-beta.22 and KIT_REF 3307b8d,<br/>the pin sites and record carry 9b551c1 and beta.23, deploy.yml:139<br/>docs/architecture/kit-compatibility-record.md:30, no gate reads the prose, see DW-05.12"]
    D10["branding.rs dead code: dreamlab_zone_names() keeps a superseded<br/>3-zone naming, branding.rs:40-42, unchanged since 5dc4c64, see DW-03.1"]
    D11["BASELINE-architecture.md:208 estate-closeout note predates the 2026-09-05 gate fix<br/>see DW-05.3"]
    D12["../dreamlab-ai-website/README.md:65 names no kit SHA, it points at KIT_REF and CANONICAL_KIT_SHA — see DW-06.14"]
    D15["IDENTITY-zones.md invariant 3 (:189-190) says only zone3 is encrypted, dreamlab.toml has<br/>zone2, zone3, zone4 and chat-with-agents encrypted (dreamlab.toml:99,116,127,143), see DW-06.6 I7"]
    D17["workers-deploy.yml is workflow_dispatch only, workers-deploy.yml:16-18, BASELINE-architecture.md:126-129<br/>still says a Cargo.lock or KIT_REF change fires it; CLAUDE.md:247-248 says it builds five workers, the matrix has three"]
    D18["forum-config/README.md:10 and CLAUDE.md:265 say =1.0.0-beta.22, Cargo.toml:52-55 pins beta.23"]
    D19["test-and-lint.yml:106-108 says the kit crates are published as nostr-bbs-* v3.0.0-rc4,<br/>the overlay links =1.0.0-beta.23, forum-config/Cargo.toml:52-55"]
    D20["IDENTITY-zones.md:58-62, ../dreamlab-ai-website/README.md:69 and CLAUDE.md:271 describe four zones,<br/>deploy.yml:115 ships five and no governing doc names chat-with-agents"]
    D21["IDENTITY-zones.md:174-176 says the admin key is unsplit,<br/>dreamlab.toml:41-46 lists beema alone, see DW-03.3"]
    D22["deploy.yml:76-80 calls VITE_ADMIN_PUBKEY the visionclaw-server key at dreamlab.toml:57,<br/>its value is the beema key, deploy.yml:81"]
```
- **What it shows:** successor to the frozen DW-06.12. D9 stays open and now spans two releases; D16 (native pod tier advertised but unreachable) is gone with the tier, replaced by `[stratum]` (`docs/adr/ADR-2002-split-hosting-pages-workers.md:171-175`, see DW-03.12); D13 and D14 are historical and unchanged.
- D17 to D22 are new at this stamp. D19 was a suspected defect and is confirmed: the workflow comment and the manifest disagree (`.github/workflows/test-and-lint.yml:107`, `forum-config/Cargo.toml:52`).

## DW-06.14 README feature claims and the kit pin the README defers to, at 4673039
```mermaid
flowchart TB
    CLI["npm run check:claims, package.json:31<br/>advisory, always exits 0, scripts/check-claims.mjs:2-3,33"] --> EXTRACT["extractClaims: list items of five or more words<br/>outside code fences, scripts/lib/claims.mjs:28-45"]
    README["README.md list items, default input<br/>scripts/check-claims.mjs:19"] --> EXTRACT
    EXTRACT --> CLASS["classifyDeterministic: first register match wins,<br/>else unclassified, scripts/lib/claims.mjs:48-56"]
    REG["docs/claims-register.json<br/>3 feature notes, 2 claims, docs/claims-register.json:3-40"] --> CLASS
    CLASS --> REPORT["formatReport lists only stale and unsupported<br/>scripts/lib/claims.mjs:135-142"]
    CLASS -.->|"DREAMLAB_JEV=1 and feature notes present"| JEV["advisory notes, never a verdict<br/>scripts/lib/claims.mjs:89-131"]
```
- Successor to the frozen DW-06.10. The checker and register are unchanged since 5dc4c64; the README still says the register ships in this repository and the checker runs at the end of `postbuild` (`../dreamlab-ai-website/README.md:125`, `package.json:33`).
- `../dreamlab-ai-website/README.md:65` still names no kit SHA and defers to `CANONICAL_KIT_SHA`, which the pin sites carry as `9b551c1d4419f26fb6258607ea81ca5f2657216e` at this stamp (`.github/workflows/rust-ci.yml:20`, `.github/workflows/workers-deploy.yml:42`). The documents that do name an older one are DW-06.13 D9.
