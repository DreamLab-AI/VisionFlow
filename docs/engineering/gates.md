---
title: Gates, and what a green run means
status: live
date: 2026-12-21
type: reference
---

# Gates, and what a green run means

A gate is only worth what it does when the thing it guards is missing. This page lists every gate in this repository: what it guards, what it needs present, what it does when that is absent, and whether CI runs it with those inputs. Read a green CI run against the last column. A gate CI does not run, or runs without its inputs, has not checked anything on that run, however green the run is.

The "When absent" column comes from a sweep on 21 December 2026 (an independent review). Each gate was run against an empty input, a missing directory and, where it reads files, an unreadable file. Every gate that passed silently was fixed on the integration branch, and [`tests/gates/absent-input.test.sh`](../../tests/gates/absent-input.test.sh) holds each of those cases red. Outcomes are described like this:

- **FAIL**: a non-zero exit with a reason.
- **SKIP, says so**: names what it did not check, then passes on the rest.
- **silent pass** (before the fix): exit 0 with nothing checked.

[`tests/gates/workflow-paths.test.cjs`](../../tests/gates/workflow-paths.test.cjs) asserts that every gate a workflow runs is triggered by changes to its own inputs.

## Citations and diagrams

| Gate | Guards | Needs present | When absent | CI runs it with its inputs? |
|---|---|---|---|---|
| `diagram-index-gen.cjs --check` (structure) | Topic frontmatter, panel ids, block structure, prose limit, repair convention | `docs/diagrams/` | Empty tree: FAIL (was a silent pass, "parsed 0 topic files"). Missing directory: FAIL (usage, exit 2). `--only` matching nothing: FAIL (was a silent pass) | Yes: `diagram-index.yml`, push to main and pull requests, with `--no-source-paths` (no other repository) |
| `--strict-citations` / `--cite-check` (citation resolution) | Every `path:line` resolves at its topic's stamped commit | The 25 cited repositories besides VisionFlow, at their stamped commits | A cited repository absent: FAIL. Its citations count as unresolvable and its `sources:` as missing, and `VERIFICATION.md` is not rewritten (test in `diagram-index.test.cjs`) | **No per-push or pull-request job.** It is a local run. Last full run: 54,548 citations verified, 0 unverified, 0 unresolvable (5 allowlisted), on 21 December 2026, with 25 repositories present (10 under `/projects`, 15 cloned for the purpose) |
| `--check-verification` | `VERIFICATION.md` matches the citations: the declared revisions, and per topic the digest of its citation set | `docs/diagrams/VERIFICATION.md` | Record absent, partial, or without digests: FAIL. Any citation added, removed or renumbered since the record: FAIL | Yes: `diagram-index.yml`. It prints "N citations recorded as verified on <date> against <k> repositories; CI checks that the record matches the citations and does not re-resolve them". It cannot tell whether a cited line says what the diagram claims |
| Scheduled citation resolution (`diagram-fetch-stamped.cjs`) | The same as `--strict-citations`, on a hosted runner | Each cited repository fetchable anonymously over HTTPS at its stamped commits (visionGraph with the optional `ESTATE_READ_TOKEN`) | A repository or stamp it cannot fetch: NOT VERIFIED by name, and the job FAILs. Private repositories (Agentbox, visiontouch-rs, and visionGraph without the token) and stamps never pushed will read NOT VERIFIED | Weekly (Mondays 04:15 UTC) and on dispatch only: `diagram-citations-scheduled.yml`. Never on push or pull request |
| `--render` (Pele render gate) | Every Mermaid block parses and is at most 4500px wide | `docs/diagrams/`, the pinned Pele in `scripts/vendor/pele` | Empty tree: FAIL (was a silent pass, "rendered 0/0") | Yes: `diagram-index.yml` |
| `--drift-report` / `--max-drift` / `--min-measured` | How far each stamp is behind its repository's default branch | The cited repositories with their default branches | The report alone never fails, and says "0 topics measured" when nothing was measured. `--max-drift` FAILs when fewer than `--min-measured` (default 1) topics were measured, and for a topic citing a repository it could not measure (was a silent pass: such a topic read as 0 commits) | No workflow runs it |
| `check-diagram-text.js` | Rendered report SVGs have visible text and their key labels | `presentation/report/diagrams/rendered` | Empty or missing directory: FAIL | Yes: `diagram-render.yml` (pull requests) and `deploy.yml` (push to main) |
| `check-diagram-render-sources.py` | Mermaid render inputs match the current topic bytes | A diagrams tree | Empty or missing: FAIL (exit 1, "diagrams: 0") | No workflow runs it |

## Decision records

| Gate | Guards | Needs present | When absent | CI runs it with its inputs? |
|---|---|---|---|---|
| `adr-index-gen.cjs --check` | ADR frontmatter, and the generated `docs/adr/README.md` | `docs/adr/` | Empty: FAIL (was a silent pass, "ok: 0 ADR(s) valid"). Missing: FAIL (exit 2). An unreadable record: FAIL (uncaught read error, exit 1) | Yes: `adr-index.yml` |
| ADR ledger wrapper (`adr-ledger-check.cjs`) and its allowlist | The ledger passes the estate's canonical checker (sha256-pinned), with a named allowlist of cross-repository errors | `docs/adr/`, `scripts/adr-index-gen.js` at the pinned digest | Empty, missing or unreadable: FAIL. An allowlist entry that matches no error: FAIL | Yes: `adr-index.yml` |
| `adr-ratchet.sh` | The evidence rule. The backlog rule (no new undecided record unless one leaves `proposed`) expired on 2026-10-20 and now only reports | A git range | Not probed for absent input (it reads git history, not a directory) | Yes: `adr-index.yml` |

## Register, pins and estate

| Gate | Guards | Needs present | When absent | CI runs it with its inputs? |
|---|---|---|---|---|
| Register tool (`open-work --check`) | Register rows are well formed, and the views are generated from them | `docs/open-work/register.jsonl`, `seams.json` | Empty register: FAIL (was a silent pass). Missing or unreadable: FAIL | Yes, since 21 December: `harness-fitness-gates.yml` job `open-work`, and inside `open-work.test.sh`. It is now triggered by `docs/open-work/**` and `scripts/open-work/**`; before, an edited register never triggered it |
| Ontomark consumer pins (`check-ontomark-pins.cjs`) | The generated consumer table in `docs/architecture/compatibility-matrix.md` matches each consumer's manifests | The six consumer checkouts | Every consumer is reported CHECKED or NOT CHECKED. None read: FAIL (was a silent pass, `ONTOMARK-PINS-OK`). Some read: PARTIAL, exit 0, or FAIL under `--strict` | **A local check.** CI (`harness-fitness-gates.yml` job `ontomark-pins`) runs only `--clone-public`, non-strict: the remote-default rows of the public consumers, fetched without credentials. visionGraph (private) reads NOT CHECKED there |
| Pele pin (`check-pele-pin.cjs`) | One Pele version, integrity and digest across every surface | The sibling checkouts that carry Pele | SKIP, says so ("4 skipped: not checked out"); FAIL under `--strict` | Only its fixture test (`pele-pin.test.sh`) runs in CI, not the gate |
| Augmentation citations (`check-augmentation-citations.cjs`) | The matrix's augmentation cells cite real lines in the substrates | The substrate checkouts | FAIL (every citation fails) | Only its fixture test runs in CI |
| Drift counter (`drift-counter.mjs`) | Canon figures agree with their substrate sources | The substrate count sources | SKIP, says so (an unavailable axis is printed `UNAVAILABLE`, not enforced); FAIL under `--strict` | Yes, non-strict: `drift-counter.yml` (pull requests) |
| Fixture drift (`check-fixture-drift.sh`) | Copies of VisionClaw's protocol fixtures match the canonical ones | The canonical fixture corpus | Empty canonical directory: FAIL, exit 2 (it used to crash on an unbound variable) | `fixture-drift.yml`: with no canonical corpus the run FAILs unless a waiver reason is given on manual dispatch |
| Harness audit (`harness-audit.sh`) | Pairing coverage and source backing of the harness templates | `docs/engineering/templates/*.json`; substrate checkouts for sources | Empty or missing: FAIL. Unreadable or invalid template: FAIL (was a silent pass, "PASS: 100%" on the rest). Absent substrates: sources counted unverifiable and reported (SKIP, says so); FAIL with `--strict-sources` | Yes, without `--strict-sources`: `harness-fitness-gates.yml`. No substrate is checked out there, so source backing is reported, not enforced |
| Estate census (`estate-doc-audit.py`) | Census of ADR candidates across the estate's checkouts | The estate checkouts | Each declared repository not found is named ABSENT in the output and on the page. None found besides VisionFlow: FAIL (was a silent pass, "repos: 1"). Missing workspace: FAIL (traceback) | No workflow runs it |
| Estate health (`estate-health.mjs check`) | The nightly snapshot is fresh and green | `website/static/data/estate-health.json` | Reports RED or STALE | `estate-health.yml`, nightly, reported in the step summary and never blocking (by design, ADR-2008) |

## Website

| Gate | Guards | Needs present | When absent | CI runs it with its inputs? |
|---|---|---|---|---|
| Link check (`dream-link-check.sh`) | Internal links, assets, anchors and host references in the built site resolve | `website/dist/` | No `dist/`: FAIL (was exit 0, "NO-DIST"). No HTML page: FAIL (was `LINK-INTEGRITY-OK` with nothing checked). An unreadable page: FAIL (was skipped silently) | Yes: `deploy.yml`, after the build, on push to main |
| Build check (`dream-build-check.sh`) | The build produced `index.html` | `website/dist/` | FAIL | Yes: `deploy.yml` |
| Asset manifest (`website-assets.mjs verify`) | Every required asset exists and is non-empty | `website/assets.manifest.json` and the assets | Missing manifest: FAIL | Yes: `deploy.yml` |

## The suites

`bash tests/gates/run-all.sh` runs every regression suite. Each suite drives a deliberate defect through its gate and expects it to go red. CI runs them all in `harness-fitness-gates.yml` (job `gate-suites`). Since 21 December that workflow is triggered by every suite's inputs (`scripts/**`, `docs/open-work/**`, `docs/adr/**`, `docs/diagrams/**`, `tests/fixtures/**`, `.github/workflows/**` and the rest). Before then, a change to a gate's own script or data could reach main without the suite being run.

## Not verified

- No workflow has been run: this branch is not pushed. The workflow files were parsed (by `workflow-paths.test.cjs` and with PyYAML), not executed.
- The scheduled citation job and the CI form of the pins gate were run from this workspace against GitHub. Their results are in the register.
- Unreadable-file cases cannot be tested as root; the suite skips them there and says so.
