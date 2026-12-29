# Diagrams as code

Machine-readable diagrams for the VisionFlow estate. The area directories cover individual repositories; estate topics also cover shared services and supporting repositories. Revision labels declare the source baseline and are not automatic semantic verification. The [2026-09-07 audit](../estate-review/2026-09-07-estate-audit.md) records source findings, working-tree hashes and evidence limits. Prefer sequence diagrams. Keep source coordinates close to the behaviour they describe and use brief topic updates for changes since the pinned revision. This tree lives in the estate canon (VisionFlow) so that cross-repo edges are
first-class; it was moved here from VisionClaw `docs/diagrams` on 2026-09-07 (history there up to 4d1a698e7),
and the sealmap and dream-engine corpora joined it on 2026-11-05 (id maps in each repository's
`docs/diagrams/README.md`).

**Narrative areas.** `sealmap/` and `dream-engine/` came from repositories that wrote their corpora in the
diagrams-as-code skill dialect: "For developers" and "For the business" sections and `**Tension:**` /
`**Debt:**` register paragraphs around each diagram, with `path:line` citations in the prose. The
diagrams-only prose limit does not apply to those areas. Their prose is cite-checked exactly as diagrams are:
each paragraph, list item and table row is one unit, a bare `:N` continues the last path in its own unit,
and a range split across two code spans (`` `P:a`-`b` ``) is one range. `prose-sanitiser/` and `diagram-ir/`, added on
2026-11-21, are written in the same dialect from the start (their repositories have no corpus of their own), so they are
narrative areas too. The [Stratum archive](archive/stratum/) uses the same narrative format. [`estate-today/`](estate-today/), added on
2026-12-21, is a narrative area for a different reason: beside each diagram it carries a table that maps every box and
arrow to a file and a symbol (`repo:path`, never a line number), so a reader can check it without the citation tooling.

All `sources:` / `governing:` paths are relative to the VisionFlow repo root and reach sibling checkouts through
the local layout in [`docs/architecture/repository-map.md`](../architecture/repository-map.md) (`../project`,
`../project/agentbox`, `../solid-pod-rs`, …). Citations inside diagrams stay short (basename or trailing
fragment) and resolve by suffix against the file's own `sources:`.

| Path | Area id | Repository (local path) |
|------|---------|-------------------------|
| [Stratum](https://github.com/DreamLab-AI/stratum/tree/main/docs/diagrams) | `PUB`, `NODE`, `FLOW`, `DEP` | Stratum — operator-run nodes, workspaces, Solid pods and LAN federation (`../stratum`) |
| `visionflow/NN-*.md` | `VF-NN` | VisionFlow — canon, website, estate-health, dream-cycle, governance gates (`.`) |
| `visionclaw/NN-*.md` | `VC-NN` | VisionClaw — Rust server, GPU/wire, knowledge/data, React + Godot clients (`../project`) |
| [`archive/agentbox/`](archive/agentbox/README.md) | `AB-NN` | agentbox — the retired agent runtime: frozen topics kept as history; [Agentbox to Stratum](agentbox-to-stratum.md) says what became of each part (`../project/agentbox`, private) |
| `solid-pod-rs/NN-*.md` | `SP-NN` | solid-pod-rs — Solid/JSS library and server, did:nostr, git pods (`../solid-pod-rs`) |
| `nostr-rust-forum/NN-*.md` | `NF-NN` | nostr-rust-forum — forum kit, Workers, passkey auth, relay, ACS kinds (`../nostr-rust-forum`) |
| `dreamlab-ai-website/NN-*.md` | `DW-NN` | dreamlab-ai-website — DreamLab deployment and operator overlay (`../dreamlab-ai-website`) |
| `vowl-wasm/NN-*.md` | `VW-NN` | vowl-wasm — VOWL notation engine, WASM (`../vowl-wasm`) |
| `knowledgegraph/NN-*.md` | `KG-NN` | knowledgeGraph — published corpus and build pipeline (`../knowledgeGraph`) |
| `visiongraph/NN-*.md` | `VG-NN` | visionGraph — authoring vault and publishing pipeline (`../visionGraph`) |
| `ontomark/NN-*.md` | `OM-NN` | ontomark — the shared Markdown-ontology toolchain: parser, typed model, EL reasoner, compiler/build, assisted ingest, WASM engine (`../ontomark`) |
| `dream-engine/NN-*.md` | `DE-NN` | dream-engine — the extracted permissive judgement and loop crates (MIT OR Apache-2.0). DE-01 to DE-06 are the estate's view: crate DAG, licence fence, published crates and open items. DE-07 to DE-14 are the repository's own corpus, moved here on 2026-11-05 (narrative area): nightly loop, gate verdicts, crate seams, selection policies. The former Agentbox adapter is `AB-23`, now history (`../dream-engine`) |
| `sidestr-rs/NN-*.md` | `SR-NN` | sidestr-rs — Rust sidechain port: reference-oracle ladder, assets and markets, EVM overlay, Hitch channels, reserve attestation (`../sidestr-rs`) |
| `visiontouch-rs/NN-*.md` | `VT-NN` | visiontouch-rs — haptic device study: clean-room method, transport, SDK and force guard, calibration (`../visiontouch-rs`, private) |
| `sealmap/NN-*.md` | `SM-NN` | sealmap — code maps and review evidence for diagrams-as-code corpora: symbol model, extraction, Mermaid writers, corpus and seals, delivery, dense projection. Moved here from the repository on 2026-11-05 (narrative area) (`../sealmap`) |
| `prose-sanitiser/NN-*.md` | `PS-NN` | prose-sanitiser — de-slop and provenance-strip toolkit: scan pipeline and exit-code contract, website audit and SSRF filter, server with auth and Host checks, script and model directory resolution. Narrative area, written for the corpus on 2026-11-21 (`../prose-sanitiser`) |
| `diagram-ir/NN-*.md` | `DI-NN` | diagram-ir — the diagram intermediate representation: IR and input parsers with the draw.io caps, rendering, template resolution. Narrative area, written for the corpus on 2026-11-21 (`../diagram-ir`) |
| `codescape/NN-*.md` | `CS-NN` | Codescape — code-graph 3D view: crates and licence split, ingest → model → layout, server and presence, deploy contract. VisionClaw's view of it is `VC-39`, `VC-42`, `VC-43` (`../codescape`) |
| `visioncraft/NN-*.md` | `VK-NN` | VisionCraft — expectation-driven development method and skill: contracts, method lifecycle, evidence adapters, CI and release, browser-WASM default and its former Agentbox consumption (`../visioncraft`) |
| `loom/NN-*.md` | `LM-NN` | Ontology Loom — the model-swap façade: workspace and ports, boot and routes, retrieval gate and MCP plane, chat serving and Jev, generation promote/reload/fallback, deploy and CI, evaluators, the paper harness and research data. The consumer view is `ES-06`, with `AB-24` as history (`../loom`) |
| `ontomark-obsidian/NN-*.md` | `OO-NN` | ontomark-obsidian — the Obsidian plugin hosting the ontomark engine: module map and lifecycle, commands and views, settings, engine bridge, network boundary and Jev, build/CI/release. The engine-side view is `OM-09` (`../ontomark-obsidian`) |
| `vitrine-object-sidecar/NN-*.md` | `VO-NN` | vitrine-object-sidecar — object-level 3D reconstruction sidecar for UOS Vitrine: file contract, CLI driver, identify/rectify, carve, seed and generation, emplace/texture/compose, lineage, tests and closeout evidence (`../vitrine-object-sidecar`) |
| `thg-world-record-attempt/NN-*.md` | `TH-NN` | THG-world-record-attempt — the February 2026 Topshop campaign scripts (Gemini image, local FLUX.2 through ComfyUI, Veo branded films) and the March 2026 VFX tracking package (Hunyuan3D, GeoTracker, Blender MCP); repository anatomy and the claims checked against code (`../THG-world-record-attempt`) |
| `wasmvowl/NN-*.md` | `WV-NN` | WasmVOWL — the standalone ontology explorer demo: modern React/R3F runtime, ontology input and the vowl-wasm engine boundary, build/test/CI, legacy WebVOWL. The engine itself is `vowl-wasm` (`VW-NN`) (`../WasmVOWL`) |
| `estate-today/NN-*.md` | `ET-NN` | the estate as the code stands today, one concern per topic: the golden thread, the life of a decision, forum governance, the NIP-98 replay guard, publishing the corpus, identity, the Stratum topology, pins and release order, shared test corpora. Start with the [reader's map](../readers-map.md); `verified_commit` is a `{repo: sha}` map |
| `estate/NN-*.md` | `ES-NN` | cross-repo and infrastructure interfaces; `verified_commit` is a `{repo: sha}` map |
| `COVERAGE.md` | | generated inverted indexes: diagram → file, ADR → files, governing doc → files, source path → files |
| `REGISTER-prose-sanitiser.md`, `REGISTER-diagram-ir.md` | | register markers (`**Tension:**`, `**Debt:**`, `**Drift:**`, `**Open:**`, `**Invariant:**`) collected from each new narrative area by the diagrams-as-code skill's collector, as `REGISTER-visionclaw.md` is for VisionClaw (which marks an entry from a frozen panel and names its successor); this tree's own generator collects none. Regenerate by running that collector over the area directory alone |
| `hero/` | | marketing hero images and their Mermaid → Nano Banana pipeline; not part of the coverage tree |
| `rendered/` | | Pele SVG output (`--render`), gitignored, regenerable |
| `<area>/DECISIONS-TIMELINE.md` | | hand-written decision history a narrative area brought with it; not a topic file |

The pre-2026-09-05 technical diagrams and narrative docs are history only, kept in VisionClaw at
[`docs/archive/diagrams/2026-09-pre-overhaul/`](https://github.com/DreamLab-AI/VisionClaw/tree/main/docs/archive/diagrams/2026-09-pre-overhaul).

## File contract

````
---
id: VC-03                      # <AREA>-<NN>, unique
title: REST request lifecycle
area: visionclaw               # = the directory name (see the table above)
governing: [../project/docs/IDENTITY-authority-chain.md]
adrs: [ADR-2009, ADR-2011]
sources: [../project/src/main.rs, ../project/src/middleware/rbac_gate.rs]   # relative to VisionFlow root, must exist
verified_commit: b00c28a0d     # one sha, or {visionclaw: …, agentbox: …} for a topic whose sources span repos
aliases:                       # optional: old panel ID → the panel that now holds it (see Repair convention)
  VC-02.17: VC-03.4
---
## VC-03.1 GET /api/graph/data — read path
```mermaid
sequenceDiagram
    autonumber
    participant RG as RbacGate<br/>src/middleware/rbac_gate.rs:122
    ...
```
````

Citations resolve by exact match first, then by `/`-suffix against `sources:`; a bare basename that matches
more than one entry is an `ambiguous` warning — qualify it (`handlers/graph/mod.rs:40`). A repo-root file that
shares a basename with a deeper one (`README.md`) is cited by its exact `sources:` path. A citation whose file
is not in `sources:` is an `unresolvable` warning: it was never checked. Never use `...` inside a path.

A bare `:NNN` (no path) is a continuation and is checked too: it means the last path cited earlier on the same
line/label; in a sequence message `X->>Y: … (:NNN)` or `Note over X: … :NNN`, the file bound to participant X
(`participant X as Label<br/>path:NN`); otherwise the most recent path earlier in the diagram. A bare ref with
no path anywhere before it is a warning, and so is a bare ref on a message whose participant is declared
without a path (it would otherwise bind to the wrong file and pass). Comma lists `:987,1053` check every number.
Ports are never written as bare `:NNN` — write `port 8084`.
`--cite-check` reads each cited file at the topic's declared `verified_commit` (`git show <sha>:<path>` in the
owning repo; the `{repo: sha}` map form by key), so a stamp means "true at that sha" and a sibling checkout's
uncommitted edits cannot flag a correct anchor; it falls back to the working tree only when the sha is unknown.

Every mermaid block sits under an `## <file-id>.<n> <title>` heading; ids are unique tree-wide; at most
three prose lines per diagram. Notes use the prefixes `INVARIANT:`, `DIVERGENCE:` (governing-doc open
item), `DOC-DRIFT:` (doc says X, code does Y), `EXTERNAL:` (asserted by this repo about another repo),
`see XX-NN.n` (cross-reference). `RESOLVED:` is retired for new work: a closed item gets a successor panel, not an in-place
marker (see Repair convention).

## Reading the active index

The [28 December audit](../estate-review/2026-12-28-diagram-audit.md) separates verified citations,
unchanged text that moved, and edited or removed source ranges. Where a dated update differs from a pinned diagram, follow the update for current behaviour. The comparison links show changes since the diagram’s source revision.

Stratum maintains its [current diagrams](https://github.com/DreamLab-AI/stratum/tree/main/docs/diagrams) alongside the code. Each [archived topic](archive/stratum/) names its successor.

Agentbox is fully retired. The [archive](archive/agentbox/README.md) preserves its diagrams and the
[successor table](agentbox-to-stratum.md) records which functions moved. Six superseded estate topics
remain under [archive/estate](archive/estate/). Old panel IDs resolve directly to current successors
through the alias maps. Historical archive headings can explain a reference but cannot satisfy a live alias.

Keep one panel per distinct decision, sequence or state model. When a denser successor covers the same
question, retain the evidence it needs, redirect the old ID and remove the duplicate from active coverage.
Check the code behind changed ranges in [DRIFT.md](DRIFT.md) before updating a revision stamp.

## Tooling

```bash
node scripts/diagram-index-gen.cjs docs/diagrams --check              # frontmatter, ids, paths, prose limit
node scripts/diagram-index-gen.cjs docs/diagrams --check --render     # + render every block with Pele → rendered/ (fails >4500px)
node scripts/diagram-index-gen.cjs docs/diagrams --check --cite-check # + resolve every path:line citation
node scripts/diagram-index-gen.cjs docs/diagrams --check --strict-citations   # the gate: refuse anything unverified
node scripts/diagram-index-gen.cjs docs/diagrams                      # regenerate the index below + COVERAGE.md
node scripts/diagram-index-gen.cjs docs/diagrams --check --report out.json   # + JSON report: size warnings, aliases, frozen panels, ratchet
node scripts/diagram-index-gen.cjs docs/diagrams --check --update-resolved-baseline   # prune resolved-ratchet.json (never adds)
node scripts/diagram-index-gen.cjs docs/diagrams --check --drift-report --drift-json drift.json   # how far each stamp is behind the code → DRIFT.md
node scripts/diagram-register-gen.cjs [--check]                      # regenerate REGISTER-visionclaw.md from visionclaw/*.md markers (--check: fail if stale)
```

### Repair convention

When the code changes, draw the current behaviour and check it against its source revision.
If the successor covers the old panel, move the old ID into its alias map. Keep a frozen panel only
when readers still need its historical evidence alongside the current flow. Move retired Agentbox
material to the archive. Check incoming links and the generated registers after consolidation.
The `RESOLVED` ratchet below still applies.

- **Freeze.** The old panel keeps its heading and body. Add one line directly under the heading (first non-blank
  line, exact text, sha 7 to 12 lowercase hex):

  ```
  > **Superseded** by VC-03.4 at b00c28a.
  ```

  The target must be an existing panel ID or a resolvable alias. A frozen panel may not itself contain `RESOLVED`.
  The banner is not counted in the three-prose-lines-per-diagram cap.
- **Frozen citations.** `at` is the successor's revision. Once the topic is re-stamped, the frozen panel's
  `path:line` anchors no longer hold at `verified_commit`, so a frozen panel should also record the revision it
  was verified at:

  ```
  > **Superseded** by AB-16.15 at 3f66d51 (frozen at 59b1aca).
  ```

  `--cite-check` and `--strict-citations` then read that panel's citations at `59b1aca`, in the topic's own
  repository (other repositories in a `{repo: sha}` map keep the topic's sha), so the panel stays verifiable. Without
  `(frozen at ...)` the panel is checked at the topic's `verified_commit`, like any other. Never edit a frozen
  panel's anchors to chase a newer revision; add `(frozen at ...)` instead.
- **Ratchet.** Any panel containing the word `RESOLVED` (case-sensitive: heading, prose, node labels, Notes) fails
  the gate unless it is listed in [`resolved-ratchet.json`](resolved-ratchet.json), generated from the corpus as it
  stood when the convention began. The list may only shrink: an entry whose panel is gone, frozen or no longer
  contains `RESOLVED` fails as stale, so prune it with `--update-resolved-baseline` (which can remove entries but
  never add one). Do not add to it by hand; write a successor.
- **Splitting a large topic.** Move panels to the new topic and map each old ID in the new topic's frontmatter:

  ```
  aliases:
    AB-02.17: AB-44.3
  ```

  (inline `aliases: {AB-02.17: AB-44.3}` also parses). The generator fails if the target does not exist, if the old
  ID is still a live panel, if an alias chains (point it straight at the live panel) or loops, or if two topics
  alias the same old ID. Aliases are followed by banners, `see XX-NN.n` references, panel links
  (`file.md#anchor`), the registers and the review ledger. An unresolvable `see` reference or panel link fails;
  an unresolvable bare mention only warns.
- **Size.** A topic over 600 lines or 15 panels draws a warning (console and `--report`), never a failure.
- **Indexes.** `COVERAGE.md` and the README index mark each frozen panel with a link to its successor and list
  every alias, so an old link can be followed.

### Where the citation gate runs

**What a green CI run means.** [VERIFICATION.md](VERIFICATION.md) opens with one sentence of the form
"N citations recorded as verified on <date> against <k> repositories; CI checks that the record matches the
citations and does not re-resolve them", and the CI gate prints the same sentence. Read it literally. No
per-push or pull-request job resolves a citation: the resolution is a local run, and CI checks that its record
still describes the citations the topics make.

`--strict-citations` is a **local** gate, run before pushing. It resolves every citation with
`git show <sha>:<path>` against the revision its topic declares, refuses anything it could not verify, and
writes [VERIFICATION.md](VERIFICATION.md) recording what it actually resolved: the counts, the repositories
it reached, the date, and per topic file a sha256 of its citation set (every `<panel> <repo>@<sha>:<path>:<lines>`
it makes) and of the cited lines it read. A run that cannot reach every cited repository fails (each citation
into an absent repository counts as unresolvable) and does not rewrite the record.

The `sources:` and `governing:` existence check follows the same rule. A path missing from the working
tree is checked with `git cat-file -e <sha>:<path>` in the repository that owns it, at the sha the topic
declares, and counts as present when it is there — a sibling checkout that is behind, or that has moved
on past a file an older topic legitimately cites, is not evidence the file does not exist. The run prints
`N source(s) exist at the declared revision but not in the working tree` per topic, so the fallback is
never silent, and a path that exists at **neither** is still an error.

Resolution needs every cited repository checked out at its stamped commits: 25 besides VisionFlow at the
last full run, some of them private and some stamps never pushed. A per-push runner has none of them, so a
runner-side strict gate would be red from its first run, and the only way to green it would be a second,
weaker definition of "verified" that only CI uses.

So the per-push gate (`.github/workflows/diagram-index.yml`, `--check-verification`) checks the **record**,
from the topics alone and with no other repository: it recomputes the declared revisions and every topic's
citation-set digest and refuses `VERIFICATION.md` if either differs from what is recorded, or if the record is
partial or predates the digests. A topic re-stamped, or a citation added, removed or renumbered, without a new
local run cannot reach main. What it cannot know is whether the cited lines say what the diagrams claim; that
is known only from the local run, on the date the record gives.

The full resolution also runs **on a schedule** (`.github/workflows/diagram-citations-scheduled.yml`, weekly
and on request, never per push): `scripts/diagram-fetch-stamped.cjs` clones each cited repository blobless over
HTTPS without credentials (visionGraph with the optional `ESTATE_READ_TOKEN`), fetches only the cited files at
the stamped commits, and runs `--cite-check` against those clones alone. Every repository it cannot fetch, and
every stamp missing from a remote, is reported NOT VERIFIED by name, and the job is then red; it never writes
`VERIFICATION.md`. Its repository list is [`scripts/diagram-repositories.json`](../../scripts/diagram-repositories.json).

### How far each stamp is behind: DRIFT.md

Use complete Git histories for commit counts. With `--drift-json`, each repository row lists
`changedRanges` for review and `relocations` with old and new coordinates for unchanged text.
Check the enclosing code before re-stamping a topic. Changes outside the cited lines can alter
control flow. A failed diff is unmeasured and fails a measurement budget.

A green citation run proves each citation held at its stamp, not that the code still looks like that.
[DRIFT.md](DRIFT.md) is the other half of the verification record: for every topic not marked `frozen:`,
and each repository it cites, the commits on that repository's default branch since the stamp that touch
a file in the topic's `sources:` (commits elsewhere do not count), how many cited line ranges have since
changed, and how many are unchanged but have moved to other line numbers, one table per area, worst
first. `--drift-report` writes it (and `--drift-json <file>` the same as JSON); it never fails a run.
A topic that is only partly about a retired repository (Agentbox panels in a topic that is otherwise about
VisionClaw, the forum or the website), or that cites a repository only from panels already frozen, freezes that
part rather than the whole topic: it lists the repository in
`frozen_repositories: [agentbox]` with a dated `frozen_repositories_note: "YYYY-MM-DD. …"` in the corpus's
`frozen:` wording. What the topic says of that repository stays a record at its stamp; the drift report shows its
row as `frozen-part` and does not measure it, and the rest of the topic is measured as before. The generator
refuses a part with no dated note, a key no entry in `sources:` is in, or a part on a topic that is frozen whole.
`--max-drift <n>` fails when a topic has more than n such commits, for a later gate. It also fails when
nothing was measured (fewer topics than `--min-measured <n>`, default 1), and when a topic cites a repository
that could not be measured (absent, no default branch, stamp missing, a failed count): such a row reads 0 in
the table, and a 0 that is not a count is not within budget. The report says "0 topics measured" when that is
the case. No workflow runs `--max-drift` yet. `--drift-ref key=ref`
measures one repository against a named ref, which is how a stamp is shown to resolve identically at
another commit before it is moved there.

### The citation allowlist

The [citation allowlist](citation-allowlist.json) is empty. For generated artefacts such as local TeX logs,
cite tracked build inputs and ignore rules. Limit the claim to what the repository can establish.
Strict mode prints any explicit exceptions separately as `allowlisted (unverifiable)`.

An entry waives the revision requirement for exactly the citation it names (topic, diagram, path, line); the
line checks still run against it. An entry that stops matching anything is stale and **fails** the run, which
is what stops the file rotting into a blanket waiver. Adding one is a reviewable act: the reason must say why
the citation can never be verified, not why verifying it is inconvenient.

`--cite-check` resolves each `path:line` inside a diagram against the file's own `sources:` list, asserts the
file is long enough, warns when the anchor line is blank or a lone closing brace, and — for a participant
labelled with a function name — warns when the cited line falls outside that function's body. On its own it
**warns, never fails**; under `--strict-citations` every one of those warnings is a refusal. Unresolved and
ambiguous citations warn the same way. The generated ADR index qualifies numbers by repository; `estate-unresolved` means ownership still needs resolution.

### Aligning revisions

Use the [estate audit skill](../../.agents/skills/visionflow-diagram-audit/SKILL.md) for the review sequence.
Add `--reject-deleted-sources` to a drift run to fail on a removed source, including one listed only
in frontmatter. Unmeasured repositories also fail this check. Archived and explicitly frozen history
remain outside the live comparison.

With a fresh `--drift-json` export, `python3 scripts/diagram-restamp.py REPORT` prints a proposed
patch. It checks every cited range for that topic and repository against the destination bytes.
`--locations` instead emits one CSV row per measured occurrence, with a destination only when the
bytes match. `--coverage` inventories source groups and counts declared files for gap analysis.

Read the enclosing symbol and its callers before accepting a patch. A move can preserve an existing
citation error. Check extensionless paths, governance links and unreferenced source changes separately.
For changed code, update the decision or outcome inside the diagram before advancing the stamp.

`--check --cite-check` passing is not sufficient: `--render` catches grammar defects the checker cannot see, so
re-render after EVERY edit, including a one-line note. Traps measured on 2026-09-07 across ~1,300 diagrams (each
cost a lane a render cycle):

| Breaks | Where | Do instead |
|---|---|---|
| bare `;` (and HTML entities such as `&lt;`, which contain one) | sequenceDiagram message text and `Note over X:` | plain prose, commas, `<br/>`; quoted flowchart labels and `note … end note` blocks are safe |
| `::` or a quote (`Foo::bar`) | stateDiagram-v2 transition labels | `Foo.bar` |
| `{ }` in a member line (`Replayed { ttl }`) | classDiagram | drop the braces |
| escaped `\"` | flowchart node labels | reword |
| `&&`, `|`, `>` | sequence messages | prose |
| `call` as a classDef name | flowchart | another name |
| `mindmap`, `timeline` | anywhere | rejected by the generator as low-density kinds; use flowchart |
| a wide `erDiagram`, an `LR` subgraph of many unconnected nodes, an unwrapped `note for` | render > 4500 px | `flowchart TB` with subgraphs, wrap notes at ~55 chars with `<br/>`, flip `TD`↔`LR` |

For a visual check, open an SVG from `rendered/` in a browser. Hero images regenerate with `hero/src/batch-generate.sh` (Nano Banana Pro, `GOOGLE_API_KEY`).

## Diagram index

<!-- BEGIN GENERATED DIAGRAM INDEX -->
_309 topic files, 1670 diagrams. Regenerate with_ `node scripts/diagram-index-gen.cjs docs/diagrams`.

### visionflow

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| VF-01 | [Repo composition and the canon — document taxonomy, ADR lifecycle, index gate](visionflow/01-repo-composition-and-canon.md) | 8 | flowchart, stateDiagram-v2 | [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md), [README.md](../../docs/README.md), [repository-map.md](../../docs/architecture/repository-map.md) | ADR-2001, ADR-2002, ADR-2005, ADR-2006, ADR-2007, ADR-2010, ADR-2011, ADR-2012, ADR-2013, ADR-2018, ADR-2019, ADR-2020, ADR-2021, ADR-2026 |
| VF-02 | [Website build and deploy — copy-only build, asset inventory, gated Pages publication](visionflow/02-website-build-and-deploy.md) | 8 | sequenceDiagram, flowchart, erDiagram, stateDiagram-v2 | [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md), [site-verification.md](../../docs/site-verification.md), [PRD-website.md](../../docs/PRD-website.md) | ADR-2002, ADR-2003, ADR-2004, ADR-2005 |
| VF-03 | [Estate health — nightly CI collection, offline check, and the snapshot the site renders](visionflow/03-estate-health.md) | 8 | sequenceDiagram, flowchart, stateDiagram-v2 | [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md), [repository-map.md](../../docs/architecture/repository-map.md) | ADR-2006, ADR-2008 |
| VF-04 | [Dream-cycle integration — rotation slots, evaluator contracts, ledger and the human gate](visionflow/04-dream-cycle-integration.md) | 7 | flowchart, stateDiagram-v2, sequenceDiagram | [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md), [README.md](../../docs/adr/README.md) | ADR-2008, ADR-2009 |
| VF-05 | [Governance gates — every CI gate, what it reads, its pass/fail rule and whether it blocks](visionflow/05-governance-gates.md) | 4 | sequenceDiagram, flowchart | [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md), [compatibility-matrix.md](../../docs/architecture/compatibility-matrix.md) | ADR-2005, ADR-2006, ADR-2010, ADR-2011 |
| VF-06 | [Diagram tooling — the report render gate and this tree's own generator, both rendering with Pele](visionflow/06-diagram-tooling.md) | 13 | sequenceDiagram, flowchart | [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md) | ADR-2004, ADR-2020 |
| VF-07 | [Pitch, presentation and report pipelines — release manifests, Wardley exports, LaTeX and the content that has no pipeline](visionflow/07-pitch-presentation-reports.md) | 11 | flowchart, sequenceDiagram, classDiagram | [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md), [compatibility-matrix.md](../../docs/architecture/compatibility-matrix.md) | ADR-2006 |
| VF-08 | [Compatibility matrix and dependency direction across the estate](visionflow/08-compatibility-and-dependency-direction.md) | 6 | flowchart, sequenceDiagram | [compatibility-matrix.md](../../docs/architecture/compatibility-matrix.md), [repository-map.md](../../docs/architecture/repository-map.md), [BASELINE-visionflow.md](../../docs/BASELINE-visionflow.md) | ADR-2006, ADR-2007 |

### visionclaw

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| VC-01 | [Server boot, AppState construction and the full route table](visionclaw/01-boot-and-app-state.md) | 9 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2004, ADR-2005, ADR-2007, ADR-2008, ADR-2026, ADR-2037, ADR-2038, ADR-2045, ADR-2053, ADR-2091, ADR-2142, ADR-2148, ADR-2170, ADR-2103, ADR-2204 |
| VC-02 | [Graph messages, position delivery and peer actor surfaces](visionclaw/02-actor-supervision.md) | 4 | classDiagram, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2005, ADR-2007, ADR-2045, ADR-2141, ADR-2142 |
| VC-03 | [Request lifecycle, identity and the RBAC lattice](visionclaw/03-request-lifecycle-and-rbac.md) | 12 | sequenceDiagram, flowchart | [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/IDENTITY-authority-chain.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/SECURITY-profiles.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2002, ADR-2003, ADR-2009, ADR-2010, ADR-2011, ADR-2012, ADR-2013, ADR-2026, ADR-2039, ADR-2043, ADR-2044, ADR-2141, ADR-2205 |
| VC-04 | [Handler internals — graph, state, and domain route families](visionclaw/04-handlers-graph-and-state.md) | 9 | sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md) | ADR-2003, ADR-2005, ADR-2007, ADR-2011, ADR-2111, ADR-2140, ADR-2184, ADR-2205 |
| VC-05 | [Governance and identity handler families](visionclaw/05-handlers-governance-and-identity.md) | 10 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md), [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/IDENTITY-authority-chain.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/SECURITY-profiles.md) | ADR-2006, ADR-2010, ADR-2011, ADR-2013, ADR-2016, ADR-2020, ADR-2058, ADR-2067, ADR-2075, ADR-2090, ADR-2091, ADR-2093, ADR-2094, ADR-2116, ADR-2205 |
| VC-06 | [Settings round trip — REST, actors, SQLite adapter and generated client types](visionclaw/06-settings-round-trip.md) | 9 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md) | ADR-2005, ADR-2011, ADR-2041, ADR-2046, ADR-2047, ADR-2080, ADR-2115, ADR-2140 |
| VC-07 | [Hexagonal ports, adapters, the CQRS application layer and the crate split](visionclaw/07-hexagonal-ports-and-crates.md) | 5 | sequenceDiagram, classDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2004, ADR-2005, ADR-2016 |
| VC-08 | [Observability, liveness canaries, health composition and the dev/production build loop](visionclaw/08-observability-health-and-dev-loop.md) | 8 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/SECURITY-profiles.md) | ADR-2008, ADR-2026, ADR-2037, ADR-2038, ADR-2049, ADR-2093 |
| VC-09 | [Configuration loading, boot-time profile assertion and the environment-flag register](visionclaw/09-config-and-env-flags.md) | 13 | sequenceDiagram, flowchart, classDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/SECURITY-profiles.md) | ADR-2012, ADR-2026, ADR-2037, ADR-2038, ADR-2039, ADR-2041, ADR-2043, ADR-2046, ADR-2094, ADR-2114, ADR-2115, ADR-2119, ADR-2170, ADR-2189 |
| VC-10 | [GPU supervision and context bus](visionclaw/10-gpu-supervision-and-context-bus.md) | 8 | flowchart, sequenceDiagram, stateDiagram-v2 | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md), [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/GPU-wire-abi.md) | ADR-2007, ADR-2053, ADR-2054, ADR-2140 |
| VC-11 | [Physics step and force channels](visionclaw/11-physics-step-and-force-channels.md) | 9 | sequenceDiagram, flowchart, classDiagram, stateDiagram-v2 | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/GPU-wire-abi.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/BASELINE-architecture.md) | ADR-2007, ADR-2028, ADR-2029, ADR-2055, ADR-2060, ADR-2135, ADR-2140, ADR-2141, ADR-2181 |
| VC-12 | [SimParams ABI, GPU buffers and PTX](visionclaw/12-simparams-abi-and-ptx.md) | 7 | classDiagram, sequenceDiagram, flowchart | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/GPU-wire-abi.md) | ADR-2028, ADR-2030, ADR-2054, ADR-2055, ADR-2056, ADR-2140 |
| VC-13 | [Position broadcast pipeline and WebSocket](visionclaw/13-broadcast-pipeline-and-websocket.md) | 6 | sequenceDiagram, flowchart | [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/PROTOCOL-registry.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2003, ADR-2018, ADR-2009, ADR-2002, ADR-2139, ADR-2141, ADR-2183 |
| VC-14 | [Wire frames and tag registry](visionclaw/14-wire-frames-and-tag-registry.md) | 9 | classDiagram, flowchart, sequenceDiagram | [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/PROTOCOL-registry.md), [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/GPU-wire-abi.md) | ADR-2018, ADR-2019, ADR-2020, ADR-2024, ADR-2057, ADR-2060, ADR-2139, ADR-2141 |
| VC-15 | [GPU analytics kernels and pathfinding](visionclaw/15-gpu-analytics.md) | 10 | sequenceDiagram, classDiagram, flowchart | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/GPU-wire-abi.md) | ADR-2007, ADR-2053, ADR-2054, ADR-2061, ADR-2003, ADR-2184 |
| VC-16 | [Interaction — drag, pin, layout, constraints and agent beams](visionclaw/16-interaction-drag-pin-layout.md) | 6 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md), [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/PROTOCOL-registry.md) | ADR-2020, ADR-2029, ADR-2035, ADR-2055, ADR-2141, ADR-2003 |
| VC-17 | [XR presence crate and co-presence](visionclaw/17-xr-presence-crate.md) | 3 | sequenceDiagram, flowchart | [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/PROTOCOL-registry.md), [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/XR-client.md) | ADR-2019, ADR-2020, ADR-2237, ADR-2260, ADR-2264 |
| VC-18 | [Analytics support handlers and the analytics WebSocket](visionclaw/18-analytics-support-handlers.md) | 9 | flowchart, sequenceDiagram, classDiagram | [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/PROTOCOL-registry.md), [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/GPU-wire-abi.md) | ADR-2007, ADR-2009, ADR-2059, ADR-2138, ADR-2140 |
| VC-19 | [Visibility, projection and checks after a graph change](visionclaw/19-visibility-gate-and-metadata-scrub.md) | 5 | flowchart |  | ADR-2003, ADR-2012, ADR-2184 |
| VC-20 | [Ontology pipeline - OWL extraction, Oxigraph, Whelk reasoning, governed mutation](visionclaw/20-ontology-pipeline-oxigraph-whelk.md) | 11 | sequenceDiagram, erDiagram, classDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/SECURITY-profiles.md) | ADR-2004, ADR-2071, ADR-2064, ADR-2066, ADR-2068, ADR-2114, ADR-2116, ADR-2125, ADR-2147, ADR-OM-009 |
| VC-21 | [Corpus ingest (CorpusSource port, ADR-2114) and the frontmatter inclusion gate](visionclaw/21-corpus-ingest-and-vault.md) | 6 | sequenceDiagram, flowchart | [VAULT-corpus-format.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/VAULT-corpus-format.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2014, ADR-2040, ADR-2070, ADR-2112, ADR-2113, ADR-2114, ADR-2184, ADR-2185, ADR-2221 |
| VC-22 | [Data authority, provenance and erasure](visionclaw/22-data-authority-provenance-erasure.md) | 7 | flowchart, sequenceDiagram | [DATA-authority-erasure.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/DATA-authority-erasure.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md) | ADR-2004, ADR-2015, ADR-2016, ADR-2017, ADR-2069, ADR-2070, ADR-2219 |
| VC-23 | [Identifier taxonomy — typed URN, did:nostr, sha256-12, federation crossing, wire node-id](visionclaw/23-identifiers-urn-did-sha12.md) | 9 | classDiagram, sequenceDiagram, flowchart | [IDENTIFIER-taxonomy.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/IDENTIFIER-taxonomy.md) | ADR-2021, ADR-2022, ADR-2023, ADR-2024, ADR-2025, ADR-2070, ADR-2072 |
| VC-24 | [ACSP — governed decision/elevation pipeline](visionclaw/24-acsp-decision-elevation.md) | 3 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2006, ADR-2093, ADR-2101, ADR-2110, ADR-2148 |
| VC-25 | [Insight loop, KPI, NLQ and semantic classification](visionclaw/25-insight-kpi-nlq-semantics.md) | 8 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md) | ADR-2014, ADR-2040, ADR-2004, ADR-2063, ADR-2065 |
| VC-26 | [Solid Pod integration — embedded pod, proxy, client stack](visionclaw/26-solid-pod-and-jss.md) | 11 | flowchart, sequenceDiagram | [DATA-authority-erasure.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/DATA-authority-erasure.md), [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/IDENTITY-authority-chain.md) | ADR-2067, ADR-2068, ADR-2070, ADR-2098, ADR-2106 |
| VC-27 | [Agent estate integration — MCP relay, discovery, monitoring, ingest](visionclaw/27-agent-integration-mcp-relay.md) | 5 | sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md), [IDENTIFIER-taxonomy.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/IDENTIFIER-taxonomy.md) | ADR-2025, ADR-2058, ADR-2090, ADR-2091, ADR-2094, ADR-2142 |
| VC-28 | [External services — outbound integrations](visionclaw/28-external-services.md) | 5 | sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2066, ADR-2115, ADR-2148 |
| VC-30 | [Browser startup, account lifetime, graph delivery and settings writes](visionclaw/30-client-boot-and-state.md) | 6 | flowchart |  | ADR-2074, ADR-2100, ADR-2192 |
| VC-31 | [R3F/Three.js graph render pipeline, overview layer and WASM scene effects](visionclaw/31-client-graph-render-pipeline.md) | 9 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/BASELINE-architecture.md) | ADR-2135, ADR-2142, ADR-2179, ADR-2181, ADR-2182, ADR-2183, ADR-2184, ADR-2186, ADR-2189 |
| VC-32 | [Browser graph socket, topology recovery and acknowledged positions](visionclaw/32-client-websocket-and-binary.md) | 9 | flowchart |  | ADR-2141, ADR-2142, ADR-2100 |
| VC-33 | [Browser-client identity — NIP-07, NIP-98, RBAC gating](visionclaw/33-client-auth-and-identity.md) | 6 | sequenceDiagram, classDiagram | [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/IDENTITY-authority-chain.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/SECURITY-profiles.md) | ADR-2002, ADR-2009, ADR-2011, ADR-2012, ADR-2074, ADR-2075 |
| VC-34 | [Client feature directories — API and WebSocket surface](visionclaw/34-client-features.md) | 13 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md) | ADR-2041, ADR-2115, ADR-2006, ADR-2074, ADR-2077, ADR-2142, ADR-2189 |
| VC-35 | [Speech socket, recognition, listener isolation and confirmed tasks](visionclaw/35-voice-end-to-end.md) | 6 | flowchart, sequenceDiagram | [ADR-2238-retired-code-is-deleted-and-indexed-by-commit.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/adr/ADR-2238-retired-code-is-deleted-and-indexed-by-commit.md) | ADR-2075, ADR-2238, ADR-2247 |
| VC-36 | [Godot + gdext OpenXR immersive client](visionclaw/36-godot-xr-client.md) | 8 | sequenceDiagram, flowchart, stateDiagram-v2, classDiagram | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/XR-client.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2032, ADR-2033, ADR-2034, ADR-2035, ADR-2036, ADR-2039, ADR-2076, ADR-2079, ADR-2107, ADR-2108, ADR-2109, ADR-2133, ADR-2134, ADR-2135, ADR-2141, ADR-2142, ADR-2143, ADR-2186, ADR-2188, ADR-2189 |
| VC-37 | [Browser XR surface and desktop spatial input](visionclaw/37-browser-xr-and-desktop-input.md) | 6 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md), [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/XR-client.md) | ADR-2032, ADR-2081, ADR-2169, ADR-2180, ADR-2189 |
| VC-38 | [XR memory cloud internals - snapshot, route, query, beat and semantic encoding](visionclaw/38-xr-memory-cloud-internals.md) | 13 | flowchart, sequenceDiagram, classDiagram | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/XR-client.md) | ADR-2107, ADR-2133, ADR-2134, ADR-2135, ADR-2136 |
| VC-39 | [Codescape - the separate code-graph section, its crates, wire reuse, voice and proxy trust](visionclaw/39-codescape.md) | 8 | flowchart, sequenceDiagram, classDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md), [BASELINE-codescape.md](https://github.com/DreamLab-AI/codescape/blob/a9c407af4fc556b8b054be8858601ed3bdf37ff7/docs/BASELINE-codescape.md), [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/PROTOCOL-registry.md) | ADR-2143, ADR-2018, ADR-2019, ADR-2024, ADR-2141, ADR-2148, ADR-0001 |
| VC-40 | [XR backend capability table, per-volume request gate, the retired exclusive switch and the Codescape palette (ADR-2143 A6, ADR-2159)](visionclaw/40-xr-two-backends-capability-gating.md) | 3 | flowchart | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/XR-client.md), [ADR-2143-codescape-section-separate-workspace-and-port.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md), [ADR-2159-the-xr-client-holds-one-backend-connection-per-content-source.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2159-the-xr-client-holds-one-backend-connection-per-content-source.md) | ADR-2143, ADR-2159, ADR-2172, ADR-2134, ADR-2108, ADR-2189 |
| VC-41 | [Proposal construction — levels, consequence identity and grouped consumers](visionclaw/41-proposal-construction-and-consumer-scope.md) | 4 | flowchart | [VAULT-corpus-format.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/VAULT-corpus-format.md), [ADR-2116-ontology-proposals-are-forum-action-requests-not-prs.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2116-ontology-proposals-are-forum-action-requests-not-prs.md), [ADR-2147-inferences-carry-a-re-checkable-certificate-and-proposals-carry-a-consequence-delta.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2147-inferences-carry-a-re-checkable-certificate-and-proposals-carry-a-consequence-delta.md) | ADR-2116, ADR-2147 |
| VC-42 | [Codescape command policy and retained runtime artefacts](visionclaw/42-codescape-command-policy-and-runtime-artefacts.md) | 4 | flowchart | [BASELINE-codescape.md](https://github.com/DreamLab-AI/codescape/blob/a9c407af4fc556b8b054be8858601ed3bdf37ff7/docs/BASELINE-codescape.md), [ADR-0001-extraction-from-visionclaw.md](https://github.com/DreamLab-AI/codescape/blob/a9c407af4fc556b8b054be8858601ed3bdf37ff7/docs/adr/ADR-0001-extraction-from-visionclaw.md) | ADR-0001, ADR-2148 |
| VC-43 | [Codescape presence admission, replacement and queue loss](visionclaw/43-codescape-presence-lifecycle.md) | 3 | flowchart, sequenceDiagram | [BASELINE-codescape.md](https://github.com/DreamLab-AI/codescape/blob/9c4881087cc5d1cedc519ce9b43c02235f9fce94/docs/BASELINE-codescape.md), [ADR-2143-codescape-section-separate-workspace-and-port.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2143-codescape-section-separate-workspace-and-port.md) | ADR-2143, ADR-2159 |
| VC-44 | [Concurrent XR content connections and separate room presence](visionclaw/44-xr-concurrent-backend-connections.md) | 4 | flowchart | [ADR-2159-the-xr-client-holds-one-backend-connection-per-content-source.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/adr/ADR-2159-the-xr-client-holds-one-backend-connection-per-content-source.md) | ADR-2143, ADR-2159 |
| VC-45 | [Code annotations, runtime concept joins and missing provenance](visionclaw/45-code-to-concept-link-evidence.md) | 3 | flowchart | [ADR-2164-code-graph-entities-link-to-knowledge-and-ontology-nodes-resolved-at-runtime.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/adr/ADR-2164-code-graph-entities-link-to-knowledge-and-ontology-nodes-resolved-at-runtime.md) | ADR-2143, ADR-2159, ADR-2164 |
| VC-46 | [Spatial volume fit cadence, link highlights and native fallback](visionclaw/46-spatial-volume-fit-and-link-budget.md) | 3 | flowchart | [ADR-2158-xr-content-is-presented-in-spatial-volumes-emulated-until-the-runtime-provides-them.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/adr/ADR-2158-xr-content-is-presented-in-spatial-volumes-emulated-until-the-runtime-provides-them.md), [ADR-2164-code-graph-entities-link-to-knowledge-and-ontology-nodes-resolved-at-runtime.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/adr/ADR-2164-code-graph-entities-link-to-knowledge-and-ontology-nodes-resolved-at-runtime.md) | ADR-2158, ADR-2164 |
| VC-47 | [Portal entry, comfort transitions and scaled walk-through](visionclaw/47-portal-entry-and-scaled-walkthrough.md) | 3 | flowchart | [ADR-2166-spatial-volumes-can-be-entered-the-others-become-portals.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/adr/ADR-2166-spatial-volumes-can-be-entered-the-others-become-portals.md) | ADR-2158, ADR-2166 |
| VC-48 | [Proposed data-space federation and current release connection gates](visionclaw/48-dataspace-federation-prerequisites.md) | 3 | flowchart | [ADR-2161-a-node-publishes-data-spaces-that-peer-nodes-render-as-linked-volumes.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/adr/ADR-2161-a-node-publishes-data-spaces-that-peer-nodes-render-as-linked-volumes.md) | ADR-2021, ADR-2159, ADR-2161, ADR-2162 |
| VC-49 | [XR room membership, signed entry and revocation](visionclaw/49-room-admission.md) | 2 | flowchart | [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/IDENTITY-authority-chain.md), [IDENTIFIER-taxonomy.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/IDENTIFIER-taxonomy.md) | ADR-2019, ADR-2157, ADR-2236, ADR-2264 |
| VC-50 | [Deferred space voice and the scope of its authority proof](visionclaw/50-deferred-space-voice.md) | 3 | flowchart | [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/IDENTITY-authority-chain.md), [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/XR-client.md) | ADR-2157, ADR-2160 |
| VC-51 | [XR visual budgets and engine qualification gates](visionclaw/51-xr-visual-budget-and-engine-gates.md) | 8 | flowchart | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/XR-client.md) | ADR-2167, ADR-2165, ADR-2159, ADR-2166, ADR-2170, ADR-2188, ADR-2179, ADR-2181, ADR-2183 |
| VC-52 | [Drag holds and observation gates](visionclaw/52-drag-holds-and-observation-gates.md) | 7 | flowchart, sequenceDiagram | [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/PROTOCOL-registry.md) | ADR-2169, ADR-2140, ADR-2167, ADR-2172, ADR-2141 |
| VC-53 | [XR grab lifetimes, input arbitration and catch depth](visionclaw/53-xr-grab-lifetimes-and-input.md) | 6 | flowchart | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/XR-client.md) | ADR-2172, ADR-2166, ADR-2169 |
| VC-54 | [Layout mode, step cadence and the three meanings of settle](visionclaw/54-layout-mode-step-cadence-and-settle.md) | 6 | flowchart | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/GPU-wire-abi.md) | ADR-2140, ADR-2141, ADR-2169, ADR-2189 |
| VC-55 | [Payment request binding and single-use authentication](visionclaw/55-payment-authentication.md) | 2 | flowchart | [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/SECURITY-profiles.md) | ADR-2002, ADR-2111, ADR-2205 |
| VC-56 | [Client explore layer, node table, crossfilter widgets, highlight mask and column encoding](visionclaw/56-client-explore-layer.md) | 11 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md) | ADR-2183, ADR-2184, ADR-2185, ADR-2189 |
| VC-57 | [Control centre information architecture, scope badges, dock and right-hand drawer](visionclaw/57-control-centre-ia-and-drawer.md) | 12 | flowchart, stateDiagram-v2, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md), [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/XR-client.md) | ADR-2189, ADR-2188, ADR-2183, ADR-2185 |
| VC-58 | [Corpus page to GPU edge — what an edge is at each hop, and what it loses](visionclaw/58-corpus-page-to-gpu-edge.md) | 4 | flowchart, sequenceDiagram | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/GPU-wire-abi.md), [ADR-2140-physics-forces-have-one-stored-definition-and-no-scale-factors.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2140-physics-forces-have-one-stored-definition-and-no-scale-factors.md) | ADR-2071, ADR-2112, ADR-2114, ADR-2140, ADR-2204 |
| VC-59 | [Force terms and where each is configured — law, gate, setting or constant, and which pass runs it](visionclaw/59-force-terms-and-where-configured.md) | 5 | flowchart | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/GPU-wire-abi.md), [ADR-2140-physics-forces-have-one-stored-definition-and-no-scale-factors.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2140-physics-forces-have-one-stored-definition-and-no-scale-factors.md) | ADR-2029, ADR-2140, ADR-2169, ADR-2174, ADR-2204 |
| VC-60 | [GPU buffer lifecycle and the force-kernel harness — one buffer table, graph-change invalidation, SSSP bounds, golden dumps](visionclaw/60-gpu-buffer-lifecycle-and-kernel-harness.md) | 5 | flowchart, sequenceDiagram | [ADR-2191-graph-sized-gpu-buffers-are-declared-once-and-sssp-spring-adjust-is-off-by-default.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2191-graph-sized-gpu-buffers-are-declared-once-and-sssp-spring-adjust-is-off-by-default.md), [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/GPU-wire-abi.md) | ADR-2191, ADR-2140, ADR-2143, ADR-2169, ADR-2173, ADR-2204 |
| VC-61 | [Reasoner, sync-pipeline and node-thinning switches — five stored keys and where each acts](visionclaw/61-reasoner-and-node-thinning-switches.md) | 3 | sequenceDiagram, flowchart | [ADR-2192-the-reasoner-the-sync-pipeline-and-node-thinning-are-stored-operator-switches.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/adr/ADR-2192-the-reasoner-the-sync-pipeline-and-node-thinning-are-stored-operator-switches.md) | ADR-2192, ADR-2140, ADR-2183, ADR-2189, ADR-2173, ADR-2071, ADR-2204 |
| VC-62 | [SQLite and Oxigraph backup at visionclaw bc6ac309e — successors to VC-22.7 and VC-22.11](visionclaw/62-sqlite-and-oxigraph-backup-at-bc6ac309e.md) | 2 | sequenceDiagram, flowchart | [DATA-authority-erasure.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/DATA-authority-erasure.md) | ADR-2017, ADR-2069, ADR-2103 |
| VC-63 | [API routes, health probes, application ports and settings reads](visionclaw/63-withdrawn-addresses.md) | 5 | flowchart, sequenceDiagram | [ADR-2247-withdraw-features-no-screen-offers.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/adr/ADR-2247-withdraw-features-no-screen-offers.md) | ADR-2238, ADR-2247 |
| VC-64 | [Graph actor ownership, message delivery and readiness after child loss](visionclaw/64-graph-supervisor.md) | 3 | flowchart, sequenceDiagram |  | ADR-2045, ADR-2141, ADR-2142 |
| VC-65 | [Graph reads, file access, export, validation and lineage](visionclaw/65-graph-reads-exports-and-validation.md) | 9 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md) | ADR-2003, ADR-2005, ADR-2007, ADR-2011, ADR-2111, ADR-2140, ADR-2184, ADR-2205 |
| VC-66 | [Graph labels, materials, geometry, effects and instancing](visionclaw/66-graph-primitives-and-effects.md) | 6 | flowchart, sequenceDiagram, classDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/BASELINE-architecture.md) | ADR-2135, ADR-2142, ADR-2179, ADR-2181, ADR-2182, ADR-2183, ADR-2184, ADR-2186, ADR-2189 |
| VC-67 | [XR controls, input, queries, labels and preferences](visionclaw/67-xr-controls-and-queries.md) | 12 | flowchart, sequenceDiagram | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/XR-client.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2032, ADR-2033, ADR-2034, ADR-2035, ADR-2036, ADR-2039, ADR-2076, ADR-2079, ADR-2107, ADR-2108, ADR-2109, ADR-2133, ADR-2134, ADR-2135, ADR-2141, ADR-2142, ADR-2143, ADR-2186, ADR-2188, ADR-2189 |
| VC-68 | [XR render data, native classes and agent embodiment](visionclaw/68-xr-render-and-embodiment.md) | 8 | sequenceDiagram, classDiagram, stateDiagram-v2, flowchart | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/XR-client.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | ADR-2032, ADR-2033, ADR-2034, ADR-2035, ADR-2036, ADR-2039, ADR-2076, ADR-2079, ADR-2107, ADR-2108, ADR-2109, ADR-2133, ADR-2134, ADR-2135, ADR-2141, ADR-2142, ADR-2143, ADR-2186, ADR-2188, ADR-2189 |
| VC-69 | [XR beat clocks, microphone analysis and memory effects](visionclaw/69-xr-audio-and-memory-effects.md) | 6 | sequenceDiagram, flowchart, stateDiagram-v2 | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/XR-client.md) | ADR-2107, ADR-2133, ADR-2134, ADR-2135, ADR-2136 |
| VC-70 | [Overview adaptation, own-colour shine, community hulls and client hop distances](visionclaw/70-overview-adaptation-hulls-and-hops.md) | 4 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/BASELINE-architecture.md), [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/PROTOCOL-registry.md) | ADR-2206, ADR-2240, ADR-2243, ADR-2244, ADR-2273 |
| VC-71 | [Rest limit with returning nodes, layout persistence, domain forces, semantic DAG and live shares](visionclaw/71-layout-rest-limit-persistence-and-dag.md) | 4 | flowchart | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/GPU-wire-abi.md), [DATA-authority-erasure.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/DATA-authority-erasure.md) | ADR-2169, ADR-2241, ADR-2252, ADR-2255, ADR-2256, ADR-2269, ADR-2272 |
| VC-72 | [XR bare hands, gesture guards, Six Places, shared rooms, splats and L3 core pinning](visionclaw/72-xr-bare-hands-six-places-collaboration-and-splats.md) | 5 | flowchart | [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/XR-client.md), [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/PROTOCOL-registry.md) | ADR-2170, ADR-2178, ADR-2239, ADR-2242, ADR-2260, ADR-2262, ADR-2263, ADR-2268, ADR-2270, ADR-2271 |

### solid-pod-rs

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| SP-01 | [Workspace composition, crate dependency graph and the feature-flag matrix](solid-pod-rs/01-workspace-composition.md) | 12 | flowchart, classDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md), [ecosystem-integration.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md) | ADR-2001, ADR-2004, ADR-2005 |
| SP-02 | [Server boot, configuration layering and the full route table](solid-pod-rs/02-server-boot-and-routes.md) | 12 | sequenceDiagram, classDiagram, stateDiagram-v2, flowchart | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/d7a04bcd854729a0e8722ed2e56a89f5ac374fea/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/d7a04bcd854729a0e8722ed2e56a89f5ac374fea/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2004, ADR-2007 |
| SP-03 | [LDP request lifecycle — verbs, containers, content negotiation and PATCH](solid-pod-rs/03-ldp-request-lifecycle.md) | 15 | sequenceDiagram, flowchart, classDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2002, ADR-2004, ADR-2005 |
| SP-04 | [Web Access Control — policy resolution, evaluation, conditions, the sidecar rule and the container ACL layout](solid-pod-rs/04-wac-authorisation.md) | 15 | sequenceDiagram, stateDiagram-v2, flowchart | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2002, ADR-2005 |
| SP-05 | [Identity — NIP-98, replay, did:nostr, did:key, WebID, Solid-OIDC and the IdP](solid-pod-rs/05-identity-nip98-did-oidc.md) | 11 | flowchart, sequenceDiagram, classDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md), [ecosystem-integration.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md) | ADR-2003, ADR-2006 |
| SP-06 | [Storage backends, quota, multitenancy, provisioning and git-versioned pods](solid-pod-rs/06-storage-quota-and-git-pods.md) | 12 | classDiagram, flowchart, sequenceDiagram, stateDiagram-v2 | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/b91de60caaa6a97524c287acd4b89da3696b4fc8/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/b91de60caaa6a97524c287acd4b89da3696b4fc8/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2004, ADR-2005 |
| SP-07 | [Provenance — git-marks, block-trails, Bitcoin anchoring — and the web ledger](solid-pod-rs/07-provenance-and-payments.md) | 12 | flowchart, sequenceDiagram, classDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/d7a04bcd854729a0e8722ed2e56a89f5ac374fea/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/d7a04bcd854729a0e8722ed2e56a89f5ac374fea/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2004, ADR-2007, ADR-2008 |
| SP-08 | [Federation and outward surfaces — ActivityPub, NIP-01 relay, Solid Notifications, the forge, MCP](solid-pod-rs/08-federation-notifications-forge-mcp.md) | 7 | sequenceDiagram, flowchart, stateDiagram-v2 | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [ecosystem-integration.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md) | ADR-2005, ADR-2006, ADR-2009, ADR-2010 |
| SP-09 | [CI gates, the release pipeline, versioning and the consumer pin matrix](solid-pod-rs/09-ci-release-and-consumer-pins.md) | 10 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/b91de60caaa6a97524c287acd4b89da3696b4fc8/README.md), [ecosystem-integration.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/b91de60caaa6a97524c287acd4b89da3696b4fc8/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/b91de60caaa6a97524c287acd4b89da3696b4fc8/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2001, ADR-2008, ADR-2010 |
| SP-10 | [Failure modes, fail-closed boundaries and the invariant register](solid-pod-rs/10-failure-modes-and-invariants.md) | 13 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2002, ADR-2003, ADR-2004, ADR-2005, ADR-2006, ADR-2007 |
| SP-11 | [Empty-body request commitments](solid-pod-rs/11-empty-body-binding.md) | 1 | flowchart | [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2006 |
| SP-12 | [OIDC consumer admission and guarded document fetching](solid-pod-rs/12-oidc-admission-and-fetching.md) | 2 | flowchart | [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2003 |
| SP-13 | [Candidate ACL control and truthful discovery](solid-pod-rs/13-acl-control-and-discovery.md) | 3 | flowchart | [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/09c9c47ad910806f5f7faeaa75ff5138d4928ce8/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2005 |
| SP-14 | [Git repository selection and export authority](solid-pod-rs/14-git-export-boundaries.md) | 4 | flowchart | [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2001, ADR-2004, ADR-2009, ADR-2010 |
| SP-15 | [Resource authority and payment state after the external review](solid-pod-rs/15-authority-and-payment-repairs.md) | 5 | flowchart |  | ADR-2004, ADR-2005, ADR-2006, ADR-2008, ADR-2010 |
| SP-16 | [Solid Notifications — channels, pump, webhooks, the legacy adapters and the server mounts](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md) | 7 | flowchart, sequenceDiagram, stateDiagram-v2, classDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [ecosystem-integration.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md) | ADR-2005, ADR-2006 |
| SP-17 | [The forge and the MCP tool surface — dispatch, push token, ownership, browsing, mirror and the catalogue](solid-pod-rs/17-forge-and-mcp-tool-surface.md) | 8 | sequenceDiagram, flowchart, classDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [ecosystem-integration.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md) | ADR-2009, ADR-2010 |
| SP-18 | [Identity provider, credentials, key provisioning and client registration](solid-pod-rs/18-identity-provider.md) | 7 | sequenceDiagram, flowchart | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md), [ecosystem-integration.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/a28a74832dd0a6e47a531e34e4adc46a3946dfd3/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md) | ADR-2003, ADR-2006 |
| SP-19 | [Epochs, Bitcoin transactions, block anchors and trail verification](solid-pod-rs/19-anchor-construction.md) | 6 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/09c9c47ad910806f5f7faeaa75ff5138d4928ce8/README.md), [BASELINE-solid-pod-rs.md](https://github.com/DreamLab-AI/solid-pod-rs/blob/09c9c47ad910806f5f7faeaa75ff5138d4928ce8/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md) | ADR-2004, ADR-2007, ADR-2008 |

### nostr-rust-forum

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| NF-01 | [Cargo workspace, the five Workers, entry points and the upstream-absorption canary](nostr-rust-forum/01-workspace-and-worker-topology.md) | 2 | flowchart, stateDiagram-v2 | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/BASELINE-architecture.md) | ADR-2002, ADR-2007, ADR-2045 |
| NF-02 | [auth-worker — passkey ceremonies, NIP-98 gating, membership and the REST surface](nostr-rust-forum/02-auth-worker-passkey-nip98-and-membership.md) | 10 | sequenceDiagram, flowchart | [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md) | ADR-2003, ADR-2004, ADR-2010, ADR-2011, ADR-2027 |
| NF-03 | [relay-worker — NIP-42 AUTH, the EVENT admission pipeline, trust ladder and federation](nostr-rust-forum/03-relay-worker-admission-auth-and-trust.md) | 10 | stateDiagram-v2, flowchart, classDiagram, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2004, ADR-2005, ADR-2006, ADR-2010, ADR-2011, ADR-2016, ADR-2017, ADR-2018, ADR-2022, ADR-2023 |
| NF-04 | [pod-worker — Solid LDP surface, WAC evaluation, delegation, quota and payments](nostr-rust-forum/04-pod-worker-ldp-wac-and-delegation.md) | 9 | flowchart, sequenceDiagram, classDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2009, ADR-2007, ADR-2012, ADR-2045 |
| NF-05 | [The two Leptos clients — boot, identity, transport, onboarding, messaging and the retro BBS](nostr-rust-forum/05-leptos-clients-onboarding-messaging-governance.md) | 8 | sequenceDiagram, flowchart, classDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2023, ADR-2025, ADR-2036, ADR-2045 |
| NF-06 | [Agent Control Surface Protocol — kinds 31400-31405, the broker aggregate and its consumers](nostr-rust-forum/06-agent-control-surface-31400-31405.md) | 11 | classDiagram, flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md) | ADR-2010, ADR-2011, ADR-2013, ADR-2014, ADR-2035 |
| NF-07 | [search-worker, preview-worker and the shared rate-limit / ASCII utilities](nostr-rust-forum/07-search-preview-and-shared-worker-utilities.md) | 8 | flowchart, sequenceDiagram, classDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md) |  |
| NF-08 | [Config projection, zones, the KV/D1/R2 store map and admin authority](nostr-rust-forum/08-config-zones-stores-and-admin-authority.md) | 6 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2004, ADR-2006, ADR-2007, ADR-2011, ADR-2012, ADR-2014, ADR-2016, ADR-2022, ADR-2023, ADR-2027, ADR-2028, ADR-2029, ADR-2033, ADR-2037, ADR-2040, ADR-2045 |
| NF-09 | [CI gates, wrangler deploy, fixtures, benchmarks, e2e and the setup-skill scaffold](nostr-rust-forum/09-ci-deploy-canary-and-validation.md) | 7 | flowchart, sequenceDiagram, classDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md) | ADR-2002, ADR-2003, ADR-2007, ADR-2016, ADR-2022, ADR-2028, ADR-2037, ADR-2040, ADR-2045 |
| NF-10 | [Invariants, the re-verified anomaly register and the doc-drift ledger](nostr-rust-forum/10-invariants-and-anomaly-register.md) | 6 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2002, ADR-2003, ADR-2004, ADR-2005, ADR-2006, ADR-2007, ADR-2008, ADR-2009, ADR-2010, ADR-2014, ADR-2016, ADR-2017, ADR-2019, ADR-2029, ADR-2033, ADR-2034 |
| NF-11 | [Inside the relay Durable Object — sessions, storage, filters, broadcast, projection, receipts and the scheduled sweeps](nostr-rust-forum/11-relay-durable-object-internals.md) | 12 | sequenceDiagram, stateDiagram-v2, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2005, ADR-2006, ADR-2010, ADR-2011, ADR-2013, ADR-2014, ADR-2017, ADR-2018, ADR-2023, ADR-2033, ADR-2038 |
| NF-12 | [nostr-bbs-core wire and crypto primitives, and the nostr-bbs-mesh federation envelope](nostr-rust-forum/12-core-wire-crypto-and-federation-envelope.md) | 7 | sequenceDiagram, flowchart, classDiagram | [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/IDENTITY-keys-and-trust.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/BASELINE-architecture.md) | ADR-2002, ADR-2003, ADR-2005, ADR-2017, ADR-2023, ADR-2025 |
| NF-13 | [Current group admission and replacement gaps](nostr-rust-forum/13-group-admission-and-replacement.md) | 2 | flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md) | ADR-2030, ADR-2031, ADR-2032 |
| NF-14 | [Proposed group authority, replication and spatial descriptors](nostr-rust-forum/14-proposed-group-replication-and-spaces.md) | 3 | flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/BASELINE-architecture.md) | ADR-2030, ADR-2031, ADR-2032 |
| NF-15 | [Two-chain wallets — identity, freshness and delivery](nostr-rust-forum/15-multichain-wallet-receipts.md) | 6 | flowchart | [ADR-2021-two-pinned-sidestr-chains-dreamlab-and-dreamlab-txbt4.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2021-two-pinned-sidestr-chains-dreamlab-and-dreamlab-txbt4.md) | ADR-2021, ADR-2036, ADR-2042 |
| NF-16 | [Wallet foundations — custody, attribution and parent balances](nostr-rust-forum/16-wallet-foundations-and-parent-balances.md) | 6 | flowchart | [ADR-2015-member-wallets-on-sidestr-dreamlab-and-dream-tips.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2015-member-wallets-on-sidestr-dreamlab-and-dream-tips.md), [ADR-2019-member-wallet-shows-blake2b-testnet4-coins-read-only.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2019-member-wallet-shows-blake2b-testnet4-coins-read-only.md) | ADR-2015, ADR-2019, ADR-2036 |
| NF-17 | [Relay read caches — authority, cost and activity persistence](nostr-rust-forum/17-relay-read-cache-and-activity-boundaries.md) | 6 | flowchart | [ADR-2018-relay-read-caches-and-activity-throttle.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2018-relay-read-caches-and-activity-throttle.md) | ADR-2018 |
| NF-18 | [Web Push — registration, wake-up ordering and display receipts](nostr-rust-forum/18-web-push-delivery-and-account-boundaries.md) | 6 | flowchart | [ADR-2023-content-free-web-push-for-pwa-alerts.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2023-content-free-web-push-for-pwa-alerts.md) | ADR-2023 |
| NF-19 | [BBS signer — adoption, account lifetime and key custody](nostr-rust-forum/19-bbs-signer-adoption-and-custody.md) | 2 | flowchart | [ADR-2008-bbs-signer-holds-key-directly.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2008-bbs-signer-holds-key-directly.md), [ADR-2036-shared-client-core-and-retro-tui-redesign.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2036-shared-client-core-and-retro-tui-redesign.md) | ADR-2008, ADR-2036 |
| NF-20 | [Device keys — producer contracts, authority and revocation](nostr-rust-forum/20-device-keys-contracts-and-revocation.md) | 6 | flowchart | [ADR-2004-device-keys-default-off-dual-worker-gate.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2004-device-keys-default-off-dual-worker-gate.md) | ADR-2004 |
| NF-21 | [Subkey parity, consumer identity and rotation boundaries](nostr-rust-forum/21-subkey-parity-and-identity-lifecycle.md) | 2 | flowchart | [ADR-2003-derive-subkey-raw-hmac-js-parity.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2003-derive-subkey-raw-hmac-js-parity.md) | ADR-2003, ADR-094, ADR-100 |
| NF-22 | [Recovery export, phone import and device attribution boundaries](nostr-rust-forum/22-recovery-sheet-and-phone-import.md) | 3 | flowchart | [ADR-095-recovery-device-onboarding-sheet.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/archive/adr/ADR-095-recovery-device-onboarding-sheet.md), [ADR-098-connect-magic-link-onboarding.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/archive/adr/ADR-098-connect-magic-link-onboarding.md), [ADR-099-revocable-device-keys.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/archive/adr/ADR-099-revocable-device-keys.md) | ADR-095, ADR-098, ADR-099, ADR-2004 |
| NF-23 | [Passkey client-worker contracts, PRF inputs and validation limits](nostr-rust-forum/23-passkey-client-worker-contracts.md) | 6 | flowchart | [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/IDENTITY-keys-and-trust.md), [ADR-2003-derive-subkey-raw-hmac-js-parity.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2003-derive-subkey-raw-hmac-js-parity.md) | ADR-2003 |
| NF-24 | [Trust transitions, sweep fairness and audit consistency](nostr-rust-forum/24-trust-transition-and-sweep-contracts.md) | 4 | flowchart, sequenceDiagram | [ADR-2006-trust-demotion-cron-tl3-never.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2006-trust-demotion-cron-tl3-never.md), [ADR-102-trust-demotion-inactivity-sweep.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/archive/adr/ADR-102-trust-demotion-inactivity-sweep.md) | ADR-2006 |
| NF-25 | [Membership lifecycle, cohort grants and admin consistency](nostr-rust-forum/25-membership-lifecycle-and-admin-consistency.md) | 7 | flowchart, sequenceDiagram | [ADR-2014-member-lifecycle-one-source-of-truth.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2014-member-lifecycle-one-source-of-truth.md) | ADR-2014, ADR-2016, ADR-2033, ADR-2040 |
| NF-26 | [Sealed history migration and reader contracts](nostr-rust-forum/26-sealed-history-migration-and-reader-contracts.md) | 8 | flowchart, sequenceDiagram | [ADR-2017-sealed-original-history-migration.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2017-sealed-original-history-migration.md) | ADR-2017 |
| NF-27 | [Zone key distribution, rotation and recovery](nostr-rust-forum/27-zone-key-distribution-and-recovery.md) | 10 | flowchart, sequenceDiagram | [ADR-2016-end-to-end-encrypted-zones.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2016-end-to-end-encrypted-zones.md), [ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md) | ADR-2016, ADR-2026, ADR-2028, ADR-2034, ADR-2036, ADR-2040 |
| NF-28 | [NIP-171 owner recovery and ticket contracts](nostr-rust-forum/28-nip171-owner-recovery-and-ticket-contracts.md) | 6 | flowchart | [ADR-2028-zones-adopt-nip171-key-plane.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2028-zones-adopt-nip171-key-plane.md), [ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2040-removal-from-an-encrypted-zone-owes-a-key-rotation.md) | ADR-2026, ADR-2027, ADR-2028, ADR-2040 |
| NF-29 | [External-review repair boundaries and deployment limits](nostr-rust-forum/29-external-review-repairs.md) | 4 | flowchart | [external-fixes-2026-11-03.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/audit/external-fixes-2026-11-03.md) | ADR-2003, ADR-2006, ADR-2009, ADR-2014 |
| NF-30 | [Forum client messaging, feature surfaces, notification ingress, search, deep links, AUTH and deletion sync](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md) | 7 | sequenceDiagram, flowchart, stateDiagram-v2 | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2023, ADR-2034, ADR-2036 |
| NF-31 | [The retro BBS client, zone encryption and Web Push in the client](nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md) | 4 | flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [IDENTITY-keys-and-trust.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/IDENTITY-keys-and-trust.md) | ADR-2008, ADR-2016, ADR-2023, ADR-2036 |
| NF-32 | [The register at 9b551c1 - successors for the kit #99 and #100 drift fixes, KF-31 to KF-37 and kanban agent intents](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md) | 11 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/BASELINE-architecture.md), [known-findings.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/security/known-findings.md) | ADR-2007, ADR-2017, ADR-2028, ADR-2033, ADR-2034, ADR-2035 |

### dreamlab-ai-website

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| DW-01 | [Repo composition and deploy topology](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md) | 6 | flowchart, stateDiagram-v2 | [BASELINE-architecture.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/BASELINE-architecture.md) | ADR-2001, ADR-2002, ADR-2003, ADR-2004 |
| DW-02 | [Site build — React SPA, routing and the Vite pipeline](dreamlab-ai-website/02-site-build-and-pages-deploy.md) | 5 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/BASELINE-architecture.md) |  |
| DW-03 | [forum-config overlay — zones, admin, KV and the hand-synced mirror set](dreamlab-ai-website/03-forum-config-overlay-zones-admin-kv-sync.md) | 7 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/BASELINE-architecture.md) | ADR-2005, ADR-2007, ADR-2011 |
| DW-04 | [Identity, zones and security posture](dreamlab-ai-website/04-identity-zones-and-security-posture.md) | 7 | flowchart, sequenceDiagram | [IDENTITY-zones.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/IDENTITY-zones.md) | ADR-2006, ADR-2007, ADR-2008, ADR-2011 |
| DW-05 | [CI gates — rust-ci, KIT_REF pin guard, playwright, config mirrors](dreamlab-ai-website/05-ci-gates-rust-ci-kit-pin-playwright.md) | 2 | flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/BASELINE-architecture.md) | ADR-2004, ADR-2005 |
| DW-06 | [Content pipeline, ADR/security-doc inventory and the invariants register](dreamlab-ai-website/06-content-pipeline-and-invariants-register.md) | 5 | sequenceDiagram, flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/BASELINE-architecture.md), [IDENTITY-zones.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/IDENTITY-zones.md) | ADR-2001, ADR-2002, ADR-2003, ADR-2004, ADR-2005, ADR-2006, ADR-2007, ADR-2008, ADR-2011 |
| DW-07 | [Forum provisioning, seeding, embeddings, backup and migration tooling](dreamlab-ai-website/07-forum-provisioning-and-seeding.md) | 3 | flowchart | [BASELINE-architecture.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/BASELINE-architecture.md) | ADR-2005 |
| DW-08 | [Nightly SEO watch — receipts, advice and proposal boundaries](dreamlab-ai-website/08-nightly-seo-watch.md) | 5 | flowchart | [ADR-2010-seo-watch-nightly.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/2ddf2e7598da3d07675cb5fbed74c4c92453e4ba/docs/adr/ADR-2010-seo-watch-nightly.md) | ADR-2010 |
| DW-09 | [Website information identity — disclosure, monitoring and digest delivery](dreamlab-ai-website/09-information-identity-and-inbox.md) | 5 | flowchart | [ADR-2011-website-information-identity.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/adr/ADR-2011-website-information-identity.md) | ADR-2011 |
| DW-10 | [Poker tables — deployment, credit, recovery and verification](dreamlab-ai-website/10-poker-tables-credit-and-recovery.md) | 2 | flowchart | [ADR-2009-dream-poker-table-house-seat.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/2ddf2e7598da3d07675cb5fbed74c4c92453e4ba/docs/adr/ADR-2009-dream-poker-table-house-seat.md), [ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md) | ADR-2009, nostr-rust-forum:ADR-2020 |
| DW-11 | [Watch publication and inbox repair boundaries](dreamlab-ai-website/11-watch-publication-and-inbox-repairs.md) | 2 | flowchart | [ADR-2010-seo-watch-nightly.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/2ddf2e7598da3d07675cb5fbed74c4c92453e4ba/docs/adr/ADR-2010-seo-watch-nightly.md), [ADR-2011-website-information-identity.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/2ddf2e7598da3d07675cb5fbed74c4c92453e4ba/docs/adr/ADR-2011-website-information-identity.md) | ADR-2010, ADR-2011 |
| DW-12 | [Poker settlement repairs — pins, buy-in reservation, recovery and replay-bound payment](dreamlab-ai-website/12-poker-settlement-repairs.md) | 1 | flowchart | [ADR-2009-dream-poker-table-house-seat.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/adr/ADR-2009-dream-poker-table-house-seat.md), [ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/docs/adr/ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md) | ADR-2009, nostr-rust-forum:ADR-2020 |
| DW-13 | [Poker operator alerts and the de31aaa pin — house seat and website pins, alert DMs](dreamlab-ai-website/13-poker-operator-alerts-and-the-de31aaa-pin.md) | 1 | flowchart | [ADR-2009-dream-poker-table-house-seat.md](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/46730393c543b832f7b379ab4dc3cb4144b266e2/docs/adr/ADR-2009-dream-poker-table-house-seat.md), [ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2020-dream-poker-table-house-seat-and-dealt-member-hands.md) | ADR-2009, nostr-rust-forum:ADR-2020 |

### vowl-wasm

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| VW-01 | [Crate composition, modules and the WASM boundary](vowl-wasm/01-crate-composition-and-wasm-boundary.md) | 6 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/vowl-wasm/blob/7d3c945cd13783c41ce4ffe616340963fa5d3d71/README.md), [ADR-001-shared-ontology-rendering-contract.md](https://github.com/DreamLab-AI/vowl-wasm/blob/7d3c945cd13783c41ce4ffe616340963fa5d3d71/docs/adr/ADR-001-shared-ontology-rendering-contract.md) | vowl-wasm:ADR-001 |
| VW-02 | [OWL parse → graph model](vowl-wasm/02-owl-parse-to-graph-model.md) | 5 | sequenceDiagram, flowchart | [README.md](https://github.com/DreamLab-AI/vowl-wasm/blob/0779174612a3942b15331356422f58bf8379912b/README.md), [ADR-001-shared-ontology-rendering-contract.md](https://github.com/DreamLab-AI/vowl-wasm/blob/0779174612a3942b15331356422f58bf8379912b/docs/adr/ADR-001-shared-ontology-rendering-contract.md) | vowl-wasm:ADR-001 |
| VW-03 | [Force layout — Barnes-Hut, SIMD and CSR simulation lifecycle](vowl-wasm/03-force-layout-lifecycle.md) | 10 | sequenceDiagram, flowchart, stateDiagram-v2 | [README.md](https://github.com/DreamLab-AI/vowl-wasm/blob/0779174612a3942b15331356422f58bf8379912b/README.md), [ADR-001-shared-ontology-rendering-contract.md](https://github.com/DreamLab-AI/vowl-wasm/blob/0779174612a3942b15331356422f58bf8379912b/docs/adr/ADR-001-shared-ontology-rendering-contract.md) | vowl-wasm:ADR-001 |
| VW-04 | [JS API surface, README usage snippets and downstream consumers](vowl-wasm/04-js-api-examples-and-consumers.md) | 10 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/vowl-wasm/blob/7d3c945cd13783c41ce4ffe616340963fa5d3d71/README.md), [ADR-001-shared-ontology-rendering-contract.md](https://github.com/DreamLab-AI/vowl-wasm/blob/7d3c945cd13783c41ce4ffe616340963fa5d3d71/docs/adr/ADR-001-shared-ontology-rendering-contract.md) | vowl-wasm:ADR-001 |
| VW-05 | [Build, test, bench and the npm publish pipeline](vowl-wasm/05-build-test-bench-and-publish.md) | 6 | flowchart | [README.md](https://github.com/DreamLab-AI/vowl-wasm/blob/0779174612a3942b15331356422f58bf8379912b/README.md), [ADR-001-shared-ontology-rendering-contract.md](https://github.com/DreamLab-AI/vowl-wasm/blob/0779174612a3942b15331356422f58bf8379912b/docs/adr/ADR-001-shared-ontology-rendering-contract.md) | vowl-wasm:ADR-001 |
| VW-06 | [Layout termination, reload state and release retry repairs](vowl-wasm/06-layout-and-release-repairs.md) | 3 | flowchart |  | vowl-wasm:ADR-001 |

### knowledgegraph

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| KG-01 | [Repository composition and recorded licence scopes](knowledgegraph/01-repo-composition-and-licensing.md) | 2 | flowchart | [BASELINE-narrativegoldmine.md](https://github.com/DreamLab-AI/knowledgeGraph/blob/22c9bb8f54eafbc68faa3c0f2186bbae40364a93/docs/BASELINE-narrativegoldmine.md) | ADR-2001, ADR-2002 |
| KG-04 | [Retired explorer — what left main, what stayed, and the one live viewer](knowledgegraph/04-explorer-and-site-build.md) | 5 | flowchart, sequenceDiagram | [ADR-2001-corpus-consolidation.md](https://github.com/DreamLab-AI/knowledgeGraph/blob/22c9bb8f54eafbc68faa3c0f2186bbae40364a93/docs/adr/ADR-2001-corpus-consolidation.md) | ADR-2001, ADR-2002 |
| KG-05 | [Publication — released compiler, assembled site and final-gate limits](knowledgegraph/05-ci-cd-and-publish.md) | 2 | sequenceDiagram, flowchart | [build-and-gates.md](https://github.com/DreamLab-AI/knowledgeGraph/blob/10de34855788e0bbda051660664f911323305ec6/docs/ci-cd/build-and-gates.md) | ADR-2003, ADR-2013 |
| KG-06 | [Current corpus consumers and the archived RDF import boundary](knowledgegraph/06-consumers-and-integration.md) | 3 | flowchart | [ecosystem.md](https://github.com/DreamLab-AI/knowledgeGraph/blob/22c9bb8f54eafbc68faa3c0f2186bbae40364a93/docs/ecosystem.md) |  |
| KG-07 | [Historical invariants — obligations, dated evidence and publication limits](knowledgegraph/07-invariants-register.md) | 4 | flowchart | [BASELINE-narrativegoldmine.md](https://github.com/DreamLab-AI/knowledgeGraph/blob/22c9bb8f54eafbc68faa3c0f2186bbae40364a93/docs/BASELINE-narrativegoldmine.md) | ADR-2001, ADR-2002, ADR-2003, ADR-2004 |

### visiongraph

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| VG-01 | [Vault structure, publication boundaries and domain gates](visiongraph/01-vault-structure-and-contract.md) | 3 | flowchart | [PUBLICATION-contract.md](https://github.com/DreamLab-AI/visionGraph/blob/29d6a86dcda466977aeeb3d4faefaeba5f387c0a/docs/PUBLICATION-contract.md) | ADR-VG-001, ADR-VG-002, ADR-VG-003, ADR-VG-004, ADR-VG-008, ADR-VG-010, ADR-VG-012, ADR-VG-013, ADR-VG-014 |
| VG-03 | [Publisher assembly order and the limits of its gates](visiongraph/03-publish-pipeline-and-explorer-build.md) | 2 | flowchart | [PUBLICATION-contract.md](https://github.com/DreamLab-AI/visionGraph/blob/cbb486f97fb1215db36dd3339651a61c97a5ab6e/docs/PUBLICATION-contract.md) | ADR-VG-001, ADR-VG-002, ADR-VG-004, ADR-VG-008 |
| VG-04 | [Downstream publication, pod loading and distinct generation identities](visiongraph/04-downstream-contracts.md) | 1 | flowchart | [PUBLICATION-contract.md](https://github.com/DreamLab-AI/visionGraph/blob/cbb486f97fb1215db36dd3339651a61c97a5ab6e/docs/PUBLICATION-contract.md) | ADR-VG-002, visionclaw:ADR-2106 |
| VG-05 | [Publication policies and the still-proposed generation acceptance contract](visiongraph/05-invariants-register.md) | 2 | flowchart | [PUBLICATION-contract.md](https://github.com/DreamLab-AI/visionGraph/blob/29d6a86dcda466977aeeb3d4faefaeba5f387c0a/docs/PUBLICATION-contract.md) | ADR-VG-001, ADR-VG-002 |
| VG-06 | [Publishing explorer — shared renderer, corpus adapters, layout settings and the retired copy](visiongraph/06-shipping-explorer-duplication.md) | 7 | flowchart | [PUBLICATION-contract.md](https://github.com/DreamLab-AI/visionGraph/blob/29d6a86dcda466977aeeb3d4faefaeba5f387c0a/docs/PUBLICATION-contract.md) | ADR-VG-007, ADR-VG-014 |
| VG-07 | [Reviewed source admission, header staging and importer limits](visiongraph/07-reviewed-source-admission-and-header-import.md) | 5 | flowchart | [ADR-VG-005-licensed-source-admission.md](https://github.com/DreamLab-AI/visionGraph/blob/29d6a86dcda466977aeeb3d4faefaeba5f387c0a/docs/adr/ADR-VG-005-licensed-source-admission.md), [ADR-VG-006-ontology-to-obsidian.md](https://github.com/DreamLab-AI/visionGraph/blob/29d6a86dcda466977aeeb3d4faefaeba5f387c0a/docs/adr/ADR-VG-006-ontology-to-obsidian.md) | ADR-VG-005, ADR-VG-006 |
| VG-08 | [Publisher consumes the promoted certificate generation](visiongraph/08-promoted-certificate-consumption.md) | 1 | flowchart |  | ADR-VG-002 |

### sidestr-rs

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| SR-01 | [sidestr-rs workspace, reference-oracle ladder, and live estate boundary](sidestr-rs/01-workspace-oracles-and-live-boundary.md) | 3 | flowchart | [ADR-0001-reference-oracle-is-the-compatibility-contract.md](https://github.com/DreamLab-AI/sidestr-rs/blob/17da8b8e5b2c2decf94551ecb4ea47c732669214/docs/adr/ADR-0001-reference-oracle-is-the-compatibility-contract.md), [ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md](https://github.com/DreamLab-AI/sidestr-rs/blob/17da8b8e5b2c2decf94551ecb4ea47c732669214/docs/adr/ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md), [ADR-2012-sidestr-settlement-is-ecosystem-canon.md](../../docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md) | ADR-2012, ADR-2096, ADR-2112 |
| SR-02 | [Ordered asset, pool and market rules with producer rejection boundaries](sidestr-rs/02-assets-pools-markets-and-eviction.md) | 4 | flowchart, stateDiagram-v2, sequenceDiagram | [ADR-0001-reference-oracle-is-the-compatibility-contract.md](https://github.com/DreamLab-AI/sidestr-rs/blob/17da8b8e5b2c2decf94551ecb4ea47c732669214/docs/adr/ADR-0001-reference-oracle-is-the-compatibility-contract.md), [ADR-2012-sidestr-settlement-is-ecosystem-canon.md](../../docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md) | ADR-2012, ADR-2096 |
| SR-03 | [In-chain EVM execution, withdrawal matching and snapshot trust boundaries](sidestr-rs/03-evm-overlay-and-retained-state.md) | 4 | flowchart, sequenceDiagram | [ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md](https://github.com/DreamLab-AI/sidestr-rs/blob/17da8b8e5b2c2decf94551ecb4ea47c732669214/docs/adr/ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md), [ADR-2012-sidestr-settlement-is-ecosystem-canon.md](../../docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md), [ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/adr/ADR-2096-sidestr-sidechains-are-the-sole-value-instrument.md) | ADR-2012, ADR-2096 |
| SR-04 | [Hitch channel finality, recovery snapshots, routing, and host boundaries](sidestr-rs/04-hitch-channel-kernel-and-host-gap.md) | 5 | flowchart, sequenceDiagram | [ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md](https://github.com/DreamLab-AI/sidestr-rs/blob/17da8b8e5b2c2decf94551ecb4ea47c732669214/docs/adr/ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md), [ADR-2012-sidestr-settlement-is-ecosystem-canon.md](../../docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md), [ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md](https://github.com/DreamLab-AI/VisionClaw/blob/4900ec60bc1ba9075343fe848c62e64434126c7e/docs/adr/ADR-2111-re-sequence-rgb-for-bridged-assets-and-delete-the-host-payment-store.md) | ADR-2012, ADR-2111 |
| SR-05 | [Origin-neutral reserve attestations, the private Liquid adapter and the Web Ledgers teller](sidestr-rs/05-reserve-attestation-and-liquid-adapter.md) | 4 | flowchart | [ADR-0003-keep-reserve-attestations-origin-neutral-and-private.md](https://github.com/DreamLab-AI/sidestr-rs/blob/17da8b8e5b2c2decf94551ecb4ea47c732669214/docs/adr/ADR-0003-keep-reserve-attestations-origin-neutral-and-private.md), [ADR-2117-private-owner-usd-unit-bridged-through-rgb-into-sidestr.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/adr/ADR-2117-private-owner-usd-unit-bridged-through-rgb-into-sidestr.md) | ADR-0003, ADR-2117 |
| SR-06 | [Withdrawal multiplicity, code commitments and producer failure scope](sidestr-rs/06-withdrawal-snapshot-and-producer-repairs.md) | 3 | flowchart |  | ADR-0002 |

### ontomark

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| OM-00 | [Anomaly register — duplicated rules, ranked faults, outcomes at 07f4c1c, canonical run()](ontomark/00-anomaly-register-and-reconciliation.md) | 3 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) | ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-013, ADR-2024, ADR-2137 |
| OM-01 | [Input layer — vault, pages, frontmatter gates, secrets, slugs, vocabulary](ontomark/01-input-layer-vault-pages-and-gates.md) | 3 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) | ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008 |
| OM-02 | [IR corpus, public projection and private-link redaction](ontomark/02-ir-corpus-projection-and-redaction.md) | 1 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) | ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008 |
| OM-03 | [vault build — run() gates, staging, promotion and generation identity](ontomark/03-build-run-gates-staging-and-generation.md) | 2 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) | ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2124, ADR-2125, ADR-2128 |
| OM-04 | [Artefact emitters — Turtle, reasoner, indexes, NGG1 tiers, WebVOWL, OKF, against contract C3](ontomark/04-emitters-turtle-indexes-tiers-and-contract-c3.md) | 6 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) | ADR-OM-001, ADR-OM-004, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2124, ADR-2128 |
| OM-05 | [ontomark CLI — commands, vault selector, layouts, exit codes and consumers](ontomark/05-cli-commands-vault-selector-and-exit-codes.md) | 2 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) | ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2137, ADR-2147 |
| OM-06 | [Machine scope, the records emitter and the ingest plan/accept contract](ontomark/06-machine-scope-and-ingest-contract.md) | 1 | sequenceDiagram | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) | ADR-OM-003, ADR-OM-005, ADR-OM-008, ADR-2136, ADR-2137 |
| OM-07 | [Governed creation and amendment — proposal, file and receipt identity](ontomark/07-governed-create-and-amend.md) | 2 | flowchart | [ADR-2109-governance-decisions-apply-through-vault-edit.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/adr/ADR-2109-governance-decisions-apply-through-vault-edit.md) | ADR-2109, ADR-OM-007 |
| OM-08 | [External-source ingest — acquisition, acceptance and bundle identity](ontomark/08-external-source-ingest.md) | 3 | flowchart | [ADR-OM-010-external-source-ingest-lands-as-proposals.md](https://github.com/DreamLab-AI/ontomark/blob/f91dcad33db16ead18c16d8eafe8a1370fbf1e55/docs/adr/ADR-OM-010-external-source-ingest-lands-as-proposals.md) | ADR-OM-010 |
| OM-09 | [Obsidian host — release, indexing, query lifecycle and guarded edits](ontomark/09-obsidian-host-lifecycle.md) | 4 | flowchart | [ADR-OBS-001-shared-graph.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e379f6b476243ac202d0c6d5c2b6774d35200679/docs/adr/ADR-OBS-001-shared-graph.md), [ADR-OBS-002-assisted-ingest-boundary-and-estate-notes.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e379f6b476243ac202d0c6d5c2b6774d35200679/docs/adr/ADR-OBS-002-assisted-ingest-boundary-and-estate-notes.md), [ADR-OBS-003-ingest-action-and-offline-contract.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e379f6b476243ac202d0c6d5c2b6774d35200679/docs/adr/ADR-OBS-003-ingest-action-and-offline-contract.md), [ADR-OBS-004-in-note-sparql-after-dot-triples.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e379f6b476243ac202d0c6d5c2b6774d35200679/docs/adr/ADR-OBS-004-in-note-sparql-after-dot-triples.md), [ADR-OBS-005-excluded-folders.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e379f6b476243ac202d0c6d5c2b6774d35200679/docs/adr/ADR-OBS-005-excluded-folders.md) | ADR-OBS-001, ADR-OBS-002, ADR-OBS-003, ADR-OBS-004, ADR-OBS-005 |
| OM-10 | [Reasoning refusals and derivation-certificate publication](ontomark/10-reasoning-and-certificate-boundaries.md) | 4 | flowchart | [ADR-OM-004-owl2-el-as-the-local-reasoning-profile.md](https://github.com/DreamLab-AI/ontomark/blob/f91dcad33db16ead18c16d8eafe8a1370fbf1e55/docs/adr/ADR-OM-004-owl2-el-as-the-local-reasoning-profile.md), [ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md](https://github.com/DreamLab-AI/ontomark/blob/f91dcad33db16ead18c16d8eafe8a1370fbf1e55/docs/adr/ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md) | ADR-OM-004, ADR-OM-009 |
| OM-11 | [Machine bundle identity and disclosure boundaries](ontomark/11-machine-bundle-identity-and-disclosure.md) | 1 | flowchart | [ADR-OM-005-estate-alignment-one-producer-explicit-projections.md](https://github.com/DreamLab-AI/ontomark/blob/f91dcad33db16ead18c16d8eafe8a1370fbf1e55/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md) | ADR-OM-005 |
| OM-12 | [Shared filesystem checks and consumer features](ontomark/12-shared-layout-checks.md) | 4 | flowchart | [ADR-OM-011-shared-filesystem-layout-checks.md](https://github.com/DreamLab-AI/ontomark/blob/f91dcad33db16ead18c16d8eafe8a1370fbf1e55/docs/adr/ADR-OM-011-shared-filesystem-layout-checks.md), [VAULT-corpus-format.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/VAULT-corpus-format.md) | ADR-OM-008, ADR-OM-011, ADR-2168 |
| OM-13 | [Certificate publication and amendment identity repairs](ontomark/13-certificate-transaction-and-identity-repairs.md) | 3 | flowchart |  | ADR-OM-005, ADR-OM-009 |
| OM-14 | [ontomark-graph 0.4.0 — layout parameters, the vowl-wasm version gate and its consumers](ontomark/14-graph-layout-parameters.md) | 3 | flowchart | [ADR-OM-002-shared-graph-and-obsidian-boundary.md](https://github.com/DreamLab-AI/ontomark/blob/f91dcad33db16ead18c16d8eafe8a1370fbf1e55/docs/adr/ADR-OM-002-shared-graph-and-obsidian-boundary.md), [README.md](https://github.com/DreamLab-AI/ontomark/blob/f91dcad33db16ead18c16d8eafe8a1370fbf1e55/packages/graph/README.md) | ADR-OM-002 |

### dream-engine

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| DE-01 | [The extracted dream-engine repository — crate DAG, licence boundary and estate status](dream-engine/01-crates-licence-boundary-and-estate-status.md) | 2 | flowchart | [repository-map.md](../../docs/architecture/repository-map.md) | ADR-DE-001, ADR-DE-002, ADR-DE-005, ADR-DE-006, ADR-DE-007, ADR-DE-008, ADR-DE-009, ADR-2141 |
| DE-02 | [Candidate formatting, gate inputs and retained evidence](dream-engine/02-candidate-and-evidence-boundaries.md) | 4 | flowchart | [ADR-DE-003-protected-path-guard.md](https://github.com/DreamLab-AI/dream-engine/blob/413f1bbd2927251fcd3a919f64b824837d80d1f5/docs/adr/ADR-DE-003-protected-path-guard.md), [ADR-DE-004-pairwise-selection-and-fingerprints.md](https://github.com/DreamLab-AI/dream-engine/blob/413f1bbd2927251fcd3a919f64b824837d80d1f5/docs/adr/ADR-DE-004-pairwise-selection-and-fingerprints.md), [ADR-DE-009-candidates-are-formatted-before-the-gate.md](https://github.com/DreamLab-AI/dream-engine/blob/413f1bbd2927251fcd3a919f64b824837d80d1f5/docs/adr/ADR-DE-009-candidates-are-formatted-before-the-gate.md) | dream-engine:ADR-DE-003, dream-engine:ADR-DE-004, dream-engine:ADR-DE-009 |
| DE-03 | [Night recovery and requested-source accounting](dream-engine/03-recovery-and-source-supply.md) | 3 | flowchart | [ADR-DE-007-a-night-is-identified-by-its-directory.md](https://github.com/DreamLab-AI/dream-engine/blob/b40d50724bb6344dc00d57270f7166b138714406/docs/adr/ADR-DE-007-a-night-is-identified-by-its-directory.md), [ADR-DE-008-requested-sources-are-honoured-first.md](https://github.com/DreamLab-AI/dream-engine/blob/b40d50724bb6344dc00d57270f7166b138714406/docs/adr/ADR-DE-008-requested-sources-are-honoured-first.md) | dream-engine:ADR-DE-007, dream-engine:ADR-DE-008 |
| DE-04 | [Host seam contracts and publication policy](dream-engine/04-forge-and-seam-contracts.md) | 3 | flowchart | [ADR-DE-005-seams.md](https://github.com/DreamLab-AI/dream-engine/blob/f438e031fbb5792274fb5f0dd73075ff771c0123/docs/adr/ADR-DE-005-seams.md), [ADR-DE-006-automerge-is-an-option.md](https://github.com/DreamLab-AI/dream-engine/blob/f438e031fbb5792274fb5f0dd73075ff771c0123/docs/adr/ADR-DE-006-automerge-is-an-option.md) | dream-engine:ADR-DE-005, dream-engine:ADR-DE-006 |
| DE-05 | [Migration evidence and package boundaries](dream-engine/05-migration-and-package-boundaries.md) | 2 | flowchart | [ADR-DE-001-standalone-rust-engine.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-001-standalone-rust-engine.md), [ADR-DE-002-licence-and-provenance.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-002-licence-and-provenance.md) | dream-engine:ADR-DE-001, dream-engine:ADR-DE-002 |
| DE-06 | [Confined formatting and post-evaluation evidence repairs](dream-engine/06-formatting-and-evidence-repairs.md) | 2 | flowchart | [ADR-DE-003-protected-path-guard.md](https://github.com/DreamLab-AI/dream-engine/blob/413f1bbd2927251fcd3a919f64b824837d80d1f5/docs/adr/ADR-DE-003-protected-path-guard.md), [ADR-DE-008-requested-sources-are-honoured-first.md](https://github.com/DreamLab-AI/dream-engine/blob/413f1bbd2927251fcd3a919f64b824837d80d1f5/docs/adr/ADR-DE-008-requested-sources-are-honoured-first.md), [ADR-DE-009-candidates-are-formatted-before-the-gate.md](https://github.com/DreamLab-AI/dream-engine/blob/413f1bbd2927251fcd3a919f64b824837d80d1f5/docs/adr/ADR-DE-009-candidates-are-formatted-before-the-gate.md) | dream-engine:ADR-DE-003, dream-engine:ADR-DE-008, dream-engine:ADR-DE-009 |
| DE-07 | [The nightly loop and the run-state machine](dream-engine/07-the-nightly-loop-and-run-state.md) | 4 | stateDiagram-v2, flowchart, sequenceDiagram | [concepts.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/concepts.md) | ADR-DE-007 |
| DE-08 | [Replay capture and verify](dream-engine/08-replay-capture-and-verify.md) | 2 | flowchart, sequenceDiagram | [ADR-DE-003-protected-path-guard.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-003-protected-path-guard.md) | ADR-DE-003 |
| DE-09 | [The automerge policy decision tree](dream-engine/09-automerge-policy-decision-tree.md) | 2 | flowchart, sequenceDiagram | [ADR-DE-006-automerge-is-an-option.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-006-automerge-is-an-option.md) | ADR-DE-006 |
| DE-10 | [Verdict classes and the decide flow](dream-engine/10-verdict-classes-and-the-decide-flow.md) | 5 | flowchart, sequenceDiagram | [concepts.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/concepts.md), [ADR-DE-003-protected-path-guard.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-003-protected-path-guard.md) | ADR-DE-003, ADR-DE-009 |
| DE-11 | [The crate dependency DAG and the licence boundary](dream-engine/11-crate-dependency-dag-and-the-licence-boundary.md) | 2 | flowchart | [ADR-DE-002-licence-and-provenance.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-002-licence-and-provenance.md), [ADR-DE-001-standalone-rust-engine.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-001-standalone-rust-engine.md) | ADR-DE-001, ADR-DE-002 |
| DE-12 | [Seams and what implements them](dream-engine/12-seams-and-what-implements-them.md) | 2 | classDiagram, sequenceDiagram | [ADR-DE-005-seams.md](https://github.com/DreamLab-AI/dream-engine/blob/881075377625a9e20e69e9137f679506e93f4b68/docs/adr/ADR-DE-005-seams.md) | ADR-DE-005 |
| DE-13 | [Pairwise selection policies and the fault mapping](dream-engine/13-pairwise-policies-and-the-fault-mapping.md) | 3 | flowchart | [ADR-DE-004-pairwise-selection-and-fingerprints.md](https://github.com/DreamLab-AI/dream-engine/blob/413f1bbd2927251fcd3a919f64b824837d80d1f5/docs/adr/ADR-DE-004-pairwise-selection-and-fingerprints.md) | ADR-DE-004 |
| DE-14 | [The failure-fingerprint lifecycle](dream-engine/14-failure-fingerprint-lifecycle.md) | 4 | flowchart, sequenceDiagram | [ADR-DE-004-pairwise-selection-and-fingerprints.md](https://github.com/DreamLab-AI/dream-engine/blob/b40d50724bb6344dc00d57270f7166b138714406/docs/adr/ADR-DE-004-pairwise-selection-and-fingerprints.md) | ADR-DE-004 |

### visiontouch-rs

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| VT-01 | [Clean-room method and provenance](visiontouch-rs/01-clean-room-method-and-provenance.md) | 4 | flowchart, sequenceDiagram | [BASELINE-visiontouch-rs.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/BASELINE-visiontouch-rs.md), [POLICY.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/clean-room/POLICY.md), [ADR-0001-observation-first-clean-room.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0001-observation-first-clean-room.md) | visiontouch-rs:ADR-0001 |
| VT-02 | [Transport, software EPP cycle and force session](visiontouch-rs/02-transport-software-epp-and-force-session.md) | 5 | sequenceDiagram, stateDiagram-v2 | [BASELINE-visiontouch-rs.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/BASELINE-visiontouch-rs.md), [10-device-readout.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/spec/10-device-readout.md), [12-force-feedback.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/spec/12-force-feedback.md) | visiontouch-rs:ADR-0002 |
| VT-03 | [Device SDK and force guard](visiontouch-rs/03-device-sdk-and-force-guard.md) | 5 | flowchart, sequenceDiagram, stateDiagram-v2 | [BASELINE-visiontouch-rs.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/BASELINE-visiontouch-rs.md), [ADR-0002-layered-software-force-envelope.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0002-layered-software-force-envelope.md), [ADR-0004-reset-pose-registration.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0004-reset-pose-registration.md) | visiontouch-rs:ADR-0002, visiontouch-rs:ADR-0004 |
| VT-04 | [Mass Lab servo-rate coupling](visiontouch-rs/04-mass-lab-servo-rate-coupling.md) | 5 | sequenceDiagram, flowchart | [BASELINE-visiontouch-rs.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/BASELINE-visiontouch-rs.md), [11-relative-pointer.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/spec/11-relative-pointer.md), [12-force-feedback.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/spec/12-force-feedback.md), [ADR-0002-layered-software-force-envelope.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0002-layered-software-force-envelope.md) | visiontouch-rs:ADR-0002 |
| VT-05 | [Effects and force models](visiontouch-rs/05-effects-and-force-models.md) | 5 | sequenceDiagram, flowchart, stateDiagram-v2 | [BASELINE-visiontouch-rs.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/BASELINE-visiontouch-rs.md), [12-force-feedback.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/spec/12-force-feedback.md) | visiontouch-rs:ADR-0002 |
| VT-06 | [Tools and the evidence path](visiontouch-rs/06-tools-and-evidence-path.md) | 4 | flowchart, sequenceDiagram | [BASELINE-visiontouch-rs.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/BASELINE-visiontouch-rs.md), [ADR-0005-build-with-quality-retrofit.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0005-build-with-quality-retrofit.md) | visiontouch-rs:ADR-0005 |
| VT-07 | [Estate position and the future VisionClaw grab path](visiontouch-rs/07-estate-position-and-future-visionclaw-grab-path.md) | 4 | flowchart, sequenceDiagram | [ADR-0006-estate-membership-lab-evaluation.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0006-estate-membership-lab-evaluation.md), [ADR-2017-haptic-input-device-is-a-supporting-study.md](../../docs/adr/ADR-2017-haptic-input-device-is-a-supporting-study.md), [repository-map.md](../../docs/architecture/repository-map.md) | visiontouch-rs:ADR-0006, visionflow:ADR-2017 |
| VT-08 | [Calibration Studio and the verification ladder](visiontouch-rs/08-calibration-studio-and-verification-ladder.md) | 7 | sequenceDiagram, flowchart, classDiagram | [BASELINE-visiontouch-rs.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/BASELINE-visiontouch-rs.md), [ADR-0003-staged-force-verification-ladder.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0003-staged-force-verification-ladder.md), [ADR-0004-reset-pose-registration.md](https://github.com/DreamLab-AI/visiontouch-rs/blob/a9e52b6154b44fb7afc158230c4ec26d4213c015/docs/adr/ADR-0004-reset-pose-registration.md) | visiontouch-rs:ADR-0003, visiontouch-rs:ADR-0004 |

### sealmap

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| SM-01 | [The sym id grammar](sealmap/01-the-sym-id-grammar.md) | 6 | classDiagram, flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-02 | [Content hashes and per-symbol fingerprints](sealmap/02-content-hashes-and-fingerprints.md) | 5 | classDiagram, flowchart, sequenceDiagram, stateDiagram-v2 | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-03 | [The codebase model, its sources and schema v2](sealmap/03-the-codebase-model-and-schema-v2.md) | 5 | classDiagram, flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-04 | [The language-adapter pipeline](sealmap/04-the-adapter-pipeline.md) | 5 | sequenceDiagram, flowchart, stateDiagram-v2 | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-05 | [Minting ids for Rust definitions](sealmap/05-minting-ids-for-definitions.md) | 5 | flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-06 | [The flow walker and the raw flow IR](sealmap/06-the-flow-walker-and-raw-ir.md) | 7 | classDiagram, sequenceDiagram, flowchart, stateDiagram-v2 | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-07 | [Lowering, confidence and labels](sealmap/07-lowering-confidence-and-labels.md) | 5 | sequenceDiagram, flowchart | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-08 | [Workspace-wide name resolution](sealmap/08-workspace-name-resolution.md) | 6 | classDiagram, flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-09 | [Signature and body fingerprints from token streams](sealmap/09-signature-and-body-fingerprints.md) | 6 | classDiagram, sequenceDiagram, flowchart | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-10 | [Typed Mermaid writers and escaping](sealmap/10-typed-writers-and-escaping.md) | 5 | classDiagram, flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-11 | [Injective diagram ids from symbol ids](sealmap/11-injective-diagram-ids.md) | 5 | flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-12 | [Generating the 1:1 corpus and its index](sealmap/12-generating-the-corpus-and-index.md) | 5 | sequenceDiagram, flowchart, classDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-13 | [Structure, sequence and overview projections](sealmap/13-structure-sequence-and-overview-projections.md) | 5 | sequenceDiagram, flowchart | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-14 | [Generate --check, write and the command line](sealmap/14-generate-check-write-and-the-cli.md) | 5 | sequenceDiagram, flowchart, stateDiagram-v2 | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/README.md) |  |
| SM-15 | [Seals, the lock and the checks](sealmap/15-seals-the-lock-and-the-checks.md) | 6 | classDiagram, flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-16 | [The seal commands, resolve, verify, stale and sign](sealmap/16-the-seal-commands.md) | 4 | sequenceDiagram, flowchart | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-17 | [Review packs](sealmap/17-review-packs.md) | 4 | flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-18 | [Conservative review selection and evidence receipts](sealmap/18-review-evidence-and-selection.md) | 2 | flowchart | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/DESIGN.md), [REVIEW-EVIDENCE.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/REVIEW-EVIDENCE.md), [REVIEW-EXPECTATIONS.md](https://github.com/DreamLab-AI/sealmap/blob/2b351367cab241aa7304d364aa37b52e65bb71f2/docs/REVIEW-EXPECTATIONS.md) |  |
| SM-19 | [CI, the MSRV job and the determinism guarantees](sealmap/19-ci-msrv-and-determinism.md) | 5 | flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-20 | [Design versus code after the evidence programme](sealmap/20-design-versus-code.md) | 6 | flowchart, stateDiagram-v2 | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |
| SM-21 | [The dense agent projection](sealmap/21-the-dense-agent-projection.md) | 6 | flowchart, sequenceDiagram | [DESIGN.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/sealmap/blob/815fe0133b731b7ff77b2340fc797f3710ecdb2f/README.md) |  |

### codescape

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| CS-01 | [Workspace composition, licence split and the isolation fence](codescape/01-workspace-composition-and-licence-split.md) | 5 | flowchart | [BASELINE-codescape.md](https://github.com/DreamLab-AI/codescape/blob/9c4881087cc5d1cedc519ce9b43c02235f9fce94/docs/BASELINE-codescape.md), [ADR-0001-extraction-from-visionclaw.md](https://github.com/DreamLab-AI/codescape/blob/9c4881087cc5d1cedc519ce9b43c02235f9fce94/docs/adr/ADR-0001-extraction-from-visionclaw.md) | codescape:ADR-0001, visionclaw:ADR-2143 |
| CS-02 | [Ingest to model to layout pipeline](codescape/02-ingest-model-layout-pipeline.md) | 6 | sequenceDiagram, flowchart | [BASELINE-codescape.md](https://github.com/DreamLab-AI/codescape/blob/d66bcab80fc0ce1f57deb6a0b6fa74e56ee8e298/docs/BASELINE-codescape.md), [ADR-0001-extraction-from-visionclaw.md](https://github.com/DreamLab-AI/codescape/blob/d66bcab80fc0ce1f57deb6a0b6fa74e56ee8e298/docs/adr/ADR-0001-extraction-from-visionclaw.md) | codescape:ADR-0001, visionclaw:ADR-2143 |
| CS-03 | [Server listeners, route surface and XR presence](codescape/03-server-listeners-and-presence.md) | 6 | flowchart, sequenceDiagram | [BASELINE-codescape.md](https://github.com/DreamLab-AI/codescape/blob/a9c407af4fc556b8b054be8858601ed3bdf37ff7/docs/BASELINE-codescape.md), [AGENTS.md](https://github.com/DreamLab-AI/codescape/blob/a9c407af4fc556b8b054be8858601ed3bdf37ff7/AGENTS.md), [ADR-0001-extraction-from-visionclaw.md](https://github.com/DreamLab-AI/codescape/blob/a9c407af4fc556b8b054be8858601ed3bdf37ff7/docs/adr/ADR-0001-extraction-from-visionclaw.md) | codescape:ADR-0001, visionclaw:ADR-2143 |
| CS-04 | [Deploy contract, entrypoint and CI](codescape/04-deploy-contract-and-ci.md) | 6 | flowchart | [README.md](https://github.com/DreamLab-AI/codescape/blob/d66bcab80fc0ce1f57deb6a0b6fa74e56ee8e298/deploy/README.md), [ADR-0001-extraction-from-visionclaw.md](https://github.com/DreamLab-AI/codescape/blob/d66bcab80fc0ce1f57deb6a0b6fa74e56ee8e298/docs/adr/ADR-0001-extraction-from-visionclaw.md) | codescape:ADR-0001, visionclaw:ADR-2143 |

### visioncraft

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| VK-01 | [Crate, skill and contract composition](visioncraft/01-crate-skill-composition-and-contracts.md) | 5 | flowchart | [0001-portable-quality-contract.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/docs/adr/0001-portable-quality-contract.md), [0002-specialist-upstream-boundaries.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/docs/adr/0002-specialist-upstream-boundaries.md), [architecture.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/skills/visioncraft/references/architecture.md) | visioncraft:ADR-0001, visioncraft:ADR-0002 |
| VK-02 | [Method lifecycle from expectation to gate](visioncraft/02-method-lifecycle-expectation-to-gate.md) | 6 | flowchart, sequenceDiagram | [edd.md](https://github.com/DreamLab-AI/visioncraft/blob/952c9d2e443d114a39186e67d6afeaf3fd887d86/skills/visioncraft/references/edd.md), [quality-gates.md](https://github.com/DreamLab-AI/visioncraft/blob/952c9d2e443d114a39186e67d6afeaf3fd887d86/skills/visioncraft/references/quality-gates.md), [0001-portable-quality-contract.md](https://github.com/DreamLab-AI/visioncraft/blob/952c9d2e443d114a39186e67d6afeaf3fd887d86/docs/adr/0001-portable-quality-contract.md) | visioncraft:ADR-0001 |
| VK-03 | [Bounded execution, receipts and the Deepsec adapter](visioncraft/03-execution-evidence-and-security-adapter.md) | 5 | sequenceDiagram, flowchart | [0001-portable-quality-contract.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/docs/adr/0001-portable-quality-contract.md), [0002-specialist-upstream-boundaries.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/docs/adr/0002-specialist-upstream-boundaries.md), [deepsec.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/skills/visioncraft/references/deepsec.md) | visioncraft:ADR-0001, visioncraft:ADR-0002 |
| VK-04 | [CI, release and the Sealmap diagram gate](visioncraft/04-ci-release-and-diagram-gates.md) | 4 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/visioncraft/blob/2c6627ce01d0e68bb0f48fc55a209b2c674716f1/docs/diagrams/README.md), [0001-portable-quality-contract.md](https://github.com/DreamLab-AI/visioncraft/blob/2c6627ce01d0e68bb0f48fc55a209b2c674716f1/docs/adr/0001-portable-quality-contract.md) | visioncraft:ADR-0001, visioncraft:ADR-0002 |
| VK-05 | [Browser WebAssembly default, native runner and host policy](visioncraft/05-browser-wasm-default-and-agentbox-consumption.md) | 3 | flowchart | [browser-wasm.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/skills/visioncraft/references/rust/browser-wasm.md), [ecosystem-agentbox.md](https://github.com/DreamLab-AI/visioncraft/blob/515da140833cdf04cd913b42ee5a16bc544346c9/skills/visioncraft/references/ecosystem-agentbox.md), [ADR-2165-visioncraft-owns-the-portable-quality-method.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/adr/ADR-2165-visioncraft-owns-the-portable-quality-method.md), [visioncraft-consumption.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/developer/visioncraft-consumption.md) | ADR-2165, visioncraft:ADR-0002 |

### prose-sanitiser

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| PS-01 | [The scan pipeline and its exit-code contract](prose-sanitiser/01-the-scan-pipeline-and-exit-codes.md) | 5 | flowchart, sequenceDiagram | [README-CLI.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/266063408b57f52672b5b061491120373d72ffef/README-CLI.md), [README.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/266063408b57f52672b5b061491120373d72ffef/crates/cli/README.md) |  |
| PS-02 | [The website audit and its SSRF filter](prose-sanitiser/02-the-website-audit-and-its-ssrf-filter.md) | 6 | sequenceDiagram, flowchart | [README-CLI.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/266063408b57f52672b5b061491120373d72ffef/README-CLI.md), [UPSTREAM-DELTA.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/266063408b57f52672b5b061491120373d72ffef/docs/UPSTREAM-DELTA.md) |  |
| PS-03 | [The server and its auth and Host checks](prose-sanitiser/03-the-server-auth-and-host-checks.md) | 6 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/b70fc4f5cb64cbc2dd0121ab09bed3fdd3270635/crates/server/README.md), [CHANGELOG.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/b70fc4f5cb64cbc2dd0121ab09bed3fdd3270635/CHANGELOG.md) |  |
| PS-04 | [Script and model directory resolution](prose-sanitiser/04-script-and-model-directory-resolution.md) | 6 | flowchart, sequenceDiagram | [CHANGELOG.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/b70fc4f5cb64cbc2dd0121ab09bed3fdd3270635/CHANGELOG.md), [README.md](https://github.com/DreamLab-AI/prose-sanitiser/blob/b70fc4f5cb64cbc2dd0121ab09bed3fdd3270635/crates/server/README.md) |  |

### diagram-ir

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| DI-01 | [The IR and its input parsers](diagram-ir/01-the-ir-and-its-input-parsers.md) | 6 | classDiagram, flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/diagram-ir/blob/e16337b05952cc90d1d57abdd496ea45a5678f8a/README.md) |  |
| DI-02 | [Analysis, the Markdown digest and the JSON output](diagram-ir/02-analysis-digest-and-json-output.md) | 5 | sequenceDiagram, flowchart | [README.md](https://github.com/DreamLab-AI/diagram-ir/blob/91faeb15ee5747f5637ee3f99f2555b4747546b2/README.md) |  |
| DI-03 | [The self-check and motion-template resolution](diagram-ir/03-the-self-check-and-motion-template-resolution.md) | 5 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/diagram-ir/blob/e16337b05952cc90d1d57abdd496ea45a5678f8a/README.md) |  |
| DI-04 | [Semantic support review](diagram-ir/04-semantic-support-review.md) | 4 | sequenceDiagram, flowchart, stateDiagram-v2 | [README.md](https://github.com/DreamLab-AI/diagram-ir/blob/e16337b05952cc90d1d57abdd496ea45a5678f8a/README.md) |  |

### loom

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| LM-01 | [Workspace composition, the hexagonal ring and the retired Python reference](loom/01-workspace-crates-and-the-hexagonal-ring.md) | 3 | flowchart | [RUST-ARCHITECTURE.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/RUST-ARCHITECTURE.md), [ADR-137-loom-rust-replatform.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/ADR-137-loom-rust-replatform.md) | loom:ADR-136, loom:ADR-137, loom:ADR-140, loom:ADR-141 |
| LM-02 | [Facade boot, bundle activation, the route table and the error map](loom/02-facade-boot-activation-and-routes.md) | 5 | sequenceDiagram, flowchart | [RUST-ARCHITECTURE.md](https://github.com/DreamLab-AI/loom/blob/7350f79ca6f12aa4619b9114796c1a92ec48f5d9/docs/design/RUST-ARCHITECTURE.md), [ADR-135-ontology-loom-node.md](https://github.com/DreamLab-AI/loom/blob/7350f79ca6f12aa4619b9114796c1a92ec48f5d9/docs/design/ADR-135-ontology-loom-node.md), [auth-and-signed-attest.md](https://github.com/DreamLab-AI/loom/blob/7350f79ca6f12aa4619b9114796c1a92ec48f5d9/docs/auth-and-signed-attest.md) | loom:ADR-135, loom:ADR-137, loom:ADR-138, loom:ADR-140, loom:ADR-141 |
| LM-03 | [Retrieval — lexical match, the confidence gate, semantic fusion, SPARQL clamp and the MCP plane](loom/03-retrieval-gate-fusion-and-mcp-plane.md) | 7 | flowchart, sequenceDiagram | [RUST-ARCHITECTURE.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/RUST-ARCHITECTURE.md), [ADR-140-loom-v2-agent-drivable-grounding.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/ADR-140-loom-v2-agent-drivable-grounding.md) | loom:ADR-136, loom:ADR-137, loom:ADR-138, loom:ADR-140 |
| LM-04 | [Chat completions — passthrough, verbatim and delegated serving, the Jev option and the published client](loom/04-chat-completions-serving-modes-and-jev.md) | 5 | flowchart | [ADR-138-confidence-surfacing-contract.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/ADR-138-confidence-surfacing-contract.md), [ADR-139-per-request-scaffold-opt-out.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/ADR-139-per-request-scaffold-opt-out.md), [jev-option.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/jev-option.md) | loom:ADR-135, loom:ADR-138, loom:ADR-139, agentbox:ADR-2084 |
| LM-05 | [Generation lifecycle — nightly build, promotion, the reload tick, start-up fallback and the semantic artefact](loom/05-generation-build-promote-reload-and-fallback.md) | 6 | sequenceDiagram, flowchart, stateDiagram-v2 | [published-generation-reload.md](https://github.com/DreamLab-AI/loom/blob/7350f79ca6f12aa4619b9114796c1a92ec48f5d9/docs/published-generation-reload.md), [ADR-141-loom-consumes-the-vault-build.md](https://github.com/DreamLab-AI/loom/blob/7350f79ca6f12aa4619b9114796c1a92ec48f5d9/docs/design/ADR-141-loom-consumes-the-vault-build.md), [ADR-142-consume-versioned-shared-ontology-contracts.md](https://github.com/DreamLab-AI/loom/blob/7350f79ca6f12aa4619b9114796c1a92ec48f5d9/docs/design/ADR-142-consume-versioned-shared-ontology-contracts.md) | loom:ADR-135, loom:ADR-136, loom:ADR-137, loom:ADR-141, loom:ADR-142 |
| LM-06 | [Deploy image, entrypoint, compose profiles, CI gates and the release identity](loom/06-deploy-image-profiles-ci-and-release-identity.md) | 5 | flowchart | [RUST-ARCHITECTURE.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/RUST-ARCHITECTURE.md), [development-source.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/development-source.md) | loom:ADR-137, loom:ADR-141 |
| LM-07 | [Nightly evaluators, the P1 pilot bench and the research data surface](loom/07-evaluators-bench-and-research-data-surface.md) | 5 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/research/README.md), [PREREGISTRATION.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/bench/p1-pilot/PREREGISTRATION.md), [README.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/README.md) | loom:ADR-138, loom:ADR-140, loom:PRD-025 |

### ontomark-obsidian

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| OO-01 | [Plugin anatomy — module map, load, change relay and unload](ontomark-obsidian/01-plugin-anatomy-and-lifecycle.md) | 4 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/README.md), [ADR-OBS-001-shared-graph.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-001-shared-graph.md), [ADR-OBS-004-in-note-sparql-after-dot-triples.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-004-in-note-sparql-after-dot-triples.md), [ADR-OBS-005-excluded-folders.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-005-excluded-folders.md) | ADR-OBS-001, ADR-OBS-004, ADR-OBS-005 |
| OO-02 | [Commands, views, the graph layout controller and guarded edits](ontomark-obsidian/02-commands-views-and-guarded-edits.md) | 4 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/README.md), [ADR-OBS-001-shared-graph.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-001-shared-graph.md), [desktop-acceptance.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/desktop-acceptance.md) | ADR-OBS-001 |
| OO-03 | [Settings surface — persisted fields, session keys, two renderers and save side effects](ontomark-obsidian/03-settings-surface.md) | 3 | flowchart | [README.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/README.md), [ADR-OBS-003-ingest-action-and-offline-contract.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-003-ingest-action-and-offline-contract.md), [ADR-OBS-005-excluded-folders.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-005-excluded-folders.md) | ADR-OBS-003, ADR-OBS-005 |
| OO-04 | [Engine bridge — envelopes, generation guard, timeouts, restarts and stepped classify](ontomark-obsidian/04-engine-bridge.md) | 5 | flowchart, sequenceDiagram | [README.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/README.md) |  |
| OO-05 | [Network boundary — endpoint policy, the single transport and the Jev decision paths](ontomark-obsidian/05-network-boundary-and-jev.md) | 4 | flowchart | [README.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/README.md), [ADR-OBS-002-assisted-ingest-boundary-and-estate-notes.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-002-assisted-ingest-boundary-and-estate-notes.md), [ADR-OBS-003-ingest-action-and-offline-contract.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/ADR-OBS-003-ingest-action-and-offline-contract.md) | ADR-OBS-002, ADR-OBS-003 |
| OO-06 | [Build, bundle gates, tests, CI, release and the ADR ledger](ontomark-obsidian/06-build-test-ci-and-release.md) | 4 | flowchart | [README.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/README.md), [README.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/adr/README.md), [desktop-acceptance.md](https://github.com/DreamLab-AI/ontomark-obsidian/blob/e1f2e4c85fccb4587f96c07e4fca79014d5a7103/docs/desktop-acceptance.md) | ADR-OBS-001, ADR-OBS-002, ADR-OBS-003 |

### vitrine-object-sidecar

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| VO-01 | [Boundary, file contract and what the CLI actually wires](vitrine-object-sidecar/01-boundary-file-contract-and-code-map.md) | 3 | flowchart | [DESIGN.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/DESIGN.md), [STATE-OF-PLAY.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/STATE-OF-PLAY.md), [adr-001-sidecar-boundary.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/decisions/adr-001-sidecar-boundary.md) | vitrine-object-sidecar:ADR-001, vitrine-object-sidecar:ADR-002, vitrine-object-sidecar:DDD-001 |
| VO-02 | [CLI, stage driver and configuration surface](vitrine-object-sidecar/02-cli-stage-driver-and-config-surface.md) | 3 | sequenceDiagram, flowchart | [DESIGN.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/DESIGN.md), [README.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/README.md) | vitrine-object-sidecar:DDD-001 |
| VO-03 | [Identify (GroundingDINO to SAM 3.1) and the rectified pixel domain](vitrine-object-sidecar/03-identify-and-rectify.md) | 3 | sequenceDiagram, flowchart | [DESIGN.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/4c8b8b4e3b84d5fab8a9af2dcc3458197dadd8f0/docs/DESIGN.md), [adr-003-carve-emplace-texture.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/4c8b8b4e3b84d5fab8a9af2dcc3458197dadd8f0/docs/decisions/adr-003-carve-emplace-texture.md) | vitrine-object-sidecar:ADR-002, vitrine-object-sidecar:ADR-003 |
| VO-04 | [Visibility-aware carve, from 2D masks to per-object Gaussian subsets](vitrine-object-sidecar/04-visibility-aware-carve.md) | 3 | flowchart | [adr-003-carve-emplace-texture.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/4c8b8b4e3b84d5fab8a9af2dcc3458197dadd8f0/docs/decisions/adr-003-carve-emplace-texture.md), [DESIGN.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/4c8b8b4e3b84d5fab8a9af2dcc3458197dadd8f0/docs/DESIGN.md) | vitrine-object-sidecar:ADR-003 |
| VO-05 | [Seed selection, the Lane-A generation subprocess and the bake-off evidence](vitrine-object-sidecar/05-seed-lane-a-generation-and-bake-off.md) | 3 | flowchart, sequenceDiagram | [adr-002-bakeoff-lanes-and-licences.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/decisions/adr-002-bakeoff-lanes-and-licences.md), [DESIGN.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/DESIGN.md) | vitrine-object-sidecar:ADR-002 |
| VO-06 | [Emplacement, real-frame texture bake and the composed scene](vitrine-object-sidecar/06-emplace-texture-bake-and-composed-scene.md) | 3 | flowchart | [adr-003-carve-emplace-texture.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/decisions/adr-003-carve-emplace-texture.md), [DESIGN.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/DESIGN.md) | vitrine-object-sidecar:ADR-003 |
| VO-07 | [objects.json (vitrine/object/1), its validator and checkpoint lineage](vitrine-object-sidecar/07-objects-json-schema-and-lineage.md) | 3 | classDiagram, flowchart | [ddd-001-domain-model.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/decisions/ddd-001-domain-model.md), [DESIGN.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/8011b32a57d183dd40af38fcf7bfcf952167603d/docs/DESIGN.md) | vitrine-object-sidecar:DDD-001, vitrine-object-sidecar:ADR-002 |
| VO-08 | [Test tiers, environment, evidence tools and the closeout report build](vitrine-object-sidecar/08-tests-environment-and-closeout-evidence.md) | 4 | flowchart | [README.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/4c8b8b4e3b84d5fab8a9af2dcc3458197dadd8f0/README.md), [RESULTS.md](https://github.com/DreamLab-AI/vitrine-object-sidecar/blob/4c8b8b4e3b84d5fab8a9af2dcc3458197dadd8f0/smoke/RESULTS.md) | vitrine-object-sidecar:PRD-001 |

### thg-world-record-attempt

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| TH-01 | [Repository anatomy, external boundaries and the absent build path](thg-world-record-attempt/01-repository-anatomy-and-boundaries.md) | 3 | flowchart | [README.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/9647b5e92c8fc386b8238688319df07dee4c1da6/README.md) |  |
| TH-02 | [The campaign phase record against the committed code](thg-world-record-attempt/02-campaign-phase-record-versus-code.md) | 3 | flowchart | [README.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/e79525441acff60a4e3ca4a0c1111535a39cc1e9/README.md), [campaign-generator-v3.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/e79525441acff60a4e3ca4a0c1111535a39cc1e9/docs/prd/campaign-generator-v3.md) |  |
| TH-03 | [Gemini image scripts, scene clean, composites, riffs and repose](thg-world-record-attempt/03-gemini-image-scripts.md) | 3 | sequenceDiagram, flowchart | [README.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/9647b5e92c8fc386b8238688319df07dee4c1da6/README.md) |  |
| TH-04 | [Local Flux 2 generation through ComfyUI and the committed workflow files](thg-world-record-attempt/04-local-flux2-via-comfyui.md) | 3 | sequenceDiagram, flowchart | [AGENT_NOTICE.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/9647b5e92c8fc386b8238688319df07dee4c1da6/configs/AGENT_NOTICE.md) |  |
| TH-05 | [Veo branded films, the generator and the separate poller](thg-world-record-attempt/05-veo-branded-films.md) | 3 | sequenceDiagram, flowchart | [README.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/9647b5e92c8fc386b8238688319df07dee4c1da6/README.md) |  |
| TH-06 | [VFX tracking pipeline v2, steps, clients and the Hunyuan3D graph](thg-world-record-attempt/06-vfx-pipeline-orchestration.md) | 4 | flowchart, sequenceDiagram | [PRD-vfx-object-tracking.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/e79525441acff60a4e3ca4a0c1111535a39cc1e9/docs/PRD-vfx-object-tracking.md) |  |
| TH-07 | [The VFX render scripts that made the committed composite, and the test suite](thg-world-record-attempt/07-vfx-render-scripts-and-tests.md) | 3 | flowchart | [PRD-vfx-object-tracking.md](https://github.com/DreamLab-AI/THG-world-record-attempt/blob/e79525441acff60a4e3ca4a0c1111535a39cc1e9/docs/PRD-vfx-object-tracking.md) |  |

### wasmvowl

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| WV-01 | [Repository anatomy, entry points and the status record](wasmvowl/01-repository-anatomy-and-status.md) | 3 | flowchart | [README.md](https://github.com/DreamLab-AI/WasmVOWL/blob/bc3f841a74577e6402607b86e82cd1b1a2b9e473/README.md), [ADR-001-explorer-consumer-contract-closeout.md](https://github.com/DreamLab-AI/WasmVOWL/blob/bc3f841a74577e6402607b86e82cd1b1a2b9e473/docs/adr/ADR-001-explorer-consumer-contract-closeout.md) | WasmVOWL:ADR-001 |
| WV-02 | [Modern explorer runtime - load, store, scene, camera and controls](wasmvowl/02-modern-explorer-runtime.md) | 5 | sequenceDiagram, flowchart | [CLAUDE.md](https://github.com/DreamLab-AI/WasmVOWL/blob/2bb54b3ee2dc3a7eda34b60d9f08fdb0fb535aab/CLAUDE.md), [ADR-001-explorer-consumer-contract-closeout.md](https://github.com/DreamLab-AI/WasmVOWL/blob/2bb54b3ee2dc3a7eda34b60d9f08fdb0fb535aab/docs/adr/ADR-001-explorer-consumer-contract-closeout.md) | WasmVOWL:ADR-001 |
| WV-03 | [Ontology input, the owl2vowl normaliser and the NggExplorer layout boundary](wasmvowl/03-ontology-input-and-engine-boundary.md) | 4 | flowchart, sequenceDiagram | [ADR-001-explorer-consumer-contract-closeout.md](https://github.com/DreamLab-AI/WasmVOWL/blob/2bb54b3ee2dc3a7eda34b60d9f08fdb0fb535aab/docs/adr/ADR-001-explorer-consumer-contract-closeout.md) | WasmVOWL:ADR-001 |
| WV-04 | [Build, test, CI and deploy surface](wasmvowl/04-build-test-ci-and-deploy.md) | 3 | flowchart | [README.md](https://github.com/DreamLab-AI/WasmVOWL/blob/2bb54b3ee2dc3a7eda34b60d9f08fdb0fb535aab/README.md), [README.md](https://github.com/DreamLab-AI/WasmVOWL/blob/2bb54b3ee2dc3a7eda34b60d9f08fdb0fb535aab/tests/README.md), [ADR-001-explorer-consumer-contract-closeout.md](https://github.com/DreamLab-AI/WasmVOWL/blob/2bb54b3ee2dc3a7eda34b60d9f08fdb0fb535aab/docs/adr/ADR-001-explorer-consumer-contract-closeout.md) | WasmVOWL:ADR-001 |
| WV-05 | [Legacy WebVOWL - bundle, loading paths, parse, notation, menus and editor](wasmvowl/05-legacy-webvowl.md) | 6 | flowchart, sequenceDiagram | [CLAUDE.md](https://github.com/DreamLab-AI/WasmVOWL/blob/bc3f841a74577e6402607b86e82cd1b1a2b9e473/CLAUDE.md), [README.md](https://github.com/DreamLab-AI/WasmVOWL/blob/bc3f841a74577e6402607b86e82cd1b1a2b9e473/README.md) |  |

### estate

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| ES-04 | [did:nostr identity mesh — signing, verification, custody](estate/04-identity-mesh-did-nostr.md) | 5 | sequenceDiagram, flowchart | [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/IDENTITY-authority-chain.md), [INGRESS-identity.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/INGRESS-identity.md), [BASELINE-container.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/BASELINE-container.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/SECURITY-profiles.md) | agentbox:ADR-2153, agentbox:ADR-2042, agentbox:ADR-2098, agentbox:ADR-2101, agentbox:ADR-2033, agentbox:ADR-2002, agentbox:ADR-2009, agentbox:ADR-2010, agentbox:ADR-2011, agentbox:ADR-2013, agentbox:ADR-2026 |
| ES-07 | [RuVector memory and embedding estate](estate/07-memory-and-embedding-estate.md) | 6 | flowchart, sequenceDiagram | [single-owner-memory-pool.md](https://github.com/DreamLab-AI/stratum/blob/c164cb2aed42ae4207ba0bafa2a6151f1bcd039f/docs/design/single-owner-memory-pool.md), [LEARNING-memory.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/LEARNING-memory.md), [DATA-authority-erasure.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/DATA-authority-erasure.md) | agentbox:ADR-2201, visionclaw:ADR-2133, agentbox:ADR-2014, agentbox:ADR-2015, agentbox:ADR-2016, agentbox:ADR-2082 |
| ES-08 | [Solid-pod estate — four deployments, write identity, access control](estate/08-solid-pod-estate.md) | 12 | sequenceDiagram, classDiagram, flowchart, stateDiagram-v2 | [BASELINE-container.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/BASELINE-container.md), [DATA-authority-erasure.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/DATA-authority-erasure.md), [INGRESS-identity.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/INGRESS-identity.md) | agentbox:ADR-2139, solid-pod-rs:ADR-2008, agentbox:ADR-2145, visionflow:ADR-2019, nostr-rust-forum:ADR-2012, agentbox:ADR-2096, agentbox:ADR-2099, agentbox:ADR-2102, visionclaw:ADR-2111, visionclaw:ADR-2015, visionclaw:ADR-2016, visionclaw:ADR-2017, visionclaw:ADR-2064, visionclaw:ADR-2068, visionclaw:ADR-2106, agentbox:ADR-2064 |
| ES-09 | [Build, deploy and CI estate — source to running container, every gate](estate/09-build-deploy-and-ci-estate.md) | 13 | flowchart, sequenceDiagram, stateDiagram-v2 | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md), [BASELINE-container.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/BASELINE-container.md) | agentbox:ADR-2153, visionclaw:ADR-2148, visionclaw:ADR-2147, visionclaw:ADR-2143, visionclaw:ADR-2008, visionclaw:ADR-2037, agentbox:ADR-2013, agentbox:ADR-2028, agentbox:ADR-2039, agentbox:ADR-2056, agentbox:ADR-2082, agentbox:ADR-2083, agentbox:ADR-2085, agentbox:ADR-2091, agentbox:ADR-2092, agentbox:ADR-2093, agentbox:ADR-2094, visionclaw:ADR-2086, visionclaw:ADR-2119, agentbox:ADR-2122 |
| ES-10 | [Deployment and security profiles across the estate](estate/10-deployment-and-security-profiles.md) | 8 | sequenceDiagram, flowchart, stateDiagram-v2 | [SECURITY-profiles.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/SECURITY-profiles.md), [SECURITY-profiles.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/SECURITY-profiles.md), [agentbox-retirement.md](https://github.com/DreamLab-AI/stratum/blob/c164cb2aed42ae4207ba0bafa2a6151f1bcd039f/docs/design/agentbox-retirement.md), [INGRESS-identity.md](https://github.com/DreamLab-AI/agentbox/blob/59b1aca1cc3541b767872ecbc161c89e65d6ebca/docs/INGRESS-identity.md), [IDENTITY-authority-chain.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/IDENTITY-authority-chain.md) | agentbox:ADR-2139, agentbox:ADR-2098, agentbox:ADR-2101, agentbox:ADR-2122, agentbox:ADR-2153, visionclaw:ADR-2003, visionclaw:ADR-2010, visionclaw:ADR-2012, agentbox:ADR-2012, agentbox:ADR-2013, visionclaw:ADR-2026, visionclaw:ADR-2027, agentbox:ADR-2027, visionclaw:ADR-2037, visionclaw:ADR-2038, visionclaw:ADR-2039, agentbox:ADR-2062, visionclaw:ADR-2086, visionclaw:ADR-2087, visionclaw:ADR-2119 |
| ES-11 | [Publishing axis — corpus, bundle and kit edges the other estate topics do not own](estate/11-publishing-axis.md) | 4 | flowchart, sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/BASELINE-architecture.md), [repository-map.md](../../docs/architecture/repository-map.md) | visionclaw:ADR-2147 |
| ES-12 | [The Loom evaluation and its preregistration](estate/12-loom-evaluation-and-preregistration.md) | 9 | flowchart, stateDiagram-v2, sequenceDiagram | [LOOM-POSITIONING.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/LOOM-POSITIONING.md), [PRD-025-ontology-loom-and-connector-platform.md](https://github.com/DreamLab-AI/loom/blob/a5413c1ea342e051be0390e23993b95fd117c1b4/docs/design/PRD-025-ontology-loom-and-connector-platform.md) | loom:ADR-138, loom:ADR-139, loom:ADR-140, loom:PRD-025, loom:PRD-028, agentbox:ADR-2023, agentbox:ADR-2084, agentbox:ADR-2095 |
| ES-14 | [Agent-event path now — VisionClaw ingest with no producer, beams, legacy MCP paths and the management API with no counterpart](estate/14-agent-events-visionclaw-ingest-no-producer.md) | 6 | sequenceDiagram, classDiagram, flowchart | [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/PROTOCOL-registry.md), [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/3105227a63aa4f6ce8226af5844e504ad4e14bb1/docs/GPU-wire-abi.md) | visionclaw:ADR-2142, visionclaw:ADR-2020, visionclaw:ADR-2083, visionclaw:ADR-2084, visionclaw:ADR-2085, visionclaw:ADR-2088, visionclaw:ADR-2089, visionclaw:ADR-2090, visionclaw:ADR-2091 |
| ES-15 | [Cross-repo contract now — VisionClaw identifiers, the vendored Agentbox kind policy, forum governance kinds, and where settlement went](estate/15-federation-contract-visionclaw-forum-stratum.md) | 5 | flowchart, sequenceDiagram | [IDENTIFIER-taxonomy.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/IDENTIFIER-taxonomy.md), [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/PROTOCOL-registry.md) | visionclaw:ADR-2023, visionclaw:ADR-2025, visionclaw:ADR-2111, visionflow:ADR-2012, nostr-rust-forum:ADR-2012 |
| ES-16 | [Estate topology after Agentbox — the Stratum node, VisionClaw's stack, the forum on Workers, the Loom, the roster](estate/16-estate-topology-stratum.md) | 10 | flowchart, sequenceDiagram | [ADR-2026-agentbox-to-stratum.md](../../docs/adr/ADR-2026-agentbox-to-stratum.md), [ADR.md](https://github.com/DreamLab-AI/stratum/blob/76de8fc0bb927991114d760a21ddc57ab3edd379/docs/design/ADR.md), [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301/docs/BASELINE-architecture.md) | visionflow:ADR-2026, visionclaw:ADR-2027, visionclaw:ADR-2114, visionclaw:ADR-2119, visionclaw:ADR-2143 |
| ES-17 | [Ontology Loom behind the Stratum gateway, and the email path that has no successor](estate/17-ontology-loom-and-the-stratum-door.md) | 8 | flowchart, sequenceDiagram, stateDiagram-v2 | [gateway-tools.md](https://github.com/DreamLab-AI/stratum/blob/76de8fc0bb927991114d760a21ddc57ab3edd379/docs/design/gateway-tools.md), [ADR-140-loom-v2-agent-drivable-grounding.md](https://github.com/DreamLab-AI/loom/blob/7350f79ca6f12aa4619b9114796c1a92ec48f5d9/docs/design/ADR-140-loom-v2-agent-drivable-grounding.md) | stratum:D27, loom:ADR-140, loom:ADR-142 |
| ES-21 | [Stratum build, images and CI — what replaced the Agentbox flake, its workflows and its submodule pin](estate/21-stratum-build-images-and-ci.md) | 5 | flowchart | [README.md](https://github.com/DreamLab-AI/stratum/blob/76de8fc0bb927991114d760a21ddc57ab3edd379/deploy/README.md), [agentbox-retirement.md](https://github.com/DreamLab-AI/stratum/blob/76de8fc0bb927991114d760a21ddc57ab3edd379/docs/design/agentbox-retirement.md) |  |
| ES-23 | [Governed change across the estate — the human-signed decision, where it binds and where it does not](estate/23-governed-change-across-the-estate.md) | 2 | flowchart | [README.md](../../README.md), [current-focus.md](../../docs/current-focus.md), [ADR-2010-durable-governance-outcome-receipts.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2010-durable-governance-outcome-receipts.md), [ADR-2011-operator-task-properties-set-the-escalation-boundary.md](https://github.com/DreamLab-AI/nostr-rust-forum/blob/9b551c1d4419f26fb6258607ea81ca5f2657216e/docs/adr/ADR-2011-operator-task-properties-set-the-escalation-boundary.md) | visionflow:ADR-2010, visionflow:ADR-2011, visionflow:ADR-2026, nostr-rust-forum:ADR-2010, nostr-rust-forum:ADR-2011, nostr-rust-forum:ADR-2013, visionclaw:ADR-2110, visionclaw:ADR-2006 |
| ES-24 | [VisionClaw CI, publication, XR builds and ADR checks](estate/24-ci-and-publication-gates.md) | 4 | sequenceDiagram | [BASELINE-architecture.md](https://github.com/DreamLab-AI/VisionClaw/blob/955f9744d9598780c24da77488fbbe5e2079f201/docs/BASELINE-architecture.md) | visionclaw:ADR-2007, visionclaw:ADR-2037, visionclaw:ADR-2086, visionclaw:ADR-2113, visionclaw:ADR-2119 |
| ES-90 | [Supporting repositories, evidence boundaries and closeout admission](estate/90-evidence-and-supporting-repositories.md) | 3 | flowchart, sequenceDiagram | [ADR-2007-estate-closeout-evidence-roadmap.md](../../docs/adr/ADR-2007-estate-closeout-evidence-roadmap.md), [repository-map.md](../../docs/architecture/repository-map.md) | visionflow:ADR-2020, visionflow:ADR-2004, visionflow:ADR-2006, visionflow:ADR-2007, dream-machine:ADR-0003, dream-machine:ADR-0005, dream-machine:ADR-0006, dream-machine:ADR-0007, WasmVOWL:ADR-001 |
| ES-91 | [Tooling, data products and execution boundaries across supporting packages](estate/91-supporting-code-boundaries.md) | 5 | flowchart |  |  |

### estate-today

| ID | Topic | Diagrams | Kinds | Governing | ADRs |
|----|-------|----------|-------|-----------|------|
| ET-01 | [The golden thread end to end, as built on 21 December 2026](estate-today/01-the-golden-thread.md) | 4 | sequenceDiagram, flowchart | [README.md](../../README.md), [README.md](../../docs/open-work/README.md) | visionflow:ADR-2010, visionflow:ADR-2011, visionflow:ADR-2026, nostr-rust-forum:ADR-2010, visionclaw:ADR-2110 |
| ET-02 | [The life of a decision in VisionClaw, from its transition table](estate-today/02-the-life-of-a-decision.md) | 3 | stateDiagram-v2, flowchart, sequenceDiagram | [README.md](../../README.md) | visionclaw:ADR-2110 |
| ET-03 | [How the forum relay admits a governance event, and when one has taken effect](estate-today/03-forum-governance-ingress.md) | 3 | flowchart, sequenceDiagram | [README.md](../../README.md) | nostr-rust-forum:ADR-2010, nostr-rust-forum:ADR-2011 |
| ET-04 | [The NIP-98 replay guard in solid-pod-rs](estate-today/04-nip98-replay-guard.md) | 3 | flowchart, sequenceDiagram | [README.md](../../README.md) | solid-pod-rs:ADR-2006 |
| ET-05 | [Publishing the corpus, and what stops a publication](estate-today/05-publishing-the-corpus.md) | 2 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) |  |
| ET-06 | [One Nostr key across the forum, pods, Stratum, VisionClaw and the headset](estate-today/06-one-key.md) | 2 | flowchart | [identity-spine.md](../../docs/protocol/identity-spine.md) | visionflow:ADR-2026 |
| ET-07 | [The Stratum topology that replaced Agentbox](estate-today/07-stratum-in-place-of-agentbox.md) | 4 | flowchart, sequenceDiagram | [ADR-2026-agentbox-to-stratum.md](../../docs/adr/ADR-2026-agentbox-to-stratum.md), [agentbox-to-stratum.md](../../docs/diagrams/agentbox-to-stratum.md) | visionflow:ADR-2026 |
| ET-08 | [Which release each repository pins, and the order a release must travel](estate-today/08-pins-and-release-order.md) | 2 | flowchart | [compatibility-matrix.md](../../docs/architecture/compatibility-matrix.md) |  |
| ET-09 | [The shared test corpora, and who runs them](estate-today/09-shared-test-corpora.md) | 1 | flowchart | [compatibility-matrix.md](../../docs/architecture/compatibility-matrix.md) |  |
| ET-10 | [VisionClaw decisions, from an opened case to a pull request](estate-today/10-visionclaw-decisions.md) | 4 | sequenceDiagram, flowchart | [gates.md](../../docs/engineering/gates.md) |  |
| ET-11 | [VisionClaw sign-in, roles, and integrations that are off until configured](estate-today/11-visionclaw-access.md) | 5 | flowchart | [gates.md](../../docs/engineering/gates.md) |  |
| ET-12 | [The forum relay's schema, deletion, retention and zone key rules](estate-today/12-forum-relay.md) | 6 | flowchart, sequenceDiagram | [gates.md](../../docs/engineering/gates.md) |  |
| ET-13 | [The forum's crates, client session checks, and gates without Agentbox](estate-today/13-forum-crates-and-clients.md) | 5 | flowchart | [compatibility-matrix.md](../../docs/architecture/compatibility-matrix.md) |  |
| ET-14 | [How ontomark builds the public corpus](estate-today/14-ontomark-build.md) | 5 | flowchart | [sovereign-corpus-contracts.md](../../docs/engineering/sovereign-corpus-contracts.md) |  |
| ET-15 | [How the DreamLab website and forum are deployed](estate-today/15-website-deployment.md) | 5 | flowchart | [gates.md](../../docs/engineering/gates.md) |  |
| ET-16 | [VisionFlow's own gates](estate-today/16-visionflow-gates.md) | 7 | flowchart | [gates.md](../../docs/engineering/gates.md), [adr-status-contract.md](../../docs/architecture/adr-status-contract.md) | visionflow:ADR-2026 |
| ET-17 | [The Loom's ledger rules and pins, and how Stratum's images are pinned](estate-today/17-loom-and-stratum-images.md) | 3 | flowchart | [compatibility-matrix.md](../../docs/architecture/compatibility-matrix.md) |  |
| ET-18 | [VisionClaw visualisation across desktop, XR, GPU physics and shared rooms](estate-today/18-visionclaw-visualisation.md) | 4 | flowchart, sequenceDiagram | [GPU-wire-abi.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/GPU-wire-abi.md), [XR-client.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/XR-client.md), [PROTOCOL-registry.md](https://github.com/DreamLab-AI/VisionClaw/blob/6a262f1b40a553fc481c44ada9e4081479c93628/docs/PROTOCOL-registry.md) | ADR-2135, ADR-2140, ADR-2141, ADR-2158, ADR-2159, ADR-2164, ADR-2166, ADR-2169, ADR-2170, ADR-2172, ADR-2178, ADR-2179, ADR-2181, ADR-2182, ADR-2183, ADR-2184, ADR-2185, ADR-2186, ADR-2188, ADR-2189, ADR-2191, ADR-2206, ADR-2237, ADR-2239, ADR-2240, ADR-2241, ADR-2242, ADR-2243, ADR-2244, ADR-2252, ADR-2255, ADR-2256, ADR-2260, ADR-2262, ADR-2263, ADR-2264, ADR-2268, ADR-2269, ADR-2270, ADR-2271, ADR-2272, ADR-2273 |

### Panel aliases

An old panel ID followed to the panel that now holds it.

| Old ID | Now | Declared in |
|--------|-----|-------------|
| `DE-01.2` | [DE-01.3](dream-engine/01-crates-licence-boundary-and-estate-status.md#de-013-dream-core-050-the-head-pin-ships-under-a-breaking-version) | DE-01 |
| `DE-04.3` | [DE-04.4](dream-engine/04-forge-and-seam-contracts.md#de-044-the-head-pin-reaches-the-estate-050-published-and-adopted) | DE-04 |
| `DW-01.5` | [DW-01.10](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md#dw-0110-kit-source-and-library-pins) | DW-01 |
| `DW-01.6` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `DW-01.8` | [DW-01.11](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md#dw-0111-external-estate-authority-map-at-4673039) | DW-01 |
| `DW-01.9` | [DW-01.10](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md#dw-0110-kit-source-and-library-pins) | DW-01 |
| `DW-03.3` | [ET-15.2](estate-today/15-website-deployment.md#et-152-administrators-and-zones-as-the-records-now-state-them) | ET-15 |
| `DW-03.4` | [ET-15.2](estate-today/15-website-deployment.md#et-152-administrators-and-zones-as-the-records-now-state-them) | ET-15 |
| `DW-03.8` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `DW-03.10` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `DW-03.13` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `DW-03.14` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `DW-05.1` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `DW-05.3` | [ET-15.3](estate-today/15-website-deployment.md#et-153-the-two-pin-checks-do-not-check-the-same-thing) | ET-15 |
| `DW-05.4` | [ET-15.3](estate-today/15-website-deployment.md#et-153-the-two-pin-checks-do-not-check-the-same-thing) | ET-15 |
| `DW-05.8` | [DW-01.10](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md#dw-0110-kit-source-and-library-pins) | DW-05 |
| `DW-05.9` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `DW-05.10` | [DW-01.10](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md#dw-0110-kit-source-and-library-pins) | DW-05 |
| `DW-05.11` | [DW-01.10](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md#dw-0110-kit-source-and-library-pins) | DW-05 |
| `DW-05.12` | [DW-01.10](dreamlab-ai-website/01-repo-composition-and-deploy-topology.md#dw-0110-kit-source-and-library-pins) | DW-05 |
| `DW-06.6` | [ET-15.2](estate-today/15-website-deployment.md#et-152-administrators-and-zones-as-the-records-now-state-them) | ET-15 |
| `DW-06.7` | [ET-15.2](estate-today/15-website-deployment.md#et-152-administrators-and-zones-as-the-records-now-state-them) | ET-15 |
| `DW-06.8` | [DW-06.14](dreamlab-ai-website/06-content-pipeline-and-invariants-register.md#dw-0614-readme-feature-claims-and-the-kit-pin-the-readme-defers-to-at-4673039) | DW-06 |
| `DW-06.9` | [DW-06.13](dreamlab-ai-website/06-content-pipeline-and-invariants-register.md#dw-0613-known-divergences-doc-drift-register-at-4673039-d9-d22) | DW-06 |
| `DW-06.10` | [DW-06.14](dreamlab-ai-website/06-content-pipeline-and-invariants-register.md#dw-0614-readme-feature-claims-and-the-kit-pin-the-readme-defers-to-at-4673039) | DW-06 |
| `DW-06.11` | [DW-06.13](dreamlab-ai-website/06-content-pipeline-and-invariants-register.md#dw-0613-known-divergences-doc-drift-register-at-4673039-d9-d22) | DW-06 |
| `DW-06.12` | [DW-06.13](dreamlab-ai-website/06-content-pipeline-and-invariants-register.md#dw-0613-known-divergences-doc-drift-register-at-4673039-d9-d22) | DW-06 |
| `DW-07.3` | [ET-15.4](estate-today/15-website-deployment.md#et-154-operator-jobs-have-no-default-home) | ET-15 |
| `DW-07.5` | [ET-15.4](estate-today/15-website-deployment.md#et-154-operator-jobs-have-no-default-home) | ET-15 |
| `DW-08.1` | [ET-15.4](estate-today/15-website-deployment.md#et-154-operator-jobs-have-no-default-home) | ET-15 |
| `DW-10.1` | [ET-15.5](estate-today/15-website-deployment.md#et-155-the-poker-house-seat) | ET-15 |
| `DW-10.2` | [ET-15.5](estate-today/15-website-deployment.md#et-155-the-poker-house-seat) | ET-15 |
| `DW-10.3` | [DW-13.2](dreamlab-ai-website/13-poker-operator-alerts-and-the-de31aaa-pin.md#dw-132-hands-and-payouts-are-saved-before-anything-leaves-and-alerts-can-reach-an-operator-by-dm) | DW-13 |
| `DW-10.4` | [DW-12.4](dreamlab-ai-website/12-poker-settlement-repairs.md#dw-124-the-members-payment-is-bound-to-the-replay-and-the-table-they-chose) | DW-12 |
| `DW-12.1` | [ET-15.5](estate-today/15-website-deployment.md#et-155-the-poker-house-seat) | ET-15 |
| `DW-12.2` | [ET-15.5](estate-today/15-website-deployment.md#et-155-the-poker-house-seat) | ET-15 |
| `DW-12.3` | [DW-13.2](dreamlab-ai-website/13-poker-operator-alerts-and-the-de31aaa-pin.md#dw-132-hands-and-payouts-are-saved-before-anything-leaves-and-alerts-can-reach-an-operator-by-dm) | DW-13 |
| `DW-13.1` | [ET-15.5](estate-today/15-website-deployment.md#et-155-the-poker-house-seat) | ET-15 |
| `DW-13.3` | [ET-15.5](estate-today/15-website-deployment.md#et-155-the-poker-house-seat) | ET-15 |
| `ES-01.1` | [ES-16.1](estate/16-estate-topology-stratum.md#es-161-substrate-map-the-repositories-the-estate-topology-draws-today) | ES-16 |
| `ES-01.2` | [ES-16.8](estate/16-estate-topology-stratum.md#es-168-the-loom-and-its-model-path-faade-ports-and-the-stratum-gateway-routes) | ES-16 |
| `ES-01.3` | [ES-16.2](estate/16-estate-topology-stratum.md#es-162-a-stratum-node-project-services-ports-and-networks-in-deploycomposeyml) | ES-16 |
| `ES-01.4` | [ES-16.6](estate/16-estate-topology-stratum.md#es-166-visionclaws-network-and-volumes-and-the-agentbox-names-it-still-carries) | ES-16 |
| `ES-01.5` | [ES-16.3](estate/16-estate-topology-stratum.md#es-163-overlays-and-the-tenant-project-which-file-adds-what) | ES-16 |
| `ES-01.6` | [ES-16.9](estate/16-estate-topology-stratum.md#es-169-repositories-on-disk-the-projects-layout-what-is-a-submodule-what-is-a-stub) | ES-16 |
| `ES-01.7` | [ES-16.10](estate/16-estate-topology-stratum.md#es-1610-the-mcp-hub-is-not-a-boot-order-dependency-the-dependency-now-runs-from-the-projector-to-the-hub) | ES-16 |
| `ES-01.8` | [ES-16.11](estate/16-estate-topology-stratum.md#es-1611-governing-documents-what-governs-the-estate-topology-now) | ES-16 |
| `ES-02.1` | [ES-14.1](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-141-ingest-with-no-producer-wssagent-events-auth-envelope-validation-and-hub-publish) | ES-14 |
| `ES-02.2` | [ES-14.1](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-141-ingest-with-no-producer-wssagent-events-auth-envelope-validation-and-hub-publish) | ES-14 |
| `ES-02.3` | [ES-14.2](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-142-canonical-wire-envelope-agentactionnotification-agentactionenvelope) | ES-14 |
| `ES-02.4` | [ES-14.3](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-143-hub-fan-out-and-beam-coalescing-backpressure-to-clientcoordinatoractor) | ES-14 |
| `ES-02.5` | [ES-14.4](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-144-binary-wire-0x23-agentaction-single-event-and-batch-layout) | ES-14 |
| `ES-02.6` | [ES-14.5](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-145-client-render-decode-beam-store-divergence-beamgluon-vs-classcharge) | ES-14 |
| `ES-02.8` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-02.9` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-02.10` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-02.11` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-02.12` | [ES-14.10](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-1410-colloquy-kinds-38410-38415-in-the-hosts-own-table) | ES-14 |
| `ES-03.1` | [ES-14.2](estate/14-agent-events-visionclaw-ingest-no-producer.md#es-142-canonical-wire-envelope-agentactionnotification-agentactionenvelope) | ES-14 |
| `ES-03.2` | [ES-15.1](estate/15-federation-contract-visionclaw-forum-stratum.md#es-151-visionclaw-urnvisionclaw-grammar-at-a33927b-7-kinds-plus-did-no-agent-kind) | ES-15 |
| `ES-03.3` | [ES-15.4](estate/15-federation-contract-visionclaw-forum-stratum.md#es-154-what-crosses-between-repositories-now) | ES-15 |
| `ES-03.4` | [ES-15.2](estate/15-federation-contract-visionclaw-forum-stratum.md#es-152-crossfromagentbox-at-a33927b-a-closed-map-read-from-a-vendored-artefact) | ES-15 |
| `ES-03.5` | [ES-15.2](estate/15-federation-contract-visionclaw-forum-stratum.md#es-152-crossfromagentbox-at-a33927b-a-closed-map-read-from-a-vendored-artefact) | ES-15 |
| `ES-03.6` | [ES-15.3](estate/15-federation-contract-visionclaw-forum-stratum.md#es-153-content-address-byte-identity-visionclaw-half-only) | ES-15 |
| `ES-03.7` | [ES-15.4](estate/15-federation-contract-visionclaw-forum-stratum.md#es-154-what-crosses-between-repositories-now) | ES-15 |
| `ES-03.8` | [ES-15.4](estate/15-federation-contract-visionclaw-forum-stratum.md#es-154-what-crosses-between-repositories-now) | ES-15 |
| `ES-03.9` | [ES-15.4](estate/15-federation-contract-visionclaw-forum-stratum.md#es-154-what-crosses-between-repositories-now) | ES-15 |
| `ES-03.10` | [ES-15.4](estate/15-federation-contract-visionclaw-forum-stratum.md#es-154-what-crosses-between-repositories-now) | ES-15 |
| `ES-03.11` | [ES-15.5](estate/15-federation-contract-visionclaw-forum-stratum.md#es-155-sovereign-settlement-decision-records-moved-in-estate-echoes-remain-proposed) | ES-15 |
| `ES-03.12` | [ES-15.5](estate/15-federation-contract-visionclaw-forum-stratum.md#es-155-sovereign-settlement-decision-records-moved-in-estate-echoes-remain-proposed) | ES-15 |
| `ES-04.1` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-04.4` | [ES-04.10](estate/04-identity-mesh-did-nostr.md#es-0410-pod-write-by-a-job-the-signer-not-the-proxy-holds-the-key) | ES-04 |
| `ES-04.5` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `ES-04.6` | [ES-04.12](estate/04-identity-mesh-did-nostr.md#es-0412-session-mirror-no-successor-federation-wraps-remain) | ES-04 |
| `ES-04.7` | [ES-04.13](estate/04-identity-mesh-did-nostr.md#es-0413-key-separation-independent-keys-in-stratum-derived-families-not-built) | ES-04 |
| `ES-04.8` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-04.11` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `ES-05.2` | [ET-01.1](estate-today/01-the-golden-thread.md#et-011-from-proposal-to-verified-change-step-by-step) | ET-01 |
| `ES-05.6` | [ES-23.9](estate/23-governed-change-across-the-estate.md#es-239-the-agentbox-parts-of-the-old-loop-and-what-replaced-each) | ES-23 |
| `ES-05.7` | [ES-23.9](estate/23-governed-change-across-the-estate.md#es-239-the-agentbox-parts-of-the-old-loop-and-what-replaced-each) | ES-23 |
| `ES-05.8` | [ET-01.1](estate-today/01-the-golden-thread.md#et-011-from-proposal-to-verified-change-step-by-step) | ET-01 |
| `ES-05.9` | [ES-23.9](estate/23-governed-change-across-the-estate.md#es-239-the-agentbox-parts-of-the-old-loop-and-what-replaced-each) | ES-23 |
| `ES-05.10` | [ET-01.4](estate-today/01-the-golden-thread.md#et-014-the-other-ways-a-shared-fact-can-change) | ET-01 |
| `ES-05.11` | [ES-23.9](estate/23-governed-change-across-the-estate.md#es-239-the-agentbox-parts-of-the-old-loop-and-what-replaced-each) | ES-23 |
| `ES-05.12` | [ES-23.6](estate/23-governed-change-across-the-estate.md#es-236-the-augmentation-conditions-where-the-canon-decision-lands-now) | ES-23 |
| `ES-05.13` | [ET-03.1](estate-today/03-forum-governance-ingress.md#et-031-validate-before-store) | ET-03 |
| `ES-05.14` | [ES-23.6](estate/23-governed-change-across-the-estate.md#es-236-the-augmentation-conditions-where-the-canon-decision-lands-now) | ES-23 |
| `ES-05.15` | [ET-01.2](estate-today/01-the-golden-thread.md#et-012-who-signs-and-where-the-trust-boundary-lies) | ET-01 |
| `ES-05.16` | [ES-23.9](estate/23-governed-change-across-the-estate.md#es-239-the-agentbox-parts-of-the-old-loop-and-what-replaced-each) | ES-23 |
| `ES-06.1` | [ES-17.1](estate/17-ontology-loom-and-the-stratum-door.md#es-171-topology-the-loom-is-reached-through-the-stratum-gateway-not-through-an-agentbox-gateway) | ES-17 |
| `ES-06.2` | [ES-17.7](estate/17-ontology-loom-and-the-stratum-door.md#es-177-email-privacy-path-no-stratum-successor) | ES-17 |
| `ES-06.3` | [ES-17.7](estate/17-ontology-loom-and-the-stratum-door.md#es-177-email-privacy-path-no-stratum-successor) | ES-17 |
| `ES-06.4` | [ES-17.7](estate/17-ontology-loom-and-the-stratum-door.md#es-177-email-privacy-path-no-stratum-successor) | ES-17 |
| `ES-06.5` | [ES-17.3](estate/17-ontology-loom-and-the-stratum-door.md#es-173-loom-chat-path-scaffold-inject-gate-and-delegation-at-7350f79) | ES-17 |
| `ES-06.6` | [ES-17.4](estate/17-ontology-loom-and-the-stratum-door.md#es-174-endpoint-map-the-generation-reload-and-the-empty-floor) | ES-17 |
| `ES-06.7` | [ES-17.7](estate/17-ontology-loom-and-the-stratum-door.md#es-177-email-privacy-path-no-stratum-successor) | ES-17 |
| `ES-06.8` | [ES-17.7](estate/17-ontology-loom-and-the-stratum-door.md#es-177-email-privacy-path-no-stratum-successor) | ES-17 |
| `ES-06.9` | [ES-17.6](estate/17-ontology-loom-and-the-stratum-door.md#es-176-model-swap-on-the-loom-side-the-script-that-replaces-the-stop-park-promote-runbook) | ES-17 |
| `ES-06.10` | [ES-17.1](estate/17-ontology-loom-and-the-stratum-door.md#es-171-topology-the-loom-is-reached-through-the-stratum-gateway-not-through-an-agentbox-gateway) | ES-17 |
| `ES-06.11` | [ES-17.8](estate/17-ontology-loom-and-the-stratum-door.md#es-178-loom-client-the-published-client-that-knows-the-three-success-shaped-failures) | ES-17 |
| `ES-07.1` | [ES-07.12](estate/07-memory-and-embedding-estate.md#es-0712-successor-topology-stratum-memory-schema-modes-and-the-single-owner-pool) | ES-07 |
| `ES-07.2` | [ES-07.13](estate/07-memory-and-embedding-estate.md#es-0713-memorystore-in-stratum-memory-embed-then-write-refuse-when-a-configured-embedder-fails) | ES-07 |
| `ES-07.3` | [ES-07.14](estate/07-memory-and-embedding-estate.md#es-0714-memorysearch-in-stratum-memory-vector-path-and-a-keyword-fallback) | ES-07 |
| `ES-07.7` | [ES-07.16](estate/07-memory-and-embedding-estate.md#es-0716-recall-gate-and-read-counters-nothing-replaces-them-in-stratum-memory) | ES-07 |
| `ES-07.9` | [ES-07.15](estate/07-memory-and-embedding-estate.md#es-0715-learning-loop-no-successor) | ES-07 |
| `ES-07.10` | [ES-07.12](estate/07-memory-and-embedding-estate.md#es-0712-successor-topology-stratum-memory-schema-modes-and-the-single-owner-pool) | ES-07 |
| `ES-07.11` | [ES-07.16](estate/07-memory-and-embedding-estate.md#es-0716-recall-gate-and-read-counters-nothing-replaces-them-in-stratum-memory) | ES-07 |
| `ES-08.1` | [ES-08.14](estate/08-solid-pod-estate.md#es-0814-pod-deployments-now-visionclaw-embedded-stratum-pods-forum-worker) | ES-08 |
| `ES-08.2` | [ES-08.15](estate/08-solid-pod-estate.md#es-0815-pod-write-now-what-the-gate-refuses-before-the-pod-server-sees-it) | ES-08 |
| `ES-08.8` | [ES-08.16](estate/08-solid-pod-estate.md#es-0816-pod-server-lifecycle-under-stratum) | ES-08 |
| `ES-08.12` | [ES-08.18](estate/08-solid-pod-estate.md#es-0818-pod-ledger-and-chain-view-no-successor-in-stratum) | ES-08 |
| `ES-08.13` | [ES-08.19](estate/08-solid-pod-estate.md#es-0819-forge-and-mirror-in-a-stratum-pod-not-compiled-in) | ES-08 |
| `ES-09.10` | [ES-21.1](estate/21-stratum-build-images-and-ci.md#es-211-stratum-node-images-one-digest-pinned-dockerfile-with-a-target-per-daemon) | ES-21 |
| `ES-09.11` | [ES-24.1](estate/24-ci-and-publication-gates.md#es-241-visionclaw-ciyml-rust-cpuclient-blocking-gates-gpu-excluded) | ES-24 |
| `ES-09.12` | [ES-24.2](estate/24-ci-and-publication-gates.md#es-242-visionclaw-docs-ciyml-adr-ledger-gate-and-documentation-quality-score) | ES-24 |
| `ES-09.14` | [ES-24.3](estate/24-ci-and-publication-gates.md#es-243-visionclaw-xr-godot-ciyml-gdext-gut-under-a-gl-display-quest-3-advisory) | ES-24 |
| `ES-09.15` | [ES-21.3](estate/21-stratum-build-images-and-ci.md#es-213-stratum-ciyml-the-one-workflow-and-how-it-covers-what-the-agentbox-workflow-family-did) | ES-21 |
| `ES-09.16` | [ES-21.3](estate/21-stratum-build-images-and-ci.md#es-213-stratum-ciyml-the-one-workflow-and-how-it-covers-what-the-agentbox-workflow-family-did) | ES-21 |
| `ES-09.17` | [ES-21.3](estate/21-stratum-build-images-and-ci.md#es-213-stratum-ciyml-the-one-workflow-and-how-it-covers-what-the-agentbox-workflow-family-did) | ES-21 |
| `ES-09.18` | [ES-21.3](estate/21-stratum-build-images-and-ci.md#es-213-stratum-ciyml-the-one-workflow-and-how-it-covers-what-the-agentbox-workflow-family-did) | ES-21 |
| `ES-09.20` | [ES-09.25](estate/09-build-deploy-and-ci-estate.md#es-0925-federation-kindsjson-is-a-frozen-in-repo-copy-not-a-compile-time-submodule-input) | ES-09 |
| `ES-09.22` | [ES-21.5](estate/21-stratum-build-images-and-ci.md#es-215-agentbox-ci-gates-and-where-their-duty-went-most-have-no-named-stratum-step) | ES-21 |
| `ES-09.23` | [ES-24.4](estate/24-ci-and-publication-gates.md#es-244-the-host-adr-ledger-gates-its-own-staleness-and-the-gate-is-opt-in-per-record) | ES-24 |
| `ES-09.24` | [ES-21.5](estate/21-stratum-build-images-and-ci.md#es-215-agentbox-ci-gates-and-where-their-duty-went-most-have-no-named-stratum-step) | ES-21 |
| `ES-10.1` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `ES-10.8` | [ES-10.13](estate/10-deployment-and-security-profiles.md#es-1013-stratum-exposure-policy-loopback-publish-and-the-controller-refuses-a-non-loopback-listen) | ES-10 |
| `ES-10.10` | [ES-10.14](estate/10-deployment-and-security-profiles.md#es-1014-stratum-credential-custody-the-signer-the-hubs-interim-file-credentials-and-the-second-member-rule) | ES-10 |
| `ES-10.11` | [ES-10.13](estate/10-deployment-and-security-profiles.md#es-1013-stratum-exposure-policy-loopback-publish-and-the-controller-refuses-a-non-loopback-listen) | ES-10 |
| `ES-10.12` | [ES-10.14](estate/10-deployment-and-security-profiles.md#es-1014-stratum-credential-custody-the-signer-the-hubs-interim-file-credentials-and-the-second-member-rule) | ES-10 |
| `ES-11.1` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `ES-11.2` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `ES-13.1` | [ET-03.1](estate-today/03-forum-governance-ingress.md#et-031-validate-before-store) | ET-03 |
| `ES-13.2` | [ET-02.3](estate-today/02-the-life-of-a-decision.md#et-023-what-a-restart-does) | ET-02 |
| `ES-14.7` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-14.8` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-14.9` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `ES-16.7` | [ET-15.1](estate-today/15-website-deployment.md#et-151-workers-are-deployed-on-request-the-relay-separately) | ET-15 |
| `ES-21.2` | [ET-17.3](estate-today/17-loom-and-stratum-images.md#et-173-stratums-images-install-system-packages-from-a-dated-snapshot) | ET-17 |
| `ES-23.1` | [ET-01.4](estate-today/01-the-golden-thread.md#et-014-the-other-ways-a-shared-fact-can-change) | ET-01 |
| `ES-23.2` | [ET-01.1](estate-today/01-the-golden-thread.md#et-011-from-proposal-to-verified-change-step-by-step) | ET-01 |
| `ES-23.3` | [ET-01.4](estate-today/01-the-golden-thread.md#et-014-the-other-ways-a-shared-fact-can-change) | ET-01 |
| `ES-23.4` | [ET-03.1](estate-today/03-forum-governance-ingress.md#et-031-validate-before-store) | ET-03 |
| `ES-23.5` | [ET-01.2](estate-today/01-the-golden-thread.md#et-012-who-signs-and-where-the-trust-boundary-lies) | ET-01 |
| `ES-23.7` | [ET-03.1](estate-today/03-forum-governance-ingress.md#et-031-validate-before-store) | ET-03 |
| `ES-23.8` | [ET-02.3](estate-today/02-the-life-of-a-decision.md#et-023-what-a-restart-does) | ET-02 |
| `ES-90.3` | [ES-11.6](estate/11-publishing-axis.md#es-116-wasmvowl-leaves-the-exemption-the-roster-now-expects-its-ci) | ES-11 |
| `ES-90.4` | [ET-17.2](estate-today/17-loom-and-stratum-images.md#et-172-the-looms-ontomark-pins-and-its-fallback) | ET-17 |
| `LM-01.3` | [ET-17.2](estate-today/17-loom-and-stratum-images.md#et-172-the-looms-ontomark-pins-and-its-fallback) | ET-17 |
| `LM-02.6` | [ET-17.1](estate-today/17-loom-and-stratum-images.md#et-171-what-the-looms-ledger-accepts-when-signers-are-set) | ET-17 |
| `LM-02.7` | [ET-17.1](estate-today/17-loom-and-stratum-images.md#et-171-what-the-looms-ledger-accepts-when-signers-are-set) | ET-17 |
| `LM-02.8` | [ET-17.1](estate-today/17-loom-and-stratum-images.md#et-171-what-the-looms-ledger-accepts-when-signers-are-set) | ET-17 |
| `LM-05.7` | [ET-17.2](estate-today/17-loom-and-stratum-images.md#et-172-the-looms-ontomark-pins-and-its-fallback) | ET-17 |
| `LM-06.3` | [ET-17.1](estate-today/17-loom-and-stratum-images.md#et-171-what-the-looms-ledger-accepts-when-signers-are-set) | ET-17 |
| `LM-07.3` | [ET-17.2](estate-today/17-loom-and-stratum-images.md#et-172-the-looms-ontomark-pins-and-its-fallback) | ET-17 |
| `NF-01.1` | [ET-13.1](estate-today/13-forum-crates-and-clients.md#et-131-published-and-private-crates) | ET-13 |
| `NF-01.3` | [ET-12.1](estate-today/12-forum-relay.md#et-121-the-schema-pass-runs-once-per-build-and-flag-set-and-retries) | ET-12 |
| `NF-01.4` | [ET-13.1](estate-today/13-forum-crates-and-clients.md#et-131-published-and-private-crates) | ET-13 |
| `NF-01.6` | [ET-13.4](estate-today/13-forum-crates-and-clients.md#et-134-pods-and-search-as-the-forums-own-documents-now-describe-them) | ET-13 |
| `NF-01.7` | [ET-13.1](estate-today/13-forum-crates-and-clients.md#et-131-published-and-private-crates) | ET-13 |
| `NF-02.2` | [NF-02.12](nostr-rust-forum/02-auth-worker-passkey-nip98-and-membership.md#nf-0212-the-kind-1984-report-queue-reads-the-relays-reports-table) | NF-02 |
| `NF-03.1` | [ET-12.1](estate-today/12-forum-relay.md#et-121-the-schema-pass-runs-once-per-build-and-flag-set-and-retries) | ET-12 |
| `NF-03.2` | [NF-32.8](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-328-nip-42-auth-verdict-table-at-9b551c1---the-console-error-says-every-auth-is-refused) | NF-32 |
| `NF-03.4` | [ET-03.1](estate-today/03-forum-governance-ingress.md#et-031-validate-before-store) | ET-03 |
| `NF-03.10` | [ET-03.2](estate-today/03-forum-governance-ingress.md#et-032-the-order-of-storing-and-projecting-by-event) | ET-03 |
| `NF-03.11` | [NF-32.15](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-3215-structural-validation-limits-at-9b551c1---the-subscription-cap-is-re-checked-at-insert) | NF-32 |
| `NF-03.15` | [ET-12.2](estate-today/12-forum-relay.md#et-122-deletion-what-each-route-may-remove) | ET-12 |
| `NF-04.8` | [ET-13.4](estate-today/13-forum-crates-and-clients.md#et-134-pods-and-search-as-the-forums-own-documents-now-describe-them) | ET-13 |
| `NF-04.10` | [NF-32.10](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-3210-the-three-wasm32-unreachable-phase-1-surfaces-at-9b551c1---the-feature-comment-matches-the-deleted-shims) | NF-32 |
| `NF-05.9` | [NF-30.1](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-301-direct-messages-two-wraps-per-message-and-why-history-exists) | NF-30 |
| `NF-05.10` | [NF-30.2](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-302-feature-surfaces-the-forum-client-calls-out-to) | NF-30 |
| `NF-05.11` | [NF-31.5](nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md#nf-315-retro-bbs-client-on-the-shared-client-core-session-adoption-and-key-custody) | NF-31 |
| `NF-05.12` | [NF-31.6](nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md#nf-316-bbs-routes-shell-and-encrypted-board-writes) | NF-31 |
| `NF-05.13` | [NF-30.3](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-303-notification-ingress-why-a-reply-addressed-to-you-is-not-burned) | NF-30 |
| `NF-05.14` | [NF-30.10](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-3010-search-from-the-client-relay-text-search-local-lists-and-sealed-per-zone-search-on-the-device) | NF-30 |
| `NF-05.15` | [NF-30.11](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-3011-message-deep-link-goeventid-opens-the-topic-page-that-holds-the-post) | NF-30 |
| `NF-05.16` | [NF-31.3](nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md#nf-313-zone-encryption-depends-on-resolved-policy-and-locally-held-keys) | NF-31 |
| `NF-05.17` | [NF-31.4](nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md#nf-314-web-push-in-the-client-default-off-staged-content-free) | NF-31 |
| `NF-05.18` | [NF-30.6](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-306-nip-42-auth-acceptance-held-writes-and-the-per-subscription-req-ledger-kit-91) | NF-30 |
| `NF-05.19` | [NF-30.7](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-307-incremental-kind-5-deletion-sync-kit-93) | NF-30 |
| `NF-05.20` | [ET-12.3](estate-today/12-forum-relay.md#et-123-replaceable-events-reads-and-the-timer) | NF-30 |
| `NF-06.3` | [ET-03.2](estate-today/03-forum-governance-ingress.md#et-032-the-order-of-storing-and-projecting-by-event) | ET-03 |
| `NF-06.4` | [ET-03.1](estate-today/03-forum-governance-ingress.md#et-031-validate-before-store) | ET-03 |
| `NF-06.6` | [ET-03.2](estate-today/03-forum-governance-ingress.md#et-032-the-order-of-storing-and-projecting-by-event) | ET-03 |
| `NF-06.9` | [ET-12.5](estate-today/12-forum-relay.md#et-125-who-writes-the-governance-tables) | ET-12 |
| `NF-06.11` | [ET-03.2](estate-today/03-forum-governance-ingress.md#et-032-the-order-of-storing-and-projecting-by-event) | ET-03 |
| `NF-06.13` | [ET-03.1](estate-today/03-forum-governance-ingress.md#et-031-validate-before-store) | ET-03 |
| `NF-06.18` | [NF-32.13](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-3213-the-m4-probe-suite-at-9b551c1-with-the-website-kit-pin-at-4673039) | NF-32 |
| `NF-06.21` | [ET-13.5](estate-today/13-forum-crates-and-clients.md#et-135-who-consumes-the-governance-contract) | ET-13 |
| `NF-06.22` | [ET-12.6](estate-today/12-forum-relay.md#et-126-a-kanban-approval-joins-its-case) | ET-12 |
| `NF-07.4` | [ET-13.4](estate-today/13-forum-crates-and-clients.md#et-134-pods-and-search-as-the-forums-own-documents-now-describe-them) | ET-13 |
| `NF-07.6` | [NF-07.11](nostr-rust-forum/07-search-preview-and-shared-worker-utilities.md#nf-0711-the-ssrf-guard-under-the-fail-closed-egress-policy) | NF-07 |
| `NF-07.9` | [NF-07.10](nostr-rust-forum/07-search-preview-and-shared-worker-utilities.md#nf-0710-search-after-d3bef5b-no-public-server-search-sealed-search-on-the-device) | NF-07 |
| `NF-08.5` | [ET-12.1](estate-today/12-forum-relay.md#et-121-the-schema-pass-runs-once-per-build-and-flag-set-and-retries) | ET-12 |
| `NF-08.6` | [ET-12.1](estate-today/12-forum-relay.md#et-121-the-schema-pass-runs-once-per-build-and-flag-set-and-retries) | ET-12 |
| `NF-08.8` | [ET-12.1](estate-today/12-forum-relay.md#et-121-the-schema-pass-runs-once-per-build-and-flag-set-and-retries) | ET-12 |
| `NF-08.9` | [ET-12.4](estate-today/12-forum-relay.md#et-124-zone-key-epochs-are-bound-to-the-owners-register) | ET-12 |
| `NF-08.10` | [ET-12.2](estate-today/12-forum-relay.md#et-122-deletion-what-each-route-may-remove) | ET-12 |
| `NF-08.11` | [ET-12.1](estate-today/12-forum-relay.md#et-121-the-schema-pass-runs-once-per-build-and-flag-set-and-retries) | ET-12 |
| `NF-08.12` | [ET-12.5](estate-today/12-forum-relay.md#et-125-who-writes-the-governance-tables) | ET-12 |
| `NF-08.13` | [NF-08.14](nostr-rust-forum/08-config-zones-stores-and-admin-authority.md#nf-0814-auth-d1-tables-after-the-dead-report-table-was-dropped---who-writes-and-who-reads-each) | NF-08 |
| `NF-08.15` | [ET-12.1](estate-today/12-forum-relay.md#et-121-the-schema-pass-runs-once-per-build-and-flag-set-and-retries) | ET-12 |
| `NF-09.1` | [ET-13.3](estate-today/13-forum-crates-and-clients.md#et-133-identity-vectors-an-independent-second-implementation) | ET-13 |
| `NF-09.3` | [ET-13.3](estate-today/13-forum-crates-and-clients.md#et-133-identity-vectors-an-independent-second-implementation) | ET-13 |
| `NF-09.6` | [NF-09.10](nostr-rust-forum/09-ci-deploy-canary-and-validation.md#nf-0910-end-to-end-journeys-removed-no-deployment-smoke-test-remains) | NF-09 |
| `NF-10.1` | [ET-13.1](estate-today/13-forum-crates-and-clients.md#et-131-published-and-private-crates) | ET-13 |
| `NF-10.4` | [NF-32.1](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-321-anomaly-register-refined---re-read-at-9b551c1-after-the-client-core-move) | NF-32 |
| `NF-10.6` | [NF-32.12](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-3212-doc-drift-register-dd1-to-dd10-at-9b551c1---baselines-gift-wrap-anchors-are-all-stale) | NF-32 |
| `NF-10.7` | [ET-13.3](estate-today/13-forum-crates-and-clients.md#et-133-identity-vectors-an-independent-second-implementation) | ET-13 |
| `NF-10.8` | [ET-03.2](estate-today/03-forum-governance-ingress.md#et-032-the-order-of-storing-and-projecting-by-event) | ET-03 |
| `NF-10.11` | [NF-32.2](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-322-the-security-gate-ledger-at-9b551c1) | NF-32 |
| `NF-10.14` | [ET-12.2](estate-today/12-forum-relay.md#et-122-deletion-what-each-route-may-remove) | ET-12 |
| `NF-10.15` | [ET-13.4](estate-today/13-forum-crates-and-clients.md#et-134-pods-and-search-as-the-forums-own-documents-now-describe-them) | ET-13 |
| `NF-10.16` | [NF-32.5](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-325-resolved-history-r1-to-r9-re-checked-at-9b551c1) | NF-32 |
| `NF-11.1` | [ET-03.2](estate-today/03-forum-governance-ingress.md#et-032-the-order-of-storing-and-projecting-by-event) | ET-03 |
| `NF-11.4` | [ET-12.3](estate-today/12-forum-relay.md#et-123-replaceable-events-reads-and-the-timer) | ET-12 |
| `NF-11.6` | [NF-11.20](nostr-rust-forum/11-relay-durable-object-internals.md#nf-1120-subscription-matching-the-req-filter-predicate-frame-limits-and-the-subscription-cap) | NF-11 |
| `NF-11.9` | [ET-03.2](estate-today/03-forum-governance-ingress.md#et-032-the-order-of-storing-and-projecting-by-event) | ET-03 |
| `NF-11.10` | [ET-13.5](estate-today/13-forum-crates-and-clients.md#et-135-who-consumes-the-governance-contract) | ET-13 |
| `NF-11.13` | [ET-12.3](estate-today/12-forum-relay.md#et-123-replaceable-events-reads-and-the-timer) | ET-12 |
| `NF-11.18` | [ET-12.2](estate-today/12-forum-relay.md#et-122-deletion-what-each-route-may-remove) | ET-12 |
| `NF-11.19` | [ET-12.2](estate-today/12-forum-relay.md#et-122-deletion-what-each-route-may-remove) | ET-12 |
| `NF-12.1` | [ET-13.1](estate-today/13-forum-crates-and-clients.md#et-131-published-and-private-crates) | ET-13 |
| `NF-12.3` | [ET-13.3](estate-today/13-forum-crates-and-clients.md#et-133-identity-vectors-an-independent-second-implementation) | ET-13 |
| `NF-12.11` | [ET-13.1](estate-today/13-forum-crates-and-clients.md#et-131-published-and-private-crates) | ET-13 |
| `NF-12.12` | [ET-13.1](estate-today/13-forum-crates-and-clients.md#et-131-published-and-private-crates) | ET-13 |
| `NF-13.3` | [ET-12.3](estate-today/12-forum-relay.md#et-123-replaceable-events-reads-and-the-timer) | ET-12 |
| `NF-15.3` | [NF-15.7](nostr-rust-forum/15-multichain-wallet-receipts.md#nf-157-pending-state-is-partitioned-and-a-refused-transfer-now-ends) | NF-15 |
| `NF-17.1` | [NF-17.7](nostr-rust-forum/17-relay-read-cache-and-activity-boundaries.md#nf-177-zone-memo-pins-first-positive-60-s-negative-5-s) | NF-17 |
| `NF-17.2` | [NF-17.8](nostr-rust-forum/17-relay-read-cache-and-activity-boundaries.md#nf-178-a-failed-zone-lookup-withholds-only-a-found-no-row-answer-is-public) | NF-17 |
| `NF-17.3` | [NF-17.9](nostr-rust-forum/17-relay-read-cache-and-activity-boundaries.md#nf-179-live-delivery-gates-kind-41-like-history-does) | NF-17 |
| `NF-18.1` | [NF-18.7](nostr-rust-forum/18-web-push-delivery-and-account-boundaries.md#nf-187-registration-writes-both-credential-copies-so-logout-can-tear-down-by-token) | NF-18 |
| `NF-18.3` | [NF-18.8](nostr-rust-forum/18-web-push-delivery-and-account-boundaries.md#nf-188-success-bookkeeping-binds-to-the-sequence-read-before-the-send) | NF-18 |
| `NF-18.4` | [NF-18.9](nostr-rust-forum/18-web-push-delivery-and-account-boundaries.md#nf-189-drain-claims-its-exact-snapshot-in-one-conditional-update) | NF-18 |
| `NF-19.1` | [ET-13.2](estate-today/13-forum-crates-and-clients.md#et-132-the-client-checks-what-the-browser-extension-returns) | ET-13 |
| `NF-19.2` | [NF-19.8](nostr-rust-forum/19-bbs-signer-adoption-and-custody.md#nf-198-sign-out-clears-storage-the-bake-and-the-page) | NF-19 |
| `NF-19.3` | [NF-19.8](nostr-rust-forum/19-bbs-signer-adoption-and-custody.md#nf-198-sign-out-clears-storage-the-bake-and-the-page) | NF-19 |
| `NF-19.4` | [ET-13.2](estate-today/13-forum-crates-and-clients.md#et-132-the-client-checks-what-the-browser-extension-returns) | ET-13 |
| `NF-19.5` | [NF-19.10](nostr-rust-forum/19-bbs-signer-adoption-and-custody.md#nf-1910-key-custody-one-in-memory-copy-persisted-hex-unless-memoryonly) | NF-19 |
| `NF-19.6` | [NF-19.10](nostr-rust-forum/19-bbs-signer-adoption-and-custody.md#nf-1910-key-custody-one-in-memory-copy-persisted-hex-unless-memoryonly) | NF-19 |
| `NF-19.7` | [ET-13.2](estate-today/13-forum-crates-and-clients.md#et-132-the-client-checks-what-the-browser-extension-returns) | ET-13 |
| `NF-19.9` | [ET-13.2](estate-today/13-forum-crates-and-clients.md#et-132-the-client-checks-what-the-browser-extension-returns) | ET-13 |
| `NF-21.2` | [ET-13.3](estate-today/13-forum-crates-and-clients.md#et-133-identity-vectors-an-independent-second-implementation) | ET-13 |
| `NF-22.1` | [NF-22.7](nostr-rust-forum/22-recovery-sheet-and-phone-import.md#nf-227-the-sign-in-fragment-is-scrubbed-before-the-bundle-loads-and-imported-only-on-import-paths) | NF-22 |
| `NF-22.2` | [NF-22.8](nostr-rust-forum/22-recovery-sheet-and-phone-import.md#nf-228-signup-shows-one-private-sign-in-link-continue-does-not-wait-for-a-backup) | NF-22 |
| `NF-22.3` | [NF-22.8](nostr-rust-forum/22-recovery-sheet-and-phone-import.md#nf-228-signup-shows-one-private-sign-in-link-continue-does-not-wait-for-a-backup) | NF-22 |
| `NF-22.4` | [NF-22.8](nostr-rust-forum/22-recovery-sheet-and-phone-import.md#nf-228-signup-shows-one-private-sign-in-link-continue-does-not-wait-for-a-backup) | NF-22 |
| `NF-22.6` | [NF-22.8](nostr-rust-forum/22-recovery-sheet-and-phone-import.md#nf-228-signup-shows-one-private-sign-in-link-continue-does-not-wait-for-a-backup) | NF-22 |
| `NF-23.1` | [NF-23.9](nostr-rust-forum/23-passkey-client-worker-contracts.md#nf-239-one-shared-registration-client-signs-the-verify-request-with-the-derived-key) | NF-23 |
| `NF-23.2` | [NF-23.8](nostr-rust-forum/23-passkey-client-worker-contracts.md#nf-238-registration-stores-the-issued-salt-so-login-derives-the-same-identity) | NF-23 |
| `NF-23.7` | [NF-23.9](nostr-rust-forum/23-passkey-client-worker-contracts.md#nf-239-one-shared-registration-client-signs-the-verify-request-with-the-derived-key) | NF-23 |
| `NF-25.4` | [NF-25.9](nostr-rust-forum/25-membership-lifecycle-and-admin-consistency.md#nf-259-invite-revocation-binds-the-selected-rows-id) | NF-25 |
| `NF-25.5` | [ET-12.2](estate-today/12-forum-relay.md#et-122-deletion-what-each-route-may-remove) | ET-12 |
| `NF-25.7` | [NF-25.10](nostr-rust-forum/25-membership-lifecycle-and-admin-consistency.md#nf-2510-an-allocation-approves-only-the-zones-its-added-cohorts-open) | NF-25 |
| `NF-26.2` | [NF-26.9](nostr-rust-forum/26-sealed-history-migration-and-reader-contracts.md#nf-269-seal-key-checks-and-the-explicit-opt-in-for-a-zones-first-encryption) | NF-26 |
| `NF-26.6` | [NF-26.11](nostr-rust-forum/26-sealed-history-migration-and-reader-contracts.md#nf-2611-preserved-identity-and-a-reply-envelopes-public-topic) | NF-26 |
| `NF-26.8` | [NF-32.11](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-3211-open-items-on-sealed-original-deletion-at-9b551c1---adr-2017-carries-the-dated-note) | NF-32 |
| `NF-27.4` | [NF-27.7](nostr-rust-forum/27-zone-key-distribution-and-recovery.md#nf-277-zone-keys-follow-the-signed-in-identity-and-so-does-the-paged-grant-sync) | NF-27 |
| `NF-28.7` | [ET-12.4](estate-today/12-forum-relay.md#et-124-zone-key-epochs-are-bound-to-the-owners-register) | ET-12 |
| `NF-28.8` | [ET-12.4](estate-today/12-forum-relay.md#et-124-zone-key-epochs-are-bound-to-the-owners-register) | ET-12 |
| `NF-29.1` | [NF-29.5](nostr-rust-forum/29-external-review-repairs.md#nf-295-one-shared-client-registers-keeping-the-issued-salt-and-proving-the-derived-identity) | NF-29 |
| `NF-30.4` | [NF-30.10](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-3010-search-from-the-client-relay-text-search-local-lists-and-sealed-per-zone-search-on-the-device) | NF-30 |
| `NF-30.5` | [NF-30.11](nostr-rust-forum/30-client-messaging-search-notifications-and-sync.md#nf-3011-message-deep-link-goeventid-opens-the-topic-page-that-holds-the-post) | NF-30 |
| `NF-30.8` | [ET-12.3](estate-today/12-forum-relay.md#et-123-replaceable-events-reads-and-the-timer) | ET-12 |
| `NF-30.9` | [ET-12.3](estate-today/12-forum-relay.md#et-123-replaceable-events-reads-and-the-timer) | ET-12 |
| `NF-31.1` | [NF-31.5](nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md#nf-315-retro-bbs-client-on-the-shared-client-core-session-adoption-and-key-custody) | NF-31 |
| `NF-31.2` | [NF-31.6](nostr-rust-forum/31-retro-bbs-client-zone-encryption-and-web-push.md#nf-316-bbs-routes-shell-and-encrypted-board-writes) | NF-31 |
| `NF-32.4` | [ET-13.4](estate-today/13-forum-crates-and-clients.md#et-134-pods-and-search-as-the-forums-own-documents-now-describe-them) | ET-13 |
| `NF-32.6` | [NF-32.8](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-328-nip-42-auth-verdict-table-at-9b551c1---the-console-error-says-every-auth-is-refused) | NF-32 |
| `NF-32.7` | [NF-32.14](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-3214-kanban-at-9b551c1---the-agent-intent-names-its-agent-and-the-relay-now-checks-approval-columns) | NF-32 |
| `NF-32.9` | [NF-32.15](nostr-rust-forum/32-register-at-de31aaa-drift-closures-kf31-35-and-kanban-intents.md#nf-3215-structural-validation-limits-at-9b551c1---the-subscription-cap-is-re-checked-at-insert) | NF-32 |
| `OM-00.3` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-00.5` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-01.3` | [ET-14.1](estate-today/14-ontomark-build.md#et-141-one-rule-for-what-is-public) | ET-14 |
| `OM-01.4` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-01.6` | [ET-14.3](estate-today/14-ontomark-build.md#et-143-the-order-of-a-build) | ET-14 |
| `OM-02.1` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-02.3` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-02.4` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-02.5` | [ET-14.1](estate-today/14-ontomark-build.md#et-141-one-rule-for-what-is-public) | ET-14 |
| `OM-02.6` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-03.1` | [ET-14.3](estate-today/14-ontomark-build.md#et-143-the-order-of-a-build) | ET-14 |
| `OM-03.2` | [ET-14.3](estate-today/14-ontomark-build.md#et-143-the-order-of-a-build) | ET-14 |
| `OM-03.3` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-03.4` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-03.6` | [ET-14.4](estate-today/14-ontomark-build.md#et-144-two-digests-two-meanings) | ET-14 |
| `OM-03.7` | [ET-14.4](estate-today/14-ontomark-build.md#et-144-two-digests-two-meanings) | ET-14 |
| `OM-04.6` | [ET-14.5](estate-today/14-ontomark-build.md#et-145-commands-and-which-tool-owns-which) | ET-14 |
| `OM-05.1` | [ET-14.5](estate-today/14-ontomark-build.md#et-145-commands-and-which-tool-owns-which) | ET-14 |
| `OM-05.2` | [ET-14.3](estate-today/14-ontomark-build.md#et-143-the-order-of-a-build) | ET-14 |
| `OM-05.3` | [ET-14.5](estate-today/14-ontomark-build.md#et-145-commands-and-which-tool-owns-which) | ET-14 |
| `OM-05.5` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `OM-05.6` | [ET-14.5](estate-today/14-ontomark-build.md#et-145-commands-and-which-tool-owns-which) | ET-14 |
| `OM-06.1` | [ET-14.4](estate-today/14-ontomark-build.md#et-144-two-digests-two-meanings) | ET-14 |
| `OM-06.2` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-06.3` | [ET-14.4](estate-today/14-ontomark-build.md#et-144-two-digests-two-meanings) | ET-14 |
| `OM-06.5` | [ET-14.5](estate-today/14-ontomark-build.md#et-145-commands-and-which-tool-owns-which) | ET-14 |
| `OM-11.2` | [ET-14.2](estate-today/14-ontomark-build.md#et-142-one-cleaning-step-feeds-every-artefact) | ET-14 |
| `OM-11.3` | [ET-14.4](estate-today/14-ontomark-build.md#et-144-two-digests-two-meanings) | ET-14 |
| `SP-02.13` | [SP-02.14](solid-pod-rs/02-server-boot-and-routes.md#sp-0214-account-delete-removes-the-real-pod-and-leaves-a-tombstone) | SP-02 |
| `SP-04.4` | [SP-04.3](solid-pod-rs/04-wac-authorisation.md#sp-043-typed-policy-outcomes-only-absence-inherits) | SP-04 |
| `SP-05.5` | [SP-05.4](solid-pod-rs/05-identity-nip98-did-oidc.md#sp-054-replay-admission-and-storage-tiers) | SP-05 |
| `SP-05.16` | [SP-18.1](solid-pod-rs/18-identity-provider.md#sp-181-the-bundled-idp-authorisation-code-flow-with-pkce-and-dpop) | SP-18 |
| `SP-05.17` | [SP-18.2](solid-pod-rs/18-identity-provider.md#sp-182-idp-key-management-and-discovery) | SP-18 |
| `SP-05.18` | [SP-18.3](solid-pod-rs/18-identity-provider.md#sp-183-idp-credential-surfaces) | SP-18 |
| `SP-05.19` | [SP-18.4](solid-pod-rs/18-identity-provider.md#sp-184-pod-key-provisioning-deliberately-not-an-http-route) | SP-18 |
| `SP-05.21` | [SP-18.5](solid-pod-rs/18-identity-provider.md#sp-185-password-change-the-one-credential-mutation-path) | SP-18 |
| `SP-05.22` | [SP-18.6](solid-pod-rs/18-identity-provider.md#sp-186-cross-identity-a-didnostr-caller-presenting-as-its-webid-too) | SP-18 |
| `SP-05.23` | [SP-18.7](solid-pod-rs/18-identity-provider.md#sp-187-dynamic-client-registration-opaque-ids-and-client-identifier-documents) | SP-18 |
| `SP-06.5` | [SP-06.13](solid-pod-rs/06-storage-quota-and-git-pods.md#sp-0613-cross-process-lock-shared-root-flock-verified-stripe-einval-tolerant-setup) | SP-06 |
| `SP-07.7` | [SP-19.1](solid-pod-rs/19-anchor-construction.md#sp-191-epoch-batching-one-transaction-many-commits) | SP-19 |
| `SP-07.9` | [SP-19.6](solid-pod-rs/19-anchor-construction.md#sp-196-the-anchor-walk-checks-the-whole-trail-and-each-mark-must-spend-the-one-before) | SP-07 |
| `SP-07.10` | [SP-19.2](solid-pod-rs/19-anchor-construction.md#sp-192-the-rust-bitcoin-transaction-builder-adr-2008-d1-landed) | SP-19 |
| `SP-07.11` | [SP-19.3](solid-pod-rs/19-anchor-construction.md#sp-193-mempool-endpoint-selection-adr-2007) | SP-19 |
| `SP-07.12` | [SP-19.4](solid-pod-rs/19-anchor-construction.md#sp-194-the-block-anchorer) | SP-19 |
| `SP-07.17` | [SP-07.22](solid-pod-rs/07-provenance-and-payments.md#sp-0722-deposit-credit-is-the-net-balance-increase-the-verified-trail-commits) | SP-07 |
| `SP-07.19` | [SP-19.6](solid-pod-rs/19-anchor-construction.md#sp-196-the-anchor-walk-checks-the-whole-trail-and-each-mark-must-spend-the-one-before) | SP-07 |
| `SP-07.20` | [SP-19.5](solid-pod-rs/19-anchor-construction.md#sp-195-gitmarkanchorer-the-git-mark-profile-for-new-trails-alpha12) | SP-19 |
| `SP-07.21` | [SP-19.6](solid-pod-rs/19-anchor-construction.md#sp-196-the-anchor-walk-checks-the-whole-trail-and-each-mark-must-spend-the-one-before) | SP-19 |
| `SP-08.1` | [SP-16.1](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md#sp-161-solid-notifications-02-the-three-channels) | SP-16 |
| `SP-08.2` | [SP-16.2](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md#sp-162-websocket-notification-pump) | SP-16 |
| `SP-08.3` | [SP-16.3](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md#sp-163-webhook-delivery-signing-retry-and-the-circuit-breaker) | SP-16 |
| `SP-08.4` | [SP-16.4](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md#sp-164-the-two-legacy-solid-01-adapters) | SP-16 |
| `SP-08.10` | [SP-17.1](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-171-the-forge-request-dispatch) | SP-17 |
| `SP-08.11` | [SP-17.2](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-172-the-forge-push-token) | SP-17 |
| `SP-08.12` | [SP-17.3](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-173-the-forge-ownership-model) | SP-17 |
| `SP-08.13` | [SP-17.4](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-174-forge-repository-browsing-and-the-issue-spine) | SP-17 |
| `SP-08.14` | [SP-17.7](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-177-the-pod-as-an-mcp-tool-surface) | SP-17 |
| `SP-08.15` | [SP-17.8](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-178-the-mcp-tool-catalogue) | SP-17 |
| `SP-08.17` | [SP-16.5](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md#sp-165-the-legacy-solid-01-driver-the-crate-mounts-nothing) | SP-16 |
| `SP-08.18` | [SP-17.5](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-175-the-forge-has-outgrown-the-request-dispatch-picture) | SP-17 |
| `SP-08.19` | [SP-16.6](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md#sp-166-notifications-in-the-reference-server-read-checked-per-subscription-and-per-delivery) | SP-16 |
| `SP-08.22` | [SP-17.6](solid-pod-rs/17-forge-and-mcp-tool-surface.md#sp-176-the-forge-mirror-dials-only-the-relay-address-its-ssrf-check-approved) | SP-17 |
| `SP-08.23` | [SP-16.7](solid-pod-rs/16-solid-notifications-and-the-legacy-adapters.md#sp-167-the-change-notification-envelope) | SP-16 |
| `TH-01.2` | [TH-01.4](thg-world-record-attempt/01-repository-anatomy-and-boundaries.md#th-014-every-google-call-now-takes-its-key-from-the-environment) | TH-01 |
| `TH-05.3` | [TH-05.4](thg-world-record-attempt/05-veo-branded-films.md#th-054-the-pollers-key-read-from-the-environment) | TH-05 |
| `VC-01.2` | [VC-01.16](visionclaw/01-boot-and-app-state.md#vc-0116-main-phase-2-the-jev-client-wiring-and-the-baseline-now-agrees-on-activation-and-the-cloud-default) | VC-01 |
| `VC-01.3` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `VC-01.7` | [VC-63.3](visionclaw/63-withdrawn-addresses.md#vc-633-probe-responses-and-the-callers-graph-view) | VC-63 |
| `VC-01.10` | [VC-63.2](visionclaw/63-withdrawn-addresses.md#vc-632-root-and-api-mount-order-including-prefix-shadowing) | VC-63 |
| `VC-01.13` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `VC-02.1` | [VC-64.1](visionclaw/64-graph-supervisor.md#vc-641-who-starts-each-actor-and-owns-each-address) | VC-64 |
| `VC-02.2` | [VC-64.1](visionclaw/64-graph-supervisor.md#vc-641-who-starts-each-actor-and-owns-each-address) | VC-64 |
| `VC-02.3` | [VC-64.2](visionclaw/64-graph-supervisor.md#vc-642-delivery-semantics-and-the-two-position-consumers) | VC-64 |
| `VC-02.4` | [VC-64.3](visionclaw/64-graph-supervisor.md#vc-643-lost-mailbox-readiness-and-recovery-boundary) | VC-64 |
| `VC-02.5` | [VC-64.3](visionclaw/64-graph-supervisor.md#vc-643-lost-mailbox-readiness-and-recovery-boundary) | VC-64 |
| `VC-02.6` | [VC-64.3](visionclaw/64-graph-supervisor.md#vc-643-lost-mailbox-readiness-and-recovery-boundary) | VC-64 |
| `VC-02.7` | [VC-64.3](visionclaw/64-graph-supervisor.md#vc-643-lost-mailbox-readiness-and-recovery-boundary) | VC-64 |
| `VC-02.10` | [VC-64.2](visionclaw/64-graph-supervisor.md#vc-642-delivery-semantics-and-the-two-position-consumers) | VC-64 |
| `VC-02.15` | [VC-64.1](visionclaw/64-graph-supervisor.md#vc-641-who-starts-each-actor-and-owns-each-address) | VC-64 |
| `VC-02.20` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-03.1` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `VC-03.2` | [ET-11.1](estate-today/11-visionclaw-access.md#et-111-one-credential-check-for-the-websocket) | ET-11 |
| `VC-03.7` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-04.1` | [VC-65.1](visionclaw/65-graph-reads-exports-and-validation.md#vc-651-apihandler-graph-read-path-data-paginated-positions-fold-relations-expand-pattern) | VC-65 |
| `VC-04.2` | [VC-65.2](visionclaw/65-graph-reads-exports-and-validation.md#vc-652-apihandler-graph-nodeid-relations-expand-pattern-query-ratelimit-120min) | VC-65 |
| `VC-04.4` | [VC-65.3](visionclaw/65-graph-reads-exports-and-validation.md#vc-653-files-scope-processgetcontentrefreshgraphupdategraph) | VC-65 |
| `VC-04.11` | [VC-65.4](visionclaw/65-graph-reads-exports-and-validation.md#vc-654-graph-export-scope-rate-limit-serialization-shared-link-lifecycle) | VC-65 |
| `VC-04.14` | [VC-65.6](visionclaw/65-graph-reads-exports-and-validation.md#vc-656-kpi-scope-compute-on-read-agent-event-volume-tap-sqlite-lineage) | VC-65 |
| `VC-04.16` | [VC-63.3](visionclaw/63-withdrawn-addresses.md#vc-633-probe-responses-and-the-callers-graph-view) | VC-63 |
| `VC-04.18` | [VC-65.7](visionclaw/65-graph-reads-exports-and-validation.md#vc-657-get-apitrace-rec-11-unified-provenance-join-didnostr-key) | VC-65 |
| `VC-04.19` | [VC-65.8](visionclaw/65-graph-reads-exports-and-validation.md#vc-658-validation-scope-schema-dry-run-test-and-static-capability-stats) | VC-65 |
| `VC-04.20` | [VC-65.9](visionclaw/65-graph-reads-exports-and-validation.md#vc-659-schema-scope-graphservicesupervisor-read-schemaservice-cache-refresh) | VC-65 |
| `VC-04.22` | [VC-25.14](visionclaw/25-insight-kpi-nlq-semantics.md#vc-2514-semantic-analysis-operates-on-the-callers-visible-graph) | VC-04 |
| `VC-04.29` | [VC-65.5](visionclaw/65-graph-reads-exports-and-validation.md#vc-655-the-share-store-one-sqlite-file-for-every-worker-swept-at-start-up-backed-up-without-its-files) | VC-65 |
| `VC-05.7` | [ET-10.2](estate-today/10-visionclaw-decisions.md#et-102-who-may-close-a-case) | ET-10 |
| `VC-05.9` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-05.13` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-05.16` | [VC-35.4](visionclaw/35-voice-end-to-end.md#vc-354-socket-admission-identity-scope-and-liveness) | VC-35 |
| `VC-05.17` | [ET-10.2](estate-today/10-visionclaw-decisions.md#et-102-who-may-close-a-case) | ET-10 |
| `VC-07.1` | [VC-63.4](visionclaw/63-withdrawn-addresses.md#vc-634-which-calls-use-cqrs-and-where-the-ports-live) | VC-63 |
| `VC-07.6` | [VC-63.4](visionclaw/63-withdrawn-addresses.md#vc-634-which-calls-use-cqrs-and-where-the-ports-live) | VC-63 |
| `VC-07.7` | [VC-63.5](visionclaw/63-withdrawn-addresses.md#vc-635-get-apiconfig-and-settings-precedence) | VC-63 |
| `VC-08.1` | [VC-63.3](visionclaw/63-withdrawn-addresses.md#vc-633-probe-responses-and-the-callers-graph-view) | VC-63 |
| `VC-09.9` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-09.10` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `VC-09.12` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-13.1` | [ET-11.1](estate-today/11-visionclaw-access.md#et-111-one-credential-check-for-the-websocket) | ET-11 |
| `VC-13.2` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-13.8` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-15.1` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-16.1` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-16.7` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-17.1` | [VC-49.1](visionclaw/49-room-admission.md#vc-491-a-signed-room-join-uses-the-verified-key) | VC-17 |
| `VC-19.3` | [VC-19.1](visionclaw/19-visibility-gate-and-metadata-scrub.md#vc-191-rest-and-initial-socket-loads-share-the-caller-view) | VC-19 |
| `VC-19.5` | [VC-19.4](visionclaw/19-visibility-gate-and-metadata-scrub.md#vc-194-lazy-views-and-the-second-check-on-whole-graph-analytics) | VC-19 |
| `VC-20.7` | [ET-10.4](estate-today/10-visionclaw-decisions.md#et-104-what-the-store-keeps-and-what-a-graph-rebuild-replays) | ET-10 |
| `VC-21.2` | [ET-11.4](estate-today/11-visionclaw-access.md#et-114-which-pages-are-public) | ET-11 |
| `VC-22.2` | [ET-10.4](estate-today/10-visionclaw-decisions.md#et-104-what-the-store-keeps-and-what-a-graph-rebuild-replays) | ET-10 |
| `VC-22.3` | [ET-10.2](estate-today/10-visionclaw-decisions.md#et-102-who-may-close-a-case) | ET-10 |
| `VC-22.7` | [VC-62.1](visionclaw/62-sqlite-and-oxigraph-backup-at-bc6ac309e.md#vc-621-sqlite-online-backup-scriptsbackup-sqlitesh-adr-2017-adr-2103-activation-live) | VC-62 |
| `VC-22.8` | [ET-10.4](estate-today/10-visionclaw-decisions.md#et-104-what-the-store-keeps-and-what-a-graph-rebuild-replays) | ET-10 |
| `VC-22.9` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-22.11` | [VC-62.2](visionclaw/62-sqlite-and-oxigraph-backup-at-bc6ac309e.md#vc-622-sqlite-membership-contract-vs-kpienrichment-sole-source-risk-the-oxigraph-backup-text-now-matches-main) | VC-62 |
| `VC-23.6` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `VC-24.1` | [ET-02.1](estate-today/02-the-life-of-a-decision.md#et-021-the-twelve-states-and-the-moves-between-them) | ET-02 |
| `VC-24.2` | [ET-10.1](estate-today/10-visionclaw-decisions.md#et-101-opening-a-case-the-row-first-then-the-request) | ET-10 |
| `VC-24.3` | [ET-10.2](estate-today/10-visionclaw-decisions.md#et-102-who-may-close-a-case) | ET-10 |
| `VC-24.4` | [ET-10.3](estate-today/10-visionclaw-decisions.md#et-103-applying-an-approved-case) | ET-10 |
| `VC-24.5` | [ET-10.3](estate-today/10-visionclaw-decisions.md#et-103-applying-an-approved-case) | ET-10 |
| `VC-24.6` | [ET-10.3](estate-today/10-visionclaw-decisions.md#et-103-applying-an-approved-case) | ET-10 |
| `VC-24.8` | [ET-11.5](estate-today/11-visionclaw-access.md#et-115-broker-routes-time-limits-and-the-service-key) | ET-11 |
| `VC-24.9` | [ET-10.2](estate-today/10-visionclaw-decisions.md#et-102-who-may-close-a-case) | ET-10 |
| `VC-24.11` | [ET-10.2](estate-today/10-visionclaw-decisions.md#et-102-who-may-close-a-case) | ET-10 |
| `VC-24.13` | [VC-24.14](visionclaw/24-acsp-decision-elevation.md#vc-2414-get-apibrokerinbox-opt-in-jev-proposal-triage-the-docs-now-state-the-local-only-default) | VC-24 |
| `VC-27.1` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-27.4` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-27.7` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-27.8` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-28.6` | [ET-10.3](estate-today/10-visionclaw-decisions.md#et-103-applying-an-approved-case) | ET-10 |
| `VC-28.7` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-28.9` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-28.10` | [ET-11.3](estate-today/11-visionclaw-access.md#et-113-agent-hosts-nothing-is-assumed) | ET-11 |
| `VC-30.5` | [VC-30.3](visionclaw/30-client-boot-and-state.md#vc-303-store-ownership-and-account-changes) | VC-30 |
| `VC-30.10` | [VC-30.9](visionclaw/30-client-boot-and-state.md#vc-309-rest-and-socket-topology-delivery) | VC-30 |
| `VC-30.11` | [VC-30.2](visionclaw/30-client-boot-and-state.md#vc-302-initialisation-order-and-worker-memory) | VC-30 |
| `VC-30.12` | [VC-30.1](visionclaw/30-client-boot-and-state.md#vc-301-sign-in-boundary-and-layout-providers) | VC-30 |
| `VC-30.13` | [VC-30.4](visionclaw/30-client-boot-and-state.md#vc-304-ordered-settings-writes-and-rollback) | VC-30 |
| `VC-31.3` | [VC-66.1](visionclaw/66-graph-primitives-and-effects.md#vc-661-labels-priority-budget-one-glyph-path-a-labels-fault) | VC-66 |
| `VC-31.4` | [VC-66.2](visionclaw/66-graph-primitives-and-effects.md#vc-662-glassedges-instancing-now-the-close-zoom-tube-lod) | VC-66 |
| `VC-31.5` | [VC-66.3](visionclaw/66-graph-primitives-and-effects.md#vc-663-node-geometries-materials-lod-and-colour-order-per-population) | VC-66 |
| `VC-31.7` | [VC-66.4](visionclaw/66-graph-primitives-and-effects.md#vc-664-text-rendering-one-glyph-atlas-one-tsl-material) | VC-66 |
| `VC-31.8` | [VC-66.5](visionclaw/66-graph-primitives-and-effects.md#vc-665-wasm-scene-effects-zero-copy----init-tick-view-rebuild-dispose) | VC-66 |
| `VC-31.9` | [VC-66.6](visionclaw/66-graph-primitives-and-effects.md#vc-666-transient-agent-action-beam----store-event-to-expiry) | VC-66 |
| `VC-32.4` | [VC-32.8](visionclaw/32-client-websocket-and-binary.md#vc-328-client-application-the-21-byte-ack-and-server-pacing) | VC-32 |
| `VC-32.6` | [VC-32.5](visionclaw/32-client-websocket-and-binary.md#vc-325-wire-records-id-flags-and-decoder-precedence) | VC-32 |
| `VC-32.7` | [VC-32.5](visionclaw/32-client-websocket-and-binary.md#vc-325-wire-records-id-flags-and-decoder-precedence) | VC-32 |
| `VC-32.10` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-32.12` | [VC-32.8](visionclaw/32-client-websocket-and-binary.md#vc-328-client-application-the-21-byte-ack-and-server-pacing) | VC-32 |
| `VC-32.17` | [VC-32.15](visionclaw/32-client-websocket-and-binary.md#vc-3215-control-events-and-settings-ownership) | VC-32 |
| `VC-33.6` | [ET-11.2](estate-today/11-visionclaw-access.md#et-112-roles-and-what-each-may-do-on-the-socket) | ET-11 |
| `VC-34.5` | [VC-34.4](visionclaw/34-client-features.md#vc-344-ontology-reports-and-validation-results) | VC-34 |
| `VC-34.7` | [ET-10.2](estate-today/10-visionclaw-decisions.md#et-102-who-may-close-a-case) | ET-10 |
| `VC-34.13` | [VC-34.1](visionclaw/34-client-features.md#vc-341-settings-field-edit-to-server-put) | VC-34 |
| `VC-35.12` | [VC-35.15](visionclaw/35-voice-end-to-end.md#vc-3515-engine-ownership-and-startup) | VC-35 |
| `VC-35.13` | [VC-35.9](visionclaw/35-voice-end-to-end.md#vc-359-speech-output-cancellation-and-backpressure) | VC-35 |
| `VC-35.14` | [VC-35.4](visionclaw/35-voice-end-to-end.md#vc-354-socket-admission-identity-scope-and-liveness) | VC-35 |
| `VC-36.7` | [VC-68.1](visionclaw/68-xr-render-and-embodiment.md#vc-681-renderstore-instance-packing-and-the-stride-16-invariant-adr-2034) | VC-68 |
| `VC-36.8` | [VC-67.1](visionclaw/67-xr-controls-and-queries.md#vc-671-six-xr-places-share-the-desktop-section-definitions) | VC-67 |
| `VC-36.10` | [VC-49.1](visionclaw/49-room-admission.md#vc-491-a-signed-room-join-uses-the-verified-key) | VC-49 |
| `VC-36.11` | [VC-67.2](visionclaw/67-xr-controls-and-queries.md#vc-672-http-writes-nip-98-per-request-header-and-the-dev-bearer-fallback) | VC-67 |
| `VC-36.13` | [VC-68.2](visionclaw/68-xr-render-and-embodiment.md#vc-682-gdext-class-surface-gdscript-composes-rust-owns-the-wire) | VC-68 |
| `VC-36.14` | [VC-67.3](visionclaw/67-xr-controls-and-queries.md#vc-673-openxr-action-map-and-input-bindings) | VC-67 |
| `VC-36.15` | [ET-11.1](estate-today/11-visionclaw-access.md#et-111-one-credential-check-for-the-websocket) | ET-11 |
| `VC-36.16` | [VC-67.4](visionclaw/67-xr-controls-and-queries.md#vc-674-desktop-deploy-ceremony-and-the-perf-regression-gate) | VC-67 |
| `VC-36.18` | [VC-67.5](visionclaw/67-xr-controls-and-queries.md#vc-675-query-builder-execute-path-implemented-acceptance-open) | VC-67 |
| `VC-36.19` | [VC-67.6](visionclaw/67-xr-controls-and-queries.md#vc-676-co-proximate-label-fade-second-multimesh-not-a-transparent-gemtres) | VC-67 |
| `VC-36.20` | [VC-67.7](visionclaw/67-xr-controls-and-queries.md#vc-677-spatial-visual-experience-and-its-validation-boundary-adr-2107) | VC-67 |
| `VC-36.21` | [VC-68.3](visionclaw/68-xr-render-and-embodiment.md#vc-683-registry-to-embodiment-the-4-hz-reconcile-adr-2109) | VC-68 |
| `VC-36.22` | [VC-68.4](visionclaw/68-xr-render-and-embodiment.md#vc-684-the-single-pose-owner-one-embodiments-phase-machine) | VC-68 |
| `VC-36.23` | [VC-68.5](visionclaw/68-xr-render-and-embodiment.md#vc-685-demo-mode-is-one-server-side-producer-of-0x23-frames-that-the-headset-only-controls-and-mirrors-adr-2109-d5-adr-2142) | VC-68 |
| `VC-36.24` | [VC-68.6](visionclaw/68-xr-render-and-embodiment.md#vc-686-what-an-embodied-agent-is-made-of-and-the-effects-that-follow-it) | VC-68 |
| `VC-36.25` | [VC-67.8](visionclaw/67-xr-controls-and-queries.md#vc-678-desktop-parity-layers-added-after-the-af3dff3-stamp-wp1-wp8-adr-2047-adr-2133-adr-2134) | VC-67 |
| `VC-36.26` | [VC-68.7](visionclaw/68-xr-render-and-embodiment.md#vc-687-the-separated-triangle-from-the-server-projection-to-an-agents-rest-slot-adr-2135) | VC-68 |
| `VC-36.27` | [VC-68.8](visionclaw/68-xr-render-and-embodiment.md#vc-688-gdext-classes-added-after-the-af3dff3-stamp) | VC-68 |
| `VC-36.28` | [VC-67.9](visionclaw/67-xr-controls-and-queries.md#vc-679-server-state-hud-layers-added-after-the-a053adc-stamp-forces-shapes-and-cycles-physics-readout-agent-offsets-chase-time) | VC-67 |
| `VC-36.29` | [VC-67.10](visionclaw/67-xr-controls-and-queries.md#vc-6710-label-admission-prioritises-pins-and-prevents-overlaps) | VC-67 |
| `VC-36.30` | [VC-67.11](visionclaw/67-xr-controls-and-queries.md#vc-6711-headset-preferences-in-xrprefscfg-and-fit-undoing-the-two-hand-turn-and-scale-adr-2189) | VC-67 |
| `VC-36.31` | [VC-67.12](visionclaw/67-xr-controls-and-queries.md#vc-6712-caller-scoped-query-results-and-local-versus-received-filters) | VC-67 |
| `VC-38.14` | [VC-69.1](visionclaw/69-xr-audio-and-memory-effects.md#vc-691-beat-clock-frames---ping-pong-and-the-relayed-clock) | VC-69 |
| `VC-38.15` | [VC-69.2](visionclaw/69-xr-audio-and-memory-effects.md#vc-692-beatsync-arbitration---which-clock-drives-the-pulse) | VC-69 |
| `VC-38.16` | [VC-69.3](visionclaw/69-xr-audio-and-memory-effects.md#vc-693-mic-tempo-state---off-listening-searching-locked) | VC-69 |
| `VC-38.17` | [VC-69.4](visionclaw/69-xr-audio-and-memory-effects.md#vc-694-mic-analysis-path---window-worker-thread-lock) | VC-69 |
| `VC-38.18` | [VC-69.5](visionclaw/69-xr-audio-and-memory-effects.md#vc-695-memoryflash---from-a-text-frame-to-a-burst-on-the-right-point) | VC-69 |
| `VC-38.19` | [VC-69.6](visionclaw/69-xr-audio-and-memory-effects.md#vc-696-semantic-encoding-tables---burst-profile-hue-shift-beam-shape) | VC-69 |
| `VC-39.7` | [VC-39.9](visionclaw/39-codescape.md#vc-399-register-at-codescape-e3b76f6-re-read-at-visionclaw-bc6ac309e-the-baselines-jev-cloud-text-now-matches-compose) | VC-39 |
| `VC-43.2` | [VC-43.4](visionclaw/43-codescape-presence-lifecycle.md#vc-434-replacement-fences-the-old-handle-and-cancels-its-socket) | VC-43 |
| `VC-43.3` | [VC-43.5](visionclaw/43-codescape-presence-lifecycle.md#vc-435-roster-transitions-have-a-separate-queue-and-overflow-closes-the-peer) | VC-43 |
| `VC-45.2` | [VC-45.4](visionclaw/45-code-to-concept-link-evidence.md#vc-454-the-producer-now-sends-repository-and-revision-so-provenance-is-populated) | VC-45 |
| `VC-49.2` | [VC-49.1](visionclaw/49-room-admission.md#vc-491-a-signed-room-join-uses-the-verified-key) | VC-49 |
| `VC-58.1` | [ET-11.4](estate-today/11-visionclaw-access.md#et-114-which-pages-are-public) | ET-11 |
| `VF-01.2` | [VF-01.16](visionflow/01-repo-composition-and-canon.md#vf-0116-adr-2021-reads-rejected-in-every-governing-door) | VF-01 |
| `VF-01.8` | [ET-16.3](estate-today/16-visionflow-gates.md#et-163-the-decision-record-gate-has-five-steps) | ET-16 |
| `VF-01.12` | [ET-16.7](estate-today/16-visionflow-gates.md#et-167-where-visionflows-own-pages-are-still-behind) | ET-16 |
| `VF-01.15` | [VF-01.16](visionflow/01-repo-composition-and-canon.md#vf-0116-adr-2021-reads-rejected-in-every-governing-door) | VF-01 |
| `VF-01.17` | [ET-16.3](estate-today/16-visionflow-gates.md#et-163-the-decision-record-gate-has-five-steps) | ET-16 |
| `VF-02.6` | [ET-16.1](estate-today/16-visionflow-gates.md#et-161-what-must-pass-before-the-site-is-published) | ET-16 |
| `VF-02.7` | [ET-16.1](estate-today/16-visionflow-gates.md#et-161-what-must-pass-before-the-site-is-published) | ET-16 |
| `VF-02.8` | [ET-16.1](estate-today/16-visionflow-gates.md#et-161-what-must-pass-before-the-site-is-published) | ET-16 |
| `VF-02.9` | [ET-16.1](estate-today/16-visionflow-gates.md#et-161-what-must-pass-before-the-site-is-published) | ET-16 |
| `VF-03.1` | [ES-11.6](estate/11-publishing-axis.md#es-116-wasmvowl-leaves-the-exemption-the-roster-now-expects-its-ci) | ES-11 |
| `VF-03.11` | [VF-03.13](visionflow/03-estate-health.md#vf-0313-dated-snapshot-20-december-2026-14-of-21-green-4-red-1-none-2-unreadable-stratum-in-the-roster-and-agentbox-out) | VF-03 |
| `VF-03.12` | [VF-03.13](visionflow/03-estate-health.md#vf-0313-dated-snapshot-20-december-2026-14-of-21-green-4-red-1-none-2-unreadable-stratum-in-the-roster-and-agentbox-out) | VF-03 |
| `VF-04.4` | [ET-16.1](estate-today/16-visionflow-gates.md#et-161-what-must-pass-before-the-site-is-published) | ET-16 |
| `VF-04.10` | [ET-16.1](estate-today/16-visionflow-gates.md#et-161-what-must-pass-before-the-site-is-published) | ET-16 |
| `VF-05.1` | [ET-16.4](estate-today/16-visionflow-gates.md#et-164-the-harness-fitness-workflow-six-jobs) | ET-16 |
| `VF-05.2` | [ET-16.2](estate-today/16-visionflow-gates.md#et-162-the-drift-counter-checks-against-a-frozen-record) | ET-16 |
| `VF-05.3` | [ET-16.2](estate-today/16-visionflow-gates.md#et-162-the-drift-counter-checks-against-a-frozen-record) | ET-16 |
| `VF-05.4` | [ET-16.2](estate-today/16-visionflow-gates.md#et-162-the-drift-counter-checks-against-a-frozen-record) | ET-16 |
| `VF-05.6` | [ET-16.5](estate-today/16-visionflow-gates.md#et-165-fixture-parity) | ET-16 |
| `VF-05.7` | [ET-16.4](estate-today/16-visionflow-gates.md#et-164-the-harness-fitness-workflow-six-jobs) | ET-16 |
| `VF-05.8` | [ET-16.4](estate-today/16-visionflow-gates.md#et-164-the-harness-fitness-workflow-six-jobs) | ET-16 |
| `VF-05.11` | [ET-16.4](estate-today/16-visionflow-gates.md#et-164-the-harness-fitness-workflow-six-jobs) | ET-16 |
| `VF-05.14` | [ET-16.3](estate-today/16-visionflow-gates.md#et-163-the-decision-record-gate-has-five-steps) | ET-16 |
| `VF-06.1` | [VF-06.16](visionflow/06-diagram-tooling.md#vf-0616-pipeline-b-at-3eb8575-the-repair-convention-the-visionclaw-register-generator-the-repository-locator-and-the-partial-record-refusal) | VF-06 |
| `VF-06.10` | [VF-06.9](visionflow/06-diagram-tooling.md#vf-069-citation-resolution-waivers-and-the-exit-decision) | VF-06 |
| `VF-06.12` | [ET-16.6](estate-today/16-visionflow-gates.md#et-166-the-diagram-gate-what-runs-where) | ET-16 |
| `VF-08.1` | [ET-16.7](estate-today/16-visionflow-gates.md#et-167-where-visionflows-own-pages-are-still-behind) | ET-16 |
| `VF-08.12` | [ET-16.7](estate-today/16-visionflow-gates.md#et-167-where-visionflows-own-pages-are-still-behind) | ET-16 |
| `VG-01.1` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `VG-01.3` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `VG-01.4` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `VG-03.1` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `VG-03.6` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `VG-04.1` | [ET-05.1](estate-today/05-publishing-the-corpus.md#et-051-the-pipeline-and-every-point-where-it-fails-closed) | ET-05 |
| `VG-05.1` | [ET-14.1](estate-today/14-ontomark-build.md#et-141-one-rule-for-what-is-public) | ET-14 |
| `VG-05.3` | [ET-14.4](estate-today/14-ontomark-build.md#et-144-two-digests-two-meanings) | ET-14 |
<!-- END GENERATED DIAGRAM INDEX -->

For a source-accessible closeout checkout, run `node scripts/diagram-index-gen.cjs docs/diagrams --check --strict-citations --worktree-citations`. Unlike advisory `--cite-check`, this rejects every citation diagnostic and cannot be combined with `--no-source-paths`. Passing still establishes citation hygiene only; retain source hashes and claim-level review evidence.

`--worktree-citations` explicitly checks current source bytes. The default citation reader prefers declared revisions and falls back to working files when that revision/path cannot be read; its success must not be labelled current-worktree verification.
