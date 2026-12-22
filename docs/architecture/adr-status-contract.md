# ADR status and evidence contract

Effective closeout interpretation, 2026-09-07. This makes the existing three-axis ledger schema explicit; it does not ratify proposed decisions or promote deployed state.

| Axis | Values | Question answered |
|---|---|---|
| Decision | proposed, accepted, rejected, superseded | Has the architecture decision been adopted? |
| Implementation | none, partial, complete | How much of the stated implementation scope exists? |
| Activation | inactive, staged, live | Where has that implementation been activated? |

The axes are independent, not one ordered completion scale. Accepted/partial/live is valid when an adopted design has only part of its scope running. Proposed/partial/inactive is valid for a candidate implementation. Complete/staged does not establish live acceptance. A rejected or superseded design can leave implementation or deployed residue; record that residue and its removal requirement instead of rewriting its status to make the tuple look tidy.

`verified_commit` and `verified_paths` bind source claims. A source test cannot promote activation. A runtime claim needs the effective profile, loaded artefact identity, target and an observed acceptance result. A failed check remains evidence even when a later repair passes. Missing deployment evidence remains unknown; it is not an inferred failure or an inferred success.

A supersession edge means the successor replaces the predecessor's decision scope. A `lineage` mention means ancestry or rationale and must not be converted automatically into supersession. A partial amendment needs a section-level mapping. Frozen archives remain historical under the corpus-consolidation decisions. An empty `supersedes` list is not itself a defect; missing disposition for an applicable old obligation is.

From 2026-10-31 (ADR-2007) a record also carries `evidence_class` (`source`, `test`, `ci`, `deployment`, `runtime`; join several with `+`) and `acceptance_boundary` (what the evidence does and does not establish). `adr-index-gen --check` requires both on records dated on or after that cut-over and validates them wherever present; earlier records are not backfilled. The ledger generator validates enum membership and required fields. Estate source-review tables, historical routing maps and test/runtime receipts establish the additional meaning. The [2026-09-07 audit](../estate-review/2026-09-07-estate-audit.md) supplies the current mappings and limits. The [estate open-work register](../open-work/README.md) records current deployment obligations (VisionClaw's `docs/TODO-unified.md` board is generated from it); the [historical disposition annex](../estate-review/closeout/2026-09-07-historical-disposition-annex.md) resolves the audited section-level routing without ratifying frozen proposals.

From 2026-11-23 (agentbox ADR-2217) a record may also carry `guard:`, a list naming the tests that enforce its decision: each entry is a repository-relative `path` or `path#name`, resolved like `verified_paths`. The canonical checker (`scripts/adr-index-gen.js`, published from VisionFlow since 2026-12-20, see below; pinned by visionGraph, knowledgeGraph, ontomark and ontomark-obsidian) fails only when a guard is present and malformed, its file is missing, or `#name` does not occur in that file. It is static (no test is run) and optional for every status; vendored checkers (VisionFlow, VisionClaw, the forum kit, dreamlab-ai-website) accept the key but do not yet enforce it.

## Canonical checker

From 2026-12-20 the estate's canonical ADR ledger checker is VisionFlow's [`scripts/adr-index-gen.js`](../../scripts/adr-index-gen.js). It was published from Agentbox until that repository became private on 19 December, after which every consumer's fetch returned 404. VisionFlow's copy is byte-identical to the one consumers already pinned (Agentbox `1ea5494a1a9eca5e8da62a3f7db7354970b1c0f2`), so its sha256 is unchanged; only the repository and commit in each consumer's pin move. Its licence (AGPL-3.0-only, as in Agentbox) is stated in [`scripts/adr-index-gen.js.license`](../../scripts/adr-index-gen.js.license).

VisionFlow's own ledger is still validated by `scripts/adr-index-gen.cjs`, an older and narrower checker (no `--check-index`, no `.ledger.json`). It is not the canonical checker and consumers must not pin it.

A consumer pins the checker by VisionFlow commit, never by branch or tag, and verifies the download before running it:

```bash
ADR_CHECKER_REPO="DreamLab-AI/VisionFlow"
ADR_CHECKER_SHA="<a VisionFlow commit on main that contains scripts/adr-index-gen.js>"
ADR_CHECKER_SHA256="58c4bfcfa5732931c277605875f7c4c58d7622b0a7ff759e38341ed57c30e04c"
ADR_CHECKER_URL="${ADR_CHECKER_URL:-https://raw.githubusercontent.com/${ADR_CHECKER_REPO}/${ADR_CHECKER_SHA}/scripts/adr-index-gen.js}"
```

To change the checker, edit `scripts/adr-index-gen.js`, put its new sha256 in the `ADR_CHECKER_SHA256` line above in the same commit, and re-pin each consumer to a commit that contains it. `tests/gates/adr-checker-pin.test.sh` fails while the file and this line disagree.
