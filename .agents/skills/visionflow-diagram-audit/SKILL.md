---
name: visionflow-diagram-audit
description: Audit or update the VisionFlow estate Mermaid corpus. Use with VisionCraft and Mermaid diagrams for coverage, source alignment, consolidation, retirement and verification.
---

# Estate diagrams

Use an isolated worktree at the fetched VisionFlow revision. Record the reviewed head of each source repository. Check remotes and read committed objects, including the historical stamps. Set `DIAGRAM_REPO_ROOTS` to the checkout mappings described in [the corpus guide](../../../docs/diagrams/README.md). Keep audit exports outside the tree.

## Establish evidence

Run from the repository root. Use a fresh temporary directory for each review.

```sh
review=$(mktemp -d)
node scripts/diagram-index-gen.cjs docs/diagrams --strict-citations --drift-json "$review/drift.json" --reject-deleted-sources
python3 scripts/diagram-restamp.py "$review/drift.json" --locations > "$review/locations.csv"
python3 scripts/diagram-restamp.py "$review/drift.json" --review > "$review/changed-claims.csv"
python3 scripts/diagram-restamp.py "$review/drift.json" --coverage > "$review/groups.csv"
python3 scripts/diagram-restamp.py "$review/drift.json" > "$review/moves.patch"
```

If source access fails, recover missing commits from the authorised repository or record the specific unmeasured revision. A deleted source fails the check and appears in `deletedSources`, even without a line citation. Keep the report to trace it. Follow renames through callers before removing a path. Ignore partial CSV output from an unsuccessful command.

## Check coverage from the code side

For the nine core repositories, collect full default-branch SHAs in a JSON map keyed like `docs/estate-review/2026-12-28-core-reverse-coverage.json`. Set `DIAGRAM_REPO_ROOTS` to comma-separated `key=/absolute/path` entries for siblings. Use a strict drift export from the same VisionFlow snapshot and make the source blobs at both revisions available. Run with Python 3.11 or later.

```sh
python3 scripts/diagram-core-audit.py "$review/drift.json" "$review/heads.json" "$review/core.csv"
```

Count blank-item rows once per repository and path. Report entry files separately. Read the `review` column even on matching rows. A file can have both unchanged and unresolved excerpts. If Git reports a missing blob, check partial clone settings, fetch the required objects from the verified remote and rerun before counting gaps.

| Evidence | Next check |
|---|---|
| `line` | Read the enclosing decision. A route candidate can be a client call. |
| `file` | Verify that the cited span explains this specific behaviour. |
| `review` | Compare the stamped excerpt with the current implementation and check for moves or changed outcomes. |
| `gap` | Search related panels, pinned links, native diagrams and delegated libraries before adding a panel. |

Prioritise authority changes, data loss, protocol compatibility and failure handling. For a launcher with a documented library, check what the launcher adds, such as deadlines, retries or exit status. Extend the existing panel when these fit. Record each reviewed responsibility against a panel, an explicit exclusion with a reason, or an open gap. Keep unresolved and unscanned surfaces visible. Never infer complete coverage from a citation ratio.

## Apply VisionCraft to changed behaviour

1. State what the reader should be able to predict. Trace from a live route, command, build target or consumer to the owner of state and its outputs. Check success, rejection, concurrency and recovery. Read the implementation and its tests. Record whether tests were run.
2. Sort changed ranges by panel and file. A deleted branch can leave a misleading edge even when its citation still resolves. Search the whole active corpus for the old symbol, route and outcome, including prose, participant labels and deployment examples. Repair the actual Mermaid. Keep the evidence date and remove obsolete corrections.
3. For a claimed fix exercise a discriminating example and a control. For example, a promotion must preserve a concurrent administrator grant and still promote an unchanged eligible row. For a withdrawn endpoint check both its rejection and the live replacement.
4. Inspect source groups without declarations. Trace responsibilities, including consumers in other repositories. Separate generated bindings, test harnesses, operational tooling and runtime owners. A file count alone cannot establish behavioural coverage.
5. Inspect the relocation patch. It compares source bytes and skips mixed revisions. Read the enclosing symbol before accepting a new stamp. A mixed topic keeps the original stamp until every changed claim for that repository is repaired. Its stable ranges have independent destinations in the CSV. Regenerate the report after edits.

## Keep Mermaid dense

Choose one owner for each behaviour. Use a sequence for ordering and a flowchart for branching. Put admission rules, state transitions and observable failures on edges. Combine repeated setup and use stable IDs to cross-reference detail. Check each removed panel against its successor for unique inputs, decisions, outputs and failure modes. Redirect old IDs directly to a live successor where one exists. Remove fully retired implementations. Preserve Agentbox history byte-for-byte under the archive and exclude it from live coverage. Never turn off a gate to reduce a count.

## Verify delivery

Regenerate the register and repeat the strict check. Run the following checks after the last edit.

```sh
node scripts/diagram-register-gen.cjs --check
node scripts/diagram-index-gen.cjs docs/diagrams --check --render --check-verification --no-source-paths
python3 scripts/check-diagram-render-sources.py docs/diagrams
python3 tests/gates/diagram-restamp.test.py
python3 tests/gates/diagram-core-audit.test.py
for gate in index convention register fetch-stamped
do
  node "tests/gates/diagram-$gate.test.cjs" || exit 1
done
git diff --check
```

Report active and archived counts separately. Distinguish moved evidence, changed evidence, removed paths and unmeasured repositories. Identify any remaining differences and link the dated review. Never claim runtime verification from the citation receipt.
