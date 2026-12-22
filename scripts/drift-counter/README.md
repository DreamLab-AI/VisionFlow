# drift-counter (RES-d)

The canon's self-description drift gate. It single-sources four counted axes
from their substrate-exposed sources of truth and fails CI when any canon figure
disagrees, or when a second distinct figure appears at a policed site.

- **PRD:** [`docs/PRD-gap-close-canon.md`](../../docs/PRD-gap-close-canon.md) §"Automated Self-Description Counter (RES-d)"
- **ADR:** [`docs/ADR-005-gap-close-canon-decisions.md`](../../docs/archive/adr/ADR-005-gap-close-canon-decisions.md) §Decision 2
- **DDD:** [`docs/DDD-gap-close-canon-context.md`](../../docs/DDD-gap-close-canon-context.md) §9 (`DriftCounter`)
- **Canary:** `CANARY-CANON-DRIFT`
- **Evidence:** [`docs/gap-close-evidence/P1-RES-d.md`](../../docs/gap-close-evidence/P1-RES-d.md)

## Axes

| Axis | Source of truth | Exposed by | State |
|---|---|---|---|
| `skills` | `scripts/skill-count-check.js` (`.count`) at the pin, frozen | agentbox (retired) | enforced |
| `mcp-ontology-tools` | `mcp/servers/ontology-bridge.js` `TOOLS` array length at the pin, frozen | agentbox (retired) | enforced |
| `ontology-classes` | Oxigraph `owl:Class` count / committed count file | VisionClaw | unavailable this wave (partial-source) |
| `roster` | forum `agent_registry` | nostr-rust-forum | planned |

## Agentbox is retired: the truth is frozen

Agentbox, the source of the `skills` and `mcp-ontology-tools` axes, was retired
and its repository made private on 19 December 2026, so no runner can check it
out and the gate had fallen back to report-only. Its counts at the pinned
revision (`allowlist.json` `source_pin.revision`) cannot change, so they are
recorded in `source_pin.frozen_truth` (skills 130, mcp-ontology-tools 12,
re-derived on 2026-12-20) and the counter enforces against that record with no
checkout. `DRIFT_AGENTBOX_DIR`, when set to a checkout at the pin, re-derives the
counts and fails if they disagree with the record. The policed sites describe
Agentbox as it was: a site rewritten to describe Stratum leaves the allowlist in
the same commit.

## Run

```sh
node scripts/drift-counter/drift-counter.mjs
DRIFT_AGENTBOX_DIR=/path/to/agentbox-at-pin node scripts/drift-counter/drift-counter.mjs   # re-derive the frozen counts
node scripts/drift-counter/drift-counter.mjs --json     # machine output
node scripts/drift-counter/drift-counter.mjs --quiet    # exit code only
node scripts/drift-counter/drift-counter.mjs --strict   # unavailable axis fails too
```

Exit `1` on any drift on an enforced axis, or when a supplied checkout disagrees
with the frozen record; exit `0` otherwise. CI needs no sibling checkout.

## Design: allowlist-anchored, not a blind grep

`allowlist.json` names every policed assertion site. The gate does **not** grep
the whole tree for `\d+ skills`, because the tree legitimately carries distinct
figures about other subjects — a Ramp/Glass case study's "350 skills", the book's
rhetorical "10-15 agent skills" pilot range, VisionClaw's native "7 MCP tools",
agentbox's "180+ MCP tools" total. None of those describe a tracked axis. Two
match modes:

- **`scan`** (skills): every occurrence of the axis pattern in each listed live
  self-description file must equal the queried truth. The book prose under
  `presentation/` is deliberately excluded from the scan (its current-count
  references are reconciled by hand); only the live docs are scanned.
- **`sites`** (mcp-ontology-tools): each pinned, context-anchored site pattern
  must match once and equal the truth — precise enough never to match the native
  or total MCP-tool figures that share the "MCP tools" phrasing.

Adding a new self-description site requires an allowlist entry; that is the review
contract that keeps the axis single-sourced.

## Partial-source failure mode (ADR-005 §Decision 2)

An axis whose source is not exposed this wave is reported `UNAVAILABLE` and is not
enforced — a source being down blocks *that* axis, not the whole gate. A figure
that *disagrees* with an *available* source is a hard failure. `--strict` turns
unavailability into a failure for a wave that requires every source live. Set
`DRIFT_VISIONCLAW_CLASS_COUNT` (integer) or `DRIFT_VISIONCLAW_CLASS_COUNT_FILE`
(path to a committed count) to enforce the ontology-classes axis once VisionClaw
publishes its `ClassCountSource`.
