# VisionFlow: instructions for agents

VisionFlow is the canon and coordination repository of the DreamLab estate: the cross-repository view, the decision records, the diagrams, the open-work register and the visionflow.info website. It holds no runtime of its own.

## Purpose

Open-source research into a collaborative platform, a marketing umbrella and a foil for the owner's training. It seeks no customers or users, though it should serve and explore real needs, and each component is meant to be useful on its own and reusable. Read the owner's own words in [`docs/purpose.md`](docs/purpose.md) before judging any part of the estate. Do not apply commercial tests to it.

## Where open work lives

One register: [`docs/open-work/register.jsonl`](docs/open-work/register.jsonl), with its views [`docs/open-work/README.md`](docs/open-work/README.md) and [`docs/open-work/by-seam.md`](docs/open-work/by-seam.md). [`docs/current-focus.md`](docs/current-focus.md) explains how it is kept. A list of open work anywhere else is a defect: add its items to the register instead of starting another list.

## How repositories are laid out

Agents run in [Stratum](https://github.com/DreamLab-AI/stratum) workspaces. Agentbox, the earlier runtime, is retired and private ([ADR-2026](docs/adr/ADR-2026-agentbox-to-stratum.md)).

- In a Stratum workspace the operator mounts selected checkouts at `/projects/<name>`. VisionClaw is `/projects/AR-AI-Knowledge-Graph`. A repository missing from `/projects` is not mounted; it may still exist.
- Diagrams and some scripts cite siblings by their older names (`../project/` for VisionClaw, `../<name>/` for the rest). Map them to `/projects/…`; do not treat them as paths.
- Paths under `~/workspace/` or `/home/devuser/workspace/` were Agentbox container paths and do not exist here.
- [`docs/readers-map.md`](docs/readers-map.md) walks one change through the estate, and links a diagram for each step. [`docs/diagrams/estate-today/`](docs/diagrams/estate-today/) describes the code as it stands; a panel marked **Superseded** anywhere else is history.
- [`docs/architecture/repository-map.md`](docs/architecture/repository-map.md) gives every repository's GitHub identity, visibility and role.

## Rules that matter

- **Read VisionFlow at the remote head.** A local checkout may be behind `origin/main` and may hold someone else's uncommitted work. Fetch, then read through git (`git show origin/main:<path>`, `git ls-tree -r --name-only origin/main -- <dir>`), and make changes in a worktree branched from `origin/main`, not in the shared checkout.
- **One register for open work** (above). A change that fixes an item updates its register line in the same change.
- **Decision records are appended, never rewritten.** Add a dated ruling, amendment or re-verification note to a record under `docs/adr/`; do not edit its original text. Header fields follow the [status contract](docs/architecture/adr-status-contract.md), with decision, implementation and activation as independent axes. A new record copies [`docs/adr/TEMPLATE.md`](docs/adr/TEMPLATE.md) and takes the next free number. Regenerate the index with `node scripts/adr-index-gen.cjs docs/adr` and check it with `--check`.
- **The code wins.** Where a document or record describes something the code has moved away from, say what the code does and leave a dated note; do not restore a superseded design.
- **Decisions are the owner's.** Record a change the owner has made as `proposed` until the owner ratifies it, and report choices that need the owner rather than making them.
- **Keep dates and numbers honest.** State versions and counts only with their source and date, or leave them out where they would go stale.
