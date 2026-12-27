---
id: ADR-2026
title: Stratum replaces Agentbox as the estate's agent runtime; Agentbox is retired, private and kept only for jobs not yet moved
date: 2026-12-20
decision_status: proposed
implementation_status: partial
activation_status: live
supersedes: []
superseded_by: []
verified_commit: 9e1040b1c8753aa5ca4385f46bd69334a3f1ef54
verified_paths: [stratum:docs/design/ADR.md, stratum:docs/design/agentbox-retirement.md, stratum:deploy/Dockerfile, dreamlab-stratum:docs/runbooks/migration-2026-12-19.md, dreamlab-stratum:SKILL-MIGRATION.md, .github/workflows/deploy.yml, .github/workflows/drift-counter.yml, .github/workflows/harness-fitness-gates.yml, scripts/estate-health/roster.json]
owner: jjohare
review_trigger: the owner ratifies, amends or rejects this record; Agentbox is retired on a host under Stratum D23 (record the host and date here); a second member is admitted to a node while hub servers hold file credentials (Stratum D22 forbids it); a nightly dream cycle or the scheduled diagram review runs under Stratum; any item in the not-carried list gains a Stratum decision
repo: visionflow
domain: BASELINE-visionflow.md
lineage: "Records the estate-level effect of Stratum D13 (Agentbox capability disposition, from 2026-12-03), D22 (capability transfer) and D23 (host retirement), both dated 2026-12-16, in stratum docs/design/ADR.md and docs/design/agentbox-retirement.md. Fires the roster review triggers of ADR-2007 and ADR-2008. Bears on ADR-2010, ADR-2011, ADR-2019 and ADR-2020, whose carriers were Agentbox."
evidence_class: source+ci+runtime
acceptance_boundary: "Established: Stratum's source and release history at stratum 1cef320 (five commits after tag v0.1.0-alpha.30, which is b6c3af7, released 2026-12-19); Agentbox's visibility (gh repo view, 2026-12-20: private, last push 2026-12-12); VisionFlow's deploy log of 2026-12-20 (the Agentbox checkout fails with 'repository not found'); and, at runtime, the Stratum workspace this record was drafted in (its skill list and service status, read on 2026-12-20). Not established: which hosts still run Agentbox, whether any Agentbox job still runs, whether Agentbox's pod or forge still serves anyone, and the state of any other member's workspace or any other node. The not-carried and not-yet-available lists come from Stratum's register, the 19 December migration record and one workspace; they are not a full inventory."
---

# ADR-2026 — Stratum replaces Agentbox as the estate's agent runtime; Agentbox is retired, private and kept only for jobs not yet moved

> **Awaiting the owner's ratification.** The owner made this change; this record writes it down. It has not been ratified, so `decision_status` is `proposed`. Implementation and activation describe what is true on 20 December 2026.

## Context

- Until December 2026 the estate's agents ran in **Agentbox** (`DreamLab-AI/agentbox`), a Nix-built container with skills, MCP tools, a governed memory server, a Solid pod, a Nostr bridge, the nightly dream adapter and a set of media and model sidecars. VisionFlow's canon, diagrams, CI and decision records assumed it throughout.
- **Stratum** (`DreamLab-AI/stratum`, public) began on 2026-12-03 (first commit `a56364d`, tag `v0.1.0-alpha.1` the same day) as a general, operator-run node: isolated agent workspaces, member-owned Solid pods, `did:nostr` identity, owner-signed grants and approved applications run as jobs. Its latest release is `0.1.0-alpha.30` (2026-12-19).
- VisionFlow brought Stratum into its roster and diagrams on 2026-12-06 (`ed31468`). Stratum's register recorded the operator's choice to retire the Agentbox fleet on 2026-12-16 (D22 and D23, `8c629f9`). DreamLab's own deployment lives in the private `DreamLab-AI/dreamlab-stratum`.
- On 2026-12-19 the Agentbox repository became private (VisionFlow `849ca2c`), the sidestr chain operations moved from Agentbox's `config/sidechain` to the private `DreamLab-AI/sidestr-estate` (`9e49925`), and DreamLab's migration record of that date put activation, admission expansion and host retirement on hold pending operator decisions.

## Decision

**Stratum is the estate's agent runtime.** Agents work in Stratum workspaces; members' pods are Stratum pods. A document, diagram or record that needs "where agents run" names Stratum. Repositories in a Stratum workspace are mounted at `/projects/<name>`, with VisionClaw at `/projects/AR-AI-Knowledge-Graph`.

**Agentbox is retired as the runtime.** Its repository is private and is kept only for jobs that have not yet moved and as a recovery reference (Stratum D23's "cold archive"). It is not on the nightly roster. Nothing new is built on it, and canon does not describe it in the present tense.

**What Stratum does differently.** Each capability moves to one owner under Stratum's public contracts instead of behind a compatibility layer (D22). In particular:
- workspaces are containers on a dedicated rootless daemon reached only by `stratum-runner`, with all capabilities dropped and seccomp required (D05);
- secrets for applications are released per lease by the signer, and the signer keystore is archived with `age` (D08, D14);
- the node's door is NIP-98 with a canonical-origin check and no bearer routes (D02, D04);
- the agent environment is a profile applied in three tiers, with a read-only floor tier and a decline recorder (`stratum-floor`) in place of Agentbox's boot script (D15);
- skills come from a content-addressed store and optional published modules (D09, D29);
- workspace egress goes through an allow-listing proxy by default (D09);
- pods run `solid-pod-rs-server` built from its crates.io release with default features (`stratum deploy/Dockerfile`), so the forge and mirror Agentbox enabled are not compiled in (see ADR-2019's note of 2026-12-20).

**What Stratum deliberately does not carry.** D13 gives a disposition for each Agentbox capability and makes no parity commitment. It does not carry trajectory capture and learned patterns (a later opt-in package, after telemetry questions T1 to T14 are answered), the approval and elevation flow (out of the first release), Agentbox's repairs of its own historical state, services that listen on a network interface with credentials minted at boot, boot-time reconciliation of outside state, or the mobile session mirror (owner decision, 2026-12-07). Agentbox launched every session harness with permission prompts skipped (agentbox ADR-2215); Stratum keeps that only as an opt-in alias (`dspb`, `deploy/Dockerfile.workspace.workhorse:169`).

**What D13 leaves open.** The 2026-12-20 decision-record census found ten Agentbox capabilities with no row in D13. Stratum added the rows the same day (`3a9e14f`, `docs/design/ADR.md:79-90` at `e4a13e0`), so each now has a recorded answer, though most of the answers are "open":
1. secret rotation, custodians and break-glass: **open**;
2. model roles and advisor checkpoints: **open**;
3. the cross-vendor review gate: **not carried at run time**; whether a runtime gate is wanted is open;
4. the nightly dream cycle and its human merge gate: **open**;
5. the harness permission (deny) floor: **open**;
6. memory erasure: **open** (D13's row and D26's draft disagree on whether a retired member's memory database is kept);
7. the task-approval pipeline and its per-task token: approval is **out of the first release**, and the token is **carried differently**, as the job lease;
8. the seccomp and gate-key CI checks: seccomp is **carried at run time**; there is no CI check of either kind;
9. the activity sink (the Codescape activity hook): **open**;
10. typed decisions: **not Stratum's**; where they are re-homed is open.

D13's "loopback Prometheus metrics" is decided but not built.

**What a Stratum workspace does not yet have that estate documents assume.** Checked in the workspace this record was drafted in, on 2026-12-20, and in DreamLab's migration record:
- **No nightly dream cycle.** VisionFlow's `dream.config.json` declares a nightly rotation (ADR-2008). The workspace has no scheduler or dream tool. The `jobs/dream-roster` package in dreamlab-stratum is built and trialled, but the migration record says no live schedule was changed. The last VisionFlow dream night in `docs/dream-cycle/LEDGER.md` is 2026-11-15.
- **No scheduled diagram review.** The `sealmap-review` skill is listed but unavailable (`stratum-sealmap-review` is not on `PATH`), and no job or timer runs it.
- **The governed corpus is unavailable** (the workstation service check reports `corpus: unavailable`). The migration record keeps two independent corpus restores, writer fencing and all 39 behaviour cases outstanding.
- **Applications not bound for the member:** browser tools, research and search, mail, ComfyUI, scene, QGIS, decision tools and the swarm board. Skills that depend on them (for example `context7`, `host-webserver-debug`, `swarm-advanced`) are listed but unavailable. The model gateway socket that `web-summary` expects is absent, and `podcast-knowledge-ingest` lacks its command.
- **Host retirement and recovery are not done.** D23's retirement of Agentbox on each host has no recorded evidence, and the node restore drill remains open in the migration record.
- **Interim credentials.** Consultant and search servers run as hub servers with root-owned file credentials, acceptable only while a node has one member (D22, "outstanding").

## Consequences

- **Diagrams.** The `agentbox` area (47 topics) is a historical record of Agentbox at its stamps and is frozen, not re-verified. VisionFlow's `docs/diagrams/stratum/` is an older corpus than Stratum's own `docs/diagrams/`. Estate topics that route flows through Agentbox need rewriting around Stratum, not re-stamping. Topic files keep the old sibling spelling (`../project/…`) as a stable name; `scripts/lib/diagram-repo-roots.cjs` maps it to where each checkout lives.
- **The open-work register.** `docs/open-work/seams.json` lists `stratum`, `dreamlab-stratum` and `sidestr-estate` as components and marks `agentbox` as retired, so the register holds Stratum items (`37c338a`).
- **CI that fetched from Agentbox.** VisionFlow's `deploy.yml` checks Agentbox out with `continue-on-error`; since 2026-12-19 the checkout fails, so the self-description drift counter (ADR-2005) only reports. `drift-counter.yml` and `harness-fitness-gates.yml` make the same checkout without `continue-on-error` and will fail on their next run. Outside VisionFlow, ontomark's `scripts/adr-ledger.sh` fetches the canonical ADR checker from Agentbox and the forum's CI checks Agentbox out; both now fail. The canonical checker named in the [status contract](../architecture/adr-status-contract.md) has to be published from a public repository.
- **Records whose carrier was Agentbox.** ADR-2019 (forge on in shipped pods) is no longer true of shipped pods; see its note of 2026-12-20. The Agentbox column of ADR-2010's augmentation grid and ADR-2011's Agentbox authority class have no Stratum successor. ADR-2020's Pele pin is no longer checked on the two Agentbox surfaces. ADR-2023's "Agentbox image rebuild" step is obsolete.
- **The roster.** The change fires ADR-2007's and ADR-2008's roster review triggers. Stratum is on the roster; Agentbox is not. dreamlab-stratum and sidestr-estate are private and not on it.
- **Cost.** Until the open D13 rows and the missing jobs are decided and built, documents that assume them describe something no current workspace does. They should say so rather than describe Agentbox in the present tense.

## Verification

Read on 2026-12-20, at VisionFlow `e2ba627`, stratum `1cef320` (five commits after tag `v0.1.0-alpha.30`, which is `b6c3af7`) and dreamlab-stratum `fcba491`:
- `gh repo view DreamLab-AI/agentbox --json visibility,isArchived,pushedAt`: `PRIVATE`, not archived, last push 2026-12-12. `gh release list -R DreamLab-AI/stratum`: `0.1.0-alpha.30` published 2026-12-19.
- `git log` in stratum: first commit `a56364d` and tag `v0.1.0-alpha.1` on 2026-12-03; D13 present since `a3cb8a1` (2026-12-03); D22 and D23 added in `8c629f9` (2026-12-16).
- stratum `deploy/Dockerfile:28-36,200-213`: `solid-pod-rs-server` from crates.io at `SOLID_POD_RS_SERVER_VERSION` (`0.5.0-alpha.28`), "default features"; that crate's `[features] default = []` (solid-pod-rs tag `v0.5.0-alpha.28`).
- The ten capabilities are the census's list (its section 3, "D13 needs rows for"), checked against D13's table at stratum `1cef320` (`docs/design/ADR.md:44-56`), which had no rows for them, and again at `e4a13e0`, which does.
- Runtime, in this workspace: `skills_list` reported the skills and unbound applications named above as unavailable; the workstation service check reported `corpus: unavailable`; `stratum-sealmap-review`, `stratum-podcast` and `/run/gateway/gateway.sock` are absent.
- CI: the `deploy.yml` run of 2026-12-20 08:29 UTC logs `fatal: repository 'https://github.com/DreamLab-AI/agentbox/' not found`. ontomark `scripts/adr-ledger.sh:18` and nostr-rust-forum `.github/workflows/ci.yml:292` name `DreamLab-AI/agentbox`.
- `implementation_status: partial` because the not-yet-available list above is not empty and D23 has no retirement evidence. `activation_status: live` because agents run in Stratum workspaces on DreamLab's node; that is all the runtime evidence establishes.

## Re-verification note — 2026-12-21

The canonical checker found this record STALE: three of its VisionFlow paths changed after `e2ba627`. Re-read at VisionFlow `37c338a` (the paths in other repositories, `stratum:` and `dreamlab-stratum:`, were not re-read for this note):

- `37c338a` (2026-12-20) removed the Agentbox checkout from `.github/workflows/deploy.yml`, `drift-counter.yml` and `harness-fitness-gates.yml`. The self-description drift counter now reads the Agentbox truth recorded at its pin (`scripts/drift-counter/allowlist.json`, `source_pin.frozen_truth`) and blocks again in `deploy.yml`. The bullet "CI that fetched from Agentbox" above is therefore no longer true of VisionFlow's own workflows; what it says of ontomark and the forum was not re-checked here.
- The canonical ADR checker is now published from VisionFlow (`docs/architecture/adr-status-contract.md` § Canonical checker, 2026-12-20), which meets that bullet's last sentence.
- `scripts/estate-health/roster.json` is unchanged since `e2ba627`.

`verified_commit` moves to `37c338aa53788097ed539ea7527c255006164f09`. `decision_status` stays `proposed` and the other axes are unchanged: neither change bears on the not-yet-available list or on D23's retirement evidence.

## Re-verification note — 2026-12-21 (second)

`.github/workflows/harness-fitness-gates.yml` changed again after the first note, to answer an independent review's findings. Both rounds are published as one commit, `37c338a`, and the file was re-read there. The other three VisionFlow paths did not change in the second round, and the paths in other repositories were not re-read for this note.

- The workflow gains two jobs, `ontomark-pins` (the public consumers' manifests, fetched without credentials) and `open-work` (the register's `--check`), and its `paths:` filters now include every input of the suites `run-all.sh` runs.
- It still makes no Agentbox checkout. Its only mention of Agentbox is the comment saying that the drift counter's Agentbox truth is recorded in `scripts/drift-counter/allowlist.json`. The first note's reading of this file stands.

`verified_commit` moves to `37c338aa53788097ed539ea7527c255006164f09`. `decision_status` stays `proposed` and the other axes are unchanged.

## Correction note — 2026-12-21

A later audit of the decision records found three facts here out of date, and each was checked and corrected in place above before the owner is asked to ratify:

- D13 now has a row for each of the ten capabilities this record called unanswered. Six rows are open, and the other four are answered in whole or part.
- `seams.json` lists Stratum, dreamlab-stratum and sidestr-estate, and `agentbox` is retired there.
- Tag `v0.1.0-alpha.30` is `b6c3af7`. `1cef320`, the commit this record read, is five commits later.

The sentence about the diagram generator's old layout was also stale and is corrected. Agentbox is not on `verified_paths` and was not re-read. `verified_commit` and the three status axes are unchanged.

## Re-verification note — 2026-12-27

The canonical checker found this record STALE because `scripts/estate-health/roster.json` changed: visionGraph moved from the owner's account to DreamLab-AI, and its row now names `DreamLab-AI/visionGraph`. The roster was re-read at `9e1040b1`. What this record says of it still holds: Stratum is on it; Agentbox, dreamlab-stratum and sidestr-estate are not. The paths in other repositories were not re-read, and nothing else in the record was checked again.

`verified_commit` moves to `9e1040b1c8753aa5ca4385f46bd69334a3f1ef54`. `decision_status` stays `proposed` and the other axes are unchanged.
