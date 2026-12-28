# Core repository coverage, 28 December 2026

Full coverage remains unproven. The reverse scan found matching panel evidence for 1,606 of 4,515 selected files. Of 121 conventional entry files, 41 have matching evidence and 80 have no indexed citation. A panel can describe several files through one citation. A single match can also leave most of a file unexplained.

| Repository at sampled commit | Files | Matching | Review only | No citation | Entry files with matches / total |
|---|---:|---:|---:|---:|---:|
| [visionflow fdcb99c3](https://github.com/DreamLab-AI/VisionFlow/tree/fdcb99c332f9b35b0edc12ae67deaf2a8f4f53c2) | 72 | 44 | 0 | 28 | 0 / 2 |
| [visionclaw 4399b3b5](https://github.com/DreamLab-AI/VisionClaw/tree/4399b3b51149ce88a818fc28f31d035b7637585e) | 1763 | 589 | 19 | 1155 | 8 / 18 |
| [stratum 17f95bc3](https://github.com/DreamLab-AI/stratum/tree/17f95bc36591edcc546185054c229570250d4833) | 724 | 315 | 0 | 409 | 14 / 63 |
| [solid-pod-rs 0cdd3577](https://github.com/DreamLab-AI/solid-pod-rs/tree/0cdd3577c74b795031d07a21dae5a7da6d523b6d) | 214 | 148 | 0 | 66 | 1 / 1 |
| [nostr-rust-forum 3edb9955](https://github.com/DreamLab-AI/nostr-rust-forum/tree/3edb99551e66458f3f299dad9d03cf5571e1c661) | 796 | 259 | 1 | 536 | 5 / 15 |
| [ontomark 8389f7ed](https://github.com/DreamLab-AI/ontomark/tree/8389f7ede1f68be57aa7fa8f58b4a43cfad785c3) | 222 | 73 | 2 | 147 | 1 / 2 |
| [loom c9613c1e](https://github.com/DreamLab-AI/loom/tree/c9613c1ecd5569b931bf9eb5dda2eea710786e27) | 148 | 100 | 0 | 48 | 10 / 14 |
| [visiongraph dc2d5690](https://github.com/DreamLab-AI/visionGraph/tree/dc2d5690e6a600a6416fff4a5c37530df299ef89) | 418 | 26 | 0 | 392 | 1 / 3 |
| [codescape 9c488108](https://github.com/DreamLab-AI/codescape/tree/9c4881087cc5d1cedc519ce9b43c02235f9fce94) | 158 | 52 | 0 | 106 | 1 / 3 |

## Repairs after the snapshot

- ES-91.2 now traces the Codescape hook from stdin through its single POST to the process deadline and exit status.
- LM-05.2 now connects the Loom promotion CLI to the existing promotion sequence and records its usage, success and failure exits.
- SP-08.5 now includes NodeInfo and WebFinger discovery alongside the signed inbox sequence.

The tables below describe the original audit snapshot. The outstanding source checks and unresolved excerpts still need review.

## Review order

Recheck VisionClaw binary codecs (VC-14.7), GPU bounds (VC-11.11), PageRank (VC-15.13) and XR halo rendering (VC-51.8) first. All four have source files with only unresolved excerpts. Across the nine repositories 382 files have at least one unresolved excerpt, including 360 that also have a match. A changed excerpt can reflect formatting, relocation ambiguity or a change in behaviour.

The following source checks pair one uncited file per repository with related panels. Extend an existing panel when it can carry the missing decision or failure path.

| Repository | Related panels | Source to check | Finding |
|---|---|---|---|
| visionflow | VF-06.2, VF-06.11 | [`scripts/open-work/src/main.rs`](https://github.com/DreamLab-AI/VisionFlow/blob/fdcb99c332f9b35b0edc12ae67deaf2a8f4f53c2/scripts/open-work/src/main.rs) | Trace register validation and view generation alongside CI. Diagram rendering and indexing have their own evidence. |
| visionclaw | VC-49.3, VC-17.2, VC-34.4 | [`client/crates/scene-effects/src/lib.rs`](https://github.com/DreamLab-AI/VisionClaw/blob/4399b3b51149ce88a818fc28f31d035b7637585e/client/crates/scene-effects/src/lib.rs) | Room admission, presence and ontology reports have evidence. Check the WASM particle path separately from graph physics. |
| stratum | ES-10.13, stratum/ND-01.6 | [`commands/cad/src/bin/cad.rs`](https://github.com/DreamLab-AI/stratum/blob/17f95bc36591edcc546185054c229570250d4833/commands/cad/src/bin/cad.rs) | The controller listen policy and offline commands have evidence. Check the staged release requirement for the separate CAD launcher. |
| solid-pod-rs | SP-02.1, SP-08.5 | [`crates/solid-pod-rs-activitypub/src/discovery.rs`](https://github.com/DreamLab-AI/solid-pod-rs/blob/0cdd3577c74b795031d07a21dae5a7da6d523b6d/crates/solid-pod-rs-activitypub/src/discovery.rs) | Follow NodeInfo discovery and WebFinger delegation separately from signed inbox processing. |
| nostr-rust-forum | NF-24.3, ES-91.1 | [`crates/nostr-bbs-agent-signer/src/approvals.rs`](https://github.com/DreamLab-AI/nostr-rust-forum/blob/3edb99551e66458f3f299dad9d03cf5571e1c661/crates/nostr-bbs-agent-signer/src/approvals.rs) | Relay promotion has a concurrency guard. Trace the signer’s pending requests, owner decisions and local state files. |
| ontomark | OM-08.1, ES-91.4 | [`.github/workflows/release.yml`](https://github.com/DreamLab-AI/ontomark/blob/8389f7ede1f68be57aa7fa8f58b4a43cfad785c3/.github/workflows/release.yml) | Check release assets and hashes for the CLI and plugin engine. Recheck the changed engine build script. |
| loom | LM-02.1, LM-05.2 | [`crates/loom-facade/src/bin/promote_generation.rs`](https://github.com/DreamLab-AI/loom/blob/c9613c1ecd5569b931bf9eb5dda2eea710786e27/crates/loom-facade/src/bin/promote_generation.rs) | The promotion sequence already has a panel citing promote.rs. Verify CLI argument handling and error exits there before adding a view. |
| visiongraph | ES-11.3, VG-07.1 | [`.github/workflows/proofs.yml`](https://github.com/DreamLab-AI/visionGraph/blob/dc2d5690e6a600a6416fff4a5c37530df299ef89/.github/workflows/proofs.yml) | Trace Lean proof checks and their triggers separately from publication and RDF admission. Research and publishing tools inflate the file count. |
| codescape | CS-03.1, ES-91.2 | [`crates/codescape-hook/src/main.rs`](https://github.com/DreamLab-AI/codescape/blob/9c4881087cc5d1cedc519ce9b43c02235f9fce94/crates/codescape-hook/src/main.rs) | The hook library has an allowlist panel. Verify stdin handling, the reporting deadline, no retry and successful exit on failure in the launcher. |

## Reading the evidence

Run [diagram-core-audit.py](../../scripts/diagram-core-audit.py) with the [revision map](2026-12-28-core-reverse-coverage.json) and a strict drift export from the sampled VisionFlow tree. The CSV records the repository, revision, path, line, kind, item, evidence, matching panels and unresolved panels. Filter blank items for file counts.

* The index uses measured VisionFlow panel citations, pinned source links in numbered sections and uniquely bound Mermaid references in Stratum’s own topics (prefixed `stratum/`). It skips frozen parts and general prose. Agentbox stays archived. Deployment and Sidestr repositories are outside this sample.
* A match requires identical excerpt bytes at the cited coordinates or a unique exact relocation within the same path. A detail marked `line` overlaps a matching excerpt. A `file` result can point elsewhere in that file. A `review` result has only unresolved references. A `gap` has no indexed reference. Renames and indirect references require human review.
* The scan includes selected implementation languages, GPU and XR sources, SQL, Lean, manifests, deployment files, executable scripts and workflows. It skips common test, example, vendor, generated, archive and documentation paths. Directory conventions vary. The inventory includes some research tools and does not establish which code ships.
* Package, binary and npm rows describe manifests. Route literals and selected type or function names are heuristic candidates. Of 541 route candidates, 236 overlap matching lines. Dynamic registration, clients, macros, protocol variants, actor handlers and failure branches require source review. These figures cannot establish endpoint completeness, runtime reachability or semantic accuracy.

## Follow-up at the pinned VisionClaw revision

VC-14.7 now locates V3 and V5 position dispatch separately from the action and ACK tags. VC-11.11 points to the domain bounds table and its server re-export. VC-15.13 links to the global dangling-mass wrapper. VC-51.8 records the fragment guard for the node halo and the separate radius check for eye-facing speech discs. The links pin the audit revision while the other citations in each topic retain their original stamps.

## Entry point review

The first Stratum grouping below uses panels that cite code in the same crate. These are places to inspect for the launcher's contract. Each row stays open until arguments, startup failure and observable outcomes have been checked against the panel.

| Entry points | Candidate owning panels | What to check |
|---|---|---|
| Egress job, proxy and WebSocket bridge binaries | stratum/WK-07.1, stratum/ES-01.1 | Process mode, admission and failure propagation |
| Gateway and gate | stratum/WS-07.5, stratum/GT-02.5 | Startup wiring and rejection behavior |
| Pod launcher and pod proxy | stratum/GT-03.2, stratum/WK-06.1 | Startup readiness, handoff and teardown |
| Runner and start gate | stratum/WK-03.1, stratum/WK-03.6 | Slot acquisition and refused startup |
| Signer | stratum/ND-06.2, ES-04.12 | Local signing boundary and request refusal |
| Report and skills CLIs | stratum/WK-08.4, stratum/WS-04.1 | Output and failure contracts |

Use one owner for each independently observable behavior. Reuse the owner's panel for an entry point that only delegates. Record a reason for excluding fixtures or generated helpers. A separately shipped tool stays in scope if it adds its own execution, authority or data boundary. The remaining entry points and cross-repository handoffs are still open.

Three Stratum entries are excluded from the shipped-runtime count after source review at the pinned commit.

| Entry point | Reason |
|---|---|
| `crates/stratum-fake-docker/src/main.rs` | Test engine with a flag parser and a delegated fake server. |
| `crates/stratum-pod-launch/src/bin/stand_in.rs` | Launcher test helper that echoes arguments and environment. |
| `crates/stratum-runner/src/bin/fake_slots.rs` | End-to-end test runner with injected filesystem facts. Requires the fake feature, which the images do not enable. |

## Alignment pass across the nine repositories

| Repository | Panel | Behavior checked or added |
|---|---|---|
| VisionFlow | VF-06.16 | Open-work register validation and generated views |
| VisionClaw | ES-21.6, VC-11.11, VC-14.7, VC-15.13, VC-51.8 | Workspace launch preflight and handoff, plus the four drift findings |
| Stratum | ES-21.1 | Gateway startup and shutdown, runner checks, start gate release path, pod launcher errors and the three egress launch modes |
| solid-pod-rs | SP-08.5 | NodeInfo and WebFinger discovery beside signed inbox processing |
| nostr-rust-forum | ES-91.1 | Owner approval must match the event reconstructed from the stored request |
| Ontomark | ES-91.4 | CLI and plugin engine release assets with checksum files |
| Loom | LM-05.2 | Promotion command inputs and exit statuses |
| VisionGraph | ES-91.4 | Lean archive integrity check and named build targets |
| Codescape | ES-91.2 | Hook input, single report attempt, deadline and exit behavior |

The added source links use the pinned revisions in the audit. The scan still leaves individual launcher contracts and handoffs open where the pass did not establish behavior coverage. The matching-citation counts in the original snapshot are historical.
