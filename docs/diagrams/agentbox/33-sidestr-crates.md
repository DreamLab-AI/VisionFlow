---
id: AB-33
title: sidestr crates moved to sidestr-rs — the pointer, the AGPL consumption boundary, and the chain instance agentbox keeps
area: agentbox
governing:
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [ADR-2106, ADR-2112]
sources:
  - ../project/agentbox/crates/sidestr/README.md
  - ../sidestr-rs/Cargo.toml
  - ../project/agentbox/docs/adr/ADR-2112-sidestr-crates-live-in-sidestr-rs.md
  - ../project/agentbox/docs/adr/ADR-2106-sidestr-crates-are-agpl-derivatives-of-siding-published-and-consumed.md
  - ../project/agentbox/docs/developer/licensing.md
  - ../project/agentbox/scripts/ci/check-crate-licensing.sh
  - ../project/agentbox/scripts/ci/check-sidestr-sources.py
  - ../project/agentbox/scripts/activation/sidechain-witness-replay/Cargo.toml
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/lib/sidestr-agent.nix
verified_commit: {agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, sidestr-rs: 17da8b8e5b2c2decf94551ecb4ea47c732669214}
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (elsewhere): the crates live in the public `sidestr-rs` repository; `sidestr-estate` records the consumption boundary (`docs/adr/ADR-2106…`, `docs/adr/ADR-2112…`)."
---

## For developers

On 2026-09-23 the five `sidestr-*` crates (`header`, `core`, `nostr`, `wallet`, `round`) split out with their history to `DreamLab-AI/sidestr-rs` (`../project/agentbox/docs/adr/ADR-2112-sidestr-crates-live-in-sidestr-rs.md:23-24`), whose workspace has since grown to eleven members; `crates/sidestr/` here holds only a pointer README (ADR-2112), and agentbox keeps the chain **instance** in `config/sidechain/` (see AB-31, AB-32, AB-34).

**Drift (this topic vs agentbox since ad45e7bf8):** the crates this topic cites under `crates/sidestr/` no longer live in agentbox — on 2026-09-23 ADR-2112 moved them with their history and their CI to `DreamLab-AI/sidestr-rs`, leaving a pointer README; the pointer says five crates used to live here and now lists eight published ones, adding `sidestr-hitch`, `sidestr-agent` and `webledgers-teller` (`../project/agentbox/crates/sidestr/README.md:5-17`), and the image additionally bakes the standalone `sidestr-agent` binary from sidestr-rs at a pinned commit (`../project/agentbox/lib/sidestr-agent.nix:29-32`). Crate versions past what agentbox records here are not verifiable from this repository. The current crate graph, oracle ladder and level status are SR-01.

## For the business

Splitting the crates gives them a repository of their own at the cost of a two-repository, crates.io-sequenced change; the licence stays AGPL-3.0-only and anything that depends on the published crates inherits that obligation.

## AB-33.7 The split: sidestr-rs owns the crates, agentbox keeps the chain instance

```mermaid
flowchart TB
    OLD["crates/sidestr/ used to hold the sidestr crates and their own CI<br/>crates/sidestr/README.md:5-6"]
    PTR["crates/sidestr/README.md — pointer only<br/>crates/sidestr/README.md:1"]
    REPO["github.com/DreamLab-AI/sidestr-rs<br/>source, issues, CI, releases<br/>ADR-2112-sidestr-crates-live-in-sidestr-rs.md:34"]
    FIVE["eight published crates: header, core, nostr, wallet, round, hitch, agent, webledgers-teller<br/>of eleven workspace members, three publish = false, all AGPL<br/>../sidestr-rs/Cargo.toml:7-43, crates/sidestr/README.md:9-19"]
    CHAIN["config/sidechain/ — the chain instance agentbox keeps<br/>sealed sidestr:dreamlab document, interim producer, mirror sync<br/>ADR-2112-sidestr-crates-live-in-sidestr-rs.md:36"]
    OLD --> PTR
    PTR --> REPO
    REPO --> FIVE
    PTR -.->|"agentbox hosts the chain, not the crates"| CHAIN
```

**Invariant:** nothing under `config/`, `scripts/`, `flake.nix`, `lib/` or `.github/` names `crates/sidestr`, and no `services/*/Cargo.toml` links a `sidestr-*` crate (`../project/agentbox/docs/adr/ADR-2112-sidestr-crates-live-in-sidestr-rs.md:61-65`); both greps are still empty at this revision. No agentbox service links the crates; the one sidestr-rs build in the image is the standalone `sidestr-agent` binary (Tension under AB-33.8).

## AB-33.8 The AGPL consumption boundary

```mermaid
flowchart TB
    R1["consume from crates.io only, never by path or git dependency<br/>ADR-2112-sidestr-crates-live-in-sidestr-rs.md:39"]
    R2["a consumer is AGPL-3.0 in effect and declares it;<br/>no agentbox component links one today<br/>docs/developer/licensing.md:64, docs/developer/licensing.md:68"]
    R3["never under services/, so ADR-2030's permissive<br/>default is untouched<br/>docs/developer/licensing.md:66-67"]
    R4["no permissive crate may depend on them<br/>docs/developer/licensing.md:67"]
    R5["the doc says check-crate-licensing.sh enforces this<br/>docs/developer/licensing.md:70-71<br/>rule 5 now fails a path or git sidestr-* dependency in any Cargo.toml<br/>check-crate-licensing.sh:25-30, check-crate-licensing.sh:123-138, check-sidestr-sources.py:59-67<br/>RESOLVED at agentbox 0693c761: it once checked only services/ licence texts<br/>check-crate-licensing.sh:15-23, check-crate-licensing.sh:69"]
    R1 --> R2 --> R3 --> R4 --> R5
```

**Open:** `solid-pod-rs` becomes AGPL-3.0 in effect the moment it links `sidestr-core` for `AnchorConfirmer`, and its manifest must say so before that edge is added — the edge does not exist yet (`../project/agentbox/docs/adr/ADR-2106-sidestr-crates-are-agpl-derivatives-of-siding-published-and-consumed.md:65-67`).

**Tension (ADR-2112 and licensing.md vs what enforces them):** the record says agentbox consumes the sidestr crates from crates.io only, never by path or git dependency (`../project/agentbox/docs/adr/ADR-2112-sidestr-crates-live-in-sidestr-rs.md:39-41`); since `d0fa1b80b` the image bakes the `sidestr-agent` binary for the faucet by fetching sidestr-rs from GitHub at a pinned commit — 0.6.0 at `60259e84` at this revision (`../project/agentbox/lib/sidestr-agent.nix:29-32`). It links no agentbox crate, so the permissive boundary holds, but the build source is a git revision, not crates.io. Separately, the licensing doc says the CI gate enforces the sidestr rule, that no permissive crate may depend on the crates and a linking component declares AGPL (`../project/agentbox/docs/developer/licensing.md:66-71`). At the earlier stamp the gate only walked `services/*/Cargo.toml` and checked each crate's declared licence against its texts. Rule 5 now parses every `Cargo.toml` and `.cargo/config.toml` in the repository with `tomllib` and fails a dependency whose real package name starts `sidestr-` or `sidestr_` when it has a `path` or `git` source, whether renamed, dotted, in a `patch` or `replace` table, or named in a config `paths` array (`../project/agentbox/scripts/ci/check-crate-licensing.sh:25-30`, `../project/agentbox/scripts/ci/check-crate-licensing.sh:123-138`, `../project/agentbox/scripts/ci/check-sidestr-sources.py:59-67`, `../project/agentbox/scripts/ci/check-sidestr-sources.py:131-158`). A registry version passes by design (`../project/agentbox/scripts/ci/check-sidestr-sources.py:60-61`), so the crates.io-only rule is enforced for Cargo manifests, and the one manifest outside `services/` that names the crates, a throwaway AGPL replay binary, takes `sidestr-core` and `sidestr-header` by exact registry version (`../project/agentbox/scripts/activation/sidechain-witness-replay/Cargo.toml:11`, `../project/agentbox/scripts/activation/sidechain-witness-replay/Cargo.toml:16-18`). It still never inspects what a dependency edge implies for the licence: a `services/` crate that declared `MIT OR Apache-2.0` and took a registry `sidestr-*` dependency would pass, so the permissive-crate half of the rule is documented, not enforced. The nix build is outside the scan too: the `sidestr-agent` git fetch above is not a dependency of any scanned manifest and passes CI.
