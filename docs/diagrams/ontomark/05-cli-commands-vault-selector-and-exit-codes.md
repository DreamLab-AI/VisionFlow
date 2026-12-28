---
id: OM-05
title: ontomark CLI — commands, vault selector, layouts, exit codes and consumers
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2137, ADR-2147]
sources:
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-cli/src/migrate_cmd.rs
  - ../ontomark/crates/ontomark-cli/src/memory_cmd.rs
  - ../ontomark/docs/DEPRECATION.md
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/reason.rs
  - ../ontomark/crates/ontomark-compile/src/check/gate.rs
  - ../ontomark/crates/ontomark-compile/src/check/conflicts.rs
  - ../ontomark/crates/ontomark-compile/src/check/repair.rs
  - ../ontomark/crates/ontomark-compile/src/input/vocabulary.rs
  - ../ontomark/crates/ontomark-compile/src/input/page.rs
  - ../ontomark/crates/ontomark-compile/src/profile.rs
  - ../ontomark/crates/ontomark-compile/src/profile/layout.rs
  - ../ontomark/profiles/estate/profile.yaml
  - ../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md
  - ../project/crates/vault/src/main.rs
  - ../visionGraph/.github/workflows/publish.yml
  - ../project/.github/workflows/ontology-publish.yml
  - ../project/scripts/ontology/build-local-release.sh
  - ../ontomark/Cargo.toml
  - ../ontomark/crates/ontomark-compile/Cargo.toml
  - ../ontomark/crates/ontomark-compile/src/whelk.rs
  - ../ontomark/crates/ontomark-reason/Cargo.toml
  - ../ontomark/crates/ontomark-reason/src/classify.rs
  - ../ontomark/crates/ontomark-reason/src/profile.rs
  - ../ontomark/crates/ontomark-wasm/Cargo.toml
  - ../ontomark/crates/whelk-el/Cargo.toml
  - ../ontomark/crates/whelk-el/src/lib.rs
  - ../ontomark/crates/whelk-el/src/reasoner.rs
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, visiongraph: 29d6a86dcda466977aeeb3d4faefaeba5f387c0a, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb}
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

Restamped at ontomark 4b9d15d on 2026-11-02. The `ingest` verb is now in the command tree (`ontomark-cli/src/main.rs:147-150`) and is shown in OM-05.1; its pipeline is mapped in [OM-08](08-external-source-ingest.md).

## OM-05.4 Repo-root discovery and profile resolution — before any verb runs

```mermaid
flowchart TD
    START["run: Cli::parse<br/>ontomark-cli/src/main.rs:722"]
    EXPL{"--repo given?<br/>ontomark-cli/src/main.rs:514-518"}
    P1["start = the explicit path"]
    P2["start = current_dir"]
    DISC["Vocabulary::discover start<br/>canonicalise start, then walk it and its ancestors for<br/>ontology/vocabulary.yaml; a start that cannot be resolved is an io error<br/>vocabulary.rs:669-673, vocabulary.rs:685-701"]
    ESTATE["found: root = vocabulary path .parent().parent()<br/>the directory ABOVE ontology/, estate_shape true<br/>ontomark-cli/src/main.rs:520-531"]
    PLAIN["NotAVault: start is a plain Obsidian vault and is the root,<br/>built-in vocabulary, estate_shape false; a start that is not a directory is an error<br/>ontomark-cli/src/main.rs:532-543, vocabulary.rs:697-700"]
    BADV["a vocabulary file that exists but does not parse is still an error, exit 1<br/>ontomark-cli/src/main.rs:544-551"]
    PROF{"--profile?<br/>ontomark-cli/src/main.rs:558-578"}
    EST["estate -> ontomark_profile_estate<br/>ontomark-cli/src/main.rs:560"]
    GEN["generic -> Profile::generic<br/>ontomark-cli/src/main.rs:561"]
    YAML["other string -> read and parse YAML file, layout kept as written<br/>ontomark-cli/src/main.rs:562-566"]
    AUTO["unset: estate if estate_shape, else generic<br/>ontomark-cli/src/main.rs:567-568"]
    FLAT["built-in profile on a plain vault takes Layout::flat:<br/>knowledge = the root, no working vault, layout.excluded kept<br/>ontomark-cli/src/main.rs:570-576, ontomark-compile/src/profile.rs:520-526"]
    LCHK["profile.layout.validate before any verb: invalid, escaping or overlapping role roots refuse, exit 2<br/>ontomark-cli/src/main.rs:725, profile/layout.rs:190-192"]
    LOAD["load: layout.root_of per kind, load_excluding each<br/>ontomark-cli/src/main.rs:588-598"]
    START --> EXPL
    EXPL -->|yes| P1
    EXPL -->|no| P2
    P1 --> DISC
    P2 --> DISC
    DISC -->|found| ESTATE
    DISC -->|none| PLAIN
    DISC -.->|parse error| BADV
    ESTATE --> PROF
    PLAIN --> PROF
    PROF --> EST
    PROF --> GEN
    PROF --> YAML
    PROF --> AUTO
    PLAIN --> FLAT
    ESTATE --> LCHK
    FLAT --> LCHK
    LCHK --> LOAD
    n1["INVARIANT: no discovered vocabulary means a plain vault;<br/>selected absent roles refuse, migrate plan included, which checks root_of for every selected kind before planning —<br/>migrate_cmd.rs:144-146<br/>ontomark-compile/src/profile.rs:573-588"]
    n2["INVARIANT: the generic profile is reachable by auto-detection, because only a plain vault<br/>lacks the vocabulary file; an explicit --profile estate on a plain vault still gets the flat layout —<br/>ontomark-cli/src/main.rs:568-576"]
    PLAIN --- n1
    AUTO --- n2
```
- The `--repo` argument starts an upward search (`ontomark-cli/src/main.rs:514-543`). **Changed by 4b9d15d:** the search starts from the canonical path, so implicit cwd and explicit `--repo .` agree (`vocabulary.rs:685-688`), and `migrate plan` refuses an absent selected role (`migrate_cmd.rs:144-146`); both faults were reproduced by the [layout audit](../../estate-review/2026-11-01-ontomark-layout-and-shared-checks.md), and [OM-12](12-shared-layout-checks.md) owns the shared check.

## OM-05.7 whelk-el — the published OWL 2 EL reasoner crate under gate and build

```mermaid
flowchart TB
    subgraph CLIP["ontomark-cli — the two verbs that reason"]
        direction TB
        GATEV["gate builds a WhelkEl classifier<br/>ontomark-cli/src/main.rs:777"]
        BUILDV["build passes WhelkEl to build::run_with<br/>ontomark-cli/src/main.rs:926-931"]
    end
    subgraph COMP["ontomark-compile — feature whelk-el, on by default"]
        direction TB
        FEAT["feature whelk-el enables dep:ontomark-reason, not whelk-el itself<br/>ontomark-compile/Cargo.toml:15-17,24"]
        ADAPT["WhelkEl.classify maps ElInput to axioms and calls ontomark_reason::classify<br/>whelk.rs:29-31; refusals come from ontomark_reason::check, whelk.rs:99-104"]
        ORACLE["whelk-el is only a dev-dependency here: the independent parity oracle<br/>ontomark-compile/Cargo.toml:50-52, whelk.rs:157"]
    end
    subgraph REASON["ontomark-reason 0.1.2 — profile check and classification facade"]
        direction TB
        RDEP["depends on whelk-el 0.1.1<br/>ontomark-reason/Cargo.toml:3-4,18"]
        PREP["accepted axioms translated and handed to a Saturation<br/>classify.rs:222-225"]
    end
    subgraph WEL["crates/whelk-el 0.1.1 — workspace member, own version"]
        direction TB
        META["OWL 2 EL reasoner derived from Whelk and whelk-rs; no I/O,<br/>optional parallel and horned-owl features<br/>whelk-el/Cargo.toml:2-4,14-20"]
        CLASSIFY["classify returns every entailed named subsumption,<br/>pairs to owl:Nothing mark unsatisfiable classes<br/>whelk-el/src/lib.rs:15-18,91-92"]
        SAT["Saturation.run processes at most budget items, so a host<br/>can interleave reasoning and abandon a stale run<br/>reasoner.rs:140-144,236"]
    end
    WASM["ontomark-wasm depends on ontomark-reason too, so the browser engine<br/>reaches the same reasoner — ontomark-wasm/Cargo.toml:18"]
    GATEV --> ADAPT
    BUILDV --> ADAPT
    FEAT --> ADAPT --> RDEP --> PREP --> SAT
    CLASSIFY --> SAT
    ORACLE -.-> CLASSIFY
    WASM --> RDEP
    n1["INVARIANT: whelk-el has no nominal merging, so its nominal consequences are incomplete —<br/>whelk-el/src/lib.rs:67-71; ontomark-reason refuses ObjectHasValue and a one-individual<br/>ObjectOneOf rather than reason over them, ontomark-reason/src/profile.rs:161-172"]
    n2["LIMIT: property ranges, reflexivity, self restrictions and data properties<br/>are not implemented and have no constructor — whelk-el/src/lib.rs:64-65"]
    SAT --- n1
    CLASSIFY --- n2
```
- `whelk-el` is the crates.io package of the same name: a workspace member (`../ontomark/Cargo.toml:15`) whose repository is the workspace's, DreamLab-AI/ontomark (`../ontomark/Cargo.toml:26`). It keeps its own version, 0.1.1, separate from the workspace 0.7.1 (`whelk-el/Cargo.toml:4`, `../ontomark/Cargo.toml:22`).
