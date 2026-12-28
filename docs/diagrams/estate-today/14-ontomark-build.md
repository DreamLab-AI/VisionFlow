---
id: ET-14
title: How ontomark builds the public corpus
area: estate-today
aliases:
  VG-05.3: ET-14.4
  VG-05.1: ET-14.1
  OM-11.3: ET-14.4
  OM-11.2: ET-14.2
  OM-06.5: ET-14.5
  OM-06.3: ET-14.4
  OM-06.2: ET-14.2
  OM-06.1: ET-14.4
  OM-05.6: ET-14.5
  OM-05.3: ET-14.5
  OM-05.2: ET-14.3
  OM-05.1: ET-14.5
  OM-04.6: ET-14.5
  OM-03.7: ET-14.4
  OM-03.6: ET-14.4
  OM-03.4: ET-14.2
  OM-03.3: ET-14.2
  OM-03.2: ET-14.3
  OM-03.1: ET-14.3
  OM-02.6: ET-14.2
  OM-02.5: ET-14.1
  OM-02.4: ET-14.2
  OM-02.3: ET-14.2
  OM-02.1: ET-14.2
  OM-01.6: ET-14.3
  OM-01.4: ET-14.2
  OM-01.3: ET-14.1
  OM-00.5: ET-14.2
  OM-00.3: ET-14.2
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: []
sources:
  - ../ontomark/crates/ontomark-compile/src/check/v3/state.rs
  - ../ontomark/crates/ontomark-compile/src/check/validate.rs
  - ../ontomark/crates/ontomark-compile/src/build/redact.rs
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../loom/crates/loom-vector-ruvector/src/artifact.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../project/crates/vault/src/main.rs
  - ../project/crates/vault/src/build/mod.rs
verified_commit: {visionflow: 37c338a, ontomark: f91dcad, visionclaw: 57e2960d6, loom: d2312dc}
---

These panels replace the older ontomark panels that showed a text redactor. They describe ontomark's review branch, not the released v0.16.0, which still masks private names in prose. That branch's history is still being prepared for publication, so the stamp above is the last published commit and the tables were checked against the branch by file and symbol. The publishing pipeline around it is in [publishing the corpus](05-publishing-the-corpus.md).

## ET-14.1 One rule for what is public

Replaces OM-01.3, OM-02.5, VG-05.1.

```mermaid
flowchart TD
    P["Page"] --> M{"Under misc or _misc,<br/>at any depth?"}
    M -->|"yes"| NO["Not published"]
    M -->|"no"| A{"public present<br/>and not true?"}
    A -->|"yes"| NO
    A -->|"no"| B{"visibility present<br/>and not public?"}
    B -->|"yes"| NO
    B -->|"no"| W{"Working page,<br/>vocabulary 3?"}
    W -->|"yes"| WV{"States visibility: public?"}
    W -->|"no"| KV{"States public: true?"}
    WV -->|"no"| NO
    KV -->|"no"| NO
    WV -->|"yes"| YES["Published"]
    KV -->|"yes"| YES
```

The census uses the same rule, and validation warns when the two fields disagree.

| Element | Where | Symbol |
|---|---|---|
| Rule | `ontomark:crates/ontomark-compile/src/check/v3/state.rs` | `is_public_under`, `is_published_in` |
| Field reading | `ontomark:crates/ontomark-parse/src/visibility.rs` | `visibility` |
| Warning | `ontomark:crates/ontomark-compile/src/check/validate.rs` | `VISIBILITY_CONFLICT` |

## ET-14.2 One cleaning step feeds every artefact

Replaces OM-00.3, OM-00.5, OM-01.4, OM-02.1, OM-02.3, OM-02.4, OM-02.6, OM-03.3, OM-03.4, OM-06.2, OM-11.2.

```mermaid
flowchart TD
    V["Loaded vaults"] --> PL["Private links: names, slugs and<br/>IRIs of non-public pages, plus retired pages"]
    PL --> CP["Clean each public page:<br/>remove references, keep the words"]
    CP -->|"cannot be cleaned"| RF["Build refused, nothing written"]
    CP --> ST["Staged pages for Quartz"]
    CP --> PR["Machine-readable projection"]
    PR --> ID["Drop facts that point<br/>at a private identity"]
    ID --> MI["Markdown mirror, search, API, graph"]
    AU["The authored text, before cleaning"] --> CS{"Credential found?"}
    CS -->|"yes"| RF
    CS -->|"no"| ST
    FLAG["--no-redact-private-links"] -.->|"leaves links in the staged pages only"| ST
```

| Element | Where | Symbol |
|---|---|---|
| Cleaning | `ontomark:crates/ontomark-compile/src/build/redact.rs` | `PrivateLinks`, `clean_page` |
| Refusal | `ontomark:crates/ontomark-compile/src/build/mod.rs` | `REDACTION_REFUSED` |
| Dropped facts | `ontomark:crates/ontomark-compile/src/ir/projection.rs` | `Identities`, `clean_record`, `hold_back` |
| Credential check on the authored text | `ontomark:crates/ontomark-compile/src/build/publish.rs` | `stage_redacted_with` |

## ET-14.3 The order of a build

Replaces OM-01.6, OM-03.1, OM-03.2, OM-05.2.

```mermaid
flowchart TD
    A["Read both vaults, count public pages"] --> B["Load the retired-pages list,<br/>build the private links"]
    B --> C["Stage the cleaned pages"]
    C --> D{"Errors on a public page?"}
    D -->|"yes"| X["Stop"]
    D -->|"no"| E["Project, reason, certify"]
    E --> F{"Every class satisfiable?"}
    F -->|"no"| X
    F -->|"yes"| G["Emit: strict Turtle parse,<br/>context files match their pins"]
    G --> H["Digest, markers, then<br/>move into place in one step"]
```

An error on a private page is reported and does not stop a public build.

| Element | Where | Symbol |
|---|---|---|
| Order | `ontomark:crates/ontomark-compile/src/build/mod.rs` | `run_with`, `context_pins` |
| Retired pages | `ontomark:crates/ontomark-compile/src/build/retired.rs` | `retired` |

## ET-14.4 Two digests, two meanings

Replaces OM-03.6, OM-03.7, OM-06.1, OM-06.3, OM-11.3, VG-05.3.

```mermaid
flowchart LR
    ALL["Every page and journal read"] --> SD["source_digest<br/>printed in the build log only"]
    PUBL["Staged pages, their index,<br/>the vocabulary"] --> CD["content_digest<br/>in the published marker"]
    CD --> LO["Loom keeps it as it is"]
    MS["Machine scope stages both vaults,<br/>a knowledge build stages one"] -.->|"so their digests differ"| CD
```

A change to a private page alone no longer moves the published digest, so a reader of the marker learns no more than a reader of the pages.

| Element | Where | Symbol |
|---|---|---|
| Both digests | `ontomark:crates/ontomark-compile/src/build/mod.rs` | `source_digest`, `content_digest` |
| Loom's reading | `loom:crates/loom-vector-ruvector/src/artifact.rs` | `promote_vault_build` |

## ET-14.5 Commands, and which tool owns which

Replaces OM-04.6, OM-05.1, OM-05.3, OM-05.6, OM-06.5.

```mermaid
flowchart LR
    subgraph OM["ontomark"]
        O1["find, retrieve, tree, create, edit,<br/>apply a proposal file"]
        O2["validate and gate,<br/>--publication: public pages only"]
        O3["build, private-set,<br/>retired propose"]
        O4["ground, memory, ingest,<br/>repair, migrate"]
    end
    subgraph VA["VisionClaw's vault"]
        V1["propose, apply a decided case, verify"]
        V2["panel, rank, certify,<br/>its own validate, gate, conflicts, repair"]
        V3["build: context v1 only"]
    end
    O1 -.->|"ungoverned: no decision needed"| N1["Local edits"]
    V1 -->|"governed: a signed decision"| N2["Shared facts"]
    O3 --> CTX["ns/v2, context v3, ns/v3:<br/>ontomark is the only producer"]
```

| Element | Where | Symbol |
|---|---|---|
| ontomark's commands | `ontomark:crates/ontomark-cli/src/main.rs` | `PrivateSet`, `Retired`, `Ground`, `publication` |
| vault's commands | `visionclaw:crates/vault/src/main.rs` | `MOVED_VERBS_HELP`, `Propose`, `Verify` |
| vault's contexts | `visionclaw:crates/vault/src/build/mod.rs` | `context` |
