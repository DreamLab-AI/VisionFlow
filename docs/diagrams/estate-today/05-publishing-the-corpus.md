---
id: ET-05
title: Publishing the corpus, and what stops a publication
area: estate-today
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: []
sources:
  - ../ontomark/crates/ontomark-compile/src/build/redact.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/check/v3/state.rs
  - ../knowledgeGraph/CNAME
verified_commit: {visionflow: 37c338a, ontomark: f91dcad, knowledgegraph: e7120119a653}
---

The corpus lives in a private repository. Its publish workflow turns the public pages into the site at narrativegoldmine.com. This topic describes the review branches of the corpus repository and of ontomark, and names the workflow's steps rather than its files because the repository is private. ontomark's branch is not published yet, so its stamp above is the last published commit and the tables were checked against the branch by file and symbol.

**It cannot run today.** The workflow on the review branch needs ontomark 0.17.0, which is not released, and still pins v0.16.0, so its first step refuses. That is intended: the order is to release ontomark, then move the pin, then push the corpus. The chain has not been run as a whole, and Quartz has not been run on the output of the new redactor.

## ET-05.1 The pipeline, and every point where it fails closed

```mermaid
flowchart TD
    PUSH["Push to the corpus repository"] --> PIN{"Pinned ontomark new<br/>enough for this workflow?"}
    PIN -->|"no"| STOP["Publication stops<br/>the live site stays as it was"]
    PIN -->|"yes"| DL{"Release asset matches<br/>its pinned digest?"}
    DL -->|"no"| STOP
    DL -->|"yes"| GATE{"Validate, residue, conflicts,<br/>collisions, reasoner"}
    GATE -->|"error on a public page"| STOP
    GATE -->|"pass"| BUILD["ontomark build<br/>select public pages, remove private references"]
    BUILD --> SEC{"Credential in a page,<br/>or a page it cannot clean?"}
    SEC -->|"yes, nothing is written"| STOP
    SEC -->|"no"| SET["Write the private set<br/>names, slugs and IRIs, never uploaded"]
    SET --> CERT{"Derivation certificate<br/>re-checked independently?"}
    CERT -->|"no"| STOP
    CERT -->|"yes"| QZ["Quartz renders the notes<br/>explorer built at the site root"]
    QZ --> SCAN{"Post-render scan of the real output:<br/>any reference to a private page?"}
    SCAN -->|"hit, or no private set"| STOP
    SCAN -->|"clean"| CRED{"Credential scan and<br/>layout check of the site?"}
    CRED -->|"fail"| STOP
    CRED -->|"pass"| SCAN2{"Same reference scan<br/>of the finished site?"}
    SCAN2 -->|"hit"| STOP
    SCAN2 -->|"clean"| DEP["Deploy to GitHub Pages<br/>public knowledgeGraph repository"]
```

The scan runs twice, once after rendering and once on exactly what will be deployed. It shares no code with ontomark's redactor. ontomark models how Quartz, the explorer and Obsidian read a link, and a model can be wrong; the scan reads what they actually produced, so it decides.

| Element | Where | Symbol |
|---|---|---|
| Pin new enough | corpus repository (private): workflow step "Check the ontomark pin is new enough for this workflow" | |
| Asset digest | corpus repository (private): step "Fetch the released ontomark CLI" | |
| Validate, residue, conflicts, collisions, reasoner | corpus repository (private): the `gate` job | |
| Page selection, both fields must agree | `ontomark:crates/ontomark-compile/src/check/v3/state.rs` | `is_published_in` |
| Reference removal, refusal of a page it cannot clean | `ontomark:crates/ontomark-compile/src/build/redact.rs` | `PrivateLinks`, `Refused` |
| Credential gate, nothing written | `ontomark:crates/ontomark-compile/src/build/publish.rs` | `SecretsFound` |
| Private set | `ontomark:crates/ontomark-cli/src/main.rs` | `PrivateSet` |
| Certificate, Quartz, both scans, credential scan, layout | corpus repository (private): the `build-and-deploy` job, by step name | |
| Site host | `knowledgegraph:CNAME` | `narrativegoldmine.com` |

## ET-05.2 What redaction does and does not hide

```mermaid
flowchart LR
    subgraph GONE["Removed when it points at a private page"]
        L["Links and embeds"]
        I["Page IRIs"]
        F["Frontmatter relations, sources,<br/>supersedes and statements"]
    end
    subgraph KEPT["Published as written"]
        W["A private page's name typed<br/>as plain words"]
        T["A public page's own title,<br/>aliases and slug"]
    end
    AUTH["Author's page"] --> CL["One cleaning step for every artefact"]
    CL --> GONE
    CL --> KEPT
    W -.->|"validate warns the author"| AUTH
```

ontomark v0.16.0, the pinned release, works differently: it masks private names in prose. The change is on the review branch only.

| Element | Where | Symbol |
|---|---|---|
| One cleaning step | `ontomark:crates/ontomark-compile/src/build/redact.rs` | `clean_page` |
| The marker left in place of a link | `ontomark:crates/ontomark-compile/src/build/redact.rs` | `(private link)` |
| Warning to the author | `ontomark:crates/ontomark-compile/src/check/private_names.rs` | `PRIVATE_NAME_IN_PUBLIC_TEXT` |

## ET-05.3 Why a classification follows

```mermaid
sequenceDiagram
    participant P as Public snapshot
    participant O as Ontomark
    participant C as Independent checker
    participant R as Reader
    P->>O: HotDrink subclasses Drink and Drink subclasses Product
    O->>C: Two assertions and one ordered rdfs11 step
    alt Both premises present
        C-->>R: HotDrink subclasses Product under these premises
    else Missing or out of order
        C-->>R: Reject this proof
    end
    Note over C,R: A rejected proof leaves other possible proofs open
```

Offline illustration added on 25 December 2026. The producer writes asserted and derived rows separately. To reproduce a selected answer, retain the assertions used by its steps and the earlier steps they cite. Comparing the assertion digest alone would miss a different selection of steps.

## ET-05.4 How a converter can mislead a reviewer

```mermaid
flowchart TD
    A["Original and converted files"] --> B["Compare exact IRIs and both RDFS closures"]
    B --> C{"Named consequences changed?"}
    C -->|No| D["Check whether support or source bytes changed"]
    C -->|Yes| E["Report losses and additions separately"]
    A --> F["Offline experiment with aligned names"]
    F --> G{"Did the alignment cross namespaces?"}
    G -->|Yes| H["Inspect mapping assumptions"]
    G -->|No| I["Inspect supported rules and counterexamples"]
    D --> J["Review scope and exclusions"]
    E --> J
    H --> J
    I --> J
    J --> K["No automatic write or release"]
```

In the separate 25 December 2026 comparison, Ontomark’s consequence_delta compares named statements. It excludes blank-node statements from comparison. The aligned comparison is an experiment under [proposed ADR-2029](../../adr/ADR-2029-review-mapping-evidence.md). A local name can survive a namespace change. An aligned comparison can then preserve a rule while the consumer that addresses the old IRI loses its answer.
