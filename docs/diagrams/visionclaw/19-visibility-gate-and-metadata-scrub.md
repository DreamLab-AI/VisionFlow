---
id: VC-19
title: Visibility, projection and checks after a graph change
area: visionclaw
aliases:
  VC-19.3: VC-19.1
  VC-19.5: VC-19.4
governing: []
adrs: [ADR-2003, ADR-2012, ADR-2184]
sources:
  - ../project/crates/visionclaw-domain/src/utils/visibility_filter.rs
  - ../project/crates/visionclaw-domain/src/utils/page_links.rs
  - ../project/src/handlers/graph_access.rs
  - ../project/src/handlers/semantic_handler.rs
  - ../project/src/handlers/graph_export_handler.rs
  - ../project/src/handlers/api_handler/graph/mod.rs
  - ../project/src/handlers/socket_flow_handler/types.rs
verified_commit: 955f9744d9598780c24da77488fbbe5e2079f201
---

## For developers

Read the gate before inspecting payloads. Stable numbering and current visibility both matter when a computation outlives its input view.

## For the business

A saved graph or a result computed earlier can include material that has since become private. The server checks again when returning it.

## VC-19.1 REST and initial socket loads share the caller view

```mermaid
flowchart TB
    R["REST graph projection<br/>graph/mod.rs:386-418"] --> F
    W["Socket initial load before quality sorting<br/>types.rs:578-592"] --> F
    F{"Filter enabled? Default yes. Read once.<br/>0, false, off or no disable<br/>visibility_filter.rs:39-55,176-189"} -->|disabled| FULL["Full graph"]
    F -->|enabled| P{"Public metadata true?<br/>visibility_filter.rs:106-141"}
    P -->|yes| V["Keep"]
    P -->|no| O{"Caller key matches recorded owner?"}
    O -->|yes| V
    O -->|missing or different| X["Exclude node, incident edges and unrelated metadata"]
    V --> S["Build subgraph from retained nodes and metadata IDs<br/>visibility_filter.rs:209-252"]
    X --> S
    S --> M["Reuse unchanged graph or cached view when safe, otherwise scrub text<br/>see VC-19.2"]
```

## VC-19.2 Metadata rows and links to hidden or withheld pages

```mermaid
flowchart TB
    M["Retained metadata<br/>visibility_filter.rs:1011-1044"] --> T["Restrict topic counts to visible page keys"]
    M --> K["Filter subclass and domain lists, cut values and remove empty entries"]
    M --> D["Check definition, perplexity link and remaining text fields"]
    D --> C{"Could contain a link?<br/>visibility_filter.rs:1046-1067"}
    C -->|yes| J["Parse and judge targets<br/>page_links.rs:28-43,153-166"]
    J --> H["Remove hidden or unjudgeable links including their labels"]
    J --> A["Keep known absent targets and visible links"]
    C -->|no| L["Leave plain text alone"]
```

## VC-19.4 Lazy views and the second check on whole-graph analytics

```mermaid
flowchart TB
    A{"Any hidden nodes?<br/>graph_access.rs:127-150"} -->|yes| G["CallerGate keeps graph, key and visible IDs<br/>slots require node ID equal to index"]
    G --> V["Materialise caller view on demand<br/>graph_access.rs:79-104"]
    A -->|no| W["whole_or_view records numbering before whole run<br/>graph_access.rs:184-201"]
    W --> C{"Reload succeeds and numbering unchanged?<br/>graph_access.rs:206-224"}
    C -->|no| X["Propagate error, do not return stale numbers"]
    C -->|yes| D{"Gate required now?"}
    D -->|yes| V
    D -->|no| Y["Return whole result"]
    V --> Z["Semantic routes run Louvain, PageRank or shortest paths over caller view<br/>semantic_handler.rs:140-189"]
    Z --> U["Unsupported algorithms and constraint generation return 501<br/>semantic_handler.rs:115-118,193-195"]
```

## VC-19.6 Identity checks on direct reads and saved shares

```mermaid
flowchart TB
    N["Normalise flagged node ID and look up in caller view<br/>graph/mod.rs:1195-1221"] --> F["Missing or hidden node gives 404"]
    P["Shortest paths use node ID<br/>semantic_handler.rs:172-189"] --> E["Hidden and unknown source give the same error"]
    S["Share creation uses caller view<br/>graph_export_handler.rs:155"] --> R{"Reopen saved file<br/>graph_export_handler.rs:410-445"}
    R --> B["Invalid ID, missing record, expiry or access limit stop the read<br/>graph_export_handler.rs:436-457"]
    R --> T["Enforce password when present, require current graph and stored bytes<br/>graph_export_handler.rs:459-475"]
    T --> M["Compare caller and creator, re-evaluate stored content today<br/>Pages gone or no longer visible to the maker drop out<br/>graph_export_handler.rs:410-412,476-489"]
```

## VC-19.7 Ontology answers require a usable page graph

```mermaid
flowchart TB
    Q{"Visibility filter active?<br/>graph_access.rs:283-299"} -->|no| N["Default empty exclusion set"]
    Q -->|yes| G{"Graph readable with at least one page?<br/>graph_access.rs:255-262"}
    G -->|no| E["Return pages-not-loaded error"]
    G -->|yes| H["Collect hidden class IRIs and caller-specific hidden links<br/>graph_access.rs:243-250,303-315"]
    H --> S["Include unknowns and restrict to named classes using ontology repository<br/>graph_access.rs:295-299"]
    S -->|read failed| E
    S -->|success| A["Return class and link policy"]
```
