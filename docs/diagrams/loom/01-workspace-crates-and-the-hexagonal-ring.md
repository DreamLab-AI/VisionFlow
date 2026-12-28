---
id: LM-01
title: Workspace composition, the hexagonal ring and the retired Python reference
area: loom
governing:
  - ../loom/docs/design/RUST-ARCHITECTURE.md
  - ../loom/docs/design/ADR-137-loom-rust-replatform.md
adrs: [loom:ADR-136, loom:ADR-137, loom:ADR-140, loom:ADR-141]
sources:
  - ../loom/Cargo.toml
  - ../loom/deny.toml
  - ../loom/crates/loom-domain/Cargo.toml
  - ../loom/crates/loom-domain/src/ports.rs
  - ../loom/crates/loom-scaffold/Cargo.toml
  - ../loom/crates/loom-scaffold/src/lib.rs
  - ../loom/crates/loom-graph-oxigraph/Cargo.toml
  - ../loom/crates/loom-graph-oxigraph/src/lib.rs
  - ../loom/crates/loom-vector-ruvector/Cargo.toml
  - ../loom/crates/loom-vector-ruvector/src/hnsw.rs
  - ../loom/crates/loom-embed-xinference/Cargo.toml
  - ../loom/crates/loom-embed-xinference/src/lib.rs
  - ../loom/crates/loom-backend-openai/Cargo.toml
  - ../loom/crates/loom-backend-openai/src/lib.rs
  - ../loom/crates/loom-attest-proofgate/Cargo.toml
  - ../loom/crates/loom-attest-proofgate/src/lib.rs
  - ../loom/crates/loom-mcp/Cargo.toml
  - ../loom/crates/loom-mcp/src/lib.rs
  - ../loom/crates/loom-client/Cargo.toml
  - ../loom/crates/loom-bench/Cargo.toml
  - ../loom/crates/loom-facade/Cargo.toml
  - ../loom/crates/loom-facade/src/lib.rs
  - ../loom/crates/loom-facade/src/bundle.rs
  - ../loom/crates/loom-facade/src/mirror.rs
  - ../loom/crates/loom-facade/src/mcp_host.rs
  - ../loom/crates/loom-facade/src/routes/mod.rs
  - ../loom/crates/loom-vector-ruvector/tests/recall_gate.rs
  - ../loom/docs/design/RUST-ARCHITECTURE.md
  - ../loom/tests/golden-python/meta.json
  - ../loom/crates/loom-scaffold/src/tests.rs
verified_commit: {loom: a5413c1ea342e051be0390e23993b95fd117c1b4}
---

## LM-01.1 Eleven workspace members and their internal dependency edges

```mermaid
flowchart TB
    WS["workspace members, resolver 2, MSRV 1.89, unsafe_code deny<br/>../loom/Cargo.toml:2,3,24,30"]
    subgraph CORE["pure core"]
        DOM["loom-domain: types and ports, depends on ontomark-parse only<br/>loom-domain/Cargo.toml:12"]
    end
    subgraph ADAPT["adapters, each depends on loom-domain"]
        SCAF["loom-scaffold + ontomark-compile<br/>loom-scaffold/Cargo.toml:12,13"]
        OXI["loom-graph-oxigraph + oxigraph<br/>loom-graph-oxigraph/Cargo.toml:12,13"]
        VEC["loom-vector-ruvector + ruvector-core<br/>loom-vector-ruvector/Cargo.toml:12,14"]
        EMB["loom-embed-xinference<br/>loom-embed-xinference/Cargo.toml:12"]
        BACK["loom-backend-openai<br/>loom-backend-openai/Cargo.toml:12"]
        ATT["loom-attest-proofgate<br/>loom-attest-proofgate/Cargo.toml:12"]
        MCP["loom-mcp: JSON-RPC framing, no retrieval logic<br/>loom-mcp/Cargo.toml:12"]
    end
    subgraph ROOT["composition root"]
        FAC["loom-facade: lib + binary + six tool binaries<br/>loom-facade/Cargo.toml:11,15,63,65,66,67,68,69,70,75"]
    end
    subgraph LOOSE["outside the ring: HTTP clients of a running node"]
        CLI["loom-client: reqwest, serde, serde_json, thiserror, tokio only<br/>loom-client/Cargo.toml:16,17,18,19,20,21"]
        BEN["loom-bench: publish false, its one internal dependency is loom-client<br/>loom-bench/Cargo.toml:10,12,14"]
    end
    BEN --> CLI
    WS --> CORE --> ADAPT --> ROOT --> LOOSE
    EDGE["optional adapter-to-adapter edge: pg-write pulls loom-embed-xinference<br/>loom-vector-ruvector/Cargo.toml:29,40"]
    VEC --- EDGE
    DRIFT1["DOC-DRIFT: the architecture says eight crates and that no adapter<br/>depends on another adapter<br/>../loom/docs/design/RUST-ARCHITECTURE.md:24 :62"]
    EDGE --- DRIFT1
```

**What it shows.** The ring holds for the default build; the one adapter-to-adapter edge exists only under `pg-write`. `loom-client` and `loom-bench` sit outside the ring and reach a node over HTTP; the bench now drives it through the published client.

## LM-01.2 Ports and the one concrete adapter bound to each

```mermaid
flowchart TB
    subgraph PORTS["loom-domain ports, loom-domain/src/ports.rs:1,3"]
        P1["LexicalIndex<br/>loom-domain/src/ports.rs:15"]
        P8["ManifestSource<br/>loom-domain/src/ports.rs:137"]
        P2["VectorIndex<br/>loom-domain/src/ports.rs:59"]
        P3["GraphStore<br/>loom-domain/src/ports.rs:78"]
        P4["EmbeddingProvider<br/>loom-domain/src/ports.rs:86"]
        P5["ModelBackend<br/>loom-domain/src/ports.rs:100"]
        P6["GenerationStore<br/>loom-domain/src/ports.rs:117"]
        P7["AttestationLedger<br/>loom-domain/src/ports.rs:125"]
    end
    subgraph IMPLS["adapters"]
        A1["LexicalRetriever<br/>loom-scaffold/src/lib.rs:385 :527"]
        A2["HnswIndex<br/>loom-vector-ruvector/src/hnsw.rs:255"]
        A3["OxigraphStore<br/>loom-graph-oxigraph/src/lib.rs:1319"]
        A4["XinferenceEmbedder<br/>loom-embed-xinference/src/lib.rs:146"]
        A5["OpenAiBackend<br/>loom-backend-openai/src/lib.rs:173"]
        A6["LoadedBundle and MirrorStore<br/>loom-facade/src/bundle.rs:278<br/>loom-facade/src/mirror.rs:240"]
        A7["ChainedLedger<br/>loom-attest-proofgate/src/lib.rs:321"]
    end
    PORTS --> IMPLS
    HOST["AppState implements loom-mcp ToolHost over the same ports<br/>loom-facade/src/mcp_host.rs:93<br/>loom-mcp/src/lib.rs:66"]
    IMPLS --> HOST
    INV["INVARIANT: one retriever Arc is both the lexical index and the manifest source<br/>loom-facade/src/lib.rs:283 :284 :285 :288 :289"]
    A1 --- INV
    INV2["INVARIANT I-P1: retrieval ports return Iri, ConceptMatch, CanonicalUnit or Scaffold,<br/>never a raw engine artefact<br/>loom-domain/src/ports.rs:3,4"]
    P1 --- INV2
```

**What it shows.** Every external system is behind a trait so the router can be exercised in memory; `GenerationStore` has two implementations because the loaded identity and the disk view are kept apart (see LM-02.4).

## LM-01.4 The retired Python reference that the Rust port still names

```mermaid
flowchart TB
    MAP["deprecation map: loom_facade.py, loom_graph.py and ontology_scaffold.py<br/>ported, the proxy and pipeline dropped<br/>../loom/docs/design/RUST-ARCHITECTURE.md:923 :924 :925 :927 :928"]
    GOLD["byte-parity anchors generated by app/ontology_scaffold.py<br/>../loom/tests/golden-python/meta.json:18,19"]
    TEST["scaffold tests compare served blocks with the golden files<br/>loom-scaffold/src/tests.rs:5,229,239,249,257"]
    MAP --> GOLD --> TEST
    D1["DOC-DRIFT: the scaffold crate is documented as a 1:1 port of a file that no longer exists<br/>loom-scaffold/src/lib.rs:1,2"]
    D2["DOC-DRIFT: the graph adapter ports app/loom_graph.py, also gone<br/>loom-graph-oxigraph/src/lib.rs:3"]
    D3["DOC-DRIFT: the backend adapter cites app/loom_facade.py line numbers<br/>loom-backend-openai/src/lib.rs:4,98"]
    TEST --- D1
    TEST --- D2
    TEST --- D3
    INV["INVARIANT: Python byte-parity is the correctness bar for the serialised block<br/>loom-scaffold/src/lib.rs:3,4"]
    GOLD --- INV
    OPEN["OPEN: with the reference deleted, the golden files are the only oracle left,<br/>so a parity claim cannot be re-derived from this tree"]
    INV --- OPEN
    ALIAS["Erratum E: alias matching departs from the Python matcher on purpose; parity holds<br/>only for an index with no al key, and the golden fixture has none<br/>../loom/docs/design/RUST-ARCHITECTURE.md:436 :442"]
    INV --- ALIAS
```

**What it shows.** The parity comments are history, not live cross-references: `app/` now holds only `mirror.sh`. The frozen golden fixtures are what keep the port honest, and since alias matching they bind only an index without aliases.
