---
id: LM-02
title: Facade boot, bundle activation, the route table and the error map
area: loom
governing:
  - ../loom/docs/design/RUST-ARCHITECTURE.md
  - ../loom/docs/design/ADR-135-ontology-loom-node.md
  - ../loom/docs/auth-and-signed-attest.md
adrs: [loom:ADR-135, loom:ADR-137, loom:ADR-138, loom:ADR-140, loom:ADR-141]
sources:
  - ../loom/crates/loom-facade/src/main.rs
  - ../loom/crates/loom-facade/src/lib.rs
  - ../loom/crates/loom-facade/src/config.rs
  - ../loom/crates/loom-facade/src/state.rs
  - ../loom/crates/loom-facade/src/error.rs
  - ../loom/crates/loom-facade/src/routes/mod.rs
  - ../loom/crates/loom-facade/src/routes/attest.rs
  - ../loom/crates/loom-facade/src/routes/health.rs
  - ../loom/crates/loom-facade/src/routes/guard.rs
  - ../loom/crates/loom-facade/src/routes/decision_event.rs
  - ../loom/crates/loom-facade/src/access.rs
  - ../loom/crates/loom-facade/src/bundle.rs
  - ../loom/crates/loom-facade/Cargo.toml
  - ../loom/crates/loom-attest-proofgate/src/lib.rs
  - ../loom/crates/loom-backend-openai/src/lib.rs
  - ../loom/crates/loom-scaffold/src/policy.rs
  - ../loom/crates/loom-embed-xinference/src/lib.rs
  - ../loom/crates/loom-graph-oxigraph/src/lib.rs
  - ../loom/crates/loom-vector-ruvector/src/hnsw.rs
  - ../loom/deploy/compose.profile-a.yml
  - ../loom/README.md
verified_commit: {loom: 7350f79ca6f12aa4619b9114796c1a92ec48f5d9}
---

**28 Dec 2026 · [loom](https://github.com/DreamLab-AI/loom/compare/7350f79ca6f12aa4619b9114796c1a92ec48f5d9...a5413c1ea342)** The ledger distinguishes signed decisions, their expiry and the decision in force. Attestation depends on a checked decision.

## LM-02.1 Process start: security settings and activation fatal, every accelerator fail-open

```mermaid
sequenceDiagram
    autonumber
    participant M as main<br/>loom-facade/src/main.rs:38
    participant L as try_app_state<br/>loom-facade/src/lib.rs:159
    participant B as LoadedBundle<br/>loom-facade/src/bundle.rs:125
    participant R as axum serve<br/>loom-facade/src/main.rs:73
    M->>M: --build-info prints the receipt and exits, loom-facade/src/main.rs:39,40
    M->>M: Config from env once, LOOM_FACADE_BIND must parse as an IP address, loom-facade/src/main.rs:53,54
    M->>M: Security load: a token file, origin list or signer roster that cannot be honoured stops the process, loom-facade/src/main.rs:60
    M->>L: try_app_state with that Config, loom-facade/src/main.rs:64
    L->>B: activate_or_fall_back FIRST, loom-facade/src/lib.rs:166
    B-->>L: verified bundle, degraded bundle, retained fallback, or BundleError
    Note over L: a BundleError is returned, not logged, so main exits before binding, loom-facade/src/lib.rs:56,60
    L->>L: lexical index load, else the empty-index floor, loom-facade/src/lib.rs:179,194
    L->>L: Oxigraph load, fail-open, loom-facade/src/lib.rs:201,207
    L->>L: HNSW open against the artefact contract, loom-facade/src/lib.rs:215,216
    L->>L: embedder verify spawned, never blocks the bind, loom-facade/src/lib.rs:238,239
    L->>L: backend from env, empty URL means a retrieval-only node, loom-facade/src/lib.rs:248,250
    L->>B: verify_loaded and disk_matches_loaded when attested, loom-facade/src/lib.rs:258,259,261
    Note over L,B: INVARIANT: an attested start whose disk marker moved during load refuses with ActivatedDrift, loom-facade/src/lib.rs:262
    L->>L: one retriever Arc serves both the lexical and manifest ports, loom-facade/src/lib.rs:272,275,276
    L-->>M: AppState, loom-facade/src/lib.rs:274
    M->>M: with_security installs the loaded policies, then logs what is on and off, loom-facade/src/main.rs:64,65
    M->>R: bind LOOM_FACADE_BIND, default every interface, on LOOM_FACADE_PORT, loom-facade/src/main.rs:66,70,71
```

**What it shows.** Only bundle activation and a security setting that is present but unusable can stop the process; a missing graph, vector index, embedder or backend degrades. The default port is 8080 and the default bind address `0.0.0.0` (`loom-facade/src/config.rs:189,190`); Profile A overrides it (see LM-06.3).

## LM-02.2 Activation outcomes and the start-up fallback branch

```mermaid
flowchart TB
    START["activate_or_fall_back<br/>loom-facade/src/lib.rs:77"]
    GARB{"commit marker present<br/>but not valid JSON?<br/>loom-facade/src/lib.rs:82"}
    ACT["activate_or_degraded<br/>loom-facade/src/lib.rs:89"]
    OK["serve the data directory bundle<br/>loom-facade/src/lib.rs:90"]
    SEL{"fallback::select finds a retained<br/>generation that validates?<br/>loom-facade/src/lib.rs:101"}
    FB["activate_fallback on the rebased config<br/>loudly logged<br/>loom-facade/src/lib.rs:108,115,126"]
    DEG["garbled marker and no fallback:<br/>old degraded start<br/>loom-facade/src/lib.rs:102,103"]
    REF["return the original failure, refuse to serve<br/>loom-facade/src/lib.rs:106,132"]
    START --> GARB
    GARB -->|no| ACT
    ACT -->|ok| OK
    ACT -->|BundleError| SEL
    GARB -->|yes| SEL
    SEL -->|yes| FB
    SEL -->|no, garbled| DEG
    SEL -->|no| REF
    NODEG["degraded = no commit marker at all: identity hashed<br/>over what is visible, atomicity_verified false<br/>loom-facade/src/bundle.rs:38,41,42"]
    ACT --- NODEG
    PROSE["DEBT: on a fallback the prose index is re-attached by hand,<br/>because the adapter reads ONTOLOGY_PROSE_INDEX from env<br/>loom-facade/src/lib.rs:136,137,144,147"]
    FB --- PROSE
    SEE["see LM-05.4 for how select walks promotions.jsonl"]
    SEL --- SEE
```

**What it shows.** A fallback is never silent: it is logged at warn and reported as `status: fallback` on `/health` (`loom-facade/src/routes/health.rs:171,172`). A garbled marker with no usable fallback keeps the pre-closeout degraded start rather than refusing.

## LM-02.3 The route table and the tower layers

```mermaid
flowchart TB
    subgraph LAYERS["tower layers, innermost first, loom-facade/src/routes/mod.rs:96,101,105,106,107"]
        GU["caller guard, innermost, a no-op unless LOOM_AUTH_TOKENS_FILE is set<br/>loom-facade/src/routes/mod.rs:96,97,98"]
        TO["timeout LOOM_TIMEOUT, 408 on elapse, default 600 s<br/>loom-facade/src/config.rs:139,191"]
        BL["body cap LOOM_MAX_BODY_BYTES, default 16 MiB<br/>loom-facade/src/config.rs:140,192"]
        CORS["CORS permissive while callers are open, else only LOOM_CORS_ORIGINS<br/>loom-facade/src/routes/mod.rs:114,116,117,118"]
        TRACE["TraceLayer for HTTP, the outermost layer<br/>loom-facade/src/routes/mod.rs:107"]
    end
    subgraph READ["model-free routes"]
        H["GET /health<br/>loom-facade/src/routes/mod.rs:62"]
        G["GET /loom/generation and /generation<br/>loom-facade/src/routes/mod.rs:63,64"]
        SC["POST /loom/scaffold and /scaffold<br/>loom-facade/src/routes/mod.rs:65,66"]
        SP["POST /loom/sparql and /sparql<br/>loom-facade/src/routes/mod.rs:67,68"]
        SE["POST /loom/search and /search<br/>loom-facade/src/routes/mod.rs:69,70"]
        SS["POST /loom/search/semantic, 404 unless<br/>LOOM_SEMANTIC_DEBUG_SURFACE<br/>loom-facade/src/routes/mod.rs:71,332,334"]
        MCP["POST /mcp, GET /mcp answers 405<br/>loom-facade/src/routes/mod.rs:73,162,164"]
    end
    subgraph MODEL["model routes"]
        CH["POST /v1/chat/completions<br/>loom-facade/src/routes/mod.rs:74"]
        MO["GET /v1/models<br/>loom-facade/src/routes/mod.rs:75"]
    end
    subgraph LEDGER["attest feature, default-on"]
        AT["POST /loom/attest, attest scope checked on this route<br/>loom-facade/src/routes/mod.rs:82,85,87"]
        AV["GET /loom/attest/verify<br/>loom-facade/src/routes/mod.rs:90"]
    end
    LAYERS --> READ --> MODEL --> LEDGER
    FEAT["default features include attest, and with it k256<br/>loom-facade/Cargo.toml:57,60"]
    LEDGER --- FEAT
    TENS["Caller tokens and signed decisions are settings of the attest route<br/>loom-facade/src/routes/attest.rs:96,97,162,201<br/>../loom/deploy/compose.profile-a.yml:29,39,46.<br/>ET-17.1 draws the rule on the review branch"]
    SEE2["see LM-02.8 for the guard and the signed-decision check"]
    AT --- SEE2
    AT --- TENS
    DRIFT["DOC-DRIFT: the router claims parity with app/loom_facade.py,<br/>which no longer exists, app/ holds only mirror.sh<br/>loom-facade/src/routes/mod.rs:1,2"]
    READ --- DRIFT
    SEE["see AB-24.12 and ES-06.6 for the consumer endpoint map"]
    MODEL --- SEE
```

**What it shows.** Every path keeps a bare alias for parity with the retired Python façade. The README's endpoint table (`../loom/README.md:69`) lists the same surface without the aliases or the semantic debug route.

## LM-02.4 What each route reports about the generation it served

```mermaid
flowchart TB
    GEN["GET /loom/generation<br/>loom-facade/src/routes/mod.rs:186"]
    ID["identity: what was LOADED, immutable for the process<br/>loom-facade/src/routes/mod.rs:187,205"]
    DRIFT["drift: verify_atomicity re-hashes loaded artefacts per request<br/>loom-facade/src/routes/mod.rs:189,190,191"]
    DISK["disk: what the data directory says now, and matches_loaded<br/>loom-facade/src/routes/mod.rs:213,214,215"]
    FBK["fallback: null, or the descriptor of the retained bundle served<br/>loom-facade/src/routes/mod.rs:220"]
    GEN --> ID
    GEN --> DRIFT
    GEN --> DISK
    GEN --> FBK
    HDR["x-loom-generation, x-loom-content-digest, x-loom-atomicity-verified<br/>loom-facade/src/routes/mod.rs:309,312,313,315"]
    USE["added on /mcp, /loom/sparql, /loom/search<br/>loom-facade/src/routes/mod.rs:149,154,288,303"]
    HDR --> USE
    BODY["scaffold and chat carry the generation inside the grounding body instead<br/>loom-facade/src/routes/mod.rs:266,271"]
    HDR --- BODY
    INV["INVARIANT: reload is a process boundary, no reload endpoint exists,<br/>a newer disk marker only shows as matches_loaded false<br/>loom-facade/src/bundle.rs:25,26,27,28"]
    DISK --- INV
```

**What it shows.** Loaded identity, disk identity and integrity are three separate fields, so a promoted-but-not-restarted node is visible rather than mistaken for a serving change. LM-05.3 shows the reload tick that reads exactly this report.

## LM-02.5 Error to HTTP status: the lexical floor fails hard, accelerators degrade

```mermaid
flowchart TB
    E["api_error_parts<br/>loom-facade/src/error.rs:45"]
    C400["400 bad_query: malformed client request<br/>loom-facade/src/error.rs:50"]
    C503["503 no_backend: retrieval-only node asked to delegate<br/>loom-facade/src/error.rs:59"]
    CQ["504 query_timeout at the SPARQL deadline, 503 query_busy when no slot came free<br/>loom-facade/src/error.rs:52,55,56"]
    C502["502 backend_unreachable or backend_http with upstream_status<br/>loom-facade/src/error.rs:63,64,66,67,69,70"]
    C502E["502 embed_error on an explicit embed surface<br/>loom-facade/src/error.rs:77,78"]
    C200["200 degraded: graph unavailable, semantic unready, artefact rejected<br/>loom-facade/src/error.rs:85,86"]
    C500["500 internal: index unavailable, generation drift, bundle, attest, io, json<br/>loom-facade/src/error.rs:92,93,94,95,97"]
    E --> C400
    E --> C503
    E --> CQ
    E --> C502
    E --> C502E
    E --> C200
    E --> C500
    DIV["DIVERGENCE: Python propagated the upstream status, the Rust table folds<br/>every backend failure into 502 and attaches the upstream body<br/>loom-facade/src/error.rs:7,8,9,11"]
    C502 --- DIV
    LIVE["OPEN: a 200 from /health can coexist with missing corpus data,<br/>liveness does not establish grounding<br/>../loom/README.md:42"]
    C200 --- LIVE
```

**What it shows.** The table encodes ADR-135's rule that a missing accelerator is never a client error; a bounded SPARQL query that is stopped or never started is not a degrade, so it is reported (see LM-03.7). The chat path wraps backend failures with the grounding contract before this table is reached (see LM-04.1).
