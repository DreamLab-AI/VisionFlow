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

## LM-02.6 The governance ledger behind POST /loom/attest

> **Superseded** by ET-17.1 at d2312dc (frozen at 7350f79ca6f1).

```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant H as attest handler<br/>loom-facade/src/routes/attest.rs:153
    participant L as ChainedLedger attest<br/>loom-attest-proofgate/src/lib.rs:319
    participant D as ledger.jsonl and its .head file
    C->>H: case_id, digest, outcome, signer, at, optional decision_event, loom-facade/src/routes/attest.rs:90,93,95,99,101,105
    H->>H: refuse an empty case_id or digest, loom-facade/src/routes/attest.rs:154,155
    H->>H: with LOOM_ATTEST_SIGNERS the signed event is verified first, see LM-02.8, loom-facade/src/routes/attest.rs:161,164,171
    H->>H: one async gate from lookup to append, a ledgered event id is answered 200 with its row, loom-facade/src/routes/attest.rs:188,190,191
    H->>H: passed is true only for promote, loom-facade/src/routes/attest.rs:81,82,199
    H->>L: GateVerdict with the case as subject, signed rows add event id and hash, loom-facade/src/routes/attest.rs:197,206,209,202
    L->>L: hold the write lock, read the tail, next seq and prev hash, loom-attest-proofgate/src/lib.rs:322,327,328
    L->>L: sha256 of prev hash then canonical JSON, loom-attest-proofgate/src/lib.rs:152,156,157
    L->>D: append one line, then tmp-and-rename the head checkpoint, loom-attest-proofgate/src/lib.rs:370,375,242,244
    L-->>H: entry id
    H-->>C: 201 with entry_id and chain_head, loom-facade/src/routes/attest.rs:210,255,256,257
    Note over H,D: GET /loom/attest/verify also lists the signed rows for checking against the relay, loom-facade/src/routes/attest.rs:292,301,319
    Note over L,D: verify_chain re-hashes every entry and requires the tail to equal the head, catching truncation, loom-attest-proofgate/src/lib.rs:380,385,389,402,412,416
    Note over L,D: OPEN: the hash is unkeyed and the head sits beside the ledger, so a writer of both files can rewrite them consistently, loom-attest-proofgate/src/lib.rs:152,155
    Note over L,D: DEBT: appends use write_all with no fsync, loom-attest-proofgate/src/lib.rs:370
```

**What it shows.** The ledger records who admitted what after the decision was made elsewhere; it is not an approval step (`loom-facade/src/routes/attest.rs:8,10,11`). Both profiles move it off the read-only data mount onto a named volume (`../loom/deploy/compose.profile-a.yml:27,126`).

## LM-02.7 The configuration surface: one Config read once from env, plus adapter-local reads

> **Superseded** by ET-17.1 at d2312dc (frozen at 7350f79ca6f1).

```mermaid
flowchart TB
    FE["Config from_env, every knob keeps its Python env name<br/>loom-facade/src/config.rs:9,134,135"]
    subgraph CFG["Config groups, loom-facade/src/config.rs:15"]
        T["transport: LOOM_FACADE_PORT, LOOM_FACADE_BIND, LOOM_TIMEOUT, LOOM_MAX_BODY_BYTES,<br/>LOOM_DEPLOY_PROFILE<br/>loom-facade/src/config.rs:17,22,23,24,25,137,138,139,140,141"]
        BK["backend: DISTILL_BACKEND_URL, LOOM_MIN_MAX_TOKENS<br/>loom-facade/src/config.rs:28,29,142,143"]
        SC["scaffold: ONTOLOGY_INDEX, ONTOLOGY_PROSE_INDEX, ONTOLOGY_BUDGET,<br/>LOOM_MAX_SEEDS, LOOM_SCAFFOLD_HOPS, LOOM_SCAFFOLD_PROSE<br/>loom-facade/src/config.rs:32,33,34,35,36,37,144,149"]
        SE["semantic: LOOM_SEMANTIC_FALLBACK, LOOM_HNSW_ARTIFACT, LOOM_SEMANTIC_K,<br/>LOOM_SEMANTIC_MIN_INJECT, LOOM_SEMANTIC_SCORE_SCALE, LOOM_SEMANTIC_DEBUG_SURFACE<br/>loom-facade/src/config.rs:40,41,42,43,44,93,150,155"]
        FX["F1 to F3: LOOM_VERBATIM_MODE, LOOM_VERBATIM_THRESHOLD, LOOM_EXPOSURE_APPEND,<br/>LOOM_BACKEND_NO_THINK, LOOM_THINK_TOKEN_FLOOR<br/>loom-facade/src/config.rs:50,59,65,72,86,159,163"]
        LG["ledger and fallback: LOOM_LEDGER_PATH, LOOM_RETAINED_BUNDLES_DIR<br/>loom-facade/src/config.rs:100,109,164,165"]
        JV["Jev: LOOM_JEV and the LOOM_JEV_* family<br/>loom-facade/src/config.rs:114,168"]
        SEC["security, all unset by default: LOOM_AUTH_TOKENS_FILE, LOOM_CORS_ORIGINS,<br/>LOOM_ATTEST_SIGNERS, empty reads as unset<br/>loom-facade/src/config.rs:121,125,128,169,170,171"]
    end
    FE --> CFG
    subgraph OUT["read outside Config"]
        O1["gate: LOOM_CONFIDENCE_INJECTION and three thresholds<br/>loom-scaffold/src/policy.rs:61,68,69,70"]
        O2["embedder: XINFERENCE_URL<br/>loom-embed-xinference/src/lib.rs:74"]
        O3["SPARQL: LOOM_SPARQL_LIMIT, LOOM_SPARQL_MAX_ROWS,<br/>LOOM_SPARQL_TIMEOUT_MS, LOOM_SPARQL_MAX_CONCURRENT<br/>loom-graph-oxigraph/src/lib.rs:156,157,159,161"]
        O4["artefact contract from env<br/>loom-vector-ruvector/src/hnsw.rs:117"]
    end
    CFG --> OUT
    INV["INVARIANT: max_seeds defaults to 4 and prose to false, the Python facade values,<br/>not the domain's 6 and true, or byte-parity breaks<br/>loom-facade/src/config.rs:4,5,6,7,199,201"]
    SC --- INV
    BOOL["truthiness: unset keeps the default, 0, false, no or empty is false<br/>loom-facade/src/config.rs:244,246,247,248"]
    FE --- BOOL
    DEBT["DEBT: the backend adapter re-reads DISTILL_BACKEND_URL, LOOM_TIMEOUT and<br/>LOOM_MIN_MAX_TOKENS itself, LOOM_TIMEOUT as a float where Config parses an integer<br/>loom-backend-openai/src/lib.rs:73,74,75,77<br/>loom-facade/src/config.rs:139"]
    BK --- DEBT
```

**What it shows.** Most behaviour is set by environment at start and fixed for the process; nothing is reloaded. `Config` holds only the token file's path: the hashes never enter it, because it is printed in receipts (`loom-facade/src/config.rs:119,120`). The gate thresholds and the adapter endpoints live outside `Config`, so `/health` and `--build-info` are the places to read what a node actually resolved (`loom-facade/src/main.rs:24`).

## LM-02.8 Caller tokens and the signed-decision check, both opt-in

> **Superseded** by ET-17.1 at d2312dc (frozen at 7350f79ca6f1).

```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant G as require_caller<br/>loom-facade/src/routes/guard.rs:31
    participant S as require_attest_scope<br/>loom-facade/src/routes/guard.rs:70
    participant T as CallerTokens<br/>loom-facade/src/access.rs:179
    participant V as decision_event verify<br/>loom-facade/src/routes/decision_event.rs:229
    Note over G: start-up: the token file must be a regular file with no group or other bits, else the process stops, loom-facade/src/access.rs:110,115,206,210
    C->>G: any request
    G->>G: tokens off passes everything, GET /health always passes, loom-facade/src/routes/guard.rs:37,46,92
    G->>T: Authorization Bearer token, loom-facade/src/routes/guard.rs:49,97
    T->>T: SHA-256 of the token against every entry in constant time, no early exit, loom-facade/src/access.rs:180,182,183
    T-->>G: caller name and scope, or none, then 401 with WWW-Authenticate Bearer, loom-facade/src/routes/guard.rs:51,103,106
    G->>S: POST /loom/attest only
    S-->>C: 403 unless the scope is attest, loom-facade/src/routes/guard.rs:79,82
    S->>V: with LOOM_ATTEST_SIGNERS, the complete kind-31403 event
    V->>V: id is the NIP-01 hash, BIP-340 signature valid, loom-facade/src/routes/decision_event.rs:272,277,319,326
    V->>V: kind 31403 and pubkey on the roster, loom-facade/src/routes/decision_event.rs:236,242
    V->>V: exactly one d tag equal to case_id and to digest, signed action means the outcome, loom-facade/src/routes/decision_event.rs:349,354,360,369,370
    V-->>C: refusals: 422 malformed, 401 unverified, 403 not authorised, loom-facade/src/routes/attest.rs:266,268,269,270
    Note over G,V: INVARIANT: a setting configured but never loaded refuses with 503, never serves open, loom-facade/src/routes/guard.rs:39,43,124<br/>loom-facade/src/routes/attest.rs:163,279
    Note over V: only promote, approve, demote and reject map to an outcome, so with signers on an expired row cannot be ledgered, loom-facade/src/routes/decision_event.rs:407,409,410,411,412
    Note over V: EXTERNAL: the route and Profile A name Agentbox as the party that sends the event and holds the signer set, loom-facade/src/routes/attest.rs:7<br/>../loom/deploy/compose.profile-a.yml:32,45
```

**What it shows.** Two independent switches: caller tokens decide who may call and what scope they hold; the signer roster decides whether a ledger row needs the human's own signed decision. With signers on, the row's signer comes from the verified key, not from the request (`loom-facade/src/routes/attest.rs:218,221`). Agentbox is retired and the estate runtime is now Stratum, so the named counterpart no longer exists.
