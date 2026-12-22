---
id: NF-07
title: search-worker, preview-worker and the shared rate-limit / ASCII utilities
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: []
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/store.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/embed.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/index_v2.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/shard.rs
  - ../nostr-rust-forum/crates/nostr-bbs-sealed-search/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-sealed-search-worker/src/main.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/rerank.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/Cargo.toml
  - ../nostr-rust-forum/docs/jev-option.md
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-search-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/src/ssrf.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/src/parse.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/src/oembed.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/src/federated.rs
  - ../nostr-rust-forum/crates/nostr-bbs-preview-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/replay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-ascii/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/admin_shared.rs
  - ../nostr-rust-forum/README.md
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-bbs-client/src/ascii_img.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

## NF-07.1 search-worker — routes and gates

```mermaid
flowchart TB
    F["fetch<br/>nostr-bbs-search-worker/src/lib.rs:929"]
    OPT["Options preflight nostr-bbs-search-worker/src/lib.rs:933"]
    RL["rate limit 100 req / 60 s per IP, bucket in SEARCH_CONFIG KV<br/>nostr-bbs-search-worker/src/lib.rs:941"]
    RT["route nostr-bbs-search-worker/src/lib.rs:998"]
    H["GET /health, /status, / nostr-bbs-search-worker/src/lib.rs:1002"]
    S["POST /search - NIP-98 admin only since d3bef5b nostr-bbs-search-worker/src/lib.rs:1007, gate nostr-bbs-search-worker/src/lib.rs:407"]
    E["POST /embed - NIP-98 admin only nostr-bbs-search-worker/src/lib.rs:1012, gate nostr-bbs-search-worker/src/lib.rs:575"]
    I["POST /ingest - NIP-98 admin only nostr-bbs-search-worker/src/lib.rs:1017"]
    PU["POST /admin/purge - NIP-98 admin, deletes every stored vector, mapping and snippet<br/>nostr-bbs-search-worker/src/lib.rs:1022, handler nostr-bbs-search-worker/src/lib.rs:838"]
    NF404["404 nostr-bbs-search-worker/src/lib.rs:1026"]
    CRON["scheduled nostr-bbs-search-worker/src/lib.rs:1037"]

    F --> OPT --> RL --> RT
    RT --> H & S & E & I & PU
    RT --> NF404
    CRON --> WARM["a HEAD of the v1 store object only - keeps the R2 connection warm<br/>nostr-bbs-search-worker/src/lib.rs:1040-1041"]

    N1["DOC-DRIFT: the cron trigger nostr-bbs-search-worker/wrangler.toml:44 runs every five minutes but<br/>REINDEXES NOTHING - the handler's whole body is one R2 HEAD. There is no reindex or rebuild<br/>path reachable from the schedule."]
    N2["Every route but health is admin-gated: search, embed and purge through require_admin<br/>nostr-bbs-search-worker/src/lib.rs:814, ingest directly nostr-bbs-search-worker/src/lib.rs:642, all via<br/>require_nip98_admin nostr-bbs-search-worker/src/auth.rs:63. Before d3bef5b search and embed were open to anyone"]
```

## NF-07.2 The search worker's admin authority — static-only, and the only real key in a template

```mermaid
flowchart LR
    VAR["ADMIN_PUBKEYS_VAR<br/>nostr-bbs-core/src/admin_shared.rs:91"]
    READ["search-worker reads it as its ONLY admin source<br/>nostr-bbs-search-worker/src/auth.rs:54"]
    CHK["is_admin nostr-bbs-search-worker/src/auth.rs:52<br/>enforced by require_nip98_admin nostr-bbs-search-worker/src/auth.rs:86 on every route but health"]
    TPL["nostr-bbs-search-worker/wrangler.toml:41 ships a REAL 64-hex pubkey"]
    WHY["No D1 binding for members/whitelist in this worker<br/>nostr-bbs-search-worker/src/auth.rs:8"]

    VAR --> READ --> CHK
    TPL --> READ
    WHY --> READ

    N1["INVARIANT: the parse rule is shared through nostr_bbs_core so the comma / whitespace / npub-or-hex<br/>semantics cannot drift between the auth, relay and search workers that read it - see NF-08.7"]
    N2["This worker is the ONLY wrangler template that declares ADMIN_PUBKEYS, yet the auth and relay<br/>workers both read it - the relay reader is nostr-bbs-relay-worker/src/auth.rs:185 - and the deployment gap is written up in NF-08.7 N4"]
    N4["DRIFT: the relay template comment still says the relay has no ADMIN_PUBKEYS reader<br/>nostr-bbs-relay-worker/wrangler.toml:45, contradicted by nostr-bbs-relay-worker/src/auth.rs:185"]
    N3["It is also the only template shipping a non-placeholder value where every other template ships<br/>example.com or a zeroed key nostr-bbs-search-worker/wrangler.toml:41"]
```

**Drift:** the relay-worker template's comment says "there is no ADMIN_PUBKEYS reader in src/" (`../nostr-rust-forum/crates/nostr-bbs-relay-worker/wrangler.toml:45`), but the relay resolves admins as static `ADMIN_PUBKEYS` ∪ D1 and reads the variable at `../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/auth.rs:185`. An operator who trusts the comment will not set the variable on the relay, so a static-only admin is an admin to search and auth but not to the relay. Closing it means correcting the comment, or declaring the variable in the template beside the search worker's.

## NF-07.3 Server search — admin-only, embeddings and the v1 / v2 RVF stores

```mermaid
sequenceDiagram
    autonumber
    participant C as Admin client
    participant S as handle_search<br/>nostr-bbs-search-worker/src/lib.rs:403
    participant EM as embed_texts<br/>nostr-bbs-search-worker/src/embed.rs:242
    participant AI as Workers AI binding
    participant R2 as VECTORS bucket

    C->>S: POST /search { query or embedding, k } with NIP-98
    S->>S: require_admin, else 401 or 403 nostr-bbs-search-worker/src/lib.rs:407
    S->>S: trim the query, reject a whitespace-only one nostr-bbs-search-worker/src/lib.rs:435
    S->>EM: embed the query
    EM->>EM: opt-in OpenAI-compatible EMBED_URL backend first, when configured nostr-bbs-search-worker/src/embed.rs:243
    EM->>AI: @cf/baai/bge-small-en-v1.5 nostr-bbs-search-worker/src/embed.rs:267 embed.rs:31
    alt neither backend answers
        EM->>EM: deterministic 3-pass hash embedding nostr-bbs-search-worker/src/embed.rs:261 embed.rs:296 embed.rs:302
    end
    S->>S: k clamped to 1..=100 nostr-bbs-search-worker/src/lib.rs:466
    S->>R2: v2 manifest present? index_v2 search nostr-bbs-search-worker/src/lib.rs:471
    alt v2 index
        R2-->>S: first stage over the codes of shards holding public rows, then exact rescoring nostr-bbs-search-worker/src/index_v2.rs:288
    else v1 object only
        S->>S: cosine k-NN in place over overfetch_k candidates nostr-bbs-search-worker/src/lib.rs:526
        S->>S: visible_top_k filters THEN truncates to k nostr-bbs-search-worker/src/lib.rs:529 nostr-bbs-search-worker/src/lib.rs:160
    end
    S-->>C: hits

    Note over S: INVARIANT fail-loudly on model drift: an index built with one embedding model and queried with another returns 409 on both paths nostr-bbs-search-worker/src/lib.rs:482 nostr-bbs-search-worker/src/lib.rs:516
    Note over EM: DIM is 384 nostr-bbs-search-worker/src/embed.rs:28 and the v1 ENTRY_SIZE is derived from it - u64 label plus 384 f32 = 1544 bytes nostr-bbs-search-worker/src/store.rs:26
    Note over S: The hash fallback is deliberately kept at parity with a legacy TypeScript implementation nostr-bbs-search-worker/src/embed.rs:294
    Note over S: INVARIANT filter then truncate on the v1 path - asking for exactly k and filtering after could only shrink the set nostr-bbs-search-worker/src/lib.rs:150 nostr-bbs-search-worker/src/lib.rs:160
    Note over S: Over-fetch is 4x the requested k, capped at 400 and never below k nostr-bbs-search-worker/src/lib.rs:139 nostr-bbs-search-worker/src/lib.rs:144
    Note over S: A whitespace-only query used to survive the empty check and match the ENTIRE index at score 0 under the default minScore nostr-bbs-search-worker/src/lib.rs:182
```

## NF-07.4 RVF stores — the read-only v1 object and the sharded v2 index

> **Superseded** by ET-13.4 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart TB
    V1["v1: one RVF object, read-only since the v2 index; the first v2 ingest migrates it<br/>nostr-bbs-search-worker/src/store.rs:10-11, key RVF_STORE_KEY nostr-bbs-search-worker/wrangler.toml:40 read at nostr-bbs-search-worker/src/lib.rs:295"]
    SEGV["Vec segment - packed label + vector, Meta segment - JSON mapping<br/>nostr-bbs-search-worker/src/store.rs:7-8"]
    WALK["only Vec segments are walked nostr-bbs-search-worker/src/store.rs:192"]
    KV["id-to-label mapping, model and publicLabels live in SEARCH_CONFIG KV<br/>nostr-bbs-search-worker/src/lib.rs:361"]
    V2["v2: a manifest replaced by conditional put, plus immutable per-zone shard objects<br/>nostr-bbs-search-worker/src/shard.rs:28-34"]
    SH["shard segments: 48-byte sign codes, a public-membership bitmap, full rows, meta<br/>nostr-bbs-search-worker/src/shard.rs:40-43"]
    CW["ingest is copy-on-write; a lost race deletes what it wrote and retries<br/>nostr-bbs-search-worker/src/index_v2.rs:10-13"]

    V1 --> SEGV --> WALK
    KV -.-> WALK
    V2 --> SH
    V2 --> CW

    N1["v1 keeps the mapping in KV, not the Meta segment, so the two stores must be written together; v2 keeps ids in its rows"]
    N2["INVARIANT: visibility is fail-closed and deliberately left that way - on v1 only a label in publicLabels is returned,<br/>to admins too nostr-bbs-search-worker/src/lib.rs:127 nostr-bbs-search-worker/src/lib.rs:128, and v2 searches only shards<br/>with public rows nostr-bbs-search-worker/src/index_v2.rs:288. The fix for an empty result is the ingest caller declaring public true"]
    N3["README.md:83 says only that search uses the configured worker, embedding and storage stack; the<br/>384-dim L2-normalised cosine search over RVF is established by the code, see NF-07.3"]
    N4["An all-private ingest batch is REFUSED with a 400 before anything is written, because such a<br/>batch indexes content no search can ever return nostr-bbs-search-worker/src/lib.rs:205<br/>nostr-bbs-search-worker/src/lib.rs:686. A caller retracting vectors opts in with allowPrivate<br/>nostr-bbs-search-worker/src/lib.rs:254"]
```

## NF-07.5 preview-worker — routes, caching and origin policy

```mermaid
flowchart TB
    F["fetch nostr-bbs-preview-worker/src/lib.rs:637"]
    AL["derive the egress policy from PREVIEW_ALLOWED_HOSTS and PREVIEW_ALLOW_ANY_HOST on every request<br/>nostr-bbs-preview-worker/src/lib.rs:650-655, installed at ssrf.rs:201"]
    RL["rate limit 30 req / 60 s per IP against RATE_LIMIT KV<br/>nostr-bbs-preview-worker/src/lib.rs:659"]
    CL["policy closed - /preview and /ascii answer 503 nostr-bbs-preview-worker/src/lib.rs:673"]
    P["GET /preview nostr-bbs-preview-worker/src/lib.rs:680"]
    A["GET /ascii nostr-bbs-preview-worker/src/lib.rs:681"]
    H["GET /health nostr-bbs-preview-worker/src/lib.rs:682"]
    ST["GET /stats - static, points at CF Analytics nostr-bbs-preview-worker/src/lib.rs:683"]
    PEER["a public host NOT on the allow-list goes to the operator's VPS fetcher over NIP-59 when<br/>PREVIEW_FETCHER_PUBKEY is set nostr-bbs-preview-worker/src/lib.rs:288 nostr-bbs-preview-worker/src/lib.rs:343"]
    CACHE["Cloudflare Cache API keyed on a synthetic internal URL<br/>nostr-bbs-preview-worker/src/lib.rs:162 nostr-bbs-preview-worker/src/lib.rs:170"]
    TTL["TTLs: OpenGraph 10 days nostr-bbs-preview-worker/src/lib.rs:33,<br/>Twitter 1 day nostr-bbs-preview-worker/src/lib.rs:34,<br/>ASCII 7 days because the render is deterministic<br/>nostr-bbs-preview-worker/src/lib.rs:35"]

    F --> AL --> RL --> CL
    RL --> P & A & H & ST
    P --> CACHE --> TTL
    P --> PEER
    A --> CACHE

    N1["CORS origin comes from ALLOWED_ORIGIN nostr-bbs-preview-worker/src/lib.rs:108, applied at nostr-bbs-preview-worker/src/lib.rs:115"]
    N2["The preview handler runs the SSRF refusal check BEFORE consulting the cache<br/>nostr-bbs-preview-worker/src/lib.rs:287 then the cache lookup nostr-bbs-preview-worker/src/lib.rs:304"]
    N3["Twitter/X URLs branch to oEmbed, YouTube videos to their oEmbed card, the rest to OpenGraph<br/>nostr-bbs-preview-worker/src/lib.rs:301 nostr-bbs-preview-worker/src/lib.rs:344"]
    N4["The peer reply carries only title, description and site name nostr-bbs-preview-worker/src/federated.rs:20-27,<br/>and the exchange is cut off after 12 s nostr-bbs-preview-worker/src/federated.rs:17 - see NF-07.11"]
```

## NF-07.6 The SSRF guard — every blocked class

> **Superseded** by NF-07.11 at 9b551c1 (frozen at de31aaa).

```mermaid
flowchart TB
    URL["candidate URL"]
    P0["unparseable to BLOCK ssrf.rs:294"]
    P1["scheme allowlist http/https only ssrf.rs:300"]
    P2["embedded credentials user:pass@ blocked ssrf.rs:306-308"]
    P3["ports other than 80 and 443 blocked ssrf.rs:313"]
    P4["egress allowlist when configured ssrf.rs:326"]
    P5["mDNS .local blocked ssrf.rs:331"]
    P6["pure-integer and pure-hex IP obfuscation blocked ssrf.rs:338 ssrf.rs:342"]
    P7["localhost and *.localhost blocked ssrf.rs:347"]
    P8["cloud metadata 169.254.169.254 and metadata.google.internal ssrf.rs:352 ssrf.rs:353"]
    P9["IPv4 private ranges: ten-net at ssrf.rs:448, loopback at ssrf.rs:451, 172.16/12 at ssrf.rs:454,<br/>192.168/16 at ssrf.rs:457, 169.254/16 at ssrf.rs:460,<br/>zero-net at ssrf.rs:463, reserved high range at ssrf.rs:466"]
    P10["IPv6 loopback and unspecified ssrf.rs:377; ULA fc00::/7,<br/>link-local fe80::/10, site-local fec0::/10 ssrf.rs:384"]
    P11["embedded-IPv4 forms: 6to4 2002::/16 ssrf.rs:395,<br/>NAT64 64:ff9b::/96 ssrf.rs:399, v4-mapped and v4-compatible ssrf.rs:404-409"]

    URL --> P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8 --> P9 --> P10 --> P11

    N1["INVARIANT: the policy is re-run on EVERY redirect hop, not just the first - redirects are followed<br/>manually ssrf.rs:174 so each hop can be re-checked ssrf.rs:192, capped at MAX_REDIRECTS 3 ssrf.rs:33"]
    N2["Size guards: a Content-Length pre-check ssrf.rs:246 plus a streamed guard that aborts mid-body<br/>ssrf.rs:257; 2 MiB for HTML/JSON ssrf.rs:38, 10 MiB for images ssrf.rs:44"]
    N3["DIVERGENCE: there is NO wall-clock timeout - only redirect-count and body-size limits bound a fetch"]
    N4["DIVERGENCE acknowledged in-code: the Workers runtime exposes no resolve-then-pin primitive, so<br/>without PREVIEW_ALLOWED_HOSTS the guard is denylist-only and DNS-rebinding-vulnerable<br/>nostr-bbs-preview-worker/src/ssrf.rs:13. The allowlist ssrf.rs:100 ssrf.rs:114 is the real mitigation<br/>and the template does not set it - nostr-bbs-preview-worker/wrangler.toml:13 declares only ALLOWED_ORIGIN."]
```

## NF-07.7 Unfurl extraction

```mermaid
flowchart LR
    FETCH["fetch_open_graph_data<br/>nostr-bbs-preview-worker/src/parse.rs:203"]
    SSRFF["routed through ssrf_fetch_with_redirects parse.rs:213"]
    CAP["read_text_capped parse.rs:224"]
    OG["og:title parse.rs:31 and the reversed attribute order parse.rs:35<br/>og:description parse.rs:40, og:image parse.rs:50"]
    FALL["title falls back to the HTML title element parse.rs:178"]
    REL["relative image URLs resolved against the target parse.rs:186"]
    FAV["favicon via Google's s2 service, not the target site parse.rs:172"]
    OE["Twitter/X oEmbed publish.twitter.com oembed.rs:15<br/>host detector oembed.rs:56 oembed.rs:67<br/>omit_script, dnt, dark theme oembed.rs:83"]

    FETCH --> SSRFF --> CAP --> OG --> FALL --> REL
    OG --> FAV
    OE --> SSRFF

    N1["The oEmbed path deliberately avoids Response::json because that would bypass the body cap<br/>nostr-bbs-preview-worker/src/oembed.rs:108"]
    N2["The favicon choice is an outbound third-party dependency in an otherwise LAN-shaped design -<br/>every preview embeds a google.com favicon URL parse.rs:172"]
```

## NF-07.8 Shared utilities every worker links

```mermaid
classDiagram
    class RateLimit {
        client_ip
        check_rate_limit KV bucket
        ensure_replay_schema
        verify_nip98 with replay
    }
    class Replay {
        atomic INSERT OR IGNORE
        single-use NIP-98 token
    }
    class Ascii {
        image decode to phosphor HTML
        pure PNG JPEG GIF WebP BMP decoders
    }
    RateLimit --> Replay
    Ascii --> PreviewWorker
    Ascii --> PodWorker
    BbsClient ..> PreviewWorker : fetches /ascii
    RateLimit --> AuthWorker
    RateLimit --> RelayWorker
    RateLimit --> PodWorker
    RateLimit --> SearchWorker
    RateLimit --> PreviewWorker

    note for RateLimit "Each worker calls check_rate_limit with its OWN<br/>KV binding and its own budget - auth 20/60s on<br/>SESSIONS nostr-bbs-auth-worker/src/lib.rs:172, search<br/>100/60s on SEARCH_CONFIG nostr-bbs-search-worker/src/lib.rs:941,<br/>preview 30/60s on RATE_LIMIT nostr-bbs-preview-worker/src/lib.rs:659"
    note for Replay "INVARIANT one shared replay database - the search<br/>worker binds REPLAY_DB nostr-bbs-search-worker/src/auth.rs:31<br/>and delegates to the shared verifier<br/>nostr-bbs-search-worker/src/auth.rs:40 exactly as the auth<br/>worker does. See NF-02.5 and NF-08.4"
    note for Ascii "The image feature pulls PURE-Rust decoders only,<br/>default-features off, so the wasm32 build stays<br/>lean nostr-rust-forum/Cargo.toml:225-229. The BBS client never converts<br/>client-side - it fetches a pre-rendered fragment<br/>from the preview worker nostr-bbs-bbs-client/src/ascii_img.rs:1153"
```

## NF-07.9 The opt-in Jev rerank — on in the shipped manifest, can only permute what search already shows

> **Superseded** by NF-07.10 at 9b551c1 (frozen at de31aaa).

```mermaid
flowchart TB
    FLAG["JEV_SEARCH_RERANK must be 1 or true; unset means off<br/>nostr-bbs-search-worker/src/lib.rs:589, flag name nostr-bbs-search-worker/src/rerank.rs:20"]
    VIS["visible_top_k filters then truncates to k - the rerank input<br/>nostr-bbs-search-worker/src/lib.rs:507"]
    GATE["match on query and jev_enabled - off yields the pre-change list and body<br/>nostr-bbs-search-worker/src/lib.rs:511"]
    KEEP["rerank_or_keep - any Fallback returns the input untouched<br/>nostr-bbs-search-worker/src/lib.rs:596"]
    SNIP["public snippets loaded from SEARCH_CONFIG KV key store_key:snippets<br/>nostr-bbs-search-worker/src/lib.rs:643"]
    RR["rerank scores the head only - HEAD_CAP 10<br/>nostr-bbs-search-worker/src/rerank.rs:81, cap nostr-bbs-search-worker/src/rerank.rs:24"]
    LOW["any head score below the confidence floor, default 0.5, falls back<br/>nostr-bbs-search-worker/src/rerank.rs:111, default nostr-bbs-search-worker/src/rerank.rs:29"]
    ORD["apply_order permutes the head, the tail keeps cosine order<br/>nostr-bbs-search-worker/src/rerank.rs:145"]
    LOC["endpoint resolution takes local_only from JEV_SEARCH_RERANK_LOCAL_ONLY, default off, so the proxy or TypeSafe may answer<br/>nostr-bbs-search-worker/src/lib.rs:518, switch name nostr-bbs-search-worker/src/rerank.rs:22"]
    ING["ingest persists a snippet only when the flag is on AND the entry is public<br/>nostr-bbs-search-worker/src/lib.rs:799, nostr-bbs-search-worker/src/lib.rs:825"]

    VIS --> GATE
    FLAG --> GATE
    GATE -->|"flag on"| LOC --> KEEP
    SNIP --> KEEP
    KEEP --> RR
    RR --> LOW
    RR --> ORD
    ING -.-> SNIP

    N1["INVARIANT: the reranker runs after the visibility filter, so it cannot surface a hidden candidate<br/>nostr-bbs-search-worker/src/lib.rs:507, nostr-bbs-search-worker/src/lib.rs:511"]
    N2["OPEN: the item is a proposed research candidate with no measured uplift and unfitted thresholds<br/>docs/jev-option.md:11"]
```

**What it shows.** The rerank as it stood at de31aaa. Commit d3bef5b deleted it, with `rerank.rs`, the snippet store and the Jev dependency, rather than flagging it off; NF-07.10 shows search as it is now.

## NF-07.10 Search after d3bef5b — no public server search, sealed search on the device

```mermaid
flowchart TB
    GONE["System One rerank deleted: the search worker's modules are auth, embed, index_v2, shard and store only<br/>nostr-bbs-search-worker/src/lib.rs:18-22, and no Jev crate is among its dependencies nostr-bbs-search-worker/Cargo.toml:18-31"]
    SRV["server search and embed answer NIP-98 admins only, until a cohort check for unencrypted<br/>private zones exists nostr-bbs-search-worker/src/lib.rs:404-407 nostr-bbs-search-worker/src/lib.rs:573-575"]
    SEAL["sealed per-zone search: a member downloads the zone's index sealed to the zone key - age, X25519 identity<br/>by HKDF from the zone epoch secret - and searches it in a browser Web Worker nostr-bbs-sealed-search/src/lib.rs:1-7"]
    WW["the Web Worker has no network code; the query is embedded on the device and never leaves it<br/>nostr-bbs-sealed-search-worker/src/main.rs:1-6"]
    GONE --> SRV
    SEAL --> WW

    N1["DOC-DRIFT: the search template still declares JEV_SEARCH_RERANK = 1 with an endpoint and model<br/>nostr-bbs-search-worker/wrangler.toml:32-35, and docs/jev-option.md:4 still says the checked-in manifests<br/>opt all three items in, listing the search rerank docs/jev-option.md:38 - no search-worker source reads the flag"]
    N2["OPEN: server-mode search for an unencrypted private zone waits on that cohort check, so today a member<br/>has no server search at all nostr-bbs-search-worker/src/lib.rs:404-406 - see NF-09.4 for the per-zone search modes"]
    GONE -.- N1
    SRV -.- N2
```

## NF-07.11 The SSRF guard under the fail-closed egress policy

```mermaid
flowchart TB
    POL["EgressPolicy from the vars: a non-empty allow-list wins, the denylist-only mode needs the exact<br/>development opt-out, anything else is Closed nostr-bbs-preview-worker/src/ssrf.rs:159-168"]
    CLOSED["Closed - every fetch refused, the routes answer 503 ssrf.rs:383"]
    D0["denylist, judged first: unparseable ssrf.rs:404, scheme http/https only ssrf.rs:409,<br/>user:pass@ ssrf.rs:415, ports other than 80 and 443 ssrf.rs:422"]
    D1["mDNS .local ssrf.rs:433, pure-integer and pure-hex hosts ssrf.rs:440 ssrf.rs:444,<br/>localhost ssrf.rs:449, metadata hosts incl. metadata.goog ssrf.rs:454-456"]
    D2["IPv4 private ranges is_private_ipv4 ssrf.rs:547: ten-net ssrf.rs:549, loopback ssrf.rs:552,<br/>172.16/12 ssrf.rs:555, 192.168/16 ssrf.rs:558, 169.254/16 ssrf.rs:561, zero-net ssrf.rs:564, 240/4 ssrf.rs:567"]
    D3["IPv6 loopback and unspecified ssrf.rs:479, ULA, link-local and site-local ssrf.rs:484,<br/>6to4 ssrf.rs:497, NAT64 ssrf.rs:501, v4-mapped and v4-compatible ssrf.rs:506-511"]
    AL["then the allow-list, authoritative: a public host not on it is refused ssrf.rs:388-394"]

    POL --> CLOSED
    POL --> D0 --> D1 --> D2 --> D3 --> AL

    N1["INVARIANT: the policy is re-run on EVERY redirect hop - redirects are manual ssrf.rs:227 and each<br/>hop is re-checked ssrf.rs:245, capped at MAX_REDIRECTS 3 ssrf.rs:38"]
    N2["Size guards: a Content-Length pre-check ssrf.rs:298-307 plus a streamed guard that aborts mid-body<br/>ssrf.rs:310-316; 2 MiB for HTML/JSON ssrf.rs:43, 10 MiB for images ssrf.rs:49"]
    N3["DIVERGENCE: the direct fetch still has NO wall-clock timeout - only redirect-count and body-size limits bound it;<br/>only the peer path to the VPS fetcher is cut off, at 12 s nostr-bbs-preview-worker/src/federated.rs:17"]
    N4["Closed since the de31aaa DIVERGENCE: the template now sets PREVIEW_ALLOWED_HOSTS nostr-bbs-preview-worker/wrangler.toml:21,<br/>and without it the worker fails closed instead of falling back to the rebind-exposed denylist ssrf.rs:26-30"]
    N5["A host refused only by the allow-list may still be previewed through the operator's VPS fetcher<br/>over NIP-59 when PREVIEW_FETCHER_PUBKEY is set nostr-bbs-preview-worker/src/lib.rs:288 - see NF-07.5"]
```
