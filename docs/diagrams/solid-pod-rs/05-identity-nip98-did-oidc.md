---
id: SP-05
title: Identity — NIP-98, replay, did:nostr, did:key, WebID, Solid-OIDC and the IdP
area: solid-pod-rs
governing: [../solid-pod-rs/README.md, ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md, ../solid-pod-rs/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md]
adrs: [ADR-2003, ADR-2006]
sources:
  - ../solid-pod-rs/crates/solid-pod-rs/src/webid.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/nip98.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/replay.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/replay_store.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/self_signed.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/lws_cid.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/htu.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/oidc/mod.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/oidc/jwks.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/oidc/replay.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/did_nostr_types.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/scheme.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/cross_identity.rs
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2003-solid-oidc-01-defer-lws10.md
  - ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md
  - ../solid-pod-rs/crates/solid-pod-rs-server/Cargo.toml
  - ../solid-pod-rs/crates/solid-pod-rs-nostr/src/resolver.rs
  - ../solid-pod-rs/crates/solid-pod-rs-didkey/src/did.rs
  - ../solid-pod-rs/crates/solid-pod-rs-didkey/src/pubkey.rs
  - ../solid-pod-rs/crates/solid-pod-rs-didkey/src/jwt.rs
  - ../solid-pod-rs/crates/solid-pod-rs-didkey/src/verifier.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/provider.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/tokens.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/jwks.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/session.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/registration.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/credentials.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/passkey.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/schnorr.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/discovery.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/axum_binder.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/key_provisioning.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/user_store.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/account_delete.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/invites.rs
  - ../solid-pod-rs/crates/solid-pod-rs-git/src/auth.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/password_change.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/security/rate_limit.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/main.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/Cargo.toml
verified_commit: a28a74832dd0a6e47a531e34e4adc46a3946dfd3
frozen: "2026-12-20. The repository behind this topic, `DreamLab-AI/solid-pod-rs`, is not available in this workspace; on GitHub it is public, not archived and not renamed (last push 19 December 2026). This topic records it at its stamped commit and is no longer maintained or re-stamped here."
---

## SP-05.1 REST identity extraction and anonymous fallback

```mermaid
flowchart TD
    REQ["inbound request"]
    EX["extract_pubkey_with_body<br/>solid-pod-rs-server/src/lib.rs:919"]
    BEAR{"Authorization starts with 'Bearer '?<br/>solid-pod-rs-server/src/lib.rs:927"}
    DEV["verify_dev_bearer — HMAC dev token, compiled only with the dev-bearer feature<br/>solid-pod-rs-server/src/lib.rs:1000"]
    PROD["production build: every Bearer header is anonymous<br/>solid-pod-rs-server/src/lib.rs:933"]
    N98["nip98::verify_at over the reconstructed URL<br/>solid-pod-rs-server/src/lib.rs:952"]
    REPLAY["NIP98_REPLAY.check_and_record<br/>solid-pod-rs-server/src/lib.rs:957"]
    PK["Some(pubkey)"]
    ANON["None — anonymous; WAC decides whether public access is allowed"]
    AGENT["agent_uri: did:nostr prefix, or a WebID URL passed through<br/>solid-pod-rs-server/src/lib.rs:973"]

    REQ --> EX --> BEAR
    BEAR -- "yes, dev-bearer build" --> DEV
    BEAR -- "yes, default build" --> PROD --> ANON
    BEAR -- no --> N98 --> REPLAY
    REPLAY -- fresh --> PK
    REPLAY -- replayed --> ANON
    DEV --> PK
    DEV -- "TOKEN_SECRET under 32 bytes, wrong aud, or lifetime over 24 h" --> ANON
    N98 -- verification failed --> ANON
    PK --> AGENT

    N1["The signed URL comes from scheme::request_url: the configured public origin or the plain<br/>Host header, with X-Forwarded-Proto honoured only from a trusted proxy.<br/>solid-pod-rs-server/src/lib.rs:947 and scheme.rs:284"]
    N98 -.-> N1
    N4["INVARIANT: the dev bearer needs aud solid-pod-rs-dev-bearer and a lifetime of at most 24 h,<br/>and is off unless the cargo feature is set.<br/>solid-pod-rs-server/src/lib.rs:1038 and solid-pod-rs-server/Cargo.toml:137"]
    DEV -.-> N4
    N2["INVARIANT: a rejected replay returns None, i.e. anonymous — it never becomes<br/>an error path the caller can distinguish from 'no credential'.<br/>solid-pod-rs-server/src/lib.rs:967"]
    REPLAY -.-> N2
    N3["EXTERNAL: agentbox mints a did:nostr per agent at spawn and signs pod writes<br/>with it; the same principal string reaches WAC here. See AB-11 and ES-04."]
    AGENT -.-> N3
```

## SP-05.2 NIP-98 verification, step by step

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant V as verify_at_with_policy<br/>auth/nip98.rs:120
    participant S as verify_schnorr_signature<br/>auth/nip98.rs:351
    participant ID as compute_event_id<br/>auth/nip98.rs:249

    C->>V: Authorization: Nostr <base64 kind-27235 event>
    V->>V: strip the "Nostr " prefix<br/>auth/nip98.rs:30
    V->>V: reject above MAX_EVENT_SIZE, 64 KiB, before AND after base64<br/>auth/nip98.rs:133
    V->>V: kind must equal HTTP_AUTH_KIND 27235<br/>auth/nip98.rs:142
    V->>V: pubkey must be 64 hex chars<br/>auth/nip98.rs:148
    V->>V: created_at within TIMESTAMP_TOLERANCE of now<br/>auth/nip98.rs:151
    V->>V: 'u' tag must match the expected URL per MatchPolicy<br/>auth/nip98.rs:158
    V->>V: 'method' tag must match, or be * under GitLenient<br/>auth/nip98.rs:181
    V->>V: 'payload' tag must equal sha256(raw body) whenever a body is supplied, empty included<br/>auth/nip98.rs:195
    V->>S: BIP-340 Schnorr verification — UNCONDITIONAL<br/>auth/nip98.rs:216
    S-->>V: ok, and the canonical event id is bound to the signature
    V->>ID: recompute the NIP-01 id from content, never trust event.id<br/>auth/nip98.rs:221
    V-->>C: Nip98Verified { pubkey, url, method, payload_hash, created_at, event_id }<br/>auth/nip98.rs:44
    Note over V: TIMESTAMP_TOLERANCE is 60 s (auth/nip98.rs:28) — a two-sided<br/>window, so the freshness check alone still leaves a replay gap. SP-05.4 closes it:<br/>from_env floors the replay TTL at 2 x 60 + 2 = 122 s (auth/replay.rs:86).
    Note over V: Since 8f2df86, supplied empty bytes are bound too. Only body = None skips the payload check.
    Note over V: Server PUT forwards its body, empty or not, here (solid-pod-rs-server/src/lib.rs:2193).
```

**Drift:** at the topic's earlier stamp (`09ec90f`) a supplied empty body skipped the payload check, so a token minted over non-empty bytes also admitted an empty PUT. Commit `8f2df86` (2026-11-01) removed the `!b.is_empty()` arm: `Some(body)` now requires a matching `payload` tag (`auth/nip98.rs:195`), and `mint_with_payload` hashes empty bytes too. Wave-1 audit, 2026-11-02, source tracing only.

## SP-05.3 The two match policies

```mermaid
flowchart LR
    MP["MatchPolicy<br/>auth/nip98.rs:89"]
    ST["Strict — trailing-slash-trimmed URL and case-insensitive method<br/>auth/nip98.rs:91"]
    GL["GitLenient — * method plus raw string URL-prefix<br/>auth/nip98.rs:93"]
    REST["Strict verifier entry via verify_at; replay is caller-owned<br/>auth/nip98.rs:101"]
    GIT["BasicNostrExtractor for Git authentication<br/>solid-pod-rs-git/src/auth.rs:144"]

    MP --> ST --> REST
    MP --> GL --> GIT

    N["GitLenient exists because a stock git client has no Nostr keypair mid-push:<br/>one token signed over the repo base URL with method * covers every smart-protocol<br/>sub-request. Schnorr is verified, but prefix matching admits sibling names;
no ReplayStore claim occurs in this extractor.<br/>solid-pod-rs-git/src/auth.rs:154"]
    GL -.-> N
    N2["The git bridge also passes body = None, so a push body is NOT hash-bound.<br/>solid-pod-rs-git/src/auth.rs:148"]
    GIT -.-> N2
    N3["ADR-2006 calls for one NIP-98 verifier; Git delegates to it.
The IdP Schnorr login is a separate challenge protocol and calls k256 directly.
schnorr.rs:397"]
    MP -.-> N3
    N4["Native server rejects push before authentication; Git reads still use this extractor.
solid-pod-rs-server/src/lib.rs:5935
solid-pod-rs-server/src/lib.rs:5960"]
    GIT -.-> N4
```

## SP-05.4 The single-use replay store (ADR-2006)

```mermaid
flowchart TD
    START["check_and_record
auth/replay.rs:265"] --> LOCK["one async mutex
auth/replay.rs:269"]
    LOCK --> SEEN{"id already stored?"}
    SEEN -->|yes| LIVE{"age less than configured TTL?
auth/replay.rs:277"}
    LIVE -->|yes| REPLAY["Replayed, no expiry refresh"]
    LIVE -->|no| REFRESH["overwrite same slot, accept
auth/replay.rs:282"]
    SEEN -->|no| FULL{"at capacity?
auth/replay.rs:287"}
    FULL -->|no| INSERT["insert and accept"]
    FULL -->|yes| RECLAIM["remove entries at or beyond TTL
auth/replay.rs:222"]
    RECLAIM --> SPACE{"slot available?"}
    SPACE -->|yes| INSERT
    SPACE -->|no| REFUSE["CapacityExhausted, refuse new id
auth/replay.rs:296"]
    REFUSE -.-> KEEP["Never evict an unexpired entry.
Size for rate times retention.
auth/replay.rs:123"]
    LIVE -.-> LIMIT["from_env raises any TTL below MIN_TTL_SECS to it,
122 s, the whole freshness span (SP-ID-02).
with_config still takes the TTL as given, zero included.
auth/replay.rs:157
auth/replay.rs:109
auth/replay.rs:86
auth/replay.rs:171"]
```

## SP-05.5 The ReplayStore seam and its tier limits

```mermaid
flowchart TD
    TRAIT["ReplayStore: atomic check_and_record
auth/replay_store.rs:95"]
    CACHE["Nip98ReplayCache
process-local reference implementation
auth/replay.rs:265"]
    ERROR["Replayed or CapacityExhausted
non-exhaustive error enum
auth/replay_store.rs:56
auth/replay_store.rs:75"]
    RETAIN["No live eviction and no refresh on rejection
auth/replay_store.rs:113"]
    DEFAULTS["Default: 122 seconds (the MIN_TTL_SECS floor), 10,000 entries
auth/replay.rs:90
auth/replay.rs:94"]
    ENV["TTL and capacity environment overrides
auth/replay.rs:97
auth/replay.rs:98"]
    LIMIT["Restart forgets ids, replicas do not share state.
Reuse is possible while the token remains fresh.
auth/replay_store.rs:120"]
    SEAM["Another tier must implement and consume the trait.
Pinning its crate alone does not integrate a shared store.
auth/replay_store.rs:34"]
    CACHE --> TRAIT
    TRAIT --> ERROR
    TRAIT --> RETAIN
    CACHE --> DEFAULTS
    CACHE --> ENV
    CACHE --> LIMIT
    TRAIT --> SEAM
```

## SP-05.7 Solid-OIDC DPoP proof checks and replay admission

```mermaid
flowchart TD
    CALL["caller supplies expected URL, method, time<br/>optional access-token hash and replay cache<br/>oidc/mod.rs:406"]
    CORE["core checks typ dpop+jwt, the alg whitelist and the signature<br/>oidc/mod.rs:577<br/>oidc/mod.rs:587<br/>oidc/mod.rs:618"]
    HTM["htm compared exactly, case-sensitive<br/>oidc/mod.rs:675"]
    URL["htu per RFC 9449: scheme and host case-insensitive,<br/>query and fragment ignored, path exact incl. trailing slash<br/>oidc/mod.rs:681<br/>auth/htu.rs:21"]
    IAT["iat within plus or minus skew<br/>oidc/mod.rs:691"]
    ATH["ath checked only when caller supplies expected hash<br/>oidc/mod.rs:701"]
    RESULT["DpopVerified includes key thumbprint and jti<br/>oidc/mod.rs:712"]
    CACHE["wrapper records jti<br/>when a cache is supplied<br/>oidc/mod.rs:420"]
    UNREC["verify_dpop_proof_unrecorded returns a must_use PendingDpopProof,<br/>claims reachable only through record(cache)<br/>oidc/mod.rs:483<br/>oidc/mod.rs:445<br/>oidc/mod.rs:462"]
    FULL["new jti at capacity: expired entries reclaimed,<br/>then CapacityExhausted, a live entry is never evicted<br/>oidc/replay.rs:231<br/>oidc/replay.rs:243"]
    MSG["replay and full cache give one client message<br/>oidc/mod.rs:431<br/>oidc/mod.rs:507"]
    TTL["jti lifetime floor 2 x skew + 2 = 122 s,<br/>from_env cannot go lower<br/>oidc/replay.rs:67<br/>oidc/replay.rs:154"]
    CALL --> CORE --> HTM --> URL --> IAT --> ATH --> RESULT --> CACHE
    RESULT --> UNREC
    CACHE --> FULL
    UNREC --> FULL
    FULL --> MSG
    FULL -.-> TTL
    N1["INVARIANT: one htu comparator for DPoP, LWS-CID and did:key<br/>(auth/htu.rs:21). Before alpha.23 the URL was lower-cased and<br/>slash-trimmed, so a proof for /r also admitted /r/ (SP-OIDC-03)."]
    URL -.-> N1
```

## SP-05.8 Access-token checks and the separate WebID authority step

```mermaid
flowchart TD
    API["verify_access_token defaults to aud solid<br/>oidc/mod.rs:812<br/>oidc/mod.rs:878"]
    KEY["select compatible JWK and verify signature and issuer<br/>oidc/mod.rs:952<br/>oidc/mod.rs:1001<br/>oidc/mod.rs:1015"]
    CLAIMS["refused at now >= exp + leeway and while nbf > now + leeway,<br/>then audience and cnf.jkt checks<br/>oidc/mod.rs:1023<br/>oidc/mod.rs:1027<br/>oidc/mod.rs:1031<br/>oidc/mod.rs:1038"]
    LEEWAY["AccessTokenPolicy leeway defaults to 60 s,<br/>clamped to MAX_CLOCK_LEEWAY_SECS 300<br/>oidc/mod.rs:863<br/>oidc/mod.rs:832<br/>oidc/mod.rs:1022"]
    WEBID["webid claim if http(s); present but not http(s) is refused;<br/>absent falls back to a URL-shaped sub<br/>oidc/mod.rs:1129<br/>oidc/mod.rs:1133<br/>oidc/mod.rs:1140"]
    PROFILE["separate caller-invoked issuer-profile check<br/>oidc/mod.rs:1094"]
    LIMIT["literal issuer property only<br/>no subject or context binding<br/>src/webid.rs:202"]
    DISC["discovery advertises ES256 and RS256<br/>verifiers accept a broader set<br/>oidc/mod.rs:184<br/>oidc/mod.rs:619<br/>oidc/mod.rs:952"]
    API --> KEY --> CLAIMS --> WEBID
    LEEWAY -.-> CLAIMS
    WEBID -. "caller must compose" .-> PROFILE --> LIMIT
    DISC -.-> KEY
```

## SP-05.10 JWKS fetch boundaries, redirect and proxy gaps closed

```mermaid
flowchart TD
    CACHE["JWKS cache lookup by canonical issuer<br/>oidc/jwks.rs:407"]
    DISC["miss: fetch discovery, independent of config cache<br/>oidc/jwks.rs:300"]
    POLICY["check issuer destination, build pinned client<br/>oidc/jwks.rs:229<br/>oidc/jwks.rs:245"]
    ISS["check returned<br/>issuer string<br/>oidc/jwks.rs:283"]
    JWK["check jwks_uri separately, build pinned client<br/>oidc/jwks.rs:312<br/>oidc/jwks.rs:328"]
    GAP["CLOSED: the pinned client refuses redirects and bypasses any proxy,<br/>so a 3xx fails the fetch and the approved address is the one dialled<br/>oidc/jwks.rs:216<br/>oidc/jwks.rs:214"]
    CACHE -->|miss| DISC --> POLICY --> ISS --> JWK
    POLICY -.-> GAP
    JWK -.-> GAP
```

**Drift:** the redirect gap this panel was drawn for existed at `09ec90f`, where `pinned_client` left reqwest's default redirect policy in place. Commit `fcc624a` (2026-11-01) added `redirect(Policy::none())` (`oidc/jwks.rs:216`) and documented it in the module header (`oidc/jwks.rs:27`). The 2026-11-01 OIDC assessment describes the older revision. Wave-1 audit, 2026-11-02, source tracing only: no fetch was made against a redirecting issuer.

## SP-05.12 did:nostr — document rendering, the parity model and the bidirectional binding

```mermaid
flowchart TD
    PK["NostrPubkey — 32-byte x-only identifier, no parity<br/>solid-pod-rs/src/did_nostr_types.rs:68"]
    URI["did_nostr_uri<br/>solid-pod-rs/src/did_nostr_types.rs:152"]
    WKP["well_known_path<br/>solid-pod-rs/src/did_nostr_types.rs:158"]
    RT["handle_well_known_did_nostr — served only with the did-nostr feature,<br/>and only for the pod owner key, else 404<br/>solid-pod-rs-server/src/lib.rs:3324"]
    VT["verify_webid_tag<br/>solid-pod-rs/src/did_nostr_types.rs:612"]
    WD["webid_declares_pubkey<br/>solid-pod-rs/src/did_nostr_types.rs:674"]

    subgraph IDONLY["Identifier only — minimal or offline resolution, always 0x02"]
        RD["render_did_document<br/>solid-pod-rs/src/did_nostr_types.rs:230"]
        T1["render_did_document_tier1, back-compat alias<br/>solid-pod-rs/src/did_nostr_types.rs:296"]
        T3["render_did_document_tier3<br/>solid-pod-rs/src/did_nostr_types.rs:311"]
        TC["render_did_document_complete<br/>solid-pod-rs/src/did_nostr_types.rs:335"]
        MB["format_multibase_schnorr — fe70102 then X<br/>solid-pod-rs/src/did_nostr_types.rs:437"]
    end

    subgraph FULL["Controller holds the full key — parity follows the actual y"]
        FPK["NostrPubkey.from_public_key / to_even_public_key<br/>solid-pod-rs/src/did_nostr_types.rs:103, :130"]
        RDP["render_did_document_published<br/>solid-pod-rs/src/did_nostr_types.rs:261"]
        MBF["format_multibase_public_key / format_multibase_sec1<br/>fe70102 or fe70103 then X<br/>solid-pod-rs/src/did_nostr_types.rs:462, :491"]
    end

    subgraph DECODE["Verifiers accept both prefixes"]
        PS["parse_multibase_schnorr — to the x-only identifier<br/>solid-pod-rs/src/did_nostr_types.rs:555"]
        PSEC["parse_multibase_sec1 — to the full point, parity kept<br/>solid-pod-rs/src/did_nostr_types.rs:577"]
    end

    PK --> URI --> RD --> T1 --> T3 --> TC
    RD --> MB
    PK --> WKP --> RT
    URI --> VT --> WD
    PK --> FPK --> RDP --> MBF
    MB --> PS
    MBF --> PS
    MBF --> PSEC

    N["MULTIKEY_PREFIX fe70102 for an even-y key and MULTIKEY_PREFIX_ODD fe70103<br/>(solid-pod-rs/src/did_nostr_types.rs:396 and :404), fixed length 71<br/>(solid-pod-rs/src/did_nostr_types.rs:408)."]
    MBF -.-> N
    N2["EXTERNAL: the same did:nostr identifier is the estate's single spine —<br/>login, WAC principal, provenance author, DID subject and payment account.<br/>See ES-04, AB-11 and VC-23."]
    URI -.-> N2
```
- **What it shows:** since `0.5.0-alpha.10` (2026-10-01, `8b5d0a5` and `0302cde`) the module follows the did:nostr parity model of nostrcg/did-nostr#145 (`solid-pod-rs/src/did_nostr_types.rs:36-49`). The identifier carries no parity. A resolver holding only the identifier emits `0x02`, so `render_did_document` and `format_multibase_schnorr` never change. A controller holding its full key publishes through `render_did_document_published`, which emits `fe70103` when y is odd (`solid-pod-rs/src/did_nostr_types.rs:261-266`, `:462-463`). Decoders accept both prefixes in `split_multikey` (`solid-pod-rs/src/did_nostr_types.rs:512-515`).
- **Why it is this way:** before alpha.10 the encoder always produced `fe70102` and the docs called `0x02` invariant. A key derived by additive tweaking has unpredictable parity, and its controller must be able to publish it truthfully. Point reading matches `basePoint()` and `multikey()` in sidestr/spec PR #28. The module deliberately has no key-arithmetic (tweak) API until that PR settles (`solid-pod-rs/src/did_nostr_types.rs:56-57`).
- **Tension:** the served endpoint is compiled only under the server's `did-nostr` feature (`solid-pod-rs-server/src/lib.rs:3323`), and since P1-l it answers only for the key the pod's own profile card declares, returning 404 for any other well-formed key (`solid-pod-rs-server/src/lib.rs:3360`). It renders through `interop::did_nostr::did_nostr_document`, which delegates to `render_did_document`, so the served document always carries the identifier-only `fe70102` form, whatever the owner's key parity.
- **Invariant:** the x-coordinate is the identifier whichever prefix a document carries. `parse_multibase_schnorr` drops the parity byte and returns X (`solid-pod-rs/src/did_nostr_types.rs:555-556`), so a BIP-340 signature verifies against the same key either way.

## SP-05.13 did:nostr resolution — WebID and DID-Doc must agree

```mermaid
sequenceDiagram
    autonumber
    participant A as library caller
    participant R as NostrWebIdResolver<br/>solid-pod-rs-nostr/src/resolver.rs:71
    participant SS as SsrfCheck<br/>solid-pod-rs-nostr/src/resolver.rs:36
    participant W as WebID document
    participant D as did:nostr document

    A->>R: resolve_webid_to_nostr(webid)<br/>solid-pod-rs-nostr/src/resolver.rs:136
    R->>SS: verify_host before any fetch, DefaultSsrfCheck by default<br/>solid-pod-rs-nostr/src/resolver.rs:54
    R->>W: fetch through a pinned, redirect-none client<br/>solid-pod-rs-nostr/src/resolver.rs:109
    W-->>R: HTML, JSON-LD or Turtle
    R->>R: extract_json_ld_island for HTML<br/>solid-pod-rs-nostr/src/resolver.rs:404
    R->>R: scan_json_for_did_nostr over alsoKnownAs and the sameAs spellings (solid-pod-rs-nostr/src/resolver.rs:306) / scan_text_for_did_nostr, which binds a 64-hex id only when the run ends there<br/>solid-pod-rs-nostr/src/resolver.rs:386
    R-->>A: NostrPubkey, or None

    A->>R: resolve_nostr_to_webid(origin, pubkey)<br/>solid-pod-rs-nostr/src/resolver.rs:185
    R->>SS: verify_host for the origin
    R->>D: fetch origin plus the .well-known did:nostr path
    D-->>R: id plus alsoKnownAs
    R->>R: id must equal did:nostr:pubkey<br/>solid-pod-rs-nostr/src/resolver.rs:224
    R->>W: first http(s) alsoKnownAs, resolved back through resolve_webid_to_nostr<br/>solid-pod-rs-nostr/src/resolver.rs:246
    R-->>A: the WebID only when the back-link names the same key, else None
    Note over R: parse_did_nostr (solid-pod-rs-nostr/src/resolver.rs:363) is the strict<br/>syntax gate. The SSRF check runs BEFORE every fetch, because a WebID<br/>is an attacker-supplied URL. See SP-06.9.
```

**What it shows:** the `solid-pod-rs-nostr` resolver in both directions. Only the did:nostr-to-WebID direction is mutual: it checks the DID document's `id`, takes the first HTTP(S) `alsoKnownAs` entry and accepts it only when that WebID's profile names the same key back (`solid-pod-rs-nostr/src/resolver.rs:231-251`). The WebID-to-did:nostr direction returns whatever key the profile declares.

**Why it is this way:** an `alsoKnownAs` entry is a claim made by the DID document. Returning it unchecked would let a hostile pod point at a victim's WebID (`solid-pod-rs-nostr/src/resolver.rs:231-238`).

**Tension:** the server does not call this resolver. Its cross-identity path (SP-05.22) uses the core crate's `interop::did_nostr::DidNostrResolver` under `SsrfPolicy::from_env` (`solid-pod-rs-server/src/main.rs:606`). This one, by default, uses the fixed free-function check `security::resolve_and_check` (`solid-pod-rs-nostr/src/resolver.rs:59`). Two did:nostr resolvers therefore exist, each with its own SSRF tier.

## SP-05.14 did:key — multicodec and self-signed JWT

```mermaid
flowchart LR
    ENC["did::encode / did::decode<br/>solid-pod-rs-didkey/src/did.rs:18"]
    PFX["DID_KEY_PREFIX<br/>solid-pod-rs-didkey/src/did.rs:15"]
    CODEC["multicodec: Ed25519 0xed, secp256k1 0xe7, P-256 0x1200<br/>solid-pod-rs-didkey/src/pubkey.rs:18"]
    ENUM["DidKeyPubkey<br/>solid-pod-rs-didkey/src/pubkey.rs:34"]
    ALG["jws_alg per curve<br/>solid-pod-rs-didkey/src/pubkey.rs:67"]
    FROM["from_multicodec_bytes<br/>solid-pod-rs-didkey/src/pubkey.rs:98"]
    JWT["verify_self_signed_jwt<br/>solid-pod-rs-didkey/src/jwt.rs:68"]
    RK["resolve_key from the header kid or jwk<br/>solid-pod-rs-didkey/src/jwt.rs:170"]
    VS["verify_signature<br/>solid-pod-rs-didkey/src/jwt.rs:257"]
    VER["DidKeyVerifier, DEFAULT_SKEW_SECONDS 60<br/>solid-pod-rs-didkey/src/verifier.rs:15"]

    PFX --> ENC --> CODEC --> ENUM --> ALG
    ENUM --> FROM
    JWT --> RK --> VS
    VER --> JWT

    N["htu_matches (solid-pod-rs-didkey/src/jwt.rs:138, shared auth/htu.rs:21) binds the proof<br/>to the request URL per RFC 9449; htm is exact (solid-pod-rs-didkey/src/jwt.rs:132)."]
    JWT -.-> N
```

**Tension:** `verify_self_signed_jwt` refuses an `alg` that does not match the key's curve before verifying the signature (`solid-pod-rs-didkey/src/jwt.rs:110-118`), and bounds `iat` on both sides (`solid-pod-rs-didkey/src/jwt.rs:144`). It records no `jti` and has no replay store, though, so the same proof is reusable for the same method and URL within the skew window. Nothing in the server registers `DidKeyVerifier`; it is a library surface.

## SP-05.15 The self-signed / CID verifier registry

```mermaid
classDiagram
    class SelfSignedVerifier {
        <<trait>>
        solid-pod-rs/src/auth/self_signed.rs:104
    }
    class CidVerifier {
        +with(verifier)  solid-pod-rs/src/auth/self_signed.rs:137
        +registered()  solid-pod-rs/src/auth/self_signed.rs:153
    }
    class Nip98Verifier {
        solid-pod-rs/src/auth/nip98.rs:431
    }
    class LwsCidVerifier {
        +with_skew  solid-pod-rs/src/auth/lws_cid.rs:139
    }
    class ProofEnvelope {
        solid-pod-rs/src/auth/self_signed.rs:31
    }
    class VerifiedSubject {
        solid-pod-rs/src/auth/self_signed.rs:62
    }
    SelfSignedVerifier <|.. CidVerifier
    SelfSignedVerifier <|.. Nip98Verifier
    SelfSignedVerifier <|.. LwsCidVerifier
    SelfSignedVerifier ..> ProofEnvelope
    SelfSignedVerifier ..> VerifiedSubject
    note for LwsCidVerifier "validate_alg_jwk_match (solid-pod-rs/src/auth/lws_cid.rs:458) refuses an alg\nthat does not match the JWK's key type — the alg-confusion guard. Per-curve\nverifiers: ES256K (:498), ES256 (:518), EdDSA (:538). The iat window check is at :338."
```

**Drift:** at the previous stamp `validate_time_bounds` joined its two `iat` conditions with `&&`, so no `iat` was ever rejected and a JWT without `exp` had no time bound. Commit `7c3c4f4` (released in 0.5.0-alpha.23) made it `||` (`solid-pod-rs/src/auth/lws_cid.rs:338`), as did:key already had (`solid-pod-rs-didkey/src/jwt.rs:144`); with `exp`, the expiry and the one-hour lifetime cap still apply (`solid-pod-rs/src/auth/lws_cid.rs:345-358`).

**Open:** the registry has no in-tree production consumer. `CidVerifier` is re-exported (`solid-pod-rs/src/lib.rs:216`), but no WAC issuer condition or server path builds one, and `lws-cid` is not a server feature. The verifier for NIP-98 here passes `body = None` and claims no replay slot (`solid-pod-rs/src/auth/nip98.rs:458`). Each defect above is latent until a consumer wires the registry in.

## SP-05.16 The bundled IdP — authorisation-code flow with PKCE and DPoP

```mermaid
sequenceDiagram
    autonumber
    participant U as User agent
    participant P as Provider<br/>solid-pod-rs-idp/src/provider.rs:85
    participant CS as ClientStore::find<br/>solid-pod-rs-idp/src/registration.rs:213
    participant SS as SessionStore<br/>solid-pod-rs-idp/src/session.rs:95
    participant T as issue_access_token<br/>solid-pod-rs-idp/src/tokens.rs:88
    participant J as Jwks<br/>solid-pod-rs-idp/src/jwks.rs:192

    U->>P: authorize(AuthorizeRequest)<br/>solid-pod-rs-idp/src/provider.rs:177
    P->>CS: resolve the client, response_type code, registered redirect_uri
    P->>P: PKCE S256 challenge required for every client<br/>solid-pod-rs-idp/src/provider.rs:208
    alt no session account
        P-->>U: AuthorizeResponse NeedsLogin<br/>solid-pod-rs-idp/src/provider.rs:450
    else session account present
        P->>SS: issue_code with the PKCE challenge<br/>solid-pod-rs-idp/src/session.rs:158
        P-->>U: AuthorizeResponse Redirect with code and iss
    end
    U->>P: token(TokenRequest)<br/>solid-pod-rs-idp/src/provider.rs:251
    P->>P: verify_dpop_proof_unrecorded for POST issuer/idp/token, jti NOT yet spent<br/>solid-pod-rs-idp/src/provider.rs:272
    P->>SS: take_code — removed on read, then TTL-checked<br/>solid-pod-rs-idp/src/session.rs:185
    P->>P: client_id and redirect_uri must match the code, then pkce_s256<br/>solid-pod-rs-idp/src/provider.rs:288 and :303
    P->>P: every grant check passed: PendingDpopProof.record spends the jti, a replay or full cache issues nothing<br/>solid-pod-rs-idp/src/provider.rs:323
    P->>J: active_key, ES256<br/>solid-pod-rs-idp/src/jwks.rs:230
    P->>T: mint the access token bound to the proof key
    T-->>P: AccessToken with a cnf jkt claim<br/>solid-pod-rs-idp/src/tokens.rs:56
    P-->>U: TokenResponse, token_type DPoP<br/>solid-pod-rs-idp/src/provider.rs:488
    U->>P: userinfo, re-verified through the core verify_access_token<br/>solid-pod-rs-idp/src/provider.rs:358
    Note over T: ath_hash (solid-pod-rs-idp/src/tokens.rs:126) computes the value a DPoP<br/>proof must echo — the other half of the binding verified in SP-05.7.
```

**What it shows:** `Provider` as a library. The DPoP proof at `/token` is verified first but its `jti` is spent only after the code, client, redirect URI and PKCE checks pass (`solid-pod-rs-idp/src/provider.rs:266-279`, `:317-327`), so an unauthenticated client cannot fill the replay cache with self-minted proofs; a replayed proof leaves the code consumed. `with_dpop_replay_cache` raises a short cache lifetime to the skew floor (`solid-pod-rs-idp/src/provider.rs:124-133`).

**Open:** no in-tree router serves `authorize`, `token` or `userinfo`. The axum binder routes discovery, JWKS, registration, credentials and account deletion only (SP-05.17), so a consumer must wire these three methods itself.

## SP-05.17 IdP key management and discovery

```mermaid
flowchart TD
    GEN["SigningKey::generate_es256<br/>solid-pod-rs-idp/src/jwks.rs:89"]
    PEM["SigningKey::from_pem<br/>solid-pod-rs-idp/src/jwks.rs:137"]
    ROT["Jwks::rotate<br/>solid-pod-rs-idp/src/jwks.rs:236"]
    PRUNE["prune_expired against the retention window<br/>solid-pod-rs-idp/src/jwks.rs:253"]
    PUB["public_document — the JWKS endpoint body<br/>solid-pod-rs-idp/src/jwks.rs:264"]
    DISC["build_discovery<br/>solid-pod-rs-idp/src/discovery.rs:72"]
    ROUTER["axum router — discovery, jwks, registration,<br/>credentials, password change, account delete<br/>solid-pod-rs-idp/src/axum_binder.rs:92"]

    GEN --> ROT --> PRUNE --> PUB --> ROUTER
    PEM --> ROT
    DISC --> ROUTER

    N["with_retention (solid-pod-rs-idp/src/jwks.rs:224) keeps a rotated key<br/>publishable long enough for tokens signed under it to expire — pruning it<br/>immediately would invalidate live tokens."]
    PRUNE -.-> N
    N2["The axum binder is behind the default-off axum-binder feature (SP-01.9), so a<br/>consumer on a different framework wires Provider into its own router instead."]
    ROUTER -.-> N2
```

**Drift:** `build_discovery` advertises endpoints and grants that nothing in the crate serves. It lists `/idp/auth`, `/idp/token`, `/idp/me`, introspection, revocation and end-session endpoints, plus the `refresh_token` and `client_credentials` grants (`solid-pod-rs-idp/src/discovery.rs:82-103`). `Provider::token` accepts only `authorization_code` (`solid-pod-rs-idp/src/provider.rs:252`), and the axum router serves five routes (`solid-pod-rs-idp/src/axum_binder.rs:92-102`).

**Open:** nothing in-tree calls `Jwks::rotate` or `Jwks::prune_expired`; rotation cadence and pruning are the consumer's job. Retired keys stay published for a one-week default retention (`solid-pod-rs-idp/src/jwks.rs:218`).

## SP-05.18 IdP credential surfaces

```mermaid
flowchart LR
    PWD["login — rate limit, then Argon2id verify via UserStore<br/>solid-pod-rs-idp/src/credentials.rs:104"]
    MINLEN["MIN_PASSWORD_LENGTH 8, checked by password change, not by login<br/>solid-pod-rs-idp/src/credentials.rs:31"]
    RL["RATE_LIMIT_ROUTE idp_credentials<br/>solid-pod-rs-idp/src/credentials.rs:36"]
    PK["PasskeyBackend trait plus WebauthnPasskey<br/>solid-pod-rs-idp/src/passkey.rs:123"]
    TODO["PasskeyTodo — the null backend<br/>solid-pod-rs-idp/src/passkey.rs:157"]
    SCH["SchnorrSso trait plus Nip07SchnorrSso<br/>solid-pod-rs-idp/src/schnorr.rs:123"]
    STODO["SchnorrTodo — the null backend<br/>solid-pod-rs-idp/src/schnorr.rs:146"]
    DIG["canonical_digest(token, user_id, pubkey)<br/>solid-pod-rs-idp/src/schnorr.rs:205"]
    US["UserStore trait plus InMemoryUserStore<br/>solid-pod-rs-idp/src/user_store.rs:70"]
    INV["Invite mint_token<br/>solid-pod-rs-idp/src/invites.rs:98"]
    DEL["delete_account behind CONFIRMATION_PHRASE<br/>solid-pod-rs-idp/src/account_delete.rs:55"]

    MINLEN -.-> PWC["validate_password_length callers: change_password only<br/>solid-pod-rs-idp/src/password_change.rs:101"]
    PWD --> RL
    PK --> TODO
    SCH --> STODO
    SCH --> DIG
    US --> PWD
    US --> INV
    US --> DEL

    N["PasskeyTodo and SchnorrTodo are null backends that return Unimplemented. Their<br/>modules compile only with the passkey and schnorr-sso features (SP-01.9),<br/>and no in-tree router mounts a passkey or Schnorr login route."]
    TODO -.-> N
    N2["delete_account requires the literal phrase DELETE MY ACCOUNT<br/>solid-pod-rs-idp/src/account_delete.rs:14"]
    DEL -.-> N2
```

**Tension:** the axum binder calls `login` with `dpop_jkt = None` (`solid-pod-rs-idp/src/axum_binder.rs:158`), so a password login through it always returns a `Bearer` token, not a DPoP-bound one (`solid-pod-rs-idp/src/credentials.rs:170-174`). An unknown email returns before any Argon2 work (`solid-pod-rs-idp/src/credentials.rs:141-143`), so response time can distinguish an unknown account from a wrong password. The per-IP rate limit, which runs first, bounds the probing. The passkey and Schnorr modules are declared under `#[cfg(feature = ...)]` in the crate root (`solid-pod-rs-idp/src/lib.rs:78-82`), so without those features neither the real backends nor the null ones exist.

## SP-05.19 Pod key provisioning — deliberately not an HTTP route

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator or library caller
    participant PV as provision_pod_keys<br/>solid-pod-rs-idp/src/key_provisioning.rs:322
    participant B32 as bech32_encode<br/>solid-pod-rs-idp/src/key_provisioning.rs:161
    participant ACL as build_owner_only_acl<br/>solid-pod-rs-idp/src/key_provisioning.rs:186
    participant S as pod Storage

    OP->>PV: provision keys for a pod
    PV->>PV: Schnorr keypair from the plan seed, else Generate::generate<br/>solid-pod-rs-idp/src/key_provisioning.rs:328-330
    PV->>B32: encode the secret key as an nsec
    PV->>S: write the private key document<br/>solid-pod-rs-idp/src/key_provisioning.rs:44
    PV->>ACL: build an owner-only ACL for it
    PV->>S: write the sidecar<br/>solid-pod-rs-idp/src/key_provisioning.rs:47
    PV->>PV: patch_webid_with_nostr_pubkey<br/>solid-pod-rs-idp/src/key_provisioning.rs:253
    PV->>S: update the profile card<br/>solid-pod-rs-idp/src/key_provisioning.rs:51
    PV-->>OP: KeyProvisioningOutcome<br/>solid-pod-rs-idp/src/key_provisioning.rs:67
    Note over PV: INVARIANT: no HTTP route mints keys. Returning a freshly generated nsec over<br/>HTTP is an owner-signoff decision, so this stays a library surface behind the<br/>default-off provision-keys feature — see SP-01.8.
```

**Drift:** the IdP manifest still says the provisioner's "function bodies are `todo!()`" (`solid-pod-rs-idp/Cargo.toml:84`). The bodies are implemented (`solid-pod-rs-idp/src/key_provisioning.rs:322-390`), and the crate root says so (`solid-pod-rs-idp/src/lib.rs:87-89`). The server only forwards the feature (`solid-pod-rs-server/Cargo.toml:154`) and calls no provisioner, so the invariant holds.

## SP-05.21 Password change — the one credential-MUTATION path

```mermaid
sequenceDiagram
    autonumber
    participant C as authenticated user
    participant P as change_password<br/>solid-pod-rs-idp/src/password_change.rs:75
    participant L as RateLimiter<br/>solid-pod-rs/src/security/rate_limit.rs:143
    participant U as UserStore<br/>solid-pod-rs-idp/src/user_store.rs:70
    participant A as Argon2

    C->>P: PasswordChangeRequest — current plus new<br/>solid-pod-rs-idp/src/password_change.rs:56
    P->>L: check RateLimitKey keyed by route and source IP<br/>solid-pod-rs-idp/src/password_change.rs:83
    alt Deny
        L-->>P: retry_after_secs
        P-->>C: PasswordChangeError::RateLimited<br/>solid-pod-rs-idp/src/password_change.rs:91
    end
    P->>P: both fields must be non-empty<br/>solid-pod-rs-idp/src/password_change.rs:95
    P->>P: validate_password_length against MIN_PASSWORD_LENGTH<br/>solid-pod-rs-idp/src/password_change.rs:101
    P->>U: find_by_id<br/>solid-pod-rs-idp/src/password_change.rs:108
    U-->>P: the user, or InvalidRequest 'user not found'<br/>solid-pod-rs-idp/src/password_change.rs:112
    P->>U: verify_password against the CURRENT password<br/>solid-pod-rs-idp/src/password_change.rs:116
    P->>A: hash the NEW password with a fresh SaltString<br/>solid-pod-rs-idp/src/password_change.rs:126
    P->>U: update_password<br/>solid-pod-rs-idp/src/password_change.rs:132
    P-->>C: PasswordChangeResponse<br/>solid-pod-rs-idp/src/password_change.rs:63

    Note over P: INVARIANT: the rate-limit gate runs FIRST, before any validation, lookup or<br/>hash. Argon2 verification is deliberately expensive, so checking credentials<br/>before rate-limiting would turn this endpoint into a CPU-amplification oracle.<br/>Its own route key keeps that budget separate from login<br/>(solid-pod-rs-idp/src/password_change.rs:24 vs credentials.rs:36).
    Note over U: The current password is re-verified even though the caller is already<br/>authenticated — a stolen session must not be enough to change the password.
    Note over P: Reached only through the axum binder's PUT /idp/credentials<br/>(solid-pod-rs-idp/src/axum_binder.rs:99). The native server's POST /account/password/change<br/>is a separate 501 stub that never calls this function (solid-pod-rs-server/src/lib.rs:4215).
```

**Drift:** this panel previously said the server's `POST /account/password/change` (SP-02.9) runs this function. At `9b6143c` that route is bound to `handle_password_change` (`solid-pod-rs-server/src/lib.rs:6663`), which declares its own `{token, new_password}` body and returns `501 Not Implemented` (`solid-pod-rs-server/src/lib.rs:4205-4220`). `change_password` is reachable only through the default-off axum binder.

## SP-05.22 Cross-identity — a did:nostr caller presenting as its WebID too

```mermaid
sequenceDiagram
    autonumber
    participant G as enforce_write_ctx / enforce_read_inner<br/>solid-pod-rs-server/src/lib.rs:1443
    participant LI as linked_identities<br/>solid-pod-rs-server/src/cross_identity.rs:114
    participant R as PodCrossIdentity::linked_web_id<br/>solid-pod-rs-server/src/cross_identity.rs:92
    participant L as local profile card<br/>solid-pod-rs-server/src/cross_identity.rs:77
    participant D as remote DidNostrResolver (feature did-nostr)<br/>solid-pod-rs-server/src/cross_identity.rs:100
    participant GI as grant_for_identities<br/>solid-pod-rs-server/src/lib.rs:1524

    G->>LI: agent_uri from the verified NIP-98 pubkey
    LI->>R: pubkey as 64 lowercase hex, else no link
    R->>L: read /profile/card, compare the owner's nostr:pubkey
    L-->>R: WebID card#me when the owner key matches
    opt no local link, operator configured origins
        R->>D: resolve each origin, alsoKnownAs plus back-link
        D-->>R: WebID or nothing
    end
    R-->>LI: Some(webid) only for a bidirectionally verified link
    LI-->>G: linked WebIDs, never the agent itself, http or https only
    G->>GI: primary first, then each linked identity
    Note over GI: The ACL is evaluated once per identity, so acl:agent naming either the<br/>did:nostr or the WebID matches (solid-pod-rs-server/src/lib.rs:1524).
```

**What it shows:** after NIP-98 succeeds, the server asks a resolver whether the pubkey is bound to a WebID and, if so, the caller presents as both.

**Why it is this way:** JSS replaces the did:nostr agent with the WebID; keeping both is a deliberate superset (`solid-pod-rs-server/src/cross_identity.rs:11`), and a one-way link is never accepted (`solid-pod-rs-server/src/cross_identity.rs:7`).

**Invariant:** `linked_web_id` returns a WebID only when the link is bidirectional, either through the pod's own profile card or through a remote origin with a back-link check (`solid-pod-rs-server/src/cross_identity.rs:92`).

## SP-05.23 Dynamic client registration — opaque ids and Client Identifier Documents

```mermaid
sequenceDiagram
    autonumber
    participant App as Solid client app
    participant B as registration_handler, POST /idp/reg<br/>solid-pod-rs-idp/src/axum_binder.rs:115
    participant R as register_client<br/>solid-pod-rs-idp/src/registration.rs:374
    participant CS as ClientStore::find<br/>solid-pod-rs-idp/src/registration.rs:213
    participant F as fetch_client_document<br/>solid-pod-rs-idp/src/registration.rs:242

    App->>B: JSON RegistrationRequest, RFC 7591 metadata<br/>solid-pod-rs-idp/src/registration.rs:41
    B->>R: no caller identity is required to register
    alt client_id given as an http or https URL
        R->>CS: delegate to the Client Identifier Document path<br/>solid-pod-rs-idp/src/registration.rs:382
        CS->>F: not registered and no cache entry younger than five minutes<br/>solid-pod-rs-idp/src/registration.rs:230
        F->>F: resolve_and_check every address, pin the connection, no redirects<br/>solid-pod-rs-idp/src/registration.rs:286
        F->>F: a declared client_id must equal the fetched URL<br/>solid-pod-rs-idp/src/registration.rs:313
        F->>F: redirect_uris must be non-empty<br/>solid-pod-rs-idp/src/registration.rs:333
        F-->>CS: ClientDocument with no secret, cached for CLIENT_CACHE_TTL
        CS-->>R: document
    else opaque registration
        R->>R: redirect_uris required, else InvalidRequest<br/>solid-pod-rs-idp/src/registration.rs:393
        R->>R: mint client_ base36 time _ eight random base36<br/>solid-pod-rs-idp/src/registration.rs:403
        R->>R: auth method defaults to none, a secret only for any other method<br/>solid-pod-rs-idp/src/registration.rs:409
        R->>R: default grants, response type code, scope openid webid<br/>solid-pod-rs-idp/src/registration.rs:416
        R->>CS: insert into the in-memory registered map<br/>solid-pod-rs-idp/src/registration.rs:439
    end
    R-->>B: ClientDocument, or RegError
    B-->>App: 201 Created with the document, any error as 400<br/>solid-pod-rs-idp/src/axum_binder.rs:121-122
    Note over CS: DEBT: both maps are process memory with no bound or expiry sweep<br/>(solid-pod-rs-idp/src/registration.rs:160, :162), and the open POST adds to one,<br/>so registrations are lost on restart and grow with every caller.
    Note over F: OPEN: a document that declares no client_id passes the equality check,<br/>which runs only when the field is present (solid-pod-rs-idp/src/registration.rs:313).
```

- **What it shows:** the IdP's registration step, the first leg of the flow SP-05.16 continues. A URL `client_id` is resolved as a Solid-OIDC Client Identifier Document through the SSRF-pinned fetch. Anything else gets a minted opaque id.
- **Why it is this way:** the module mirrors JSS's `idFactory` and `fetchClientDocument` (`solid-pod-rs-idp/src/registration.rs:3-12`). The route exists only in the default-off axum binder (SP-05.17), so a consumer that wires `Provider` into another framework decides who may register.
