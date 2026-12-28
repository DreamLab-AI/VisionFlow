---
id: SP-05
title: Identity — NIP-98, replay, did:nostr, did:key, WebID, Solid-OIDC and the IdP
area: solid-pod-rs
aliases:
  SP-05.5: SP-05.4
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
---

**28 Dec 2026 · [solid-pod-rs](https://github.com/DreamLab-AI/solid-pod-rs/compare/a28a74832dd0a6e47a531e34e4adc46a3946dfd3...09c9c47ad910)** replay accounting separates keys, addresses and networks. A full replay store is counted and logged.

[Identity provider, credentials, key provisioning and client registration](18-identity-provider.md)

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

## SP-05.4 Replay admission and storage tiers

```mermaid
flowchart TB
    Verify["Check URL, method, signature and time once per request"] --> ID{"Canonical event ID still live?"}
    ID -->|yes| Replay["Reject replay before accounting · never refresh expiry"]
    ID -->|no| Policy{"Which implementation owns admission?"}
    Policy -->|partitioned guard| Key["Bound entries per signing key"]
    Key --> Address["Address · IPv4 or IPv6 /64"]
    Address --> Network["Network · IPv4 /24 or IPv6 /48"]
    Network --> Room{"Capacity available?"}
    Policy -->|single cache| Cache["Atomic check_and_record under mutex<br/>auth/replay.rs:265-282"]
    Cache --> Expire["Reuse expired entry or reclaim expired slots at capacity<br/>auth/replay.rs:287-296"]
    Expire --> Room
    Room -->|no| Full["Refuse new ID · no live eviction"]
    Room -->|yes| Record["Retain through the freshness window"]
    Cache -.-> Settings["Cache defaults · 10,000 entries and 122 seconds<br/>from_env floors TTL, with_config uses supplied value<br/>auth/replay.rs:86-98, :109, :157, :171"]
    Record -.-> Limit["Process-local state ends at restart<br/>Replicas need a shared implementation wired through ReplayStore<br/>auth/replay_store.rs:34, :56, :75, :113, :120"]
```

[Partition accounting and deployment assumptions](https://github.com/DreamLab-AI/solid-pod-rs/blob/09c9c47ad910806f5f7faeaa75ff5138d4928ce8/crates/solid-pod-rs/src/auth/replay_guard.rs#L19-L69)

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
