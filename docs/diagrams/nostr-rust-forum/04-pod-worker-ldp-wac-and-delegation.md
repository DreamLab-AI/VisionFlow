---
id: NF-04
title: pod-worker — Solid LDP surface, WAC evaluation, delegation, quota and payments
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
adrs: [ADR-2009, ADR-2007, ADR-2012, ADR-2045]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/acl.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/payments.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/pay_ledger.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/deposit_address.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/quota.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/patch.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/content_negotiation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/conditional.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/container.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/contexts.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/notifications.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/remote_storage.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/git.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/webid.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/did.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/export.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/zone_media.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/ticket.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/expiry.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/media_types.rs
  - ../nostr-rust-forum/docs/adr/ADR-2045-stratum-node-replaces-native-pod-tier.md
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/Cargo.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/tests/wac_proptests.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/cors.rs
  - ../nostr-rust-forum/docs/consumer-surface-map.md
  - ../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/keys.rs
  - ../nostr-rust-forum/Cargo.toml
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

## NF-04.1 Route surface

```mermaid
flowchart TB
    F["fetch nostr-bbs-pod-worker/src/lib.rs:717 - zone-media finaliser and ticket judgement wrap fetch_inner lib.rs:976"]
    OPT["Options preflight, before any D1 work lib.rs:984"]
    HEALTH["/health lib.rs:1010"]
    subgraph disc["Discovery documents"]
        WF["/.well-known/webfinger lib.rs:1045"]
        SOL["/.well-known/solid lib.rs:1078"]
        N05["/.well-known/nostr.json lib.rs:1089"]
        DID["/.well-known/did/nostr/{pk} lib.rs:1145"]
        WL["/.well-known/webledgers/webledgers.json lib.rs:1177"]
    end
    PODS["POST /.pods - authenticated provisioning alias lib.rs:1268"]
    QUOTA["POST /.quota - admin sets or clears one pod's storage limit lib.rs:1191"]
    ZONE["/pods/{pubkey}/media/zones/{zone}/{name} - zone media gate, see NF-04.12 lib.rs:1731-1761"]
    PAY["/pay/ routes - HTTP 402 Web Ledgers lib.rs:1347 lib.rs:1391"]
    GITG[".git forbidden lib.rs:1420, git requests not implemented lib.rs:1427"]
    LDP["/pods/{pubkey}/... LDP resource verbs<br/>parsed at lib.rs:101<br/>GET/HEAD lib.rs:1846 PUT lib.rs:2185 POST lib.rs:2326<br/>PATCH lib.rs:2580 DELETE lib.rs:2700"]
    PROV["/.provision lib.rs:262 and /.deprovision lib.rs:267"]

    F --> OPT --> HEALTH
    F --> disc
    F --> PODS & QUOTA & PAY & GITG & LDP & PROV
    LDP --> ZONE

    N1["CORS uses the canonical POD_CORS_HEADERS constant from core so the DPoP, Updates-Via, WAC and<br/>payment headers cannot drift per worker nostr-bbs-pod-worker/src/lib.rs:316, constant<br/>nostr-bbs-core/src/cors.rs:46"]
    N2["Every LDP response advertises resource-sidecar notification discovery via Updates-Via<br/>nostr-bbs-pod-worker/src/lib.rs:442"]
    N3["A 401 emits a JSS-compatible Solid challenge - WWW-Authenticate with DPoP and Bearer realms<br/>nostr-bbs-pod-worker/src/lib.rs:549"]
```

## NF-04.2 A resource request, end to end

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant W as pod-worker fetch_inner<br/>nostr-bbs-pod-worker/src/lib.rs:976
    participant A as NIP-98 verify at arrival time<br/>nostr-bbs-pod-worker/src/auth.rs:17
    participant ACL as find_effective_acl<br/>nostr-bbs-pod-worker/src/acl.rs:327
    participant R2 as PODS bucket
    participant Q as quota

    C->>W: METHOD /pods/{pubkey}/{path}
    W->>W: parse owner + resource path lib.rs:101
    W->>W: git request guard, before any auth lib.rs:1420 lib.rs:1427
    W->>W: the owner key is folded to lower-case hex, one spelling per pod lib.rs:1438
    W->>A: Authorization: Nostr <base64 event>, clock checked against arrival, not body end lib.rs:1505-1510 auth.rs:25
    W->>W: a zone media path is decided by the zone gate instead of WAC, see NF-04.12 lib.rs:1737-1761
    W->>W: an .acl path leaves here for handle_acl_request lib.rs:1767
    W->>W: required_mode = coerce_required_mode_for_acl lib.rs:1804
    W->>ACL: resolve the effective ACL lib.rs:1805
    ACL->>R2: sidecar walk, most specific first acl.rs:337
    ACL->>ACL: KV miss-fallback only acl.rs:372
    W->>W: evaluate_access against the resolved doc acl.rs:90
    alt GET or HEAD
        W->>W: content negotiation lib.rs:1987, preconditions lib.rs:2007
    else PUT
        W->>Q: atomic check_and_reserve_d1 lib.rs:2281
        W->>W: notify_change subscribers lib.rs:2312
    else POST or PATCH
        W->>Q: reservation_account then check_and_reserve_with_limit_d1 lib.rs:2381 lib.rs:2387
    end
    W-->>C: response with the WAC allow header

    Note over W: The quota reservation is ATOMIC in D1 - reserve-then-write, so a concurrent PUT cannot both pass a stale check nostr-bbs-pod-worker/src/quota.rs:160
    Note over W: Teardown releases the owner's quota best-effort - a stale quota row must not fail the deprovision nostr-bbs-pod-worker/src/lib.rs:1706
    Note over A: Replay protection shares the auth-worker's D1 through REPLAY_DB nostr-bbs-pod-worker/wrangler.toml:25 - see NF-02.5 and NF-08.4
```

**Invariant:** a resource whose stored `Content-Type` is an active document type (HTML, XHTML, SVG or any `+xml` type, compared case-insensitively and without parameters) is served with `Content-Security-Policy: default-src 'none'; sandbox`, so stored markup cannot run script on the pod origin (`../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:345`, `../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:358`); the earlier rule matched `text/html` only.

A NIP-98 token that fails verification is still treated as anonymous, but the 401 body now carries a `reason` naming the failure class (for example URL mismatch or payload hash mismatch) with token and URLs stripped (`../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:282`, `../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:530`, `../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:1819`).

## NF-04.3 The sidecar escalation guard — ADR-2009

```mermaid
flowchart TB
    REQ["incoming method + path"]
    BASE["base = method_to_mode(method)<br/>nostr-bbs-pod-worker/src/acl.rs:120"]
    COERCE["coerce_required_mode_for_acl<br/>nostr-bbs-pod-worker/src/acl.rs:119"]
    SHARED["delegates to the SHARED upstream policy effective_acl_target<br/>re-exported nostr-bbs-pod-worker/src/acl.rs:37"]
    CTRL["a .acl or .meta path collapses to AccessMode::Control<br/>nostr-bbs-pod-worker/src/acl.rs:122-123"]
    NORM["a normal path keeps its method-derived mode"]

    REQ --> BASE --> COERCE --> SHARED
    SHARED --> CTRL
    SHARED --> NORM

    N1["INVARIANT ADR-2009: a sidecar governs another resource's AUTHORISATION GRAPH, so WAC section 4.3.5<br/>requires acl:Control for ANY access - read AND write alike nostr-bbs-pod-worker/src/acl.rs:107-108"]
    N2["This closes BOTH holes at once: the write escalation - a mere acl:Write holder seizing acl:Control by<br/>overwriting a sidecar - and the read-side disclosure P2-1, an acl:Read holder reading the graph<br/>nostr-bbs-pod-worker/src/acl.rs:114-116"]
    N3["The kit no longer re-derives the rule; it delegates to the shared upstream policy, so the forum and<br/>the pod server cannot drift on what counts as a sidecar nostr-bbs-pod-worker/src/acl.rs:109-111.<br/>EXTERNAL: the policy lives in solid-pod-rs - see the solid-pod-rs area (SP-*)"]
    N4["Never widen this. Widening reopens both holes - BASELINE-architecture invariant 4."]
    N5["Two call paths share the MODE, not the TARGET: a path ending .acl is dispatched to handle_acl_request<br/>nostr-bbs-pod-worker/src/lib.rs:125 nostr-bbs-pod-worker/src/lib.rs:1767, which checks Control on the PROTECTED resource<br/>nostr-bbs-pod-worker/src/lib.rs:3012-3014; a .meta sidecar stays on the standard path, where coerce keeps only the mode<br/>acl.rs:123 and the ACL is resolved and evaluated for the .meta path itself nostr-bbs-pod-worker/src/lib.rs:1805-1811"]
    N6["RESOLVED duplicate predicate: acl.rs no longer has its own path_is_acl - coerce delegates sidecar detection to effective_acl_target<br/>nostr-bbs-pod-worker/src/acl.rs:119-123 and so does the .acl handler nostr-bbs-pod-worker/src/lib.rs:3012-3013. The one local predicate left is<br/>is_acl_path nostr-bbs-pod-worker/src/lib.rs:125, used only for routing nostr-bbs-pod-worker/src/lib.rs:434 nostr-bbs-pod-worker/src/lib.rs:1767"]
    N7["PARTLY RESOLVED visibility nit: parse_acl_with_cap is pub nostr-bbs-pod-worker/src/acl.rs:147 and serves the ACL PUT handler<br/>nostr-bbs-pod-worker/src/lib.rs:3187; parse_acl_text_with_cap is now cfg(test) nostr-bbs-pod-worker/src/acl.rs:180-181, yet the module doc<br/>still lists it as a kit extension nostr-bbs-pod-worker/src/acl.rs:12-13 - a doc-only remainder"]
```

**Open:** a `.meta` sidecar needs `acl:Control`, but on the standard path that Control is resolved for the `.meta` path itself (its own `.meta.acl` sidecar, then inherited container rules), not for the protected resource (`../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:1804-1811`, `../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/acl.rs:123`, `../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/acl.rs:241`). The `.acl` handler instead checks Control on the protected resource (`../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:3012-3014`). Where a resource has its own `.acl`, the two answers can differ. No test here establishes whether that matters in practice.

**Drift:** the handler comment says deriving the target there "covers `.meta` sidecars identically" (`../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:3010-3011`), but only paths ending `.acl` reach that handler (`../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs:125-126`).

## NF-04.4 ACL resolution order — R2 authoritative, KV fallback only

```mermaid
flowchart TB
    START["find_effective_acl<br/>nostr-bbs-pod-worker/src/acl.rs:327"]
    SEQ["acl_probe_sequence - ordered, most specific first<br/>nostr-bbs-pod-worker/src/acl.rs:221"]
    OWN["1 the resource's OWN flat sidecar {path}.acl, inherited = false<br/>nostr-bbs-pod-worker/src/acl.rs:231"]
    CONT["2 each enclosing container sidecar {dir}/.acl, inherited = true<br/>nostr-bbs-pod-worker/src/acl.rs:250"]
    LEG["2b legacy flat ancestor form {dir}.acl, also inherited<br/>nostr-bbs-pod-worker/src/acl.rs:258"]
    HIT["first parseable R2 hit WINS acl.rs:337 acl.rs:399"]
    KV["3 KV acl:{owner_pubkey} - reached ONLY when the R2 walk resolved nothing<br/>nostr-bbs-pod-worker/src/acl.rs:372, parser acl.rs:413"]
    NONE["None - deny"]

    START --> SEQ --> OWN --> CONT --> LEG --> HIT
    HIT -.->|"no hit anywhere"| KV --> NONE

    N1["INVARIANT: KV can NEVER shadow a more-specific R2 sidecar, so it can never mask a delegation grant<br/>nostr-bbs-pod-worker/src/acl.rs:294-314. This is the R11 / O3 fix; live behaviour is not re-checked here."]
    N2["The inherited flag matters: for an ANCESTOR container only acl:default rules may apply per WAC 4.2,<br/>which the upstream evaluator gates on AclDocument::inherited<br/>nostr-bbs-pod-worker/src/acl.rs:202-205; the resource's own sidecar is non-inherited so its<br/>acl:accessTo applies directly acl.rs:207-208"]
    N3["Kit-specific hardening on top of upstream: a stricter 64 KiB ACL document cap<br/>nostr-bbs-pod-worker/src/acl.rs:127, parser at acl.rs:147"]
    N4["resolve_effective_acl acl.rs:434 exists so the ordering is unit-testable WITHOUT the worker R2/KV<br/>runtime types - the ordering rule is provable in a native test"]
```

## NF-04.5 Container delegation — the owner is never coerced out

```mermaid
sequenceDiagram
    autonumber
    participant O as Pod owner
    participant W as pod-worker
    participant B as build_delegation_acl<br/>nostr-bbs-pod-worker/src/acl.rs:474
    participant R2 as container sidecar

    O->>W: PUT a body carrying @delegation to {container}/.acl nostr-bbs-pod-worker/src/lib.rs:3133
    W->>W: writing a sidecar needs acl:Control on the container, so only a Control holder gets here nostr-bbs-pod-worker/src/lib.rs:3085-3089, see NF-04.3
    W->>B: owner_did, agent_did, container_path, modes nostr-bbs-pod-worker/src/lib.rs:3179
    B->>B: normalise the container path, keeping a trailing slash so acl:accessTo names the container acl.rs:483
    B->>B: emit owner Control plus agent modes MINUS Control acl.rs:466
    B->>B: modes are deduped into canonical Read, Write, Append, Control order acl.rs:495
    B-->>W: AclDocument AST
    W->>R2: serialise to the canonical wire shape
    W->>W: preserves_owner_control, also applied to a raw JSON-LD replacement nostr-bbs-pod-worker/src/lib.rs:3197 acl.rs:166

    Note over B: INVARIANT: the delegate never gets Control, so it can neither re-delegate nor seize the container nostr-bbs-pod-worker/src/acl.rs:466-468
    Note over B: DIDs are written verbatim as did:nostr hex form - callers validate the shape upstream nostr-bbs-pod-worker/src/acl.rs:469-470
    Note over R2: The emitted doc round-trips cleanly through this crate's own parser - that round-trip is what makes the grant readable by the next request's walk-up
```

## NF-04.7 The LDP mechanics around each verb

```mermaid
classDiagram
    class ContentNegotiation {
        parse_accept : content_negotiation.rs:27
        negotiate : content_negotiation.rs:86
        is_rdf_type : content_negotiation.rs:146
        ensure_solid_context : content_negotiation.rs:157
        JSONLD TURTLE NTRIPLES HTML : content_negotiation.rs:7
    }
    class Conditional {
        check_preconditions ETag : conditional.rs:14
        parse_range_value : conditional.rs:52
    }
    class Container {
        is_container : container.rs:10
        list_container : container.rs:16
        resolve_slug : container.rs:114
    }
    class Patch {
        apply_patches : patch.rs:15
    }
    class Notifications {
        subscribe : notifications.rs:25
        unsubscribe : notifications.rs:53
        notify_change : notifications.rs:94
    }
    class Contexts {
        foaf solid acl did-v1 bundled inline : contexts.rs:15
        context_for_iri : contexts.rs:38
    }
    class Quota {
        INBOX_QUOTA 5 MiB : quota.rs:65
        reservation_account : quota.rs:70
        check_and_reserve_d1 : quota.rs:160
        get_quota_d1 : quota.rs:226
        set_quota_d1 : quota.rs:289
        legacy KV path : quota.rs:325
    }

    note for Contexts "JSON-LD contexts are compiled INTO the worker<br/>with include_str! rather than fetched - a Worker<br/>cannot depend on an outbound context fetch at<br/>request time contexts.rs:15"
    note for Quota "Two quota backends coexist - the D1 path is<br/>authoritative and atomic quota.rs:160 while a<br/>legacy KV path survives quota.rs:325, the same<br/>R2-authoritative / KV-legacy shape as the ACL resolver"
    note for Patch "apply_patches is the PATCH verb's whole<br/>surface patch.rs:15, reached from lib.rs:2607"
```

## NF-04.8 Discovery, identity and the git boundary

> **Superseded** by ET-13.4 at 6ca6ce7 (frozen at 9b551c1d4419).

```mermaid
flowchart LR
    WFR["webfinger_response remote_storage.rs:14<br/>parse_webfinger_resource remote_storage.rs:47"]
    SOLD["solid_discovery remote_storage.rs:67"]
    NJ["nostr_json - the pod-resident NIP-05 doc remote_storage.rs:91"]
    WID["webid re-export of solid_pod_rs::webid, now with the JSON-LD card generator and validator nostr-bbs-pod-worker/src/webid.rs:17-19<br/>a pod whose RECORDED layout is JSON-LD serves profile/card.jsonld, a legacy pod keeps the generated profile/card<br/>nostr-bbs-pod-worker/src/lib.rs:1869-1879 nostr-bbs-pod-worker/src/lib.rs:1907-1911"]
    DIDM["did re-export - render_did_document_tier3, verify_webid_tag<br/>nostr-bbs-pod-worker/src/did.rs:11<br/>renders from the hex identifier only, so documents carry the fe70102 Multikey did.rs:7"]
    GITG["is_git_request git.rs:44 | is_dot_git_path git.rs:53<br/>git_dir_forbidden git.rs:58 | git_not_implemented git.rs:76"]

    N1["INVARIANT: .git paths are FORBIDDEN, not merely unimplemented - the two outcomes are distinct<br/>responses nostr-bbs-pod-worker/src/git.rs:58 versus nostr-bbs-pod-worker/src/git.rs:76. The CF-Workers<br/>tier is non-git BY DESIGN."]
    N2["EXTERNAL: the forum client's git control panel talks to a native server's /_git/* REST API, never<br/>to this worker docs/consumer-surface-map.md:22 - see NF-30.2 and the solid-pod-rs area (SP-*)"]
    N4["DOC-DRIFT ADR-2045 (proposed, partial): the native pod tier is removed and private member storage moves to a<br/>Stratum node that offers no git ADR-2045-stratum-node-replaces-native-pod-tier.md:33 ADR-2045-stratum-node-replaces-native-pod-tier.md:59,<br/>yet the surface map still lists the git panel for native deployments docs/consumer-surface-map.md:22 and the git module<br/>still points at native/agentbox deployments nostr-bbs-pod-worker/src/git.rs:8. This R2 worker stays the open public-media tier"]
    N3["This worker serves a pod-resident /.well-known/nostr.json nostr-bbs-pod-worker/src/lib.rs:1089, while<br/>the AUTH worker owns the central NIP-05 registry - see NF-02.2"]
```

## NF-04.9 HTTP 402 payments

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant W as pod-worker
    participant PAY as payments::handle_pay_route<br/>nostr-bbs-pod-worker/src/payments.rs:188
    participant D1 as payment schema
    participant CH as chain

    W->>W: PAY_ENABLED and PAY_COST_SATS from env nostr-bbs-pod-worker/wrangler.toml:38 wrangler.toml:39
    C->>W: request a paid resource
    W->>PAY: /pay/ route dispatch nostr-bbs-pod-worker/src/lib.rs:1391
    PAY->>D1: ensure_payment_schema over pay_ledger SCHEMA payments.rs:45 pay_ledger.rs:144
    PAY->>CH: deposit credits a TXO only via qualifying_output - it must pay the pod's<br/>deposit address, keyed with its chain pay_ledger.rs:580 pay_ledger.rs:634
    PAY->>PAY: .address derives the frozen deposit address deposit_address.rs:120 pay_ledger.rs:818
    PAY->>D1: recover_orphaned_jobs pay_ledger.rs:1289
    PAY-->>C: 402 with the Web Ledgers payment body

    Note over PAY: The discovery/config vocabulary is re-exported from solid_pod_rs::payments rather than reimplemented nostr-bbs-pod-worker/src/payments.rs:34 - EXTERNAL: see the solid-pod-rs area (SP-*)
    Note over W: The shipped template has PAY_ENABLED "false" nostr-bbs-pod-worker/wrangler.toml:38<br/>DRIFT: production sets it "true" - ADR-2012's 2026-10-02 amendment withdraws the<br/>dormant assumption ADR-2012-d1-ledger-becomes-a-chain-view.md:35-40
    Note over PAY: The orphaned-job recovery path exists because a chain confirmation can outlive a Worker invocation pay_ledger.rs:1289
```

## NF-04.10 The three wasm32-unreachable Phase-1 surfaces
> **Superseded** by NF-32.10 at de31aaa (frozen at 4a73a7a).

```mermaid
flowchart TB
    FEAT["solid-pod-rs-phase1 feature<br/>nostr-bbs-pod-worker/Cargo.toml:22"]
    F1["solid-pod-rs/provision-keys nostr-bbs-pod-worker/Cargo.toml:23"]
    F2["solid-pod-rs/nip05-endpoint nostr-bbs-pod-worker/Cargo.toml:24"]
    F3["solid-pod-rs/export-jsonld nostr-bbs-pod-worker/Cargo.toml:25"]
    EXPORT["export.rs is a bare re-export of solid_pod_rs::export<br/>nostr-bbs-pod-worker/src/export.rs:19"]
    STATE["Off by default: the workspace dep enables only the core feature<br/>nostr-rust-forum/Cargo.toml:188, pulled bare by the worker nostr-bbs-pod-worker/Cargo.toml:56<br/>the trio is opt-in only nostr-bbs-pod-worker/Cargo.toml:22"]

    FEAT --> F1 & F2 & F3
    FEAT -.-> EXPORT
    STATE --> FEAT

    N1["DIVERGENCE BASELINE-architecture: these three surfaces remain STRUCTURALLY unreachable from wasm32<br/>CF Workers. Legacy ADR-087 (portable cores) is deferred, so ADR-086's pod-federation fallback is<br/>degenerate - the pod returns the same data D1 already holds. Latent risk, not scheduled work<br/>docs/BASELINE-architecture.md:103-106"]
    N2["DIVERGENCE: the related WAC Turtle serializer bare-path IRI quirk (legacy ADR-088) has ZERO live<br/>impact because this worker writes JSON-LD ACLs and never round-trips Turtle docs/BASELINE-architecture.md:106-109 - see NF-04.4"]
    N3["The kit groups the three upstream features under ONE forum-facing alias so an operator flips a single<br/>switch rather than three docs/consumer-surface-map.md:52"]
    N4["Property tests cover the WAC document handling this whole topic rests on<br/>nostr-bbs-pod-worker/tests/wac_proptests.rs:1"]
    N5["Resolved parked stubs: the key_provisioning and nip05_endpoint shims are deleted, recorded at nostr-bbs-pod-worker/src/lib.rs:37-40;<br/>mod export is the one staging shim left nostr-bbs-pod-worker/src/lib.rs:41, gated nostr-bbs-pod-worker/src/export.rs:17.<br/>DRIFT: the feature comment still names the deleted stub modules nostr-bbs-pod-worker/Cargo.toml:20-21"]
```

**Tension (ADR-2012 vs Cargo.toml):** ADR-2012 decision 4 speaks of "the exact pin" at line 155 of the root manifest, bumped in lockstep with the host, while the workspace dependency is now a caret range, `0.5.0-alpha.27`, recorded as an owner decision to stop an exact pin forcing a core republish on every solid-pod-rs release (`../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md:76-80`, `../nostr-rust-forum/Cargo.toml:207-211`). The pod-worker now also enables the `did` feature on `nostr-bbs-core` (`../nostr-rust-forum/crates/nostr-bbs-pod-worker/Cargo.toml:32`).

**Open:** the floor moved from alpha.20 to alpha.24 at 77144b6, pulling upstream WAC and JSON-LD conformance fixes into the ACL reader this worker uses, and to alpha.27 at c086ab9 for the JSON-LD WebID card helpers (`../nostr-rust-forum/Cargo.toml:201-206`, `../nostr-rust-forum/Cargo.toml:211`). The alpha.24 PR's own differential (#85) reports 744 access decisions over the ACL documents the kit writes with no difference; that evidence is the PR's, not re-run here, and hand-edited ACLs in a live pod were outside it. The solid-pod-rs side is SP-* territory.

## NF-04.11 The journalled D1 ledger today, and the chain view ADR-2012 is moving to

```mermaid
flowchart TB
    subgraph live["LIVE at this revision - D1 is a journalled cache, credits carry evidence"]
        JOURNAL["pay_credits journal - every credit row names a chain + outpoint<br/>or the NIP-98 request id that released a job-hold, CHECK-enforced<br/>nostr-bbs-pod-worker/src/pay_ledger.rs:124"]
        SCHEMA["idempotent SCHEMA run at worker startup<br/>pay_ledger.rs:144 payments.rs:45"]
        DEP["deposit - a TXO is credited once, only via qualifying_output,<br/>keyed with its chain pay_ledger.rs:634 pay_ledger.rs:580"]
        APPLY["SQL_APPLY_CREDIT - the ONE statement that creates or raises a<br/>balance, reading account and amount from an unapplied journal row<br/>pay_ledger.rs:184"]
        DEB["debit - the surviving spend-side primitive<br/>pay_ledger.rs:450"]
        BAL["read_balance returns the cached D1 number<br/>pay_ledger.rs:428"]
        REC["recover_orphaned_jobs pay_ledger.rs:1289"]
        ADDR["derive_deposit_address frozen as live, ported to rust-bitcoin<br/>nostr-bbs-pod-worker/src/deposit_address.rs:120"]
    end
    SCHEMA --> JOURNAL
    DEP --> JOURNAL --> APPLY --> BAL
    DEB --> BAL
    REC -.-> JOURNAL

    PROP["STILL PROPOSED - the full view: decision_status proposed,<br/>implementation_status partial<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:5-6"]
    P1["D1 demoted to a height-stamped derived view folded from sidestr UTXOs,<br/>staleness bound an error - not yet built<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:48-52"]
    P2["DONE in the amendment: credit_atomic and D1PaymentStore (with its<br/>write_ledger) are REMOVED - every credit is a journalled row<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:61-68"]
    P3["solid-pod-rs moves in lockstep with the host, closing the pin<br/>skew as a P1 exit criterion - pending<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:76-80"]

    BAL -.->|"proposed successor"| PROP
    PROP --> P1 & P2 & P3

    N1["INVARIANT ADR-2012 D6 (structural): tests/pay_credit_guard.rs scans every workspace source<br/>that can reach the shared D1 and fails unless the only balance-raising statement is<br/>SQL_APPLY_CREDIT - no statement sets or adds balance_sats from a bound parameter<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:109-117"]
    N2["DRIFT the amendment withdraws: the routes were triaged as dormant, but production sets<br/>PAY_ENABLED true - the three evidence-free value paths named in the amendment are the<br/>defect this journal closes ADR-2012-d1-ledger-becomes-a-chain-view.md:35-44"]
    N3["EXTERNAL: ADR-2012 D5 freezes derive_subkey and its JS-parity vector as a Published Language<br/>for the settlement domain nostr-bbs-core/src/keys.rs:252-266, ADR-2012-d1-ledger-becomes-a-chain-view.md:81-89"]
```

## NF-04.12 Zone media — membership-gated objects, video tickets and expiry

```mermaid
flowchart TB
    REQ["/pods/{owner}/media/zones/{zone}/{name}<br/>zone_media.rs:45"]
    TK{"exp and sig in the query?<br/>judged in fetch, before the handler nostr-bbs-pod-worker/src/lib.rs:743-761"}
    TV["ticket::verify - HMAC-SHA256 over version, path and expiry, constant-time<br/>ticket.rs:149 ticket.rs:15-16; key absent: 503 ticket_key_missing nostr-bbs-pod-worker/src/lib.rs:874"]
    GATE["zone_media_gate - authoritative for the prefix, before any R2 read, WAC skipped<br/>nostr-bbs-pod-worker/src/lib.rs:3391 nostr-bbs-pod-worker/src/lib.rs:1800-1802"]
    DEC["decide from the relay's LIVE whitelist row via RELAY_DB and the zone's cohorts in ZONE_CONFIG<br/>zone_media.rs:3-8 zone_media.rs:360"]
    W["writes: the owner's raw key while it may post in the zone zone_media.rs:16-20<br/>declared length over the cap refused unread nostr-bbs-pod-worker/src/lib.rs:1463-1481"]
    R["object reads: owner, admin, or an active member meeting the zone rule zone_media.rs:25-27"]
    MINT["GET name?ticket, NIP-98 signed - mints a 15-minute link for a video<br/>nostr-bbs-pod-worker/src/lib.rs:1952-1959 nostr-bbs-pod-worker/src/lib.rs:2932"]
    FIN["finalise_zone_response on EVERY zone answer, preflights and errors included -<br/>no-store, origin-scoped CORS, CORP opened only for a ticketed read<br/>nostr-bbs-pod-worker/src/lib.rs:723-724 nostr-bbs-pod-worker/src/lib.rs:954"]
    EXP["video lifetime 14 days media_types.rs:26 - hourly cron sweep deletes the object and refunds<br/>the bytes once expiry.rs:1-8 expiry.rs:308, trigger nostr-bbs-pod-worker/wrangler.toml:53"]

    REQ --> TK
    TK -->|"yes, GET or HEAD"| TV
    TK -->|"no"| GATE --> DEC
    DEC --> W
    DEC --> R --> MINT
    TV --> FIN
    GATE --> FIN
    W -.-> EXP

    N1["INVARIANT: membership is decided per request and nothing about readers is stored with the object, so removing<br/>a member closes old images too zone_media.rs:6-8; a refused requester learns nothing about which objects exist zone_media.rs:12-13"]
    N2["Video and EPUB uploads can be switched off without a rebuild - ZONE_MEDIA_VIDEO_EPUB off answers 415<br/>for new uploads nostr-bbs-pod-worker/wrangler.toml:40-43"]
```
