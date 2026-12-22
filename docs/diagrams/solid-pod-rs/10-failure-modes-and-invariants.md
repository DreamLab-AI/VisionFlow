---
id: SP-10
title: Failure modes, fail-closed boundaries and the invariant register
area: solid-pod-rs
governing: [../solid-pod-rs/README.md, ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md]
adrs: [ADR-2002, ADR-2003, ADR-2004, ADR-2005, ADR-2006, ADR-2007]
sources:
  - ../solid-pod-rs/CHANGELOG.md
  - ../solid-pod-rs/README.md
  - ../solid-pod-rs/deny.toml
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/nip98.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/replay.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/auth/replay_store.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/wac/mod.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/wac/resolver.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/wac/evaluator.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/wac/parser.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/multitenant.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/security/dotfile.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/storage/fs.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/provenance.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/ldp.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/oidc/mod.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/payments.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/error.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/mempool.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/handlers/pay.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/main.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/Cargo.toml
  - ../solid-pod-rs/crates/solid-pod-rs/Cargo.toml
  - ../solid-pod-rs/Cargo.toml
  - ../solid-pod-rs/crates/solid-pod-rs/src/config/schema.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/handlers/prov.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/notifications/mod.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/metrics.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/security/ssrf.rs
  - ../solid-pod-rs/.github/workflows/ci.yml
  - ../solid-pod-rs/scripts/parity-check.sh
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2003-solid-oidc-01-defer-lws10.md
  - ../solid-pod-rs/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md
  - ../solid-pod-rs/crates/solid-pod-rs/src/notifications/legacy.rs
  - ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md
  - ../solid-pod-rs/.cargo/audit.toml
  - ../solid-pod-rs/crates/solid-pod-rs/PARITY-CHECKLIST.md
  - ../solid-pod-rs/crates/solid-pod-rs/src/storage/mod.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/oidc/replay.rs
  - ../solid-pod-rs/crates/solid-pod-rs-activitypub/src/http_sig.rs
  - ../solid-pod-rs/crates/solid-pod-rs-activitypub/src/store.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/registration.rs
verified_commit: a28a74832dd0a6e47a531e34e4adc46a3946dfd3
frozen: "2026-12-20. The repository behind this topic, `DreamLab-AI/solid-pod-rs`, is not available in this workspace; on GitHub it is public, not archived and not renamed (last push 19 December 2026). This topic records it at its stamped commit and is no longer maintained or re-stamped here."
---

## SP-10.1 The eight baseline invariants and where each lives in code

```mermaid
flowchart TD
    I1["1. NIP-98 is SINGLE-SOURCED — one verifier, siblings delegate<br/>solid-pod-rs/src/auth/nip98.rs:120"]
    I2["2. Replay protection keeps BOTH layers — freshness window and a<br/>single-use claim — and never evicts an unexpired entry<br/>solid-pod-rs/src/auth/replay.rs:297"]
    I3["3. Pod-label '..' scrubbing stays ITERATIVE<br/>solid-pod-rs/src/multitenant.rs:199"]
    I4["4. ACL parsing stays SIZE-CAPPED at the parse boundary<br/>solid-pod-rs/src/wac/parser.rs:40"]
    I4b["4b. ONLY an absent policy inherits<br/>solid-pod-rs/src/wac/resolver.rs:153"]
    I5["5. Provenance never changes a write's HTTP status —<br/>but the failure is no longer swallowed<br/>solid-pod-rs/src/provenance.rs:514"]
    I6["6. Discovery metadata must MATCH the crypto path<br/>solid-pod-rs/src/oidc/mod.rs:184"]
    I7["7. A private response is never advertised as publicly cacheable<br/>solid-pod-rs/src/ldp.rs:2105"]
    I8["8. The mirror is ON in shipped builds and fails closed (ADR-2010) —<br/>shipped means built with forge-full; the server's cargo default is empty<br/>crates/solid-pod-rs-server/Cargo.toml:176"]

    I1 --> SUR["the compliance surface"]
    I2 --> SUR
    I3 --> SUR
    I4 --> SUR
    I4b --> SUR
    I5 --> SUR
    I6 --> SUR
    I7 --> SUR
    I8 --> SUR

    N["Invariant 6 is the one currently BROKEN in the shipped direction: the verifier<br/>accepts EdDSA (solid-pod-rs/src/oidc/mod.rs:627) and discovery does not<br/>advertise it. Closing the gap must move both halves together. See SP-05.8."]
    I6 -.-> N
    N2["Each invariant names a specific regression, not a general principle — reverting<br/>any one of them re-opens a named, previously-fixed bug."]
    SUR -.-> N2
```

- **Drift:** the baseline lists eight invariants, the eighth being the mirror (../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md:291); this panel used to say seven. Invariant 8 was already present at the previous stamp.
- **Open:** nothing in this repository builds forge-full apart from a test; the feature is defined at ../solid-pod-rs/crates/solid-pod-rs-server/Cargo.toml:176 and the default stays empty at ../solid-pod-rs/crates/solid-pod-rs-server/Cargo.toml:131. "Shipped builds" therefore means consumer builds, which this topic does not trace.
- **Invariant:** invariant 1 survived the empty-body fix: the one verifier now binds any supplied body, empty included (solid-pod-rs/src/auth/nip98.rs:195), so SP-ID-01 is closed in source.

## SP-10.2 Fail-closed boundaries, in request order

```mermaid
flowchart TD
    A["storage boundary — parsed path components, not substrings, re-checked at the storage call<br/>solid-pod-rs/src/storage/fs.rs:242"]
    B["dotfile allowlist — a closed set of three, matched after fold_case so doc.ACL and<br/>other case variants are refused too (alpha.14)<br/>solid-pod-rs/src/security/dotfile.rs:24, fold_case at solid-pod-rs/src/security/dotfile.rs:306"]
    C["NIP-98 — Schnorr verification is UNCONDITIONAL; without the feature<br/>the verifier is a fail-closed stub, and the server will not compile without it<br/>solid-pod-rs/src/auth/nip98.rs:216, stub at solid-pod-rs/src/auth/nip98.rs:385,<br/>assertion at solid-pod-rs-server/src/lib.rs:195"]
    D["replay — a store at capacity REFUSES the credential<br/>solid-pod-rs/src/auth/replay_store.rs:75"]
    E["policy resolution — invalid or unreadable DENIES, never inherits<br/>solid-pod-rs/src/wac/resolver.rs:275"]
    F["evaluation — no ACL means no access; an unmatched condition skips the rule<br/>solid-pod-rs/src/wac/evaluator.rs:264, condition gate at solid-pod-rs/src/wac/evaluator.rs:306"]
    G["sidecar elevation — reading or writing an ACL demands Control<br/>solid-pod-rs/src/wac/mod.rs:279"]
    H["lockout guard — a proposed ACL that would not leave the caller effective Control<br/>(same identities, conditions and balance as admission) is REFUSED 409, and an<br/>unparseable candidate is 400 since SP-PAR-266 (check_proposed_acl, derived_response)<br/>solid-pod-rs-server/src/lib.rs:1266, solid-pod-rs-server/src/lib.rs:1254"]
    I["payment — a raced debit failure denies rather than serving unpaid<br/>solid-pod-rs-server/src/lib.rs:1510"]
    J["PATCH — a stored body that is not UTF-8 Turtle or N-Triples is refused with 409, not overwritten<br/>solid-pod-rs-server/src/lib.rs:3018"]
    K["method mapping — an unknown verb maps to Read, the least privilege<br/>solid-pod-rs/src/wac/mod.rs:212"]

    B --> C --> D --> G --> E --> F --> I --> H --> A
    I -->|PATCH only| J --> H
    K --> F

    N["Every one of these turns an UNKNOWN into a denial. The pattern is uniform:<br/>the code never treats 'I could not determine' as 'therefore allow'."]
    E -.-> N
```

- **Drift:** at the previous stamp the lockout-guard and PATCH nodes cited lines that held other code. The lockout node pointed at a ledger-path doc comment, the PATCH node at the lockout guard and the payment node at a read-path comment. The chain also started with the storage-layer check and placed sidecar elevation after evaluation. The chain now follows the PUT path: the dotfile middleware, then authentication, then guarded_acl_target (solid-pod-rs-server/src/lib.rs:1133) before policy resolution, payment debit inside enforcement, and the lockout guard in the handler before storage. On PATCH the stored-body refusal (solid-pod-rs-server/src/lib.rs:2574) runs before the lockout guard (solid-pod-rs-server/src/lib.rs:2640).

## SP-10.3 Where a partial failure is visible rather than swallowed

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as write handler
    participant S as Storage
    participant P as provenance

    C->>H: PUT a resource
    H->>S: storage.put
    S-->>H: Ok — the LDP write is now COMMITTED
    H->>P: git_mark_write
    alt mark succeeded
        P-->>H: stage local-mark-committed
    else mark failed
        P-->>H: stage resource-stored plus mark_error<br/>solid-pod-rs/src/provenance.rs:589
    else anchor failed
        P-->>H: the mark stands, anchor_error carried alongside<br/>solid-pod-rs/src/provenance.rs:512
    else sidecar write failed
        P-->>H: stage unchanged, mark_error set<br/>solid-pod-rs-server/src/lib.rs:5254
    end
    H-->>C: 201 in EVERY branch, plus X-Provenance naming the tier reached<br/>solid-pod-rs-server/src/lib.rs:2237, header at solid-pod-rs-server/src/lib.rs:1820

    Note over H: INVARIANT (ADR-2004): the status never changes, because the bytes ARE stored —<br/>but "stored" and "stored and provably marked" are now distinguishable to the<br/>caller. The receipt makes the write-then-mark window observable — it does not<br/>close it. The three steps are still not atomic.
```

- **Invariant:** the server's git_mark_write composes through the library's record_receipt (solid-pod-rs-server/src/lib.rs:5172), so the mark-failed and anchor-failed branches cited in the library are the ones the server runs.
- **Drift:** the PUT handler's comment still calls the hook "best-effort (errors swallowed)" at solid-pod-rs-server/src/lib.rs:2234, seven lines before it attaches the receipt (solid-pod-rs-server/src/lib.rs:2241). The comment contradicts invariant 5; the code does not.

## SP-10.4 Windows that are open by construction

```mermaid
flowchart TD
    W1["write-then-mark is NOT atomic — a crash between the storage put and the<br/>git commit leaves an unmarked resource<br/>put at solid-pod-rs-server/src/lib.rs:2229, mark at solid-pod-rs-server/src/lib.rs:2236"]
    W2["metadata, then body: two separate atomic renames — a crash between them leaves<br/>a .meta tagged with a body ETag that never landed<br/>solid-pod-rs/src/storage/fs.rs:422"]
    W3["replay protection is process-local — a second replica shares nothing, and a<br/>restart reopens the window for one TTL. The TTL can no longer be set below<br/>MIN_TTL_SECS = 2 x tolerance + 2 (SP-ID-02)<br/>solid-pod-rs-server/src/lib.rs:199, solid-pod-rs/src/auth/replay.rs:86, solid-pod-rs/src/auth/replay.rs:109"]
    W4["payment state takes PAYMENT_STATE_LOCK, then the backend lock on state:payments<br/>(SP-PAR-275), but only FsBackend on Unix overrides lock_exclusive, so two<br/>replicas share a lock only on one Unix filesystem data root<br/>solid-pod-rs-server/src/lib.rs:212, solid-pod-rs-server/src/lib.rs:225,<br/>solid-pod-rs/src/storage/mod.rs:141, solid-pod-rs/src/storage/fs.rs:528"]
    W5["the NIP-98 freshness check is two-sided, ±60 s around now (a 120 s window);<br/>only the single-use store closes it<br/>solid-pod-rs/src/auth/nip98.rs:28, solid-pod-rs/src/auth/nip98.rs:151"]
    W6["COPY authorises Write on the destination AND Read on the source, with the dotfile<br/>allowlist applied — CLOSED in alpha.13<br/>solid-pod-rs-server/src/lib.rs:4009, allowlist at solid-pod-rs-server/src/lib.rs:4004, CHANGELOG.md:1093"]
    W7["glob GET gates on the folder acl:Read, then enforce_read_inner per child,<br/>a refused child is skipped not merged — CLOSED in alpha.13<br/>solid-pod-rs-server/src/lib.rs:4123, solid-pod-rs-server/src/lib.rs:4140, CHANGELOG.md:1098"]

    W8["trail and epoch locks are in-process and held across network calls — a known gap<br/>that a second replica does not share<br/>CHANGELOG.md:1155"]

    W1 --> R["recorded, not closed"]
    W2 --> R
    W3 --> R
    W4 --> R
    W5 --> R
    W6 --> R
    W7 --> R
    W8 --> R

    N["Each of these is a KNOWN property with a named mitigation, not an oversight:<br/>W1 and W2 are made observable by the receipt and the ETag, W3 and W8 need shared<br/>state before a multi-replica deployment, W4 needs it off a Unix filesystem, W5 is closed by SP-05.4, and W6 and W7 were closed<br/>in alpha.13."]
    R -.-> N
```

## SP-10.5 Default-off switches — the security posture of a bare binary

```mermaid
flowchart LR
    subgraph OFF["OFF unless explicitly enabled"]
        MCP["MCP tool surface — --mcp / JSS_MCP, and --no-mcp always wins<br/>solid-pod-rs-server/src/main.rs:462"]
        REG["open registration — --open-registration<br/>solid-pod-rs-server/src/main.rs:102"]
        ADM["admin provisioning — 403 unconditionally with no PSK<br/>solid-pod-rs-server/src/main.rs:96"]
        GIT["the git feature, and therefore all provenance<br/>crates/solid-pod-rs-server/Cargo.toml:131"]
        FORGE["the forge and its mirror, in a bare cargo build — forge-full turns both on<br/>crates/solid-pod-rs-server/Cargo.toml:169, crates/solid-pod-rs-server/Cargo.toml:176"]
        TLS["TLS<br/>crates/solid-pod-rs-server/Cargo.toml:140"]
        ORG["the acl:origin gate<br/>crates/solid-pod-rs/Cargo.toml:185"]
        OIDC["OIDC routes — auth.oidc_enabled defaults false<br/>solid-pod-rs/src/config/schema.rs:223"]
        QUOTA["quota — default_quota_bytes 0 means off<br/>solid-pod-rs/src/config/schema.rs:322"]
    end
    ON["ON in a default library build: fs and memory backends,<br/>the tokio runtime, the notifications stack<br/>crates/solid-pod-rs/Cargo.toml:124"]

    OFF --> POSTURE["a bare solid-pod-rs-server serves LDP under WAC and NIP-98,<br/>and opens nothing else"]
    ON --> POSTURE

    N["Two of these defaults cut the other way. Provenance being off means the<br/>README's 'every write is a git-mark commit' needs --features git to be true<br/>(SP-07.2), and the origin gate being off means a default build ignores the<br/>Origin header entirely (SP-04.8)."]
    GIT -.-> N
    N2["The loud one announces itself: the binary warns when OIDC is disabled<br/>(solid-pod-rs-server/src/main.rs:685). The unverified TXO deposit stand-in<br/>that used to sit in this list was DELETED in 0.5.0-alpha.11 — its flag,<br/>AppState field and startup warning are gone, replaced by the verified,<br/>issuer-bound MRC20 deposit route (SP-09.7)."]
    OIDC -.-> N2
```

- **Tension:** "bare binary" here means the cargo default. ADR-2010 and baseline invariant 8 put the mirror ON in shipped builds (../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md:291), so the posture of a deployed server depends on the consumer's feature set, not on this list.

## SP-10.6 The DIVERGENCE register — governing-doc open items

```mermaid
flowchart TD
    D1["ADR-2003: the access token's aud must name solid unless an explicit AccessTokenPolicy<br/>says otherwise; the 2026-11-01 refresh records this, so the old finding is history<br/>solid-pod-rs/src/oidc/mod.rs:1031, policy at solid-pod-rs/src/oidc/mod.rs:844,<br/>../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2003-solid-oidc-01-defer-lws10.md:203"]
    D2["ADR-2003: extract_webid has no cnf.webid branch; the LWS10 delta is unshipped<br/>solid-pod-rs/src/oidc/mod.rs:1129"]
    D3["ADR-2003: discovery does not advertise EdDSA though the verifier accepts it<br/>solid-pod-rs/src/oidc/mod.rs:184"]
    D4["ADR-2004: provenance is off in a default build<br/>crates/solid-pod-rs-server/Cargo.toml:131"]
    D5["ADR-2005: the edge ACL resolver is out of repo and still treats a failed or<br/>invalid read as a miss<br/>solid-pod-rs/src/wac/resolver.rs:265"]
    D6["ADR-2006: the ReplayStore seam has exactly ONE implementor<br/>solid-pod-rs/src/auth/replay_store.rs:95"]
    D7["ADR-2007: one mempool URL, no fallback chain, public testnet4 default<br/>solid-pod-rs-server/src/mempool.rs:60"]
    D8["REC-11: no pod-wide _prov enumeration — point lookup only<br/>solid-pod-rs-server/src/handlers/prov.rs:777"]

    D1 --> LEDGER["the ADR ledger amending the baseline"]
    D2 --> LEDGER
    D3 --> LEDGER
    D4 --> LEDGER
    D5 --> LEDGER
    D6 --> LEDGER
    D7 --> LEDGER
    D8 --> LEDGER

    N["D2 and D3 are DOCUMENTED AND PINNED by tests, not fixed — the compatibility<br/>matrix records them as known deltas; D1 was the opposite case, code ahead of the record (alpha.14, CHANGELOG.md:1056);<br/>the ADR has since caught up. Neither claims Solid-OIDC conformance the code does not have."]
    D3 -.-> N
    N2["D5 and D6 are the same shape: an interface exists in this repo, its second<br/>implementor lives in nostr-rust-forum, and neither can be discharged here.<br/>See SP-09.8 for the pin that blocks adoption."]
    D6 -.-> N2
```

## SP-10.7 The DOC-DRIFT register

```mermaid
flowchart LR
    R1["README now says a default server build records no git marks — RESOLVED<br/>../solid-pod-rs/README.md:139"]
    R2["README no longer makes the 'exit right' claim; GET /api/exports/all stays behind<br/>the default-off export-jsonld feature<br/>crates/solid-pod-rs-server/Cargo.toml:159"]
    R3["ecosystem-integration: 'S3 is configuration/dependency scaffolding only'<br/>(../solid-pod-rs/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md:105)<br/>— the S3 variant no longer exists in StorageBackendConfig<br/>solid-pod-rs-server/src/main.rs:277"]
    R4["ecosystem-integration: consumers pin solid-pod-rs 0.4<br/>(../solid-pod-rs/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md:47)<br/>— the workspace is at 0.5.0-alpha.24<br/>../solid-pod-rs/Cargo.toml:15"]
    R5["README no longer says 'Phases 0-3 shipped': it lists the alpha.17 forge surface and<br/>says compiled features, configured service and activation are separate<br/>../solid-pod-rs/README.md:172"]
    R6["README: at most 91.4% strict over 300 rows, rows closed through 2026-11-20, 14 missing<br/>— a script over a curated checklist, 'not a universal conformance score'<br/>../solid-pod-rs/README.md:171, ../solid-pod-rs/scripts/parity-check.sh:7<br/>DOC-DRIFT: the checklist itself says at most 97.9% of 286 in-scope rows<br/>../solid-pod-rs/crates/solid-pod-rs/PARITY-CHECKLIST.md:52 (see SP-09.9)"]

    R1 --> REG["doc drift against the code at this commit"]
    R2 --> REG
    R3 --> REG
    R4 --> REG
    R5 --> REG
    R6 --> REG

    N["None of these is a code defect. Each is a claim the living docs make that the<br/>code at a28a748 qualifies or contradicts — which is exactly what the baseline's<br/>'live code beats doc prose' lookup order exists to catch."]
    REG -.-> N
```

## SP-10.8 The audit findings the record carries

```mermaid
flowchart TD
    A["dated security and quality audit, 2026-08-19"]
    F1["filesystem symlink root escape — closed by the cap-std capability handle<br/>solid-pod-rs/src/storage/fs.rs:192"]
    F2["anonymous MCP reads / WAC sidecar bypass — CLOSED in 0.5.0-alpha.13: one path<br/>canonicaliser feeds permission check and storage on every route, MCP enforces<br/>the dotfile allowlist and the REST quota path<br/>CHANGELOG.md:1102, CHANGELOG.md:1111"]
    F3["forged IdP identity — mitigated by not exposing the optional IdP router"]
    F4["non-atomic payment state — alpha.13 holds the payment lock across anchor<br/>charges and refunds, closing the lost-update race<br/>CHANGELOG.md:1132"]
    F5["filesystem writes violate the advertised atomic storage contract<br/>solid-pod-rs/src/storage/fs.rs:272"]
    F6["supply-chain advisories ignored as dated exceptions (SP-09.4): RUSTSEC-2023-0071 rsa,<br/>RUSTSEC-2026-0258 h2 0.3, RUSTSEC-2026-0387, RUSTSEC-2026-0459 sqlite, RUSTSEC-2026-0543 chrono<br/>../solid-pod-rs/deny.toml:48, ../solid-pod-rs/deny.toml:58, ../solid-pod-rs/deny.toml:65, ../solid-pod-rs/deny.toml:75,<br/>../solid-pod-rs/deny.toml:92, gate at ../solid-pod-rs/.github/workflows/ci.yml:195"]
    F6a["DOC-DRIFT: the RUSTSEC-2026-0387 ignore still says crypto-bigint 0.5.5 remains via<br/>openidconnect 4.0.1 with unassessed exposure, but alpha.21 moved to openidconnect 4.1.0<br/>and the lock now holds only crypto-bigint 0.7.10: the ignore is stale<br/>../solid-pod-rs/deny.toml:59, ../solid-pod-rs/CHANGELOG.md:433"]
    F6b["chrono (RUSTSEC-2026-0543, unmaintained, informational) stays: its types are public<br/>API and oauth2 / openidconnect require it; exit is time at a breaking release, review<br/>by 2026-12-20. url floor raised to 2.5.9 for RUSTSEC-2026-0592 (unreleased)<br/>../solid-pod-rs/deny.toml:76, ../solid-pod-rs/CHANGELOG.md:11, crates/solid-pod-rs/Cargo.toml:39"]
    F6c["DOC-DRIFT: the rsa entry in the advisory policy says review no later than<br/>2026-11-20, a date already past at a28a748<br/>../solid-pod-rs/.cargo/audit.toml:15"]

    A --> F1
    A --> F2
    A --> F3
    A --> F4
    A --> F5
    A --> F6
    F6 --> F6a
    F6 --> F6b
    F6 --> F6c

    N["The README no longer lists these findings or says to keep MCP disabled: its status table<br/>says release notes and a dated audit document record fixed findings and remaining gaps,<br/>and that its refresh did not rerun a security audit (../solid-pod-rs/README.md:175).<br/>The alpha.13 entry names the remaining gaps itself (../solid-pod-rs/CHANGELOG.md:1155)."]
    A -.-> N
    N2["F2 and F4 are closed by alpha.13, and the alpha.13 notes tell operators who served a<br/>public-read root or enabled MCP to rotate trail keys and audit ledger balances<br/>(../solid-pod-rs/CHANGELOG.md:1109). The advisory exceptions in F6 are not asserted<br/>to pass any gate by the README now (../solid-pod-rs/README.md:178)."]
    F6 -.-> N2
```

- **Drift:** the alpha.13 "Known gaps" text still says the Solid-OIDC helpers do not check aud (../solid-pod-rs/CHANGELOG.md:1158). Alpha.14 closed that gap (../solid-pod-rs/CHANGELOG.md:1056). A dated release entry is history; read it with the later entries.
- **Open:** the 2026-08-19 audit and the F3 IdP-router mitigation carry no citation here. They are recorded claims, not traced in source.

## SP-10.9 Error taxonomy and how a failure reaches the caller

```mermaid
flowchart TD
    POD["PodError — the library's error type<br/>solid-pod-rs/src/error.rs:9"]
    TA["to_actix maps it to a status<br/>solid-pod-rs-server/src/lib.rs:887"]
    PF["policy_failure_to_actix — 403 for Invalid, 503 for Unavailable<br/>solid-pod-rs-server/src/lib.rs:3132"]
    AD["acl_denial — 401 with a WWW-Authenticate challenge, or 403<br/>solid-pod-rs-server/src/lib.rs:1565"]
    PE["PaymentError<br/>solid-pod-rs/src/payments.rs:938"]
    PR["payment_error_response<br/>solid-pod-rs-server/src/handlers/pay.rs:409"]
    LOG["ErrorLoggingMiddleware — log_5xx and format_error_chain<br/>solid-pod-rs-server/src/lib.rs:4819"]
    C["the caller"]

    POD --> TA --> C
    PF --> C
    AD --> C
    PE --> PR --> C
    TA --> LOG
    PF --> LOG
    AD --> LOG

    N["The distinction between 403 and 503 on a policy failure is deliberate: Invalid<br/>is the operator's problem and will not fix itself, Unavailable may be transient.<br/>Collapsing both to 403 would tell a client to stop retrying a recoverable fault."]
    PF -.-> N
    N2["The code comment says ErrorLoggingMiddleware is OUTERMOST, but it is the FIRST .wrap<br/>(solid-pod-rs-server/src/lib.rs:6460), and actix runs the LAST-registered wrap outermost.<br/>So it sits inside CORS, NormalizePath, PathTraversalGuard and DotfileGuard (SP-02.8).<br/>format_error_chain (solid-pod-rs-server/src/lib.rs:4855) appends the actix Debug dump to<br/>the Display message. It does not walk source()."]
    LOG -.-> N2
```

- **Tension:** the intent stated at solid-pod-rs-server/src/lib.rs:6456, to observe every response including guard short-circuits, does not match actix's ordering. actix-web 4.14.1, the version in the lockfile, documents in its middleware module that middleware runs in the opposite order of registration, with the last-registered layer outermost. A 5xx produced by an outer middleware would therefore not reach log_5xx. No request was run to observe it.

## SP-10.10 Denial-of-service bounds

```mermaid
flowchart LR
    B1["request body cap — JSS_MAX_REQUEST_BODY, default 50 MiB<br/>solid-pod-rs-server/src/lib.rs:677"]
    B2["ACL byte cap — MAX_ACL_BYTES 1 MiB<br/>solid-pod-rs/src/wac/mod.rs:28"]
    B3["ACL JSON depth cap — 32, checked WITHOUT parsing<br/>solid-pod-rs/src/wac/mod.rs:33"]
    B4["NIP-98 token cap — MAX_EVENT_SIZE 64 KiB, before and after base64<br/>solid-pod-rs/src/auth/nip98.rs:29"]
    B5["replay store cap — DEFAULT_MAX_SIZE 10 000, refuses rather than evicting<br/>solid-pod-rs/src/auth/replay.rs:94"]
    B6["pod creation — one POST /.pods per IP per day<br/>solid-pod-rs-server/src/lib.rs:854"]
    B7["proxy byte cap — DEFAULT_PROXY_BYTE_CAP 50 MiB<br/>solid-pod-rs-server/src/lib.rs:4247"]
    B8["notification subscriptions — 10 000 overall, 100 per legacy connection<br/>solid-pod-rs/src/notifications/mod.rs:125, solid-pod-rs/src/notifications/legacy.rs:75"]
    B9["Slug length — MAX_SLUG_BYTES 255<br/>solid-pod-rs/src/ldp.rs:175"]
    B10["POST unique-name probing is bounded, with a hash fallback<br/>solid-pod-rs-server/src/lib.rs:2252"]

    B1 --> D["bounded before allocation"]
    B2 --> D
    B3 --> D
    B4 --> D
    B5 --> D
    B6 --> D
    B7 --> D
    B8 --> D
    B9 --> D
    B10 --> D

    N["B3 is the sharpest of these: the depth is counted over raw bytes because<br/>serde_json allocates stack proportional to nesting, so the check MUST happen<br/>before the parser is reached.<br/>solid-pod-rs/src/wac/mod.rs:39"]
    B3 -.-> N
    N2["B5 is the only bound that fails the REQUEST rather than truncating the DATA —<br/>see the ADR-2006 reasoning in SP-05.4."]
    B5 -.-> N2
```

## SP-10.11 What a reviewer should re-check first after any change

```mermaid
flowchart TD
    START["a change lands"]
    Q1{"did it touch auth/nip98.rs or auth/replay*?"}
    Q2{"did it touch wac/resolver.rs or wac/evaluator.rs?"}
    Q3{"did it touch provenance or git_mark_write?"}
    Q4{"did it touch oidc/mod.rs?"}
    Q5{"did it touch multitenant.rs or storage/fs.rs?"}
    Q6{"did it change a crate version or feature?"}
    Q7{"did it touch the cache policy or the forge mirror?"}

    C1["re-read invariants 1 and 2; confirm the store still REFUSES at capacity<br/>solid-pod-rs/src/auth/replay.rs:297"]
    C2["re-read invariants 4 and 4b; confirm Invalid and Unavailable still deny<br/>solid-pod-rs/src/wac/resolver.rs:143"]
    C3["re-read invariant 5; confirm the status is unchanged AND the receipt still<br/>reaches the caller<br/>solid-pod-rs-server/src/lib.rs:1820"]
    C4["re-read invariant 6; discovery and the verifier move TOGETHER<br/>solid-pod-rs/src/oidc/mod.rs:184"]
    C5["re-read invariant 3; confirm scrub_dotdot is still a loop<br/>solid-pod-rs/src/multitenant.rs:199"]
    C6["update the pin matrix and check whether the edge consumer can still compile<br/>the core surface — SP-09.8"]
    C7["re-read invariants 7 and 8; private stays private, no-store, and the mirror<br/>still fails closed<br/>solid-pod-rs/src/ldp.rs:2105, crates/solid-pod-rs-server/Cargo.toml:176"]
    BL["update BASELINE-solid-pod-rs.md in the SAME commit, bump its version, and<br/>re-record its verified_commit"]

    START --> Q1 --> C1 --> BL
    START --> Q2 --> C2 --> BL
    START --> Q3 --> C3 --> BL
    START --> Q4 --> C4 --> BL
    START --> Q5 --> C5 --> BL
    START --> Q6 --> C6 --> BL
    START --> Q7 --> C7 --> BL

    N["The baseline's own change process requires this: revise the affected section<br/>with the new file:line, confirm the relevant invariant still holds, bump the<br/>version, and re-record verified_commit — in the same commit as the code."]
    BL -.-> N
    N2["A new decision is a thin ADR in the repo's docs/adr, citing the baseline.<br/>Archived ADRs are frozen evidence and are never authority."]
    BL -.-> N2
```

## SP-10.12 Observability — everything the pod emits

```mermaid
flowchart TD
    subgraph COUNT["Counters — SecurityMetrics"]
        SM["SecurityMetrics, a cheap-to-clone Arc bundle<br/>solid-pod-rs/src/metrics.rs:26"]
        SS["record_ssrf_block, labelled by IpClass<br/>solid-pod-rs/src/metrics.rs:63"]
        ST["ssrf_blocked_total<br/>solid-pod-rs/src/metrics.rs:76"]
        DF["record_dotfile_deny<br/>solid-pod-rs/src/metrics.rs:88"]
        DT["dotfile_denied_total<br/>solid-pod-rs/src/metrics.rs:93"]
    end
    subgraph WIRE["Wired in via with_metrics builders"]
        W1["SsrfPolicy::with_metrics<br/>solid-pod-rs/src/security/ssrf.rs:150"]
        W2["DotfileAllowlist::with_metrics<br/>solid-pod-rs/src/security/dotfile.rs:89"]
    end
    subgraph HDR["Per-response signals a client can read"]
        H1["X-Provenance and X-Provenance-Commit<br/>solid-pod-rs-server/src/lib.rs:1820"]
        H2["WAC-Allow, advisory on grant (set_wac_allow, solid-pod-rs-server/src/lib.rs:1783)<br/>AND denial (acl_denial, solid-pod-rs-server/src/lib.rs:1578)"]
        H3["Updates-via — the notification endpoint<br/>solid-pod-rs-server/src/lib.rs:1800"]
    end
    subgraph LOG["Structured tracing"]
        L1["log_5xx and format_error_chain<br/>solid-pod-rs-server/src/lib.rs:4819"]
        L2["mempool selection recorded once at startup<br/>solid-pod-rs-server/src/mempool.rs:329"]
        L3["an invalid or unreadable ACL logs the policy path and reason<br/>solid-pod-rs-server/src/lib.rs:3138"]
    end

    SM --> SS
    SM --> ST
    SM --> DF
    SM --> DT
    SM --> WIRE
    HDR --> OP["what an operator or client can actually see"]
    LOG --> OP
    COUNT --> OP

    N["DIVERGENCE: Prometheus export is explicitly OUT OF SCOPE<br/>(solid-pod-rs/src/metrics.rs:4). The crate ships raw atomics and expects the<br/>binder to lift them into gauges — so a bare solid-pod-rs-server exposes NO<br/>metrics endpoint at all. There is no /metrics route in SP-02.9 to SP-02.11."]
    COUNT -.-> N
    N2["EXTERNAL: the doc names the upstream binder that owns the Prometheus registry<br/>(solid-pod-rs/src/metrics.rs:5) — that is VisionClaw's webxr server, which<br/>embeds the pod. See VC-26 and VC-08."]
    WIRE -.-> N2
    N3["Only TWO subsystems are counted — SSRF blocks and dotfile denials. WAC<br/>denials, replay rejections, quota refusals and provenance failures are never<br/>counted. Of these the server logs policy-resolution failures and provenance failures;<br/>a plain acl_denial writes no log line (solid-pod-rs-server/src/lib.rs:1565)."]
    SM -.-> N3
    N4["The counters are also OPT-IN: without a with_metrics call the policies hold a<br/>default bundle nobody reads, so a deployment that never wires one records<br/>nothing."]
    WIRE -.-> N4
```

- **Debt:** the server crate never calls with_metrics, so in the native server both counters stay at their default bundle and are never read. Only an embedding binder that wires a SecurityMetrics records anything (solid-pod-rs/src/metrics.rs:10).

## SP-10.13 Fail-closed boundaries added in alpha.23 and alpha.24

```mermaid
flowchart TD
    A1["ACL rule predicate with a literal, number, boolean, blank node or collection<br/>object: the ACL is unparseable, never a narrower grant (SP-PAR-265)<br/>solid-pod-rs/src/wac/parser.rs:240"]
    A2["candidate ACL that does not parse: 400, not 409 (SP-PAR-266)<br/>solid-pod-rs-server/src/lib.rs:1254"]
    A3["SPARQL DELETE DATA naming a triple that is absent: 409, nothing written<br/>solid-pod-rs/src/ldp.rs:1609"]
    A4["NIP-98 replay TTL is raised to MIN_TTL_SECS whatever the setting (SP-ID-02)<br/>solid-pod-rs/src/auth/replay.rs:86, solid-pod-rs/src/auth/replay.rs:109"]
    A5["DPoP jti cache full of live entries: the proof is REFUSED, no live entry evicted<br/>solid-pod-rs/src/oidc/replay.rs:242"]
    A6["access-token exp and nbf leeway clamped to 300 s however large the setting<br/>solid-pod-rs/src/oidc/mod.rs:832, solid-pod-rs/src/oidc/mod.rs:1022"]
    A7["cross-process write or payment lock busy past 30 s: 503 with Retry-After 1<br/>solid-pod-rs-server/src/lib.rs:339, solid-pod-rs-server/src/lib.rs:377"]
    A8["address-pinned outbound clients never use an environment proxy<br/>solid-pod-rs-activitypub/src/http_sig.rs:291, solid-pod-rs-idp/src/registration.rs:174"]
    A9["ActivityPub inbox trimmed from the heaviest sender, not the oldest rows<br/>solid-pod-rs-activitypub/src/store.rs:766"]

    A1 --> D["an unknown or over-limit input becomes a refusal"]
    A2 --> D
    A3 --> D
    A4 --> D
    A5 --> D
    A6 --> D
    A7 --> D
    A8 --> D
    A9 --> D

    N["INVARIANT: each turns a state the code cannot honour into a refusal rather than a<br/>silent narrowing, eviction or overwrite. A7 is new client-visible behaviour: a<br/>retryable 503 where a busy single process would simply have queued."]
    D -.-> N
```
