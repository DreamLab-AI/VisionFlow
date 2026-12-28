---
id: SP-07
title: Provenance — git-marks, block-trails, Bitcoin anchoring — and the web ledger
area: solid-pod-rs
aliases:
  SP-07.19: SP-19.6
  SP-07.17: SP-07.22
  SP-07.9: SP-19.6
governing: [../solid-pod-rs/README.md, ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md]
adrs: [ADR-2004, ADR-2007, ADR-2008]
sources:
  - ../solid-pod-rs/crates/solid-pod-rs/src/provenance.rs
  - ../solid-pod-rs/README.md
  - ../solid-pod-rs/crates/solid-pod-rs/src/mrc20.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/blocktrail.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/bitcoin_tx.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/payments.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/trading.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/wac/anchor.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/handlers/prov.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/handlers/pay.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/mempool.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/trail_store.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/main.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/wac/conditions.rs
  - ../solid-pod-rs/crates/solid-pod-rs-git/src/api.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/storage/mod.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/storage/fs.rs
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md
verified_commit: d7a04bcd854729a0e8722ed2e56a89f5ac374fea
---

**28 Dec 2026 · [solid-pod-rs](https://github.com/DreamLab-AI/solid-pod-rs/compare/d7a04bcd854729a0e8722ed2e56a89f5ac374fea...09c9c47ad910)** A payment lock timeout returns HTTP 503. Replay limits also consider the key, address and network.

**Repair note — 2026-11-03:** selected counterexamples below have a [scoped successor verification](15-authority-and-payment-repairs.md). The panels the 2026-11-23 repair superseded (SP-07.9, SP-07.17 and SP-07.19) are frozen at a28a748 and point to their successors; the rest of the topic is stamped at d7a04bc, where the only cited file changed outside that repair is `storage/fs.rs` (its lock fixes do not alter what SP-07.15 states).

[Epochs, Bitcoin transactions, block anchors and trail verification](19-anchor-construction.md)

## SP-07.1 The two provenance tiers

```mermaid
flowchart LR
    W["eligible stored resource write<br/>git feature and repository required<br/>solid-pod-rs-server/src/lib.rs:5075"]
    GM["record_receipt attempts local mark<br/>solid-pod-rs/src/provenance.rs:516"]
    MK["receipt retains mark and per-tier errors<br/>solid-pod-rs/src/provenance.rs:558"]
    AN["inline policy may anchor the commit SHA<br/>solid-pod-rs/src/provenance.rs:544"]
    SC["write PROV-O sidecar after mark<br/>solid-pod-rs-server/src/lib.rs:5249"]
    W --> GM --> MK --> SC
    GM --> AN --> MK
    N["INVARIANT: inline anchoring receives the git commit SHA.<br/>Epoch batching instead anchors a Merkle root over commits.<br/>solid-pod-rs-server/src/handlers/prov.rs:320"]
    AN -.-> N
    D["DRIFT: DELETE bypasses marking and leaves the old sidecar.<br/>Not every LDP mutation has a receipt.<br/>solid-pod-rs-server/src/lib.rs:3165"]
    W -.-> D
```

- **What it shows:** resource storage precedes provenance. An eligible local mark can be accompanied by an optional inline anchor — epoch anchoring is a separate batch path.
- **Why it is this way:** ADR-2004 keeps Git opt-in and makes achieved tiers observable without changing a successful storage response. It does not make storage, marking and sidecar persistence atomic.

## SP-07.2 git_mark_write — the skip ladder

```mermaid
flowchart TD
    IN["git_mark_write(state, resource_path, agent, message)<br/>solid-pod-rs-server/src/lib.rs:5075"]
    SIDE{"path ends .acl, .meta or .prov.ttl?<br/>solid-pod-rs-server/src/lib.rs:5086"}
    S1["Skipped: ExcludedPath<br/>solid-pod-rs/src/provenance.rs:635"]
    CONT{"path ends with a slash?<br/>solid-pod-rs-server/src/lib.rs:5093"}
    S2["Skipped: Container<br/>solid-pod-rs/src/provenance.rs:637"]
    ROOT{"data_root configured?<br/>solid-pod-rs-server/src/lib.rs:5098"}
    S3["Skipped: NotConfigured<br/>solid-pod-rs/src/provenance.rs:629"]
    SPLIT{"path splits into pod plus rest?<br/>solid-pod-rs-server/src/lib.rs:5104"}
    S4["Skipped: UnresolvablePath<br/>solid-pod-rs/src/provenance.rs:639"]
    GITD{"data_root/{pod}/.git is a directory?<br/>solid-pod-rs-server/src/lib.rs:5115"}
    S5["Skipped: NotGitBacked<br/>solid-pod-rs/src/provenance.rs:632"]
    GO["proceed to policy resolution — SP-07.3"]

    IN --> SIDE
    SIDE -- yes --> S1
    SIDE -- no --> CONT
    CONT -- yes --> S2
    CONT -- no --> ROOT
    ROOT -- no --> S3
    ROOT -- yes --> SPLIT
    SPLIT -- no --> S4
    SPLIT -- yes --> GITD
    GITD -- no --> S5
    GITD -- yes --> GO

    N["INVARIANT: marking a .prov.ttl would RECURSE, and ACL/meta writes are<br/>control-plane traffic, not content — both are excluded by construction."]
    S1 -.-> N
    N2["A skip is not a fault. ProvenanceSkip exists precisely so a correctly<br/>unmarked write is never reported as a provenance failure.<br/>solid-pod-rs/src/provenance.rs:624"]
    S5 -.-> N2
    N3["Cargo default: this function is the no-op shim, returning NotConfigured.<br/>This is a build-profile fact — consumers can enable git explicitly.<br/>solid-pod-rs-server/src/lib.rs:5281"]
    IN -.-> N3
```

- **What it shows:** the skip ladder applies when a handler calls the hook — it does not establish mutation coverage. The default build skips even a configured filesystem repository.
- **Why it is this way:** ADR-2004 distinguishes ineligible writes from failed attempts. Agentbox enables Git in its package — its path patch and runtime configuration need separate verification.

## SP-07.3 Anchor policy resolution

```mermaid
flowchart TD
    RES["resolve_anchor_policy: first anchor condition across authorisations<br/>solid-pod-rs-server/src/handlers/prov.rs:90"]
    NEVER["absent condition or ACL read error: Never<br/>solid-pod-rs-server/src/handlers/prov.rs:103"]
    HV["inline mode: HighValue<br/>solid-pod-rs-server/src/handlers/prov.rs:117"]
    EP["epoch mode: Epoch<br/>solid-pod-rs-server/src/handlers/prov.rs:118"]
    BLD["build_anchorer when policy is not Never<br/>solid-pod-rs-server/src/lib.rs:5138"]
    MRC["issued MRC20 trail: MempoolBlockAnchorer<br/>solid-pod-rs-server/src/handlers/prov.rs:207"]
    GM["started git-mark trail: GitmarkAnchorer<br/>solid-pod-rs-server/src/handlers/prov.rs:219"]
    ERR["unreadable trail: UnavailableAnchorer<br/>solid-pod-rs-server/src/handlers/prov.rs:168"]
    NONE["no trail: no bundle<br/>solid-pod-rs-server/src/handlers/prov.rs:217"]
    FLAG["DRIFT: no bundle clears high_value —<br/>missing inline anchor is not reported<br/>solid-pod-rs-server/src/lib.rs:5161"]
    BATCH["Epoch becomes Never for record_receipt —<br/>batch call only when bundle exists<br/>solid-pod-rs-server/src/lib.rs:5158<br/>solid-pod-rs-server/src/lib.rs:5219"]
    RES --> NEVER
    RES --> HV --> BLD
    RES --> EP --> BLD
    BLD --> MRC
    BLD --> GM
    BLD --> ERR
    BLD --> NONE --> FLAG
    EP --> BATCH
```

- **What it shows:** the HTTP resolver returns Never, HighValue or Epoch — the library's Always variant is not selected here. The first matching authorisation condition determines the policy, independently of which rule granted the write.
- **Why it is this way:** inline and batch work share provider construction, but the server currently drops the requested-policy distinction when no provider exists. An unreadable inline trail does produce an anchor error.
- **Drift:** the explicit anchor endpoint still says no pay-token or minted trail at solid-pod-rs-server/src/handlers/prov.rs:521, although build_anchorer also accepts a started git-mark trail at solid-pod-rs-server/src/handlers/prov.rs:219.
- **Open:** the native-server source search found only test calls to GitmarkAnchorer::genesis at solid-pod-rs-server/src/mempool.rs:1400. No native route or boot call initiating that trail was found — external provisioning remains unassessed.

## SP-07.4 record_receipt — typed, per-tier outcomes (ADR-2004)

```mermaid
flowchart TD
    R["record_receipt attempts mark<br/>solid-pod-rs/src/provenance.rs:516"]
    FAIL["ResourceStored plus mark_error<br/>solid-pod-rs/src/provenance.rs:526"]
    WANT{"mark exists — inline anchor requested?<br/>solid-pod-rs/src/provenance.rs:542"}
    LOCAL["LocalMarkCommitted<br/>solid-pod-rs/src/provenance.rs:721"]
    TRY["try provider — absence is an error<br/>solid-pod-rs/src/provenance.rs:549"]
    ERR["LocalMarkCommitted plus anchor_error<br/>solid-pod-rs/src/provenance.rs:545"]
    CLASS{"returned anchor has blockheight?<br/>solid-pod-rs/src/provenance.rs:723"}
    SUB["AnchorSubmitted<br/>solid-pod-rs/src/provenance.rs:726"]
    CONF["AnchorConfirmed<br/>solid-pod-rs/src/provenance.rs:724"]
    R -- mark failed --> FAIL
    R -- mark succeeded --> WANT
    WANT -- no --> LOCAL
    WANT -- yes --> TRY
    TRY -- provider absent or failed --> ERR
    TRY -- anchor returned --> CLASS
    CLASS -- no --> SUB
    CLASS -- yes --> CONF
    N["stage() classifies existing receipt fields.<br/>No chain polling or confirmation transition.<br/>solid-pod-rs/src/provenance.rs:715"]
    CLASS -.-> N
```

- **What it shows:** the library returns the achieved tier plus separate errors after resource storage. Submitted and confirmed are alternative classifications of the returned anchor.
- **Why it is this way:** ADR-2004 separates local history from anchoring evidence without changing the already successful resource write. Stub tests cover classification — they do not establish live chain confirmation.

## SP-07.5 The receipt on the wire

```mermaid
sequenceDiagram
    autonumber
    participant H as Eligible write handler
    participant G as git_mark_write
    participant R as ProvenanceReceipt
    participant S as Storage
    participant C as Client
    Note over H,S: Resource bytes are stored before the hook runs.
    H->>G: mark the write<br/>solid-pod-rs-server/src/lib.rs:5075
    G->>R: compose receipt for eligible write<br/>solid-pod-rs-server/src/lib.rs:5181
    alt receipt has no mark
        G-->>H: return failed-mark receipt
    else local mark exists
        opt policy is Epoch and anchorer bundle exists
            G->>G: accumulate or anchor epoch<br/>solid-pod-rs-server/src/lib.rs:5221
            Note over G,R: DRIFT: success or failure only logged —<br/>receipt is not updated<br/>solid-pod-rs-server/src/lib.rs:5237
        end
        G->>S: write resource.prov.ttl<br/>solid-pod-rs-server/src/lib.rs:5249
        opt sidecar write fails
            G->>R: add mark_error — keep achieved mark and anchor<br/>solid-pod-rs-server/src/lib.rs:5263
        end
        G-->>H: receipt
    end
    H->>C: X-Provenance summary — commit header when available<br/>solid-pod-rs/src/provenance.rs:753<br/>solid-pod-rs/src/provenance.rs:743
    Note over R,C: header_safe bounds printable error text<br/>solid-pod-rs/src/provenance.rs:774
```

- **What it shows:** eligible PUT/POST/PATCH paths return the receipt while keeping the successful storage status. Earlier skip guards return before composition. The hook's epoch result is not attached to the response or its per-resource sidecar.
- **Why it is this way:** the receipt exposes local marking and sidecar failures without rolling back storage. A crash before the receipt reaches the client still needs durable reconciliation — a response header cannot close that window.

## SP-07.6 Provenance queries and explicit paid anchors

```mermaid
flowchart TD
    REG["register before LDP catch-all<br/>solid-pod-rs-server/src/handlers/prov.rs:775"]
    GET["GET commit: resolve Git metadata and first content path<br/>solid-pod-rs-server/src/handlers/prov.rs:358"]
    SC["read current resource sidecar directly from storage<br/>solid-pod-rs-server/src/handlers/prov.rs:409"]
    LEAK["DRIFT: no resource WAC gate or sidecar commit check<br/>anchored is a substring check for bt:txid<br/>solid-pod-rs-server/src/handlers/prov.rs:436"]
    POST["POST anchor: NIP-98 owner, resolve commit and trail<br/>solid-pod-rs-server/src/handlers/prov.rs:479"]
    DEBIT["charge before anchor, no logical request receipt<br/>solid-pod-rs-server/src/handlers/prov.rs:532"]
    ANCHOR["anchor commit hash<br/>solid-pod-rs-server/src/handlers/prov.rs:543"]
    PENDING["pending error: 202, keep charge<br/>solid-pod-rs-server/src/handlers/prov.rs:547"]
    REFUND["other error: refund or try retaining debt<br/>solid-pod-rs-server/src/handlers/prov.rs:563"]
    WRITE["accepted: replace current sidecar even for old commit<br/>write failure logged, still 200 and charged<br/>solid-pod-rs-server/src/handlers/prov.rs:604"]
    REG --> GET --> SC --> LEAK
    REG --> POST --> DEBIT --> ANCHOR
    ANCHOR -- ambiguous --> PENDING
    ANCHOR -- error --> REFUND
    ANCHOR -- accepted --> WRITE
```

- **What it shows:** the point query bypasses the ordinary LDP read path. A known old commit can return a newer sidecar, and an owner can overwrite that sidecar by anchoring the old commit. The endpoint does not deduplicate logical requests.
- **Why it is this way:** the explicit upgrade composes a local charge, chain submission and mutable sidecar. NIP-98 rejects reuse of an authentication event, but a retry with a new event is a fresh charge.
- **Debt:** a failed refund is only *attempted* in the pending file; a second storage failure is logged at solid-pod-rs-server/src/handlers/prov.rs:720. No repayment worker was found in the crate search. This is not a guaranteed durable refund.
- **Tension:** private resource and sidecar reads returned 401 in the audit fixture, while the unauthenticated commit query returned their metadata and sidecar text. No pod-wide query enumeration or live deployment exposure is claimed.

## SP-07.13 The stored web ledger and its public operations

```mermaid
flowchart TD
    LEDGER["WebLedger stores balances and receipts<br/>get_balance is an exact-key local lookup<br/>solid-pod-rs/src/payments.rs:412"]
    ID["check_genesis checks genesis hash when present<br/>legacy ledger without genesis is accepted<br/>solid-pod-rs/src/payments.rs:372"]
    CREDIT["credit_by_outpoint: validate shape and amount,<br/>deduplicate outpoint, update chosen currency<br/>solid-pod-rs/src/payments.rs:450"]
    PAYOUT["debit_by_payout: debit once by txid<br/>reverse_payout restores its recorded amount<br/>solid-pod-rs/src/payments.rs:501<br/>solid-pod-rs/src/payments.rs:536"]
    CHARGE["charge and refund: local service-fee mutations<br/>Charge is an in-memory capability<br/>solid-pod-rs/src/payments.rs:548<br/>solid-pod-rs/src/payments.rs:557"]
    STORE["PaymentStore still reads and writes ledger authority<br/>solid-pod-rs/src/payments.rs:911"]
    VERIFY["MRC20 HTTP handler verifies before crediting token units<br/>solid-pod-rs-server/src/handlers/pay.rs:670<br/>solid-pod-rs-server/src/handlers/pay.rs:725"]
    ID --> LEDGER
    VERIFY --> CREDIT --> LEDGER
    PAYOUT --> LEDGER
    CHARGE --> LEDGER
    LEDGER --> STORE
```

- **What it shows:** outpoint and payout receipts are local replay controls. The public credit_by_outpoint method performs no network lookup; its caller supplies the verified facts. The handler verifies before it credits: it needs the full state trail and credits the net balance increase the trail's committed balances show, not a caller-asserted amount (SP-07.22). Service charges and refunds are additional balance mutations.
- **Why it is this way:** Teller-shaped receipts improve the stored ledger without delivering ADR-2008's chain-derived authority. Bare credit/debit are now crate-private at solid-pod-rs/src/payments.rs:565 and solid-pod-rs/src/payments.rs:579, but public receipt operations and write_ledger still change stored balances.
- **Invariant:** the MRC20 deposit route refuses a ticker that aliases sats at solid-pod-rs-server/src/handlers/pay.rs:771. Its credit goes to token units, not the satoshi balance. Genesis identity does not authenticate the changing balances.

## SP-07.14 The `/pay/*` route family

```mermaid
flowchart LR
    REG["handlers::pay::register<br/>solid-pod-rs-server/src/handlers/pay.rs:1920"]
    BAL["GET /pay/.balance -> handle_balance<br/>solid-pod-rs-server/src/handlers/pay.rs:435"]
    DEP["POST /pay/.deposit -> handle_deposit<br/>solid-pod-rs-server/src/handlers/pay.rs:499"]
    ADDR["GET /pay/.address -> handle_address<br/>solid-pod-rs-server/src/handlers/pay.rs:841"]
    OFF["GET /pay/.offers -> handle_offers<br/>solid-pod-rs-server/src/handlers/pay.rs:933"]
    SELL["POST /pay/.sell -> handle_sell<br/>solid-pod-rs-server/src/handlers/pay.rs:968"]
    SWAP["POST /pay/.swap -> handle_swap<br/>solid-pod-rs-server/src/handlers/pay.rs:1071"]
    POOLG["GET /pay/.pool -> handle_pool_get<br/>solid-pod-rs-server/src/handlers/pay.rs:1134"]
    POOLP["POST /pay/.pool -> handle_pool_post<br/>solid-pod-rs-server/src/handlers/pay.rs:1189"]
    BUY["POST /pay/.buy -> handle_buy<br/>solid-pod-rs-server/src/handlers/pay.rs:1557"]
    WD["POST /pay/.withdraw -> handle_withdraw<br/>solid-pod-rs-server/src/handlers/pay.rs:1650"]
    WDS["POST /pay/.withdraw-sats -> handle_withdraw_sats<br/>solid-pod-rs-server/src/handlers/pay.rs:1757"]

    REG --> BAL
    REG --> DEP
    REG --> ADDR
    REG --> OFF
    REG --> SELL
    REG --> SWAP
    REG --> POOLG
    REG --> POOLP
    REG --> BUY
    REG --> WD
    REG --> WDS

    N["Every write route, and GET /pay/.balance, resolves the caller first: require_did and<br/>require_did_with_body (solid-pod-rs-server/src/handlers/pay.rs:388) answer 401 without<br/>a verified NIP-98 header. Outside dev-bearer builds a Bearer header is unauthenticated<br/>(solid-pod-rs-server/src/lib.rs:927), so the actor is a signing key. is_valid_did_nostr<br/>(solid-pod-rs-server/src/handlers/pay.rs:911) checks only the GET /pay/.address query<br/>(solid-pod-rs-server/src/handlers/pay.rs:881). The receipt mutators narrow an account to<br/>did:nostr with account_of (solid-pod-rs/src/payments.rs:458, :507, :601)."]
    REG -.-> N
    N2["DIVERGENCE: the whole /pay/* surface is registered with the SAME gating as<br/>/pay/.info — always on, with no payments feature flag<br/>(solid-pod-rs-server/src/lib.rs:6639)."]
    REG -.-> N2
```

- **Drift:** the README opens by saying payments are added "through explicit features" (../solid-pod-rs/README.md:3), and its payments paragraph describes deposits, withdrawals, the order book and the AMM with no caution (../solid-pod-rs/README.md:141). The `/pay/*` routes are mounted unconditionally (solid-pod-rs-server/src/lib.rs:6639). An earlier version of this panel cited a README warning against carrying value through these routes. That sentence is in neither 09ec90f nor 9b6143c.

## SP-07.15 Payment-state commits and the read-failure gap

```mermaid
flowchart TD
    LOCK["handlers take lock_payment_state: the in-process PAYMENT_STATE_LOCK,<br/>then the backend lock on key state:payments<br/>solid-pod-rs-server/src/lib.rs:225<br/>solid-pod-rs-server/src/lib.rs:212, :218"]
    BUSY["another process holds it past 30 s: LockError.Busy, 503 Retry-After 1<br/>solid-pod-rs-server/src/lib.rs:339, :377"]
    XPROC["cross-process only where the backend overrides lock_exclusive:<br/>the default returns Ok(None), FsBackend uses flock on Unix only<br/>solid-pod-rs/src/storage/mod.rs:141<br/>solid-pod-rs/src/storage/fs.rs:954"]
    READ["read_state_unchecked reads canonical state.json<br/>solid-pod-rs-server/src/handlers/pay.rs:192"]
    PARSE["successful read: parse or return error<br/>then check ledger genesis<br/>solid-pod-rs-server/src/handlers/pay.rs:195<br/>solid-pod-rs-server/src/handlers/pay.rs:182"]
    FALL["DRIFT: RESOLVED at solid-pod-rs 27e1899, only a missing state file falls back<br/>to legacy files, version zero and no pending intents<br/>solid-pod-rs-server/src/handlers/pay.rs:201"]
    ERR["any other storage error is returned as PaymentError::Store<br/>solid-pod-rs-server/src/handlers/pay.rs:199"]
    MUTATE["mutate ledger, replay, orders or exchange"]
    SAVE["commit_state: increment version and put bundled state<br/>solid-pod-rs-server/src/handlers/pay.rs:215"]
    MIRROR["write legacy mirrors best-effort afterwards<br/>solid-pod-rs-server/src/handlers/pay.rs:234"]
    INTENT["token payout stores debit plus intent before broadcast<br/>solid-pod-rs-server/src/handlers/pay.rs:1481"]
    LOCK --> READ
    LOCK -- busy --> BUSY
    LOCK -.-> XPROC
    READ -- bytes --> PARSE --> MUTATE
    READ -- not found --> FALL --> MUTATE
    READ -- other storage error --> ERR
    MUTATE --> SAVE --> MIRROR
    INTENT --> SAVE
```

- **What it shows:** bundled state prevents a local transition being split between authoritative ledger, replay and market files. A read outage no longer selects stale mirrors: only a missing state file falls back to the legacy files, and any other storage error is returned (`solid-pod-rs-server/src/handlers/pay.rs:198-200`).
- **Why it is this way:** a single-document commit under a two-level lock. Since SP-PAR-275 two processes on one filesystem data root serialise on a Unix `flock`. Another backend gets no cross-process exclusion unless it overrides `lock_exclusive`. There is still no compare-and-swap, and the compatibility fallback covers only a missing file.
- **Debt:** recovery at solid-pod-rs-server/src/handlers/pay.rs:266 trusts explorer presence, advances a saved trail when behind and reverses a payout on 404. A missing payout receipt retains the intent. These are bounded recovery rules, not proof of finality or safe absence across explorers.
- **Invariant:** token transfer waits at most two seconds for its trail lock while holding the payment lock, then returns 503 with Retry-After at solid-pod-rs-server/src/handlers/pay.rs:1414. The existing tests establish this local bound.

## SP-07.16 Order book and AMM

```mermaid
classDiagram
    class OrderBook {
        +create_order  solid-pod-rs/src/trading.rs:183
        +list_offers  solid-pod-rs/src/trading.rs:209
        +cancel_order  solid-pod-rs/src/trading.rs:221
        +execute_swap  solid-pod-rs/src/trading.rs:243
    }
    class SellOrder {
        solid-pod-rs/src/trading.rs:148
    }
    class AmmPool {
        +new(a, b, fee_bps)  solid-pod-rs/src/trading.rs:345
        +add_liquidity  solid-pod-rs/src/trading.rs:362
        +remove_liquidity  solid-pod-rs/src/trading.rs:416
        +swap — constant product  solid-pod-rs/src/trading.rs:467
        +pool_info  solid-pod-rs/src/trading.rs:545
    }
    class Exchange {
        +get_or_create_pool  solid-pod-rs/src/trading.rs:582
        +get_pool  solid-pod-rs/src/trading.rs:595
    }
    class WebLedgerTrading {
        <<impl WebLedger>>
        +get_currency_balance  solid-pod-rs/src/trading.rs:37
        -credit_currency  solid-pod-rs/src/trading.rs:46
        -debit_currency  solid-pod-rs/src/trading.rs:90
    }
    Exchange *-- AmmPool
    OrderBook *-- SellOrder
    OrderBook ..> WebLedgerTrading
    AmmPool ..> WebLedgerTrading
    note for AmmPool "pool_key (solid-pod-rs/src/trading.rs:612) normalises the currency pair so\n(A,B) and (B,A) resolve to one pool; isqrt_u128 (:621) is the integer square\nroot the LP-share maths needs — everything is integer arithmetic, no floats\nin a value path. Per-currency credit/debit are crate-private helpers on WebLedger.\nOutside this crate the only new value is credit_by_outpoint; the public swap,\nremove_liquidity and execute_swap move value through those helpers, and the\npublic refund (solid-pod-rs/src/payments.rs:557) and reverse_payout (:536) restore it."
```

## SP-07.18 ADR-2008 — completed port and unfinished ledger authority

```mermaid
flowchart TD
    PORT["implemented: rust-bitcoin primitives and golden parity D1/D2<br/>solid-pod-rs/src/bitcoin_tx.rs:281<br/>solid-pod-rs/src/bitcoin_tx.rs:1244"]
    TXO["D6 stand-in deletion implemented: non-MRC20 deposit 501<br/>solid-pod-rs-server/src/handlers/pay.rs:514"]
    MRC["D3/D6 partial: MRC20 credits token units,<br/>buy and withdraw routes remain<br/>solid-pod-rs-server/src/handlers/pay.rs:725<br/>solid-pod-rs-server/src/handlers/pay.rs:1931"]
    API["D5 partial: bare credit/debit now crate-private,<br/>public receipt mutations and write_ledger remain<br/>solid-pod-rs/src/payments.rs:565<br/>solid-pod-rs/src/payments.rs:913"]
    LOCAL["D4 absent: stored local balance, no height-stamped chain view<br/>solid-pod-rs/src/payments.rs:412"]
    ATOMIC["D7 partial: bundled state, two-level lock,<br/>read-failure fallback now limited to a missing file<br/>solid-pod-rs-server/src/handlers/pay.rs:192"]
    PLAN["remaining decision: chain-resolved balance and spends,<br/>cache-only writes and coordinated consumers<br/>adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:69<br/>adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:90"]
    PORT --> TXO --> MRC --> API --> LOCAL --> ATOMIC --> PLAN
```

- **What it shows:** code has moved beyond the October implementation note, but not to a chain-derived ledger. D6's stand-in deletion is complete while its requested removal of MRC20 crediting is not. D5's old function-name grep now passes without satisfying its authority requirement.
- **Why it is this way:** this remains a proposed, partially implemented, staged decision at adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:5. The audit distinguishes landed library changes from chain activation and consumer versions.
- **Drift:** the implementation note still says bare credit/debit are public and D7 is not built at adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:161. The current code has narrowed those methods and added bundled commits, with the remaining failure in SP-07.15.
- **Open:** D8 remains unmet in the audited consumer lockfiles: VisionClaw resolves alpha.17 and the forum alpha.18. Detailed consumer source receipts and the whole-section assessment are in the dated payment audit; this topic does not certify either deployment.

## SP-07.22 Deposit credit is the net balance increase the verified trail commits

```mermaid
flowchart TD
    IN["POST /pay/.deposit -> handle_deposit<br/>solid-pod-rs-server/src/handlers/pay.rs:499"]
    SNIFF{"body_is_mrc20?<br/>solid-pod-rs-server/src/handlers/pay.rs:510"}
    R501["501 for any other authenticated body, no payment state written<br/>solid-pod-rs-server/src/handlers/pay.rs:514"]
    MRC["handle_mrc20_deposit<br/>solid-pod-rs-server/src/handlers/pay.rs:568"]
    BIND["issuer and ticker binding: accepts_issuer, else 403, wrong ticker 400<br/>solid-pod-rs-server/src/handlers/pay.rs:593"]
    ADDR["to_address is bt_address of the issuer and the caller's DID<br/>solid-pod-rs-server/src/handlers/pay.rs:624"]
    PRE["unlocked look: deposit_refusal on the ticker and the state-hash replay key<br/>solid-pod-rs-server/src/handlers/pay.rs:765"]
    NAMED["optional anchor.outpoint parsed as txid:vout, malformed is 400<br/>solid-pod-rs-server/src/handlers/pay.rs:660"]
    VER["verify_mrc20_anchor_at against the mempool client, outside the payment lock<br/>solid-pod-rs-server/src/handlers/pay.rs:669"]
    LOCK["lock_payment_state, re-read the ledger, repeat deposit_refusal<br/>solid-pod-rs-server/src/handlers/pay.rs:687<br/>solid-pod-rs-server/src/handlers/pay.rs:692"]
    OUT["replay guard over every coin at the address, then credit the verified coin<br/>solid-pod-rs-server/src/handlers/pay.rs:703"]
    CR["credit_by_outpoint(did, ticker, anchor, result.amount), commit_state<br/>solid-pod-rs-server/src/handlers/pay.rs:725<br/>solid-pod-rs-server/src/handlers/pay.rs:742"]
    AMT["amount = after - before at the deposit address, checked, above zero<br/>solid-pod-rs/src/mrc20.rs:961"]
    OPS["the tip's transfer ops must reproduce its committed balances<br/>solid-pod-rs/src/mrc20.rs:952"]

    IN --> SNIFF
    SNIFF -- no --> R501
    SNIFF -- yes --> MRC --> BIND --> ADDR --> PRE --> NAMED --> VER --> LOCK --> OUT --> CR
    VER -.-> OPS --> AMT

    N["INVARIANT: the credited amount is result.amount from the verified trail, never a figure the caller sent.<br/>A self-transfer or a round trip nets to nothing and is refused.<br/>solid-pod-rs/src/mrc20.rs:257"]
    AMT -.-> N
    N2["INVARIANT: the network read is the slow step, so it runs without the payment lock, and every replay<br/>check is repeated under the lock before the credit is committed.<br/>solid-pod-rs-server/src/handlers/pay.rs:687"]
    LOCK -.-> N2
    N3["TENSION: the anchor network still comes from the body and defaults to testnet4, so the<br/>configured mempool endpoint bounds the chain, not the code.<br/>solid-pod-rs-server/src/handlers/pay.rs:610"]
    VER -.-> N3
```

- **What it shows:** the deposit path that SP-07.17 described as proven only by caller-supplied strings now requires the full canonical trail and credits the net increase the trail itself commits to the caller's address, to the ticker balance and never the satoshi balance (`solid-pod-rs-server/src/handlers/pay.rs:771`).
- **Why it is this way:** the d7a04bc commit made the credit follow the proof, not the request; `total_transferred_to` still reports the gross op sum but now returns `Option<u64>` (`solid-pod-rs/src/mrc20.rs:257`) and the credit uses the net figure. The stand-in deletion of ADR-2008 D6 (501 for non-MRC20 bodies) is unchanged.
- **Open:** ADR-2008 D4 and D8 are not touched by this commit, so SP-07.18 still holds. The route tests at `solid-pod-rs-server/tests/pay_mrc20_routes.rs` were not run for this review; the claims above are source tracing at d7a04bc.
