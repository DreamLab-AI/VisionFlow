---
id: SP-19
title: Epochs, Bitcoin transactions, block anchors and trail verification
area: solid-pod-rs
governing: [../solid-pod-rs/README.md, ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md]
adrs: [ADR-2004, ADR-2007, ADR-2008]
sources:
  - ../solid-pod-rs/crates/solid-pod-rs/src/mrc20.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/blocktrail.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/bitcoin_tx.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/handlers/prov.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/mempool.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/trail_store.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/main.rs
verified_commit: 09c9c47ad910806f5f7faeaa75ff5138d4928ce8
aliases:
  SP-07.7: SP-19.1
  SP-07.10: SP-19.2
  SP-07.11: SP-19.3
  SP-07.12: SP-19.4
  SP-07.20: SP-19.5
  SP-07.21: SP-19.6
---

## SP-19.1 Epoch batching — one transaction, many commits

```mermaid
flowchart TD
    LOCK["process-local epoch lock and load pending commits<br/>solid-pod-rs-server/src/handlers/prov.rs:271"]
    DONE["remove commits named by a saved completion marker<br/>solid-pod-rs-server/src/handlers/prov.rs:279"]
    CAP{"new commit fits below 4 times epoch size?<br/>solid-pod-rs-server/src/handlers/prov.rs:296"}
    ADD["append new commit<br/>solid-pod-rs-server/src/handlers/prov.rs:297"]
    DROP["DEBT: omit new commit, still retry old batch<br/>solid-pod-rs-server/src/handlers/prov.rs:301"]
    SAVE["persist pending list before close<br/>solid-pod-rs-server/src/handlers/prov.rs:308"]
    FULL{"batch reaches epoch size?<br/>solid-pod-rs-server/src/handlers/prov.rs:309"}
    ROOT["close accumulator and anchor Merkle root<br/>solid-pod-rs-server/src/handlers/prov.rs:318<br/>solid-pod-rs-server/src/handlers/prov.rs:320"]
    RESET["on accepted anchor, reset pending list<br/>solid-pod-rs-server/src/handlers/prov.rs:326"]
    MARK["reset failed: save completed commit list<br/>solid-pod-rs-server/src/handlers/prov.rs:327"]
    FAIL["DEBT: reset and marker both failed<br/>later push can anchor again<br/>solid-pod-rs-server/src/handlers/prov.rs:335"]
    LOCK --> DONE --> CAP
    CAP -- yes --> ADD --> SAVE
    CAP -- no --> DROP --> SAVE
    SAVE --> FULL
    FULL -- no --> WAIT["return accumulated"]
    FULL -- yes --> ROOT
    ROOT -- failure --> KEEP["keep pending list and return error"]
    ROOT -- accepted --> RESET
    RESET -- failed --> MARK
    MARK -- failed --> FAIL
```

- **What it shows:** pending commits survive a failed close; a saved completion marker can repair a failed reset. The backlog limit omits new commits, including the write that triggers successful draining of a full backlog.
- **Why it is this way:** batch anchoring bounds transaction cost and retained backlog. The returned anchor is discarded here, and broadcast acceptance does not establish confirmation. Per-resource receipts still omit epoch outcomes (SP-07.5).
- **Open:** lock_path is process-local at solid-pod-rs-server/src/trail_store.rs:340. Multi-process safety, durable proof export and process-restart reconciliation are not established by the in-memory fault tests.

## SP-19.2 The rust-bitcoin transaction builder (ADR-2008 D1, landed)

```mermaid
flowchart TD
    INPUT["build_transaction: nonempty inputs, one secret key<br/>solid-pod-rs/src/bitcoin_tx.rs:281"]
    KEY["first input script decides key-path tweak<br/>xonly_of uses libsecp256k1 and still exists<br/>solid-pod-rs/src/bitcoin_tx.rs:130<br/>solid-pod-rs/src/bitcoin_tx.rs:293"]
    TX["rust-bitcoin Transaction, TxIn, TxOut and serialisation<br/>per-value money range checks<br/>solid-pod-rs/src/bitcoin_tx.rs:308<br/>solid-pod-rs/src/bitcoin_tx.rs:372"]
    HASH["SighashCache with all prevouts, SIGHASH_DEFAULT<br/>solid-pod-rs/src/bitcoin_tx.rs:340"]
    SIGN["libsecp256k1 Schnorr with zero auxiliary randomness<br/>solid-pod-rs/src/bitcoin_tx.rs:218"]
    RESULT["witnesses, computed txid, raw and unsigned hex<br/>solid-pod-rs/src/bitcoin_tx.rs:362"]
    CHECK["golden cases A/B/C and published BIP vectors<br/>solid-pod-rs/src/bitcoin_tx.rs:1263<br/>solid-pod-rs/src/bitcoin_tx.rs:1436"]
    INPUT --> KEY --> TX --> HASH --> SIGN --> RESULT
    CHECK -.-> RESULT
```

- **What it shows:** the primitive port is implemented. The xonly_of wrapper remains; the removed code is the handwritten primitive arithmetic and encoders. The golden fixtures use deterministic signing for cross-implementation equality.
- **Why it is this way:** ADR-2008 D1/D2 replaces crypto primitives with maintained libraries while retaining the transaction policy and compatibility surface. One key signs all inputs; callers must group compatible inputs, as the builder documentation states at solid-pod-rs/src/bitcoin_tx.rs:230.
- **Open:** native vector tests do not prove fee adequacy, chain acceptance, consumer activation or WASM transaction building. The write module remains native-only at solid-pod-rs/src/bitcoin_tx.rs:53.

## SP-19.3 Mempool endpoint selection (ADR-2007)

```mermaid
flowchart TD
    STATE["fresh AppState has mempool_url None<br/>solid-pod-rs-server/src/lib.rs:1036"]
    BOOT["main selects from that state field<br/>solid-pod-rs-server/src/main.rs:522"]
    LOG["log selection once per process<br/>solid-pod-rs-server/src/mempool.rs:362"]
    ENV["request client resolves environment override<br/>solid-pod-rs-server/src/mempool.rs:434"]
    DIFF["DRIFT: startup can log default testnet4<br/>while requests use explicit environment URL<br/>solid-pod-rs-server/src/mempool.rs:314"]
    INF["infer_network uses URL path and host<br/>not a chain identity query<br/>solid-pod-rs-server/src/mempool.rs:201"]
    HTTP["one base URL, default redirect policy<br/>solid-pod-rs-server/src/mempool.rs:87"]
    PRES["presence: 404 false, other errors ambiguous,<br/>any successful status true without body validation<br/>solid-pod-rs-server/src/mempool.rs:456"]
    STATE --> BOOT --> LOG
    ENV --> LOG
    BOOT -.-> DIFF
    ENV -.-> DIFF
    ENV --> INF
    ENV --> HTTP --> PRES
```

- **What it shows:** startup and request construction resolve different inputs. Once-only logging can retain the startup default. The client keeps one configured base but follows a local cross-origin redirect in the audit probe.
- **Why it is this way:** ADR-2007 rejects ordered endpoint failover. That decision does not pin redirect destinations or turn URL-based network inference into chain verification.
- **Open:** to_manifest_json at solid-pod-rs-server/src/mempool.rs:280 exposes the selection value, but a deployed queryable manifest and chain identity remain unverified.

## SP-19.4 The block anchorer

```mermaid
sequenceDiagram
    autonumber
    participant P as Caller
    participant A as MempoolBlockAnchorer
    participant S as Trail storage
    participant M as Explorer REST
    P->>A: ticker, commit state, requested network
    A->>S: process-local trail lock<br/>solid-pod-rs-server/src/mempool.rs:755
    A->>A: settle earlier intent first<br/>solid-pod-rs-server/src/mempool.rs:757
    A->>S: load trail and compare requested network<br/>solid-pod-rs-server/src/mempool.rs:761<br/>solid-pod-rs-server/src/mempool.rs:768
    A->>S: save signed transaction and proposed trail before broadcast<br/>solid-pod-rs-server/src/mempool.rs:801
    A->>M: broadcast and require expected txid<br/>solid-pod-rs-server/src/mempool.rs:815
    alt broadcast fails or returns unexpected txid
        A-->>P: pending error, intent retained<br/>solid-pod-rs-server/src/mempool.rs:817
    else accepted txid
        A->>S: save trail, then try clearing intent<br/>solid-pod-rs-server/src/mempool.rs:827
        Note over A,S: Save failure is logged, intent retained.<br/>Return still succeeds after accepted broadcast.<br/>solid-pod-rs-server/src/mempool.rs:835
        A-->>P: anchor with no block height<br/>solid-pod-rs-server/src/mempool.rs:847
    end
    Note over A,M: Later verify walks commitments using explorer data.<br/>is_intact permits unconfirmed marks.<br/>solid-pod-rs-server/src/mempool.rs:856
```

- **What it shows:** issued MRC20 trails retain their profile. Broadcast ambiguity and a failed save after acceptance have different caller outcomes; acceptance is not chain confirmation.
- **Why it is this way:** the retained intent supports retry before another advance, without refunding an accepted transaction solely because local persistence failed. Existing fixture tests cover this path.
- **Open:** settle_trail_intent validates retained transaction identity and head input at solid-pod-rs-server/src/mempool.rs:1129, then trusts the longer proposed trail at solid-pod-rs-server/src/mempool.rs:1147. The analogous git-mark metadata failure is reproduced in SP-07.20; altered MRC20 state is not freshly probed.

## SP-19.5 GitmarkAnchorer — the git-mark profile for new trails (alpha.12)

```mermaid
flowchart TD
    CALL["genesis or anchor takes process-local trail lock<br/>solid-pod-rs-server/src/mempool.rs:1410<br/>solid-pod-rs-server/src/mempool.rs:1462"]
    REC["load earlier intent and query presence<br/>solid-pod-rs-server/src/mempool.rs:1255<br/>solid-pod-rs-server/src/mempool.rs:1261"]
    CHECK["when rawHex exists, check txid and head input<br/>solid-pod-rs-server/src/mempool.rs:1276"]
    PRESENT["if unknown, resend retained raw transaction<br/>legacy without rawHex is dropped<br/>solid-pod-rs-server/src/mempool.rs:1288"]
    SAVE["if accepted and private count is behind, save proposed trail<br/>solid-pod-rs-server/src/mempool.rs:1298"]
    CLEAR["clear intent<br/>solid-pod-rs-server/src/mempool.rs:1303"]
    BUILD["new genesis or checked extension<br/>solid-pod-rs-server/src/mempool.rs:1421<br/>solid-pod-rs-server/src/mempool.rs:1478"]
    INT["save new intent before broadcast<br/>solid-pod-rs-server/src/mempool.rs:1343"]
    BC["broadcast and require expected txid<br/>solid-pod-rs-server/src/mempool.rs:1358"]
    FILES["save private trail then public proof<br/>solid-pod-rs-server/src/trail_store.rs:354"]
    RET["return accepted anchor, even after save failure<br/>solid-pod-rs-server/src/mempool.rs:1375"]
    CALL --> REC --> CHECK --> PRESENT --> SAVE --> CLEAR --> BUILD --> INT --> BC --> FILES --> RET
    BAD["DRIFT: altered proposed states can be saved and published.<br/>Transaction identity check does not bind that metadata.<br/>solid-pod-rs-server/src/mempool.rs:1011"]
    SAVE -.-> BAD
    PART["DEBT: private save succeeded, public save failed.<br/>Equal private count skips repair before clearing intent.<br/>solid-pod-rs-server/src/mempool.rs:1298"]
    CLEAR -.-> PART
```

- **What it shows:** recovery precedes a new advance. The raw transaction guard rejects a wrong txid, but the audit probe recovers altered state metadata and publishes a non-intact trail. A later extension refuses it.
- **Why it is this way:** durable intents protect against lost broadcast responses and failed private saves. Recovery uses private mark count to decide whether persistence is complete, which misses a failed public proof write.
- **Invariant:** a new extension compares the latest output with the key derived from the trail states at solid-pod-rs/src/bitcoin_tx.rs:963. That later check does not prevent recovery from first replacing stored metadata.
- **Open:** native server source contains no non-test genesis caller (SP-07.3). Full process restart, multi-process locking and external provisioning remain unverified. The fixture transport used here is not a consensus node.

## SP-19.6 The anchor walk checks the whole trail, and each mark must spend the one before

```mermaid
flowchart TD
    VMA["verify_mrc20_anchor_at — named outpoint or ordered coins<br/>solid-pod-rs/src/mrc20.rs:1049"]
    VMD["verify_mrc20_deposit — state link and transfer to the address<br/>solid-pod-rs/src/mrc20.rs:1059"]
    VTS["verify_trail_states — the full trail, genesis to tip<br/>solid-pod-rs/src/mrc20.rs:869"]
    MIN["at least 2 strings, at most MAX_TRAIL_STATES = 256<br/>solid-pod-rs/src/mrc20.rs:877<br/>solid-pod-rs/src/mrc20.rs:883"]
    CHAIN["canonical JCS, genesis seq 0, seq and prev hash-linked, one ticker<br/>solid-pod-rs/src/mrc20.rs:895<br/>solid-pod-rs/src/mrc20.rs:901<br/>solid-pod-rs/src/mrc20.rs:906"]
    TIP["last two strings equal JCS(state) and JCS(prevState)<br/>solid-pod-rs/src/mrc20.rs:917<br/>solid-pod-rs/src/mrc20.rs:920"]
    ADDR["bt_address from the portable proof, then address_utxos<br/>solid-pod-rs/src/mrc20.rs:1076<br/>solid-pod-rs/src/mrc20.rs:1080"]
    PICK["named coin only, else confirmed first, then height, then outpoint, first 4 (MAX_UTXOS_WALKED)<br/>solid-pod-rs/src/mrc20.rs:1091<br/>solid-pod-rs/src/mrc20.rs:1116"]
    WALK["verify_anchor_chain from that coin back to genesis<br/>solid-pod-rs/src/blocktrail.rs:1072"]
    LINK["a mark after genesis needs an input that spends an output committing to the previous key,<br/>read from at most 8 inputs (MAX_INPUTS_CHECKED)<br/>solid-pod-rs/src/blocktrail.rs:1121<br/>solid-pod-rs/src/blocktrail.rs:1125"]
    STOP["a mark that does not commit ends the walk, the rest is reported unreached<br/>solid-pod-rs/src/blocktrail.rs:1161"]
    OK["is_intact on the report returns the proven amount and the coin<br/>solid-pod-rs/src/mrc20.rs:1129"]
    VMA --> VMD --> VTS --> MIN --> CHAIN --> TIP --> ADDR --> PICK --> WALK --> LINK --> STOP --> OK

    N["INVARIANT: a deposit is a transfer, so a one-string trail is refused before any network read. The<br/>head address comes from the public issuer key, so anyone can fund it, but a mark after genesis<br/>must spend its predecessor, which needs the issuer secret.<br/>solid-pod-rs/src/mrc20.rs:877"]
    MIN -.-> N
    N2["CHANGED at d7a04bc: a mark with inputs is no longer linked by construction. Without a spending<br/>input that commits to the previous key the mark fails and the first input is only followed<br/>to name the bad mark.<br/>solid-pod-rs/src/blocktrail.rs:1146"]
    LINK -.-> N2
    N3["TENSION: mark 0 has no link check (links is None), and the balances of every state before the<br/>tip are read as given, only the tip's ops are replayed against them.<br/>solid-pod-rs/src/blocktrail.rs:1121<br/>solid-pod-rs/src/mrc20.rs:927"]
    TIP -.-> N3
```

- **What it shows:** `verify_mrc20_anchor` is now `verify_mrc20_anchor_at` with no named coin (`solid-pod-rs/src/mrc20.rs:1011`). The proof must be the whole trail, and the coin walked is the depositor's named outpoint or one of the first four in a fixed order, so dust cannot crowd the real anchor out.
- **Tension:** an unnamed anchor can still be outranked by earlier-confirmed dust, which the doc comment says to avoid by naming the outpoint (`solid-pod-rs/src/mrc20.rs:1041`). The remaining trust in earlier balances rests on the issuer's own spends, as noted in the diagram.
