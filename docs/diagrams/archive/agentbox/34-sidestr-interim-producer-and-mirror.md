---
id: AB-34
title: The supervised producer, mirror and faucet — announce, the mirror trust rule, and relays as the registry
area: agentbox
governing:
  - ../project/agentbox/docs/PROTOCOL-registry.md
  - ../project/agentbox/docs/BASELINE-container.md
adrs: [ADR-2098, ADR-2101, ADR-2103, ADR-2105, ADR-2112, ADR-2122]
sources:
  - ../project/agentbox/config/sidechain/run-producer.sh
  - ../project/agentbox/config/sidechain/mirror-sync.sh
  - ../project/agentbox/config/sidechain/run-faucet.sh
  - ../project/agentbox/config/sidechain/README.md
  - ../project/agentbox/config/sidechain/upstream-pins
  - ../project/agentbox/config/sidechain/dreamlab/chain.json
  - ../project/agentbox/lib/sidestr-upstream.nix
  - ../project/agentbox/config/role-accounts.json
  - ../project/agentbox/config/lib/role-custody.sh
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/services/agentbox-manifest/src/role_accounts.rs
  - ../project/agentbox/crates/sidestr/README.md
  - ../project/agentbox/docs/PROTOCOL-registry.md
  - ../project/agentbox/docs/proposals/sovereign-settlement.md
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/flake.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/management-api/lib/system-manifest.js
  - ../project/agentbox/management-api/lib/sidestr-spend-key.js
  - ../project/agentbox/management-api/lib/uris.js
  - ../project/agentbox/docs/adr/ADR-2103-parent-chain-and-header-profile-are-configuration-behind-the-p21-gate.md
  - ../project/agentbox/docs/adr/ADR-2101-federation-topology-and-key-separation.md
  - ../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md
verified_commit: 1ea5494a1a9eca5e8da62a3f7db7354970b1c0f2
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (elsewhere): the private `sidestr-estate` repository runs the producer, mirror and faucet (`config/sidechain/run-producer.sh`, `mirror-sync.sh`, `run-faucet.sh`)."
---

## For developers

Since `d0fa1b80b` (2026-09-30) the chain is supervised. `[sidechain]` in `agentbox.toml` bakes three supervisord programs, all REBUILD-class: `sidestr-producer` runs `run-producer.sh`, `sidestr-mirror` runs `mirror-sync.sh`, which pushes the block file into a Git checkout, because GitHub's raw file endpoint already serves open CORS and Range requests, which is all a mirror is, without starting a Pages build for every block (`mirror-sync.sh:4-6`), and `sidestr-faucet` runs `run-faucet.sh`, which pays DREAM and testnet sats to the forum's member wallets through the baked `sidestr-agent`. Each further sealed chain is a `[sidechain.<name>]` table that bakes its own `-<name>` trio from the same runners (`config/sidechain/README.md:167-177`); the first, `sidestr:dreamlab-txbt4`, has its own table `enabled = true` beside BLAKE2b testnet4 (`agentbox.toml:2046`). The children apply only with the parent gate on, both in the Nix bake (`flake.nix:425-426`, `flake.nix:440`) and in the catalogue's state word (`system-manifest.js:475-479`), and the parent gate ships **true** again. The manifest had paused the whole chain after an ENOSPC block-persistence failure; the validated prefixes were recovered and the spec pin moved to `2fd6114` (upstream PR #32), after which an append or index-write failure latches `SIDING_PERSISTENCE_FAILED` and the producer exits before advertising or extending an unsaved tip, which prevents further damage but repairs nothing (`agentbox.toml:2029-2030`, `config/sidechain/README.md:150-154`). The bake also applies `patches/peg-script.patch`, a CLI-only change that keeps single-signer peg announcements, and records it in `.pin-patches` (`lib/sidestr-upstream.nix:98-100`, `config/sidechain/README.md:163-165`). Custody X-1 step 1 (ADR-2122, 2026-10-03) changed two things here. The producer no longer runs the upstream JS engine out of workspace checkouts: by default it runs a read-only `/nix/store` bake of the commits in `upstream-pins` (`lib/sidestr-upstream.nix`), whatever `[security].role_isolation` says, and a workspace checkout runs only under `SIDESTR_ALLOW_UNPINNED=1` (AB-34.1). And with `[security].role_isolation = true` the producers and faucets become role programs under their own uids, reading their keys from root-delivered copies under `/run/secrets/<role>/` (AB-34.6; the mechanism is AB-36). The flag ships off. There is still no registry to register with: the relays are it, and the five `sidestr-*` crates that read and verify this wire moved out of this repository on 2026-09-23 (ADR-2112). The README still lists the native half as not built: a Rust `sidestr-node`, the loopback mirror on port 9097 behind the nip98 proxy, the `chain` and `asset` URN kinds and the kind-38420 binding (`config/sidechain/README.md:190-194`). The native node, loopback mirror and asset URN remain absent, but the chain URN is registered (`management-api/lib/uris.js:128`) and `management-api/lib/sidestr-spend-key.js` builds and signs the binding (AB-34.5). The producer also publishes the chain's kind-3500 chain event since SPEC 0.0.5 and the mirror syncs it (`mirror-sync.sh:9-16`).

**Drift (this topic vs agentbox since ad45e7bf8):** the `sidestr-nostr` sources cited here were in agentbox's `crates/sidestr/` at `ec60a8f14`; ADR-2112 (2026-09-23) moved the crates to `DreamLab-AI/sidestr-rs`, and agentbox keeps only the chain instance in `config/sidechain/`. The producer and mirror described here are unaffected; the crates are SR-01.

## For the business

The settlement chain is reachable by anyone, through public infrastructure the estate does not own or pay for, and it announces itself rather than being listed anywhere. Until the end of September it ran in a terminal window, and a container restart on 25 September stopped it for four days with nothing to bring it back. It is now a managed service that restarts with the container, and a third service hands new forum members a small amount of the DREAM test token and test bitcoin so their wallets have something to use. Since 3 October the code that makes blocks is fixed into the container image itself, so nothing running inside the box, an agent included, can change the rules the chain is produced by. A second chain beside a different test network, sealed at the start of October, is set up the same way. The chain had been switched off in the manifest after a disk-space failure persisting blocks; the validated blocks were recovered, the producer now stops rather than announce a block it failed to save, and the manifest switches both chains on again at this revision. A further switch, not yet turned on, moves the chains' signing and treasury keys under accounts of their own. It is not complete: the stored copies of those keys are still readable from inside the box. It is still a test chain: nothing on it carries real value, and the parts that would let it hold real value are designed but not built.

## AB-34.1 The supervised producer, and what it refuses to start without

```mermaid
flowchart TB
    subgraph sup["supervisord, baked only when [sidechain].enabled - flake.nix:3367-3391"]
        SP["[program:sidestr-producer] runs run-producer.sh with --announce-mirror<br/>from [sidechain].announce_mirror - flake.nix:3378-3379, agentbox.toml:2031"]
        SR["autorestart, but startretries 5 then FATAL: a failed start means<br/>a pin to fix, not a restart loop - flake.nix:3372-3375, flake.nix:3385"]
        SP --> SR
    end
    subgraph bake["The bake - lib/sidestr-upstream.nix"]
        B1["spec, schema, blaketestnode fetched from GitHub at the pinned revs<br/>lib/sidestr-upstream.nix:81"]
        B2["evaluation THROWS when a rev here disagrees with upstream-pins<br/>lib/sidestr-upstream.nix:73-79"]
        B3["each directory records .pin-commit at build time<br/>lib/sidestr-upstream.nix:93-97"]
        B3P["patches/peg-script.patch applied with --fuzz=0 to the spec tree,<br/>provenance in .pin-patches<br/>lib/sidestr-upstream.nix:98-100"]
        B4["linked at /opt/agentbox/sidestr/upstream when [sidechain].enabled<br/>flake.nix:2310-2316"]
        B3O["OPEN: the spec pin moved to 2fd6114 (PR #32) and the upstream-pins rule asks for a<br/>produced block first; ADR-2103 records it was not verifiable from the container<br/>config/sidechain/upstream-pins:5-8, ADR-2103-parent-chain-and-header-profile-are-configuration-behind-the-p21-gate.md:658"]
        B1 --> B2 --> B3 --> B3P --> B3O --> B4
    end
    subgraph pick["Which upstream runs - run-producer.sh:83-107"]
        D{"SIDESTR_ALLOW_UNPINNED equals 1?<br/>run-producer.sh:84"}
        BK["DEFAULT, flag on or off: the bake at SIDESTR_UPSTREAM_BAKED<br/>run-producer.sh:98"]
        BK1["refuse when SIDESTR_UPSTREAM names a checkout - run-producer.sh:97<br/>refuse when no bake ships - run-producer.sh:99"]
        BK2["refuse a stale bake: .pin-commit differs from upstream-pins<br/>run-producer.sh:100-103"]
        BK3["refuse when ANY file in the bake is writable by the producer's user<br/>run-producer.sh:106-107"]
        UN["override: the workspace checkout SIDESTR_UPSTREAM, at any commit<br/>run-producer.sh:85"]
        UN1["logs SIDESTR-UNPINNED every start, naming each directory off its pin<br/>or with uncommitted edits - warns, never refuses<br/>run-producer.sh:86-93"]
        UN2["DEBT: while the override is set, the exposure the bake closed is back,<br/>a dirty checkout runs, and nothing bounds how long it stays set<br/>run-producer.sh:87-93"]
        UN1 --> UN2
        D -->|no| BK --> BK1 --> BK2 --> BK3
        D -->|yes| UN --> UN1
    end
    subgraph pre["Preflight: every one of these must be readable or it exits 1 - run-producer.sh:109-110"]
        P1["the signer key, default /var/lib/agentbox/secrets/sidestr-NAME.key<br/>run-producer.sh:70"]
        P2["the parent RPC credential, default sidestr-tbtc4.cookie<br/>run-producer.sh:71"]
        P3["the sealed chain document - run-producer.sh:69"]
        P4["siding.mjs, the schema kernel and blaketestnode inside the chosen tree<br/>run-producer.sh:109"]
    end
    subgraph gates["Then, before any block"]
        G1["an evm-rule chain is refused on a bake with no ethereumjs<br/>run-producer.sh:112-116"]
        G2["ADR-2103 D3: the document's parent must equal the manifest's<br/>run-producer.sh:121-123"]
        G3["ADR-2103 D3a: beside a BLAKE2b parent, the block at the fork height<br/>must be the fork hash - run-producer.sh:129-145"]
    end
    sup --> pick
    bake --> BK
    pick --> pre --> gates
    gates --> EXEC["exec node siding.mjs produce<br/>run-producer.sh:167-173"]
    subgraph args["What it is told"]
        A1["port 3450 on loopback, block every 600 s,<br/>10 s with transactions - run-producer.sh:77-78, run-producer.sh:170"]
        A2["five default public relays: nos.lol, damus, primal,<br/>nostr.mom, oxtr.dev - run-producer.sh:79"]
        A3["parent RPC on the LAN testnet4 node, credential by<br/>FILE, scanned from the funding height, paid from<br/>wallet sidestr-peg - run-producer.sh:72-74"]
        A4["--announce-mirror publishes the kind-33333 tip after<br/>every block - sidechain/README.md:123"]
    end
    EXEC --> args
    subgraph rule["The convention the wrapper keeps"]
        R["keys and RPC credentials are FILES under<br/>/var/lib/agentbox/secrets, never arguments<br/>run-producer.sh:7"]
    end
    pre --> rule
```

**Tension (BASELINE proposed section vs flake.nix):** the proposed supervised set gates `sidestr-producer` on `[sidechain.signer].enabled` and gives `[sidechain].enabled` to a `sidestr-node` on loopback port 9097 (`../project/agentbox/docs/BASELINE-container.md:454-455`); as built, `[sidechain].enabled` gates the JS producer itself and there is no `sidestr-node` (`../project/agentbox/flake.nix:3367-3391`). ADR-2103's 2026-09-30 amendment approves the interim shape without amending that table (`../project/agentbox/docs/adr/ADR-2103-parent-chain-and-header-profile-are-configuration-behind-the-p21-gate.md:233-237`).

**Invariant:** the producer never learns a secret from its command line — the key and the parent credential are paths, checked for readability before `exec` and passed as `--key-file` and `--parent-cookie` (`../project/agentbox/config/sidechain/run-producer.sh:109-110`, `../project/agentbox/config/sidechain/run-producer.sh:169`, `../project/agentbox/config/sidechain/run-producer.sh:172`).

**Invariant:** the producer executes only consensus code its own user cannot modify, with `[security].role_isolation` on or off: the default tree is the read-only bake, a bake any file of which is writable by the running user is refused, and a workspace checkout runs only under the explicit `SIDESTR_ALLOW_UNPINNED=1` override (`../project/agentbox/config/sidechain/run-producer.sh:9-16`, `../project/agentbox/config/sidechain/run-producer.sh:96-106`). This resolves the earlier exposure that the producer ran devuser-writable checkouts whose pin check a dirty working tree passed. And the upstream code this chain runs is a fact of this repository, not of the host — `upstream-pins` names one commit per directory, `lib/sidestr-upstream.nix` bakes exactly those commits and Nix evaluation fails when the two disagree, and a stale bake is refused at start (`../project/agentbox/config/sidechain/upstream-pins:1-7`, `../project/agentbox/lib/sidestr-upstream.nix:73-78`, `../project/agentbox/config/sidechain/run-producer.sh:100-103`).

**Tension (upstream-pins rule vs its own bump):** the file's rule is to bump a line only after the chain has been restarted and a block produced on that commit (`../project/agentbox/config/sidechain/upstream-pins:5-7`); the `blaketestnode` line was bumped on 2026-10-01 as an "operator-accepted active development head", a reason that is acceptance rather than a produced block (`../project/agentbox/config/sidechain/upstream-pins:10`, commit `47e187934`). The bake now carries that same commit, so the acceptance is baked into the image as well (`../project/agentbox/lib/sidestr-upstream.nix:58-62`).

## AB-34.2 The announcement and the mirror trust rule

```mermaid
sequenceDiagram
    autonumber
    participant PR as the producer<br/>config/sidechain/run-producer.sh:167
    participant RL as five public relays<br/>config/sidechain/run-producer.sh:79
    participant CL as a client that knows only the chain id
    participant MI as the mirror<br/>config/sidechain/mirror-sync.sh:4

    PR->>RL: after every block, a kind-33333 tip<br/>docs/PROTOCOL-registry.md:170, sidechain/README.md:123
    Note over RL: a client asking for kind 33333 tagged t equals sidestr<br/>lists every chain that has announced<br/>sidechain/README.md:123-125
    CL->>RL: ask for the chain's announcement
    RL-->>CL: the event
    CL->>CL: verify the signature first, decode second,<br/>then trust a mirror only when its own signer<br/>matches the announcement's author
    CL->>MI: read the mirror's chain.json
    MI-->>CL: the document, with its signer
    alt the document's signer is the announcement's author
        CL->>CL: accept the mirror
        CL->>MI: hold it to the announcement: the header at its tip<br/>must be the announced one
        Note over CL,MI: it may be BEHIND but never AHEAD of the signer,<br/>which is lying
    else it is not
        CL->>CL: refuse
    end
    Note over CL: EXTERNAL - this verification and mirror-trust logic<br/>is sidestr-nostr, moved with its history to<br/>DreamLab-AI/sidestr-rs on 2026-09-23<br/>crates/sidestr/README.md, docs/BASELINE-container.md:31
```

**Invariant:** kind 33333 is an addressable chain tip, filterable by `#d`, owned externally by the sidestr spec, not by this repository; since SPEC 0.0.5 its `e` tag carries the chain event's id (`../project/agentbox/docs/PROTOCOL-registry.md:170`).

**EXTERNAL:** the signature-before-decode check and the mirror trust rule this diagram depicts are implemented in the `sidestr-nostr` crate, which this repository no longer hosts — it moved with its full history to [DreamLab-AI/sidestr-rs](https://github.com/DreamLab-AI/sidestr-rs) on 2026-09-23 (`../project/agentbox/crates/sidestr/README.md:5-6`, `../project/agentbox/docs/BASELINE-container.md:31`, ADR-2112); the only sidestr-rs code the image now carries is the standalone `sidestr-agent` binary the faucet runs, baked from a pinned revision (AB-34.3). The pattern is still load-bearing for this repository's producer and mirror; its source can no longer be cited by `path:line` from here.

## AB-34.3 The mirror loop and the faucet, both children of the producer

```mermaid
sequenceDiagram
    autonumber
    participant SV as supervisord<br/>agentbox/flake.nix:3396
    participant M as mirror-sync.sh<br/>config/sidechain/mirror-sync.sh:69
    participant P as the producer on loopback port 3450<br/>config/sidechain/mirror-sync.sh:31
    participant S as the block file directory<br/>config/sidechain/mirror-sync.sh:29-30
    participant G as a Git checkout, served by GitHub's raw endpoint
    participant F as run-faucet.sh<br/>config/sidechain/run-faucet.sh:73

    Note over SV: [program:sidestr-mirror] is baked only when [sidechain].mirror AND enabled<br/>(flake.nix:425, flake.nix:3392-3397), and the catalogue reports a child off when its parent is off<br/>(management-api/lib/system-manifest.js:478-479)
    SV->>M: mirror-sync.sh mirror_checkout 120 (flake.nix:3397, agentbox.toml:2033)
    loop every 120 s by default (mirror-sync.sh:37)
        M->>P: curl chain.json with a 10 s cap
        alt it answered
            P-->>M: the served document, moved into place atomically<br/>config/sidechain/mirror-sync.sh:69-70
        else it did not
            Note over M: keep the previous copy, do not fail the loop
        end
        M->>S: copy blocks.dat and blocks.json (mirror-sync.sh:72)
        M->>S: copy chain-event.json, the kind-3500 document event, only into<br/>a checkout that has none (mirror-sync.sh:40-64)
        Note over M: INVARIANT: a published chain event is never replaced, a chain's hash<br/>never changes, a different event is refused and logged (mirror-sync.sh:56-64)
        opt any mirrored file changed or is untracked (mirror-sync.sh:76)
            M->>G: read the tip height out of blocks.json with jq, then add and<br/>commit ONLY those files as mirror tip N (mirror-sync.sh:77-79)
        end
        opt the branch is ahead of its upstream (mirror-sync.sh:83)
            M->>G: push, and report synchronized, or push failed and will retry<br/>(mirror-sync.sh:84-85)
        end
    end
    Note over G: the raw file endpoint serves them with open CORS and Range requests,<br/>which is ALL a mirror is, with no Pages build per block<br/>(mirror-sync.sh:4-6, sidechain/README.md:126-128)
    SV->>F: [program:sidestr-faucet] when [sidechain].faucet AND enabled (flake.nix:426, flake.nix:3409-3414)
    F->>P: wait on GET tip every 15 s, so boot does not burn supervisor retries<br/>(run-faucet.sh:65-68)
    F->>F: for the dreamlab chain, exec sidestr-agent faucet — 1000 DREAM and 2000 sats per script per 24 h<br/>(agentbox.toml:2036-2037), 20 grants an hour, answering kind-23501 requests<br/>(run-faucet.sh:71-77, run-faucet.sh:5-8)<br/>a BLAKE2b-parent chain such as txbt4 runs the nostr-bbs-sidestr-admin faucet instead (run-faucet.sh:7-10)
```

**Invariant:** a commit whose push failed is retried on the next pass even when the producer has made no new block, because the retry keys on the branch being ahead of its upstream, not on a changed file (`../project/agentbox/config/sidechain/mirror-sync.sh:81-86`).

**Debt:** the mirror is a public git repository rather than the specified loopback port 9097 behind the nip98 proxy at `/chain/`, and the script says so in its own header (`../project/agentbox/config/sidechain/mirror-sync.sh:6-7`, `../project/agentbox/docs/BASELINE-container.md:454`).

**Tension (secrets convention vs the faucet), narrowed by custody:** the producer's convention is that keys are files under `/var/lib/agentbox/secrets` (`../project/agentbox/config/sidechain/run-producer.sh:7`). The role table now follows it for the faucet: the treasury key's source is the volume copy, with the workspace file named only as its legacy twin (`../project/agentbox/config/role-accounts.json:79`), and under `[security].role_isolation` the faucet uid reads a root-delivered 0400 copy of it (`../project/agentbox/config/lib/role-custody.sh:321`). With the flag off, which is how it ships, the faucet still defaults to, and the live manifest still sets, the workspace path (`../project/agentbox/config/sidechain/run-faucet.sh:27`, `../project/agentbox/agentbox.toml:2035`), and the migrate step copies that legacy file once and never deletes it, so a spend-capable key stays on the host-visible bind in both modes until a manual purge (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:318-321`).

## AB-34.4 The kind plane as built, and the band it moved into

```mermaid
flowchart TB
    subgraph ext["EXTERNAL, owned by the sidestr spec - docs/PROTOCOL-registry.md:165-173"]
        E0["3500 chain document, regular and immutable: its event id IS<br/>the chain's hash since SPEC 0.0.5 - PROTOCOL-registry.md:165"]
        E1["23500 transaction, throwaway key per event; 23501 faucet,<br/>testnet only, compiled out for mainnet variants<br/>PROTOCOL-registry.md:166-167"]
        E2["23510 to 23514, the level-2 signing round, only on<br/>signer instances - PROTOCOL-registry.md:169"]
        E3["33333 tip filterable by d, e is the chain event id; 33500 rule document;<br/>33501 genesis document, pre-0.0.5 chains only - PROTOCOL-registry.md:170-172"]
        E4["33502 DUAL-SCHEMA: peg record or desk pledge - decoder<br/>returns PegRecord, Pledge or Ambiguous, never guesses<br/>PROTOCOL-registry.md:173"]
    end
    subgraph est["agentbox's own, from the 38400 to 38499 band"]
        B1["38420 sidestr-account-binding: addressable, d is chain hash and<br/>did hex, content the spend pubkey, an INDEPENDENT key minted<br/>beside k_id, signed by k_id - PROTOCOL-registry.md:174"]
        B2["38421 to 38425 the settlement domain events, same band,<br/>same record - PROTOCOL-registry.md:175"]
    end
    MOVE["The earlier 38110 allocation sat inside the agent-response<br/>reservation and MOVED to 38420 under ADR-2105. Nothing<br/>outside this repo moves to accommodate it<br/>PROTOCOL-registry.md:174"]
    est --> MOVE
    B1 --> SEP["k_id signs the binding only and never spends or signs blocks<br/>docs/proposals/sovereign-settlement.md:170-172"]
    SEP --> DR["DRIFT: PRD-024 still derives k_spend and k_sign from k_id by derive_subkey<br/>sovereign-settlement.md:171-173, the registry row since the 2026-10-02<br/>ADR-2097 D3 amendment says independent, never derived - PROTOCOL-registry.md:174"]
    ext --> PROV["the EXTERNAL classification is load-bearing: upstream states<br/>its field names, kinds and document shapes are provisional,<br/>and an upstream change is ADR-2098's review trigger<br/>PROTOCOL-registry.md:182-186"]
    ext --> RS["the code that encodes and decodes every kind above moved<br/>with its history to DreamLab-AI/sidestr-rs on 2026-09-23;<br/>agentbox hosts the chain instance, not the crates<br/>crates/sidestr/README.md"]
```

**Invariant:** the binding's `d` tag must name the event's own author, because the identity key is what signs it (`../project/agentbox/docs/PROTOCOL-registry.md:174`, `../project/agentbox/docs/proposals/sovereign-settlement.md:170-173`).

**Drift (AB-31.7 and AB-31.8 vs the registry):** those diagrams record the account binding as kind `38110` allocated from the `38106`-`38201` range, which was true at their declared revision and is not true now — ADR-2105 moved it to `38420` (`../project/agentbox/docs/PROTOCOL-registry.md:174`).

## AB-34.5 Supervised against specified

> **Superseded** by AB-34.7 at 1ea5494 (frozen at 59b1aca).

```mermaid
flowchart TB
    subgraph now["Running, status 2026-09-30 - sovereign-settlement.md:337"]
        N1["upstream JS producer under supervisord, running the read-only<br/>bake of upstream-pins - config/sidechain/run-producer.sh:9-16"]
        N2["announcing kind 33333 to five public relays;<br/>block 594 reached 5 of 5 and the mirror"]
        N3["Git mirror announced as raw.githubusercontent.com/DreamLab-AI/sidestr-dreamlab/main<br/>agentbox.toml:2031, sidechain/README.md:118"]
        N4["the relays ARE the registry - sidechain/README.md:123-125"]
        N5["the DREAM faucet for member wallets, sidestr-agent baked from a<br/>pinned sidestr-rs revision - sidechain/README.md:119"]
        N6["Level 2 usable, per the 2026-09-22 row: sidestr-round 0.1.0 cosign<br/>co-signs with the JS signers live - sovereign-settlement.md:336"]
    end
    subgraph spec["Specified, and not built - sidechain/README.md:190-194"]
        S2["a native sidestr-node; the producer is still upstream's JS engine"]
        S3["the mirror on loopback port 9097 behind the nip98 proxy<br/>at /chain/"]
        S4["the chain and asset URN kinds"]
        S5["DRIFT: the kind-38420 account binding is listed here but IS built -<br/>management-api builds and signs it with k_id<br/>sidestr-spend-key.js:33, sidestr-spend-key.js:94-110; PROTOCOL-registry.md:174"]
        S2 ~~~ S3 ~~~ S4 ~~~ S5
    end
    subgraph next["The second chain - sealed 2026-10-02, table enabled, parent gate on"]
        X1["sidestr:dreamlab-txbt4 beside BLAKE2b testnet4, its own table,<br/>port 3451, its own mirror repository and faucet<br/>agentbox.toml:2039-2046, sidechain/README.md:179-185"]
        X2["table enabled = true (agentbox.toml:2046) and [sidechain].enabled = true dominates it<br/>(agentbox.toml:2030, flake.nix:440), so the -dreamlab-txbt4 trio is baked;<br/>the table gate also dominates its own mirror and faucet - sidechain/README.md:172-173"]
        X3["NOT ANCHORED: checkpoint_every = 0 (owner SC5)<br/>agentbox.toml:2063"]
        X4["DRIFT: PRD-024 open question 19 still calls this chain proposed and<br/>blocked on a BLAKE2b node - sovereign-settlement.md:527-530"]
        X1 --> X2 --> X3
        X1 --> X4
    end
    now --> GAP["The chain is now inside the container's supervision and its<br/>manifest, but not its ingress - see AB-32.5 for the schema"]
    spec --> GAP
    next -.-> spec
    GAP --> FED["OPEN: ADR-2101 rewritten 2026-10-02 - each client runs its own root,<br/>sealed only by its own signers, nested under sidestr:dreamlab for pegs alone,<br/>no DreamLab key in it - ADR-2101-federation-topology-and-key-separation.md:40-48<br/>the set above runs one root, sidestr:dreamlab on tbtc4, chain.json:2-4;<br/>nothing here says where a client root runs or declares its parent link,<br/>and the stage needs the client able to drop that link - ADR-2101-federation-topology-and-key-separation.md:45-47"]
```

**Drift (the 2026-09-30 "Running" set vs the manifest):** the Running box is a status row dated 2026-09-30, not the current manifest. In between, `[sidechain].enabled` was paused after the ENOSPC block-persistence failure; it now ships `true` again with the comment "Recovered validated prefixes after ENOSPC; spec PR #32 halts on persistence failure", and it dominates producers, mirrors, faucets and poker citizens (`../project/agentbox/agentbox.toml:2029-2030`, `../project/agentbox/flake.nix:424-426`). The second chain's own table says `enabled = true` and "live 2026-10-03" (`../project/agentbox/agentbox.toml:2046`), so with the parent gate on both producers are baked. The mirror wording drifted: the mirror moved from GitHub Pages to a plain Git checkout read through the raw file endpoint, and both `announce_mirror` values now name `raw.githubusercontent.com` (`../project/agentbox/agentbox.toml:2029-2030`, `../project/agentbox/agentbox.toml:2057`, `../project/agentbox/config/sidechain/README.md:118`). Three places still say Pages: the baked supervisor comment, the runner's `PAGES` variable and prompt, and the txbt4 README row (`../project/agentbox/flake.nix:3390`, `../project/agentbox/config/sidechain/mirror-sync.sh:37`, `../project/agentbox/config/sidechain/README.md:183`). The README now says the txbt4 table ships `enabled = true`, live since 2026-10-03, but its `agentbox.toml:2044` pointer lands on the comment two lines above the key, and that comment still says the table is off until the lead starts it while the table sets it true (`../project/agentbox/config/sidechain/README.md:188`, `../project/agentbox/agentbox.toml:2042-2044`, `../project/agentbox/agentbox.toml:2046`). The README's faucet row says 100 DREAM and 1,000 sats per grant, the runner's defaults, while the manifest pays 1,000 and 2,000 (`../project/agentbox/config/sidechain/README.md:119`, `../project/agentbox/agentbox.toml:2036-2037`). And its not-built list still names the kind-38420 binding, which the registry row records as built in `management-api/lib/sidestr-spend-key.js` (`../project/agentbox/config/sidechain/README.md:194`, `../project/agentbox/docs/PROTOCOL-registry.md:174`, `../project/agentbox/management-api/lib/sidestr-spend-key.js:94-110`).

**Open:** none of the four pieces still specified has a landing date; PRD-024's 2026-09-30 status row lists them as "not yet" beside the supervised set (`../project/agentbox/docs/proposals/sovereign-settlement.md:337`).

## AB-34.6 Chain programs under role isolation — both modes

```mermaid
flowchart TB
    FLAG{"[security].role_isolation<br/>ships false - agentbox.toml:2616"}
    subgraph off["Flag off - today's /etc/supervisord.conf"]
        O1["sidestr-producer, -faucet and their -NAME twins run user=devuser<br/>flake.nix:3380, flake.nix:3415, flake.nix:3487"]
        O2["key, parent credential and treasury key read straight from<br/>their at-rest paths by devuser - run-producer.sh:70-71, run-faucet.sh:27"]
        O3["state, block file and faucet ledger under WORKSPACE<br/>run-producer.sh:62, run-faucet.sh:28;<br/>refuses to start when the custody copy is ahead, run-producer.sh:63-65"]
        O1 --> O2 --> O3
    end
    subgraph on["Flag on - /etc/supervisord.roles.conf, derived at build"]
        R1["isolate rewrites only user= and environment= of each role program<br/>role_accounts.rs:967, role_accounts.rs:1011"]
        R2["sidestr-producer as ab-sidestr-dreamlab uid 964, the txbt4 producer<br/>as ab-sidestr-dreamlab-txbt4 uid 967 - role-accounts.json:64-72, role-accounts.json:83-91"]
        R3["sidestr-faucet as ab-faucet-dreamlab uid 966, its txbt4 twin uid 968;<br/>965 skipped, the host docker gid - role-accounts.json:74-80, role-accounts.json:93-99"]
        R4["SIDESTR_KEY, SIDESTR_PARENT_COOKIE, SIDESTR_FAUCET_KEY now name<br/>/run/secrets/ROLE/signer.key, parent.credential, treasury.key<br/>role_accounts.rs:1004"]
        R5["the program's own environment value, when it sets one, is the<br/>at-rest source the boot copies from - role_accounts.rs:982-987"]
        R6["boot copies each source to a 0400 file owned by the role<br/>config/lib/role-custody.sh:321"]
        R7["INVARIANT: the at-rest copy is role-only too - the secrets volume root<br/>is skipped by the devuser chown, entrypoint-unified.sh:565, and ab_custody_migrate,<br/>called at entrypoint-unified.sh:740, hands each copy to its role 0400, role-custody.sh:556"]
        R8["state on the agentbox-events volume, role-owned 2750 dirs seeded once<br/>run-producer.sh:56-59, run-faucet.sh:38-40, role-accounts.json:167-196"]
        R6 --> R7
        R6 --> R8
        R1 --> R2 --> R4
        R1 --> R3 --> R4
        R4 --> R5 --> R6
    end
    subgraph same["Unchanged in both modes"]
        U1["sidestr-mirror stays devuser: it holds none of the chain's keys<br/>flake.nix:3398"]
        U2["the producer runs the read-only bake either way<br/>run-producer.sh:15-16"]
    end
    FLAG -->|false| off
    FLAG -->|true| on
    off --> same
    on --> same
```

**Invariant (role isolation vs the at-rest copies):** under the flag both copies of a chain's key are role-only. The runtime copy is a 0400 file owned by its role under `/run/secrets/<role>/` (`../project/agentbox/config/role-accounts.json:64-99`, `../project/agentbox/config/lib/role-custody.sh:321`). The at-rest copy is too: the boot skips the devuser chown of the secrets volume root when the flag is on (`../project/agentbox/config/entrypoint-unified.sh:565`) and calls `ab_custody_migrate` (`../project/agentbox/config/entrypoint-unified.sh:740`) on the `atrest`/`atrestdir` rows that `role-accounts isolate` derives from the table (`../project/agentbox/services/agentbox-manifest/src/role_accounts.rs:1066-1083`). `ab_custody_migrate` (`../project/agentbox/config/lib/role-custody.sh:447`) hands each copy to its role at 0400 (`../project/agentbox/config/lib/role-custody.sh:556`) and the volume dir to root 0700 (`../project/agentbox/config/lib/role-custody.sh:567`). "A chain's key is readable only by its producer" therefore holds under the flag, for every copy except the legacy workspace twins, which stay devuser-readable by design (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:318-321`). With the flag off, which is how it ships (`../project/agentbox/agentbox.toml:2616`), every chain program runs as devuser anyway (`../project/agentbox/flake.nix:3380`, `../project/agentbox/flake.nix:3415`) and `ab_custody_revert` hands any migrated copy back (`../project/agentbox/config/entrypoint-unified.sh:742`).

**Invariant (chain state under custody):** under the flag a role program's HOME is on the tmpfs, so the producer, mirror and faucet default their state to the agentbox-events volume instead of the workspace (`../project/agentbox/config/sidechain/run-producer.sh:56-59`, `../project/agentbox/config/sidechain/mirror-sync.sh:29-30`, `../project/agentbox/config/sidechain/run-faucet.sh:38-40`). The role table declares those directories, owned by each role with group devuser 2750 and seeded once from the workspace state (`../project/agentbox/config/role-accounts.json:167-196`). With the flag off the producer refuses to start when the custody copy has outgrown the workspace copy (`../project/agentbox/config/sidechain/run-producer.sh:63-65`), and the faucet likewise (`../project/agentbox/config/sidechain/run-faucet.sh:42-44`), which covers a rollback after blocks or grants were made under the flag. ADR-2122 now records W4 as built and the `ab-sidestr-read` group as unneeded (`../project/agentbox/docs/adr/ADR-2122-role-service-accounts-run-secrets-and-the-identity-port.md:339-341`).

## AB-34.7 The txbt4 manifest wording after 469e553 — one drift closed, three remain

```mermaid
flowchart TB
    SET["[sidechain.dreamlab-txbt4] enabled = true, live 2026-10-03<br/>../project/agentbox/agentbox.toml:2046"]
    CMT["comment above it: on since 2026-10-03, enabled bakes the producer, mirror and faucet<br/>../project/agentbox/agentbox.toml:2042-2044"]
    RD["README table-status sentence cites the setting by key<br/>../project/agentbox/config/sidechain/README.md:188"]
    P1["DRIFT: the mirror is a Git checkout read through raw.githubusercontent.com, but three places still say Pages<br/>../project/agentbox/flake.nix:3394, ../project/agentbox/config/sidechain/mirror-sync.sh:37, ../project/agentbox/config/sidechain/README.md:183"]
    P2["DRIFT: the README faucet row says 100 DREAM and 1,000 sats, the manifest pays 1,000 and 2,000<br/>../project/agentbox/config/sidechain/README.md:119, ../project/agentbox/agentbox.toml:2036-2037"]
    P3["DRIFT: the not-built list still names the kind-38420 binding, which the registry records as built<br/>../project/agentbox/config/sidechain/README.md:194, ../project/agentbox/docs/PROTOCOL-registry.md:174"]
    CMT -.- SET
    RD -.- SET
    SET ~~~ P1
    P1 ~~~ P2 ~~~ P3
```

- **What it shows:** of the README and manifest drifts the frozen AB-34.5 listed, agentbox 469e553 (PR #52) closed one: the comment no longer says the txbt4 table is off until the lead starts it, and the README points at the key instead of a stale line. The Pages wording, the faucet row and the not-built list are unchanged at this stamp.
- **Why it is this way:** the fix was scoped to the comments the drift report named; the other three were not in it.
