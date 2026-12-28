---
id: SR-01
title: sidestr-rs workspace, reference-oracle ladder, and live estate boundary
area: sidestr-rs
governing:
  - ../sidestr-rs/docs/adr/ADR-0001-reference-oracle-is-the-compatibility-contract.md
  - ../sidestr-rs/docs/adr/ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md
  - docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md
adrs: [ADR-2012, ADR-2096, ADR-2112]
sources:
  - ../sidestr-rs/sidestr-core/src/lib.rs
  - ../sidestr-rs/sidestr-core/src/overlays.rs
  - ../project/agentbox/config/sidechain/run-producer.sh
  - ../project/agentbox/config/sidechain/run-faucet.sh
  - ../project/agentbox/config/sidechain/dreamlab-txbt4/chain.json
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/flake.nix
  - ../project/agentbox/lib/sidestr-agent.nix
  - ../sidestr-rs/sidestr-core/Cargo.toml
  - ../sidestr-rs/sidestr-header/Cargo.toml
  - ../sidestr-rs/sidestr-wallet/Cargo.toml
  - ../sidestr-rs/sidestr-nostr/Cargo.toml
  - ../sidestr-rs/sidestr-round/Cargo.toml
  - ../sidestr-rs/sidestr-agent/Cargo.toml
  - ../sidestr-rs/sidestr-hitch/Cargo.toml
  - ../sidestr-rs/webledgers-teller/Cargo.toml
  - ../sidestr-rs/sidestr-evm/Cargo.toml
  - ../sidestr-rs/sidestr-reserve/Cargo.toml
  - ../sidestr-rs/sidestr-bridge-liquid/Cargo.toml
  - ../sidestr-rs/sidestr-round/tests/support/interop.rs
  - ../sidestr-rs/sidestr-core/tests/pegtweak.rs
  - ../sidestr-rs/Cargo.toml
  - ../sidestr-rs/README.md
  - ../sidestr-rs/.github/workflows/ci.yml
  - ../sidestr-rs/docs/adr/ADR-0001-reference-oracle-is-the-compatibility-contract.md
  - ../sidestr-rs/docs/adr/ADR-0002-keep-optional-execution-and-services-behind-crate-boundaries.md
  - docs/adr/ADR-2012-sidestr-settlement-is-ecosystem-canon.md
  - ../project/agentbox/config/sidechain/README.md
  - ../project/agentbox/config/sidechain/dreamlab/chain.json
  - ../project/docs/archive/TODO-unified-2026-09-07-to-2026-11-15.md
verified_commit: {sidestr-rs: 17da8b8e5b2c2decf94551ecb4ea47c732669214, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb, visionclaw: 4900ec60bc1ba9075343fe848c62e64434126c7e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## SR-01.4 Two supervised research chains

```mermaid
flowchart TB
    AB["agentbox supervisor<br/>../project/agentbox/flake.nix:3374"]
    AB --> P1["dreamlab / tbtc4<br/>JavaScript producer port 3450"]
    AB --> P2["dreamlab-txbt4 / txbt4<br/>JavaScript producer port 3451"]
    F1["sidestr-agent faucet"] --> P1
    F2["Forum kit<br/>nostr-bbs-sidestr-admin faucet"] --> P2
    P1 --> M1["dreamlab Git mirror loop"]
    P2 --> M2["Separate txbt4 Git mirror loop"]
    ROUTE["Faucet selected by parent family<br/>../project/agentbox/config/sidechain/run-faucet.sh:59"] -.-> F1
    ROUTE -.-> F2
```

**What it shows.** At 14:15:29 UTC on 1 November, all six named programmes were running; both producer endpoints served documents equal to their sealed checkout documents. The producers execute baked `siding.mjs`; the faucet binaries differ as the runner specifies (`../project/agentbox/config/sidechain/run-producer.sh:167`, `../project/agentbox/config/sidechain/run-faucet.sh:59`). [Runtime receipt](../../estate-review/evidence/2026-11-01/crate-boundary/runtime.json). The second table is enabled and the README now says so (`../project/agentbox/agentbox.toml:2046`, `../project/agentbox/config/sidechain/README.md:188`). **Drift:** that README line names line 2044 of the manifest, two lines above the setting, and the comment over the table still reads "Off until the lead starts it" (`../project/agentbox/agentbox.toml:2042`).

**Why it is this way.** Each chain has its own producer, mirror and faucet; the BLAKE2b family chooses the forum-kit faucet. A responding tip is not evidence of current block progress, mirror freshness, successful grants or Hitch activation. The observed producers have no checkpoint arguments, consistent with default-zero configuration (`../project/agentbox/config/sidechain/run-producer.sh:148`); historical anchoring was not inspected.

**Open:** retain separate runtime and per-capability acceptance receipts; no native Rust producer or channel lifecycle was demonstrated by this observation.
