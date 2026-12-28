---
id: VK-05
title: Browser WebAssembly default and agentbox consumption
area: visioncraft
governing:
  - ../visioncraft/skills/visioncraft/references/rust/browser-wasm.md
  - ../visioncraft/skills/visioncraft/references/ecosystem-agentbox.md
  - ../project/agentbox/docs/adr/ADR-2165-visioncraft-owns-the-portable-quality-method.md
  - ../project/agentbox/docs/developer/visioncraft-consumption.md
adrs: [ADR-2165, visioncraft:ADR-0002]
sources:
  - ../visioncraft/skills/visioncraft/references/rust/browser-wasm.md
  - ../visioncraft/skills/visioncraft/references/rust/steering.md
  - ../visioncraft/skills/visioncraft/references/worked-examples.md
  - ../visioncraft/skills/visioncraft/references/ecosystem-agentbox.md
  - ../visioncraft/skills/visioncraft/SKILL.md
  - ../visioncraft/skills/visioncraft/assets/provenance.json
  - ../visioncraft/src/plan.rs
  - ../visioncraft/src/cli.rs
  - ../visioncraft/src/evaluate.rs
  - ../visioncraft/src/deepsec.rs
  - ../visioncraft/docs/adr/0002-specialist-upstream-boundaries.md
  - ../project/agentbox/config/visioncraft-source.json
  - ../project/agentbox/lib/visioncraft.nix
  - ../project/agentbox/flake.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/services/agentbox-manifest/src/visioncraft_source.rs
  - ../project/agentbox/services/agentbox-manifest/src/deepsec_gate.rs
  - ../project/agentbox/docs/developer/visioncraft-consumption.md
  - ../project/agentbox/docs/adr/ADR-2165-visioncraft-owns-the-portable-quality-method.md
  - ../project/agentbox/skills/SKILL-DIRECTORY.md
verified_commit: {visioncraft: 952c9d2e443d114a39186e67d6afeaf3fd887d86, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox interfaces. These panels describe the original revisions.

## VK-05.1 How agentbox adopted VisionCraft

```mermaid
sequenceDiagram
    autonumber
    participant VC as visioncraft upstream
    participant AB as agentbox repository
    participant OP as operator
    VC->>AB: 75bd6c7e7 integrates the canonical method, a Nix package and direct AQE tools (visioncraft-consumption.md:10-17)
    Note over AB: hard cutover: build-with-quality is removed, one payload owns the name (visioncraft-consumption.md:3-6)
    VC->>AB: c1b0c700c pins published 0.1.0, commit 9cf450c, 34 payload files (ADR-2165-visioncraft-owns-the-portable-quality-method.md:128-130)
    VC->>AB: 83637b7c3 repins 0.2.0 from upstream b7e579f, 35 files (ADR-2165-visioncraft-owns-the-portable-quality-method.md:134-138)
    VC->>AB: cfa535b8c repins 0.3.0 from upstream 2c6627c, 40 files (visioncraft-source.json:3-4)
    Note over AB: 0.2.0 and 0.3.0 are skill-only, library and CLI unchanged from 0.1.0 (visioncraft-consumption.md:23-33)
    AB-->>OP: source pin complete, image rebuild and runtime acceptance still outstanding (visioncraft-consumption.md:38-40)
    Note over AB: INVARIANT: activation_status stays staged until the rebuild is observed (ADR-2165-visioncraft-owns-the-portable-quality-method.md:7)
    Note over VC,AB: DOC-DRIFT: ADR-2165 still says the final pin is 0.1.0 with 34 files, and later paragraphs move it to 0.2.0 with 35 and then 0.3.0 with 40 (ADR-2165-visioncraft-owns-the-portable-quality-method.md:128-129 vs ADR-2165-visioncraft-owns-the-portable-quality-method.md:134-138 and ADR-2165-visioncraft-owns-the-portable-quality-method.md:141-146)
    Note over VC,AB: CONSUMER SCOPE: agentbox pins release 0.3.0 at 2c6627c.<br/>The standalone upstream is reviewed at 952c9d2. This does not repin the consumer<br/>config/visioncraft-source.json:3-4
```

Agentbox is one consumer, not the owner: portable changes are made and released upstream, then re-vendored whole. Upstream carries tags v0.1.0, v0.2.0 and v0.3.0.

## VK-05.2 One immutable release, checked three ways

```mermaid
flowchart TB
    PIN["config/visioncraft-source.json: version, revision, NAR hash, per-file digests<br/>visioncraft-source.json:3-5"]
    FILES["40 skill file digests<br/>visioncraft-source.json:7-48"]
    LOCK["cargo_lock_sha256<br/>visioncraft-source.json:49"]
    NIX["lib/visioncraft.nix reads the same pin<br/>visioncraft.nix:6"]
    FETCH["fetchFromGitHub at pin.revision with pin.source_hash<br/>visioncraft.nix:10-14"]
    CL["cargoLock from lib/lockfiles/visioncraft-VERSION.Cargo.lock<br/>visioncraft.nix:16"]
    DC["doCheck = false: upstream's offline suite is the gate<br/>visioncraft.nix:20-21"]
    FL["flake.nix includes visioncraftPkg in skillToolPackages<br/>flake.nix:2018,2026"]
    DF["image bake: diff -r fetched skill against the vendored copy<br/>flake.nix:2269-2271"]
    LK["lockfile copied into the image<br/>flake.nix:2278"]
    SC["agentbox-manifest visioncraft-source-check<br/>visioncraft_source.rs:74"]
    S1["inventory must equal pinned digests<br/>visioncraft_source.rs:113-117"]
    S2["retired build-with-quality must not exist<br/>visioncraft_source.rs:118-124"]
    S3["lockfile digest must match<br/>visioncraft_source.rs:136-140"]
    PIN --> FILES
    PIN --> LOCK
    PIN --> NIX
    NIX --> FETCH
    NIX --> CL
    NIX --> DC
    FETCH --> FL
    FL --> DF
    FL --> LK
    PIN --> SC
    SC --> S1
    SC --> S2
    SC --> S3
    N1["INVARIANT: a local edit to the vendored skill fails both the source check and the image bake<br/>visioncraft-consumption.md:100-104"]
    N2["EXTERNAL: tests are not run at image build; quality depends on upstream CI (see VK-04.1)<br/>visioncraft.nix:20"]
    DF --- N1
    DC --- N2
```

The Nix hash is computed without Nix by NAR-serialising the unpacked archive (visioncraft-consumption.md:33-35). A pin alone proves source integrity, not that a running image contains the release.
