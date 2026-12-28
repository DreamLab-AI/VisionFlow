---
id: VC-42
title: Codescape command policy and retained runtime artefacts
area: visionclaw
governing:
  - ../project/codescape/docs/BASELINE-codescape.md
  - ../project/codescape/docs/adr/ADR-0001-extraction-from-visionclaw.md
adrs: [ADR-0001, ADR-2148]
sources:
  - ../project/codescape/docs/adr/ADR-0001-extraction-from-visionclaw.md
  - ../project/codescape/crates/codescape-server/src/voice/jev.rs
  - ../project/codescape/crates/codescape-server/src/config.rs
  - ../project/codescape/crates/codescape-server/src/egress.rs
  - ../project/codescape/crates/codescape-server/src/routes/mod.rs
  - ../project/codescape/crates/codescape-server/tests/isolation.rs
  - ../project/codescape/deploy/codescape-entrypoint.sh
  - ../project/codescape/crates/codescape-layout/src/ptx_source.rs
  - ../project/codescape/crates/codescape-layout/src/cuda.rs
  - ../project/codescape/crates/codescape-layout/src/lib.rs
  - ../project/docker-compose.unified.yml
  - ../project/docs/adr/ADR-2148-enable-local-typed-decisions.md
verified_commit: {codescape: a9c407af4fc556b8b054be8858601ed3bdf37ff7, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1}
---

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

**28 Dec 2026 · [codescape](https://github.com/DreamLab-AI/codescape/compare/a9c407af4fc556b8b054be8858601ed3bdf37ff7...9c4881087cc5)** The server’s kind distinguishes a human from an agent with the same name. View commands do not consume the question budget.<br/>Consumer scope checked on 16 November 2026: VisionClaw main `d2780e26f870ce21fa92bccb29fa47f001015b16` still pins Codescape gitlink `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`. This topic retains that producer revision; the standalone Codescape area describes newer source. No deployment was requalified by this pin check. Re-checked on 23 November 2026: `git ls-tree` at VisionClaw `4900ec60bc1ba9075343fe848c62e64434126c7e` still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`, so the `codescape` key stays at the submodule pin although standalone Codescape is at `a9c407af4fc556b8b054be8858601ed3bdf37ff7`; only the VisionClaw key moved. Re-checked on 20 December 2026: `git ls-tree` at VisionClaw local `main` `a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301` (not yet on the remote) still names `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`; only the VisionClaw key moved. Re-verified on 21 December 2026 against standalone Codescape `origin/main` `a9c407af4fc556b8b054be8858601ed3bdf37ff7`: the `codescape` key now names that tip, not the VisionClaw gitlink, which `git ls-tree` at `3105227a63aa4f6ce8226af5844e504ad4e14bb1` still gives as `e3b76f63e801c6a8460110b93e88a0b420e9b0b4`. Anchors into Codescape therefore describe standalone source, which is ahead of what VisionClaw consumes; no deployment was requalified. This topic distinguishes dependency isolation, endpoint admission, model command selection and runtime artefact reuse. The [audit and executable probe](../../estate-review/2026-10-31-codescape-boundaries.md) compare standalone source with the consumed submodule. Cited at standalone `main` `a9c407af4`. Between the submodule pin `e3b76f6` and that tip `voice/jev.rs` changed by formatting only (rustfmt), so the policy described here is unchanged and every `jev.rs` anchor moved; `routes/mod.rs` gained the fixed-string reply of VC-39.5 and the presence fence is VC-43. No source pin here establishes current service activation. The shared proxy that the VC-42.2 fallback tries is Agentbox's System One proxy, which VisionClaw's compose block still names (`docker-compose.unified.yml:9`, `http://agentbox:8094/v1/systemone`); Agentbox is retired and Stratum is now the runtime, that side was not re-read, and only `STRATUM_DECISIONS=local` or `openjev` reroutes it (`scripts/launch.sh:414-422`).

## For the business

An enabled model can choose a bounded view action even before anyone calibrates its confidence threshold. Endpoint settings also need a clear privacy contract. A startup message about falling back to CPU does not establish which previously built GPU artefact remains available. These distinctions matter when operators explain what a shared code-view service will do.

## VC-42.1 Extraction separates the build graph from runtime inputs

```mermaid
flowchart TD
    DEC["Separate repository and published wire dependency<br/>ADR-0001-extraction-from-visionclaw.md:59,64"] --> ISO["Check default and cuda resolution<br/>only visionclaw-wire prefix exception<br/>codescape-server/tests/isolation.rs:106,121,139"]
    ISO --> PATH["Reject VisionClaw git sources and external path packages<br/>codescape-server/tests/isolation.rs:215"]
    PATH --> LIC["Inspect normal and build dependency licences<br/>codescape-server/tests/isolation.rs:324"]
    DEC --> GPU["PTX crosses at runtime with manifest and ABI checks<br/>ADR-0001-extraction-from-visionclaw.md:65"]
    GPU --> LOAD["Read pair from configured directory<br/>codescape-layout/src/ptx_source.rs:93,105"]
```

**What it shows.** Cargo isolation and runtime artefact provenance have separate enforcement paths. The audit's eight isolation tests pass, including their forbidden-package control. **Why it is this way.** ADR-0001 removes build-time coupling while retaining a shared wire contract and runtime GPU input. These checks do not establish network isolation or current deployment identity.

## VC-42.2 Explicit endpoints return before the local/cloud gate

```mermaid
flowchart TD
    ON["Jev enabled?<br/>voice/jev.rs:172"] -->|yes| EP["Explicit endpoint configured?<br/>voice/jev.rs:190"]
    ON -->|no| OFF["FlagOff<br/>voice/jev.rs:173"]
    EP -->|yes| RES["Return resolved endpoint<br/>voice/jev.rs:192"]
    EP -->|no| PERM["Local assertion or cloud permission?<br/>voice/jev.rs:187,200"]
    PERM -->|no| NO["NoEndpoint<br/>voice/jev.rs:201"]
    PERM -->|yes| FALL["Try shared proxy then public API key<br/>voice/jev.rs:203,218"]
    FALL -->|found| RES
    FALL -->|none usable| NO
    RES --> LIST["Same resolver supplies allowlist URL<br/>voice/jev.rs:231; codescape-server/src/config.rs:282"]
    LIST --> SEND["Check origin before request and on redirects<br/>voice/jev.rs:315; codescape-server/src/egress.rs:103"]
```

**What it shows.** An explicit remote endpoint can resolve while every local/cloud permission flag is false. The implicit proxy branch is refused under those same permissions. Host Compose no longer grants cloud routing: `CODESCAPE_JEV_ALLOW_CLOUD` now defaults to 0 (`docker-compose.unified.yml:518`) and the backend is not declared local (`docker-compose.unified.yml:11`), so under the defaults only an explicit endpoint resolves.
**Why it is this way.** Endpoint configuration is trusted earlier than the documented locality gate. The probe establishes resolution and allowlist admission without contacting a remote service.

**Drift:** The local-only promise in `voice/jev.rs:11` and the resolver contract at `voice/jev.rs:169` do not cover the explicit-endpoint return at `voice/jev.rs:190`.

## VC-42.3 Confidence one remains an accepting value

```mermaid
flowchart TD
    GR["Bound command text to 512 characters and parse<br/>codescape-server/src/routes/mod.rs:269,306"] --> MISS["Only NoMatch consults Jev<br/>voice/jev.rs:441"]
    MISS --> SHAPE["Require choice type, finite confidence in range<br/>voice/jev.rs:389,396"]
    SHAPE --> SET["Reject none and unknown command keys<br/>voice/jev.rs:401,404"]
    SET --> COMP["Reject confidence below threshold<br/>default threshold is 1.0<br/>voice/jev.rs:182,186,409"]
    COMP -->|equal or above| VALID["Validate offered argument-free command<br/>voice/jev.rs:89,413"]
    VALID --> RETURN["Replace NoMatch with typed command<br/>voice/jev.rs:443"]
    RETURN --> ROUTE["Route accepts the command normally<br/>codescape-server/src/routes/mod.rs:308"]
```

**What it shows.** An exact-one response passes the default threshold. Lower confidence, an unknown choice or abstention preserves fallback. Grammar hits bypass the model.
**Why it is this way.** The implementation uses an inclusive acceptance threshold rather than an explicit disabled state. Host Compose enables the option and leaves the threshold empty (`docker-compose.unified.yml:517,521`).

**Tension:** Compose calls the enabled model advisory (`docker-compose.unified.yml:520`), while the selection path can return an action at confidence one (`voice/jev.rs:409,414`). This is a bounded view-command path, not an ontology writer.

## VC-42.4 A failed refresh can retain a loader-valid PTX pair

```mermaid
flowchart TD
    BUILD["build_ptx checks GPU source manifest<br/>codescape-entrypoint.sh:53,55"] -->|missing| MSG["Log CPU fallback and return success<br/>codescape-entrypoint.sh:56,57"]
    MSG --> KEEP["Previous output pair is not removed on this branch<br/>codescape-entrypoint.sh:54,57"]
    KEEP --> READ["CUDA constructor reads configured pair<br/>codescape-layout/src/cuda.rs:467,472"]
    READ --> CHECK["Manifest, content tag and ABI acceptance<br/>codescape-layout/src/ptx_source.rs:106,108,117"]
    CHECK --> ENGINE["CPU fallback occurs if CUDA construction fails<br/>codescape-layout/src/lib.rs:377,383"]
    BUILD -->|source present and output produced| SWAP["Stage pair, remove old directory, move replacement<br/>codescape-entrypoint.sh:90,94"]
    SWAP --> READ
```

**What it shows.** Missing source files do not invalidate retained runtime artefacts. The disposable probe executes the verbatim startup function and confirms that the retained pair still passes the actual loader's non-device checks.
**Why it is this way.** Extraction made PTX a separately supplied runtime input. The diagnostic conflates failure to produce a new pair with failure to load the old one.

**Open:** The probe does not load a GPU module. The resulting engine still depends on the CUDA feature, device and artefact; current service activation and device acceptance remain separate evidence obligations.
