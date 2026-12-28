---
id: ES-24
title: VisionClaw CI, publication, XR builds and ADR checks
area: estate
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [visionclaw:ADR-2007, visionclaw:ADR-2037, visionclaw:ADR-2086, visionclaw:ADR-2113, visionclaw:ADR-2119]
sources:
  - ../project/docs/adr/ADR-2037-production-build-excludes-dev-auth.md
  - ../project/.github/workflows/ci.yml
  - ../project/.github/workflows/docs-ci.yml
  - ../project/.github/workflows/xr-godot-ci.yml
  - ../project/scripts/adr-index-gen.js
  - ../project/scripts/adr-ratchet.sh
  - ../project/scripts/launch.sh
verified_commit: {visionclaw: 955f9744d9598780c24da77488fbbe5e2079f201}
aliases:
  ES-09.11: ES-24.1
  ES-09.12: ES-24.2
  ES-09.14: ES-24.3
  ES-09.23: ES-24.4
---

## ES-24.1 VisionClaw ci.yml — Rust CPU/client blocking gates, GPU excluded
```mermaid
sequenceDiagram
    autonumber
    participant GH as GitHub pull request to main or manual dispatch (the push trigger was removed 2026-11-10)<br/>project/.github/workflows/ci.yml:41-62
    participant FMT as rust-fmt job<br/>project/.github/workflows/ci.yml:77 blocking
    participant CPU as rust-cpu job<br/>project/.github/workflows/ci.yml:92 blocking
    participant CLI as client job<br/>project/.github/workflows/ci.yml:141 blocking
    participant GATE as dev-auth-release-gate job<br/>project/.github/workflows/ci.yml:163 blocking
    participant LINT as client-quality job<br/>project/.github/workflows/ci.yml:255 advisory, manual only :258
    participant PW as playwright job<br/>project/.github/workflows/ci.yml:288 manual only

    GH->>FMT: cargo fmt --all --check :89-90
    GH->>CPU: cargo build CPU_CRATES :124, now built over<br/>vault-core and vault (ADR-2113), replacing vault-migrate :108-109
    CPU->>CPU: cargo clippy CPU_CRATES --all-targets :128
    CPU->>CPU: cargo test CPU_CRATES :130
    CPU->>CPU: cargo clippy/test -p visionclaw-integration-tests, hermetic targets<br/>backup_posture, dev_build_inputs, prod_ingress (ADR-2119) and layer_direction :137,139
    GH->>CLI: npm ci :156-157, then npm run test (vitest) :161
    GH->>GATE: hermetic text assertion over the<br/>committed Dockerfiles/entrypoints :167-176
    GATE->>GATE: no --release cargo line may name dev-auth :184-189
    opt workflow_dispatch only :258 (gated 2026-11-15, Actions volume)
        GH->>LINT: npm run lint (ESLint) :277, npx tsc --noEmit :279
    end
    Note over LINT: continue-on-error true :264, never a required check
    opt workflow_dispatch only :294
        GH->>PW: npx playwright install :310, npm run test:e2e :312
    end
    Note over GATE: INVARIANT: ADR-2037 via ADR-2086 - a production/release<br/>image must never carry the dev-auth cargo feature (it compiles in<br/>the Bearer dev-session-token bypass and stubs<br/>enforce_release_env_hygiene to a no-op).<br/>Hermetic: no cargo, no docker, no network - project/.github/workflows/ci.yml:163,167
    Note over CPU: DIVERGENCE: visionclaw-gpu and root server crate link<br/>CUDA at runtime, removed from hosted CI 2026-07-24 (project/.github/workflows/ci.yml:281-283)
    Note over CPU: GPU crates validated only on the developer CUDA<br/>host via scripts/launch.sh, not by any GitHub runner
```

## ES-24.2 VisionClaw docs-ci.yml — ADR ledger gate and documentation quality score
```mermaid
sequenceDiagram
    autonumber
    participant GH as pull request touching docs/** or the ratchet and its tests, or manual dispatch (the push trigger was removed 2026-11-10)<br/>docs-ci.yml:3-16
    participant ADR as validate-adr-ledger job<br/>docs-ci.yml:23
    participant DOC as validate-documentation job<br/>docs-ci.yml:45, manual dispatch only :47-48

    GH->>ADR: checkout fetch-depth 0 :31 (staleness diffs old commits)
    ADR->>ADR: node scripts/adr-index-gen.js docs/adr --check :33
    Note over ADR: checks frontmatter, supersession reciprocity,<br/>verified_commit staleness, and the evidence_class enum (see ES-09.23)
    ADR->>ADR: ratchet evidence-gate self-test :34-35, evidence_class value check :37-38
    ADR->>ADR: bash scripts/adr-ratchet.sh docs/adr BASE sha :40-43
    Note over ADR: TWO RULES in the ratchet. Backlog: fails when more ADRs were ADDED<br/>undecided than LEFT proposed over the push range, project/scripts/adr-ratchet.sh:115-126.<br/>A record added already decided is reported, not counted (:74), an ADR-Ratchet<br/>trailer exempts the record it names (:65-66, :73), and after ADR_RATCHET_UNTIL,<br/>default 2026-10-20 (:45), it reports only (:119-123). Evidence (VisionFlow ADR-2007):<br/>a record turning complete or live without evidence_class and acceptance_boundary<br/>fails, with no end date (:81-113)

    opt workflow_dispatch only :48 (gated 2026-11-15, Actions volume)
        GH->>DOC: checkout
        DOC->>DOC: validate internal links :56-121
        DOC->>DOC: validate mermaid diagrams :123-176
        DOC->>DOC: check stale references :178-224
        Note over DOC: stale refs are warnings only, never a score penalty :221-224
        DOC->>DOC: validate directory structure :226-255
        Note over DOC: required Diataxis dirs: tutorials, how-to,<br/>explanation, reference, plus docs/README.md :234-246
        DOC->>DOC: score = (links_rate*60 + mermaid_rate*40)/100<br/>minus 10 per structure error, clamp 0-100 :268-274
        alt score below 50
            DOC->>GH: exit 1, quality threshold failed :340-342
        else score at or above 50
            DOC->>GH: pass :344
        end
    end
```

**Open (the backlog rule has lapsed):** `ADR_RATCHET_UNTIL` defaults to 2026-10-20 (`../project/scripts/adr-ratchet.sh:45`), so on any run after that date a push that adds more undecided records than it closes is reported and passes (`../project/scripts/adr-ratchet.sh:119-123`). Only the evidence rule still fails a build. Whether the backlog rule should be extended or retired is the owner's decision; the workflow step's name still describes it as live (`../project/.github/workflows/docs-ci.yml:40`).

## ES-24.3 VisionClaw xr-godot-ci.yml — gdext + GUT under a GL display, Quest 3 advisory
```mermaid
sequenceDiagram
    autonumber
    participant GH as pull request touching xr-client/** or manual dispatch (the push trigger was removed 2026-11-10)<br/>xr-godot-ci.yml:26-40
    participant RT as xr-rust-tests job<br/>xr-godot-ci.yml:58 blocking
    participant GUT as gut-headless job<br/>xr-godot-ci.yml:82 blocking
    participant Q3 as quest3-android job<br/>xr-godot-ci.yml:142 advisory, manual only :145

    GH->>RT: cargo test -p visionclaw-xr-gdext --all-features :78
    RT->>RT: cargo test -p visionclaw-xr-presence :80
    GH->>GUT: cargo build -p visionclaw-xr-gdext (debug cdylib) :99
    GUT->>GUT: launch-guard tests, then fail if the library Godot loads is older<br/>than its Rust source :100-103
    GUT->>GUT: install GL display deps, xvfb and mesa :104-105
    GUT->>GUT: install Godot 4.8-beta2, verify SHA-512 before unzip :52-54, :106-113
    GUT->>GUT: check the committed GUT pin is 9.6.1, not a fetched tag :114-118
    GUT->>GUT: godot --headless --editor --xr-mode off --import, log kept :124
    GUT->>GUT: xvfb-run godot gl_compatibility -s gut_cmdln.gd, log kept :126-128
    GUT->>GUT: GUT guard fails on any parse or compile error or a short script count :129-132
    Note over GUT: the job is still named gut-headless :82 but the suite runs<br/>under a virtual GL display, because the world-space HUD fit<br/>gate needs real GL font metrics :125
    opt workflow_dispatch only :145 (gated 2026-11-15, Actions volume)
        GH->>Q3: continue-on-error true :148
        Q3->>Q3: cargo ndk build aarch64-linux-android :172
        Q3->>Q3: export Quest 3 arm64 APK :188-197
        Q3->>Q3: APK size gate, fail if greater than 80MB :198-203
    end
    Note over GH,GUT: Cargo.lock no longer triggers this workflow (dropped 2026-11-15):<br/>a dependency-only pull request is left to ci.yml rust-cpu, which<br/>builds visionclaw-xr-presence (:37-38, project/.github/workflows/ci.yml:106)
    Note over GH,Q3: Workflow header says Actions is off on this repo, see the drift below<br/>xr-godot-ci.yml:16
    Note over Q3: advisory until first green hosted run,<br/>then promote to blocking (per file header comment)
```

**Drift (Actions status):** the workflow header says Actions is off on this repo (`../project/.github/workflows/xr-godot-ci.yml:16`), but ADR-2037's 2026-11-15 review records `dev-auth-release-gate` passing on pull request #44 (`../project/docs/adr/ADR-2037-production-build-excludes-dev-auth.md:212`), and the 2026-11-15 workflow commit `d1d3fa0d5` describes the change as cutting Actions volume, not as running none. Actions is restricted, not shown to be off, so the manual-only gating of the advisory jobs in ES-09.11, ES-09.12 and ES-09.14 is a cost control rather than a record that nothing runs.

## ES-24.4 The host ADR ledger gates its own staleness, and the gate is opt-in per record
```mermaid
sequenceDiagram
    autonumber
    participant CI as docs-ci workflow<br/>project/.github/workflows/docs-ci.yml:33
    participant GEN as adr-index-gen check<br/>project/scripts/adr-index-gen.js:212
    participant REC as one ADR record's frontmatter
    participant GIT as git

    CI->>GEN: node scripts/adr-index-gen.js docs/adr --check
    GEN->>REC: does it declare verified_paths
    alt no verified_paths
        REC-->>GEN: nothing to check, the loop continues, project/scripts/adr-index-gen.js:233
        Note over GEN: The staleness gate is OPT-IN per record. The abbreviated-SHA<br/>warning fires only for a record that HAS verified_paths,<br/>project/scripts/adr-index-gen.js:230-232, so a record without them gets no nudge
    else verified_paths declared
        REC-->>GEN: verified_commit plus the governed paths
        GEN->>GIT: does the commit exist, and is it an ancestor of HEAD
        alt either answer is no
            GIT-->>GEN: no
            GEN-->>CI: fail, project/scripts/adr-index-gen.js:236-239
        else both yes
            GEN->>GIT: diff those paths from the commit to HEAD
            alt anything changed
                GIT-->>GEN: a non-empty path list
                GEN-->>CI: STALE, re-verify and bump verified_commit,<br/>project/scripts/adr-index-gen.js:243-244
            else nothing changed
                GIT-->>GEN: empty
                GEN-->>CI: the claim still holds
            end
        end
    end

    Note over GEN,CI: DEBT (historical) — at visionclaw f223bbd40 FIFTEEN host records failed this<br/>gate, each naming the governed path that moved under it. This audit did not<br/>re-run the gate at the stamp, so the current count is not known,<br/>project/scripts/adr-index-gen.js:243-244.
    Note over CI: INVARIANT — the gate is wired into the docs workflow rather than<br/>left to a habit: invalid frontmatter, asymmetric supersession<br/>edges and stale verification claims all fail the build,<br/>project/.github/workflows/docs-ci.yml:33. see VF-01
    Note over CI: SECOND AND THIRD LEDGER GATES — the same job runs the ratchet's<br/>evidence-gate self-tests and then the ratchet itself, project/.github/workflows/docs-ci.yml:34-43.<br/>Staleness asks whether a claim still holds, the ratchet asks whether the<br/>proposed backlog grew, project/scripts/adr-ratchet.sh:115-126, and whether a<br/>closing record carries its evidence, project/scripts/adr-ratchet.sh:81-113. see ES-09.12
    Note over REC: Presence of verified_paths is what ARMS the gate, which is why<br/>a record can be honestly unverified without failing CI,<br/>project/scripts/adr-index-gen.js:233. A proposed or rejected record may also<br/>leave verified_commit empty, project/scripts/adr-index-gen.js:136-139.
```

**Drift (comment vs code):** the block comment says records without `verified_paths` "only get a soft nudge toward full 40-char SHAs" (`../project/scripts/adr-index-gen.js:190-191`), but the nudge is guarded on `verified_paths` being a non-empty list (`../project/scripts/adr-index-gen.js:204`), and those records skip the block at `:207`. A record with no `verified_paths` therefore gets no message at all. Either the comment or the guard should change; source tracing alone cannot say which one the authors meant.
