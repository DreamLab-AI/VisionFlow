---
id: OM-05
title: ontomark CLI — commands, vault selector, layouts, exit codes and consumers
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2137, ADR-2147]
sources:
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-cli/src/migrate_cmd.rs
  - ../ontomark/crates/ontomark-cli/src/memory_cmd.rs
  - ../ontomark/docs/DEPRECATION.md
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/reason.rs
  - ../ontomark/crates/ontomark-compile/src/check/gate.rs
  - ../ontomark/crates/ontomark-compile/src/check/conflicts.rs
  - ../ontomark/crates/ontomark-compile/src/check/repair.rs
  - ../ontomark/crates/ontomark-compile/src/input/vocabulary.rs
  - ../ontomark/crates/ontomark-compile/src/input/page.rs
  - ../ontomark/crates/ontomark-compile/src/profile.rs
  - ../ontomark/crates/ontomark-compile/src/profile/layout.rs
  - ../ontomark/profiles/estate/profile.yaml
  - ../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md
  - ../project/crates/vault/src/main.rs
  - ../visionGraph/.github/workflows/publish.yml
  - ../project/.github/workflows/ontology-publish.yml
  - ../project/scripts/ontology/build-local-release.sh
  - ../ontomark/Cargo.toml
  - ../ontomark/crates/ontomark-compile/Cargo.toml
  - ../ontomark/crates/ontomark-compile/src/whelk.rs
  - ../ontomark/crates/ontomark-reason/Cargo.toml
  - ../ontomark/crates/ontomark-reason/src/classify.rs
  - ../ontomark/crates/ontomark-reason/src/profile.rs
  - ../ontomark/crates/ontomark-wasm/Cargo.toml
  - ../ontomark/crates/whelk-el/Cargo.toml
  - ../ontomark/crates/whelk-el/src/lib.rs
  - ../ontomark/crates/whelk-el/src/reasoner.rs
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, visiongraph: 29d6a86dcda466977aeeb3d4faefaeba5f387c0a, visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb}
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

Restamped at ontomark 4b9d15d on 2026-11-02. The `ingest` verb is now in the command tree (`ontomark-cli/src/main.rs:147-150`) and is shown in OM-05.1; its pipeline is mapped in [OM-08](08-external-source-ingest.md).

## OM-05.1 Command tree — twelve verbs, memory, ingest, repair and migrate, three global flags, and which vault each one reads

> **Superseded** by ET-14.5 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    CLI["ontomark<br/>global --repo --json --profile<br/>ontomark-cli/src/main.rs:88-113"]
    VAL["validate<br/>VaultSelector default knowledge, --strict<br/>loops over EVERY selected vault, and under vocabulary 3 also loads the other vault role and the roster so the cross-vault rules can run (V3Context, shared with gate, create and apply)<br/>ontomark-cli/src/main.rs:241-247,735-737,603-638"]
    GATE["gate<br/>VaultSelector default knowledge, --tier quick or full via value_parser<br/>gates EVERY selected vault, exit is the worst verdict<br/>ontomark-cli/src/main.rs:391-397,779-781"]
    CONF["conflicts<br/>VaultSelector default knowledge, --severity via value_parser<br/>analyses EVERY selected vault, exit is the worst report, and DEPENDENCY_CYCLE (high, a requires or depends-on cycle of any length) now blocks it and the full gate tier<br/>ontomark-cli/src/main.rs:400-407,846<br/>conflicts.rs:12,259-262,405<br/>gate.rs:158"]
    BUILD["build<br/>--out required, --vault default knowledge, --scope public or machine<br/>one projection vault plus optional working publish, see OM-06.1<br/>ontomark-cli/src/main.rs:411-480,886-998"]
    QRY["find, retrieve, tree<br/>VaultSelector default knowledge; find loops over every selected vault,<br/>retrieve and tree take the FIRST<br/>ontomark-cli/src/main.rs:250-296,1000-1060"]
    WR["edit, create, apply<br/>guarded writes, each refused without --expect; create and apply always load knowledge, and all three now write through the write engine, edit taking --by and --via<br/>ontomark-cli/src/main.rs:309-389,1085-1276"]
    RB["review-binding<br/>VaultSelector, a page id and optional repeated --key; prints the content digest of the reviewed scope and never writes a stamp; takes the FIRST vault<br/>ontomark-cli/src/main.rs:297-307,1062-1082"]
    MEM["memory<br/>create adopt approve reject confirm send-back withdraw archive dispute complete resource, working-memory writes through the one write engine ontomark-write (ADR-OM-014, 0.10.0), refusal exits 2<br/>ontomark-cli/src/main.rs:138-143,1083<br/>memory_cmd.rs:72-97,481-482"]
    REPAIR["repair<br/>subcommands fences and bodies<br/>--vault default all<br/>ontomark-cli/src/main.rs:164-198,1272-1358"]
    MIG["migrate<br/>list plan apply rollback status<br/>plan --vault default all<br/>ontomark-cli/src/main.rs:157-160, migrate_cmd.rs:22-57"]
    ING["ingest<br/>external sources to a vault propose bundle, never writes the vault;<br/>refuses --vault working or all, see OM-08<br/>ontomark-cli/src/main.rs:147-150,730, ontomark-cli/src/main.rs:39-41"]
    CLI --> VAL
    CLI --> GATE
    CLI --> CONF
    CLI --> BUILD
    CLI --> QRY
    CLI --> WR
    CLI --> RB
    CLI --> MEM
    CLI --> REPAIR
    CLI --> MIG
    CLI --> ING
    n1["INVARIANT: every vault flag is validated by value_parser VAULT_VALUES, so<br/>an unknown value is a clap error rather than a silent knowledge,<br/>ontomark-cli/src/main.rs:205, migrate_cmd.rs:59-62"]
    n2["INVARIANT: all means BOTH for validate, gate, conflicts, find and build: the vault_kinds doc says so and each<br/>loops over every selected vault —<br/>migrate_cmd.rs:64-68, ontomark-cli/src/main.rs:737,781,846,1002<br/>DIVERGENCE: retrieve, tree, review-binding and edit call .next() on the loaded vaults, so under all they read knowledge alone —<br/>ontomark-cli/src/main.rs:1024-1027,1049-1052,1063-1066,1095-1098"]
    n3["INVARIANT: --tier and --severity are clap value_parsers, so an unknown value is a clap<br/>error and exit 2 as the crate doc promises; the lenient parse fallbacks are unreachable —<br/>ontomark-cli/src/main.rs:236-238,390,400, gate.rs:42-48, conflicts.rs:49-56"]
    GATE --- n2
    CONF --- n3
    CLI --- n1
```
- `repair` defaults to `all` while `validate`, `gate`, `conflicts`, `build` and the query verbs default to `knowledge`, so the same word means a different scope per verb (`ontomark-cli/src/main.rs:175,192,205,420`).
- DIVERGENCE: `--stats` is documented as "print the counts" but only forces the JSON report, a build-only alias for `--json` (`ontomark-cli/src/main.rs:432,976`).
- INVARIANT: `--profile` reaches every verb through the loaded vaults' layout (`ontomark-cli/src/main.rs:588-598,596-652`), but the conflict analysis itself takes no profile (`ontomark-cli/src/main.rs:850`).

## OM-05.2 `--vault knowledge|working|all` — resolution into vault_root and with_working_publish

> **Superseded** by ET-14.3 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    FLAG["--vault string<br/>parser accepts knowledge, working, all only<br/>ontomark-cli/src/main.rs:205,415"]
    VK["vault_kinds value, the one parser for every verb<br/>trim + lowercase, then match<br/>ontomark-cli/src/migrate_cmd.rs:72"]
    W["working -> Working only<br/>ontomark-cli/src/migrate_cmd.rs:74"]
    A["all -> Knowledge AND Working<br/>ontomark-cli/src/migrate_cmd.rs:75"]
    K["anything else -> Knowledge<br/>unreachable after the parser, ontomark-cli/src/migrate_cmd.rs:76"]
    KIND["kind = Working only when kinds == Working and scope is not machine,<br/>else Knowledge<br/>ontomark-cli/src/main.rs:896-901"]
    ROOT["vault_root = the profile layout places the vault under the repo root:<br/>root_of refuses a role the layout lacks or a missing folder<br/>ontomark-cli/src/main.rs:584-586, ontomark-compile/src/profile.rs:573-588"]
    MISS["MissingVault, or a LayoutError from the layout check, a refused request: exit 2 from main<br/>ontomark-cli/src/main.rs:486-495, ontomark-compile/src/profile.rs:635, profile/layout.rs:11"]
    WWP["with_working_publish =<br/>kinds contains Working AND kind is Knowledge<br/>true ONLY for all<br/>ontomark-cli/src/main.rs:903-904"]
    PUB["build: sibling_vault(Working) loaded and added to publish_vaults<br/>build/mod.rs:704-710"]
    MS["scope machine reads knowledge and working itself and refuses vault working or all, see OM-06.1<br/>ontomark-cli/src/main.rs:422-430, build/mod.rs:557-604"]
    ART["ontology projections stay on vault_root alone:<br/>OWL membership is not a per-page decision<br/>ontomark-cli/src/main.rs:887-891, build/mod.rs:76-77"]
    FLAG --> VK
    VK --> W
    VK --> A
    VK --> K
    W --> KIND
    A --> KIND
    K --> KIND
    KIND --> ROOT
    ROOT -.-> MISS
    KIND --> WWP
    WWP --> PUB
    ROOT --> ART
    n1["INVARIANT: all widens ONLY publish/ staging; machine artefacts<br/>stay knowledge-only — ontomark-cli/src/main.rs:415-419, build/mod.rs:76-78"]
    n2["INVARIANT: working alone sets vault_root to the working folder and<br/>with_working_publish false — ontomark-cli/src/main.rs:897-904"]
    PUB --- n1
    ROOT --- n2
    KIND -.-> MS
```
- Every verb, `migrate` included, reads `--vault` through the one `vault_kinds` (`migrate_cmd.rs:72-83`): `validate`, `gate`, `conflicts` and `find` loop over every kind via `load` (`ontomark-cli/src/main.rs:588-598,737,781,846,1002`), `repair` maps them to layout-placed roots for `scopes_for` (`ontomark-cli/src/main.rs:643-657,1279,1320`, `repair.rs:445`).
- DOC-DRIFT: comments say the projections are `knowledge/`'s by definition (`ontomark-cli/src/main.rs:887-888`, `build/mod.rs:76-77`), yet `--vault working` roots the build at the working vault (`ontomark-cli/src/main.rs:897-901`).

## OM-05.3 Exit codes — which error type maps to 0, 1 or 2

> **Superseded** by ET-14.5 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart LR
    MAIN["main: run Ok(code) returns code;<br/>Err prints ontomark: and exits 1, except MissingVault and LayoutError which exit 2<br/>ontomark-cli/src/main.rs:482-496"]
    ZERO["0 — success<br/>ontomark-cli/src/main.rs:997,1019,1213,1275"]
    ONE["1 — failed check or execution error"]
    TWO["2 — refused operation or invalid argument<br/>ontomark-cli/src/main.rs:31-42"]
    V1["validate: any error, or warning with --strict<br/>ontomark-cli/src/main.rs:746-747,768"]
    G1["gate: worst verdict.exit_code 0 or 1 over the selected vaults<br/>gate.rs:110-112, ontomark-cli/src/main.rs:802-806,839"]
    C1["conflicts: worst report.exit_code 0 or 1 over the selected vaults<br/>conflicts.rs:120-122, ontomark-cli/src/main.rs:853-857,883"]
    B1["build: written == 0 is an anyhow<br/>error<br/>ontomark-cli/src/main.rs:992-996"]
    R1["repair bodies --check with residue<br/>ExitCode::FAILURE,<br/>ontomark-cli/src/main.rs:1313-1315"]
    ANY["any other Err from<br/>build::run_with, load,<br/>resolve_repo<br/>ontomark-cli/src/main.rs:972,<br/>641-642"]
    S2["SecretsFound — credential on a<br/>published page<br/>build/publish.rs:66,<br/>ontomark-cli/src/main.rs:938-941"]
    O2["OutputCollision — two artefacts<br/>claim one path build/mod.rs:206,<br/>ontomark-cli/src/main.rs:944-947"]
    R2["ReasoningError — definition<br/>reasoner would not finish<br/>reason.rs:481,<br/>ontomark-cli/src/main.rs:950-953"]
    SC2["ScopeConflict or Unsatisfiable —<br/>machine scope misuse, or an<br/>unsatisfiable class<br/>build/mod.rs:282,235<br/>ontomark-cli/src/main.rs:956-965"]
    CP2["CertificateParity — the derivation<br/>certificate does not cover the<br/>classifier's closure (ADR-OM-009)<br/>build/mod.rs:101,<br/>ontomark-cli/src/main.rs:968-971"]
    MR2["memory refusal, the engine would not plan the write: nothing written, one JSON document under --json<br/>memory_cmd.rs:470-483<br/>ontomark-cli/src/main.rs:1083"]
    ME1["edit refused by the engine or its key-count guard is an anyhow error, so exit 1, not 2<br/>memory_cmd.rs:322-324,367-370"]
    MV2["MissingVault or LayoutError — a vault role<br/>the layout does not place, or role roots that<br/>escape the repository or overlap<br/>ontomark-compile/src/profile.rs:635, profile/layout.rs:11,<br/>ontomark-cli/src/main.rs:486-495"]
    GW2["create or apply refused by its<br/>guards, nothing written<br/>ontomark-cli/src/main.rs:1158-1169,1213-1224"]
    CL["clap parse failure: bad flag, or a<br/>vault, tier, severity or scope<br/>value outside its list clap<br/>default exit 2,<br/>ontomark-cli/src/main.rs:205,390,400,223"]
    M2["migrate plan not Ready -> 2<br/>migrate_cmd.rs:155-160"]
    M1["migrate apply incomplete, rollback<br/>with conflicts -> 1<br/>migrate_cmd.rs:189,216"]
    MAIN --> ZERO
    MAIN --> ONE
    MAIN --> TWO
    V1 --> ONE
    G1 --> ONE
    C1 --> ONE
    B1 --> ONE
    R1 --> ONE
    ANY --> ONE
    M1 --> ONE
    S2 --> TWO
    O2 --> TWO
    R2 --> TWO
    SC2 --> TWO
    CP2 --> TWO
    MV2 --> TWO
    MR2 --> TWO
    ME1 --> ONE
    GW2 --> TWO
    CL --> TWO
    M2 --> TWO
    n1["INVARIANT: build maps six typed errors to 2 by downcast_ref<br/>on the anyhow error, and create, apply, migrate plan and<br/>MissingVault and LayoutError refuse with 2 too,<br/>ontomark-cli/src/main.rs:938-971,1156-1169,1213-1224,481-490"]
    n2["DIVERGENCE: validate, gate and conflicts never return 2 from their<br/>own code (only clap and MissingVault do), so a refusal is<br/>distinguishable only on the writing verbs —<br/>ontomark-cli/src/main.rs:768,839,877"]
    TWO --- n1
    ONE --- n2
```
- `SecretsFound` is checked before validation on purpose so a credential is a code-2 refusal and never swallowed by the generic code-1 validation message (`build/mod.rs:679-689`).
- The `0/1/2` contract is declared in the crate doc, with `1` also covering execution errors, and the doc lists the unsatisfiable class, the machine-scope refusals, a `--vault working|all` on a layout without that vault, the `create`/`apply` guards and the `ingest` refusals under 2 (`ontomark-cli/src/main.rs:31-42`). **Drift:** the doc does not name the `LayoutError` refusals (escaping or overlapping role roots) that `main` also maps to 2 (`ontomark-cli/src/main.rs:489-492`), nor the `ontomark memory` refusals, which exit 2 (`memory_cmd.rs:481-482`) while an engine refusal inside `edit` exits 1 (`memory_cmd.rs:322-324`).
- An unsatisfiable corpus exits 2 through the typed `build::Unsatisfiable`; before the OM-00 reconcile it was an untyped error at exit 1 (`build/mod.rs:899-905`, `ontomark-cli/src/main.rs:962-965`).

## OM-05.4 Repo-root discovery and profile resolution — before any verb runs

```mermaid
flowchart TD
    START["run: Cli::parse<br/>ontomark-cli/src/main.rs:722"]
    EXPL{"--repo given?<br/>ontomark-cli/src/main.rs:514-518"}
    P1["start = the explicit path"]
    P2["start = current_dir"]
    DISC["Vocabulary::discover start<br/>canonicalise start, then walk it and its ancestors for<br/>ontology/vocabulary.yaml; a start that cannot be resolved is an io error<br/>vocabulary.rs:669-673, vocabulary.rs:685-701"]
    ESTATE["found: root = vocabulary path .parent().parent()<br/>the directory ABOVE ontology/, estate_shape true<br/>ontomark-cli/src/main.rs:520-531"]
    PLAIN["NotAVault: start is a plain Obsidian vault and is the root,<br/>built-in vocabulary, estate_shape false; a start that is not a directory is an error<br/>ontomark-cli/src/main.rs:532-543, vocabulary.rs:697-700"]
    BADV["a vocabulary file that exists but does not parse is still an error, exit 1<br/>ontomark-cli/src/main.rs:544-551"]
    PROF{"--profile?<br/>ontomark-cli/src/main.rs:558-578"}
    EST["estate -> ontomark_profile_estate<br/>ontomark-cli/src/main.rs:560"]
    GEN["generic -> Profile::generic<br/>ontomark-cli/src/main.rs:561"]
    YAML["other string -> read and parse YAML file, layout kept as written<br/>ontomark-cli/src/main.rs:562-566"]
    AUTO["unset: estate if estate_shape, else generic<br/>ontomark-cli/src/main.rs:567-568"]
    FLAT["built-in profile on a plain vault takes Layout::flat:<br/>knowledge = the root, no working vault, layout.excluded kept<br/>ontomark-cli/src/main.rs:570-576, ontomark-compile/src/profile.rs:520-526"]
    LCHK["profile.layout.validate before any verb: invalid, escaping or overlapping role roots refuse, exit 2<br/>ontomark-cli/src/main.rs:725, profile/layout.rs:190-192"]
    LOAD["load: layout.root_of per kind, load_excluding each<br/>ontomark-cli/src/main.rs:588-598"]
    START --> EXPL
    EXPL -->|yes| P1
    EXPL -->|no| P2
    P1 --> DISC
    P2 --> DISC
    DISC -->|found| ESTATE
    DISC -->|none| PLAIN
    DISC -.->|parse error| BADV
    ESTATE --> PROF
    PLAIN --> PROF
    PROF --> EST
    PROF --> GEN
    PROF --> YAML
    PROF --> AUTO
    PLAIN --> FLAT
    ESTATE --> LCHK
    FLAT --> LCHK
    LCHK --> LOAD
    n1["INVARIANT: no discovered vocabulary means a plain vault;<br/>selected absent roles refuse, migrate plan included, which checks root_of for every selected kind before planning —<br/>migrate_cmd.rs:144-146<br/>ontomark-compile/src/profile.rs:573-588"]
    n2["INVARIANT: the generic profile is reachable by auto-detection, because only a plain vault<br/>lacks the vocabulary file; an explicit --profile estate on a plain vault still gets the flat layout —<br/>ontomark-cli/src/main.rs:568-576"]
    PLAIN --- n1
    AUTO --- n2
```
- The `--repo` argument starts an upward search (`ontomark-cli/src/main.rs:514-543`). **Changed by 4b9d15d:** the search starts from the canonical path, so implicit cwd and explicit `--repo .` agree (`vocabulary.rs:685-688`), and `migrate plan` refuses an absent selected role (`migrate_cmd.rs:144-146`); both faults were reproduced by the [layout audit](../../estate-review/2026-11-01-ontomark-layout-and-shared-checks.md), and [OM-12](12-shared-layout-checks.md) owns the shared check.

## OM-05.5 Two consumers — visionGraph publishes both vaults from a pinned release, VisionClaw builds knowledge in-tree

> **Superseded** by ET-05.1 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart LR
    subgraph VG["visionGraph publish.yml — narrativegoldmine.com"]
        direction TB
        VGPIN["Pinned release v0.16.0 AND sha256 digest<br/>no build-from-source fallback, in both jobs<br/>publish.yml:53-63"]
        VGDEC["gate job decides: deploy only when a path outside working/ changed or a changed working page is visibility public, a pull request is gated and never deployed<br/>publish.yml:83-132,221"]
        VGFETCH["gh release download, sha256sum --check --strict,<br/>install as ontomark<br/>publish.yml:147-164,269-286"]
        VGVAL["gate job: ontomark validate --vault all, then repair bodies --check, conflicts on knowledge, collision lint, ontomark gate --tier full --vault all<br/>publish.yml:176-213"]
        VGBUILD["build-and-deploy job: ontomark build --vault all --out site-data<br/>--publish-out quartz/content --with-markdown-mirror<br/>--certificate-out --stats<br/>publish.yml:318-324"]
        VGCERT["oo-cert v2.0.1 re-derives the certificate from its premises, digest-pinned<br/>publish.yml:360-375"]
        VGGATE["hard gate: context v1, v2, v3 and v5 and ns v2, v3 and v5 must exist, and a non-empty api/v3/pages, or the publish fails<br/>publish.yml:394-420,441"]
        VGSYNC["after the deploy it still POSTs a corpus-sync dispatch to VisionClaw<br/>publish.yml:689-695"]
        VGPIN --> VGDEC --> VGFETCH --> VGVAL --> VGBUILD --> VGCERT --> VGGATE --> VGSYNC
    end
    subgraph VC["VisionClaw ontology-publish.yml — Pod resources"]
        direction TB
        VCTRIG["CHANGED 2026-11-16: workflow_dispatch only; push, pull_request<br/>and corpus-sync repository_dispatch removed (ADR-2106 amendment)<br/>ontology-publish.yml:4-9"]
        VCCACHE["Cache Cargo registry and target<br/>ontology-publish.yml:157-166"]
        VCBUILD["cargo build --release --locked -p vault<br/>in-tree crate, NOT ontomark<br/>ontology-publish.yml:168-169"]
        VCRUN["vault --repo vault-source build --vault knowledge<br/>--out output/vault — no publish-out, no mirror<br/>ontology-publish.yml:171-175"]
        VCCERT["vault certify then the same oo-cert re-check (ADR-2147)<br/>ontology-publish.yml:181-207"]
        VCLOCAL["live path: the local twin build-local-release.sh runs the same<br/>vault build --vault knowledge on the agentbox, not ontomark<br/>build-local-release.sh:4-9,62"]
        VCTRIG --> VCCACHE --> VCBUILD --> VCRUN --> VCCERT
        VCTRIG -.->|"parked; replaced by"| VCLOCAL
    end
    BIN["ontomark build — ontomark-cli/src/main.rs:886-998"]
    VGBUILD -->|"vault_kinds all -> with_working_publish true"| BIN
    VCRUN -.->|"different binary"| BIN
    n1["EXTERNAL: the two consumers differ — visionGraph uses ontomark with<br/>--vault all, VisionClaw still uses its own vault crate with<br/>--vault knowledge; ADR-OM-005 records this and routes VisionClaw to build --scope machine, see OM-06.1,<br/>publish.yml:318-324, ontology-publish.yml:169-174, ADR-OM-005-estate-alignment-one-producer-explicit-projections.md:40"]
    n2["EXTERNAL: this VisionClaw workflow never invokes ontomark; vault build output<br/>feeds pack-pod-resources.py, ontology-publish.yml:248. ADR-OM-005 decision 2<br/>retires this job, gated — ADR-OM-005-estate-alignment-one-producer-explicit-projections.md:38<br/>CHANGED: it no longer runs on push or corpus-sync, only by manual dispatch,<br/>ontology-publish.yml:4-9; the local twin keeps the vault binary, build-local-release.sh:62.<br/>DIVERGENCE: that vault build writes ns/v2.jsonld and context/v3.jsonld with different contents from ontomark's, see OM-04.6<br/>EXTERNAL: the Agentbox side of the local twin is frozen at its stamp, Stratum is now the runtime"]
    n3["INVARIANT: visionGraph treats the staging tree as wrong unless both<br/>pages/ and working/ exist, because ontomark silently accepts a<br/>knowledge-only build — publish.yml:345-348"]
    n4["DRIFT: the visionGraph deploy still dispatches corpus-sync to VisionClaw, but VisionClaw removed repository_dispatch from its workflow on 16 Nov, so the signal reaches no listener<br/>publish.yml:689-695<br/>ontology-publish.yml:4-9"]
    VGSYNC -.-> n4
    VG --- n1
    VC --- n2
    VGBUILD --- n3
```
- Redaction is not a flag in either workflow: visionGraph gets it from the estate profile (`estate/profile.yaml:226`, `build/mod.rs:715-717`) and never passes `--no-redact-private-links`; the legacy `vault` build kept private links (`ontomark-cli/src/main.rs:472-479`).
- The consumer does not pass `--generated-at`, `--source-commit` or `--stale-after`, so `.generation.json` takes the clock and git (`build/mod.rs:63-67`, `publish.yml:318-324`).

## OM-05.6 C2 contract versus the shipped CLI — what C2 lists that ontomark and vault now split between them

> **Superseded** by ET-14.5 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart LR
    subgraph C2["C2 vault CLI — sovereign-corpus-contracts.md"]
        direction TB
        C2V["validate --vault --strict<br/>sovereign-corpus-contracts.md:88"]
        C2G["gate --tier<br/>sovereign-corpus-contracts.md:99"]
        C2C["conflicts --severity high|all<br/>sovereign-corpus-contracts.md:100"]
        C2B["build --out --vault --stats --with-rvdb<br/>sovereign-corpus-contracts.md:101-102"]
        C2M["migrate --fences-to-properties<br/>sovereign-corpus-contracts.md:103-104"]
        C2Q["find retrieve tree edit create propose<br/>sovereign-corpus-contracts.md:89-98"]
    end
    subgraph OM["ontomark CLI — main.rs"]
        direction TB
        OMV["validate"]
        OMG["gate"]
        OMC["conflicts, severity also medium and low<br/>conflicts.rs:49-56"]
        OMB["build with --with-rvdb, --embed-endpoint and --certificate-out<br/>plus --scope --publish-out --with-markdown-mirror<br/>--generated-at --source-commit --stale-after<br/>--no-redact-private-links<br/>ontomark-cli/src/main.rs:411-480"]
        OMM["migrate list plan apply rollback status<br/>migrate_cmd.rs:22-57"]
        OMRB["review-binding — NOT in C2: prepares a content digest for a human review stamp and writes nothing (ADR-OM-013)<br/>ontomark-cli/src/main.rs:132-133,1062-1082"]
        OMR["repair fences, repair bodies — NOT in C2<br/>ontomark-cli/src/main.rs:164-171"]
        OMX["find retrieve tree edit create apply — ported from vault (ADR-OM-007)<br/>ontomark-cli/src/main.rs:125-137"]
    end
    subgraph VCV["VisionClaw vault crate — crates/vault/src/main.rs"]
        direction TB
        VCM["help text: find, retrieve, tree, edit, create and apply now live in ontomark<br/>crates/vault/src/main.rs:28-29"]
        VCP["still in vault: propose, panel, rank, certify<br/>crates/vault/src/main.rs:48-80"]
    end
    C2V --- OMV
    C2G --- OMG
    C2C --- OMC
    C2B --- OMB
    C2M -.-|"shape differs"| OMM
    C2Q -.-|"moved"| OMX
    C2Q -.-|"propose stays"| VCP
    n1["DRIFT: C2 lists find retrieve tree edit create under vault, but the vault binary's own help says they moved to ontomark and DEPRECATION records them as satisfied;<br/>only propose and panel publish remain, and certify is in no C2 row —<br/>sovereign-corpus-contracts.md:89-98 vs crates/vault/src/main.rs:28-29,76, DEPRECATION.md:95"]
    n2["DIVERGENCE: C2 defines migrate --fences-to-properties; ontomark ships a<br/>registry-driven migrate with five subcommands, and repair, ingest and ground verbs C2 lacks<br/>sovereign-corpus-contracts.md:103 vs ontomark-cli/src/main.rs:147-160,164-170"]
    n3["INVARIANT: one vault parser in ontomark: VAULT_VALUES and vault_kinds in migrate_cmd.rs serve every<br/>verb, and its own kinds() only delegates; the VisionClaw vault crate keeps a separate copy<br/>migrate_cmd.rs:31,62,72-83 vs crates/vault/src/main.rs:171,181"]
    OM --- n1
    OM --- n2
    OM --- n3
```
- The verbs ontomark leaves out are the forum transport only: `propose` and `panel publish` stay in VisionClaw (`ontomark-cli/src/main.rs:52-53`, `DEPRECATION.md:95`).
- No `BuildArgs` option is parsed and left unused: all fourteen reach `build::Options`, the embedder or the report (`ontomark-cli/src/main.rs:411-480,896-919,970`).
- DIVERGENCE: `--no-redact-private-links` overlays the profile setting `publication.redact_private_links` as a `Some(false)` override rather than a separate behaviour (`ontomark-cli/src/main.rs:916`, `build/mod.rs:84`, `ontomark-compile/src/profile.rs:427`).

**Tension (ontomark 6c3f693 vs visionGraph):** Resolved at visionGraph d827715. Since 6c3f693, released in v0.7.3, `build` refuses a `--certificate-out` that is not a directory inside `--out`, because certificate files are now staged into the bundle and share its commit point (`../ontomark/crates/ontomark-compile/src/build/mod.rs:436-474`). The visionGraph workflow pinned release v0.8.0 at that resolution and now pins v0.16.0 (`publish.yml:61`); it passes `--certificate-out site-data/certificate`, inside `--out site-data` (`publish.yml:320`, `publish.yml:323`), so its pairing satisfies the guard.

**Open (ADR-OM-005 reconciliation, 2026-11-02):** the record now says its "sole producer" wording is about publication ownership, not a claim that every consumer is current, and that Agentbox's grouped-proposal adapter and VisionClaw's retained `vault propose` are distinct consumers: a signed multi-page proposal is not evidence that the single-page `apply` path can execute it (`../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md:25`). Its 2026-11-03 repair adds a resource-identity guard to single-page apply and leaves grouped signing, admission and digest checks to the consumers (`{ADR}:21`); see OM-00.

## OM-05.7 whelk-el — the published OWL 2 EL reasoner crate under gate and build

```mermaid
flowchart TB
    subgraph CLIP["ontomark-cli — the two verbs that reason"]
        direction TB
        GATEV["gate builds a WhelkEl classifier<br/>ontomark-cli/src/main.rs:777"]
        BUILDV["build passes WhelkEl to build::run_with<br/>ontomark-cli/src/main.rs:926-931"]
    end
    subgraph COMP["ontomark-compile — feature whelk-el, on by default"]
        direction TB
        FEAT["feature whelk-el enables dep:ontomark-reason, not whelk-el itself<br/>ontomark-compile/Cargo.toml:15-17,24"]
        ADAPT["WhelkEl.classify maps ElInput to axioms and calls ontomark_reason::classify<br/>whelk.rs:29-31; refusals come from ontomark_reason::check, whelk.rs:99-104"]
        ORACLE["whelk-el is only a dev-dependency here: the independent parity oracle<br/>ontomark-compile/Cargo.toml:50-52, whelk.rs:157"]
    end
    subgraph REASON["ontomark-reason 0.1.2 — profile check and classification facade"]
        direction TB
        RDEP["depends on whelk-el 0.1.1<br/>ontomark-reason/Cargo.toml:3-4,18"]
        PREP["accepted axioms translated and handed to a Saturation<br/>classify.rs:222-225"]
    end
    subgraph WEL["crates/whelk-el 0.1.1 — workspace member, own version"]
        direction TB
        META["OWL 2 EL reasoner derived from Whelk and whelk-rs; no I/O,<br/>optional parallel and horned-owl features<br/>whelk-el/Cargo.toml:2-4,14-20"]
        CLASSIFY["classify returns every entailed named subsumption,<br/>pairs to owl:Nothing mark unsatisfiable classes<br/>whelk-el/src/lib.rs:15-18,91-92"]
        SAT["Saturation.run processes at most budget items, so a host<br/>can interleave reasoning and abandon a stale run<br/>reasoner.rs:140-144,236"]
    end
    WASM["ontomark-wasm depends on ontomark-reason too, so the browser engine<br/>reaches the same reasoner — ontomark-wasm/Cargo.toml:18"]
    GATEV --> ADAPT
    BUILDV --> ADAPT
    FEAT --> ADAPT --> RDEP --> PREP --> SAT
    CLASSIFY --> SAT
    ORACLE -.-> CLASSIFY
    WASM --> RDEP
    n1["INVARIANT: whelk-el has no nominal merging, so its nominal consequences are incomplete —<br/>whelk-el/src/lib.rs:67-71; ontomark-reason refuses ObjectHasValue and a one-individual<br/>ObjectOneOf rather than reason over them, ontomark-reason/src/profile.rs:161-172"]
    n2["LIMIT: property ranges, reflexivity, self restrictions and data properties<br/>are not implemented and have no constructor — whelk-el/src/lib.rs:64-65"]
    SAT --- n1
    CLASSIFY --- n2
```
- `whelk-el` is the crates.io package of the same name: a workspace member (`../ontomark/Cargo.toml:15`) whose repository is the workspace's, DreamLab-AI/ontomark (`../ontomark/Cargo.toml:26`). It keeps its own version, 0.1.1, separate from the workspace 0.7.1 (`whelk-el/Cargo.toml:4`, `../ontomark/Cargo.toml:22`).
