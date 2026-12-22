---
id: OM-03
title: vault build — run() gates, staging, promotion and generation identity
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2124, ADR-2125, ADR-2128]
sources:
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/build/page_api.rs
  - ../ontomark/docs/adr/ADR-OM-013-content-bound-review-and-build-provenance.md
  - ../ontomark/crates/ontomark-compile/src/build/attribution.rs
  - ../ontomark/crates/ontomark-compile/src/build/turtle.rs
  - ../ontomark/crates/ontomark-compile/src/input/page.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/reason.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-cli/src/migrate_cmd.rs
  - ../ontomark/crates/ontomark-cli/src/embed.rs
  - ../ontomark/crates/ontomark-compile/src/build/records.rs
  - ../ontomark/crates/ontomark-compile/src/certificate.rs
  - ../ontomark/crates/ontomark-compile/src/check/v3/state.rs
  - ../ontomark/docs/adr/ADR-OM-014-vocabulary-3-the-write-engine-and-estate-temporal-v2.md
  - ../ontomark/crates/ontomark-compile/src/profile.rs
  - ../ontomark/crates/ontomark-compile/src/profile/layout.rs
  - ../ontomark/docs/adr/ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, VisionFlow: fdeab5dc36a859b3b881d7d587af067c88795217}
---

## OM-03.1 build::run_with — Options to promoted bundle, in the order the code runs

> **Superseded** by ET-14.3 at f91dcad (frozen at f91dcad33db1).

```mermaid
sequenceDiagram
    autonumber
    participant CLI as vault build CLI<br/>ontomark-cli/src/main.rs:926
    participant RUN as build::run_with<br/>build/mod.rs:631
    participant IN as walk and load<br/>input/page.rs:509
    participant PUB as publish staging<br/>build/publish.rs:200
    participant PRJ as validate + project<br/>ir/projection.rs:620
    participant RSN as closure + Whelk<br/>reason.rs:554
    participant STG as Staged<br/>build/mod.rs:340
    participant GEN as generation<br/>build/generation.rs:265

    CLI->>RUN: Options incl. scope + Profile + Vocabulary + WhelkEl classifier + optional Embedder (main.rs:902-932)
    RUN->>RUN: profile.layout.validate first: an invalid, escaping or overlapping role root is a LayoutError, exit 2 from main (mod.rs:645, main.rs:489-492)
    RUN->>RUN: scope machine then runs ensure_machine_scope and refuses before any page is read, see OM-06.1 (mod.rs:646-649)
    RUN->>IN: walk_pages ONCE, then inspect_walk census refuses a non-boolean public (mod.rs:661-662)
    RUN->>IN: Vault::load_with_walk(vault_root) on that same walk, then alias_map then Corpus::build_with raw, given the v3 roster under vocabulary 3 (mod.rs:663-677)
    RUN->>IN: working vault: loaded with its own walk and census under machine scope, else sibling_vault only if with_working_publish (mod.rs:696-708)
    RUN->>IN: sibling_vault(other kind) only if redact and no working (mod.rs:718-724)
    RUN->>PUB: stage_redacted_with(publish_vaults, private_links, vocab) = CREDENTIAL GATE, publicity decided by vocabulary (mod.rs:733-734)
    PUB-->>RUN: Err(SecretsFound) exits the CLI with 2, before validate (publish.rs:278-280)
    RUN->>PRJ: validate_with(profile, vault, raw, vocab, Siblings of the other vault and the roster) then ensure no errors, working too under machine (mod.rs:738-772)
    RUN->>PRJ: excluded_identities_of(vault) from the loaded pages, no further read of the vault root (mod.rs:774)
    RUN->>PRJ: project_machine, project_vault_with_links, or project_with_redactor when redaction is off, a redactor that cannot compile is PublicationBlocked Redactor and refuses (mod.rs:777-806)
    RUN->>RSN: closure::compute, backlink_index, Roster::discover, build_graph_attributed (mod.rs:808-815)
    RUN->>RSN: reason::reason over graph.without_deprecated() when present (vocabulary 3 drops deprecated classes from the reasoner input), ADR-2124 cap error returned unwrapped (mod.rs:822-824)
    RUN->>RSN: only with Options.certificate_out, certificate::certify over that same graph, then parity against the classifier's named closure, else CertificateParity refuses and nothing is written, ADR-OM-009 (mod.rs:828-887)
    RUN->>RUN: certificate files are staged under the bundle at out/certificate_out, so they are promoted with it or not at all, and certificate_out must lie below out (mod.rs:851-872, mod.rs:437-474)
    RUN-->>CLI: not is_consistent returns the typed build::Unsatisfiable, ADR-2125 zero-unsatisfiable gate (mod.rs:899-905)
    RUN->>STG: add publish files if public and publish_out is None, else record_external, stage base emitters, including the additive api/v3/pages documents, context/v3.jsonld, and under vocabulary 3 data/history.ttl and context/v5.jsonld, and the optional Markdown mirror (mod.rs:921-1131)
    RUN->>GEN: git_sha + git_dirty unless Options.source is given (mod.rs:1132-1149)
    RUN->>STG: okf bundle staged under okf/ using generation_id (mod.rs:1150-1154)
    RUN->>STG: with an Embedder only, concept_records + embed_all + to_jsonl (mod.rs:1156-1161)
    RUN->>STG: ensure_single_claims, write-once check number one (mod.rs:1164)
    RUN->>GEN: content_digest_of_hashes over loaded page hashes plus reserialised vocabulary, profile is not in this digest, ontology_digest and generation(...) over staged.artifacts (mod.rs:1170-1210)
    RUN->>STG: data marker first, root marker lists it and never itself, check number two (mod.rs:1217-1226)
    RUN->>STG: promote(out) via swap_in, then publish::write_to(publish_out) (mod.rs:1227-1230)
    RUN-->>CLI: Report (mod.rs:1232-1274)
    Note over CLI,RUN: SecretsFound, OutputCollision, ReasoningError,<br/>ScopeConflict, Unsatisfiable and CertificateParity exit 2 in the build arm,<br/>LayoutError exits 2 from main, other errors exit 1 (main.rs:938-972, main.rs:489-494)
```
- **Tension:** bundle files are staged until `promote` (`build/mod.rs:1227`), and the certificate output is now staged into the same bundle beneath `out` (`mod.rs:851-872`), which resolves the earlier split between certificate and bundle (OM-13). The [certificate audit](../../estate-review/2026-11-01-ontomark-reasoning-and-certificates.md) reproduces failures that separate the certificate from the surviving bundle.
- INVARIANT: the credential gate runs after the census, the load and up to two extra vault loads, and before validation (`build/mod.rs:661-734`); its comment now says the census runs earlier still (`mod.rs:688-689`).
- INVARIANT: an unsatisfiable corpus is the typed `build::Unsatisfiable` (`mod.rs:235`) and exits 2 (`main.rs:962-965`), the same refusal class as the ADR-2124 cap error (`main.rs:950-953`); it was an untyped error at exit 1 before the OM-00 reconcile.

## OM-03.2 What `--vault` means, and every place a vault is loaded

> **Superseded** by ET-14.3 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    ARG["CLI --vault knowledge or working or all<br/>vault_kinds(args.vault)<br/>ontomark-cli/src/migrate_cmd.rs:72<br/>ontomark-cli/src/main.rs:892"]
    KIND["kind = Working only when the list is exactly Working and scope is not machine, else Knowledge<br/>ontomark-cli/src/main.rs:896-901"]
    ROOT["Options.vault_root = vault_root(root, profile, kind): the layout's root for the kind, ('.' for a flat vault)<br/>ONE primary root feeds the ontology projection<br/>ontomark-cli/src/main.rs:906<br/>ontomark-cli/src/main.rs:584-586"]
    WIDE["Options.with_working_publish = list contains Working AND kind is Knowledge<br/>ontomark-cli/src/main.rs:903-904"]
    MSC["scope machine: ensure_machine_scope refuses vault working or all, see OM-06.1<br/>build/mod.rs:557<br/>build/mod.rs:564-569"]
    LOAD["walk_pages once with the layout's excluded dirs, then Vault::load_with_walk: kind from profile.layout.kind_of_at(repo_root, vault_root), an undeclared root is LayoutError::UnknownRoot<br/>build/mod.rs:661-669<br/>profile/layout.rs:199-212"]
    MACH["Machine artefacts: Corpus raw, validate, project, closure, Turtle, reason,<br/>indexes, page API, graph tiers, okf, markdown mirror<br/>build/mod.rs:677,742,777,808,935"]
    SW["sibling_vault(Working): the layout's path for the kind under repo_root, loaded with the layout's excluded dirs only if that directory exists<br/>build/publish.rs:379-390<br/>build/mod.rs:704-705"]
    PUBV["publish_vaults = vault + working<br/>build/mod.rs:709-710"]
    STAGE["stage_redacted over publish_vaults: public knowledge/all builds use working content here; machine scope also lists working records, see OM-06.1<br/>build/mod.rs:733-734"]
    OTHER["other_vault = sibling_vault(opposite kind)<br/>only if redact_links AND working is None<br/>build/mod.rs:718-726"]
    PL["PrivateLinks::new over vault + working + other_vault<br/>link resolution only, nothing is published from other_vault<br/>build/mod.rs:727-732"]
    GITD["git_dirty read_paths: vault_root, repo/ontology, plus the working root whenever working or other_vault was loaded<br/>build/mod.rs:1140-1147"]
    N1["INVARIANT: public scope loads working for publication when requested (build/mod.rs:704),<br/>machine scope always loads it (build/mod.rs:696),<br/>dirty paths follow the load (build/mod.rs:1144)<br/>build/mod.rs:76"]
    N2["INVARIANT: in public scope, sibling_vault serves the publish and redaction loads,<br/>and other_vault is read only when working is None, so working is loaded at most once<br/>build/publish.rs:379<br/>build/mod.rs:718"]
    N3["DIVERGENCE: sibling_vault never compares its kind with vault.kind, so a library caller with<br/>vault_root = working plus with_working_publish stages the same vault twice<br/>build/publish.rs:379-390"]
    ARG --> KIND --> ROOT --> LOAD --> MACH
    KIND --> WIDE
    WIDE --> SW --> PUBV --> STAGE
    LOAD --> PUBV
    LOAD --> OTHER --> PL
    SW --> PL
    LOAD --> PL
    PL --> STAGE
    WIDE --> GITD
    KIND -.-> MSC
    MSC --> ML["Machine scope walks and loads working directly<br/>build/mod.rs:696-703"]
    ML --> PUBV
    ML --> PL
    ML --> GITD
    WIDE -.-> N1
    OTHER -.-> N2
    SW -.-> N3
```
- INVARIANT: public `--vault knowledge|all` keeps `working/` out of `corpus`, so OWL membership stays `knowledge/`-only (`ontomark-cli/src/main.rs:887-891`, `build/mod.rs:76-77`); `--vault working` alone makes the WHOLE projection come from `working/` (`main.rs:897-901`).
- INVARIANT: `Options.repo_root` serves git, the vocabulary directory for dirtiness and, since the layout landed, the placement of every sibling vault (`build/mod.rs:1135,1140,1147`, `build/mod.rs:549-553`, `build/publish.rs:384`), so the old `vault_root.parent()` derivations of the repository are gone from vault loading.
- **Debt:** the lexical `Layout::kind_of` (`ontomark-compile/src/profile.rs:596`) is documented as a legacy helper that cannot disambiguate custom folders (`ontomark-compile/src/profile.rs:593-594`) and has no production caller left in the compile crate or the CLI at 4b9d15d; `run_with` and `ensure_machine_scope` use `kind_of_at` (`build/mod.rs:580-584`, `build/mod.rs:665-667`).
- **Debt:** the attribution roster is still read from `vault_root.parent()` (`build/mod.rs:810-814`) while the vocabulary 3 roster is read from `repo_root` (`build/mod.rs:673-676`), so on a flat layout the two can load different files, and a flat layout puts the vault root at `repo_root` itself (`ontomark-compile/src/profile.rs:520-524`, `ontomark-compile/src/profile.rs:561-562`), so for a flat vault the roster is looked up one directory above the repository while the dirtiness check reads `repo_root/ontology` (`build/mod.rs:1140`).

## OM-03.3 Reads of the vault root — one walk, two file reads per page

> **Superseded** by ET-14.2 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    DIR[("vault_root — the vault root itself, no pages/ subfolder (ADR-OM-007)<br/>build/mod.rs:661")]
    WK["0 walk_pages: ONE WalkDir listing, component-wise sort, hidden dirs, excluded top-level folders (templates, bases, assets, journals) and non-regular md reported as skips<br/>input/page.rs:610,638,645-652<br/>build/mod.rs:661"]
    W1["1 inspect_walk: reads each listed file, parses frontmatter, census counts incl. skips<br/>ir/projection.rs:96,118,104<br/>build/mod.rs:662"]
    W2["2 Vault::load_with_walk: reads each listed file again, Page::parse, records source_sha256<br/>input/page.rs:509,521,227<br/>build/mod.rs:663"]
    W3["3 excluded_identities_of: NO walk and NO read, iterates vault.pages for held pages<br/>ir/projection.rs:228<br/>build/mod.rs:774"]
    W4["4 content_digest_of_hashes: pairs of path and the parse-time sha256, no re-read<br/>build/generation.rs:239<br/>build/mod.rs:1170-1192"]
    J["journals/ is an excluded folder of the root walk and gets its own walk inside load_with_walk, loaded and hashed through all_pages, never published<br/>input/page.rs:527-538,535-537<br/>build/mod.rs:1175"]
    C1["Corpus::build_with raw (mod.rs:677)"]
    C2["project(...) inside project_vault_with_links_attributed, result discarded, only the gate matters<br/>ir/projection.rs:645-649"]
    C3["Corpus::build_with(cleaned) after vault.clone() and per-page redaction, then attach_sources<br/>ir/projection.rs:650-651,655,700"]
    R1["redaction of the same body text, three implementations: projection<br/>ir/projection.rs:700, publish render build/publish.rs:174, markdown mirror build/mod.rs:1094"]
    N1["INVARIANT: census and load share one PageWalk, so the dot-directory rule is written once<br/>and a skip is counted as excluded_directory or excluded_not_regular_file, never silently lost<br/>input/page.rs:638<br/>ir/projection.rs:107"]
    N2["DIVERGENCE: each page is still read twice, census then load, so a file edited between the two<br/>is classified on one text and parsed from another, a time-of-check gap the digest no longer widens<br/>ir/projection.rs:118<br/>input/page.rs:521"]
    DIR --> WK
    WK --> W1
    WK --> W2
    W2 --> W3
    W2 --> C1
    W2 --> J
    W2 --> W4
    C1 --> C2
    W2 --> C3
    C3 --> R1
    W1 -.-> N1
    W2 -.-> N2
```
- INVARIANT: `excluded_identities(root)` with its own walk survives as public API (`ir/projection.rs:202`) but `run` calls only `excluded_identities_of` (`build/mod.rs:774`), which filters by `is_unpublished` alone (`projection.rs:114`).
- DIVERGENCE: the hold-back rule is still written in two shapes: `is_unpublished` covers `_misc` at top level only (`input/page.rs:48,670`), while `held_back` (`build/publish.rs:138`) applies `UNPUBLISHED_DIRS` at any depth and adds the site-only `misc` through `HELD_BACK_DIRS` (`publish.rs:134,144-146`); `clean_vault` and `hold_back` use the wider one (`projection.rs:670,711`). ontomark `95208e8` (2026-10-18, estate register ER-18) made the two lists disjoint, so they no longer overlap; the census and `excluded_identities_of` still use the top-level-only `is_unpublished` (`projection.rs:114,231`), which is the divergence that remains.

## OM-03.4 Credential gate and publish staging

> **Superseded** by ET-14.2 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    IN["stage_redacted(vaults, links)<br/>build/publish.rs:200"]
    LOOP["for each vault, for each page in vault.pages<br/>build/publish.rs:224,233"]
    HB{"held_back(rel)?<br/>_misc top level, misc at any depth<br/>build/publish.rs:234"}
    CONS["counts.considered += 1<br/>build/publish.rs:237"]
    PUBQ{"is_public_in(page, kind, vocab)?<br/>build/publish.rs:238"}
    SCAN["secrets::scan on the body AND on the frontmatter as rendered, before link redaction<br/>build/publish.rs:242<br/>build/publish.rs:254"]
    REND["render: frontmatter re-rendered, links redacted, body verbatim<br/>build/publish.rs:169-175"]
    PUSH["StagedPage path = publish/tree/id.md, tree = pages or working<br/>build/publish.rs:267-274<br/>build/publish.rs:157-161"]
    FIND{"any finding?<br/>build/publish.rs:278"}
    ERR["Err(SecretsFound): nothing staged, kind + file + line, never the value<br/>build/publish.rs:279<br/>build/publish.rs:36"]
    IDX["publish/index.md added: OKF section 8 home page, carries public: true<br/>build/publish.rs:281-285<br/>build/publish.rs:304"]
    RET["Staging: files, per_vault counts, redaction tally<br/>build/publish.rs:111-118"]
    BUN["publish_out is None: files go into Staged under their own path as owner<br/>build/mod.rs:924-927"]
    SEP["publish_out is Some: recorded as external artefacts, written by write_to after promote, gate still applied<br/>build/mod.rs:928-933<br/>build/mod.rs:1228-1230<br/>build/mod.rs:71-73"]
    N1["INVARIANT: the frontmatter is scanned as well as the body, so a credential in a frontmatter value<br/>is refused, its line being the line of the rendered block<br/>build/publish.rs:250-261"]
    N2["INVARIANT: the markdown mirror and page API are built from projected records, not from<br/>the scanned bytes, so only publish/ is covered by the gate by construction<br/>build/mod.rs:1076"]
    N3["INVARIANT: publicity follows the vocabulary: under vocabulary 3 a working page is staged and scanned by visibility public, not by public true,<br/>and PrivateLinks and clean_vault use the same rule<br/>build/publish.rs:213-238<br/>ontomark-compile/src/check/v3/state.rs:90-103<br/>build/mod.rs:731"]
    IN --> LOOP --> HB
    HB -- yes --> LOOP
    HB -- no --> CONS --> PUBQ
    PUBQ -- no --> LOOP
    PUBQ -- yes --> SCAN --> REND --> PUSH --> LOOP
    LOOP --> FIND
    FIND -- yes --> ERR
    FIND -- no --> IDX --> RET
    RET --> BUN
    RET --> SEP
    SCAN -.-> N1
    BUN -.-> N2
    PUBQ -.-> N3
```
- INVARIANT: the refusal is a typed error so the CLI exits 2 (`build/publish.rs:66`, `ontomark-cli/src/main.rs:938-941`); `stage` without links is only a wrapper (`publish.rs:191-193`) and `run_with` never calls it.
- DOC-DRIFT: `publish.rs` says `<out>/publish/` is the markdown that is published (`publish.rs:1`) but with `publish_out` it is not in `<out>` at all (`mod.rs:928-933`, `:1228-1230`).
- Under `--scope machine` the gate still scans `working/`'s public pages though nothing is staged into the bundle (`build/mod.rs:691-703`, `build/mod.rs:921-923`), see OM-06.

## OM-03.5 Staged write-once and the promote

```mermaid
flowchart TD
    ADD["Staged.add(path, bytes): owner is the build<br/>build/mod.rs:366-368<br/>build/mod.rs:333"]
    ADDFOR["Staged.add_for(path, bytes, owner): owners map entry<br/>build/mod.rs:372-388"]
    OCC{"path already owned?<br/>build/mod.rs:379"}
    CLASH["recorded in clashes, NOT applied: first writer wins the bytes<br/>build/mod.rs:381"]
    SLOT["owner stored, file pushed to files<br/>build/mod.rs:384-385"]
    CHK1["ensure_single_claims 1: after every emitter, before the stamp<br/>build/mod.rs:1164"]
    ART["artifacts(): sha256 + bytes of every file staged so far, plus the external ones recorded for publish_out<br/>build/mod.rs:361-363, build/mod.rs:401-407<br/>build/generation.rs:40-46"]
    MARK["markers staged AFTER artifacts: data marker, then the root marker that lists it<br/>build/mod.rs:1224-1225"]
    CHK2["ensure_single_claims 2: the only new claims are the two markers<br/>build/mod.rs:1226"]
    ERRC["Err(OutputCollision): CLI exit 2, every clash named<br/>build/mod.rs:395<br/>ontomark-cli/src/main.rs:944-946"]
    PRO["promote(out): write all files into parent/.publication-PID<br/>build/mod.rs:415-430"]
    RET["swap_in: clear a stale retired directory, rename out to .publication-retired-PID if it exists<br/>build/mod.rs:306-312"]
    SWAP["rename stage to out; on error restore retired and delete stage<br/>build/mod.rs:313-327"]
    DEL["retired directory deleted, so no obsolete export survives<br/>build/mod.rs:315-317"]
    WT["write_to(publish_out): files written beside dir in .publish-staging-PID, then the same swap_in<br/>build/publish.rs:355-370<br/>build/mod.rs:1228-1230"]
    N1["INVARIANT: swap_in is two renames, not one: between them out does not exist, and any<br/>pre-existing content of out is replaced wholesale, not merged, the old tree being restored on failure<br/>build/mod.rs:310-313<br/>build/mod.rs:320-327"]
    N2["DIVERGENCE: write_to runs AFTER promote, so a failure there leaves the NEW bundle beside the PREVIOUS<br/>publication tree that swap_in kept, the two no longer one generation<br/>build/publish.rs:370<br/>build/mod.rs:1227-1229"]
    N3["INVARIANT: no marker lists itself, the root marker lists data/.generation.json,<br/>and publish_out files ARE stamped as external artefacts<br/>build/mod.rs:1218-1222<br/>build/mod.rs:361-363"]
    ADD --> ADDFOR --> OCC
    OCC -- yes --> CLASH
    OCC -- no --> SLOT
    SLOT --> CHK1
    CLASH --> CHK1
    CHK1 -- clashes --> ERRC
    CHK1 -- ok --> ART --> MARK --> CHK2
    CHK2 -- clashes --> ERRC
    CHK2 -- ok --> PRO --> RET --> SWAP --> DEL
    DEL --> WT
    RET -.-> N1
    WT -.-> N2
    MARK -.-> N3
```
- INVARIANT: `Staged` is the only writer path for the bundle and holds bytes in memory (`build/mod.rs:340-347`); no emitter can overwrite another silently, a clash names both claimants (`mod.rs:198-209`).
- DOC-DRIFT: the module doc calls step 6 an atomic promotion (`build/mod.rs:12`); the two-rename swap in `mod.rs:310-313` is rolled back on failure but is not a single atomic operation, and the `promote` doc no longer claims it (`mod.rs:409-410`).

## OM-03.6 Generation identity — what the stamp is made of

> **Superseded** by ET-14.4 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    SRC{"Options.source given?<br/>build/mod.rs:1132"}
    GIVEN["commit and dirty taken from the caller<br/>build/mod.rs:1133<br/>ontomark-cli/src/main.rs:911-914"]
    SHA["git_sha(repo_root): git rev-parse HEAD, else unknown<br/>build/generation.rs:202-213<br/>build/mod.rs:1135"]
    PATHS["read_paths: vault_root + repo_root/ontology + the working root whenever working or other_vault was loaded<br/>build/mod.rs:1140-1146"]
    DIRTY["git_dirty: git status --porcelain over those paths, canonicalised, false outside git<br/>build/generation.rs:180-196<br/>build/mod.rs:1147"]
    ID["generation_id: prefix@sha, plus +dirty when dirty; prefix is the profile's GenerationNaming for the repo root, visionGraph for the estate, the directory name otherwise (ADR-OM-008)<br/>build/generation.rs:155-174<br/>build/mod.rs:1150-1151<br/>ontomark-compile/src/profile.rs:695"]
    CD["content_digest_of_hashes: SHA-256 over path, NUL, page source_sha256 hex, newline, sorted by path<br/>every page and journal of every loaded vault, plus the vocabulary<br/>build/generation.rs:239-248<br/>build/mod.rs:1170-1192"]
    OD["ontology_digest: sha256-12 over the asserted graph minus the header subject<br/>build/turtle.rs:693-722<br/>build/mod.rs:1196"]
    GEN["Generation: built_by (compiler name and version, optional), id, commit, dirty, content_digest, ontology_digest, generated_at,<br/>class_count, page_count, vocabulary_version, stale_after, scope, artifacts<br/>build/generation.rs:92-129, build/generation.rs:279-282<br/>build/mod.rs:1198-1211"]
    M1["data/.generation.json = gen.scoped(data): only data/ artefacts, names relative to data/<br/>build/generation.rs:136-152<br/>build/mod.rs:1217"]
    M2[".generation.json = gen plus the data marker entry: every artefact relative to out<br/>build/mod.rs:1218-1225"]
    GA["generated_at: Options value or now_iso, its first 10 chars also become today for graph tiers<br/>build/mod.rs:906-909"]
    N1["DIVERGENCE: neither roster is an input<br/>to content_digest, though both shape published output (the attribution roster the Turtle and page API, the v3 roster certification), which hashes pages, journals and the vocabulary only<br/>build/mod.rs:810-815<br/>build/mod.rs:1170-1192"]
    N2["INVARIANT: C3 now stamps what the code writes: dirty, ontology_digest, scope? on a machine bundle, the data marker and the root marker that lists it<br/>sovereign-corpus-contracts.md:140-156<br/>build/mod.rs:1217-1225"]
    N3["DIVERGENCE: the vocabulary directory is hard-coded to repo_root/ontology for dirtiness,<br/>and the attribution roster is read from vault_root.parent()/ontology while the vocabulary 3 roster is read from repo_root/ontology, up to three roots for one directory<br/>build/mod.rs:675<br/>build/mod.rs:813<br/>build/mod.rs:1140<br/>build/attribution.rs:104"]
    SRC -- yes --> GIVEN --> ID
    SRC -- no --> SHA --> ID
    SRC -- no --> PATHS --> DIRTY --> ID
    ID --> GEN
    CD --> GEN
    OD --> GEN
    GA --> GEN
    GEN --> M1
    GEN --> M2
    CD -.-> N1
    GEN -.-> N2
    PATHS -.-> N3
```
- INVARIANT: `built_by` names the compiler from its own package name and version, never a content author; it is optional so a legacy marker stays valid, and the review summaries on the v3 page API describe source stamps rather than the redacted projection (`build/generation.rs:92-97`, `build/page_api.rs:68-149`, `ADR-OM-013-content-bound-review-and-build-provenance.md:38-45`, ADR-2024).
- INVARIANT: `commit` stays the bare sha even when dirty (`build/generation.rs:99-101`); the sha says which commit, the digest what was read, and the ontology digest what was emitted, so pages alone do not fix the Turtle (`build/mod.rs:1193-1195`).
- INVARIANT: `Roster::discover` is the only reader of `attribution.yaml`, an absent file is an empty roster (`build/attribution.rs:101-109`). It is now called twice with different roots: with `repo_root` for the vocabulary 3 roster that certification, the principal rules and the validators read (`build/mod.rs:673-676`, only under vocabulary 3), and with `vault_root.parent()` for the attribution roster of the Turtle and page API (`build/mod.rs:810-815`). The roster now also carries a `principals:` registry (`build/attribution.rs:71,180-196`).

## OM-03.7 Report, and C3 artefact map — what run() writes versus what C3 lists

> **Superseded** by ET-14.4 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart LR
    subgraph C3["C3 artefacts, sovereign-corpus-contracts.md:110-157"]
        A1["data/ontology.ttl, ontology-inferred.ttl<br/>sovereign-corpus-contracts.md:111-112"]
        A2["data/scaffold-index.json, prose-index.json<br/>sovereign-corpus-contracts.md:113-114"]
        A3["ontology-corpus.records.jsonl, --with-rvdb only<br/>sovereign-corpus-contracts.md:115-122"]
        A4["api/search-index, pages, census, validation-report<br/>sovereign-corpus-contracts.md:123-124"]
        A5["ns/v2.jsonld, api/schema/context.jsonld, context/v1<br/>sovereign-corpus-contracts.md:125-126"]
        A6["data/ontology.json and data/graph tiers<br/>sovereign-corpus-contracts.md:127-128"]
        A7["api/markdown only with the flag<br/>sovereign-corpus-contracts.md:129"]
        A8["publish/ pages, working, index.md<br/>sovereign-corpus-contracts.md:130-138"]
        A9["okf/ and .generation.json<br/>sovereign-corpus-contracts.md:139-156"]
    end
    subgraph RUN["written by run_with()"]
        W1["staged.add ttl and inferred, plus data/history.ttl only under vocabulary 3 (closed statements, never in the ontology the reasoner reads)<br/>build/mod.rs:935-952"]
        W2["scaffold via scaffold_index_with_aliases, prose<br/>build/mod.rs:954-963"]
        W3["records.jsonl only when an Embedder is handed in: concept_records, embed_all, to_jsonl<br/>build/mod.rs:1156-1161<br/>build/records.rs:173"]
        W4["search-index, api/pages/slug, api/v3/pages/slug (the additive review-binding pages), both _domain-index files, census, validation-report<br/>build/mod.rs:967,978-1008"]
        W5["context/v1 and api/schema/context share the v1 document, context/v2 and ns/v2 the v2 document, context/v3 and ns/v3 the v3 document, and under vocabulary 3 context/v5 and ns/v5 (v4 is retired)<br/>build/mod.rs:1012-1033"]
        W6["data/ontology.json, data/graph/name for each tier file<br/>build/mod.rs:1037,1045"]
        W7["api/markdown/name.md gated by with_markdown_mirror<br/>build/mod.rs:1049,1124"]
        W8["publish/ via Staged, or write_to publish_out, and none at all under scope machine<br/>build/mod.rs:921-934,1118-1120"]
        W9["okf/path, then both markers<br/>build/mod.rs:1153,1224-1225"]
    end
    RPT["Report: generation, counts, reasoner mode, published per vault, written, out, redaction, machine<br/>build/mod.rs:140-186"]
    CLI["CLI prints id, out, written; fails when written is 0<br/>ontomark-cli/src/main.rs:976-996"]
    N1["INVARIANT: the records path exists in run_with: the compile crate opens no socket, the host hands<br/>in an Embedder and the CLI supplies the Xinference transport<br/>build/records.rs:61<br/>ontomark-cli/src/embed.rs:30<br/>ontomark-cli/src/main.rs:922-925"]
    N2["INVARIANT: api/pages/_domain-index.json is written and C3 now lists it<br/>build/mod.rs:1003<br/>sovereign-corpus-contracts.md:123"]
    N3["INVARIANT: Report.unsatisfiable is always empty on success, because a non-empty list already<br/>refused the build with build::Unsatisfiable, so the field cannot carry its documented meaning<br/>build/mod.rs:157-161,1244<br/>build/mod.rs:899-905"]
    N4["INVARIANT: reason already returns ReasoningError UnsupportedProfile on classifier refusals,<br/>so is_consistent at the gate can fail only on unsatisfiable classes, and Unsatisfiable names root causes<br/>reason.rs:590-598<br/>build/mod.rs:243-268"]
    A1 --- W1
    A2 --- W2
    A3 --- W3
    A4 --- W4
    A5 --- W5
    A6 --- W6
    A7 --- W7
    A8 --- W8
    A9 --- W9
    W9 --> RPT --> CLI
    A3 -.-> N1
    W4 -.-> N2
    RPT -.-> N3
    RPT -.-> N4
```
- INVARIANT: `Report.written` counts both destinations (`build/mod.rs:1251-1258`) and the CLI refuses a zero (`ontomark-cli/src/main.rs:990-996`); `mod.rs:1253` sums `staged.files` plus the separate publish staging.
- INVARIANT: C3 now says `content_digest` is over sorted `(path, sha256(bytes))` pairs of every byte the build read, pages and journals of every loaded vault plus the vocabulary, not comparable with vault's one-vault digest (`sovereign-corpus-contracts.md:159-163`), which is what `run_with` hashes (`build/mod.rs:1170-1192`, `build/generation.rs:239`); the OM-03 divergence recorded against the earlier C3 text is closed at this stamp.
- **Drift:** C3 lists neither `data/history.ttl` nor `context/v5.jsonld` and `ns/v5.jsonld` (`sovereign-corpus-contracts.md:110-157`), yet `run_with` writes them under vocabulary 3 (`build/mod.rs:940-948`, `build/mod.rs:1029-1033`); it also still names `ns/v2.jsonld` as the context and omits the v3 documents (`sovereign-corpus-contracts.md:125-126`). ontomark's own record of this bundle, ADR-OM-014, is `activation_status: staged` and `implementation_status: partial` (`ADR-OM-014-vocabulary-3-the-write-engine-and-estate-temporal-v2.md:6-7`) while the same record says visionGraph runs vocabulary 3 (`ADR-OM-014-vocabulary-3-the-write-engine-and-estate-temporal-v2.md:17`). C3 also still illustrates page identity as `knowledge/pages/Knowledge Graph` (`sovereign-corpus-contracts.md:106`) while the loader derives the id from the vault-root-relative path with no `pages/` folder (`ontomark-compile/src/input/page.rs:517-520`).

## OM-03.8 Derivation certificate — the optional warrant for the published closure (ADR-OM-009)

```mermaid
flowchart TD
    FLAG["ontomark build --certificate-out DIR → Options.certificate_out<br/>ontomark-cli/src/main.rs:439, ontomark-cli/src/main.rs:918<br/>build/mod.rs:89-95"]
    GRAPH["the asserted graph that is reasoned and published<br/>build/mod.rs:815"]
    REASON["reason::reason graph, classifier → Reasoning.inferred<br/>build/mod.rs:822-824"]
    SPELL["certificate::spell — every triple as N-Triples terms<br/>ontomark-compile/src/certificate.rs:27"]
    CERT["certificate::certify — rdfs-certificate over the spelled triples, oo-cert/1<br/>ontomark-compile/src/certificate.rs:51"]
    PAR{"certificate::parity — certified named subClassOf closure equals the classifier's?<br/>ontomark-compile/src/certificate.rs:63"}
    REFUSE["Err CertificateParity, CLI exit 2, no bundle written<br/>build/mod.rs:98-118<br/>ontomark-cli/src/main.rs:968-971"]
    WRITE["cert.write DIR, generation label from the same prefix and commit as the stamp<br/>build/mod.rs:851-872"]
    REP["Report.certificate: files, digest, certify_ms, counts, the oo-cert command that re-checks it<br/>build/mod.rs:183-185, build/mod.rs:1272"]
    NONE["certificate_out is None → nothing written, nothing checked<br/>build/mod.rs:886"]
    FLAG --> GRAPH --> REASON --> SPELL --> CERT --> PAR
    PAR -- no --> REFUSE
    PAR -- yes --> WRITE --> REP
    FLAG -. unset .-> NONE
    n1["INVARIANT: a generation is never published with a closure its certificate does not cover — parity is enforced inside the build,<br/>ontomark-compile/src/certificate.rs:1-12<br/>build/mod.rs:832-837"]
    n2["INVARIANT: the certificate is an RDFS warrant for the named closure only, and parity is structural because restrictions are emitted on the superclass side of subClassOf; a future emitter that puts one on the subclass side would trip the refusal rather than weaken it,<br/>ontomark-compile/src/certificate.rs:7-12"]
    PAR --- n1
    CERT --- n2
```
**What it shows.** The one new gate between reasoning and the unsatisfiable check: with `--certificate-out`, the build spells the graph it is about to publish, certifies it under the RDFS rule table, compares the certified named subsumptions with the classifier's, and refuses on any difference before writing anything.

**Why it is this way.** ADR-OM-009 (Accepted, owner request of 20 October 2026, active from v0.6.0) makes ontomark, the sole producer of published bundles (ADR-OM-005), also the writer of the warrant a Lean 4 checker can re-verify, instead of leaving that to the `vault` path (`docs/adr/ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md:19-21`).

**Open:** is a bundle published without `--certificate-out` meant to carry no warrant at all? `certificate_out` defaults to absent and the build writes and checks nothing then (`ontomark-compile/src/build/mod.rs:886`, `ontomark-cli/src/main.rs:439`).
