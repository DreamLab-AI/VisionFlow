---
id: OM-01
title: Input layer — vault, pages, frontmatter gates, secrets, slugs, vocabulary
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-001, ADR-OM-005, ADR-OM-007, ADR-OM-008]
sources:
  - ../ontomark/crates/ontomark-compile/src/input/mod.rs
  - ../ontomark/crates/ontomark-compile/src/input/page.rs
  - ../ontomark/crates/ontomark-compile/src/input/frontmatter.rs
  - ../ontomark/crates/ontomark-compile/src/input/okf.rs
  - ../ontomark/crates/ontomark-compile/src/input/secrets.rs
  - ../ontomark/crates/ontomark-compile/src/input/slug.rs
  - ../ontomark/crates/ontomark-compile/src/input/consistency.rs
  - ../ontomark/crates/ontomark-compile/src/input/vocabulary.rs
  - ../ontomark/crates/ontomark-compile/src/input/promotion.rs
  - ../ontomark/crates/ontomark-compile/src/input/definition.rs
  - ../ontomark/crates/ontomark-compile/src/input/code.rs
  - ../ontomark/crates/ontomark-compile/src/input/time.rs
  - ../ontomark/crates/ontomark-compile/src/input/principal.rs
  - ../ontomark/crates/ontomark-compile/src/check/v3/mod.rs
  - ../ontomark/crates/ontomark-compile/src/check/v3/state.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/ir/model.rs
  - ../ontomark/crates/ontomark-compile/src/check/validate.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/redact.rs
  - ../ontomark/crates/ontomark-compile/src/migrate/plan.rs
  - ../ontomark/crates/ontomark-model/src/mint.rs
  - ../ontomark/crates/ontomark-model/src/profile.rs
  - ../ontomark/crates/ontomark-wasm/src/profile.rs
  - ../ontomark/crates/ontomark-parse/src/frontmatter.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-compile/src/check/repair.rs
  - ../ontomark/crates/ontomark-compile/src/check/bodies.rs
  - ../ontomark/crates/ontomark-compile/src/check/conflicts.rs
  - ../ontomark/crates/ontomark-compile/src/ir/closure.rs
  - ../ontomark/crates/ontomark-compile/src/build/indexes.rs
  - ../ontomark/crates/ontomark-compile/src/build/turtle.rs
  - ../ontomark/crates/ontomark-compile/tests/probe_consistency.rs
  - ../ontomark/crates/ontomark-compile/src/profile.rs
  - ../ontomark/crates/ontomark-compile/src/profile/layout.rs
  - ../ontomark/crates/ontomark-compile/src/write/apply.rs
  - ../ontomark/crates/ontomark-compile/src/write/create.rs
verified_commit: f91dcad33db16ead18c16d8eafe8a1370fbf1e55
---

## OM-01.1 Vault root to Vault — pages, journals, skips

```mermaid
flowchart TD
    CLI["ontomark-cli load per VaultKind — vault_root from profile.layout.root_of, then Vault::load_excluding with layout.excluded_dirs<br/>ontomark-cli/src/main.rs:588-598; run() first checks the layout, ontomark-cli/src/main.rs:725"]
    BUILD["build::run_with — layout.validate, then walk_pages once with the layout's excluded dirs, inspect_walk census, then Vault::load_with_walk with the role from kind_of_at<br/>build/mod.rs:645, build/mod.rs:655-669"]
    LOADW["Vault::load_with_walk — loads the files of a PageWalk the caller already made<br/>input/page.rs:509"]
    LOAD["Vault::load root, kind — load_excluding with the built-in EXCLUDED_DIRS<br/>input/page.rs:467-468"]
    LOADX["Vault::load_excluding root, kind, excluded — the root is the content root, no pages dir<br/>input/page.rs:476-481"]
    MERGE["the built-in EXCLUDED_DIRS always apply; the caller's list only adds folders<br/>input/page.rs:488-493"]
    NOTDIR["root is not a directory → VaultError::NotAVault<br/>input/page.rs:482-487"]
    WALK["walk_pages root, merged folders — see OM-01.2<br/>input/page.rs:494"]
    ID["id = vault-root-relative path without .md, backslash to slash<br/>input/page.rs:517-520"]
    READ["read_to_string, io error carries the path<br/>input/page.rs:521"]
    PARSE["Page::parse path, rel_path, id, text — see OM-01.3<br/>input/page.rs:522"]
    JLINK["a symlinked journals root → VaultError::NotAVault<br/>input/page.rs:528, input/page.rs:448-458"]
    JDIR{"root/journals is a dir?<br/>input/page.rs:527-531"}
    JRETAIN["root-walk skips for journals/ are dropped: this walk loads them<br/>input/page.rs:535-537"]
    JWALK["walk_pages journals_dir with no exclusions — same walker<br/>input/page.rs:538"]
    JID["journal id = relative stem, not a date check<br/>input/page.rs:543-546"]
    JPARSE["Page::parse into journals Vec<br/>input/page.rs:552"]
    JSKIP["journal skips re-rooted under journals/<br/>input/page.rs:554-557"]
    VAULT["Vault root, kind, pages, journals, skipped<br/>input/page.rs:428-444"]
    JDATE["journal_date only checked later, by validate → JOURNAL_NOT_DATED<br/>check/validate.rs:712-718"]
    CLI --> LOADX
    BUILD --> LOADW
    LOAD --> LOADX --> NOTDIR
    LOADX --> MERGE --> WALK --> LOADW --> ID --> READ --> PARSE --> JLINK --> JDIR
    JDIR -- yes --> JRETAIN --> JWALK --> JID --> JPARSE --> JSKIP --> VAULT
    JDIR -- no --> VAULT
    VAULT -.-> JDATE
    note1["INVARIANT: journal separation no longer depends on the caller — load_excluding and Layout::excluded_dirs both start from EXCLUDED_DIRS,<br/>input/page.rs:488-493, ontomark-compile/src/profile.rs:530-538; TENSION: load_with_walk still trusts a caller's PageWalk, input/page.rs:509"]
    note2["INVARIANT: the first malformed frontmatter or unreadable file aborts the whole load — Page::parse errors propagate,<br/>input/page.rs:522"]
    note3["INVARIANT: one listing feeds the census, the load and the held-page identities — the PageWalk made at build/mod.rs:661 is passed on,<br/>ir/projection.rs:96, ir/projection.rs:228 — see OM-01.2"]
    VAULT --- note1
    PARSE --- note2
    BUILD --- note3
```
- **EXTERNAL:** the whole `input/` tree is a temporary stand-in relocated from VisionClaw `vault-core`, to be deleted once the input adapter reads `ontomark-model` (`input/mod.rs:3-8`); ADR-OM-001 owns that replacement.
- **DIVERGENCE:** `ontomark-parse` carries its own frontmatter reader (`ontomark-parse/src/frontmatter.rs:1-9`) beside the one used here (`input/frontmatter.rs:128`); the two are not shared in production.
- **Changed at 07f4c1c, still true at 4b9d15d and at f91dcad:** the Logseq-era `pages/` folder is gone. A vault is an ordinary Obsidian vault whose pages sit at the vault root (`input/page.rs:7-14`, ADR-OM-007); where that root sits under the repository is the profile's layout (`ontomark-cli/src/main.rs:584-586`), and a page id is its root-relative path (`input/page.rs:517-520`). The old `load_vault` entry that guessed the role from a folder name no longer exists; the role is the layout's, named by `VaultKind::role_name` (`input/page.rs:155`).

## OM-01.2 walk_pages — what is declined, reported, and the one listing every consumer shares

```mermaid
flowchart TD
    W["walk_pages dir, excluded — WalkDir, child follow_links false;<br/>this does not reject a symlinked root<br/>input/page.rs:610-614"]
    ISMD{"extension is md?<br/>input/page.rs:620-622"}
    DROPNONMD["non-md → continue, not reported<br/>input/page.rs:620-622"]
    ISFILE{"entry is a regular file?<br/>input/page.rs:626"}
    DROPSYM["symlink or device → Skip NotARegularFile, reported; a directory named .md is not a page and is not reported<br/>input/page.rs:627-636, input/page.rs:84-97"]
    HIDDEN{"any path component starts with a dot?<br/>input/page.rs:638"}
    SKIP["Skip HiddenDirectory<br/>input/page.rs:639-643"]
    EXCL{"nested file whose first component is in excluded?<br/>input/page.rs:645-647"}
    SKIPX["Skip ExcludedDirectory — templates, bases, assets, journals or the profile's layout.excluded<br/>input/page.rs:648-652"]
    KEEP["rels.push parts<br/>input/page.rs:654"]
    SORT["component-wise sort of rel paths, skips sorted by path<br/>input/page.rs:656-657"]
    OUT["PageWalk files, skipped<br/>input/page.rs:124-129"]
    W --> ISMD
    ISMD -- no --> DROPNONMD
    ISMD -- yes --> ISFILE
    ISFILE -- no --> DROPSYM
    ISFILE -- yes --> HIDDEN
    HIDDEN -- yes --> SKIP
    HIDDEN -- no --> EXCL
    EXCL -- yes --> SKIPX
    EXCL -- no --> KEEP
    KEEP --> SORT --> OUT
    UNPUB["_misc is NOT declined here — publication rule, kept as a page<br/>input/page.rs:48, input/page.rs:605-606"]
    CALLERS["callers: Vault::load_excluding, build::run_with, migrate read_considered, repair, bodies<br/>input/page.rs:494, build/mod.rs:661, migrate/plan.rs:385, check/repair.rs:391, check/bodies.rs:795"]
    CENSUS["inspect_walk — the census over the SAME PageWalk: a hidden or excluded-folder skip counts excluded_directory, a non-regular file excluded_not_regular_file<br/>ir/projection.rs:96, ir/projection.rs:104-109"]
    CENSUSF["per file: _misc excluded_directory, unreadable or unterminated fence invalid_input, public not a YAML bool invalid_publication_flag<br/>ir/projection.rs:114-116, ir/projection.rs:123-126, ir/projection.rs:139-142"]
    HELD["excluded_identities_of reads the held pages out of the loaded Vault — no second walk or parse<br/>ir/projection.rs:228-236"]
    RUN["build::run_with walks once, then census, load and held identities all read that listing<br/>build/mod.rs:661-663, build/mod.rs:774"]
    OUT --- CALLERS
    OUT --- UNPUB
    RUN --> OUT
    RUN --> CENSUS --> CENSUSF
    RUN --> HELD
    note1["INVARIANT: every skip is reported — hidden directories, excluded folders and non-regular files reach Vault.skipped and the census counts, input/page.rs:111-113, input/page.rs:440-443"]
    note2["INVARIANT: the doc names the skip classes, input/page.rs:601-604; the hidden test is on every component including the file name, input/page.rs:638"]
    note3["INVARIANT: only a nested file is excluded — a root file called templates.md is a page, input/page.rs:645-647"]
    OUT --- note1
    HIDDEN --- note2
    EXCL --- note3
```
- **INVARIANT:** `UNPUBLISHED_DIRS = ["_misc"]` (`input/page.rs:48`) is applied twice: `is_unpublished` at the top level (`input/page.rs:670-675`) and, since 07f4c1c, at any depth by `held_back`, which also holds back `misc` (`build/publish.rs:134`, `build/publish.rs:138-148`). `HELD_BACK_DIRS` lists only the site-only `misc`, so the two lists no longer restate each other (`build/publish.rs:131-133`).
- **INVARIANT:** hidden-directory, excluded-folder and non-regular-file skips are reported on `Vault.skipped` (`input/page.rs:440-443`) and travel into the validation report (`check/validate.rs:403`).

**Changed by 4b9d15d (2026-11-02 restamp).** The two faults the [2026-11-01 layout audit](../../estate-review/2026-11-01-ontomark-layout-and-shared-checks.md) reproduced are closed in source: an empty exclusion list can no longer load journals twice, because `load_excluding` and `Layout::excluded_dirs` both start from `EXCLUDED_DIRS` (`input/page.rs:488-493`, `ontomark-compile/src/profile.rs:530-538`); a symlinked `journals/` root is refused (`input/page.rs:528`); and the CLI and the build check role roots for overlap and escape before any page is read (`ontomark-cli/src/main.rs:725`, `build/mod.rs:645`, `profile/layout.rs:190`). [OM-12](12-shared-layout-checks.md) owns that check. Low-level `walk_pages` still accepts an explicit list, so the journal tree can be walked on its own (`input/page.rs:538`).

## OM-01.5 Slug derivation and the consistency vocabulary

```mermaid
flowchart TD
    TITLE["Page::title — frontmatter title, else file stem<br/>input/page.rs:233-244"]
    SLUGP["Page::slug — frontmatter slug, else slugify of title<br/>input/page.rs:248-253"]
    SLUGIFY["slugify — lowercase, non a-z0-9 runs to dash, trim dashes<br/>input/slug.rs:28-32"]
    RE["Regex non-slug compiled once<br/>input/slug.rs:14-17"]
    REFSLUG["ref_slug — text after the last colon, no re-slugify<br/>input/slug.rs:46-48"]
    TARGET["target_slug — kebab target verbatim, else slugify<br/>input/slug.rs:65-75"]
    THING["is_thing — thing, owl-thing, owl:thing<br/>input/slug.rs:80-85"]
    U1["closure.rs uses ref_slug and is_thing<br/>ir/closure.rs:19, ir/closure.rs:123-124"]
    U2["indexes.rs uses ref_slug<br/>build/indexes.rs:13, build/indexes.rs:58"]
    U3["Corpus links use target_slug<br/>ir/model.rs:714"]
    U4["Corpus resolve fallback uses plain slugify, not target_slug<br/>ir/model.rs:618"]
    CKEY["class_key — tail after last slash hash or colon, lowercased<br/>input/consistency.rs:62-69"]
    TAX["is_taxonomic → Taxonomy::is_taxonomy_node<br/>input/consistency.rs:87-89"]
    CDP["check_disjoint_pair — refuse taxonomic, self, or no shared parent<br/>input/consistency.rs:100-131"]
    CALL["check_disjointness calls it per disjoint-with target<br/>check/validate.rs:802-818"]
    TTL["turtle uses is_taxonomic and OWL_DISJOINT_WITH<br/>build/turtle.rs:408-426"]
    WHELK["whelk_inconsistent blocker shape<br/>input/consistency.rs:144-149"]
    TITLE --> SLUGP --> SLUGIFY --> RE
    SLUGIFY --> TARGET
    REFSLUG --> U1
    REFSLUG --> U2
    TARGET --> U3
    SLUGIFY --> U4
    CKEY --> TAX --> CDP --> CALL
    TAX --> TTL
    CDP -.-> WHELK
    note1["DIVERGENCE: a second slugify exists, hand-rolled without regex, in ontomark-model — ontomark-model/src/mint.rs:73-88"]
    note2["DIVERGENCE: whelk_inconsistent has no production caller; only tests/probe_consistency.rs:114 builds it,<br/>despite input/consistency.rs:3-6 saying both write paths read it"]
    note3["DIVERGENCE: link refs use target_slug at ir/model.rs:714 but the resolve closure uses slugify at ir/model.rs:618; they differ on kebab input with leading, trailing or doubled dashes"]
    SLUGIFY --- note1
    WHELK --- note2
    U4 --- note3
```
- **DIVERGENCE:** `iri_for` had no caller and was removed in 8d654d1; the class IRI is built inline from `Page::resource` (`input/page.rs:258-263`) and the resolve fallback (`ir/model.rs:618`).
- **EXTERNAL:** the module doc says the sibling-only rule is shared with VisionClaw's elevation actor (`input/consistency.rs:3-6`); that consumer is not in this repo.
