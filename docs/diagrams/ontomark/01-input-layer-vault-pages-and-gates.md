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

## OM-01.3 Frontmatter parse and the public, type and resource gates

> **Superseded** by ET-14.1 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    TXT["page text"]
    SPLIT["frontmatter::split — strip BOM, opening --- must be line 1<br/>input/frontmatter.rs:128-133"]
    NOFM["no opening fence → yaml None, body is whole file, body_line 1, unterminated false<br/>input/frontmatter.rs:134-139"]
    CLOSE["closing --- found → yaml and body, body_line computed<br/>input/frontmatter.rs:141-152"]
    UNCLOSED["opening fence but no closing fence → yaml None, Split.unterminated true<br/>input/frontmatter.rs:164-169"]
    FMPARSE["Frontmatter::parse — empty or null → default, non-mapping → error<br/>input/frontmatter.rs:178-190"]
    PERR["YAML error → VaultError::Frontmatter with path<br/>input/page.rs:212-215"]
    PAGE["Page with Frontmatter map, the exact parsed source kept for review bindings, and its SHA-256<br/>input/page.rs:218-228"]
    UFLAG["Page.unterminated_frontmatter carries the split flag to the census and validate<br/>input/page.rs:225"]
    PUBLIC["Page::is_public — only Value::Bool(true) publishes; absent, false, a string or a number do not<br/>input/page.rs:272-277"]
    BOOL["Frontmatter::boolean takes a YAML bool only — a quoted true is None, never coerced<br/>input/frontmatter.rs:247-252"]
    OKF["Page::okf → OkfBlock::from_frontmatter, never fails<br/>input/page.rs:281-283, input/okf.rs:541"]
    OKFF["type_name, resource, status parse, generated, verified, sources; a Stamp keeps any key beyond by and at (review scope, content binding, via) verbatim in extensions<br/>input/okf.rs:551-565, input/okf.rs:206-213, input/okf.rs:230"]
    ACTOR["an actor is human:, did:nostr: plus 64 lowercase hex (vocabulary 3), process: or agent:; a Source keeps id, resource, rel, at, locator<br/>input/okf.rs:75-81, input/okf.rs:178-187, input/okf.rs:277-291"]
    HV["is_human_verified — any verified stamp by a human: prefix, or by a roster human when one is given<br/>input/okf.rs:571-573, input/okf.rs:578-585"]
    GTYPE["MISSING_TYPE if the role grammar requires a type (rules.requires_type) and the page has none<br/>check/validate.rs:862-868"]
    GINV["INVALID_TYPE if type not in vocab types or working_types, and only when the vocabulary declares types<br/>check/validate.rs:869-882"]
    GREQ["MISSING_REQUIRED for each required key; resource needs iri and has_ontology<br/>check/validate.rs:883-899"]
    GONT["has_ontology = has resource OR has type<br/>ir/model.rs:719"]
    GIRI["MISSING_CLASS_IRI when has_ontology but iri empty<br/>check/validate.rs:570-576"]
    GRES["resource = frontmatter resource else namespace + slug<br/>input/page.rs:258-263"]
    TXT --> SPLIT
    SPLIT --> NOFM
    SPLIT --> CLOSE
    SPLIT --> UNCLOSED
    CLOSE --> FMPARSE --> PERR
    FMPARSE --> PAGE
    NOFM --> PAGE
    UNCLOSED --> PAGE
    PAGE --> UFLAG
    PAGE --> PUBLIC --> BOOL
    PAGE --> OKF --> OKFF --> HV
    OKFF --> ACTOR
    OKFF --> GTYPE --> GINV --> GREQ
    PAGE --> GRES --> GONT --> GIRI
    note1["INVARIANT: an unfenced or absent frontmatter means private — Frontmatter::default has no public key,<br/>input/page.rs:216, input/page.rs:272-277"]
    note2["INVARIANT: an unclosed opening fence is no longer silently private prose — the census refuses it as invalid_input and validate reports UNCLOSED_FRONTMATTER (S3.3),<br/>ir/projection.rs:123-126, check/validate.rs:349-355"]
    PUBLIC --- note1
    UNCLOSED --- note2
```
- **INVARIANT:** under vocabulary 2, and for knowledge pages under 3, every in-tree "is public" decision reads the same rule: `Page::is_public` (`input/page.rs:272-277`), `Frontmatter::boolean` (`input/frontmatter.rs:247-252`) and the build census (`ir/projection.rs:139-143`) accept only a real YAML bool; `validate` reports anything else as `INVALID_PUBLIC_FLAG` (`check/validate.rs:361-374`).
- **DIVERGENCE:** a vocabulary 3 working page is public by `visibility: public`, not by `public: true` (`check/v3/state.rs:90-96`); the staging gate and the projection read that rule, the census does not (see OM-02.5).
- **DIVERGENCE:** `ontomark-model` is still lenient when the profile sets `lenient_booleans` (`ontomark-model/src/profile.rs:604-611`) and the wasm profile has its own strict copy (`ontomark-wasm/src/profile.rs:316-321`); both sit outside the build path.

## OM-01.4 Secrets scanner — body and rendered frontmatter, kind and line never value

> **Superseded** by ET-14.2 at f91dcad (frozen at f91dcad33db1).

```mermaid
sequenceDiagram
    autonumber
    participant V as check/validate.rs<br/>check/validate.rs:312
    participant P as build/publish.rs<br/>build/publish.rs:242
    participant S as input/secrets.rs<br/>input/secrets.rs:166
    participant R as OnceLock regex set<br/>input/secrets.rs:114
    V->>S: scan page.body for EVERY page and journal (:305)
    V->>S: scan the rendered frontmatter block too — S1.2 (:323)
    P->>S: scan page.body for pages public under the vocabulary only (build/publish.rs:238-242)
    P->>S: scan the rendered frontmatter, the bytes render re-emits (build/publish.rs:254)
    S->>R: patterns compiled once, 11 CredentialKind variants (input/secrets.rs:115-157)
    R-->>S: each regex find_iter, byte offset to line by binary search (input/secrets.rs:170-180)
    S-->>V: Finding line and kind, sorted and deduplicated (input/secrets.rs:181-183)
    V->>V: body file line = body_line + finding.line - 1 (check/validate.rs:314) - frontmatter line = finding.line, the block opens on file line 1 (check/validate.rs:339)
    V->>V: Severity::Error SECRET_DETECTED, value never reported (check/validate.rs:315-325)
    S-->>P: Finding list (input/secrets.rs:98-104)
    P->>P: same line arithmetic, SecretsFound blocks the staging (build/publish.rs:246, build/publish.rs:278-280)
    Note over S: INVARIANT: Finding has no value field, so a report cannot echo a secret — input/secrets.rs:94-104
    Note over R: INVARIANT: no credential character class contains a dollar sign, so env references are not matches — input/secrets.rs:106-113
    Note over V: INVARIANT: S1.2 closed — a credential in a sources or title value is seen by validate and by the staging gate alike — check/validate.rs:330, build/publish.rs:254
```
- **INVARIANT:** the build runs the credential gate first, before validation, so a key on a public page gets its own exit code rather than being swallowed by the generic validation failure (`build/mod.rs:679-692`, `build/mod.rs:733`).
- **INVARIANT:** `journals/` pages are secret-scanned by validate (`check/validate.rs:700-701`) but are never staged for publication (`build/publish.rs:229-231`).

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

## OM-01.6 Vocabulary loading, and the input modules with no production caller

> **Superseded** by ET-14.3 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    DISC["Vocabulary::discover — canonicalise the start, then walk up for ontology/vocabulary.yaml<br/>input/vocabulary.rs:669-673, input/vocabulary.rs:685-701"]
    CLIUSE["only caller of discover: ontomark-cli resolve_repo<br/>ontomark-cli/src/main.rs:519"]
    GENERIC["no vocabulary.yaml above the start dir → Vocabulary::generic, estate_shape false — no types, relations or scalars (ADR-OM-008)<br/>ontomark-cli/src/main.rs:532-542, input/vocabulary.rs:647-649"]
    LOADV["Vocabulary::load — read file, wrap error with path<br/>input/vocabulary.rs:656-663"]
    LOADERS["other load callers: migrate plan<br/>migrate/plan.rs:513"]
    FROMYAML["from_yaml_str — serde_yaml, then check, then the per-type rules of the working_types map form<br/>input/vocabulary.rs:711-715"]
    CHECK["check — EL profile, inverse must be a relation, relation vs scalar clash, logical IRI cannot carry signature, min over max<br/>input/vocabulary.rs:718-746"]
    NONEL["error codes NON_EL_VOCABULARY and SIGNATURE_ON_LOGICAL_RELATION<br/>input/vocabulary.rs:73-79"]
    RESERVED["reserved keys always legal: type title resource public ...<br/>input/vocabulary.rs:522-540"]
    KNOWN["is_known_key = relation OR scalar OR reserved, plus valid-from, valid-to, supersedes, superseded-by and statements from vocabulary 3<br/>input/vocabulary.rs:878-883, input/vocabulary.rs:574-580"]
    STRICT["UNKNOWN_KEY when the role grammar says unknown_keys fail — built-in default is the Knowledge role only<br/>input/page.rs:164-166, check/validate.rs:292-302, check/validate.rs:414-417"]
    V3SW["is_v3 — version 3 or later is the one switch for every vocabulary 3 rule; under 2 behaviour and output are the v2 releases'<br/>input/vocabulary.rs:371-374, input/vocabulary.rs:593-594"]
    V3W["working_types as a list or a map of WorkingTypeDef: required keys, status set, memory kind. working_private_store git or pod, default_visibility private only with git, else shared<br/>input/vocabulary.rs:405-417, input/vocabulary.rs:383-390, input/vocabulary.rs:600-613"]
    V3T["input helpers the rules share: parse_utc_seconds, UTC at second precision only, and did:nostr and npub conversion<br/>input/time.rs:34, input/principal.rs:42, input/principal.rs:60"]
    V3RULES["validate builds the v3 Context only under is_v3; the rules live in check/v3, stamps, temporal, state and sources<br/>check/validate.rs:461-463, check/v3/mod.rs:7-15"]
    DEFN["definition::parse — defines-as conjunction of names and existentials<br/>input/definition.rs:167"]
    CODE["CodeMap::scan — only paired fences are code; an opener is matched by ontomark_parse::Fence, so a fence with an info string does not close one<br/>input/code.rs:44-51, input/code.rs:108-125"]
    CODEUSE["used by validate residue check and repair<br/>check/validate.rs:236, check/repair.rs:285"]
    PROMO["promotion::apply — state machine, blockers veto, only a human approves<br/>input/promotion.rs:219-226"]
    PROMOUSE["only Blocker is used outside the module<br/>input/consistency.rs:35, check/conflicts.rs:21, check/validate.rs:826"]
    DISC --> LOADV --> FROMYAML --> CHECK --> NONEL
    FROMYAML --> V3SW
    V3SW --> V3W --> V3RULES
    V3SW --> V3T
    DISC --- CLIUSE
    CLIUSE --> GENERIC
    LOADV --- LOADERS
    CHECK --> RESERVED --> KNOWN --> STRICT
    FROMYAML -.-> DEFN
    CODE --> CODEUSE
    PROMO --> PROMOUSE
    note1["DIVERGENCE: PromotionState, Transition and apply have no caller outside input/promotion.rs — a state machine with no driver in this workspace, input/promotion.rs:30-93"]
    note2["DIVERGENCE: test-only public API — parse_page input/page.rs:686; Vault::get and get_mut are used by the guarded writes, write/create.rs:279, write/apply.rs:405; all_pages is read by the build digest loop, ontomark-compile/src/build/mod.rs:1175"]
    PROMO --- note1
    PROMOUSE --- note2
```
- **Changed at 07f4c1c, still true at 4b9d15d and at f91dcad:** a repository with no `ontology/vocabulary.yaml` is no longer refused: `resolve_repo` falls back to the built-in generic vocabulary (`ontomark-cli/src/main.rs:532-542`), and the validator takes `type` and `status` requirements and the unknown-key policy from the profile's role grammar, not from the vault's name (`check/validate.rs:414-427`, `check/validate.rs:862-868`).
- **DOC-DRIFT:** `parse_page` is documented as the entry point `VisionClaw`'s `CorpusSource::LocalDirectory` calls (`input/page.rs:679-684`), but no caller exists in this workspace.
- **Vocabulary 3, added at f91dcad:** visionGraph declares `version: 3`. The input layer only parses its shape (map-form `working_types`, `working_private_store`, the five knowledge keys); every rule that judges a page under it runs in `check/v3` (`check/v3/mod.rs:1-5`).
- **INVARIANT:** an unparseable or inconsistent vocabulary is a load error naming the file, never a partial vocabulary (`input/vocabulary.rs:659-662`, `input/vocabulary.rs:711-715`).
