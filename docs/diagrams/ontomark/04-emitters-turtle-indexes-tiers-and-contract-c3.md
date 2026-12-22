---
id: OM-04
title: Artefact emitters — Turtle, reasoner, indexes, NGG1 tiers, WebVOWL, OKF, against contract C3
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-001, ADR-OM-004, ADR-OM-009, ADR-OM-013, ADR-2024, ADR-2124, ADR-2128]
sources:
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/turtle.rs
  - ../ontomark/crates/ontomark-compile/src/build/indexes.rs
  - ../ontomark/crates/ontomark-compile/src/build/page_api.rs
  - ../ontomark/crates/ontomark-compile/src/build/graph_tiers.rs
  - ../ontomark/crates/ontomark-compile/src/build/ngg1.rs
  - ../ontomark/crates/ontomark-compile/src/build/webvowl.rs
  - ../ontomark/crates/ontomark-compile/src/build/okf.rs
  - ../ontomark/crates/ontomark-compile/src/build/records.rs
  - ../ontomark/crates/ontomark-compile/src/reason.rs
  - ../ontomark/crates/ontomark-compile/src/certificate.rs
  - ../ontomark/crates/ontomark-compile/src/whelk.rs
  - ../ontomark/crates/ontomark-compile/src/ir/model.rs
  - ../ontomark/crates/ontomark-compile/src/ir/closure.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/check/validate.rs
  - ../ontomark/crates/ontomark-ngg1/src/lib.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/docs/adr/ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, visionflow: fdeab5dc36a859b3b881d7d587af067c88795217}
---

## OM-04.1 Emitter by emitter — corpus selector, output, C3 artefact

```mermaid
flowchart LR
    PROJ["Corpus handed to every emitter is already public-only<br/>records = split.public clean_record, machine scope forks, see OM-06.1<br/>projection.rs:522-526<br/>all projection paths, mod.rs:777-806"]
    TTL["turtle::serialise of build_graph_attributed<br/>selector: records filtered by public_only AND has_ontology<br/>turtle.rs:243-246<br/>call mod.rs:815,935"]
    INF["reason::inferred_turtle<br/>selector: none, takes the Reasoning not the corpus<br/>reason.rs:685<br/>call mod.rs:949-952"]
    SCA["scaffold_index_with_aliases, with scaffold_index as the no-alias wrapper<br/>selector: public_classes<br/>indexes.rs:99-106, indexes.rs:130<br/>call mod.rs:954-961"]
    PRO["prose_index<br/>selector: public<br/>indexes.rs:297<br/>call mod.rs:962-963"]
    SRCH["search_index<br/>selector: public<br/>indexes.rs:352<br/>call mod.rs:965-967"]
    PG["page_api::build_attributed + domain index, and build_v3 over the same inputs<br/>selector: public<br/>page_api.rs:160, page_api.rs:68-149<br/>call mod.rs:972-984, mod.rs:985-1002"]
    HIST["turtle::build_history_graph, only under vocabulary 3: closed statements as rdf:Statement, never read by the reasoner<br/>selector: records filtered r.public AND has_ontology AND iri not empty<br/>turtle.rs:1175-1182<br/>call mod.rs:940-948"]
    CEN["census + validation-report<br/>selector: none, inputs are census and report<br/>mod.rs:1004-1008"]
    CTX["okf::context, okf::context_v2 and okf::context_v3 to six paths, and okf::context_v5 to two more only under vocabulary 3<br/>selector: none, vocabulary only<br/>okf.rs:31, okf.rs:182, okf.rs:207<br/>mod.rs:1012-1033"]
    VOWL["webvowl::build<br/>selector: records filtered r.public AND has_ontology<br/>webvowl.rs:60-63<br/>call mod.rs:1036-1039"]
    TIER["graph_tiers::emit<br/>selector: records filtered r.public AND has_ontology<br/>graph_tiers.rs:195-198<br/>call mod.rs:1043-1046"]
    MIR["markdown mirror, only with the flag<br/>selector: public<br/>mod.rs:1049,1065,1075"]
    OKF["okf::bundle<br/>selector: public_classes<br/>okf.rs:239<br/>call mod.rs:1152-1154"]
    GEN["two .generation.json markers<br/>mod.rs:1217-1225"]
    CERT["certificate::certify of the graph the reasoner read, only with --certificate-out<br/>selector: none, takes the Graph and checks parity against the Reasoning<br/>certificate.rs:51,63<br/>call mod.rs:828-887"]
    PROJ --> TTL & SCA & PRO & SRCH & PG & VOWL & TIER & MIR & OKF & HIST
    HIST --> C16["C3 does not list data/history.ttl, context/v5.jsonld or ns/v5.jsonld (DRIFT, sovereign-corpus-contracts.md:110-157)<br/>mod.rs:942, mod.rs:1031"]
    TTL --> C1["C3 data/ontology.ttl<br/>mod.rs:935"]
    INF --> C2["C3 data/ontology-inferred.ttl<br/>mod.rs:950"]
    SCA --> C3["C3 data/scaffold-index.json<br/>mod.rs:961"]
    PRO --> C4["C3 data/prose-index.json<br/>mod.rs:963"]
    SRCH --> C5["C3 api/search-index.json<br/>mod.rs:967"]
    PG --> C6["C3 api/pages/SLUG.json<br/>mod.rs:980, and api/v3/pages/SLUG.json with a reviewBinding block<br/>mod.rs:997<br/>plus api/pages/_domain-index.json, which C3 lists, and api/v3/pages/_domain-index.json<br/>mod.rs:1002-1003, sovereign-corpus-contracts.md:123"]
    CEN --> C7["C3 api/census.json, api/validation-report.json<br/>mod.rs:1004-1006"]
    CTX --> C8["C3 ns/v2.jsonld, api/schema/context.jsonld, context/v1.jsonld, context/v2.jsonld, plus context/v3.jsonld and ns/v3.jsonld, and under vocabulary 3 context/v5.jsonld and ns/v5.jsonld<br/>mod.rs:1014-1033"]
    VOWL --> C9["C3 data/ontology.json<br/>mod.rs:1037"]
    TIER --> C10["C3 data/graph/ overview.json, domain-*.bin, full.bin, stats.json, bridges.json<br/>mod.rs:1045"]
    MIR --> C11["C3 api/markdown/, off by default<br/>mod.rs:1124"]
    OKF --> C12["C3 okf/ index.md and concept files<br/>mod.rs:1153"]
    GEN --> C13["C3 .generation.json and data/.generation.json<br/>mod.rs:1224-1225, sovereign-corpus-contracts.md:153"]
    INF -.-> CERT
    NC["INVARIANT: the certified named closure must equal the classifier's inferred set or run_with returns CertificateParity before anything is written, mod.rs:832-839, certificate.rs:63-67; the CLI exits 2, ontomark-cli/src/main.rs:968-971<br/>DRIFT: the C3 file listing names no certificate output, sovereign-corpus-contracts.md:111, while ADR-OM-009 decides every published closure carries one, ADR-OM-009-every-published-closure-carries-a-derivation-certificate.md:44"]
    CERT --- NC
    CERT --> C15["not in C3: oo-cert/1 asserted.tsv, derivations.tsv, asserted.sha256, scope.tsv,<br/>staged with the bundle under a --certificate-out directory that must lie below --out,<br/>so it is promoted with the bundle or not at all<br/>mod.rs:851-872, mod.rs:437-474"]
    REC["records::concept_records then embed_all, only when the host hands run_with an Embedder<br/>selector: none, reads the scaffold and prose indexes<br/>records.rs:103, records.rs:173<br/>call mod.rs:1156-1160"]
    SCA --> REC
    PRO --> REC
    REC --> C14["C3 data/ontology-corpus.records.jsonl, --with-rvdb<br/>records.rs:38<br/>mod.rs:1160"]
```
- **DIVERGENCE:** `ontology-corpus.records.jsonl` is staged only when the host passes an `Embedder` to `run_with` (`mod.rs:1156-1160`), so plain `run` never writes it. **Corrected at 4b9d15d:** `api/pages/_domain-index.json` (`mod.rs:1003`), `context/v1.jsonld` (`mod.rs:1014`) and `data/.generation.json` (`mod.rs:1224`) are all listed in C3 (`sovereign-corpus-contracts.md:123`, `sovereign-corpus-contracts.md:126`, `sovereign-corpus-contracts.md:153`); this panel previously said they were not.
- **INVARIANT:** the selector split is `public()` for per-page artefacts and `public_classes()`, which also requires `EntityType::Class` (`ir/model.rs:832-836`), for scaffold, OKF and `class_count`; Turtle, WebVOWL and NGG1 use the inline `public AND has_ontology AND iri` filter (`turtle.rs:246`, `webvowl.rs:63`, `graph_tiers.rs:198`), so they include individuals and the others do not. The corpus is already public-only, so each `r.public` test is a second filter (`turtle.rs:177-181`). Under `--scope machine` only the page API and search index read the merged corpus (`mod.rs:916`), see OM-06.
- **DIVERGENCE:** `class_count` counts `public_classes()` un-deduplicated (`mod.rs:911`), `page_count` is `listed.records.len()` (`mod.rs:917`), scaffold `counts.classes` keeps the first record per class slug (`indexes.rs:138-139`) and `stats.json` `pages` counts distinct page ids (`graph_tiers.rs:201-210`); within each pair (class count against scaffold classes, page count against distinct pages) they can differ only if two records share a slug; across the pairs they count different populations, public classes against every listed record, which `DUPLICATE_IRI` refuses (`check/validate.rs:681`) and `Staged` write-once refuses for OKF paths (`mod.rs:372`), so the gap is theoretical.

## OM-04.2 Turtle graph build — one function, header last, digest feeds the version IRI

```mermaid
flowchart TD
    CALL["run calls build_graph_attributed public_only=true<br/>mod.rs:815"]
    DECL["Declare skos:Concept, annotation props, object props, maturity<br/>turtle.rs:213-237"]
    SEL["records = corpus.records filtered<br/>public_only or r.public AND has_ontology AND iri not empty<br/>turtle.rs:243-246"]
    DECLSET["declared = set of every selected iri_to_uri<br/>turtle.rs:249-252"]
    CLS["Per record: owl:Class or NamedIndividual, label, comment,<br/>sourceDomain, qualityScore, hasMaturity, slug<br/>turtle.rs:272-350"]
    SUBC["rdfs:subClassOf per parent, plus skos:broader when the parent is a taxonomy node<br/>turtle.rs:284-296"]
    REL["One property per relation key, every target kept, declared or not<br/>turtle.rs:352-357"]
    RESTR["Existential restrictions, only both endpoints declared<br/>turtle.rs:373-400"]
    DISJ["owl:disjointWith, only when vocabulary registers the key<br/>turtle.rs:408-431"]
    DEFS["owl:equivalentClass from defines-as, all or nothing<br/>turtle.rs:441-457"]
    STUB["Hardcoded 13-name object-property list: undeclared ngm targets become skos:Concept stubs<br/>turtle.rs:489-528"]
    V3A["Vocabulary 3 only: declare_v3_annotation_properties, emit_v3 per record, typed sources and open statements, prov:actedOnBehalfOf once per instrument and principal pair<br/>turtle.rs:238-239,325,461-487"]
    PARC["Every page-less is-a parent is declared owl:Class with a slug label, so the file is OWL 2 DL and classification is unchanged<br/>turtle.rs:530-565"]
    HDR["Header added last: versionIRI = ontology_iri / ontology_digest of every non-header triple<br/>turtle.rs:569-590"]
    DIG["ontology_digest: sorted N-Triples lines, header subject skipped, sha256_12<br/>turtle.rs:693-723"]
    SER["serialise: prefixes sorted, subjects in graph order<br/>turtle.rs:1421-1469"]
    GENM["Same digest recomputed for the marker<br/>mod.rs:1196"]
    CALL --> DECL --> SEL --> DECLSET --> CLS --> SUBC --> REL --> RESTR --> DISJ --> DEFS --> STUB --> PARC --> HDR --> SER
    HDR -.-> DIG
    CLS -.-> V3A
    SER --> GENM
```
- **INVARIANT:** the header is built last so `owl:versionIRI` addresses everything above it and none of it addresses itself (`turtle.rs:567-570`); `run` recomputes `ontology_digest` on the finished graph (`mod.rs:1196`), the same value because the header subject is skipped (`turtle.rs:696-698`), a duplicated computation rather than a shared one.
- **DIVERGENCE:** the stub list is a hardcoded array of 13 property names (`turtle.rs:491-505`), a third copy of the relation set beside the vocabulary-driven `declare_object_properties` list (`turtle.rs:760-773`); a relation the vocabulary adds is declared but never stubbed.
- **DIVERGENCE:** `build_graph` with `public_only=false` is called by the CLI `gate` command on the raw, unprojected corpus (`ontomark-cli/src/main.rs:791`), so that graph holds private classes; it is a gate-only graph and is never serialised.

## OM-04.3 Reasoner — mode decision, transitive cap, consistency gate

```mermaid
flowchart TD
    DEPR["graph.without_deprecated drops a deprecated class and its axioms from the reasoner input, None under vocabulary 2, and the certificate is cut from the same input<br/>mod.rs:819-824, mod.rs:831<br/>turtle.rs:1272"]
    ENTRY["reason graph, classifier<br/>reason.rs:554"]
    CAPD["reason_capped with RELEVANT_TRANSITIVE_CAP = 2000<br/>reason.rs:473,555-556"]
    EXTR["extract: classes, sub-properties, transitive, existentials, definitions<br/>reason.rs:283"]
    NODEF{"axioms.definitions empty?<br/>reason.rs:570"}
    SKIP["Skip: no existentials given to the reasoner<br/>reason.rs:270"]
    KEEP["Relevant: keep existentials over a sub or super property of a definition property<br/>reason.rs:272-278,573"]
    OVER{"kept over transitive properties > cap?<br/>reason.rs:574-578"}
    ERR["Err RelevantOverCap, reported under code WHELK_RELEVANT_CAP<br/>reason.rs:477,507,580"]
    CLASSIFY["classifier.refusals, then named_subsumptions<br/>reason.rs:628-632"]
    SPLIT["Drop asserted pairs, Thing, Nothing, reflexive: remainder is inferred<br/>reason.rs:647-651"]
    ROOTS["root_causes = unsatisfiable minus those under an unsatisfiable asserted parent<br/>reason.rs:653-663"]
    GATE{"is_consistent?<br/>mod.rs:899; reason.rs:78-80"}
    BAD["Typed Unsatisfiable, CLI exits 2<br/>bundle and staged certificate both not promoted<br/>mod.rs:828,900; ontomark-cli/src/main.rs:962"]
    CONS["is_consistent = no unsatisfiable AND no refusals<br/>reason.rs:78-80"]
    INFTTL["inferred_turtle: one rdfs:subClassOf per inferred pair, inferenceMethod whelk-el++-closure<br/>reason.rs:685-711"]
    WH["WhelkEl implements Classifier over ontomark-reason, refusals plus subsumptions<br/>whelk.rs:98-127"]
    DEPR --> ENTRY
    ENTRY --> CAPD --> EXTR --> NODEF
    NODEF -- yes --> SKIP
    NODEF -- no --> KEEP --> OVER
    OVER -- yes --> ERR
    OVER -- no --> CLASSIFY
    SKIP --> CLASSIFY
    CLASSIFY --> SPLIT --> ROOTS --> CONS --> GATE
    GATE -->|yes| INFTTL
    GATE -->|no| BAD
    CLASSIFY -.-> WH
```
- **INVARIANT:** the mode is derived from the graph (`Relevant` iff a class has a definition, else `Skip`), never configured; `Include` is a test-only mode that does not finish on the full corpus (`reason.rs:143-145,546`).
- **INVARIANT:** `WHELK_RELEVANT_CAP` is an error-code string only (`reason.rs:477`); the cap is the constant 2000 and `vault.toml` has no reasoner section (`reason.rs:473`).
- **DIVERGENCE:** `reason_with` (`reason.rs:604`) and `Restrictions::Include` (`reason.rs:145`) have test callers, including the `defined_classes.rs` integration suite, but no production caller found in this checkout; `reason` is called by `run_with` (`mod.rs:824`) and by the migrate compile path. **AUDIT LIMIT:** extraction precedes the shared refusal check. Unsupported raw RDF shapes and unreadable definitions can disappear before that check; the public Graph adapter is not a general OWL profile validator (`reason.rs:283,401`). The [current audit](../../estate-review/2026-11-01-ontomark-reasoning-and-certificates.md) reproduces this boundary and certificate writes before an unsatisfiable refusal. `reason.rs` is unchanged between that audit and 4b9d15d; the 2026-11-02 restamp re-read every panel here.

## OM-04.4 NGG1 tiers — where relation names collapse and where ids and positions are baked

```mermaid
flowchart TD
    EMIT["graph_tiers::emit<br/>graph_tiers.rs:720"]
    SEL["public = records where r.public AND has_ontology AND iri not empty<br/>graph_tiers.rs:195-198"]
    NODE["Node: domain_id = resolve_domain with domain_aliases, category_id by BFS ancestry<br/>x and y initialised 0.0<br/>graph_tiers.rs:233-266"]
    DOMID["resolve_domain folds aliases then domain_index, else DOMAIN_NONE<br/>graph_tiers.rs:81-90"]
    CATID["CategoryResolver walks sub_class_of and instance_of up to depth 12<br/>graph_tiers.rs:50,135-186"]
    BACKB["Backbone edge: subClassOf, or instance-of for individuals, type EDGE_SUBCLASS<br/>graph_tiers.rs:290-301"]
    REL["Every one of the 12 relation keys becomes the SAME type byte EDGE_RELATION<br/>graph_tiers.rs:307-316"]
    DEDUP["edge_set keyed src, tgt, type: two different relations between one pair collapse to one edge<br/>graph_tiers.rs:283,313"]
    BRIDGE["bridges-to is only a node flag FLAG_BRIDGE, its name is gone<br/>graph_tiers.rs:318-320,332"]
    CONST["EDGE_SUBCLASS = 0, EDGE_RELATION = 1<br/>ontomark-ngg1/src/lib.rs:142,144"]
    UNDECL["Edge to a target that is not a selected node is silently dropped<br/>graph_tiers.rs:297-298,309-310"]
    FULL["full.bin: bake_positions then build_tier uncapped<br/>graph_tiers.rs:737-738"]
    DOM["domain-SLUG.bin: filter domain_id, cap 1500 nodes, bake_positions, relations top-8<br/>graph_tiers.rs:45,47,751-776"]
    BAKE["bake_positions: domain ring 900, category ring 240, leaf ring 95<br/>ngg1.rs:302-312"]
    PACK["pack narrows x,y to f32 and writes domain, category, flags, degree<br/>ngg1.rs:76-88"]
    OVR["overview.json: force_layout seed 42 over domain and category roots<br/>graph_tiers.rs:594"]
    ORDER["order_source_edges: backbone whole, relations by target degree then truncate topk<br/>graph_tiers.rs:420-451"]
    STATS["stats.json and bridges.json: multi-parent classes, since the node record holds one category<br/>graph_tiers.rs:355-380,825-829"]
    EMIT --> SEL --> NODE
    NODE --> DOMID
    NODE --> CATID
    SEL --> BACKB --> REL --> DEDUP
    REL --> BRIDGE
    REL --> UNDECL
    DEDUP --> CONST
    NODE --> FULL --> BAKE
    NODE --> DOM --> BAKE
    DOM --> ORDER
    BAKE --> PACK
    EMIT --> OVR
    EMIT --> STATS
```
- **DIVERGENCE:** the force-projection gap (ADR-OM-005): NGG1 keeps one bit of relation information (backbone vs relation, `graph_tiers.rs:299,313`) where `ontology.ttl` keeps a named property per relation (`turtle.rs:352-356`), existential restrictions (`turtle.rs:373-398`), `owl:disjointWith` (`turtle.rs:424-428`), `owl:equivalentClass` (`turtle.rs:451-455`), `skos:broader` (`turtle.rs:290-294`), maturity and quality (`turtle.rs:327-349`) and `skos:Concept` stubs for targets outside the graph (`turtle.rs:520-528`).
- **DIVERGENCE:** `declared_backbone` and `declared_relations` count edges the tiers then discard when the target is not a selected node (`graph_tiers.rs:285-286,297,309`), so `stats.json` reports declared against shipped.
- **DIVERGENCE:** the module note explains the single `u16` category limit (`graph_tiers.rs:22-25`); relation identity is lost by a separate, deliberate collapse that no comment explains (`graph_tiers.rs:313-315`).

## OM-04.5 Scaffold, prose and search indexes, backlinks and the domain index

```mermaid
flowchart TD
    BL["backlink_index: slug_set and loop over ALL records, not public<br/>indexes.rs:51-55"]
    BLSLUG["target slug recomputed: ref_slug of iri if it has a colon, else slugify of label<br/>indexes.rs:57-60"]
    CLO["closure::compute: loop over ALL records with ontology, class slug first wins<br/>closure.rs:99-106<br/>call mod.rs:808"]
    SC["scaffold_index: public_classes sorted by class slug, first definition wins<br/>indexes.rs:130-138"]
    SCREL["rel lists in SCAFFOLD_REL_ORDER, empty lists omitted<br/>indexes.rs:30,143-155"]
    SCATT["each entry also carries the page's explicit generated and verified values and a review_binding of current, stale and unbound human stamps<br/>indexes.rs:201-202"]
    SCAL["al: the page's aliases, trimmed, with blanks, repeats and the class's own title removed, key omitted when empty, an extension key of scaffold-v1 so the version stays 1 (ontomark 0.16.0, 7d5cc67)<br/>indexes.rs:108-120,190-200<br/>alias_map reads raw page frontmatter mod.rs:539-545, call mod.rs:954-960"]
    SCTITLE["title = label, else record title<br/>indexes.rs:157"]
    SCSUP["sup and isup read from the structural closure, bl capped at 20<br/>indexes.rs:23,173-188"]
    PR["prose_index: public, has_ontology, dfull over 400 chars, cl capped at 1500<br/>indexes.rs:21,25,297-317"]
    PRCL["INVARIANT since 4b9d15d: cl is read only under a Markdown Current Landscape heading; an outline bullet heading yields an empty cl without an error, kept out at the source by repair bodies --check<br/>indexes.rs:214-226"]
    PR --> PRCL
    SE["search_index: public, domain_name by title_case of the domain, wikilinks first 20<br/>indexes.rs:350-392"]
    PGS["page_api: backlinks looked up by page slug, label from slug_to_title<br/>page_api.rs:161,283-298"]
    PGD["Domain index: groups by domain, empty domain bucket named unclassified<br/>page_api.rs:255-269"]
    PGREL["relationships in PAGE_API_REL_ORDER, every key present even when empty<br/>page_api.rs:18-31,212-220"]
    BL --> BLSLUG
    BL --> SCSUP
    BL --> PGS
    CLO --> SCSUP
    CLO --> PGREL
    SC --> SCREL --> SCTITLE --> SCSUP --> SCATT --> SCAL
    PR -. same cap constant .-> SC
    PGS --> PGD
```
- **DIVERGENCE:** `backlink_index` (`indexes.rs:53-55`) and `closure::compute` (`closure.rs:99`) iterate `records`, while the artefacts consuming them iterate `public()` or `public_classes()`; safe today only because the corpus is pre-filtered (`projection.rs:522-526`), unenforced here.
- **DIVERGENCE:** three emitters compute the same domain and label differently: scaffold label falls back to title (`indexes.rs:157`), closure to title then slug (`closure.rs:109-113`), NGG1 to the slug (`graph_tiers.rs:254-256`); the domain is a title-cased name in search (`indexes.rs:370`), `unclassified` in the page API (`page_api.rs:256`), alias-folded in NGG1 (`graph_tiers.rs:81-90`) and exact-match in WebVOWL (`webvowl.rs:91`).
- **DIVERGENCE:** `SCAFFOLD_REL_ORDER` (`indexes.rs:30`), `PAGE_API_REL_ORDER` (`page_api.rs:18`), `RELATION_KEYS` (`ir/model.rs:36`) and WebVOWL `REL_MAP` (`webvowl.rs:30`) are four hand-kept orderings of the same twelve relations; `page_api::build` has no caller outside tests, `build_attributed` is the live one (`page_api.rs:55,154`).

## OM-04.6 WebVOWL graph and OKF bundle — second and third projections of the same records

> **Superseded** by ET-14.5 at f91dcad (frozen at f91dcad33db1).

```mermaid
flowchart TD
    VW["webvowl::build<br/>webvowl.rs:59"]
    VWSEL["public = records where r.public AND has_ontology AND iri not empty<br/>webvowl.rs:60-63"]
    VWDECL["declared = remapped IRIs of the selection, edges outside it not drawn<br/>webvowl.rs:66,118"]
    VWCOL["Colour: exact slug match on d.slug == record.domain, else DEFAULT_COLOUR<br/>webvowl.rs:25,88-93"]
    VWREL["Relations iterate the hardcoded REL_MAP, with related-to mapped to skos:related<br/>webvowl.rs:30-42,150"]
    VWPROP["One property node per edge, id prefix prop-rel, counter shared<br/>webvowl.rs:157-161"]
    VWHDR["Header: node count and distinct domain count<br/>webvowl.rs:177-197"]
    OK["okf::bundle<br/>okf.rs:233"]
    OKSEL["classes = public_classes sorted by class slug<br/>okf.rs:239-240"]
    OKIDX["index.md with generation id, vocabulary_version, concept_count<br/>okf.rs:249-255"]
    OKCON["concepts/SLUG.md per class: description via truncate_definition, is-a, 12 relation keys, then the explicit generated and verified attestations verbatim<br/>okf.rs:290-334"]
    OKCTX["okf::context: every vocabulary relation and scalar becomes a context term<br/>okf.rs:31-64"]
    OKCTX3["okf::context_v3 extends v2 with a reviewBinding term holding current, stale and unbound counts; v1 and v2 keep their bytes<br/>okf.rs:180-194"]
    OKCTX5["okf::context_v5 extends v3 with validFrom, validUntil, recallable, provenance via and typed sources, mapped to the estate vc: terms, not memory-ontology temporal: terms. v4 is no longer built, because a versioned context may not change its bytes<br/>okf.rs:196-229"]
    D1N["DIVERGENCE: two producers publish ns/v2.jsonld and context/v3.jsonld with different contents. ontomark writes ns/v2 as the v2 context and v3 as v2 plus reviewBinding<br/>mod.rs:1018-1024<br/>okf.rs:182-194<br/>The VisionClaw vault build writes ns/v2 as the v1 bytes and v3 as v1 plus reviewBinding, at VisionClaw a33927b crates/vault/src/build/mod.rs lines 438 to 453, and its release script still runs it, scripts/ontology/build-local-release.sh line 62"]
    SHARED["truncate_definition shared with the scaffold index<br/>indexes.rs:77-79"]
    VW --> VWSEL --> VWDECL --> VWCOL --> VWREL --> VWPROP --> VWHDR
    OK --> OKSEL --> OKIDX --> OKCON
    OKCON --> SHARED
    OKCTX -.-> OKCON
    OKCTX3 -.-> OKCON
    OKCTX5 -.-> OKCTX3
    OKCTX3 -.-> D1N
```
- **DIVERGENCE:** WebVOWL labels `related-to` as `skos:related` and `part-of` as `vc:isPartOf` from a hardcoded table (`webvowl.rs:30-42`), while Turtle takes each relation IRI from the vocabulary (`turtle.rs:738-755`); the two agree only while the vocabulary does.
- **INVARIANT:** `iri_to_uri` is deliberately not reused by WebVOWL, which has its own `remap_iri` that passes foreign IRIs through (`webvowl.rs:45-53`); NGG1 imports that function so tiers and WebVOWL share node ids (`graph_tiers.rs:40`).
- **DIVERGENCE:** the OKF concept file carries only `is-a` and relation IRIs plus scalars (`okf.rs:317-330`); it keeps the page's explicit `generated` and `verified` values verbatim (`okf.rs:332-334`) but drops restrictions and disjointness, and `okf::bundle` has the single `public_classes` selector in this file set, the same as scaffold (`indexes.rs:130`).

## OM-04.7 Duplicated computation — what each emitter recomputes instead of sharing

```mermaid
flowchart LR
    SUBC["Subclass closure"]
    SUBC1["Structural BFS, byte-frozen ordering<br/>closure.rs:1-15"]
    SUBC2["Whelk EL++ closure<br/>reason.rs:554"]
    SUBC3["NGG1 ancestry walk for category only<br/>graph_tiers.rs:154-186"]
    SLUG["Slug of an IRI"]
    SLUG1["ref_slug via class_slug<br/>ir/model.rs:308-310"]
    SLUG2["slug_of local copy, splits on last colon or slash<br/>graph_tiers.rs:68-77"]
    SLUG3["slug_from_uri in Turtle<br/>turtle.rs:1370"]
    BLK["Backlinks"]
    BLK1["backlink_index, shared by scaffold and page API<br/>indexes.rs:51<br/>mod.rs:809"]
    BLK2["Search wikilinks first 20 from record.links<br/>indexes.rs:388-394"]
    DOMN["Domain id"]
    DOMN1["alias-folded index, NGG1<br/>graph_tiers.rs:81-90"]
    DOMN2["raw string compared to taxonomy, WebVOWL<br/>webvowl.rs:91"]
    DOMN3["raw string, Turtle sourceDomain<br/>turtle.rs:314-316"]
    SUBC --> SUBC1 & SUBC2 & SUBC3
    SLUG --> SLUG1 & SLUG2 & SLUG3
    BLK --> BLK1 & BLK2
    DOMN --> DOMN1 & DOMN2 & DOMN3
```
- **DIVERGENCE:** the structural closure and the Whelk closure are intentionally two engines; a build test pins that they agree on the taxonomy (`build/mod.rs:1896`), so only the third, NGG1's ancestry walk, is untested for agreement.
- **DIVERGENCE:** Turtle emits the domain verbatim while NGG1 folds aliases (`turtle.rs:314-316` against `graph_tiers.rs:81-90`): a class in an aliased domain lands in the canonical domain tier but carries the unfolded string in `ontology.ttl`.
- **DIVERGENCE:** callable only from tests (no non-test caller): `turtle::version_iri` (`turtle.rs:727`), `reason::reason_with` (`reason.rs:604`), `page_api::build` (`page_api.rs:55`).
