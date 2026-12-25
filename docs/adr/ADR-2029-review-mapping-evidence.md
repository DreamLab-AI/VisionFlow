---
id: ADR-2029
title: Review ontology mappings separately from proof replay
date: 2026-12-25
decision_status: proposed
implementation_status: none
activation_status: inactive
supersedes: []
superseded_by: []
verified_commit: 7b122c06b8a15a7cfa584307d741e89c40ef7576
verified_paths: []
owner: jjohare
review_trigger: Before a consumer accepts evidence across a namespace, format or owner boundary
repo: visionflow
domain: BASELINE-visionflow.md
evidence_class: source+test
acceptance_boundary: Synthetic offline examples only. No cross-owner exchange, deployment or authority to change identities.
---

# ADR-2029 — Review ontology mappings separately from proof replay

## Context

A reader who asks for an existing class by IRI can lose its answers when a converter moves it to another namespace. The rule itself can still hold after aligning names. [ET-05.3–4](../diagrams/estate-today/05-publishing-the-corpus.md#et-053-why-a-classification-follows) separates these questions. ADR-2024 governs who reviewed the source and what that review covers.

## Decision

Propose three independent checks for any claim that a conversion preserves answers.

1. Identify the two snapshots by their source digests, parser versions, covered namespaces, rule tables and excluded constructs. Compare exact identifiers before applying a mapping. The producer must report which required answers were lost and which were added. Retaining the same answer through another proof requires a fresh dependency check.
2. Record each proposed mapping with direction, owner, review status and affected queries. An aligned result is conditional on that mapping. Preserve the exact comparison beside it. A spelling heuristic cannot establish identity. Examine a countermodel against the actual rules read before drawing conclusions about the files.
3. Check data constraints separately on stated facts. Record unsupported inputs and missing evidence as undetermined. Keep a human approval decision separate from a checker result. No result alone authorises a graph edit, a release or disclosure of hidden premises.

Ontomark owns the named RDFS comparison. A publisher can show a replayable public slice bound to one generation. An editor can show an offline preview only within its local visibility boundary. Loom can assess candidate mappings without promoting them to equivalences. VisionClaw and other retrieval consumers would test the required answers on the permitted projection. Stratum would transport only explicitly authorised evidence. These are proposed responsibilities. This record neither activates exchanges nor changes publication holds.

## Consequences

A moved namespace can pass an aligned comparison and fail an exact lookup. A hidden or unread term prevents a completeness claim even when all returned proofs check. Keep the two Lean projects in separate environments. No extra runtime is required by the publisher or editor for this experiment.

## Verification

On 25 December 2026 the offline pilot built [Meta Ontology Lean at acca817](https://github.com/gogoymh/meta-ontology-lean/tree/acca817f30250b53634d5d7cd16279f6ffb01bbd) with Lean 4.36.0. The example declares HotDrink below Drink below Product.

| Edit | Observed conversion result | Consumer question |
|---|---|---|
| State the grandparent directly | Five proofs across both directions, no lost or added rule | Has the recorded support changed? |
| Remove Drink below Product | One lost rule with a checked countermodel | Which descendant answers also disappear? |
| Move HotDrink alone | Two of three classes read, zero unread entries | Did the reader include the second namespace? |
| Move all three classes | Three name alignments, zero IRI matches, four checked proofs | Can a client still resolve the original IRIs? |

The [RDF reader](https://github.com/gogoymh/meta-ontology-lean/blob/acca817f30250b53634d5d7cd16279f6ffb01bbd/MetaOntology/Read/Rdf.lean#L122-L184) selects a main namespace. The [conversion engine](https://github.com/gogoymh/meta-ontology-lean/blob/acca817f30250b53634d5d7cd16279f6ffb01bbd/MetaOntology/Engine/Conversion.lean#L3-L32) permits name alignment. These observations concern that configuration and those files only. The fixtures and rerun instructions belong to the proposed Ontomark comparison under ADR-OM-016.

### Scope review, 25 December 2026

The upstream [context checker](https://github.com/gogoymh/meta-ontology-lean/blob/acca817f30250b53634d5d7cd16279f6ffb01bbd/MetaOntology/Engine/ContextCheck.lean#L52-L95) accepts a nonempty justification and looks for the pair in either order. Its [Lean implication](https://github.com/gogoymh/meta-ontology-lean/blob/acca817f30250b53634d5d7cd16279f6ffb01bbd/MetaOntology/Logic/Context.lean) assumes the bridge holds for the model in the stated direction. A text justification cannot discharge that premise. For example, an approved transfer of an engineering category from a supplier into a local catalogue does not authorise sending local annotations back. Missing scope, reversed direction or a changed unit requires a fresh decision. Retain the original organisation, purpose, time interval, units and completeness assumptions alongside the mapping.
