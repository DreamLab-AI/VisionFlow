---
id: VC-41
title: Proposal construction — levels, consequence identity and grouped consumers
area: visionclaw
governing:
  - ../project/docs/VAULT-corpus-format.md
  - ../project/docs/adr/ADR-2116-ontology-proposals-are-forum-action-requests-not-prs.md
  - ../project/docs/adr/ADR-2147-inferences-carry-a-re-checkable-certificate-and-proposals-carry-a-consequence-delta.md
adrs: [ADR-2116, ADR-2147]
sources:
  - ../project/crates/vault/src/main.rs
  - ../project/crates/vault/src/propose.rs
  - ../project/crates/vault/src/nostr.rs
  - ../project/crates/vault/src/build/turtle.rs
  - ../project/crates/vault-core/src/proposal.rs
  - ../project/crates/vault-core/src/vocabulary.rs
  - ../project/crates/vault-core/src/promotion.rs
  - ../project/crates/vault-core/src/consistency.rs
  - ../project/docs/VAULT-corpus-format.md
  - ../project/agentbox/management-api/lib/ontology-apply.js
  - ../ontomark/crates/rdfs-certificate/src/lib.rs
  - ../ontomark/crates/ontomark-compile/src/write/apply.rs
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 3a2c59764028e1fd8475abfda61bb3bcefab46d5, ontomark: 391a032fae1d9e9ffec8d3f2155fbc48195a2f10}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-28. Agentbox is fully retired. Its pinned interfaces explain historical dependencies."
---

<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->

## For developers

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/3105227a63aa4f6ce8226af5844e504ad4e14bb1...955f9744d959)** Vault writes apply the signed change. Restoring a page drops the stale verdict and history records the signing identity.<br/>This topic maps proposal preparation and its apply consumer at current source pins. [The audit](../../estate-review/2026-10-31-proposal-construction.md) uses real signed CLI dry-runs and passes their grouped payloads into the real adapter. Signing, case identity, assessment and successful application are separate properties. Certificate source matches the consumed published crate; independent checker activation remains outside this pass. Re-read on 20 December 2026 at VisionClaw local `main` `a33927b16` (not yet on the remote) and ontomark `origin/main` `391a032`: the vocabulary 3 readers and the roster moved the cited lines but not the proposal path. The apply consumer in VC-41.3 is Agentbox's; Agentbox is retired, Stratum is now the runtime, and that side is frozen at agentbox `3a2c597`.

## For the business

A reviewer can receive a valid signed proposal that the application cannot apply as a group. Its consequence count can include version metadata while excluding the changed logical expression. Review needs to show supported scope and the evidence attached to the signed request, rather than treating a stable case number as a fixed assessment.

## VC-41.1 Preparation and declared level

```mermaid
flowchart TD
    I["Full page or directory manifest<br/>vault/src/propose.rs:532,715"] --> D["Drop no-ops and collect affected pages<br/>vault/src/propose.rs:539,550"]
    D --> A["Assess base and patched corpus<br/>vault/src/propose.rs:557,558"]
    A --> B["New validation and conflict findings block<br/>reasoner refusal always blocks<br/>vault/src/propose.rs:174,188,199"]
    D --> L["Start with caller level<br/>content is CLI default<br/>vault/src/propose.rs:584; vault/src/main.rs:214"]
    L --> C["Escalate created pages with unknown/provisional keys<br/>amendments do not enter this loop<br/>vault/src/propose.rs:369,585,594"]
    B --> P["Assemble proposal and attach advisory consequences<br/>vault/src/propose.rs:607,619,624"]
    C --> P
    P -->|no blockers| T["Task stakes follow selected level<br/>nostr.rs:84; vault/src/main.rs:510"]
    T --> S["Sign complete request<br/>vault/src/main.rs:540,542"]
```

**What it shows.** Both corpus states are assessed, but validation blockers are deltas on touched pages. Consequences do not automatically raise the level. The audit's taxonomy and definition amendments remain content-level.

**Why it is this way.** ADR-2147 makes the consequence delta advisory. The producer infers schema level for a narrow creation case and otherwise trusts the caller's classification.

## VC-41.2 Same case, different assessment context

```mermaid
flowchart TD
    A["Level, IRI, page, hypothesis, diff<br/>plus group set and create kind<br/>vault-core/src/proposal.rs:365"] --> C["Stable case digest<br/>vault-core/src/proposal.rs:388"]
    BASE["Base and patched emitted graphs<br/>vault/src/propose.rs:118,555"] --> V["Graphs include content-derived versionIRI<br/>build/turtle.rs:495,513"]
    V --> R["Compare non-blank asserted and derived triples<br/>rdfs-certificate/src/lib.rs:603,635"]
    R --> META["Restriction filler probe: only versionIRI differs<br/>one added and one lost triple<br/>rdfs-certificate/src/lib.rs:647"]
    R --> E["Consequences and generation outside case digest<br/>vault-core/src/proposal.rs:260,365"]
    C --> FULL["Complete proposal serialised into signed event<br/>nostr.rs:145,183,184"]
    E --> FULL
```

**What it shows.** Changing a parent elsewhere alters consequences without changing the patch's case digest. The signed event still binds its complete body. Blank-node exclusion can coexist with a non-conservative verdict caused solely by version metadata.

**Why it is this way.** Stable patch identity and RDFS closure comparison were defined separately. The ontology header participates in the latter. Neither alone proves EL equivalence or identifies the review context by case digest.

## VC-41.3 A grouped proposal is assessed but refused before signing

<!-- 2026-11-06 restamp ec785afa9: redrawn. 6b811f7a1 makes action_request refuse a grouped proposal, so the producer no longer signs what the consumer cannot apply -->
```mermaid
flowchart TD
    M["Several changed pages in manifest<br/>vault/src/propose.rs:551"] --> G["Group subject is proposal IRI<br/>page repeats IRI and pages lists notes<br/>vault-core/src/proposal.rs:225,234"]
    G --> K["Any new page makes group kind create<br/>vault/src/propose.rs:598"]
    G --> NOTE["CLI prints the group to stderr, unsigned<br/>vault/src/main.rs:503-508"]
    NOTE --> AR["action_request called before signing<br/>vault/src/main.rs:540"]
    K --> AR
    AR --> REF["Grouped proposal refused with an error, nothing signed<br/>nostr.rs:105-107, test nostr.rs:384-390"]
    AR -.->|single page only| S["Blocker check then sign<br/>nostr.rs:108; vault/src/main.rs:542"]
    S --> A["Consumer dispatches create or amend<br/>ontology-apply.js:384,391<br/>Agentbox consumer, frozen at agentbox 3a2c597:<br/>Agentbox is retired and Stratum is now the runtime"]
    A --> F["Require note-page slug to answer to subject IRI<br/>ontology-apply.js:570,699"]
    F -.-> N["Group guards still refuse grouped application<br/>ontology-apply.js:574,702"]
```

**What it shows.** A grouped proposal is still built and assessed as one decision, but `action_request` now refuses it, so no grouped event reaches the consumer that cannot apply it.

**Why it is this way.** The producer-consumer mismatch recorded at the previous stamp is closed on the producer side (`6b811f7a1`, recorded in `docs/VAULT-corpus-format.md:100`). Grouping is kept for local assessment until the consumer applies a group atomically.

**Open:** A supported all-or-nothing group apply contract is still not established. The refusal (`crates/vault/src/nostr.rs:105-107`) postpones the question and does not answer it.

## VC-41.4 Amendment cannot remint the resource IRI (producer only)

<!-- 2026-11-06 restamp ec785afa9: redrawn. RESOURCE_IMMUTABLE blocker added in propose.rs by 6b811f7a1. The ontomark writer was not re-read (ontomark stamp unchanged) -->
<!-- 2026-11-06 restamp 809a859aa: redrawn. 9fa159971 - one blocker code, RESOURCE_IMMUTABLE in vault_core::promotion, with RESOURCE_MUTATED an accepted alias read through canonical_blocker_code -->
<!-- 2026-12-20 restamp visionclaw a33927b16, ontomark 391a032: redrawn. The ontomark writer was re-read: its after-patch resource check (IriMismatch) existed at fbe3024 too, so the TENSION node was removed -->
```mermaid
flowchart TD
    B["Existing page resource vs proposed page<br/>vault/src/propose.rs:463"] --> P["Assess before and after<br/>vault/src/propose.rs:557,558,568"]
    P --> RI["Per touched page compare old and patched resource<br/>vault/src/propose.rs:572-574"]
    RI -->|differs| BL["promotion.RESOURCE_IMMUTABLE blocker<br/>vault/src/propose.rs:575-576, test :826-842"]
    BL --> NP["Not postable, refused before signing<br/>nostr.rs:108-113"]
    RI -->|same| S["Proposal subject remains original resource<br/>vault/src/propose.rs:672,674"]
    S --> OLD["Writer checks current resource against proposal IRI<br/>write/apply.rs:256,257"]
    OLD --> PATCH["Apply approved patch then parse the patched page<br/>write/apply.rs:269,283-284"]
    PATCH --> AFTER["Re-parse the rendered page and refuse it with IriMismatch<br/>when its resource differs from the current one<br/>write/apply.rs:306-307, :309-316"]
    AFTER -->|same| V["Check introduced errors and persist<br/>write/apply.rs:318,432"]
    K["the one code RESOURCE_IMMUTABLE<br/>vault-core/src/promotion.rs:143"] --> BL
    AL["BLOCKER_CODE_ALIASES maps RESOURCE_MUTATED to it,<br/>canonical_blocker_code reads it<br/>vault-core/src/promotion.rs:149, :160-165"] --> K
    VOC["corpus vocabulary still says RESOURCE_MUTATED,<br/>validation.blockers deserialises through the alias<br/>vault-core/src/vocabulary.rs:331, :335-343, test :1350"] --> AL
```

**What it shows.** The producer blocks an amendment that changes a page's resource IRI, and the ontomark writer refuses one too: after patching it compares the new resource with the current one (`write/apply.rs:309-316`). The earlier TENSION that the writer had no such check was wrong at its own stamp; the check is at ontomark `fbe3024` as well.

**Why it is this way.** The external audit repair (`6b811f7a1`) closed the path the previous stamp proved. Its record (`docs/VAULT-corpus-format.md:462`) credits `vault propose`, not the writer, and names `BLOCKER_CODE_ALIASES` as the one place an alias lives.

**Drift:** only the resource code has an alias. The corpus vocabulary, as the crate's test fixture reproduces it, also names `WHELK_INCONSISTENCY` in `validation.blockers` (`crates/vault-core/src/vocabulary.rs:1042`, read back verbatim by the test at `:1344`), while the consistency probe emits `WHELK_INCONSISTENT` (`crates/vault-core/src/consistency.rs:43`) and `BLOCKER_CODE_ALIASES` has one entry (`crates/vault-core/src/promotion.rs:149`). Nothing gates on `validation.blockers` at this commit, so the mismatch is latent.
