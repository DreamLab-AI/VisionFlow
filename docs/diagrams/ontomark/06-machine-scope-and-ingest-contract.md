---
id: OM-06
title: Machine scope, the records emitter and the ingest plan/accept contract
area: ontomark
governing:
  - docs/engineering/sovereign-corpus-contracts.md
adrs: [ADR-OM-003, ADR-OM-005, ADR-OM-008, ADR-2136, ADR-2137]
sources:
  - ../ontomark/crates/ontomark-compile/src/build/mod.rs
  - ../ontomark/crates/ontomark-compile/src/build/generation.rs
  - ../ontomark/crates/ontomark-compile/src/build/records.rs
  - ../ontomark/crates/ontomark-compile/src/build/redact.rs
  - ../ontomark/crates/ontomark-compile/src/build/publish.rs
  - ../ontomark/crates/ontomark-compile/src/ir/projection.rs
  - ../ontomark/crates/ontomark-compile/src/build/graph_tiers.rs
  - ../ontomark/crates/ontomark-compile/src/build/turtle.rs
  - ../ontomark/crates/ontomark-compile/tests/machine_scope.rs
  - ../ontomark/crates/ontomark-cli/src/main.rs
  - ../ontomark/crates/ontomark-cli/src/embed.rs
  - ../ontomark/crates/ontomark-cli/tests/machine_scope_cli.rs
  - ../ontomark/crates/ontomark-wasm/src/engine.rs
  - ../ontomark/crates/ontomark-wasm/src/lib.rs
  - ../ontomark/crates/ontomark-ingest/src/lib.rs
  - ../ontomark/crates/ontomark-ingest/src/contract.rs
  - ../ontomark/crates/ontomark-ingest/src/accept.rs
  - ../ontomark/crates/ontomark-ingest/src/judge.rs
  - ../ontomark/crates/ontomark-ingest/src/error.rs
  - ../ontomark/crates/ontomark-ngg1/src/lib.rs
  - ../ontomark/docs/DEPRECATION.md
  - ../ontomark/docs/design/machine-bundle-brief.md
  - ../ontomark/docs/adr/ADR-OM-005-estate-alignment-one-producer-explicit-projections.md
  - ../loom/crates/loom-facade/src/mirror.rs
  - ../loom/crates/loom-vector-ruvector/src/artifact.rs
  - ../project/agentbox/docs/adr/ADR-2136-pin-the-shared-ontology-toolchain.md
  - docs/engineering/sovereign-corpus-contracts.md
verified_commit: {ontomark: f91dcad33db16ead18c16d8eafe8a1370fbf1e55, loom: 355946dd2deacfdef21171d53eafd025887e447e, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, visionflow: 3ae784ed0b547b562e1f94d017996f8ad197f5cb}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

## OM-06.4 Assisted ingest — the host-driven plan/accept sequence over the wasm engine

```mermaid
sequenceDiagram
    autonumber
    participant HOST as host<br/>ontomark-wasm/src/lib.rs:73
    participant ENG as Engine<br/>ontomark-wasm/src/engine.rs:217
    participant ING as Ingest plan and accept<br/>ontomark-ingest/src/lib.rs:255
    participant MODEL as host-controlled model
    HOST->>ENG: load generation g with the vault files (ontomark-wasm/src/engine.rs:289-302)
    HOST->>ENG: ingest_plan generation g, path, options (ontomark-wasm/src/engine.rs:159-166)
    ENG->>ENG: read guard: a generation other than the engine's is answered stale and nothing runs (ontomark-wasm/src/engine.rs:445-458)
    ENG->>ING: ensure_model, then plan the note against the profile and the typed model (ontomark-wasm/src/engine.rs:733-751)
    ING->>ING: the note must declare an entity and the profile must grant assertion keys (ontomark-ingest/src/contract.rs:296-314)
    ING-->>ENG: ModelRequest contract ontomark-ingest/facts/1, note<br/>digest, KeySpec list, chunks, response schema<br/>(ontomark-ingest/src/contract.rs:326-350,<br/>ontomark-ingest/src/contract.rs:13)
    ENG-->>HOST: path, digest, request (ontomark-wasm/src/engine.rs:750)
    HOST->>MODEL: request.instructions, chunks and schema - the engine never calls a model
    MODEL-->>HOST: one ModelResponse per chunk: key, a name or literal, a<br/>verbatim evidence quote<br/>(ontomark-ingest/src/contract.rs:177-218)
    HOST->>ENG: ingest_accept generation g, path, the request UNCHANGED, responses, options (ontomark-wasm/src/engine.rs:170-181)
    ENG->>ING: accept doc, request, responses (ontomark-wasm/src/engine.rs:753-773)
    ING->>ING: refuse a foreign contract, a stale note digest, a request whose note, keys or chunks no longer equal what plan produces, an unknown chunk, and on the external-source path a source that is not the planned one (ontomark-ingest/src/accept.rs:311-380)
    ING->>ING: per assertion: key in request, quote located in its chunk, name grounded and not the note itself, kind fits the predicate, quote mentions the value, not already present, not conflicting (ontomark-ingest/src/accept.rs:429-436, ontomark-ingest/src/accept.rs:467, ontomark-ingest/src/accept.rs:482, ontomark-ingest/src/accept.rs:547-555)
    ING->>ING: certification is read from the note, never the request, so a key a human stamp covers is never patched, a human stamp being the legacy human: prefix or a roster DID (ontomark-ingest/src/accept.rs:389-395)
    ING->>ING: build ONE patch bound to the source digest, keys in profile order, and prove it applies before returning it (ontomark-ingest/src/accept.rs:604-673)
    ING-->>ENG: Candidates patch, accepted with evidence spans, withheld<br/>with a reason, diagnostics, plus source and counts on the external-source path only<br/>(ontomark-ingest/src/accept.rs:188-200,<br/>ontomark-ingest/src/accept.rs:674-689)
    ENG->>ENG: apply the patch once more to give the preview shape of propose_patch: base_text, new_text, new_digest, diff, edits (ontomark-wasm/src/engine.rs:774-790)
    ENG-->>HOST: path, candidates, preview, or preview null when nothing<br/>was accepted (ontomark-wasm/src/engine.rs:777-778,<br/>ontomark-wasm/src/engine.rs:793)
    HOST->>HOST: host owns review and guarded persistence - the engine only returns new text<br/>(ontomark-wasm/src/engine.rs:14-15)
    HOST->>ENG: after a host write, upsert generation g+1 with the written text<br/>the model and every cache are rebuilt (ontomark-wasm/src/engine.rs:304-314, ontomark-wasm/src/engine.rs:410-416)
    Note over ENG: INVARIANT: model faults are data, not errors: only a bad<br/>request is an IngestError with a stable wire code, and SourceVersion,<br/>unreachable from the note-only engine, falls to ingest_failed<br/>(ontomark-ingest/src/error.rs:10-71,<br/>ontomark-wasm/src/engine.rs:799-813)
    Note over ING: INVARIANT: the opt-in Jev hooks (FactJudge,<br/>CandidateSelector, FieldSuggester) are host-supplied and<br/>monotone, a judge can only withhold what accept already<br/>allowed, and NoJudge makes accept_judged equal accept<br/>(ontomark-ingest/src/judge.rs:13-26,<br/>ontomark-ingest/src/judge.rs:350)
    Note over ING: INVARIANT: starting provenance is fixed, confidence 0.5<br/>and method inferred - ingest never raises it, a reviewer<br/>does (ontomark-ingest/src/accept.rs:20-25)
```
- INVARIANT: the engine is pure; `ingest_plan` and `ingest_accept` never write and never call a model, and a mutation carries a generation strictly greater than the engine's (`ontomark-wasm/src/engine.rs:1-15`, `ontomark-wasm/src/engine.rs:429-443`).
- EXTERNAL: the instructions are versioned prompt data, `facts-v1.md`, carried inside the request (`ontomark-ingest/src/contract.rs:16`).
