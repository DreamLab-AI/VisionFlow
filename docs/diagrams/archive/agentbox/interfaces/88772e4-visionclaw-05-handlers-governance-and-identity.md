---
id: VC-05
title: Governance and identity handler families
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/docs/SECURITY-profiles.md
adrs: [ADR-2006, ADR-2010, ADR-2011, ADR-2013, ADR-2016, ADR-2020, ADR-2058, ADR-2067, ADR-2075, ADR-2090, ADR-2091, ADR-2093, ADR-2094, ADR-2116, ADR-2205]
sources:
  - ../project/docs/SECURITY-profiles.md
  - ../project/src/handlers/admin_rbac_handler.rs
  - ../project/src/services/role_store.rs
  - ../project/src/handlers/nostr_handler.rs
  - ../project/src/services/nostr_service.rs
  - ../project/src/handlers/presence_handler.rs
  - ../project/src/actors/presence_actor.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/src/handlers/decision_handler.rs
  - ../project/src/handlers/enrichment_proposals_handler.rs
  - ../project/src/handlers/briefing_handler.rs
  - ../project/src/services/briefing_service.rs
  - ../project/src/handlers/insight_loop_handler.rs
  - ../project/src/services/insight_loop.rs
  - ../project/src/handlers/mcp_relay_handler.rs
  - ../project/src/services/mcp_relay_manager.rs
  - ../project/src/handlers/multi_mcp_websocket_handler.rs
  - ../project/src/actors/multi_mcp_visualization_actor.rs
  - ../project/src/services/multi_mcp_agent_discovery.rs
  - ../project/src/app_state.rs
  - ../project/src/services/bots_client.rs
  - ../project/src/services/proposal_spine.rs
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/src/handlers/speech_socket_handler.rs
  - ../project/src/actors/elevation_actor.rs
  - ../project/src/actors/decision_elevation_actor.rs
  - ../project/src/domain/broker/mod.rs
  - ../project/src/domain/broker/broker_case.rs
  - ../project/src/domain/broker/broker_decision.rs
  - ../project/src/domain/broker/precedent_registry.rs
  - ../project/src/services/acsp/mod.rs
  - ../project/src/services/acsp/client.rs
  - ../project/src/services/nostr_bridge.rs
  - ../project/src/services/decision_service.rs
  - ../project/src/handlers/ingest_writeback_handler.rs
  - ../project/src/services/ontology_mutation_service.rs
  - ../project/src/uri/mod.rs
  - ../project/src/utils/auth.rs
  - ../project/src/utils/nip98.rs
  - ../project/src/main.rs
  - ../project/docs/adr/ADR-2006-acsp-human-approval.md
  - ../project/agentbox/management-api/routes/broker-bridge.js
  - ../project/src/config/feature_access.rs
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/services/management_api_client.rs
  - ../project/src/services/nostr_bead_publisher.rs
  - ../project/src/handlers/ontology_handler.rs
  - ../project/docs/BASELINE-architecture.md
  - ../project/docker-compose.unified.yml
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/src/handlers/ontology_agent_handler.rs
  - ../project/src/middleware/auth.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
---

Historical Agentbox integration at VisionFlow 88772e4.

## VC-05.7 shared enrichment-decide core (ADR-2006 / ADR-130 Decision 2) — three callers, one path

> **Superseded** by ET-10.2 at 57e2960 (frozen at a33927b16f6c).

```mermaid
sequenceDiagram
    autonumber
    participant AB as agentbox broker-bridge<br/>X-Agent-Key service caller
    participant OP as power-user operator<br/>via broker_inbox_handler scope
    participant GB as git-bridge write-back<br/>agentbox management-api
    participant D as decide / decide_as_operator<br/>src/handlers/enrichment_proposals_handler.rs:438<br/>decide_as_operator :468
    participant WB as ingest_writeback_handler::writeback<br/>src/handlers/ingest_writeback_handler.rs:75
    participant AD as apply_decision (shared core)<br/>enrichment_proposals_handler.rs:546
    participant OK as DecisionOrchestrator<br/>src/domain/broker/broker_decision.rs (ADR-130 Decision 2 kernel)
    participant OX as OntologyRepository::append_derived_summary
    participant FR as AcspClient::publish<br/>src/services/acsp/mod.rs kind 31403
    Note over AB,GB: EXTERNAL: Agentbox side frozen at 59b1aca1c. Agentbox is retired, Stratum is now the agent runtime

    AB->>D: POST /api/enrichment-proposals/{id}/decide (X-Agent-Key)
    D->>D: require_agent_key :141 — header must equal VISIONCLAW_AGENT_KEY (env read :147, ADR-2093)
    alt key invalid/missing
        D-->>AB: 401 {success:false, error:"Invalid or missing X-Agent-Key header"}
    end
    OP->>D: POST /api/broker/cases/{id}/decide (decide_as_operator, power_user() scope)
    D->>D: if body has no broker_pubkey and user.pubkey is canonical hex -> attribute to operator (HITL)
    GB->>WB: POST /api/ingest/writeback {decision:{caseId,decision,...}} (no X-Agent-Key required, GOV-4)
    WB->>AD: apply_decision(case_id, BrokerDecisionRequest, state, client_coordinator)
    D->>AD: apply_decision(case_id, body, state, client_coordinator) (both agent + operator routes)
    rect rgb(225,245,225)
    Note over AD: single decision core — validate, gate, mint provenance, persist, write-back, broadcast, project
    AD->>AD: forum_gate(state.acsp_client.is_some()) :554, rule forum_gate_refusal :504
    alt production profile (release artefact, or APP_ENV/NODE_ENV production, enrichment_proposals_handler.rs:491), no forum client, ALLOW_DECIDE_WITHOUT_FORUM unset (:485)
        AD-->>D: 503 {code:"forum_not_configured"} (enrichment_proposals_handler.rs:533-537), before anything is minted or persisted
    end
    AD->>AD: record_decision(case_id, req) :557 — trim outcome, classify(outcome)
    alt empty case_id or empty outcome
        AD-->>D: Err "empty case id"/"empty decision outcome" -> 400
    end
    AD->>AD: existing = repo.get(case_id) read ONCE :572 — supplies both the new-case round trip and the tier
    AD->>AD: declared_tier_of(proposal_json) :383, then gate_tier(declared, body.effective_tier) :396 (call :586), then check_rationale(tier, outcome, reasoning) :410
    alt tier is high or critical, outcome is a human verdict, rationale under 20 trimmed chars
        AD-->>D: 422 RationaleRejection{code:"rationale_required", tier, min_chars, received_chars} :594
    end
    Note over AD: ADR-2110 FR2.2 (EXP-AC-002) — the case queue's client-side gate is a courtesy,<br/>so the SAME rule runs here on the one shared core both routes funnel through, BEFORE<br/>anything is minted or persisted. check_rationale is a predicate, never a transformer:<br/>it refuses and names what is missing, it never authors the rationale, because a<br/>server-written rationale is the fabricated judgement DDD invariant 1 forbids :406-410
    Note over AD: INVARIANT — MIN_RATIONALE_CHARS :334 and the client's MIN_RATIONALE_CHARS in<br/>brokerCaseQueue.ts are one rule enforced in two places, not two rules :324-326
    Note over AD: ER-7 landed - gate_tier takes the STRICTER of the tier recorded on the case and the forum effective_tier the bridge forwards<br/>(request field :70, gate_tier :396-406, broker-bridge.js:488-497), so a forwarded tier can only tighten the gate<br/>A case with no row and no forwarded tier still carries no tier and the gate does not fire
    Note over AD: DRIFT: the scope comment at enrichment_proposals_handler.rs:322-328 still says effective_tier has not landed<br/>while the request field and gate_tier at enrichment_proposals_handler.rs:70 and :396 read it
    AD->>AD: attribution — 64-hex broker_pubkey -> did_nostr+kg URN, else unattributed
    AD->>AD: activity_urn = uri::execution(content-addressed over case_id,outcome,pubkey) — idempotent
    opt repo.get(case_id) is None
        AD->>AD: is_new_case=true, create pending StoredProposal stub
    end
    AD->>AD: repo.record_decision(StoredDecision) :639 — atomic INSERT decision + UPDATE proposal.status
    Note over AD: ADR-2006 — REST decisions carry decision_event_id:None (:636, in the<br/>StoredDecision built at :621-638) — no signed kind-31403 correlation is stored
    alt persist Err
        AD-->>D: 500 "failed to persist decision: {e}"
    end
    alt writeback_triggered AND attributed
        AD->>OX: append_derived_summary(owner_did, activity_urn, summary_triples_for(record))
        alt Ok
            AD->>AD: repo.mark_writeback_committed(case_id, activity_urn, now_ms)
        else Err
            AD->>AD: writeback_committed=false, warn DEGRADED
        end
    end
    AD->>D: BroadcastMessage{enrichment_decision} to client_coordinator (all WS clients)
    AD->>OK: derive_kernel_decision — DecisionOrchestrator::decide(case, activity_urn, outcome, broker, reasoning)
    alt kernel invariant note (e.g. no-self-review)
        OK-->>AD: Err(e) -> degrade to raw outcome string, warn (record-don't-reject)
    else Ok(report)
        OK-->>AD: kernel_action, share_plan
    end
    opt is_new_case
        AD->>AD: broker_events::broadcast_new_case(client_coordinator, case_id, case_id, knowledge_enrichment)
    end
    AD->>AD: broker_events::broadcast_case_decided(client_coordinator, case_id, activity_urn, kernel_action, share_plan)
    alt state.acsp_client Some
        AD->>FR: publish(build_action_response(case_id, kernel_action, reasoning)) kind 31403
        alt Ok(event_id)
            FR-->>AD: forum_projection="published"
        else Err
            FR-->>AD: forum_projection="failed" (DEGRADED, warn)
        end
    else None configured
        AD->>AD: forum_projection="skipped" (DEGRADED — needs FORUM_RELAY_URL and a panel key via acsp key_file)
    end
    AD->>AD: state.liveness_harness.observe(CANARY_REC2_CASE, evidence) — REC-2 canary, real traffic only
    end
    AD-->>D: DecideResponse{success:true, decision, attributed, writeback_triggered, writeback_committed, activity_urn, proposal_urn}
    D-->>AB: 200 DecideResponse
    D-->>OP: 200 DecideResponse
    AD-->>WB: 200 DecideResponse
```

**Tension (X-Agent-Key callers behind the RbacGate):** both service routes in this panel sit inside the `/api` scope (`src/main.rs:1144`, `:1155`, decide mounted `:1247`, write-back `:1258`), so the RbacGate runs before either handler. A POST there needs `WriteGraph` (`src/middleware/rbac_gate.rs:179-189`), resolved through `verify_access`, which knows only the dev bypasses, NIP-98 and the legacy `X-Nostr-Pubkey`/`X-Nostr-Token` pair (`src/utils/auth.rs:280-287`, `:328-334`, `:418-442`). The agentbox bridge sends `X-Agent-Key` and no `Authorization` header (`../project/agentbox/management-api/routes/broker-bridge.js:105-115`, decide call `:576-579`), and the git-bridge write-back sends no credential at all (`src/handlers/ingest_writeback_handler.rs:19-23`). In a release build with the gate enforcing, both are refused with 401 before `require_agent_key` or `apply_decision` runs. The production Compose service requires `VISIONCLAW_AGENT_KEY` (`docker-compose.unified.yml:300`) for exactly these callers, while the dev service now defaults `VISIONCLAW_DEV_MODE` to 0 (`docker-compose.unified.yml:126`, reversed by the 2026-11-15 estate review), so the gap shows in development too unless an operator sets it to 1, whose full bypass grants every request (`src/utils/auth.rs:280-287`) and hides it. Source tracing only; not exercised against a release build. Close it by allowlisting the two service routes in the gate and keeping their handler checks, or by giving the bridge a NIP-98 signer.

**Open:** how a decision is attributed on these routes is being changed; [ET-10.2](../estate-today/10-visionclaw-decisions.md) draws the rule on the review branch.
