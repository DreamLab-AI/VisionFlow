# cyber-response/1 — federated, certified-only cyber-response contract

Proposed with [ADR-2028](../../adr/ADR-2028-federated-cyber-response-platform.md) and Stratum D35 (`stratum/docs/design/cyber-response-sidecar.md`). Inactive. Nothing here is signed or exchanged between live nodes.

This folder holds the cross-repository wire contract and test fixture only. Implementations live in the owning repositories (`stratum`, `nostr-rust-forum`, `systemscape`).

## Canonical JSON and digests

Every signed object in `cyber-response/1` binds its content via SHA-256 (lower-case hex) over RFC 8785 canonical JSON: compact UTF-8, keys sorted lexicographically as UTF-8 bytes, no whitespace, and values limited to strings, booleans, null, unsigned integers below `2^53`, and arrays/objects of those. All identities use canonical `did:nostr:<64-lower-hex>` (`../identity-spine.md`).

### 1. Responder credential attestation (`cred_digest`)

Issued and signed over Nostr by an operator-trusted accreditation issuer:

```json
{
  "contract": "cyber-response/1",
  "issuer_did": "did:nostr:<64-hex>",
  "not_after": 1806451200,
  "not_before": 1798070400,
  "revocation_ref": "cr-rev:issuer-1:epoch-4",
  "scopes": ["range", "live:triage"],
  "subject_did": "did:nostr:<64-hex>"
}
```

**Rules:**
- `scopes` is a non-empty subset of `{ "range", "live:triage", "live:containment" }` (plus optional domain tags `domain:<slug>`).
- Verification MUST fail closed: missing credential, `now < not_before`, `now >= not_after`, revoked `subject_did` or `issuer_did`, or unreachable/stale `revocation_ref` MUST refuse admission and suspend any active lease.
- Agents (`COM-13`) MUST NOT be named as `subject_did`.

### 2. Mission card (`mission_digest`) and lease state machine

Published over gift-wrapped NIP-59 Nostr federation relays (hybrid PQ TLS 1.3; no raw tenant telemetry):

```json
{
  "contract": "cyber-response/1",
  "mission_id": "cr-2026-range-001",
  "mode": "range",
  "required_scopes": ["range"],
  "sla_deadline": 1798074000,
  "target_node_did": "did:nostr:<64-hex>",
  "task_properties": {
    "reversibility": "irreversible",
    "stakes": "critical",
    "verifiability": "inspectable"
  },
  "tool_profile": "triage-modern-v1"
}
```

**Lease states:** `open` → `claimed` → `active` → `handoff` | `resolved` | `expired`.

- A claim lease carries `(mission_id, responder_did, node_did, lease_gen, issued_at, expires_at)` and is renewable only while the responder's credential remains valid and unrevoked.
- Peer capacity frames carry `(node_did, timestamp, active_slots, max_slots, cpu_pct, mem_pct, vram_pct, accepting_claims)` and never include tenant content. A saturated node (`accepting_claims: false`) refuses new claims with `slot_saturated`.
- Dropping or yielding a lease transitions to `expired` or `handoff` without discarding sealed mission timeline artefacts.

### 3. Tier-2 containment proposal (`proposal_digest`)

Any target-mutating action maps through `ADR-2011` (`effective_tier(panel_props, proposal_props, declared_tier)`) and can only tighten, never loosen, the mission card's `task_properties`:

```json
{
  "action": "revoke_session_tokens",
  "contract": "cyber-response/1",
  "expires_at": 1798072200,
  "mission_id": "cr-2026-range-001",
  "proposal_id": "t2-001",
  "responder_did": "did:nostr:<64-hex>",
  "rollback_plan": "reissue_verified_oidc_tokens",
  "target_ref": "workload:api-gateway-01",
  "task_properties": {
    "reversibility": "irreversible",
    "stakes": "critical",
    "verifiability": "inspectable"
  }
}
```

**Dual-signature invariant:**
1. The certified human responder signs `proposal_digest` with their own `did:nostr` key (NIP-07 / hardware / CLI key) — an MCP-connected agent cannot forge this signature.
2. The target estate owner issues a `kind 31403` approval referencing the exact `proposal_digest` before `expires_at`.
3. Execution is single-use per `(mission_id, proposal_id)`. Timeouts MUST NOT auto-retry; callers reconcile via `shared_t2_status`.

### 4. Prompt-injection taint and evidence sealing

- Untrusted telemetry ingested into a Tier-1 sidecar passes through `injection_screen` before any `COM-13` agent co-pilot reads it; flagged spans carry `tainted: true` and are quarantined from prompt context while deterministic `ioc_scan` runs independently.
- Mission timelines and snapshots seal into `stratum-rvf` stores (≤1,000 records per chunk) with out-of-band pin records (exit codes 65–73 on tamper/truncation/rollback). Cross-boundary findings export as `proof-web/1` in-toto Statement v1 / DSSE receipts (`../proof-web/README.md`) without disclosing raw private telemetry.

## Reference SHA-256 test vectors

Using the fixture DIDs (`1111…` issuer, `2222…` responder A, `3333…` target node):

| Form | SHA-256 (RFC 8785 canonical JSON) |
|---|---|
| Credential (`cred_digest`) | `e73620b2d8248e4f04cccb3f45ef994bc525320bd6447b710553677fe1371742` |
| Mission card (`mission_digest`) | `9b78fbd2478360c783a040165e25ebd375219ef3b30b13321db0b9fb323eba4d` |
| Tier-2 proposal (`proposal_digest`) | `449ff2bf8b9d3821717e2312c46275beda307935d173ee46facc16729e662806` |

## Worked example

[`two-node-range-fixture.json`](two-node-range-fixture.json) walks six steps over two federated Stratum nodes: certified claim, poisoned-log prompt-injection attempt (blocked), `.rvf` seal & tamper controls, dual-signed Tier-2 containment, lease expiry + load-balanced handoff, and fail-closed credential revocation.

| File | SHA-256 |
|---|---|
| `two-node-range-fixture.json` | `d9a921c3fd35d609b4827885456f337342d7e1db46f7c0f61874954e338ed3e9` |

Consuming repositories keep a byte-identical copy and check it against this hash.
