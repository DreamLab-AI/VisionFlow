---
id: NF-02
title: auth-worker — passkey ceremonies, NIP-98 gating, membership and the REST surface
area: nostr-rust-forum
governing:
  - ../nostr-rust-forum/docs/IDENTITY-keys-and-trust.md
  - ../nostr-rust-forum/docs/BASELINE-architecture.md
adrs: [ADR-2003, ADR-2004, ADR-2010, ADR-2011, ADR-2027]
sources:
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/webauthn.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/auth.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admin.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admins.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/invites.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/username.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/moderation.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/wot.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/welcome.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/schema.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/crypto.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/did.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/pod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/http.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/zone_approval.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/rationale_check.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml
  - ../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/replay.rs
  - ../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/passkey.rs
  - ../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/recipient_keys.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/migrations/0013_recipient_keys_proof.sql
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/moderation.rs
verified_commit: 9b551c1d4419f26fb6258607ea81ca5f2657216e
---

## NF-02.1 Request entry — preflight, bootstrap, rate limit, body pre-read, dispatch

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant F as fetch<br/>nostr-bbs-auth-worker/src/lib.rs:145
    participant H as handle_request<br/>nostr-bbs-auth-worker/src/lib.rs:160
    participant S as schema::ensure_schema<br/>nostr-bbs-auth-worker/src/schema.rs:18
    participant RL as check_rate_limit<br/>nostr-bbs-auth-worker/src/lib.rs:172
    participant R as route<br/>nostr-bbs-auth-worker/src/lib.rs:222

    C->>F: HTTP request
    F->>H: handle_request (all errors caught by the wrapper)
    H->>H: Options preflight returns 204 + CORS first, so preflights never bootstrap or count against the rate limit nostr-bbs-auth-worker/src/lib.rs:162
    H->>S: ensure_schema on every request nostr-bbs-auth-worker/src/lib.rs:168
    S->>S: returns at once once this isolate's READY latch is set nostr-bbs-auth-worker/src/schema.rs:19
    S->>S: otherwise one D1 batch, then ensure_replay_schema on the DB binding, latch set only on success nostr-bbs-auth-worker/src/schema.rs:22-27
    H->>RL: check_rate_limit 20 req / 60 s per IP nostr-bbs-auth-worker/src/lib.rs:172
    alt over budget
        RL-->>C: 429 Too many requests nostr-bbs-auth-worker/src/lib.rs:173
    end
    H->>H: origin = the ACTUAL request URL, not EXPECTED_ORIGIN nostr-bbs-auth-worker/src/lib.rs:188
    H->>H: body bytes read BEFORE routing for NIP-98 payload hashing nostr-bbs-auth-worker/src/lib.rs:192
    H->>R: route(path, method, body_bytes, origin)
    R-->>H: Response
    H-->>C: with_cors(resp)

    Note over F: INVARIANT: no error ever leaks to the workers-rs framework - a leaked Debug string is not valid JSON. Unhandled errors become a 500 JSON body nostr-bbs-auth-worker/src/lib.rs:154
    Note over H: The origin is THREADED through the route functions rather than stored in a thread_local (P2-06) nostr-bbs-auth-worker/src/lib.rs:187
    Note over H: RESOLVED dual CORS builder: one cors_headers, imported by the worker nostr-bbs-auth-worker/src/lib.rs:39, emits NO Allow-Origin when EXPECTED_ORIGIN is unset or blank nostr-bbs-auth-worker/src/http.rs:19-30 - no example.com fallback
    Note over S: Since e546976 the CREATE statements go as one batch nostr-bbs-auth-worker/src/schema.rs:183 and the column additions are probed first nostr-bbs-auth-worker/src/schema.rs:186-206.<br/>The relay instead gates its pass on a per-deploy schema fingerprint nostr-bbs-relay-worker/src/lib.rs:221-235 - correct, they target different D1s
```

## NF-02.2 Route table — public, sprint-API and legacy tiers

> **Superseded** by NF-02.12 at 94199e5 (frozen at 4a73a7a).

```mermaid
flowchart TB
    subgraph pub["Public - no auth"]
        DID["GET /.well-known/did/nostr/{pk}.json<br/>nostr-bbs-auth-worker/src/lib.rs:235 to did::handle_did_document nostr-bbs-auth-worker/src/did.rs:23<br/>rendering delegates to nostr_bbs_core::did, canonical Multikey doc carries no alsoKnownAs did.rs:8,89,90<br/>the route holds only the D1 identifier, so publicKeyMultibase is the fe70102 even-y form, did-nostr#145 did.rs:18"]
        HEALTH["GET /health nostr-bbs-auth-worker/src/lib.rs:242"]
        REGO["POST /auth/register/options nostr-bbs-auth-worker/src/lib.rs:255"]
        REGV["POST /auth/register/verify nostr-bbs-auth-worker/src/lib.rs:260"]
        LOGO["POST /auth/login/options nostr-bbs-auth-worker/src/lib.rs:266"]
        LOGV["POST /auth/login/verify nostr-bbs-auth-worker/src/lib.rs:271"]
        LOOKUP["POST /auth/lookup nostr-bbs-auth-worker/src/lib.rs:276"]
        UCHECK["GET /api/username/check nostr-bbs-auth-worker/src/lib.rs:643"]
        URESOLVE["GET /api/username/resolve nostr-bbs-auth-worker/src/lib.rs:648<br/>resolve D1 is the trust root, federated pod probe only on miss in Federated mode username.rs:844,829,812"]
        IPREV["GET /api/invites/{code} preview nostr-bbs-auth-worker/src/lib.rs:444"]
    end
    subgraph sprint["route_sprint_api - each handler does its own NIP-98 + gate"]
        MOD["mod: ban mute warn unban unmute nostr-bbs-auth-worker/src/lib.rs:377 | report nostr-bbs-auth-worker/src/lib.rs:385 | actions nostr-bbs-auth-worker/src/lib.rs:389 | reports nostr-bbs-auth-worker/src/lib.rs:393 | reports/{id}/action nostr-bbs-auth-worker/src/lib.rs:398"]
        WOT["wot: status nostr-bbs-auth-worker/src/lib.rs:415 | set-referente nostr-bbs-auth-worker/src/lib.rs:419 | refresh nostr-bbs-auth-worker/src/lib.rs:423 | override add/remove nostr-bbs-auth-worker/src/lib.rs:427"]
        INV["invites: create nostr-bbs-auth-worker/src/lib.rs:435 | mine nostr-bbs-auth-worker/src/lib.rs:439 | revoke + redeem nostr-bbs-auth-worker/src/lib.rs:444"]
        WEL["welcome: config nostr-bbs-auth-worker/src/lib.rs:473 | configure nostr-bbs-auth-worker/src/lib.rs:477 | set-bot-key nostr-bbs-auth-worker/src/lib.rs:481 | test nostr-bbs-auth-worker/src/lib.rs:485<br/>set-bot-key nsec is sealed with ChaCha20-Poly1305 under WELCOME_MASTER_KEY crypto.rs:77,97"]
        ADM["admins: list nostr-bbs-auth-worker/src/lib.rs:491 | add nostr-bbs-auth-worker/src/lib.rs:495 | remove nostr-bbs-auth-worker/src/lib.rs:499 | delete-member nostr-bbs-auth-worker/src/lib.rs:505"]
        GOV["governance: agents nostr-bbs-auth-worker/src/lib.rs:511 register nostr-bbs-auth-worker/src/lib.rs:515 provision nostr-bbs-auth-worker/src/lib.rs:520 revoke nostr-bbs-auth-worker/src/lib.rs:525 | cases nostr-bbs-auth-worker/src/lib.rs:530 :534 | decisions nostr-bbs-auth-worker/src/lib.rs:556 | roles grant nostr-bbs-auth-worker/src/lib.rs:560 revoke nostr-bbs-auth-worker/src/lib.rs:564 list nostr-bbs-auth-worker/src/lib.rs:589 | receipt application nostr-bbs-auth-worker/src/lib.rs:569 | reviewers nostr-bbs-auth-worker/src/lib.rs:585 | OPT-IN POST cases/{id}/rationale-check, routed only while JEV_RATIONALE_CHECK is on nostr-bbs-auth-worker/src/lib.rs:543, handler nostr-bbs-auth-worker/src/rationale_check.rs:257"]
        DEV["devices: list nostr-bbs-auth-worker/src/lib.rs:597 | register nostr-bbs-auth-worker/src/lib.rs:601 | revoke nostr-bbs-auth-worker/src/lib.rs:605"]
        NAME["username: claim nostr-bbs-auth-worker/src/lib.rs:652 | release nostr-bbs-auth-worker/src/lib.rs:656 | profile/real-name nostr-bbs-auth-worker/src/lib.rs:663 :667 | admin/registrations nostr-bbs-auth-worker/src/lib.rs:672, dismiss nostr-bbs-auth-worker/src/lib.rs:677"]
        NIP1984["GET /api/moderation/reports nostr-bbs-auth-worker/src/lib.rs:631"]
        NPOD["POST /api/native-pod/provision nostr-bbs-auth-worker/src/lib.rs:637"]
        RK["recipient-keys, OFF by default: register nostr-bbs-auth-worker/src/lib.rs:613 | revoke nostr-bbs-auth-worker/src/lib.rs:617 | lookup nostr-bbs-auth-worker/src/lib.rs:621 | epoch nostr-bbs-auth-worker/src/lib.rs:625 - see NF-02.11"]
    end
    subgraph legacy["Legacy /api/ tier - central NIP-98 verify"]
        PROF["GET /api/profile nostr-bbs-auth-worker/src/lib.rs:335 to pod::handle_profile nostr-bbs-auth-worker/src/pod.rs:9"]
    end

    DID ~~~ HEALTH ~~~ REGO ~~~ REGV ~~~ LOGO ~~~ LOGV ~~~ LOOKUP ~~~ UCHECK ~~~ URESOLVE ~~~ IPREV
    MOD ~~~ WOT ~~~ INV ~~~ WEL ~~~ ADM ~~~ GOV ~~~ DEV ~~~ NAME ~~~ NIP1984 ~~~ NPOD ~~~ RK

    ENTRY["route nostr-bbs-auth-worker/src/lib.rs:226"] --> pub
    ENTRY --> sprint
    ENTRY -->|"falls through when route_sprint_api returns None nostr-bbs-auth-worker/src/lib.rs:289"| legacy
    legacy -->|"no match"| NF["404 Not found nostr-bbs-auth-worker/src/lib.rs:350"]

    N1["Sprint handlers are dispatched BEFORE the legacy verify branch because they run their own<br/>require_admin / require_authed gates nostr-bbs-auth-worker/src/lib.rs:281-289"]
    N2["ANOMALY O11 (recorded live by an earlier review, not re-run here): /api/native-pod/provision nostr-bbs-auth-worker/src/lib.rs:637 requires NATIVE_POD_URL and the<br/>NATIVE_POD_ADMIN_KEY secret; both are placeholders in the template nostr-bbs-auth-worker/wrangler.toml:66"]
    N3["GAP: GET /api/moderation/reports nostr-bbs-auth-worker/src/lib.rs:631 reads nip1984_reports nostr-bbs-auth-worker/src/moderation.rs:651, which no code writes.<br/>Its comment says the relay populates it nostr-bbs-auth-worker/src/moderation.rs:631-632; the relay stores kind-1984 in its OWN reports table, in the other D1<br/>nostr-bbs-relay-worker/src/moderation.rs:75"]
```

**Invariant:** `SESSIONS` (the rate limiter's `rl:{ip}:{bucket}` keys) and `KV` (the admin pubkey cache) bind the same KV namespace id, so the admin cache key must never start with `rl:` (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/admins.rs:407`, `../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml:22-25`).

**Open:** the rationale-check route and its flag `JEV_RATIONALE_CHECK` are off in the library but ON in the committed auth template, `JEV_RATIONALE_CHECK = "1"` (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml:53`; flag name `../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/rationale_check.rs:36`); the check is advisory and, since the 2026-10-30 pin, cloud by default: locality is the operator's own `JEV_RATIONALE_CHECK_LOCAL_ONLY` switch (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/rationale_check.rs:38`, read at `../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/rationale_check.rs:303`), default off, so the proxy or TypeSafe with `TYPESAFE_API_KEY` may answer; setting it to `1` makes the route report unavailable until a deployment supplies a sovereign endpoint (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/wrangler.toml:54-58`).

## NF-02.3 Passkey registration — the full verify chain

```mermaid
sequenceDiagram
    autonumber
    participant C as Browser
    participant RO as register_options<br/>nostr-bbs-auth-worker/src/webauthn.rs:767
    participant D1 as D1 challenges / webauthn_credentials
    participant RV as register_verify<br/>nostr-bbs-auth-worker/src/webauthn.rs:871
    participant WOT as wot::is_allowed_by_wot<br/>nostr-bbs-auth-worker/src/wot.rs:431

    C->>RO: POST /auth/register/options
    RO->>RO: 32-byte challenge from getrandom webauthn.rs:777
    RO->>RO: server-controlled PRF salt, 32 bytes webauthn.rs:783
    RO->>D1: batch DELETE expired + INSERT challenge (pubkey column = the challenge) + INSERT issued salt webauthn.rs:803 webauthn.rs:814
    RO->>RO: rp_id_required rejects missing or blank RP_ID webauthn.rs:829
    RO-->>C: options with residentKey required, userVerification required webauthn.rs:848
    C->>RV: POST /auth/register/verify
    RV->>RV: mandatory NIP-98 header and matching author webauthn.rs:893 webauthn.rs:906
    RV->>RV: reject cross-origin ceremony webauthn.rs:935
    RV->>RV: clientData.origin must equal EXPECTED_ORIGIN webauthn.rs:943
    RV->>D1: challenge joined to its issued PRF salt must exist, be unexpired AND have pubkey = challenge webauthn.rs:719 webauthn.rs:967
    RV->>RV: attestation fmt must be none or packed webauthn.rs:990
    RV->>RV: constant-time RP-ID-hash compare webauthn.rs:1009
    RV->>RV: flags UP bit0 webauthn.rs:1015 and UV bit2 webauthn.rs:1018 must be set
    RV->>RV: COSE coordinates must form a valid P-256 point webauthn.rs:1034
    RV->>D1: reject duplicate pubkey with 409 webauthn.rs:1047
    RV->>WOT: registration gate, invite code is the documented bypass webauthn.rs:1059
    RV->>RV: PRF salt is the one issued at options time and read with the challenge, never caller-supplied webauthn.rs:1077
    RV->>D1: batch INSERT credential guarded by the issued salt + DELETE challenge + DELETE salt webauthn.rs:1081 webauthn.rs:1100
    RV-->>C: verified, pubkey, didNostr webauthn.rs:1112

    Note over D1,RV: Registration challenge uses pubkey = challenge<br/>Login-bucket challenges do not satisfy this lookup webauthn.rs:955-961
    Note over RV: RESOLVED at nostr-rust-forum 6064622 - the stored salt is the random options salt<br/>Registration and login now share one server-issued salt webauthn.rs:783 webauthn.rs:1077
    Note over RV,WOT: WoT disabled returns Ok(true)<br/>No trust gate on open instances webauthn.rs:1054-1057
```

## NF-02.4 Passkey login — assertion verification and clone detection

```mermaid
sequenceDiagram
    autonumber
    participant C as Browser
    participant LO as login_options<br/>nostr-bbs-auth-worker/src/webauthn.rs:1138
    participant LV as login_verify<br/>nostr-bbs-auth-worker/src/webauthn.rs:1236
    participant D1 as D1

    C->>LO: POST /auth/login/options
    LO-->>C: empty allowCredentials plus selected salt webauthn.rs:1161 webauthn.rs:1186
    C->>LV: POST /auth/login/verify
    LV->>LV: mandatory NIP-98 header verified with replay protection webauthn.rs:1258
    LV->>D1: SELECT credential_id, public_key, counter webauthn.rs:1273
    LV->>LV: reject cross-origin webauthn.rs:1319, origin equality webauthn.rs:1324
    LV->>D1: challenge must match pubkey IN (pubkey, __discoverable__) webauthn.rs:1351
    LV->>LV: RP-ID hash webauthn.rs:1388, UP webauthn.rs:1394, UV webauthn.rs:1397
    LV->>LV: sign_count must strictly increase unless 0 webauthn.rs:1407
    LV->>LV: signed_data = authenticatorData ||<br/>SHA-256(clientDataJSON) webauthn.rs:1445
    LV->>LV: DER ECDSA parse webauthn.rs:1449 then P-256 verify webauthn.rs:1458
    LV->>D1: batch UPDATE counter + DELETE challenge webauthn.rs:1463
    LV-->>C: verified, pubkey, didNostr webauthn.rs:1471

    Note over LV,D1: New signCount zero bypasses the increase check<br/>Otherwise a non-increasing count is rejected webauthn.rs:1406-1408
    Note over LO: Equal response shape does not close the separate public lookup route<br/>or the empty-secret fallback condition webauthn.rs:78 webauthn.rs:1485
```

[The passkey contract review](../../estate-review/2026-11-01-forum-passkey-contracts.md) qualifies NF-02.3/4: at its stamp both clients omitted the required registration header and the issued and stored salts differed; both are repaired at 6064622 (register/verify is signed with NIP-98; since ADR-2036 both clients share client-core's ceremony, `../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/passkey.rs:182`, called from the shared auth store, `../nostr-rust-forum/crates/nostr-bbs-client-core/src/auth/mod.rs:338`, and the stored salt is the issued one, `../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/webauthn.rs:1077`); lookup remains public, and challenge reads are separate from unconditional consumption. NF-23 records the probes and parser limits. These worker sequences show handler order, not a successfully completed client ceremony.

## NF-02.5 NIP-98 gate and the single-use replay store

```mermaid
sequenceDiagram
    autonumber
    participant H as Route handler
    participant A as auth::verify_nip98_replay<br/>nostr-bbs-auth-worker/src/auth.rs:15
    participant RLC as nostr_bbs_rate_limit::verify_nip98<br/>nostr-bbs-rate-limit/src/replay.rs:148, re-exported nostr-bbs-rate-limit/src/lib.rs:26-27
    participant D1 as nostr-bbs-auth D1 (binding DB)

    H->>A: header, canonical URL, method, body bytes
    A->>RLC: delegate with REPLAY_DB = "DB" nostr-bbs-auth-worker/src/auth.rs:11
    RLC->>RLC: core verify_token_full - Schnorr, URL, method, payload hash, created_at window,<br/>64 lower-case hex pubkey nostr-bbs-core/src/nip98.rs:453 - BEFORE any replay write nostr-bbs-core/src/nip98.rs:580
    RLC->>D1: then seen_or_record, an atomic INSERT OR IGNORE on the replay row nostr-bbs-core/src/nip98.rs:589 nostr-bbs-rate-limit/src/replay.rs:13
    alt row already present
        D1-->>H: replay rejected
    end
    RLC-->>H: Nip98Token { pubkey, .. }

    Note over A: INVARIANT: every worker binds its replay store to the SAME database (nostr-bbs-auth) so cross-worker replay is detected nostr-bbs-auth-worker/src/auth.rs:9-11 - the auth template's DB id nostr-bbs-auth-worker/wrangler.toml:11 is the id the relay, pod and search templates give REPLAY_DB - see NF-08.4
    Note over D1: OPEN: RESOLVED at nostr-rust-forum 6064622 - when D1 returns no write metadata the store returns an error, so the replay check fails closed on that path nostr-bbs-rate-limit/src/replay.rs:40-43 nostr-bbs-rate-limit/src/replay.rs:47-55
    Note over H: canonical_url composes the ACTUAL origin with the path so a workers.dev token verifies against a custom-domain deployment nostr-bbs-auth-worker/src/lib.rs:310
    Note over RLC: EXTERNAL: agentbox terminates NIP-98 at its own proxy with an independent single-use cache - see AB-10
```

**Open:** RESOLVED at nostr-rust-forum 6064622 — the D1 replay store no longer answers first-seen when D1 returns no write metadata: absent metadata is an error (`../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/replay.rs:40-43`) and so is an omitted changed-row count (`../nostr-rust-forum/crates/nostr-bbs-rate-limit/src/replay.rs:47-55`), which the verifier surfaces as a replay-backend error rather than a pass (`../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs:589-592`; the trait contract is `true` on first observation, `../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs:94-96`). The full signature, URL, method, payload and freshness check still runs first (`../nostr-rust-forum/crates/nostr-bbs-core/src/nip98.rs:580`).

## NF-02.6 The two gates every sprint handler chooses between

```mermaid
flowchart LR
    RA["require_admin<br/>nostr-bbs-auth-worker/src/admin.rs:92"]
    RU["require_authed<br/>nostr-bbs-auth-worker/src/admin.rs:125"]
    ISA["is_admin - static union RELAY_DB union DB<br/>nostr-bbs-auth-worker/src/admin.rs:53"]

    RA --> ISA
    ADMINONLY["Admin-only: mod actions nostr-bbs-auth-worker/src/moderation.rs:197 | wot status wot.rs:128 | welcome config welcome.rs:148<br/>| admins add admins.rs:136 | governance register governance_api.rs:362 | provision governance_api.rs:441<br/>| roles grant governance_api.rs:670 | admin registrations username.rs:689<br/>| reviewer telemetry governance_api.rs:1407"]
    AUTHED["Authed-only: mod report nostr-bbs-auth-worker/src/moderation.rs:304 | invite create invites.rs:265 | redeem invites.rs:553<br/>| devices register devices.rs:376 | list devices.rs:467 | revoke devices.rs:503<br/>| username claim username.rs:568 | governance cases governance_api.rs:561 | decisions governance_api.rs:626<br/>| receipt application governance_api.rs:1130 - authed, then authorised by ROLE inside the handler"]

    RA --> ADMINONLY
    RU --> AUTHED

    N1["INVARIANT device ownership: the owner is ALWAYS the NIP-98 author, never a body field -<br/>no owner leaks through devices.rs:656, gate note nostr-bbs-auth-worker/src/lib.rs:595-597"]
    N2["wot status is admin-gated (wot.rs:128) even though it reads as a self-status endpoint -<br/>a member cannot query their own WoT standing through this API"]
    N3["EXTERNAL: the same admin identity is enforced independently at relay ingress - see NF-03 and NF-08.7"]
```

## NF-02.7 Device-key registry — independent gates and delayed revocation

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs:100
    A["Auth worker exact true gate<br/>off returns 404 before database work"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs:376
    B["Registration authenticates owner via NIP-98"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs:398
    C["Require device-signed proof<br/>then exclude known principals"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs:427
    D["Conditional upsert of relay D1 registry row<br/>another owner or a revoked row is refused with 409"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/devices.rs:526
    E["Owner-scoped revoke sets revoked to 1"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:2598
    F["AUTH stores raw public key<br/>does not consult device registry"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/relay_do/nip_handlers.rs:5000
    G["Read/write scope resolves owner later<br/>through a 60-second cache"]
    A --> B --> C --> D --> E
    F --> G
    D -. registry lookup .-> G
```

[ADR-2004 review and NF-20](../../estate-review/2026-11-01-forum-device-keys.md) distinguish exact worker gating from client interoperability and revocation acceptance. The 2026-11-02 forum-workers review ([report](../../estate-review/2026-11-02-forum-workers-auth-relay-pod.md)) re-assessed every NF-02 panel at `c39f41f`.

## NF-02.8 Membership creation paths — invite redemption and username claim

```mermaid
sequenceDiagram
    autonumber
    participant I as Inviter (authed)
    participant IC as invites::handle_create<br/>nostr-bbs-auth-worker/src/invites.rs:258
    participant N as New user
    participant IR as invites::handle_redeem<br/>nostr-bbs-auth-worker/src/invites.rs:541
    participant UC as username::claim<br/>nostr-bbs-auth-worker/src/username.rs:210
    participant AD as auth D1 members / invitations / username_reservations
    participant RD as relay D1 whitelist

    I->>IC: POST /api/invites/create, NIP-98 author invites.rs:265, zone-bound invites admin-only invites.rs:284-285
    IC->>AD: invitations row invites.rs:353, table schema.rs:107
    N->>IR: POST /api/invites/{code}/redeem, NIP-98 author invites.rs:553
    IR->>AD: one D1 batch invites.rs:654-663 - reserve a unique attempt in invite_fulfilment only while the invite is open,<br/>unexpired, under max_uses, not the issuer's and not yet redeemed by this key invites.rs:566-569
    IR->>AD: same batch - uses + 1 invites.rs:570, invitation_redemptions invites.rs:572, members upsert invites.rs:574, status read invites.rs:577
    alt no redemption row for this key
        IR-->>N: 409 Invite is fully used invites.rs:669
    end
    IR->>RD: zone invite whose fulfilment is incomplete only - grant_zone_cohorts invites.rs:672-673, then complete = 1 invites.rs:676
    N->>UC: POST /api/username/claim
    UC->>AD: one atomic INSERT into username_reservations username.rs:237, table schema.rs:168
    UC->>RD: whitelist row with the auto-approved cohort set, ON CONFLICT DO NOTHING keeps admin-set cohorts username.rs:307

    Note over UC: INVARIANT one name per pubkey and one pubkey per name: the claim is a single INSERT that relies on the username key and UNIQUE(pubkey) username.rs:231 schema.rs:169-171, not an upsert
    Note over IR: INVARIANT ensure-then-merge in one batch: INSERT the whitelist row or DO NOTHING, then merge cohorts in SQL, so a concurrent username claim cannot drop the grant invites.rs:215-232 invites.rs:236
    Note over IR: INVARIANT the cross-database grant is retried only while complete = 0, so a completed or legacy redemption never re-grants after a removal invites.rs:670-672
    Note over IC: consume_for_registration, the registration-time bypass of the WoT gate, now runs this same redeem path invites.rs:791-802
    Note over IC: GET /api/invites/receipts - admin only, the caller's own completed zone redemptions, no codes or key material invites.rs:589-603
    Note over UC: The granted cohort set is config-driven, not hardcoded - see NF-08.3
```

## NF-02.10 Application receipts — who may say what became of a decision

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant H as handle_receipt_application<br/>nostr-bbs-auth-worker/src/governance_api.rs:1121
    participant RD as relay D1
    participant PL as plan_application_advance<br/>nostr-bbs-auth-worker/src/governance_api.rs:1055
    participant RV as handle_list_reviewers<br/>nostr-bbs-auth-worker/src/governance_api.rs:1401

    C->>H: POST /api/governance/receipts/{event id}/application governance_api.rs:1128
    H->>H: require_authed - NIP-98 only, no admin gate here governance_api.rs:1130
    H->>H: parse the requested stage, unknown stage refused governance_api.rs:1140
    H->>RD: SELECT stage, case_id FROM governance_receipts governance_api.rs:1153
    RD-->>H: 404 when the receipt does not exist governance_api.rs:1158
    H->>RD: SELECT case state, created_by and the latest decision outcome governance_api.rs:1172
    H->>H: build the caller - is_admin, is_registered_agent, is_case_owner governance_api.rs:1183
    H->>PL: may this caller advance current to requested
    PL-->>H: refusal with its own status, or proceed governance_api.rs:1199
    H->>RD: UPDATE guarded by the CURRENT stage governance_api.rs:1210
    RD-->>C: 409 when another consumer won the race governance_api.rs:1232
    C->>RV: GET /api/governance/reviewers - ADMIN only governance_api.rs:1407

    Note over H: INVARIANT the case owner is matched case-insensitively governance_api.rs:1181 governance_api.rs:1189 - defence in depth now that core NIP-98 refuses any pubkey not spelt in lower-case hex nip98.rs:453
    Note over H: INVARIANT the stage write is a compare-and-swap - two consumers racing the same receipt cannot both win, the loser sees a 409 governance_api.rs:1202-1204
    Note over RV: Reviewer telemetry measures the humans, not only the agents, and is admin-gated where the case and decision reads are member-visible governance_api.rs:1407
```

**Drift:** the compare-and-swap comment names the guard `stage = ?5` (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs:1202`), but in the statement `?5` is the event id and the stage guard is `?6` (`../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs:1210`). The behaviour matches the invariant; only the comment is stale.

## NF-02.11 Recipient-key registry — private inbox keys for zone-key grants (ADR-2027 decision 2, flagged off)

```mermaid
flowchart TB
    GATE["RECIPIENT_KEYS_ENABLED exactly true, else 404 before any D1 work<br/>recipient_keys.rs:16-18, template default false nostr-bbs-auth-worker/wrangler.toml:76"]
    REG["POST register - NIP-98 owner recipient_keys.rs:600<br/>role inbox only recipient_keys.rs:296, key differs from identity recipient_keys.rs:304"]
    AUTHZ["authorization, kind 27237, signed by the MEMBER, k tag names the inbox key,<br/>exp within 300 s recipient_keys.rs:201-220"]
    POSS["possession, kind 27238, signed by the INBOX key, owner tag names the member<br/>recipient_keys.rs:235-254"]
    ROW["upsert into recipient_keys in the RELAY D1 via RELAY_DB, storing the member-signed<br/>authorization as proof recipient_keys.rs:324-333, recipient_keys.rs:571"]
    REV["POST revoke - owner, or admin for any key, a stranger gets 404 recipient_keys.rs:357-367"]
    LOOK["GET lookup - admin only, returns the owner's unrevoked inbox keys with proof<br/>recipient_keys.rs:374, recipient_keys.rs:391"]
    EPOCH["POST epoch - admin only, role epoch bound to a zone, no proof recipient_keys.rs:407-418"]
    RELAY["relay creates the table and reads it at gift-wrap admission - see NF-08.8 and NF-03"]

    GATE --> REG --> AUTHZ --> POSS --> ROW
    GATE --> REV --> ROW
    GATE --> LOOK
    GATE --> EPOCH --> ROW
    ROW -.-> RELAY

    N1["INVARIANT: trust rests on the member's signature, not on the lookup channel - a grant issuer re-verifies the<br/>stored authorization, so a hostile lookup reply cannot redirect zone keys recipient_keys.rs:26-34"]
    N2["RESOLVED at 4a73a7a: migration 0013, the kind constant and verify_key_proof now all name the stored proof as<br/>the member-signed authorization recipient_keys.rs:109-110 0013_recipient_keys_proof.sql:3-6 recipient_keys.rs:53<br/>recipient_keys.rs:187-188 - the 27238 possession proof is checked at registration and not stored"]
```

Phase 2 of the interop upgrade, merged to main at a80c572 and inactive while the flag is off. The routes are the auth side only; the relay's use of the rows at gift-wrap admission belongs to NF-03.

## NF-02.12 The kind-1984 report queue reads the relay's reports table

```mermaid
flowchart TB
    ROUTE["GET /api/moderation/reports<br/>nostr-bbs-auth-worker/src/lib.rs:632"]
    GATE["handle_nip1984_reports requires an admin NIP-98 caller<br/>nostr-bbs-auth-worker/src/moderation.rs:671"]
    BIND["RELAY_DB binding, the relay worker's D1<br/>nostr-bbs-auth-worker/wrangler.toml:18<br/>nostr-bbs-auth-worker/src/moderation.rs:675"]
    SQL["SELECT FROM reports ORDER BY created_at DESC LIMIT 50<br/>nostr-bbs-auth-worker/src/moderation.rs:632"]
    WRITE["relay stores each kind-1984 report with INSERT INTO reports<br/>nostr-bbs-relay-worker/src/moderation.rs:75"]
    SHAPE["rows rendered in the NIP-56 event shape, plus reason and status fields<br/>nostr-bbs-auth-worker/src/moderation.rs:689"]
    ROUTE --> GATE --> BIND --> SQL --> SHAPE
    WRITE -.-> SQL
    N["INVARIANT: the auth worker no longer creates nip1984_reports, which nothing wrote;<br/>the bootstrap leaves only a comment pointing at the relay table<br/>nostr-bbs-auth-worker/src/schema.rs:53"]
    SQL -.-> N
```

**What it shows:** the sprint-tier route listed in NF-02.2 is unchanged; its handler now reads the relay's `reports` table through `RELAY_DB`, so the queue returns what the relay projected. The other routes in NF-02.2 are untouched by this change.
**Why it is this way:** commit 94199e5 replaced a read of a never-written table; migration 0005 drops it. **Debt:** the auth worker's own kind-30913 queue, `mod_reports`, is a separate table served at `/api/mod/reports`, so two report queues remain. Read from source at 8a0ca41; nothing was executed.

