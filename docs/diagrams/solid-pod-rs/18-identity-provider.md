---
id: SP-18
title: Identity provider, credentials, key provisioning and client registration
area: solid-pod-rs
governing: [../solid-pod-rs/README.md, ../solid-pod-rs/crates/solid-pod-rs/docs/BASELINE-solid-pod-rs.md, ../solid-pod-rs/crates/solid-pod-rs/docs/explanation/ecosystem-integration.md]
adrs: [ADR-2003, ADR-2006]
sources:
  - ../solid-pod-rs/crates/solid-pod-rs/src/oidc/jwks.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/cross_identity.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/Cargo.toml
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/provider.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/tokens.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/jwks.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/session.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/registration.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/credentials.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/passkey.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/schnorr.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/discovery.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/axum_binder.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/key_provisioning.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/user_store.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/account_delete.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/invites.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/password_change.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/security/rate_limit.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs-idp/Cargo.toml
verified_commit: a28a74832dd0a6e47a531e34e4adc46a3946dfd3
aliases:
  SP-05.16: SP-18.1
  SP-05.17: SP-18.2
  SP-05.18: SP-18.3
  SP-05.19: SP-18.4
  SP-05.21: SP-18.5
  SP-05.22: SP-18.6
  SP-05.23: SP-18.7
---

## SP-18.1 The bundled IdP — authorisation-code flow with PKCE and DPoP

```mermaid
sequenceDiagram
    autonumber
    participant U as User agent
    participant P as Provider<br/>solid-pod-rs-idp/src/provider.rs:85
    participant CS as ClientStore::find<br/>solid-pod-rs-idp/src/registration.rs:213
    participant SS as SessionStore<br/>solid-pod-rs-idp/src/session.rs:95
    participant T as issue_access_token<br/>solid-pod-rs-idp/src/tokens.rs:88
    participant J as Jwks<br/>solid-pod-rs-idp/src/jwks.rs:192

    U->>P: authorize(AuthorizeRequest)<br/>solid-pod-rs-idp/src/provider.rs:177
    P->>CS: resolve the client, response_type code, registered redirect_uri
    P->>P: PKCE S256 challenge required for every client<br/>solid-pod-rs-idp/src/provider.rs:208
    alt no session account
        P-->>U: AuthorizeResponse NeedsLogin<br/>solid-pod-rs-idp/src/provider.rs:450
    else session account present
        P->>SS: issue_code with the PKCE challenge<br/>solid-pod-rs-idp/src/session.rs:158
        P-->>U: AuthorizeResponse Redirect with code and iss
    end
    U->>P: token(TokenRequest)<br/>solid-pod-rs-idp/src/provider.rs:251
    P->>P: verify_dpop_proof_unrecorded for POST issuer/idp/token, jti NOT yet spent<br/>solid-pod-rs-idp/src/provider.rs:272
    P->>SS: take_code — removed on read, then TTL-checked<br/>solid-pod-rs-idp/src/session.rs:185
    P->>P: client_id and redirect_uri must match the code, then pkce_s256<br/>solid-pod-rs-idp/src/provider.rs:288 and :303
    P->>P: every grant check passed: PendingDpopProof.record spends the jti, a replay or full cache issues nothing<br/>solid-pod-rs-idp/src/provider.rs:323
    P->>J: active_key, ES256<br/>solid-pod-rs-idp/src/jwks.rs:230
    P->>T: mint the access token bound to the proof key
    T-->>P: AccessToken with a cnf jkt claim<br/>solid-pod-rs-idp/src/tokens.rs:56
    P-->>U: TokenResponse, token_type DPoP<br/>solid-pod-rs-idp/src/provider.rs:488
    U->>P: userinfo, re-verified through the core verify_access_token<br/>solid-pod-rs-idp/src/provider.rs:358
    Note over T: ath_hash (solid-pod-rs-idp/src/tokens.rs:126) computes the value a DPoP<br/>proof must echo — the other half of the binding verified in SP-05.7.
```

**What it shows:** `Provider` as a library. The DPoP proof at `/token` is verified first but its `jti` is spent only after the code, client, redirect URI and PKCE checks pass (`solid-pod-rs-idp/src/provider.rs:266-279`, `:317-327`), so an unauthenticated client cannot fill the replay cache with self-minted proofs; a replayed proof leaves the code consumed. `with_dpop_replay_cache` raises a short cache lifetime to the skew floor (`solid-pod-rs-idp/src/provider.rs:124-133`).

**Open:** no in-tree router serves `authorize`, `token` or `userinfo`. The axum binder routes discovery, JWKS, registration, credentials and account deletion only (SP-05.17), so a consumer must wire these three methods itself.

## SP-18.2 IdP key management and discovery

```mermaid
flowchart TD
    GEN["SigningKey::generate_es256<br/>solid-pod-rs-idp/src/jwks.rs:89"]
    PEM["SigningKey::from_pem<br/>solid-pod-rs-idp/src/jwks.rs:137"]
    ROT["Jwks::rotate<br/>solid-pod-rs-idp/src/jwks.rs:236"]
    PRUNE["prune_expired against the retention window<br/>solid-pod-rs-idp/src/jwks.rs:253"]
    PUB["public_document — the JWKS endpoint body<br/>solid-pod-rs-idp/src/jwks.rs:264"]
    DISC["build_discovery<br/>solid-pod-rs-idp/src/discovery.rs:72"]
    ROUTER["axum router — discovery, jwks, registration,<br/>credentials, password change, account delete<br/>solid-pod-rs-idp/src/axum_binder.rs:92"]

    GEN --> ROT --> PRUNE --> PUB --> ROUTER
    PEM --> ROT
    DISC --> ROUTER

    N["with_retention (solid-pod-rs-idp/src/jwks.rs:224) keeps a rotated key<br/>publishable long enough for tokens signed under it to expire — pruning it<br/>immediately would invalidate live tokens."]
    PRUNE -.-> N
    N2["The axum binder is behind the default-off axum-binder feature (SP-01.9), so a<br/>consumer on a different framework wires Provider into its own router instead."]
    ROUTER -.-> N2
```

**Drift:** `build_discovery` advertises endpoints and grants that nothing in the crate serves. It lists `/idp/auth`, `/idp/token`, `/idp/me`, introspection, revocation and end-session endpoints, plus the `refresh_token` and `client_credentials` grants (`solid-pod-rs-idp/src/discovery.rs:82-103`). `Provider::token` accepts only `authorization_code` (`solid-pod-rs-idp/src/provider.rs:252`), and the axum router serves five routes (`solid-pod-rs-idp/src/axum_binder.rs:92-102`).

**Open:** nothing in-tree calls `Jwks::rotate` or `Jwks::prune_expired`; rotation cadence and pruning are the consumer's job. Retired keys stay published for a one-week default retention (`solid-pod-rs-idp/src/jwks.rs:218`).

## SP-18.3 IdP credential surfaces

```mermaid
flowchart LR
    PWD["login — rate limit, then Argon2id verify via UserStore<br/>solid-pod-rs-idp/src/credentials.rs:104"]
    MINLEN["MIN_PASSWORD_LENGTH 8, checked by password change, not by login<br/>solid-pod-rs-idp/src/credentials.rs:31"]
    RL["RATE_LIMIT_ROUTE idp_credentials<br/>solid-pod-rs-idp/src/credentials.rs:36"]
    PK["PasskeyBackend trait plus WebauthnPasskey<br/>solid-pod-rs-idp/src/passkey.rs:123"]
    TODO["PasskeyTodo — the null backend<br/>solid-pod-rs-idp/src/passkey.rs:157"]
    SCH["SchnorrSso trait plus Nip07SchnorrSso<br/>solid-pod-rs-idp/src/schnorr.rs:123"]
    STODO["SchnorrTodo — the null backend<br/>solid-pod-rs-idp/src/schnorr.rs:146"]
    DIG["canonical_digest(token, user_id, pubkey)<br/>solid-pod-rs-idp/src/schnorr.rs:205"]
    US["UserStore trait plus InMemoryUserStore<br/>solid-pod-rs-idp/src/user_store.rs:70"]
    INV["Invite mint_token<br/>solid-pod-rs-idp/src/invites.rs:98"]
    DEL["delete_account behind CONFIRMATION_PHRASE<br/>solid-pod-rs-idp/src/account_delete.rs:55"]

    MINLEN -.-> PWC["validate_password_length callers: change_password only<br/>solid-pod-rs-idp/src/password_change.rs:101"]
    PWD --> RL
    PK --> TODO
    SCH --> STODO
    SCH --> DIG
    US --> PWD
    US --> INV
    US --> DEL

    N["PasskeyTodo and SchnorrTodo are null backends that return Unimplemented. Their<br/>modules compile only with the passkey and schnorr-sso features (SP-01.9),<br/>and no in-tree router mounts a passkey or Schnorr login route."]
    TODO -.-> N
    N2["delete_account requires the literal phrase DELETE MY ACCOUNT<br/>solid-pod-rs-idp/src/account_delete.rs:14"]
    DEL -.-> N2
```

**Tension:** the axum binder calls `login` with `dpop_jkt = None` (`solid-pod-rs-idp/src/axum_binder.rs:158`), so a password login through it always returns a `Bearer` token, not a DPoP-bound one (`solid-pod-rs-idp/src/credentials.rs:170-174`). An unknown email returns before any Argon2 work (`solid-pod-rs-idp/src/credentials.rs:141-143`), so response time can distinguish an unknown account from a wrong password. The per-IP rate limit, which runs first, bounds the probing. The passkey and Schnorr modules are declared under `#[cfg(feature = ...)]` in the crate root (`solid-pod-rs-idp/src/lib.rs:78-82`), so without those features neither the real backends nor the null ones exist.

## SP-18.4 Pod key provisioning — deliberately not an HTTP route

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator or library caller
    participant PV as provision_pod_keys<br/>solid-pod-rs-idp/src/key_provisioning.rs:322
    participant B32 as bech32_encode<br/>solid-pod-rs-idp/src/key_provisioning.rs:161
    participant ACL as build_owner_only_acl<br/>solid-pod-rs-idp/src/key_provisioning.rs:186
    participant S as pod Storage

    OP->>PV: provision keys for a pod
    PV->>PV: Schnorr keypair from the plan seed, else Generate::generate<br/>solid-pod-rs-idp/src/key_provisioning.rs:328-330
    PV->>B32: encode the secret key as an nsec
    PV->>S: write the private key document<br/>solid-pod-rs-idp/src/key_provisioning.rs:44
    PV->>ACL: build an owner-only ACL for it
    PV->>S: write the sidecar<br/>solid-pod-rs-idp/src/key_provisioning.rs:47
    PV->>PV: patch_webid_with_nostr_pubkey<br/>solid-pod-rs-idp/src/key_provisioning.rs:253
    PV->>S: update the profile card<br/>solid-pod-rs-idp/src/key_provisioning.rs:51
    PV-->>OP: KeyProvisioningOutcome<br/>solid-pod-rs-idp/src/key_provisioning.rs:67
    Note over PV: INVARIANT: no HTTP route mints keys. Returning a freshly generated nsec over<br/>HTTP is an owner-signoff decision, so this stays a library surface behind the<br/>default-off provision-keys feature — see SP-01.8.
```

**Drift:** the IdP manifest still says the provisioner's "function bodies are `todo!()`" (`solid-pod-rs-idp/Cargo.toml:84`). The bodies are implemented (`solid-pod-rs-idp/src/key_provisioning.rs:322-390`), and the crate root says so (`solid-pod-rs-idp/src/lib.rs:87-89`). The server only forwards the feature (`solid-pod-rs-server/Cargo.toml:154`) and calls no provisioner, so the invariant holds.

## SP-18.5 Password change — the one credential-MUTATION path

```mermaid
sequenceDiagram
    autonumber
    participant C as authenticated user
    participant P as change_password<br/>solid-pod-rs-idp/src/password_change.rs:75
    participant L as RateLimiter<br/>solid-pod-rs/src/security/rate_limit.rs:143
    participant U as UserStore<br/>solid-pod-rs-idp/src/user_store.rs:70
    participant A as Argon2

    C->>P: PasswordChangeRequest — current plus new<br/>solid-pod-rs-idp/src/password_change.rs:56
    P->>L: check RateLimitKey keyed by route and source IP<br/>solid-pod-rs-idp/src/password_change.rs:83
    alt Deny
        L-->>P: retry_after_secs
        P-->>C: PasswordChangeError::RateLimited<br/>solid-pod-rs-idp/src/password_change.rs:91
    end
    P->>P: both fields must be non-empty<br/>solid-pod-rs-idp/src/password_change.rs:95
    P->>P: validate_password_length against MIN_PASSWORD_LENGTH<br/>solid-pod-rs-idp/src/password_change.rs:101
    P->>U: find_by_id<br/>solid-pod-rs-idp/src/password_change.rs:108
    U-->>P: the user, or InvalidRequest 'user not found'<br/>solid-pod-rs-idp/src/password_change.rs:112
    P->>U: verify_password against the CURRENT password<br/>solid-pod-rs-idp/src/password_change.rs:116
    P->>A: hash the NEW password with a fresh SaltString<br/>solid-pod-rs-idp/src/password_change.rs:126
    P->>U: update_password<br/>solid-pod-rs-idp/src/password_change.rs:132
    P-->>C: PasswordChangeResponse<br/>solid-pod-rs-idp/src/password_change.rs:63

    Note over P: INVARIANT: the rate-limit gate runs FIRST, before any validation, lookup or<br/>hash. Argon2 verification is deliberately expensive, so checking credentials<br/>before rate-limiting would turn this endpoint into a CPU-amplification oracle.<br/>Its own route key keeps that budget separate from login<br/>(solid-pod-rs-idp/src/password_change.rs:24 vs credentials.rs:36).
    Note over U: The current password is re-verified even though the caller is already<br/>authenticated — a stolen session must not be enough to change the password.
    Note over P: Reached only through the axum binder's PUT /idp/credentials<br/>(solid-pod-rs-idp/src/axum_binder.rs:99). The native server's POST /account/password/change<br/>is a separate 501 stub that never calls this function (solid-pod-rs-server/src/lib.rs:4215).
```

**Drift:** this panel previously said the server's `POST /account/password/change` (SP-02.9) runs this function. At `9b6143c` that route is bound to `handle_password_change` (`solid-pod-rs-server/src/lib.rs:6663`), which declares its own `{token, new_password}` body and returns `501 Not Implemented` (`solid-pod-rs-server/src/lib.rs:4205-4220`). `change_password` is reachable only through the default-off axum binder.

## SP-18.6 Cross-identity — a did:nostr caller presenting as its WebID too

```mermaid
sequenceDiagram
    autonumber
    participant G as enforce_write_ctx / enforce_read_inner<br/>solid-pod-rs-server/src/lib.rs:1443
    participant LI as linked_identities<br/>solid-pod-rs-server/src/cross_identity.rs:114
    participant R as PodCrossIdentity::linked_web_id<br/>solid-pod-rs-server/src/cross_identity.rs:92
    participant L as local profile card<br/>solid-pod-rs-server/src/cross_identity.rs:77
    participant D as remote DidNostrResolver (feature did-nostr)<br/>solid-pod-rs-server/src/cross_identity.rs:100
    participant GI as grant_for_identities<br/>solid-pod-rs-server/src/lib.rs:1524

    G->>LI: agent_uri from the verified NIP-98 pubkey
    LI->>R: pubkey as 64 lowercase hex, else no link
    R->>L: read /profile/card, compare the owner's nostr:pubkey
    L-->>R: WebID card#me when the owner key matches
    opt no local link, operator configured origins
        R->>D: resolve each origin, alsoKnownAs plus back-link
        D-->>R: WebID or nothing
    end
    R-->>LI: Some(webid) only for a bidirectionally verified link
    LI-->>G: linked WebIDs, never the agent itself, http or https only
    G->>GI: primary first, then each linked identity
    Note over GI: The ACL is evaluated once per identity, so acl:agent naming either the<br/>did:nostr or the WebID matches (solid-pod-rs-server/src/lib.rs:1524).
```

**What it shows:** after NIP-98 succeeds, the server asks a resolver whether the pubkey is bound to a WebID and, if so, the caller presents as both.

**Why it is this way:** JSS replaces the did:nostr agent with the WebID; keeping both is a deliberate superset (`solid-pod-rs-server/src/cross_identity.rs:11`), and a one-way link is never accepted (`solid-pod-rs-server/src/cross_identity.rs:7`).

**Invariant:** `linked_web_id` returns a WebID only when the link is bidirectional, either through the pod's own profile card or through a remote origin with a back-link check (`solid-pod-rs-server/src/cross_identity.rs:92`).

## SP-18.7 Dynamic client registration — opaque ids and Client Identifier Documents

```mermaid
sequenceDiagram
    autonumber
    participant App as Solid client app
    participant B as registration_handler, POST /idp/reg<br/>solid-pod-rs-idp/src/axum_binder.rs:115
    participant R as register_client<br/>solid-pod-rs-idp/src/registration.rs:374
    participant CS as ClientStore::find<br/>solid-pod-rs-idp/src/registration.rs:213
    participant F as fetch_client_document<br/>solid-pod-rs-idp/src/registration.rs:242

    App->>B: JSON RegistrationRequest, RFC 7591 metadata<br/>solid-pod-rs-idp/src/registration.rs:41
    B->>R: no caller identity is required to register
    alt client_id given as an http or https URL
        R->>CS: delegate to the Client Identifier Document path<br/>solid-pod-rs-idp/src/registration.rs:382
        CS->>F: not registered and no cache entry younger than five minutes<br/>solid-pod-rs-idp/src/registration.rs:230
        F->>F: resolve_and_check every address, pin the connection, no redirects<br/>solid-pod-rs-idp/src/registration.rs:286
        F->>F: a declared client_id must equal the fetched URL<br/>solid-pod-rs-idp/src/registration.rs:313
        F->>F: redirect_uris must be non-empty<br/>solid-pod-rs-idp/src/registration.rs:333
        F-->>CS: ClientDocument with no secret, cached for CLIENT_CACHE_TTL
        CS-->>R: document
    else opaque registration
        R->>R: redirect_uris required, else InvalidRequest<br/>solid-pod-rs-idp/src/registration.rs:393
        R->>R: mint client_ base36 time _ eight random base36<br/>solid-pod-rs-idp/src/registration.rs:403
        R->>R: auth method defaults to none, a secret only for any other method<br/>solid-pod-rs-idp/src/registration.rs:409
        R->>R: default grants, response type code, scope openid webid<br/>solid-pod-rs-idp/src/registration.rs:416
        R->>CS: insert into the in-memory registered map<br/>solid-pod-rs-idp/src/registration.rs:439
    end
    R-->>B: ClientDocument, or RegError
    B-->>App: 201 Created with the document, any error as 400<br/>solid-pod-rs-idp/src/axum_binder.rs:121-122
    Note over CS: DEBT: both maps are process memory with no bound or expiry sweep<br/>(solid-pod-rs-idp/src/registration.rs:160, :162), and the open POST adds to one,<br/>so registrations are lost on restart and grow with every caller.
    Note over F: OPEN: a document that declares no client_id passes the equality check,<br/>which runs only when the field is present (solid-pod-rs-idp/src/registration.rs:313).
```

- **What it shows:** the IdP's registration step, the first leg of the flow SP-05.16 continues. A URL `client_id` is resolved as a Solid-OIDC Client Identifier Document through the SSRF-pinned fetch. Anything else gets a minted opaque id.
- **Why it is this way:** the module mirrors JSS's `idFactory` and `fetchClientDocument` (`solid-pod-rs-idp/src/registration.rs:3-12`). The route exists only in the default-off axum binder (SP-05.17), so a consumer that wires `Provider` into another framework decides who may register.
