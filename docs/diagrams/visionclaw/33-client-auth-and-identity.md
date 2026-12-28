---
id: VC-33
title: Browser-client identity — NIP-07, NIP-98, passkeys, RBAC gating
area: visionclaw
governing:
  - ../project/docs/IDENTITY-authority-chain.md
  - ../project/docs/SECURITY-profiles.md
adrs: [ADR-2002, ADR-2009, ADR-2011, ADR-2012, ADR-2074, ADR-2075]
sources:
  - ../project/client/src/services/nostrAuthService.ts
  - ../project/client/src/hooks/useNostrAuth.ts
  - ../project/client/src/services/api/authInterceptor.ts
  - ../project/client/src/api/settings/endpoints.ts
  - ../project/client/src/services/passkeyService.ts
  - ../project/client/src/components/OnboardingWizard.tsx
  - ../project/client/src/services/SolidPodService.ts
  - ../project/client/src/services/solidPod/ldpClient.ts
  - ../project/client/src/app/App.tsx
  - ../project/client/src/store/settings/coreSlice.ts
  - ../project/client/src/features/control-center/primitives/SettingRow.tsx
  - ../project/client/src/features/control-center/primitives/NostrAuthControl.tsx
  - ../project/client/src/store/websocket/connectionManager.ts
  - ../project/client/src/__tests__/agent-pod/pod-provisioning.test.ts
  - ../project/src/middleware/rbac_gate.rs
  - ../project/src/services/role_store.rs
  - ../project/src/models/rbac.rs
  - ../project/docker-compose.unified.yml
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/IDENTIFIER-taxonomy.md
  - ../project/client/src/api/analyticsApi.ts
  - ../project/client/src/app/main.tsx
  - ../project/client/src/features/graph/managers/dataManager/restClient.ts
  - ../project/client/src/features/ontology/services/jss/contextLoader.ts
  - ../project/client/src/services/VoiceWebSocketService.ts
  - ../project/client/src/services/api/UnifiedApiClient.ts
  - ../project/src/services/nostr_service.rs
  - ../project/src/utils/auth.rs
  - ../project/client/src/services/powerUserStatus.ts
  - ../project/src/handlers/admin_rbac_handler.rs
  - ../project/src/utils/nip98.rs
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301}
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** A signature or live session supplies identity. A claimed public-key header alone cannot establish it. The client prevents queued work crossing accounts.

## For developers

How the browser client proves who the user is. NIP-07 extension login, per-request NIP-98 signing through the one header helper (ADR-2074), the dev-token realm, passkey ceremonies, the Solid login boundary, and UI gating that knows only `isPowerUser` while the server holds the roles (ADR-2075). Re-read at 4900ec60b: since 010e110 a sign-in binds one browser session key that signs later requests (ADR-2205), and dev-token mode needs a loopback origin. The settings row now also carries a storage-scope badge beside the power-user lock, and the settings read path strips retired paths at the boundary; both belong to VC-57.

## For the business

A person signs in with a Nostr browser extension or a passkey, and every request the app sends after that is signed by that identity. The app greys out power-user settings for everyone else, but that is a courtesy: the server decides who may change what, so a tampered browser gains nothing. A local development mode skips sign-in entirely and must never reach the live site.

## VC-33.1 NIP-07 extension login (client-asserted, no server verify round-trip)
```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant H as useNostrAuth<br/>client/src/hooks/useNostrAuth.ts:7
    participant NA as NostrAuthService<br/>client/src/services/nostrAuthService.ts:243
    participant EXT as window.nostr<br/>NIP-07 extension
    participant LS as localStorage

    H->>NA: initialize() useNostrAuth.ts:22
    NA->>NA: isDevMode() check nostrAuthService.ts:308-319
    alt dev mode VITE_DEV_MODE_AUTH=true on a loopback origin (nostrAuthService.ts:312)
        NA->>NA: ephemeral pubkey sessionStorage ephemeral_session_pubkey nostrAuthService.ts:561-571
        Note over NA: auto-authenticated as isPowerUser true. no extension needed
    else normal mode
        NA->>LS: getItem nostr_user nostrAuthService.ts:581
        LS-->>NA: cached SimpleNostrUser or null
        opt user cached but no signer available
            NA->>NA: waitForNip07Provider 5000ms nostrAuthService.ts:294,605
            NA->>EXT: poll and Object.defineProperty hook waitForNip07 nostrAuthService.ts:71-145
            alt extension appears within 5s
                EXT-->>NA: window.nostr set
                Note over NA: session considered valid again
            else timeout
                NA->>NA: clear stale session nostrAuthService.ts:611-616
                NA->>LS: removeItem nostr_user
            end
        end
    end
    NA-->>H: notifyListeners AuthState nostrAuthService.ts:726

    U->>H: login() useNostrAuth.ts:66
    H->>NA: login() nostrAuthService.ts:628
    NA->>NA: hasNip07Provider() nostrAuthService.ts:280-282
    alt no NIP-07 provider installed
        NA-->>H: throw Nostr NIP-07 provider not found nostrAuthService.ts:629-633
    else provider present
        NA->>EXT: getPublicKey() nostrAuthService.ts:638
        alt user rejects in extension popup
            EXT-->>NA: reject User rejected
            NA-->>H: errorMessage Login request rejected in Nostr extension nostrAuthService.ts:659-660
        else success
            EXT-->>NA: pubkey hex
            NA->>NA: hexToNpub(pubkey) nip19.npubEncode nostrAuthService.ts:646,752
            NA->>NA: currentUser = pubkey npub isPowerUser false nostrAuthService.ts:644-648
            Note over NA: isPowerUser is a client-side placeholder. server determines it per-request from<br/>POWER_USER_PUBKEYS. no verify endpoint exists in this file
            NA->>LS: storeCurrentUser, setItem nostr_user JSON nostrAuthService.ts:650, nostrAuthService.ts:685-687
            NA->>NA: ensureSessionKey() - bind one browser session key with one real signature (ADR-2205), see VC-33.2<br/>nostrAuthService.ts:653, :358
            NA-->>H: AuthState authenticated true user
        end
    end
    H-->>U: authState re-render
    Note over NA: getSessionToken() is deprecated. always returns null nostrAuthService.ts:680.<br/>NIP-98 is per-request, no bearer token is minted here
```

## VC-33.2 NIP-98 per-request signing — shared HTTP interceptor and event signing
```mermaid
sequenceDiagram
    autonumber
    participant C as Component
    participant UAC as UnifiedApiClient<br/>client/src/services/api/UnifiedApiClient.ts:130
    participant AI as authRequestInterceptor<br/>client/src/services/api/authInterceptor.ts:80
    participant NA as NostrAuthService<br/>nostrAuthService.ts:243
    participant EXT as window.nostr or local signing key

    rect rgb(255,235,235)
    Note over UAC,AI: UnifiedApiClient path, wired at client/src/app/main.tsx:34<br/>initializeAuthInterceptor. Keeps X-Request-ID and the release-mode 401 warning<br/>locally, delegates the auth branch to computeAuthHeaders authInterceptor.ts:51
    C->>UAC: request GET or PUT api-path
    UAC->>AI: onRequest(config,url) authInterceptor.ts:80
    AI->>AI: headers['X-Request-ID']=uuidv4() authInterceptor.ts:89-90
    AI->>NA: isAuthenticated() authInterceptor.ts:92
    AI->>AI: computeAuthHeaders(fullUrl,method,body) authInterceptor.ts:99 calling :51-78
    alt isDevMode
        AI->>AI: Authorization Bearer dev-session-token + X-Nostr-Pubkey authInterceptor.ts:62-69
    else authenticated, pubkey known
        AI->>NA: signRequest(fullUrl, method, body) authInterceptor.ts:76
    end
    end

    Note over UAC,NA: Settings now use the shared HTTP client, see VC-30.8

    NA->>NA: build kind 27235 tags u=fullUrl method=METHOD nonce nostrAuthService.ts:472-476,289-293
    Note over NA: INVARIANT. the u tag must be the exact request URL including query string. constructed via new URL(url, origin).href
    opt body present
        NA->>NA: sha256 digest hex append payload tag nostrAuthService.ts:478,533-540
    end
    NA->>NA: unsignedEvent kind 27235 created_at tags content empty nostrAuthService.ts:507,542
    Note over NA: signRequest order nostrAuthService.ts:326-346 - local signing key first, then (ADR-2205) a bound session key<br/>unless requiresRealSigner(url, method) :214 or dev mode, else one NIP-07 signature per request
    alt localPrivateKey set
        NA->>NA: finalizeEvent(eventTemplate, localPrivateKey) nostrAuthService.ts:549
    else bound session key live (ensureSessionKey nostrAuthService.ts:358, bind :373)
        NA->>NA: finalizeEvent with the ephemeral key, session tag names the principal nostrAuthService.ts:490-499
    else NIP-07 extension
        NA->>EXT: window.nostr.signEvent(unsignedEvent) nostrAuthService.ts:514
        alt no signer available
            NA-->>AI: throw No signing method available nostrAuthService.ts:333-334
        end
    end
    NA->>NA: btoa(JSON.stringify(signedEvent)) nostrAuthService.ts:515-516,312-313
    NA-->>AI: base64 token
    AI->>AI: headers Authorization = Nostr token authInterceptor.ts:77
    Note right of AI: server-side single-use replay cache and freshness window validate this token — ADR-2002 src/utils/nip98.rs
```

## VC-33.3 Session bearer / dev-token realm — the non-NIP-98 auth path
```mermaid
sequenceDiagram
    autonumber
    participant NA as NostrAuthService DEV_SESSION_TOKEN<br/>nostrAuthService.ts:236
    participant AI as computeAuthHeaders<br/>authInterceptor.ts:51
    participant LDP as fetchWithAuth<br/>client/src/services/solidPod/ldpClient.ts:92
    participant S as Server verify_access<br/>src/utils/auth.rs (ADR-2009)

    Note over NA: isDevMode() true requires import.meta.env.DEV, VITE_DEV_MODE_AUTH=true AND a loopback<br/>page hostname nostrAuthService.ts:308-314, :239-241. Off loopback a dev build signs NIP-98 like production.<br/>getDevSessionToken() returns the one literal :317-319
    AI->>AI: computeAuthHeaders(fullUrl, method, body) authInterceptor.ts:51
    AI->>AI: Authorization Bearer dev-session-token authInterceptor.ts:64
    AI->>AI: X-Nostr-Pubkey user.pubkey authInterceptor.ts:67-69
    Note over AI: RESOLVED ADR-2074. The dev-token pair is constructed in ONE place.<br/>The other three HTTP transports call the same helper and add nothing of<br/>their own - endpoints.ts:52, contextLoader.ts:46, ldpClient.ts:105.<br/>An earlier reading called two of them ungated. that was WRONG - all four<br/>always branched on isDevMode. the defect was duplication, now closed
    par WebSocket auth frames stay separate - browsers cannot set WS headers
        Note over AI: client/src/api/analyticsApi.ts:476 sends JSON type auth with token getDevSessionToken()
    and
    and
        Note over AI: client/src/store/websocket/connectionManager.ts:334 sends its own - see VC-32.1
    end
    Note over AI: A further reference at<br/>client/src/features/graph/managers/dataManager/restClient.ts:221 is a COMMENT<br/>documenting the pattern (now worded the dev bearer), not a call site
    AI->>S: request with Bearer dev-session-token
    alt server is a debug build or built with --features dev-auth, AND DEV_AUTH_LOOPBACK=1 AND loopback peer<br/>(ADR-2012 triple gate, src/utils/auth.rs:133-141, :292-296), and every X-Real-IP / X-Forwarded-For hop loopback too (:164-180)
        S-->>AI: 200 dev-admin principal granted
    else release build or gate not satisfied
        S-->>AI: 401 Unauthorized
        AI->>AI: warnIfServerInReleaseMode(401, sentDevToken=true) from authResponseInterceptor authInterceptor.ts:27-38,121-128
        Note over AI: one-shot console.warn. skipAuth is informational only client-side. the<br/>server alone decides ADR-06 section D1 comment authInterceptor.ts:12-25
    end

    Note over S: since this stamp verify_access reuses the signer an outer RbacGate or RequireAuth already verified (NIP-98 ids are single-use, a second verification would be a replay) and checks only the level required here, and missing credentials now answer 401, not 403<br/>src/utils/auth.rs:341, :427
    Note over S: ADR-2205 (since 010e110): verify_access resolves a session-key token to its principal via verify_nip98_identity (src/utils/auth.rs:369),<br/>answers 401 session_key_expired when the binding is gone (:404) and 403 session_key_scope on session_key_denied routes (:192)
    Note over NA,S: NON-DEV realm. ADR-2009 legacy session-bearer fallback (UUID minted at<br/>login, plain-equality check against token_expiry) is a SERVER-side acceptance path in<br/>src/utils/auth.rs and src/services/nostr_service.rs:647-656, and since the stamp it answers only when<br/>VISIONCLAW_LEGACY_SESSIONS is 1 or true, default off (src/services/nostr_service.rs:156-160, :297-299, :648). No client code in this tree<br/>ever constructs an X-Nostr-Token session header — nostrAuthService.getSessionToken()<br/>always returns null nostrAuthService.ts:680. The browser client's only two realms<br/>actually exercised are NIP-98 (VC-33.2) and the dev-session-token bearer above
```

## VC-33.5 Logout / session teardown — what survives
```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant H as useNostrAuth<br/>useNostrAuth.ts:81
    participant NA as NostrAuthService<br/>nostrAuthService.ts:670
    participant SPS as SolidPodService<br/>client/src/services/SolidPodService.ts:426
    participant LS as localStorage
    participant SS as sessionStorage

    U->>H: logout()
    H->>NA: logout() nostrAuthService.ts:670
    NA->>NA: clearSession() nostrAuthService.ts:693
    NA->>NA: currentUser = null
    critical wipe key material
        NA->>NA: localPrivateKey.fill(0) then null nostrAuthService.ts:697-700
    end
    NA->>LS: removeItem nostr_user nostrAuthService.ts:705
    NA->>LS: removeItem nostr_session_token legacy nostrAuthService.ts:707
    NA->>SS: removeItem nostr_privkey, nostr_passkey_pubkey, nostr_prf nostrAuthService.ts:710-712
    NA-->>H: notifyListeners authenticated false nostrAuthService.ts:677
    H-->>U: authState cleared useNostrAuth.ts:84-86

    Note over NA,SS: NOT cleared by logout(). sessionStorage ephemeral_session_pubkey (dev mode tab<br/>identity, nostrAuthService.ts:561-567) survives — it is only ever read in<br/>isDevMode(), so it has no effect on a normal logged-out session
    par app-level teardown wired at client/src/app/App.tsx:74,79
        Note over SPS: App.tsx effect on authenticated=false calls solidPodService.disconnect()
        SPS->>SPS: notifications.disconnect() SolidPodService.ts:426
    end
```

## VC-33.8 Solid login boundary — OIDC-shaped WebID, session restore
```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant SPS as SolidPodService<br/>client/src/services/SolidPodService.ts:115
    participant LDP as ldpClient fetchWithAuth<br/>client/src/services/solidPod/ldpClient.ts:92
    participant NA as NostrAuthService (delegate)
    participant S as Solid/JSS server via /solid proxy

    U->>SPS: connectToPod(npub) SolidPodService.ts:384
    SPS->>SPS: validate npub startsWith npub1 SolidPodService.ts:386
    alt invalid format
        SPS-->>U: throw Invalid npub format SolidPodService.ts:386
    else
        SPS->>LDP: fetchWithAuth POST pods/connect body npub SolidPodService.ts:389-392
        LDP->>NA: isAuthenticated() ldpClient.ts:98 then computeAuthHeaders(url,method,body)<br/>ldpClient.ts:105 calling authInterceptor.ts:51-78 (RESOLVED ADR-2074)
        Note over LDP: SAME dual-branch NIP-98/dev-token pattern as VC-33.2/VC-33.3 — no<br/>separate Solid-specific OIDC login exists in this client. WebID identity is bootstrapped<br/>FROM the Nostr pubkey (solid:oidcIssuer = did:nostr:hex-pubkey, per<br/>client/src/__tests__/agent-pod/pod-provisioning.test.ts:104, a test fixture, not product code), not via a browser OIDC<br/>redirect flow
        LDP->>S: fetch credentials include ldpClient.ts:117
        alt ok
            S-->>LDP: {podUrl, webId} pods/connect response
            SPS->>SPS: notifications.connect() if JSS_WS_URL and not connected SolidPodService.ts:400
        else error
            S-->>LDP: non-2xx
            SPS-->>U: throw Pod connection failed SolidPodService.ts:394-397
        end
    end

    Note over SPS: Session restore. getPodStructure()/initPod() is called on every operation<br/>(setPreference, saveGraphView, etc) — POST pods/init is idempotent and re-derives<br/>podUrl/webId/structure from the current NIP-98 identity each time. No separate WebID<br/>session token is cached client-side SolidPodService.ts:171-206
    Note over SPS,S: Auth boundary only. Full Solid data path (LDP CRUD, WAC ACLs, Type<br/>Index discovery, agent memory) — see VC-26
```

## VC-33.9 Identity-bearing types held by the browser client

**Source update.** [258f38d20](https://github.com/DreamLab-AI/VisionClaw/commit/258f38d20) (`passkeyService.ts`) — The sign-in card no longer offers this passkey service.

```mermaid
classDiagram
    class SimpleNostrUser {
        +string pubkey
        +string npub optional
        +bool isPowerUser
        storage localStorage key nostr_user JSON
        lifetime survives reload until logout or stale-session detect
        definedAt nostrAuthService.ts:150-154
    }
    class LocalPrivateKeyMaterial {
        +Uint8Array localPrivateKey
        +string _localKeyHex module closure
        storage in-memory only, never sessionStorage
        lifetime cleared on logout, tab close beforeunload
        definedAt nostrAuthService.ts:15,246
    }
    class PasskeyPubkeyMarker {
        +string pubkey hex
        storage sessionStorage key nostr_passkey_pubkey
        lifetime tab session, verified against derived pubkey on restore
        definedAt nostrAuthService.ts:798,851
    }
    class DevSessionToken {
        +string literal Bearer dev-session-token
        storage not stored, recomputed per-request from isDevMode
        lifetime request-scoped, no expiry field
        definedAt authInterceptor.ts:62-69 (ONE literal, ADR-2074);<br/>endpoints.ts:52 and ldpClient.ts:105 delegate there
    }
    class Nip98EventToken {
        +string base64 signed kind 27235 event
        storage not stored, minted per-request in signRequest/signWithLocalKey
        lifetime single-use, server-enforced via replay cache ADR-2002
        definedAt nostrAuthService.ts:326,522
    }
    class WebIdUrl {
        +string webId URL
        storage returned by pods/connect and pods/init, not independently cached
        lifetime re-derived from current Nostr identity on every pod operation
        definedAt SolidPodService.ts:87,95,104
    }
    class PasskeyCredentialId {
        +string id base64url
        +ArrayBuffer rawId
        storage held only in the WebAuthn PublicKeyCredential object during ceremony
        lifetime ceremony-scoped, not persisted by this client
        definedAt passkeyService.ts:49-52
    }
    class LegacySessionBearer {
        +string X-Nostr-Token header value
        +UUID minted at login, plain-equality check vs token_expiry
        storage NEVER constructed by this client
        lifetime N, the server accepts it only with VISIONCLAW_LEGACY_SESSIONS set, default off, and no client code path exists
        definedAt ADR-2009 verified_paths list, nostr_service.rs:647-656
    }

    SimpleNostrUser --> LocalPrivateKeyMaterial : signs with when passkey path chosen
    SimpleNostrUser --> PasskeyPubkeyMarker : cross-checked on restore
    LocalPrivateKeyMaterial --> Nip98EventToken : produces via signWithLocalKey
    SimpleNostrUser --> Nip98EventToken : produces via window.nostr signEvent
    SimpleNostrUser --> DevSessionToken : substitutes in dev builds
    SimpleNostrUser --> WebIdUrl : bootstraps did-nostr issuer for
    PasskeyCredentialId --> LocalPrivateKeyMaterial : PRF output HKDF-derives

    note for SimpleNostrUser "DOC-DRIFT-adjacent co-storage risk. The taxonomy makes the owner pubkey 64-char<br/>lowercase hex (IDENTIFIER-taxonomy.md:60) and npub display-only (IDENTIFIER-taxonomy.md:113-114), yet<br/>nostr_user persists BOTH together. Not a breach - invariant 1 scopes hex-canonical to persisted URN, DID<br/>and ACL entries (IDENTIFIER-taxonomy.md:239-240), not a browser-local UI cache - but it is exactly the<br/>mixing pattern the taxonomy warns about (IDENTIFIER-taxonomy.md:205-208)."
    note for LegacySessionBearer "DOC-DRIFT-adjacent. ADR-2009 lists authInterceptor, restClient, endpoints,<br/>ldpClient and contextLoader as client dependents of this realm, but none of them<br/>builds an X-Nostr-Token header. They emit only Bearer dev-session-token or a<br/>NIP-98 Nostr token. Verified by reading every cited client file in this diagram<br/>set. ADR-2009 itself now records the realm as opt-in, default off."
```
