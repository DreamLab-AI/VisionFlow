---
id: AB-11
title: Identity — DID, URN, mandate, authority
area: agentbox
governing:
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/agentbox/docs/PROTOCOL-registry.md
adrs: [ADR-2011, ADR-2025, ADR-2027, ADR-2064, ADR-2087]
sources:
  - ../project/agentbox/docs/INGRESS-identity.md
  - ../project/agentbox/management-api/lib/execution-coverage.js
  - ../project/agentbox/management-api/routes/voice-intent.js
  - ../project/agentbox/management-api/lib/action-plane.js
  - ../project/agentbox/config/nip98-proxy/proxy.mjs
  - ../project/agentbox/management-api/lib/agent-identity.js
  - ../project/agentbox/management-api/lib/uris.js
  - ../project/agentbox/management-api/lib/mandate.js
  - ../project/agentbox/management-api/lib/task-properties.js
  - ../project/agentbox/management-api/lib/authority-journal.js
  - ../project/agentbox/management-api/lib/governance-correlation.js
  - ../project/agentbox/management-api/lib/governance-application-receipts.js
  - ../project/agentbox/management-api/routes/broker-bridge.js
  - ../project/agentbox/management-api/lib/authority.js
  - ../project/agentbox/management-api/lib/authority-consumer.js
  - ../project/agentbox/management-api/lib/capability-scope.js
  - ../project/agentbox/management-api/lib/pod-signer.js
  - ../project/agentbox/management-api/adapters/pods/_solid-http-base.js
  - ../project/agentbox/management-api/adapters/index.js
  - ../project/agentbox/management-api/lib/agent-event-auth.js
  - ../project/agentbox/management-api/lib/per-user-agent.js
  - ../project/agentbox/management-api/routes/mandate.js
  - ../project/agentbox/management-api/routes/uri-resolver.js
  - ../project/agentbox/management-api/routes/well-known.js
  - ../project/agentbox/config/entrypoint-unified.sh
  - ../project/agentbox/management-api/lib/agent-control-surface.js
  - ../project/agentbox/management-api/routes/agent-events.js
  - ../project/agentbox/management-api/server.js
  - ../project/agentbox/mcp/servers/nostr-bridge.js
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/management-api/lib/bc20-provenance-bridge.js
  - ../project/agentbox/management-api/routes/sessions-boundary.js
verified_commit: 59b1aca1cc3541b767872ecbc161c89e65d6ebca
frozen: "2026-12-20. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. This topic records Agentbox at its stamped commit and is no longer maintained or re-stamped. Successor (Stratum): `did:nostr` identity and signed requests (`crates/stratum-node-core`), the signer and application grants; Stratum diagrams `docs/diagrams/node/02-identity-and-signed-requests.md` (ND-02), `docs/diagrams/node/06-key-custody-the-signer.md` (ND-06) and `docs/diagrams/work/01-applications-installations-grants.md` (WK-01). URN kinds and mandates have no counterpart."
---

## AB-11.1 Identity, URN and mandate type model

```mermaid
classDiagram
    class AgentIdentity {
        <<returned by loadOrMint>>
        +string did
        +string pubkey
        +string multikey
        +string keyPath
        +bool minted
        +bool persisted
        -string privHex
    }
    class MULTIKEY {
        <<const agent-identity.js:64>>
        +string MULTIKEY_PREFIX
    }
    class UrnKindSpec {
        <<uris.js:88 KINDS frozen>>
        +bool ownerScope
        +bool scopeRequired
        +bool contentAddressed
        +string resolvableSurface
        +RegExp localGrammar (chain only)
    }
    class MandateRecord {
        <<lib/mandate.js:99 createMandate>>
        +string issuer
        +string agent
        +string container
        +List~string~ modes
        +int issued_at
        +int expires_at
        +bool revoked
        +string urn
    }
    class AuthorityGate {
        <<authority.js:226>>
        +object table
        +classifyAction(actionClass, opts)
        +guard(actionClass, ctx)
    }
    class CapabilityScope {
        <<capability-scope.js:28,33,37 module constants>>
        +List~string~ EFFECT_TYPES
        +List~string~ TRUST_CLASSES
        -int DEFAULT_DISPOSE_TIMEOUT_MS
    }
    AgentIdentity --> MULTIKEY : multikeyFromXonly
    UrnKindSpec <-- MandateRecord : kind mandate ownerScope+scopeRequired+contentAddressed
    MandateRecord --> AgentIdentity : issuer and agent are did nostr
    AuthorityGate .. CapabilityScope : no code link at this revision
    note for MULTIKEY "MULTIKEY_PREFIX = fe70102 -> f base16-lower + e701 varint multicodec + 02 compressed-point tag<br/>Fixed 71-char publicKeyMultibase. agent-identity.js:61 notes the derivation always yields even-y so 02 is invariant."
    note for AgentIdentity "INVARIANT ADR-2011 hex-canonical: lowercase 64-hex BIP-340 x-only pubkey is the single storage and URL identity<br/>did is did:nostr:hex. npub bech32 is display or symlink form only. privHex NEVER leaves agent-identity.js (agent-identity.js:160-161, return shape :173-180)."
    note for UrnKindSpec "21 kinds at uris.js:88-129 — pod envelope credential mandate receipt activity event decision mcp memory skill adr prd ddd thing dataset bead knowledge agent meta chain<br/>decision IS-A prov:Activity (legacy ADR-048) and mirrors activity plumbing. bead is content-addressed to match urn:visionclaw:bead so BC20 can cross it (audit 2026-06-09 A3).<br/>knowledge (ADR-2085) is scoped and content-addressed (uris.js:115). chain (ADR-2098) is unscoped and its local part must be the full 64-hex chain id (uris.js:128)."
```

**Tension (capability scope vs authority):** the trust classes are validated on registration (`agentbox/management-api/lib/capability-scope.js:113-114`) and reported (`../project/agentbox/management-api/lib/execution-coverage.js:59`), but neither the authority gate nor the mandate code reads them; a granted mandate or an approved action is not narrowed by a capability's trust class at this revision. The dotted edge records that the two concepts sit side by side, not that one constrains the other.

## AB-11.2 loadOrMint — private-key precedence and 0600 persistence

```mermaid
sequenceDiagram
    autonumber
    participant CALLER as caller<br/>agentbox/management-api/routes/sessions-boundary.js:215
    participant AI as loadOrMint<br/>agentbox/management-api/lib/agent-identity.js:128
    participant ENV as process.env
    participant FS as profile key file<br/>profileKeyPath opts
    participant NT as nostr-tools<br/>getNostrTools

    CALLER->>AI: loadOrMint({keyPath, profile, identityDir})
    rect rgb(235,245,255)
    Note over AI,ENV: PRECEDENCE 1 — stable-identity injection
    AI->>ENV: AGENTBOX_AGENT_PRIVKEY_HEX via the role-secret loader<br/>(agent-identity.js:134-139 — NAME_FILE, then the secrets dir,<br/>bare env only while role_isolation is off)
    ENV-->>AI: value (trimmed, lowercased)
    alt HEX64.test(envHex)
        AI->>AI: privHex = envHex
    else not 64-hex or unset
        rect rgb(240,255,240)
        Note over AI,FS: PRECEDENCE 2 — persisted profile key
        AI->>FS: fs.readFileSync(keyPath, utf8).trim().toLowerCase()
        alt HEX64.test(stored)
            FS-->>AI: privHex = stored
        else read throws (no key yet)
            FS-->>AI: catch — fall through to mint
            rect rgb(255,248,235)
            Note over AI,NT: PRECEDENCE 3 — fresh mint
            AI->>NT: generateSecretKey()
            NT-->>AI: Uint8Array -> Buffer.toString('hex')
            AI->>AI: minted = true
            end
        end
        end
    end
    end
    AI->>AI: xOnly = deriveXonly(privHex)
    alt xOnly falsy or not HEX64
        AI-->>CALLER: return null
        Note over AI,CALLER: the CLI exits non-zero and the entrypoint aborts boot (entrypoint-unified.sh:1431-1433), no placeholder identity survives. see AB-11.3
    else derived
        critical persist so the DID survives a restart
            AI->>FS: mkdirSync(dirname, recursive) then writeFileSync(privHex, mode 0o600) then chmodSync 0o600 (agent-identity.js:164-166)
            FS-->>AI: persisted = true
        option write throws
            FS-->>AI: catch — persisted = false, NON-FATAL
            Note over AI,FS: DIVERGENCE SECURITY-profiles custody: key persistence failure yields a valid but unstable identity — the DID changes on next boot
        end
        AI-->>CALLER: {did, pubkey, multikey, keyPath, minted, persisted}
    end
    Note over AI,FS: INVARIANT ADR-2011 — privHex is never returned, logged or printed. Only did / x-only pubkey / multikey are returned (agent-identity.js:173-180).
```

## AB-11.3 agent-identity CLI mint — ADR-2044 fail-CLOSED entrypoint export contract

```mermaid
sequenceDiagram
    autonumber
    participant EP as entrypoint<br/>agentbox/config/entrypoint-unified.sh
    participant CLI as agent-identity.js main<br/>agentbox/management-api/lib/agent-identity.js:298
    participant LM as loadOrMint<br/>agentbox/management-api/lib/agent-identity.js:128
    participant SHELL as supervised programs and tmux windows

    EP->>CLI: node agent-identity.js mint
    alt argv[2] not 'mint'
        CLI-->>EP: stderr "agent-identity: unknown command '<cmd>' (expected mint)" then exit 1<br/>agent-identity.js:300-303
    else mint
        CLI->>LM: loadOrMint() agent-identity.js:304
        alt loadOrMint returned null
            LM-->>CLI: null
            CLI-->>EP: stderr FATAL "could not derive a did:nostr. Refusing to proceed with a<br/>placeholder identity (INGRESS-identity.md Invariant 5)" then exit 1, NO export lines<br/>agent-identity.js:305-311
        else id.persisted is false — RESOLVED ADR-2044
            LM-->>CLI: {did, pubkey, multikey, persisted false, keyPath}
            CLI-->>EP: stderr FATAL — minted the did but could NOT persist the key at keyPath<br/>(0600). An unpersisted key produces a different did:nostr on every restart<br/>then exit 1, NO export lines — agent-identity.js:312-321
        else identity derived and persisted
            LM-->>CLI: {did, pubkey, multikey, persisted true, keyPath}
            CLI-->>EP: stdout export AGENTBOX_AGENT_DID / AGENTBOX_AGENT_PUBKEY / AGENTBOX_AGENT_DID_MULTIKEY<br/>agent-identity.js:322-326
            CLI-->>EP: stderr agent-identity: minted or loaded the did (persisted=true, keyfile=path)<br/>agent-identity.js:327-330
            EP->>EP: parse AGENTBOX_AGENT_DID with sed and require the exact expected three export lines, never eval (entrypoint-unified.sh:1435-1441)
            EP->>SHELL: export AGENTBOX_AGENT_DID, then derive and export AGENTBOX_AGENT_PUBKEY and AGENTBOX_AGENT_DID_MULTIKEY itself (entrypoint-unified.sh:1442-1450)
            CLI-->>EP: exit 0 agent-identity.js:331
        end
    end
    Note over EP,SHELL: RESOLVED ADR-2044 (2026-09-05, was DIVERGENCE) - the CLI's own fail-open<br/>path is GONE: a failed mint OR a mint that could not persist its key now exits<br/>non-zero with NO export lines, agent-identity.js:31-39. The entrypoint now treats that as<br/>FATAL too: no mint runtime, a failed mint, or output that is not exactly the three<br/>expected export lines aborts boot with exit 1 (entrypoint-unified.sh:1424-1441), and a configured<br/>DID that is not canonical is refused (entrypoint-unified.sh:1445-1448), so no<br/>did:nostr:local placeholder is exported. see AB-11.13
```

**Drift (INGRESS-identity vs entrypoint):** `docs/INGRESS-identity.md` still names a `did:nostr:local` placeholder fallback in `agent-identity.js:175` that lets a degraded boot produce a non-sovereign identity (`../project/agentbox/docs/INGRESS-identity.md:229-231`), and the `agent-identity.js` header says the entrypoint's `${AGENTBOX_AGENT_DID:-did:nostr:local}` fallback runs unconditionally (`agentbox/management-api/lib/agent-identity.js:41-46`), while the entrypoint aborts boot on a failed or inconsistent mint (`agentbox/config/entrypoint-unified.sh:1424-1441`) and treats `did:nostr:local` only as a trigger to mint (`agentbox/config/entrypoint-unified.sh:1424`). Line 175 of `agent-identity.js` is the `pubkey` field of the return object, not a fallback.

## AB-11.4 URN kind table — scope, content addressing and resolvable surface

```mermaid
flowchart TB
    K["uris.js:88 KINDS Object.freeze — 21 kinds"]
    K --> POD["pod / envelope / credential / mandate / receipt<br/>ownerScope=true scopeRequired=true contentAddressed=true<br/>surface: pods"]
    K --> ACT["activity / event / decision<br/>ownerScope=true scopeRequired=true contentAddressed=true<br/>surface: agent-events"]
    K --> BEAD["bead / knowledge<br/>ownerScope=true scopeRequired=true contentAddressed=true<br/>surfaces: beads / memory (uris.js:110,115)"]
    K --> DSET["dataset<br/>ownerScope=true scopeRequired=true contentAddressed=false<br/>surface: memory"]
    K --> OPT["memory / thing / agent<br/>ownerScope=true scopeRequired=FALSE contentAddressed=false<br/>surfaces: memory / things / agents"]
    K --> UNS["mcp / skill / adr / prd / ddd / meta<br/>ownerScope=false scopeRequired=false contentAddressed=false<br/>surfaces: things / skills / docs / meta"]
    K --> CHN["chain<br/>ownerScope=false contentAddressed=false<br/>localGrammar = 64 lowercase hex, never slugged<br/>surface: chains (uris.js:128)"]
    POD --> R["resolveCanonical -> base + /v1/uri/{urn}?surface={resolvableSurface}<br/>uris.js:273"]
    ACT --> R
    BEAD --> R
    DSET --> R
    OPT --> R
    UNS --> R
    CHN --> R
    K -.-> RE["URN_RE = ^urn:agentbox:([a-z]+):([^:]+(?::[^:]+)?)$<br/>PUBKEY_HEX_RE = ^[0-9a-f]{64}$<br/>DID_NOSTR_RE = ^did:nostr:([0-9a-f]{64})$"]
    R -.-> N1["INVARIANT agentbox/CLAUDE.md: every durable identifier is minted through uris.js mint. Ad-hoc format!() or template-literal URNs are prohibited."]
    OPT -.-> N2["scopeRequired=false is the ADR-048 optional-scope form: thing and memory may mint unscoped (urn:agentbox:thing:mcp-foo) OR owner-scoped.<br/>The WS6 elevation path MUST supply the owner pubkey so the thing proposal can cross to urn:visionclaw:kg:<pubkey> through BC20 — bc20-provenance-bridge.js drops an unscoped thing. see AB-17"]
BEAD -.-> N3["DIVERGENCE ADR-2025 PROTOCOL-registry URN-crossing row: JS supports<br/>agent/activity/thing/bead plus option-dependent memory elevation. The Rust side carries a<br/>narrower closed map. No versioned supported-kind agreement and no explicit unmapped outcome<br/>exists yet."]
```

## AB-11.5 uris.mint — branch tree and content addressing

```mermaid
sequenceDiagram
    autonumber
    participant C as caller (any surface)
    participant M as mint<br/>agentbox/management-api/lib/uris.js:181
    participant CA as _contentAddress<br/>agentbox/management-api/lib/uris.js:460
    participant SS as _stableStringify<br/>agentbox/management-api/lib/uris.js:471
    participant NP as _normalisePubkey<br/>agentbox/management-api/lib/uris.js:237

    C->>M: mint({kind, pubkey|npub, payload, localId})
    alt kind not in KINDS
        M-->>C: throw UnknownUriKind (lists every valid kind)
    end
    alt spec.contentAddressed
        alt payload === undefined
            M-->>C: throw MalformedUri "content-addressed kind requires payload"
        else
            M->>CA: _contentAddress(payload)
            CA->>SS: _stableStringify(payload) — recursive, Object.keys sorted
            SS-->>CA: deterministic JSON string
            CA->>CA: crypto.createHash('sha256').update(canon, 'utf8').digest('hex')
            CA-->>M: local = sha256-12-<first 12 hex>
        end
    else localId supplied and spec.localGrammar (chain)
        M->>M: lowercase the id, throw MalformedUri unless it matches the grammar, never slug it (uris.js:191-200)
    else localId supplied
        M->>M: local = _slug(localId) — [^A-Za-z0-9._-] to underscore, sliced to 96 chars (uris.js:479)
    else neither
        M-->>C: throw MalformedUri "kind requires localId"
    end
    alt spec.ownerScope
        alt no pubkey and no npub
            alt spec.scopeRequired === false
                M-->>C: urn:agentbox:<kind>:<local> — unscoped form
            else
                M-->>C: throw MalformedUri "kind requires pubkey scope"
            end
        else supplied
            M->>NP: _normalisePubkey(pubkey || npub)
            Note over NP: accepts 64-hex as-is / strips did:nostr: prefix / best-effort bech32 npub1 decode
            alt normalised
                NP-->>M: 64-char lowercase hex
                M-->>C: urn:agentbox:<kind>:<pubkeyhex>:<local>
            else unrecognised
                NP-->>M: null
                M-->>C: throw MalformedUri "bad pubkey: <supplied>"
            end
        end
    else not owner-scoped
        M-->>C: urn:agentbox:<kind>:<local>
    end
    Note over M,SS: DOC-DRIFT PROTOCOL-registry content-address row — the registry requires "same input bytes, twelve lowercase digest hex characters, explicit serialisation".<br/>_contentAddress hashes a JS stableStringify string as utf8, and its own comment at uris.js:460<br/>says "deterministic enough beats exactly RFC 8785 because we are producing a name, not a<br/>signature input". VisionClaw content_address hashes bytes. Byte-parity is asserted nowhere.
```

## AB-11.6 parse, isCanonical and resolveCanonical

```mermaid
sequenceDiagram
    autonumber
    participant C as caller
    participant P as parse<br/>agentbox/management-api/lib/uris.js:296
    participant IC as isCanonical<br/>agentbox/management-api/lib/uris.js:313
    participant RC as resolveCanonical<br/>agentbox/management-api/lib/uris.js:273

    C->>P: parse(uri)
    alt DID_NOSTR_RE matches
        P-->>C: {scheme did, method nostr, pubkey}
    else URN_RE matches but a localGrammar kind has a non-matching local
        P-->>C: null (uris.js:304)
    else URN_RE matches
        P->>P: rest.split(':')
        alt parts.length === 1
            P-->>C: {scheme urn, kind, pubkey null, local}
        else
            P-->>C: {scheme urn, kind, pubkey parts[0], local parts.slice(1).join(':')}
        end
    else neither
        P-->>C: null
    end
    C->>IC: isCanonical(uri)
    IC-->>C: DID_NOSTR_RE.test(uri), or URN_RE.test(uri) and the kind's localGrammar holds (uris.js:313-318)
    C->>RC: resolveCanonical(uri, {managementApiBase, podBase})
    alt uri is a did:nostr
        alt podBase missing
            RC-->>C: null
        else
            RC-->>C: <podBase>/.well-known/did.json
        end
    else uri is a urn with a known kind and a local that passes any localGrammar (uris.js:284-286)
        RC-->>C: <managementApiBase>/v1/uri/<encodeURIComponent(uri)>?surface=<spec.resolvableSurface>
        Note over RC: every agentbox URI routes through management-api so auth, content negotiation and CORS live in one place (uris.js:288-289 comment)
    else unknown kind or non-matching
        RC-->>C: null
    end
```

## AB-11.7 POST /v1/mandate — issue a revocable delegated grant

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator / caller
    participant RT as mandateRoutes<br/>agentbox/management-api/routes/mandate.js:285
    participant CS as createSignedMandate<br/>agentbox/management-api/routes/mandate.js:191
    participant CM as createMandate<br/>agentbox/management-api/lib/mandate.js:99
    participant U as uris.mint<br/>agentbox/management-api/lib/uris.js:181
    participant SM as signMandate<br/>agentbox/management-api/lib/mandate.js:163
    participant SG as _loadSigner<br/>agentbox/management-api/routes/mandate.js:97
    participant REG as registry.json<br/>agentbox/management-api/routes/mandate.js:52
    participant ACL as pod WAC .acl

OP->>RT: POST /v1/mandate {agent, container, modes,<br/>expires_at, optional issuer} (routes/mandate.js:310-325)
    RT->>RT: preHandler requireOperator — any other principal is refused 403 (routes/mandate.js:311)
    alt body.issuer present and not equal to the authenticated operator
        RT-->>OP: 400 {error issuer_mismatch} (routes/mandate.js:350-364)
    end
    RT->>CS: createSignedMandate({issuer = authenticated operator, ...}) (routes/mandate.js:366-376)
CS->>CM: createMandate({issuer, agent, container, modes,<br/>expiresAt}) (routes/mandate.js:196-202)
CM->>CM: normalisePubkey(issuer) then normalisePubkey(agent) —<br/>did:nostr:<hex> or bare 64-hex (lib/mandate.js:100-103)
    alt either identity unparseable
        CM-->>RT: throw MandateError "bad issuer|agent identity"
        RT-->>OP: 400 {error mandate, message} (routes/mandate.js:379-381)
    end
CM->>CM: normaliseContainer(container) then<br/>normaliseModes(modes) (lib/mandate.js:105-106)
Note over CM: ALLOWED_MODES = Read Write Append Control<br/>(lib/mandate.js:39). DEFAULT_MODES = Read Write Append<br/>(lib/mandate.js:40) — Control is never a default.
    alt expiresAt not null and (not integer or <= issuedAt)
CM-->>RT: throw MandateError "expiresAt must be a Unix-seconds<br/>integer after issuedAt, or null" (lib/mandate.js:109-111)
    end
    CM->>U: mint({kind mandate, pubkey issuerHex, payload record}) (lib/mandate.js:124)
Note over U: kind mandate is<br/>ownerScope+scopeRequired+contentAddressed — the URN is scoped to<br/>the ISSUER and content-addresses the record, issued_at included. see AB-11.4
    U-->>CM: urn:agentbox:mandate:<issuerHex>:sha256-12-<12hex>
    CM-->>CS: {urn, record}
    CS->>SG: _loadSigner(manifest, logger) (routes/mandate.js:206)
    alt signer available
        CS->>SM: signMandate(record, signer) (routes/mandate.js:209)
SM->>SM: build kind 30078 with tags d=<urn> p=<agentHex><br/>t=agent-mandate expiration=<expires_at> (lib/mandate.js:168-178)
Note over SM: MANDATE_EVENT_KIND = 30078 (lib/mandate.js:36) —<br/>NIP-33 parameterised-replaceable. The (pubkey, kind, d-tag)<br/>triple is the intended revocation mechanism. Reuses nostr-bridge<br/>AGENT_STATE kind, not a new primitive.
        SM-->>CS: signed event
    else no signer resolvable
        CS-->>CS: warn mandate.unsigned-mint, registry write proceeds unsigned (routes/mandate.js:214-219)
Note over CS,REG: routes/mandate.js:150-153 — the registry write is<br/>never blocked purely by a missing relay signer
    end
CS->>REG: reg[_registryKey(agent, container)] = entry then<br/>_saveRegistry (routes/mandate.js:221-228, :65)
    RT-->>OP: 201 {urn, record, acl_turtle, signed, signed_event} (routes/mandate.js:230, :377)
    OP->>ACL: PUT acl_turtle to <container>.acl — the caller does this, management-api does not
Note over ACL: lib/mandate.js:137 emits acl:Authorization with<br/>acl:agent <did:nostr:hex> acl:accessTo + acl:default <container><br/>acl:mode acl:Read, acl:Write …<br/>Mirrors the owner-ACL shape solid-pod-rs writes at provision<br/>time.
```

**Open (signed mandate distribution):** the signed kind-30078 event is returned to the caller in `signed_event` (`agentbox/management-api/routes/mandate.js:230`), and no code in agentbox at this revision publishes a mandate event to a relay: outside the two mandate modules, kind 30078 appears only in relay kind lists and the voice-intent route that consumes a mandate the caller supplies (`../project/agentbox/management-api/routes/voice-intent.js:108`). Whether operators publish it themselves cannot be seen from source.

**Tension (grant enforcement vs registry):** the pod enforces the `.acl` the caller PUTs, while revocation (AB-11.8) only rewrites the local registry and re-signs the record; nothing in agentbox removes or rewrites the `.acl`, so a revoked mandate's WAC grant stays in force at the pod until someone replaces it (`agentbox/management-api/routes/mandate.js:238-281`, `agentbox/management-api/lib/mandate.js:129-152`).

## AB-11.8 Mandate revoke and list

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator
    participant RV as POST /v1/mandate/revoke<br/>agentbox/management-api/routes/mandate.js:388
    participant RM as revokeMandate<br/>agentbox/management-api/routes/mandate.js:238
    participant REG as registry.json<br/>agentbox/management-api/routes/mandate.js:52
    participant RELAY as nostr relay (see AB-13)
    participant LS as GET /v1/mandate<br/>agentbox/management-api/routes/mandate.js:436

    OP->>RV: POST /v1/mandate/revoke {urn} or {agent, container}, operator-only preHandler (routes/mandate.js:389)
    alt neither urn nor (agent and container)
        RV-->>OP: 400 {error validation, message "provide urn, or both agent and container"} (routes/mandate.js:420)
    end
    RV->>RM: revokeMandate(args)
    RM->>REG: urn scan, or _registryKey(agent, container) lookup (routes/mandate.js:244-251, :76)
    alt no matching entry
        RM-->>RV: null
        RV-->>OP: 404 {error not-found, message "no matching mandate in the registry"} (routes/mandate.js:429)
    else found
        RM->>RM: re-sign the SAME d tag with record.revoked = true, when a signer loads (routes/mandate.js:254-263)
        Note over RM,RELAY: NIP-33 replaceable semantics — a kind 30078 with an identical (pubkey, kind, d=<urn>) triple would REPLACE the grant at a relay that holds it. There is no delete.
        RM-->>RELAY: nothing is sent — the revoking event is only returned in signed_event, unsigned when no signer loads (routes/mandate.js:264-269, :280)
        RM->>REG: write the revoked record and revoked_at, then _saveRegistry (routes/mandate.js:271-278)
        RM-->>OP: 200 result (routes/mandate.js:430)
    end
    OP->>LS: GET /v1/mandate
    Note over LS: OPERATOR-ONLY (routes/mandate.js:434 "the mandate registry enumerates every delegation") — the listing is an authority-disclosure surface, not public
    LS-->>OP: 200 {mandates, count} — every recorded record, revoked ones included, no activity filter (routes/mandate.js:453-457)
```

## AB-11.9 Mandate lifecycle

```mermaid
stateDiagram-v2
    [*] --> Requested
    Requested --> Minted : createMandate lib/mandate.js:99 mints urn:agentbox:mandate:issuerHex:sha256-12
    Minted --> SignedActive : signMandate lib/mandate.js:163 kind 30078 d=urn p=agentHex expiration
    Minted --> UnsignedRegistered : no signer resolvable — registry write still proceeds (routes/mandate.js:221-228)
    UnsignedRegistered --> UnsignedRegistered : ensureMandate reuses the active entry, signed or not (routes/mandate.js:171)
    SignedActive --> Expired : isMandateActive lib/mandate.js:191 now >= expires_at
    UnsignedRegistered --> Expired : isMandateActive lib/mandate.js:191
    SignedActive --> Revoked : revokeMandate re-signs the same d tag with revoked true (routes/mandate.js:254-263)
    UnsignedRegistered --> Revoked : revokeMandate marks the registry entry revoked (routes/mandate.js:271-278)
    SignedActive --> Overwritten : a later POST for the same agent and container mints a NEW urn and replaces the registry key
    UnsignedRegistered --> Overwritten : same — routes/mandate.js:221-228
    Expired --> [*]
    Revoked --> [*]
    Overwritten --> [*]
    note right of SignedActive
        isMandateActive checks ONLY revoked and expires_at.
        Signature authenticity is a SEPARATE concern — lib/mandate.js:191 doc
        requires verifying the signed event with nostr-tools before trusting
        the embedded record. recordFromSignedMandate (lib/mandate.js:209) is
        structural validation only and explicitly does NOT verify Schnorr.
    end note
    note right of UnsignedRegistered
        DIVERGENCE — an entry can sit in registry.json with no signed
        replaceable event behind it, and no code re-signs it later:
        ensureMandate keeps returning it while it is active.
        routes/mandate.js:150-153,171.
    end note
```

**Drift (unsigned re-mint):** the unsigned-mint warning tells the operator to "re-mint once the signer is restored" (`agentbox/management-api/routes/mandate.js:214-219`), but a re-mint through `POST /v1/mandate` content-addresses a record that carries a fresh `issued_at` (`agentbox/management-api/lib/mandate.js:107`, `agentbox/management-api/lib/mandate.js:113-124`), so it produces a new URN and `d` tag rather than signing the old one; the previous record is simply overwritten in the registry. The earlier drawing showed the unsigned grant being re-published under the same identity, which no code does.

## AB-11.10 Authority gate — signed request binds the operation

```mermaid
sequenceDiagram
    participant Caller
    participant Gate as authority.js:226 buildAuthorityGate
    participant Forum as Verified allowlisted consumer
    participant Owner as broker-bridge.js mutation owner
    participant Journal as governance-application-receipts.js:26 ApplicationReceiptStore
    Caller->>Gate: action class and concrete operation
    alt recoverable action
        Gate-->>Caller: allow under existing recoverable policy
    else escalation required
        Gate->>Gate: canonicalise operation and SHA256 digest
        Gate->>Forum: sign 31402 fields containing operation and digest
        Gate->>Gate: reject producer if signed content changed (authority.js:454-458)
        Forum-->>Gate: 31403 with exact request e reference, Schnorr re-verified by the gate (authority.js:478-481)
        Gate->>Gate: require optional case and panel agreement
        alt approval bound to this request
            Gate-->>Owner: released plus request ID, response ID, operation digest
            Owner->>Journal: durable immutable consumer-received claim
            alt fresh claim
                Owner->>Owner: send exact approved payload to upstream
                Owner->>Journal: applied only on writeback_committed acknowledgement
            else prior claim or unavailable storage
                Owner-->>Caller: refuse replay or require reconciliation
            end
        else mismatch, refusal or timeout
            Gate-->>Caller: deny
        end
    end
    Note over Gate: ADR-2087 — the gate derives a task-property triple from the action class and<br/>stamps it on its own 31402 as tp- tags and inside fields (authority.js:378, :438).<br/>INVARIANT: a caller may pass taskProperties to TIGHTEN it, nothing can loosen it (authority.js:52)
    Note over Gate,Caller: ADR-2087 — every deny path appends a hash-chained authority.deny record<br/>{agent_did, stage, reason, action_class, operation_sha256} through the injected<br/>journal (authority.js:294-316). Without a journal the gate denies identically and leaves<br/>no durable record, and a journal failure never converts a deny into an exception. see AB-14.11
    Note over Owner,Journal: Timeout or crash is unknown, never proof of application. Local receipt is unsigned and does not prove deployment.
```

## AB-11.11 Authority consumer — exact request matching and decided cache

```mermaid
flowchart TD
    Event["31403 from relay"] --> Verify["authority-consumer.js:265 handleInboundDecision<br/>signature verification and responder allowlist"]
    Verify --> Reference["governance-correlation.js:22 responseMatchesRequest<br/>one unambiguous e reference to signed request"]
    Reference --> Match{"Known request and optional case/panel agree?"}
    Match -->|yes| Resolve["Resolve only matching waiters<br/>cache verified response under request ID"]
    Match -->|no| Drop["No approval and no fallback by case or panel"]
    Resolve --> Cache["Bounded process-local decided cache<br/>early verified responses can satisfy later awaiter"]
    Cache --> Owner["Mutation owner separately persists received/outcome records"]
    Note["Separate policy guards remain<br/>process cache is not the durable mutation ledger"] -.-> Cache
```

## AB-11.12 Capability scope — effect and trust classification

```mermaid
classDiagram
    class CapabilityScope {
        <<agentbox/management-api/lib/capability-scope.js:61>>
        +register(effect)
        +createChild(id)
        +close()
    }
    class ServiceRegistry {
        <<agentbox/management-api/lib/capability-scope.js:320 export>>
    }
    class EffectType {
        <<frozen list capability-scope.js:28>>
        tool
        prompt
        listener
        timer
        health
        projection
    }
    class TrustClass {
        <<frozen list capability-scope.js:33>>
        pure
        secrets
        subprocess
        writes
        network
    }
    class CapabilityError {
        <<capability-scope.js>>
        +string code
    }
    class DuplicateCapabilityIdentity {
        <<capability-scope.js>>
    }
    CapabilityScope --> EffectType : every capability declares one of six effect types
    CapabilityScope --> TrustClass : and one of five trust classes
    CapabilityScope --> ServiceRegistry : resolves shared services
    CapabilityScope --> CapabilityError : throws on malformed or unknown declarations
    CapabilityError <|-- DuplicateCapabilityIdentity
    note for CapabilityScope "DEFAULT_DISPOSE_TIMEOUT_MS = 5000 (capability-scope.js:37) bounds each teardown. An effect whose dispose does not settle in time is reported in leaked, not forced (capability-scope.js:300-307)."
    note for TrustClass "Declared per effect, default pure, unknown values throw (capability-scope.js:113-114).<br/>secrets / subprocess / writes / network carry real blast radius. No mandate or authority<br/>decision reads this class at this revision — see the Tension under AB-11.1."
note for EffectType "DIVERGENCE GOVERNANCE-capabilities: this classification is declarative.<br/>Nothing forces a code-mode sub-call, MCP plugin tool, consultant action or background job<br/>through a scope — the acknowledged bypasses. see AB-14 and AB-15"
```

## AB-11.13 pod-signer — signing a pod write, sovereign identity by default

```mermaid
sequenceDiagram
    autonumber
    participant BOOT as adapter config for the pods slot<br/>agentbox/management-api/adapters/index.js:62
    participant PS as buildPodNip98<br/>agentbox/management-api/lib/pod-signer.js:70
    participant MF as agentbox.toml<br/>[integrations.solid_pod_rs]
    participant ENV as process.env
    participant NB as signing source<br/>loadSovereignSigner, loadSigner or identity port
    participant ADP as pods adapter _signedFetch<br/>agentbox/management-api/adapters/pods/_solid-http-base.js:78
    participant POD as solid-pod-rs

    BOOT->>BOOT: requireSigned = sign_requests === true (adapters/index.js:73-74)
    BOOT->>PS: buildPodNip98(manifest, {onError}) (adapters/index.js:75-84)
    PS->>MF: manifest.integrations.solid_pod_rs.sign_requests (pod-signer.js:71-73)
    alt sign_requests falsy
        PS-->>BOOT: return null without touching key material (pod-signer.js:73)
        Note over PS,ADP: INVARIANT pod-signer.js:33-35 — with sign_requests OFF the adapter goes out unsigned,<br/>byte-identical to the pre-signing baseline. Compare ADR-2020 byte-identical-when-off, see AB-15
    else role_isolation on, or sign_source = identity-port
        PS-->>BOOT: port originator, nostr-pod-bridge sign-request nip98 over the unix socket,<br/>the ONLY source, no key file read (pod-signer.js:76-77,132-136)
    else AGENTBOX_STACK or integ.sign_stack names a stack
        PS-->>BOOT: originator over nostr-bridge loadSigner(stack) (pod-signer.js:79,96-97)
    else no stack named (the default)
        PS-->>BOOT: originator over loadSovereignSigner, the bootstrap identity file (pod-signer.js:98-99)
        Note over PS,ENV: AGENTBOX_PROFILE no longer selects a stack — an ambient session hint must not<br/>divert pod writes away from the identity the pod trusts (pod-signer.js:21-26,79)
    end
    BOOT->>BOOT: config carries nip98 plus requireSigned, or requireSigned alone (adapters/index.js:85-88)
    ADP->>ADP: caller already set Authorization — sent as is, never re-signed (_solid-http-base.js:81-82)
    ADP->>PS: nip98(method, url, body) on every other pod request (_solid-http-base.js:95)
    PS->>NB: getSigner() — lazy, cached, one-shot loadFailed latch (pod-signer.js:104-122)
    alt load throws (file absent, malformed, secret does not derive the recorded pubkey)
        NB-->>PS: error
        PS->>BOOT: deps.onError(wrapped) — fired ONCE, names the source, never the key (pod-signer.js:110-119)
        PS-->>ADP: null header
        alt requireSigned (sign_requests ON)
            ADP--xADP: throw SigningUnavailable — no bytes reach the pod (_solid-http-base.js:103-106)
        else flag off
            ADP->>POD: request goes out UNSIGNED — the pre-signing baseline (_solid-http-base.js:107)
        end
    else signer available
        PS->>NB: buildNip98Header(signer, method, url, {body}) (pod-signer.js:124-128)
        NB-->>PS: Authorization: Nostr base64(kind-27235) — body sha256 in the payload tag
        PS-->>ADP: header
        ADP->>POD: request signed under the container's sovereign did:nostr (_solid-http-base.js:109)
        POD-->>ADP: 2xx when WAC admits the key. see AB-11.7 for mandate ACLs
    end
    Note over ADP: RESOLVED ADR-2064, closed by ADR-2078 (2026-10-02): a missing originator with requireSigned<br/>also throws, before any request (_solid-http-base.js:84-91). Unsigned is reachable ONLY with the flag off
    Note over PS,NB: nostr-bridge is vendored into lib/ at build time (flake buildPhaseExtra) — require('./nostr-bridge')<br/>first, falling back to '../../mcp/servers/nostr-bridge', which only resolves in a source checkout (pod-signer.js:85-89)
```

**Tension (signing identity vs mandate grantee):** the default signer is the container's sovereign identity minted by `nostr-pod-bridge bootstrap` (`agentbox/management-api/lib/agent-identity.js:186-192`, `agentbox/management-api/lib/agent-identity.js:232`), not the per-profile key `loadOrMint` writes (AB-11.2). A pod write therefore carries the container's DID unless a stack is named, so the per-session mandate grantee (`agentbox/management-api/routes/sessions-boundary.js:297`) is not the key the pods adapter signs with by default, and the adapter's writes succeed or fail on the ACL the bootstrap wrote for its own identity (`agentbox/management-api/lib/pod-signer.js:14-20`) rather than on a mandate. The earlier drawing showed the agent's own profile DID and an abort when no stack resolved; neither holds at this revision.

**Open (caller-supplied Authorization):** a request that already carries an `Authorization` header bypasses the originator entirely, in both modes (`agentbox/management-api/adapters/pods/_solid-http-base.js:73-74`, `agentbox/management-api/adapters/pods/_solid-http-base.js:81-82`). Which callers pass one is not traced here.

## AB-11.14 agent-event-auth — proving source_urn instead of trusting it

```mermaid
sequenceDiagram
    autonumber
    participant CALLER as any caller
    participant RT as POST /v1/agent-events/emit<br/>agentbox/management-api/routes/agent-events.js
    participant AEA as verifyAgentEventRequest<br/>agentbox/management-api/lib/agent-event-auth.js:135
    participant ENV as AGENTBOX_AGENT_EVENT_AUTH
    participant NB as NostrBridge.verifyNip98<br/>agentbox/mcp/servers/nostr-bridge.js
    participant PVP as proxyVerifiedPubkey<br/>agent-event-auth.js:116
    participant RSU as reconcileSourceUrn<br/>agentbox/management-api/lib/agent-event-auth.js:204

    CALLER->>RT: POST /v1/agent-events/emit {source_urn, ...}
    RT->>AEA: verifyAgentEventRequest(request, deps)
    AEA->>ENV: resolvePolicy(env) (agent-event-auth.js:73-74)
    alt request.auth.mode is task-token (already verified by middleware/auth.js, emit and batch only)
        AEA-->>RT: {ok true, did null, pubkey null, taskId} under EVERY policy (agent-event-auth.js:143-145)
        Note over AEA,RT: a task token proves a task, not a Nostr identity — reconcileTaskScope then refuses any<br/>other taskId and any asserted source_urn or pubkey (agent-event-auth.js:224-230, routes/agent-events.js:385-389)
    else policy 'off' (explicit opt-in only)
        AEA-->>RT: {ok true, did null, pubkey null} agent-event-auth.js:147
Note over AEA,RT: RESOLVED ADR-2044 (was DIVERGENCE) — DEFAULT_POLICY flipped from off to<br/>nip98 (agent-event-auth.js:66), off is now an explicit dev-only opt-in via the env<br/>var, not the shipped default. The agentbox.toml setting agent_event_auth = nip98<br/>already matched this default, so no manifest-driven deployment behaviour changed<br/>— only a boot that never set the env var now gets the hardened behaviour (agent-event-auth.js:56-65)
    else policy neither off nor nip98
        AEA-->>RT: {ok false, status 500, error "unknown AGENTBOX_AGENT_EVENT_AUTH policy"} agent-event-auth.js:148-149
    else policy 'nip98' (default, ADR-2042/2044)
        AEA->>AEA: authHeaderOf(request) — headers.authorization or headers.Authorization<br/>agent-event-auth.js:152-153
        alt Authorization starts with 'Nostr ' — path 1, direct signature
            AEA->>AEA: pathOnly = request.url.split('?')[0] agent-event-auth.js:173
            Note over AEA,NB: the originator strips the query string from the signed u tag, so the comparison is path-only — verifyNip98 accepts urlTag.endsWith(url). see AB-10.4
            AEA->>NB: verifyNip98(authHeader, 'POST', pathOnly) agent-event-auth.js:177
            alt verify throws
                NB-->>AEA: exception
                AEA-->>RT: {ok false, status 401, error "NIP-98 verification failed: <msg>"} agent-event-auth.js:178-180
            else result.valid false
                NB-->>AEA: {valid false, error}
                AEA-->>RT: {ok false, status 401, error} agent-event-auth.js:181-183
            else valid
                NB-->>AEA: {valid true, pubkey}
                AEA-->>RT: {ok true, did "did:nostr:<pubkey>", pubkey} agent-event-auth.js:184
            end
        else no Nostr-prefixed header — path 2, ADR-2042 proxy-injected identity
            AEA->>PVP: proxyVerifiedPubkey(request, env) — null unless peerIsProxy(request, env), then X-Agentbox-Pubkey,<br/>must be exactly 64 lowercase hex or is rejected (agent-event-auth.js:116-122,192)
            alt header present and well-formed
                PVP-->>AEA: pubkey
                AEA-->>RT: {ok true, did "did:nostr:<pubkey>", pubkey} agent-event-auth.js:193-194
                Note over AEA,PVP: this path trusts the SOLE identity ingress at port 9096 (nip98-proxy) to have<br/>already verified the caller and stripped/re-injected the header, see AB-10.3.<br/>INVARIANT: the header counts only from a loopback TCP peer, peerIsProxy accepts 127.0.0.1, ::1,<br/>::ffff:127.0.0.1 or AGENTBOX_PROXY_PEERS and fails closed with no socket (agent-event-auth.js:98-105)<br/>The door itself refuses a validly signed key that is off a non-empty allowlist, and refuses every key while its boot config file is absent or unreadable, ADR-2210 (proxy.mjs:183-185). See AB-10.2
            else header absent or malformed
                PVP-->>AEA: null
                AEA-->>RT: {ok false, status 401, error "NIP-98 Authorization header required"} agent-event-auth.js:197
            end
        end
    end
    RT->>RSU: reconcileSourceUrn(claimed source_urn, verifiedDid)
    alt verifiedDid null (policy off)
        RSU-->>RT: {ok true} — no reconciliation performed
    else claimed differs from verifiedDid
        RSU-->>RT: {ok false, status 403, error "source_urn '<claimed>' does not match authenticated identity '<verified>'"}
        RT-->>CALLER: 403
    else matches or unset
        RSU-->>RT: {ok true}
        RT-->>CALLER: 200 {success, event_id, broadcast_count} — source_urn is provable, derived from the SIGNATURE (routes/agent-events.js:445-449). see AB-17
    end
```

**Invariant:** `proxyVerifiedPubkey(request, env)` returns null unless `peerIsProxy` holds, so a cross-container caller holding `MANAGEMENT_API_KEY` that reaches the `0.0.0.0` bind (`agentbox/management-api/server.js:50`) cannot assert a `did:nostr` through the header; a request with no socket information is refused (`agentbox/management-api/lib/agent-event-auth.js:98-105`, `agentbox/management-api/lib/agent-event-auth.js:117`). The function is exported and `action-plane.js` `resolveAgentDid` shares it (`agentbox/management-api/lib/agent-event-auth.js:238`, `../project/agentbox/management-api/lib/action-plane.js:229`).

**Debt:** a process inside the container reaches management-api over loopback and so passes `peerIsProxy`; the path-2 identity is therefore as strong as the same-UID boundary (TODO-unified X-1), not as strong as the signature path 1 verifies (`agentbox/management-api/lib/agent-event-auth.js:37-39`).

## AB-11.15 URI resolution surface — /v1/uri and .well-known

```mermaid
sequenceDiagram
    autonumber
    participant C as client
    participant UR as uri-resolver<br/>agentbox/management-api/routes/uri-resolver.js
    participant K as uris.parse + KINDS<br/>agentbox/management-api/lib/uris.js:296,88
    participant POD as pod base (solid-pod-rs)
    participant AE as /v1/agent-events
    participant WK as well-known x402<br/>agentbox/management-api/routes/well-known.js:64

    C->>UR: GET /v1/uri/<urn>?surface=<s>
    UR->>K: uris.isCanonical(urn) then uris.parse(urn)
    alt urn not canonical form
        UR-->>C: 400 {error malformed-uri, message, hint} (uri-resolver.js:54-58)
    else urn is did:nostr and linked_data.did_documents is off
        UR-->>C: 404 {error not-resolvable, message, urn} (uri-resolver.js:68-72)
    else urn is did:nostr and did_documents enabled
        UR-->>C: 307 Location <podBase>/.well-known/did.json (uri-resolver.js:75)
        C->>POD: follow redirect — the DID document lives on the POD, not on management-api
    else kind not in KINDS
        UR-->>C: 404 {error unknown-kind, kind, urn} (uri-resolver.js:83)
    else pod, envelope, credential, mandate or receipt with a pubkey
        UR-->>C: 307 Location <podBase>/agents/<pubkey>/<kind>/<local> (uri-resolver.js:91-100)
    else one of those five with NO pubkey
        UR-->>C: 404 {error not-resolvable, reason "kind requires owner scope", urn} (uri-resolver.js:102)
    else activity or event
        UR-->>C: 307 Location /v1/agent-events?id=<urn> (uri-resolver.js:106-108)
        C->>AE: follow redirect
    else mcp, thing, memory, dataset, skill, adr, prd, ddd, meta, bead or chain
        UR-->>C: 307 to the kind's own management-api or docs route (uri-resolver.js:111-153)
    else decision, knowledge or agent — in KINDS but with no case
        UR-->>C: 404 {error not-resolvable, reason "kind has no resolver mapping"} (uri-resolver.js:155-162)
    end
Note over UR,C: contract at uri-resolver.js:12-18 — 200 or 307 means resolvable, 404 means<br/>unknown name. RESOLVED ADR-2049: the 410 Gone state once documented here is WITHDRAWN —<br/>there is no tombstone store and no reply.code(410) anywhere in this handler<br/>(uri-resolver.js:20-25). Resolvability is BEST-EFFORT (agentbox/CLAUDE.md) — a valid URN<br/>is a name first and a locator second.
    C->>WK: GET /.well-known/x402.json
    alt manifest.payments.broadcast.well_known !== true
        WK-->>C: 404 {error not-found, message "x402 well-known manifest is not enabled on this agentbox"}
    else enabled
        WK-->>C: 200 {x402Version 1, description, operator "did:nostr:"+AGENTBOX_PUBKEY, generatedAt, accepts, routes} Cache-Control public max-age=3600
Note over WK: cached once at BOOT in a closure — generatedAt is plugin-registration time, not<br/>per-request. No auth: public discovery per the x402 spec, and the auth-skip is hand-added to<br/>the server.js onRequest hook (well-known.js:16-19) rather than being declarative. see AB-15
    end
```

**Tension (advertised vs resolvable surface):** `resolveCanonical` hands out `/v1/uri/<urn>?surface=agent-events` for `decision`, `?surface=memory` for `knowledge` and `?surface=agents` for `agent` (`agentbox/management-api/lib/uris.js:98`, `agentbox/management-api/lib/uris.js:115-116`, `agentbox/management-api/lib/uris.js:290-292`), but the resolver has no case for any of the three and answers 404 (`agentbox/management-api/routes/uri-resolver.js:155-162`). That is inside the best-effort contract (`agentbox/management-api/routes/uri-resolver.js:12-18`), but the minted locator for those kinds never resolves.

## AB-11.16 Key custody at boot — what exists versus what ADR-2027 proposes

```mermaid
sequenceDiagram
    autonumber
    participant BOOT as entrypoint boot
    participant AI as agent-identity loadOrMint<br/>agentbox/management-api/lib/agent-identity.js:128
    participant KF as profile key file 0600
    participant BR as nostr-pod-bridge<br/>AGENTBOX_BRIDGE_SK_FILE default /run/secrets/nostr.key
    participant PX as nip98-proxy break-glass bearer<br/>config/nip98-proxy/proxy.mjs (see AB-10.3)
    participant ADR as ADR-2027 custody register<br/>agentbox/docs/SECURITY-profiles.md

    rect rgb(240,255,240)
    Note over BOOT,KF: IMPLEMENTED — what the code actually does
    BOOT->>AI: mint or load the per-profile agent key<br/>ADR-2044 (2026-09-05): the CLI now exits non-zero on mint or persist failure<br/>and the entrypoint aborts boot (entrypoint-unified.sh:1424-1441) instead of tolerating did:nostr:local — see AB-11.3
    AI->>KF: writeFileSync mode 0o600 then chmodSync 0o600 (agent-identity.js:164-166)
    KF-->>AI: readable only by this uid
    BOOT->>BR: load bridge identity from AGENTBOX_BRIDGE_SK_FILE, legacy environment fallback remains
    BOOT->>PX: RESOLVED ADR-2027 (2026-09-05, partial) — break-glass bearer now checks<br/>breakGlassNotExpired() and breakGlassScopeAllows() before granting, and every<br/>use/refusal is audited by token fingerprint (proxy.mjs:549-588, both bounds<br/>default-OFF and opt-in) — see AB-10.3
    end
    rect rgb(255,240,240)
    Note over ADR,PX: STILL PROPOSED AND NOT ACTIVE — the ADR-2027 requirements below have no code behind them
    ADR-->>PX: restart-invalidation and multi-instance policy for NIP98_PROXY_SESSION_SECRET — today it still defaults to per-boot crypto.randomBytes unless the role-secret loader pins one (proxy.mjs:166-167)
    ADR-->>BR: per-consumer key split — the 31403 governance decisions are signed by the operator's NIP-07 signer, while visionclaw-server signs 31402 under its own key (Q15, 2026-10-03, relay allowlist entry agentbox.toml:160, the beema key, and legacy ADR-040 D3)
    ADR-->>AI: rotation cadence, revocation procedure, named custodian, maximum response window — every row is UNCONFIRMED
    end
Note over ADR: DIVERGENCE SECURITY-profiles provisional custody register 2026-09-04 — seven<br/>credential roles are identified as ROLES TO ASSIGN, not accepted custodians. "No cadence is<br/>invented here." No dated failure/recovery receipt exists for any row. Since 2026-10-03 the same<br/>doc also carries a generated prompt-egress register (46 routes at this revision, devuser-class<br/>credentials under Q8) - it catalogues egress routes, it does not settle custody<br/>
Note over BOOT,KF: DIVERGENCE — a 0600 file is a same-uid boundary only. With the shipped<br/>[security].role_isolation = false (agentbox.toml:2615) every agentbox process runs as devuser,<br/>so co-resident code can read the agent key and the bridge key alike. Role isolation is the<br/>staged remedy (SECURITY-profiles, Role isolation 2026-10-03). see AB-16 and AB-36
```
