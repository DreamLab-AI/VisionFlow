---
id: PUB-01
title: stratum-node-core, identity, signed requests and the claim body
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/design/ADR.md]
adrs: [D02, D10, D14]
sources:
  - ../stratum/crates/stratum-node-core/src/lib.rs
  - ../stratum/crates/stratum-node-core/src/did.rs
  - ../stratum/crates/stratum-node-core/src/id.rs
  - ../stratum/crates/stratum-node-core/src/event.rs
  - ../stratum/crates/stratum-node-core/src/secret.rs
  - ../stratum/crates/stratum-node-core/src/schnorr.rs
  - ../stratum/crates/stratum-node-core/src/request.rs
  - ../stratum/crates/stratum-node-core/src/claim.rs
  - ../stratum/crates/stratum-node-core/src/pod_path.rs
  - ../stratum/crates/stratum-node-core/src/admission.rs
  - ../stratum/crates/stratum-node-core/src/members.rs
  - ../stratum/crates/stratum-node-core/src/profile.rs
  - ../stratum/crates/stratum-node-core/src/error_code.rs
  - ../stratum/crates/stratum-pod-proxy/src/respond.rs
  - ../stratum/crates/stratum-runner/src/refusal.rs
  - ../stratum/crates/stratum-node-sdk/src/client.rs
  - ../stratum/crates/stratum-node-core/Cargo.toml
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-controller/src/api/error.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/02-identity-and-signed-requests.md` (ND-02)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-node-core` is the zero-I/O vocabulary every other Stratum crate speaks: the `did:nostr` principal, the typed identifiers, NIP-01 events, the signed-request profile (a stricter NIP-98) and the bootstrap claim body. The controller verifies with it and the CLI signs with it, so both sides agree byte for byte (`crates/stratum-node-core/src/lib.rs:6`). It is published to crates.io, and the contract fixes its scope as "no I/O, no clock" (`docs/expectations/step-1.md:19`): time, the expected method and URL, the body bytes, the policy and even BIP-340 auxiliary randomness are parameters (`crates/stratum-node-core/src/lib.rs:68`).

Step 2 adds three things here: verification in two halves, so a proxy can look up a request's claimed author before it spends a signature check and can verify a request whose body it never sees (`crates/stratum-node-core/src/lib.rs:25`, `crates/stratum-node-core/src/lib.rs:27`); `PodPath`, the gate's path rules as a type (`crates/stratum-node-core/src/lib.rs:31`); and the admission notice, claim and member states (`crates/stratum-node-core/src/lib.rs:35`).

Step 3a adds the member-administration vocabulary on the same terms: two more member states with one predicate each for capacity, provisioning and the gate's directory, and a tolerant reading of a directory entry for the gate (`crates/stratum-node-core/src/lib.rs:35`); the request and response bodies of the administrator's suspend, resume, archive, remove and member-view routes (`crates/stratum-node-core/src/lib.rs:42`); the public profile document, its fixed path, the gate's byte-exact matcher and the card and ACL a client writes (`crates/stratum-node-core/src/lib.rs:62`); and one definition of the error codes that Steps 3a and 3b add (`crates/stratum-node-core/src/lib.rs:48`). The ACL test that the gate, signer, proxy and manifest validation share is now one function here (`crates/stratum-node-core/src/pod_path.rs:214`).

Read this topic to know what the verifier checks and in what order, what a caller still has to do for itself (replay protection, the full claim procedure), how signing refuses to proceed if the curve library ever stops using the caller's randomness, and which contract rules live here as opposed to in the controller, and what the new member types promise.

Its dependencies are `k256` (BIP-340), `sha2`, `bech32`, `base64`, `serde`/`serde_json`, `hex`, `thiserror` and `zeroize` (`crates/stratum-node-core/Cargo.toml:25`). No curve arithmetic is written here: `schnorr.rs` is a thin adapter over `k256::schnorr` (`crates/stratum-node-core/src/schnorr.rs:3`).

Not covered: how the store applies the member transitions and how the controller and gate act on them (NODE-01, NODE-03, NODE-04, FLOW-04); where the client sends these bodies (PUB-03); where the controller rebuilds the trusted URL from `Host`, records event IDs, and checks `node` and `operation_id` in mutating bodies (NODE-03, FLOW-01). Those rules are in the contract's profile (`docs/expectations/step-1.md:33`) but are enforced by the caller, not by this crate.

## For the business

Every action an administrator takes on a node is a request signed with their Nostr key. This library is the piece that decides whether a signature is genuine, whether it was made for this exact request, and whether it is fresh. Because it is published, anyone can check how a Stratum node authenticates its owner, and any client (the official CLI, a browser extension, a third-party tool) can produce requests the node will accept.

It also defines the one document a new owner signs to claim a node. The bytes the node hands out are the bytes that are signed and the bytes that come back; nothing is re-encoded in between, so there is no room for a client and server to disagree about what was agreed.

The library does not, by itself, stop a captured request being sent twice within a minute. The node has to remember every request it has accepted. That split is deliberate, and it is why the node keeps a durable replay table.

The same library defines what an administrator's request to suspend, resume, archive or remove a member looks like, and what the node answers, so the command-line tool and the node cannot disagree about it. It also defines the one public page each member has, the profile card: where it lives, exactly what it says, and the single address the gate will serve without a signature. A member who is suspended stays visible through that card and nothing else.

## PUB-01.1 The public types and how they relate

```mermaid
classDiagram
    class DidNostr {
        +from_bytes() did.rs:47
        +from_hex() did.rs:64
        +from_npub() did.rs:79
        32-byte x-only key, on the curve
    }
    class NostrSecretKey {
        +public()
        +sign_event()
        +sign_request()
        +sign_request_with_nonce()
        secret.rs:52
        no Clone, no Serialize, redacted Debug
    }
    class UnsignedEvent {
        +new() event.rs:47
        +with_tag() event.rs:65
    }
    class SignedEvent {
        +from_json() event.rs:198
        +author() event.rs:220
        id and signature verified on parse
    }
    class ExpectedRequest {
        +method
        +url
        +body
        request.rs:36
    }
    class RequestPolicy {
        +with_max_clock_skew() request.rs:115
        +with_max_token_bytes() request.rs:128
    }
    class VerifiedRequest {
        +signer() request.rs:161
        +event_id() request.rs:166
        +payload() request.rs:177
    }
    class ClaimBody {
        +new() claim.rs:133
        +parse() claim.rs:157
        +check() claim.rs:198
        +sha256() claim.rs:231
        exact bytes kept, no serde
    }
    NostrSecretKey --> UnsignedEvent : signs
    NostrSecretKey --> SignedEvent : produces
    NostrSecretKey --> DidNostr : public principal
    SignedEvent --> DidNostr : author
    VerifiedRequest --> DidNostr : signer
    ClaimBody --> DidNostr : node and claimant
```

**What it shows.** The crate's public surface (`crates/stratum-node-core/src/lib.rs:124`): one principal type, one secret-key type that can only sign, events in an unsigned and a verified form, the request-verification trio, and the claim body.

**Why it is this way.** The contract asks the published crates to keep invariant-carrying fields private behind validated constructors with matching `Deserialize` and to expose no dependency-specific crypto type (`docs/expectations/step-1.md:59`). `DidNostr` can only be built from a valid curve point (`crates/stratum-node-core/src/did.rs:48`), and a `SignedEvent` can only be obtained by parsing JSON that verifies (`crates/stratum-node-core/src/event.rs:198`), so holding either is proof of validity.

**Invariant:** the secret key cannot be cloned, serialised or displayed, and its `Debug` shows only the public principal (`crates/stratum-node-core/src/secret.rs:21`, `crates/stratum-node-core/src/secret.rs:276`, re-exported at `crates/stratum-node-core/src/lib.rs:173`), which is what E1.12's "secret bytes never appear in Debug output" rests on for the operator's key.

**Open (ADR D14 vs core):** ADR D14 says to record a `key_suite` on every principal so a later signature migration can run two suites side by side (`docs/design/ADR.md:48`); `DidNostr` is a bare 32-byte x-only key with no suite field (`crates/stratum-node-core/src/did.rs:38`). Is the suite meant to live in the store beside each DID rather than in this type?

## PUB-01.2 The signed-request verifier, check by check

```mermaid
flowchart TB
    IN["Authorization header, expected request,<br/>now, policy<br/>request.rs:241"]
    SZ{"header longer than<br/>max_token_bytes?<br/>request.rs:564"}
    SC{"scheme Nostr,<br/>case-insensitive?<br/>request.rs:573"}
    B64["standard padded base64 decode<br/>request.rs:576"]
    EV["structural parse, then<br/>id recomputed, BIP-340 verified<br/>request.rs:450, request.rs:541"]
    K{"kind 27235?<br/>request.rs:542"}
    TG["collect u, method, payload,<br/>duplicate or extra value refused<br/>request.rs:545"]
    UM{"u equals expected url and<br/>method equals expected method,<br/>byte for byte<br/>request.rs:548"}
    PL{"body present?<br/>request.rs:485"}
    PY["payload tag required,<br/>64 lowercase hex, equals SHA-256 of body<br/>request.rs:489"]
    PN["payload tag refused<br/>request.rs:495"]
    TM{"created_at within skew<br/>of now, inclusive<br/>request.rs:597"}
    OK["VerifiedRequest:<br/>signer, event id, created_at, payload<br/>request.rs:499"]
    ERR["VerifyRequestError, first failed check<br/>request.rs:653"]
    IN --> SZ
    SZ -- "yes" --> ERR
    SZ -- "no" --> SC
    SC -- "no" --> ERR
    SC -- "yes" --> B64 --> EV --> K
    K -- "no" --> ERR
    K -- "yes" --> TG --> UM
    UM -- "no" --> ERR
    UM -- "yes" --> PL
    PL -- "yes" --> PY --> TM
    PL -- "no" --> PN --> TM
    TM -- "no" --> ERR
    TM -- "yes" --> OK
```

**What it shows.** `verify_request` refuses at the first failed check, cheapest first: a length bound on the unauthenticated header, the scheme, base64, then full event verification, kind, the three profile tags, URL and method, the body digest, and finally freshness.

**Why it is this way.** The profile is the contract's (`docs/expectations/step-1.md:33`), and it is deliberately stricter than NIP-98: duplicates of `u`, `method` or `payload` are refused rather than first-wins (`crates/stratum-node-core/src/request.rs:636`). The `payload` rule was changed from "exactly one" to "mandatory with a body, refused without" because a body-less request has nothing to hash (`docs/expectations/step-1.md:93`). No error variant carries request text, so every refusal is safe to log (`crates/stratum-node-core/src/request.rs:650`).

**Invariant:** the URL the verifier compares against is the caller's, never one copied from the token (`crates/stratum-node-core/src/request.rs:20`); a server that passed the token's own `u` back in would defeat the URL binding, and nothing in this crate can detect that.

**Invariant:** a verified request is not single-use: the same header verifies again until it leaves the time window, and durable replay protection keyed by `event_id` belongs to the caller (`crates/stratum-node-core/src/request.rs:210`, `crates/stratum-node-core/src/lib.rs:79`).

## PUB-01.3 The clock-skew window can narrow but never widen

```mermaid
flowchart TB
    NEW["RequestPolicy new,<br/>skew 60 s, token cap 64 KiB<br/>request.rs:95"]
    SET["with_max_clock_skew(skew)<br/>request.rs:115"]
    CMP{"skew longer than 60 s,<br/>compared in nanoseconds?<br/>request.rs:116"}
    REF["ClockSkewTooWide,<br/>caller keeps the old policy<br/>request.rs:117"]
    NAR["policy with narrower window<br/>request.rs:122"]
    TOK["with_max_token_bytes, no upper bound<br/>request.rs:128"]
    NEW --> SET --> CMP
    CMP -- "yes" --> REF
    CMP -- "no" --> NAR
    NEW --> TOK
```

**What it shows.** The only knob on freshness can tighten the ±60 s window and refuses anything wider, down to 60.5 s.

**Why it is this way.** A contract change: "Clock-skew window can be tightened by policy but never widened past 60 s", because a setter that widens it contradicts the profile (`docs/expectations/step-1.md:97`). The comparison is exact on nanoseconds; within the limit, sub-second precision is ignored at verify time because `created_at` is whole seconds (`crates/stratum-node-core/src/request.rs:106`).

**Invariant:** every `RequestPolicy` enforces at least the profile's freshness; the field is private and its only setter checks the bound (`crates/stratum-node-core/src/request.rs:80`, `crates/stratum-node-core/src/request.rs:116`).

**Open:** the header-size cap has no upper bound on its setter (`crates/stratum-node-core/src/request.rs:128`), so a caller can widen the work spent on unauthenticated input without limit. The default is 64 KiB (`crates/stratum-node-core/src/request.rs:92`); is a ceiling intended, as for the skew?

## PUB-01.4 Parsing an event: what "verified" means

```mermaid
flowchart TB
    J["event JSON bytes<br/>event.rs:198"]
    OBJ["a single JSON object only,<br/>unknown fields refused, trailing data refused<br/>event.rs:316"]
    ID["id 64 lowercase hex<br/>event.rs:326"]
    PK["pubkey is a valid x-only key<br/>event.rs:327"]
    SG["sig 128 lowercase hex<br/>event.rs:329"]
    ET["no empty tag<br/>event.rs:330"]
    TX["no control character NIP-01 writes raw<br/>event.rs:333"]
    RC["recompute SHA-256 of<br/>0, pubkey, created_at, kind, tags, content<br/>event.rs:361"]
    EQ{"recomputed id equals claimed id?<br/>event.rs:368"}
    VS{"BIP-340 verifies over the id?<br/>event.rs:371"}
    OK["SignedEvent<br/>event.rs:374"]
    BAD["ParseEventError<br/>event.rs:389"]
    J --> OBJ --> ID --> PK --> SG --> ET --> TX --> RC --> EQ
    EQ -- "no" --> BAD
    EQ -- "yes" --> VS
    VS -- "no" --> BAD
    VS -- "yes" --> OK
```

**What it shows.** A `SignedEvent` exists only after its ID has been recomputed from the NIP-01 preimage (`crates/stratum-node-core/src/event.rs:481`) and the signature checked against that ID. The claimed `created_at` is carried as signed and not checked against any clock here (`crates/stratum-node-core/src/event.rs:224`).

**Why it is this way.** The preimage is serialised with `serde_json`, which escapes some control characters differently from NIP-01; rather than hand-write a serialiser, the crate refuses those characters on both the signing and parsing sides (`crates/stratum-node-core/src/event.rs:473`; the signing side asks `crates/stratum-node-core/src/event.rs:103`, the parsing side `crates/stratum-node-core/src/event.rs:333`), so an ID it computes is always the ID any NIP-01 implementation computes.

**Invariant:** each key and ID has exactly one accepted text form: lowercase hex only, uppercase refused (`crates/stratum-node-core/src/did.rs:57`), so equality of text is equality of value.

## PUB-01.5 Signing a request: the order is fixed

```mermaid
sequenceDiagram
    autonumber
    participant CL as caller
    participant SR as sign_request, sign_request_with_nonce<br/>crates/stratum-node-core/src/secret.rs:254
    participant SE as sign_event<br/>crates/stratum-node-core/src/secret.rs:130
    participant SN as schnorr sign<br/>crates/stratum-node-core/src/schnorr.rs:52
    CL->>SR: request, created_at, a 16-byte nonce or none, 32 bytes aux randomness (crates/stratum-node-core/src/secret.rs:242)
    SR->>SR: kind 27235 with u then method tag (:261)
    SR->>SR: payload tag only when a body is present, even empty (:264)
    SR->>SR: nonce tag last, only when a nonce is given (:267)
    SR->>SE: the unsigned event (:270)
    SE->>SE: refuse empty tag or unsupported character (crates/stratum-node-core/src/event.rs:108)
    SE->>SE: compute the event id for this key (crates/stratum-node-core/src/event.rs:114)
    SE->>SN: sign the id with the caller's aux bytes (crates/stratum-node-core/src/schnorr.rs:52)
    SN->>SN: one-shot aux source handed to k256 (:57)
    SN-->>SE: signature only if exactly one 32-byte draw happened (:69)
    SE-->>SR: SignedEvent
    SR-->>CL: Nostr then base64 of event JSON (crates/stratum-node-core/src/secret.rs:272)
```

**What it shows.** The header a client sends is built in one direction: profile tags, then the event ID, then a BIP-340 signature over the ID with randomness the caller supplied. `sign_request` and `sign_request_with_nonce` share one body and differ only in the last tag (`crates/stratum-node-core/src/secret.rs:194`, `crates/stratum-node-core/src/secret.rs:249`).

**Why it is this way.** The crate reads no random source (`crates/stratum-node-core/src/lib.rs:68`), so signing takes the auxiliary bytes as a parameter. `sign_request` produces exactly what `verify_request` accepts for the same request inside the window (`crates/stratum-node-core/src/secret.rs:157`), which is why the contract names it as the producer of the wire header (`docs/expectations/step-1.md:125`). The event ID covers the whole-second time and the tags but not the signature, so without a nonce two identical requests signed in one second are one event and a server that keeps event IDs refuses the second; a distinct nonce makes each signing a distinct event, and the nonce is a parameter for the same reason the auxiliary bytes are (`crates/stratum-node-core/src/secret.rs:201`, `crates/stratum-node-core/src/secret.rs:209`). The verifiers ignore tags outside the profile, so a nonce changes nothing they check (`crates/stratum-node-core/src/secret.rs:212`, `crates/stratum-node-core/src/lib.rs:177`, `docs/expectations/step-2.md:221`).

**Invariant:** the method is signed exactly as given, with no case folding, matching the verifier's byte comparison (`crates/stratum-node-core/src/secret.rs:154`, `crates/stratum-node-core/src/secret.rs:263`; the verifier at `crates/stratum-node-core/src/request.rs:551`).

## PUB-01.6 The one-shot auxiliary randomness adapter

```mermaid
stateDiagram-v2
    [*] --> Fresh : AuxRand new
    Fresh --> Drawn : fill_bytes of exactly 32
    Fresh --> Refused : any other draw
    Drawn --> Refused : any further draw
    Refused --> Refused : any draw
    Drawn --> [*] : finish gives the signature or ZeroNonce
    Refused --> [*] : finish gives AuxRandNotUsed
    Fresh --> [*] : finish gives AuxRandNotUsed
    note right of Drawn
        INVARIANT: no signature is returned unless
        k256 took the caller's 32 bytes exactly once,
        crates/stratum-node-core/src/schnorr.rs:69
    end note
```

**What it shows.** `AuxRand` hands `k256` the caller's bytes for the first 32-byte request and refuses everything else; `finish` turns any state other than `Drawn` into an error even when `k256` returned a signature (`crates/stratum-node-core/src/schnorr.rs:67`).

**Why it is this way.** A future `k256` that drew randomness differently would otherwise sign with substitute data without anyone noticing (`crates/stratum-node-core/src/schnorr.rs:47`). The adapter zeroises its copy of the bytes on drop (`crates/stratum-node-core/src/schnorr.rs:114`). Signing and verification are pinned to the published BIP-340 vectors, as E1.7 requires (`crates/stratum-node-core/src/schnorr.rs:154`, `docs/expectations/step-1.md:49`).

**Debt:** zeroising the secret key is best effort: temporary copies made while parsing are not all reachable, and memory dumps and swap are out of reach (`crates/stratum-node-core/src/secret.rs:23`), consistent with the trust boundary's carve-out (`docs/expectations/step-1.md:13`).

## PUB-01.7 Accepting a claim: what the crate checks and what the caller must

```mermaid
flowchart TB
    subgraph LIB["checked by stratum-node-core"]
        V["1 verify_request with the received body,<br/>payload equals SHA-256 of those bytes<br/>claim.rs:58"]
        P["2 ClaimBody parse, version 1 only,<br/>unknown or duplicate fields refused<br/>claim.rs:157"]
        C["4 check: expiry, then node,<br/>then claimant<br/>claim.rs:204"]
    end
    subgraph CALLER["left to the server"]
        L["3 look up the outstanding challenge by nonce,<br/>compare stored bytes with received bytes<br/>claim.rs:62"]
        T["5 one transaction: consume nonce, record event id,<br/>bind administrator, commit config hashing to config_sha256<br/>claim.rs:69"]
    end
    V --> P --> L --> C --> T
```

**What it shows.** The five-step procedure the type documents for accepting a claim. Steps 1, 2 and 4 are this crate's; the steps that prove the server issued this body and that make acceptance single-use are the server's.

**Why it is this way.** The contract fixes "one immutable claim body": the server returns the exact bytes to sign and the client returns them verbatim (`docs/expectations/step-1.md:32`). `ClaimBody` therefore has no serde implementation, keeps its bytes, and compares by bytes (`crates/stratum-node-core/src/claim.rs:44`), so nothing is re-serialised for hashing.

**Invariant:** `check` is partial by design and documented as such: a client-written body with any nonce, expiry, base revision or config digest passes it once signed (`crates/stratum-node-core/src/claim.rs:50`, `crates/stratum-node-core/src/claim.rs:184`); only the byte comparison against the stored challenge in step 3 proves origin.

**Invariant:** a claim is live strictly before `expires_at` and refused at that second (`crates/stratum-node-core/src/claim.rs:204`).

## PUB-01.8 Identifiers and their one canonical form

```mermaid
flowchart TB
    subgraph HEX["lowercase hex, fixed length"]
        E["EventId, 32 bytes<br/>id.rs:124"]
        S["Sha256Digest, 32 bytes,<br/>of(data) hashes with sha2<br/>id.rs:146"]
        CH["ChallengeId, 16 bytes<br/>id.rs:169"]
        IV["InvitationId, 16 bytes,<br/>a name, not a credential<br/>id.rs:194"]
    end
    subgraph INT["integers"]
        R["Revision u64, 0 means none<br/>id.rs:214"]
        U["UnixTime u64 seconds,<br/>abs_diff used for skew<br/>id.rs:295"]
    end
    subgraph TXT["bounded text"]
        O["OperationId: 1 to 64 chars of<br/>ASCII letters, digits, underscore, hyphen<br/>id.rs:345"]
    end
    D["DidNostr: did:nostr: then 64 hex,<br/>or npub, validated on the curve<br/>did.rs:122"]
```

**What it shows.** Every identifier that crosses the wire has a single text form, validated on construction and on deserialisation, so the controller, the CLI and the store never disagree about whether two values are equal.

**Why it is this way.** The contract's wire shapes fix DIDs as `did:nostr:<64 hex>` and digests and IDs as lowercase hex (`docs/expectations/step-1.md:125`). ADR D10 makes `did:nostr` the principal for every authority relationship (`docs/design/ADR.md:20`).

**Invariant:** an operation ID cannot carry spaces, separators or more than 64 characters (`crates/stratum-node-core/src/id.rs:349`, `crates/stratum-node-core/src/id.rs:352`), which bounds what the controller stores per operation in its replay table.

## PUB-01.9 Verifying in two halves

```mermaid
flowchart TB
    PA["UnverifiedRequest parse<br/>crates/stratum-node-core/src/request.rs:448"]
    DH["size cap, scheme, base64<br/>crates/stratum-node-core/src/request.rs:449"]
    SP["structural event parse only,<br/>no id or signature check yet<br/>crates/stratum-node-core/src/request.rs:450"]
    CA["claimed_author, unverified<br/>crates/stratum-node-core/src/request.rs:458"]
    LK["caller looks the author up,<br/>for example in a member directory"]
    VB["verify, body known<br/>crates/stratum-node-core/src/request.rs:477"]
    VW["verify_without_body<br/>crates/stratum-node-core/src/request.rs:517"]
    CP["id, signature, kind, tags, url, method<br/>crates/stratum-node-core/src/request.rs:537"]
    PD["payload tag equals SHA-256 of the body<br/>crates/stratum-node-core/src/request.rs:489"]
    PF["payload tag only checked for form<br/>crates/stratum-node-core/src/request.rs:524"]
    VR["VerifiedRequest<br/>crates/stratum-node-core/src/request.rs:499"]
    BU["BodyUncheckedRequest, claimed payload<br/>crates/stratum-node-core/src/request.rs:526"]
    PA --> DH --> SP --> CA --> LK
    LK --> VB --> CP
    LK --> VW --> CP
    CP -- "verify" --> PD --> VR
    CP -- "verify_without_body" --> PF --> BU
```

**What it shows.** `UnverifiedRequest` parses a header once and exposes the author and event ID the event claims, before any signature is checked (`crates/stratum-node-core/src/request.rs:427`). Either completion consumes it, and the time window is checked last in both (`crates/stratum-node-core/src/request.rs:498`, `crates/stratum-node-core/src/request.rs:525`). `verify_request` is now `parse` followed by `verify`, so the Step 1 checks and their order are unchanged (`crates/stratum-node-core/src/request.rs:247`). Tags other than `u`, `method` and `payload` are skipped, so a `nonce` tag is accepted by every verifier here (`crates/stratum-node-core/src/request.rs:634`).

**Why it is this way.** The gate refuses, without verifying a signature, a key that is not in its directory, and forwards a body it does not hash; the pod server hashes it (`docs/expectations/step-2.md:50`, `docs/expectations/step-2.md:120`). The signed-request nonce is a contract change accepted by every verifier (`docs/expectations/step-2.md:221`).

**Invariant:** `verify_without_body` never claims a body was checked: it returns a different type, whose payload is only the claimed one (`crates/stratum-node-core/src/request.rs:353`, `crates/stratum-node-core/src/request.rs:380`).

**Invariant:** the claimed author is not a principal: `UnverifiedRequest` exposes no `signer`, only `claimed_author`, and a `VerifiedRequest` or `BodyUncheckedRequest` exists only after the signature verified (`crates/stratum-node-core/src/request.rs:458`, `crates/stratum-node-core/src/request.rs:541`).

## PUB-01.10 `PodPath`: the allow-list and shape rules as a type

```mermaid
flowchart TB
    IN["path, without the query<br/>crates/stratum-node-core/src/pod_path.rs:92"]
    PF{"starts with /pods/, then 64 lowercase hex,<br/>then a slash or exactly .acl?<br/>crates/stratum-node-core/src/pod_path.rs:219"}
    KY{"the hex is a valid x-only key?<br/>crates/stratum-node-core/src/pod_path.rs:231"}
    NP["NotAPodPath, the gate's 404"]
    CH{"every byte in A-Z a-z 0-9 - . _ ~ /?<br/>crates/stratum-node-core/src/pod_path.rs:94"}
    DS{"a . or .. segment?<br/>crates/stratum-node-core/src/pod_path.rs:243"}
    ES{"an empty segment, other than<br/>one trailing slash?<br/>crates/stratum-node-core/src/pod_path.rs:248"}
    SH["ForbiddenCharacter, DotSegment<br/>or EmptySegment, the gate's 400"]
    OK["PodPath with its owner<br/>crates/stratum-node-core/src/pod_path.rs:101"]
    IN --> PF
    PF -- "no" --> NP
    PF -- "yes" --> KY
    KY -- "no" --> NP
    KY -- "yes" --> CH
    CH -- "no" --> SH
    CH -- "yes" --> DS
    DS -- "yes" --> SH
    DS -- "no" --> ES
    ES -- "yes" --> SH
    ES -- "no" --> OK
```

**What it shows.** A `PodPath` is either `/pods/<pk>/<rest>` or exactly `/pods/<pk>.acl`, the root ACL the pod server keeps beside the pod (`crates/stratum-node-core/src/pod_path.rs:22`). There is no percent-decoding, so the path the gate checks is the path the pod server acts on (`crates/stratum-node-core/src/pod_path.rs:33`). The helpers a client needs come with it: the owner, the container test, `join` re-validating the whole result, and the sibling ACL of a resource or container (`crates/stratum-node-core/src/pod_path.rs:150`, `crates/stratum-node-core/src/pod_path.rs:179`). A query string is checked separately and passed on verbatim (`crates/stratum-node-core/src/pod_path.rs:279`).

**Why it is this way.** The contract limits pod paths to unreserved characters with no percent-encoding, because each extra form is another way for the gate and the pod server to read one path two ways (`docs/expectations/step-2.md:202`); outside the allow-list is 404 and a forbidden shape 400 (`docs/expectations/step-2.md:75`). The root ACL is `/pods/<pk>.acl` because that, not the copy inside the pod, is the one the pod server evaluates (`docs/expectations/step-2.md:197`).

**Invariant:** the owner is taken from the path and is always a valid key, so a path can never name a pod of a malformed or uppercase key (`crates/stratum-node-core/src/pod_path.rs:225`, `crates/stratum-node-core/src/pod_path.rs:231`).

**Invariant:** an access-control resource has no ACL of its own: `acl_path` returns `None` for the root ACL and for a resource whose name ends in `.acl` (`crates/stratum-node-core/src/pod_path.rs:180`), and what counts as an access-control resource is one function, `is_acl_path`: no trailing slash and a last segment ending in the four bytes `.acl`, case-sensitive (`crates/stratum-node-core/src/pod_path.rs:214`, `crates/stratum-node-core/src/pod_path.rs:215`). The gate, signer, proxy and manifest validation are documented to use it (`crates/stratum-node-core/src/pod_path.rs:164`).

## PUB-01.11 The admission notice and claim

```mermaid
classDiagram
    class AdmissionClaim {
        +new() admission.rs:150
        +parse() admission.rs:173
        +check() admission.rs:206
        +as_bytes() admission.rs:225
        exact bytes kept
    }
    class AdmissionFields {
        node DidNostr
        subject DidNostr
        invitation InvitationId
        notice_sha256 Sha256Digest
        admission.rs:51
    }
    class MemberState {
        Reserved
        Provisioned
        Active
        Cancelled
        Suspended
        Removed
        admission.rs:348
    }
    AdmissionClaim *-- AdmissionFields
    note for AdmissionClaim "purpose stratum.admission.v1, unknown members refused<br/>crates/stratum-node-core/src/admission.rs:295"
```

**What it shows.** The body a tenant signs to redeem an invitation: exactly `purpose`, `node`, `subject`, `invitation` and `notice_sha256`, with unknown members refused (`crates/stratum-node-core/src/admission.rs:296`). `parse` checks the purpose before the rest, so a body meant for something else is named as such (`crates/stratum-node-core/src/admission.rs:176`). `check` compares the node, the subject with the request's signer, and the notice digest (`crates/stratum-node-core/src/admission.rs:212`, `crates/stratum-node-core/src/admission.rs:215`, `crates/stratum-node-core/src/admission.rs:218`); the invitation itself is judged by the store. The notice is fixed text in this crate, with its digest computed from it (`crates/stratum-node-core/src/admission.rs:20`, `crates/stratum-node-core/src/admission.rs:39`).

**Why it is this way.** The contract fixes the claim's members and the notice's three statements: the operator can read pod data at rest, backups hold it encrypted to the operator's recipients, and Cloudflare will read traffic in transit once the public origin is in use (`docs/expectations/step-2.md:159`). Binding the subject to the signer is what makes an invitation identifier a name rather than a credential (`docs/expectations/step-2.md:57`).

**Invariant:** a signed claim names the notice its signer was shown: a different notice text gives a different digest and `check` refuses it (`crates/stratum-node-core/src/admission.rs:218`).

## PUB-01.12 The six member states and their transitions

```mermaid
stateDiagram-v2
    [*] --> Reserved : redemption
    Cancelled --> Reserved : redemption, next generation
    Removed --> Reserved : redemption after purge, next generation
    Reserved --> Provisioned : pod created
    Reserved --> Cancelled : administrator cancels
    Provisioned --> Active : owner confirms
    Provisioned --> Suspended : suspend
    Active --> Suspended : suspend
    Suspended --> Provisioned : resume, if it was provisioned
    Suspended --> Active : resume, if it was active
    Suspended --> Removed : remove
    note right of Suspended
        holds a slot, every signed request by or to the member is refused,
        crates/stratum-node-core/src/admission.rs:358
    end note
```

**What it shows.** `MemberState` has six states and one text form each, the lowercase name (`crates/stratum-node-core/src/admission.rs:348`, `crates/stratum-node-core/src/admission.rs:306`). `suspended` and `removed` are the Step 3a additions (`crates/stratum-node-core/src/admission.rs:361`, `crates/stratum-node-core/src/admission.rs:364`). The transition table sits in the type's documentation (`crates/stratum-node-core/src/admission.rs:315`). A suspended member remembers whether it was `provisioned` or `active`, and resume returns it there.

**Why it is this way.** The contract adds the two states and exactly these transitions, and says no other transition into or out of them exists (`docs/expectations/step-3a.md:50`). `removed` and `cancelled` re-enter only at `reserved`, under the next generation, once the old pod data is gone (`docs/expectations/step-3a.md:101`). Parsing is strict, so another case or an unknown name is refused (`crates/stratum-node-core/src/admission.rs:308`, `crates/stratum-node-core/src/admission.rs:504`).

**Invariant:** the six names are listed once, in `MemberState::ALL`, so a test can walk every state when it checks that two definitions agree (`crates/stratum-node-core/src/admission.rs:386`, `docs/expectations/step-3a.md:164`).

**Debt:** the transitions are prose on the enum and nothing in this crate checks a move: there is no function that takes a from-state and a to-state (`crates/stratum-node-core/src/admission.rs:313`, `crates/stratum-node-core/src/admission.rs:367`), so a transition that the table forbids is stopped only by whichever component applies it (NODE-01).

## PUB-01.13 Three predicates, and the gate's tolerant reading of a state

```mermaid
flowchart TB
    subgraph PRED["one predicate per decision, so every component asks one place"]
        HS["holds_slot: reserved, provisioned,<br/>active, suspended<br/>crates/stratum-node-core/src/admission.rs:430"]
        MP["may_provision: reserved, provisioned,<br/>active<br/>crates/stratum-node-core/src/admission.rs:456"]
        IL["is_listed: provisioned, active,<br/>suspended<br/>crates/stratum-node-core/src/admission.rs:480"]
    end
    subgraph DIR["the gate reads the directory"]
        DS["DirectoryMemberState: Known or Unknown<br/>crates/stratum-node-core/src/admission.rs:573"]
        VS["visit_str: an unparsable name becomes Unknown,<br/>the rest of the document is kept<br/>crates/stratum-node-core/src/admission.rs:650"]
        AD["admits: provisioned or active only,<br/>suspended and Unknown give none<br/>crates/stratum-node-core/src/admission.rs:599"]
        SR["Unknown serialises as the text unknown<br/>crates/stratum-node-core/src/admission.rs:634"]
    end
    HS --> CAP["capacity count"]
    MP --> REP["repair and the reconciler"]
    IL --> LST["members the directory lists"]
    LST --> DS
    VS --> DS
    DS --> AD
    DS --> SR
```

**What it shows.** The three sets of states the node acts on are three functions, each an exhaustive `match` with no wildcard arm, so a new state cannot be added without deciding all three (`crates/stratum-node-core/src/admission.rs:430`, `crates/stratum-node-core/src/admission.rs:456`, `crates/stratum-node-core/src/admission.rs:480`). `DirectoryMemberState` is the gate's own reading: a name this build does not know becomes `Unknown` and the other members survive (`crates/stratum-node-core/src/admission.rs:536`).

**Why it is this way.** The contract wants one definition of which states hold a slot, used by the store's count and by the code, and wants repair and the reconciler to refuse `suspended` and `removed` members before any external call (`docs/expectations/step-3a.md:58`, `docs/expectations/step-3a.md:173`). A strict state parse would make one unknown member fail the whole directory document, so the gate has its own tolerant type (`docs/expectations/step-3a.md:75`, `crates/stratum-node-core/src/admission.rs:536`).

**Invariant:** an unknown state fails closed, one member at a time: `admits` returns `None` for `Unknown` and for every known state other than `provisioned` and `active`, so the member is refused as requester and as owner (`crates/stratum-node-core/src/admission.rs:601`, `crates/stratum-node-core/src/admission.rs:602`, `docs/expectations/step-3a.md:178`).

**Invariant:** a suspended member still holds its slot: `holds_slot` is true for `suspended`, false for `removed` and `cancelled` (`crates/stratum-node-core/src/admission.rs:432`, `crates/stratum-node-core/src/admission.rs:433`, `docs/expectations/step-3a.md:164`).

**Debt:** `Unknown` is written back as the text `unknown`, which is not a state name and reads back as `Unknown`, and the original text is not kept (`crates/stratum-node-core/src/admission.rs:546`, `crates/stratum-node-core/src/admission.rs:634`). The type documents that nothing should store or produce one (`crates/stratum-node-core/src/admission.rs:542`), and nothing in this crate stops a caller doing so.

## PUB-01.14 The member administration bodies

```mermaid
classDiagram
    class MemberActionRequest {
        node DidNostr
        operation_id OperationId
        members.rs:101
        suspend, resume, archive, unknown members refused
    }
    class RemoveRequest {
        node DidNostr
        operation_id OperationId
        require_archive bool, absent means true
        members.rs:137
    }
    class SuspendResponse {
        state MemberState
        enforcement Enforcement
        directory_rev u64
        suspension u64
        members.rs:177
    }
    class ResumeResponse {
        state MemberState
        members.rs:203
    }
    class ArchiveResponse {
        directory String
        entries u64
        bytes u64
        manifest EventId
        members.rs:233
    }
    class RemoveResponse {
        state MemberState
        purge_not_before UnixTime
        archive RemovalArchive
        members.rs:352
    }
    class MemberView {
        did, state, generation, suspension
        times, enforcement, over_quota
        pod_bytes, purge_not_before, archive
        members.rs:399
    }
    class Enforcement {
        Enforcing
        Enforced
        members.rs:42
    }
    class RemovalArchive {
        Archive of EventId
        Waived
        members.rs:271
    }
    SuspendResponse --> Enforcement
    MemberView --> Enforcement : current value
    RemoveResponse --> RemovalArchive
    ArchiveResponse ..> RemovalArchive : manifest is the reference
```

**What it shows.** The wire bodies of the five administrator routes. A request carries the node and an operation ID, and `remove` adds `require_archive` (`crates/stratum-node-core/src/members.rs:102`, `crates/stratum-node-core/src/members.rs:138`). The three answers that change state return the new state and what the action produced, and `MemberView` is the one read that is never stored (`crates/stratum-node-core/src/members.rs:178`, `crates/stratum-node-core/src/members.rs:353`, `crates/stratum-node-core/src/members.rs:362`).

**Why it is this way.** The routes and their answers are the contract's table (`docs/expectations/step-3a.md:123`). Request types refuse unknown members and write their members in declaration order, so a client signs exactly the bytes it sends, while response types ignore members they do not name so that a newer node stays readable by an older client (`crates/stratum-node-core/src/members.rs:4`, `crates/stratum-node-core/src/members.rs:101`, `crates/stratum-node-core/src/members.rs:137`). The operation ID is bound by the node to the action, the member, its generation and the body, and a resend returns the stored response (`crates/stratum-node-core/src/members.rs:79`, `docs/expectations/step-3a.md:121`).

**Invariant:** removing without an archive is the administrator's signed decision: `require_archive` is true when the member is absent, false only when written, and the client always writes it, so the signed bytes say which was chosen (`crates/stratum-node-core/src/members.rs:111`, `crates/stratum-node-core/src/members.rs:144`, `crates/stratum-node-core/src/members.rs:148`, `docs/expectations/step-3a.md:95`).

**Invariant:** enforcement belongs to one suspension and is never stored: a suspend answer reports what was true when it committed, so a resend shows a historical value, and only `MemberView` carries the current one (`crates/stratum-node-core/src/members.rs:22`, `crates/stratum-node-core/src/members.rs:154`, `crates/stratum-node-core/src/members.rs:364`, `docs/expectations/step-3a.md:69`).

**Invariant:** a removal records either an archive reference or the waiver, and the two cannot be mistaken: an event ID is 64 lowercase hex digits and never the text `waived` (`crates/stratum-node-core/src/members.rs:249`, `crates/stratum-node-core/src/members.rs:297`).

**Debt:** `ArchiveResponse::directory` is a free `String` taken from the node's unsigned answer and is not validated as a name here (`crates/stratum-node-core/src/members.rs:236`); a client has to treat it as untrusted text (PUB-03.15).

## PUB-01.15 The public profile path and the gate's exact matcher

```mermaid
flowchart TB
    T["request target, raw bytes as received<br/>crates/stratum-node-core/src/profile.rs:131"]
    PF{"starts with /pods/ and holds<br/>64 more bytes?<br/>crates/stratum-node-core/src/profile.rs:132"}
    SF{"the rest is exactly /profile/card?<br/>no query, no suffix, no slash<br/>crates/stratum-node-core/src/profile.rs:134"}
    LX{"all 64 bytes are 0-9 or a-f?<br/>crates/stratum-node-core/src/profile.rs:137"}
    KY{"a valid x-only key?<br/>crates/stratum-node-core/src/profile.rs:141"}
    NO["None, not the profile read"]
    OK["Some owner"]
    PATH["profile_card_path builds the same path<br/>from a key<br/>crates/stratum-node-core/src/profile.rs:90"]
    T --> PF
    PF -- "no" --> NO
    PF -- "yes" --> SF
    SF -- "no" --> NO
    SF -- "yes" --> LX
    LX -- "no" --> NO
    LX -- "yes" --> KY
    KY -- "no" --> NO
    KY -- "yes" --> OK
    PATH -.-> T
```

**What it shows.** There is exactly one public document per pod, `/pods/<pk>/profile/card`, and `profile_owner` returns its owner only for that exact byte string (`crates/stratum-node-core/src/profile.rs:22`, `crates/stratum-node-core/src/profile.rs:131`). Nothing is decoded or normalised: a query (even a bare `?`), a fragment, a `%`, a dot or empty segment, a trailing slash, a `.acl` suffix, upper case or an invalid key all give `None` (`crates/stratum-node-core/src/profile.rs:100`). It does not go through `PodPath` for this reason: the check is on the raw target, not on a validated path.

**Why it is this way.** The pod server serves the same card under several equivalent spellings, so the gate compares the target byte for byte and confines the unsigned read to one resource per pod (`crates/stratum-node-core/src/profile.rs:104`, `docs/expectations/step-3a.md:84`). The refusal list the gate must hold includes `card.acl`, `profile//card`, `profile/%2e/card`, an upper-case key and a bare `?` (`docs/expectations/step-3a.md:167`).

**Invariant:** the matcher is pure and accepts nothing the path builder would not produce: the same key always gives the same single target (`crates/stratum-node-core/src/profile.rs:90`, `crates/stratum-node-core/src/profile.rs:134`).

**Invariant:** the largest card the gate serves unsigned is 64 KiB, and a larger one is 404 (`crates/stratum-node-core/src/profile.rs:35`, `crates/stratum-node-core/src/profile.rs:49`); this crate holds the number, and the gate applies it (NODE-04).

## PUB-01.16 The card and ACL a client writes, and the check on an existing card

```mermaid
flowchart TB
    CARD["profile_card: Turtle, subject me typed foaf:Person,<br/>one owl:sameAs naming the owner's did:nostr<br/>crates/stratum-node-core/src/profile.rs:165"]
    ACL["profile_acl: two rules, the owner with read write control,<br/>everyone with read, no acl:default<br/>crates/stratum-node-core/src/profile.rs:198"]
    CK["card_names_owner: does an existing card name this owner?<br/>crates/stratum-node-core/src/profile.rs:288"]
    U8{"bytes are UTF-8 and tokenise<br/>inside the Turtle subset?<br/>crates/stratum-node-core/src/profile.rs:289"}
    FD{"any did: IRI other than the owner's?<br/>crates/stratum-node-core/src/profile.rs:299"}
    RD{"reader finds me owl:sameAs the owner,<br/>statements complete, no base directive?<br/>crates/stratum-node-core/src/profile.rs:312"}
    FALSE["false, the client reports a conflict"]
    TRUE["true, the card is left as it is"]
    CK --> U8
    U8 -- "no" --> FALSE
    U8 -- "yes" --> FD
    FD -- "yes" --> FALSE
    FD -- "no" --> RD
    RD -- "no" --> FALSE
    RD -- "yes" --> TRUE
```

**What it shows.** The card and its ACL are produced by two pure functions, so the client and the node share one text (`crates/stratum-node-core/src/profile.rs:5`). The ACL names the card by its root-relative path and gives the pod server a rule that keeps the writer's control, because an ACL on one resource replaces the inherited one (`crates/stratum-node-core/src/profile.rs:177`). `card_names_owner` is the check `profile init` makes before it leaves an existing card alone.

**Why it is this way.** The contract fixes the document, the two ACL rules, no `acl:default`, and that `profile init` never overwrites a card that names the owner (`docs/expectations/step-3a.md:80`, `docs/expectations/step-3a.md:81`, `docs/expectations/step-3a.md:82`). The check is deliberately conservative, since a wrong `true` would leave a card that does not name its owner as the public profile (`crates/stratum-node-core/src/profile.rs:217`).

**Invariant:** `card_names_owner` never answers `true` for bytes that are not Turtle in the accepted subset or that do not state `owl:sameAs` the owner about `<#me>`, and any other `did:` IRI anywhere in the card, or a prefix whose IRI begins `did:`, makes it `false` (`crates/stratum-node-core/src/profile.rs:222`, `crates/stratum-node-core/src/profile.rs:250`, `crates/stratum-node-core/src/profile.rs:299`).

**Debt:** the subset reader is this crate's own tokenizer and statement reader, and it may say `false` for a card a full Turtle parser accepts; the cost lands on the member as a reported conflict and a `--replace` (`crates/stratum-node-core/src/profile.rs:220`, `crates/stratum-node-core/src/profile.rs:335`).

## PUB-01.17 The error codes the steps add, and who sends them

> **Superseded** by PUB-01.18 at 7b9c652 (frozen at aff3114).

```mermaid
flowchart TB
    subgraph CODES["ErrorCode constants, each a code string and a status"]
        SU["suspended, 403<br/>crates/stratum-node-core/src/error_code.rs:41"]
        AR["archive_required, 409<br/>crates/stratum-node-core/src/error_code.rs:56"]
        PD["pod_data_present, 409<br/>crates/stratum-node-core/src/error_code.rs:71"]
        AF["app_forbidden, 403<br/>crates/stratum-node-core/src/error_code.rs:79"]
        RL["rate_limited, 429<br/>crates/stratum-node-core/src/error_code.rs:86"]
    end
    ALL["ALL lists all five, from_code is exact and case-sensitive<br/>crates/stratum-node-core/src/error_code.rs:100"]
    GT["the gate builds its refusals from the constant<br/>crates/stratum-gate/src/handler.rs:173"]
    CT["the controller builds its answers from the constant<br/>crates/stratum-controller/src/api/error.rs:57"]
    SU --> ALL
    AR --> ALL
    PD --> ALL
    AF --> ALL
    RL --> ALL
    ALL --> GT
    ALL --> CT
```

**What it shows.** Five codes carry one definition each, shared by the two senders and the client that reads them (`crates/stratum-node-core/src/error_code.rs:8`). The gate takes the status and the string from the constant (`crates/stratum-gate/src/handler.rs:174`, `crates/stratum-gate/src/handler.rs:191`), and so does the controller (`crates/stratum-controller/src/api/error.rs:49`, `crates/stratum-controller/src/api/error.rs:57`).

**Why it is this way.** The contract names `suspended` 403, `archive_required` 409 and `pod_data_present` 409 as Step 3a's new codes (`docs/expectations/step-3a.md:135`). `app_forbidden` and `rate_limited` are Step 3b-1's gate refusals: a key on the wrong listener, and a signed pod request over its bucket (`docs/expectations/step-3b.md:356`, `docs/expectations/step-3b.md:572`).

**Drift (doc vs code):** the module and type documentation call this the set of codes Step 3a adds (`crates/stratum-node-core/src/error_code.rs` at aff3114, `crates/stratum-node-core/src/error_code.rs` at aff3114), but two of the five belong to Step 3b-1 (`crates/stratum-node-core/src/error_code.rs:82`, `crates/stratum-node-core/src/error_code.rs:89`).

**Invariant:** `from_code` returns a constant only for an exact, case-sensitive match, and every constant in `ALL` round-trips through it (`crates/stratum-node-core/src/error_code.rs:260`, `crates/stratum-node-core/src/error_code.rs:261`).

## PUB-01.18 The error codes Steps 3a and 3b add, and who sends them

```mermaid
flowchart TB
    subgraph s3a["Step 3a and 3b-1"]
        A1["suspended 403, archive_required 409,<br/>pod_data_present 409<br/>crates/stratum-node-core/src/error_code.rs:45"]
        A2["app_forbidden 403, rate_limited 429<br/>crates/stratum-node-core/src/error_code.rs:83"]
    end
    subgraph job["proxy and signer, what a job sees"]
        J1["lease_revoked, outside_grant, key_disabled,<br/>no_window, outside_pod 403<br/>crates/stratum-node-core/src/error_code.rs:96"]
        J2["lease_starting, lease_expired, busy,<br/>pod_auth_refused 503<br/>crates/stratum-node-core/src/error_code.rs:108"]
        J3["payload_rule 400<br/>crates/stratum-node-core/src/error_code.rs:150"]
    end
    subgraph cat["controller and runner"]
        C1["application_unavailable, image_has_volumes,<br/>image_absent, workspace_unavailable 409<br/>crates/stratum-node-core/src/error_code.rs:156"]
        C2["container_identity_conflict, create_expired 409<br/>crates/stratum-node-core/src/error_code.rs:180"]
    end
    ALL["ALL holds 21, from_code exact<br/>crates/stratum-node-core/src/error_code.rs:199"]
    SEND["senders take status and string from the constant:<br/>gate, controller, proxy, runner<br/>crates/stratum-runner/src/refusal.rs:63"]
    READ["readers: the client's exit codes, the job library's retry table<br/>crates/stratum-node-sdk/src/client.rs:35"]
    s3a --> ALL
    job --> ALL
    cat --> ALL
    ALL --> SEND
    ALL --> READ
```

**What it shows.** Twenty-one codes with one definition each, from `suspended` to `create_expired` (`crates/stratum-node-core/src/error_code.rs:186`, `crates/stratum-node-core/src/lib.rs:48`). Signer-internal codes and outcomes that are never an HTTP answer are left out of the type (`crates/stratum-node-core/src/error_code.rs:12`). The proxy and the runner build their refusals from it (`crates/stratum-pod-proxy/src/respond.rs:98`, `crates/stratum-runner/src/refusal.rs:63`), and the job library's retried 503 codes are four of its constants plus two older codes (`crates/stratum-node-sdk/src/client.rs:35`). The status and the exact match are the same functions as before (`crates/stratum-node-core/src/error_code.rs:245`, `crates/stratum-node-core/src/error_code.rs:260`).

**Why it is this way.** The contract's list of new codes for Step 3b (`docs/expectations/step-3b.md:558`), with revision 2 adding `lease_expired` and the runner's `create_expired` (`docs/expectations/step-3b.md:812`, `docs/expectations/step-3b.md:809`).

**Tension (contract vs code):** `workspace_present` and `workspace_in_use` are in the contract's list (`docs/expectations/step-3b.md:558`) and not in the type; they belong to workspaces, Step 3b-3 (`crates/stratum-node-core/src/error_code.rs:199`).

**Drift (doc vs code):** `lease_expired`'s documentation says it also answers a lease whose deadline has passed (`crates/stratum-node-core/src/error_code.rs:112`); the proxy answers that with `lease_revoked` (NODE-07.4).
