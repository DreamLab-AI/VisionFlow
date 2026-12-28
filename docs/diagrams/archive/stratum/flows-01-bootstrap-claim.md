---
id: FLOW-01
title: The bootstrap claim end to end
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D02, D10, D12]
sources:
  - ../stratum/crates/stratum-controller/src/token.rs
  - ../stratum/crates/stratum-controller/src/fsutil.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/api/bootstrap.rs
  - ../stratum/crates/stratum-controller/src/api/context.rs
  - ../stratum/crates/stratum-controller/src/api/policy.rs
  - ../stratum/crates/stratum-store/src/store.rs
  - ../stratum/crates/stratum-store/src/mutation.rs
  - ../stratum/crates/stratum-node-core/src/claim.rs
  - ../stratum/crates/stratum-node-core/src/request.rs
  - ../stratum/crates/stratum-node-cli/src/setup.rs
  - ../stratum/crates/stratum-node-cli/src/session.rs
  - ../stratum/crates/stratum-node-cli/src/token.rs
  - ../stratum/crates/stratum-node-cli/src/resume.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/08-controller-http-surface.md` (ND-08) and `docs/diagrams/operations/01-the-stratum-client.md` (OP-01)."
---

## For developers

The bootstrap claim is the one moment a node with no administrator becomes a node with one. It crosses every crate in the workspace: the controller writes a token file at boot (`crates/stratum-controller/src/token.rs:109`), issues a challenge whose body is built by `stratum-node-core` (`crates/stratum-node-core/src/claim.rs:133`), the CLI checks that body against its own derivation of the initial configuration (`crates/stratum-node-cli/src/setup.rs:127`) and signs it under the strict NIP-98 profile (`crates/stratum-node-core/src/request.rs:241`), and the store binds the administrator, commits revision 1, consumes the token and appends the audit record in one transaction (`crates/stratum-store/src/store.rs:643`). The node DID it binds the claim to comes from `stratum-signer`, which the controller must reach on a first start before it offers a token (`crates/stratum-controller/src/boot.rs:321`, `crates/stratum-controller/src/boot.rs:325`, `crates/stratum-controller/src/boot.rs:348`).

After this topic a reader can say which party checks what, in what order, which values reach the database and where they came from, what happens when the response is lost, and which steps run outside the transaction. The contract owns the rules (`docs/expectations/step-1.md:31`, `docs/expectations/step-1.md:32`, `docs/expectations/step-1.md:33`, E1.7 and E1.8 at `docs/expectations/step-1.md:49` and `docs/expectations/step-1.md:50`); ADR D02 owns the decision that bootstrap is a loopback-only, single-use nonce challenge proved by the administrator's key (`docs/design/ADR.md:8`).

Not covered here: the loopback request policy in general and the authenticated routes after binding (NODE-03), the configuration preview itself (PUB-02), the offline `sign-challenge` path beyond its local checks (PUB-03), what a bound node does next (inviting and admitting members, FLOW-04), where the node key now lives and how it is exported (FLOW-05), and the Step 3 system as a whole (FLOW-06). The panels FLOW-01.1, FLOW-01.6 and FLOW-01.7 are frozen at the earlier revision and superseded by FLOW-01.9, FLOW-01.10 and FLOW-01.11.

## For the business

A new node starts unclaimed. Whoever can read one private file inside the node's storage, and holds a signing key, can make themselves its sole administrator; nobody else can, and once someone has, nobody can do it again. There is no recovery route: losing the administrator key means restoring from backup or reinstalling.

The operator sees the exact configuration they are about to commit before they sign, and their own tool recomputes it rather than trusting what the node says. If the network drops after they confirm, running the same command again finishes the job without creating a second administrator. The weak point in this step is that the tool cannot cryptographically prove it is talking to the right node: there is no TLS yet, so the operator pins the node by its identifier, which stops mistakes and naive impostors but not a local process that has learnt that identifier.

## FLOW-01.1 The claim in one picture

> **Superseded** by FLOW-01.9 at ba06669 (frozen at d93cefc).

```mermaid
flowchart TB
    A["boot writes 0600 token file<br/>while no administrator is bound<br/>crates/stratum-controller/src/token.rs:125"]
    B["operator reads the token file<br/>crates/stratum-node-cli/src/token.rs:58"]
    C["client derives the initial config from the seed<br/>and compares the node's preview<br/>crates/stratum-node-cli/src/setup.rs:129"]
    D["node validates the config, then issues<br/>the claim body and stores it<br/>crates/stratum-controller/src/api/bootstrap.rs:95"]
    E["client checks the body against its own text<br/>crates/stratum-node-cli/src/setup.rs:159"]
    F["client signs the body verbatim<br/>crates/stratum-node-cli/src/setup.rs:174"]
    G["node verifies the signed request<br/>crates/stratum-controller/src/api/context.rs:104"]
    H["store transaction: bind, revision 1,<br/>delete token and challenges, audit, replay row<br/>crates/stratum-store/src/store.rs:686"]
    I["after commit: remove token file,<br/>activate revision 1, project stratum.toml<br/>crates/stratum-controller/src/api/bootstrap.rs:166"]
    A --> B --> C --> D --> E --> F --> G --> H --> I
```

**What it shows.** Nine steps from an unclaimed volume to a bound node. Three parties do work: the controller (token, challenge, verification, post-commit steps), the store (the single transaction) and the client (local checks and signing).

**Why it is this way.** The contract makes bootstrap need entitlement (the token file) as well as a key (`docs/expectations/step-1.md:31`), and makes the claim body the only thing signed and the only source of committed values (`docs/expectations/step-1.md:32`). The client-side recomputation was added after the round-3 review (`docs/expectations/step-1.md:108`).

**Tension (contract vs code):** E1.8 requires the claim, the first revision, token consumption and the audit record to commit together and the wire rules say the claim activates revision 1 at once (`docs/expectations/step-1.md:50`, `docs/expectations/step-1.md:147`); the store transaction ends at `crates/stratum-store/src/store.rs:686` and activation is a second transaction run afterwards by the handler (`crates/stratum-controller/src/api/bootstrap.rs:169`). The gap is an accepted limit: moving activation into the claim transaction needs a store API change.

## FLOW-01.2 The token file at boot

```mermaid
flowchart TB
    S["token ensure at boot<br/>crates/stratum-controller/src/boot.rs:348"]
    Q1{"administrator bound?<br/>crates/stratum-controller/src/token.rs:114"}
    RM["remove any stale file, sync directory<br/>crates/stratum-controller/src/token.rs:119"]
    Q2{"well-formed file present?<br/>crates/stratum-controller/src/token.rs:121"}
    GEN["32 random bytes as 64 hex<br/>crates/stratum-controller/src/token.rs:124"]
    CX["create exclusive, mode 0600<br/>crates/stratum-controller/src/fsutil.rs:102"]
    LOST["another starter won: read its file<br/>crates/stratum-controller/src/token.rs:132"]
    INS["store records SHA-256 only, audits install<br/>crates/stratum-store/src/store.rs:441"]
    AB{"store says AlreadyBound?<br/>crates/stratum-controller/src/token.rs:152"}
    DROP["racing claim completed: remove the file<br/>crates/stratum-controller/src/token.rs:154"]
    OK["token ready"]
    S --> Q1
    Q1 -- "yes" --> RM
    Q1 -- "no" --> Q2
    Q2 -- "yes" --> INS
    Q2 -- "no" --> GEN --> CX
    CX -- "written" --> INS
    CX -- "exists" --> LOST --> INS
    INS --> AB
    AB -- "yes" --> DROP
    AB -- "no" --> OK
```

**What it shows.** The file is the source of truth for the token: a present, well-formed file is reinstalled; a missing one gets a fresh token created exclusively; the store only ever holds the digest. Once an administrator exists, any file found at start is deleted. The token is written after the node DID is settled against the store (`crates/stratum-controller/src/boot.rs:321`, `crates/stratum-controller/src/boot.rs:348`). On a first start the signer must answer (`crates/stratum-controller/src/boot.rs:325`), so a fresh node whose signer is unreachable never offers a token; a restart before the claim, with the store already naming the node, starts with the signer down and still installs the token (`crates/stratum-controller/src/boot.rs:326`).

**Why it is this way.** Two controllers starting on one fresh volume must converge on one token, and a crash between writing the file and recording its digest must not lock the operator out (`crates/stratum-controller/src/token.rs:105`). The `AlreadyBound` branch closes the round-3 race in which a losing starter wrote a fresh file after the winner's claim had removed it (`crates/stratum-controller/src/token.rs:138`).

**Invariant:** no token file outlives a binding that existed when the store was asked: the store refuses to install a token once an administrator is bound (`crates/stratum-store/src/store.rs:429`) and the controller then deletes the file (`crates/stratum-controller/src/token.rs:154`).

**Invariant:** the token bytes are compared only as SHA-256 digests in constant time (`crates/stratum-store/src/store.rs:433`, `crates/stratum-store/src/store.rs:666`), and the in-memory token's `Debug` is redacted (`crates/stratum-controller/src/token.rs:55`).

## FLOW-01.3 The client's side, before anything is signed

```mermaid
sequenceDiagram
    autonumber
    participant OP as operator
    participant CL as fresh_setup<br/>crates/stratum-node-cli/src/setup.rs:91
    participant ND as stratumd<br/>crates/stratum-controller/src/api/bootstrap.rs:53
    OP->>CL: stratum setup with token file, optional set and expect-node
    CL->>CL: read token file, mode not checked (crates/stratum-node-cli/src/token.rs:59)
    CL->>ND: GET readyz (crates/stratum-node-cli/src/session.rs:683)
    ND-->>CL: status, head revision, node DID
    CL->>CL: refuse unless node DID equals the pin (crates/stratum-node-cli/src/session.rs:699)
    CL->>CL: refuse unless unconfigured at revision 0 (crates/stratum-node-cli/src/setup.rs:118)
    CL->>CL: derive text and diff from the local seed (crates/stratum-node-cli/src/setup.rs:329)
    CL->>ND: POST config preview, base 0, same changes (crates/stratum-node-cli/src/session.rs:830)
    ND-->>CL: text and diff
    CL->>CL: refuse unless both equal the local ones byte for byte (crates/stratum-node-cli/src/setup.rs:129)
    CL->>ND: POST bootstrap challenge with this DID (crates/stratum-node-cli/src/setup.rs:157)
    ND->>ND: base must be head, preview must be valid (crates/stratum-controller/src/api/bootstrap.rs:75)
    ND->>ND: build and store the claim body (crates/stratum-controller/src/api/bootstrap.rs:85)
    ND-->>CL: challenge_id, claim_body, url, method, expires_at (crates/stratum-controller/src/api/bootstrap.rs:100)
    CL->>CL: check the body, see FLOW-01.4 (crates/stratum-node-cli/src/setup.rs:159)
    CL->>OP: show claim fields and ask to confirm (crates/stratum-node-cli/src/setup.rs:169)
```

**What it shows.** Everything the client does before its key touches the claim: the node pin, the unconfigured check, the local derivation of the initial configuration and the byte-for-byte comparison with the node's preview, then the challenge request. The node validates the initial configuration before it issues a challenge.

**Why it is this way.** The round-3 review found the operator was shown a diff but signed a hash of text supplied by the same untrusted response; the contract now requires the client to recompute it from the seed, so client and daemon must ship the same `stratum-node-config` version (`docs/expectations/step-1.md:108`). Issuing no challenge for an invalid configuration is E1.7's "an invalid initial config does not consume the challenge" (`docs/expectations/step-1.md:49`).

**Tension (contract vs deployment reality):** `--expect-node` is checked only against the unsigned `/readyz` body (`crates/stratum-node-cli/src/setup.rs:111`, `crates/stratum-node-cli/src/session.rs:699`); the contract records that without TLS the pin cannot authenticate the node, only stop a wrong URL or a responder that does not know the DID (`docs/expectations/step-1.md:107`). The bootstrap token therefore goes to whatever holds the loopback port and knows the node DID.

**Invariant:** challenge creation is unauthenticated, so it is bounded and unaudited: expired challenges are purged and at most the configured number may be outstanding (`crates/stratum-store/src/store.rs:520`, `crates/stratum-store/src/store.rs:521`), and no audit record is written (`crates/stratum-store/src/store.rs:483`).

## FLOW-01.4 What the client refuses in a challenge

```mermaid
flowchart TB
    IN["challenge response<br/>crates/stratum-node-cli/src/setup.rs:356"]
    M{"method is POST?<br/>crates/stratum-node-cli/src/setup.rs:364"}
    U{"url equals this client's<br/>own claim URL?<br/>crates/stratum-node-cli/src/setup.rs:369"}
    P{"claim body parses as version 1?<br/>crates/stratum-node-cli/src/setup.rs:375"}
    K{"not expired, names the readyz node<br/>and this claimant?<br/>crates/stratum-node-cli/src/setup.rs:377"}
    N{"nonce equals challenge_id?<br/>crates/stratum-node-cli/src/setup.rs:379"}
    X{"expiry equals expires_at?<br/>crates/stratum-node-cli/src/setup.rs:384"}
    B{"base revision is 0?<br/>crates/stratum-node-cli/src/setup.rs:389"}
    H{"config_sha256 is the hash of<br/>the locally derived text?<br/>crates/stratum-node-cli/src/setup.rs:395"}
    R["refused, nothing signed"]
    OK["body accepted for signing<br/>crates/stratum-node-cli/src/setup.rs:401"]
    IN --> M
    M -- "no" --> R
    M -- "yes" --> U
    U -- "no" --> R
    U -- "yes" --> P
    P -- "no" --> R
    P -- "yes" --> K
    K -- "no" --> R
    K -- "yes" --> N
    N -- "no" --> R
    N -- "yes" --> X
    X -- "no" --> R
    X -- "yes" --> B
    B -- "no" --> R
    B -- "yes" --> H
    H -- "no" --> R
    H -- "yes" --> OK
```

**What it shows.** Eight local checks on the server's challenge. The last is the one that binds the signature to what the operator saw: the body's configuration digest must be the SHA-256 of the text the client derived itself, not of anything the node sent.

**Why it is this way.** `ClaimBody::check` alone is partial: a body the server never issued passes it (`crates/stratum-node-core/src/claim.rs:184`). The client adds the checks only it can make, against its own derivation and its own URL; the server makes the issuance check (FLOW-01.6). The offline `sign-challenge` command can make only the partial check and requires `--expect-node` because it has no derivation to compare with (`crates/stratum-node-cli/src/session.rs:544`).

**Invariant:** the body the client signs is the server's exact bytes, never a re-serialisation: `ClaimBody` keeps the bytes it was parsed from (`crates/stratum-node-core/src/claim.rs:177`) and the client signs `body.as_bytes()` (`crates/stratum-node-cli/src/setup.rs:174`).

## FLOW-01.5 The claim request, in the order the node checks it

```mermaid
sequenceDiagram
    autonumber
    participant CL as send_claim<br/>crates/stratum-node-cli/src/setup.rs:253
    participant PO as request policy<br/>crates/stratum-controller/src/api/policy.rs:96
    participant CX as authenticate_mutation<br/>crates/stratum-controller/src/api/context.rs:99
    participant VR as verify_request<br/>crates/stratum-node-core/src/request.rs:241
    participant HD as claim handler<br/>crates/stratum-controller/src/api/bootstrap.rs:126
    participant ST as Store claim<br/>crates/stratum-store/src/store.rs:643
    CL->>PO: POST claim body verbatim, Authorization and token header (crates/stratum-node-cli/src/setup.rs:261)
    PO->>PO: one Authorization and at most one token header (crates/stratum-controller/src/api/policy.rs:104)
    PO->>CX: trusted URL is the origin built from the validated Host plus the path (crates/stratum-controller/src/api/context.rs:55)
    CX->>VR: header, method, URL, body bytes, server time (crates/stratum-controller/src/api/context.rs:64)
    VR->>VR: kind 27235, one u, one method, payload hash, 60 s window (crates/stratum-node-core/src/request.rs:542)
    VR-->>CX: signer, event ID, payload digest (crates/stratum-node-core/src/request.rs:499)
    CX->>CX: stored response for this event ID returns it now (crates/stratum-controller/src/api/context.rs:113)
    CX-->>HD: Fresh or Stored (crates/stratum-controller/src/api/context.rs:115)
    HD->>HD: once bound, a signer who is not the administrator gets 403 (crates/stratum-controller/src/api/bootstrap.rs:134)
    HD->>HD: parse the claim body (crates/stratum-controller/src/api/bootstrap.rs:138)
    HD->>ST: mutation, body, presented token (crates/stratum-controller/src/api/bootstrap.rs:150)
    ST-->>HD: Fresh with stored response, or Replayed, or a refusal (crates/stratum-store/src/store.rs:738)
```

**What it shows.** Signature first, then the replay lookup by event ID, then (only on a bound node) the administrator check, then the store. A stale request whose event ID is stored is re-verified at its own `created_at` and still gets its stored response (`crates/stratum-controller/src/api/context.rs:122`).

**Why it is this way.** The contract says a repeated signed request is matched by event ID before any token, freshness or already-bound check, so a resend after a lost response returns the stored result (`docs/expectations/step-1.md:153`), and that challenge and claim after binding authenticate first and answer 409 to the administrator (`docs/expectations/step-1.md:150`). The claim body carries its nonce in the role other mutating bodies give `operation_id`, so the claim mutation carries no operation ID (`crates/stratum-store/src/mutation.rs:81`).

**Invariant:** the URL a claim signature must cover is the request context's origin followed by its path (`crates/stratum-controller/src/api/context.rs:56`); on the loopback API the origin is `http://` followed by the validated `Host` (`crates/stratum-controller/src/api/policy.rs:137`), never taken from the token, and the verifier compares it with the event's `u` tag exactly (`crates/stratum-node-core/src/request.rs:548`), so a signature made for one node's port does not verify at another.

## FLOW-01.6 The store transaction and what each refusal becomes

> **Superseded** by FLOW-01.10 at ba06669 (frozen at d93cefc).

```mermaid
flowchart TB
    T["one immediate write transaction<br/>crates/stratum-store/src/store.rs:602"]
    R0{"event ID seen?<br/>crates/stratum-store/src/store.rs:603"}
    RP["Replayed: stored response, nothing executes"]
    R1{"administrator bound?<br/>crates/stratum-store/src/store.rs:609"}
    R2{"token presented?<br/>crates/stratum-store/src/store.rs:612"}
    R3{"digest matches, constant time?<br/>crates/stratum-store/src/store.rs:615"}
    R4{"challenge issued for this nonce?<br/>crates/stratum-store/src/store.rs:618"}
    R5{"challenge unexpired?<br/>crates/stratum-store/src/store.rs:619"}
    R6{"bytes identical to the issued body?<br/>crates/stratum-store/src/store.rs:622"}
    R7{"signer is the issued claimant?<br/>crates/stratum-store/src/store.rs:626"}
    R8{"body names the recorded node?<br/>crates/stratum-store/src/store.rs:629"}
    R9{"base revision is the head?<br/>crates/stratum-store/src/store.rs:633"}
    W["insert revision base+1 with stored text,<br/>bind stored claimant, delete token<br/>and every challenge, append audit,<br/>record response under event ID<br/>crates/stratum-store/src/store.rs:647"]
    C409a["409 already bound<br/>crates/stratum-controller/src/api/bootstrap.rs:36"]
    C401["401 token required<br/>crates/stratum-controller/src/api/bootstrap.rs:37"]
    C403["403 token, unknown challenge,<br/>body, claimant or node<br/>crates/stratum-controller/src/api/bootstrap.rs:38"]
    C409b["409 expired or stale base<br/>crates/stratum-controller/src/api/bootstrap.rs:42"]
    T --> R0
    R0 -- "yes" --> RP
    R0 -- "no" --> R1
    R1 -- "yes" --> C409a
    R1 -- "no" --> R2
    R2 -- "no" --> C401
    R2 -- "yes" --> R3
    R3 -- "no" --> C403
    R3 -- "yes" --> R4
    R4 -- "no" --> C403
    R4 -- "yes" --> R5
    R5 -- "no" --> C409b
    R5 -- "yes" --> R6
    R6 -- "no" --> C403
    R6 -- "yes" --> R7
    R7 -- "no" --> C403
    R7 -- "yes" --> R8
    R8 -- "no" --> C403
    R8 -- "yes" --> R9
    R9 -- "no" --> C409b
    R9 -- "yes" --> W
```

**What it shows.** The issuance check (byte equality with the stored challenge) happens inside the same transaction as the writes. The administrator and the configuration text written are the stored claimant and the stored text, never values from the request.

**Why it is this way.** `ClaimBody`'s own documentation lays out this procedure for any server (`crates/stratum-node-core/src/claim.rs:55`); the store implements steps 3 to 5 inside one transaction so a failed audit insert rolls everything back (`crates/stratum-store/src/store.rs:635`). Deleting every challenge, not just the claimed one, closes the bootstrap surface completely once bound (`crates/stratum-store/src/store.rs:665`).

**Invariant:** nothing committed comes from an unsigned parameter: the bound administrator is the issued body's claimant and the revision text is the challenge's stored text, whose digest is re-checked against the body (`crates/stratum-store/src/store.rs:640`, `crates/stratum-store/src/store.rs:644`).

**Invariant:** two concurrent valid claimants yield one administrator, because the bound check, the token check and the insert run in one immediate transaction and the token row is deleted in it (`crates/stratum-store/src/store.rs:609`, `crates/stratum-store/src/store.rs:664`).

**Open:** the contract's error-code list names 409 for "stale revision, already bound, operation conflict" (`docs/expectations/step-1.md:140`) and E1.7 requires an expired challenge to fail (`docs/expectations/step-1.md:49`) without naming its status; the code answers 409 (`crates/stratum-controller/src/api/bootstrap.rs:42`). Is 409 the intended code for an expired challenge, or should it be 403 like an unknown one?

## FLOW-01.7 After the commit: token file, activation, projection

> **Superseded** by FLOW-01.11 at ba06669 (frozen at d93cefc).

```mermaid
sequenceDiagram
    autonumber
    participant HD as claim handler<br/>crates/stratum-controller/src/api/bootstrap.rs:126
    participant TK as token remove<br/>crates/stratum-controller/src/token.rs:161
    participant ST as Store set_active_revision<br/>crates/stratum-store/src/store.rs:820
    participant BT as next boot<br/>crates/stratum-controller/src/boot.rs:133
    HD->>TK: remove the token file and sync the directory (crates/stratum-controller/src/api/bootstrap.rs:166)
    TK-->>HD: a failure is only logged (crates/stratum-controller/src/api/bootstrap.rs:167)
    HD->>ST: activate revision 1 in its own transaction (crates/stratum-controller/src/api/bootstrap.rs:169)
    ST-->>HD: ok, or an error that marks readiness degraded (crates/stratum-controller/src/api/bootstrap.rs:177)
    HD->>HD: project stratum.toml from the stored text either way (crates/stratum-controller/src/api/bootstrap.rs:182)
    HD->>HD: running config becomes revision 1 only if activated (crates/stratum-controller/src/api/bootstrap.rs:183)
    BT->>BT: token ensure deletes any surviving file once bound (crates/stratum-controller/src/token.rs:119)
    BT->>BT: head above active is activated at start (crates/stratum-controller/src/boot.rs:162)
```

**What it shows.** Three side effects follow the commit and none is inside it: deleting the token file, activating revision 1, and writing the projection. Each failure degrades or logs, and the next start repairs what was left.

**Why it is this way.** The round-3 review (A11) found that a failed activation still swapped in the new running configuration; the handler now keeps the running configuration consistent with the store's active marker and reports `degraded` until a restart activates the head (`crates/stratum-controller/src/api/bootstrap.rs:120`). Moving activation into the claim transaction was deliberately not done.

**Debt:** a token file whose removal fails after the commit stays on disk until the next start (`crates/stratum-controller/src/api/bootstrap.rs:167`, `crates/stratum-controller/src/token.rs:119`); it can no longer bind anything, because its digest row was deleted in the claim transaction (`crates/stratum-store/src/store.rs:664`), but it is still a readable secret-shaped file the contract says is "removed once the claim commits" (`docs/expectations/step-1.md:155`).

**Invariant:** the stored claim response is returned on every later resend whatever happened after the commit, because it was recorded in the claim transaction (`crates/stratum-store/src/store.rs:685`).

## FLOW-01.8 A lost response, and the resume file

```mermaid
sequenceDiagram
    autonumber
    participant CL as setup<br/>crates/stratum-node-cli/src/setup.rs:77
    participant RF as ResumeRecord<br/>crates/stratum-node-cli/src/resume.rs:47
    participant ND as claim route<br/>crates/stratum-controller/src/api/bootstrap.rs:126
    CL->>RF: save URL, signed header, token and body, new 0600 file (crates/stratum-node-cli/src/setup.rs:181)
    CL->>ND: send the claim (crates/stratum-node-cli/src/setup.rs:186)
    ND--xCL: response lost after the commit
    CL->>CL: keep the resume file after a transport or 5xx failure (crates/stratum-node-cli/src/setup.rs:270)
    CL->>CL: rerun finds the resume file and skips steps 1 to 6 (crates/stratum-node-cli/src/setup.rs:84)
    CL->>CL: same URL, same claimant, pinned node if given (crates/stratum-node-cli/src/setup.rs:203)
    CL->>ND: resend the saved request byte for byte (crates/stratum-node-cli/src/setup.rs:242)
    ND-->>CL: stored response for that event ID (crates/stratum-controller/src/api/bootstrap.rs:130)
    CL->>CL: check administrator and node, delete the resume file (crates/stratum-node-cli/src/setup.rs:286)
```

**What it shows.** The client saves the signed request before sending it. A rerun after a lost response resends the identical bytes, and the node answers from the replay table even though the token file and the challenge are gone and the signature may be older than 60 seconds.

**Why it is this way.** E1.8 requires that a client whose response was lost can repeat the same signed request and receive the stored result (`docs/expectations/step-1.md:50`). The token is saved with the request because the node deletes its token file at commit (`crates/stratum-node-cli/src/resume.rs:21`). A 4xx deletes the resume file, since the identical request can never turn into a success (`crates/stratum-node-cli/src/setup.rs:274`).

**Debt:** the resume file holds the bootstrap token in plain text next to the operator's key file (`crates/stratum-node-cli/src/resume.rs:52`), protected only by its `0600` mode (`crates/stratum-node-cli/src/resume.rs:45`), until a success or a 4xx deletes it.

## FLOW-01.9 The claim in one picture, with the signer behind it

```mermaid
flowchart TB
    Z["boot settles the node key with the signer,<br/>then records the node DID<br/>crates/stratum-controller/src/boot.rs:321"]
    A["boot writes 0600 token file<br/>while no administrator is bound<br/>crates/stratum-controller/src/token.rs:125"]
    B["operator reads the token file<br/>crates/stratum-node-cli/src/token.rs:58"]
    C["client derives the initial config from the seed<br/>and compares the node's preview<br/>crates/stratum-node-cli/src/setup.rs:129"]
    D["node validates the config, then issues<br/>the claim body and stores it<br/>crates/stratum-controller/src/api/bootstrap.rs:95"]
    E["client checks the body against its own text<br/>crates/stratum-node-cli/src/setup.rs:159"]
    F["client signs the body verbatim<br/>crates/stratum-node-cli/src/setup.rs:174"]
    G["node verifies the signed request<br/>crates/stratum-controller/src/api/context.rs:110"]
    H["store transaction: bind, revision 1,<br/>delete token and challenges, audit, replay row<br/>crates/stratum-store/src/store.rs:737"]
    I["after commit: remove token file,<br/>activate revision 1, project stratum.toml<br/>crates/stratum-controller/src/api/bootstrap.rs:166"]
    Z --> A --> B --> C --> D --> E --> F --> G --> H --> I
```

**What it shows.** Ten steps from an unclaimed volume to a bound node. Three parties do work: the controller (signer settlement, token, challenge, verification, post-commit steps), the store (the single transaction) and the client (local checks and signing). The node DID the claim body names comes from the signer, not from a key file the controller holds; FLOW-05 draws that custody and FLOW-06 the processes around it.

**Why it is this way.** The contract makes bootstrap need entitlement (the token file) as well as a key (`docs/expectations/step-1.md:31`), and makes the claim body the only thing signed and the only source of committed values (`docs/expectations/step-1.md:32`). The claim, the first revision, token consumption and the audit record commit together, and activating revision 1 is a separate step straight after (`docs/expectations/step-1.md:50`, `docs/expectations/step-1.md:148`), which is what the code does: the store transaction ends at `crates/stratum-store/src/store.rs:737` and the handler activates afterwards (`crates/stratum-controller/src/api/bootstrap.rs:169`). The client-side recomputation was added after the round-3 review (`docs/expectations/step-1.md:108`). Members, invitations and their later lifecycle start after this claim (FLOW-04).

**Invariant:** a failed activation never undoes the claim: the handler records `activation` as degraded and keeps the running configuration that matches the store's active marker (`crates/stratum-controller/src/api/bootstrap.rs:177`, `crates/stratum-controller/src/api/bootstrap.rs:183`), and the next start activates the head (`crates/stratum-controller/src/boot.rs:358`).

**Drift (contract vs code):** the contract's file-layout paragraph still says the node key is `<state_dir>/node-key` (`docs/expectations/step-1.md:157`), but the controller now refuses to start while any version 1 key file remains in the state directory (`crates/stratum-controller/src/boot.rs:309`, `crates/stratum-controller/src/boot.rs:311`) and takes the node key from the signer (`crates/stratum-controller/src/boot.rs:406`), as Step 3b-1 requires (`docs/expectations/step-3b.md:599`).


## FLOW-01.10 The store transaction and what each refusal becomes, as shipped

```mermaid
flowchart TB
    T["one immediate write transaction<br/>crates/stratum-store/src/store.rs:653"]
    R0{"event ID seen?<br/>crates/stratum-store/src/store.rs:654"}
    RP["Replayed: stored response, nothing executes"]
    R1{"administrator bound?<br/>crates/stratum-store/src/store.rs:660"}
    R2{"token presented?<br/>crates/stratum-store/src/store.rs:663"}
    R3{"digest matches, constant time?<br/>crates/stratum-store/src/store.rs:666"}
    R4{"challenge issued for this nonce?<br/>crates/stratum-store/src/store.rs:669"}
    R5{"challenge unexpired?<br/>crates/stratum-store/src/store.rs:670"}
    R6{"bytes identical to the issued body?<br/>crates/stratum-store/src/store.rs:673"}
    R7{"signer is the issued claimant?<br/>crates/stratum-store/src/store.rs:677"}
    R8{"body names the recorded node?<br/>crates/stratum-store/src/store.rs:680"}
    R9{"base revision is the head?<br/>crates/stratum-store/src/store.rs:684"}
    W["insert revision base+1 with stored text,<br/>bind stored claimant, delete token<br/>and every challenge, append audit,<br/>record response under event ID<br/>crates/stratum-store/src/store.rs:698"]
    C409a["409 already bound<br/>crates/stratum-controller/src/api/bootstrap.rs:36"]
    C401["401 token required<br/>crates/stratum-controller/src/api/bootstrap.rs:37"]
    C403["403 token, unknown challenge,<br/>body, claimant or node<br/>crates/stratum-controller/src/api/bootstrap.rs:38"]
    C409b["409 expired or stale base<br/>crates/stratum-controller/src/api/bootstrap.rs:42"]
    T --> R0
    R0 -- "yes" --> RP
    R0 -- "no" --> R1
    R1 -- "yes" --> C409a
    R1 -- "no" --> R2
    R2 -- "no" --> C401
    R2 -- "yes" --> R3
    R3 -- "no" --> C403
    R3 -- "yes" --> R4
    R4 -- "no" --> C403
    R4 -- "yes" --> R5
    R5 -- "no" --> C409b
    R5 -- "yes" --> R6
    R6 -- "no" --> C403
    R6 -- "yes" --> R7
    R7 -- "no" --> C403
    R7 -- "yes" --> R8
    R8 -- "no" --> C403
    R8 -- "yes" --> R9
    R9 -- "no" --> C409b
    R9 -- "yes" --> W
```

**What it shows.** The issuance check (byte equality with the stored challenge) happens inside the same transaction as the writes. The administrator and the configuration text written are the stored claimant and the stored text, never values from the request. An expired challenge and a stale base both answer 409; every other refusal that is not a missing token or an existing binding is 403.

**Why it is this way.** `ClaimBody`'s own documentation lays out this procedure for any server (`crates/stratum-node-core/src/claim.rs:55`); the store implements steps 3 to 5 inside one transaction so a failed audit insert rolls everything back (`crates/stratum-store/src/store.rs:635`). Deleting every challenge, not just the claimed one, closes the bootstrap surface completely once bound (`crates/stratum-store/src/store.rs:716`). The contract fixes the status for an expired challenge at 409, with a base revision ahead of the head (`docs/expectations/step-1.md:151`), and lists 409 among the error codes (`docs/expectations/step-1.md:140`).

**Invariant:** nothing committed comes from an unsigned parameter: the bound administrator is the issued body's claimant and the revision text is the challenge's stored text, whose digest is re-checked against the body (`crates/stratum-store/src/store.rs:691`, `crates/stratum-store/src/store.rs:695`).

**Invariant:** two concurrent valid claimants yield one administrator, because the bound check, the token check and the insert run in one immediate transaction and the token row is deleted in it (`crates/stratum-store/src/store.rs:660`, `crates/stratum-store/src/store.rs:715`).


## FLOW-01.11 After the commit: token file, activation, projection, as shipped

```mermaid
sequenceDiagram
    autonumber
    participant HD as claim handler<br/>crates/stratum-controller/src/api/bootstrap.rs:126
    participant TK as token remove<br/>crates/stratum-controller/src/token.rs:161
    participant ST as Store set_active_revision<br/>crates/stratum-store/src/store.rs:871
    participant PJ as project<br/>crates/stratum-controller/src/api/bootstrap.rs:201
    participant BT as next boot<br/>crates/stratum-controller/src/boot.rs:283
    HD->>TK: remove the token file and sync the directory (crates/stratum-controller/src/api/bootstrap.rs:166)
    TK-->>HD: a failure is only logged (crates/stratum-controller/src/api/bootstrap.rs:167)
    HD->>ST: activate revision 1 in its own transaction (crates/stratum-controller/src/api/bootstrap.rs:169)
    ST-->>HD: ok, or an error that marks readiness degraded (crates/stratum-controller/src/api/bootstrap.rs:177)
    HD->>PJ: project stratum.toml from the stored text either way (crates/stratum-controller/src/api/bootstrap.rs:182)
    PJ->>PJ: with pods, write canonical-origin to the control directory when the text sets one (crates/stratum-controller/src/api/bootstrap.rs:215)
    PJ->>PJ: bump the directory so the gate sees the change (crates/stratum-controller/src/api/bootstrap.rs:225)
    HD->>HD: running config becomes revision 1 only if activated, clearing any held revision (crates/stratum-controller/src/api/bootstrap.rs:184)
    BT->>BT: token ensure deletes any surviving file once bound (crates/stratum-controller/src/token.rs:119)
    BT->>BT: head above active is activated at start (crates/stratum-controller/src/boot.rs:358)
```

**What it shows.** Three side effects follow the commit and none is inside it: deleting the token file, activating revision 1, and writing the projection, which on a node with pods also writes the canonical origin the pod launcher waits for (NODE-05) and wakes the gate's directory. Each failure degrades or logs, and the next start repairs what was left. Adopting the committed document goes through `Runtime::run`, which sets the running configuration and drops any held revision (`crates/stratum-controller/src/boot.rs:134`).

**Why it is this way.** The round-3 review (A11) found that a failed activation still swapped in the new running configuration; the handler now keeps the running configuration consistent with the store's active marker and reports `degraded` until a restart activates the head (`crates/stratum-controller/src/api/bootstrap.rs:120`). Moving activation into the claim transaction was deliberately not done, and the contract records the separate step (`docs/expectations/step-1.md:50`). The contract also treats the token file as tidying: the token is spent by the commit deleting its stored digest, the file is removed once the claim commits, and a failure to remove it is logged, not fatal (`docs/expectations/step-1.md:157`).

**Invariant:** the stored claim response is returned on every later resend whatever happened after the commit, because it was recorded in the claim transaction (`crates/stratum-store/src/store.rs:736`).

**Invariant:** a token file that survives a failed removal can no longer bind anything, because its digest row was deleted in the claim transaction (`crates/stratum-store/src/store.rs:715`) and the next start deletes the file (`crates/stratum-controller/src/token.rs:119`).
