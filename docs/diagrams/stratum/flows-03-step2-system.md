---
id: FLOW-03
title: Step 2 end to end, admission, quiesced backup, offline restore, deployment
area: stratum
governing: [../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md]
adrs: [D03, D04, D06, D08, D14]
sources:
  - ../stratum/crates/stratum-store/src/membership.rs
  - ../stratum/crates/stratum-store/src/schema.rs
  - ../stratum/crates/stratum-store/src/store.rs
  - ../stratum/crates/stratum-node-core/src/admission.rs
  - ../stratum/crates/stratum-signer/src/export.rs
  - ../stratum/crates/stratum-controller/src/api/tenant.rs
  - ../stratum/crates/stratum-controller/src/api/members.rs
  - ../stratum/crates/stratum-controller/src/api/admin.rs
  - ../stratum/crates/stratum-controller/src/api/context.rs
  - ../stratum/crates/stratum-controller/src/api/gate.rs
  - ../stratum/crates/stratum-controller/src/api/public.rs
  - ../stratum/crates/stratum-controller/src/reconcile.rs
  - ../stratum/crates/stratum-controller/src/pod.rs
  - ../stratum/crates/stratum-controller/src/sockets.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-controller/src/directory.rs
  - ../stratum/crates/stratum-controller/src/backup.rs
  - ../stratum/crates/stratum-controller/src/podarchive.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-gate/src/directory.rs
  - ../stratum/crates/stratum-gate/src/poller.rs
  - ../stratum/crates/stratum-node-cli/src/join.rs
  - ../stratum/crates/stratum-node-cli/src/gate.rs
  - ../stratum/crates/stratum-node-cli/src/session.rs
  - ../stratum/docs/evidence/step-2/e2e-build.md
  - ../stratum/docs/evidence/step-2/review-fixes-controller.md
  - ../stratum/deploy/compose.yml
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/05-membership-admission-and-pod-provisioning.md` (ND-05) and `docs/diagrams/node/07-backup-restore-purge-and-archive.md` (ND-07)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

Step 2 adds tenants to the node. An administrator invites a `did:nostr`, the invitee redeems the invitation through the gate, the controller asks the pod server to create the pod, and the invitee writes and reads a probe before stating that the pod works. Backup grows to cover every pod, which needs the gate's cooperation, and restore grows to install the pods with the state. This topic follows those four paths across the client (`crates/stratum-node-cli/src/join.rs:117`), the gate (`crates/stratum-gate/src/handler.rs:895`), the controller's tenant and gate sockets (`crates/stratum-controller/src/api/tenant.rs:324`, `crates/stratum-controller/src/api/gate.rs:292`), the store (`crates/stratum-store/src/membership.rs:692`) and the pod server, and ends with the deployment the contract specifies and the Compose project that ships it (`deploy/compose.yml:1`).

The contract is `docs/expectations/step-2.md`: the membership states (`docs/expectations/step-2.md:98`), E2.2 to E2.8 for admission, E2.22 to E2.25 for backup and restore, the wire shapes (`docs/expectations/step-2.md:133`) and the deployment paragraph (`docs/expectations/step-2.md:180`). ADR D03 owns admission, D04 the gate and pod authority, D06 the transaction and reconcile rule, D08 backup and restore, and D14 the post-quantum recipient rule (`docs/design/ADR.md:9`, `docs/design/ADR.md:10`, `docs/design/ADR.md:12`, `docs/design/ADR.md:14`, `docs/design/ADR.md:46`).

Step 3 changes the code under every path here without changing the path. Admission and the reconciler now also handle a returning key's next generation and refuse a suspended signer (FLOW-04); a backup now takes its keystore export and its manifest signature from the signer process and compares the keys with the snapshot (FLOW-02, FLOW-05); restore installs the keystore and brings every application key back disabled; and the Compose project gains the signer and its volumes (FLOW-06).

Not covered: the gate's own request decisions beyond the points where it meets admission and backup (the gate has its own topic), the pod server's internals, tenant pod export (E2.21), the suspended and removed states and the per-member archive (FLOW-04), key custody (FLOW-05), the Step 3 process layout (FLOW-06), and the keystore side of backup and restore (FLOW-02).

## For the business

A node holds several people's private storage. The administrator invites one named identity at a time, with an expiry, and can withdraw an invitation that has not been used. The invitee runs one command; it shows them exactly what the operator can see (the notice), asks them to agree, and only after their pod has been created, a test file has been written to it and read back, and their profile card is in place does it mark them as a full member. If the node's answer is lost on the way, running the same command again finishes the job and never admits anyone twice. The node holds a set number of members, and the last place cannot be given to two people at once. What happens to a member who is suspended or removed, and to a key that returns, is FLOW-04.

A backup includes everyone's files, encrypted to the operator's recovery keys. To make it consistent the node briefly refuses new writes to pods while it copies; reading carries on. If it cannot be sure the gate has stopped writing, it refuses to make the backup rather than make a doubtful one. Restoring is a deliberate act with everything stopped, into empty storage, and it is meant to install everything or nothing; every application key comes back switched off. Two costs are known: the write pause lasts as long as the whole backup takes, and a crash at the wrong instant during restore can leave pod files in place with no node state beside them.

## FLOW-03.1 Invitation and membership states

```mermaid
stateDiagram-v2
    [*] --> issued: administrator issues
    issued --> redeemed: invitee redeems
    issued --> revoked: administrator revokes
    issued --> expired: expiry time passes
    [*] --> reserved: redemption commits
    reserved --> provisioned: pod server created the pod
    provisioned --> active: owner confirms
    reserved --> cancelled: administrator cancels
    note right of issued
        INSERT crates/stratum-store/src/membership.rs:516
        called at crates/stratum-controller/src/api/members.rs:258
    end note
    note right of redeemed
        UPDATE crates/stratum-store/src/membership.rs:757
        called at crates/stratum-controller/src/api/tenant.rs:207
    end note
    note right of revoked
        UPDATE crates/stratum-store/src/membership.rs:594
        called at crates/stratum-controller/src/api/members.rs:311
    end note
    note right of expired
        derived on read, never stored, crates/stratum-store/src/membership.rs:159
        the column cannot hold it, crates/stratum-store/src/schema.rs:151
    end note
    note right of reserved
        INSERT crates/stratum-store/src/membership.rs:1289
        same transaction as the redemption, crates/stratum-controller/src/api/tenant.rs:207
    end note
    note right of provisioned
        UPDATE crates/stratum-store/src/membership.rs:1342
        from the reconciler, crates/stratum-controller/src/reconcile.rs:225
        or repair, crates/stratum-controller/src/api/members.rs:498
    end note
    note right of active
        UPDATE crates/stratum-store/src/membership.rs:935
        called at crates/stratum-controller/src/api/tenant.rs:286
        suspended and removed leave from here, see FLOW-04
    end note
    note right of cancelled
        UPDATE crates/stratum-store/src/membership.rs:1015
        called at crates/stratum-controller/src/api/members.rs:421
    end note
```

**What it shows.** Two machines. An invitation is stored `issued`, `redeemed` or `revoked`; `expired` is what an `issued` invitation reads as from its expiry time on. A membership starts `reserved` in the same transaction that marks its invitation `redeemed`, and the four forward moves drawn are the Step 2 ones. A member can also leave `provisioned`, `active` and the other live states for `suspended` or `removed`, and a `cancelled` or `removed` key can be readmitted as `reserved` under its next generation; those moves are FLOW-04 and are not drawn here.

**Why it is this way.** The contract lists the four invitation states and the four membership states (`docs/expectations/step-2.md:66`, `docs/expectations/step-2.md:98`). The four forward moves drawn belong to the reconciler, a repair, the owner's confirmation and an administrator's cancel, and each is its own store method with its own audit record (`crates/stratum-store/src/membership.rs:822`, `crates/stratum-store/src/membership.rs:1079`, `crates/stratum-store/src/membership.rs:904`, `crates/stratum-store/src/membership.rs:984`).

**Invariant:** an identity holds at most one membership row: `member.did` is the primary key (`crates/stratum-store/src/schema.rs:158`), and a redemption by an identity that already holds a live membership returns that row and consumes nothing (`crates/stratum-store/src/membership.rs:713`, `crates/stratum-store/src/membership.rs:715`). Only a `removed` or `cancelled` key's row is reset, to `reserved` under the next generation (`crates/stratum-store/src/membership.rs:1305`, `crates/stratum-store/src/membership.rs:1314`).

**Invariant:** a cancelled member holds no slot and the redeemed invitation stays redeemed: capacity counts only the states that hold a slot (`crates/stratum-store/src/membership.rs:407`, `crates/stratum-node-core/src/admission.rs:430`), and the cancel statement moves the member row and revokes the key's other unredeemed invitations (`crates/stratum-store/src/membership.rs:1015`, `crates/stratum-store/src/membership.rs:1023`).

**Tension (scope):** the contract describes `active` as the owner's statement that a read and a write worked (`docs/expectations/step-2.md:102`), and the confirm transaction accepts that statement on the strength of the signature and the operation ID alone, with no evidence of a probe (`crates/stratum-store/src/membership.rs:935`). The contract states this on purpose, because the controller holds no tenant key and has no pod access (`docs/expectations/step-2.md:195`).

## FLOW-03.2 Admission end to end

```mermaid
sequenceDiagram
    autonumber
    participant CL as join<br/>crates/stratum-node-cli/src/join.rs:117
    participant GT as gate admission<br/>crates/stratum-gate/src/handler.rs:895
    participant TR as tenant redeem<br/>crates/stratum-controller/src/api/tenant.rs:170
    participant ST as Store redeem<br/>crates/stratum-store/src/membership.rs:692
    participant RC as reconciler run<br/>crates/stratum-controller/src/reconcile.rs:71
    participant PC as PodClient provision<br/>crates/stratum-controller/src/pod.rs:124
    participant PS as pod server
    CL->>GT: GET notice, unsigned (crates/stratum-node-cli/src/join.rs:372)
    GT->>TR: forward over the tenant socket (crates/stratum-gate/src/handler.rs:973)
    TR-->>CL: node, origin, notice, hash (crates/stratum-controller/src/api/tenant.rs:106)
    CL->>CL: node, origin, notice hash must match (crates/stratum-node-cli/src/join.rs:374)
    CL->>GT: GET operation, 403 or 404 means no member (crates/stratum-node-cli/src/join.rs:425)
    CL->>GT: POST redeem, signed (crates/stratum-node-cli/src/join.rs:244)
    GT->>GT: refuse an application key, then rate limit and body limit (crates/stratum-gate/src/handler.rs:907, crates/stratum-gate/src/handler.rs:918)
    GT->>TR: forward, Host set to canonical (crates/stratum-gate/src/handler.rs:970)
    TR->>TR: refuse a suspended signer before any stored response (crates/stratum-controller/src/api/tenant.rs:172)
    TR->>ST: verify, check claim, redeem (crates/stratum-controller/src/api/tenant.rs:207)
    ST-->>TR: reserved, response stored (crates/stratum-store/src/membership.rs:796)
    TR->>RC: wake the reconciler (crates/stratum-controller/src/api/tenant.rs:216)
    TR-->>CL: 200 operation ID, reserved (crates/stratum-controller/src/api/tenant.rs:208)
    RC->>PC: provision the reserved member (crates/stratum-controller/src/reconcile.rs:209)
    PC->>PS: POST /_admin/provision/pk, admin key (crates/stratum-controller/src/pod.rs:125)
    PS-->>PC: 200 podUrl (crates/stratum-controller/src/pod.rs:136)
    PC->>PC: podUrl must equal origin/pods/pk/ (crates/stratum-controller/src/pod.rs:140)
    RC->>ST: mark provisioned, one audit record (crates/stratum-controller/src/reconcile.rs:225)
    CL->>GT: poll GET operation until provisioned (crates/stratum-node-cli/src/join.rs:288)
    CL->>GT: PUT probe, GET it back, DELETE it (crates/stratum-node-cli/src/join.rs:330)
    GT->>PS: a provisioned owner reaches only their own pod (crates/stratum-gate/src/directory.rs:321)
    CL->>GT: make sure the profile card exists (crates/stratum-node-cli/src/join.rs:157)
    CL->>GT: POST confirm, signed (crates/stratum-node-cli/src/join.rs:173)
    GT->>TR: forward over the tenant socket (crates/stratum-gate/src/handler.rs:973)
    TR->>ST: provisioned becomes active (crates/stratum-controller/src/api/tenant.rs:286)
    TR-->>CL: 200 did, active, pod URL (crates/stratum-controller/src/api/tenant.rs:277)
```

**What it shows.** Six parties and two clocks. The synchronous path is notice, redeem and confirm, each through the gate and the tenant socket. The provisioning path runs on its own: the redemption wakes the reconciler, which calls the pod server once and records the result; the client polls the operation until it reads `provisioned`, writes and reads a probe in its own pod, makes sure its profile card exists, and confirms.

**Why it is this way.** The gate forwards admission requests unparsed beyond its grammar, rate and size checks and leaves authentication to the tenant socket (`docs/expectations/step-2.md:131`); the tenant socket verifies against `<canonical origin><path>` whatever `Host` says (`crates/stratum-controller/src/api/tenant.rs:7`). The pod server is called only by the controller with the admin key, which the gate never holds (`docs/expectations/step-2.md:83`). Both the sockets are bound under a private name, set to mode `0600` and renamed into place (`crates/stratum-controller/src/sockets.rs:57`).

**Invariant:** until the gate has a directory it does not know the canonical origin, so it answers 503 to every request, admission routes included (`crates/stratum-gate/src/handler.rs:520`, `docs/expectations/step-2.md:127`).

**Invariant:** the client accepts a pod URL only if it is exactly `<origin>/pods/<its key>/`, or empty while still `reserved` (`crates/stratum-node-cli/src/join.rs:455`, `crates/stratum-node-cli/src/join.rs:456`), and the controller checks the same string on its side before it records `provisioned` (`crates/stratum-controller/src/pod.rs:140`).

**Invariant:** an application key is never admitted on an admission route: the gate refuses it before any forwarding (`crates/stratum-gate/src/handler.rs:907`, `crates/stratum-gate/src/handler.rs:911`).

**Drift (E2.27 vs client):** the contract says `join` writes and reads the probe before it confirms (`docs/expectations/step-2.md:92`); the client also deletes the probe, and a failed delete aborts the join before the confirm request is sent (`crates/stratum-node-cli/src/join.rs:355`, `crates/stratum-node-cli/src/join.rs:360`). A pod that accepts a write and a read but refuses the delete can never be confirmed through this client.

**Open:** a `GET` of the operation is not single-use at the controller: two identical signed requests in the same second are one event, and a replayed event is answered 200 again (`docs/evidence/step-2/e2e-build.md:71`), unlike a replayed pod request, which the gate refuses with 401 (`docs/evidence/step-2/e2e-build.md:68`). Nothing in the contract says whether a replayed read of a member's own operation is acceptable.

## FLOW-03.3 The redemption order and its transaction

```mermaid
flowchart TB
    IN["POST redeem, signed, claim body<br/>crates/stratum-controller/src/api/tenant.rs:170"]
    SU{"signer is a suspended member?<br/>crates/stratum-controller/src/api/tenant.rs:172"}
    V{"signature and time valid?<br/>crates/stratum-controller/src/api/context.rs:110"}
    V2{"time out of window: valid at the event's<br/>own time and a response stored?<br/>crates/stratum-controller/src/api/context.rs:122"}
    SR{"a response is stored<br/>for this event ID?<br/>crates/stratum-controller/src/api/context.rs:113"}
    STO["return the stored response,<br/>nothing else is checked<br/>crates/stratum-controller/src/api/context.rs:114"]
    CLM{"claim parses, names this node,<br/>the signer and the notice hash?<br/>crates/stratum-controller/src/api/tenant.rs:180"}
    TX["BEGIN IMMEDIATE<br/>crates/stratum-store/src/store.rs:354"]
    SR2{"stored response again,<br/>inside the transaction?<br/>crates/stratum-store/src/membership.rs:710"}
    EM{"signer holds a live membership?<br/>crates/stratum-store/src/membership.rs:713"}
    IT{"invitations enabled?<br/>crates/stratum-store/src/membership.rs:719"}
    IV{"invitation exists and<br/>names the signer?<br/>crates/stratum-store/src/membership.rs:722"}
    IS{"issued and not expired?<br/>crates/stratum-store/src/membership.rs:727"}
    GN{"invitation generation is the one this<br/>redemption creates, old pod data gone? FLOW-04<br/>crates/stratum-store/src/membership.rs:740"}
    CAP{"slots used below max_tenants?<br/>crates/stratum-store/src/membership.rs:749"}
    WR["consume invitation, insert the member as reserved<br/>or reset a departed key's row, append member.reserved,<br/>store the response under the event ID, commit<br/>crates/stratum-store/src/membership.rs:757"]
    OK["200 operation ID, did, reserved, pod URL"]
    R401["401 refused<br/>crates/stratum-controller/src/api/context.rs:129"]
    RCL["400 or 403, claim refused<br/>crates/stratum-controller/src/api/tenant.rs:118"]
    RM["200 the existing membership,<br/>nothing consumed<br/>crates/stratum-controller/src/api/tenant.rs:221"]
    RD["403 invitations_disabled<br/>crates/stratum-controller/src/api/tenant.rs:133"]
    RU["403 invitation_refused, one body<br/>for everyone but the invitee<br/>crates/stratum-controller/src/api/tenant.rs:134"]
    RI["403 invitation_refused, the invitee is told<br/>expired, revoked or used<br/>crates/stratum-controller/src/api/tenant.rs:137"]
    RC["409 capacity_exhausted,<br/>invitation still issued<br/>crates/stratum-controller/src/api/tenant.rs:140"]
    RS["403 suspended<br/>crates/stratum-controller/src/api/tenant.rs:141"]
    RG["403 or conflict, wrong generation<br/>or pod data present<br/>crates/stratum-controller/src/api/tenant.rs:142"]
    IN --> SU
    SU -- "yes" --> RS
    SU -- "no" --> V
    V -- "valid" --> SR
    V -- "too old or too far ahead" --> V2
    V -- "any other failure" --> R401
    V2 -- "yes" --> STO
    V2 -- "no" --> R401
    SR -- "yes" --> STO
    SR -- "no" --> CLM
    CLM -- "no" --> RCL
    CLM -- "yes" --> TX --> SR2
    SR2 -- "yes" --> STO
    SR2 -- "no" --> EM
    EM -- "yes" --> RM
    EM -- "no" --> IT
    IT -- "no" --> RD
    IT -- "yes" --> IV
    IV -- "no" --> RU
    IV -- "yes" --> IS
    IS -- "no" --> RI
    IS -- "yes" --> GN
    GN -- "no" --> RG
    GN -- "yes" --> CAP
    CAP -- "no" --> RC
    CAP -- "yes" --> WR --> OK
```

**What it shows.** A suspended signer is refused first, before any stored response is looked up. After that, a resent redemption is answered from the stored response before any freshness, invitation or capacity decision, even when its time is now out of window. A first redemption passes the claim checks outside the store, then runs the invitation, generation and capacity decisions inside one immediate transaction. The writes are one transaction: the invitation becomes `redeemed`, the member row is inserted `reserved` carrying its provisioning operation ID, the audit record is appended and the response is stored. A first-time key is generation 1; the generation and pod data checks matter only for a returning key (FLOW-04).

**Why it is this way.** E2.5 fixes the order and E2.2 the effects (`docs/expectations/step-2.md:70`, `docs/expectations/step-2.md:67`); the contract change that dropped the redemption challenge makes the signed request the proof of possession and of freshness (`docs/expectations/step-2.md:203`), and the one that moved the stored-response lookup first resolved a contradiction between E2.3 and E2.5 (`docs/expectations/step-2.md:204`). The suspended refusal sits ahead of that lookup because Step 3a made a suspended key's resends refuse too (`crates/stratum-controller/src/api/context.rs:138`). SQLite serialises the immediate transactions, so two racing redemptions for the last slot cannot both pass the capacity count (`crates/stratum-store/src/membership.rs:749`, `docs/expectations/step-2.md:69`).

**Invariant:** every refusal inside the transaction rolls everything back, so a losing racer's invitation stays `issued` (`crates/stratum-store/src/membership.rs:685`, `docs/expectations/step-2.md:69`).

**Invariant:** only the invited identity is told why an invitation fails: an unknown invitation and a wrong signer share one refusal (`crates/stratum-controller/src/api/tenant.rs:134`), and the state-specific refusals are reached only after the signer is confirmed to be the invitee (`crates/stratum-store/src/membership.rs:724`).

**Drift (contract vs code, E2.2):** the contract lists six effects, among them "reserves a slot", "creates the membership as `reserved`" and "records the provisioning operation" (`docs/expectations/step-2.md:67`). The code has no separate slot or operation row: the slot is a count of member rows by state (`crates/stratum-store/src/membership.rs:1349`) and the provisioning operation ID is a column of the member row, kept outside the administrator's operation IDs (`crates/stratum-store/src/membership.rs:1289`, `crates/stratum-store/src/membership.rs:789`).

**Drift (ADR D03 vs contract):** D03 requires proof of possession through a "signed single-use challenge" (`docs/design/ADR.md:9`); the contract removed the challenge and the code has no challenge route (`docs/expectations/step-2.md:203`, `crates/stratum-controller/src/api/tenant.rs:324`).

## FLOW-03.4 The reconciler, and what cancel and repair share with it

```mermaid
flowchart TB
    A["reconciler task spawned at start<br/>crates/stratum-controller/src/server.rs:1046"]
    B["a committed redemption wakes it<br/>crates/stratum-controller/src/api/tenant.rs:216"]
    C["pass: list members, keep the reserved ones<br/>crates/stratum-controller/src/reconcile.rs:124"]
    D{"canonical origin set?<br/>crates/stratum-controller/src/reconcile.rs:141"}
    E["log a warning, no last_error recorded,<br/>retry later<br/>crates/stratum-controller/src/reconcile.rs:142"]
    F["writer lock, one member at a time<br/>crates/stratum-controller/src/reconcile.rs:152"]
    FR{"member read again under the lock:<br/>still reserved, same generation and operation?<br/>crates/stratum-controller/src/reconcile.rs:156"}
    G["POST /_admin/provision/pk, admin key header,<br/>once, no redirect<br/>crates/stratum-controller/src/pod.rs:125"]
    H{"status 200 and podUrl equals<br/>origin/pods/pk/?<br/>crates/stratum-controller/src/pod.rs:140"}
    I["mark_provisioned: reserved to provisioned,<br/>one audit record, last_error cleared<br/>crates/stratum-store/src/membership.rs:840"]
    J["bump the directory revision so the<br/>gate learns the member<br/>crates/stratum-controller/src/reconcile.rs:238"]
    K["record last_error on the member row,<br/>not audited<br/>crates/stratum-store/src/membership.rs:876"]
    L["wait doubles from 1 s, capped at 60 s,<br/>then pass again<br/>crates/stratum-controller/src/reconcile.rs:303"]
    M["cancel: same writer lock, then<br/>reserved to cancelled, slot released<br/>crates/stratum-controller/src/api/members.rs:416"]
    N["repair: same writer lock, member read again,<br/>provision again, then repair_member<br/>crates/stratum-controller/src/api/members.rs:475"]
    A --> C
    B --> C
    C --> D
    D -- "no" --> E --> L
    D -- "yes" --> F --> FR
    FR -- "no, skipped" --> C
    FR -- "yes" --> G --> H
    H -- "yes" --> I --> J
    H -- "no" --> K --> L
    L --> C
    M -- "waits for or holds" --> F
    N -- "waits for or holds" --> F
```

**What it shows.** The pod call and the store write are separate steps under one lock. Success records `provisioned` once; failure keeps the last error for the administrator's member list and the tenant's operation, and the delay between passes doubles to a ceiling of 60 s. Cancel and repair take the same lock, so neither runs while a provisioning call is in flight or a backup holds it. The reconciler lists members before it takes the lock, so once it holds the lock it reads each member again and skips one that a cancel, a repair, or a cancel followed by a new redemption has moved on; a failed read retries the pass (`crates/stratum-controller/src/reconcile.rs:153`, `crates/stratum-controller/src/reconcile.rs:50`, `crates/stratum-controller/src/reconcile.rs:159`). Repair likewise reads its member again under the lock (`crates/stratum-controller/src/api/members.rs:484`) and acts only on a member that may be provisioned (`crates/stratum-controller/src/api/members.rs:465`).

**Why it is this way.** D06 asks for intended changes to be persisted before external effects, reconciled by stable operation ID and retried boundedly (`docs/design/ADR.md:12`). E2.6 and E2.7 fix the URL check, the backoff and the crash case (`docs/expectations/step-2.md:71`, `docs/expectations/step-2.md:72`); the writer lock is E2.22's (`docs/expectations/step-2.md:87`). A pod directory created for a member who is then cancelled stays on disk, unreachable through the gate, until the administrator purges it after the grace period (`docs/expectations/step-2.md:105`, `crates/stratum-controller/src/main.rs:180`, `docs/expectations/step-3a.md:172`).

**Invariant:** a crash between the pod call and the store write records the transition once: the next start calls the admin route again, and a member already `provisioned` or `active` is left alone with no second audit record (`crates/stratum-store/src/membership.rs:835`, `crates/stratum-controller/src/reconcile.rs:22`).

**Invariant:** the provisioning call cannot be pointed at another host or redirected: the client uses plain HTTP to the configured upstream, no proxy, no redirects and no pooled connection (`crates/stratum-controller/src/pod.rs:107`).

**Invariant:** no pod call is made for a member cancelled while the call waited for the lock: both the reconciler and repair decide on a read taken under the writer lock (`crates/stratum-controller/src/reconcile.rs:158`, `crates/stratum-controller/src/api/members.rs:484`).

**Invariant:** a provisioning result lands only on the membership it was made for, because `mark_provisioned` requires the member's own operation ID (`crates/stratum-store/src/membership.rs:830`).

**Drift (E2.6 vs code):** the contract says the reconciler shows the last failure to the administrator and to that tenant (`docs/expectations/step-2.md:71`). When members are `reserved` but the canonical origin is not yet set, the reconciler only logs a warning and records nothing on the member (`crates/stratum-controller/src/reconcile.rs:141`, `crates/stratum-controller/src/reconcile.rs:142`), so the member list and the tenant's operation show `reserved` with no `last_error` (`crates/stratum-controller/src/api/members.rs:374`, `crates/stratum-controller/src/api/tenant.rs:242`). The pod call failures that are recorded do show (`crates/stratum-store/src/membership.rs:876`).

**Tension (scope):** E2.25 says repair restores a missing root ACL and leaves an existing one alone (`docs/expectations/step-2.md:90`). Nothing in this code writes an ACL: the behaviour belongs to the pod server's admin route and is stated in a comment (`crates/stratum-controller/src/api/members.rs:432`). It is exercised only against the real pod server (`docs/evidence/step-2/e2e-build.md:31`), and the node reports `degraded` for any pod server version other than the pinned one (`crates/stratum-controller/src/api/public.rs:54`, `crates/stratum-controller/src/pod.rs:25`).

## FLOW-03.5 A quiesced backup

```mermaid
sequenceDiagram
    autonumber
    participant CL as stratum backup<br/>crates/stratum-node-cli/src/session.rs:429
    participant BH as backup with pods<br/>crates/stratum-controller/src/api/admin.rs:282
    participant DR as Directory<br/>crates/stratum-controller/src/directory.rs:208
    participant GS as gate state report<br/>crates/stratum-gate/src/directory.rs:560
    participant BK as backup create<br/>crates/stratum-controller/src/backup.rs:377
    participant PA as pod archive write<br/>crates/stratum-controller/src/podarchive.rs:176
    CL->>BH: POST backup, signed, 15 minute allowance (crates/stratum-node-cli/src/session.rs:447)
    BH->>BH: signature, node, recipients, then release the core lock (crates/stratum-controller/src/api/admin.rs:273)
    BH->>BH: claim the one running backup or archive, a second gets 409 (crates/stratum-controller/src/api/admin.rs:290, crates/stratum-controller/src/api/admin.rs:291)
    BH->>BH: take the writer lock, so reconcile, repair and cancel wait (crates/stratum-controller/src/api/admin.rs:292)
    BH->>BH: finish the key reconcile with the signer if it has not run (crates/stratum-controller/src/api/admin.rs:293)
    BH->>DR: pause pod writes, new revision (crates/stratum-controller/src/api/admin.rs:312)
    GS->>DR: long poll reports boot ID, applied revision, drained, tainted (crates/stratum-gate/src/poller.rs:57)
    DR->>BH: wait_drained, same gate, pause applied, untainted, drained (crates/stratum-controller/src/directory.rs:766, crates/stratum-controller/src/directory.rs:770)
    alt no report in 90 s, another boot ID, or tainted
        BH-->>CL: 503 gate_unavailable, nothing written (crates/stratum-controller/src/api/admin.rs:328)
        BH->>DR: resume pod writes, by guard (crates/stratum-controller/src/api/admin.rs:445)
    else gate is drained
        BH->>BK: create from snapshot, signer, pod data dir (crates/stratum-controller/src/api/admin.rs:345)
        BK->>BK: snapshot beside the store, read its facts (crates/stratum-controller/src/backup.rs:410, crates/stratum-controller/src/backup.rs:411)
        BK->>BK: encrypt snapshot and configuration, remove the snapshot (crates/stratum-controller/src/backup.rs:418, crates/stratum-controller/src/backup.rs:424)
        BK->>BK: export the keystore through the signer and compare its keys with the snapshot (crates/stratum-controller/src/backup.rs:434, crates/stratum-controller/src/backup.rs:440)
        BK->>PA: tar, zstd and age to the configured recipients (crates/stratum-controller/src/backup.rs:459)
        BK->>BK: hash the files, sign manifest format 3 through the signer (crates/stratum-controller/src/backup.rs:470, crates/stratum-controller/src/backup.rs:479, crates/stratum-controller/src/backup.rs:491)
        BK->>DR: re-check the latest report (crates/stratum-controller/src/backup.rs:499)
        DR-->>BK: same gate, pause applied, drained, untainted? (crates/stratum-controller/src/directory.rs:709)
        alt the gate changed, stopped being drained, or is tainted
            BK->>BK: staging removed by its guard, nothing published (crates/stratum-controller/src/backup.rs:402)
            BH-->>CL: 503 gate_unavailable (crates/stratum-controller/src/api/admin.rs:373)
        else still quiet
            BK->>BK: rename staging into place (crates/stratum-controller/src/backup.rs:503)
            BH->>BH: record backup.created, or discard the directory (crates/stratum-controller/src/api/admin.rs:378)
        end
        BH->>DR: resume pod writes, by guard (crates/stratum-controller/src/api/admin.rs:445)
        BH-->>CL: 200 directory, manifest, checkpoint (crates/stratum-controller/src/api/admin.rs:408)
    end
```

**What it shows.** The administrator's backup holds three things before a byte is copied: the single running-backup flag, the writer lock, and a pause the gate has confirmed. The gate reports `drained` only when writes are paused and no write permit is held, and `tainted` for 60 s after it starts or after a forwarded write ended without an answer (`crates/stratum-gate/src/directory.rs:568`, `crates/stratum-gate/src/directory.rs:569`). Only then does the snapshot, the keystore export and the pod archive happen. Once every file is staged and before the rename publishes the backup, the latest gate report is checked again: it must still come from the gate that drained, have applied the pause or a later revision, and be drained and untainted, or the backup is 503 `gate_unavailable` and its staging directory is removed (`crates/stratum-controller/src/api/admin.rs:279`, `crates/stratum-controller/src/directory.rs:709`). Writes resume when the handler ends on any path.

**Why it is this way.** E2.22 and E2.23 define the sequence and the three failure causes (`docs/expectations/step-2.md:87`, `docs/expectations/step-2.md:88`); the contract change records why pausing the gate alone was not enough, since an abandoned write looked finished and a replacement gate could not be told from the original (`docs/expectations/step-2.md:206`). The 90 s wait is `DRAIN_TIMEOUT` (`crates/stratum-controller/src/directory.rs:102`), and the client allows 15 minutes so it does not report a working node as unreachable (`docs/expectations/step-2.md:217`).

**Invariant:** a write cannot be in flight unseen when the gate reports drained: the gate tests the pause and takes a write permit under one lock (`crates/stratum-gate/src/directory.rs:586`, `crates/stratum-gate/src/directory.rs:597`), takes it only once the body is in memory (`crates/stratum-gate/src/handler.rs:787`, `crates/stratum-gate/src/handler.rs:799`) and holds it until the pod server has answered (`crates/stratum-gate/src/directory.rs:638`).

**Invariant:** writes resume on every path out of a backup, because the resume is the drop of a guard created right after the pause (`crates/stratum-controller/src/api/admin.rs:313`, `crates/stratum-controller/src/api/admin.rs:441`).

**Invariant:** a controller crash cannot leave the gate paused: the pause is held in memory only, and a controller that starts again draws a new epoch and starts open (`crates/stratum-controller/src/directory.rs:446`, `crates/stratum-controller/src/directory.rs:447`, `crates/stratum-controller/src/directory.rs:450`, `docs/expectations/step-2.md:205`).

**Invariant:** the writer lock is taken before the core lock and never while holding it, which is why the handler releases the core lock before it waits (`crates/stratum-controller/src/server.rs:434`, `crates/stratum-controller/src/api/admin.rs:273`).

**Invariant:** reads are never paused: only a write takes a permit and consults the pause (`crates/stratum-gate/src/handler.rs:643`, `crates/stratum-gate/src/directory.rs:596`, `crates/stratum-gate/src/directory.rs:608`).

**Open:** the contract bounds the wait for the drain at 90 s (`docs/expectations/step-2.md:88`), but nothing bounds the pause that follows: writes stay paused through the snapshot, the two signer calls, the archive of every pod and the record (`crates/stratum-controller/src/api/admin.rs:312`, `crates/stratum-controller/src/api/admin.rs:378`), and the client's 15 minute allowance (`crates/stratum-node-cli/src/session.rs:46`) is a limit on the client's wait that the handler has no counterpart for. Is an unbounded write pause acceptable for a node whose pods can be large?

**Invariant:** no backup is published if a gate change, a taint or the end of the drain was reported between the drain and the end of the archive: the re-check runs after the last file is synced and before the rename (`crates/stratum-controller/src/backup.rs:496`, `crates/stratum-controller/src/backup.rs:499`, `crates/stratum-controller/src/backup.rs:503`).

**Debt:** the re-check reads the latest report the controller holds (`crates/stratum-controller/src/directory.rs:710`). A gate that drained and then died during the archive, replaced by one that has not yet polled, still looks drained and clean, so that backup is published (`docs/evidence/step-2/review-fixes-controller.md:41`). The drained gate held no write permit when it reported (`crates/stratum-gate/src/directory.rs:568`).

## FLOW-03.6 The pod archive inside the backup

> **Superseded** by FLOW-03.12 at a2ca3af (frozen at ba06669).

```mermaid
flowchart TB
    S["staging directory, then the files of a pod-less backup<br/>crates/stratum-controller/src/backup.rs:284"]
    W["walk the pod data directory in name order,<br/>never following links<br/>crates/stratum-controller/src/podarchive.rs:268"]
    T{"entry is a directory<br/>or a regular file?<br/>crates/stratum-controller/src/podarchive.rs:296"}
    BAD["backup fails, nothing published<br/>crates/stratum-controller/src/podarchive.rs:318"]
    CNT{"more than 1,000,000 entries?<br/>crates/stratum-controller/src/podarchive.rs:326"}
    ENC["tar, zstd, age to the configured recipients,<br/>file name pods.tar.zst.age<br/>crates/stratum-controller/src/podarchive.rs:181"]
    FACTS["entry and byte counts of what was written<br/>crates/stratum-controller/src/podarchive.rs:64"]
    HASH["hash and size the data files,<br/>pod archive last<br/>crates/stratum-controller/src/backup.rs:337"]
    MAN["manifest format 2 with pod_archive,<br/>signed by the node key through the signer<br/>crates/stratum-controller/src/backup.rs:346"]
    CLI["client reads format 1 and 2 and checks<br/>the file list and the pod facts<br/>crates/stratum-node-cli/src/session.rs:743"]
    RST["restore requires format and pod facts<br/>to agree before it unpacks<br/>crates/stratum-controller/src/restore.rs:421"]
    S --> W --> T
    T -- "no" --> BAD
    T -- "yes" --> CNT
    CNT -- "yes" --> BAD
    CNT -- "no" --> ENC --> FACTS --> HASH --> MAN
    MAN --> CLI
    MAN --> RST
```

**What it shows.** A node with pods adds one file to the backup directory and one member to the manifest. The archive is a stream of tar, zstd and `age`, written while the gate is drained, and the manifest the node signs lists the archive's hash and size and the exact entry and byte counts that restore will enforce.

**Why it is this way.** A backup of memberships without their pods would restore to a node that looks whole and is not, and a plain archive of every tenant's data would contradict D08 and D14 (`docs/expectations/step-2.md:200`, `docs/design/ADR.md:14`, `docs/design/ADR.md:46`). The manifest format moved to 2 so the pod archive is covered by the signature (`docs/expectations/step-2.md:216`).

**Invariant:** backup never writes an archive that restore would refuse for size: more than 1,000,000 entries fails the backup instead (`crates/stratum-controller/src/podarchive.rs:328`, `crates/stratum-controller/src/podarchive.rs:45`).

**Invariant:** a file that shrinks while it is archived cannot yield a malformed entry: the reader is bound to the size read when the file was opened and fails if the file ends sooner (`crates/stratum-controller/src/podarchive.rs:309`, `crates/stratum-controller/src/podarchive.rs:354`).

**Invariant:** a node without pods keeps the format 1 manifest, and a manifest is consistent only if its version and its `pod_archive` member agree (`create` in `crates/stratum-controller/src/backup.rs` at ba06669, `crates/stratum-controller/src/restore.rs:638`).

**Debt:** a symbolic link, socket or FIFO anywhere in the pod data directory makes every backup fail (`crates/stratum-controller/src/podarchive.rs:318`); the failure is deliberate so every backup can be restored (`crates/stratum-controller/src/podarchive.rs:7`), and nothing in the node removes such an entry that arrives by some other route.

**Drift (doc comment vs code):** the `format_version` field is documented as "always" the pod-less version, while the code writes version 2 whenever a pod archive is present (`Manifest` and `create` in `crates/stratum-controller/src/backup.rs` at ba06669).

## FLOW-03.7 Offline restore of state and pods

```mermaid
flowchart TB
    S["stratumd restore, node, signer, gate and pod server stopped<br/>crates/stratum-controller/src/main.rs:471"]
    LK{"state directory lock free?<br/>crates/stratum-controller/src/restore.rs:727"}
    D1{"state directory absent or empty,<br/>its parent exists?<br/>crates/stratum-controller/src/restore.rs:446"}
    D2{"pod data destination a directory itself, not a link;<br/>stale staging removed; then empty?<br/>crates/stratum-controller/src/restore.rs:991"}
    D3{"backup is exactly the pod-less files of one format,<br/>3 or older, and at most the pod archive?<br/>crates/stratum-controller/src/restore.rs:496"}
    D4{"pod archive present and<br/>a pod data directory given?<br/>crates/stratum-controller/src/restore.rs:737"}
    ST["stage every file with race-checked opens, check<br/>manifest signature, file list, sizes, hashes<br/>crates/stratum-controller/src/restore.rs:875"]
    KY{"keystore export decrypts with the signer identity<br/>and is the expected node?<br/>crates/stratum-controller/src/restore.rs:753"}
    US{"format 3: store and configuration decrypt<br/>with the backup identity?<br/>crates/stratum-controller/src/restore.rs:764"}
    SN{"snapshot node, audit tail, head revision,<br/>configuration and application keys match?<br/>crates/stratum-controller/src/restore.rs:1118"}
    MB{"no pod archive but members in the snapshot?<br/>crates/stratum-controller/src/restore.rs:785"}
    XP["unpack the pod archive into a staging directory<br/>inside the pod data directory, see FLOW-03.8<br/>crates/stratum-controller/src/restore.rs:799"]
    FN["staged state: database, challenges expired, keys disabled,<br/>node.restored appended, configuration projected<br/>crates/stratum-controller/src/restore.rs:809"]
    KI["keystore installed into the empty keys directory,<br/>application keys disabled<br/>crates/stratum-controller/src/restore.rs:829"]
    CM["commit: rename pod entries in, then the state directory;<br/>any failure removes the pod entries and the key files<br/>crates/stratum-controller/src/restore.rs:1064"]
    OK["exit 0, or exit 3 if only the final directory<br/>sync failed<br/>crates/stratum-controller/src/main.rs:502"]
    RF["refused, exit 1, staging removed<br/>crates/stratum-controller/src/main.rs:504"]
    S --> LK
    LK -- "no" --> RF
    LK -- "yes" --> D1
    D1 -- "no" --> RF
    D1 -- "yes" --> D2
    D2 -- "no" --> RF
    D2 -- "yes" --> D3
    D3 -- "no" --> RF
    D3 -- "yes" --> D4
    D4 -- "no" --> RF
    D4 -- "yes" --> ST --> KY
    KY -- "no" --> RF
    KY -- "yes" --> US
    US -- "no" --> RF
    US -- "yes" --> SN
    SN -- "no" --> RF
    SN -- "yes" --> MB
    MB -- "yes" --> RF
    MB -- "no" --> XP --> FN --> KI --> CM --> OK
```

**What it shows.** Everything is validated on copies before anything is installed: the store, the keystore and the pod archive each in staging, with the destination checked first. The pod entries are renamed into the pod data directory, then the state directory is renamed into place. Any failure after the first pod rename, whether another rename, removing the empty staging directory, syncing the pod data directory or installing the state, removes every pod entry already installed and syncs the directory again, both best effort (`crates/stratum-controller/src/restore.rs:1023`, `crates/stratum-controller/src/restore.rs:1032`, `crates/stratum-controller/src/restore.rs:1080`, `crates/stratum-controller/src/restore.rs:1041`). A failed commit also removes the key files just written (`crates/stratum-controller/src/restore.rs:857`). The restore prints every member the snapshot held, with state and generation (`crates/stratum-controller/src/main.rs:307`).

**Why it is this way.** E2.24 requires restore with everything stopped, validation in staging before any install, an empty destination and all-or-nothing installation (`docs/expectations/step-2.md:89`); the contract change gives the reason: the node mounts pod data read-only, so only a one-off service with the others stopped can write it (`docs/expectations/step-2.md:207`). The pod archive is staged inside the pod data directory so installing it is a rename even when that directory is a volume's mount point (`crates/stratum-controller/src/restore.rs:789`), and the state directory must not itself be a mount point for the same reason (`docs/expectations/step-2.md:220`). A restore reinstates the membership exactly as the backup held it (`docs/expectations/step-3a.md:163`).

**Invariant:** a backup with no pod archive restores only if its snapshot holds no members, and a backup with one needs a pod data directory (`crates/stratum-controller/src/restore.rs:785`, `crates/stratum-controller/src/restore.rs:737`).

**Invariant:** the restored node expires every outstanding challenge and records `node.restored`, while keeping the replay table, because only the challenge table is cleared (`crates/stratum-controller/src/restore.rs:1166`, `crates/stratum-store/src/store.rs:600`).

**Tension (scope):** the contract says restore installs all parts or none (`docs/expectations/step-2.md:207`). The code undoes the pod entries and the key files when the state rename fails (`crates/stratum-controller/src/restore.rs:1078`, `crates/stratum-controller/src/restore.rs:857`), but a crash between the two renames leaves the pod entries installed and the state directory absent, and a second run then refuses because the pod data directory is no longer empty (`crates/stratum-controller/src/restore.rs:1073`, `crates/stratum-controller/src/restore.rs:1077`, `crates/stratum-controller/src/restore.rs:999`). A crash after the keystore install and before the state rename leaves the keys in place, and a second run refuses for the same reason (`crates/stratum-controller/src/restore.rs:829`, `crates/stratum-signer/src/export.rs:154`).

**Tension (scope):** the contract says a failed restore leaves every destination untouched (`docs/expectations/step-2.md:89`). Before it checks emptiness, the code deletes any directory in the pod data destination named like its own staging directory (`crates/stratum-controller/src/restore.rs:996`); only an interrupted restore's leftovers match, but the removal happens before any validation has passed.

**Invariant:** nothing is listed or removed through a pod data destination that is a symbolic link: it is refused as not empty before the stale-staging removal runs (`crates/stratum-controller/src/restore.rs:992`, `crates/stratum-controller/src/restore.rs:994`, `crates/stratum-controller/src/restore.rs:996`).

**Open:** the state directory lock stops a second `serve`, `restore` or `purge` on the same state directory (`crates/stratum-controller/src/restore.rs:727`, `docs/expectations/step-3a.md:172`), but nothing in `stratumd restore` checks that the gate, the pod server and the signer are stopped; the contract and the doc comment state it as a procedure (`docs/expectations/step-2.md:89`, `crates/stratum-controller/src/restore.rs:692`), and the deployment relies on the one-off service running while the others are stopped (`docs/expectations/step-2.md:180`).

**Open:** nothing refuses a state directory that is a mount point before the work is done: the check only looks for an absent or empty directory (`crates/stratum-controller/src/restore.rs:446`), so the failure the contract warns of (`docs/expectations/step-2.md:220`) would surface at the final rename (`crates/stratum-controller/src/restore.rs:1107`), after the archive has been unpacked.

**Debt:** a crash during restore leaves its staging directory beside the state directory, and only the pod-side leftover is removed by the next run (`crates/stratum-controller/src/restore.rs:741`, `crates/stratum-controller/src/restore.rs:966`).

## FLOW-03.8 What the pod archive may not contain

```mermaid
flowchart TB
    IN["archive stream: age decrypt, then zstd, then tar<br/>crates/stratum-controller/src/podarchive.rs:419"]
    WIN["zstd window larger than 2 to the 27 bytes<br/>crates/stratum-controller/src/podarchive.rs:422"]
    CNT["more entries than the smaller of the manifest<br/>count and 1,000,000<br/>crates/stratum-controller/src/podarchive.rs:425"]
    PTH["absolute path, empty path, or a . or .. component<br/>crates/stratum-controller/src/podarchive.rs:363"]
    TYP["entry is not a regular file or directory:<br/>link, FIFO, device, sparse, extension<br/>crates/stratum-controller/src/podarchive.rs:439"]
    DUP["a name seen before<br/>crates/stratum-controller/src/podarchive.rs:445"]
    DIRP["a directory that carries a payload<br/>crates/stratum-controller/src/podarchive.rs:456"]
    BYT["file bytes beyond what the manifest states<br/>crates/stratum-controller/src/podarchive.rs:468"]
    EXC["file created exclusively, mode 0600,<br/>never following a link<br/>crates/stratum-controller/src/podarchive.rs:527"]
    FIN["entry and byte totals equal the manifest?<br/>crates/stratum-controller/src/podarchive.rs:487"]
    TRL["after the tar, at most 10,240 bytes, all zero,<br/>read to the end so the last chunk is authenticated<br/>crates/stratum-controller/src/podarchive.rs:496"]
    REF["archive refused, staging removed,<br/>destinations untouched<br/>crates/stratum-controller/src/restore.rs:746"]
    IN --> WIN --> CNT --> PTH --> TYP --> DUP --> DIRP --> BYT --> EXC --> FIN --> TRL
    WIN -. "refuse" .-> REF
    CNT -. "refuse" .-> REF
    PTH -. "refuse" .-> REF
    TYP -. "refuse" .-> REF
    DUP -. "refuse" .-> REF
    DIRP -. "refuse" .-> REF
    BYT -. "refuse" .-> REF
    FIN -. "refuse on mismatch" .-> REF
    TRL -. "refuse if longer or not zero" .-> REF
```

**What it shows.** The archive is treated as hostile even though its hash is covered by the signed manifest. Each entry is tested in the order drawn, and any failure refuses the whole archive; the checks are the contract's list: only regular files and directories, no path leaving the directory, no repeated name, no more entries than 1,000,000 or than the manifest states, no more bytes than the manifest states. A directory entry that carries bytes is also refused, because the reader would skip them without counting them.

**Why it is this way.** E2.24 names the refusals and the two ceilings (`docs/expectations/step-2.md:89`). Reading to the end matters because an encrypted stream authenticates its final chunk only when it is read (`crates/stratum-controller/src/podarchive.rs:490`). The read after the tar is bounded to one tar record of zero padding, the most a tar writer adds after its end marker, so a hostile stream cannot make restore decompress without limit past the last entry (`crates/stratum-controller/src/podarchive.rs:55`, `crates/stratum-controller/src/podarchive.rs:500`).

**Invariant:** nothing an archive entry says can place a file outside the staging directory: paths are rebuilt from normal components only, and files are created with `create_new` and `O_NOFOLLOW` (`crates/stratum-controller/src/podarchive.rs:367`, `crates/stratum-controller/src/podarchive.rs:531`, `crates/stratum-controller/src/podarchive.rs:533`).

**Invariant:** a hostile frame cannot demand unbounded memory: the zstd window is capped at 2 to the 27 bytes, set explicitly (`crates/stratum-controller/src/podarchive.rs:53`, `crates/stratum-controller/src/podarchive.rs:422`), and the encrypted file is bounded to 4 TiB before it is copied (`crates/stratum-controller/src/restore.rs:42`, `crates/stratum-controller/src/restore.rs:618`).

## FLOW-03.9 verify-restore with pods

```mermaid
flowchart TB
    S["stratumd verify-restore<br/>crates/stratum-controller/src/main.rs:507"]
    K{"signer lists the expected node,<br/>no damaged key record?<br/>crates/stratum-controller/src/restore.rs:1351"}
    M{"backup manifest is signed by the expected node?<br/>crates/stratum-controller/src/restore.rs:1372"}
    N{"store records the expected node?<br/>crates/stratum-controller/src/restore.rs:1380"}
    A{"audit chain extends the manifest checkpoint?<br/>crates/stratum-controller/src/restore.rs:1384"}
    KC{"store's undestroyed keys equal<br/>the signer's key list?<br/>crates/stratum-controller/src/restore.rs:1390"}
    P{"node key and every application key sign a fresh<br/>32 byte challenge and each proof verifies?<br/>crates/stratum-controller/src/restore.rs:1394"}
    GV{"pod data directory given?<br/>crates/stratum-controller/src/restore.rs:1436"}
    NP{"backup has a pod archive, or the store has<br/>a provisioned, active or suspended member?<br/>crates/stratum-controller/src/restore.rs:1437"}
    RQ["refused: pass --pod-data-dir<br/>crates/stratum-controller/src/restore.rs:1438"]
    PD{"every such member has<br/>pods/pk as a directory and pods/pk.acl as a file?<br/>crates/stratum-controller/src/restore.rs:1443"}
    OK["verified, backup checkpoint, current checkpoint<br/>crates/stratum-controller/src/main.rs:346"]
    RF["verify-restore failed, exit 1<br/>crates/stratum-controller/src/main.rs:345"]
    S --> K
    K -- "no" --> RF
    K -- "yes" --> M
    M -- "no" --> RF
    M -- "yes" --> N
    N -- "no" --> RF
    N -- "yes" --> A
    A -- "no" --> RF
    A -- "yes" --> KC
    KC -- "no" --> RF
    KC -- "yes" --> P
    P -- "no" --> RF
    P -- "yes" --> GV
    GV -- "yes" --> PD
    GV -- "no" --> NP
    NP -- "yes" --> RQ --> RF
    NP -- "no" --> OK
    PD -- "no" --> RF
    PD -- "yes" --> OK
```

**What it shows.** The checks of FLOW-02.6, then the pod addition: for every member in a state the gate lists, the pod directory and the root ACL must exist in the pod data directory. The check is existence only: a directory, and a regular file named `<pk>.acl` (`crates/stratum-controller/src/restore.rs:1446`, `crates/stratum-controller/src/restore.rs:1447`). Without `--pod-data-dir`, verification succeeds only when there is nothing to check: the manifest has no pod archive and the restored store holds no such member (`crates/stratum-controller/src/restore.rs:1334`, `crates/stratum-controller/src/main.rs:171`).

**Why it is this way.** A backup holding memberships without their pods would restore to a node that looks whole and is not (`docs/expectations/step-2.md:200`), so E2.24 makes `verify-restore` look for each pod directory and root ACL, and refuse to report success without the pod data directory when there are pods (`docs/expectations/step-2.md:89`). The membership states that need a pod are the three the gate lists (`crates/stratum-controller/src/api/gate.rs:166`).

**Invariant:** `reserved`, `cancelled` and `removed` members are skipped, because the gate lists none of them (`crates/stratum-controller/src/restore.rs:1404`, `crates/stratum-node-core/src/admission.rs:480`).

**Invariant:** a restore with pods can never be reported verified without its pods being looked at: a missing `--pod-data-dir` is refused whenever either the manifest or the store shows pods (`crates/stratum-controller/src/restore.rs:1437`, `crates/stratum-controller/src/restore.rs:1438`).

**Open:** the check proves a root ACL file exists, not that it grants the owner control, and a missing ACL is the failure that locks an owner out (`docs/expectations/step-2.md:196`, `crates/stratum-controller/src/restore.rs:1447`). Is existence the intended bar for a restore proof?

## FLOW-03.10 The deployment the contract specifies

> **Superseded** by FLOW-03.11 at ac0750d (frozen at 9137098).

```mermaid
flowchart TB
    HOST["the host's loopback address<br/>docs/expectations/step-2.md:180"]
    NEG["edge network for the gate: carries only the published port,<br/>address masquerading off<br/>docs/expectations/step-2.md:180"]
    NEN["edge network for the node: carries only the published port,<br/>address masquerading off<br/>docs/expectations/step-2.md:180"]
    GATE["gate service<br/>read-only, UID and GID 65532, capabilities dropped<br/>docs/expectations/step-2.md:180"]
    NODE["node service, stratumd<br/>read-only, UID and GID 65532, capabilities dropped<br/>docs/expectations/step-2.md:180"]
    POD["pod service, the pod server<br/>read-only, UID and GID 65532, capabilities dropped<br/>docs/expectations/step-2.md:180"]
    NGP["gate-pod network, internal<br/>docs/expectations/step-2.md:180"]
    NNP["node-pod network, internal<br/>docs/expectations/step-2.md:180"]
    RUN["run volume: tenant.sock and gate.sock, mode 0600<br/>docs/expectations/step-2.md:163"]
    CTL["control volume: canonical-origin and admin-key<br/>docs/expectations/step-2.md:174"]
    PDV["pod data volume, owned by the pod service<br/>docs/expectations/step-2.md:180"]
    STV["state volume<br/>docs/expectations/step-2.md:180"]
    RST["restore service, behind a Compose profile,<br/>runs stratumd restore once, the other three stopped<br/>docs/expectations/step-2.md:180"]
    HOST -- "port 7461" --> NEG --> GATE
    HOST -- "port 7460" --> NEN --> NODE
    GATE --> NGP --> POD
    NODE --> NNP --> POD
    GATE -- "read-only" --> RUN
    NODE -- "binds the sockets" --> RUN
    NODE -- "read-write" --> CTL
    POD -- "read-only" --> CTL
    POD -- "read-write" --> PDV
    NODE -- "read-only" --> PDV
    NODE -- "holds the store and key" --> STV
    RST -- "writable" --> STV
    RST -- "writable" --> PDV
```

**What it shows.** Three services and a one-off, four networks each joining two ends, and four volumes. The gate and the node share no network; they meet only in the run volume, which the gate mounts read-only. The pod service alone owns the pod data volume, the node mounts it read-only, and the restore service is, besides the pod service, the only one that writes the pod data volume. Both published ports bind the host's loopback address, and each can be overridden so a second project can run beside the first. The pod service publishes nothing.

**Why it is this way.** The four narrow networks replace one shared internal network because on the shared network the gate could reach the administrator API, and with a writable socket mount it could remove the controller's sockets (`docs/expectations/step-2.md:215`). The control volume is shared read-only with the pod service so the admin key reaches the pod server and never the gate (`docs/expectations/step-2.md:83`, `docs/expectations/step-2.md:198`). The origin is reached on loopback in Step 2 because public access was parked on 4 December (`docs/expectations/step-2.md:190`).

**Invariant:** the node refuses to start with a control directory the pod archive or a backup would contain, so the admin key cannot enter either (`crates/stratum-controller/src/server.rs:1122`, `docs/expectations/step-2.md:198`).

**Invariant:** inside the container the node listens on a non-loopback interface only when told the namespace is private, and requests must still name a loopback `Host` (`crates/stratum-controller/src/main.rs:84`, `crates/stratum-controller/src/main.rs:86`).

**Open:** this panel is the contract's statement and is not checked against a deployment file; the contract's own test for it is the trial run on the target host, with its output kept under `docs/evidence/step-2/` (`docs/expectations/step-2.md:94`). Whether the shipped Compose project matches each mount mode and network above is not established here.

## FLOW-03.11 The deployment as shipped

```mermaid
flowchart TB
    HOST["the host's loopback address only,<br/>each port overridable<br/>deploy/compose.yml:93, deploy/compose.yml:179"]
    NEG["gate-edge: carries only the published port,<br/>address masquerading off<br/>deploy/compose.yml:420"]
    NEN["node-edge: carries only the published port,<br/>address masquerading off<br/>deploy/compose.yml:423"]
    GATE["gate service<br/>read-only, UID and GID 65532, capabilities dropped<br/>deploy/compose.yml:153, deploy/compose.yml:52"]
    NODE["node service, stratumd serve<br/>read-only, UID and GID 65532, capabilities dropped<br/>deploy/compose.yml:63, deploy/compose.yml:52"]
    POD["pod service, the launcher then the pod server<br/>read-only, UID and GID 65532, capabilities dropped<br/>deploy/compose.yml:228, deploy/compose.yml:52"]
    NGP["gate-pod network, internal<br/>deploy/compose.yml:414"]
    NNP["node-pod network, internal<br/>deploy/compose.yml:416"]
    RUN["run volume: tenant.sock and gate.sock<br/>deploy/compose.yml:385"]
    CTL["control volume: canonical-origin and admin-key<br/>deploy/compose.yml:386"]
    PDV["pods volume<br/>deploy/compose.yml:387"]
    STV["state volume, also the default backup directory<br/>deploy/compose.yml:384"]
    SIG["signer service, its keys volume and<br/>admin socket volume: see FLOW-06<br/>deploy/compose.yml:127"]
    RST["restore service, profile restore, no network,<br/>runs stratumd restore once<br/>deploy/compose.yml:264"]
    INP["backup and age identity,<br/>a host directory bound read-only<br/>deploy/compose.yml:295"]
    HOST -- "port 7461" --> NEG --> GATE
    HOST -- "port 7460" --> NEN --> NODE
    GATE --> NGP --> POD
    NODE --> NNP --> POD
    GATE -- "read-only" --> RUN
    NODE -- "binds the sockets" --> RUN
    NODE -- "read-write" --> CTL
    POD -- "read-only" --> CTL
    POD -- "read-write" --> PDV
    NODE -- "read-only" --> PDV
    NODE -- "holds the store" --> STV
    NODE -- "admin socket, read-only" --> SIG
    RST -- "writable" --> STV
    RST -- "writable" --> PDV
    INP -- "read-only" --> RST
```

**What it shows.** The Step 2 part of the Compose project in `deploy/compose.yml`, which matches the contract's deployment paragraph mount for mount and network for network (`docs/expectations/step-2.md:180`). Three services and a one-off, four networks each joining two ends, and four volumes. The gate and the node share no network; they meet only in the run volume, which the gate mounts read-only (`deploy/compose.yml:184`, `deploy/compose.yml:407`). The pod service mounts the pods volume read-write and the control volume read-only (`deploy/compose.yml:249`, `deploy/compose.yml:248`); the node mounts the pods volume read-only (`deploy/compose.yml:107`). Every service shares one hardening block: UID and GID 65532, a read-only root, every capability dropped, no new privileges and a `/tmp` in memory (`deploy/compose.yml:52`, `deploy/compose.yml:57`, `deploy/compose.yml:59`). The restore service is behind a profile so `up` never starts it, has no network at all, and reads its backup and identity from a host directory bound read-only that Compose will not create (`deploy/compose.yml:266`, `deploy/compose.yml:274`, `deploy/compose.yml:295`, `deploy/compose.yml:300`). No service depends on another: each waits for what it needs, so stopping the node leaves the gate and the pod server running (`deploy/compose.yml:30`). The project also holds the signer service, the keys, signer-admin and signer-app volumes, a fifth network for the proxy and further one-off services (`deploy/compose.yml:127`, `deploy/compose.yml:388`, `deploy/compose.yml:418`); they belong to FLOW-06.

**Why it is this way.** The four narrow networks replace one shared internal network because on the shared network the gate could reach the administrator API, and with a writable socket mount it could remove the controller's sockets (`docs/expectations/step-2.md:215`). The control volume is shared read-only with the pod service so the admin key reaches the pod server and never the gate (`docs/expectations/step-2.md:83`, `docs/expectations/step-2.md:198`). The origin is reached on loopback in Step 2 because public access was parked on 4 December (`docs/expectations/step-2.md:190`).

**Invariant:** the gate has no mount that holds the pod admin key, the state, the keys or pod data: its only volume is the run volume, read-only (`deploy/compose.yml:180`, `deploy/compose.yml:184`).

**Invariant:** the pod server publishes no port and sits only on the two internal networks (`deploy/compose.yml:9`, `deploy/compose.yml:251`, `deploy/compose.yml:252`, `deploy/compose.yml:415`, `deploy/compose.yml:417`).

**Invariant:** both published ports bind `127.0.0.1` (`deploy/compose.yml:93`, `deploy/compose.yml:179`).

**Invariant:** the node refuses to start with a control directory the pod archive or a backup would contain, so the admin key cannot enter either (`crates/stratum-controller/src/server.rs:1122`, `docs/expectations/step-2.md:198`).

**Invariant:** inside the container the node listens on a non-loopback interface only because the Compose file says the namespace is private, and requests must still name a loopback `Host` (`deploy/compose.yml:79`, `crates/stratum-controller/src/main.rs:84`, `crates/stratum-controller/src/main.rs:86`).

## FLOW-03.12 The pod archive inside a format 3 backup

```mermaid
flowchart TB
    S["staging directory, then the sealed store,<br/>the sealed configuration and the keystore export<br/>crates/stratum-controller/src/backup.rs:400"]
    PD{"node has a pod data directory?<br/>crates/stratum-controller/src/backup.rs:450"}
    W["walk the pod data directory in name order,<br/>never following links<br/>crates/stratum-controller/src/podarchive.rs:268"]
    T{"entry is a directory<br/>or a regular file?<br/>crates/stratum-controller/src/podarchive.rs:296"}
    BAD["backup fails, nothing published<br/>crates/stratum-controller/src/podarchive.rs:318"]
    CNT{"more than 1,000,000 entries?<br/>crates/stratum-controller/src/podarchive.rs:326"}
    ENC["tar, zstd, age to the configured recipients,<br/>file name pods.tar.zst.age<br/>crates/stratum-controller/src/podarchive.rs:181"]
    FACTS["entry and byte counts of what was written<br/>crates/stratum-controller/src/podarchive.rs:64"]
    HASH["hash and size the data files,<br/>pod archive last<br/>crates/stratum-controller/src/backup.rs:468"]
    MAN["manifest format 3, pod_archive present<br/>exactly when the archive is, signed through the signer<br/>crates/stratum-controller/src/backup.rs:479<br/>crates/stratum-controller/src/backup.rs:485"]
    CLI["client reads formats 1, 2 and 3; in 3 the<br/>pod_archive member decides the file list<br/>crates/stratum-node-cli/src/session.rs:757"]
    RST["restore takes version 3 with or without pod facts,<br/>and the listing must agree with them<br/>crates/stratum-controller/src/restore.rs:641"]
    S --> PD
    PD -- "no" --> HASH
    PD -- "yes" --> W --> T
    T -- "no" --> BAD
    T -- "yes" --> CNT
    CNT -- "yes" --> BAD
    CNT -- "no" --> ENC --> FACTS --> HASH --> MAN
    MAN --> CLI
    MAN --> RST
```

**What it shows.** Every new backup, with pods or without, is format 3; a node with pods adds the pod archive as the last file and the `pod_archive` member to the manifest (`crates/stratum-controller/src/backup.rs:461`, `crates/stratum-controller/src/backup.rs:485`). Since the format no longer says whether pods are present, the member does: the client and restore both list the pod archive exactly when the manifest carries it (`crates/stratum-node-cli/src/session.rs:787`, `crates/stratum-controller/src/restore.rs:920`). The archive itself is unchanged: a stream of tar, zstd and `age` written while the gate is drained.

**Why it is this way.** A backup of memberships without their pods would restore to a node that looks whole and is not, and a plain archive of every tenant's data would contradict D08 and D14 (`docs/expectations/step-2.md:200`, `docs/design/ADR.md:14`, `docs/design/ADR.md:46`). Format 2 brought the pod archive under the signature (`docs/expectations/step-2.md:216`); format 3 came with the 3b-1 review, which encrypted the store and configuration as the contract asks (`docs/expectations/step-3b.md:475`, FLOW-02.10). Formats 1 and 2 are still read, and for them the version and the member must still agree (`crates/stratum-controller/src/restore.rs:639`, `crates/stratum-controller/src/restore.rs:640`). The manifest's field documentation now says that version 3 is what the crate writes and 1 or 2 are older backups (`crates/stratum-controller/src/backup.rs:135`).

**Invariant:** backup never writes an archive that restore would refuse for size: more than 1,000,000 entries fails the backup instead (`crates/stratum-controller/src/podarchive.rs:328`, `crates/stratum-controller/src/podarchive.rs:45`).

**Invariant:** a file that shrinks while it is archived cannot yield a malformed entry: the reader is bound to the size read when the file was opened and fails if the file ends sooner (`crates/stratum-controller/src/podarchive.rs:309`, `crates/stratum-controller/src/podarchive.rs:354`).

**Invariant:** a format 3 listing cannot be read as an older one or mixed with one: the sealed and plain store and configuration names refuse each other, and the listing's format must be the manifest's (`crates/stratum-controller/src/restore.rs:524`, `crates/stratum-controller/src/restore.rs:911`).

**Debt:** a symbolic link, socket or FIFO anywhere in the pod data directory makes every backup fail (`crates/stratum-controller/src/podarchive.rs:318`); the failure is deliberate so every backup can be restored (`crates/stratum-controller/src/podarchive.rs:7`), and nothing in the node removes such an entry that arrives by some other route.
