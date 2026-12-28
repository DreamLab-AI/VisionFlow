---
id: FLOW-04
title: Member lifecycle end to end, suspension, enforcement, archive, removal, purge, re-admission
area: stratum
governing: [../stratum/docs/expectations/step-3a.md, ../stratum/docs/expectations/step-2.md, ../stratum/docs/design/ADR.md]
adrs: [D04, D06, D08, D10, D12]
sources:
  - ../stratum/crates/stratum-node-core/src/members.rs
  - ../stratum/crates/stratum-node-core/src/admission.rs
  - ../stratum/crates/stratum-store/src/lifecycle.rs
  - ../stratum/crates/stratum-store/src/membership.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/crates/stratum-controller/src/api/lifecycle.rs
  - ../stratum/crates/stratum-controller/src/api/members.rs
  - ../stratum/crates/stratum-controller/src/api/tenant.rs
  - ../stratum/crates/stratum-controller/src/api/gate.rs
  - ../stratum/crates/stratum-controller/src/api/public.rs
  - ../stratum/crates/stratum-controller/src/api/admin.rs
  - ../stratum/crates/stratum-controller/src/directory.rs
  - ../stratum/crates/stratum-controller/src/archive.rs
  - ../stratum/crates/stratum-controller/src/podarchive.rs
  - ../stratum/crates/stratum-controller/src/poddata.rs
  - ../stratum/crates/stratum-controller/src/purge.rs
  - ../stratum/crates/stratum-controller/src/statelock.rs
  - ../stratum/crates/stratum-controller/src/signer_client.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/keysync.rs
  - ../stratum/crates/stratum-controller/src/reconcile.rs
  - ../stratum/crates/stratum-controller/src/main.rs
  - ../stratum/crates/stratum-gate/src/directory.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-gate/src/poller.rs
  - ../stratum/crates/stratum-node-cli/src/lifecycle.rs
  - ../stratum/deploy/compose.yml
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/evidence/step-3/controller-build.md
  - ../stratum/docs/evidence/step-3/e2e-build.md
  - ../stratum/docs/evidence/step-3/review-fixes-controller.md
  - ../stratum/docs/evidence/step-3/review-fixes-3b1-controller.md
  - ../stratum/docs/evidence/step-3/review-fixes-store.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/05-membership-admission-and-pod-provisioning.md` (ND-05) and `docs/diagrams/node/07-backup-restore-purge-and-archive.md` (ND-07)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

Step 3a gives the administrator four acts on a member that need no member key: suspend, resume, archive and remove, plus an offline purge and the re-admission of a key whose data is gone. This topic follows each act across the operator client (`crates/stratum-node-cli/src/lifecycle.rs:212`), the controller's loopback routes (`crates/stratum-controller/src/api/lifecycle.rs:93`), the store's lifecycle transactions (`crates/stratum-store/src/lifecycle.rs:448`), the directory and its enforcement record (`crates/stratum-controller/src/directory.rs:564`), and the gate that turns a listed suspension into refusals (`crates/stratum-gate/src/handler.rs:701`). Purge is a separate one-off binary path (`crates/stratum-controller/src/main.rs:385`) that shares a lock with `serve` and `restore`.

The contract is `docs/expectations/step-3a.md`: the member states and the new per-row numbers (`docs/expectations/step-3a.md:44`, `docs/expectations/step-3a.md:52`), the suspension design (`docs/expectations/step-3a.md:62`), removal, archive, purge and re-admission (`docs/expectations/step-3a.md:89`), the administrator routes (`docs/expectations/step-3a.md:121`) and E3a.1 to E3a.20. ADR D04 owns the 403-versus-404 rule, D06 the commit-then-effect order, D08 the archive's encryption, D10 the key as the identity that returns, and D12 the operator's power over data (`docs/design/ADR.md:10`, `docs/design/ADR.md:12`, `docs/design/ADR.md:14`, `docs/design/ADR.md:20`, `docs/design/ADR.md:24`).

Step 3b-1 adds one thing to these acts: suspend, resume and remove also set the disable reasons of the member's application keys in the same store transaction and then tell the signer, waking the key sync worker when the signer does not confirm (`crates/stratum-store/src/lifecycle.rs:500`, `crates/stratum-controller/src/api/lifecycle.rs:133`, `crates/stratum-controller/src/api/lifecycle.rs:141`). The keys themselves, and the signer that holds them, are FLOW-05; the processes they cross are FLOW-06.

Not covered here: admission up to `active` and the Step 2 backup pause (FLOW-03), the gate's full decision list (NODE-04), the quota measurement loop beyond the point where it publishes a revision (NODE-03), the profile document's content (PUB-01, PUB-03) and backup and restore of lifecycle state (FLOW-02).

## For the business

An operator can stop a member at once without holding anything of theirs. From the moment the gate learns of it, every signed request the member makes, and every signed request anyone makes to the member's storage, is refused; the member's public profile card stays readable. The operator can see whether the stop is confirmed by the gate (`enforced`) or still on its way (`enforcing`), and the node never claims more than it knows: if the gate has not confirmed, the claim waits until any gate that missed the news must have stopped serving.

Ending a membership is two deliberate acts. Remove frees the place and makes the storage unreachable, but keeps the data on disk, by default only after an encrypted archive of it has been taken during this suspension. The data is deleted only when the operator stops the whole node and runs purge, no earlier than a grace period fixed at removal, and purge prints what it rests on (the archive or the signed waiver) before it deletes anything. A purged key can be invited again and starts with an empty pod. Three costs are accepted: an archive pauses writes to every pod while it reads one, purge needs the whole node stopped, and a returning key regains whatever access other members' sharing settings still give it.

## FLOW-04.1 Member states and their transitions

```mermaid
stateDiagram-v2
    [*] --> reserved: redeem, generation 1
    reserved --> provisioned: reconciler or repair
    provisioned --> active: owner confirms
    reserved --> cancelled: administrator cancels
    provisioned --> suspended: suspend
    active --> suspended: suspend
    suspended --> provisioned: resume, remembered provisioned
    suspended --> active: resume, remembered active
    suspended --> removed: remove
    removed --> reserved: redeem, next generation, no pod data
    cancelled --> reserved: redeem, next generation, no pod data
    note right of suspended
        UPDATE crates/stratum-store/src/lifecycle.rs:480
        remembers suspended_from, suspension plus one
        holds a slot, crates/stratum-node-core/src/admission.rs:432
    end note
    note right of removed
        UPDATE crates/stratum-store/src/lifecycle.rs:755
        purge_not_before stored, slot freed
    end note
    note left of cancelled
        UPDATE crates/stratum-store/src/membership.rs:1014
        purge_not_before stored as for removed
    end note
    note left of reserved
        re-admission reuses the row
        crates/stratum-store/src/membership.rs:1313
    end note
```

**What it shows.** Six states on one row per key. Step 3a adds `suspended` and `removed` and three kinds of edge: suspend from `provisioned` or `active`, resume back to whichever state was remembered, remove from `suspended` only, and redemption from `removed` or `cancelled` back to `reserved` under the next generation. `reserved` is never suspended; it is cancelled as in Step 2. The invited stage is the invitation's own machine, drawn in FLOW-03; Step 3a adds that an invitation records the generation it admits and that remove and cancel revoke every one still open for the key (`crates/stratum-store/src/membership.rs:515`, `crates/stratum-store/src/membership.rs:1023`, `crates/stratum-store/src/membership.rs:1234`).

**Why it is this way.** The contract's state table and transition list (`docs/expectations/step-3a.md:44`, `docs/expectations/step-3a.md:50`). Each edge is one store method with its own guard on the current state: suspend accepts only `provisioned` or `active` (`crates/stratum-store/src/lifecycle.rs:468`), resume, archive and remove only `suspended` (`crates/stratum-store/src/lifecycle.rs:566`, `crates/stratum-store/src/lifecycle.rs:648`, `crates/stratum-store/src/lifecycle.rs:732`), and redemption treats only `removed` and `cancelled` as departed (`crates/stratum-store/src/membership.rs:1211`).

**Invariant:** the slot count and the code share one definition: `holds_slot` is true for `reserved`, `provisioned`, `active` and `suspended` (`crates/stratum-node-core/src/admission.rs:432`), and the SQL list the capacity count uses is built from it over every state (`crates/stratum-store/src/membership.rs:407`, `crates/stratum-store/src/membership.rs:1352`). A suspended member keeps their place; a removed one gives it back.

**Invariant:** repair and the reconciler never act on a suspended or removed member: repair refuses any state for which `may_provision` is false before any pod call (`crates/stratum-controller/src/api/members.rs:465`, `crates/stratum-node-core/src/admission.rs:459`), and the reconciler only picks up `reserved` members (`crates/stratum-controller/src/reconcile.rs:124`).

**Invariant:** the directory the gate receives lists exactly `provisioned`, `active` and `suspended` members (`crates/stratum-node-core/src/admission.rs:482`, `crates/stratum-controller/src/api/gate.rs:166`), so a removed key is absent from it, the same as a key that was never a member.

## FLOW-04.2 Generation, suspension number and what binds to them

```mermaid
flowchart TB
    ISS["issue invitation: generation it admits is 1 for a new key,<br/>current plus one for a departed key, current otherwise<br/>crates/stratum-store/src/membership.rs:489"]
    BIND["operation ID bound to action, member,<br/>that generation and the request digest<br/>crates/stratum-store/src/membership.rs:497"]
    RED{"redemption: invitation's generation equals<br/>1 or current plus one?<br/>crates/stratum-store/src/membership.rs:740"}
    WG["refused, wrong generation<br/>crates/stratum-store/src/membership.rs:741"]
    RA["readmit: generation set, suspension 0,<br/>every per-generation field cleared<br/>crates/stratum-store/src/membership.rs:1313"]
    SUS["suspend: suspension number plus one<br/>crates/stratum-store/src/lifecycle.rs:476"]
    RES["resume: number kept, archive claim cleared<br/>crates/stratum-store/src/lifecycle.rs:571"]
    ARC{"archive recorded only for the current<br/>generation and suspension number<br/>crates/stratum-store/src/lifecycle.rs:653"}
    REM{"remove with archive required: claim matches<br/>current generation and suspension?<br/>crates/stratum-store/src/lifecycle.rs:739"}
    AR["409 archive_required<br/>crates/stratum-store/src/lifecycle.rs:745"]
    OPS["every member operation: operation ID<br/>bound to the member's current generation<br/>crates/stratum-store/src/lifecycle.rs:387"]
    ISS --> BIND --> RED
    RED -- "no" --> WG
    RED -- "yes" --> RA --> SUS
    SUS --> RES --> SUS
    SUS --> ARC --> REM
    REM -- "no" --> AR
    OPS -.-> SUS
    OPS -.-> RES
    OPS -.-> ARC
```

**What it shows.** Two counters on the member row. The generation counts admissions of one key and rises only on re-admission; the suspension number counts suspensions inside one generation and is never reset by resume. Invitations, operation IDs and archive claims each record which of these they belong to, and anything recorded for an earlier value is refused.

**Why it is this way.** The contract's rule that nothing from an earlier generation acts on a later one (`docs/expectations/step-3a.md:102`) and that an archive counts only for the suspension it was taken in (`docs/expectations/step-3a.md:94`). The resume statement clears the archive claim columns because the member may write after resuming (`crates/stratum-store/src/lifecycle.rs:571`, `crates/stratum-store/src/lifecycle.rs:573`).

**Invariant:** an operation ID cannot be replayed into another generation: every lifecycle method binds the mutation to the member and the generation read inside its own transaction before the replay check (`crates/stratum-store/src/lifecycle.rs:386`, `crates/stratum-store/src/lifecycle.rs:387`), and issuing an invitation binds to the generation it would admit (`crates/stratum-store/src/membership.rs:497`).

**Invariant:** archive, resume, write, suspend again, remove is refused: the second suspension raises the number (`crates/stratum-store/src/lifecycle.rs:476`), resume already discarded the claim (`crates/stratum-store/src/lifecycle.rs:573`), and remove with an archive required needs a claim for the current pair (`crates/stratum-store/src/lifecycle.rs:739`).

**Invariant:** a returning key's row starts clean: re-admission writes the new generation and nulls the suspension, removal, archive, purge and measurement columns in one guarded update that changes exactly one row or fails (`crates/stratum-store/src/membership.rs:1313`, `crates/stratum-store/src/membership.rs:1323`, `crates/stratum-store/src/membership.rs:1334`).

## FLOW-04.3 A suspension end to end

> **Superseded** by FLOW-04.10 at a2ca3af (frozen at ba06669).

```mermaid
sequenceDiagram
    autonumber
    participant CL as member_suspend<br/>crates/stratum-node-cli/src/lifecycle.rs:212
    participant RT as suspend route<br/>crates/stratum-controller/src/api/lifecycle.rs:92
    participant DR as Directory reserve<br/>crates/stratum-controller/src/directory.rs:495
    participant ST as Store suspend_member<br/>crates/stratum-store/src/lifecycle.rs:435
    participant SG as SignerBridge sync_owner_keys<br/>crates/stratum-controller/src/signer_client.rs:398
    participant GT as gate poller run<br/>crates/stratum-gate/src/poller.rs:110
    CL->>RT: POST members pk suspend, signed, node and operation ID (crates/stratum-node-cli/src/lifecycle.rs:218)
    RT->>DR: take the directory lock, read the next revision (crates/stratum-controller/src/api/lifecycle.rs:102)
    RT->>RT: enforcement the new suspension would have (crates/stratum-controller/src/api/lifecycle.rs:104)
    RT->>ST: one transaction: replay check, administrator, state guard (crates/stratum-controller/src/api/lifecycle.rs:107)
    ST->>ST: suspended, number plus one, member.suspended audited (crates/stratum-store/src/lifecycle.rs:467)
    ST->>ST: application keys gain reason suspension (crates/stratum-store/src/lifecycle.rs:487)
    ST-->>RT: stored response names state, enforcement, revision, number (crates/stratum-controller/src/api/lifecycle.rs:112)
    RT->>DR: publish the revision, record it as first listing (crates/stratum-controller/src/api/lifecycle.rs:122)
    RT->>SG: disable the member's keys at the signer, failure only logged (crates/stratum-controller/src/api/lifecycle.rs:127)
    RT-->>CL: 200 suspended, enforcing (crates/stratum-controller/src/api/lifecycle.rs:135)
    GT->>DR: long poll wakes, answer lists the member as suspended (crates/stratum-controller/src/api/gate.rs:166)
    GT->>GT: apply, lease runs from the poll's sending (crates/stratum-gate/src/poller.rs:129)
    GT->>DR: next poll reports the applied revision (crates/stratum-controller/src/directory.rs:543)
    CL->>RT: with wait, GET the member every 2 s (crates/stratum-node-cli/src/lifecycle.rs:620)
    RT-->>CL: enforcement is enforced, computed at the read (crates/stratum-controller/src/api/lifecycle.rs:262)
```

**What it shows.** The suspension is a store write and a directory revision, joined by the directory lock: the route reserves the lock before the transaction, names in the stored response the revision that will first list the suspension, commits, then publishes that revision and records it as the suspension's listing. Nothing reaches the pod server or the member. The gate learns of it by its ordinary long poll, and its next poll reports the revision it holds, which is what turns `enforcing` into `enforced`. The client returns at once or, with `--wait`, reads the member until enforced, for at most 330 s by default (`crates/stratum-node-cli/src/lifecycle.rs:35`).

**Why it is this way.** "Suspension is a change to the directory" (`docs/expectations/step-3a.md:64`): the gate already refuses a requester who is not `active` and already learns membership by long poll, so no new channel or key is needed (E3a.5, `docs/expectations/step-3a.md:159`). The revision cannot be seen before the commit because the lock is held from before the transaction until the publish (`crates/stratum-controller/src/directory.rs:400`, `crates/stratum-controller/src/directory.rs:420`). Measured end to end in the container, the first refusal came under 50 ms after the commit (`docs/evidence/step-3/e2e-build.md:130`).

**Invariant:** the client never reports a stale `enforced`: on a resend the stored answer may belong to a suspension since resumed, so with a wait it always reads, and it refuses if the member's state or suspension number no longer match (`crates/stratum-node-cli/src/lifecycle.rs:231`, `crates/stratum-node-cli/src/lifecycle.rs:629`).

**Invariant:** the lock order is core then directory, so a membership change and a directory answer never deadlock (`crates/stratum-controller/src/directory.rs:495`, `crates/stratum-controller/src/api/lifecycle.rs:96`, `crates/stratum-controller/src/api/lifecycle.rs:103`).

**Debt:** the signer half of a suspension is best effort. A failed disable is logged as deferred and the route still answers 200 (`suspend` in `crates/stratum-controller/src/api/lifecycle.rs` at ba06669); nothing on the suspend path retries it. The reconcile that repairs it runs at controller start (`crates/stratum-controller/src/boot.rs:292`) and otherwise only when readiness finds the bridge unreconciled or the signer's boot identifier changed (`readyz` in `crates/stratum-controller/src/api/public.rs` at ba06669) or a backup finds the bridge unreconciled (`crates/stratum-controller/src/api/admin.rs:293`). The gate still refuses those keys, because the directory lists an application key only while its owner is `active` (`crates/stratum-store/src/app_key.rs:1147`).

**Invariant:** resume orders the two halves the other way: it confirms re-enabled keys with the signer before it publishes the revision, so `app_keys` never lists a key the signer has not confirmed (`crates/stratum-controller/src/api/lifecycle.rs:184`, `crates/stratum-controller/src/api/lifecycle.rs:196`); suspend and remove publish first and tell the signer after (`crates/stratum-controller/src/api/lifecycle.rs:128`, `crates/stratum-controller/src/api/lifecycle.rs:243`).

## FLOW-04.4 How enforcement is decided

```mermaid
flowchart TB
    Q["enforcement of key, generation, suspension number<br/>crates/stratum-controller/src/directory.rs:564"]
    L["listing revision: the one recorded at publish for this<br/>generation and number, else 1 for a suspension found at start<br/>crates/stratum-controller/src/directory.rs:566"]
    W{"replaced-gate window open: under 310 s since the<br/>last answer sent to any replaced gate?<br/>crates/stratum-controller/src/directory.rs:260"}
    FL["counts only the floor, what was acknowledged<br/>when that window opened<br/>crates/stratum-controller/src/directory.rs:268"]
    AK["counts the highest revision any admitted<br/>poll reported holding in this epoch<br/>crates/stratum-controller/src/directory.rs:270"]
    A{"counted revision at or after<br/>the listing revision?<br/>crates/stratum-controller/src/directory.rs:583"}
    F{"no answer being built, and 310 s since the later of<br/>this start and the last answer sent?<br/>crates/stratum-controller/src/directory.rs:587"}
    EN["enforced<br/>crates/stratum-controller/src/directory.rs:589"]
    EG["enforcing<br/>crates/stratum-controller/src/directory.rs:591"]
    V["visit: a poll from the tracked gate or a takeover<br/>records its applied revision, holds the fallback off<br/>crates/stratum-controller/src/directory.rs:543"]
    AN["answered: last answer time recorded<br/>before the bytes go out<br/>crates/stratum-controller/src/directory.rs:375"]
    TO["takeover: old gate remembered as replaced,<br/>floor fixed, its last answer time kept<br/>crates/stratum-controller/src/directory.rs:276"]
    Q --> L --> W
    W -- "yes" --> FL --> A
    W -- "no" --> AK --> A
    A -- "yes" --> EN
    A -- "no" --> F
    F -- "yes" --> EN
    F -- "no" --> EG
    V -.-> AK
    AN -.-> F
    TO -.-> W
```

**What it shows.** Enforcement is computed on every read and stored nowhere. A suspension is `enforced` once a poll in this epoch has reported a revision at or after the one that first listed it, or once 310 s have passed since the later of the controller's start and the last answer sent, with no answer under construction. While a replaced gate's lease may still be running, new acknowledgements are kept but do not count beyond the floor.

**Why it is this way.** E3a.2 and the suspension design (`docs/expectations/step-3a.md:65`, `docs/expectations/step-3a.md:66`). The gate's lease runs 300 s from the moment it sent the poll, read before anything is sent (`crates/stratum-gate/src/poller.rs:120`, `crates/stratum-gate/src/directory.rs:549`); the controller records the answer as sent before writing it, so no lease outlives that record by more than 300 s, and 10 s more cover clock drift (`crates/stratum-controller/src/directory.rs:114`). The contract's change log derives the 310 s figure from the lease running from the poll's sending (`docs/expectations/step-3a.md:260`) and gives the reason a new gate takes over at once: refusing it while the old lease could be live made every gate restart a five minute outage (`docs/expectations/step-3a.md:258`).

**Invariant:** a poll whose answer read the members before the suspension cannot let the fallback pass while it could still go out: an admitted request counts as pending from admission until it is answered or dropped, and the fallback requires none pending (`crates/stratum-controller/src/directory.rs:548`, `crates/stratum-controller/src/directory.rs:371`, `crates/stratum-controller/src/directory.rs:587`).

**Invariant:** a resumed or removed suspension is forgotten, so a later suspension starts at `enforcing` and a poll after a resume marks nothing: `publish_ended` drops the listing, and a listing for another generation or number is ignored (`crates/stratum-controller/src/directory.rs:438`, `crates/stratum-controller/src/directory.rs:569`).

**Invariant:** a replaced gate is refused for the rest of the epoch, its report still recorded so a drain in progress fails (`crates/stratum-controller/src/directory.rs:525`, `crates/stratum-controller/src/directory.rs:526`); past 65,536 replaced gates a new one is refused rather than admitted (`crates/stratum-controller/src/directory.rs:298`, `crates/stratum-controller/src/directory.rs:530`).

After a controller restart the enforcement record is gone, and the first poll naming the new epoch marks every older suspension `enforced` at once, because a suspension found at start is treated as listed by revision 1 (`crates/stratum-controller/src/directory.rs:570`). The contract requires exactly this and accepts that a restarted controller forgets which gates it replaced (`docs/expectations/step-3a.md:69`, `docs/expectations/step-3a.md:226`); the review records that a write a replaced gate forwarded can still be running at the pod server after the 310 s, which the contract's upstream-deadline wording already allows (`docs/evidence/step-3/review-fixes-controller.md:90`, `docs/expectations/step-3a.md:260`).

## FLOW-04.5 What the gate refuses for a suspended or removed member

```mermaid
flowchart TB
    IN["pod request, lease current<br/>crates/stratum-gate/src/handler.rs:638"]
    PR{"unsigned GET or HEAD of exactly<br/>the profile path?<br/>crates/stratum-gate/src/handler.rs:659"}
    PS{"owner provisioned, active or suspended?<br/>crates/stratum-gate/src/directory.rs:347"}
    CARD["card forwarded, see FLOW-06<br/>crates/stratum-gate/src/handler.rs:664"]
    P404["404, same as a private card<br/>crates/stratum-gate/src/handler.rs:233"]
    D6{"decision 6, claimed author<br/>crates/stratum-gate/src/directory.rs:318"}
    R6["403 suspended, suspended_requester<br/>crates/stratum-gate/src/handler.rs:701"]
    NM["403 not_member, removed or unknown author<br/>crates/stratum-gate/src/handler.rs:708"]
    D8{"decision 8, owner after the signature<br/>crates/stratum-gate/src/directory.rs:333"}
    R8["403 suspended, suspended_owner,<br/>whoever signs<br/>crates/stratum-gate/src/handler.rs:725"]
    O404["404 owner_not_member,<br/>removed owner as for a stranger<br/>crates/stratum-gate/src/handler.rs:732"]
    Q{"PUT to an owner over quota?<br/>crates/stratum-gate/src/handler.rs:766"}
    Q507["507 insufficient_storage, no body read<br/>crates/stratum-gate/src/handler.rs:767"]
    BODY["body read<br/>crates/stratum-gate/src/handler.rs:787"]
    RE{"under the permit lock: either end suspended<br/>or unknown in the directory held now?<br/>crates/stratum-gate/src/directory.rs:372"}
    RA["403 suspended, suspended_after_body,<br/>nothing forwarded<br/>crates/stratum-gate/src/handler.rs:239"]
    FW["permit, rate tokens, replay entry, forward<br/>crates/stratum-gate/src/handler.rs:799"]
    IN --> PR
    PR -- "yes" --> PS
    PS -- "yes" --> CARD
    PS -- "no" --> P404
    PR -- "no" --> D6
    D6 -- "suspended" --> R6
    D6 -- "not admitted" --> NM
    D6 -- "admitted" --> D8
    D8 -- "suspended" --> R8
    D8 -- "not admitted" --> O404
    D8 -- "admitted" --> Q
    Q -- "yes" --> Q507
    Q -- "no" --> BODY --> RE
    RE -- "yes" --> RA
    RE -- "no" --> FW
```

**What it shows.** The gate tests membership twice. Before the body, a suspended author is 403 `suspended` at decision 6 and a suspended owner is 403 `suspended` at decision 8, whoever signs; a removed owner is 404 like a stranger. After the body, under the lock that also takes the write permit, both ends are read again from the directory held then, so an upload whose body was arriving when the suspension landed is refused and never forwarded. The unsigned profile read is the one path a suspended owner keeps.

**Why it is this way.** D04 and R07 ask for 403 on a suspended owner, replacing Step 2's 404 for this one state (`docs/expectations/step-3a.md:72`, `docs/expectations/step-3a.md:196`). The second test exists because without it a write in flight could land after an archive (`docs/expectations/step-3a.md:70`, `docs/expectations/step-3a.md:253`). The end-to-end run held three uploads half sent across a suspension and saw each refused after the body with nothing stored (`docs/evidence/step-3/e2e-build.md:87`). A request already holding a permit, or a read already forwarded, runs to its end, as the contract states and the client tells the administrator (`docs/expectations/step-3a.md:70`, `crates/stratum-node-cli/src/lifecycle.rs:714`).

**Invariant:** a member state the gate does not know refuses that member in both roles and leaves the rest of the directory in use: the parser keeps the state as unknown per member (`crates/stratum-gate/src/directory.rs:72`), decisions 6 and 8 map it to `Unknown` (`crates/stratum-gate/src/directory.rs:326`, `crates/stratum-gate/src/directory.rs:341`), and the re-test treats it as suspended (`crates/stratum-gate/src/directory.rs:372`).

**Invariant:** the lease, both ends, the quota and the pause are judged with one clock reading taken after the lock is held, so neither a suspension nor the lease's end can fall between the test and the permit (`crates/stratum-gate/src/directory.rs:586`, `crates/stratum-gate/src/directory.rs:588`, `crates/stratum-gate/src/directory.rs:595`).

**Invariant:** admission routes are closed to a suspended key before any stored response is looked up, at the controller and again in the store (`crates/stratum-controller/src/api/tenant.rs:172`, `crates/stratum-controller/src/api/tenant.rs:163`, `crates/stratum-store/src/membership.rs:704`, `crates/stratum-store/src/membership.rs:918`).

## FLOW-04.6 Archive of a suspended member's pod

```mermaid
sequenceDiagram
    autonumber
    participant CL as member_archive<br/>crates/stratum-node-cli/src/lifecycle.rs:367
    participant RT as archive route<br/>crates/stratum-controller/src/api/lifecycle.rs:388
    participant DR as Directory archive_hold<br/>crates/stratum-controller/src/directory.rs:599
    participant AC as archive create<br/>crates/stratum-controller/src/archive.rs:157
    participant SG as SignerBridge sign_archive_manifest<br/>crates/stratum-controller/src/signer_client.rs:374
    participant ST as Store record_archive<br/>crates/stratum-store/src/lifecycle.rs:627
    CL->>RT: POST members pk archive, signed, 15 minute allowance (crates/stratum-node-cli/src/lifecycle.rs:585)
    RT->>RT: stored response for this operation? answer it first (crates/stratum-controller/src/api/lifecycle.rs:398)
    RT->>RT: suspended and enforced, else 409 (crates/stratum-controller/src/api/lifecycle.rs:410, crates/stratum-controller/src/api/lifecycle.rs:419)
    RT->>DR: replaced-gate hold, 409 with seconds left (crates/stratum-controller/src/api/lifecycle.rs:424)
    RT->>RT: claim the one backup or archive, take the writer lock (crates/stratum-controller/src/api/lifecycle.rs:440, crates/stratum-controller/src/api/lifecycle.rs:442)
    RT->>DR: pause pod writes, wait for the gate drained and untainted (crates/stratum-controller/src/api/lifecycle.rs:444, crates/stratum-controller/src/api/lifecycle.rs:447)
    RT->>AC: archive this member, generation and suspension number (crates/stratum-controller/src/api/lifecycle.rs:476)
    AC->>AC: that key's pod data only, tar, zstd, age (crates/stratum-controller/src/archive.rs:179)
    AC->>SG: sign the manifest under the archive purpose (crates/stratum-controller/src/archive.rs:203)
    AC->>DR: still quiet, same gate, no replaced-gate hold? (crates/stratum-controller/src/archive.rs:210)
    AC->>AC: rename staging into place (crates/stratum-controller/src/archive.rs:211)
    RT->>DR: resume writes (crates/stratum-controller/src/api/lifecycle.rs:484)
    RT->>ST: record the claim for this generation and number (crates/stratum-controller/src/api/lifecycle.rs:524)
    ST-->>RT: refused or replayed, the directory is discarded (crates/stratum-controller/src/api/lifecycle.rs:531)
    RT-->>CL: directory, entries, bytes, manifest reference (crates/stratum-controller/src/api/lifecycle.rs:510)
```

**What it shows.** The administrator's copy is taken from the pod data directory the way a backup is, under the same claim, writer lock and gate drain, and written as two files: the encrypted pod data and a manifest the signer signs under its own purpose (`crates/stratum-controller/src/archive.rs:49`, `crates/stratum-controller/src/archive.rs:52`). Only after the files are published and writes have resumed is the claim recorded against the member's current generation and suspension number, which is what `remove` will ask for. `stratumd verify-archive` checks the signer, the hash and size, the whole authenticated stream and the counts (`crates/stratum-controller/src/archive.rs:308`).

**Why it is this way.** The contract makes the archive the administrator's copy, not the owner's export, because the node cannot read a pod over HTTP as its owner (`docs/expectations/step-3a.md:93`, `docs/expectations/step-3a.md:251`). It relies on the pause as well as on `enforced`, because `enforced` does not mean earlier requests have ended (`docs/expectations/step-3a.md:71`). The replaced-gate hold covers a gate whose lease may still run and whose drained report the new gate cannot give (`crates/stratum-controller/src/directory.rs:599`, `docs/evidence/step-3/review-fixes-controller.md:85`).

**Invariant:** the archive holds that key's pod data and nothing else: the names come from the one pod-data rule, exactly the key or the key followed by a dot and a suffix, so a prefix neighbour never matches (`crates/stratum-controller/src/podarchive.rs:211`, `crates/stratum-controller/src/poddata.rs:61`).

**Invariant:** a resend is answered from the stored response before any precondition is tested again, so it neither repeats the archive nor fails on a state that has moved on (`crates/stratum-controller/src/api/lifecycle.rs:398`, `crates/stratum-store/src/lifecycle.rs:419`).

**Invariant:** writes resume on every path out, by the drop of a guard created right after the pause (`crates/stratum-controller/src/api/lifecycle.rs:445`, `crates/stratum-controller/src/api/lifecycle.rs:484`).

**Tension (scope):** the pause that protects one member's archive stops writes to every pod, and the client warns of it (`crates/stratum-node-cli/src/lifecycle.rs:374`); the pause lasts as long as reading the one pod takes, and nothing bounds it beyond the 90 s wait for the drain (`crates/stratum-controller/src/directory.rs:102`). The contract chose the backup pause on purpose (`docs/expectations/step-3a.md:93`).

## FLOW-04.7 Removal

```mermaid
flowchart TB
    IN["POST members pk remove, signed,<br/>require_archive defaults to true<br/>crates/stratum-node-core/src/members.rs:144"]
    POL["policy and grace from the running configuration<br/>crates/stratum-controller/src/api/lifecycle.rs:224"]
    LK["directory lock taken before the transaction<br/>crates/stratum-controller/src/api/lifecycle.rs:232"]
    S{"member suspended?<br/>crates/stratum-store/src/lifecycle.rs:732"}
    C409["409 conflict, nothing changed<br/>crates/stratum-store/src/lifecycle.rs:733"]
    AR{"archive required: claim for this<br/>generation and suspension number?<br/>crates/stratum-store/src/lifecycle.rs:738"}
    E409["409 archive_required<br/>crates/stratum-store/src/lifecycle.rs:745"]
    WV["waived: the administrator stored as waiver<br/>crates/stratum-store/src/lifecycle.rs:747"]
    PNB["purge_not_before: now plus the grace,<br/>never under 120 s<br/>crates/stratum-store/src/lifecycle.rs:68"]
    UP["removed, removal basis stored, slot freed<br/>crates/stratum-store/src/lifecycle.rs:755"]
    INV["every unredeemed invitation for the key revoked<br/>crates/stratum-store/src/membership.rs:1234"]
    KEYS["application keys marked for destruction<br/>crates/stratum-store/src/app_key.rs:476"]
    AU["member.removed audited with basis,<br/>earliest purge and revoked invitations<br/>crates/stratum-store/src/lifecycle.rs:806"]
    PUB["publish the revision, listing forgotten<br/>crates/stratum-controller/src/api/lifecycle.rs:243"]
    SGN["destroy the keys at the signer, naming the removal's operation,<br/>a failure wakes the key sync worker<br/>crates/stratum-controller/src/api/lifecycle.rs:244"]
    OUT["answer: state, purge_not_before, archive or waived,<br/>other members' grants untouched<br/>crates/stratum-controller/src/api/lifecycle.rs:273"]
    IN --> POL --> LK --> S
    S -- "no" --> C409
    S -- "yes" --> AR
    AR -- "required, no match" --> E409
    AR -- "required, match" --> PNB
    AR -- "waived" --> WV --> PNB
    PNB --> UP --> INV --> KEYS --> AU --> PUB --> SGN --> OUT
```

**What it shows.** Removal is a state change and nothing on disk. In one transaction the member becomes `removed`, the removal basis (the archive reference or the waiver) and the earliest purge time are stored, every invitation still open for the key is revoked and the member's application keys are marked for destruction. The new revision drops the member from the directory, so the gate answers 404 for their pod and 403 for their requests. The answer tells the administrator that grants other members wrote for this key are not touched. After the commit the route destroys the keys at the signer, and each `key.destroyed` record names the removal's operation (`crates/stratum-controller/src/signer_client.rs:645`, `crates/stratum-controller/src/signer_client.rs:649`); a destruction the key sync worker finishes later names none, because the store does not keep the removal's operation on the key (`crates/stratum-controller/src/signer_client.rs:506`).

**Why it is this way.** "Removal is not deletion" (`docs/expectations/step-3a.md:91`); a waiver is part of the signed request and audited (`docs/expectations/step-3a.md:95`); the grace is fixed at removal and floored at 120 s, which outlasts any signed request made under the old membership (`docs/expectations/step-3a.md:96`, `crates/stratum-store/src/lifecycle.rs:57`). Revoking open invitations is half of the rule that nothing from one generation acts on the next (`docs/expectations/step-3a.md:102`).

**Invariant:** changing `membership.removal_grace_days` later never shortens a grace already given: the time is computed once and stored on the row (`crates/stratum-store/src/lifecycle.rs:749`, `crates/stratum-store/src/lifecycle.rs:757`), and purge reads that stored time (`crates/stratum-store/src/lifecycle.rs:1030`).

**Invariant:** the client checks that the node's recorded basis matches what it asked for, and refuses an answer that cites an archive when it waived one, or the reverse (`crates/stratum-node-cli/src/lifecycle.rs:476`).

**Tension (scope):** cancel takes the writer lock before its transaction (`crates/stratum-controller/src/api/members.rs:416`); suspend and remove do not (`crates/stratum-controller/src/api/lifecycle.rs:103`, `crates/stratum-controller/src/api/lifecycle.rs:232`), so a repair in flight can finish after a member is suspended or removed. The review rejected the change on cost, since the lock would queue every suspension behind an archive's drain of up to 90 s, and argued the data effect is nil because removal deletes nothing (`docs/evidence/step-3/review-fixes-controller.md:92`, `docs/evidence/step-3/review-fixes-controller.md:95`).

**Open:** the node cannot list grants other members wrote for the removed key; it can only say so (`crates/stratum-controller/src/api/lifecycle.rs:46`, `crates/stratum-node-cli/src/lifecycle.rs:51`). The contract names re-admission of the same key as one of two owner-level choices still open to overturn (`docs/expectations/step-3a.md:233`).

## FLOW-04.8 The offline purge

```mermaid
flowchart TB
    CMD["stratumd purge, compose profile purge,<br/>no network, state and pods read-write<br/>deploy/compose.yml:356"]
    LCK{"exclusive non-blocking flock beside the state<br/>directory, shared with serve and restore?<br/>crates/stratum-controller/src/statelock.rs:106"}
    BEG["store begin_purge<br/>crates/stratum-controller/src/purge.rs:173"]
    ST{"removed or cancelled?<br/>crates/stratum-store/src/lifecycle.rs:1021"}
    GR{"now at or after purge_not_before?<br/>crates/stratum-store/src/lifecycle.rs:1032"}
    CK{"now not earlier than the last audit record?<br/>crates/stratum-store/src/lifecycle.rs:1035"}
    RS{"a purge of this generation begun and not done?<br/>crates/stratum-store/src/lifecycle.rs:853"}
    RES["resume, nothing appended<br/>crates/stratum-store/src/lifecycle.rs:855"]
    PB["purge.begun appended<br/>crates/stratum-store/src/lifecycle.rs:864"]
    SAY["print member, generation and what it rests on,<br/>stop if the console cannot be written<br/>crates/stratum-controller/src/main.rs:391"]
    DEL["delete that key's pod data relative to one pods<br/>descriptor, no links followed, no mounts crossed<br/>crates/stratum-controller/src/poddata.rs:561"]
    MNT["refused, nothing deleted: no mount ID<br/>from the kernel<br/>crates/stratum-controller/src/poddata.rs:579"]
    SYN["sync pods<br/>crates/stratum-controller/src/poddata.rs:594"]
    PD["purge.done appended<br/>crates/stratum-store/src/lifecycle.rs:908"]
    END["deleted entries listed, backups and archives<br/>still hold their copies<br/>crates/stratum-controller/src/main.rs:406"]
    RF["refused, exit non-zero, nothing deleted<br/>crates/stratum-controller/src/main.rs:387"]
    CMD --> LCK
    LCK -- "held elsewhere" --> RF
    LCK -- "taken" --> BEG --> ST
    ST -- "no" --> RF
    ST -- "yes" --> GR
    GR -- "no" --> RF
    GR -- "yes" --> CK
    CK -- "no" --> RF
    CK -- "yes" --> RS
    RS -- "yes" --> RES --> SAY
    RS -- "no" --> PB --> SAY
    SAY --> DEL
    DEL -- "mount unknown" --> MNT
    DEL -- "deleted" --> SYN --> PD --> END
```

**What it shows.** Purge is the one path that deletes a departed member's data, run by hand from its own container with the node stopped. The store decides whether the key may be purged and brackets the deletion with `purge.begun` and `purge.done`; the deletion itself works on one opened `pods/` descriptor and the key's own entries. A run killed at any step leaves `purge.begun` without `purge.done`, and the next run resumes and finishes without appending a second `purge.begun`.

**Why it is this way.** Purge is "offline, explicit and delayed", deletes by descriptor and can be resumed (`docs/expectations/step-3a.md:97`, `docs/expectations/step-3a.md:98`); departure is two acts because deleting a person's data cannot be undone (`docs/expectations/step-3a.md:247`). The lock sits beside the state directory, not in it, so it also serves a restore that needs that directory empty (`crates/stratum-controller/src/statelock.rs:97`).

**Invariant:** the basis is on the console before anything is deleted; if it cannot be written the purge stops with nothing removed and stays begun (`crates/stratum-controller/src/main.rs:388`, `crates/stratum-controller/src/main.rs:401`).

**Invariant:** purge deletes the live copy only and says so; earlier backups and archives keep the data (`crates/stratum-controller/src/main.rs:407`, `docs/expectations/step-3a.md:99`).

**Invariant:** deletion fails closed where a mount point cannot be ruled out: with no mount ID from the kernel for `pods/`, it refuses before listing anything (`crates/stratum-controller/src/poddata.rs:578`, `crates/stratum-controller/src/poddata.rs:579`).

**Invariant:** no background process deletes pod data: the controller mounts the pods volume read-only, and only purge and restore mount it writable besides the pod service (`deploy/compose.yml:107`, `deploy/compose.yml:381`, `deploy/compose.yml:294`).

**Open:** the lock excludes `serve` and `restore` only; nothing in purge checks that the gate and the pod server are stopped, which the contract leaves to the operator's procedure (`docs/expectations/step-3a.md:97`, `crates/stratum-controller/src/purge.rs:167`).

**Open:** the end-to-end proof that purge does not cross a nested mount is an ignored test that was not run in the build container, and the two host trials, a million-file pod measured during a suspension and the full sequence on the target host, were not run either (`docs/evidence/step-3/controller-build.md:282`, `docs/evidence/step-3/controller-build.md:283`).

## FLOW-04.9 Re-admission of a departed key

```mermaid
flowchart TB
    PRE["controller tests the pod data set before the store call,<br/>failing closed to present<br/>crates/stratum-controller/src/poddata.rs:312"]
    ISS{"issue: key departed and any pod data present?<br/>crates/stratum-store/src/membership.rs:512"}
    I409["409 pod_data_present<br/>crates/stratum-store/src/membership.rs:513"]
    INV["invitation stored for generation plus one<br/>crates/stratum-store/src/membership.rs:515"]
    RSU{"redeem: signer suspended?<br/>crates/stratum-store/src/membership.rs:704"}
    R403["403 suspended<br/>crates/stratum-store/src/membership.rs:708"]
    RST{"stored response for this event?<br/>crates/stratum-store/src/membership.rs:710"}
    RPL["stored response returned<br/>crates/stratum-store/src/membership.rs:711"]
    RAM{"signer holds a slot?<br/>crates/stratum-store/src/membership.rs:714"}
    AM["existing membership, nothing consumed<br/>crates/stratum-store/src/membership.rs:715"]
    RG{"invitation issued, names the signer<br/>and the next generation?<br/>crates/stratum-store/src/membership.rs:740"}
    RPD{"pod data present at redemption?<br/>crates/stratum-store/src/membership.rs:746"}
    R409["409 pod_data_present<br/>crates/stratum-store/src/membership.rs:747"]
    CAP{"slots used below max_tenants?<br/>crates/stratum-store/src/membership.rs:750"}
    RDM["readmit: reserved, next generation, row cleared,<br/>member.reserved with the previous generation<br/>crates/stratum-store/src/membership.rs:762"]
    PRE --> ISS
    ISS -- "yes" --> I409
    ISS -- "no" --> INV --> RSU
    RSU -- "yes" --> R403
    RSU -- "no" --> RST
    RST -- "yes" --> RPL
    RST -- "no" --> RAM
    RAM -- "yes" --> AM
    RAM -- "no, departed" --> RG
    RG -- "yes" --> RPD
    RPD -- "yes" --> R409
    RPD -- "no" --> CAP
    CAP -- "yes" --> RDM
```

**What it shows.** A `removed` or `cancelled` key can come back only when none of its pod data is on disk, tested by the controller when the invitation is issued and again when it is redeemed. The invitation names the next generation; the redemption must create exactly that generation, then resets the existing row to `reserved` and records the previous generation and state in the audit record. A cancelled key that never had pod data needs no purge.

**Why it is this way.** Re-admission reuses the key's row, after purge (`docs/expectations/step-3a.md:101`); one row per key keeps D10's identity rule while letting a person return without inheriting old data (`docs/expectations/step-3a.md:248`). The pod-data test is made at both points because data can appear between them (E3a.20, `docs/expectations/step-3a.md:174`).

**Invariant:** the presence test fails closed: an entry of any type with a matching name counts, and an unreadable pod data root counts as present (`crates/stratum-controller/src/poddata.rs:318`, `crates/stratum-controller/src/poddata.rs:322`).

**Invariant:** the controller computes presence for issue and redemption from the same rule and passes it into the store, which never looks at the filesystem (`crates/stratum-controller/src/api/members.rs:250`, `crates/stratum-controller/src/api/tenant.rs:200`, `crates/stratum-store/src/lifecycle.rs:81`).

**Tension (scope):** the presence probe runs before the store transaction, so a provisioning call for the earlier membership that timed out locally and lands at the pod server after the redemption commits is not seen (`crates/stratum-controller/src/api/tenant.rs:200`, `crates/stratum-store/src/membership.rs:746`). The store review found no store-only fix (`docs/evidence/step-3/review-fixes-store.md:67`, `docs/evidence/step-3/review-fixes-store.md:69`); the contract accepts the result, an empty pod created for the same key, as review R10 (`docs/expectations/step-3a.md:227`).

**Open:** a returning key regains whatever access other members' ACLs still grant it, which the node cannot read (`docs/expectations/step-3a.md:103`); the contract names this one of two owner-level choices, the alternative being to refuse a departed key for good (`docs/expectations/step-3a.md:221`, `docs/expectations/step-3a.md:233`).


## FLOW-04.10 A suspension end to end, with the signer half retried

```mermaid
sequenceDiagram
    autonumber
    participant CL as member_suspend<br/>crates/stratum-node-cli/src/lifecycle.rs:212
    participant RT as suspend route<br/>crates/stratum-controller/src/api/lifecycle.rs:93
    participant DR as Directory reserve<br/>crates/stratum-controller/src/directory.rs:495
    participant ST as Store suspend_member<br/>crates/stratum-store/src/lifecycle.rs:448
    participant SG as SignerBridge sync_owner_keys<br/>crates/stratum-controller/src/signer_client.rs:619
    participant GT as gate poller run<br/>crates/stratum-gate/src/poller.rs:110
    CL->>RT: POST members pk suspend, signed, node and operation ID (crates/stratum-node-cli/src/lifecycle.rs:218)
    RT->>DR: take the directory lock, read the next revision (crates/stratum-controller/src/api/lifecycle.rs:103)
    RT->>RT: enforcement the new suspension would have (crates/stratum-controller/src/api/lifecycle.rs:107)
    RT->>ST: one transaction: replay check, administrator, state guard (crates/stratum-controller/src/api/lifecycle.rs:113)
    ST->>ST: suspended, number plus one, member.suspended audited (crates/stratum-store/src/lifecycle.rs:480)
    ST->>ST: application keys gain reason suspension (crates/stratum-store/src/lifecycle.rs:500)
    ST-->>RT: stored response names state, enforcement, revision, number (crates/stratum-controller/src/api/lifecycle.rs:118)
    RT->>DR: publish the revision, record it as first listing (crates/stratum-controller/src/api/lifecycle.rs:128)
    RT->>SG: disable the member's keys at the signer, naming the operation (crates/stratum-controller/src/api/lifecycle.rs:133)
    alt the signer does not confirm
        RT->>RT: log deferred, wake the key sync worker (crates/stratum-controller/src/api/lifecycle.rs:141)
    end
    RT-->>CL: 200 suspended, enforcing (crates/stratum-controller/src/api/lifecycle.rs:151)
    GT->>DR: long poll wakes, answer lists the member as suspended (crates/stratum-controller/src/api/gate.rs:166)
    GT->>GT: apply, lease runs from the poll's sending (crates/stratum-gate/src/poller.rs:129)
    GT->>DR: next poll reports the applied revision (crates/stratum-controller/src/directory.rs:543)
    CL->>RT: with wait, GET the member every 2 s (crates/stratum-node-cli/src/lifecycle.rs:620)
    RT-->>CL: enforcement is enforced, computed at the read (crates/stratum-controller/src/api/lifecycle.rs:302)
```

**What it shows.** The suspension is a store write and a directory revision, joined by the directory lock: the route reserves the lock before the transaction, names in the stored response the revision that will first list the suspension, commits, then publishes that revision and records it as the suspension's listing. Nothing reaches the pod server or the member. The gate learns of it by its ordinary long poll, and its next poll reports the revision it holds, which is what turns `enforcing` into `enforced`. After the publish the route disables the member's application keys at the signer. If the signer does not confirm, the route still answers 200, logs the disable as deferred and wakes the key sync worker, which retries with a doubling wait until every key is confirmed at its revision (`crates/stratum-controller/src/api/lifecycle.rs:140`, `crates/stratum-controller/src/keysync.rs:155`). The client returns at once or, with `--wait`, reads the member until enforced, for at most 330 s by default (`crates/stratum-node-cli/src/lifecycle.rs:35`).

**Why it is this way.** "Suspension is a change to the directory" (`docs/expectations/step-3a.md:64`): the gate already refuses a requester who is not `active` and already learns membership by long poll, so no new channel or key is needed (E3a.5, `docs/expectations/step-3a.md:159`). The revision cannot be seen before the commit because the lock is held from before the transaction until the publish (`crates/stratum-controller/src/directory.rs:400`, `crates/stratum-controller/src/directory.rs:420`). The retry of the signer half came with review finding S01 (`docs/evidence/step-3/review-fixes-3b1-controller.md:66`).

**Invariant:** the client never reports a stale `enforced`: on a resend the stored answer may belong to a suspension since resumed, so with a wait it always reads, and it refuses if the member's state or suspension number no longer match (`crates/stratum-node-cli/src/lifecycle.rs:231`, `crates/stratum-node-cli/src/lifecycle.rs:629`).

**Invariant:** the lock order is core then directory, so a membership change and a directory answer never deadlock (`crates/stratum-controller/src/directory.rs:495`, `crates/stratum-controller/src/api/lifecycle.rs:96`, `crates/stratum-controller/src/api/lifecycle.rs:103`).

**Invariant:** the gate refuses a suspended member's application keys whether or not the signer has confirmed the disable, because the directory lists an application key only while its owner is `active` (`crates/stratum-store/src/app_key.rs:1147`).

**Invariant:** resume orders the two halves the other way: it confirms re-enabled keys with the signer before it publishes the revision, so `app_keys` never lists a key the signer has not confirmed (`crates/stratum-controller/src/api/lifecycle.rs:186`, `crates/stratum-controller/src/api/lifecycle.rs:196`); suspend and remove publish first and tell the signer after (`crates/stratum-controller/src/api/lifecycle.rs:128`, `crates/stratum-controller/src/api/lifecycle.rs:243`).
