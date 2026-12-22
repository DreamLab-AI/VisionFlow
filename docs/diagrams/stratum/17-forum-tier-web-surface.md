---
id: FLOW-10
title: The forum tier and web surface, browser origins, steward invitations and the profile card
area: stratum
governing: [../stratum/docs/expectations/forum-tier.md, ../stratum/docs/expectations/web-surface.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/web-surface.md, ../stratum/docs/crates/stratum-gate.md, ../stratum/docs/design/ADR.md]
adrs: [D03, D04]
sources:
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-gate/src/directory.rs
  - ../stratum/crates/stratum-gate/src/web.rs
  - ../stratum/crates/stratum-gate/src/ratelimit.rs
  - ../stratum/crates/stratum-gate/src/http.rs
  - ../stratum/crates/stratum-node-core/src/origin.rs
  - ../stratum/crates/stratum-node-core/src/profile.rs
  - ../stratum/crates/stratum-node-config/src/rules.rs
  - ../stratum/crates/stratum-node-config/src/schema.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/api/gate.rs
  - ../stratum/crates/stratum-controller/src/api/steward.rs
  - ../stratum/crates/stratum-store/src/membership.rs
  - ../stratum/crates/stratum-store/src/schema.rs
  - ../stratum/crates/stratum-node-cli/src/steward.rs
  - ../stratum/crates/stratum-node-cli/src/profile.rs
  - ../stratum/crates/stratum-node-cli/src/exit.rs
  - ../stratum/crates/stratum-web-core/src/state.rs
  - ../stratum/crates/stratum-web-core/src/route.rs
  - ../stratum/crates/stratum-web-core/src/profile.rs
  - ../stratum/crates/stratum-web-core/src/sign.rs
  - ../stratum/crates/stratum-web/src/net.rs
  - ../stratum/docs/expectations/forum-tier.md
  - ../stratum/docs/expectations/forum-tier-instance.md
  - ../stratum/docs/expectations/web-surface.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/public-origin.md
  - ../stratum/docs/web-surface.md
  - ../stratum/docs/crates/stratum-gate.md
  - ../stratum/docs/crates/stratum-web.md
  - ../stratum/docs/crates/stratum-web-core.md
  - ../stratum/docs/design/ADR.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/gate/04-web-page-logic.md` (GT-04), `docs/diagrams/gate/05-browser-view-and-build.md` (GT-05) and `docs/diagrams/node/05-membership-admission-and-pod-provisioning.md` (ND-05)."
---

## For developers

A node's gate serves two kinds of browser caller. The first is the node's own front page: a WebAssembly page compiled into the gate binary from `stratum-web` (the view layer) and `stratum-web-core` (every decision, no I/O), served at `/` and under `/_stratum` and never forwarded anywhere (`crates/stratum-gate/src/handler.rs:765-774`, `docs/crates/stratum-web.md:17`, `docs/crates/stratum-web-core.md:9`). The second is a page on another site, such as a forum, that the operator has listed in `node.browser_origins`. The gate answers that origin's preflight itself and adds CORS fields to the answers of three route classes: pod paths, the four admission routes and the steward route (`crates/stratum-gate/src/handler.rs:104-111`, `crates/stratum-gate/src/handler.rs:812-819`). Every request is still judged by its NIP-98 signature over the node's canonical URL, never over the caller's origin (`crates/stratum-gate/src/handler.rs:1399-1402`).

Decision D03 lets the administrator or a steward, a key listed in `membership.stewards`, issue an invitation, and a steward may do nothing else (`docs/design/ADR.md:9`). The steward route is a gate route class with its own signature budget, per-steward window and resend window (`crates/stratum-gate/src/handler.rs:1744-1851`), and a controller handler that re-decides stewardship and issues in one store transaction (`crates/stratum-controller/src/api/steward.rs:108-174`). The profile card is a small JSON-LD document at `profile/card.jsonld` that the gate serves unsigned only when it names its owner (`crates/stratum-gate/src/handler.rs:2130-2132`).

Read this topic to learn: how the web page, the CORS layer, the steward route and the card are laid out against the gate and the controller; how a browser request from a listed origin is decided; how a steward invitation is issued and what refuses it; the states of an invitation; the decision flow that serves or hides a card; the stages of the page's join screen; and who may reach what. The seven fixed-order pod decisions, the directory long poll and the write permits are NODE-04 and are cited here by id only. The instance-file wrapper (cases FT47 to FT54, `docs/expectations/forum-tier-instance.md:15-22`) and the client's TLS transport (`docs/expectations/public-origin.md:29-32`) are not drawn.

## For the business

Two things make a node usable by people who never open a terminal. A member can open the node's own address in a browser with a signing extension and see their pod, upload files, read their public profile card and join with an invitation. And an operator can let a partner site, such as a forum, talk to members' pods from the member's own browser, by naming that site in the node's configuration. Nothing else about the node's rules changes: the partner's page can do in the browser exactly what the member's key can do, so the list is a statement of trust in that site, and at most eight sites may be listed.

The operator can also name up to four stewards, usually a forum's service key. A steward can invite new people while the node has free places, and can do nothing else: it cannot invite itself, a current member, or anyone the administrator removed or cancelled, and it cannot suspend, remove or look anyone up. Removing a steward, or removing a site from the list, takes effect immediately, even in the middle of a larger change that has to wait for a restart. The public profile card is a short document that says a web address belongs to a member's key. The node shows it to anyone only if it names that member and nobody else.

## FLOW-10.1 What the forum tier and web surface are made of

```mermaid
flowchart TB
    CFG["node.browser_origins, up to 8, and membership.stewards, up to 4<br/>both apply class Live<br/>crates/stratum-node-config/src/schema.rs:474-488"]
    RUN["Runtime in force: running list intersected with the<br/>held revision, so a removal is live and an addition waits<br/>crates/stratum-controller/src/boot.rs:142-176"]
    DIR["directory answer to the gate carries both lists<br/>crates/stratum-controller/src/api/gate.rs:201-202"]
    subgraph gate["stratum-gate, member listener"]
        CHK["directory refused whole if a list breaks the<br/>configuration rule, held directory kept<br/>crates/stratum-gate/src/directory.rs:240-251"]
        CLS["classify target: web, tenant, steward, admission, pod<br/>crates/stratum-gate/src/handler.rs:759-809"]
        COR["Cors::judge: vary and allowed origin<br/>crates/stratum-gate/src/handler.rs:151-170"]
        WEB["web surface answered from memory<br/>crates/stratum-gate/src/handler.rs:1016-1063"]
        STW["steward route<br/>crates/stratum-gate/src/handler.rs:1744-1851"]
        CARD["unsigned profile read<br/>crates/stratum-gate/src/handler.rs:1914-1955"]
    end
    subgraph page["the front page, compiled into the gate"]
        WCORE["stratum-web-core: update, Request, authorise<br/>crates/stratum-web-core/src/state.rs:864"]
        WVIEW["stratum-web: fetch, same-origin only<br/>crates/stratum-web/src/net.rs:52-59"]
        DIST["five embedded files, include_bytes<br/>crates/stratum-gate/src/web.rs:71-95"]
    end
    CTL["controller: steward handler and store<br/>crates/stratum-controller/src/api/steward.rs:108-174"]
    POD["pod server, internal network only"]
    CFG --> RUN --> DIR --> CHK --> CLS
    CLS --> COR
    CLS --> WEB --> DIST
    WCORE --> WVIEW
    DIST -.->|served as the page| WVIEW
    COR --> STW --> CTL
    COR --> CARD --> POD
```

**What it shows.** Two configuration lists travel from the operator's file to the gate through the controller's directory, and the gate reads them as data, not as code paths of its own. `classify` names the route before anything else is decided, and the web surface owns `/` and everything at or under `/_stratum`, so no later branch and no upstream sees such a path (`crates/stratum-gate/src/handler.rs:765-774`, `crates/stratum-gate/src/web.rs:180-185`). `Cors::judge` yields no CORS behaviour unless the request is on the member listener, on a CORS route, with at least one origin listed (`crates/stratum-gate/src/handler.rs:157-162`). The page itself is a same-origin fetcher: it sets `credentials: omit`, `redirect: error` and `mode: same-origin`, so it never takes part in CORS (`crates/stratum-web/src/net.rs:55-59`). The embedded five files are `index.html`, `app.css`, `boot.js`, `stratum_web.js` and `stratum_web_bg.wasm` (`crates/stratum-gate/src/web.rs:71-95`).

**Why it is this way.** The page promises nothing a listed origin could use to reach it: its script and style are allowed only from `<origin>/_stratum/assets/`, never `'self'`, because members' files share the origin (`crates/stratum-gate/src/web.rs:311-336`). The two lists are `Live` so that an operator can withdraw trust during an incident without a restart (`crates/stratum-node-config/src/schema.rs:486`, `docs/expectations/forum-tier.md:32`).

**Invariant:** a directory answer whose `browser_origins` the configuration rule would refuse, or whose `stewards` hold a malformed, repeated or fifth key, is refused whole and the gate keeps the directory it held (`crates/stratum-gate/src/directory.rs:240-251`). The same function, `check_browser_origins`, decides both sides (`crates/stratum-node-config/src/rules.rs:45-48`, `crates/stratum-node-core/src/origin.rs:209-232`).

**Invariant:** a removal from either list is live in the same apply as a restart-class change and an addition is not, because the controller takes the running list less whatever a held revision no longer names (`crates/stratum-controller/src/boot.rs:142-150`, `crates/stratum-controller/src/boot.rs:170-176`).

**Open:** no browser test exists in the repository. Four of the five browser cases were run once with a test provider rather than PodKey itself, and the case for PodKey signing a request the page already signed (WS92) is open (`docs/crates/stratum-web.md:56-57`). The committed bundle is checked against its source natively and by a CI rebuild that has not yet run on GitHub (`docs/crates/stratum-web.md:27`, `docs/expectations/web-surface.md:181`).

**Open:** the brief for this topic names a "setup page" of the web surface. The release has no screen by that name: the doorway, pod, profile, applications and join screens are the five routes (`crates/stratum-web-core/src/route.rs:19-30`), and the only "set up" text is the join screen's note about the profile card (`docs/web-surface.md:47`).

## FLOW-10.2 One browser request from a listed origin

```mermaid
sequenceDiagram
    participant BR as Forum page in a browser
    participant GT as Gate member listener
    participant DR as Directory held by the gate
    participant PS as Pod server
    BR->>GT: OPTIONS pod path, Origin, request method PUT (crates/stratum-gate/src/handler.rs:890)
    GT->>DR: Host must be the canonical authority, else 421 (crates/stratum-gate/src/handler.rs:829-839)
    GT->>DR: Origin must be canonical or listed here, else 403 origin_refused (crates/stratum-gate/src/handler.rs:840-850)
    GT->>GT: method and fields must be the route's own, else 403 preflight_refused (crates/stratum-gate/src/handler.rs:955-965)
    GT-->>BR: 204 with Allow-Origin, Methods, Headers, Max-Age 600, Vary, no credentials (crates/stratum-gate/src/handler.rs:975-984)
    BR->>GT: PUT with Authorization signed for canonical origin plus path (crates/stratum-gate/src/handler.rs:1399)
    GT->>DR: lease current, method, then member and owner standing (crates/stratum-gate/src/handler.rs:1323-1327)
    GT->>DR: 6 member listener admits, unknown or refused key is 403 (crates/stratum-gate/src/handler.rs:1384-1395)
    GT->>GT: 7 verify signature, URL, method, time (crates/stratum-gate/src/handler.rs:1400-1402)
    GT->>PS: forwarded request, six fixed fields (crates/stratum-gate/src/handler.rs:342-349)
    PS-->>GT: answer with whatever fields it chose
    GT->>GT: keep the 20 allow-listed fields, add the gate's three (crates/stratum-gate/src/handler.rs:1648-1654)
    GT-->>BR: answer plus Allow-Origin naming the request Origin, Expose-Headers, Vary Origin once (crates/stratum-gate/src/handler.rs:216-246)
    Note over GT,BR: an Origin that differs in any byte from a listed entry gets 403 with no Access-Control field (crates/stratum-gate/src/handler.rs:840-842)
```

**What it shows.** The preflight is decided at 2a, after the host and origin test and before the lease, the method and any membership decision, so it is identical for a member's pod, an unknown key's pod and a path that names nothing (`crates/stratum-gate/src/handler.rs:887-893`, `docs/expectations/forum-tier.md:42`). It takes no rate token and reaches neither the pod server nor the controller (`crates/stratum-gate/src/handler.rs:914-917`). The actual request then runs the ordinary pod decisions of NODE-04.1 unchanged; the gate verifies against `directory.origin.origin` plus the target, so a signature made for the forum's own origin does not verify (`crates/stratum-gate/src/handler.rs:1399-1402`, `docs/expectations/forum-tier.md:58`). Every refusal made after classification while a directory is held carries the CORS fields, so the browser can read the 4xx and show it (`crates/stratum-gate/src/handler.rs:884-886`, `crates/stratum-gate/src/handler.rs:911`).

**Why it is this way.** The CORS fields have two writers only, `Cors::allow_fields` for answers and `Cors::preflight_fields` for the 204, so no other code can add a credentials flag or a wildcard (`crates/stratum-gate/src/handler.rs:174-203`). A cached preflight is kept at 600 seconds because it grants nothing: each real request is judged against the directory the gate holds now, so a removed origin is refused on its next request (`crates/stratum-gate/src/handler.rs:63`, `docs/expectations/forum-tier.md:98`).

**Invariant:** `Access-Control-Allow-Origin` is only ever the request's own listed `Origin`, never `*`, and no `Access-Control-Allow-Credentials` is written anywhere (`crates/stratum-gate/src/handler.rs:174-181`, `crates/stratum-gate/src/handler.rs:193-202`).

**Invariant:** an answer from the pod server cannot carry its own CORS fields or any field outside the allow-list, and an answer from the controller loses every `access-control-` field, so only the gate's own reach the caller (`crates/stratum-gate/src/handler.rs:1649`, `crates/stratum-gate/src/http.rs:833`).

**Invariant:** a listed origin is matched byte for byte and only on a CORS route of the member listener: on a tenant route, the front page or the WebSocket stream, `cors.allowed` is empty, so the same line refuses it 403 (`crates/stratum-gate/src/handler.rs:812-818`, `crates/stratum-gate/src/handler.rs:840-850`).

**Tension:** `origin_refused` is only the log decision; the JSON code of that 403 stays `forbidden` so that alpha.13 answers keep their bytes, which means the browser cannot tell a refused origin from any other forbidden answer (`crates/stratum-gate/src/handler.rs:844-849`, `docs/expectations/forum-tier.md:155`).

## FLOW-10.3 A steward issues an invitation

```mermaid
sequenceDiagram
    participant ST as Steward client or forum page
    participant GT as Gate steward route
    participant CT as Controller steward handler
    participant DB as Store transaction
    ST->>GT: POST steward invitations, NIP-98 over canonical URL (crates/stratum-gate/src/handler.rs:779-782)
    GT->>GT: member listener, POST only, lease current (crates/stratum-gate/src/handler.rs:1753-1764)
    GT->>GT: Authorization required, application keys refused (crates/stratum-gate/src/handler.rs:1765-1780)
    GT->>GT: every claimed key draws on the stranger budget (crates/stratum-gate/src/handler.rs:1788-1793)
    GT->>GT: verify signature, a steward may be stale (crates/stratum-gate/src/handler.rs:1796-1808)
    GT->>GT: valid but not a listed steward is 403 forbidden (crates/stratum-gate/src/handler.rs:1809-1816)
    GT->>GT: body at most 64 KiB, payload tag equals SHA-256 (crates/stratum-gate/src/handler.rs:1819-1829)
    GT->>GT: steward window counts a fresh event once, resends apart (crates/stratum-gate/src/ratelimit.rs:494-515)
    GT->>CT: three fields forwarded over the tenant socket (crates/stratum-gate/src/handler.rs:1851)
    CT->>CT: stewardship decided again, not a steward is 403 (crates/stratum-controller/src/api/steward.rs:113-125)
    CT->>CT: node must be this node, invitations enabled (crates/stratum-controller/src/api/steward.rs:127-132)
    CT->>CT: expires_in within the steward limit (crates/stratum-controller/src/api/steward.rs:133-140)
    CT->>DB: issue_steward_invitation with max_tenants (crates/stratum-controller/src/api/steward.rs:157-159)
    DB->>DB: replay check, then self, departed, member refusals (crates/stratum-store/src/membership.rs:584-609)
    DB->>DB: held slots plus outstanding invitations below max_tenants (crates/stratum-store/src/membership.rs:617-623)
    DB-->>CT: invitation row with steward as issuer, audit via steward (crates/stratum-store/src/membership.rs:630-653)
    CT-->>ST: 201 with invitation and join_url (crates/stratum-controller/src/api/steward.rs:162-169)
    Note over ST,CT: the invitee redeems at the ordinary admission routes, see FLOW-04
```

**What it shows.** The gate spends the steward's window only for a fully verified, new event from a listed key: no signature, a spent stranger budget, a bad signature, a validly signed non-steward, an oversized body and a payload mismatch are each refused first and touch no steward window (`docs/expectations/forum-tier.md:96`). A stale event from a listed steward still verifies "freshness aside" so that a resend reaches the controller's stored answer, and counts only in the gate-wide resend window (`crates/stratum-gate/src/handler.rs:1798-1806`, `crates/stratum-gate/src/ratelimit.rs:505-514`). The controller repeats the stewardship check twice, once from the verified signer before authentication and once after, so a steward removed between the gate's directory and the request is refused (`crates/stratum-controller/src/api/steward.rs:113-125`). The store refuses in this order, after the replay check: self-invitation, a key whose membership ended, a key that is a member, then capacity (`crates/stratum-store/src/membership.rs:600-623`). The client prints the join link only after checking that the node, subject, origin and link in the answer are the ones it asked for (`crates/stratum-node-cli/src/steward.rs:138-150`).

**Why it is this way.** A steward's power is to fill free slots with new keys. The refusals are decided inside the issue transaction so that a refused key spends no capacity and writes nothing (`crates/stratum-store/src/membership.rs:595-607`). Capacity counts members holding a slot plus issued, unexpired invitations, so two stewards racing for the last place get one invitation (`crates/stratum-store/src/membership.rs:617-623`, `docs/expectations/forum-tier.md:84-85`). The three refusals have distinct client exit codes so a forum can say what went wrong (`crates/stratum-node-cli/src/exit.rs:365`, `crates/stratum-node-cli/src/exit.rs:380`).

**Invariant:** a steward's invitation records the steward, not the administrator, as issuer and its audit record carries `via: steward` (`crates/stratum-store/src/membership.rs:608`, `crates/stratum-store/src/membership.rs:652-653`).

**Invariant:** stewardship is decided twice, by the gate from the directory and by the controller from the runtime in force, and the controller's decision is the one that writes (`crates/stratum-gate/src/directory.rs:353-355`, `crates/stratum-controller/src/api/steward.rs:123-125`).

**Invariant:** the gate forwards only `Authorization`, `Content-Type` and `Content-Length` of the steward request and answers only the steward route's own methods (`crates/stratum-gate/src/handler.rs:96`, `crates/stratum-gate/src/handler.rs:116-121`).

**Tension:** anyone who holds one captured steward request, of any age, can keep the gate-wide resend window spent, so every steward's resends and stale fetches get 429 until each signs a new event, and junk traffic at the stranger budget's rate turns every validly signed non-steward's 403 into a 401. The contract records both as deliberate (`docs/expectations/forum-tier.md:96`, `docs/expectations/forum-tier.md:178`).

**Debt:** the contract's follow-ups F4 and F5 are not fixed: a raised `membership.removal_grace_days` waits for the restart, and the lint that bans the five admission settings' accessors outside `Runtime` does not cover every path to them (`docs/expectations/forum-tier.md:185-186`).

## FLOW-10.4 The states of an invitation

```mermaid
stateDiagram-v2
    [*] --> Issued: administrator or steward issues, crates/stratum-store/src/membership.rs:630-633
    Issued --> Redeemed: admission redeem consumes it, crates/stratum-store/src/membership.rs:876
    Issued --> Revoked: administrator revokes, crates/stratum-store/src/membership.rs:712
    Issued --> Revoked: cancel or remove of the subject revokes it, crates/stratum-store/src/membership.rs:1382
    Issued --> Expired: now reaches expires_at, derived and not stored, crates/stratum-store/src/membership.rs:160
    Redeemed --> [*]
    Revoked --> [*]
    Expired --> [*]
    note right of Issued
        counts toward free capacity until it expires
        crates/stratum-store/src/membership.rs:1510
        a steward key removed from the list does not revoke it
        docs/expectations/forum-tier.md:87
    end note
```

**What it shows.** An invitation is stored in three states, `issued`, `redeemed` and `revoked`, and `expired` exists only as a reading of an issued invitation at a given time (`crates/stratum-store/src/schema.rs:176`, `crates/stratum-store/src/membership.rs:158-164`). A redemption of an expired, revoked or already redeemed invitation is refused with a distinct error (`crates/stratum-store/src/membership.rs:848-853`). The steward's authority is not part of this machine: a steward invitation and an administrator invitation are the same row, differing only in the issuer column and the audit detail, and are redeemed exactly alike (`docs/expectations/forum-tier.md:90`, `docs/expectations/forum-tier.md:161`).

**Why it is this way.** There is no separate steward state because nothing a steward does is reversible by the steward; only the administrator revokes. Removing a key from `membership.stewards` refuses its next request and leaves what it issued standing until expiry or revocation (`crates/stratum-node-config/src/schema.rs:599-601`).

**Invariant:** an invitation is consumed only from `issued`, by a guarded update, so a second redemption affects no row (`crates/stratum-store/src/membership.rs:876`).

**Open:** the `invitation` table's check lists only `issued`, `redeemed` and `revoked` (`crates/stratum-store/src/schema.rs:176`), while the public `InvitationState` has a fourth value, `expired` (`crates/stratum-store/src/membership.rs:53-62`). A reader of the table alone cannot see an expired invitation as such.

## FLOW-10.5 Whether a card is served unsigned

```mermaid
flowchart TB
    REQ["GET or HEAD, no Authorization at all,<br/>member listener, target is the profile path<br/>crates/stratum-gate/src/handler.rs:1344-1351"]
    PATH["target byte for byte /pods/64 lower hex/profile/card.jsonld<br/>crates/stratum-node-core/src/profile.rs:270-281"]
    LEASE["directory held, lease current, owner is<br/>provisioned, active or suspended<br/>crates/stratum-gate/src/directory.rs:560-577"]
    SLOT["fewer than 32 unsigned reads in flight<br/>crates/stratum-gate/src/handler.rs:1929-1933"]
    FETCH["GET upstream, Accept ld+json, no Authorization,<br/>no conditional or range field<br/>crates/stratum-gate/src/handler.rs:2098-2104"]
    JUDGE["status 200, one content type exactly ld+json,<br/>at most 64 KiB, single ETag and Last-Modified<br/>crates/stratum-gate/src/handler.rs:2109-2125"]
    NAMES["card_names_owner: links its WebID to the owner DID<br/>and to no other key or sameAs target<br/>crates/stratum-node-core/src/profile.rs:680-704"]
    AGAIN["profile_check again before writing the answer<br/>crates/stratum-gate/src/handler.rs:1945-1951"]
    OK["200, exactly seven fields, nosniff, sandbox, no-store<br/>crates/stratum-gate/src/handler.rs:2033-2059"]
    HID["404, one answer for every reason<br/>crates/stratum-gate/src/handler.rs:2094-2131"]
    SIGNED["any other target or any Authorization field:<br/>ordinary signed decisions, an unsigned load is 401<br/>crates/stratum-gate/src/handler.rs:1353-1355"]
    REQ --> PATH
    PATH -->|no match| SIGNED
    PATH --> LEASE --> SLOT --> FETCH --> JUDGE --> NAMES --> AGAIN --> OK
    LEASE -->|not served| HID
    JUDGE -->|any failure| HID
    NAMES -->|names someone else| HID
```

**What it shows.** The card is a fixed document, `profile/card.jsonld`, stored as `application/ld+json` (`crates/stratum-node-core/src/profile.rs:32`, `crates/stratum-node-core/src/profile.rs:43`). The member's client writes it, the node does not: `stratum join` writes it before confirming and `stratum profile init` writes it for an earlier member, leaves a card that names the owner alone, reports one that does not and replaces it only with `--replace` and the entity tag read (`docs/expectations/step-3a.md:79`, `crates/stratum-node-cli/src/profile.rs:235-256`). The web page does the same through `assess_card`, which separates missing, the standard card, a custom card that names the owner, and a conflict (`crates/stratum-web-core/src/profile.rs:80-105`). The standard card is a `foaf:Person` at `#me` with one `owl:sameAs` to the owner's `did:nostr` (`crates/stratum-node-core/src/profile.rs:305-311`). The gate compares the target as received, with no decoding, so `profile/./card.jsonld`, a bare `?`, an upper-case key or the old `profile/card` are not the card and fall to the signed decisions (`docs/expectations/step-3a.md:84`, `docs/expectations/step-3a.md:281`, `docs/expectations/step-3a.md:272`). Listed-origin reads of the card carry the CORS fields (`crates/stratum-gate/src/handler.rs:2000`, `docs/expectations/forum-tier.md:56`).

**Why it is this way.** The gate serves an unsigned read of a member's file, so what it will serve must be fixed and checkable. The rule was tightened after a review so that the guarantee is exactly that an accepted card links the WebID to the owner and to no other key, and speaks only of its own subject (`docs/expectations/step-3a.md:270`, `docs/expectations/step-3a.md:286`). The card is read in full even for `HEAD`, so the rule can judge it, then answered with the length alone (`crates/stratum-gate/src/handler.rs:2085-2087`). The owner and the lease are judged before forwarding and again after the answer arrives, so a revision during the exchange withholds the card (`crates/stratum-gate/src/handler.rs:1906-1913`).

**Invariant:** a card is parsed as JSON with no repeated member name, at most eight levels deep, at most 64 KiB, and a string anywhere that is another identifier refuses it (`crates/stratum-node-core/src/profile.rs:682-697`, `crates/stratum-node-core/src/profile.rs:74`).

**Invariant:** the upstream request for a card never carries `Authorization`, a body or a conditional field, and the answer carries exactly the gate's own headers (`crates/stratum-gate/src/handler.rs:2095-2104`, `crates/stratum-gate/src/handler.rs:2047-2049`).

**Drift:** `docs/crates/stratum-gate.md` still names the unsigned profile path as `/pods/<key>/profile/card` in two places (`docs/crates/stratum-gate.md:40`, `docs/crates/stratum-gate.md:115`), while the code and the amended contract serve `profile/card.jsonld` (`crates/stratum-node-core/src/profile.rs:65`, `docs/expectations/step-3a.md:268`).

**Drift:** the contract says the content type must be exactly `application/ld+json` with no parameters (`docs/expectations/step-3a.md:273`); the gate and the page both compare it case-insensitively (`crates/stratum-gate/src/handler.rs:2115`, `crates/stratum-web-core/src/profile.rs:92`), so `Application/LD+JSON` is also accepted.

**Tension:** a public card that fails the rule is read and parsed before refusal while a missing or private one is refused at once, so an observer who can measure time may tell the two apart, though both answers are the same 404 (`crates/stratum-node-core/src/profile.rs:444-446`, `docs/expectations/step-3a.md:288`).

## FLOW-10.6 The stages of the page's join screen

```mermaid
stateDiagram-v2
    [*] --> Idle: no join in progress, crates/stratum-web-core/src/state.rs:285-288
    Idle --> Redeeming: member accepts the notice, crates/stratum-web-core/src/state.rs:1355
    Redeeming --> Waiting: node reports reserved, crates/stratum-web-core/src/state.rs:1391
    Waiting --> Stalled: five automatic askings used, crates/stratum-web-core/src/state.rs:1383
    Stalled --> Waiting: member chooses Check again, crates/stratum-web-core/src/state.rs:1201
    Waiting --> Profile: node reports provisioned, crates/stratum-web-core/src/state.rs:1396
    Profile --> Confirming: card and rules present or written, crates/stratum-web-core/src/state.rs:1449
    Confirming --> Done: node reports active, crates/stratum-web-core/src/state.rs:1403
    Redeeming --> Lost: answer to a write lost, crates/stratum-web-core/src/state.rs:1654
    Profile --> Lost: a card step failed, crates/stratum-web-core/src/state.rs:1471
    Lost --> Waiting: member chooses Check how the membership stands, crates/stratum-web-core/src/state.rs:1201
    Waiting --> Idle: suspended, cancelled or removed, crates/stratum-web-core/src/state.rs:1406
    Done --> [*]
```

**What it shows.** The page's join is one procedure with a fixed sequence of signed requests: redeem, read the operation until the pod is provisioned, write the card and its access rules only where absent, then confirm (`crates/stratum-web-core/src/state.rs:1337-1358`, `crates/stratum-web-core/src/state.rs:1394-1402`, `crates/stratum-web-core/src/state.rs:1454-1458`). Automatic re-reading stops after five tries at 1, 2, 4, 8 and 15 seconds and offers the member a button instead (`crates/stratum-web-core/src/state.rs:26-29`, `crates/stratum-web-core/src/state.rs:1380-1393`). The invitation arrives in the URL fragment, which a browser does not send to the server, is moved into the page's state and removed from the address at once (`crates/stratum-web-core/src/state.rs:734-745`, `crates/stratum-web-core/src/route.rs:45`).

**Why it is this way.** A lost answer to a write is never repeated: the stage becomes `Lost` and only a read, "Check how the membership stands", follows (`crates/stratum-web-core/src/state.rs:1195-1204`, `docs/web-surface.md:49`). A membership found half done is continued only after the member's own click, since continuing signs and writes (`crates/stratum-web-core/src/state.rs:783-802`).

**Invariant:** a signed event is turned into an `Authorization` header only if the signed event verifies, every field is as asked, and the key the request was planned for signed it (`crates/stratum-web-core/src/sign.rs:173-200`, `docs/crates/stratum-web-core.md:53`).

**Invariant:** the page makes each request once, with `credentials: omit`, `redirect: error` and `mode: same-origin` (`crates/stratum-web/src/net.rs:36-37`, `crates/stratum-web/src/net.rs:55-59`).

## FLOW-10.7 Who may reach what

```mermaid
flowchart TB
    subgraph anyone["any caller that can reach the member listener"]
        A1["front page and assets, the notice, unsigned<br/>crates/stratum-gate/src/handler.rs:1016-1063"]
        A2["a card that names its owner, unsigned<br/>crates/stratum-gate/src/handler.rs:2130-2132"]
        A3["the same CORS fields for a listed origin only<br/>crates/stratum-gate/src/handler.rs:151-170"]
    end
    subgraph listed["a page on a listed origin, holding a member key"]
        L1["pod paths, admission routes, steward route<br/>never tenant routes, front page or the stream<br/>crates/stratum-gate/src/handler.rs:812-818"]
    end
    subgraph member["a member key, signed over the canonical URL"]
        M1["own pod, with the member's standing checked<br/>crates/stratum-gate/src/handler.rs:1384-1419"]
    end
    subgraph stew["a listed steward key"]
        S1["issue invitations for new keys while capacity is free<br/>crates/stratum-store/src/membership.rs:600-623"]
    end
    subgraph admin["administrator, controller and store only"]
        D1["suspend, remove, revoke, configuration, steward list<br/>crates/stratum-node-config/src/schema.rs:593-601"]
    end
    subgraph secrets["what each side holds"]
        K1["the extension holds the member's secret key,<br/>the page never sees it<br/>docs/web-surface.md:12"]
        K2["the gate holds no key, only the directory<br/>crates/stratum-gate/src/directory.rs:216-220"]
    end
    anyone -.-> listed
    listed -.-> member
    member -.-> stew
    stew -.-> admin
    K1 -.-> member
    K2 -.-> anyone
```

**What it shows.** Each box widens what a caller may do, from left to right of the chain, and each arrow is a stronger proof, not a wider network. A forum page that holds a member's key can do in the browser whatever that key can do elsewhere, and the gate cannot tell the page from the member (`docs/web-surface.md:100`, `docs/expectations/forum-tier.md:196`). A steward gains nothing else: its own signed request to a pod path is refused at the membership decision, to a tenant route 403, and it has no route to the administrator API through the gate (`docs/expectations/forum-tier.md:92`). The page's files and the members' files share one origin, and four properties keep a member's file from acting as code: an unsigned load of a pod path other than the card is 401, the page's policy does not allow the origin, every pod answer is confined, and a pod server can say nothing to the browser about the origin (`docs/crates/stratum-gate.md:113-118`).

**Why it is this way.** The page's script policy allows the asset path only, with `require-trusted-types-for 'script'` and `trusted-types 'none'`, so a stored file cannot become script even on the same origin (`crates/stratum-gate/src/web.rs:322-335`). The steward list is deliberately public in the configuration and its hash, since the keys are public keys and the steward route answers every claim alike (`docs/expectations/forum-tier.md:177`).

**Invariant:** the front page, the steward route and the admission routes are not served on the proxy listener, which admits listed application keys only (`crates/stratum-gate/src/handler.rs:897-902`, `crates/stratum-gate/src/handler.rs:1025-1030`, `crates/stratum-gate/src/handler.rs:1753-1758`).

**Invariant:** no signature is checked for a key that is not a member or a listed steward on the pod and steward routes, except by the bounded stranger budget on the steward route, and no cookie or stored session exists in the page (`crates/stratum-gate/src/handler.rs:1362-1397`, `docs/crates/stratum-web.md:50-51`).

**Open:** nothing records a host run of the forum tier. Cases FT55 to FT69, which need a browser, the tunnel and a second node, are marked host (`docs/expectations/forum-tier.md:114-137`) and `docs/evidence` holds no forum-tier record, only a web surface run of one session (`docs/expectations/web-surface.md:149`).

**Drift:** the forum tier contract's status paragraph says "S3 and S4 are not built" (`docs/expectations/forum-tier.md:7`), while the instance-file contract states that slice S3 was built and its cases FT47 to FT54 are checked by a script run in CI (`docs/expectations/forum-tier-instance.md:7`).
