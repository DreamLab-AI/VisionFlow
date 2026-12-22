---
id: FLOW-11
title: Memory grants, reading a member's memory from a federated node
area: stratum
governing: [../stratum/docs/expectations/step-4e.md, ../stratum/docs/memory-grants.md, ../stratum/docs/evidence/step-4/step-4e-two-host-run.md]
adrs: [D12, D16]
sources:
  - ../stratum/crates/stratum-node-cli/src/memory.rs
  - ../stratum/crates/stratum-node-cli/src/client.rs
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-controller/src/api/memory.rs
  - ../stratum/crates/stratum-controller/src/memory/mod.rs
  - ../stratum/crates/stratum-controller/src/memory/answer.rs
  - ../stratum/crates/stratum-controller/src/memory/sidecar.rs
  - ../stratum/crates/stratum-controller/src/memory/rate.rs
  - ../stratum/crates/stratum-controller/src/memory/tally.rs
  - ../stratum/crates/stratum-controller/src/memory/remote.rs
  - ../stratum/crates/stratum-controller/src/federation.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-store/src/memory.rs
  - ../stratum/crates/stratum-store/src/federation.rs
  - ../stratum/crates/stratum-store/src/lifecycle.rs
  - ../stratum/crates/stratum-store/src/schema.rs
  - ../stratum/crates/stratum-signer/src/custody.rs
  - ../stratum/crates/stratum-node-core/src/memory.rs
  - ../stratum/crates/stratum-memory/src/guard.rs
  - ../stratum/crates/stratum-memory/src/main.rs
  - ../stratum/crates/stratum-federation/src/client.rs
  - ../stratum/deploy/README.md
  - ../stratum/docs/expectations/step-4e.md
  - ../stratum/docs/memory-grants.md
  - ../stratum/docs/evidence/step-4/step-4e-two-host-run.md
  - ../stratum/docs/evidence/step-4/step-4a-lan-federation-trial.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/crates/stratum-memory.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/federation/03-shared-memory-across-nodes.md` (FD-03)."
---

## For developers

Step 4e lets a member allow one principal on one trusted peer node to read named namespaces of that member's memory, read only. It adds four things to Step 4a federation. A **grant** is a row made by the member's own signed request to their node (`crates/stratum-controller/src/api/memory.rs:117-164`). A **request** is the grantee's own NIP-98 signature, made for the granting node's origin and a name both nodes agree on (`crates/stratum-node-core/src/memory.rs:55`), carried over federation as a rumor of kind 24510. An **answer** is decided by the granting controller in a fixed order (`crates/stratum-controller/src/memory/answer.rs:263-317`), read through a read-only socket on the member's memory server, and returned as kind 24511. The **client** is `stratum memory grant` and `stratum memory remote` (`crates/stratum-node-cli/src/memory.rs:205-270`, `crates/stratum-node-cli/src/memory.rs:368-460`).

The two kind numbers are provisional, and nodes on different numbers cannot talk (`docs/expectations/step-4e.md:11`). Delivery of the gift wraps, the relay and the outbox are FLOW-09 and are not redrawn here; the memory server's tool surface is NODE-13 and is cited, not redrawn. This topic covers what 4e adds: the grant store, the decision order, the read-only read and the asking node's pending-request table.

Step 4a ran with the peers trusted for kind 14 only (`docs/evidence/step-4/step-4a-lan-federation-trial.md:29`). The 4e two-host run added the peers again with kinds 14, 24510 and 24511 (`docs/evidence/step-4/step-4e-two-host-run.md:11`). Six of the seven two-host cases passed; the outstanding case is **MG35**, a clock 90 seconds off answering `stale`, which was not run and is checked only by the automated tests (`docs/evidence/step-4/step-4e-two-host-run.md:24`, `docs/evidence/step-4/step-4e-two-host-run.md:37`).

Read this topic to learn: which parts sit on which node; how a grant is made; what one request does across two nodes; the states a grant is in; the order in which a request is refused; the states of the asking node's pending request; and what each side may reach.

## For the business

A member can let one named person, who has their own key on a partner node, search or read chosen folders of the member's notes and no others. The member decides the folders, the partner node and the end date, which is at most 90 days away, and can withdraw access at any time. The operator of the member's node decides only which partner nodes are trusted for this at all.

The partner learns nothing beyond what was granted. A request outside the grant, from the wrong person, for a member who is suspended, or after the grant lapsed, all get the same bare refusal, so the asker cannot tell which it was. Answers are small, one message each way, and are shown once.

Two limits matter when deciding whether to use it. A partner node that holds the grantee's key is, for all practical purposes, the grantee, and no check can tell them apart (`docs/memory-grants.md:10`). And each answer rests in readable form on the asking node, where its operator can read it, until it is read or for about ten minutes (`docs/memory-grants.md:11`). The feature is off until an operator starts a memory server per member and gives the controller a grant directory; the shipped deployment does that for no one (`deploy/README.md:394`).

## FLOW-11.1 What the feature is made of, on two nodes

```mermaid
flowchart TB
    subgraph asking["Asking node, node-b, where the grantee is a member"]
        CLI["stratum memory remote signs the inner request<br/>crates/stratum-node-cli/src/memory.rs:399-400"]
        GATE["gate forwards the remote routes to tenant.sock<br/>crates/stratum-gate/src/handler.rs:287-305"]
        ASK["ask_remote wraps kind 24510, queues it, records pending<br/>crates/stratum-controller/src/api/memory.rs:304-346"]
        ACC["accept_answer stores an answer for a pending request<br/>crates/stratum-controller/src/memory/remote.rs:35-72"]
    end
    RELAY["relay carries gift wraps only, see FLOW-09<br/>crates/stratum-federation/src/client.rs:171-225"]
    subgraph granting["Granting node, node-a, where the member keeps memory"]
        GR["grant routes: create, list, revoke<br/>crates/stratum-controller/src/api/memory.rs:117-164"]
        TAB["memory_grant and memory_request_seen tables<br/>crates/stratum-store/src/schema.rs:466-488"]
        IN["receive: unwrap, commit with empty content, dispatch<br/>crates/stratum-controller/src/federation.rs:411-431"]
        DEC["answer.rs: admit, authenticate, decide, read, queue<br/>crates/stratum-controller/src/memory/answer.rs:376-450"]
        SC["GrantSidecar: one line out, one back, 10 s deadline<br/>crates/stratum-controller/src/memory/sidecar.rs:191-216"]
        MEM["stratum-memory grant socket, two read tools, see NODE-13<br/>crates/stratum-memory/src/guard.rs:197-234"]
    end
    CLI --> GATE --> ASK
    ASK -->|"kind 24510"| RELAY
    RELAY --> IN --> DEC
    GR --> TAB
    DEC --> TAB
    DEC --> SC --> MEM
    DEC -->|"kind 24511"| RELAY
    RELAY -.-> ACC
```

**What it shows.** The asking node only carries a request and keeps its answer. It never judges the inner signature, which only the granting node can, but it does require the inner request to name the member asking (`crates/stratum-controller/src/api/memory.rs:285-291`). The granting controller is the single enforcement point: the grant row, the replay table and the read all sit behind one decision function, and the memory server it reads from offers nothing but search and retrieve (`crates/stratum-controller/src/memory/mod.rs:3-9`).

**Why it is this way.** D16 allows one writer for a corpus, and 4e is read only, so the only new reach into memory is a second socket on the member's own server (`docs/design/ADR.md:81`, `docs/expectations/step-4e.md:15`). The gate lists the four member routes exactly and gives `/api/v1/memory/federated` no route at all, because that path is only a name that both nodes sign for (`crates/stratum-gate/src/handler.rs:284-286`).

**Invariant:** the controller starts a node with grants enabled only if `--memory-grant-dir` is short enough for a member's socket path, and without the flag no grant can be created and no read is made (`crates/stratum-controller/src/server.rs:993-997`, `crates/stratum-controller/src/api/memory.rs:123-125`, `crates/stratum-controller/src/memory/answer.rs:398-408`).

**Debt:** nothing in `deploy/` starts a memory server per member or mounts the grant directory into the controller, so the feature is configured by hand; a grep of `deploy/` finds only the README note (`deploy/README.md:394`, `docs/expectations/step-4e.md:29`).

## FLOW-11.2 Making a grant

```mermaid
sequenceDiagram
    participant M as Member client
    participant G as Gate
    participant C as Granting controller
    participant S as Store
    M->>M: build the request and check the grant rules before sending (crates/stratum-node-cli/src/memory.rs:218-229)
    M->>M: state what a grant cannot promise, with yes too (crates/stratum-node-cli/src/memory.rs:231)
    M->>G: POST memory grants signed with the member key (crates/stratum-node-cli/src/memory.rs:244)
    G->>C: forward the exact route to tenant.sock for an active member (crates/stratum-gate/src/handler.rs:1073-1085)
    C->>C: verify the signature, signer must be active, look up a stored response (crates/stratum-controller/src/api/memory.rs:119-122)
    C->>C: no grant directory means 403 before the body is read (crates/stratum-controller/src/api/memory.rs:123-125)
    C->>C: body must name this node, then the grant rules (crates/stratum-controller/src/api/memory.rs:126-130)
    C->>S: create_memory_grant under the request event id (crates/stratum-controller/src/api/memory.rs:149-154)
    S->>S: peer must be trusted, both directions, both memory kinds (crates/stratum-store/src/memory.rs:364-367)
    S->>S: a live grant for the same grantor, peer and grantee is revoked as replaced (crates/stratum-store/src/memory.rs:426-436)
    S->>S: a 33rd live grant is refused and nothing is written (crates/stratum-store/src/memory.rs:437-449)
    S->>S: insert the row, keep the newest 32 inactive rows, append memory_grant.created (crates/stratum-store/src/memory.rs:453-502)
    C-->>M: 200 with the grant view
    M->>M: compare the answer with what was asked, print the command the grantee runs (crates/stratum-node-cli/src/memory.rs:245-267)
```

**What it shows.** Creation is one store transaction. The grantor is the signer of the request, never a body field, and the grant's identifier is the request's event ID (`crates/stratum-store/src/memory.rs:412-415`, `crates/stratum-store/src/memory.rs:459`). The rules the client checks first are the same ones the controller and the store repeat: 1 to 16 namespaces, no `"*"`, read access only, an expiry in the future and at most 90 days away, a grantee who is neither the grantor nor the peer node (`crates/stratum-node-core/src/memory.rs:252-283`, `crates/stratum-store/src/memory.rs:358-363`).

**Why it is this way.** The request and its `Authorization` value are stored with the grant so that it can be verified again at its own time (`docs/expectations/step-4e.md:44`). The peer is judged inside the same transaction as the insert, so a withdrawal cannot slip between the check and the row (`crates/stratum-store/src/memory.rs:411`).

**Invariant:** the grantor is the verified signer and a body cannot name another member (`crates/stratum-store/src/memory.rs:412-415`).

**Invariant:** one live row per grantor, peer and grantee, enforced by a partial unique index as well as by the replace step (`crates/stratum-store/src/schema.rs:484-485`).

**Debt:** the stored `authorization` and `request_body` are written on insert and mapped on read, but no code in the controller or the store reads them to verify the grant again; the contract says they verify again at the event's own time (`crates/stratum-store/src/memory.rs:465-466`, `docs/expectations/step-4e.md:44`).

## FLOW-11.3 One request, from the grantee's command to the printed answer

```mermaid
sequenceDiagram
    participant GE as Grantee client
    participant BC as Asking controller
    participant RL as Relay
    participant AC as Granting controller
    participant AS as Granting store
    participant GS as Grant socket
    GE->>GE: sign the inner request for the granting origin over the exact body (crates/stratum-node-cli/src/memory.rs:384-400)
    GE->>BC: POST memory remote through the gate (crates/stratum-node-cli/src/memory.rs:414)
    BC->>BC: egress on, peer both ways with both kinds, caps, inner signer is the asker, 30 a minute (crates/stratum-controller/src/api/memory.rs:258-298)
    BC->>BC: signer wraps kind 24510, store queues it and records pending (crates/stratum-controller/src/api/memory.rs:310-343)
    BC->>RL: publish the gift wrap, see FLOW-09 (crates/stratum-controller/src/federation.rs:234)
    RL->>AC: deliver the subscription event (crates/stratum-controller/src/federation.rs:291)
    AC->>AC: replay window, signer unwrap, inbox commit with empty content (crates/stratum-controller/src/federation.rs:411-431)
    AC->>AC: peer rate, then egress and outbound answer kind (crates/stratum-controller/src/memory/answer.rs:107-152)
    AC->>AC: envelope, signature, binding, grant, replay, standing, namespace, rate (crates/stratum-controller/src/memory/answer.rs:263-317)
    AC->>GS: one tools/call line, search or retrieve, one namespace (crates/stratum-controller/src/memory/sidecar.rs:243-264)
    GS-->>AC: rows of that namespace only, snippet at most 300 characters (crates/stratum-memory/src/guard.rs:285-308)
    AC->>AC: fit the answer to 4096 bytes as escaped in the rumor (crates/stratum-node-core/src/memory.rs:1004-1047)
    AC->>AS: queue the answer only if the grant still holds, audit the read (crates/stratum-store/src/memory.rs:829-848)
    AC->>RL: publish kind 24511 tagged with the request rumor id (crates/stratum-controller/src/memory/answer.rs:327-343)
    RL->>BC: deliver the answer
    BC->>BC: store it only for a pending request sent to that peer (crates/stratum-controller/src/memory/remote.rs:42-59)
    GE->>BC: poll every 2 s with GET memory remote (crates/stratum-node-cli/src/memory.rs:453-454)
    BC-->>GE: answered once, then the row is deleted (crates/stratum-controller/src/api/memory.rs:379-393)
    GE->>GE: print the answer, exit code by status (crates/stratum-node-cli/src/memory.rs:549-557)
```

**What it shows.** The inner request and the outer request are signed by different parties for different nodes. The grantee signs the inner one for the granting node's origin, naming the granting node as `node` and the asking node as `peer` (`crates/stratum-node-cli/src/memory.rs:384-393`). The asking node's own transport signs the outer wrap. The granting node verifies the inner signature itself and checks that `peer` is the verified sender of the rumor, so a request cannot be replayed from a different node (`crates/stratum-controller/src/memory/answer.rs:233-252`).

The reply travels the same way back, tagged `p` with the asker and `e` with the request's rumor ID, and the asking node matches it to the pending request by that tag (`crates/stratum-controller/src/memory/answer.rs:333-340`, `crates/stratum-controller/src/memory/remote.rs:21-31`). The two-host run measured 2,043 to 2,057 ms from command to answer, which is the client's two second polling interval and not the round trip (`docs/evidence/step-4/step-4e-two-host-run.md:25`).

**Why it is this way.** The request carries a NIP-98 header so the existing verifier applies unchanged, and the granting node reads memory only after the inbox has committed the rumor, in its own task, so a slow read never holds up the inbox (`crates/stratum-controller/src/federation.rs:396-403`). A memory kind is committed with empty content, so neither a query nor an answer rests in the inbox and the rumor id, computed over the real content, is kept only to correlate (`crates/stratum-store/src/federation.rs:798-805`, `crates/stratum-store/src/federation.rs:845-849`).

**Invariant:** the request's signature is verified for `POST <own origin>/api/v1/memory/federated` over the body bytes, so a header made for another node or another body fails (`crates/stratum-controller/src/memory/answer.rs:233-247`).

**Invariant:** no answer exceeds 4,096 bytes as it sits in the rumor, measured escaped, and the signer refuses a wrap above that bound (`crates/stratum-node-core/src/memory.rs:1004-1047`, `crates/stratum-signer/src/custody.rs:1028-1034`).

**Invariant:** the controller drops from a read any row whose namespace is not the one asked, even though the memory server already does (`crates/stratum-controller/src/memory/sidecar.rs:304-306`).

**Tension (timing):** a refusal for an ungranted namespace returns before any read, while a granted one waits on the database, so an asker can time the difference even though the refusal bytes are identical; the contract lists this as left out (`crates/stratum-controller/src/memory/answer.rs:304-306`, `crates/stratum-controller/src/memory/answer.rs:420-422`, `docs/expectations/step-4e.md:26`).

## FLOW-11.4 States of a grant

```mermaid
stateDiagram-v2
    [*] --> Live: create_memory_grant inserts state active, crates/stratum-store/src/memory.rs:453-469
    Live --> Lapsed: now reaches expires_at, nothing is written, crates/stratum-store/src/memory.rs:81-83
    Live --> Revoked: grantor revokes, reason member, crates/stratum-store/src/memory.rs:553-560
    Live --> Revoked: newer grant for the same triple, reason replaced, crates/stratum-store/src/memory.rs:426-436
    Live --> Revoked: peer withdrawn or made ineligible, reason peer_withdrawn, crates/stratum-store/src/federation.rs:544-551
    Live --> Revoked: member archived or removed, reason member_removed, crates/stratum-store/src/lifecycle.rs:699
    Lapsed --> Revoked: any of the same four causes, the row is still active, crates/stratum-store/src/memory.rs:269-273
    Lapsed --> Pruned: the grantor grants again, beyond the newest 32 inactive, crates/stratum-store/src/memory.rs:473-480
    Revoked --> Pruned: the grantor grants again, beyond the newest 32 inactive, crates/stratum-store/src/memory.rs:473-480
    Pruned --> [*]
```

**What it shows.** Only two states are stored, `active` and `revoked`; expiry is not one. A grant past `expires_at` keeps `state = 'active'` and is refused by comparing the clock at each request (`crates/stratum-node-core/src/memory.rs:311-314`, `crates/stratum-store/src/memory.rs:81-83`). Because of that, a lapsed row is still reached by every revoking path, and a new grant for the same three principals revokes it as `replaced` (`crates/stratum-store/src/memory.rs:211-219`, `crates/stratum-store/src/memory.rs:426-436`). Revocation is final: a revoked grant never works again and trusting the peer afresh restores none (`crates/stratum-node-core/src/memory.rs:321`, `docs/expectations/step-4e.md:50`).

Suspending the grantor is not a transition. The row stays live and each request is answered `refused` while the grantor is not active, so resuming restores access without a new grant (`crates/stratum-controller/src/memory/answer.rs:294-298`, `docs/expectations/step-4e.md:51`). The two-host run showed this: suspend gave exit 53, resume gave exit 0, and withdrawing the peer showed the grant `revoked (peer_withdrawn)` (`docs/evidence/step-4/step-4e-two-host-run.md:22`).

**Why it is this way.** Revocation and the causes outside the grant are written in the transaction that causes them, so there is no moment when a withdrawn peer's grants still read (`crates/stratum-store/src/federation.rs:539-551`, `crates/stratum-store/src/lifecycle.rs:696-699`). An update of a peer that leaves it ineligible revokes the same way, with the cause `peer_ineligible` in the audit detail and the stored reason still `peer_withdrawn` (`crates/stratum-store/src/federation.rs:471-481`, `crates/stratum-store/src/schema.rs:475-476`).

**Invariant:** a live grant exists only while the peer is trusted, both directions, with both memory kinds; every way to lose one of those revokes the grant in the same transaction (`crates/stratum-store/src/memory.rs:343-348`, `crates/stratum-store/src/federation.rs:471-481`).

**Invariant:** each revocation appends one `memory_grant.revoked` record and the state change affects one row only if it was `active` (`crates/stratum-store/src/memory.rs:269-283`).

## FLOW-11.5 The order in which a request is refused

```mermaid
flowchart TB
    subgraph before["Before any grant is identified: not audited per request, counted per peer"]
        A1["peer over 120 a minute: dropped, no answer, not audited<br/>crates/stratum-controller/src/memory/answer.rs:116-120"]
        A2["egress off, node restored, peer not trusted outbound:<br/>nothing sent, counted egress or peer_outbound<br/>crates/stratum-controller/src/memory/answer.rs:122-145"]
        A3["envelope does not parse: refused, reason envelope<br/>crates/stratum-controller/src/memory/answer.rs:228"]
        A4["no canonical origin: unavailable, reason no_origin<br/>crates/stratum-controller/src/memory/answer.rs:229-232"]
        A5["signature fails: refused, or stale if the time is out<br/>crates/stratum-controller/src/memory/answer.rs:235-247"]
        A6["body not JSON, or operation malformed: refused, reason body<br/>crates/stratum-controller/src/memory/answer.rs:248-253"]
        A7["node is not this node, or peer is not the sender:<br/>refused, reason binding<br/>crates/stratum-controller/src/memory/answer.rs:250-252"]
        A8["no live grant for grantor, sender and signer:<br/>refused, reason grant<br/>crates/stratum-controller/src/memory/answer.rs:273-283"]
    end
    subgraph after["After a grant is identified: each answer audited as memory_grant.refused"]
        B1["signed request already executed: no answer, audited replay<br/>crates/stratum-controller/src/memory/answer.rs:286-293"]
        B2["grantor not active: refused, reason grantor_state<br/>crates/stratum-controller/src/memory/answer.rs:294-303"]
        B3["namespace not in the grant: refused, reason namespace<br/>crates/stratum-controller/src/memory/answer.rs:304-306"]
        B4["31st read a minute under the grant: busy, reason grant_rate<br/>crates/stratum-controller/src/memory/answer.rs:308-310"]
        B5["no grant directory: unavailable, reason disabled<br/>crates/stratum-controller/src/memory/answer.rs:398-408"]
        B6["grantor holds 2 reads, socket absent, slow or failed:<br/>unavailable, reason grantor_busy or sidecar<br/>crates/stratum-controller/src/memory/answer.rs:423-442"]
        B7["grant went while the read ran: refused, reason grant_gone,<br/>the read is discarded<br/>crates/stratum-store/src/memory.rs:829-839"]
        B8["answer ok, queued with memory_grant.read in one transaction<br/>crates/stratum-store/src/memory.rs:840-850"]
    end
    A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7 --> A8
    A8 --> B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7 --> B8
```

**What it shows.** The first failure decides. Steps A1 to A8 run with nothing authenticated beyond the peer, so A1 and A2 send nothing and A3 to A8 are answered, and none writes a record of its own: each peer has at most one aggregated `memory_grant.refused` record a minute, with counts per reason and nothing the request supplied (`crates/stratum-controller/src/memory/answer.rs:27-34`, `crates/stratum-controller/src/memory/tally.rs:75-90`). From B1 on a grant is known, so each non-`ok` answer is its own audited record naming the grant's principals, and an `ok` answer is audited as `memory_grant.read` by the store in the transaction that queues it (`crates/stratum-controller/src/memory/answer.rs:36-40`).

Before A1 the inbox has already rejected a rumor from an unknown or withdrawn peer, one that does not allow inbound or the kind, with `federation.message_rejected` and no memory answer (`crates/stratum-store/src/federation.rs:817-841`). The step 4a run saw the same rejection after a withdrawal (`docs/evidence/step-4/step-4a-lan-federation-trial.md:33`).

**Why it is this way.** The grant lookup (A8) comes before the executed-request table (B1), the reverse of the design, because a signature from any key verifies and a replay table filled before the grant lookup would take a row per fresh key a peer chose to send (`crates/stratum-controller/src/memory/answer.rs:284-286`, `docs/expectations/step-4e.md:129`). The peer's rate is counted before the egress check so a flood writes nothing past its rate (`crates/stratum-controller/src/memory/answer.rs:42-45`).

**Invariant:** an unknown member, a missing grant, a lapsed or revoked grant, a suspended grantor and an ungranted namespace all produce the same answer bytes, because each is built from `MemoryAnswer::status(Refused)` with no reason in it (`crates/stratum-controller/src/memory/answer.rs:502`, `crates/stratum-controller/src/memory/answer.rs:529`).

**Invariant:** the executed-request table takes a request only once a live grant naming its signer is found, so a key no grant names never enters it (`crates/stratum-controller/src/memory/answer.rs:284-293`).

**Invariant:** the rate limits are fixed at 120 a minute per peer, 30 per grant and 30 per asking member, counted in memory (`crates/stratum-controller/src/memory/rate.rs:18-25`).

**Drift:** the module table in `answer.rs` lists step 4 (egress) before step 5 (peer rate), but the code takes the rate first; the module's own closing paragraph says so (`crates/stratum-controller/src/memory/answer.rs:11-12`, `crates/stratum-controller/src/memory/answer.rs:42-45`).

**Tension:** the executed-request record is made before the grantor, namespace, rate and read checks, so a request answered `busy`, `unavailable` or `refused` after B1 is spent for an hour and a duplicate of it gets no second answer; the client signs each ask with a fresh nonce, so a re-ask is a new request (`crates/stratum-controller/src/memory/answer.rs:286-293`, `crates/stratum-controller/src/federation.rs:43`, `crates/stratum-node-cli/src/client.rs:339-346`).

## FLOW-11.6 States of the asking node's pending request

```mermaid
stateDiagram-v2
    [*] --> Pending: queue_memory_remote_request inserts the row, crates/stratum-store/src/memory.rs:1037-1047
    Pending --> Answered: answer from the peer asked, within 119 s of queueing, crates/stratum-store/src/memory.rs:1078-1080
    Pending --> Expired: read 120 s or more after queueing, nothing is written, crates/stratum-controller/src/api/memory.rs:394-397
    Answered --> Shown: the member reads it, the row is deleted, crates/stratum-controller/src/api/memory.rs:379-393
    Answered --> Gone: read after 600 s, deleted and answered 404, crates/stratum-controller/src/api/memory.rs:383-385
    Pending --> Gone: prune, row unchanged for 600 s, crates/stratum-store/src/memory.rs:1161-1166
    Expired --> Gone: prune, row unchanged for 600 s, crates/stratum-store/src/memory.rs:1161-1166
    Answered --> Gone: prune, row unchanged for 600 s, crates/stratum-store/src/memory.rs:1161-1166
    Shown --> [*]
    Gone --> [*]
```

**What it shows.** The row is stored `pending` and the controller reads the stored row against the clock: a `pending` row 120 seconds old reads `expired`, and the answer taker looks only at rows young enough to still read `pending`, so an answer at the window's end is dropped (`crates/stratum-controller/src/api/memory.rs:394-397`, `crates/stratum-controller/src/memory/remote.rs:45-51`). An answer is shown once and deleted when it is read (`crates/stratum-controller/src/api/memory.rs:379-393`). The prune runs at start and every minute, with or without a federation CA (every 60 s by default, `crates/stratum-controller/src/memory/mod.rs:38`), deleting remote rows unchanged for ten minutes, so an unread answer rests at most about eleven (`crates/stratum-controller/src/federation.rs:124-133`, `crates/stratum-controller/src/federation.rs:150-153`, `crates/stratum-controller/src/server.rs:1168-1172`).

MG34 on two hosts showed the expired path: the asking node was stopped, restarted 2 minutes 27 seconds after the send, logged that the answer named no pending request and dropped it, and `show` printed `expired` with exit 57 (`docs/evidence/step-4/step-4e-two-host-run.md:23`).

**Why it is this way.** An answer must be gone about ten minutes after arrival, and a member can ask a peer on a node without federation TLS, where pending rows would otherwise build up unpruned (`docs/expectations/step-4e.md:128`).

**Invariant:** an answer is stored only when it names a rumor id that is a pending request, sent to the node that answered, and young enough to read `pending` (`crates/stratum-store/src/memory.rs:1078-1080`).

**Invariant:** only the member who asked can read the answer; another member gets 404, as for an unknown request (`crates/stratum-controller/src/api/memory.rs:371-376`).

**Debt:** the schema and `MemoryRemoteState` admit a stored state `expired` that no code writes; expiry is only ever a reading (`crates/stratum-store/src/schema.rs:495-500`, `crates/stratum-store/src/memory.rs:737`).

## FLOW-11.7 Trust boundary across the two nodes

```mermaid
flowchart TB
    subgraph member["Member and grantee machines, keys never on a node"]
        MK["member key signs the grant, the revoke and the outer asks<br/>crates/stratum-node-cli/src/memory.rs:180"]
        GK["grantee key signs the inner request for the granting origin<br/>crates/stratum-node-cli/src/memory.rs:399-400"]
    end
    subgraph nodeb["Asking node, node-b, operator can read stored answers"]
        BG["gate: only active members reach the remote routes<br/>crates/stratum-gate/src/handler.rs:1097-1100"]
        BC["controller: carries the request, holds the answer in plaintext<br/>crates/stratum-controller/src/memory/remote.rs:42-59"]
        BS["signer holds the node key and wraps and unwraps<br/>crates/stratum-signer/src/custody.rs:1055-1056"]
    end
    REL["relay sees gift wraps, never a memory request unwrapped<br/>docs/expectations/step-4e.md:11"]
    subgraph nodea["Granting node, node-a"]
        AS["signer unwraps and names the sender node<br/>crates/stratum-signer/src/custody.rs:1132-1139"]
        AC["controller is the one enforcement point<br/>crates/stratum-controller/src/memory/mod.rs:3-9"]
        GD["grant directory, mounted in the controller, in no workspace<br/>crates/stratum-memory/src/main.rs:282-287"]
        MS["memory server grant socket, mode 600, two read tools<br/>crates/stratum-memory/src/main.rs:296-300"]
    end
    GK -->|"inner header and body"| BG --> BC
    BC --> BS
    BS -->|"gift wrap"| REL
    REL -->|"gift wrap"| AS --> AC
    AC -->|"one line per read"| GD --> MS
    MK -->|"grant, revoke"| AC
```

**What it shows.** Three secrets, three holders. The member's key and the grantee's key are on their own clients and the node holds neither: the grantee principal of this slice is a person running `stratum`, because an agent's key is not on the node (`docs/expectations/step-4e.md:21`). The node keys live in each node's signer, and the controller never holds a private key (`docs/evidence/step-4/step-4a-lan-federation-trial.md:20`). The memory server's grant socket is reachable only through the grant directory that the controller mounts and that is in no workspace (`docs/memory-grants.md:47`).

The crossings that matter are four. The relay is trusted for delivery only and sees gift wraps (`docs/expectations/step-4e.md:11`). The granting node trusts the peer node for transport and for nothing else: it re-checks the signature, the binding of `peer` to the verified sender, and the grant (`crates/stratum-controller/src/memory/answer.rs:233-252`). The asking node trusts nobody about the answer's content, and the contract says plainly that a peer changing an answer on its own side is not detected, because a member trusts their own node (`docs/expectations/step-4e.md:27`, `docs/design/ADR.md:24`). The memory server trusts its socket path, since nothing on the grant socket identifies a caller (`docs/crates/stratum-memory.md:39`, `crates/stratum-memory/src/main.rs:176-182`).

**Why it is this way.** The tenant boundary is policy and custody, not secrecy against the operator, and D12 says so; a grant widens that only to the named grantee, for named namespaces, read only (`docs/design/ADR.md:24`, `docs/memory-grants.md:9`). The memory server refuses a grant socket in the directory of the member's own socket, because the runner mounts that directory into the member's workspace (`crates/stratum-memory/src/main.rs:282-287`).

**Invariant:** the grant socket refuses every tool but `memory_search` and `memory_retrieve` before reading any argument, and never a missing, empty or `"*"` namespace (`crates/stratum-memory/src/guard.rs:202-209`).

**Invariant:** `stratum-memory` refuses to start with a grant socket on a shared `agentbox` corpus not marked as the member's own, and refuses one in the directory of `--socket` or below it (`crates/stratum-memory/src/guard.rs:247-258`, `crates/stratum-memory/src/main.rs:276-288`).

**Invariant:** a withdrawn or ineligible peer ends every grant that names it, so a peer cannot keep reading by being re-added (`crates/stratum-store/src/federation.rs:544-551`).

**Tension:** a peer node that holds the grantee's key is the grantee, and an answer rests in readable form on the asking node for up to about eleven minutes where its operator can read it; both are stated to the member on every grant and neither is checkable (`docs/memory-grants.md:10`, `docs/memory-grants.md:11`, `crates/stratum-node-cli/src/memory.rs:40-47`).

**Drift:** the design record says Step 4e needs caller identity at the service socket, which neither memory implementation has, while the built grant socket identifies no caller and relies on its path, mode and fixed tool list instead (`docs/design/ADR.md:97`, `docs/crates/stratum-memory.md:39`, `crates/stratum-memory/src/main.rs:296-300`).

**Drift:** the contract still says no host run has been made, and the operator guide still says the step is built and not yet run on two hosts, while both later describe the run on two nodes with only MG35 outstanding (`docs/expectations/step-4e.md:9`, `docs/expectations/step-4e.md:104`, `docs/memory-grants.md:3`, `docs/memory-grants.md:82`).

**Open:** MG35, a request signed with the nodes' clocks 90 seconds apart answering `stale` and exit 54, has not been run on two hosts; only the unit and controller tests cover it (`docs/expectations/step-4e.md:112`, `docs/evidence/step-4/step-4e-two-host-run.md:24`).

**Debt:** the audit records for grants, reads and refusals have no client command that lists them, so an administrator opens the `audit` table of `stratum.db` read-only to see them (`docs/memory-grants.md:53`, `docs/memory-grants.md:92`).
