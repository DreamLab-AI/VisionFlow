---
id: NODE-15
title: The model gateway, per-member sockets, consented routes and metered budgets
area: stratum
governing: [../stratum/docs/crates/stratum-gateway.md, ../stratum/docs/expectations/step-4c-gateway.md, ../stratum/docs/design/ADR.md]
adrs: [D09]
sources:
  - ../stratum/crates/stratum-gateway/src/main.rs
  - ../stratum/crates/stratum-gateway/src/gateway.rs
  - ../stratum/crates/stratum-gateway/src/config.rs
  - ../stratum/crates/stratum-gateway/src/consent.rs
  - ../stratum/crates/stratum-gateway/src/ledger.rs
  - ../stratum/crates/stratum-gateway/src/lock.rs
  - ../stratum/crates/stratum-gateway/src/meter.rs
  - ../stratum/crates/stratum-gateway/src/server.rs
  - ../stratum/crates/stratum-gateway/src/socket.rs
  - ../stratum/crates/stratum-gateway/src/upstream.rs
  - ../stratum/crates/stratum-gateway/tests/gateway.rs
  - ../stratum/crates/stratum-runner/src/cli.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-runner/src/workspaces.rs
  - ../stratum/crates/stratum-runner/src/tests/profile.rs
  - ../stratum/crates/stratum-runner/src/tests/slots.rs
  - ../stratum/crates/stratum-egress/src/bin/stratum_ws_bridge.rs
  - ../stratum/deploy/host/stratum-gateway.service
  - ../stratum/deploy/tenant-compose.defaults.yml
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/docs/crates/stratum-gateway.md
  - ../stratum/docs/expectations/step-4c-gateway.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/design/roadmap.md
  - ../stratum/docs/design/agent-runtime.md
  - ../stratum/docs/evidence/step-4c/alpha17-host-run.md
  - ../stratum/docs/evidence/step-4f/alpha18-host-run.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/workspace/07-the-model-gateway.md` (WS-07)."
---

## For developers

`stratum-gateway` is a host daemon that holds a node's model API keys and gives each configured member one Unix socket, `<socket_dir>/<member>/gateway.sock` (`crates/stratum-gateway/src/config.rs:722-724`). The member of a request is the socket it arrived on and nothing in the request is read for identity (`crates/stratum-gateway/src/server.rs:219-224`). A request must name a model that a route granted to that member offers, may need a recorded consent if the route is remote, is checked against every budget of the member that covers the route, and is then sent to the route's one host with the route's key (`docs/crates/stratum-gateway.md:18-23`). What the upstream reports replaces a worst-case reservation, once the answer has ended properly and within a cap (`crates/stratum-gateway/src/ledger.rs:935-979`).

The runner mounts a member's socket directory, read-only, at `/run/gateway` in that member's workspace worker and nowhere else, so a job has no gateway socket (`crates/stratum-runner/src/profile.rs:570-583`, `crates/stratum-runner/src/tests/profile.rs:503-507`). Inside the workspace a loopback bridge on port 8119 copies connections to that socket (`crates/stratum-egress/src/bin/stratum_ws_bridge.rs:141-155`). Decision D09 gives a model two routes: a direct subscription route that Stratum neither holds a credential for nor meters, and a gateway route (`docs/design/ADR.md:18`).

Read this topic to learn: how the daemon is put together; what one request goes through and in which order it can be refused; how a route and a consent are decided; the life of one reservation; what holds which secret and what is logged; and how the socket reaches a workspace, with the contract cases that are tested and the ones that needed a host. Not covered: the direct subscription route, the egress proxy that serves it, and cost-aware route selection, which the contract defers (`docs/expectations/step-4c-gateway.md:23`).

## For the business

The gateway is how a member's agent can use a paid model service, or the operator's own model machine, without the member's workspace ever holding the provider's key or having a network route. The operator writes down which model services exist, which member may use which, and how much each member may spend a day or a month. The gateway keeps the keys, refuses what is not allowed, counts what is used and keeps the count across restarts.

Three things follow for an operator. First, a service on the internet is refused until the operator records that the member accepts it, and that record names the service, the label the operator gave its data and the provider's host; the gateway does not look at what is sent, so the consent covers whatever the workspace sends (`docs/crates/stratum-gateway.md:131`). Second, budgets are counted in tokens and in the operator's unit of account, at two prices, and are an estimate of what the provider bills, not the bill (`docs/crates/stratum-gateway.md:201`). Third, the build has been run on a host once against a stand-in model upstream and never against a real provider or a real harness, so what it does with a real provider is not yet shown (`docs/crates/stratum-gateway.md:5`, `docs/evidence/step-4c/alpha17-host-run.md:52`).

## NODE-15.1 What the gateway is made of

```mermaid
flowchart TB
    subgraph load["load, host only, before anything is bound"]
        CFG["gateway.toml: opened once, owner and mode checked<br/>through the open descriptor, unknown keys refused<br/>crates/stratum-gateway/src/config.rs:579-591"]
        VAL["every route, grant, budget and limit validated whole,<br/>key files read into zeroising secrets<br/>crates/stratum-gateway/src/config.rs:619-699"]
        CHK["check prints sockets, routes, consent standing and<br/>budgets and binds nothing, never a key<br/>crates/stratum-gateway/src/main.rs:44-52"]
    end
    subgraph start["Gateway::start, in this order"]
        LCK["two flocks, socket dir then state dir,<br/>before any file is touched<br/>crates/stratum-gateway/src/gateway.rs:85-87"]
        DIA["Dialer: CA bundle loaded if any route is https<br/>crates/stratum-gateway/src/upstream.rs:94-105"]
        CON["Consents: file read, a bad file stops the start<br/>crates/stratum-gateway/src/gateway.rs:89-92"]
        LED["Ledger: counters read back, writer thread to SQLite<br/>crates/stratum-gateway/src/ledger.rs:350"]
        BND["one socket per member, made in a 0700 staging dir,<br/>mode, then owner, then renamed in<br/>crates/stratum-gateway/src/socket.rs:96-121"]
    end
    subgraph serve["per member, one accept loop each"]
        ACC["connection permit per member, HTTP/1, no keep-alive<br/>crates/stratum-gateway/src/server.rs:173-236"]
        HND["Call::handle: three POST paths, four GET paths<br/>crates/stratum-gateway/src/server.rs:529-561"]
        FWD["forward: the ordered checks, then Exchange<br/>crates/stratum-gateway/src/server.rs:633-818"]
        EXC["Exchange::run: one connection per request,<br/>whole answer or streamed<br/>crates/stratum-gateway/src/server.rs:1078-1170"]
    end
    CFG --> VAL --> LCK --> DIA --> CON --> LED --> BND --> ACC --> HND --> FWD --> EXC
    VAL --> CHK
```

**What it shows.** The configuration is the only source of routes, members, grants, budgets and limits, and it is read once: a changed route, grant, budget or key needs a restart, and only the consent file is read again while running (`docs/crates/stratum-gateway.md:198`). `Gateway::start` takes both instance locks before it opens the database or unlinks a socket, then binds every member's socket, and on any failure removes the sockets it made and leaves nothing listening (`crates/stratum-gateway/src/gateway.rs:80-87`, `crates/stratum-gateway/src/gateway.rs:105-112`). It starts one `serve` task per member, each holding that member's index (`crates/stratum-gateway/src/gateway.rs:120-127`). `serve` hands the member's index to every request on the socket, so the member is a fact of the listener (`crates/stratum-gateway/src/server.rs:219-224`). A stop on SIGTERM or SIGINT ends the requests in hand, writes the database, then removes the sockets (`crates/stratum-gateway/src/main.rs:53-62`, `crates/stratum-gateway/src/gateway.rs:152-169`). A listener beyond the member's connection limit is told 503 and closed without a task (`crates/stratum-gateway/src/server.rs:199-202`).

**Why it is this way.** Whether another gateway is serving cannot be learnt by connecting, because root without `CAP_DAC_OVERRIDE` cannot connect to another user's 0600 socket, so the locks answer it and every socket found under a held lock is stale (`crates/stratum-gateway/src/lock.rs:1-13`, `crates/stratum-gateway/src/socket.rs:154-159`). The unit grants `CAP_CHOWN` alone (`deploy/host/stratum-gateway.service:38`). One connection per request and no pool keep one request's reservation, one upstream connection and one answer together (`docs/crates/stratum-gateway.md:140`).

**Invariant:** every table of the configuration refuses a key it does not know, so a misspelt limit or grant cannot be ignored (`crates/stratum-gateway/src/config.rs:473-475`).

**Invariant:** a second gateway on the same socket directory or state directory is refused before the first's files are touched, by a non-blocking exclusive `flock` on a lock file opened without following a symlink (`crates/stratum-gateway/src/lock.rs:82-83`, `crates/stratum-gateway/src/lock.rs:106-108`).

**Invariant:** a member's socket is created inside a staging directory only the gateway can enter, given its mode and owner there, and renamed into place, so no other user can connect at any moment (`crates/stratum-gateway/src/socket.rs:106-119`).

**Drift:** contract case G1 says a socket "another process still answers on" stops the gateway (`docs/expectations/step-4c-gateway.md:56`). The code never connects to a socket: it removes every socket found under the lock it holds and refuses only something that is not a socket, and a second gateway is refused at the lock (`crates/stratum-gateway/src/socket.rs:160-166`, `crates/stratum-gateway/src/lock.rs:108`). Revision 2 amended G40 for this and left G1's wording (`docs/expectations/step-4c-gateway.md:130`); the G1 test names the outcome as already served (`crates/stratum-gateway/tests/gateway.rs:61-65`).

**Debt:** the configuration, the keys and the budgets are read once, so rotating a key or changing a budget needs a restart, and a request in flight when a process is killed rather than stopped is never settled (`docs/crates/stratum-gateway.md:111`, `docs/crates/stratum-gateway.md:161`).

## NODE-15.2 One request, with its metering

```mermaid
sequenceDiagram
    participant WS as Workspace harness
    participant BR as ws-bridge
    participant GW as Gateway handler
    participant LD as Ledger
    participant UP as Upstream
    WS->>BR: HTTP to loopback port 8119 (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:145-147)
    BR->>GW: bytes copied to the member's gateway.sock (crates/stratum-egress/src/bin/stratum_ws_bridge.rs:150-151)
    GW->>GW: member is the listener, checks run in order (crates/stratum-gateway/src/server.rs:647-714)
    GW->>GW: consent, tool and output-limit checks, body shaped (crates/stratum-gateway/src/server.rs:715-774)
    GW->>LD: reserve bytes as input and the output limit, every covering budget, one lock (crates/stratum-gateway/src/ledger.rs:450-517)
    alt a budget has no room
        LD-->>GW: refusal with budget, limit, used, reserved, resets_at
        GW-->>WS: 429 budget_exhausted, Retry-After, x-should-retry false (crates/stratum-gateway/src/server.rs:788-793)
    else admitted
        GW->>UP: connect to the route's host, addresses of the right kind only (crates/stratum-gateway/src/upstream.rs:123-139)
        GW->>UP: body, accept, anthropic-version and the route's key (crates/stratum-gateway/src/server.rs:979-1039)
        GW->>LD: hold marked sent, charged from here (crates/stratum-gateway/src/server.rs:1098-1100)
        alt status 401 or 403
            UP-->>GW: refusal of the key
            GW-->>WS: 502 upstream_auth_failed, hold released (crates/stratum-gateway/src/server.rs:1132-1142)
        else status not 2xx
            UP-->>GW: its own answer
            GW-->>WS: passed on, hold released, nothing charged (crates/stratum-gateway/src/server.rs:1181-1186)
        else 2xx streamed
            UP-->>GW: lines, with usage and an end marker
            GW-->>WS: lines forwarded unchanged, each scanned for the key (crates/stratum-gateway/src/server.rs:1305-1337)
        else 2xx whole
            UP-->>GW: one body within max_response_bytes
            GW-->>WS: body forwarded unless it holds the key (crates/stratum-gateway/src/server.rs:1211-1234)
        end
        GW->>LD: hold dropped, settled from what is known (crates/stratum-gateway/src/ledger.rs:982-998)
        LD->>LD: counters in memory at once, writer thread syncs the row (crates/stratum-gateway/src/ledger.rs:520-538)
    end
    Note over GW,LD: log lines hold an eight character member prefix, route, decision and counts, never a body or a key (crates/stratum-gateway/src/server.rs:1054-1062)
```

**What it shows.** The reservation is the only thing that makes concurrent requests safe: `reserve` counts used plus every reservation in flight under one lock, so two requests cannot both be admitted into the same remaining room (`crates/stratum-gateway/src/ledger.rs:447-450`). The reservation is the request's bytes as input tokens plus its output limit times `n` as output tokens (`crates/stratum-gateway/src/server.rs:775-787`). Metering depends on how the answer ended. A 2xx body read to its end, or a stream whose end marker was read, is final from what it reported (`crates/stratum-gateway/src/server.rs:1219-1220`, `crates/stratum-gateway/src/server.rs:1371-1373`). A stream that stopped early, or a request sent with no usable answer, is charged an estimate (`crates/stratum-gateway/src/ledger.rs:945-950`). The member's `authorization`, `x-api-key`, cookie and every other header are dropped, and `accept-encoding: identity` is sent so the answer can be read for usage and for the key (`crates/stratum-gateway/src/server.rs:53`, `crates/stratum-gateway/src/server.rs:1004-1007`).

**Why it is this way.** A provider commonly finishes and bills a request whose client has left, so a request sent with no usable answer is charged its whole reserved output rather than nothing (`docs/expectations/step-4c-gateway.md:83`). An OpenAI-style stream is asked for usage so it ends with a count, and a count read before the end marker is a running count and never the charge on its own (`crates/stratum-gateway/src/server.rs:910-918`, `crates/stratum-gateway/src/ledger.rs:896-902`). The stream is cut, not ended cleanly, when the member leaves, the upstream goes silent or a line holds the key, so the client sees an incomplete answer (`crates/stratum-gateway/src/server.rs:124-125`, `crates/stratum-gateway/src/server.rs:1348-1351`).

**Invariant:** a request that was never sent, a non-2xx answer and an upstream that closed without answering are charged nothing, because the hold is released or dropped while still unsent (`crates/stratum-gateway/src/ledger.rs:917-919`, `crates/stratum-gateway/src/server.rs:1109-1111`).

**Invariant:** one request is charged at most four times its reserved output as output and at most four times its bytes plus 16,384 as input, whatever the upstream reports (`crates/stratum-gateway/src/ledger.rs:952-959`).

**Invariant:** the route's key is searched for, byte for byte, in a buffered answer and in each stream line, and an answer or line that holds it is withheld or the stream is cut (`crates/stratum-gateway/src/server.rs:1222-1229`, `crates/stratum-gateway/src/server.rs:1328-1330`).

**Drift:** contract G24 says a stream line that contains the key is replaced or the stream is cut (`docs/expectations/step-4c-gateway.md:94`). A final line with no newline that holds the key is dropped and the stream then ends as a clean end of stream, with no cut (`crates/stratum-gateway/src/server.rs:1339-1347`).

**Tension (reservation vs real cost):** the reservation takes the request's bytes as input tokens and the whole output limit as output, so a request whose reservation does not fit is refused even if its real cost would have fitted, and what is charged can pass a limit afterwards by at most the cap less the reservation for each request in flight (`docs/crates/stratum-gateway.md:107`, `crates/stratum-gateway/src/ledger.rs:472`). The budget also counts tokens at two prices, so a per-call tool fee, a premium tier and an Anthropic cache write are not what the provider bills (`docs/crates/stratum-gateway.md:201`).

## NODE-15.3 The order in which a request is refused

```mermaid
flowchart TB
    S0["member socket accepted, a connection over<br/>the member's limit is 503 and closed<br/>crates/stratum-gateway/src/server.rs:199-202"]
    A1["in-flight slot for this member<br/>429 too_many_requests<br/>crates/stratum-gateway/src/server.rs:647-650"]
    A2["metered endpoint and the usage database not writable<br/>503 ledger_unavailable<br/>crates/stratum-gateway/src/server.rs:651-659"]
    A3["declared length over max_request_bytes<br/>413 request_too_large<br/>crates/stratum-gateway/src/server.rs:668-671"]
    A4["body bytes of the member and of the node<br/>429 too_many_requests<br/>crates/stratum-gateway/src/server.rs:674-680"]
    A5["read in time, a JSON object of at most 128 fields<br/>naming a model, else 408, 413 or 400<br/>crates/stratum-gateway/src/server.rs:685-702"]
    A6["a granted route of this endpoint's API offers the model<br/>404 model_not_found<br/>crates/stratum-gateway/src/server.rs:706-714"]
    A7["remote route needs a recorded consent<br/>403 consent_required or 503 consent_unavailable<br/>crates/stratum-gateway/src/server.rs:715-740"]
    A8["metered: no tool or connector the upstream runs<br/>unless the route allows, 403 server_tools_not_allowed<br/>crates/stratum-gateway/src/server.rs:742-764"]
    A9["metered: output limit within the route's, n of 1 to 128<br/>400 invalid_request<br/>crates/stratum-gateway/src/server.rs:765-774"]
    A10["metered: reserve against every covering budget<br/>429 budget_exhausted<br/>crates/stratum-gateway/src/server.rs:775-797"]
    A11["dial the route's one host, right kind of address<br/>502 upstream_unreachable<br/>crates/stratum-gateway/src/server.rs:1087-1097"]
    SEND["request written, charged from here<br/>crates/stratum-gateway/src/server.rs:1098-1100"]
    S0 --> A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7 --> A8 --> A9 --> A10 --> A11 --> SEND
```

**What it shows.** Each gate is passed in this order and the first that fails answers, in one error shape that clients of both API styles read (`crates/stratum-gateway/src/server.rs:252-261`). Nothing is sent upstream before A11 and nothing is charged before the hold is marked sent. A request for `/v1/messages/count_tokens` goes through the same member, route and consent gates but is not metered, so it skips A2, A8, A9 and A10 and is never charged (`crates/stratum-gateway/src/server.rs:336-338`, `crates/stratum-gateway/src/server.rs:874-880`). The room taken at A4 is the declared length, or the largest the body may be, and is given back once the request has been written to the upstream (`crates/stratum-gateway/src/server.rs:672-674`, `crates/stratum-gateway/src/server.rs:1128-1129`). Every refusal writes one log line that names the member prefix, endpoint and decision (`crates/stratum-gateway/src/server.rs:638-645`).

**Why it is this way.** An unknown model, a model on a route not granted and a model of the other API style are one answer, so a member learns nothing of routes that are not theirs (`crates/stratum-gateway/src/server.rs:704-705`). The member's slot, the ledger check and the body's room are all taken before any byte of the body is read (`crates/stratum-gateway/src/server.rs:647-675`). The output limit is written into a request that sets none, and a request above the route's limit is refused and never lowered, so the reservation is a limit the upstream is asked to keep (`crates/stratum-gateway/src/server.rs:887-901`).

**Invariant:** a request that does not fit in a budget is refused before anything is sent, naming the budget, the limit kind, used, reserved, requested and the reset time, with `Retry-After` and `x-should-retry: false` (`crates/stratum-gateway/src/server.rs:276-307`).

**Invariant:** at most `max_in_flight_per_member` requests of one member are in flight, and the slot is held through a stream until the stream ends (`crates/stratum-gateway/src/server.rs:647-650`, `crates/stratum-gateway/src/server.rs:1296`).

**Drift:** the crate documentation and the library documentation list six steps, who, route, consent, budget, upstream and metering (`docs/crates/stratum-gateway.md:18-23`). The code has five gates before the route is chosen and, between consent and budget, a tool gate and an output-limit gate, so a member whose usage database cannot be written gets 503 even for a model that does not exist (`crates/stratum-gateway/src/server.rs:651-659`, `crates/stratum-gateway/src/server.rs:742-774`).

## NODE-15.4 Which route, and whether consent is needed

```mermaid
flowchart TB
    M["request names a model on an endpoint<br/>the endpoint fixes the API style<br/>crates/stratum-gateway/src/server.rs:318-325"]
    T["table of API style and model name to route,<br/>built once from the configuration<br/>crates/stratum-gateway/src/server.rs:93-98"]
    G{"route granted to this member?<br/>crates/stratum-gateway/src/server.rs:620-627"}
    NF["404 model_not_found<br/>crates/stratum-gateway/src/server.rs:706-714"]
    L{"locality of the route<br/>crates/stratum-gateway/src/server.rs:579-584"}
    LOC["local: usable with no consent, and the dial may use<br/>only addresses that are not public<br/>crates/stratum-gateway/src/upstream.rs:115-117"]
    V{"consent verdict for member, route,<br/>data class and upstream host<br/>crates/stratum-gateway/src/consent.rs:130-146"}
    NOF["no consent_file, or the file is unreadable or invalid<br/>503 consent_unavailable, local routes unaffected<br/>crates/stratum-gateway/src/consent.rs:131-132"]
    MIS["file read, no record matches all four parts<br/>403 consent_required naming route and data class<br/>crates/stratum-gateway/src/consent.rs:143"]
    REC["record matches: usable, and the dial may use<br/>only public addresses<br/>crates/stratum-gateway/src/upstream.rs:112"]
    FILE["file re-read when its identity, size or time changes,<br/>opened without a symlink, at most 1 MiB, schema 1<br/>crates/stratum-gateway/src/consent.rs:114-127"]
    M --> T --> G
    G -->|no| NF
    G -->|yes| L
    L -->|local| LOC
    L -->|remote| V
    V -->|unavailable| NOF
    V -->|missing| MIS
    V -->|recorded| REC
    FILE -.-> V
```

**What it shows.** Consent is a record of four parts, member, route, data class and the upstream's host, and it matches only while all four equal the configuration, so reclassifying a route or pointing it at another host ends the consent without anyone editing the file (`crates/stratum-gateway/src/consent.rs:135-140`, `docs/crates/stratum-gateway.md:129`). Both the models list and the `check` output use the same verdict, so a member sees only models they can use now and an operator sees which remote routes are refused (`crates/stratum-gateway/src/server.rs:586-592`, `crates/stratum-gateway/src/gateway.rs:190-198`). The consent file is outside every workspace, owned by root or the gateway's user, and not writable by group or others (`crates/stratum-gateway/src/consent.rs:164-166`).

**Why it is this way.** Decision D09 defers a privacy filter on model egress and says that until it exists a remote route needs the tenant's data-class consent (`docs/design/ADR.md:33`). The gateway does not read prompts for content, and a data class is a label the operator declares on a route and a consent must repeat (`docs/expectations/step-4c-gateway.md:19`). A second guard sits at the dial: a remote route connects only to public addresses and a local route only to addresses that are not public, so a route declared local cannot send data off the operator's network and needs no consent (`crates/stratum-gateway/src/upstream.rs:108-119`, `docs/crates/stratum-gateway.md:136`).

**Invariant:** while the consent file is missing, unreadable or invalid, or none is configured, every remote route is refused and every local route still works (`crates/stratum-gateway/src/consent.rs:130-132`, `crates/stratum-gateway/src/server.rs:579-584`).

**Invariant:** a remote route must use https, and a route with a key file cannot set `plaintext_lan`, so a key is never sent across a network in clear (`crates/stratum-gateway/src/config.rs:874-879`, `crates/stratum-gateway/src/config.rs:894-899`).

**Tension (consent vs what is sent):** a consent says a member accepts a route carrying data of the declared class, but nothing classifies a request, and no client-signed grant exists, only an operator-written file (`docs/crates/stratum-gateway.md:129-131`, `docs/design/ADR.md:33`). The record matches the host and not the port, scheme or path, so pointing a route at another port of the same host keeps the consent, and a local route that is a façade forwarding to the internet needs none (`crates/stratum-gateway/src/consent.rs:135-140`, `docs/crates/stratum-gateway.md:195-196`).

**Drift:** the gateway authorises tenant and agent against a route in the design (`docs/design/agent-runtime.md:40`). The gateway has only a member, taken from the socket, and a job has no gateway socket, so a model budget reservation is per member request and not per tenant and job (`docs/design/ADR.md:18`, `crates/stratum-gateway/src/server.rs:173-179`).

## NODE-15.5 The life of one reservation

```mermaid
stateDiagram-v2
    [*] --> Reserved: admitted by reserve, crates/stratum-gateway/src/ledger.rs:490-516
    Reserved --> Sent: connected and request written, crates/stratum-gateway/src/server.rs:1098-1100
    Reserved --> Settled: dial failed and hold dropped unsent, nothing charged, crates/stratum-gateway/src/ledger.rs:936-943
    Sent --> Released: 401 or 403, non-2xx, closed without answer, crates/stratum-gateway/src/server.rs:1181-1186
    Sent --> Ended: body read to its end or end marker read, crates/stratum-gateway/src/ledger.rs:911-913
    Sent --> Cut: stream stopped early after some bytes arrived, crates/stratum-gateway/src/ledger.rs:947-948
    Sent --> Unknown: no answer in time, member gone, body broke or compressed, crates/stratum-gateway/src/ledger.rs:949-950
    Released --> Settled: nothing charged, crates/stratum-gateway/src/ledger.rs:917-919
    Ended --> Settled: reported usage or byte estimate, capped, crates/stratum-gateway/src/ledger.rs:945-946
    Cut --> Settled: larger of bytes arrived and last count, capped, crates/stratum-gateway/src/ledger.rs:948
    Unknown --> Settled: whole reserved output, capped, crates/stratum-gateway/src/ledger.rs:950
    Settled --> [*]: counters added in memory, row queued to the writer, crates/stratum-gateway/src/ledger.rs:520-538
```

**What it shows.** A reservation is settled exactly once, by `release` or when the hold is dropped, from whatever is known by then (`crates/stratum-gateway/src/ledger.rs:852-853`). Dropping covers every way out, including a member who goes away and a stop of the process (`crates/stratum-gateway/src/server.rs:229-234`). The charge by case is the table the crate documentation gives (`docs/crates/stratum-gateway.md:94-105`). Input is the upstream's report or the request's bytes, both capped, and a charge is counted as estimated when input was not reported, the count was not final or a cap applied (`crates/stratum-gateway/src/ledger.rs:972-978`). A budget is counted from the day rows of the member: a day budget sums today, a month budget sums from the first of the month, and a budget that names routes counts only those routes (`crates/stratum-gateway/src/ledger.rs:147-163`, `crates/stratum-gateway/src/ledger.rs:251-258`).

**Why it is this way.** The usage database is written synchronously by a writer thread, so a restart reads the counters back and an exhausted budget stays exhausted (`crates/stratum-gateway/src/ledger.rs:379-381`, `crates/stratum-gateway/src/ledger.rs:419`). If a write fails, the ledger turns unwritable, every metered request is refused until a write succeeds, and nothing settled meanwhile is dropped while the process lives (`crates/stratum-gateway/src/ledger.rs:808-828`, `crates/stratum-gateway/src/server.rs:651-659`). Counters saturate, and a counter that is a float or negative at start is clamped and logged, while one that is not a number stops the start (`crates/stratum-gateway/src/ledger.rs:635-639`).

**Invariant:** when a request is admitted, used plus reserved plus the request's reservation never passes a limit of any budget that covers the route (`crates/stratum-gateway/src/ledger.rs:456-472`).

**Invariant:** a member with no budget is unlimited, and a budget with a limit of zero, no limit, or a route that is not granted is refused when the configuration loads (`crates/stratum-gateway/src/gateway.rs:228-230`, `crates/stratum-gateway/src/config.rs:1168-1180`, `crates/stratum-gateway/src/config.rs:1191-1199`).

**Debt:** usage is rows of counters per member, day, route and model and rows older than 400 days are deleted at start, so the database is a meter, not a record of requests (`crates/stratum-gateway/src/ledger.rs:411-417`).

## NODE-15.6 Trust boundary, from the workspace to the key

```mermaid
flowchart TB
    subgraph ws["one member's workspace container, untrusted, network_mode none"]
        A["agent and harness: no network, hold no key,<br/>the base URL is loopback<br/>crates/stratum-runner/src/tests/profile.rs:572"]
        B["ws-bridge gateway: loopback only, copies bytes to the socket<br/>crates/stratum-egress/src/bin/stratum_ws_bridge.rs:141-155"]
    end
    subgraph door["the only way out, one read-only directory"]
        M["this member's directory at /run/gateway, read-only,<br/>that member's worker only, never a job<br/>crates/stratum-runner/src/profile.rs:570-583"]
        K["socket mode and owner set in staging, then renamed in,<br/>one owner uid for every member<br/>crates/stratum-gateway/src/socket.rs:106-119"]
    end
    subgraph gw["gateway, root with CAP_CHOWN"]
        P["the member is the listener, no field of the request<br/>names one<br/>crates/stratum-gateway/src/server.rs:219-224"]
        R["routes, models, grants and budgets from the config only<br/>crates/stratum-gateway/src/config.rs:739-741"]
        KEY["keys: regular file, not a symlink, no group or other bits,<br/>at most 4 KiB, held zeroising, Debug shows three stars<br/>crates/stratum-gateway/src/config.rs:1095-1124"]
        CNS["consent file: outside every workspace, not group or<br/>other writable, re-read on change<br/>crates/stratum-gateway/src/consent.rs:162-176"]
        LOG["log lines: member prefix, route, decision, counts,<br/>never a body or a key<br/>crates/stratum-gateway/src/ledger.rs:986-995"]
        DB["usage.sqlite: counters only, mode 0600, in a state dir<br/>no workspace sees<br/>crates/stratum-gateway/src/ledger.rs:368-373"]
    end
    UP["upstream: the route's one host and port, key set as a<br/>sensitive header, 401 or 403 never passed on<br/>crates/stratum-gateway/src/server.rs:1026-1038"]
    A --> B --> M --> K --> P --> R --> KEY --> UP
    CNS -.-> R
    P -.-> LOG
    P -.-> DB
```

**What it shows.** The workspace holds no key and no route. It holds a directory with one socket, a bridge and the right to connect to a socket given to its uid (`crates/stratum-runner/src/profile.rs:398-401`, `docs/crates/stratum-gateway.md:176-177`). What comes out of the gateway is the answer, a refusal in the fixed shape, or a status the upstream chose, with only `content-type`, `retry-after`, `request-id` and `x-request-id` passed on from an upstream (`crates/stratum-gateway/src/server.rs:65-66`). Destinations are not chosen by a request: each route has one host and port written in a root-owned file, which is the allowlist, and the gateway does not dial through the egress proxy (`docs/crates/stratum-gateway.md:135`, `docs/crates/stratum-gateway.md:139`). The base URL may carry no credentials, query or fragment (`docs/crates/stratum-gateway.md:135`). A core file would hold every key, so the unit sets `LimitCORE=0` (`deploy/host/stratum-gateway.service:55`).

**Why it is this way.** The socket is the member's identity to the gateway, and every workspace runs as the same mapped user, so the socket's owner does not tell members apart: isolation between members on the host is the mount, and a workspace has only its own member's directory (`crates/stratum-runner/src/profile.rs:398-401`, `docs/crates/stratum-gateway.md:181`). The alpha.17 host run saw this, with every socket given to the one owner uid and no other member's directory present in the worker (`docs/evidence/step-4c/alpha17-host-run.md:51`). The mount is read-only because a workspace connects to the socket and has no business replacing it, and Linux allows `connect(2)` on a read-only mount (`crates/stratum-runner/src/profile.rs:573-576`).

**Invariant:** a member's own `authorization`, `x-api-key`, cookie and every header but `accept` and `anthropic-version` are dropped, and the key and every other header sent are the route's (`crates/stratum-gateway/src/server.rs:1012-1016`, `crates/stratum-gateway/src/server.rs:1026-1038`).

**Invariant:** an upstream 401 or 403 is replaced with 502 and its body is not passed on, so a rejected key is never reflected to a member (`crates/stratum-gateway/src/server.rs:1132-1142`).

**Invariant:** the daemon's binary cannot be told to skip the https rule for a remote route, because the switch compiles in only with the `test-util` feature (`crates/stratum-gateway/src/config.rs:606-617`).

**Tension (anything in the workspace is the member):** whatever process in the workspace can reach loopback port 8119 acts as the member and spends the member's budget, and the gateway has no per-agent or per-tool identity (`crates/stratum-egress/src/bin/stratum_ws_bridge.rs:141-155`, `docs/design/agent-runtime.md:40`). A job is kept out by not mounting the socket, because giving one the socket would give it the member's whole grants and budget (`docs/design/roadmap.md:18`).

**Tension (inputs by URL):** the body is not read beyond the fields the gateway sets, so a member can make a provider, or a local model server that fetches URLs, request an address the workspace's own egress rules would refuse (`docs/crates/stratum-gateway.md:200`). There is no rate limit and `count_tokens` and refused requests are free, so one member can use up a shared key's rate limit at the provider (`docs/crates/stratum-gateway.md:202`).

**Debt:** the key is held zeroising, but the copy made for the request header is not zeroised (`docs/crates/stratum-gateway.md:207`, `crates/stratum-gateway/src/server.rs:1028`).

**Open:** there is no audit record. A refusal and a settlement are log lines in the journal, and the database holds counters per day, route and model with no count of refusals, so who was refused, and why, is not kept anywhere queryable (`crates/stratum-gateway/src/server.rs:638-645`, `crates/stratum-gateway/src/ledger.rs:388-399`).

**Open:** the unit sets `StateDirectoryMode=0755` for the usage directory, while the code applies 0700 only to a directory it creates itself, and the contract records this clause as open (`deploy/host/stratum-gateway.service:65`, `crates/stratum-gateway/src/ledger.rs:359-365`, `docs/expectations/step-4c-gateway.md:9`). The alpha.18 run saw the directories at 0755 and did not judge it (`docs/expectations/step-4c-gateway.md:130`).

## NODE-15.7 From the flag to the workspace, and what a host has shown

```mermaid
flowchart TB
    FLG["runner flag workspace-gateway-dir, empty means off,<br/>the gateway's socket_dir<br/>crates/stratum-runner/src/cli.rs:178-183"]
    CMP["compose passes it from STRATUM_WORKSPACE_GATEWAY_DIR,<br/>no mount in the runner itself<br/>deploy/tenant-compose.defaults.yml:81"]
    SOK["owner's socket path, socket dir then owner hex<br/>crates/stratum-runner/src/workspaces.rs:532-535"]
    MNT["read-only mount of that directory at /run/gateway,<br/>in workspace_spec only<br/>crates/stratum-runner/src/profile.rs:570-583"]
    JOB["a job spec builds no such mount<br/>crates/stratum-runner/src/tests/profile.rs:574-577"]
    MIS["host directory missing: worker not made,<br/>409 naming the gateway directory<br/>crates/stratum-runner/src/workspaces.rs:493-497"]
    ATT["attach script starts the bridge when the socket is there<br/>and sets STRATUM_MODEL_GATEWAY<br/>deploy/workspace/stratum-workspace-attach.sh:175-181"]
    HRN["a harness is pointed at the bridge only by a profile<br/>or the member, not by default<br/>deploy/workspace/stratum-workspace-attach.sh:170-174"]
    FLG --> CMP --> SOK --> MNT --> ATT --> HRN
    SOK --> MIS
    MNT -.-> JOB
```

**What it shows.** The wiring is the contract's G4, G31, G32, G33 and G41. G4 and G31 are runner tests that the mount is read-only, present for the owner's workspace and absent from a job (`crates/stratum-runner/src/tests/profile.rs:556-560`, `crates/stratum-runner/src/tests/profile.rs:574-577`). G32 is an end-to-end test that the one flag comes from a variable and the runner has no mount for it (`docs/expectations/step-4c-gateway.md:125`). G41 is a runner test that a member without a directory is refused with a message that names the gateway, and the alpha.18 host run passed it (`crates/stratum-runner/src/tests/slots.rs:5392`, `docs/evidence/step-4f/alpha18-host-run.md:34`). The roadmap lists G33 to G36 as the cases that need a host (`docs/design/roadmap.md:16`). Of them G33 passed (a bridge answered `/healthz` through loopback port 8119), G34 passed (a member's own socket answered and no other member's directory existed in the worker), G36 passed against a stand-in upstream (stopped mid-stream, usage intact after the restart) and G35 is not claimed, because the upstream was a stub and no harness was present (`docs/evidence/step-4c/alpha17-host-run.md:50-53`). G42, the connection through the read-only mount, also passed, and at alpha.17 G40 failed and G41 refused without a reason, then both passed at alpha.18 on one host (`docs/evidence/step-4c/alpha17-host-run.md:54-56`, `docs/evidence/step-4f/alpha18-host-run.md:33-34`).

**Why it is this way.** A worker made without the mount would differ from the spec every later ensure computes and be replaced on each attach, so the runner refuses to create it (`crates/stratum-runner/src/workspaces.rs:479-484`). No harness is pointed at the gateway by default, because doing so takes the harness off its direct subscription route, which is the member's and the operator's choice (`deploy/workspace/stratum-workspace-attach.sh:172-174`).

**Invariant:** a gateway socket reaches only the workspace worker of the member whose directory it is, because the mount source is built from the owner's hex and the gateway arm exists only in the workspace mounts (`crates/stratum-runner/src/workspaces.rs:750-752`, `crates/stratum-runner/src/profile.rs:570-583`).

**Drift:** the roadmap says the gateway has "cases G1 to G36", that G33 to G36 need the host, that it is "not run on a host" and "has not been deployed anywhere" (`docs/design/roadmap.md:16`). The contract runs to G42, records G33, G34, G36 and G42 as passed at alpha.17 and G40 and G41 as passed at alpha.18 (`docs/expectations/step-4c-gateway.md:126-132`). The roadmap's own later sentence gives the alpha.17 outcome, so the entry holds both; the decision record repeats "cases G1 to G36" and "not yet run on a host" (`docs/design/ADR.md:18`).

**Drift:** the contract's status paragraph says cases marked host "are not yet run" (`docs/expectations/step-4c-gateway.md:9`), while its own rows record passes for G33, G34, G36, G40, G41 and G42 (`docs/expectations/step-4c-gateway.md:126-132`).

**Drift:** `/readyz` is 200 only while the usage database is writable and the consent file readable (`docs/expectations/step-4c-gateway.md:96`). With no `consent_file` configured, the consent check reports no fault, so the gateway is ready while every remote route answers 503 (`crates/stratum-gateway/src/consent.rs:115`, `crates/stratum-gateway/src/server.rs:563-575`).

**Open:** G35 is not run. No request has gone to a model provider and no harness has completed a turn through the gateway, and the example profile features pass the profile check only (`docs/crates/stratum-gateway.md:5`, `docs/crates/stratum-gateway.md:178`).
