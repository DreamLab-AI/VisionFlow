---
id: ES-08
title: Solid-pod estate — four deployments, write identity, access control
area: estate
governing:
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/docs/DATA-authority-erasure.md
  - ../project/agentbox/docs/INGRESS-identity.md
adrs: [agentbox:ADR-2139, solid-pod-rs:ADR-2008, agentbox:ADR-2145, visionflow:ADR-2019, nostr-rust-forum:ADR-2012, agentbox:ADR-2096, agentbox:ADR-2099, agentbox:ADR-2102, visionclaw:ADR-2111, visionclaw:ADR-2015, visionclaw:ADR-2016, visionclaw:ADR-2017, visionclaw:ADR-2064, visionclaw:ADR-2068, visionclaw:ADR-2106, agentbox:ADR-2064]
sources:
  - ../project/Cargo.toml
  - ../project/src/handlers/solid_proxy_handler.rs
  - ../project/src/services/ontology_generation.rs
  - ../project/src/services/data_reconciliation.rs
  - ../project/src/services/ontology_pull.rs
  - ../project/src/main.rs
  - ../project/docker-compose.unified.yml
  - ../project/src/handlers/mod.rs
  - ../project/agentbox/flake.nix
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/docker-compose.solid-pods.yml
  - ../project/agentbox/docs/user/solid-pod.md
  - ../project/agentbox/lib/solid-pod-rs.nix
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs
  - ../project/agentbox/services/agentbox-manifest/src/system_one.rs
  - ../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs
  - ../solid-pod-rs/crates/solid-pod-rs/src/ldp.rs
  - ../project/agentbox/docs/BASELINE-container.md
  - ../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md
  - docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md
  - ../project/agentbox/docs/user/multi-user-pods.md
  - ../project/agentbox/management-api/lib/pod-signer.js
  - ../project/agentbox/management-api/lib/elevation-publisher.js
  - ../project/agentbox/management-api/lib/agent-identity.js
  - ../project/agentbox/management-api/adapters/index.js
  - ../project/agentbox/management-api/adapters/pods/_solid-http-base.js
  - ../project/agentbox/management-api/adapters/pods/local-solid-rs.js
  - ../project/client/src/services/SolidPodService.ts
  - ../project/client/src/services/solidPod/ldpClient.ts
  - ../project/client/src/services/api/authInterceptor.ts
  - ../project/client/src/services/solidPod/agentMemory.ts
  - ../project/client/src/services/solidPod/wacManager.ts
  - ../project/client/src/services/solidPod/typeIndex.ts
  - ../project/scripts/backup-sqlite.sh
  - ../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md
  - ../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md
  - ../project/agentbox/docs/adr/ADR-2099-the-chain-is-the-ledger-of-record.md
  - ../project/agentbox/docs/proposals/sovereign-settlement.md
  - docs/diagrams/agentbox-to-stratum.md
  - ../stratum/crates/stratum-gate/src/handler.rs
  - ../stratum/crates/stratum-pod-launch/src/lib.rs
  - ../stratum/crates/stratum-pod-launch/src/server_env.rs
  - ../stratum/crates/stratum-pod-proxy/src/lib.rs
  - ../stratum/crates/stratum-controller/src/pod.rs
  - ../stratum/crates/stratum-controller/src/reconcile.rs
  - ../stratum/crates/stratum-controller/src/control.rs
  - ../stratum/crates/stratum-store/src/membership.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/src/lib.rs
  - ../nostr-rust-forum/crates/nostr-bbs-pod-worker/wrangler.toml
verified_commit: {visionclaw: 3105227a63aa4f6ce8226af5844e504ad4e14bb1, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca, solid-pod-rs: abfe2a257976f80015d944931f31dd3cd3136942, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e, visionflow: b192b4d170df1405b4a8b96c80dc0786ef125f0c, stratum: 76de8fc0bb927991114d760a21ddc57ab3edd379}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---
<!-- 2026-12-20 restamp visionclaw a33927b16 -> 3105227a6 (dreamlab-github/main): a33927b16 is on no remote; every cited range resolves to the same bytes at the same lines at 3105227a6 (diagram-index-gen.cjs --drift-ref visionclaw=3105227a6: 0 changed, 0 moved, 0 deleted) -->
## ES-08.1 Four coexisting Solid-pod deployments — topology contrast

> **Superseded** by ES-08.14 at a33927b (frozen at 59b1aca).

```mermaid
flowchart TB
    subgraph VC["VisionClaw process — single binary"]
        FLAG{{"cargo feature #quot;solid-pod-embed#quot;<br/>in default at Cargo.toml:276, declared at Cargo.toml:309 (default ON)"}}
        EMB["solid_proxy_handler.rs<br/>handle_solid_proxy:311"]
        STUB["no routes registered at all<br/>configure_routes twin, solid_proxy_handler.rs:1834-1838"]
        FLAG -->|"feature ON"| EMB
        FLAG -->|"feature OFF"| STUB
    end

    subgraph AB["agentbox container — supervised service"]
        SUP["supervisord [program:solid-pod]<br/>agentbox/flake.nix:2920"]
        SRV["solid-pod-rs-server  port 8484<br/>agentbox/agentbox.toml:538-539"]
        HTTPS["[program:https-bridge]<br/>agentbox/flake.nix:2937"]
        SUP -->|"exec solidPodRsLauncher"| SRV
        HTTPS -->|"TLS terminate to  port 8484"| SRV
    end

    subgraph CF["Cloudflare Tunnel overlay"]
        CFD["cloudflared-pod<br/>agentbox/docker-compose.solid-pods.yml:26-33"]
    end
    CFD -->|"pods-native.dreamlab-ai.com to agentbox port 8484"| SRV

    subgraph LEGACY["JavaScriptSolidServer — DELETED by ADR-2068"]
        JSS["was bin/jss.js  port 3000 at the repo root —<br/>a vendored third-party copy, now removed.<br/>see ES-08.10"]
    end

    MGMT["management-api adapters/pods/local-solid-rs.js<br/>DEFAULT_BASE is loopback port 8484, local-solid-rs.js:25"] -->|"HTTP LDP"| SRV
    CLIENTB["client SolidPodService.ts<br/>SOLID_POD_BASE_URL defaults to /solid, ldpClient.ts:19"] -->|"proxied #quot;/solid/*#quot;"| EMB

    NOTE1["DIVERGENCE: docker-compose.solid-pods.yml is only the Cloudflare<br/>Tunnel sidecar for THIS SAME port 8484 server (deployment 2) - docker-compose.solid-pods.yml:1-7.<br/>It is not a separate multi-user pods deployment. Multi-user pods<br/>(agentbox/docs/user/multi-user-pods.md) is a design scaffold, defaults<br/>off, targets this same server via admin-users.js - see ES-08.5"]
    NOTE2["DIVERGENCE: sources-of-truth conflict (legacy) - Pod claims<br/>write-master for some agent state while Oxigraph, GitHub public::true<br/>and RuVector claim primacy elsewhere per docs/DATA-authority-erasure.md<br/>Known divergences and open items; legacy prose unreconciled, not authority"]
    NOTE3["_solid-http-base.js:11-12 — this base class was renamed from<br/>local-jss.js after the Python/JSS stub was retired 2026-04-25;<br/>wire contract is protocol-level Solid, not JSS-specific"]
```

## ES-08.2 Agent pod write — NIP-98 signing via pod-signer (with unsigned fallback)

> **Superseded** by ES-08.15 at 1cef320 (frozen at 59b1aca).

```mermaid
sequenceDiagram
    autonumber
    participant AG as Agent<br/>internal caller
    participant ADP as slotConfig<br/>adapters/index.js:38, pods case :62-100
    participant PS as pod-signer<br/>buildPodNip98:70
    participant BR as nostr-bridge or identity port<br/>pod-signer.js:76-78, :92-102
    participant BASE as SolidHttpPodsAdapter<br/>_solid-http-base.js:32
    participant SRV as solid-pod-rs-server<br/>port 8484

    Note over ADP,PS: INVARIANT: nip98 is null unless integrations.solid_pod_rs.sign_requests=true<br/>(pod-signer.js:73) — off keeps prior unsigned behaviour byte-identical (pod-signer.js:33-35).<br/>The SHIPPED manifest turns it on: sign_requests = true, agentbox.toml:589

    ADP->>PS: buildPodNip98(manifest, opts) pod-signer.js:70, called at adapters/index.js:75
    alt sign_requests off or no stack resolved
        PS-->>ADP: return null (pod-signer.js:73)
        Note over ADP,BASE: resolved ADR-2064 (2026-09-05): sign_requests now sets requireSigned on the adapter<br/>even when no signer could be built, so a falsy nip98 fails closed instead of going out unsigned
    else sign_requests on
        PS-->>ADP: nip98 fn method,url,body returning string or null
        ADP->>BASE: withSigner(cfg) attaches opts.nip98 AND opts.requireSigned adapters/index.js:85-88
    end

    AG->>BASE: write(uri, body) _solid-http-base.js:119
    BASE->>BASE: this._fetch = (this._nip98 || this._requireSigned) ? _signedFetch : _rawFetch (line 62-64)
    alt signer configured (this._nip98 set)
        BASE->>PS: nip98(method,url,body) _signedFetch:78,95
        Note over PS,BR: ADR-2122: under role_isolation or sign_source = identity-port the header comes<br/>ONLY from the identity port, no key is read here (pod-signer.js:76-78, :132-136)
        PS->>PS: getSigner() lazy-load, cached (pod-signer.js:106-116), the default source is the<br/>sovereign identity, a named stack only via AGENTBOX_STACK or sign_stack (pod-signer.js:79, :95-101)
        alt key load fails
            PS-->>BASE: null (loadFailed=true, cached — never retried)
            Note over BASE,SRV: resolved ADR-2064 (2026-09-05): _signedFetch throws typed SigningUnavailable<br/>when requireSigned and no header can be built — no request is emitted
            BASE-->>AG: throw SigningUnavailable (_solid-http-base.js:103-106)
        else key loads
            PS->>BR: buildNip98Header(signer,method,url,body) pod-signer.js:127
            BR-->>PS: base64 kind-27235 event
            PS-->>BASE: Authorization header, Nostr token
            BASE->>SRV: PUT/POST with Authorization Nostr token
        end
    else no signer and requireSigned (sign_requests on, signer unbuildable)
        BASE-->>AG: throw SigningUnavailable — no bytes emitted (_solid-http-base.js:84-91)
    else no signer and flag off
        BASE->>SRV: PUT/POST (unsigned, this._rawFetch — the pre-signing baseline)
    end
    SRV-->>BASE: 2xx / 401 / 403 (WAC — see ES-08.4)

    Note over PS: Lifecycle mirrors lib/elevation-publisher.js bridge+signer built ONCE,<br/>loaded lazily on first use, cached — a load failure is cached and never retried
    Note over AG,SRV: resolved ADR-2064: the degraded-boot hole is closed with sign_requests on -<br/>a did:nostr:local placeholder boot (agent-identity.js:42-43, catch at :181) can no longer write<br/>unsigned to a default-deny pod - the slot throws instead. It remains reachable only<br/>with the flag off, where unsigned is the declared baseline
```

## ES-08.3 User pod write — SolidPodService through ldpClient

```mermaid
sequenceDiagram
    autonumber
    participant UI as SolidPodService<br/>SolidPodService.ts:115
    participant LDP as ldpClient<br/>fetchWithAuth ldpClient.ts:92
    participant NA as computeAuthHeaders<br/>authInterceptor.ts:51
    participant PROXY as VisionClaw "/solid" proxy<br/>ES-08.1
    participant SRV as embedded solid-pod-rs<br/>handle_solid_proxy solid_proxy_handler.rs:319

    UI->>UI: setPreference(key,value) SolidPodService.ts:212
    UI->>UI: setPreference calls getPodStructure SolidPodService.ts:213, which calls initPod() :201-202,<br/>POST /solid/pods/init :171-173
    UI->>LDP: putResource(preferences + key .jsonld, doc) SolidPodService.ts:216, ldpClient.ts:153
    LDP->>LDP: resolvePath(path) rewrites JSS hostnames to the proxy prefix ldpClient.ts:54
    LDP->>LDP: fetchWithAuth(url, PUT) ldpClient.ts:92

    alt nostrAuth.isAuthenticated() ldpClient.ts:98
        LDP->>NA: computeAuthHeaders(absoluteUrl, method, body) ldpClient.ts:105
        alt nostrAuth.isDevMode()
            NA-->>LDP: Authorization Bearer getDevSessionToken() plus X-Nostr-Pubkey authInterceptor.ts:62-67
        else NIP-98 mode
            NA-->>LDP: Authorization Nostr token, nostrAuth.signRequest authInterceptor.ts:76-77
        end
        opt signing throws
            LDP->>LDP: logger.warn NIP-98 signing failed ldpClient.ts:107-108, request proceeds unsigned
        end
    else user present but cannot sign
        LDP->>LDP: logger.warn stale auth session ldpClient.ts:110-115, request goes unsigned
    end

    LDP->>PROXY: fetch url with method PUT, headers, credentials include ldpClient.ts:117
    PROXY->>SRV: handle_solid_proxy dispatch — see ES-08.4 for WAC evaluation
    SRV-->>LDP: 2xx / non-ok
    LDP-->>UI: true / false (logger.error on !response.ok, ldpClient.ts:167-169)

    Note over UI,SRV: Client never issues PATCH — ldpClient.ts exposes only<br/>GET/PUT/POST/DELETE/HEAD (fetchJsonLd,fetchTurtle,putResource,<br/>postResource,deleteResource,resourceExists). Every user write is a<br/>whole-resource PUT or a new-resource POST, never a partial PATCH
    Note over UI: PodStructure fields (profile, ontology_contributions,<br/>ontology_proposals, ontology_annotations, preferences, inbox)<br/>SolidPodService.ts:75-82 — see ES-08.7 classDiagram
```

## ES-08.4 WAC-denied read — embedded handle_solid_proxy

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant H as handle_solid_proxy<br/>solid_proxy_handler.rs:319-325
    participant AUTH as authenticate_request<br/>solid_proxy_handler.rs:254-262
    participant ACL as load_acl_for_path<br/>solid_proxy_handler.rs:899
    participant WAC as evaluate_access<br/>solid_pod_rs::wac, imported solid_proxy_handler.rs:63
    participant FS as FsBackend storage

    C->>H: GET /solid/{tail:.*} solid_proxy_handler.rs:1809
    H->>AUTH: authenticate_request(req) line 325
    AUTH->>AUTH: extract_user_identity, parse NIP-98 Authorization header
    alt NIP-98 present and valid
        AUTH-->>H: Ok Some did:nostr pubkey line 248
    else no identity, allow_anonymous=true
        AUTH-->>H: Ok None line 250
    else no identity, allow_anonymous=false
        AUTH-->>H: Err 401 Authentication required line 251-254
        H-->>C: 401, return resp line 327
    end

    H->>H: method_to_mode(method) line 335
    H->>ACL: load_acl_for_path(storage, FsBackend::authorization_path(storage_path)) lines 339-340
    ACL->>FS: get resource.acl then walk parents to root .acl lines 897-929
    FS-->>ACL: AclDocument or None
    ACL-->>H: acl_doc

    H->>WAC: evaluate_access(acl_doc, agent, path, access_mode, None) lines 343-349
    alt allowed
        WAC-->>H: true
        H->>H: dispatch GET/PUT/POST/DELETE/PATCH lines 368-379
        H-->>C: 200, handle_get, ES-08.6 for PATCH
    else denied, agent is None
        WAC-->>H: false
        H-->>C: 401 Authentication required lines 353-357
    else denied, agent present
        WAC-->>H: false
        H-->>C: 403 Access denied, detail WAC denies access_mode access to path lines 358-364
    end

    Note over H: RESOLVED ADR-2067 — the cfg(not(solid-pod-embed)) 503 stub twins are GONE<br/>(solid_proxy_handler.rs:1824-1833). With the feature off,<br/>configure_routes registers NO /solid routes at all (:1834-1838), so an<br/>unfeatured build 404s at the router rather than 503ing in a handler. see ES-08.1
    Note over ACL,FS: WAC resource-specific ACL, containers use dir slash dot acl,<br/>non-containers use resource dot acl WAC spec section 4.1, falls back to<br/>parent-container acl then root acl, solid_proxy_handler.rs:899-939.<br/>FsBackend is the PublishedStorage alias solid_proxy_handler.rs:48, see ES-08.11
```

## ES-08.5 Pod provisioning for a new user

```mermaid
sequenceDiagram
    autonumber
    participant CL as Client<br/>SolidPodService.ts:171
    participant R as init_pod or init_pod_nip98<br/>solid_proxy_handler.rs:1293, :1339
    participant EP as ensure_pod_exists<br/>solid_proxy_handler.rs:1156
    participant PE as pod_exists<br/>solid_proxy_handler.rs:970
    participant CS as create_pod_with_structure<br/>solid_proxy_handler.rs:977
    participant PP as provision_pod<br/>solid_pod_rs::provision, imported solid_proxy_handler.rs:61
    participant FS as FsBackend storage

    CL->>R: POST /solid/pods/init with the session auth headers SolidPodService.ts:173
    Note over CL,R: the VisionClaw client calls init (Nostr session, solid_proxy_handler.rs:1298),<br/>not init-nip98, and init-nip98 (route solid_proxy_handler.rs:1807) has no caller in client/src
    R->>R: resolve the user: get_user_from_request :1298, or extract_user_identity :1340<br/>which validates the NIP-98 token at :225
    Note over R: ADR-2205 — both resolvers refuse a NIP-98 token signed by a browser session key,<br/>the proxy at solid_proxy_handler.rs:230-233 and pod management at solid_proxy_handler.rs:1443-1446:<br/>pod requests need the account's own signer
    R->>EP: ensure_pod_exists(state, npub, pubkey, pod_base_url) solid_proxy_handler.rs:1314, :1374
    EP->>PE: pod_exists(storage, npub) solid_proxy_handler.rs:1162
    PE->>FS: exists(/npub/) solid_proxy_handler.rs:971-972
    alt pod already exists
        FS-->>PE: true
        PE-->>EP: true
        EP->>FS: backfill a missing root .acl solid_proxy_handler.rs:1165-1180
        EP-->>R: created=false, pod_structure(pod_base, npub) :1182
    else pod absent
        FS-->>PE: false
        PE-->>EP: false
        EP->>CS: create_pod_with_structure(storage,npub,pubkey,base_url) solid_proxy_handler.rs:1187
        CS->>CS: build ProvisionPlan, containers profile,ontology,<br/>ontology/contributions,proposals,annotations,preferences,inbox solid_proxy_handler.rs:986-998
        CS->>PP: provision_pod(storage, plan) solid_proxy_handler.rs:1007
        PP->>FS: write profile card, root acl, each container
        alt provision_pod partial failure
            PP-->>CS: Err(e)
            CS->>CS: warn, continue with manual structure creation solid_proxy_handler.rs:1014-1019
        else success
            PP-->>CS: Ok(outcome), webid, containers_created
        end
        CS-->>EP: PodStructure solid_proxy_handler.rs:1096
        EP-->>R: created=true
    end
    R-->>CL: 200 in both branches, JSON pod_url, webid, created, structure solid_proxy_handler.rs:1377-1383
    Note over R: Stratum provisions differently, as a reconciled member state, see ES-08.17

    Note over EP,CS: OPEN (source tracing): both structure builders pass pod_base, which already ends<br/>in the npub (solid_proxy_handler.rs:983, :1163), to pod_structure, which appends<br/>the npub again (solid_proxy_handler.rs:295-296, called :1096 and :1182).<br/>The pods/check path passes the bare base (:1272). Init therefore reports<br/>base/npub/npub/... container paths. Not exercised at runtime in this audit
```

**Open (doubled npub in the init response):** both structure builders pass a `pod_base` that already ends in the npub (`../project/src/handlers/solid_proxy_handler.rs:983`, `:1163`) to `pod_structure`, which appends the npub again (`../project/src/handlers/solid_proxy_handler.rs:295-296`, called at `:1096` and `:1182`), while `pods/check` passes the bare base (`:1272`). The `PodStructure` the client writes preferences under would therefore name `base/npub/npub/...`. Traced in source only and not exercised.

## ES-08.6 PATCH — N3 Patch and SPARQL-Update on an N-Triples graph, JSON Patch only for absent resources

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant H as handle_patch<br/>solid_proxy_handler.rs:752
    participant D as patch_dialect_from_mime<br/>solid_pod_rs::ldp, imported solid_proxy_handler.rs:54-58
    participant G as Graph::parse_ntriples<br/>solid_pod_rs::ldp
    participant FS as FsBackend storage

    C->>H: PATCH /solid/tail, Content-Type header, body
    H->>D: patch_dialect_from_mime(content_type) solid_proxy_handler.rs:764
    alt unsupported content type
        D-->>H: None
        H-->>C: 415 Unsupported patch format solid_proxy_handler.rs:766-774
    else recognised dialect
        D-->>H: N3 or SparqlUpdate or JsonPatch solid_proxy_handler.rs:765
    end
    H->>H: non-UTF-8 body is 400 Invalid patch body solid_proxy_handler.rs:777-785

    H->>FS: storage.get(path) fetch current resource solid_proxy_handler.rs:788
    alt resource exists
        FS-->>H: current_body, meta
        H->>G: Graph::parse_ntriples(current_str) solid_proxy_handler.rs:794
        Note over H,G: a body that is not N-Triples (Turtle, JSON-LD) fails to parse and is<br/>REPLACED by an empty graph solid_proxy_handler.rs:796
        alt dialect is N3
            H->>H: apply_n3_patch(graph, patch_str) solid_proxy_handler.rs:800
        else dialect is SparqlUpdate
            H->>H: apply_sparql_patch(graph, patch_str) solid_proxy_handler.rs:801
        else dialect is JsonPatch
            H-->>C: 415 JSON Patch not supported for RDF resources solid_proxy_handler.rs:802-808
        end
        alt patch applies
            H->>FS: put(path, new_body ntriples, application/n-triples) solid_proxy_handler.rs:814-820
            FS-->>H: meta with etag
            H-->>C: 200, ETag header solid_proxy_handler.rs:822-825
        else patch fails
            H-->>C: 422 Patch failed solid_proxy_handler.rs:836-839
        end
    else resource absent
        FS-->>H: PodError::NotFound
        H->>H: apply_patch_to_absent(dialect, patch_str) solid_proxy_handler.rs:844
        alt create succeeds
            H->>FS: put(path, new_graph ntriples) solid_proxy_handler.rs:852-854
            H-->>C: 201 Created, ETag header solid_proxy_handler.rs:856-859
        else create fails
            H-->>C: 422 Patch-to-absent failed solid_proxy_handler.rs:870-873
        end
    end

    Note over H: LANDED at the embedded VisionClaw path: N3 Patch and SPARQL-Update apply<br/>against a parsed RDF graph (imports solid_proxy_handler.rs:54-58, apply :800-801).<br/>Non-destructive only for a resource already stored as N-Triples
    Note over C,FS: JSON Patch dialect is accepted by patch_dialect_from_mime<br/>but rejected for existing resources solid_proxy_handler.rs:802-808, only usable<br/>via apply_patch_to_absent on a not-yet-existing resource
    Note over H: agentbox/docs/user/solid-pod.md:56 PATCH dialects table<br/>N3 Patch, SPARQL-Update, JSON Patch matches this handler's dialect set
```

**Tension (PATCH on a non-N-Triples resource):** `Graph::parse_ntriples` returns an error on the first line that is not an N-Triples statement (`../solid-pod-rs/crates/solid-pod-rs/src/ldp.rs:906-917`, read at solid-pod-rs `a28a748`; the function body is unchanged from the `v0.5.0-alpha.22` tag, commit `bc6d9d8`, the version VisionClaw requires from crates.io, and the match between that published crate and the tag was not checked), and the handler turns that error into an empty graph (`../project/src/handlers/solid_proxy_handler.rs:794-797`). A PATCH against a Turtle or JSON-LD resource, which is what `putResource` writes by default (`../project/client/src/services/solidPod/ldpClient.ts:153-157`), therefore stores only the patch's own triples as `application/n-triples` (`../project/src/handlers/solid_proxy_handler.rs:813-820`) and drops the previous content. The VisionClaw client never sends PATCH (ES-08.3), so no in-repo caller hits this; any other Solid client could. This was traced in source only and not reproduced. Closing it means refusing the PATCH (409 or 415) when the stored body does not parse, or parsing by the stored content type.

## ES-08.7 Client pod resource model

```mermaid
classDiagram
    class PodStructure {
        +string profile
        +string ontology_contributions
        +string ontology_proposals
        +string ontology_annotations
        +string preferences
        +string inbox
    }
    class PodInfo {
        +bool exists
        +string podUrl
        +string webId
        +string suggestedUrl
        +PodStructure structure
    }
    class PodInitResult {
        +bool success
        +string podUrl
        +string webId
        +bool created
        +PodStructure structure
        +string npub
        +string error
    }
    class JsonLdDocument {
        +string context
        +string type
        +string id
    }
    class TypeIndexDocument {
        +string type
        +List~TypeRegistration~ typeRegistration
    }
    class TypeRegistration {
        +string type
        +string forClass
        +string instance
        +string instanceContainer
    }
    class DiscoveredView {
        +string name
        +string url
    }
    class DiscoveredAgent {
        +string id
        +List~string~ capabilities
    }
    class AclEntry {
        +string agentWebId
        +List~string~ modes Read Write Append only
    }
    class AclMode {
        <<enumeration>>
        Read
        Write
        Append
        Control
    }

    PodInfo --> PodStructure : structure
    PodInitResult --> PodStructure : structure
    JsonLdDocument <.. TypeIndexDocument : extends
    TypeIndexDocument --> TypeRegistration : typeRegistration list
    TypeRegistration ..> DiscoveredView : forClass schema colon ViewAction
    TypeRegistration ..> DiscoveredAgent : forClass vf colon Agent
    AclEntry ..> AclMode : modes are a subset, never Control

    note for PodStructure "SolidPodService.ts:75-82, one container per<br/>pod facet, agent memory containers are agents<br/>slash agentId slash memory not modelled here<br/>agentMemoryContainerPath agentMemory.ts:41"
    note for TypeIndexDocument "typeIndex.ts:44, public Type Index at<br/>settingsBase publicTypeIndex.jsonld :74, ensurePublicTypeIndex:69.<br/>DEBT: settingsBase is cut at the first /settings/ typeIndex.ts:70-73,<br/>but the caller passes the preferences container SolidPodService.ts:447,<br/>which has no /settings/ segment solid_proxy_handler.rs:302"
    note for AclEntry "wacManager.ts:16, modes typed Read, Write or Append wacManager.ts:20,<br/>AclMode :14 adds Control, buildAclTurtle :30 grants owner Read Write Control :46<br/>and the agent its requested modes only :54,<br/>written by writeContainerAcl wacManager.ts:69-76"
```

**Debt (public Type Index path):** `ensurePublicTypeIndex` cuts its path at the first `/settings/` (`../project/client/src/services/solidPod/typeIndex.ts:70-73`). Its caller passes the preferences container (`../project/client/src/services/SolidPodService.ts:447`), which never contains that segment (`../project/src/handlers/solid_proxy_handler.rs:302`), so `indexOf` returns -1 and the Type Index lands at a nine-character prefix of the path. Traced in source only.

## ES-08.8 Supervised solid-pod service lifecycle

> **Superseded** by ES-08.16 at 1cef320 (frozen at 59b1aca).

```mermaid
stateDiagram-v2
    [*] --> STOPPED : block emitted only when gated flake.nix:2918, solid-pod block flake.nix:2920-2929, https-bridge block flake.nix:2935-2946
    STOPPED --> STARTING : autostart true, flake.nix:2925
    STARTING --> RUNNING : solidPodRsLauncher exec succeeds
    STARTING --> BACKOFF : exec fails within startsecs, supervisord default, none set flake.nix:2920-2929
    BACKOFF --> STARTING : autorestart true, retry
    BACKOFF --> FATAL : retries exceed startretries
    RUNNING --> EXITED : process exits zero or signal
    RUNNING --> STOPPING : supervisorctl stop solid-pod
    EXITED --> STARTING : autorestart true, respawn
    STOPPING --> STOPPED
    FATAL --> [*]

    note right of STARTING : priority 30, user devuser<br/>environment SOLID_POD_PUBLIC_URL, SOLID_ADMIN_KEY<br/>AGENTBOX_REQUIRED_FOR_READINESS true<br/>only when sovereign_mesh is enabled and pods is local-solid-rs
    note right of RUNNING : https-bridge TLS-terminates to this port when<br/>sovereignCfg.https_bridge true
    note right of FATAL : DIVERGENCE, no point-in-time backup for the pod<br/>store, scripts backup-sqlite.sh covers SQLite only<br/>docs/DATA-authority-erasure.md Known divergences,<br/>no cross-store consistent restore, no declared RPO or RTO
```

## ES-08.9 deleteAgentMemory tombstone gap

```mermaid
sequenceDiagram
    autonumber
    participant UI as SolidPodService<br/>deleteAgentMemory SolidPodService.ts:366
    participant AM as agentMemory.ts<br/>deleteAgentMemory agentMemory.ts:191
    participant LDP as ldpClient<br/>deleteResource ldpClient.ts:201
    participant SRV as embedded solid-pod-rs<br/>ES-08.1
    participant RV as RuVector Postgres<br/>mcp claude-flow memory_search HNSW

    UI->>AM: deleteAgentMemory(podPath, agentId, key) SolidPodService.ts:366-369
    AM->>AM: agentMemoryContainerPath(podPath, agentId) agentMemory.ts:41, called at :196
    AM->>LDP: deleteResource(containerPath plus safeKey plus .jsonld) agentMemory.ts:197-198
    LDP->>SRV: HTTP DELETE ldpClient.ts:202-203
    SRV-->>LDP: 2xx, or 404 treated as success ldpClient.ts:205-210
    LDP-->>AM: true
    AM-->>UI: true

    Note over AM,RV: DIVERGENCE, deleteAgentMemory tombstone gap - this call graph<br/>never reaches RuVector. agentMemory.ts:191-199 has no reverse-tombstone<br/>dispatch to mcp claude-flow memory_delete or equivalent
    Note over RV: IF a corresponding embedding row exists and no independent erasure runs,<br/>this deletion path leaves that row untouched. No joined key-to-row lookup<br/>or live post-delete search was performed in this audit.<br/>The historical governing document calls this an erasure hole in<br/>docs/DATA-authority-erasure.md Known divergences and open items
    Note over UI,RV: see ES-07.9 for the RuVector embedding-pipeline side of<br/>this gap in the memory-and-embedding-estate topic
    Note over UI,RV: Invariant 6 of docs/DATA-authority-erasure.md requires<br/>a dropped secondary write to be logged, not swallowed - this call<br/>path does not even attempt the secondary write, let alone log its absence
```

## ES-08.10 JavaScriptSolidServer — legacy JS implementation, REMOVED from the repo

```mermaid
flowchart LR
    subgraph JSS["JavaScriptSolidServer/ — DELETED by ADR-2068"]
        PKG["was a 63 MB VENDORED COPY of the third-party<br/>github.com/JavaScriptSolidServer/JavaScriptSolidServer<br/>name javascript-solid-server, port 3000 default"]
        FEAT["had implemented LDP CRUD, N3 Patch, SPARQL Update,<br/>WAC dot acl, Solid-OIDC, NIP-98 Nostr auth,<br/>Git HTTP backend — all superseded by solid-pod-rs"]
    end

    subgraph RUST["solid-pod-rs (deployments 1 and 2)"]
        EMB2["VisionClaw embedded handler<br/>src/handlers/solid_proxy_handler.rs"]
        SRV2["agentbox supervised service port 8484"]
    end

    JSS -.->|"retired from the agentbox runtime 2026-04-25,<br/>then DELETED from the repo by ADR-2068"| RUST

    NOTE1["_solid-http-base.js:11-12, this client base class was<br/>previously named local-jss.js after the legacy JSS stub,<br/>retired 2026-04-25, renamed since the wire contract is<br/>protocol-level Solid not JSS-specific"]
    NOTE2["agentbox/docs/user/solid-pod.md:73-75, the 2026-04-25<br/>cleanup removed the Python local-jss stub entirely,<br/>either local-solid-rs, external, or off - no second<br/>pod implementation ships in agentbox"]
    NOTE3["RESOLVED ADR-2068 (vc-knowledge, 2026-09-05) — the directory is<br/>GONE from the working tree, not archived. It was a vendored copy of a<br/>third-party project, wired into no supervised process in either repo,<br/>and superseded by solid-pod-rs on both deployment paths. This diagram<br/>is retained as the record of what was removed and why."]
```

## ES-08.11 ADR-2106 — the embedded pod PULLS the published ontology at boot
```mermaid
sequenceDiagram
    autonumber
    participant M as "server boot (solid-pod-embed)"<br/>src/main.rs:911
    participant SP as spawn_boot_pull<br/>src/services/ontology_pull.rs:446
    participant CFG as OntologyPullConfig::from_env<br/>src/services/ontology_pull.rs:88
    participant P1 as pull_once<br/>src/services/ontology_pull.rs:346
    participant REL as "release directory, code default GitHub ontology-latest"<br/>src/services/ontology_pull.rs:50
    participant ST as "pod Storage (FsBackend)"

    M->>SP: spawn_boot_pull(Arc::clone(solid_state.storage))
    SP->>CFG: read ONTOLOGY_PULL_ENABLED / _URL / _TIMEOUT_SECS / _INTERVAL_SECS<br/>ontology_pull.rs:88-111
    alt disabled
        SP-->>M: log "ontology pull disabled" and return<br/>ontology_pull.rs:451-452
    end
    SP->>SP: fetcher_for: file:// base URL reads the directory (FileFetch), anything else HttpFetch<br/>ontology_pull.rs:184-189, called at :456
    SP->>P1: loop { pull_once — sleep(interval) } — break when interval None<br/>ontology_pull.rs:466-473
    P1->>REL: read index.jsonld<br/>ontology_pull.rs:360
    P1->>ST: read the pod's stored manifest, compare buildSha and sourceSha, plus active-generation check<br/>ontology_pull.rs:363-370
    alt buildSha and sourceSha unchanged AND active atomic generation exists
        P1-->>SP: UpToDate, no mutation
    end
    P1->>REL: read SHA256SUMS and four content resources<br/>ontology_pull.rs:377-383
    P1->>P1: Verify content hashes and manifest hash<br/>ontology_pull.rs:379-394
    Note over P1,ST: Preserve existing ACL, an existence-probe error aborts.<br/>Verified resources are staged as an immutable generation,<br/>then fsynced before atomic pointer activation.
    P1->>ST: publish_ontology five resources<br/>ontology_generation.rs:216
    ST->>ST: Sync content/sidecars, generation directory and pending pointer<br/>publish_with_failure ontology_generation.rs:127, syncs :178-199
    ST->>ST: Rename pointer, then sync root ontology_generation.rs:203-204
    P1-->>SP: Updated only after publication returns success
    Note over P1,ST: Pre-activation failures retain the old generation after restart.<br/>Post-rename root-sync failure means durability unknown,<br/>but visible resources still belong to a complete generation.
    Note over M,REL: Pull remains asynchronous and logs failures.<br/>Canonical manifest exposes visionflow:generation, browser pins<br/>JSON-LD/Turtle reads to immutable @generation paths.<br/>Pinned paths reuse canonical ACLs. Unpinned requests may straddle activation.
    Note over REL: The dev service defaults ONTOLOGY_PULL_URL to file:///vault/.ontology-release/current,<br/>a release built locally from the vault checkout (ADR-2106 amendment 2026-11-16),<br/>docker-compose.unified.yml:134-141. visionclaw-production sets no URL, so it keeps the GitHub code default.
    Note over REL: DIVERGENCE — since 2026-11-16 the GitHub release is rebuilt only by manual dispatch (see ES-09.13),<br/>so the production pod pulls a release that no corpus publish refreshes
    Note over REL: EXTERNAL — the GitHub release is produced by the VisionClaw<br/>ontology-publish workflow from the jjohare/visionGraph vault.<br/>Delivery was INVERTED from a CI push to this boot pull because<br/>deploy-jss could never reach an in-process pod from a hosted<br/>runner. see ES-09.13, and VG-04.1 / VG-04.3 for the vault side.
```

The 2026-09-07 audit distinguishes ES-08.9's missing cross-store erasure dispatch from HNSW index degradation. This source path demonstrates neither bulk vector deletion nor degraded recall. ES-08.11 now documents the implemented generation boundary and pinned browser reads. Old unpinned consumers can still straddle activation; post-rename fsync failure does not imply the old pointer survived. The durable reconciliation journal has no production destructive adapters: subject/authority mappings and live erasure acceptance remain outstanding. See the [federation audit](../../estate-review/2026-09-07-federation-audit.md).

## ES-08.12 PROPOSED — the pod ledger becomes a chain view, and the hand-rolled crypto goes

> **Superseded** by ES-08.18 at 1cef320 (frozen at 59b1aca).
```mermaid
flowchart TB
    CRYPTO["WHAT D1 REMOVED, as the record states the pre-port crate — it owned the estate's whole<br/>Bitcoin transaction construction and HAND-ROLLED it: BIP-341 scripts,<br/>the TapSighash and key-path Schnorr on raw k256, with big-endian mod-n<br/>scalar arithmetic written out by hand<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:36-40;<br/>the rust-bitcoin port that retires this posture is recorded as landed on main,<br/>unreleased (ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:133-172)"]

    PORT["PROPOSED D1 — bitcoin_tx.rs and mrc20.rs port to rust-bitcoin<br/>plus secp256k1; the hand-rolled scalar helpers are DELETED<br/>rather than kept beside the library ones. Highest priority in<br/>the programme because it is the only item that removes<br/>hand-rolled crypto.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:51-56"]
    CRYPTO --> PORT

    GATE["PROPOSED D2 — the acceptance gate is three cross-implementation<br/>golden tests that must pass BYTE-IDENTICAL before and after the<br/>port. The fixtures are not regenerated to fit the new code.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:57-63"]
    PORT --> GATE

    VIEW["PROPOSED D4 — WebLedger becomes a derived, height-stamped view.<br/>get_balance reads through the sidestr-node HTTP surface and folds<br/>the UTXOs for that did:nostr, with a bounded cache; a staleness<br/>bound is an ERROR, never a slightly old number.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:69-73"]
    API["PROPOSED D5 — credit and debit LEAVE the public API. The one<br/>deliberately breaking change in the estate, because leaving the<br/>pair in place leaves a path by which a balance can exist that<br/>the chain does not know about.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:74-80"]
    VIEW --> API

    TXO["PROPOSED D6 — the TXO stand-in deposit is DELETED, not left<br/>default-off: it credits sats for any parseable TXO URI guarded<br/>only by a replay key. A chain-settled estate must not keep a<br/>reachable free-money oracle.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:81-85"]
    API --> TXO

    FORUM["PROPOSED, the forum half — the pod-worker D1 ledger is demoted<br/>to a derived view in lockstep, and solid-pod-rs moves with the<br/>host. ADR-2012-d1-ledger-becomes-a-chain-view.md:48-51"]
    VIEW --> FORUM

    PRE["INVARIANT the record sets on itself — non-atomic payment state<br/>is fixed FIRST. The crate's own README reproduces a critical<br/>finding saying not to carry value through the payment routes<br/>until it is fixed, and that is a precondition rather than a<br/>follow-up.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:86-89"]
    TXO --> PRE

    NOTLIVE["STATUS — decision_status proposed, implementation_status PARTIAL<br/>on both records: owner decision Q17 (2026-10-02) ordered the crypto items<br/>done under D2's pinned golden fixtures; D1 and D6 landed, D4, D5, D7, D8 not built<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:5-7, ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:133-172,<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:5-7. The crate record says staged<br/>and unreleased, the forum record inactive. see ES-03.11"]
    DRIFT["DRIFT — D1 and D6 are released and included in both consumer source pins:<br/>VisionClaw alpha.22 (crate, Cargo.toml:243) and Agentbox alpha.24 (Nix rev).<br/>Release ancestry corrects the record's unreleased wording.<br/>It does not establish running-image activation.<br/>ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:7,135<br/>agentbox/lib/solid-pod-rs.nix:66,72"]
    NOTLIVE --> DRIFT
    PORT --> NOTLIVE

    THREE["DIVERGENCE — this is one of THREE unsynced did:nostr-keyed sats<br/>ledgers, and the pod's is the one the chain-view work starts<br/>from. agentbox/docs/proposals/sovereign-settlement.md:61. see ES-03.12"]
    CRYPTO --> THREE
```

**Drift (ADR-2008 release status):** the record says D1 and D6 landed on `main` unreleased and keeps `activation_status: staged` (`../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:7`, `../solid-pod-rs/crates/solid-pod-rs/docs/adr/ADR-2008-port-bitcoin-tx-to-rust-bitcoin-and-make-the-web-ledger-a-chain-view.md:135`). Its repair commits `0befa5b` and `e62d028` are ancestors of the alpha.22 release VisionClaw pins as a crates.io version (`../project/Cargo.toml:243`), and so of the alpha.24 release Agentbox pins as a Nix rev (`../project/agentbox/lib/solid-pod-rs.nix:66,72`). The unreleased wording is stale. Release ancestry alone does not settle the recorded activation status or prove which image is running.

## ES-08.13 Forge and mirror in the native pod — compiled in, inert until named (ADR-2145)

> **Superseded** by ES-08.19 at 1cef320 (frozen at 59b1aca).

```mermaid
flowchart TB
    PIN["native pod built from a pinned source revision,<br/>forge-full unless the forge block sets enable false<br/>agentbox/flake.nix:1726, agentbox/lib/solid-pod-rs.nix:66,72"]
    SRV["solid-pod-rs-server under supervisord, port 8484<br/>--public-base-url from SOLID_POD_PUBLIC_URL, --trust-proxy by default<br/>agentbox/flake.nix:1806-1807"]
    FORGE["git forge under /forge, NIP-34 publisher,<br/>forge-held anchoring, started at boot; the kind-30618 mirror is compiled in<br/>but needs a non-empty follow list, which the source manifest does not supply<br/>agentbox/agentbox.toml:602-607"]
    OFF["defaults: allow_mainnet false, open_edit false, private_repos false,<br/>mirror_follow empty, announce_relays empty<br/>agentbox/agentbox.toml:608-621"]
    JEV["System One consumer solid_pod_advisories = true agentbox/agentbox.toml:974: adds the jev Cargo feature agentbox/flake.nix:1716-1717.<br/>CHANGED: [system_one].local_only now names it, agentbox/agentbox.toml:940, so SOLID_POD_JEV is 1 only with a local backend<br/>and SOLID_POD_JEV_ALLOW_CLOUD is 0<br/>agentbox/services/agentbox-manifest/src/system_one.rs:554-558, agentbox/services/agentbox-manifest/src/system_one.rs:594-618;<br/>the server reranks the forge's already-authorised repo and issue listings through the proxy, falling back to the forge's own bytes<br/>solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6592-6611, solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs:153-181"]
    ENV["extra relays and follow entries belong in the root .env,<br/>not the tracked manifest<br/>agentbox/agentbox.toml:622-624"]
    PIN --> SRV --> FORGE
    FORGE --> OFF
    SRV -.->|"jev feature, local-only unless ALLOW_CLOUD=1"| JEV
    ENV -.->|"names what the mirror follows"| FORGE
    NOANCHOR["INVARIANT: the forge never broadcasts or spends<br/>agentbox/agentbox.toml:607"]
    FORGE --> NOANCHOR
```

**What it shows:** the native pod build enables the forge and compiles the mirror. The source manifest leaves the follow list empty: `mirror_config` returns `None` unless at least one relay and one follow entry survive (`../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6357-6378`), and only `Some` builds the mirror (`../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6445-6446`). Agentbox now pins alpha.24 at `eb22d21` (`../project/agentbox/lib/solid-pod-rs.nix:66,72`); the cited server, Jev and LDP files are read at solid-pod-rs `a28a748`, one dependency commit past that tag, and are byte-identical to alpha.24. VisionClaw still requires alpha.22 (`../project/Cargo.toml:243`), whose server and LDP files differ. This source comparison does not re-establish a running pod's configuration.

**Why it is this way:** VisionFlow ADR-2019 decided that shipped pods run the forge and mirror with open edit, mainnet and any follow list opt-in, and agentbox ADR-2145 compiled it in behind the manifest block rather than a separate service.

**Tension (agentbox ADR-2145 vs BASELINE-container):** ADR-2145 retains `implementation_status: complete` and `activation_status: live` for its existing capability boundary (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:6-7`), while the baseline still names alpha.17 and says staged until rebuild (`../project/agentbox/docs/BASELINE-container.md:291`, `../project/agentbox/docs/BASELINE-container.md:296-297`). The ADR's alpha.22 source check leaves that pin's runtime acceptance to a rebuild (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:45-51`), and its alpha.23 and alpha.24 notes say no image was built (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:273,277`). The alpha.23 note also records that a compiled-in forge that cannot start now stops the whole pod at boot (`../project/agentbox/docs/adr/ADR-2145-the-solid-pod-forge-and-mirror-are-compiled-in-and-inert-until-named.md:273`). VisionFlow ADR-2019 remains accepted, partial and live (`docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:5-7`). These records do not establish a fresh alpha.24 deployment.

**Open (ADR-2019 stays partial):** the 2026-10-30 close-out found `FORGE_MIRROR_FOLLOW` empty in the running pod, so no `mirror on kind-30618` line (`../solid-pod-rs/crates/solid-pod-rs-server/src/lib.rs:6415`) is logged and the shipped follow list (the operator's own key) is not wired. Closing it is an agentbox change to the pod launcher, and the record's `review_trigger` names it as the event that completes ADR-2019 (`docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:13`). The running-pod observation is the close-out's; this audit did not inspect the pod.

**Drift:** Agentbox's pod guide still names alpha.13 (`../project/agentbox/docs/user/solid-pod.md:37`) and its baseline alpha.17 (`../project/agentbox/docs/BASELINE-container.md:291`), while its Nix source pin is alpha.24 at `eb22d21` (`../project/agentbox/lib/solid-pod-rs.nix:66,72`). VisionClaw's embedded dependency stays at alpha.22 (`../project/Cargo.toml:243`). The two consumers therefore select different releases, by different routes, registry crate and Nix rev: the cited server and LDP files changed between alpha.22 and alpha.24. The server's local-only default (`../solid-pod-rs/crates/solid-pod-rs-server/src/jev.rs:24-33`) now matches the Agentbox configuration, which names `solid_pod_advisories` in `local_only` (`../project/agentbox/agentbox.toml:940`).

## ES-08.14 Pod deployments now — VisionClaw embedded, Stratum pods, forum worker
```mermaid
flowchart TB
    subgraph VC["VisionClaw process at a33927b"]
        FLAG{{"cargo feature solid-pod-embed<br/>in default at Cargo.toml:275, declared at Cargo.toml:308"}}
        EMB["handle_solid_proxy, embedded solid-pod-rs 0.5.0-alpha.26<br/>solid_proxy_handler.rs:319, Cargo.toml:242"]
        STUB["feature off: no routes registered at all<br/>solid_proxy_handler.rs:1835-1838"]
        SK["SOLID_PROXY_SECRET_KEY read from the environment<br/>solid_proxy_handler.rs:133"]
        FLAG -->|"feature ON"| EMB
        FLAG -->|"feature OFF"| STUB
        SK --> EMB
    end

    subgraph ST["Stratum node at 1cef320"]
        LAUNCH["stratum-pod-launch waits for the control files, then execs the server<br/>under eight variables<br/>stratum-pod-launch/src/lib.rs:209, :194, server_env.rs:14"]
        SRV["solid-pod-rs-server from its crates.io archive, built in the Dockerfile pod stage<br/>version pinned alpha.28, controller pin pod.rs:25"]
        GATE["gate: member listener and proxy listener, the only door to pods<br/>stratum-gate/src/handler.rs:1441, :1499"]
        PROV["controller provisions one pod per member<br/>pod.rs:124, reconcile.rs:209"]
        PXY["pod proxy: the only path from a job to a pod<br/>stratum-pod-proxy/src/lib.rs:1"]
        LAUNCH -->|"exec"| SRV
        GATE -->|"forwards the signed request"| SRV
        PROV -->|"POST /_admin/provision/pk, x-pod-admin-key"| SRV
        PXY -->|"request signed by the signer"| GATE
    end

    subgraph FO["Forum Cloudflare worker at 9b551c1"]
        FW["pod worker, a Rust port with its own WAC<br/>nostr-bbs-pod-worker/src/lib.rs:1-11, :1806"]
        FST["R2 PODS, KV POD_META, D1 REPLAY_DB<br/>wrangler.toml:9, :16, :25"]
        FW --> FST
    end

    RET["RETIRED: the agentbox supervised solid-pod service and https-bridge, frozen in ES-08.1 and ES-08.8<br/>supervisord tree has no counterpart, docs/diagrams/agentbox-to-stratum.md:12"]
    LEG["JavaScriptSolidServer, deleted by ADR-2068, see ES-08.10"]
    GAP["GAP: the agentbox pods adapter slot (local-solid-rs) has no successor<br/>docs/diagrams/agentbox-to-stratum.md:14"]
    NOTE["Three pod servers, three WAC evaluators: the embedded handler evaluates with solid_pod_rs::wac, ES-08.4,<br/>the Stratum gate admits by membership and signature before the pod server sees the request,<br/>the forum worker evaluates its own acl.rs, nostr-bbs-pod-worker/src/lib.rs:1806"]
    RET -.- ST
    LEG -.- VC
    GAP -.- ST
    NOTE -.- FO
```

**Drift (pod server versions):** VisionClaw embeds solid-pod-rs `0.5.0-alpha.26` (`../project/Cargo.toml:242`) while Stratum pins its pod server to `0.5.0-alpha.28` and marks the node degraded on any other version (`../stratum/crates/stratum-controller/src/pod.rs:25`); the frozen ES-08.12 and ES-08.13 still say alpha.22 for VisionClaw.

**Drift (frozen panel anchors):** frozen ES-08.1 cites `Cargo.toml:276` and `:309` for the feature flag; at a33927b the same lines are `../project/Cargo.toml:275` and `:308`, and `handle_solid_proxy` is at `../project/src/handlers/solid_proxy_handler.rs:319`, not 311.

## ES-08.15 Pod write now — what the gate refuses before the pod server sees it
```mermaid
sequenceDiagram
    autonumber
    participant W as writer, member client or a job through the proxy
    participant G as gate pod route<br/>stratum-gate/src/handler.rs:1441
    participant R as replay cache and write permit
    participant SRV as solid-pod-rs-server

    W->>G: PUT or DELETE on a pod path with a signed Authorization
    G->>G: method table, DELETE of the root ACL refused 405<br/>stratum-gate/src/handler.rs:1457-1462
    G->>G: well-formed, standing of the claimed author, signature, owner standing<br/>see ES-04.9, stratum-gate/src/handler.rs:1483-1543
    alt declared body over the directory limit
        G-->>W: 413 too large — stratum-gate/src/handler.rs:1588
    else a PUT to an owner over quota
        G-->>W: 413 or over_quota decided on the head alone — stratum-gate/src/handler.rs:1597
    else within limits
        G->>G: body read under the budget, then the permit lock: standing of both ends,<br/>quota, pause, free space, rate limits<br/>stratum-gate/src/handler.rs:1620-1633
        alt writes paused
            G-->>W: 503 writes_paused with Retry-After — stratum-gate/src/handler.rs:573
        else volume low on space
            G-->>W: 507 insufficient_storage — stratum-gate/src/handler.rs:577-580
        else rate limited
            G-->>W: 429 with Retry-After
        else permitted
            G->>R: reserve the event id, last — stratum-gate/src/handler.rs:1635-1649
            R-->>G: ok
            G->>SRV: Authorization and request forwarded once
            SRV-->>G: answer
            G->>G: only allow-listed fields relayed, three set by the gate<br/>stratum-gate/src/handler.rs:1723, :1780
            G-->>W: answer
        end
    end
    Note over W,SRV: INVARIANT — on the pod route the gate does not compare the payload tag with the body<br/>(claimed_payload is read only on tenant and steward routes, ES-04.8). A signed PUT carries its<br/>digest to the pod server, which this repository does not hold. Compare ES-08.2, where the<br/>adapter refused to send unsigned and the pod server alone judged the write.
```

## ES-08.16 Pod server lifecycle under Stratum
```mermaid
stateDiagram-v2
    [*] --> WAITING : stratum-pod-launch starts, stratum-pod-launch/src/lib.rs:209
    WAITING --> WAITING : a control file is absent or empty, polled again
    WAITING --> EXEC : canonical-origin and admin-key both read, key is 64 hex in a file closed to group and other, stratum-pod-launch/src/lib.rs:20, written once by the controller, control.rs:74-80
    WAITING --> REFUSED : a control file is not a regular file or cannot be read
    WAITING --> TIMED_OUT : the wait runs out when a limit is set
    EXEC --> SERVING : execve into the server, eight variables built from nothing and no arguments, so closed registration is a property of the start, stratum-pod-launch/src/lib.rs:194
    SERVING --> DEGRADED : NodeInfo reports a version other than the pin, pod.rs:25
    DEGRADED --> SERVING : the pinned version is back
    SERVING --> [*] : container stops, supervision is the container runtime and not a supervisord tree, docs/diagrams/agentbox-to-stratum.md:12
    REFUSED --> [*]
    TIMED_OUT --> [*]
```

## ES-08.17 Pod provisioning for a member under Stratum
```mermaid
sequenceDiagram
    autonumber
    participant RC as reconciler<br/>reconcile.rs:71
    participant PC as PodClient<br/>pod.rs:124
    participant SRV as pod server
    participant ST as member store<br/>membership.rs:977

    RC->>RC: a reserved member and node.canonical_origin set, else nothing is provisioned<br/>reconcile.rs:155
    RC->>PC: provision_one(origin, member) reconcile.rs:209, expected URL pod_url pod.rs:100
    PC->>SRV: POST /_admin/provision/pk once, header x-pod-admin-key, no retry, no redirect<br/>pod.rs:125-132
    alt status other than 200 or unreachable
        SRV-->>PC: error
        PC-->>RC: PodError Unreachable or Status
        RC->>ST: record_provision_failure membership.rs:1018
        RC-->>RC: retried later with a doubling delay, reconcile.rs:14-15, :87
    else 200
        SRV-->>PC: podUrl
        alt podUrl differs from the promised URL
            PC-->>RC: PodError WrongUrl — pod.rs:139-141
            RC->>ST: record_provision_failure
        else equal
            PC-->>RC: Ok
            RC->>ST: mark_provisioned membership.rs:977
            ST-->>RC: Provisioned, the directory is republished
        end
    end
    Note over RC,SRV: Compare ES-08.5 — the embedded VisionClaw path creates the pod on first init request and answers 200<br/>whether or not it was created. Here creation is a reconciled state with an operation id,<br/>and a pod at the wrong URL is a recorded failure, not an accepted answer.
```

## ES-08.18 Pod ledger and chain view — no successor in Stratum
```mermaid
flowchart TB
    OLD["ES-08.12: proposals to make the pod ledger a chain view and to retire the hand-rolled<br/>transaction code, held in solid-pod-rs ADR-2008 and forum ADR-2012"]
    FST["forum ADR-2012 still proposed, implementation partial, activation inactive<br/>ADR-2012-d1-ledger-becomes-a-chain-view.md:5-7"]
    FPAY["forum pod worker still serves HTTP 402 payments from its own D1 ledger<br/>nostr-bbs-pod-worker/src/lib.rs:6"]
    SET["settlement decisions: the private sidestr-estate repository<br/>docs/diagrams/agentbox-to-stratum.md:39"]
    PAY["HTTP payment provider: dreamlab-stratum providers/payment<br/>docs/diagrams/agentbox-to-stratum.md:25"]
    GAP["GAP: a Stratum pod has no ledger and no payment route to demote or to derive a view over"]
    OLD --> FST
    OLD --> FPAY
    OLD -.-> SET
    OLD -.-> PAY
    SET --> GAP
    PAY --> GAP
```

**Open:** nothing in Stratum succeeds the agentbox sovereign-settlement design or the pod ledger; the settlement subject moved to `sidestr-estate` (`docs/diagrams/agentbox-to-stratum.md:39`) and the forum's ledger demotion remains proposed (`../nostr-rust-forum/docs/adr/ADR-2012-d1-ledger-becomes-a-chain-view.md:5-7`).

## ES-08.19 Forge and mirror in a Stratum pod — not compiled in
```mermaid
flowchart TB
    DOCK["Stratum builds solid-pod-rs-server from its crates.io archive with the archive lock file<br/>and no feature flag, Dockerfile pod stage (extensionless, cited without a line)"]
    NOFORGE["so neither forge-full nor the mirror is in a Stratum pod<br/>docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:49-56"]
    ENVL["the launcher builds the environment from eight names only, so a FORGE or mirror variable<br/>cannot reach the server<br/>stratum-pod-launch/src/server_env.rs:14"]
    REC["ADR-2019 now records activation inactive and parks the decision on an owner ruling<br/>docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:7, :13"]
    OLD["ES-08.13: agentbox compiled the forge in and left the mirror inert until a follow list was named"]
    OLD -.-> NOFORGE
    DOCK --> NOFORGE
    ENVL --> NOFORGE
    NOFORGE --> REC
```

**Open:** whether Stratum pods should run the forge and mirror is the owner's decision and is unmade (`docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md:13`); the pod server's default features are not checked here because solid-pod-rs is not on disk.
