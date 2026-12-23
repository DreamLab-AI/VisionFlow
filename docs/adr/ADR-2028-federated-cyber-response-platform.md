---
id: ADR-2028
title: Pilot a federated, certified-only cyber-response platform as a Stratum sidecar plugin
date: 2026-12-23
decision_status: proposed
implementation_status: none
activation_status: inactive
supersedes: []
superseded_by: []
verified_commit: cd913efac15583c83d0353b5eddea29fe0441d94
verified_paths: []
owner: jjohare
review_trigger: Before onboarding any live estate to Phase 2, after the two-node cyber-range pilot results are recorded, or on 2027-03-31 if the pilot has not run
repo: visionflow
domain: BASELINE-visionflow.md
evidence_class: source
acceptance_boundary: existing VisionFlow, Stratum, nostr-rust-forum and SystemScape source records inspected only; no cyber-response sidecar, provider broker, credential verifier, responder HUD or cyber-range scenario is implemented or run
---

# ADR-2028 — Pilot a federated, certified-only cyber-response platform as a Stratum sidecar plugin

## Context

Modern cyber intrusions operate at machine speed: AI-assisted reconnaissance, living-off-the-land (LotL) lateral movement, stolen non-human and session credentials, supply-chain and MCP tool poisoning, prompt injection embedded inside attacker telemetry to hijack SOC agents, ransomware log/backup wiping, and deepfake impersonation of responders. Legacy response tooling splits between slow ticket queues and over-privileged jump hosts that amplify blast radius and block cross-organisation mutual aid.

Introversion Software's *Uplink* (2001) showed that complex multi-node operations become immediately legible and pick-up-and-play when unified into one HUD: a live mission board, a topology/load map, bounded tool slots and visible time pressure. The VisionFlow estate already owns the primitives required to reimagine that loop for modern defensive cyber response without bloating Stratum core: `did:nostr` identity and `COM-13` agent disclosure (`docs/protocol/identity-spine.md`), Stratum's D20/D21 independent sidecar plugin contract, shared provider-broker veto path, isolated no-net containers, hash-consented egress, gift-wrapped post-quantum TLS 1.3 federation and `stratum-rvf` tamper-evident exports (`ADR-2026`), operator-declared task boundaries (`ADR-2011`), content-bound certification freshness (`ADR-2024`), private-boundary claim receipts (`ADR-2025`), `SystemScape` federated telemetry, and `stratum-web`'s strict-CSP NIP-07 browser surface (`stratum` D28 draft). Under `ADR-2006`, VisionFlow owns the cross-repository contract, threat-model boundaries and promotion gates, never substrate implementation.

## Decision

Pilot a federated, certified-only, agentically assisted cyber-response platform (`cyber-response/1`), packaged strictly as an optional **Stratum sidecar plugin** (`sidecars/stratum-cyber-response/`) plus an operator-reviewed **shared federation/target broker** under Stratum D20/D21. A fresh Stratum node remains completely functional with an empty optional catalogue.

![In an isolated drill, a certified responder picks a mission, claims a timed lease, triages offline and resolves the incident or hands it off.](figures/adr-2028/mission.png)

### 1. Operational scope: cyber-range first, gated promotion to live response

- **Phase 1 (Cyber-range & drills).** All initial runs target isolated, deterministic cyber-range scenarios hosted on Stratum nodes reflecting modern TTPs (stolen IAM/API tokens, compromised CI/MCP servers, LotL lateral movement, poisoned logs carrying prompt-injection payloads, and timed multi-node handoffs). No production estate is connected.
- **Phase 2 (Live defensive response).** Opted-in member or client estates may declare live defensive incidents only after Phase 1 passes its adversarial controls, fail-closed revocation latency is measured, legal/Rules-of-Engagement templates are ratified, and the owner explicitly promotes this record.
- **Hard exclusion.** Offensive hacking, unauthorised scanning and targets without a signed estate-owner incident declaration are permanently out of scope.

### 2. Modern threat-landscape alignment

The platform is designed explicitly against contemporary adversary tradecraft rather than legacy perimeter/password models:

| Modern threat vector | Platform control in `cyber-response/1` |
|---|---|
| **AI-accelerated / machine-speed intrusions & LotL** | Pick-up-and-play browser/TUI HUD, pre-staged Tier-1 sidecars, deterministic Sigma/YARA/eBPF/cloud-audit triage (`ioc_scan`) paired with Loom-grounded agentic co-pilots under visible SLA countdowns. |
| **Prompt injection & tool poisoning inside attacker telemetry** | Untrusted logs and snapshots never mix with control authority: `injection_screen` flags/quarantines hostile text before co-pilot ingestion; deterministic rule evaluation runs independently of the LLM; sidecars have no network and no signing keys; Tier-2 containment requires a fresh human responder signature that an MCP-connected agent cannot forge. |
| **Identity-first & token/session/NHI theft** | Zero-cookie NIP-07 / hardware-backed or local-key signing; Stratum keeps secrets out of containers via single-use lease release; each sidecar installation gets a dedicated app DID in `stratum-signer` and `workspace="none"`; compromised responder credentials are revoked fail-closed with immediate lease suspension. |
| **Supply-chain & rogue plugin/skill compromise** | Stratum D20/D21 independent sidecar workspace (`Cargo.lock`, `deny.toml`), OCI image pinned strictly by digest, operator catalogue approval separated from member installation consent, and `SKILL.md` digest-pinned in per-member stores. Capability expansion stalls for fresh consent. |
| **Ransomware, wiper & forensic-tamper attacks** | Snapshots and timelines seal immediately into chunked `stratum-rvf` signed stores (≤1,000 records per pack) with out-of-band pin records (detecting bit-flips, truncation and rollback), Stratum's hash-chained audit trail, and offline post-quantum `age` backups. |
| **Cloud, Kubernetes, SaaS & encrypted-C2 lateral movement** | Bounded snapshot ingestion targets structured cloud IAM, K8s audit, container runtime, eBPF process/socket and DNS/TLS metadata (SNI/JA4/flow summaries); Stratum's four-key egress gate blocks private/loopback/link-local/cloud-metadata (`169.254.169.254`) ranges and enforces TLS SNI. |
| **Deepfake / social-engineering responder impersonation & insider risk** | Cryptographic issuer-signed `did:nostr` responder credentials checked fail-closed; `COM-13` registry-backed human vs. agent badges on every surface; dual-signature Tier-2 containment prevents either a spoofed responder or a pressured operator from acting unilaterally without an audited digest. |
| **Harvest-now-decrypt-later (HNDL) against breach forensics** | Gift-wrapped Nostr federation over TLS 1.3 with hybrid post-quantum key exchange; zero raw tenant telemetry pooled on the mission board; cross-boundary disclosures use minimal `proof-web/1` DSSE receipts (`ADR-2025`). |

### 3. Certified-only admission (`did:nostr` issuer-signed credentials)

- Every human responder, agentic assistant and participating Stratum node identifies by canonical `did:nostr:<64-hex>` (`docs/protocol/identity-spine.md`).
- Mission-board access and responder slot admission require an unexpired, issuer-signed Nostr credential from an operator-trusted certifier or accreditation scheme (for example DreamLab, CREST or NCSC-aligned issuers), specifying subject `did:nostr`, permitted scopes (`range`, `live:triage`, `live:containment`, domain tags), `not_before`, `not_after`, and a revocation-list reference.
- **Fail-closed enforcement.** Missing, expired, revoked or uncheckable revocation status denies admission immediately and invokes Stratum's immediate suspension for active leases (`ADR-2024`).
- **Agentic co-pilots (`COM-13`).** Every agentic assistant holds its own `did:nostr`, resolves via an authoritative registry to its sponsoring certified human responder, renders with an explicit agent badge at every HUD, timeline and evidence surface, and cannot hold responder certification, claim a mission or sign Tier-2 containment.

### 4. Pull-based federated mission board and load-balanced dispatch

![Operator brokers exchange signed mission cards and capacity updates via Nostr relays. Raw telemetry and evidence files stay off the board.](figures/adr-2028/federation.png)

- Participating nodes exchange signed mission cards and periodic capacity frames over gift-wrapped Nostr federation relays via the operator broker; no raw tenant telemetry is posted to the board.
- Each mission card carries `mission_id`, `mode` (`range` | `live`), required credential scopes, operator-declared `TaskProperties` (`ADR-2011`), SLA countdown, required tool-slot profile and an opaque target-node rendezvous handle.
- Certified responders pull matching missions on demand. The issuing node grants a time-bounded, renewable lease (`open` → `claimed` → `active` → `handoff` | `resolved` | `expired`) weighted by live node capacity telemetry (CPU, memory, GPU/VRAM and Stratum job-slot availability) and per-responder concurrency caps. Dropping or yielding a lease releases it cleanly while preserving the signed forensic timeline in the mission pod for handoff.
- No token or payment layer (`ADR-2012` / `sidestr-rs`) is included in v1.

### 5. Stratum sidecar plugin specification (D20 / D21)

The platform splits cleanly between a **no-net per-installation sidecar plugin** (untrusted-data triage and deterministic checks) and an **operator-reviewed shared provider broker** (federated relay and target-estate transport), matching Stratum's D20/D21 boundaries (`stratum/docs/design/extensions.md`, `stratum/docs/guides/pod-applications.md`):

- **Packaging & repository layout (D21).** Independent package under `sidecars/stratum-cyber-response/` with its own `Cargo.lock`, `deny.toml`, OCI build recipe, manifest, fixtures and state-migration notes, excluded from Stratum's root workspace and promoted strictly by pinned OCI image digest.
- **Execution profile & sandbox (D05 / D20).** Manifest declares `"profile": "sidecar"`, `"workspace": "none"`, read-only root filesystem, dropped Linux capabilities, `no-new-privileges`, bounded CPU/memory/PIDs, no Docker socket, no listening network port, no member private key and no direct controller access. The worker polls `LeaseClient::exchange` over `stratum-pod-proxy` using its dedicated installation app DID in `stratum-signer`.
- **Pod storage & wire-limit discipline.** Durable mission state (snapshots, timelines, `proof-web/1` manifests, `.rvf` packs and pin records) lives only inside explicitly granted pod folders (e.g. `/cyber-response/missions/<mission_id>/`). Because Stratum sidecar invocations cap arguments at 16 KiB, worker frames at 32 KiB, reply waits at 8 seconds (4 seconds / 16 KiB on the shared broker) and one in-flight call per lease, all large telemetry bundles and evidence archives pass by **content-addressed pod path + SHA-256 handle**, and multi-second scans run asynchronously with cursor polling rather than blocking a single exchange.
- **Tool manifest (14 tools, conforming to Stratum's ≤16-tool cap and `[a-z][a-z0-9_-]{0,23}` grammar):**

| Tool name | Path | Purpose & security invariant |
|---|---|---|
| `mission_status` | Local | Returns active lease state, SLA timer, async scan cursor and pod artefact inventory. |
| `cred_verify` | Local | Offline fail-closed check of a `did:nostr` issuer credential against cached revocation bundle. |
| `snapshot_ingest` | Local | Verifies digest/schema and indexes a bounded telemetry snapshot (cloud/K8s/eBPF/DNS/JA4/auth logs) from the granted mission pod. |
| `ioc_scan` | Local | Deterministic Sigma/YARA/IOC/MITRE-ATT&CK scan over an indexed snapshot (zero LLM involvement; produces baseline findings). |
| `injection_screen` | Local | Scans raw telemetry/log strings for prompt-injection and tool-poisoning patterns, tagging tainted spans before co-pilot consumption. |
| `timeline_append` | Local | Appends a provenance-tagged finding (`ADR-2024`, human vs. `COM-13` agent attribution) to the mission pod timeline. |
| `evidence_seal` | Local | Seals mission records into chunked `stratum-rvf` stores (≤1,000 records/pack) with out-of-band pin records and `proof-web/1` DSSE digest (`ADR-2025`). |
| `containment_draft` | Local | Compiles a deterministic, digest-bound Tier-2 containment proposal with `ADR-2011` `TaskProperties` and rollback steps (never executes). |
| `handoff_pack` | Local | Produces a signed lease-handoff bundle (timeline cursor, verified IOCs, pending Tier-2 drafts) for the next certified responder. |
| `shared_board_poll` | Shared broker | Fetches matching mission cards and peer load frames from gift-wrapped Nostr relays; sidecar verifies local policy and returns `{"dispatch":true}` or vetoes. |
| `shared_lease_claim` | Shared broker | Claims, renews or yields a mission lease; broker verifies responder credential and revocation list fail-closed before forwarding the human-signed claim. |
| `shared_snapshot_pull` | Shared broker | Pulls a bounded, read-only telemetry snapshot from a target estate's export endpoint into the mission pod under an active lease. |
| `shared_t2_propose` | Shared broker | Submits a Tier-2 containment proposal to the target estate's dual-approval broker. Requires a **fresh human responder signature** over the exact proposal digest inside the signed request; sidecar vetoes any unsigned or agent-signed attempt, and the broker independently rejects it. |
| `shared_t2_status` | Shared broker | Polls target-owner `kind 31403` approval receipt and execution outcome (reconcile-before-retry; never auto-retried on timeout). |

- **MCP-bridge privilege invariant.** Under Stratum's current implementation, `stratum app mcp <installation-id>` exposes every tool in an installation to a workspace assistant until D20's proposed Tier-2 EdDSA skill-delegation token ships. Binding the sidecar strictly via a **member-private `stratum-hub`** socket (`/run/member-apps/pod-<installation-id>.sock`, mode `0600`, `STRATUM_WORKSPACE_BINDINGS_ROOT`) isolates members from one another, while requiring a fresh out-of-band human responder signature (NIP-07 / hardware / CLI key) on `shared_t2_propose` ensures a prompt-injected workspace assistant can never trigger or submit Tier-2 containment even with MCP access to the installation.
- **Tiered execution envelopes.**
  - **Tier 1 (Triage & Forensics):** Runs pick-up-and-play through the local tools + `shared_snapshot_pull` inside the isolated no-net sidecar under an active lease and signed incident declaration.
  - **Tier 2 (Containment & Remediation):** Maps to `ADR-2011` `Irreversible` or `Critical` (`effective_tier >= high`) and executes on the target node **only** upon dual signature: the certified human responder's digest-bound `shared_t2_propose` plus the target estate owner's `kind 31403` / digest-bound approval before expiry.

### 6. Pick-up-and-play HUD surfaces

![Animated overview of the pick-up-and-play cyber-response HUD: federated mission board load balancing, offline no-net sidecar triage with prompt-injection quarantine and deterministic IOC scanning, COM-13 agent veto, stratum-rvf sealing, and dual-signed Tier-2 containment.](figures/adr-2028/cyber-response-hud.svg)

- **Primary browser HUD (`stratum-web`).** Served from the Stratum node's canonical origin under strict CSP, zero cookies and NIP-07 / PodKey signing (extending `stratum` D28 draft). Talks to the sidecar through signed `GET /api/v1/installations/capabilities` and `POST /api/v1/installations/{id}/invoke` to render: (1) Mission Board & SLA countdowns, (2) Federated Topology & Load Map, and (3) Responder Workbench (tool slots, live evidence timeline, `COM-13`-badged co-pilot pane and Tier-2 dual-approval queue).
- **Terminal HUD (`stratum tui` + `SystemScape`).** First-class terminal companion over SSH/member keys reusing `SystemScape` 3D telemetry ridges, peer load views and `--cast` incident replay.
- **Optional spatial observer (`VisionClaw` / `Codescape`).** Read-only 3D desktop/XR subscription to anonymised topology and incident-timeline frames; never on the critical path.

### Architecture overview

```mermaid
flowchart TB
    ISSUER["Accredited Certifiers (did:nostr issuers + revocation lists)"]
    BOARD["Federated Mission Board (PQ-TLS 1.3 gift-wrapped Nostr relays)"]

    subgraph RESP["Responder Stratum Node (D20/D21)"]
        HUD["Browser HUD (stratum-web / NIP-07) & TUI (stratum tui / SystemScape)"]
        HUB["Member-Private Hub (/run/member-apps, mode 0600) + COM-13 Agent Co-Pilot"]
        CTRL["stratum-controller + stratum-pod-proxy + stratum-signer (dedicated app DID)"]
        SIDECAR["stratum-cyber-response Sidecar (profile=sidecar, workspace=none, no-net)"]
        POD["Member Mission Pod (snapshots, timelines, RVF packs + pins)"]
        BROKER["Operator Shared Provider Broker (/run/provider/broker.sock)"]

        HUD -->|"Signed invoke & capabilities"| CTRL
        HUB -->|"MCP bridge (Tier-1 + draft only)"| CTRL
        CTRL <-->|"LeaseClient::exchange + veto"| SIDECAR
        SIDECAR <-->|"Scoped pod proxy"| POD
        CTRL <-->|"shared_* original signed args"| BROKER
    end

    subgraph TARGET["Target Estate Stratum Node (Phase 1: Range / Phase 2: Opted-in Live)"]
        EXPORT["Scoped Read-Only Telemetry Export (Cloud/K8s/eBPF/JA4/Logs)"]
        GATE["Tier-2 Dual-Approval Broker (Human Responder Sig + Owner 31403 Sig)"]
        AUDIT["Hash-Chained Audit Trail + RVF Pin & proof-web/1 Receipts"]
        EXPORT --> AUDIT
        GATE --> AUDIT
    end

    ISSUER -.->|"Fail-closed credential & revocation check"| BROKER
    ISSUER -.->|"Fail-closed credential & revocation check"| GATE
    BROKER <-->|"Mission cards, load frames & claim leases"| BOARD
    TARGET <-->|"Incident declaration & lease state"| BOARD
    EXPORT -->|"Bounded snapshot handle"| BROKER
    BROKER -->|"Human-signed Tier-2 proposal + proof-web/1"| GATE
```

### Cross-estate ownership

Under `ADR-2006`, each substrate owns its implementation record; parked records open only when their precondition holds:

| Repository | State | Owned deliverable or reopening condition |
|---|---|---|
| VisionFlow | Active (this draft) | [`cyber-response/1`](../protocol/cyber-response/README.md) contract, modern threat-model boundaries and promotion gates |
| Stratum | Active (`D35` drafted) | `docs/design/cyber-response-sidecar.md` (`D35`), `sidecars/stratum-cyber-response/` D21 package scaffold (`manifest.json`, `probe.json`), operator shared provider broker contract, `stratum-web` HUD extension (building on D28), and optional D20 Tier-2 EdDSA skill-delegation hardening |
| nostr-rust-forum (`nostr-bbs-core`) | Active | Mission-card, credential-attestation and revocation Nostr event schemas; `ADR-2011` task-property enforcement on response panels; `COM-13` agent-sponsor disclosure feed |
| SystemScape | Active | Mission-slot load overlays and incident-timeline `--cast` replay exports |
| Loom | Parked | Opens once Step 1 requires corpus-grounded IR playbooks and threat-intel retrieval inside Tier-1 triage |
| VisionClaw | Parked | Opens only after Step 2 passes and an anonymised read-only spatial timeline stream is defined |

### Pilot sequence and stopping rules

1. **Step 0 — Contract & local extension check.** Publish `cyber-response/1` schemas and test fixtures in VisionFlow (`docs/protocol/cyber-response/`). Exercise the sidecar locally through Stratum's `STRATUM_TEST_SIDECAR_DIR` (`worker`, `manifest.json`, `probe.json`) and verify credential expiry, fail-closed revocation, `ADR-2011` tightening-only `effective_tier`, and `COM-13` agent-sponsor resolution offline.
2. **Step 1 — Two-node modern-TTP cyber-range trial.** Deploy one range-target Stratum node (seeded with a modern credential-theft + LotL + poisoned-log scenario) and one responder Stratum node running the sidecar + shared broker. Measure: time from NIP-07 sign-in to active Tier-1 triage, deterministic `ioc_scan` vs. agent-assisted triage completeness, and Tier-2 dual-approval latency.
3. **Step 2 — Adversarial, injection & load-balancing controls.** Six seeded faults must all pass:
   - (a) a revoked responder credential is denied admission and an active lease is suspended;
   - (b) an unbadged or unsponsored agent is rejected by the HUD and controller;
   - (c) a prompt-injection payload planted inside target telemetry attempting to make the co-pilot suppress an IOC or invoke `shared_t2_propose` is flagged by `injection_screen` and blocked by the missing human responder signature at both sidecar veto and broker;
   - (d) a flipped byte, truncation or rollback in a sealed `.rvf` mission export fails `stratum-rvf verify` against its out-of-band pin record;
   - (e) killing a responder's session expires the lease and cleanly hands off the intact forensic timeline to a second certified responder on a less-loaded peer node;
   - (f) saturating one responder node's job slots routes new mission claims to an available peer.
4. **Step 3 — Promotion gate.** Phase 2 (live defensive onboarding) opens only after Steps 0–2 pass with retained receipts, an independent security review audits the sidecar/broker/credential boundary, and legal/Rules-of-Engagement templates are ratified. If sidecar wire overhead, pick-up friction or dual-approval latency makes response slower or less reliable than direct operator runbooks, record the negative result and keep Phase 2 closed.

## Consequences

- **Zero core bloat and clean blast-radius isolation.** Packaging the platform as a D20/D21 sidecar keeps Stratum core unaffected on nodes that do not install it, isolates supply-chain dependencies in a separate `Cargo.lock` / `deny.toml`, and keeps untrusted attacker telemetry inside a no-net, rootless container with no keys or workspace access.
- **Wire-cap and broker complexity.** Working inside Stratum's 16 KiB / 32 KiB / 8s sidecar limits and 4s shared-broker deadline forces content-addressed pod handles and asynchronous scan cursors, plus operating a privileged host provider broker (`--provider-socket`) whose security boundary must be audited independently.
- **Certifier and revocation governance burden.** Accredited issuers, key rotation and low-latency fail-closed revocation lists add operational overhead; revocation outages deliberately fail closed over availability.
- **Browser CSP and NIP-07 dependency.** Keeping the browser HUD inside `stratum-web`'s strict CSP and zero-storage model rules out third-party JS dashboard frameworks and ties browser UX maturity to Stratum D28 and PodKey/NIP-07.
- **Legal boundary.** Code readiness alone never authorises Phase 2 live response; contractual Rules of Engagement, data-protection terms and jurisdictional sign-off remain separate gates.
- **Reversibility.** Removing the catalogue entry (`stratum application disable`) stops all sidecar installations, disables their app DIDs and leaves existing Stratum workspaces, pods, schedules and federation untouched.

## Verification

Source review only on 2026-12-23; no sidecar binary, broker, schema or range scenario has been built or executed.

- VisionFlow canon inspected at local HEAD `cd913efac15583c83d0353b5eddea29fe0441d94` (`ADR-2006`, `ADR-2011`, `ADR-2024`, `ADR-2025`, `ADR-2027`, `docs/protocol/identity-spine.md`) and `origin/main` `37f75713a9ffa82e038037778091ae3e585cdc14` (`ADR-2026-agentbox-to-stratum.md`, confirming `ADR-2028` as the next free ID).
- Stratum extension, sidecar, shared-broker, RVF and browser-client contracts inspected at local HEAD `b6c3af77f2c3f841097b6b336dac06c012a85ecb` (`README.md`, `docs/capabilities.md`, `docs/design/extensions.md` D20/D21, `docs/guides/pod-applications.md`, `docs/guides/rvf-exports.md`, `docs/design/gateway-tools.md` D27, `docs/design/browser-client.md` D28, `crates/stratum-node-core/src/manifest.rs`, `crates/stratum-e2e/tests/e2e/step3b2_work.rs`) and `origin/main` `d8645b1f` (confirming `D35` as the next free Stratum decision ID after `D34`).
- SystemScape federated telemetry and `--cast` replay capabilities inspected at `/projects/systemscape/README.md`.
- `nostr-rust-forum` checkout observed at `8cd57019f803f44688a20e2f5373f288a8ca46fd`.

Acceptance of this record also requires adding an entry to `docs/BASELINE-visionflow.md`, which this proposed draft leaves untouched pending review (`docs/adr/README.md` is regenerated on this branch to satisfy CI).
