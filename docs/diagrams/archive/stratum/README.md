# Stratum diagrams

> **Frozen on 20 December 2026.** Stratum now maintains its own, newer diagram corpus in its repository at [`docs/diagrams/`](https://github.com/DreamLab-AI/stratum/tree/main/docs/diagrams). The topics below record Stratum at their stamped commits (`v0.1.0-alpha.20` and `7b9c652`); they are no longer maintained or re-stamped, and each topic's `frozen:` frontmatter line names its current equivalent there.

Stratum runs member-owned Solid pods, approved applications and interactive workspaces on an operator-run node. The [Stratum repository](https://github.com/DreamLab-AI/stratum) holds the implementation and release instructions. Every topic here cites `path:line` in that repository at the revision named in its own frontmatter, and the generator checks each citation against that revision.

## Current topics, verified for the alpha.20 release

These topics were written or re-verified against the `v0.1.0-alpha.20` release of Stratum (commit `9e4b109`). Each carries the stamp `verified_commit` in its frontmatter; `VERIFICATION.md` in the parent directory counts the citations resolved at each stamp.

### Workspaces, memory and models

- [Interactive workspace attachment and the default tmux session](08-interactive-workspaces.md) (FLOW-08)
- [Workspace wiring to host services](10-workspace-sidecars.md) (DEP-03)
- [The MCP hub, stdio servers behind Unix sockets and the governed shared-memory route](11-mcp-hub.md) (NODE-10)
- [Skill store and workspace profile projector](12-skills-and-profile-projector.md) (NODE-11)
- [Declared workspace tabs and the floor's decline recorder](13-sessions-floor-recorder.md) (NODE-12)
- [The per-member memory server](14-member-memory-server.md) (NODE-13)
- [The egress proxy, allowlisted HTTPS tunnels for workspaces and approved leases](15-egress-proxy.md) (NODE-14)
- [The model gateway, per-member sockets, consented routes and metered budgets](16-model-gateway.md) (NODE-15)
- [Project mounts, host directories bound into one member's workspace](21-project-mounts.md) (FLOW-14)
- [The RVF export sidecar](23-rvf-export-sidecar.md) (NODE-16)

### Federation, jobs and the forum tier

- [LAN federation delivery and hardware telemetry](09-lan-federation.md) (FLOW-09)
- [Memory grants, reading a member's memory from a federated node](18-memory-grants.md) (FLOW-11)
- [Scheduled jobs, calendar schedules, time zones and the one-job-at-a-time rule](19-scheduled-jobs.md) (FLOW-12)
- [Job secrets released per lease and approved egress for scheduled jobs](20-job-secrets-and-egress.md) (FLOW-13)
- [The forum tier and web surface, browser origins, steward invitations and the profile card](17-forum-tier-web-surface.md) (FLOW-10)

### Operator tools and deployment

- [Several nodes on one host, guided setup, and a restored node started in isolation](22-instance-guided-setup-restore.md) (DEP-04)
- [The Step 3b-2 deployment, the proxy service, the tenant project and the host installer](deploy-02-step3b2-deployment.md) (DEP-02)

### Re-verified node components and flows

- [stratum-pod-launch, the pod server's entrypoint](node-05-pod-launch.md) (NODE-05)
- [The stratum-runner and the fake container engine](node-06-runner.md) (NODE-06)
- [The stratum-pod-proxy, one socket per lease](node-07-pod-proxy.md) (NODE-07)
- [The job library and the report and probe applications](node-08-sdk-report.md) (NODE-08)
- [The bootstrap claim end to end](flows-01-bootstrap-claim.md) (FLOW-01)
- [Step 3b-2 end to end, from an approved application to a stopped job](flows-07-step3b2-system.md) (FLOW-07)

NODE-06, NODE-07, FLOW-01 and FLOW-07 keep some panels frozen at their earlier revision under a `Superseded` banner; the banner names the successor panel and the revision the frozen panel was read at.

## Not re-verified at alpha.20

These topics keep the stamp they were last verified at and were not re-read at the alpha.20 release. Many of their cited sources changed afterwards (the controller, the store, the signer, the gate and the client have all grown), so treat them as records of those revisions: line numbers and some behaviour will have moved. The `VERIFICATION.md` count still shows them as verified, because it counts citations at each topic's own stamp.

| Topic | Stamp | What is known to have moved |
|---|---|---|
| [stratum-node-core](published-01-node-core.md) (PUB-01) | `7b9c652` | Error codes, wire types and the claim body have grown. |
| [stratum-node-config](published-02-node-config.md) (PUB-02) | `7b9c652` | New policy tables (limits, membership, egress, schedule zones). |
| [The stratum operator client](published-03-node-cli.md) (PUB-03) | `7b9c652` | New commands: `guide`, `memory`, `app resume`, `profile init`, `stratum-instance`. |
| [The store](node-01-store.md) (NODE-01) | `7b9c652` | New tables for grants, secrets, egress, schedules and invitations. |
| [The signer](node-02-signer.md) (NODE-02) | `7b9c652` | Secret custody, federation wraps and the application socket have grown. |
| [The stratumd controller](node-03-controller.md) (NODE-03) | `7b9c652` | Boot sequence, routes and the work engine have grown. |
| [The stratum-gate request filter](node-04-gate.md) (NODE-04) | `7b9c652` | Browser origins, steward routes and the card route are not drawn here (see FLOW-10). |
| [The controller's work engine](node-09-work-engine.md) (NODE-09) | `7b9c652` | Schedules, secrets and egress are not drawn here (see FLOW-12 and FLOW-13). |
| [Backup and restore end to end](flows-02-backup-restore.md) (FLOW-02) | `7b9c652` | Resume, secrets marked `missing` and isolated start are not drawn (see DEP-04). |
| [Step 2 end to end](flows-03-step2-system.md) (FLOW-03) | `7b9c652` | Older than the Step 3 changes. |
| [Member lifecycle end to end](flows-04-member-lifecycle.md) (FLOW-04) | `7b9c652` | Workspace slots and sessions were added after it. |
| [Key custody behind the signer](flows-05-key-custody.md) (FLOW-05) | `7b9c652` | Secret and federation custody were added after it. |
| [The Step 3 system as built](flows-06-step3-system.md) (FLOW-06) | `7b9c652` | Older than Step 3b-3 and Step 4. |
| [The Step 3b-1 container images and compose project](deploy-01-container-deployment.md) (DEP-01) | `7b9c652` | Superseded in part by DEP-02 and DEP-04. |

## Reading order

New to the node: FLOW-06, then DEP-02, then FLOW-08. Operating one: DEP-04, FLOW-12 and FLOW-13. Reviewing trust boundaries: the trust-boundary panel of each topic (NODE-10, NODE-14, NODE-15, FLOW-10, FLOW-11, FLOW-14).

The [decision timeline](DECISIONS-TIMELINE.md) records decisions in the order they were taken; its last section covers Steps 4b to 4f, the forum tier and the operator tools. The generated [register](REGISTER.md) collects every tension, debt, drift, open question and invariant the topics record. The [estate coverage index](../COVERAGE.md) lists the panels and their declared source paths.
