# Stratum diagrams

Stratum runs member-owned Solid pods, approved applications and interactive workspaces on an operator-run node. The [Stratum repository](https://github.com/DreamLab-AI/stratum) holds the implementation and release instructions.

## Current workspace and federation code

- [Interactive workspace attachment and the default tmux session](08-interactive-workspaces.md)
- [LAN federation delivery and hardware telemetry](09-lan-federation.md)
- [Workspace egress and external memory sidecars](10-workspace-sidecars.md)

## Earlier implementation snapshots

The 21 imported topics cover Steps 1 through 3b-2. Every topic had changes to at least one cited source or governing document when compared with Stratum commit `1896c39`. They retain their original revision stamps and panel IDs. Treat the older runner, controller, signer, CLI and deployment descriptions as records of those revisions. The current topics above cover the new workspace and federation paths.

### Published crates and CLI

- [stratum-node-core, identity, signed requests and the claim body](published-01-node-core.md)
- [stratum-node-config, the schema, preview and public hash](published-02-node-config.md)
- [The stratum operator client](published-03-node-cli.md)

### Node components

- [The store, one SQLite file holding every durable fact](node-01-store.md)
- [The signer, custody of every node-held key](node-02-signer.md)
- [The stratumd controller](node-03-controller.md)
- [The stratum-gate request filter](node-04-gate.md)
- [stratum-pod-launch, the pod server's entrypoint](node-05-pod-launch.md)
- [The stratum-runner and the fake container engine](node-06-runner.md)
- [The stratum-pod-proxy, one socket per lease](node-07-pod-proxy.md)
- [The job library and the report and probe applications](node-08-sdk-report.md)
- [The controller's work engine, proxy view and enforcement](node-09-work-engine.md)

### Operational flows

- [The bootstrap claim end to end](flows-01-bootstrap-claim.md)
- [Backup and restore end to end](flows-02-backup-restore.md)
- [Step 2 end to end, admission, quiesced backup, offline restore, deployment](flows-03-step2-system.md)
- [Member lifecycle end to end, suspension, enforcement, archive, removal, purge, re-admission](flows-04-member-lifecycle.md)
- [Key custody behind the signer end to end](flows-05-key-custody.md)
- [The Step 3 system as built, processes, sockets, keys, the directory and two requests across it](flows-06-step3-system.md)
- [Step 3b-2 end to end, from an approved application to a stopped job](flows-07-step3b2-system.md)

### Deployment

- [The Step 3b-1 container images and compose project](deploy-01-container-deployment.md)
- [The Step 3b-2 deployment, the proxy service, the tenant project and the host installer](deploy-02-step3b2-deployment.md)

The [decision timeline](DECISIONS-TIMELINE.md) and [historical register](REGISTER.md) preserve the original pack’s review context. The [estate coverage index](../COVERAGE.md) lists the panels and their declared source paths.
