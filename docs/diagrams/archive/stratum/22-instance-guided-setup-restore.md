---
id: DEP-04
title: Several nodes on one host, guided setup, and a restored node started in isolation
area: stratum
governing: [../stratum/docs/expectations/forum-tier-instance.md, ../stratum/docs/expectations/guided-setup.md, ../stratum/docs/expectations/step-3b.md, ../stratum/docs/design/ADR.md, ../stratum/deploy/README.md]
adrs: [D01, D08]
sources:
  - ../stratum/deploy/host/stratum-instance
  - ../stratum/deploy/README.md
  - ../stratum/deploy/compose.yml
  - ../stratum/deploy/tenant-compose.yml
  - ../stratum/deploy/host/README.md
  - ../stratum/crates/stratum-node-cli/src/guide.rs
  - ../stratum/crates/stratum-node-cli/src/private_file.rs
  - ../stratum/crates/stratum-node-cli/src/exit.rs
  - ../stratum/crates/stratum-node-cli/src/app.rs
  - ../stratum/crates/stratum-controller/src/restore.rs
  - ../stratum/crates/stratum-controller/src/boot.rs
  - ../stratum/crates/stratum-controller/src/federation.rs
  - ../stratum/crates/stratum-controller/src/memory/answer.rs
  - ../stratum/crates/stratum-controller/src/signer_client.rs
  - ../stratum/crates/stratum-controller/src/api/admin.rs
  - ../stratum/crates/stratum-controller/src/api/public.rs
  - ../stratum/crates/stratum-controller/src/api/installations.rs
  - ../stratum/crates/stratum-store/src/secret.rs
  - ../stratum/crates/stratum-store/src/installation.rs
  - ../stratum/crates/stratum-store/src/app_key.rs
  - ../stratum/crates/stratum-signer/src/export.rs
  - ../stratum/docs/guided-setup.md
  - ../stratum/docs/quick-start.md
  - ../stratum/docs/expectations/forum-tier-instance.md
  - ../stratum/docs/expectations/guided-setup.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/expectations/step-4f.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/evidence/guided-setup/host-run.md
  - ../stratum/docs/evidence/step-5/alpha19-restore-host-run.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/operations/06-host-scripts-instances-and-the-gpu-host.md` (OP-06), `docs/diagrams/operations/04-guided-deployment.md` (OP-04) and `docs/diagrams/node/07-backup-restore-purge-and-archive.md` (ND-07)."
---

## For developers

Three operator-side changes arrived after the first deployment topics (DEP-01, DEP-02) and the backup topic (FLOW-02) were drawn. They are separate mechanisms with one thing in common: each puts a checked, narrow step between an operator's intention and the node.

**Several nodes on one host.** `deploy/host/stratum-instance` is a bash wrapper that runs one node's two Compose projects and its host preparation from one instance file per node, `/etc/stratum/instances/<instance>.env` (`deploy/host/stratum-instance:2-4`). It reads every file, refuses any pair that shares a port, project, directory, public origin or tenant user (`deploy/host/stratum-instance:339-376`), and only then runs Compose as the node's or tenant's own user with an empty environment (`deploy/host/stratum-instance:439-454`). The contract is `docs/expectations/forum-tier-instance.md:15-22`.

**Guided setup.** `stratum guide describe`, `check` and `apply` let a model in the operator's own harness propose values, while checking and applying stay in the client (`docs/guided-setup.md:3`). A proposal is untrusted input, restricted to an allow-list of guided fields (`crates/stratum-node-cli/src/guide.rs:54-77`). `check` has the node dry-run it and writes a plan bound to the configuration it was checked against. `apply` takes only a plan, and an unattended apply needs the plan's SHA-256 (`crates/stratum-node-cli/src/guide.rs:455-461`). The node's own endpoints are unchanged (`docs/expectations/guided-setup.md:13`).

**Restore at alpha.19 and alpha.20.** A restore installs every undestroyed application key disabled with reason `restore`, expires every lease and appends `node.restored` (`crates/stratum-controller/src/restore.rs:1166-1195`). The member resumes their own installations with `stratum app resume` (`crates/stratum-controller/src/api/installations.rs:1425-1456`). A restored node that runs reconciles recorded secrets against the signer and marks lost ones `missing`, for live installations only (`crates/stratum-store/src/secret.rs:453-462`). The host run started a restored node in a scratch project with no route out, because it carries the live node's identity (`docs/evidence/step-5/alpha19-restore-host-run.md:125`).

Read this topic to learn: the layout of an instance and what `check` refuses; what one wrapper command does; the guided-setup sequence with its dry run and digest rule; what `apply` refuses and with which exit code; the restore sequence that keeps a second copy of an identity isolated; the states of a restored key and of a recorded secret; and who holds what. Not covered: the backup route and the restore refusals (FLOW-02), the container images and Compose hardening (DEP-01, DEP-02), and the host installer's own items (DEP-02.6).

## For the business

A host can now run more than one node, for example a forum node beside a private node, without one being able to take the other's ports, data folders or accounts by a typing mistake. Every node is described by one short file, and a command that would make two nodes collide is refused before anything starts. The file holds names, numbers and folder paths and never a secret.

An operator who would rather talk a configuration through than read a 25-field schema can ask an assistant they already use. Stratum starts no assistant and gives it no credentials. The assistant only writes a small suggestion. The operator's own client checks it, shows exactly what would change, and applies it only after the operator says yes or quotes the fingerprint of the plan they read. Fields that decide who the node is, where it stores things, who may read its backups or whether it talks to other nodes are out of the assistant's reach.

After a disaster, restoring a backup brings back members, applications and files, but not the permission for each member's applications to act: every application starts switched off until its owner switches it on. Passwords and tokens that applications hold are not in backups, so those a member must enter again. A restored copy has the same identity as the original, so the trial run was done with the copy sealed off from every network, and that is how an operator should rehearse a restore until the original is gone.

## DEP-04.1 An instance and what `check` refuses

```mermaid
flowchart TB
    INST["/etc/stratum/instances, a real directory,<br/>owned by root, no group or other write<br/>deploy/host/stratum-instance:384"]
    FILE["forum.env and node-b.env: regular files,<br/>not links, same owner rule<br/>deploy/host/stratum-instance:387-388"]
    LOAD["load_file: KEY=VALUE lines only, value characters fixed,<br/>no key set twice<br/>deploy/host/stratum-instance:181-203"]
    CHK["check_file: twelve required keys, name equals file,<br/>unknown key or secret-looking key refused<br/>deploy/host/stratum-instance:205-213"]
    PAIR["check_pairs: no port, project, directory,<br/>host project, origin or tenant user in two files<br/>deploy/host/stratum-instance:339"]
    subgraph nodea["node forum"]
        NA["node project, run as the node user<br/>compose.yml, env file from the instance<br/>deploy/host/stratum-instance:486-503"]
        TA["tenant project, run as the tenant user<br/>tenant-compose.yml, env file from the instance<br/>deploy/host/stratum-instance:486-503"]
        HA["host preparation, stratum-host.sh<br/>every option comes from the file<br/>deploy/host/stratum-instance:608-648"]
    end
    subgraph nodeb["node node-b, the same three with its own values"]
        NB["node project"]
        TB["tenant project"]
        HB["host preparation"]
    end
    INST --> FILE --> LOAD --> CHK --> PAIR
    PAIR --> NA
    PAIR --> TA
    PAIR --> HA
    PAIR --> NB
    PAIR --> TB
    PAIR --> HB
```

**What it shows.** `check` reads every `*.env` in the directory and nothing else (`deploy/host/stratum-instance:380-401`). A file names the node's two Compose projects, two loopback ports, the node and tenant users, the bridge directories and the state directory (`deploy/host/stratum-instance:33-36`); slots, a public origin, a host-script project and a separate tenant release are optional (`deploy/host/stratum-instance:41-44`). Across any two files it refuses a shared port in any combination of node and gate, a shared project name, a shared directory or one lying inside the other, a shared host-script project, a shared public origin, and a shared tenant user unless both set `STRATUM_SHARE_TENANT_DAEMON=yes` (`deploy/host/stratum-instance:346-372`). Each of `node`, `tenant` and `host` runs `check` again first (`deploy/host/stratum-instance:424-432`).

**Why it is this way.** Compose prefers the caller's environment to `--env-file`, so a port exported in root's shell would silently win over the instance file. The wrapper therefore drops the caller's environment (`deploy/host/stratum-instance:434-436`). The same file is read by the wrapper and by Compose, so the parser accepts only characters both read the same way (`deploy/host/stratum-instance:178-180`). The workspace root is bind-mounted recursively, which is why a directory inside another node's is a clash (`deploy/host/stratum-instance:51-54`).

**Invariant:** an instance file or its directory that anyone but root, or the checking user, can write is refused, so the file that decides which user runs Compose cannot be edited by that user (`deploy/host/stratum-instance:151-157`, `deploy/host/stratum-instance:384-388`).

**Invariant:** an instance file holds no secret. A key whose name contains `PASSWORD`, `SECRET`, `TOKEN`, `NSEC` or `PRIVATE` is refused (`deploy/host/stratum-instance:256-257`).

**Invariant:** an unknown key is refused, so a misspelt port cannot fall back to a Compose default (`deploy/host/stratum-instance:259`).

**Tension:** `STRATUM_PUBLIC_ORIGIN` is compared between instance files only, because `/readyz` does not report the canonical origin (`docs/expectations/forum-tier-instance.md:26`). A node whose configured origin differs from its instance file is therefore not detected; `check` compares files with each other (`deploy/host/stratum-instance:363`).

**Drift (DEP-02):** DEP-02.6 shows the host installer called directly with its own options. On a host with an instance file the operator calls it through `stratum-instance <instance> host`, and the README warns that `stratum-host.sh undo --host` run by hand with one node's state and the other's tenant user would delete the other node's images (`deploy/host/README.md:399-407`). DEP-02 does not carry that rule.

**Drift (DEP-01, DEP-02):** DEP-01 describes one Compose project named `stratum` and DEP-02.5 a tenant project named `stratum-tenant` (`deploy/compose.yml:50`, `deploy/tenant-compose.yml:42`). With an instance file the wrapper passes `-p` from `STRATUM_PROJECT` and `STRATUM_TENANT_PROJECT`, so the names belong to each node (`deploy/host/stratum-instance:497`).

**Drift (doc against doc):** the quick start still says a second node needs "its own project name and ports" with three lines in the example file (`docs/quick-start.md:27`), while the deployment guide says a second node is described by an instance file and run through the wrapper (`deploy/README.md:717`).

## DEP-04.2 One wrapper command, from instance file to Compose

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator as root
    participant WR as stratum-instance
    participant DK as docker compose as the node user
    participant HS as stratum-host.sh
    OP->>WR: forum node up -d (deploy/host/stratum-instance:650-668)
    WR->>WR: check every instance file, refuse any clash (deploy/host/stratum-instance:424-432)
    WR->>WR: subcommand first, no -f, -p, env-file or profile from the caller (deploy/host/stratum-instance:521-526)
    WR->>WR: build the command from the file (deploy/host/stratum-instance:486-503)
    WR->>DK: config pass with an empty environment (deploy/host/stratum-instance:596)
    DK-->>WR: the resolved configuration
    WR->>WR: refuse a port off 127.0.0.1 or network_mode host (deploy/host/stratum-instance:459-483)
    WR->>DK: exec replaces the wrapper, exit status is Compose's (deploy/host/stratum-instance:605)
    OP->>WR: forum host add-slots (deploy/host/stratum-instance:608-648)
    WR->>HS: exec with user, bridge, project, state and slot options from the file (deploy/host/stratum-instance:647)
```

**What it shows.** The wrapper does its own work only before the `exec`. For `up`, `create`, `start`, `restart` and `run` it first resolves the configuration as the same user and refuses it when any service publishes a port on another address or joins the host's network, whatever an override says (`deploy/host/stratum-instance:67`, `deploy/host/stratum-instance:596-603`). Options before the subcommand, and `--file`, `--project-name`, `--env-file`, `--profile` and `--project-directory` anywhere, are refused, so the check cannot be skipped or pointed at other files (`deploy/host/stratum-instance:505-507`, `deploy/host/stratum-instance:525`). For `host` the caller may not pass the options the instance file sets (`deploy/host/stratum-instance:64`), and the matching variables are removed from the script's environment (`deploy/host/stratum-instance:59-62`). Short options keep their other meaning where Compose has one: `-p` under `run` is `--publish` and must be on `127.0.0.1`, and `-f` under `logs` and `rm` is follow and force (`deploy/host/stratum-instance:553-557`).

**Why it is this way.** `exec` hands the exit status back unchanged, so `node exec -T node stratum status` still exits 3 on an unclaimed node, and the wrapper's own `unexpected failure` message can only mean a fault in the wrapper (`deploy/host/stratum-instance:22-25`, `deploy/host/stratum-instance:437-438`).

**Invariant:** a container-starting subcommand never reaches Compose without the loopback check having run on the resolved configuration (`deploy/host/stratum-instance:596-605`).

**Invariant:** `host undo --host` is refused while another instance file names the same tenant user, because the shared daemon's images belong to both nodes (`deploy/host/stratum-instance:622-630`).

**Open:** the repository holds no host-run record for the wrapper under `docs/evidence`. The contract says its cases are checked by a script that runs the wrapper against stub `runuser`, `getent` and host-script commands, and that nothing in it has run on a host (`docs/expectations/forum-tier-instance.md:7`); the host guide mentions one host observation, of a federation override bind source that a rootless daemon could not see (`deploy/host/README.md:341-342`).

## DEP-04.3 Guided setup, dry run to digest

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator
    participant MD as Model in the operator's harness
    participant CL as stratum guide
    participant ND as Node admin API
    participant PF as Plan file
    OP->>CL: guide describe, signed with the operator key (crates/stratum-node-cli/src/guide.rs:262)
    CL->>ND: GET readyz and signed GET config, nothing else (crates/stratum-node-cli/src/guide.rs:625-640)
    CL-->>OP: schema, current guided values, reserved values withheld (crates/stratum-node-cli/src/guide.rs:997-998)
    OP->>MD: description only, never the key, token or config show (docs/guided-setup.md:34-37)
    MD-->>OP: proposal.json
    OP->>CL: guide check proposal.json --plan plan.json (crates/stratum-node-cli/src/guide.rs:330)
    CL->>CL: refuse unknown, reserved, repeated or secret-shaped entries, exit 51 (crates/stratum-node-cli/src/guide.rs:848)
    CL->>ND: POST preview on the head revision, signed (crates/stratum-node-cli/src/guide.rs:645-657)
    ND-->>CL: diff, changed fields, strictest apply class, every validation error (crates/stratum-controller/src/api/public.rs:153)
    CL->>PF: write once, mode 0600, never over a file or link (crates/stratum-node-cli/src/private_file.rs:152-153)
    CL-->>OP: the diff and the plan SHA-256 (crates/stratum-node-cli/src/guide.rs:409)
    OP->>CL: guide apply plan.json, answers yes or quotes the SHA-256 (crates/stratum-node-cli/src/guide.rs:454)
    CL->>ND: preview again, then POST apply on the plan's base revision (crates/stratum-controller/src/api/admin.rs:77)
    ND-->>CL: new revision, or 409 when the head has moved (crates/stratum-controller/src/api/admin.rs:29)
```

**What it shows.** The model never talks to the node: it receives a file and returns a file, and everything after that is the operator's client (`docs/guided-setup.md:7`). `describe` withholds the current value of every reserved field unless `--include-reserved` is given, and shows a secret reference only as set or unset (`crates/stratum-node-cli/src/guide.rs:977-1000`). `check` changes nothing on the node: the preview is pure, and the plan records the node, the base revision, the SHA-256 of the configuration text it was checked against, the changes and the SHA-256 of the text they produce, then a SHA-256 over all of it (`crates/stratum-node-cli/src/guide.rs:201-226`). The client also refuses a preview that reports a change to a field the request did not name (`crates/stratum-node-cli/src/guide.rs:652-662`).

**Why it is this way.** A proposal can come from a model the operator does not control, so what it may touch is an allow-list by path, and a field added to the schema later is reserved until someone places it (`crates/stratum-node-cli/src/guide.rs:51-53`, `docs/expectations/guided-setup.md:37`). The guarantee against secrets is structural: the only free-text guided field is `node.name`, and every other guided field is an integer or a boolean (`docs/expectations/guided-setup.md:75`). The shape check on strings is a net, not the guarantee (`crates/stratum-node-cli/src/guide.rs:719-734`). The dry run is the node's own `POST /api/v1/config/preview`; apply runs the same validator and refuses a base revision that is not the head (`crates/stratum-controller/src/api/admin.rs:92-96`).

**Invariant:** only a guided path can be changed. A field in neither the guided nor the reserved table is reserved, as is any secret reference (`crates/stratum-node-cli/src/guide.rs:701-714`).

**Invariant:** `guide apply` has no `--set`: it sends exactly the plan's changes on the plan's base revision (`crates/stratum-node-cli/src/guide.rs:454`, `crates/stratum-node-cli/src/guide.rs:547-552`).

**Invariant:** the plan file is created exclusively with mode 0600 and a link is never followed (`crates/stratum-node-cli/src/private_file.rs:152-153`, `crates/stratum-node-cli/src/guide.rs:339`).

**Tension:** the plan's SHA-256 is not a signature. Someone who can write the file as the operator can write a consistent plan, and the contract names what still limits one: guided fields only, valid values, the changes shown with the question, the SHA-256 required without one, and the file being the operator's own (`docs/expectations/guided-setup.md:74`).

**Drift:** the guide says a proposal may set `membership.max_tenants`, `invitations_enabled`, `invitation_ttl_secs` and `removal_grace_days` and "every `limits.*` field" (`docs/guided-setup.md:45-46`). The code also allows `membership.steward_invitation_ttl_secs` (`crates/stratum-node-cli/src/guide.rs:59`) and reserves two limits, `limits.egress_bytes_per_lease` and `limits.egress_bytes_per_tenant_day` (`crates/stratum-node-cli/src/guide.rs:129-134`). The contract counts fourteen limits (`docs/expectations/guided-setup.md:30`).

**Tension:** the contract says `apply` refuses a plan another account owns (`docs/expectations/guided-setup.md:68`), but the owner check is skipped when the client runs as root, which then reads a plan of any owner as long as the mode has no group or other bits (`crates/stratum-node-cli/src/private_file.rs:100-108`).

**Open:** two host cases are still unrun: a model writing a proposal from the description alone (GS16, `docs/expectations/guided-setup.md:70`), and the apply refused as stale or of the `restart` class (`docs/evidence/guided-setup/host-run.md:17`). The guide's status line says the commands are not yet in a published release (`docs/guided-setup.md:5`), while the tree at this revision builds `0.1.0-alpha.20` and contains them.

## DEP-04.4 What `guide apply` refuses, in order

```mermaid
flowchart TB
    A0["guide apply plan<br/>crates/stratum-node-cli/src/guide.rs:454"]
    A1{"unattended without<br/>a plan SHA-256?<br/>crates/stratum-node-cli/src/guide.rs:455"}
    A2{"plan is a regular file, not a link,<br/>owner-only?<br/>crates/stratum-node-cli/src/guide.rs:462"}
    A3{"under 64 KiB, parses, version and digest match,<br/>changes pass proposal checks?<br/>crates/stratum-node-cli/src/guide.rs:937-976"}
    A4{"digest equals the one given?<br/>crates/stratum-node-cli/src/guide.rs:464"}
    A5{"node is the plan's node?<br/>crates/stratum-node-cli/src/guide.rs:476"}
    A6{"head and text equal the plan's base?<br/>crates/stratum-node-cli/src/guide.rs:488"}
    A7{"would the plan change nothing now?<br/>crates/stratum-node-cli/src/guide.rs:493"}
    A8{"preview valid and its result digest<br/>equals the plan's?<br/>crates/stratum-node-cli/src/guide.rs:517"}
    A9{"changes shown, then confirmed<br/>or digest quoted?<br/>crates/stratum-node-cli/src/guide.rs:535"}
    A10["POST apply on the base revision<br/>crates/stratum-controller/src/api/admin.rs:77"]
    X64["exit 64, nothing read"]
    X1["exit 1, nothing sent"]
    X51["exit 51, nothing sent"]
    X52["exit 52, stale, nothing applied"]
    X0["exit 0, already applied, nothing sent"]
    X17["exit 17, node validation errors"]
    X6["exit 6, not confirmed"]
    X409["409 conflict, head moved"]
    A0 --> A1
    A1 -- "yes" --> X64
    A1 -- "no" --> A2
    A2 -- "no" --> X1
    A2 -- "yes" --> A3
    A3 -- "no" --> X51
    A3 -- "yes" --> A4
    A4 -- "no" --> X51
    A4 -- "yes" --> A5
    A5 -- "no" --> X52
    A5 -- "yes" --> A6
    A6 -- "no" --> A7
    A7 -- "yes" --> X0
    A7 -- "no" --> X52
    A6 -- "yes" --> A8
    A8 -- "errors" --> X17
    A8 -- "other text" --> X52
    A8 -- "yes" --> A9
    A9 -- "no" --> X6
    A9 -- "yes" --> A10
    A10 --> X409
```

**What it shows.** Every refusal but the last happens before the node is asked to change anything. The idempotent case is answered by the node, not by the plan: when the configuration is no longer the plan's base, the plan's changes are previewed on the head, and only a preview that changes nothing is reported as already applied (`crates/stratum-node-cli/src/guide.rs:488-500`). A plan over 64 KiB is refused as a guide refusal, exit 51, not as a file error (`crates/stratum-node-cli/src/guide.rs:686-693`). Exit codes 51 and 52 are the client's own (`crates/stratum-node-cli/src/exit.rs:81-84`). Under a prompt the diff and the changed fields are written to standard error straight before the question, so `--json` or a redirected standard output cannot separate them (`crates/stratum-node-cli/src/guide.rs:524-534`).

**Why it is this way.** The plan's own digests are supplied by the file, so they say nothing about the node's present state; the node has to be asked (`crates/stratum-node-cli/src/guide.rs:489-491`). The digest rule exists because the changes cannot be shown to someone who is not there: `--yes` alone is a usage error, and the operator must quote the value `check` printed (`docs/guided-setup.md:58`).

**Invariant:** nothing is applied that the plan did not show: the preview's changed fields must all be fields the plan names (`crates/stratum-node-cli/src/guide.rs:652-662`), and the resulting text must be the one whose digest the plan recorded (`crates/stratum-node-cli/src/guide.rs:517-523`).

**Invariant:** a hand-edited plan cannot reach a reserved field, because its changes are put through the proposal checks even when its digest is consistent (`crates/stratum-node-cli/src/guide.rs:957-976`).

## DEP-04.5 Restore rehearsed in a scratch project with no route out

```mermaid
sequenceDiagram
    autonumber
    participant OP as Operator
    participant RS as restore service, no network
    participant SG as Signer
    participant ND as Restored node and pod server
    participant GT as Restored gate and proxy
    participant MB as Member
    participant LV as Live node
    OP->>RS: fresh state, keys and pods volumes, backup and two identities (deploy/README.md:858)
    RS->>RS: state lock, destination absent or empty, key set must match the store (crates/stratum-controller/src/restore.rs:728-731)
    RS->>RS: every undestroyed key disabled with reason restore, leases expired (crates/stratum-controller/src/restore.rs:1179-1190)
    RS->>RS: append node.restored with the manifest event (crates/stratum-controller/src/restore.rs:1195)
    OP->>SG: start the signer alone, then verify-restore (deploy/README.md:894)
    OP->>ND: start node and pod, not the gate, in a project whose networks are internal (docs/evidence/step-5/alpha19-restore-host-run.md:123)
    ND->>ND: restored flag set until the next applied configuration (crates/stratum-controller/src/boot.rs:618-643)
    OP->>OP: compare members with suspensions since the backup, re-apply them (deploy/README.md:924)
    OP->>GT: start the gate and the proxy, without it the node reports degraded (deploy/README.md:910-913)
    MB->>GT: stratum app resume installation, signed by its owner (crates/stratum-node-cli/src/app.rs:733)
    GT->>ND: remove the restore reason only, restart the schedule from now (crates/stratum-store/src/installation.rs:1737-1754)
    Note over LV,ND: the live node is only read, never addressed, and federation stays off while restored is set
```

**What it shows.** The numbered steps are the guide's restore (`deploy/README.md:872-913`). The isolation is from the host run's rehearsal in a scratch project, whose overlay is the operator's own and is not one of those steps (`docs/evidence/step-5/alpha19-restore-host-run.md:110`). Restore runs offline in a one-off service with `network_mode: none` and the input mounted read-only (`deploy/compose.yml:281`, `deploy/compose.yml:302-305`). It takes the state lock, requires empty destinations, and refuses a keystore whose node DID or key set does not match the store (`crates/stratum-controller/src/restore.rs:728-731`, `crates/stratum-controller/src/restore.rs:758`, `crates/stratum-controller/src/restore.rs:782`). The keystore installs every key as `Disabled` at a revision above its own (`crates/stratum-signer/src/export.rs:160-161`). The store side gives each undestroyed key the `restore` reason and a new revision, and writes `key.disabled` (`crates/stratum-store/src/app_key.rs:1075-1100`). A restored node then reports `restored: true` until a configuration is applied (`crates/stratum-controller/src/api/public.rs:140`). The host run started the node, pod server, gate and proxy in a project whose networks were all internal. It found 0 of 108 probes open, listed 13 installations, resumed one, and left the live node's containers, audit trail and armed rows unchanged (`docs/evidence/step-5/alpha19-restore-host-run.md:123-128`, `docs/evidence/step-5/alpha19-restore-host-run.md:130`).

**Why it is this way.** The restored node has the live node's identity by design: the restore brings the node key back (`docs/evidence/step-5/alpha19-restore-host-run.md:125`). Two nodes must not answer for one identity, so the guide says to start only the signer in a scratch project and never a node beside the live one (`deploy/README.md:945`). The guide says re-apply suspensions and removals before the gate starts, because a restore brings back the membership exactly as the backup held it (`deploy/README.md:924`).

**Invariant:** restore writes only into an absent or empty destination and refuses a populated one without changing it (`crates/stratum-controller/src/restore.rs:446`, `docs/evidence/step-5/alpha19-restore-host-run.md:40`).

**Invariant:** while the restored flag is set, no outbound federation delivery is made and no memory answer is sent, whatever the configuration says (`crates/stratum-controller/src/federation.rs:212`, `crates/stratum-controller/src/memory/answer.rs:123`).

**Tension:** the restored flag is cleared by the next applied configuration of any kind (`crates/stratum-controller/src/api/admin.rs:118`), which includes a guided plan that changes only `node.name`. ADR D08 asks that egress stay off after a restore until `verify-restore` passes and the operator explicitly enables it (`docs/design/ADR.md:14`). The code's gate is the first applied configuration, not a passed `verify-restore` and not a change to `federation.egress_enabled`, which guided setup may not set (`crates/stratum-node-cli/src/guide.rs:108-111`).

**Tension:** nothing in the node stops a restored copy from starting beside the live one with the same identity. The isolation shown by the host run was built by the operator from internal networks and no published port, and the record says so (`docs/evidence/step-5/alpha19-restore-host-run.md:110`, `docs/evidence/step-5/alpha19-restore-host-run.md:147`). FLOW-02 raised the related question of serving a restored state that has not passed `verify-restore`; this topic adds that the two identities are not detected either.

**Debt:** each backup the test took is left in the live node's `backups/` directory, and the deployment guide gives no command that deletes one (`docs/evidence/step-5/alpha19-restore-host-run.md:104`, `deploy/README.md:947`).

**Open:** what the run did not show: the tenant side (workspace slots and their quarantine, the runner, a job running), federation as the restored identity, restore in place on a live node's own volumes, a restored node with the original stopped, and the `sudo chown` and `nsenter` forms (`docs/evidence/step-5/alpha19-restore-host-run.md:159-166`).

**Drift (README):** the separate-project list says to start only the signer and never the restored node beside the live one (`deploy/README.md:945`), while the host run the same guide cites started the node, pod server, gate and proxy behind internal networks (`deploy/README.md:947`). The guide gives the sentence that the run made the outward networks internal (`deploy/README.md:944`) and no overlay or procedure for it.

**Drift (DEP-01):** DEP-01.5 ends its run book at "stop everything, restore offline". The guide's restore now has five steps, with a signer-only `verify-restore`, a node and pod start, then the gate and the proxy, and a member's resume (`deploy/README.md:894-920`).

**Drift (FLOW-02):** FLOW-02 is stamped at `7b9c652`. It already says keys stay off until their owner resumes, but it has no diagram of the resume, the proxy start in step 5, the secrets marking or the isolated start (`deploy/README.md:910-922`). FLOW-02.7's flag rule, that `restored` holds until the next applied configuration, is still the code's rule (`crates/stratum-controller/src/boot.rs:639-643`).

## DEP-04.6 States of an application key after a restore

```mermaid
stateDiagram-v2
    [*] --> Enabled: key enabled in the live node
    [*] --> OtherReason: key disabled by suspension or application
    Enabled --> RestoreDisabled: restore adds the reason restore, crates/stratum-store/src/app_key.rs:1091-1100
    OtherReason --> BothReasons: restore adds the reason restore, crates/stratum-store/src/app_key.rs:1091-1100
    RestoreDisabled --> Enabled: owner resumes and no other reason is left, crates/stratum-store/src/app_key.rs:636-646
    BothReasons --> OtherReason: owner resumes, only restore is removed, crates/stratum-store/src/app_key.rs:636-646
    OtherReason --> Enabled: its own reason ends in its own way
    RestoreDisabled --> RestoreDisabled: resume refused, installation not active or owner not active, crates/stratum-store/src/installation.rs:1732
    Enabled --> Destroyed: withdrawal destroys the key
    RestoreDisabled --> Destroyed: withdrawal destroys the key
    Destroyed --> [*]
```

**What it shows.** Restore writes the reason to every key that is not destroyed, including a key already disabled for another reason, and leaves a destroyed key alone with the reason it had (`crates/stratum-store/src/app_key.rs:1075`). Resume is the member's: the controller checks that the signer is the installation's owner, an `active` member in the installation's generation (`crates/stratum-store/src/installation.rs:834-846`), that the installation is `active` (`crates/stratum-store/src/installation.rs:1732-1734`), and that the key is not destroyed and holds the `restore` reason (`crates/stratum-store/src/installation.rs:1737-1739`). It removes that reason only; a key with another reason stays disabled, and the key is enabled, at a new revision, only when no reason is left (`crates/stratum-store/src/app_key.rs:636-646`). An installation still `pending_consent` is a conflict, exit 14 (`crates/stratum-controller/src/api/installations.rs:274-276`). A calendar schedule restarts from the moment of the resume and nothing earlier runs (`crates/stratum-store/src/installation.rs:1751-1753`). A resumed key is confirmed with the signer after the commit (`crates/stratum-controller/src/api/installations.rs:1413-1424`).

**Why it is this way.** A restored pod holds the access grants the backup held, including grants withdrawn since, so disabled keys are what stops them taking effect (`docs/expectations/step-3b.md:490`). The operator cannot resume for a member (`crates/stratum-store/src/installation.rs:839-841`), and a suspended member cannot resume until the suspension ends (`deploy/README.md:920`).

**Invariant:** only a key that holds the `restore` reason and is not destroyed can be resumed (`crates/stratum-store/src/installation.rs:1737`).

**Invariant:** no restored application key is enabled on arrival: the keystore writes each as `Disabled` and the store sets `enabled = 0` (`crates/stratum-signer/src/export.rs:160`, `crates/stratum-store/src/app_key.rs:1097`).

**Drift:** the client says `app resume` is for "an `active` member" and "an `active` installation" (`crates/stratum-node-cli/src/app.rs:724-728`). The contract adds that a resume must come in the generation the installation records (`docs/expectations/step-3b.md:486`). The generation check is in `require_owner` and is shared by every owner command (`crates/stratum-store/src/installation.rs:843`).

## DEP-04.7 States of a recorded secret after a restore

```mermaid
stateDiagram-v2
    [*] --> Set: member sets a value and the signer holds it
    Set --> Missing: reconcile finds the signer does not hold it, live installation only, crates/stratum-store/src/secret.rs:484-491
    Missing --> Set: the signer holds a value again, adopted by reconcile, crates/stratum-store/src/secret.rs:500-504
    Missing --> Set: member sets the value again, crates/stratum-store/src/secret.rs:234
    Set --> Deleted: owner deletes it, crates/stratum-store/src/secret.rs:259
    Deleted --> Set: the signer holds a value, adopted by reconcile, crates/stratum-store/src/secret.rs:500-504
    Set --> Set: installation is over, row never looked at, crates/stratum-store/src/secret.rs:453-462
```

**What it shows.** A backup holds the table of secret names and states and no value, so a restore onto a signer with no secrets volume leaves rows that say `set` for values nobody holds (`docs/expectations/step-4f.md:313`). When the restored node runs, the controller lists the signer's secrets, maps them to installations through the key list, and hands them to the store (`crates/stratum-controller/src/signer_client.rs:426-449`). A signer that does not answer leaves the rows alone, so an unreadable list cannot mark everything lost (`crates/stratum-controller/src/signer_client.rs:428-433`). The store marks a `set` row the signer lacks as `missing` and writes `secret.lost` (`crates/stratum-store/src/secret.rs:484-491`). The client's `app secret list` then prints `missing` and exits 66 for a required secret with no value (`crates/stratum-node-cli/src/exit.rs:433-436`). An in-place restore keeps the `secrets` volume, because step 1 of the guide does not remove it, and so keeps its secrets live (`deploy/README.md:922`).

**Why it is this way.** Only installations in `pending_consent` or `active` are reconciled, because a withdrawal destroys the key and with it the signer's records, and such rows would be reported lost at every reconcile (`crates/stratum-store/src/secret.rs:450-452`). The alpha.19 run shows the consequence: all 6 recorded secrets belonged to withdrawn installations, stayed `set` after 60 seconds, and no `secret.lost` was written (`docs/evidence/step-5/alpha19-restore-host-run.md:140`).

**Invariant:** a row of an installation that is over is never changed by reconcile (`crates/stratum-store/src/secret.rs:453-462`, `crates/stratum-store/src/secret.rs:481`).

**Invariant:** a signer list that could not be read changes no row (`crates/stratum-controller/src/signer_client.rs:428-433`).

**Invariant:** a signer list that was read successfully and is empty, as on a fresh secrets volume, marks every `set` row of a live installation `missing` and writes one `secret.lost` for each, in one transaction (`crates/stratum-store/src/secret.rs:449`, `crates/stratum-store/src/secret.rs:484-491`).

**Drift:** the contract for SJ65 says that after a restore onto a node whose signer holds no secrets, the reconcile "finds every row it had as `set` absent, marks it `missing`" (`docs/expectations/step-4f.md:313`). The same file's M22 and the code limit this to live installations (`docs/expectations/step-4f.md:359`, `crates/stratum-store/src/secret.rs:453-462`). FLOW-02 does not mention secrets at all.

**Open:** the marking of a live installation's secret after a restore was seen on a host only at alpha.18 (SJ72) and not at alpha.19 (`docs/evidence/step-5/alpha19-restore-host-run.md:140-142`, `docs/evidence/step-5/alpha19-restore-host-run.md:162`).

## DEP-04.8 Who holds what

```mermaid
flowchart TB
    subgraph roothost["Host, root"]
        IF["instance files: ports, names, paths, no secret,<br/>readable by anyone, writable only by root<br/>deploy/host/stratum-instance:256-257"]
        WR["stratum-instance: drops the caller's environment,<br/>runs Compose as the right user<br/>deploy/host/stratum-instance:439-454"]
        LB["port check: published ports on 127.0.0.1 only,<br/>no host network<br/>deploy/host/stratum-instance:459-483"]
        RI["restore input: backup and two age identities, mode 0600,<br/>mounted read-only into a service with no network<br/>deploy/compose.yml:302-305"]
    end
    subgraph nodedaemon["Node user, its own rootless daemon"]
        NP["node project: node, signer, gate, pod, proxy<br/>deploy/host/stratum-instance:486-503"]
    end
    subgraph tenantdaemon["Tenant user, its own rootless daemon"]
        TP["tenant project: runner<br/>deploy/host/stratum-instance:486-503"]
    end
    subgraph operator["Operator account"]
        OK["operator key file signs describe, check and apply<br/>crates/stratum-node-cli/src/guide.rs:626-640"]
        CK["guide check writes the plan, mode 0600<br/>crates/stratum-node-cli/src/private_file.rs:152-153"]
        AP["guide apply reads only an owner-only plan<br/>crates/stratum-node-cli/src/private_file.rs:100-108"]
    end
    subgraph harness["Operator's model harness, outside Stratum"]
        MD["sees the description, writes a proposal,<br/>never the key, token or config text<br/>docs/guided-setup.md:34-37"]
    end
    subgraph nodeapi["Node admin API, loopback"]
        API["preview is pure, apply needs the administrator<br/>and the head revision<br/>crates/stratum-controller/src/api/admin.rs:77"]
    end
    subgraph scratch["Scratch restore project, no route out"]
        RN["restored node and signer with the live identity,<br/>federation off while restored<br/>crates/stratum-controller/src/federation.rs:212"]
    end
    IF --> WR --> LB
    LB --> NP
    LB --> TP
    MD --> CK
    OK --> CK
    CK --> AP
    OK --> AP
    AP --> API
    RI --> RN
```

**What it shows.** An instance file is read by the wrapper, by Compose and by anyone, so it holds no secret (`deploy/host/stratum-instance:256-257`). The wrapper alone moves from root to the node user and to the tenant user, each with its own rootless daemon and its own loopback ports, and refuses a configuration that publishes elsewhere (`deploy/host/stratum-instance:439-454`, `deploy/host/stratum-instance:596-603`). The operator key signs `guide` calls and never reaches the model, which writes a proposal that `guide check`, run by the operator, turns into a plan; a description withholds reserved current values, redacts secret-shaped ones, and shows secret references as set or unset (`crates/stratum-node-cli/src/guide.rs:977-1000`). The model's only path to the node is through a plan the operator reads (`docs/guided-setup.md:38`). On restore the two identities are the keys to the backup: one opens the store, configuration and pod archive, the other the keystore export (`deploy/README.md:858-870`). The restored node carries the keys of every installation, disabled, and no secret values: the contract says an export carries none and a backup holds only names and states (`docs/expectations/step-4f.md:313`), and the secrets live in the signer's own `secrets` volume (`deploy/README.md:922`).

**Why it is this way.** The model, the operator key and the plan sit in three places so that no single file lets a model change a reserved field: the model writes only a proposal, the operator's client holds the key, and the node accepts only a signed apply on the head revision (`crates/stratum-controller/src/api/admin.rs:29`, `crates/stratum-controller/src/api/admin.rs:77`). A preview is open before a node is claimed and needs the administrator's signature afterwards (`crates/stratum-controller/src/api/public.rs:156-162`).

**Open:** the isolation of the restored copy is a property of the operator's Compose overlay, with no node-side check that it holds (`docs/evidence/step-5/alpha19-restore-host-run.md:123`). The trust drawn here for the scratch project is what the host run asserted by 108 probes, not something a node can show about itself.
