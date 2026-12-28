---
id: NODE-11
title: Skill store and workspace profile projector, the ownership ledger and the attach-time projection
area: stratum
governing: [../stratum/docs/crates/stratum-skills.md, ../stratum/docs/expectations/step-4b-profile.md, ../stratum/docs/design/ADR.md]
adrs: [D15]
sources:
  - ../stratum/crates/stratum-skills/src/main.rs
  - ../stratum/crates/stratum-skills/src/project.rs
  - ../stratum/crates/stratum-skills/src/ledger.rs
  - ../stratum/crates/stratum-skills/src/edit.rs
  - ../stratum/crates/stratum-skills/src/blocks.rs
  - ../stratum/crates/stratum-skills/src/profile.rs
  - ../stratum/crates/stratum-skills/src/reach.rs
  - ../stratum/crates/stratum-skills/src/lock.rs
  - ../stratum/crates/stratum-skills/src/layer.rs
  - ../stratum/crates/stratum-skills/src/serve.rs
  - ../stratum/crates/stratum-skills/src/member.rs
  - ../stratum/crates/stratum-skills/src/build.rs
  - ../stratum/crates/stratum-skills/src/catalogue.rs
  - ../stratum/crates/stratum-skills/src/audit.rs
  - ../stratum/crates/stratum-skills/src/check.rs
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
  - ../stratum/deploy/workhorse/profile.toml
  - ../stratum/deploy/skills/catalogue.toml
  - ../stratum/docs/crates/stratum-skills.md
  - ../stratum/docs/expectations/step-4b-profile.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/multi-repo-workspaces.md
  - ../stratum/docs/evidence/step-4b/alpha17-host-run.md
verified_commit: 9e4b109fb0384245f2f5a77fb7d2a2c9c341bd62
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/workspace/04-the-skill-store.md` (WS-04) and `docs/diagrams/workspace/02-the-projector.md` (WS-02)."
---

## For developers

`stratum-skills` is one binary with two jobs. At build time it makes the **skill store**: `audit` records what each skill appears to need, a person turns that into a reviewed catalogue, and `build` copies each carried skill into a content-addressed tree with an index (`crates/stratum-skills/src/audit.rs:71-79`, `crates/stratum-skills/src/build.rs:115-179`). Inside a workspace it then does three things with that store: `serve` answers `skills_search`, `skills_load` and `skills_list` over stdio (`crates/stratum-skills/src/serve.rs:421-481`), `add` puts a skill made on the node into a second, writable **member store** (`crates/stratum-skills/src/member.rs:235-318`), and `project` runs on every attach to write the workspace **profile**, the MCP registry and the pinned skills into each harness's own files (`crates/stratum-skills/src/project.rs:453-552`).

The profile is data. A feature lists MCP servers, hooks, instruction text and settings keys, the names of environment variables, and the services it requires (`crates/stratum-skills/src/profile.rs:359-380`). The projector never edits a harness file it does not own. It records every entry it writes, and for which feature, in an **ownership ledger** (`crates/stratum-skills/src/ledger.rs:210-223`), and removes only what the ledger lists (`docs/design/ADR.md:64`). Decision D15 makes this the tier 2 of the workspace profile; the hub that serves tier 3 services is NODE-10 and is not redrawn here (`docs/design/ADR.md:63`, `docs/design/ADR.md:67`).

Read this topic to learn: how the crate is put together; what one attach does, in order; the states one settings key passes through; what the projector does with each kind of entry the owner might also hold; how a feature is applied or left out and how a contested slot is settled; how the store is built; how a member skill is added and found; and which files a workspace may change against which the projector owns. Not covered: the `check` probes beyond their use as availability, `closure`, `bundle`, and the `tool-filter` command (`docs/crates/stratum-skills.md:23`, `docs/crates/stratum-skills.md:275-315`).

## For the business

A member's agent starts each session with the tools, hooks, house instructions and skills the node's administrator chose, without anyone editing configuration files by hand inside the workspace. The administrator writes one profile for the node. Each time the member attaches, Stratum applies it to every supported agent program, Claude Code, Codex, Antigravity and OpenCode, and leaves alone anything the member set up themselves.

Three consequences follow for an operator. First, a feature that needs a service on the node, such as shared memory, is left out whole while that service is down and comes back by itself at the next attach, and the report says which and why. Second, taking a feature out of the profile takes exactly what it added out of the agents, nothing more. Third, skills come in two kinds: the reviewed ones the administrator built into a read-only store, and skills made on the node by the member or their tools, which nobody reviewed. The second kind is found by search and marked as unreviewed, and reaches an agent's own skill folder only if the administrator opts in. The member store protects against accidents, not against the member (`docs/crates/stratum-skills.md:254`).

## NODE-11.1 What the crate is made of

```mermaid
flowchart TB
    subgraph host["at image or node build time"]
        AU["audit: candidate needs per skill, found by pattern<br/>crates/stratum-skills/src/audit.rs:71-79"]
        CT["reviewed catalogue: names unique, merges point at carried skills<br/>crates/stratum-skills/src/catalogue.rs:65-93"]
        BD["build: stage, address, place, index, egress allowlist<br/>crates/stratum-skills/src/build.rs:115-179"]
        RS["reviewed store: sha256 trees, a link per name, index.json<br/>crates/stratum-skills/src/build.rs:4-10"]
    end
    subgraph wsi["inside a workspace, read at run time"]
        MS["member store, writable: add and remove<br/>crates/stratum-skills/src/member.rs:235-318"]
        LY["layer: both stores as one list, the reviewed name wins<br/>crates/stratum-skills/src/layer.rs:67-145"]
        SV["serve: skills_search, skills_load, skills_list<br/>crates/stratum-skills/src/serve.rs:421-481"]
        CK["check: probes and a report on every skill<br/>crates/stratum-skills/src/check.rs:107-189"]
    end
    subgraph proj["on every attach, the projector"]
        LK["run lock: one flock on the ledger lock file<br/>crates/stratum-skills/src/lock.rs:25-42"]
        PF["profile: features as data, clash analysis<br/>crates/stratum-skills/src/profile.rs:681-753"]
        RC["reach: does a required service answer<br/>crates/stratum-skills/src/reach.rs:42-52"]
        PJ["project: plan, then apply file by file<br/>crates/stratum-skills/src/project.rs:453-552"]
        ED["editors for JSON, TOML and Markdown blocks<br/>crates/stratum-skills/src/edit.rs:699-785"]
        LG["ledger: what was written, for which feature<br/>crates/stratum-skills/src/ledger.rs:210-223"]
        HF["harness files and skill links in the home"]
    end
    AU --> CT --> BD --> RS
    RS --> LY
    MS --> LY
    LY --> SV
    LY --> CK
    LY --> PJ
    LK --> PJ
    PF --> PJ
    RC --> PJ
    PJ --> ED --> HF
    PJ --> LG
```

**What it shows.** The store is made once on the host and mounted read-only; everything after that reads it. `layer::read` is the one place the two stores meet, and `serve`, `check` and `project` all go through it, so they agree on which skills exist, where each came from and which name is hidden (`crates/stratum-skills/src/layer.rs:1-17`). The projector is a pure planner followed by an applier: `plan` works out what every file should hold from the profile, the registry and which services answer now, and `apply_target` brings one file at a time to that state (`crates/stratum-skills/src/project.rs:347-442`, `crates/stratum-skills/src/project.rs:624-695`). The command line has eleven subcommands in all; this topic follows `audit`, `build`, `serve`, `add`, `remove`, `check` as a reader, `project` and `profile check` (`crates/stratum-skills/src/main.rs:327-423`).

**Why it is this way.** D15 does not port Agentbox's 4,350-line boot script, whose repairs exist only because scripts and agents edit the same files; it replaces it with a declaration and a projector whose output is a function of its inputs (`docs/design/ADR.md:59`, `docs/design/ADR.md:73`). The catalogue has 128 entries, and requirements come from a person's review of the audit, not from the audit alone (`docs/crates/stratum-skills.md:175`, `crates/stratum-skills/src/audit.rs:7-9`).

**Invariant:** every table of the profile refuses a key it does not know, so a misspelt hook event or setting key cannot be silently ignored (`crates/stratum-skills/src/profile.rs:501`, `crates/stratum-skills/src/profile.rs:513`, `crates/stratum-skills/src/profile.rs:561`).

**Invariant:** a skill's origin is the store it was read from, never what its index entry says, and a member skill is never Tier 0 (`crates/stratum-skills/src/layer.rs:71`, `crates/stratum-skills/src/layer.rs:137-138`).

## NODE-11.2 One attach, in order

```mermaid
sequenceDiagram
    participant AT as Attach script
    participant PR as project command
    participant LK as Run lock
    participant IN as Inputs
    participant PL as Planner
    participant AP as Applier
    participant LF as Ledger file
    participant HF as Harness files
    AT->>PR: project with home, registry, store, sidecars, profile if present (deploy/workspace/stratum-workspace-attach.sh:198-201)
    PR->>LK: exclusive flock on the ledger lock file, waits for an earlier run (crates/stratum-skills/src/project.rs:456)
    PR->>IN: read registry, parse profile, layer both stores, read ledger (crates/stratum-skills/src/project.rs:457-477)
    PR->>PL: plan from profile, registry and what answers now (crates/stratum-skills/src/project.rs:480-485)
    PL-->>PR: feature verdicts, clashes, the wanted state of each file (crates/stratum-skills/src/project.rs:437-441)
    loop each server, settings and hook file, not the two Markdown files
        PR->>AP: apply_target (crates/stratum-skills/src/project.rs:503-516)
        AP->>LF: save the union of old and new entries first (crates/stratum-skills/src/project.rs:687-689)
        AP->>HF: temporary file mode 0600, synced, renamed over (crates/stratum-skills/src/project.rs:824-866)
        AP->>LF: save the new entries (crates/stratum-skills/src/project.rs:692-693)
    end
    PR->>HF: link pinned skills, retire copies, optional member links (crates/stratum-skills/src/project.rs:518)
    PR->>AP: apply the two instruction files with the skills block (crates/stratum-skills/src/project.rs:532-543)
    PR->>LF: final save (crates/stratum-skills/src/project.rs:544)
    PR-->>AT: summary and advisories, nonzero exit if a clash is unresolved (crates/stratum-skills/src/main.rs:641-644)
    Note over AT,PR: the script discards the exit status and starts check in the background (deploy/workspace/stratum-workspace-attach.sh:201-206)
```

**What it shows.** The lock is taken before anything is read, so an attach that starts while another is running waits and then sees what the first left; the two never interleave (`crates/stratum-skills/src/project.rs:593-602`). Files are written in the fixed order of `Target::ALL`, server files and settings first, the two instruction files last because their skills block needs the outcome of the link step (`crates/stratum-skills/src/ledger.rs:55-64`, `crates/stratum-skills/src/project.rs:503-506`, `crates/stratum-skills/src/project.rs:532`). A file is replaced by a rename of a temporary file created exclusively with mode 0600, so content that may hold expanded secrets is never readable by another user while it is written, and a harness home that is a link into the persistent auth directory is written through (`crates/stratum-skills/src/project.rs:816-823`). The ledger is saved only when its text changes (`crates/stratum-skills/src/project.rs:611-618`). A clash does not stop the rest: every other slot is projected, the run ends in an error naming each clash (`crates/stratum-skills/src/main.rs:636-644`). The report has no timestamp and the same inputs give the same file (`crates/stratum-skills/src/project.rs:151-152`).

**Why it is this way.** Saving the ledger before a file changes, with the old and new entries together, means a run that is killed between the two writes can still be undone: the next run knows both names (`crates/stratum-skills/src/project.rs:621-623`, `crates/stratum-skills/src/ledger.rs:170-173`). The skills block is made after linking because it names the skills that were linked (`crates/stratum-skills/src/project.rs:558-572`).

**Invariant:** one run at a time. The lock file is never removed, because removing it would let two takers lock two different files of the same name (`crates/stratum-skills/src/lock.rs:9-12`).

**Invariant:** a harness file that exists and cannot be read is the owner's and stops the run; it is never treated as empty and overwritten (`crates/stratum-skills/src/project.rs:639-645`).

**Tension (no transaction across files):** each file is replaced atomically, but a failure partway, such as an owner's JSON file that does not parse, ends the run at that file. Files earlier in the order are already written, later files and the skill links are not, and the attach script throws the status away (`crates/stratum-skills/src/project.rs:503-516`, `crates/stratum-skills/src/edit.rs:684-690`, `deploy/workspace/stratum-workspace-attach.sh:201`).

**Tension (a clash is invisible at attach):** the command comment says the run fails "so that the attach log shows it" (`crates/stratum-skills/src/main.rs:634-635`), but the attach script sends the output to `project.log` under the member's own `.stratum` directory and ends the line with `|| true`, so a member sees no failure unless they read the log (`deploy/workspace/stratum-workspace-attach.sh:198-201`).

**Drift:** the attach script says the projected harness configs "name secrets as" references that each harness expands from its own environment (`deploy/workspace/stratum-workspace-attach.sh:326-327`). The projector expands every reference at projection time and writes the value, because not every harness expands them (`crates/stratum-skills/src/project.rs:12-14`, `crates/stratum-skills/src/profile.rs:285-300`, `crates/stratum-skills/src/check.rs:338-352`). A changed secret reaches a harness file only at the next attach.

## NODE-11.3 States of one settings key

```mermaid
stateDiagram-v2
    [*] --> Free: the key is not in the file
    [*] --> Held: the owner already sets the key
    Free --> Managed: wanted by an applied feature, written with its hash, crates/stratum-skills/src/edit.rs:503
    Held --> Held: wanted, no ledger record, refused as the owner already sets it, crates/stratum-skills/src/edit.rs:505-510
    Managed --> Managed: wanted, value still the recorded hash, rewritten only if it differs, crates/stratum-skills/src/edit.rs:520-539
    Managed --> Held: wanted, owner changed the value, refused and the record dropped, crates/stratum-skills/src/edit.rs:505-512
    Managed --> Free: no longer wanted and still ours, key removed and parents it made pruned, crates/stratum-skills/src/edit.rs:542-546
    Managed --> Held: no longer wanted but changed by the owner, left and no longer managed, crates/stratum-skills/src/edit.rs:547-553
    Held --> Managed: owner deleted the key, written again at the next attach, crates/stratum-skills/src/edit.rs:503
    Free --> Free: nothing wanted and nothing recorded
```

**What it shows.** A settings key is ours exactly when the ledger has a record for it and the value in the file hashes to the recorded value, or to the value that was the record before an interrupted run (`crates/stratum-skills/src/edit.rs:493-499`, `crates/stratum-skills/src/ledger.rs:107-111`). It is written only when it is absent or ours (`crates/stratum-skills/src/edit.rs:503`). A different value means the owner took the key over: the projector reports it, forgets the record and never touches the key again until it is gone (`crates/stratum-skills/src/edit.rs:505-512`). When a key goes away the projector deletes only the parent tables or objects it created for it and only when they are empty then (`crates/stratum-skills/src/edit.rs:557-563`, `crates/stratum-skills/src/ledger.rs:112-118`). The same logic runs over JSON and over Codex's TOML through one trait (`crates/stratum-skills/src/edit.rs:244-253`).

**Why it is this way.** A key written by hash needs no stored copy of the owner's earlier value, because the value is never overwritten (`docs/crates/stratum-skills.md:94`). An owner who deletes a key the projector manages gets it back at the next attach, and keeps it only by giving it a different value (`docs/crates/stratum-skills.md:135`).

**Invariant:** the ledger holds names, hashes and feature names, never an expanded value, so a ledger file leaks no secret (`crates/stratum-skills/src/ledger.rs:5-9`, `crates/stratum-skills/src/ledger.rs:98-130`).

**Invariant:** the key of a setting may not reach into a harness's own server table or Claude Code's `hooks`, and two settings of one feature may not overlap, so a server or hook is never accounted for twice (`crates/stratum-skills/src/profile.rs:917-923`, `crates/stratum-skills/src/profile.rs:1001-1011`).

**Debt:** a lost ledger orphans what was written. Every server and settings key then looks like the owner's and is refused, never updated and never removed; hooks and instruction blocks recover because they are found by hash and by marker (`docs/crates/stratum-skills.md:133`, `crates/stratum-skills/src/edit.rs:505-510`).

**Tension (the ledger is the member's file):** the default ledger path lies under the member's own `.stratum-auth` directory, written by the same user as the projector, so the record of ownership is as editable as the files it protects (`crates/stratum-skills/src/main.rs:136`, `docs/crates/stratum-skills.md:98`). It is an honesty mechanism between the projector and the owner, not a control against the member.

## NODE-11.4 What each kind of entry does with the owner's content

```mermaid
flowchart TB
    subgraph servers["MCP servers, by name"]
        S1["remove every name the ledger lists for this file<br/>crates/stratum-skills/src/edit.rs:206-208"]
        S2["wanted name now in the file: owner's, left alone and reported<br/>crates/stratum-skills/src/edit.rs:211-217"]
        S3["otherwise write it and record name and feature<br/>crates/stratum-skills/src/edit.rs:219-220"]
        S1 --> S2 --> S3
    end
    subgraph hooks["hooks, by event and hash of the group"]
        H1["recorded count per event and group hash<br/>crates/stratum-skills/src/edit.rs:589-594"]
        H2["of equal groups the last ones, up to the count, are ours<br/>crates/stratum-skills/src/edit.rs:617-631"]
        H3["wanted group the owner has byte for byte: left to the owner, not recorded<br/>crates/stratum-skills/src/edit.rs:639-645"]
        H4["ours dropped, wanted appended after the owner's<br/>crates/stratum-skills/src/edit.rs:656-662"]
        H1 --> H2 --> H3 --> H4
    end
    subgraph blocks["instruction blocks, by marker"]
        B1["appended after the owner's text, newlines counted<br/>crates/stratum-skills/src/blocks.rs:56-68"]
        B2["recorded but not wanted: removed with exactly those newlines<br/>crates/stratum-skills/src/blocks.rs:71-84"]
        B3["markers found by first occurrence, the hash is not checked<br/>crates/stratum-skills/src/blocks.rs:42-51"]
        B1 --> B2 --> B3
    end
    subgraph links["skill links, by target"]
        K1["a link into either store that is not wanted is removed<br/>crates/stratum-skills/src/project.rs:761-771"]
        K2["a real directory with a reviewed skill name is moved to retired<br/>crates/stratum-skills/src/project.rs:772-778"]
        K3["wanted skills linked unless something of that name is there<br/>crates/stratum-skills/src/project.rs:780-798"]
        K1 --> K2 --> K3
    end
    S3 ~~~ H1
    H4 ~~~ B1
    B3 ~~~ K1
```

**What it shows.** Servers are removed by name and written again each run, so a changed endpoint reaches an existing workspace; the cost is that a server the owner has edited in place is overwritten, since a server carries no hash (`docs/crates/stratum-skills.md:119`, `docs/crates/stratum-skills.md:132`). Hooks are matched by the sha256 of the group's compact JSON, and two equal groups in one list are told apart only by how many the ledger says were added, which is why `union` keeps the larger count (`crates/stratum-skills/src/edit.rs:587-588`, `crates/stratum-skills/src/ledger.rs:175-183`). A block sits between markers that name its feature, `feature_markers` ends the name with `:begin` or `:end` so one feature's markers are never a prefix of another's, and instruction text containing a stratum marker is refused when the profile is read (`crates/stratum-skills/src/blocks.rs:19-26`, `crates/stratum-skills/src/profile.rs:849-851`). The skills block is replaced in place and is not in the ledger (`crates/stratum-skills/src/blocks.rs:95`, `docs/crates/stratum-skills.md:122`). Skill links are a fourth kind and have no ledger entry at all: a symlink is the projector's own when its target is inside the reviewed store or the member store (`crates/stratum-skills/src/ledger.rs:132-158`, `crates/stratum-skills/src/project.rs:761-768`).

**Why it is this way.** The first version overwrote an owner's server of the same name as a registry server; the rule is now that the owner wins and the refusal is reported, so the previous value never has to be saved and restored (`docs/crates/stratum-skills.md:94`). OpenCode keeps its servers under `mcp.servers`, so its own flat `mcp.<name>` entries are left alone unless a migrated ledger lists them (`crates/stratum-skills/src/edit.rs:730-735`).

**Invariant:** Codex is never given an SSE server, and none is recorded, so a ledger migrated from the first format does not claim names Codex never held (`crates/stratum-skills/src/edit.rs:835`, `crates/stratum-skills/src/ledger.rs:284-298`).

**Debt:** a block's end marker the owner deletes, or a marker the owner quotes in their own text, can make the next run pair the wrong markers and replace the text between them (`crates/stratum-skills/src/blocks.rs:42-51`, `docs/crates/stratum-skills.md:134`).

**Debt:** JSON files the projector rewrites come back with sorted keys, two-space indentation and no trailing newline, including inside the owner's own objects; a harness that rewrites its file in its own order is rewritten at every attach, and the read-modify-write is not safe against that harness writing at the same moment (`crates/stratum-skills/src/edit.rs:773`, `docs/crates/stratum-skills.md:131`).

**Tension (links and retirement sit outside the ledger):** the crate document says a dropped feature returns every file to what it would hold had it never been projected (`docs/crates/stratum-skills.md:86`), and D15 says the projector never edits what it does not own (`docs/design/ADR.md:64`). A real directory in a harness skill folder whose name is a reviewed skill's is moved aside to `<dir>.retired/` with no record, and a link into either store that the owner made themselves is removed as the projector's own (`crates/stratum-skills/src/project.rs:761-778`, `docs/crates/stratum-skills.md:236`).

## NODE-11.5 Features, requirements and contested slots

```mermaid
flowchart TB
    PA["parse: schema string, unknown keys refused, names checked<br/>crates/stratum-skills/src/profile.rs:681-693"]
    LI["literal secret in headers or env refused, by name only<br/>crates/stratum-skills/src/profile.rs:258-270"]
    AN["analyse: slots with several claimants, a key inside another key,<br/>a server name claimed twice, the registry counted as a feature<br/>crates/stratum-skills/src/profile.rs:772-835"]
    RQ["probe each requirement: socket, sidecar, or command on PATH<br/>crates/stratum-skills/src/reach.rs:42-52"]
    HOLD["a socket must accept within 500 ms and stay open 300 ms<br/>crates/stratum-skills/src/reach.rs:54-88"]
    AP{"every requirement answers?"}
    OM["Omitted whole: nothing projected, earlier entries removed,<br/>reason in report and log<br/>crates/stratum-skills/src/project.rs:280-285"]
    OK["Applied: servers, hooks, instruction text, settings claims<br/>crates/stratum-skills/src/project.rs:391-415"]
    VD{"slot verdict"}
    SO["Sole: the one applied claimant writes<br/>crates/stratum-skills/src/project.rs:311-315"]
    OW["Owner: that feature writes, an omitted owner leaves the slot empty<br/>crates/stratum-skills/src/project.rs:316-322"]
    CH["Chain: array values of the applied members, concatenated in order<br/>crates/stratum-skills/src/project.rs:323-341"]
    CL["Clash: nothing written for the slot, the run ends in an error<br/>crates/stratum-skills/src/project.rs:310"]
    PA --> LI --> AN --> RQ --> HOLD --> AP
    AP -- no --> OM
    AP -- yes --> OK
    OK --> VD
    VD --> SO
    VD --> OW
    VD --> CH
    VD --> CL
```

**What it shows.** A profile is checked before anything is written: schema string, feature names, closed lists of harnesses and hook events, a plain dotted path for a setting key, a header or `env` value that must contain a `NAME` reference, and instruction text for Claude Code and Codex only (`crates/stratum-skills/src/profile.rs:684-686`, `crates/stratum-skills/src/profile.rs:884-889`, `crates/stratum-skills/src/profile.rs:861-865`). The name `registry` is reserved for the MCP registry, which counts as an implicit feature with no requirements, and the server name `servers` is refused in a profile and in the registry (`crates/stratum-skills/src/profile.rs:949-951`, `crates/stratum-skills/src/profile.rs:966-973`, `crates/stratum-skills/src/check.rs:309-313`). A socket requirement is met only when the connection is accepted and then not closed straight away, because the sidecar relay accepts first and drops the client when its upstream is down (`crates/stratum-skills/src/reach.rs:4-15`). Requirements are probed one after another, so a feature costs at most 800 ms for each (`crates/stratum-skills/src/reach.rs:16-19`). An unset environment name does not omit a feature; it is reported (`crates/stratum-skills/src/project.rs:274-279`). The shipped workhorse profile uses this: the feature `shared-memory` requires the hub's socket and the feature `floor-recorder` requires nothing, so it is projected while the memory socket is down (`deploy/workhorse/profile.toml:54-56`, `deploy/workhorse/profile.toml:78`).

**Why it is this way.** A profile that held a literal key would put it in a file in the repository of whoever authors profiles, so the validation refuses a literal and the report names variables only when they are unset (`crates/stratum-skills/src/profile.rs:258-270`, `docs/crates/stratum-skills.md:88`). An omitted owner leaves its slot empty and no other claimant takes it over, so a service outage never changes which feature's value a harness sees (`docs/crates/stratum-skills.md:93`).

**Invariant:** a settings slot with several claimants and no `[[resolve]]` is a clash and nothing is written for it, what was written before is removed, and a key lying inside another feature's key is a clash no resolution can settle (`crates/stratum-skills/src/profile.rs:776-790`, `crates/stratum-skills/src/profile.rs:796-812`).

**Invariant:** an MCP server name has one owner. A name defined by two features, the registry included, is contested and projected for neither (`crates/stratum-skills/src/profile.rs:826-834`, `crates/stratum-skills/src/project.rs:381-396`).

**Tension (two probes for one question):** whether a service answers is judged by the strict probe above for a feature's `requires`, yet whether a skill's sidecar is there is judged by a bare connect that is dropped at once, which the relay's accept-then-drop would pass (`crates/stratum-skills/src/reach.rs:54-88`, `crates/stratum-skills/src/check.rs:241-247`). A skill's `requires_mcp` is probed by `check` and not by `serve` or `project` (`crates/stratum-skills/src/check.rs:143-147`, `crates/stratum-skills/src/main.rs:577-585`, `crates/stratum-skills/src/serve.rs:206-230`), so one skill can be unavailable in the check report and offered by search.

## NODE-11.6 Making the reviewed store

```mermaid
flowchart TB
    AU["audit: commands, MCP names, hosts, credential variables, by pattern<br/>crates/stratum-skills/src/audit.rs:86-178"]
    RV["a person reviews the candidates into catalogue.toml<br/>deploy/skills/catalogue.toml:1-14"]
    LD["load: names valid and unique, a merge names a carried skill<br/>crates/stratum-skills/src/catalogue.rs:65-93"]
    CA{"action keep or adapt?"}
    NC["merge or drop: not carried, listed as skipped<br/>crates/stratum-skills/src/build.rs:130-140"]
    SG["stage: needs SKILL.md, walk skipping dotfiles and files over 64 MiB<br/>crates/stratum-skills/src/build.rs:188-198"]
    RW["rewrite memory tool names and skill paths to Stratum equivalents<br/>crates/stratum-skills/src/build.rs:399-415"]
    AX["annotate: provenance and requires_ lines in the front matter<br/>crates/stratum-skills/src/build.rs:419-453"]
    DG["digest over sorted path, mode, length and bytes<br/>crates/stratum-skills/src/build.rs:522-533"]
    BK{"stage failed?"}
    SK["skip: reported on standard error, exit 0<br/>crates/stratum-skills/src/build.rs:148-155"]
    ST["strict: stop at the first, write no index<br/>crates/stratum-skills/src/build.rs:156"]
    PL["place: tree files 0444, link swapped by rename<br/>crates/stratum-skills/src/build.rs:208-221"]
    EG["egress-allowlist.txt from every carried skill's hosts<br/>crates/stratum-skills/src/build.rs:164-176"]
    IX["index.json replaced by rename<br/>crates/stratum-skills/src/build.rs:250-257"]
    AU --> RV --> LD --> CA
    CA -- no --> NC
    CA -- yes --> SG --> RW --> AX --> DG --> BK
    BK -- yes --> SK
    BK -- yes --> ST
    BK -- no --> PL --> EG --> IX
```

**What it shows.** `audit` records candidates and refuses nothing; `build` applies no audit, and its requirements are copied from the reviewed catalogue, not derived (`crates/stratum-skills/src/audit.rs:7-9`, `docs/crates/stratum-skills.md:159`, `docs/crates/stratum-skills.md:171`). Each carried skill is copied without dotfiles, `__pycache__` or a file over 64 MiB, its text files are rewritten, and its front matter gains the store's own keys (`crates/stratum-skills/src/build.rs:306-322`, `crates/stratum-skills/src/build.rs:346-352`). The digest covers path, mode, length and bytes, so the same input always gives the same address and an edited skill never shadows an approved one (`crates/stratum-skills/src/build.rs:17-19`). The tree is written to a temporary name and renamed into place, then the link is swapped by a rename, then the index, so a reader sees the old tree or the new one and never part of one (`crates/stratum-skills/src/build.rs:535-557`, `crates/stratum-skills/src/build.rs:213-221`). A broken skill, one with no `SKILL.md` or that cannot be walked or read, is left out and the rest are built; `--strict` fails at the first (`crates/stratum-skills/src/build.rs:42-47`, `docs/crates/stratum-skills.md:157`).

**Why it is this way.** A node must be able to build a store when one skill's source has gone missing, so the default is to skip and say so; a pipeline that must not ship a short store uses `--strict` or reads standard error, because exit status 0 no longer means every catalogued skill was carried (`docs/crates/stratum-skills.md:266`). The meta skills are a separate catalogue fragment because `build` takes one catalogue and one source directory (`docs/multi-repo-workspaces.md:99`).

**Invariant:** a skill name is one plain path component of at most 64 bytes that starts with an ASCII letter or digit and is not `sha256`, `index.json` or `egress-allowlist.txt`, since it becomes a link in the store's top directory (`crates/stratum-skills/src/catalogue.rs:100-128`).

**Debt:** `build` writes no report file, so a skipped skill is on standard error only, and a skipped skill's link and tree from an earlier build into the same output directory stay on disk, unindexed (`docs/crates/stratum-skills.md:157`, `docs/crates/stratum-skills.md:266`).

**Debt:** the audit's candidates are guesses by regular expression. A command a skill only mentions makes it look unavailable, and a command it needs but does not name in a shell line makes it look available (`docs/crates/stratum-skills.md:261`, `crates/stratum-skills/src/audit.rs:297-329`).

## NODE-11.7 Adding a skill on the node, and finding it

```mermaid
sequenceDiagram
    participant MB as Member or tool
    participant AD as add
    participant SG as Stage
    participant MS as Member store
    participant SV as serve
    participant AG as Agent harness
    MB->>AD: add DIR with an optional name (crates/stratum-skills/src/main.rs:516-532)
    AD->>AD: name rule, reviewed index must read, a reviewed name is refused (crates/stratum-skills/src/member.rs:250-255)
    AD->>SG: stated requirements, else audit candidates, then stage as a member (crates/stratum-skills/src/member.rs:259-261)
    SG-->>AD: a link leaving the directory or a file over 64 MiB refuses the skill (crates/stratum-skills/src/build.rs:297-322)
    AD->>MS: exclusive flock on the member store lock file (crates/stratum-skills/src/member.rs:263)
    AD->>AD: refuse only if larger than now and over a limit, exit 3 (crates/stratum-skills/src/member.rs:339-372)
    AD->>MS: place tree, swap link, write index, delete the orphaned tree (crates/stratum-skills/src/member.rs:300-316)
    loop at most every 30 seconds while serving
        SV->>MS: read the member index again if its text changed (crates/stratum-skills/src/serve.rs:179-193)
    end
    AG->>SV: skills_search (crates/stratum-skills/src/serve.rs:236-283)
    SV-->>AG: ranked by TF-IDF, available only, origin on each (crates/stratum-skills/src/serve.rs:261-281)
    AG->>SV: skills_load by name (crates/stratum-skills/src/serve.rs:285-300)
    SV-->>AG: a member skill starts with the unreviewed notice (crates/stratum-skills/src/serve.rs:323-334)
```

**What it shows.** `add` goes through the same reading, rewriting and addressing as `build`, but with a stricter intake: a link that leaves the skill directory or a file over 64 MiB refuses the whole skill, and the provenance and requirement keys the author wrote are replaced (`crates/stratum-skills/src/build.rs:51-60`, `crates/stratum-skills/src/build.rs:337-340`). Requirements come from the front matter where stated, as a one-line list of plain names, and otherwise from the audit; sidecars cannot be found by the audit and are empty unless stated (`crates/stratum-skills/src/member.rs:427-461`, `docs/crates/stratum-skills.md:171`). The size rule refuses an `add` only when it would leave the store both larger than it is and over a limit, measured under the lock, so a store already over a lowered limit can still have a skill replaced by a smaller one (`crates/stratum-skills/src/member.rs:336-338`, `docs/crates/stratum-skills.md:190-192`). `skills_search` leaves out skills that cannot work here unless asked, and availability is recomputed at most every 30 seconds, so a sidecar that goes away takes its skills out of discovery without a restart (`crates/stratum-skills/src/serve.rs:45`, `crates/stratum-skills/src/serve.rs:196-234`). The host run at alpha.17 found an added skill by search, and found it again after a worker restart (`docs/evidence/step-4b/alpha17-host-run.md:26`).

**Why it is this way.** A skill made on the node must be findable at once but must not pass for a reviewed one, so the index entry carries `origin` and the reader decides origin from the store it came from (`crates/stratum-skills/src/layer.rs:9-10`, `crates/stratum-skills/src/layer.rs:137`). Linking into a harness's own skill folder is off unless the profile says `[skills] member = "link"`, because a harness loads a linked skill itself, without the notice that `skills_load` adds (`crates/stratum-skills/src/profile.rs:470-486`, `docs/crates/stratum-skills.md:225`).

**Invariant:** a member skill whose name is a reviewed skill's is hidden and listed under `clashes`, and an index entry that names a requirement which is not a plain name is left out, because the member index is a file the member can write and its strings go on to probes and reports (`crates/stratum-skills/src/layer.rs:113-116`, `crates/stratum-skills/src/layer.rs:117-129`).

**Invariant:** an unreadable or unparseable member index is noted and ignored, so a file a member can write cannot take the reviewed skills out of discovery (`crates/stratum-skills/src/layer.rs:83-103`).

**Tension (the size limit is the member's own flag):** the limits are read by the `add` the member runs, from that member's command line and environment, and the member can write the directory without `add`, so they stop an honest author in a loop and not a member who means to fill the host (`crates/stratum-skills/src/main.rs:266-293`, `docs/crates/stratum-skills.md:202`, `docs/crates/stratum-skills.md:262`).

**Open:** whether the attach script's `check` and `project` see `STRATUM_SKILLS_MEMBER_STORE` on a real node has been tested only by setting the variable for the binary. The host record covers a skill found by search, the link under an opt-in profile, none under the shipped profile, and a refusal past a lowered limit; "the harness lists it" was not run for want of a harness (`docs/crates/stratum-skills.md:273`, `docs/expectations/step-4b-profile.md:119`).

## NODE-11.8 Trust boundary, what a workspace may write and what the projector owns

```mermaid
flowchart TB
    subgraph fixed["fixed by the node, not writable from the workspace"]
        RO["read-only root filesystem, user 65532, no capabilities, no network<br/>crates/stratum-runner/src/profile.rs:507-511"]
        RG["registry and profile in the image under /etc/stratum<br/>deploy/workspace/stratum-workspace-attach.sh:52-53"]
        RV["reviewed store bind-mounted read-only at /run/skills<br/>crates/stratum-runner/src/profile.rs:600-606"]
    end
    subgraph member["the member's side, one user for member, agent and projector"]
        MSD["member store, read-write mount, path in an environment variable<br/>crates/stratum-runner/src/profile.rs:635-641"]
        OWN["harness files: servers, hooks, settings and text the owner wrote<br/>crates/stratum-skills/src/project.rs:639-646"]
        LED["the ledger, beside the harness configs<br/>crates/stratum-skills/src/main.rs:136"]
    end
    subgraph pj["the projector may change, and nothing else"]
        MINE["entries the ledger lists, marker blocks, links into the two stores<br/>crates/stratum-skills/src/project.rs:50-60"]
        EXP["expanded variable values, written into 0600 harness files only<br/>crates/stratum-skills/src/project.rs:816-823"]
    end
    RO --> RG --> RV
    RV --> MINE
    RG --> MINE
    MSD --> MINE
    OWN --> MINE
    LED --> MINE
    MINE --> EXP
```

**What it shows.** Nothing the administrator fixes can be changed from inside the workspace: the root filesystem is read-only, the registry and profile are files in the image, and the reviewed store is a read-only bind mount (`crates/stratum-runner/src/profile.rs:507-511`, `crates/stratum-runner/src/profile.rs:600-606`). What the member side holds is writable by one user, who is also the agent and the user the projector runs as: the home's harness files, the ledger, and the member store, which the runner mounts read-write outside `/workspace` so a job granted the slot never sees it and names to the tools through one environment variable (`crates/stratum-runner/src/profile.rs:331-336`, `crates/stratum-runner/src/profile.rs:531-540`, `crates/stratum-runner/src/profile.rs:635-641`). The projector's authority over that side is limited by convention to what the ledger records, markers it wrote and links into the stores. Secrets enter harness files by value: a profile may only name them, the registry keeps its own rules, and every referenced value is read from the environment at projection time (`crates/stratum-skills/src/profile.rs:258-270`, `crates/stratum-skills/src/check.rs:338-352`). The floor tier, the instruction file that every session loads, is applied by the runner as a read-only mount, and no projector target lies at its path (`docs/design/ADR.md:62`, `crates/stratum-skills/src/ledger.rs:55-64`).

**Why it is this way.** D15 splits what the runner can do when it creates a container, which a non-root process on a read-only image cannot, from what a projector can do each attach, so a feature that needs code at attach time is a trigger to revisit the design (`docs/design/ADR.md:62`, `docs/design/ADR.md:75`). A member store has to be writable by the member's own tools, and a member skill is untrusted every time it is read, so the guarantees are placed in the readers, not in `add` (`docs/crates/stratum-skills.md:254`).

**Invariant:** what holds whatever the member store contains is that a member skill cannot replace or pass as a reviewed one in `serve`, `check` or `project`, is never Tier 0, adds nothing to the egress allowlist because only `build` writes that file, and loads with the notice (`crates/stratum-skills/src/layer.rs:113-116`, `crates/stratum-skills/src/layer.rs:137-138`, `crates/stratum-skills/src/build.rs:164-176`, `docs/crates/stratum-skills.md:254`).

**Invariant:** `add` and `remove` can only reach the member store: `remove` takes the member path alone and `add` refuses a reviewed skill's name, so neither can touch the reviewed store (`crates/stratum-skills/src/member.rs:253-255`, `crates/stratum-skills/src/member.rs:382`).

**Tension (the opt-in is the administrator's by convention):** the crate document says the profile is the node administrator's file and the shipped workhorse profile does not set `member = "link"` (`docs/crates/stratum-skills.md:225`). The `--profile` flag of `project` takes any path, and the member runs the same binary as the same user, so a member can link their own unreviewed skills into their own harness folders (`crates/stratum-skills/src/main.rs:139-142`, `crates/stratum-skills/src/project.rs:742-750`). A member who wants a skill of their own in a harness folder can already keep a real directory there, which the projector does not touch (`docs/crates/stratum-skills.md:236`).

**Open:** the same user writes the harness files, the ledger and the member store, so the projector cannot tell an owner's edit from an agent's. The expectation that each of the four harnesses starts and lists the projected servers is a host case with no passing record (`docs/expectations/step-4b-profile.md:46`, `docs/evidence/step-4b/alpha17-host-run.md:20`).
