---
id: PUB-02
title: stratum-node-config, the schema, preview and public hash
area: stratum
governing: [../stratum/docs/expectations/step-1.md, ../stratum/docs/expectations/step-2.md, ../stratum/docs/expectations/step-3a.md, ../stratum/docs/design/ADR.md]
adrs: [D02, D08, D14]
sources:
  - ../stratum/crates/stratum-node-config/src/lib.rs
  - ../stratum/crates/stratum-node-config/src/schema.rs
  - ../stratum/crates/stratum-node-config/src/document.rs
  - ../stratum/crates/stratum-node-config/src/config.rs
  - ../stratum/crates/stratum-node-config/src/edit.rs
  - ../stratum/crates/stratum-node-config/src/public.rs
  - ../stratum/crates/stratum-node-config/src/value.rs
  - ../stratum/crates/stratum-node-config/src/rules.rs
  - ../stratum/crates/stratum-node-config/src/recipient.rs
  - ../stratum/crates/stratum-node-config/src/seed.rs
  - ../stratum/crates/stratum-node-config/src/error.rs
  - ../stratum/crates/stratum-node-config/Cargo.toml
  - ../stratum/crates/stratum-controller/src/backup.rs
  - ../stratum/crates/stratum-signer/src/backup.rs
  - ../stratum/crates/stratum-controller/src/api/gate.rs
  - ../stratum/crates/stratum-controller/src/api/members.rs
  - ../stratum/crates/stratum-controller/src/quota.rs
  - ../stratum/crates/stratum-controller/src/server.rs
  - ../stratum/crates/stratum-store/src/lifecycle.rs
  - ../stratum/docs/expectations/step-1.md
  - ../stratum/docs/expectations/step-2.md
  - ../stratum/docs/expectations/step-3a.md
  - ../stratum/docs/expectations/step-3b.md
  - ../stratum/docs/design/ADR.md
  - ../stratum/docs/reviews/step-1-code-review-round-3b.md
verified_commit: 7b9c652
frozen: "2026-12-20. Stratum now maintains its own, newer diagram corpus in its repository (`DreamLab-AI/stratum`, `docs/diagrams/`); this topic records Stratum at its stamped commit and is no longer maintained or re-stamped here. Current equivalent there: `docs/diagrams/node/03-node-configuration.md` (ND-03)."
---

> Historical snapshot at `7b9c652`. See the [Stratum diagram index](README.md) for current workspace and federation coverage.
## For developers

`stratum-node-config` owns `stratum.toml`: one static schema table from which validation, the commented seed document, the typed `Config`, the public view and the serialised schema served over HTTP are all derived (`crates/stratum-node-config/src/lib.rs:9`). It also owns the change preview (a comment-preserving edit, a unified diff and a structured change list) and the public-configuration hash that `/readyz` reports. It is published, and the contract keeps it pure: "no network, no filesystem, no secret resolution" (`docs/expectations/step-1.md:20`). Its dependencies say the same: `bech32`, `serde`, `sha2`, `similar`, `thiserror` and `toml_edit` only (`crates/stratum-node-config/Cargo.toml:24`).

Read this topic to know which fields exist in schema version 1 (eighteen, ten from Step 1 and eight added by Steps 2 and 3a without a new schema version) and when each takes effect, how a document is validated, how a preview edits text without losing comments or line endings, what goes into the public hash, and why the recipient limit is the same number in two crates.

The crate is used on both sides of the wire. The controller validates and previews against stored revisions; the CLI recomputes the preview locally during `stratum setup` and refuses unless the node's text matches byte for byte (`docs/expectations/step-1.md:108`). That makes preview's determinism part of the security design, not a convenience.

The two Step 3a fields are both live: `membership.removal_grace_days` and `limits.pod_bytes_per_tenant`, with `Config::removal_grace` and `Config::is_over_quota` as the one definition of each derived value (`docs/expectations/step-3a.md:137`, `crates/stratum-node-config/src/config.rs:252`, `crates/stratum-node-config/src/config.rs:349`). Step 3b-1 adds no field: its configuration items belong to the isolated-work half (`docs/expectations/step-3b.md:560`).

Not covered: how the controller stores revisions, decides activation from apply classes, or projects the file to disk (NODE-01, NODE-03); the CLI's change parsing (PUB-03); how the controller measures pods and the store fixes the removal grace (FLOW-04).

## For the business

This library is the single definition of what a node can be configured to do. The setup page, the command-line tool and the node itself all read the same table, so a setting cannot exist in one place and be missing in another, and every setting comes with a description, a default and a statement of whether it takes effect at once, after a restart or only after redeployment.

Before anything is changed, the operator sees exactly what will change: the edited file with their comments intact, a line-by-line difference, and a list of affected settings with any reference to a stored secret blanked out. Nothing is written by looking.

The node publishes a fingerprint of its effective configuration. It changes whenever any setting changes, except references to secrets, so an outside observer can tell two nodes are configured identically without learning where their secrets are kept. The public web address, the member limits, the invitation lifetime, the removal grace and the per-member storage limit are all read by the node. Two settings are accepted and validated but nothing acts on them: the pod administration key reference, which is kept only so that older documents stay valid, and federation.

## PUB-02.1 The public surface

```mermaid
classDiagram
    class Schema {
        +version() schema.rs:331
        +fields() schema.rs:336
        +field() schema.rs:343
        +seed_text() seed.rs:39
    }
    class FieldDescriptor {
        +path()
        +value_type()
        +default_value()
        +description()
        +apply_class()
        +validate() schema.rs:270
    }
    class ConfigDocument {
        +parse() document.rs:79
        +text()
        +config() document.rs:124
        +public_config() document.rs:130
        +public_hash() document.rs:136
    }
    class Config {
        typed getters, infallible
        +removal_grace() config.rs:240
        +is_over_quota() config.rs:286
        config.rs:53
    }
    class Preview {
        +text()
        +diff()
        +changes()
        +strictest_apply_class() edit.rs:209
        +errors()
        +into_document() edit.rs:230
    }
    class FieldChange {
        +path()
        +apply_class()
        +old()
        +new_value()
        +is_redacted() edit.rs:142
    }
    class PublicConfig {
        +canonical_text() public.rs:106
        +hash() public.rs:125
        Serialize only
    }
    class PublicHash {
        +to_hex() public.rs:189
        Serialize only
    }
    Schema --> FieldDescriptor : one per field
    ConfigDocument --> Config : effective values
    ConfigDocument --> PublicConfig : minus secret refs
    PublicConfig --> PublicHash : versioned SHA-256
    Preview --> FieldChange : schema order
    Preview --> ConfigDocument : when valid
```

**What it shows.** The exported types (`crates/stratum-node-config/src/lib.rs:79`). A `ConfigDocument` can only be obtained by parsing or from a valid preview, so holding one proves the text passed every rule (`crates/stratum-node-config/src/document.rs:29`).

**Why it is this way.** ADR D02 requires one versioned TOML owned by one semantic validator shared by the setup UI, the CLI and boot (`docs/design/ADR.md:8`), and E1.2 requires every field to carry a type, default, description and apply class read from one table (`docs/expectations/step-1.md:44`).

**Tension (E1.17 vs code):** E1.17 asks the published crates for "matching `Deserialize`" on invariant-carrying types (`docs/expectations/step-1.md:59`), but `PublicConfig` and `PublicHash` derive or implement `Serialize` only (`crates/stratum-node-config/src/public.rs:38`, `crates/stratum-node-config/src/public.rs:211`); the round 3b review recorded this and rated it low because the types are output-only (`docs/reviews/step-1-code-review-round-3b.md:114`).

**Invariant:** `ConfigDocument`'s `Debug` shows the typed config and public hash, never the raw text, and `SecretRef`'s `Debug` is redacted (`crates/stratum-node-config/src/document.rs:143`, `crates/stratum-node-config/src/config.rs:31`).

## PUB-02.2 Schema version 1, grouped by apply class

> **Superseded** by PUB-02.8 at ba06669 (frozen at d93cefc).

```mermaid
flowchart TB
    subgraph LIVE["live: takes effect in the running node"]
        L1["node.name, default stratum<br/>schema.rs:426"]
        L2["backup.age_recipients, default empty<br/>schema.rs:479"]
        L3["federation.egress_enabled, default false<br/>schema.rs:502"]
        L4["limits.max_outstanding_challenges,<br/>1 to 64, default 16<br/>schema.rs:523"]
    end
    subgraph RESTART["restart: at the next controller start"]
        R1["listen.address, loopback only,<br/>default port 7460<br/>schema.rs:448"]
        R2["storage.state_dir<br/>schema.rs:458"]
        R3["storage.backup_dir<br/>schema.rs:469"]
        R4["secrets.pod_admin_key_ref, a secret reference<br/>schema.rs:491"]
        R5["limits.max_body_bytes,<br/>1024 to 1048576, default 262144<br/>schema.rs:511"]
    end
    subgraph REDEPLOY["redeploy: after the deployment is rebuilt"]
        D1["node.canonical_origin, https origin or empty<br/>schema.rs:436"]
    end
    LIVE --> RESTART --> REDEPLOY
```

**What it shows.** All ten fields of schema version 1 (`crates/stratum-node-config/src/schema.rs:16`), ordered by `ApplyClass`, whose variants run from least to most disruptive so the strictest class of a change set is their maximum (`crates/stratum-node-config/src/schema.rs:40`).

**Why it is this way.** The contract's apply classes are `live`, `restart` and `redeploy` (`docs/expectations/step-1.md:44`). A document must carry `schema_version = 1` and any other value is refused (`crates/stratum-node-config/src/document.rs:237`), which is the "newer on-disk version refuses to start" rule from the versioned-formats choice (`docs/expectations/step-1.md:37`).

**Drift (schema description vs contract):** the field description says `storage.state_dir` is the "directory holding the node's store, keystore and bootstrap token" (`crates/stratum-node-config/src/schema.rs:461`), but the contract records that the field has no effect in Step 1 and `--state-dir` is authoritative (`docs/expectations/step-1.md:117`); the description, which the setup page and `stratum config schema` both show, does not say so.

**Open:** `node.canonical_origin`, `secrets.pod_admin_key_ref` and `federation.egress_enabled` are validated and carry apply classes (`crates/stratum-node-config/src/schema.rs:444`, `crates/stratum-node-config/src/schema.rs:499`, `crates/stratum-node-config/src/schema.rs:508`), but the public origin, pods and federation are out of scope for Step 1 (`docs/expectations/step-1.md:26`) and no Step 1 binary reads their getters (`crates/stratum-node-config/src/config.rs:133`, `crates/stratum-node-config/src/config.rs:163`, `crates/stratum-node-config/src/config.rs:168`). Should an apply that changes them report a class that promises an effect?

## PUB-02.3 Validating a document

```mermaid
flowchart TB
    T["stratum.toml text<br/>document.rs:79"]
    SZ{"longer than 256 KiB?<br/>document.rs:80"}
    TL["TooLarge, unparsed<br/>document.rs:81"]
    PT["parse TOML, a syntax error<br/>reports line and column only<br/>document.rs:157"]
    SV["schema_version must equal 1<br/>document.rs:228"]
    UK["unknown tables and keys<br/>document.rs:252"]
    FL["per field: absent takes default,<br/>wrong type, range, field rule<br/>document.rs:194"]
    XF["cross-field: state_dir and backup_dir<br/>distinct and not nested<br/>document.rs:306"]
    ER{"any error?<br/>document.rs:94"}
    BAD["ValidationErrors, every problem found<br/>error.rs:98"]
    OK["ConfigDocument: text, values, Config<br/>document.rs:105"]
    T --> SZ
    SZ -- "yes" --> TL
    SZ -- "no" --> PT --> SV --> UK --> FL --> XF --> ER
    ER -- "yes" --> BAD
    ER -- "no" --> OK
```

**What it shows.** Parsing collects every error rather than the first, except a syntax error, which is reported alone because nothing else can be checked (`crates/stratum-node-config/src/document.rs:58`). Field rules include a loopback-only listen address (`crates/stratum-node-config/src/rules.rs:117`) and absolute normalised paths (`crates/stratum-node-config/src/rules.rs:127`).

**Why it is this way.** Unknown config fields are rejected by the contract (`docs/expectations/step-1.md:37`), and E1.3 requires preview to report "every validation error" (`docs/expectations/step-1.md:45`). The size bound keeps parse, diff and validation small for an HTTP caller sending an oversized body (`crates/stratum-node-config/src/document.rs:19`).

**Invariant:** a syntax error never quotes the input: the parser's own description is dropped because it can contain a secret-reference value (`crates/stratum-node-config/src/document.rs:155`, `crates/stratum-node-config/src/document.rs:162`).

**Invariant:** a cross-field conflict is reported only when both directories are individually valid, so one bad path is reported once (`crates/stratum-node-config/src/document.rs:297`).

## PUB-02.4 Preview: from base text and changes to a report

```mermaid
flowchart TB
    IN["base text, changes<br/>edit.rs:344"]
    RS["resolve each path in the schema,<br/>unknown or duplicate path is an error<br/>edit.rs:348"]
    SO["sort into schema order<br/>edit.rs:360"]
    PB["size check, parse base, analyse<br/>the base need only parse, not validate<br/>edit.rs:368"]
    LP["for each change: skip if effective value unchanged,<br/>else set value keeping decoration<br/>edit.rs:374"]
    FC["FieldChange, secret refs replaced by redacted<br/>edit.rs:378"]
    TX{"any change took effect?<br/>edit.rs:381"}
    SAME["base returned verbatim<br/>edit.rs:382"]
    LE["re-serialise with the base's line ending<br/>edit.rs:384"]
    DF["unified diff of base and new text<br/>edit.rs:389"]
    VA["parse and validate the result,<br/>errors listed, document if valid<br/>edit.rs:390"]
    OUT["Preview: text, diff, changes,<br/>strictest class, errors<br/>edit.rs:397"]
    IN --> RS --> SO --> PB --> LP --> FC --> TX
    TX -- "no" --> SAME --> DF
    TX -- "yes" --> LE --> DF
    DF --> VA --> OUT
```

**What it shows.** Preview is a pure function of its arguments (`crates/stratum-node-config/src/edit.rs:262`). It edits only values in place, appends missing fields and tables, and drops a change that leaves the effective value (defaults counted) unchanged (`crates/stratum-node-config/src/edit.rs:268`).

**Why it is this way.** E1.3: preview writes no state and does no filesystem, network or secret-resolution work (`docs/expectations/step-1.md:45`); E1.6: an edit preserves comments and key order (`docs/expectations/step-1.md:48`). Accepting an invalid but parseable base lets a preview repair a broken document (`crates/stratum-node-config/src/edit.rs:282`).

**Invariant:** the structured change list never holds a secret reference: a secret-reference field's old and new values are replaced with `<redacted>` when the entry is built (`crates/stratum-node-config/src/edit.rs:108`), while the text diff stays faithful and shows the reference, as the contract change for preview records (`docs/expectations/step-1.md:95`).

**Invariant:** the claim's `config_sha256` is the SHA-256 of exactly the `text` this function returns (`docs/expectations/step-1.md:144`), and the CLI recomputes it locally (`docs/expectations/step-1.md:108`), so the same base and changes must yield the same bytes on both machines (`crates/stratum-node-config/src/edit.rs:263`).

**Open:** the contract says the client and daemon "must ship the same `stratum-node-config` version" for that recomputation to match (`docs/expectations/step-1.md:108`), but `SCHEMA_VERSION` only changes with the field table (`crates/stratum-node-config/src/schema.rs:16`); a release that changed editing or diff output without changing the schema would make every `stratum setup` against a mismatched node refuse. Nothing here exposes an editing-format version to compare.

## PUB-02.5 Line endings and list edits

```mermaid
flowchart TB
    F["first line break of the base<br/>edit.rs:415"]
    C{"ends with CR LF?<br/>edit.rs:417"}
    CR["CrLf"]
    LF["Lf, also when the base has no break"]
    FOLD["fold every CR LF to LF<br/>edit.rs:432"]
    EXP["expand every LF to CR LF<br/>edit.rs:439"]
    F --> C
    C -- "yes" --> CR --> FOLD --> EXP
    C -- "no" --> LF --> FOLD
    subgraph LIST["editing a string list in place<br/>edit.rs:516"]
        M["match new elements to old by value,<br/>first unmatched equal element wins<br/>edit.rs:500"]
        K["survivors keep their own comments once,<br/>removed elements take theirs with them<br/>edit.rs:301"]
        U["an unchanged list is byte-identical<br/>edit.rs:310"]
    end
```

**What it shows.** Every edited document keeps one line ending, chosen by its first line break; inside a list, comments travel with the element they sit above.

**Why it is this way.** A contract change from the round 3 review: any edit to a CRLF document used to rewrite it with LF (`docs/expectations/step-1.md:111`). `toml_edit` writes LF after everything it emits, so the crate normalises after the fact; a carriage return can only appear in valid TOML as part of CRLF, and no string field accepts a line break, so values cannot change (`crates/stratum-node-config/src/edit.rs:424`).

**Debt:** a base that mixes line endings has its unedited lines rewritten with the ending of its first break, so its diff shows lines the operator did not touch (`crates/stratum-node-config/src/edit.rs:277`); a preview with no effective change returns the base verbatim instead (`crates/stratum-node-config/src/edit.rs:279`).

## PUB-02.6 The public configuration and its hash

```mermaid
flowchart TB
    EFF["effective values in schema order,<br/>defaults filled<br/>public.rs:45"]
    DROP["drop every secret-reference field<br/>public.rs:49"]
    SORT["sort by dotted path, byte order<br/>public.rs:52"]
    CAN["canonical text: schema_version line,<br/>then one path = value line per field<br/>public.rs:107"]
    ENC["fixed value encoding, no TOML library,<br/>controls as backslash-u escapes<br/>value.rs:131"]
    PRE["prefix line stratum.public-config.v1<br/>public.rs:127"]
    H["SHA-256, 64 lowercase hex<br/>public.rs:129"]
    EFF --> DROP --> SORT --> CAN --> PRE --> H
    ENC --> CAN
```

**What it shows.** The hash `/readyz` reports is SHA-256 over a version line followed by a canonical text that is built by this crate's own encoder, not by `toml_edit`, so a TOML library upgrade cannot move it.

**Why it is this way.** E1.13 defines the hash as SHA-256 over the version line followed by the canonical TOML of the effective config with defaults filled and secret-reference fields removed, with the canonical form defined in this crate (`docs/expectations/step-1.md:55`); the version line was added by a contract change so a later format cannot collide with an old hash (`docs/expectations/step-1.md:94`).

**Invariant:** changing a secret reference never changes the hash, and changing any other effective value, the schema version or a default a document relies on always does (`crates/stratum-node-config/src/public.rs:122`); defaults are included because the view is built from effective values (`crates/stratum-node-config/src/document.rs:130`).

**Invariant:** no encoded value contains a raw newline and every string is delimited and escaped, so distinct configurations give distinct canonical texts (`crates/stratum-node-config/src/public.rs:93`, `crates/stratum-node-config/src/value.rs:156`).

## PUB-02.7 Backup recipients: post-quantum only, at most 32

```mermaid
flowchart TB
    L["backup.age_recipients list<br/>rules.rs:174"]
    N{"more than 32 entries?<br/>rules.rs:176"}
    TM["must hold at most 32, found n<br/>rules.rs:177"]
    E["each entry: check_post_quantum<br/>recipient.rs:101"]
    CL{"hrp age?<br/>recipient.rs:107"}
    CLR["classical recipient refused<br/>recipient.rs:109"]
    PQ{"hrp age1pq and lowercase?<br/>recipient.rs:114"}
    DEC["Bech32 checksum with no length cap,<br/>zero padding, 1216-byte X-Wing key<br/>recipient.rs:125"]
    CFG["config limit 32<br/>schema.rs:36"]
    SIG["signer limit 32<br/>crates/stratum-signer/src/backup.rs:26"]
    AS["build fails if the two differ<br/>crates/stratum-controller/src/backup.rs:17"]
    L --> N
    N -- "yes" --> TM
    N -- "no" --> E --> CL
    CL -- "yes" --> CLR
    CL -- "no" --> PQ --> DEC
    CFG --> AS
    SIG --> AS
```

**What it shows.** Recipients are checked structurally without depending on `age`: the count first, then each entry's prefix, case, checksum, padding and payload length (`crates/stratum-node-config/src/recipient.rs:3`). The count limit is a separate constant in this crate and in the signer, held equal by a compile-time assertion in the controller.

**Why it is this way.** ADR D14 permits only post-quantum hybrid `age` recipients for the keystore archive (`docs/design/ADR.md:46`), and a contract change made the field enforce it (`docs/expectations/step-1.md:96`). The cap of 32 was added after the round 3 review found that a longer list validated and then failed every backup (`docs/expectations/step-1.md:106`). Validation messages never contain the recipient string (`crates/stratum-node-config/src/recipient.rs:52`).

**Invariant:** the configuration cannot accept a recipient list the signer will refuse: `stratum_node_config::MAX_BACKUP_RECIPIENTS == stratum_signer::MAX_BACKUP_RECIPIENTS` is a `const` assertion (`crates/stratum-controller/src/backup.rs:18`), and the signer refuses more than its limit at encryption time (`crates/stratum-signer/src/backup.rs:157`).

**Debt:** a structurally valid recipient can still be unusable: this crate cannot check that the ML-KEM coefficients are reduced or that the X25519 point is not of low order, so such a key passes validation and fails only when the first backup is attempted (`crates/stratum-node-config/src/recipient.rs:15`).

## PUB-02.8 Schema version 1 at Step 3a, by section

```mermaid
flowchart TB
    subgraph NODE["node"]
        N1["node.name, live<br/>crates/stratum-node-config/src/schema.rs:426"]
        N2["node.canonical_origin, redeploy<br/>crates/stratum-node-config/src/schema.rs:436"]
    end
    subgraph LISTEN["listen and storage, all restart"]
        S1["listen.address, loopback only<br/>crates/stratum-node-config/src/schema.rs:448"]
        S2["storage.state_dir<br/>crates/stratum-node-config/src/schema.rs:458"]
        S3["storage.backup_dir<br/>crates/stratum-node-config/src/schema.rs:470"]
    end
    subgraph OTHER["backup, secrets, federation"]
        B1["backup.age_recipients, live<br/>crates/stratum-node-config/src/schema.rs:480"]
        B2["secrets.pod_admin_key_ref, restart, reserved and not read<br/>crates/stratum-node-config/src/schema.rs:492"]
        B3["federation.egress_enabled, live<br/>crates/stratum-node-config/src/schema.rs:503"]
    end
    subgraph MEMBER["membership, all live"]
        M1["max_tenants, 1 to 10000, default 8<br/>crates/stratum-node-config/src/schema.rs:512"]
        M2["invitations_enabled, default true<br/>crates/stratum-node-config/src/schema.rs:527"]
        M3["invitation_ttl_secs, 60 to 2592000<br/>crates/stratum-node-config/src/schema.rs:536"]
        M4["removal_grace_days, 0 to 3650, default 30<br/>crates/stratum-node-config/src/schema.rs:548"]
    end
    subgraph LIMITS["limits"]
        L1["max_body_bytes, restart<br/>crates/stratum-node-config/src/schema.rs:561"]
        L2["max_outstanding_challenges, live<br/>crates/stratum-node-config/src/schema.rs:573"]
        L3["max_pod_body_bytes, live<br/>crates/stratum-node-config/src/schema.rs:582"]
        L4["admission_requests_per_minute, live<br/>crates/stratum-node-config/src/schema.rs:596"]
        L5["min_pod_free_bytes, live, 0 is off<br/>crates/stratum-node-config/src/schema.rs:606"]
        L6["pod_bytes_per_tenant, live, 0 is no limit<br/>crates/stratum-node-config/src/schema.rs:619"]
    end
    N1 --> S1 --> B1 --> M1 --> L1
```

**What it shows.** All eighteen fields of schema version 1, by section: ten from Step 1, six added by Step 2 (`membership.max_tenants`, `membership.invitations_enabled`, `membership.invitation_ttl_secs`, `limits.max_pod_body_bytes`, `limits.admission_requests_per_minute`, `limits.min_pod_free_bytes`) and two by Step 3a (`membership.removal_grace_days`, `limits.pod_bytes_per_tenant`). Every added field is live (`crates/stratum-node-config/src/schema.rs:16`, `crates/stratum-node-config/src/schema.rs:548`). `storage.state_dir`'s description now says the running state directory comes from the daemon's command line (`crates/stratum-node-config/src/schema.rs:464`), and `secrets.pod_admin_key_ref` says it is reserved and not read (`crates/stratum-node-config/src/schema.rs:495`).

**Why it is this way.** Step 2 lists its six fields and states that the pod administration key reference is kept and not read (`docs/expectations/step-2.md:176`); Step 3a adds two, with the defaults 30 days and 10 GiB, and says both change the public configuration hash on upgrade (`docs/expectations/step-3a.md:137`). The schema version stays 1 (`crates/stratum-node-config/src/schema.rs:16`), and a document that omits an added field takes its default. Step 3b-1 adds no field (`docs/expectations/step-3b.md:560`).

**Invariant:** a field added after Step 1 changes every node's public hash on upgrade, because the hash covers effective values with defaults filled in (`crates/stratum-node-config/src/document.rs:130`, `docs/expectations/step-3a.md:137`).

**Open:** the contract left `storage.state_dir` to be dropped or checked against the running directory at start (`docs/expectations/step-1.md:117`); at this revision it is neither: the field is validated and kept, and the controller starts from its own `--state-dir` option (`crates/stratum-node-config/src/config.rs:143`, `crates/stratum-controller/src/server.rs:821`).

**Open:** `federation.egress_enabled` is validated, carries the class `live`, and is read by no binary (`crates/stratum-node-config/src/schema.rs:503`, `crates/stratum-node-config/src/config.rs:168`). Should an apply that changes it report a class that promises an effect?

## PUB-02.9 Two derived values with one definition each

```mermaid
flowchart TB
    G["membership.removal_grace_days<br/>crates/stratum-node-config/src/schema.rs:548"]
    RG["removal_grace: days times 86400 seconds,<br/>no floor in this crate<br/>crates/stratum-node-config/src/config.rs:252"]
    FL["the store raises it to at least 120 seconds<br/>and fixes purge_not_before at removal<br/>crates/stratum-store/src/lifecycle.rs:68"]
    CA["member cancel passes the grace to the store<br/>crates/stratum-controller/src/api/members.rs:418"]
    Q["limits.pod_bytes_per_tenant<br/>crates/stratum-node-config/src/schema.rs:619"]
    OQ["is_over_quota: limit above zero and size<br/>strictly above it<br/>crates/stratum-node-config/src/config.rs:349"]
    QR["the controller's measurement sets the flag<br/>crates/stratum-controller/src/quota.rs:194"]
    G --> RG --> CA --> FL
    Q --> OQ --> QR
```

**What it shows.** The two Step 3a settings each have a getter that turns the stored number into the value the node uses, and the node's code calls that getter rather than redoing the arithmetic (`crates/stratum-node-config/src/config.rs:252`, `crates/stratum-node-config/src/config.rs:349`). A grace of zero days gives a zero duration here, and the store lifts it to 120 seconds when it fixes the time before which purge is refused (`crates/stratum-store/src/lifecycle.rs:57`, `crates/stratum-store/src/lifecycle.rs:68`).

**Why it is this way.** The grace is fixed when a row becomes `removed` or `cancelled`, never less than 120 seconds, so a later change of the setting never shortens a grace already given (`docs/expectations/step-3a.md:96`). The quota is soft and sampled: a member is over quota only when the limit is above zero and the measured size is strictly above it (`docs/expectations/step-3a.md:108`).

**Invariant:** `is_over_quota` is the one definition of over quota, so the controller's flag and the setting's documented meaning cannot differ: a limit of zero never sets it (`crates/stratum-node-config/src/config.rs:350`, `crates/stratum-controller/src/quota.rs:194`).

**Debt:** the 120-second floor is not visible in this crate: the schema description states it (`crates/stratum-node-config/src/schema.rs:555`) but `removal_grace` returns the raw product and validation accepts `0` (`crates/stratum-node-config/src/config.rs:253`), so the number a reader gets from the config crate alone can be shorter than the grace the node gives.

## PUB-02.10 The job ceilings and the runner section, Step 3b-2

```mermaid
flowchart TB
    subgraph lim["limits, the ceilings approval and launch check"]
        C1["job_max_cpus, whole CPUs 1 to 64, default 4<br/>crates/stratum-node-config/src/schema.rs:634"]
        C2["job_max_memory_bytes, default 4 GiB<br/>crates/stratum-node-config/src/schema.rs:644"]
        C3["job_max_pids, 1 to 65536<br/>crates/stratum-node-config/src/schema.rs:657"]
        C4["job_max_tmp_bytes, default 1 GiB<br/>crates/stratum-node-config/src/schema.rs:669"]
        C5["job_max_timeout_secs, 240 to 43200, default 3600<br/>crates/stratum-node-config/src/schema.rs:683"]
    end
    subgraph run["runner"]
        R1["max_concurrent_jobs, 1 to 256, default 4<br/>crates/stratum-node-config/src/schema.rs:698"]
    end
    LV["all six apply live<br/>crates/stratum-node-config/src/schema.rs:704"]
    AC["typed accessors, CPUs as whole numbers<br/>crates/stratum-node-config/src/config.rs:293"]
    lim --> LV
    run --> LV
    LV --> AC
```

**What it shows.** Six fields, five ceilings under `limits` and one new `runner` section, each applied without a restart (`crates/stratum-node-config/src/schema.rs:704`, `crates/stratum-node-config/src/config.rs:320`). The CPU ceiling is whole CPUs here and millicpus in the manifest check, multiplied by 1000 (`crates/stratum-node-config/src/config.rs:293`).

**Why it is this way.** The contract has approval refuse a manifest limit above the node's ceiling, and launch refuse it again (`docs/expectations/step-3b.md:417`). The build plan put concurrency in the controller, which counts current leases at claim (`crates/stratum-node-config/src/config.rs:320`).

**Open:** the schema bounds the ceilings, 1 to 64 CPUs and 240 to 43,200 s of run time, where the contract states no bound (`crates/stratum-node-config/src/schema.rs:635`, `crates/stratum-node-config/src/schema.rs:683`).

**Debt:** the schema version stays 1 although six fields were added; the public configuration hash changes through its field list instead (`crates/stratum-node-config/src/schema.rs:16`).
