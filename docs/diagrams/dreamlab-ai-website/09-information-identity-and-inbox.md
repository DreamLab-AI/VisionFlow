---
id: DW-09
title: Website information identity — disclosure, monitoring and digest delivery
area: dreamlab-ai-website
governing:
  - ../dreamlab-ai-website/docs/adr/ADR-2011-website-information-identity.md
adrs: [ADR-2011]
sources:
  - ../dreamlab-ai-website/docs/adr/ADR-2011-website-information-identity.md
  - ../dreamlab-ai-website/scripts/seed/provision-website-info.mjs
  - ../dreamlab-ai-website/scripts/lib/website-info.mjs
  - ../dreamlab-ai-website/scripts/inbox-watch/run.mjs
  - ../dreamlab-ai-website/scripts/lib/digest.mjs
  - ../dreamlab-ai-website/scripts/lib/enquiry-topic.mjs
  - ../dreamlab-ai-website/scripts/lib/jev.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/crontab
  - ../dreamlab-ai-website/src/lib/nostr.ts
  - ../dreamlab-ai-website/forum-config/dreamlab.toml
  - ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/agent_disclosure.rs
  - ../nostr-rust-forum/crates/nostr-bbs-auth-worker/src/governance_api.rs
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, nostr-rust-forum: 9b551c1d4419f26fb6258607ea81ca5f2657216e}
---

## For developers

**28 Dec 2026 · [dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website/compare/46730393c543b832f7b379ab4dc3cb4144b266e2...2ddf2e7598da)** Both gift-wrap readers follow the kit’s NIP-59 test vectors. The earlier inline unwrap implementation was removed.<br/>**Repair follow-up, 2026-11-03:** [DW-11](11-watch-publication-and-inbox-repairs.md)
records registry-presence, privilege-health and seen/display accounting repairs.
The source stamp below remains historical and unrelated findings remain open.

Separate configured admission, public disclosure, stored registration and delivery acknowledgement. The dated estate audit exercises the actual watcher and provisioner with synthetic encrypted messages and fully mocked transport.

## For the business

The monitor can summarise received enquiry copies without joining private forum zones. Its current health checks and bounded digest do not establish complete enquiry capture, durable registration or that every sender's message was shown to the operator.

## DW-09.1 Configuration disclosure is not a registry receipt

```mermaid
flowchart TB
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/agent_disclosure.rs:109
    A["Read active registry rows"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/agent_disclosure.rs:81
    A --> B["Merge configured agent and copy ingress identities<br/>that name an authorising principal, never a primary inbox"]
    %% Source: ../nostr-rust-forum/crates/nostr-bbs-relay-worker/src/agent_disclosure.rs:86
    B --> C["Active registry row wins for same key and is marked registered<br/>otherwise configuration fills the gap, marked not registered"]
    %% Source: ../dreamlab-ai-website/scripts/lib/website-info.mjs:83
    C --> D["Website classifier separates listed from registered<br/>registered is true only for a registry row"]
    %% Source: ../dreamlab-ai-website/scripts/seed/provision-website-info.mjs:97
    D --> E["DRIFT: RESOLVED at dreamlab-ai-website f934e26<br/>provisioner skips registration only when a registry row exists"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:235
    D --> F["DRIFT: RESOLVED at dreamlab-ai-website f934e26<br/>watcher reads the registered flag, so a missing registry row is a problem"]
```

**What it shows:** Public naming still survives a missing database row, but the relay now marks it `registered: false` and both consumers require `registered: true`. Only `agent` and `copy` ingress entries are merged, so a `primary` inbox is never disclosed (`agent_disclosure.rs:69-75`).
**Why it is this way:** ADR-2011 adopted configuration-backed ingress, and the earlier registry-presence check was repaired by adding the registered flag to the shared response.

## DW-09.2 Provisioning privilege guard and nightly health

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/scripts/seed/provision-website-info.mjs:51
    A["Provisioner checks privilege<br/>before publishing kind-0 metadata"]
    %% Source: ../dreamlab-ai-website/scripts/lib/website-info.mjs:100
    A --> B["Require admission and reject<br/>admin flag or nonempty cohort array"]
    %% Source: ../dreamlab-ai-website/scripts/seed/provision-website-info.mjs:115
    B --> C["Repeat privilege check after adoption"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:241
    D["Nightly checks admin, agent and monitor<br/>through checkWhitelist"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:249
    D --> E["Monitor only: same privilegeProblem predicate<br/>so a privileged monitor is reported"]
    %% Source: ../dreamlab-ai-website/scripts/lib/website-info.mjs:120
    E --> F["Then each key must be an effective<br/>ingress recipient, not merely whitelisted"]
```

**What it shows:** The setup guard and the recurring health check now share one privilege predicate for the monitor, and the nightly receipt additionally proves the ingress declaration is effective. Admin and agent keys are checked for admission only.
**Why it is this way:** ADR-2011 requires a labelled identity with no cohorts or admin rights; DW-11.2 records the repair that added the monitor privilege check to the watcher.

## DW-09.3 Enquiry copies and the scope of the probe

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/src/lib/nostr.ts:347
    A["Primary submission accepted by relay"]
    %% Source: ../dreamlab-ai-website/src/lib/nostr.ts:361
    A --> B["Best-effort separate monitor wrap<br/>missing/equal key is a no-op"]
    %% Source: ../dreamlab-ai-website/src/lib/nostr.ts:365
    B --> C["Copy failure does not change<br/>visitor-facing primary result"]
    %% Source: ../dreamlab-ai-website/scripts/seo-watch/crontab:17
    D["07:15 UTC watcher, flock<br/>300-second timeout"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:301
    D --> E["Publish synthetic wrap to monitor<br/>also performed in dry-run mode"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:318
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:189
    E --> F["Read monitor inbox and verify<br/>seal signature and rumor author binding"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:257
    D --> G["Bundle substring checks for keys<br/>are not a browser form-submission test"]
```

**What it shows:** The synthetic probe tests the monitor path, while actual visitor copies remain best effort. A dry run suppresses digest delivery and state writes, not the probe.
**Why it is this way:** The relay isolates each recipient's inbox, so ADR-2011 relies on extra encrypted copies rather than reading the admin's copy.

## DW-09.4 Pagination, classification and digest retirement

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:51
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:139
    A["Three-day window<br/>500 wraps per page, at most ten pages"]
    %% Source: ../dreamlab-ai-website/scripts/lib/digest.mjs:81
    A --> B["DEBT: next cursor is oldest second minus one<br/>unseen ties at the boundary can be skipped"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:336
    B --> C["Mark only probe wraps seen at classification<br/>other IDs wait for the digest"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:202
    C --> D["DEBT: any content containing probe phrase<br/>is omitted as a synthetic probe"]
    %% Source: ../dreamlab-ai-website/scripts/lib/digest.mjs:25
    C --> E["Sanitised digest itemises first 25<br/>remaining count is a summary line"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:379
    E --> F["Relay acknowledgement permits state save<br/>rejected digest leaves seen state unsaved"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:389
    F --> G["DEBT: RESOLVED at dreamlab-ai-website f934e26<br/>only itemised IDs are marked seen, the rest roll into the next digest"]
```

**What it shows:** Bounds prevent unbounded processing, and messages past the 25-item cap stay unseen so the next digest carries them.
**Why it is this way:** The watcher deduplicates received wraps and bounds one digest; its state now marks only itemised messages seen after an acknowledged delivery.

## DW-09.5 Plaintext topic annotation and retained evidence

```mermaid
flowchart TB
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:216
    A["Decrypted enquiry text<br/>up to 1500 characters, request state for annotation"]
    %% Source: ../dreamlab-ai-website/scripts/lib/jev.mjs:34
    A --> B["Optional DREAMLAB_JEV switch<br/>off by default"]
    %% Source: ../dreamlab-ai-website/scripts/lib/enquiry-topic.mjs:120
    A --> H["Enquiries filed as privacy<br/>are never sent to a model"]
    %% Source: ../dreamlab-ai-website/scripts/lib/enquiry-topic.mjs:63
    B --> C["Always local-only: proxy variables stripped<br/>no TOPIC_LOCAL_ONLY switch to widen it"]
    %% Source: ../dreamlab-ai-website/scripts/lib/jev.mjs:40
    C --> D["Explicit endpoint needs DREAMLAB_JEV_LOCAL=1<br/>and a loopback or RFC 1918 host"]
    %% Source: ../dreamlab-ai-website/scripts/lib/jev.mjs:60
    D --> E["Otherwise no tagging<br/>vendor endpoint is never reached when local-only"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:371
    A --> F["Dry-run prints composed digest<br/>including enquiry excerpts"]
    %% Source: ../dreamlab-ai-website/scripts/inbox-watch/run.mjs:347
    A --> G["Normal status retains counts and problems<br/>seen state is not a complete message archive"]
```

**What it shows:** Recipient encryption ends where the monitor decrypts. Optional annotation is confined to a local endpoint and skips privacy requests, while dry-run output has its own plaintext destination.
**Why it is this way:** The topic feature annotates operator mail without changing delivery; since audit 2026-11-26 C-1 its executable behaviour matches the module's local-only header comment (`enquiry-topic.mjs:18-30`).
