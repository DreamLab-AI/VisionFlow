---
id: DW-08
title: Nightly SEO watch — receipts, advice and proposal boundaries
area: dreamlab-ai-website
governing:
  - ../dreamlab-ai-website/docs/adr/ADR-2010-seo-watch-nightly.md
adrs: [ADR-2010]
sources:
  - ../dreamlab-ai-website/docs/adr/ADR-2010-seo-watch-nightly.md
  - ../dreamlab-ai-website/scripts/seo-watch/crontab
  - ../dreamlab-ai-website/scripts/seo-watch/config.json
  - ../dreamlab-ai-website/.github/workflows/deploy.yml
  - ../dreamlab-ai-website/scripts/seo-watch/run.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/lib/audit.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/lib/checks.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/lib/advise.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/lib/glm.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/lib/propose.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/lib/safety.mjs
  - ../dreamlab-ai-website/scripts/seo-watch/lib/presence.mjs
  - ../project/agentbox/flake.nix
  - ../project/agentbox/agentbox.toml
verified_commit: {dreamlab-ai-website: 46730393c543b832f7b379ab4dc3cb4144b266e2, agentbox: 59b1aca1cc3541b767872ecbc161c89e65d6ebca}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and the Agentbox repository is private and kept only for residual jobs. What this topic says of Agentbox records it at its stamped commit (agentbox 59b1aca) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

Historical Agentbox integration at VisionFlow 88772e4.

## DW-08.1 Supervisor, schedule and state

> **Superseded** by ET-15.4 at 275c02b (frozen at 46730393c543).

```mermaid
flowchart TB
    %% Source: ../project/agentbox/flake.nix:410
    A["Manifest seo_watch.enabled<br/>controls baked supervisor stanza"]
    %% Source: ../project/agentbox/flake.nix:3331
    A --> B["supercronic reloads mounted website crontab<br/>runs as devuser with inherited environment"]
    %% Source: ../dreamlab-ai-website/scripts/seo-watch/crontab:10
    B --> C["05:40 UTC, nonblocking flock<br/>5400-second whole-run timeout"]
    %% Source: ../dreamlab-ai-website/scripts/seo-watch/run.mjs:141
    C --> D["Audit live pages, then optional advice<br/>and proposal processing"]
    %% Source: ../dreamlab-ai-website/scripts/seo-watch/run.mjs:35
    %% Source: ../dreamlab-ai-website/scripts/seo-watch/run.mjs:241
    D --> E["Reports, state and ledger outside repo<br/>default workspace/.agentbox/seo-watch"]
    %% Source: ../dreamlab-ai-website/scripts/seo-watch/crontab:17
    B --> F["Same crontab also runs inbox watch<br/>07:15 UTC, separate lock and state"]
```

**What it shows:** At agentbox 59b1aca the scheduler stanza is baked while the job and schedule are mounted source, and the separate inbox job shares the scheduler switch. The website's own records still say the agentbox supervises it (`ADR-2010-seo-watch-nightly.md:53-54`, `crontab:1-2`).
**Why it is this way:** ADR-2010 places this watch alongside the dream engine; overlap locking is not a once-per-date model-call limit.
**Open:** the agentbox has been replaced by Stratum, and no source in this topic establishes where the job is supervised at the target; the flake and manifest citations above hold at the frozen agentbox revision only.
