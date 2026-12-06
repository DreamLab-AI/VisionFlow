---
id: DEP-03
title: Workspace egress and external memory sidecars
area: stratum
governing: [../stratum/docs/workspace-defaults.md]
adrs: []
sources:
  - ../stratum/crates/stratum-runner/src/profile.rs
  - ../stratum/crates/stratum-egress/src/proxy.rs
  - ../stratum/crates/stratum-memory/src/main.rs
  - ../stratum/deploy/workspace/stratum-workspace-attach.sh
verified_commit: 1896c39af701d94a1366c6fd16da5b468eb32be0
---

## For developers

The runner sets `network_mode: none` and can mount egress and memory socket directories into the workspace. The workspace launcher sets proxy environment variables and provisions MCP client configuration (`profile.rs:327-367`, `stratum-workspace-attach.sh:87-157`, `stratum-workspace-attach.sh:192-197`).

## For the business

A workspace can reach approved HTTPS services and use a member's external memory through separate local services. The runner gives each workspace local socket access for these capabilities (`proxy.rs:72-115`, `profile.rs:327-345`, `main.rs:115-152`).

## DEP-03.1 Socket-backed capabilities

```mermaid
flowchart TB
    Workspace["Workspace with no direct network<br/>profile.rs:363-367"]
    Egress["HTTPS CONNECT via egress socket<br/>stratum-workspace-attach.sh:65-74"]
    Policy["Require allowed host and port and public IP<br/>proxy.rs:82-115"]
    MCP["MCP client over the memory socket<br/>stratum-workspace-attach.sh:87-110"]
    Database["Memory sidecar connects to PostgreSQL<br/>main.rs:115-152"]
    Workspace --> Egress --> Policy
    Workspace --> MCP --> Database
```

**What it shows** The egress policy and database connection live in sidecars reached through local sockets.

**Why it is this way** Directory mounts let a live workspace see a relocated socket inode after a sidecar restart (`profile.rs:327-345`).
