---
id: VC-71
title: Rest limit with returning nodes, layout persistence, domain forces, semantic DAG and live shares
area: visionclaw
governing:
  - ../project/docs/GPU-wire-abi.md
  - ../project/docs/DATA-authority-erasure.md
adrs: [ADR-2169, ADR-2241, ADR-2252, ADR-2255, ADR-2256, ADR-2269, ADR-2272]
sources:
  - ../project/src/actors/gpu/force_compute_actor.rs
  - ../project/src/actors/gpu/hold_registry.rs
  - ../project/src/actors/gpu/saved_layout.rs
  - ../project/src/actors/gpu/display_projection.rs
  - ../project/src/actors/physics_orchestrator_actor.rs
  - ../project/crates/visionclaw-gpu/src/cuda_sources/visionclaw_unified.cu
  - ../project/crates/visionclaw-gpu/src/cuda_sources/semantic_forces.cu
  - ../project/src/services/share_contents.rs
verified_commit: {visionclaw: 6a262f1b40a553fc481c44ada9e4081479c93628}
---

## VC-71.1 Displacement rest limit and waiting for released nodes to come home

```mermaid
flowchart TD
    HOLD["HoldRegistry releases drag hold or explicit pin<br/>hold_registry.rs:48,201"] --> HOM["Register node in Homing (10x window)<br/>force_compute_actor.rs:171"]
    TRV["Travel measures net displacement over sliding window<br/>force_compute_actor.rs:123"] --> GATE{"may_rest: no holds,<br/>Homing empty, no warmup?<br/>force_compute_actor.rs:640"}
    HOM --> GATE
    GATE -->|no| STEP["Keep stepping & bypass stability early-exit"]
    GATE -->|yes| EQ["check_equilibrium_and_auto_pause tests KE & limit 1.0<br/>physics_orchestrator_actor.rs:684"]
    EQ -->|settled for check frames| PAUSE["Auto-pause simulation until next change"]
```

## VC-71.2 Physics-off initial layout and atomic persistence across restarts

```mermaid
flowchart LR
    BOOT["Startup reads saved-layout.json keyed by metadata_id<br/>saved_layout.rs:103"] --> NEW{"No saved layout<br/>or >50% new nodes?"}
    NEW -->|yes| INIT["Run 1 initial layout pass up to INITIAL_LAYOUT_STEPS=2400<br/>force_compute_actor.rs:83,784"]
    NEW -->|no| PLACE["Place new nodes beside neighbours (NEIGHBOUR_OFFSET=12)<br/>saved_layout.rs:23,156"]
    INIT --> SAVE["Atomic write when moved > RESAVE_DISTANCE=0.5 (every 30 s / freeze)<br/>saved_layout.rs:21,39,122<br/>force_compute_actor.rs:88"]
    PLACE --> SAVE
    FRZ["While frozen: HELD_NODES_MOVE_WHILE_FROZEN=true in is_frozen<br/>force_compute_actor.rs:67,679"] --> UNPR["Client drags unprojected back to physics space<br/>display_projection.rs:252"]
```

## VC-71.3 Four stored domain repulsion multipliers and semantic DAG vertical precedence

```mermaid
flowchart TD
    REP["Small graph or <=6 grid cells runs repulsion_all_pairs_kernel<br/>visionclaw_unified.cu:565"] --> FOR["add_pair_repulsion applies g_force_settings domain factors<br/>(classic repulsion, shared by all-pairs & write_node_force)<br/>visionclaw_unified.cu:199,539,603"]
    FOR --> DAG["apply_dag_force pushes horizontal sibling repulsion<br/>semantic_forces.cu:194"]
    DAG --> SCAT["sf_scatter_add_forces OVERWRITES fy when semantic DAG active<br/>semantic_forces.cu:728"]
    SCAT --> INT["integrate_pass_kernel skips pinned (1) & held (2) nodes<br/>visionclaw_unified.cu:1138"]
```

## VC-71.4 Visibility-scoped graph exports and shares re-filtered on read

```mermaid
flowchart LR
    READ["GET shared export or download"] --> FILTER["as_of_today re-evaluates maker's present visibility<br/>share_contents.rs:158"]
    FILTER --> STRIP["Re-filters JSON, GEXF & DOT payloads and drops hidden identities<br/>share_contents.rs:493,590,687"]
    SWEEP["Hourly & startup sweep_expired_shares_every<br/>share_contents.rs:133"] -.-> READ
```
