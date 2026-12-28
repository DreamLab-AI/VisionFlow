---
id: ET-11
title: VisionClaw sign-in, roles, and integrations that are off until configured
area: estate-today
aliases:
  ES-02.11: ET-11.3
  ES-02.10: ET-11.3
  ES-02.9: ET-11.3
  ES-02.8: ET-11.3
  VC-58.1: ET-11.4
  VC-36.15: ET-11.1
  VC-33.6: ET-11.2
  VC-32.10: ET-11.2
  VC-28.10: ET-11.3
  VC-28.9: ET-11.3
  VC-28.7: ET-11.3
  VC-27.8: ET-11.3
  VC-27.7: ET-11.3
  VC-27.4: ET-11.3
  VC-27.1: ET-11.3
  VC-24.8: ET-11.5
  VC-23.6: ET-11.5
  VC-22.9: ET-11.2
  VC-21.2: ET-11.4
  VC-16.7: ET-11.2
  VC-16.1: ET-11.2
  VC-15.1: ET-11.3
  VC-13.8: ET-11.2
  VC-13.2: ET-11.2
  VC-13.1: ET-11.1
  VC-09.12: ET-11.3
  VC-09.10: ET-11.5
  VC-09.9: ET-11.2
  VC-05.13: ET-11.3
  VC-05.9: ET-11.3
  VC-03.7: ET-11.2
  VC-03.2: ET-11.1
  VC-03.1: ET-11.5
  VC-02.20: ET-11.3
  VC-01.13: ET-11.5
  VC-01.3: ET-11.5
  ES-14.9: ET-11.3
  ES-14.8: ET-11.3
  ES-14.7: ET-11.3
  ES-10.1: ET-11.2
  ES-04.11: ET-11.5
  ES-04.8: ET-11.3
  ES-04.5: ET-11.5
  ES-04.1: ET-11.3
governing:
  - docs/engineering/gates.md
adrs: []
sources:
  - ../project/src/handlers/socket_flow_handler/ws_auth.rs
  - ../project/src/handlers/socket_flow_handler/http_handler.rs
  - ../project/src/handlers/socket_flow_handler/filter_auth.rs
  - ../project/src/models/rbac.rs
  - ../project/src/services/role_store.rs
  - ../project/docker-compose.unified.yml
  - ../project/src/handlers/socket_flow_handler/position_updates.rs
  - ../project/src/services/integration_config.rs
  - ../project/src/services/bots_client.rs
  - ../project/src/services/multi_mcp_agent_discovery.rs
  - ../project/src/services/management_api_client.rs
  - ../project/src/actors/task_orchestrator_actor.rs
  - ../project/crates/vault-core/src/visibility.rs
  - ../project/crates/vault-core/tests/visibility_rule.rs
  - ../project/src/handlers/broker_inbox_handler.rs
  - ../project/src/handlers/headset_signer_handler.rs
  - ../project/src/main.rs
  - ../project/src/services/acsp/key_file.rs
  - ../project/src/services/nostr_bridge.rs
  - ../project/src/uri/mod.rs
verified_commit: {visionflow: 37c338a, visionclaw: 57e2960d6}
---

These panels replace older ones that showed two sign-in paths, Editor as the default role, and Agentbox as the default agent host. They describe the review branch.

## ET-11.1 One credential check for the WebSocket

Replaces VC-03.2, VC-13.1, VC-36.15.

```mermaid
flowchart TD
    UP["WebSocket upgrade"] --> CR["Read one credential:<br/>subprotocol, Bearer header,<br/>or query token in a development build"]
    FR["Authenticate message after connecting"] --> V
    CR --> HAS{"Credential present?"}
    HAS -->|"no"| DEV{"Development build with<br/>insecure defaults allowed?"}
    DEV -->|"no"| R401["401"]
    DEV -->|"yes"| ANON["Anonymous socket"]
    HAS -->|"yes"| V["Verify, then look up the role"]
    V --> ID["Identity: key, power-user flag, access level"]
```

| Element | Where | Symbol |
|---|---|---|
| One extraction, one check | `visionclaw:src/handlers/socket_flow_handler/ws_auth.rs` | `upgrade_credential`, `verify` |
| Upgrade | `visionclaw:src/handlers/socket_flow_handler/http_handler.rs` | `insecure_allowed` |
| Message after connecting | `visionclaw:src/handlers/socket_flow_handler/filter_auth.rs` | `handle_authenticate` |

## ET-11.2 Roles, and what each may do on the socket

Replaces VC-03.7, VC-13.2, VC-13.8, VC-16.1, VC-16.7, VC-22.9, VC-09.9, VC-32.10, VC-33.6, ES-10.1.

```mermaid
flowchart LR
    KEY["Signed-in key"] --> A{"Role assigned?"}
    A -->|"yes"| ROLE["Assigned role"]
    A -->|"no"| DEF{"RBAC_DEFAULT_ROLE"}
    DEF -->|"unset"| VIEW["Viewer"]
    DEF -->|"editor, set by the unified compose file"| ED["Editor"]
    ROLE --> DRAG{"Editor or higher?"}
    ED --> DRAG
    VIEW --> LOOK["May look, drags are dropped"]
    DRAG -->|"yes"| MOVE["May drag nodes"]
    DRAG -->|"no"| LOOK
    MOVE --> PIN{"Also a power user?"}
    PIN -->|"yes"| PINS["May pin and unpin"]
```

The code default is Viewer, but `docker-compose.unified.yml` sets Editor, so that deployment still gives an unassigned key write access.

| Element | Where | Symbol |
|---|---|---|
| Code default | `visionclaw:src/models/rbac.rs` | `default_authenticated` |
| Setting | `visionclaw:src/services/role_store.rs` | `parse_default_role` |
| Compose value | `visionclaw:docker-compose.unified.yml` | `RBAC_DEFAULT_ROLE:-editor` |
| Drag and pin | `visionclaw:src/handlers/socket_flow_handler/ws_auth.rs`, `visionclaw:src/handlers/socket_flow_handler/position_updates.rs` | `may_write_graph`, `may_pin` |

## ET-11.3 Agent hosts: nothing is assumed

Replaces VC-02.20, VC-05.9, VC-05.13, VC-09.12, VC-15.1, VC-27.1, VC-27.4, VC-27.7, VC-27.8, VC-28.7, VC-28.9, VC-28.10, ES-04.8, ES-14.7, ES-14.8, ES-14.9.

```mermaid
flowchart TD
    subgraph SET["Settings"]
        M["MCP_HOST, then CLAUDE_FLOW_HOST"]
        G["MANAGEMENT_API_HOST"]
        V["VOICE_INTENT_URL or MANAGEMENT_URL,<br/>or their old AGENTBOX names"]
    end
    M --> Q1{"Set?"}
    G --> Q2{"Set?"}
    V --> Q3{"Set?"}
    Q1 -->|"yes"| AG["Agent roster, clustering input,<br/>spoken agent commands"]
    Q1 -->|"no"| OFF1["Off, and says so"]
    Q2 -->|"yes"| MO["Agent monitoring and task creation"]
    Q2 -->|"no"| OFF2["Client disabled, no polling, no retries"]
    Q3 -->|"yes"| VO["Spoken requests sent on<br/>as signed 31402 events"]
    Q3 -->|"no"| OFF3["Settings assistant answers instead"]
    DC["LIMIT: docker-compose.unified.yml still fills the first two<br/>with agentic-workstation, the old Agentbox host name"] -.-> M
    DC -.-> G
    classDef limit fill:#fcf8e3,stroke:#8a6d3b,color:#1b1b1b
    class DC limit
```

Stratum serves none of these three interfaces. Agentbox did. So with the estate's current runtime these integrations have nothing to talk to.

| Element | Where | Symbol |
|---|---|---|
| All three lookups | `visionclaw:src/services/integration_config.rs` | `mcp_target`, `management_api_target`, `voice_intent_endpoint` |
| Agent roster | `visionclaw:src/services/bots_client.rs`, `visionclaw:src/services/multi_mcp_agent_discovery.rs` | `mcp_target` |
| Disabled client | `visionclaw:src/services/management_api_client.rs` | `disabled`, `NotConfigured` |
| No retry | `visionclaw:src/actors/task_orchestrator_actor.rs` | `NotConfigured` |
| Compose defaults | `visionclaw:docker-compose.unified.yml` | `agentic-workstation` |

## ET-11.4 Which pages are public

Replaces VC-21.2, VC-58.1.

```mermaid
flowchart TD
    P["Page"] --> H{"Under misc or _misc?"}
    H -->|"yes"| NO["Private"]
    H -->|"no"| PF{"public present and not true?"}
    PF -->|"yes"| NO
    PF -->|"no"| VF{"visibility present and not public?"}
    VF -->|"yes"| NO
    VF -->|"no"| POS{"The field this vault<br/>requires says public?"}
    POS -->|"no"| NO
    POS -->|"yes"| YES["Public"]
```

This is the rule ontomark applies when it publishes. VisionClaw carries its own copy, checked by hand-written cases; see [shared test corpora](09-shared-test-corpora.md).

| Element | Where | Symbol |
|---|---|---|
| The rule | `visionclaw:crates/vault-core/src/visibility.rs` | `HeldBack`, `PublicFlag`, `Visibility` |
| Its cases | `visionclaw:crates/vault-core/tests/visibility_rule.rs` | `fn ontomark` |

## ET-11.5 Broker routes, time limits and the service key

Replaces VC-01.3, VC-01.13, VC-03.1, VC-09.10, VC-23.6, VC-24.8, ES-04.11.

```mermaid
flowchart LR
    REQ["Request under /api/broker"] --> READ["inbox, case, history, lifecycle,<br/>agent-only and superseded decisions"]
    REQ --> ACT["decide, retry"]
    REQ --> HS["headset signer: pairings, device codes"]
    T["Time limit: 30 s"] --> READ
    T --> ACT
    T1["110 s"] -->|"waits for a remote signer to pair"| HS
    T2["600 s"] --> ADM["/api/admin/sync"]
    KF["Service key: owner-only file first,<br/>then the environment variable"] --> PUB["Publisher and relay bridge"]
```

VisionClaw also keeps its own frozen copy of the federation kind list. It used to read that list from the Agentbox submodule.

| Element | Where | Symbol |
|---|---|---|
| Routes | `visionclaw:src/handlers/broker_inbox_handler.rs`, `visionclaw:src/handlers/headset_signer_handler.rs` | `configure_routes`, `pairings` |
| Time limits | `visionclaw:src/main.rs` | `/api/broker/headset-signer/pairings`, `/api/admin/sync` |
| Service key | `visionclaw:src/services/acsp/key_file.rs`, `visionclaw:src/services/nostr_bridge.rs` | `load_service_secret`, `VISIONCLAW_NOSTR_KEY_FILE` |
| Kind list | `visionclaw:src/uri/mod.rs` | `FEDERATION_KINDS_JSON` |
