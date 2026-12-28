---
id: VC-28
title: External services — outbound integrations
area: visionclaw
governing:
  - ../project/docs/BASELINE-architecture.md
adrs: [ADR-2066, ADR-2115, ADR-2148]
sources:
  - ../project/crates/visionclaw-domain/src/types/speech.rs
  - ../project/src/services/ragflow_service.rs
  - ../project/src/handlers/ragflow_handler.rs
  - ../project/src/services/perplexity_service.rs
  - ../project/src/handlers/image_gen_handler.rs
  - ../project/src/services/github_pr_service.rs
  - ../project/src/services/github/config.rs
  - ../project/src/services/speech_service.rs
  - ../project/crates/visionclaw-domain/src/config/app_settings.rs
  - ../project/src/app_state.rs
  - ../project/src/config/feature_access.rs
  - ../project/docs/reference/configuration.md
  - ../project/docker-compose.unified.yml
  - ../project/docs/BASELINE-architecture.md
  - ../project/docs/adr/ADR-2148-enable-local-typed-decisions.md
  - ../project/docs/how-to/agent-orchestration.md
  - ../project/src/main.rs
  - ../project/agentbox/agentbox.toml
  - ../project/agentbox/crates/system-one/system-one-proxy/src/server.rs
  - ../project/agentbox/services/agentbox-manifest/src/system_one.rs
  - ../project/crates/visionclaw-jev/src/config.rs
  - ../project/agentbox/docs/adr/ADR-2151-voicelink-edge-voice.md
verified_commit: {visionclaw: a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301, agentbox: ca07b59603137ca76159634cf664a622c34ab9ec}
frozen_repositories: [agentbox]
frozen_repositories_note: "2026-12-21. Agentbox was the agent runtime until December 2026; Stratum (`DreamLab-AI/stratum`) replaced it, and Agentbox is fully retired. What this topic says of Agentbox records it at its stamped commit (agentbox ca07b59) and is no longer maintained or re-stamped; the commits Agentbox gained after that stamp, before it was retired, are not drawn here. The rest of the topic is maintained."
---

**28 Dec 2026 · [visionclaw](https://github.com/DreamLab-AI/VisionClaw/compare/a33927b16f6ca342ae2ecd3b8a4ee3764fc6f301...955f9744d959)** A signature or live session supplies identity. A claimed public-key header alone cannot establish it. The client prevents queued work crossing accounts.

## For developers

This topic lists every outbound integration the server calls: RAGFlow, Perplexity, ComfyUI image generation, the GitHub REST API for pull requests, and the speech service boundary. VC-28.9 gives the consolidated dependency map. Re-stamped at 4900ec60b: the System One route now defaults local (agentbox backend laya, VisionClaw ALLOW_CLOUD=0). Re-read at a33927b16 (local `main`; the agentbox stamp stays at ca07b5960): citations re-anchored outside the frozen VC-28.9. The configuration reference now documents the Stratum decision route (`STRATUM_DECISIONS`), which VC-28.10 records beside the agentbox proxy it still defaults to, and the Agentbox-side panels carry the frozen note.

## For the business

These are the outside services the product depends on for search, image generation, code review and voice.
## VC-28.1 ragflow_service — outbound RAGFlow agent API
```mermaid
sequenceDiagram
    autonumber
    participant H as ragflow_handler
    participant RS as RAGFlowService<br/>src/services/ragflow_service.rs:102
    participant ENV as env
    participant RF as RAGFlow API<br/>base_url/api/v1/agents

    H->>RS: RAGFlowService::new(settings)<br/>src/services/ragflow_service.rs:136
    RS->>ENV: config_from(env RAGFLOW_API_KEY, RAGFLOW_API_BASE_URL, RAGFLOW_AGENT_ID):139-143
    alt key absent, empty or blank (config_from :120-122)
        RS-->>H: Err RAGFlowError::NotConfigured - the chat service is optional, startup logs one WARN<br/>and leaves ragflow_service None
    else key set but base URL or agent id blank (:123-132)
        RS-->>H: Err RAGFlowError::ParseError - startup logs an error and leaves ragflow_service None
    else all present
        RS-->>H: Ok(RAGFlowService{client,api_key,base_url,agent_id})
    end

    rect rgb(225,230,250)
    Note over RS,RF: trust boundary - outbound HTTPS to configured RAGFLOW_API_BASE_URL
    H->>RS: create_session(user_id) - :159
    RS->>RF: POST {base_url}/api/v1/agents/{agent_id}/sessions?user_id=.. - :171<br/>header Authorization Bearer api_key
    alt status is_success - :181
        RF-->>RS: 200 {data:{id}}
        RS-->>H: Ok(session_id) via result[data][id] - :185
    else non-2xx - :194
        RF-->>RS: status + body
        RS-->>H: Err StatusError(status,body) - :200
    else JSON missing data.id - :187
        RS-->>H: Err ParseError(Failed to parse session ID) - :189
    end
    end

    rect rgb(225,230,250)
    H->>RS: send_chat_message(session_id,message,stream_preference) - :344
    RS->>RF: POST {base_url}/api/v1/agents/{agent_id}/completions - :368<br/>CompletionRequest{question,stream,session_id,sync_dsl:false}
    alt !status.is_success - :378
        RF-->>RS: status + body
        RS-->>H: Err StatusError - :384
    else stream_preference=false - :387
        RF-->>RS: 200 {data:{answer,session_id}}
        alt data.answer present - :397-401
            RS-->>H: Ok(ChatResponse::Buffered{answer,session_id}) - :415
        else data.answer missing - :402-405
            RS-->>H: Err ParseError Answer not found in non-streamed RAGFlow response - :403-405
        end
        Note right of RS: DOC-CORRECTED 2026-09-05: the missing-answer ParseError branch is now drawn<br/>code at ragflow_service.rs:397-406 was already correct - the diagram omitted it
    else stream_preference=true - :419-422
        RF-->>RS: SSE bytes_stream "data: {...}"
        loop each SSE line - :428
            RS->>RS: parse JSON, extract data.answer chunk - :447-457
        end
        RS-->>H: Ok(ChatResponse::Streaming(byte_stream)) - :481
    end
    end
    Note over H,RS: startup maps NotConfigured to one WARN and any other error to an error log, both leaving ragflow_service None - src/main.rs:431-444
```
## VC-28.2 ragflow_handler — routes and dead handler
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant CFG as config()<br/>src/handlers/ragflow_handler.rs:623
    participant H as EnhancedRagFlowHandler<br/>src/handlers/ragflow_handler.rs:192
    participant N as NostrService
    participant RS as RAGFlowService

    Note over CFG: scope /ragflow registers 6 routes - :628-641
    C->>CFG: POST /ragflow/session -> create_session - :139,629
    C->>CFG: POST /ragflow/message -> send_message - :52,630
    C->>CFG: POST /ragflow/chat -> handler.chat_enhanced - :208,631
    C->>CFG: POST /ragflow/session/enhanced -> create_session_enhanced - :415,635
    C->>CFG: GET /ragflow/history/{session_id} -> get_session_history - :170,638
    C->>CFG: GET /ragflow/history/enhanced/{session_id} -> get_session_history_enhanced - :475,639

    rect rgb(225,230,250)
    C->>H: chat_enhanced(req,state,payload) - :208
    alt rate limit exceeded - :216
        H-->>C: 429 TooManyRequests - :221
    else payload > MAX_REQUEST_SIZE - :229
        H-->>C: 413 PayloadTooLarge - :231
    else missing X-Nostr-Pubkey - :245
        H-->>C: 401 Unauthorized - :251
    else missing Authorization header (any value is taken, Bearer prefix trimmed if present) - :259-262
        H-->>C: 401 Unauthorized - :266-269
    else nostr_service.validate_session fails - :275
        H->>N: validate_session(pubkey,token) - :275
        N-->>H: false
        H-->>C: 401 invalid_session - :280
    else no ragflow access and not power user - :289
        H-->>C: 403 insufficient_permissions - :294
    else NostrService absent - :299-301
        H-->>C: 503 Authentication service is not available - :301
    else payload fails validate_ragflow_chat or validate_question_content - :304-313, :340
        H-->>C: validation error response - :311
    else state.ragflow_service is None - :342
        H-->>C: 503 RAGFlow service unavailable - :346
    else ok
        H->>RS: create_session or send_chat_message (see VC-28.1)
        RS-->>H: ChatResponse
        H-->>C: 200 JSON or text/event-stream
    end
    end

    Note over H: RESOLVED ADR-2066: handle_ragflow_chat was defined but wired into no route<br/>(zero route references tree-wide) and has been deleted, with its now-unused<br/>RagflowChatRequest/Responder imports. RagflowChatResponse is kept - chat_enhanced uses it.
```
## VC-28.3 perplexity_service — outbound Perplexity query API
```mermaid
sequenceDiagram
    autonumber
    participant Caller
    participant PS as PerplexityService<br/>src/services/perplexity_service.rs:35
    participant SET as AppFullSettings.perplexity
    participant PX as Perplexity API<br/>settings.perplexity.api_url

    Caller->>PS: PerplexityService::new_with_settings(settings) - :53
    PS->>SET: read perplexity.timeout - :62
    PS->>PS: Client::builder().timeout(secs) - :66-68<br/>default 30s if unset - :63

    rect rgb(225,230,250)
    Caller->>PS: query(query,conversation_id) - :92
    PS->>SET: settings.perplexity - :99
    alt perplexity config is None - :101
        PS-->>Caller: Err Perplexity settings not configured - :104
    else api_url missing - :112
        PS-->>Caller: Err Perplexity API URL not configured
    else api_key missing - :116
        PS-->>Caller: Err Perplexity API Key not configured
    else model missing - :120
        PS-->>Caller: Err Perplexity model not configured
    else configured
        PS->>PX: POST api_url - :137<br/>header Authorization Bearer api_key<br/>QueryRequest{query,conversation_id,model,max_tokens,temperature,top_p,presence_penalty,frequency_penalty}
        alt !status.is_success - :144
            PX-->>PS: status + body
            PS-->>Caller: Err Perplexity API error - :150-153
        else 200
            PX-->>PS: {content,link}
            PS-->>Caller: Ok(content) - :157
        end
    end
    end
    Note over PS: DOC-CORRECTED 2026-09-05: endpoint config is read from AppFullSettings.perplexity - api_url, api_key, model at :99-120<br/>not from PERPLEXITY_* env vars - only PERPLEXITY_ENABLED_PUBKEYS gates feature access at feature_access.rs:20 and<br/>PERPLEXITY_API_KEY is read solely as a readiness expectation signal at app_state.rs:1450 - configuration.md:232-233,251 and<br/>how-to/agent-orchestration.md:449 corrected. DRIFT: configuration.md:232 still points the readiness read at app_state line 1516
```
## VC-28.4 image_gen_handler — ComfyUI submit path (user session)
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant IG as submit_image_job<br/>src/handlers/image_gen_handler.rs:596-600
    participant ENV as env
    participant CF as ComfyUI native API<br/>COMFYUI_URL :37
    participant SOLID as Solid proxy<br/>SOLID_INTERNAL_URL :43

    IG->>ENV: comfyui_base() = COMFYUI_URL or http://comfyui:8188 - :37-38
    C->>IG: POST /image-gen/submit - configure_routes :907
    alt no Nostr session - get_user_npub :568 returns None
        IG-->>C: 401 Authentication required - :601-610
    else authed
        IG->>IG: build_workflow(model,body,seed,prefix) - :621<br/>model = ImageModel::from_env IMAGE_GEN_MODEL - :81-83
        IG->>CF: run_comfyui_job(workflow,job_id) - :630, fn :458
        IG->>CF: POST {comfyui_base}/prompt - :464-467<br/>{prompt:workflow,client_id:job_id} - client timeout 300s :460-462
        alt connection error - :468-475
            CF-->>IG: reqwest Err
            IG-->>C: 503 ComfyUI unreachable - :471-474
        else non-2xx - :477-484
            CF-->>IG: status + body
            IG-->>C: 400 ComfyUI rejected workflow - :480-484
        else no prompt_id in response - :493-502
            IG-->>C: 500 No prompt_id in ComfyUI response - :497-502
        else accepted - :505-509
            loop attempt 0..60 - sleep 5s - :511-512<br/>HISTORY_POLLS :430, HISTORY_POLL_INTERVAL :431
                IG->>CF: GET {comfyui_base}/history/{prompt_id} - :509,513
                CF-->>IG: {[prompt_id]:{outputs}} or poll error (logged, retried) - :514-525
            end
            alt still no saved image after 60 attempts (~5min) - :531-536
                IG-->>C: 504 GatewayTimeout Timed out waiting for ComfyUI - :531-536
            else found
                IG->>CF: GET {comfyui_base}/view?filename=..&subfolder=..&type=output - :538-545
                alt GET or bytes() fails - :546-554
                    IG-->>C: 500 Failed to GET image / fetch image bytes - :549-553
                else bytes ok
                    IG->>SOLID: PUT {solid_base}/api/solid/pods/{npub}/{folder}/{job}.png - :639-647<br/>header Authorization forwarded from client - :656-664, client timeout 60s :649-653
                    alt PUT succeeds (2xx or 201) - :668
                        SOLID-->>IG: stored
                        IG-->>C: 200 {job_id,pod_image_url,comfyui_filename,seed} - :682-692
                    else PUT fails or errors - :672-680
                        SOLID-->>IG: non-2xx or reqwest Err
                        IG-->>C: 200 pod_image_url:null - store skipped, warn logged - :672-680
                    end
                end
            end
        end
    end
```
## VC-28.5 image_gen_handler — ComfyUI agent path (native pipeline), status, health
```mermaid
sequenceDiagram
    autonumber
    participant A as MCP Agent
    participant AS as agent_submit_image_job<br/>src/handlers/image_gen_handler.rs:700-703
    participant ENV as env
    participant CF as ComfyUI native API<br/>COMFYUI_URL :37
    participant POD as embedded solid-pod-rs

    ENV-->>AS: agent_key_authorised() reads VISIONCLAW_AGENT_KEY, constant-time compare<br/>fails closed if unset/empty - NO changeme-agent-key default (ADR-2093) - :50-55<br/>dev or dev-auth builds bypass to always-true - :60-63
    A->>AS: POST /image-gen/agent-submit - configure_routes :908<br/>header X-Agent-Key - :707
    alt X-Agent-Key missing or wrong - :709-716
        AS-->>A: 401 Invalid or missing X-Agent-Key - :710-712
    else authed
        AS->>AS: user_npub defaults to agent - :715-718<br/>build_workflow from IMAGE_GEN_MODEL - :738-740
        Note over AS,CF: CHANGED 2026-10 (af3dff3f): the ComfyUI Salad wrapper is deleted<br/>- COMFYUI_SALAD_URL is gone from the file - and the agent path now runs<br/>the SAME native ComfyUI pipeline as /submit via run_comfyui_job - :747, fn :458<br/>(doc comment :694-698 records why: the wrapper on port 3000 was never reached)
        AS->>CF: POST {comfyui_base}/prompt, poll /history, GET /view - :747
        CF-->>AS: ComfyJob prompt_id + filename + bytes - :459-563
        opt feature solid-pod-embed - :775-776
            AS->>POD: storage.exists/create_container/put - :782-819
            POD-->>AS: Ok(url) or None on failure (warn, non-fatal) - :815-819
        end
        AS-->>A: 200 {job_id,pod_image_url,comfyui_filename,seed} - :756-767
    end

    Note over AS: DIVERGENCE: try_store_in_pod is a no-op returning None when<br/>the solid-pod-embed feature is disabled - :822-831

    participant GJ as get_job_status<br/>src/handlers/image_gen_handler.rs:834-837
    A->>GJ: GET /image-gen/status/{job_id} - configure_routes :909
    GJ->>CF: GET {comfyui_base}/history/{job_id} - :837
    alt request errors - :861-866
        GJ-->>A: 503 ComfyUI unreachable - :861-864
    else body has job_id key - :843
        GJ-->>A: 200 status completed + outputs - :843-848
    else not found yet - :849-859
        GJ-->>A: 200 status pending or unknown by HTTP status - :850-858
    end

    participant HL as health<br/>src/handlers/image_gen_handler.rs:869-873
    A->>HL: GET /image-gen/health - configure_routes :906
    HL->>CF: GET {comfyui_base}/system_stats - :875-877 (timeout 5s :870-873)
    alt 2xx - :880
        HL-->>A: 200 status ok, vram_free/total - :878-886
    else non-2xx or unreachable - :889,893
        HL-->>A: 200 status degraded (never a 5xx) - :889-898
    end
```
