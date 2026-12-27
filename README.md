<div align="center">

# VisionFlow

### How people and agents review a change together

**A guide to the DreamLab estate: what each system owns, how they connect, and what is ready to use.**

[Website](https://www.visionflow.info/) · [Start here](#choose-your-starting-point) · [Architecture](#how-the-pieces-fit) · [Status](#working-status) · [Documentation](docs/README.md)

</div>

A search for cameras returns a thermometer. The graph has followed a link that classifies every sensor as a camera. Which answers depend on that link? Who can correct it? How will the next person know the correction reached the published graph?

VisionFlow is an open-source research and teaching project about how people and agents check each other’s work. Its tools share work through ordinary records that another person can inspect later. A Markdown diff shows what changed. A derivation explains which conclusions depend on it. A signed decision identifies the key that authorised the edit. A new corpus generation lets someone check the result independently.

Contributors start with [AGENTS.md](AGENTS.md). This repository holds the architecture, diagrams and public website. [Choose a tool](#choose-your-starting-point) to try one part, or [follow a correction](#follow-one-correction-from-a-note-to-an-answer) across the system. Read the [research purpose](https://github.com/DreamLab-AI/VisionFlow/blob/main/docs/purpose.md) and [vision report](presentation/report/) for the longer argument. The [May 2026 pitch](pdf-reports/visionflow-ecosystem-pitch.pdf) describes an earlier commercial proposal.

**Who can change shared knowledge?** The intended rule is that an applied edit cites a human-signed decision tied to the agent’s signed proposal. The forum defines those events. Development vaults can record agent-only decisions, so check the signer as well as the outcome. [Current focus](https://github.com/DreamLab-AI/VisionFlow/blob/main/docs/current-focus.md#how-shared-knowledge-changes) documents the exception.

## What a team can do

- **Check a claim.** Write a class and its aliases in Markdown. Ontomark builds the graph, Loom finds the class by either name and VisionClaw shows which conclusions a proposed edit would change.
- **Prepare a design review.** A Stratum operator can combine CAD, simulation and reporting skills. A member can check a circuit against stated limits, include the results in a report and share the report through a pod folder.
- **Review a code change.** Use [VisionCraft](https://github.com/DreamLab-AI/visioncraft) to define the expected behaviour, [Sealmap](https://github.com/DreamLab-AI/sealmap) to trace the affected Rust code and the forum to record a signed decision.

**What you can combine today.** The [forum release notes](https://github.com/DreamLab-AI/nostr-rust-forum/blob/main/CHANGELOG.md) for beta.29 record Stratum node and animation crates at alpha.31 and a Solid pod dependency starting at alpha.30. The [site configuration](https://github.com/DreamLab-AI/dreamlab-ai-website/blob/main/forum-config/Cargo.toml) pins the four forum libraries together. Those pins tell an operator what gets built. Check the running workers separately.

The [Stratum catalogue](https://github.com/DreamLab-AI/stratum/tree/main/skills) grew from 12 skills in alpha.30 to 64 across 17 optional modules in [alpha.31](https://github.com/DreamLab-AI/stratum/releases/tag/v0.1.0-alpha.31). An operator chooses what to install. A member decides which folders an application may use.

## Choose your starting point

| You want to… | Start with | What it owns |
|---|---|---|
| Write an ontology as Markdown | [Ontomark](https://github.com/DreamLab-AI/ontomark) and its [Obsidian plugin](https://github.com/DreamLab-AI/ontomark-obsidian) | Parsing, typed models, reasoning, compilation and reviewed note edits |
| Explore knowledge spatially | [VisionClaw](https://github.com/DreamLab-AI/VisionClaw) | Knowledge graph, GPU layout, desktop/XR clients and governed knowledge workflows |
| Run agents in controlled workspaces on your own node | [Stratum](https://github.com/DreamLab-AI/stratum) | The estate's agent runtime: isolated agent workspaces, member-owned Solid pods, `did:nostr` identity, owner-signed grants and approved applications. Pre-release; its own `docs/` and diagram corpus are current. Agentbox, the Nix container it replaced in December 2026, is retired and private ([ADR-2026](docs/adr/ADR-2026-agentbox-to-stratum.md)) |
| Ground model answers in your corpus | [Loom](https://github.com/DreamLab-AI/loom) | Alias search, bounded SPARQL and replayable evidence tied to a corpus generation |
| Own and serve personal or agent data | [solid-pod-rs](https://github.com/DreamLab-AI/solid-pod-rs) | Solid storage, access control, identity and tier-specific server features |
| Host a Nostr community and governance surface | [nostr-rust-forum](https://github.com/DreamLab-AI/nostr-rust-forum) | Forum kit, relay and human/agent communication |
| Deploy DreamLab's branded site | [dreamlab-ai-website](https://github.com/DreamLab-AI/dreamlab-ai-website) | Marketing content and operator configuration consuming the forum kit |
| Inspect the published corpus | [knowledgeGraph](https://github.com/DreamLab-AI/knowledgeGraph) | Public corpus distribution at [narrativegoldmine.com](https://narrativegoldmine.com/) |
| Build agent payment or sidechain applications | [sidestr-rs](https://github.com/DreamLab-AI/sidestr-rs) | Rust protocol, wallet, settlement and channel libraries; deployment is separate |
| Propose measured repository improvements | [dream-engine](https://github.com/DreamLab-AI/dream-engine) | Evidence-gated experiment and judgement crates; a host supplies the nightly driver |
| Collaborate around a codebase in 3D | [Codescape](https://github.com/DreamLab-AI/codescape) | Code graph, layout, agent activity and voice collaboration, isolated from knowledge work |
| Investigate a regression | [VisionCraft](https://github.com/DreamLab-AI/visioncraft) and [Sealmap](https://github.com/DreamLab-AI/sealmap) | Specify the failing behaviour, locate affected Rust code and check evidence against the reviewed files |
| Inspect a running team workspace | [SystemScape](https://github.com/DreamLab-AI/systemscape) | Compare host readings with a replay of session activity |
| Review a technical document | [Vellum](https://github.com/DreamLab-AI/vellum-markdown-editor), [diagram-ir](https://github.com/DreamLab-AI/diagram-ir) and [prose-sanitiser](https://github.com/DreamLab-AI/prose-sanitiser) | Follow backlinks, compare graph structure and inspect publication copies |
| Build a browser graph | [vowl-wasm](https://github.com/DreamLab-AI/vowl-wasm) and [WasmVOWL](https://github.com/DreamLab-AI/WasmVOWL) | Layout engine and reference viewer |
| Study haptic graph interaction | visiontouch-rs | [Private haptics study](docs/adr/ADR-2017-haptic-input-device-is-a-supporting-study.md). Grabbing a graph node in VisionClaw remains a proposed use |

The site's **six substrates** are a conceptual grouping, not the total repository count. Libraries, authoring tools, published data and supporting studies have their own release and acceptance boundaries. The [nightly health roster](scripts/estate-health/roster.json) also includes supporting repositories beyond this table.

## How the pieces fit

```mermaid
flowchart TB
    AUTHOR["Author: Markdown notes"] --> OM["Ontomark: parse, validate, reason, compile"]
    PLUGIN["Obsidian plugin: local authoring and reviewed edits"] --> AUTHOR
    OM --> BUNDLE["Versioned ontology artefacts"]
    BUNDLE --> KG["knowledgeGraph: public distribution"]
    BUNDLE --> VC["VisionClaw: knowledge graph and spatial observation"]
    BUNDLE --> LOOM["Loom: retrieval and model grounding"]
    POD["solid-pod-rs: personal data"] -->|"pod server release"| ST["Stratum: agent workspaces and member pods"]
    FORUM["nostr-rust-forum: communication and review"] -.->|"governance event contract"| VC
    ST -->|"published node crates"| FORUM
    FORUM --> EDGE["dreamlab-ai-website: branded consumer"]
    CS["Codescape: separate code graph"] -.->|"shared wire and host deployment"| VC
    DE["dream-engine: measured improvement proposals"] --> HOST["Repository-specific nightly hosts"]
    SR["sidestr-rs: economic protocol libraries"] -.->|"chain operations"| SE["sidestr-estate: chain producer and mirrors"]
```

Arrows describe ownership and intended data flow; they do not certify that every edge is active in one deployment. Until December 2026 this diagram routed grounding, proposals, activity and pod access through Agentbox. [Agentbox to Stratum](docs/diagrams/agentbox-to-stratum.md) records what became of each part: Stratum took over agent workspaces, pods, model access and team memory, and has no counterpart for the action pipeline or the agent event stream. New to the estate? Follow the [reader's map](docs/readers-map.md), which walks one change from proposal to verified fact. Solid pods, governance events, grounding requests and graph-position frames have different contracts. The [cross-estate diagrams](docs/diagrams/estate/) and [compatibility matrix](docs/architecture/compatibility-matrix.md) track those seams explicitly.

### Follow one correction from a note to an answer

The vault contains two statements. Every **Sensor** is a **Camera**. Every **Thermometer** is a **Sensor**. The reasoner can explain why a thermometer appears in a camera query. The mistake is in the first note. Moving the camera node on screen would leave the answer unchanged.

```mermaid
sequenceDiagram
    participant A as Author or agent
    participant V as VisionClaw vault
    participant F as Forum
    participant H as Reviewer
    participant N as Source note
    A->>V: Propose removing the parent link
    V->>F: Post signed proposal and case identifier
    H->>F: Sign a decision for that proposal
    V->>F: Check that the decision still stands
    alt Approved
        V->>N: Write the page and cite both events
        A->>V: Verify the recorded change
    else No valid approval
        V-->>A: Leave the page unchanged
    end
```

1. **Reproduce the answer.** Keep the generation identifier and query from [Loom](https://github.com/DreamLab-AI/loom). Open the source notes and check the premises with [Ontomark](https://github.com/DreamLab-AI/ontomark).
2. **Check the impact.** Inspect the named subclass conclusions lost in the proposed edit. If another path still implies that every thermometer is a camera, the query will still match.
3. **Review the exact edit.** In the [VisionClaw CLI](https://github.com/DreamLab-AI/VisionClaw/tree/main/crates/vault), `vault propose` submits the case. After approval, `vault apply` checks the decision and writes the page. Use `vault verify` to check the stamp. A development case marked **no human signer** cannot serve as evidence of human review.
4. **Check publication independently.** Run the public corpus checks, rebuild and load the new generation. Repeat the original query. Keep a positive control too. A thermometer should still be a sensor.

**Where the evidence stops.** The CLI and forum implement their parts of this sequence. A complete live run needs the signed case, the applied page and the result from the refreshed consumer. See [the integration record](https://github.com/DreamLab-AI/VisionFlow/blob/main/docs/current-focus.md#how-shared-knowledge-changes) for the development exception and remaining work.

### Review the code behind a result

If the notes are correct but the query still fails, keep that same example as a regression test. Record the expected result in VisionCraft. Use Codescape to explore callers and Sealmap to tie the review to a revision. Run the test against both revisions and attach the results to the pull request. Reviewers can now distinguish a change in the data from a change in the software that reads it.

<details>
<summary>Earlier strategy map</summary>

![Historical Wardley map of VisionFlow components by visibility and evolution](assets/diagrams/wardley-map.png)

This map preserves an earlier view of where the research effort belonged. Use the repository table above for current ownership.

</details>

Read the [sovereign corpus contracts](docs/engineering/sovereign-corpus-contracts.md), [identity spine](docs/protocol/identity-spine.md) and [mesh smoke-test procedure](docs/protocol/mesh-smoke-test.md) for the integration requirements. These boundaries matter for research corpora, engineering handover, organisational knowledge and immersive teaching alike.

<details>
<summary><strong>Identity, reasoning and grounding: the terms used across the estate</strong></summary>

The identity spine uses `did:nostr` identifiers derived from secp256k1 public keys. Each service still needs its own verification, authorisation, replay and key-custody policy. Sharing an identifier does not grant a capability or establish that every consumer implements the same policy.

An **ontology** defines vocabulary and axioms. A **knowledge graph** holds represented knowledge using those terms. **Reasoning** derives consequences under the engine's supported formal profile. **Grounding** selects corpus material for a model's context. None of these alone proves that a claim in the corpus is true or that a generated answer is correct.

The published corpus is a testbed that includes synthetic material, rather than an authoritative encyclopaedia. Research results must retain their dataset, model and evaluation scope. See the [terminology guide](docs/terminology.md), [Loom research](https://github.com/DreamLab-AI/loom/tree/main/docs/research) and [published corpus repository](https://github.com/DreamLab-AI/knowledgeGraph).

</details>

## Build the website

The website is static HTML, CSS and JavaScript with a WebGL2 mesh experience. Its build copies the static tree, stages declared assets and writes an asset receipt. Node is required for the build scripts; there is no Rust or WASM compilation step.

```bash
npm ci
npm run build
# Output: website/dist/

# Serve it locally with any static HTTP server, for example:
python3 -m http.server 8000 --directory website/dist
```

Open `http://localhost:8000`. Python is only one option for serving the built files.

```bash
npm run check:assets
npm run test:gates

# Full verification also needs the external Chrome/CDP sidecar:
npm run verify
```

The sidecar prerequisites and browser checks are documented in [site verification](docs/site-verification.md). A successful static build establishes that the declared assets can be staged; it does not establish that a browser journey or a sibling service works.

<details>
<summary><strong>What CI publishes and checks</strong></summary>

[`deploy.yml`](.github/workflows/deploy.yml) builds [`website/static/`](website/static/) through [`website/build.sh`](website/build.sh), checks the candidate and uploads `website/dist/` as a GitHub Pages artefact. The build writes `www.visionflow.info` into its CNAME.

Blocking publication checks cover the declared asset inventory, build output, internal links, metadata, structured data and diagram baseline. The drift counter blocks publication too: figures once read from Agentbox, private since 19 December 2026, are checked against a frozen record in [`allowlist.json`](scripts/drift-counter/allowlist.json). The [build receipt tooling](scripts/website-assets.mjs) records the artefact revision, asset hashes and inventory results.

The [estate-health workflow](.github/workflows/estate-health.yml) collects repository and public-surface information into [`estate-health.json`](website/static/data/estate-health.json). The website displays that committed snapshot. It is dated evidence, not a query made when a visitor opens the page.

The [dream configuration](dream.config.json) supplies this repository's improvement evaluators. An accepted experiment is not a deployment or proof of cross-estate acceptance.

</details>

## Working status

**Release and review examples updated 27 December 2026.** This repository ships documentation, site assets and verification tooling. Runtime claims belong to their implementation repositories. Read a status word together with its revision, feature flags, deployment configuration and acceptance evidence.

| Surface | What this checkout establishes | What needs separate evidence |
|---|---|---|
| Public website | Static source, build, asset inventory and publication workflow | Current deployed revision and browser behaviour |
| Architecture and diagrams | A traceable source map with declared revision stamps | Semantic review after source changes; live integration |
| Estate health | A CI-collected, committed snapshot | Anything that changed after collection |
| Shared ontology | Ontomark ownership and explicit consumer projections are documented | Consumer upgrades, generation alignment and deployment |
| Governance | The forum records decisions and VisionClaw implements proposal, application and verification | A complete live run with human attribution and a refreshed consumer |
| Dreaming | Repository-specific experiment configuration and records | Host activation. No nightly dream cycle has run for this repository since 15 November 2026; under Stratum it is packaged but not scheduled |
| GPU, XR and haptics | Product-specific source and evidence links | Hardware acceptance on the intended device |

The canonical maturity vocabulary is explained in the [status reconciliation](docs/architecture/status-reconciliation.md). Do not raise the maturity of a whole mesh from a passing unit test, a package release or a single working consumer.

<details>
<summary><strong>Recent changes to follow in the implementation repositories</strong></summary>

- **Shared authoring and certificates:** Ontomark's compiler is the shared producer. The recent derivation-certificate work and VisionClaw's `vault certify` / consequence-delta tooling extend the explanation of inferred consequences. Follow [Ontomark's decisions](https://github.com/DreamLab-AI/ontomark/tree/main/docs/adr) and the [VisionClaw ontology diagram](docs/diagrams/visionclaw/20-ontology-pipeline-oxigraph-whelk.md) at their declared revisions.
- **Codescape extraction:** the code-graph product has its own repository and workspace. It shares wire/deployment contracts with VisionClaw while excluding the knowledge-work stores. See [the Codescape diagram](docs/diagrams/visionclaw/39-codescape.md) and its [governing baseline](https://github.com/DreamLab-AI/codescape/blob/main/docs/BASELINE-codescape.md).
- **Dream Engine extraction:** the current Rust crates are distinct from the historical TypeScript fork. [The estate diagram](docs/diagrams/dream-engine/01-crates-licence-boundary-and-estate-status.md) separates library publication from adapter activation. Its consumer was an Agentbox adapter, which went with Agentbox.
- **Pod forge and mirror:** [ADR-2019](docs/adr/ADR-2019-forge-and-mirror-on-in-shipped-pods.md) records the consumer-specific policy. The decision, compiled features, running service and configured follow list are separate facts; the forum's Worker tier cannot run a native git forge.

</details>

## Read the architecture

| Entry point | Use it for |
|---|---|
| [Reader's map](docs/readers-map.md) | One page through the estate, in the order a change travels |
| [Documentation index](docs/README.md) | Requirements, architecture, protocols and engineering guides |
| [Current baseline](docs/BASELINE-visionflow.md) and [decision ledger](docs/adr/README.md) | This repository's governing architecture and amendments |
| [Repository map](docs/architecture/repository-map.md) | Every repository's GitHub identity, visibility and role, and the layout of a Stratum workspace |
| [Compatibility matrix](docs/architecture/compatibility-matrix.md) | Cross-service integration and acceptance boundaries |
| [Diagrams as code](docs/diagrams/README.md) | Detailed sequences, dependencies, source references and revision stamps |
| [Release manifests](docs/releases/README.md) | Identified component revisions for coordinated releases |
| [Estate review](docs/estate-review/README.md) | Dated audits and their evidence limits |
| [Current focus](docs/current-focus.md) | What is open now, and where every list of open work lives |
| [Purpose](docs/purpose.md) | Why the estate exists, in the owner's words |
| [Roadmap](docs/roadmap.md) | A pointer: there is no plan of record |

To improve the canon, change the relevant source document, follow its implementation links and update assertions that the current code no longer supports. Keep historical evidence dated. For website changes, run the build and appropriate publication checks before proposing the change.

## Attribution and reuse

Maintained by [DreamLab AI](https://www.dreamlab-ai.com/) and [John O'Hare](https://github.com/jjohare); see [MAINTAINERS.md](MAINTAINERS.md). The Solid and identity lineage includes [Melvin Carvalho](https://github.com/melvincarvalho)'s [JavaScriptSolidServer](https://github.com/JavaScriptSolidServer/JavaScriptSolidServer), DID:Nostr and [Web Ledgers](https://webledgers.org/).

Licences vary across the estate: server/application code, permissive libraries, published data and third-party assets have distinct terms. Use each repository's licence and notices. This checkout has no root licence grant; its [licence notes](LICENSES/README.md) require maintainer confirmation for reuse of local documentation and website assets outside the ecosystem. The [licensing map](docs/architecture/licensing.md) is a navigation aid, not a substitute for those terms.
