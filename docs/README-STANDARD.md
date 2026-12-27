# VisionFlow Estate README Standard

This specification defines the visual grammar, section order, media rules, and editorial boundaries for every repository in the VisionFlow estate. It exists so human contributors and coding agents improve READMEs *within* a shared design instead of swinging between bloated manifestos, austerity purges, and mechanical troubleshooting templates.

## Core Principles

1. **Show, then explain, then prove.** A reader should understand what a project does and *see* it working within the first screen.
2. **Keep caveats in their lane.** Engineering honesty is a core DreamLab value — host-trial ledgers, explicit trust boundaries, and clear alpha/beta status are strengths. Put them in **one** concise metadata line near the top and **one** dedicated `## Maturity` / `## Working status` (and `## Who you trust` where applicable) section near the bottom, linking out to `docs/status.md` or evidence records. Do **not** undercut every capability paragraph with inline negative footnotes.
3. **Never inject generic troubleshooting blocks above the fold.** Do not prepend hypothetical "Suppose X happens / If Y check Z" tables ahead of the hero, visual gallery, or capability overview.
4. **Stay true to the code and the current estate.** Reflect current versions, crates, CLI commands, and Stratum-era boundaries ([ADR-2026](adr/ADR-2026-agentbox-to-stratum.md)). Describe Agentbox only as historical/retired where lineage matters.
5. **Respect each repository's voice and UK English house style.** Use UK spelling (`licence`, `authorised`, `catalogue`, `organisation`, `colour`) consistently across DreamLab prose while keeping upstream API/code identifiers exact.

## Three Repository Tiers

| Tier | Applies to | Media requirement | Typical length |
|---|---|---|---|
| **Tier 1 — Flagships** | `VisionFlow`, `stratum` | Animated hero GIF or crisp visual hero + illustrated capabilities tour (SVGs/screenshots) + architecture diagram | 200–320 lines |
| **Tier 2 — Interactive Products & Surfaces** | `VisionClaw`, `codescape`, `systemscape`, `vellum-markdown-editor`, `ontomark-obsidian`, `nostr-rust-forum`, `dreamlab-ai-website`, `loom`, `knowledgeGraph` | Hero visual / GIF / screenshot gallery right near the top (`See it` / `Preview`) + architecture diagram | 150–350 lines |
| **Tier 3 — Engines, Libraries, Protocols, Sidecars & Private Ops** | `ontomark`, `solid-pod-rs`, `vowl-wasm`, `WasmVOWL`, `sidestr-rs`, `sidestr-dreamlab*`, `sealmap`, `dream-engine`, `visioncraft`, `prose-sanitiser`, `diagram-ir`, `vitrine-object-sidecar`, `THG-world-record-attempt`, `dreamlab-stratum`, `visionGraph`, `sidestr-estate`, `agentbox`, `visiontouch-rs` | Architecture diagram (SVG or Mermaid) and/or real output figures/renders where available + clean badge strip | 60–260 lines |

## Standard Section Order

Every estate README follows this flow (omitting optional sections only when genuinely not applicable, such as mirror repos):

1. **Hero & Identity (protected above-the-fold zone)**
   - Centered visual banner / hero GIF / icon (where applicable)
   - `# Title` + **one memorable bold tagline**
   - 2–3 crisp sentences stating what it does and why it exists
   - Compact metadata/badge bar (maximum 4–6 purposeful badges or clean `·` metadata strip: language, licence, release, CI, status anchor)
   - One-line jump bar (`Quick start · Capabilities · Architecture · VisionFlow · Status · Docs`)
2. **See It / Try It Now**
   - Immediate visual proof (screenshot gallery, animated GIF, live terminal demo, or 30-second minimal example)
3. **Capabilities Tour**
   - Outcome-oriented capability blocks pairing real diagrams/screenshots with concise bullets and cross-repo synergies
4. **Architecture & Where It Sits in VisionFlow**
   - One clear diagram (SVG or Mermaid)
   - A uniform **Where it sits in VisionFlow** table/section naming exact sibling relationships and integration seams across the current Stratum-era estate
5. **Quick Start / Install**
   - Copy-pasteable commands to build, run, or try locally; deep operator runbooks live in `docs/` or `deploy/`
6. **Maturity & Trust Model**
   - Honest separation of what is proven on real hosts vs source-only vs planned, plus explicit trust boundaries (`Who you trust`), linking to `docs/status.md` or evidence records
7. **Resources & Licence**
   - Grouped links to docs, ADRs, diagrams, releases, attribution, and licence

## Exemplars

- **Flagship runtime:** [`stratum/README.md`](https://github.com/DreamLab-AI/stratum/blob/main/README.md) — animated hero GIF, live Rust terminal/capybara preview, illustrated SVG capabilities tour, clean cross-estate synergies, dedicated `Maturity` and `Who you trust` sections.
- **Interactive visual products:** [`codescape`](https://github.com/DreamLab-AI/codescape), [`systemscape`](https://github.com/DreamLab-AI/systemscape), [`vellum-markdown-editor`](https://github.com/DreamLab-AI/vellum-markdown-editor), [`ontomark-obsidian`](https://github.com/DreamLab-AI/ontomark-obsidian).
- **Estate front door:** [`VisionFlow/README.md`](../README.md).
