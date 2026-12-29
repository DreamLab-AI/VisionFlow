# Reader's map: one change, from proposal to verified fact

This page walks a newcomer through the DreamLab estate in the order a single change travels. Each step names the repository that owns it and links the diagram that shows it. Allow an hour if you open every diagram.

What the estate is for is in [purpose](purpose.md), in the owner's words. The rule every step serves is this one:

> A shared fact changes only when an applied change cites a human-signed decision bound to an agent-signed proposal, and the forum's governance contract is the one definition of those events.

That is a design intent, not yet an enforced invariant. The diagrams linked here describe the code on 21 December 2026, some of it merged but not deployed and some on review branches. **No step from 3 to 7 has been run against the live services.** Each diagram has a table that names the file and symbol behind every box, so you can check any of it.

## Before you start: five words

| Word | Meaning here |
|---|---|
| Event | A signed message in the Nostr format. Anyone can check who signed it without asking a server |
| Kind | The number that says what an event is for. A request for a decision is kind 31402, a decision is kind 31403 |
| Relay | The server that accepts, stores and hands out events. The forum runs one |
| Case | One question waiting for a person's decision, with its request, decision and outcome |
| Pod | Storage that belongs to one person or agent, in the Solid format |

A fuller list is in the [terminology guide](terminology.md).

## The walk

**1. Someone holds a key.** People and agents are each identified by their own Nostr key, and every service checks signatures for itself. There is no shared session. *Look at:* [where one key is used today](diagrams/estate-today/06-one-key.md), and where it does not reach yet. *Every request a pod receives is also checked against replay:* [the NIP-98 replay guard](diagrams/estate-today/04-nip98-replay-guard.md).

**2. An agent works in a workspace.** Agents run in Stratum, in containers with no network and no node key. Model calls, tools and memory each arrive through a socket held by a separate service. *Look at:* [the Stratum topology](diagrams/estate-today/07-stratum-in-place-of-agentbox.md). Older documents name Agentbox, the runtime Stratum replaced in December 2026; [what became of each part](diagrams/agentbox-to-stratum.md) is listed.

**3. The agent proposes.** The corpus is a set of Markdown notes. The agent runs `vault propose`, which checks the change, signs a request and posts it to the forum. Nothing in the corpus has changed. *Look at:* [the golden thread, step by step](diagrams/estate-today/01-the-golden-thread.md). This is the central diagram: come back to it after each later step.

**4. The forum admits the request.** The relay checks a governance event before it stores it: who signed it, which case it belongs to, whether that case is free. *Look at:* [the forum's governance ingress](diagrams/estate-today/03-forum-governance-ingress.md).

**5. A person decides.** They sign the decision with their own key, in the forum, in VisionClaw's web page, or from a headset through a remote signer they have paired. A decision can later be superseded or appealed. *Look at:* [the life of a decision](diagrams/estate-today/02-the-life-of-a-decision.md), then [how VisionClaw admits one](diagrams/estate-today/10-visionclaw-decisions.md).

**6. The change is applied.** `vault apply` checks the signed decision again, asks the forum whether it still stands, writes the page with a stamp that cites both events, and posts a receipt. For changes to its own graph VisionClaw does the same and opens a pull request. *Look at:* [the golden thread](diagrams/estate-today/01-the-golden-thread.md) for who signs what, and which parts are built.

**7. Anyone can check it.** `vault verify` reads a page's stamp and tests it against the forum's record. The Loom has its own ledger check, but nothing feeds that ledger today. *Look at:* [the Loom's ledger rules](diagrams/estate-today/17-loom-and-stratum-images.md).

**8. The corpus is published.** ontomark selects the public pages, removes references to private ones, and builds the site and its data. The finished site is scanned twice before it goes out, and any failure leaves the old site in place. *Look at:* [publishing the corpus](diagrams/estate-today/05-publishing-the-corpus.md), and [how ontomark builds it](diagrams/estate-today/14-ontomark-build.md).

**9. People and models use it.** VisionClaw draws the graph for both desktop browsers and Godot 4.8-beta2 OpenXR headsets (overview-first rendering, CUDA GPU physics and DAG layouts, Explore crossfiltering, single and dual-node grabs, spatial volumes, and shared desktop-plus-headset rooms). The Loom selects passages for a language model to answer from. *Look at:* [VisionClaw's spatial visualisation system](diagrams/estate-today/18-visionclaw-visualisation.md), [VisionClaw's sign-in, roles and integrations](diagrams/estate-today/11-visionclaw-access.md), the [VisionClaw Visualisation System Hub](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/visualisation/README.md), and the [cross-estate diagrams](diagrams/README.md).

## How the repositories stay in step

- [Which release each repository pins, and the order a release must travel](diagrams/estate-today/08-pins-and-release-order.md).
- [The shared test corpora, and who runs them](diagrams/estate-today/09-shared-test-corpora.md): how two repositories that implement the same rule are held to the same answer.
- [VisionFlow's own gates](diagrams/estate-today/16-visionflow-gates.md).

## For work on one part

| Part | Read |
|---|---|
| VisionClaw visualisation: desktop, XR, GPU physics, interaction & shared rooms | [ET-18](diagrams/estate-today/18-visionclaw-visualisation.md) · [VisionClaw Visualisation Hub](https://github.com/DreamLab-AI/VisionClaw/blob/main/docs/visualisation/README.md) · [VC Diagram Guide](diagrams/visionclaw/README.md) |
| Forum relay: schema, deletion, retention, zone keys | [ET-12](diagrams/estate-today/12-forum-relay.md) |
| Forum crates, client checks, gates | [ET-13](diagrams/estate-today/13-forum-crates-and-clients.md) |
| DreamLab's website and forum deployment | [ET-15](diagrams/estate-today/15-website-deployment.md) |
| Everything else, by repository | [Diagram index](diagrams/README.md) |

In the per-repository diagrams, a panel marked **Superseded** is history and links to what replaced it.

## Where the limits are

| Limit | Detail |
|---|---|
| Not run live | The whole path from request to receipt; the headset; the corpus publication with the new redactor |
| Not automatic | No service runs `vault apply` when a decision arrives. A person runs it |
| Other ways a fact can change | They exist, and are drawn in [the golden thread](diagrams/estate-today/01-the-golden-thread.md) |
| Open work | The [register](open-work/README.md); [current focus](current-focus.md) explains it |
| Who owns each repository's role and visibility | The [repository map](architecture/repository-map.md) |
