# Task Inbox

Rough feature ideas go here. Organize items into atomic packets in `docs/tasks/ready/` (using [TEMPLATE.md](TEMPLATE.md)) before workers pick them up.

<!-- Add feature notes below -->

## Deferred / Future Ideas (from earlier triage into T-001..T-007)

- **Hugging Face OAuth 2.0 + PKCE sign-in:** Optional v2 browser login flow alongside user access tokens (`docs/context/huggingface.md`).

## Completed from Inbox

- ~~**Project export/import bundles:**~~ Implemented in `src/bundle.rs` (`.ligma-bundle` checksummed portable archive + Export/Import in Projects drawer + streaming job bundles).
- ~~**Client / server execution mode:**~~ Implemented in `src/network.rs` (persisted LAN server mode, UDP discovery, Initialize LAN firewall helper, remembered servers, project Execution Target with server-driven warnings/models, and shared local+remote Visual Working Queue).
- ~~**Workspace editing features:**~~ Implemented with split tree + Simple/Advanced editors, work items, prompts, reference previews, and output history.
- ~~**Preview panel media rendering:**~~ Implemented with Rune image previews, video metadata cards, read-only error reports, and right-click file actions.
