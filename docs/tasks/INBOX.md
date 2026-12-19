# Task Inbox

Rough feature ideas go here. Organize items into atomic packets in `docs/tasks/ready/` (using [TEMPLATE.md](TEMPLATE.md)) before workers pick them up.

<!-- Add feature notes below -->

## Deferred / Future Ideas (from earlier triage into T-001..T-007)

- **Project export/import bundles:** Package a project's `project.json` alongside its relative assets (reference images, workflows, prompts) into an exportable archive and support importing onto another machine.
- **Client / server execution mode:** Allow a `ligma` instance to act as either a client or a remote execution server so a project exported/synced from one machine can run inference on another machine.
- **Workspace editing features:** Populate the left `workspace` panel with prompt editing, reference image management, model selection, and workflow controls.
- **Preview panel media rendering:** Render generated images and video clips in the right `preview` panel using Rune image/media APIs.
- **Hugging Face OAuth 2.0 + PKCE sign-in:** Optional v2 browser login flow alongside user access tokens (`docs/context/huggingface.md`).
