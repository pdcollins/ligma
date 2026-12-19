# ligma docs

- [architecture.md](architecture.md) — Minimal outline of the UI, IPC boundary, Python worker, and planned milestones.
- [design/work-items-and-worker.md](design/work-items-and-worker.md) — Design for project work items, DAG chaining, horizontal split tree/editor workspace, and generalized Python worker.
- [dependencies.md](dependencies.md) — All required/planned dependencies and step-by-step install guide (macOS & Arch Linux).
- [context/](context/README.md) — Distilled, short-context Markdown references for local LLMs (e.g., Qwen4).
- [tasks/](tasks/README.md) — Minimal Git-native task queue (`INBOX.md`, `ready/`, `done/`) and worker loop protocol.

## Conventions

- Keep docs short and factual. Update `docs/context/*.md` only when pinned library versions or APIs change.
- Link to pinned Rune rev `477074258972d2fed0321a2c11b7a625d91f47d7` for upstream details rather than copying large manuals.
