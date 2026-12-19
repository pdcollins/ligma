---
id: T-003
slug: project-data-model
branch: feat/T-003-project-data-model
assignee: local   # local | gemini
context:
  - docs/context/rust.md
  - docs/dependencies.md
files:
  - src/project.rs
  - src/main.rs
---

## Goal
Implement the portable, self-contained `Project` data model (`project.json` + relative directory layout) designed for future cross-machine export/import and client/server execution.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-002` (`serde` + `serde_json` already in `Cargo.toml`).
- Keep all asset, output, and reference paths inside `Project` strictly **relative** to the project directory (reject absolute paths or `..` traversal components) so projects remain portable across machines and OSes.
- Keep `src/project.rs` pure Rust I/O + validation (UI wiring is handled in `T-004`).

## Design Spec
- `src/project.rs` (wired as `mod project;` in `src/main.rs`):
  - Constant `PROJECT_FILE: &str = "project.json"` and `PROJECT_SCHEMA_VERSION: u32 = 1`.
  - `Project` struct (`Serialize`, `Deserialize`, `Clone`, `Debug`, `PartialEq`):
    - `schema_version: u32`
    - `name: String`
    - `output_dir: String` (default `"outputs"`)
    - `assets_dir: String` (default `"assets"`)
    - `reference_images: Vec<String>` (relative paths under project root)
    - `prompts: ProjectPrompts` (`positive: String`, `negative: String`, `expand_prompt: bool`)
    - `models: ProjectModels` (`image_model: Option<String>`, `video_model: Option<String>`, `llm_model: Option<String>`)
    - `workflows: Vec<WorkflowRef>` (minimal placeholder struct with `name: String`, `kind: String`, `config: serde_json::Value` for future workflow definitions)
  - `ProjectHandle` / loaded bundle holding `(root: PathBuf, project: Project)`.
  - Functions:
    - `validate_relative_path(rel: &str) -> Result<(), ProjectError>` (rejects empty, absolute, `..`, or Windows/Unix root prefixes).
    - `Project::validate(&self) -> Result<(), ProjectError>` (validates non-empty `name`, `output_dir`, `assets_dir`, and all `reference_images`).
    - `Project::create(root: &Path, name: impl Into<String>) -> Result<Project, ProjectError>` (creates `root`, `outputs/`, `assets/`, writes `project.json` atomically).
    - `Project::load(path: &Path) -> Result<(PathBuf, Project), ProjectError>` (accepts either a project directory containing `project.json` or a direct path to `project.json`, validates schema & relative paths).
    - `Project::save(&self, root: &Path) -> Result<(), ProjectError>` (validates and writes `project.json` atomically via temp file + rename).
    - `Project::to_export_json(&self) -> Result<String, ProjectError>` (pretty-printed portable JSON manifest).

## Success Criteria
- `Project::create` scaffolds `project.json`, `assets/`, and `outputs/` cleanly in a temp directory.
- `Project::load` loads both by directory path and by direct `project.json` path, round-tripping all fields.
- `Project::validate` rejects empty names, absolute paths (e.g., `/etc/passwd`), and parent traversal (`../outside.png`).
- `Project::save` updates `project.json` atomically and preserves existing data on validation error.
- All unit tests run cleanly in temporary directories with zero writes to the repo tree.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
