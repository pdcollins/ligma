# Task Inbox

Rough feature ideas go here. Organize items into atomic packets in `docs/tasks/ready/` (using [TEMPLATE.md](TEMPLATE.md)) before workers pick them up.

<!-- Add feature notes below -->
-- UI feature work

UI work, I want to add the following and remove placeholders in the current ui.

Top title bar, shows ligma - <project_name> (project_name not yet defined, use placeholder), center aligned. Referred to as title bar

Bottom anchored bar, left aligned status text which will be populated by ongoing processes, referred to as status bar

Left panel of icon buttons that expands/collapses with each icon button, and expands to a menu, more icons/features will be added here, start with a gear icon, referred to as menu bar or main menu

Layout is basically similar to VS code / antigravity UI

Main workspace will be 2 panels split vertically, the left panel will be for editing features (not yet implemented) and the right panel will be for showing preview of the output, left panel referred to as workspace, right panel referred to as preview

-- Project scaffolding

User will be able to create/save a project, all settings for the project, output structure, config/prompts, everything configurable will eventually be part of a Project. Add folder icon in the main menu to select projects, open a project on disk, show existing projects that have been opened/linked. The concept of a project should be exportable as a .json config alongside any relevant files, for example a project would have reference images, prompts, models to use, workflows, etc. These aren't defined yet but just to give an idea. Projects will eventually be importable. In the future, a project can be exported from one system, imported into another, executed on a different system, etc. This application will act as both a client and server.

-- Persistant application config

Persistent application settings to maintain non-Project settings, this includes projects that have been opened and are in the project list. See other comments in project structure, also add a gear icon in the main menu which will always be at the top and it will expose global settings as I add them.

-- Huggingface settings

New option in the main menu, use huggingface icon if it's available or just HF or something. Supports log in, auth. Shows models that have been downloaded in huggingface cache. User can download a model from this menu, it will download to HF cache directory, requires a search possibly autocomplete if available. Models organized by main use cases, Local Inference / Image Generation / Video Generation for organization.