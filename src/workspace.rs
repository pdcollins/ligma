//! Workspace selection state, editable work-item config projection, and preview state.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use rune::Image;

use crate::project::{
    InputRole, ModelAdapter, ModelTuning, Project, PromptFormat, SystemConfig, WorkInput, WorkItem,
    WorkItemKind,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConfigEditMode {
    #[default]
    Simple,
    Advanced,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TreeSelection {
    #[default]
    None,
    SystemConfig,
    WorkItemPrompt(String),
    WorkItemExpandedPrompt(String),
    WorkItemNegative(String),
    WorkItemConfig(String),
    WorkItemInput {
        work_item_id: String,
        input_idx: usize,
    },
    PromptFile(String),
    OutputFile(String),
}

impl TreeSelection {
    pub fn work_item_id(&self) -> Option<&str> {
        match self {
            TreeSelection::WorkItemPrompt(id)
            | TreeSelection::WorkItemExpandedPrompt(id)
            | TreeSelection::WorkItemNegative(id)
            | TreeSelection::WorkItemConfig(id)
            | TreeSelection::WorkItemInput {
                work_item_id: id, ..
            } => Some(id.as_str()),
            _ => None,
        }
    }

    pub fn supports_simple_mode(&self) -> bool {
        matches!(
            self,
            TreeSelection::SystemConfig | TreeSelection::WorkItemConfig(_)
        )
    }

    pub fn is_json(&self) -> bool {
        self.supports_simple_mode()
    }

    pub fn title(&self, project: Option<&Project>) -> String {
        match self {
            TreeSelection::None => "Editor".to_owned(),
            TreeSelection::SystemConfig => "System Config".to_owned(),
            TreeSelection::WorkItemPrompt(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Prompt — {name}")
            }
            TreeSelection::WorkItemExpandedPrompt(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Expanded Prompt — {name}")
            }
            TreeSelection::WorkItemNegative(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Negative Prompt — {name}")
            }
            TreeSelection::WorkItemConfig(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Tuning — {name}")
            }
            TreeSelection::WorkItemInput { work_item_id, .. } => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *work_item_id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(work_item_id.as_str());
                format!("Reference — {name}")
            }
            TreeSelection::PromptFile(rel) => format!("File — {rel}"),
            TreeSelection::OutputFile(rel) => format!("Output — {rel}"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectFilesSnapshot {
    pub prompts: Vec<String>,
    pub assets: Vec<String>,
    pub outputs: Vec<String>,
    pub file_sizes: BTreeMap<String, u64>,
    pub project_total_bytes: u64,
    pub prompts_bytes: u64,
    pub assets_bytes: u64,
    pub outputs_bytes: u64,
    pub work_item_bytes: BTreeMap<String, u64>,
}

impl ProjectFilesSnapshot {
    pub fn scan(project_root: &Path, project: &Project) -> Self {
        let prompt_entries =
            crate::project::list_relative_files_with_sizes(project_root, &project.prompts_dir);
        let asset_entries =
            crate::project::list_relative_files_with_sizes(project_root, &project.assets_dir);
        let output_entries =
            crate::project::list_relative_files_with_sizes(project_root, &project.output_dir);

        let mut file_sizes = BTreeMap::new();
        let mut prompts_bytes = 0u64;
        let mut assets_bytes = 0u64;
        let mut outputs_bytes = 0u64;

        let prompts: Vec<String> = prompt_entries
            .into_iter()
            .map(|(p, sz)| {
                prompts_bytes = prompts_bytes.saturating_add(sz);
                file_sizes.insert(p.clone(), sz);
                p
            })
            .collect();
        let assets: Vec<String> = asset_entries
            .into_iter()
            .map(|(p, sz)| {
                assets_bytes = assets_bytes.saturating_add(sz);
                file_sizes.insert(p.clone(), sz);
                p
            })
            .collect();
        let outputs: Vec<String> = output_entries
            .into_iter()
            .map(|(p, sz)| {
                outputs_bytes = outputs_bytes.saturating_add(sz);
                file_sizes.insert(p.clone(), sz);
                p
            })
            .collect();

        // Compute per-work-item disk usage across all retained output files belonging to each item.
        let mut work_item_bytes: BTreeMap<String, u64> = BTreeMap::new();
        let mut accounted_paths: BTreeSet<String> = BTreeSet::new();
        for rec in &project.output_history {
            if let Some(&sz) = file_sizes.get(&rec.path)
                && accounted_paths.insert(rec.path.clone())
            {
                let entry = work_item_bytes.entry(rec.work_item_id.clone()).or_insert(0);
                *entry = entry.saturating_add(sz);
            }
        }
        for wi in &project.work_items {
            if let Some(&sz) = file_sizes.get(&wi.output_path)
                && accounted_paths.insert(wi.output_path.clone())
            {
                let entry = work_item_bytes.entry(wi.id.clone()).or_insert(0);
                *entry = entry.saturating_add(sz);
            }
        }

        let project_total_bytes = crate::project::directory_size_bytes(project_root);

        Self {
            prompts,
            assets,
            outputs,
            file_sizes,
            project_total_bytes,
            prompts_bytes,
            assets_bytes,
            outputs_bytes,
            work_item_bytes,
        }
    }

    pub fn total_work_items_bytes(&self) -> u64 {
        self.work_item_bytes
            .values()
            .copied()
            .fold(0u64, u64::saturating_add)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReport {
    pub work_item_id: String,
    pub work_item_name: String,
    pub stage: String,
    pub summary: String,
    pub details: String,
    pub exit_code: Option<i32>,
}

impl ExecutionReport {
    pub fn formatted_text(&self) -> String {
        let mut out = format!(
            "Work Item: {} ({})\nStage: {}\nSummary: {}\n",
            self.work_item_name, self.work_item_id, self.stage, self.summary
        );
        if let Some(code) = self.exit_code {
            out.push_str(&format!("Exit Code: {code}\n"));
        }
        if !self.details.trim().is_empty() {
            out.push_str("\n--- Details / Logs ---\n");
            out.push_str(self.details.trim());
            out.push('\n');
        }
        out
    }
}

#[derive(Clone, Debug, Default)]
pub enum PreviewContent {
    #[default]
    Empty,
    Missing(String),
    PendingUpstream {
        upstream_name: String,
        expected_path: String,
    },
    Image {
        rel_path: String,
        image: Image,
        bytes_len: u64,
    },
    Video {
        rel_path: String,
        bytes_len: u64,
    },
    Report(ExecutionReport),
}

/// JSON projection edited when a WorkItem's `Inputs & Tuning` node is selected in the tree.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkItemConfigPatch {
    pub name: String,
    pub description: String,
    pub kind: WorkItemKind,
    pub adapter: ModelAdapter,
    pub model_id: String,
    pub prompt_format: PromptFormat,
    pub prompt_file: Option<String>,
    pub expand_prompt: bool,
    pub inputs: Vec<WorkInput>,
    pub tuning: ModelTuning,
    pub output_path: String,
}

impl WorkItemConfigPatch {
    pub fn from_item(item: &WorkItem) -> Self {
        Self {
            name: item.name.clone(),
            description: item.description.clone(),
            kind: item.kind,
            adapter: item.adapter,
            model_id: item.model_id.clone(),
            prompt_format: item.prompt_format,
            prompt_file: item.prompt_file.clone(),
            expand_prompt: item.expand_prompt,
            inputs: item.inputs.clone(),
            tuning: item.tuning.clone(),
            output_path: item.output_path.clone(),
        }
    }

    pub fn apply_to(self, item: &mut WorkItem) {
        item.name = self.name;
        item.description = self.description;
        item.kind = self.kind;
        item.adapter = self.adapter;
        item.model_id = self.model_id;
        item.prompt_format = self.prompt_format;
        item.prompt_file = self.prompt_file;
        item.expand_prompt = self.expand_prompt;
        item.inputs = self.inputs;
        item.tuning = self.tuning;
        item.output_path = self.output_path;
    }
}

/// Produces the initial text for the bottom workspace editor given a `TreeSelection`.
pub fn serialize_selection_for_editor(project: &Project, sel: &TreeSelection) -> Option<String> {
    match sel {
        TreeSelection::SystemConfig => serde_json::to_string_pretty(&project.system).ok(),
        TreeSelection::WorkItemPrompt(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.prompt.clone()),
        TreeSelection::WorkItemExpandedPrompt(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.expanded_prompt.clone().unwrap_or_default()),
        TreeSelection::WorkItemNegative(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.negative_prompt.clone()),
        TreeSelection::WorkItemConfig(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .and_then(|w| serde_json::to_string_pretty(&WorkItemConfigPatch::from_item(w)).ok()),
        TreeSelection::None
        | TreeSelection::WorkItemInput { .. }
        | TreeSelection::PromptFile(_)
        | TreeSelection::OutputFile(_) => None,
    }
}

/// Applies edited text from the bottom workspace editor back into `project` (validating first).
pub fn apply_editor_text(
    project: &mut Project,
    sel: &TreeSelection,
    text: &str,
) -> Result<(), String> {
    match sel {
        TreeSelection::SystemConfig => {
            let parsed: SystemConfig = serde_json::from_str(text)
                .map_err(|e| format!("Invalid SystemConfig JSON: {e}"))?;
            project.system = parsed;
            Ok(())
        }
        TreeSelection::WorkItemPrompt(id) => {
            let item = project
                .work_items
                .iter_mut()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Work item `{id}` not found"))?;
            if item.prompt != text {
                item.prompt = text.to_owned();
                item.expanded_prompt = None;
            }
            Ok(())
        }
        TreeSelection::WorkItemExpandedPrompt(id) => {
            let item = project
                .work_items
                .iter_mut()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Work item `{id}` not found"))?;
            let trimmed = text.trim();
            item.expanded_prompt = if trimmed.is_empty() {
                None
            } else {
                Some(text.to_owned())
            };
            Ok(())
        }
        TreeSelection::WorkItemNegative(id) => {
            let item = project
                .work_items
                .iter_mut()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Work item `{id}` not found"))?;
            if item.negative_prompt != text {
                item.negative_prompt = text.to_owned();
                item.expanded_negative_prompt = None;
            }
            Ok(())
        }
        TreeSelection::WorkItemConfig(id) => {
            let patch: WorkItemConfigPatch =
                serde_json::from_str(text).map_err(|e| format!("Invalid WorkItem JSON: {e}"))?;
            let mut candidate = project.clone();
            let item = candidate
                .work_items
                .iter_mut()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Work item `{id}` not found"))?;
            patch.apply_to(item);
            candidate.validate().map_err(|e| e.to_string())?;
            *project = candidate;
            Ok(())
        }
        TreeSelection::None
        | TreeSelection::WorkItemInput { .. }
        | TreeSelection::PromptFile(_)
        | TreeSelection::OutputFile(_) => Ok(()),
    }
}

/// Picks the natural `InputRole` when chaining an upstream work item into `downstream`.
pub fn default_chain_role(downstream: &WorkItem) -> InputRole {
    match downstream.kind {
        WorkItemKind::ImageGenerate => InputRole::Reference,
        WorkItemKind::VideoGenerate => {
            let has_first = downstream
                .inputs
                .iter()
                .any(|i| i.role() == InputRole::FirstFrame);
            if has_first {
                InputRole::LastFrame
            } else {
                InputRole::FirstFrame
            }
        }
        WorkItemKind::VideoConcat => InputRole::VideoClip,
    }
}

/// Tracks which work items are expanded in the top project tree.
pub type ExpandedWorkItems = BTreeSet<String>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editor_roundtrip_updates_prompt_config_and_system() {
        let mut p = Project::new("Demo");
        p.work_items.push(WorkItem::new_image("wi-001", "Shot 1"));

        let sel = TreeSelection::WorkItemPrompt("wi-001".to_owned());
        apply_editor_text(&mut p, &sel, "new golden hour portrait").unwrap();
        assert_eq!(p.work_items[0].prompt, "new golden hour portrait");

        let sys_sel = TreeSelection::SystemConfig;
        let sys_json = serialize_selection_for_editor(&p, &sys_sel).unwrap();
        assert!(sys_json.contains("offload_mode"));
        assert!(apply_editor_text(&mut p, &sys_sel, "{ bad json").is_err());

        let cfg_sel = TreeSelection::WorkItemConfig("wi-001".to_owned());
        let cfg_json = serialize_selection_for_editor(&p, &cfg_sel).unwrap();
        let edited = cfg_json.replace("\"seed\": 42", "\"seed\": 999");
        apply_editor_text(&mut p, &cfg_sel, &edited).unwrap();
        assert_eq!(p.work_items[0].tuning.seed, 999);
    }

    #[test]
    fn default_chain_role_picks_first_then_last_frame_for_video() {
        let mut vid = WorkItem::new_video("bridge-0", "Bridge 0");
        assert_eq!(default_chain_role(&vid), InputRole::FirstFrame);
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "kf-0".to_owned(),
            role: InputRole::FirstFrame,
        });
        assert_eq!(default_chain_role(&vid), InputRole::LastFrame);
    }
}
