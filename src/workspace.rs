//! Workspace selection state, editable work-item config projection, and preview state.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use rune::Image;

use crate::project::{
    AudioTuning, InputRole, ModelAdapter, ModelTuning, Project, PromptFormat, SystemConfig,
    VideoAudioConfig, WorkInput, WorkItem, WorkItemKind,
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
    WorkItemExpandedNegativePrompt(String),
    WorkItemConfig(String),
    WorkItemInput {
        work_item_id: String,
        input_idx: usize,
    },
    WorkItemAudioPrompt(String),
    WorkItemAudioExpandedPrompt(String),
    WorkItemAudioNegative(String),
    WorkItemAudioExpandedNegativePrompt(String),
    WorkItemAudioConfig(String),
    WorkItemAudioInput {
        work_item_id: String,
        input_idx: usize,
    },
    PromptFile(String),
    AssetFile(String),
    OutputFile(String),
}

/// Identifies a specific navigable row in the Workspace tree for keyboard navigation
/// (`Up` / `Down` / `Left` / `Right` / `Home` / `End` / `Shift+Up` / `Shift+Down`),
/// distinguishing collapsible headers, virtual folders, and disambiguating shared output
/// paths across Work Items, Assets, and Outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeNavNode {
    SystemConfig,
    WorkItemsSection,
    WorkItemHeader(String),
    WorkItemPrompt(String),
    WorkItemNegative(String),
    WorkItemPromptExpansion(String),
    WorkItemExpandedPrompt(String),
    WorkItemExpandedNegativePrompt(String),
    WorkItemConfig(String),
    WorkItemInput {
        work_item_id: String,
        input_idx: usize,
    },
    WorkItemAudioSection(String),
    WorkItemAudioPrompt(String),
    WorkItemAudioNegative(String),
    WorkItemAudioPromptExpansion(String),
    WorkItemAudioExpandedPrompt(String),
    WorkItemAudioExpandedNegativePrompt(String),
    WorkItemAudioConfig(String),
    WorkItemAudioInput {
        work_item_id: String,
        input_idx: usize,
    },
    WorkItemOutput(String),
    PromptFile(String),
    AssetsSection,
    AssetFolder(String),
    AssetFile(String),
    OutputsSection,
    OutputFolder(String),
    OutputFile(String),
}

impl TreeNavNode {
    pub fn parent_in_project(&self, project: Option<&Project>) -> Option<TreeNavNode> {
        match self {
            TreeNavNode::SystemConfig
            | TreeNavNode::WorkItemsSection
            | TreeNavNode::PromptFile(_)
            | TreeNavNode::AssetsSection
            | TreeNavNode::OutputsSection => None,
            TreeNavNode::WorkItemHeader(_) => Some(TreeNavNode::WorkItemsSection),
            TreeNavNode::WorkItemPrompt(id)
            | TreeNavNode::WorkItemNegative(id)
            | TreeNavNode::WorkItemPromptExpansion(id)
            | TreeNavNode::WorkItemConfig(id)
            | TreeNavNode::WorkItemInput {
                work_item_id: id, ..
            }
            | TreeNavNode::WorkItemAudioSection(id)
            | TreeNavNode::WorkItemOutput(id) => Some(TreeNavNode::WorkItemHeader(id.clone())),
            TreeNavNode::WorkItemExpandedPrompt(id)
            | TreeNavNode::WorkItemExpandedNegativePrompt(id) => {
                Some(TreeNavNode::WorkItemPromptExpansion(id.clone()))
            }
            TreeNavNode::WorkItemAudioPrompt(id)
            | TreeNavNode::WorkItemAudioNegative(id)
            | TreeNavNode::WorkItemAudioPromptExpansion(id)
            | TreeNavNode::WorkItemAudioConfig(id)
            | TreeNavNode::WorkItemAudioInput {
                work_item_id: id, ..
            } => Some(TreeNavNode::WorkItemAudioSection(id.clone())),
            TreeNavNode::WorkItemAudioExpandedPrompt(id)
            | TreeNavNode::WorkItemAudioExpandedNegativePrompt(id) => {
                Some(TreeNavNode::WorkItemAudioPromptExpansion(id.clone()))
            }
            TreeNavNode::AssetFolder(id) => {
                if let Some(pid) = project.and_then(|p| {
                    p.assets_tree
                        .parent_of_entry(&crate::project::OrganizedEntry::Folder { id: id.clone() })
                }) {
                    Some(TreeNavNode::AssetFolder(pid))
                } else {
                    Some(TreeNavNode::AssetsSection)
                }
            }
            TreeNavNode::AssetFile(rel) => {
                if let Some(pid) = project.and_then(|p| {
                    p.assets_tree
                        .parent_of_entry(&crate::project::OrganizedEntry::Item { key: rel.clone() })
                }) {
                    Some(TreeNavNode::AssetFolder(pid))
                } else {
                    Some(TreeNavNode::AssetsSection)
                }
            }
            TreeNavNode::OutputFolder(id) => {
                if let Some(pid) = project.and_then(|p| {
                    p.outputs_tree
                        .parent_of_entry(&crate::project::OrganizedEntry::Folder { id: id.clone() })
                }) {
                    Some(TreeNavNode::OutputFolder(pid))
                } else {
                    Some(TreeNavNode::OutputsSection)
                }
            }
            TreeNavNode::OutputFile(rel) => {
                if let Some(p) = project {
                    let key = p
                        .output_record_by_path(rel)
                        .map(|r| r.id.clone())
                        .unwrap_or_else(|| rel.clone());
                    if let Some(pid) = p
                        .outputs_tree
                        .parent_of_entry(&crate::project::OrganizedEntry::Item { key })
                    {
                        return Some(TreeNavNode::OutputFolder(pid));
                    }
                }
                Some(TreeNavNode::OutputsSection)
            }
        }
    }

    pub fn from_selection(sel: &TreeSelection) -> Option<TreeNavNode> {
        match sel {
            TreeSelection::None => None,
            TreeSelection::SystemConfig => Some(TreeNavNode::SystemConfig),
            TreeSelection::WorkItemPrompt(id) => Some(TreeNavNode::WorkItemPrompt(id.clone())),
            TreeSelection::WorkItemExpandedPrompt(id) => {
                Some(TreeNavNode::WorkItemExpandedPrompt(id.clone()))
            }
            TreeSelection::WorkItemNegative(id) => Some(TreeNavNode::WorkItemNegative(id.clone())),
            TreeSelection::WorkItemExpandedNegativePrompt(id) => {
                Some(TreeNavNode::WorkItemExpandedNegativePrompt(id.clone()))
            }
            TreeSelection::WorkItemConfig(id) => Some(TreeNavNode::WorkItemConfig(id.clone())),
            TreeSelection::WorkItemInput {
                work_item_id,
                input_idx,
            } => Some(TreeNavNode::WorkItemInput {
                work_item_id: work_item_id.clone(),
                input_idx: *input_idx,
            }),
            TreeSelection::WorkItemAudioPrompt(id) => {
                Some(TreeNavNode::WorkItemAudioPrompt(id.clone()))
            }
            TreeSelection::WorkItemAudioExpandedPrompt(id) => {
                Some(TreeNavNode::WorkItemAudioExpandedPrompt(id.clone()))
            }
            TreeSelection::WorkItemAudioNegative(id) => {
                Some(TreeNavNode::WorkItemAudioNegative(id.clone()))
            }
            TreeSelection::WorkItemAudioExpandedNegativePrompt(id) => {
                Some(TreeNavNode::WorkItemAudioExpandedNegativePrompt(id.clone()))
            }
            TreeSelection::WorkItemAudioConfig(id) => {
                Some(TreeNavNode::WorkItemAudioConfig(id.clone()))
            }
            TreeSelection::WorkItemAudioInput {
                work_item_id,
                input_idx,
            } => Some(TreeNavNode::WorkItemAudioInput {
                work_item_id: work_item_id.clone(),
                input_idx: *input_idx,
            }),
            TreeSelection::PromptFile(rel) => Some(TreeNavNode::PromptFile(rel.clone())),
            TreeSelection::AssetFile(rel) => Some(TreeNavNode::AssetFile(rel.clone())),
            TreeSelection::OutputFile(rel) => Some(TreeNavNode::OutputFile(rel.clone())),
        }
    }
}

impl TreeSelection {
    pub fn work_item_id(&self) -> Option<&str> {
        match self {
            TreeSelection::WorkItemPrompt(id)
            | TreeSelection::WorkItemExpandedPrompt(id)
            | TreeSelection::WorkItemNegative(id)
            | TreeSelection::WorkItemExpandedNegativePrompt(id)
            | TreeSelection::WorkItemConfig(id)
            | TreeSelection::WorkItemInput {
                work_item_id: id, ..
            }
            | TreeSelection::WorkItemAudioPrompt(id)
            | TreeSelection::WorkItemAudioExpandedPrompt(id)
            | TreeSelection::WorkItemAudioNegative(id)
            | TreeSelection::WorkItemAudioExpandedNegativePrompt(id)
            | TreeSelection::WorkItemAudioConfig(id)
            | TreeSelection::WorkItemAudioInput {
                work_item_id: id, ..
            } => Some(id.as_str()),
            _ => None,
        }
    }

    pub fn supports_simple_mode(&self) -> bool {
        matches!(
            self,
            TreeSelection::SystemConfig
                | TreeSelection::WorkItemConfig(_)
                | TreeSelection::WorkItemAudioConfig(_)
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
            TreeSelection::WorkItemExpandedNegativePrompt(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Expanded Negative Prompt — {name}")
            }
            TreeSelection::WorkItemConfig(id) => {
                if let Some(wi) = project.and_then(|p| p.work_items.iter().find(|w| w.id == *id)) {
                    let prefix = match wi.kind {
                        crate::project::WorkItemKind::Story => "Story Studio",
                        crate::project::WorkItemKind::CharacterDataset => "Character Studio",
                        crate::project::WorkItemKind::LoraTrain => "LoRA Trainer",
                        crate::project::WorkItemKind::VideoConcat => "Video Concat",
                        _ if wi.is_video_post_process() => "Video Post-Process",
                        _ => "Tuning",
                    };
                    format!("{prefix} — {}", wi.name)
                } else {
                    format!("Tuning — {id}")
                }
            }
            TreeSelection::WorkItemInput { work_item_id, .. } => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *work_item_id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(work_item_id.as_str());
                format!("Reference — {name}")
            }
            TreeSelection::WorkItemAudioPrompt(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Audio Prompt — {name}")
            }
            TreeSelection::WorkItemAudioExpandedPrompt(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Audio Expanded Prompt — {name}")
            }
            TreeSelection::WorkItemAudioNegative(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Audio Negative Prompt — {name}")
            }
            TreeSelection::WorkItemAudioExpandedNegativePrompt(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Audio Expanded Negative Prompt — {name}")
            }
            TreeSelection::WorkItemAudioConfig(id) => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(id.as_str());
                format!("Audio Tuning — {name}")
            }
            TreeSelection::WorkItemAudioInput { work_item_id, .. } => {
                let name = project
                    .and_then(|p| p.work_items.iter().find(|w| w.id == *work_item_id))
                    .map(|w| w.name.as_str())
                    .unwrap_or(work_item_id.as_str());
                format!("Audio Reference — {name}")
            }
            TreeSelection::PromptFile(rel) => format!("File — {rel}"),
            TreeSelection::AssetFile(rel) => {
                let name = project
                    .map(|p| p.asset_display_name(rel))
                    .unwrap_or_else(|| {
                        Path::new(rel)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(rel)
                            .to_owned()
                    });
                format!("Asset — {name}")
            }
            TreeSelection::OutputFile(rel) => {
                let name = project
                    .map(|p| p.output_display_name_for_path(rel))
                    .unwrap_or_else(|| {
                        Path::new(rel)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(rel)
                            .to_owned()
                    });
                format!("Output — {name}")
            }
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
    /// Deduplicated total on-disk bytes across all live work items' outputs and the input files
    /// (assets, preserved `.provenance/` copies, referenced outputs, external prompts) they rely on.
    pub work_items_total_bytes: u64,
}

impl ProjectFilesSnapshot {
    pub fn scan(project_root: &Path, project: &Project) -> Self {
        let prompt_entries =
            crate::project::list_relative_files_with_sizes(project_root, &project.prompts_dir);
        let asset_entries =
            crate::project::list_relative_files_with_sizes(project_root, &project.assets_dir);
        let output_entries =
            crate::project::list_relative_files_with_sizes(project_root, &project.output_dir);
        let provenance_entries = crate::project::list_relative_files_with_sizes(
            project_root,
            crate::project::PROVENANCE_DIR,
        );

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
        for (p, sz) in provenance_entries {
            file_sizes.insert(p, sz);
        }

        // Compute per-work-item output disk usage strictly for live work items present in
        // `project.work_items`, plus a deduplicated union of all outputs + relied-on inputs for
        // the `WORK ITEMS (N)` header.
        let live_ids: BTreeSet<&str> = project.work_items.iter().map(|w| w.id.as_str()).collect();
        let mut work_item_bytes: BTreeMap<String, u64> = BTreeMap::new();
        let mut accounted_outputs: BTreeSet<String> = BTreeSet::new();
        let mut work_item_relied_paths: BTreeSet<String> = BTreeSet::new();

        for rec in &project.output_history {
            if live_ids.contains(rec.work_item_id.as_str())
                && let Some(&sz) = file_sizes.get(&rec.path)
                && accounted_outputs.insert(rec.path.clone())
            {
                let entry = work_item_bytes.entry(rec.work_item_id.clone()).or_insert(0);
                *entry = entry.saturating_add(sz);
                work_item_relied_paths.insert(rec.path.clone());
            }
        }
        for wi in &project.work_items {
            if let Some(&sz) = file_sizes.get(&wi.output_path)
                && accounted_outputs.insert(wi.output_path.clone())
            {
                let entry = work_item_bytes.entry(wi.id.clone()).or_insert(0);
                *entry = entry.saturating_add(sz);
            }
            if file_sizes.contains_key(&wi.output_path) {
                work_item_relied_paths.insert(wi.output_path.clone());
            }
            if let Some(pf) = &wi.prompt_file
                && file_sizes.contains_key(pf)
            {
                work_item_relied_paths.insert(pf.clone());
            }
            for inp in wi.inputs.iter().chain(wi.audio.inputs.iter()) {
                match inp {
                    WorkInput::AssetFile { path, .. } => {
                        if file_sizes.contains_key(path) {
                            work_item_relied_paths.insert(path.clone());
                        }
                    }
                    WorkInput::OutputRef { output_id, .. } => {
                        if let Some(rec) = project.output_record_by_id(output_id)
                            && file_sizes.contains_key(&rec.path)
                        {
                            work_item_relied_paths.insert(rec.path.clone());
                        }
                    }
                    WorkInput::WorkItemOutput { work_item_id, .. } => {
                        if let Some(rec) = project.latest_output_for_work_item(work_item_id)
                            && file_sizes.contains_key(&rec.path)
                        {
                            work_item_relied_paths.insert(rec.path.clone());
                        } else if let Some(up_wi) =
                            project.work_items.iter().find(|w| w.id == *work_item_id)
                            && file_sizes.contains_key(&up_wi.output_path)
                        {
                            work_item_relied_paths.insert(up_wi.output_path.clone());
                        }
                    }
                }
            }
        }

        let work_items_total_bytes = work_item_relied_paths
            .iter()
            .filter_map(|p| file_sizes.get(p).copied())
            .fold(0u64, u64::saturating_add);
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
            work_items_total_bytes,
        }
    }

    pub fn total_work_items_bytes(&self) -> u64 {
        self.work_items_total_bytes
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
    Audio {
        rel_path: String,
        bytes_len: u64,
    },
    Lora {
        rel_path: String,
        bytes_len: u64,
        summary: Option<Box<crate::hf::cache::SafetensorsLoraSummary>>,
        preview_image: Option<Image>,
        preview_image_rel: Option<String>,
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
    #[serde(default)]
    pub expand_negative_prompt: bool,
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
            expand_negative_prompt: item.expand_negative_prompt,
            inputs: item.inputs.clone(),
            tuning: item.tuning.clone(),
            output_path: item.output_path.clone(),
        }
    }

    pub fn apply_to(self, item: &mut WorkItem) {
        let invalidate_expanded = item.model_id != self.model_id
            || item.adapter != self.adapter
            || item.prompt_format != self.prompt_format
            || item.prompt_file != self.prompt_file
            || item.inputs != self.inputs
            || item.expand_negative_prompt != self.expand_negative_prompt;
        item.name = self.name;
        item.description = self.description;
        item.kind = self.kind;
        item.adapter = self.adapter;
        item.model_id = self.model_id;
        item.prompt_format = self.prompt_format;
        item.prompt_file = self.prompt_file;
        item.expand_prompt = self.expand_prompt;
        item.expand_negative_prompt = self.expand_negative_prompt;
        item.inputs = self.inputs;
        item.tuning = self.tuning;
        item.output_path = self.output_path;
        if invalidate_expanded {
            item.expanded_prompt = None;
            item.expanded_negative_prompt = None;
            item.expanded_source_hash = None;
        }
    }
}

/// JSON projection edited when a video WorkItem's `Audio -> Tuning` node is selected in Advanced mode.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkItemAudioConfigPatch {
    pub enabled: bool,
    pub adapter: ModelAdapter,
    pub model_id: String,
    pub expand_prompt: bool,
    pub expand_negative_prompt: bool,
    pub inputs: Vec<WorkInput>,
    pub tuning: AudioTuning,
}

impl Default for WorkItemAudioConfigPatch {
    fn default() -> Self {
        Self::from_audio(&VideoAudioConfig::default())
    }
}

impl WorkItemAudioConfigPatch {
    pub fn from_audio(audio: &VideoAudioConfig) -> Self {
        Self {
            enabled: audio.enabled,
            adapter: audio.adapter,
            model_id: audio.model_id.clone(),
            expand_prompt: audio.expand_prompt,
            expand_negative_prompt: audio.expand_negative_prompt,
            inputs: audio.inputs.clone(),
            tuning: audio.tuning.clone(),
        }
    }

    pub fn apply_to(self, audio: &mut VideoAudioConfig) {
        audio.enabled = self.enabled;
        audio.adapter = self.adapter;
        audio.model_id = self.model_id;
        audio.expand_prompt = self.expand_prompt;
        audio.expand_negative_prompt = self.expand_negative_prompt;
        audio.inputs = self.inputs;
        audio.tuning = self.tuning;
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
        TreeSelection::WorkItemExpandedNegativePrompt(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.expanded_negative_prompt.clone().unwrap_or_default()),
        TreeSelection::WorkItemConfig(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .and_then(|w| serde_json::to_string_pretty(&WorkItemConfigPatch::from_item(w)).ok()),
        TreeSelection::WorkItemInput {
            work_item_id,
            input_idx,
        } => project
            .work_items
            .iter()
            .find(|w| w.id == *work_item_id)
            .map(|w| w.input_description(*input_idx).to_owned()),
        TreeSelection::WorkItemAudioPrompt(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.audio.prompt.clone()),
        TreeSelection::WorkItemAudioExpandedPrompt(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.audio.expanded_prompt.clone().unwrap_or_default()),
        TreeSelection::WorkItemAudioNegative(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.audio.negative_prompt.clone()),
        TreeSelection::WorkItemAudioExpandedNegativePrompt(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .map(|w| w.audio.expanded_negative_prompt.clone().unwrap_or_default()),
        TreeSelection::WorkItemAudioConfig(id) => project
            .work_items
            .iter()
            .find(|w| w.id == *id)
            .and_then(|w| {
                serde_json::to_string_pretty(&WorkItemAudioConfigPatch::from_audio(&w.audio)).ok()
            }),
        TreeSelection::WorkItemAudioInput {
            work_item_id,
            input_idx,
        } => project
            .work_items
            .iter()
            .find(|w| w.id == *work_item_id)
            .map(|w| w.audio.input_description(*input_idx).to_owned()),
        TreeSelection::None
        | TreeSelection::PromptFile(_)
        | TreeSelection::AssetFile(_)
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
            let mut candidate = project.clone();
            candidate.system = parsed;
            candidate.validate().map_err(|e| e.to_string())?;
            *project = candidate;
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
                item.expanded_negative_prompt = None;
                item.expanded_source_hash = None;
            }
            Ok(())
        }
        TreeSelection::WorkItemExpandedPrompt(_)
        | TreeSelection::WorkItemExpandedNegativePrompt(_) => {
            // Expanded prompts are read-only LLM outputs (#6).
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
                item.expanded_source_hash = None;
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
            if item.is_video_post_process() {
                item.tuning.post_process.sanitize();
                item.tuning.post_process.sync_preset_match();
            } else if item.kind == WorkItemKind::CharacterDataset {
                item.tuning.character_dataset.sanitize();
            } else if item.kind == WorkItemKind::Story {
                item.tuning.story.sanitize();
            } else if item.kind == WorkItemKind::LoraTrain {
                item.tuning.lora_train.sanitize();
            } else if item.kind == WorkItemKind::VideoConcat {
                item.tuning.concat.sanitize();
            }
            candidate.validate().map_err(|e| e.to_string())?;
            *project = candidate;
            Ok(())
        }
        TreeSelection::WorkItemInput {
            work_item_id,
            input_idx,
        } => {
            let item = project
                .work_items
                .iter_mut()
                .find(|w| w.id == *work_item_id)
                .ok_or_else(|| format!("Work item `{work_item_id}` not found"))?;
            if item.input_description(*input_idx) != text {
                item.set_input_description(*input_idx, text.to_owned());
            }
            Ok(())
        }
        TreeSelection::WorkItemAudioPrompt(id) => {
            let item = project
                .work_items
                .iter_mut()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Work item `{id}` not found"))?;
            if item.audio.prompt != text {
                item.audio.prompt = text.to_owned();
                item.audio.expanded_prompt = None;
                item.audio.expanded_negative_prompt = None;
                item.audio.expanded_source_hash = None;
            }
            Ok(())
        }
        TreeSelection::WorkItemAudioExpandedPrompt(_)
        | TreeSelection::WorkItemAudioExpandedNegativePrompt(_) => Ok(()),
        TreeSelection::WorkItemAudioNegative(id) => {
            let item = project
                .work_items
                .iter_mut()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Work item `{id}` not found"))?;
            if item.audio.negative_prompt != text {
                item.audio.negative_prompt = text.to_owned();
                item.audio.expanded_negative_prompt = None;
                item.audio.expanded_source_hash = None;
            }
            Ok(())
        }
        TreeSelection::WorkItemAudioConfig(id) => {
            let patch: WorkItemAudioConfigPatch = serde_json::from_str(text)
                .map_err(|e| format!("Invalid Audio Tuning JSON: {e}"))?;
            let mut candidate = project.clone();
            let item = candidate
                .work_items
                .iter_mut()
                .find(|w| w.id == *id)
                .ok_or_else(|| format!("Work item `{id}` not found"))?;
            patch.apply_to(&mut item.audio);
            candidate.validate().map_err(|e| e.to_string())?;
            *project = candidate;
            Ok(())
        }
        TreeSelection::WorkItemAudioInput {
            work_item_id,
            input_idx,
        } => {
            let item = project
                .work_items
                .iter_mut()
                .find(|w| w.id == *work_item_id)
                .ok_or_else(|| format!("Work item `{work_item_id}` not found"))?;
            if item.audio.input_description(*input_idx) != text {
                item.audio
                    .set_input_description(*input_idx, text.to_owned());
            }
            Ok(())
        }
        TreeSelection::None
        | TreeSelection::PromptFile(_)
        | TreeSelection::AssetFile(_)
        | TreeSelection::OutputFile(_) => Ok(()),
    }
}

/// Picks the natural `InputRole` when chaining an upstream work item into `downstream`.
pub fn default_chain_role(downstream: &WorkItem) -> InputRole {
    match downstream.kind {
        WorkItemKind::ImageGenerate => InputRole::Reference,
        WorkItemKind::VideoGenerate => {
            if downstream.is_video_post_process() {
                InputRole::VideoClip
            } else {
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
        }
        WorkItemKind::AudioGenerate => {
            if downstream
                .adapter
                .capabilities(&downstream.model_id)
                .is_video_conditioned_audio
            {
                InputRole::VideoClip
            } else {
                InputRole::AudioReference
            }
        }
        WorkItemKind::VideoConcat => InputRole::VideoClip,
        WorkItemKind::LoraTrain => InputRole::TrainingSample,
        WorkItemKind::CharacterDataset | WorkItemKind::Story => InputRole::Reference,
    }
}

/// Recommended `(min, max, default)` duration in seconds for standalone `AudioGenerate` work items.
pub fn audio_duration_range(adapter: ModelAdapter, model_id: &str) -> (f32, f32, f32) {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::StableAudio if lower.contains("small") => (1.0, 11.0, 8.0),
        ModelAdapter::StableAudio => (1.0, 47.0, 10.0),
        ModelAdapter::Bark => (1.0, 14.0, 8.0),
        ModelAdapter::MmAudio | ModelAdapter::HunyuanFoley => (1.0, 30.0, 8.0),
        _ => (1.0, 30.0, 10.0),
    }
}

/// Tracks which work items are expanded in the top project tree.
pub type ExpandedWorkItems = BTreeSet<String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AspectPreset {
    Landscape16x9,
    Landscape4x3,
    Square1x1,
    Portrait3x4,
    Portrait9x16,
}

impl AspectPreset {
    pub const ALL: [AspectPreset; 5] = [
        AspectPreset::Landscape16x9,
        AspectPreset::Landscape4x3,
        AspectPreset::Square1x1,
        AspectPreset::Portrait3x4,
        AspectPreset::Portrait9x16,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AspectPreset::Landscape16x9 => "16:9 Landscape",
            AspectPreset::Landscape4x3 => "4:3 Classic",
            AspectPreset::Square1x1 => "1:1 Square",
            AspectPreset::Portrait3x4 => "3:4 Portrait",
            AspectPreset::Portrait9x16 => "9:16 Portrait",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizePreset {
    Small,
    Medium,
    Large,
    XLarge,
    Max,
}

impl SizePreset {
    pub const ALL: [SizePreset; 5] = [
        SizePreset::Small,
        SizePreset::Medium,
        SizePreset::Large,
        SizePreset::XLarge,
        SizePreset::Max,
    ];

    pub const STANDARD: [SizePreset; 4] = [
        SizePreset::Small,
        SizePreset::Medium,
        SizePreset::Large,
        SizePreset::XLarge,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SizePreset::Small => "Small",
            SizePreset::Medium => "Medium",
            SizePreset::Large => "Large",
            SizePreset::XLarge => "XL",
            SizePreset::Max => "Max",
        }
    }
}

/// Returns the default size preset tiers exposed in Simple Tuning for `adapter`.
/// Every spatial adapter exposes `Small`/`Medium`/`Large`/`XL`; adapters whose native
/// resolution ceiling exceeds `XL` also expose `Max`.
pub fn size_presets_for_adapter(adapter: ModelAdapter) -> &'static [SizePreset] {
    match adapter {
        ModelAdapter::Flux3Klein
        | ModelAdapter::Ideogram46
        | ModelAdapter::Flux2Dev
        | ModelAdapter::Flux2KleinKv
        | ModelAdapter::QwenImage
        | ModelAdapter::ZImage
        | ModelAdapter::MiniMaxH3 => &SizePreset::ALL,
        _ => &SizePreset::STANDARD,
    }
}

/// Model-variant-aware size preset tiers exposed in Simple Tuning.
/// Exposes `Small`/`Medium`/`Large`/`XL` for every spatial model, plus `Max` only when the
/// selected model/variant natively supports resolutions above `XL` (e.g. `LTX-2.x` supports
/// 1080p/2K while `LTX-Video` 2B caps at `XL`).
pub fn size_presets_for_model(adapter: ModelAdapter, model_id: &str) -> &'static [SizePreset] {
    match adapter {
        ModelAdapter::LtxVideo if crate::models::is_ltx2_repo(&model_id.to_ascii_lowercase()) => {
            &SizePreset::ALL
        }
        _ => size_presets_for_adapter(adapter),
    }
}

/// Returns precomputed `(width, height)` aligned to each model's required spatial grid
/// (16 px for FLUX / Qwen / Z-Image / SDXL / SD 3.5 / SD 1.5 / HiDream / HunyuanVideo /
/// CogVideoX / fallback; 32 px for Ideogram 4.6, Wan 2.2, MiniMax-H3, and LTX-2 / LTX-Video).
pub fn dimensions_for_preset(
    adapter: ModelAdapter,
    aspect: AspectPreset,
    size: SizePreset,
) -> (u32, u32) {
    use AspectPreset::*;
    use SizePreset::*;
    match adapter {
        ModelAdapter::Flux3Klein => match (aspect, size) {
            (Landscape16x9, Small) => (896, 512),
            (Landscape16x9, Medium) => (1280, 720),
            (Landscape16x9, Large) => (1536, 864),
            (Landscape16x9, XLarge) => (2048, 1152),
            (Landscape16x9, Max) => (4096, 2304),
            (Landscape4x3, Small) => (768, 576),
            (Landscape4x3, Medium) => (1152, 864),
            (Landscape4x3, Large) => (1440, 1088),
            (Landscape4x3, XLarge) => (1920, 1440),
            (Landscape4x3, Max) => (3840, 2880),
            (Square1x1, Small) => (768, 768),
            (Square1x1, Medium) => (1024, 1024),
            (Square1x1, Large) => (1280, 1280),
            (Square1x1, XLarge) => (2048, 2048),
            (Square1x1, Max) => (4096, 4096),
            (Portrait3x4, Small) => (576, 768),
            (Portrait3x4, Medium) => (864, 1152),
            (Portrait3x4, Large) => (1088, 1440),
            (Portrait3x4, XLarge) => (1440, 1920),
            (Portrait3x4, Max) => (2880, 3840),
            (Portrait9x16, Small) => (512, 896),
            (Portrait9x16, Medium) => (720, 1280),
            (Portrait9x16, Large) => (864, 1536),
            (Portrait9x16, XLarge) => (1152, 2048),
            (Portrait9x16, Max) => (2304, 4096),
        },
        ModelAdapter::Flux2Dev | ModelAdapter::Flux2KleinKv => match (aspect, size) {
            (Landscape16x9, Small) => (896, 512),
            (Landscape16x9, Medium) => (1280, 720),
            (Landscape16x9, Large) => (1536, 864),
            (Landscape16x9, XLarge) => (2048, 1152),
            (Landscape16x9, Max) => (2560, 1440),
            (Landscape4x3, Small) => (768, 576),
            (Landscape4x3, Medium) => (1152, 864),
            (Landscape4x3, Large) => (1440, 1088),
            (Landscape4x3, XLarge) => (1920, 1440),
            (Landscape4x3, Max) => (2304, 1728),
            (Square1x1, Small) => (768, 768),
            (Square1x1, Medium) => (1024, 1024),
            (Square1x1, Large) => (1280, 1280),
            (Square1x1, XLarge) => (1536, 1536),
            (Square1x1, Max) => (2048, 2048),
            (Portrait3x4, Small) => (576, 768),
            (Portrait3x4, Medium) => (864, 1152),
            (Portrait3x4, Large) => (1088, 1440),
            (Portrait3x4, XLarge) => (1440, 1920),
            (Portrait3x4, Max) => (1728, 2304),
            (Portrait9x16, Small) => (512, 896),
            (Portrait9x16, Medium) => (720, 1280),
            (Portrait9x16, Large) => (864, 1536),
            (Portrait9x16, XLarge) => (1152, 2048),
            (Portrait9x16, Max) => (1440, 2560),
        },
        ModelAdapter::ZImage => match (aspect, size) {
            (Landscape16x9, Small) => (896, 512),
            (Landscape16x9, Medium) => (1280, 720),
            (Landscape16x9, Large) => (1536, 864),
            (Landscape16x9, XLarge) => (1920, 1088),
            (Landscape16x9, Max) => (2560, 1440),
            (Landscape4x3, Small) => (768, 576),
            (Landscape4x3, Medium) => (1152, 864),
            (Landscape4x3, Large) => (1440, 1088),
            (Landscape4x3, XLarge) => (1792, 1344),
            (Landscape4x3, Max) => (2304, 1728),
            (Square1x1, Small) => (768, 768),
            (Square1x1, Medium) => (1024, 1024),
            (Square1x1, Large) => (1280, 1280),
            (Square1x1, XLarge) => (1536, 1536),
            (Square1x1, Max) => (2048, 2048),
            (Portrait3x4, Small) => (576, 768),
            (Portrait3x4, Medium) => (864, 1152),
            (Portrait3x4, Large) => (1088, 1440),
            (Portrait3x4, XLarge) => (1344, 1792),
            (Portrait3x4, Max) => (1728, 2304),
            (Portrait9x16, Small) => (512, 896),
            (Portrait9x16, Medium) => (720, 1280),
            (Portrait9x16, Large) => (864, 1536),
            (Portrait9x16, XLarge) => (1088, 1920),
            (Portrait9x16, Max) => (1440, 2560),
        },
        ModelAdapter::Flux1 | ModelAdapter::Sd35 | ModelAdapter::HiDreamI1 => {
            match (aspect, size) {
                (Landscape16x9, Small) => (896, 512),
                (Landscape16x9, Medium) => (1280, 720),
                (Landscape16x9, Large) => (1536, 864),
                (Landscape16x9, XLarge | Max) => (1920, 1088),
                (Landscape4x3, Small) => (768, 576),
                (Landscape4x3, Medium) => (1152, 864),
                (Landscape4x3, Large) => (1440, 1088),
                (Landscape4x3, XLarge | Max) => (1792, 1344),
                (Square1x1, Small) => (768, 768),
                (Square1x1, Medium) => (1024, 1024),
                (Square1x1, Large) => (1280, 1280),
                (Square1x1, XLarge | Max) => (1536, 1536),
                (Portrait3x4, Small) => (576, 768),
                (Portrait3x4, Medium) => (864, 1152),
                (Portrait3x4, Large) => (1088, 1440),
                (Portrait3x4, XLarge | Max) => (1344, 1792),
                (Portrait9x16, Small) => (512, 896),
                (Portrait9x16, Medium) => (720, 1280),
                (Portrait9x16, Large) => (864, 1536),
                (Portrait9x16, XLarge | Max) => (1088, 1920),
            }
        }
        ModelAdapter::Sdxl => match (aspect, size) {
            (Landscape16x9, Small) => (896, 512),
            (Landscape16x9, Medium) => (1344, 768),
            (Landscape16x9, Large) => (1536, 864),
            (Landscape16x9, XLarge | Max) => (1792, 1024),
            (Landscape4x3, Small) => (768, 576),
            (Landscape4x3, Medium) => (1152, 896),
            (Landscape4x3, Large) => (1344, 1008),
            (Landscape4x3, XLarge | Max) => (1536, 1152),
            (Square1x1, Small) => (768, 768),
            (Square1x1, Medium) => (1024, 1024),
            (Square1x1, Large) => (1280, 1280),
            (Square1x1, XLarge | Max) => (1536, 1536),
            (Portrait3x4, Small) => (576, 768),
            (Portrait3x4, Medium) => (896, 1152),
            (Portrait3x4, Large) => (1008, 1344),
            (Portrait3x4, XLarge | Max) => (1152, 1536),
            (Portrait9x16, Small) => (512, 896),
            (Portrait9x16, Medium) => (768, 1344),
            (Portrait9x16, Large) => (864, 1536),
            (Portrait9x16, XLarge | Max) => (1024, 1792),
        },
        ModelAdapter::Sd15 => match (aspect, size) {
            (Landscape16x9, Small) => (512, 288),
            (Landscape16x9, Medium) => (768, 432),
            (Landscape16x9, Large) => (896, 512),
            (Landscape16x9, XLarge | Max) => (1024, 576),
            (Landscape4x3, Small) => (512, 384),
            (Landscape4x3, Medium) => (640, 480),
            (Landscape4x3, Large) => (768, 576),
            (Landscape4x3, XLarge | Max) => (896, 672),
            (Square1x1, Small) => (512, 512),
            (Square1x1, Medium) => (640, 640),
            (Square1x1, Large) => (768, 768),
            (Square1x1, XLarge | Max) => (896, 896),
            (Portrait3x4, Small) => (384, 512),
            (Portrait3x4, Medium) => (480, 640),
            (Portrait3x4, Large) => (576, 768),
            (Portrait3x4, XLarge | Max) => (672, 896),
            (Portrait9x16, Small) => (288, 512),
            (Portrait9x16, Medium) => (432, 768),
            (Portrait9x16, Large) => (512, 896),
            (Portrait9x16, XLarge | Max) => (576, 1024),
        },
        ModelAdapter::Ideogram46 => match (aspect, size) {
            (Landscape16x9, Small) => (896, 512),
            (Landscape16x9, Medium) => (1280, 736),
            (Landscape16x9, Large) => (1536, 864),
            (Landscape16x9, XLarge) => (2048, 1152),
            (Landscape16x9, Max) => (4096, 2304),
            (Landscape4x3, Small) => (768, 576),
            (Landscape4x3, Medium) => (1152, 864),
            (Landscape4x3, Large) => (1408, 1056),
            (Landscape4x3, XLarge) => (1920, 1440),
            (Landscape4x3, Max) => (3840, 2880),
            (Square1x1, Small) => (768, 768),
            (Square1x1, Medium) => (1024, 1024),
            (Square1x1, Large) => (1280, 1280),
            (Square1x1, XLarge) => (2048, 2048),
            (Square1x1, Max) => (4096, 4096),
            (Portrait3x4, Small) => (576, 768),
            (Portrait3x4, Medium) => (864, 1152),
            (Portrait3x4, Large) => (1056, 1408),
            (Portrait3x4, XLarge) => (1440, 1920),
            (Portrait3x4, Max) => (2880, 3840),
            (Portrait9x16, Small) => (512, 896),
            (Portrait9x16, Medium) => (736, 1280),
            (Portrait9x16, Large) => (864, 1536),
            (Portrait9x16, XLarge) => (1152, 2048),
            (Portrait9x16, Max) => (2304, 4096),
        },
        ModelAdapter::QwenImage => match (aspect, size) {
            (Landscape16x9, Small) => (896, 512),
            (Landscape16x9, Medium) => (1280, 720),
            (Landscape16x9, Large) => (1440, 816),
            (Landscape16x9, XLarge) => (1920, 1088),
            (Landscape16x9, Max) => (2560, 1440),
            (Landscape4x3, Small) => (768, 576),
            (Landscape4x3, Medium) => (1152, 864),
            (Landscape4x3, Large) => (1344, 1008),
            (Landscape4x3, XLarge) => (1792, 1344),
            (Landscape4x3, Max) => (2304, 1728),
            (Square1x1, Small) => (768, 768),
            (Square1x1, Medium) => (1024, 1024),
            (Square1x1, Large) => (1280, 1280),
            (Square1x1, XLarge) => (1536, 1536),
            (Square1x1, Max) => (2048, 2048),
            (Portrait3x4, Small) => (576, 768),
            (Portrait3x4, Medium) => (864, 1152),
            (Portrait3x4, Large) => (1008, 1344),
            (Portrait3x4, XLarge) => (1344, 1792),
            (Portrait3x4, Max) => (1728, 2304),
            (Portrait9x16, Small) => (512, 896),
            (Portrait9x16, Medium) => (720, 1280),
            (Portrait9x16, Large) => (816, 1440),
            (Portrait9x16, XLarge) => (1088, 1920),
            (Portrait9x16, Max) => (1440, 2560),
        },
        ModelAdapter::QwenImageEdit => match (aspect, size) {
            (Landscape16x9, Small) => (896, 512),
            (Landscape16x9, Medium) => (1280, 720),
            (Landscape16x9, Large) => (1440, 816),
            (Landscape16x9, XLarge | Max) => (1920, 1088),
            (Landscape4x3, Small) => (768, 576),
            (Landscape4x3, Medium) => (1152, 864),
            (Landscape4x3, Large) => (1344, 1008),
            (Landscape4x3, XLarge | Max) => (1792, 1344),
            (Square1x1, Small) => (768, 768),
            (Square1x1, Medium) => (1024, 1024),
            (Square1x1, Large) => (1280, 1280),
            (Square1x1, XLarge | Max) => (1536, 1536),
            (Portrait3x4, Small) => (576, 768),
            (Portrait3x4, Medium) => (864, 1152),
            (Portrait3x4, Large) => (1008, 1344),
            (Portrait3x4, XLarge | Max) => (1344, 1792),
            (Portrait9x16, Small) => (512, 896),
            (Portrait9x16, Medium) => (720, 1280),
            (Portrait9x16, Large) => (816, 1440),
            (Portrait9x16, XLarge | Max) => (1088, 1920),
        },
        ModelAdapter::Wan22 => match (aspect, size) {
            (Landscape16x9, Small) => (640, 384),
            (Landscape16x9, Medium) => (832, 480),
            (Landscape16x9, Large) => (1280, 704),
            (Landscape16x9, XLarge | Max) => (1536, 864),
            (Landscape4x3, Small) => (512, 384),
            (Landscape4x3, Medium) => (768, 576),
            (Landscape4x3, Large) => (1024, 768),
            (Landscape4x3, XLarge | Max) => (1280, 960),
            (Square1x1, Small) => (512, 512),
            (Square1x1, Medium) => (704, 704),
            (Square1x1, Large) => (960, 960),
            (Square1x1, XLarge | Max) => (1152, 1152),
            (Portrait3x4, Small) => (384, 512),
            (Portrait3x4, Medium) => (576, 768),
            (Portrait3x4, Large) => (768, 1024),
            (Portrait3x4, XLarge | Max) => (960, 1280),
            (Portrait9x16, Small) => (384, 640),
            (Portrait9x16, Medium) => (480, 832),
            (Portrait9x16, Large) => (704, 1280),
            (Portrait9x16, XLarge | Max) => (864, 1536),
        },
        ModelAdapter::LtxVideo => match (aspect, size) {
            (Landscape16x9, Small) => (640, 384),
            (Landscape16x9, Medium) => (832, 480),
            (Landscape16x9, Large) => (1280, 704),
            (Landscape16x9, XLarge) => (1536, 864),
            (Landscape16x9, Max) => (1920, 1088),
            (Landscape4x3, Small) => (512, 384),
            (Landscape4x3, Medium) => (768, 576),
            (Landscape4x3, Large) => (1024, 768),
            (Landscape4x3, XLarge) => (1280, 960),
            (Landscape4x3, Max) => (1664, 1248),
            (Square1x1, Small) => (512, 512),
            (Square1x1, Medium) => (704, 704),
            (Square1x1, Large) => (960, 960),
            (Square1x1, XLarge) => (1152, 1152),
            (Square1x1, Max) => (1440, 1440),
            (Portrait3x4, Small) => (384, 512),
            (Portrait3x4, Medium) => (576, 768),
            (Portrait3x4, Large) => (768, 1024),
            (Portrait3x4, XLarge) => (960, 1280),
            (Portrait3x4, Max) => (1248, 1664),
            (Portrait9x16, Small) => (384, 640),
            (Portrait9x16, Medium) => (480, 832),
            (Portrait9x16, Large) => (704, 1280),
            (Portrait9x16, XLarge) => (864, 1536),
            (Portrait9x16, Max) => (1088, 1920),
        },
        ModelAdapter::MiniMaxH3 => match (aspect, size) {
            (Landscape16x9, Small) => (768, 448),
            (Landscape16x9, Medium) => (1024, 576),
            (Landscape16x9, Large) => (1344, 768),
            (Landscape16x9, XLarge) => (1536, 864),
            (Landscape16x9, Max) => (1920, 1088),
            (Landscape4x3, Small) => (640, 480),
            (Landscape4x3, Medium) => (896, 672),
            (Landscape4x3, Large) => (1152, 864),
            (Landscape4x3, XLarge) => (1280, 960),
            (Landscape4x3, Max) => (1664, 1248),
            (Square1x1, Small) => (640, 640),
            (Square1x1, Medium) => (768, 768),
            (Square1x1, Large) => (1024, 1024),
            (Square1x1, XLarge) => (1152, 1152),
            (Square1x1, Max) => (1440, 1440),
            (Portrait3x4, Small) => (480, 640),
            (Portrait3x4, Medium) => (672, 896),
            (Portrait3x4, Large) => (864, 1152),
            (Portrait3x4, XLarge) => (960, 1280),
            (Portrait3x4, Max) => (1248, 1664),
            (Portrait9x16, Small) => (448, 768),
            (Portrait9x16, Medium) => (576, 1024),
            (Portrait9x16, Large) => (768, 1344),
            (Portrait9x16, XLarge) => (864, 1536),
            (Portrait9x16, Max) => (1088, 1920),
        },
        ModelAdapter::HunyuanVideo => match (aspect, size) {
            (Landscape16x9, Small) => (640, 368),
            (Landscape16x9, Medium) => (848, 480),
            (Landscape16x9, Large) => (1280, 720),
            (Landscape16x9, XLarge | Max) => (1536, 864),
            (Landscape4x3, Small) => (576, 432),
            (Landscape4x3, Medium) => (768, 576),
            (Landscape4x3, Large) => (1024, 768),
            (Landscape4x3, XLarge | Max) => (1280, 960),
            (Square1x1, Small) => (512, 512),
            (Square1x1, Medium) => (720, 720),
            (Square1x1, Large) => (960, 960),
            (Square1x1, XLarge | Max) => (1152, 1152),
            (Portrait3x4, Small) => (432, 576),
            (Portrait3x4, Medium) => (576, 768),
            (Portrait3x4, Large) => (768, 1024),
            (Portrait3x4, XLarge | Max) => (960, 1280),
            (Portrait9x16, Small) => (368, 640),
            (Portrait9x16, Medium) => (480, 848),
            (Portrait9x16, Large) => (720, 1280),
            (Portrait9x16, XLarge | Max) => (864, 1536),
        },
        ModelAdapter::CogVideoX => match (aspect, size) {
            (Landscape16x9, Small) => (576, 320),
            (Landscape16x9, Medium) => (720, 480),
            (Landscape16x9, Large) => (1280, 720),
            (Landscape16x9, XLarge | Max) => (1360, 768),
            (Landscape4x3, Small) => (512, 384),
            (Landscape4x3, Medium) => (640, 480),
            (Landscape4x3, Large) => (960, 720),
            (Landscape4x3, XLarge | Max) => (1152, 864),
            (Square1x1, Small) => (480, 480),
            (Square1x1, Medium) => (640, 640),
            (Square1x1, Large) => (768, 768),
            (Square1x1, XLarge | Max) => (960, 960),
            (Portrait3x4, Small) => (384, 512),
            (Portrait3x4, Medium) => (480, 640),
            (Portrait3x4, Large) => (720, 960),
            (Portrait3x4, XLarge | Max) => (864, 1152),
            (Portrait9x16, Small) => (320, 576),
            (Portrait9x16, Medium) => (480, 720),
            (Portrait9x16, Large) => (720, 1280),
            (Portrait9x16, XLarge | Max) => (768, 1360),
        },
        ModelAdapter::VideoConcat
        | ModelAdapter::VideoPostProcess
        | ModelAdapter::LoraTrain
        | ModelAdapter::Story
        | ModelAdapter::Mock
        | ModelAdapter::StableAudio
        | ModelAdapter::AudioLdm2
        | ModelAdapter::MusicGen
        | ModelAdapter::MmAudio
        | ModelAdapter::HunyuanFoley
        | ModelAdapter::TangoFlux
        | ModelAdapter::Bark
        | ModelAdapter::MlxAudio => match (aspect, size) {
            (Landscape16x9, Small) => (768, 432),
            (Landscape16x9, Medium) => (1024, 576),
            (Landscape16x9, Large) => (1280, 720),
            (Landscape16x9, XLarge | Max) => (1536, 864),
            (Landscape4x3, Small) => (640, 480),
            (Landscape4x3, Medium) => (896, 672),
            (Landscape4x3, Large) => (1152, 864),
            (Landscape4x3, XLarge | Max) => (1440, 1088),
            (Square1x1, Small) => (512, 512),
            (Square1x1, Medium) => (768, 768),
            (Square1x1, Large) => (1024, 1024),
            (Square1x1, XLarge | Max) => (1280, 1280),
            (Portrait3x4, Small) => (480, 640),
            (Portrait3x4, Medium) => (672, 896),
            (Portrait3x4, Large) => (864, 1152),
            (Portrait3x4, XLarge | Max) => (1088, 1440),
            (Portrait9x16, Small) => (432, 768),
            (Portrait9x16, Medium) => (576, 1024),
            (Portrait9x16, Large) => (720, 1280),
            (Portrait9x16, XLarge | Max) => (864, 1536),
        },
    }
}

/// Checks if `(w, h)` exactly matches one of the precomputed `(AspectPreset, SizePreset)`
/// combinations exposed for `(adapter, model_id)`. Returns `None` if manually customized.
pub fn detect_dimension_preset_for_model(
    adapter: ModelAdapter,
    model_id: &str,
    w: u32,
    h: u32,
) -> Option<(AspectPreset, SizePreset)> {
    for aspect in AspectPreset::ALL {
        for &size in size_presets_for_model(adapter, model_id) {
            if dimensions_for_preset(adapter, aspect, size) == (w, h) {
                return Some((aspect, size));
            }
        }
    }
    None
}

/// Model-specific Simple Mode `(min, max, default)` guidance scale range (snaps to 0.1).
pub fn guidance_range(adapter: ModelAdapter) -> (f32, f32, f32) {
    match adapter {
        ModelAdapter::Flux3Klein => (0.0, 7.0, 1.0),
        ModelAdapter::Flux2KleinKv => (0.0, 7.0, 1.0),
        ModelAdapter::Flux2Dev => (1.0, 10.0, 4.0),
        ModelAdapter::Flux1 => (0.0, 10.0, 3.5),
        ModelAdapter::Ideogram46 => (1.0, 10.0, 1.0),
        ModelAdapter::QwenImageEdit | ModelAdapter::QwenImage => (0.5, 8.0, 1.0),
        ModelAdapter::ZImage => (0.0, 10.0, 4.5),
        ModelAdapter::Sdxl => (1.0, 15.0, 7.0),
        ModelAdapter::Sd15 => (1.0, 15.0, 7.5),
        ModelAdapter::Sd35 => (0.0, 12.0, 4.5),
        ModelAdapter::HiDreamI1 => (0.0, 10.0, 5.0),
        ModelAdapter::Wan22 => (1.0, 10.0, 3.5),
        ModelAdapter::MiniMaxH3 => (0.0, 10.0, 1.0),
        ModelAdapter::LtxVideo => (1.0, 10.0, 3.0),
        ModelAdapter::HunyuanVideo => (1.0, 10.0, 6.0),
        ModelAdapter::CogVideoX => (1.0, 12.0, 6.0),
        ModelAdapter::StableAudio => (1.0, 15.0, 7.0),
        ModelAdapter::AudioLdm2 => (1.0, 10.0, 3.5),
        ModelAdapter::MusicGen => (1.0, 10.0, 3.0),
        ModelAdapter::MmAudio | ModelAdapter::HunyuanFoley | ModelAdapter::TangoFlux => {
            (1.0, 10.0, 4.5)
        }
        ModelAdapter::Bark
        | ModelAdapter::MlxAudio
        | ModelAdapter::VideoConcat
        | ModelAdapter::VideoPostProcess
        | ModelAdapter::LoraTrain
        | ModelAdapter::Story
        | ModelAdapter::Mock => (0.0, 10.0, 3.5),
    }
}

/// Model-variant-aware Simple Mode `(min, max, default)` guidance scale range.
pub fn guidance_range_for_model(adapter: ModelAdapter, model_id: &str) -> (f32, f32, f32) {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Flux3Klein if lower.contains("base") => (1.0, 10.0, 3.5),
        ModelAdapter::Flux2KleinKv if lower.contains("base") => (1.0, 10.0, 4.0),
        ModelAdapter::Flux1 if lower.contains("kontext") => (0.0, 10.0, 2.5),
        ModelAdapter::AudioLdm2 if lower.contains("musicldm") => (1.0, 10.0, 2.0),
        _ => guidance_range(adapter),
    }
}

/// Model-variant-aware Simple Mode `(min, max, default)` denoising steps range (integer snap).
pub fn steps_range_for_model(adapter: ModelAdapter, model_id: &str) -> (u32, u32, u32) {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Flux3Klein if lower.contains("base") => (10, 80, 50),
        ModelAdapter::Flux3Klein => (4, 32, 16),
        ModelAdapter::Flux2KleinKv if lower.contains("base") => (8, 60, 40),
        ModelAdapter::Flux2KleinKv => (1, 16, 4),
        ModelAdapter::Flux2Dev => (10, 60, 28),
        ModelAdapter::Flux1 if lower.contains("schnell") => (1, 50, 4),
        ModelAdapter::Flux1 => (1, 50, 28),
        ModelAdapter::Ideogram46 => (4, 50, 12),
        ModelAdapter::QwenImageEdit => (4, 60, 40),
        ModelAdapter::QwenImage => (8, 60, 40),
        ModelAdapter::ZImage if lower.contains("turbo") => (4, 50, 8),
        ModelAdapter::ZImage => (4, 50, 30),
        ModelAdapter::Sdxl if lower.contains("turbo") => (1, 60, 4),
        ModelAdapter::Sdxl | ModelAdapter::Sd15 => (1, 60, 30),
        ModelAdapter::Sd35 if lower.contains("turbo") => (4, 60, 4),
        ModelAdapter::Sd35 => (4, 60, 28),
        ModelAdapter::HiDreamI1 if lower.contains("fast") => (8, 60, 16),
        ModelAdapter::HiDreamI1 if lower.contains("dev") => (8, 60, 28),
        ModelAdapter::HiDreamI1 => (8, 60, 50),
        ModelAdapter::Wan22 => (4, 60, 30),
        ModelAdapter::MiniMaxH3 => (10, 60, 50),
        ModelAdapter::LtxVideo => (4, 60, 30),
        ModelAdapter::HunyuanVideo => (4, 60, 30),
        ModelAdapter::CogVideoX => (4, 60, 50),
        ModelAdapter::StableAudio if lower.contains("small") => (4, 24, 8),
        ModelAdapter::StableAudio | ModelAdapter::AudioLdm2 => (10, 200, 100),
        ModelAdapter::MmAudio | ModelAdapter::TangoFlux => (10, 60, 25),
        ModelAdapter::HunyuanFoley => (10, 60, 30),
        ModelAdapter::Mock => (1, 50, 4),
        ModelAdapter::MusicGen
        | ModelAdapter::Bark
        | ModelAdapter::MlxAudio
        | ModelAdapter::VideoConcat
        | ModelAdapter::VideoPostProcess
        | ModelAdapter::LoraTrain
        | ModelAdapter::Story => (1, 50, 8),
    }
}

/// Audio-model-specific `(min, max, default)` steps range, accounting for fast variants like `stable-audio-open-small`.
pub fn audio_steps_range(adapter: ModelAdapter, model_id: &str) -> (u32, u32, u32) {
    steps_range_for_model(adapter, model_id)
}

/// Audio-model-specific `(min, max, default)` guidance range.
pub fn audio_guidance_range(adapter: ModelAdapter, model_id: &str) -> (f32, f32, f32) {
    guidance_range_for_model(adapter, model_id)
}

/// Returns true when an optional float tuning field is unset (`None`) or equals the model default.
pub fn is_default_opt_f32(val: Option<f32>, default: f32) -> bool {
    val.is_none_or(|v| (v - default).abs() < 0.005)
}

/// Returns true when an optional integer tuning field is unset (`None`) or equals the model default.
pub fn is_default_opt_u32(val: Option<u32>, default: u32) -> bool {
    val.is_none_or(|v| v == default)
}

/// Audio sampling temperature `(min, max, default)` for autoregressive audio models (`MusicGen`, `Bark`).
pub fn audio_temperature_range(adapter: ModelAdapter) -> (f32, f32, f32) {
    match adapter {
        ModelAdapter::Bark | ModelAdapter::MlxAudio => (0.1, 1.5, 0.7),
        _ => (0.1, 2.0, 1.0),
    }
}

/// Audio Top-K `(min, max, default)` for `MusicGen`.
pub fn audio_top_k_range() -> (u32, u32, u32) {
    (10, 500, 250)
}

/// Curated Suno Bark voice presets `(value, label, tooltip)`.
pub fn bark_voice_presets() -> &'static [(&'static str, &'static str, &'static str)] {
    &[
        (
            "",
            "Auto (Model Default)",
            "Let Bark choose voice timbre from prompt context.",
        ),
        (
            "v2/en_speaker_6",
            "English Narrator (Speaker 6)",
            "Warm, clear general-purpose English narrator voice.",
        ),
        (
            "v2/en_speaker_9",
            "English Conversational (Speaker 9)",
            "Natural female conversational English voice.",
        ),
        (
            "v2/en_speaker_1",
            "English Deep (Speaker 1)",
            "Lower-pitched male English voice.",
        ),
        (
            "v2/en_speaker_3",
            "English Bright (Speaker 3)",
            "Crisp, expressive English voice.",
        ),
        (
            "v2/en_speaker_7",
            "English Calm (Speaker 7)",
            "Measured, calm documentary-style English voice.",
        ),
    ]
}

/// Curated MLX Audio voice presets `(value, label, tooltip)` for Kokoro, Qwen3-TTS, and other TTS models.
pub fn mlx_audio_voice_presets(
    model_id: &str,
) -> &'static [(&'static str, &'static str, &'static str)] {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("qwen") {
        &[
            (
                "",
                "Auto (Model Default)",
                "Use the checkpoint's default speaker voice.",
            ),
            (
                "Vivian",
                "Vivian (Warm Female)",
                "Natural conversational female speaker in Qwen3-TTS.",
            ),
            (
                "Ryan",
                "Ryan (Clear Male)",
                "Balanced male narrator speaker in Qwen3-TTS.",
            ),
            (
                "Serena",
                "Serena (Expressive Female)",
                "Expressive storyteller speaker in Qwen3-TTS.",
            ),
            (
                "Chelsie",
                "Chelsie (Bright Female)",
                "Crisp, energetic female speaker in Qwen3-TTS.",
            ),
        ]
    } else if lower.contains("kokoro") || lower.trim().is_empty() {
        &[
            (
                "",
                "Auto (Model Default)",
                "Use Kokoro's default voice (`af_heart`).",
            ),
            (
                "af_heart",
                "Heart (US Female)",
                "Warm, expressive American English female voice.",
            ),
            (
                "af_bella",
                "Bella (US Female)",
                "Smooth, clear American English female voice.",
            ),
            (
                "am_adam",
                "Adam (US Male)",
                "Rich American English male narrator voice.",
            ),
            (
                "am_michael",
                "Michael (US Male)",
                "Crisp American English male voice.",
            ),
            (
                "bf_emma",
                "Emma (UK Female)",
                "Natural British English female voice.",
            ),
            (
                "bm_george",
                "George (UK Male)",
                "Documentary-style British English male voice.",
            ),
        ]
    } else {
        &[(
            "",
            "Auto (Model Default)",
            "Use the checkpoint's built-in voice (or attach an Audio Ref for voice cloning).",
        )]
    }
}

/// Model- and resolution-aware Simple Mode `(min, max, default)` flow shift range (snaps to 0.1).
pub fn flow_shift_range_for_model(
    adapter: ModelAdapter,
    model_id: &str,
    width: u32,
    height: u32,
) -> (f32, f32, f32) {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Wan22 => {
            let is_14b = lower.contains("a14b") || lower.contains("14b");
            let is_720p = width.max(height) >= 1200;
            let def = if is_14b && is_720p { 5.0 } else { 3.5 };
            (1.0, 12.0, def)
        }
        ModelAdapter::Sd35 => (1.0, 8.0, 3.0),
        _ => (1.0, 10.0, 3.0),
    }
}

/// Simple Mode `(min, max, default)` True CFG Scale range for Qwen-Image / Qwen-Image-Edit.
pub fn true_cfg_range() -> (f32, f32, f32) {
    (1.0, 10.0, 4.0)
}

/// Simple Mode `(min, max, default)` img2img denoise strength range (snaps to 0.05).
pub fn strength_range_for_model(adapter: ModelAdapter) -> (f32, f32, f32) {
    match adapter {
        ModelAdapter::ZImage => (0.05, 1.0, 0.65),
        _ => (0.05, 1.0, 0.75),
    }
}

/// Video frame-count and FPS presets for a specific video model adapter.
#[derive(Clone, Copy, Debug)]
pub struct VideoTimingSpec {
    pub frame_label: &'static str,
    pub frame_presets: &'static [(u32, &'static str)],
    pub fps_presets: &'static [u32],
    pub default_frames: u32,
    pub default_fps: u32,
}

/// Returns model-variant-aware video frame/FPS preset metadata (e.g. Wan 2.2 A14B & 1.3B
/// default to 81 frames @ 16 fps; TI2V-5B defaults to 121 @ 24 fps; CogVideoX1.5 defaults to 81 @ 16 fps).
pub fn video_timing_spec_for_model(adapter: ModelAdapter, model_id: &str) -> VideoTimingSpec {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::MiniMaxH3 => VideoTimingSpec {
            frame_label: "Frames (17n+5)",
            frame_presets: &[
                (124, "~5.2s"),
                (175, "~7.3s"),
                (243, "~10.1s"),
                (362, "~15.1s"),
            ],
            fps_presets: &[24],
            default_frames: 124,
            default_fps: 24,
        },
        ModelAdapter::LtxVideo => VideoTimingSpec {
            frame_label: "Frames (8n+1)",
            frame_presets: &[
                (49, "~2s"),
                (81, "~3.4s"),
                (97, "~4s"),
                (121, "~5s"),
                (161, "~6.7s"),
            ],
            fps_presets: &[24, 25],
            default_frames: 121,
            default_fps: 24,
        },
        ModelAdapter::HunyuanVideo => VideoTimingSpec {
            frame_label: "Frames (4n+1)",
            frame_presets: &[(49, "~2s"), (61, "~2.5s"), (81, "~3.4s"), (121, "~5s")],
            fps_presets: &[15, 24],
            default_frames: 61,
            default_fps: 24,
        },
        ModelAdapter::CogVideoX if lower.contains("1.5") || lower.contains("1_5") => {
            VideoTimingSpec {
                frame_label: "Frames (4n+1)",
                frame_presets: &[(49, "~3.1s"), (81, "~5.1s"), (121, "~7.6s")],
                fps_presets: &[8, 16],
                default_frames: 81,
                default_fps: 16,
            }
        }
        ModelAdapter::CogVideoX => VideoTimingSpec {
            frame_label: "Frames (4n+1)",
            frame_presets: &[(25, "~3.1s"), (49, "~6.1s"), (81, "~10.1s")],
            fps_presets: &[8, 16],
            default_frames: 49,
            default_fps: 8,
        },
        ModelAdapter::Wan22
            if lower.contains("a14b") || lower.contains("14b") || lower.contains("1.3b") =>
        {
            VideoTimingSpec {
                frame_label: "Frames (4n+1)",
                frame_presets: &[
                    (49, "~3.1s"),
                    (81, "~5.1s"),
                    (121, "~7.6s"),
                    (161, "~10.1s"),
                ],
                fps_presets: &[16, 24],
                default_frames: 81,
                default_fps: 16,
            }
        }
        _ => VideoTimingSpec {
            frame_label: "Frames (4n+1)",
            frame_presets: &[(49, "~2s"), (81, "~3.4s"), (121, "~5s"), (161, "~6.7s")],
            fps_presets: &[16, 24],
            default_frames: 121,
            default_fps: 24,
        },
    }
}

/// Returns `(small, medium, large)` presets and the model default for `max_reference_dim`.
pub fn max_ref_dim_spec(adapter: ModelAdapter) -> ([u32; 3], u32) {
    match adapter {
        ModelAdapter::Flux2KleinKv => ([512, 768, 1024], 768),
        ModelAdapter::Sd15 => ([512, 640, 768], 512),
        ModelAdapter::Flux3Klein
        | ModelAdapter::Flux2Dev
        | ModelAdapter::QwenImage
        | ModelAdapter::Ideogram46 => ([768, 1024, 1536], 1024),
        ModelAdapter::QwenImageEdit
        | ModelAdapter::Flux1
        | ModelAdapter::ZImage
        | ModelAdapter::Sdxl
        | ModelAdapter::Sd35
        | ModelAdapter::HiDreamI1 => ([512, 768, 1024], 1024),
        _ => ([512, 768, 1024], 768),
    }
}

/// Generates a random valid seed in `1..=2_147_483_647` without `unsafe` or external crates.
pub fn random_valid_seed() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEED_CTR: AtomicU64 = AtomicU64::new(1);
    let seq = SEED_CTR.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(nanos);
    h.write_u64(seq);
    (h.finish() % 2_147_483_646) + 1
}

/// Generates `count` distinct random valid seeds in `1..=2_147_483_647`, excluding `exclude_seed`.
pub fn random_unique_seeds(count: usize, exclude_seed: u64) -> Vec<u64> {
    let mut seeds = Vec::with_capacity(count);
    let mut seen = std::collections::HashSet::with_capacity(count + 1);
    seen.insert(exclude_seed);
    while seeds.len() < count {
        let candidate = random_valid_seed();
        if seen.insert(candidate) {
            seeds.push(candidate);
        }
    }
    seeds
}

/// Rounds `v` to the nearest tenth (`0.1`).
pub fn round_tenth(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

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

        // Video Audio prompt + tuning JSON roundtrip.
        p.work_items.push(WorkItem::new_video("vid-001", "Clip 1"));
        let ap_sel = TreeSelection::WorkItemAudioPrompt("vid-001".to_owned());
        apply_editor_text(&mut p, &ap_sel, "soft fireplace crackle").unwrap();
        assert_eq!(p.work_items[1].audio.prompt, "soft fireplace crackle");

        let ac_sel = TreeSelection::WorkItemAudioConfig("vid-001".to_owned());
        assert!(ac_sel.supports_simple_mode());
        let ac_json = serialize_selection_for_editor(&p, &ac_sel).unwrap();
        let ac_edited = ac_json.replace("\"enabled\": false", "\"enabled\": true");
        apply_editor_text(&mut p, &ac_sel, &ac_edited).unwrap();
        assert!(p.work_items[1].audio.enabled);

        // CharacterDataset JSON apply sanitizes duplicate custom shot IDs cleanly.
        let mut ch = WorkItem::new_character_dataset("char-001", "Mira");
        ch.tuning
            .character_dataset
            .shots
            .push(crate::project::CharacterShotSpec {
                id: "s2-custom-9".to_owned(),
                label: "Custom A".to_owned(),
                ..crate::project::CharacterShotSpec::default()
            });
        p.work_items.push(ch);
        let ch_sel = TreeSelection::WorkItemConfig("char-001".to_owned());
        let mut ch_val: serde_json::Value =
            serde_json::from_str(&serialize_selection_for_editor(&p, &ch_sel).unwrap()).unwrap();
        let dup_shot = ch_val["tuning"]["character_dataset"]["shots"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        ch_val["tuning"]["character_dataset"]["shots"]
            .as_array_mut()
            .unwrap()
            .push(dup_shot);
        apply_editor_text(&mut p, &ch_sel, &serde_json::to_string(&ch_val).unwrap()).unwrap();
        let ids: Vec<&str> = p.work_items[2]
            .tuning
            .character_dataset
            .shots
            .iter()
            .map(|s| s.id.as_str())
            .collect();
        let unique: std::collections::BTreeSet<&str> = ids.iter().copied().collect();
        assert_eq!(unique.len(), ids.len());
        assert!(ids.contains(&"s2-custom-9"));
        assert!(ids.contains(&"s2-custom-1"));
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

    #[test]
    fn work_items_size_tracks_live_items_and_relied_inputs_only() {
        let dir = std::env::temp_dir().join(format!("ligma-wi-size-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut handle = Project::create(&dir, "Size Check").unwrap();

        // Write an orphaned historical output whose work item was deleted.
        std::fs::write(dir.join("outputs/old-deleted.png"), vec![1u8; 4096]).unwrap();
        let old_wi = WorkItem::new_image("deleted-wi", "Deleted");
        handle.project.record_output(
            "outputs/old-deleted.png".to_owned(),
            4096,
            old_wi,
            Vec::new(),
        );

        // With 0 live work items, WORK ITEMS size MUST be 0 even though OUTPUTS has 4096 bytes.
        let snap_empty = ProjectFilesSnapshot::scan(&dir, &handle.project);
        assert_eq!(snap_empty.outputs_bytes, 4096);
        assert_eq!(snap_empty.total_work_items_bytes(), 0);
        assert!(snap_empty.work_item_bytes.is_empty());

        // Add two live work items sharing a preserved reference (1000 B), one live output (2000 B),
        // and an external prompt file (500 B). Total should deduplicate the shared reference!
        std::fs::write(dir.join("assets/shared.png"), vec![2u8; 1000]).unwrap();
        let blob_rel =
            crate::project::archive_work_item_input_to_provenance(&dir, "assets/shared.png")
                .unwrap()
                .unwrap();
        std::fs::write(dir.join("outputs/live-1.png"), vec![3u8; 2000]).unwrap();
        std::fs::write(dir.join("prompts/p1.txt"), vec![b'a'; 500]).unwrap();

        let mut wi1 = WorkItem::new_image("wi-1", "Live 1");
        wi1.output_path = "outputs/live-1.png".to_owned();
        wi1.prompt_file = Some("prompts/p1.txt".to_owned());
        wi1.inputs.push(WorkInput::AssetFile {
            path: blob_rel.clone(),
            role: InputRole::Reference,
        });
        let mut wi2 = WorkItem::new_image("wi-2", "Live 2");
        wi2.inputs.push(WorkInput::AssetFile {
            path: blob_rel,
            role: InputRole::Reference,
        });
        handle.project.record_output(
            "outputs/live-1.png".to_owned(),
            2000,
            wi1.clone(),
            Vec::new(),
        );
        handle.project.work_items = vec![wi1, wi2];

        let snap_live = ProjectFilesSnapshot::scan(&dir, &handle.project);
        assert_eq!(snap_live.work_item_bytes.get("wi-1"), Some(&2000));
        assert!(!snap_live.work_item_bytes.contains_key("deleted-wi"));
        // Deduplicated union: 2000 (live-1.png) + 1000 (shared preserved ref) + 500 (p1.txt) = 3500.
        assert_eq!(snap_live.total_work_items_bytes(), 3500);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_model_aspect_size_presets_are_valid_aligned_and_roundtrip() {
        let cases: &[(ModelAdapter, &str, u32, bool)] = &[
            (
                ModelAdapter::Flux3Klein,
                "black-forest-labs/flux-3-image-klein",
                16,
                true,
            ),
            (
                ModelAdapter::Flux2KleinKv,
                "black-forest-labs/FLUX.2-klein-9b-kv",
                16,
                true,
            ),
            (
                ModelAdapter::Flux2Dev,
                "black-forest-labs/FLUX.2-dev",
                16,
                true,
            ),
            (
                ModelAdapter::Flux1,
                "black-forest-labs/FLUX.1-dev",
                16,
                false,
            ),
            (
                ModelAdapter::Ideogram46,
                "ideogram-ai/Ideogram-4.6-dev",
                32,
                true,
            ),
            (
                ModelAdapter::QwenImageEdit,
                "Qwen/Qwen-Image-Edit-2511",
                16,
                false,
            ),
            (ModelAdapter::QwenImage, "Qwen/Qwen-Image-2.1", 16, true),
            (ModelAdapter::ZImage, "Tongyi-MAI/Z-Image-Turbo", 16, true),
            (
                ModelAdapter::Sdxl,
                "stabilityai/stable-diffusion-xl-base-1.0",
                16,
                false,
            ),
            (
                ModelAdapter::Sd35,
                "stabilityai/stable-diffusion-3.5-large",
                16,
                false,
            ),
            (
                ModelAdapter::Sd15,
                "stable-diffusion-v1-5/stable-diffusion-v1-5",
                16,
                false,
            ),
            (
                ModelAdapter::HiDreamI1,
                "HiDream-ai/HiDream-I1-Full",
                16,
                false,
            ),
            (
                ModelAdapter::Wan22,
                "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                32,
                false,
            ),
            (ModelAdapter::MiniMaxH3, "MiniMaxAI/MiniMax-H3", 32, true),
            (
                ModelAdapter::LtxVideo,
                "Lightricks/LTX-2.5-Diffusers",
                32,
                true,
            ),
            (ModelAdapter::LtxVideo, "Lightricks/LTX-Video", 32, false),
            (
                ModelAdapter::HunyuanVideo,
                "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
                16,
                false,
            ),
            (
                ModelAdapter::CogVideoX,
                "zai-org/CogVideoX1.5-5B",
                16,
                false,
            ),
            (ModelAdapter::Mock, "mock/test", 16, false),
        ];
        for &(adapter, model_id, grid, expect_max) in cases {
            let presets = size_presets_for_model(adapter, model_id);
            assert!(
                presets.contains(&SizePreset::XLarge),
                "{adapter:?} ({model_id}) must expose XL"
            );
            assert_eq!(
                presets.contains(&SizePreset::Max),
                expect_max,
                "{adapter:?} ({model_id}) Max exposure mismatch"
            );
            for aspect in AspectPreset::ALL {
                let mut prev_area = 0u64;
                for &size in presets {
                    let (w, h) = dimensions_for_preset(adapter, aspect, size);
                    assert!(w > 0 && h > 0, "{adapter:?} {aspect:?} {size:?}");
                    assert_eq!(
                        w % grid,
                        0,
                        "{adapter:?} {aspect:?} {size:?} width {w} not divisible by {grid}"
                    );
                    assert_eq!(
                        h % grid,
                        0,
                        "{adapter:?} {aspect:?} {size:?} height {h} not divisible by {grid}"
                    );
                    if adapter == ModelAdapter::Ideogram46 {
                        assert!(
                            (w as u64) * (h as u64) <= 4096 * 4096,
                            "Ideogram46 {aspect:?} {size:?} exceeds 4096x4096 hard limit"
                        );
                    }
                    match aspect {
                        AspectPreset::Landscape16x9 | AspectPreset::Landscape4x3 => assert!(w > h),
                        AspectPreset::Portrait9x16 | AspectPreset::Portrait3x4 => assert!(h > w),
                        AspectPreset::Square1x1 => assert_eq!(w, h),
                    }
                    let area = (w as u64) * (h as u64);
                    assert!(
                        area > prev_area,
                        "{adapter:?} {aspect:?} {size:?} must strictly grow ({w}x{h})"
                    );
                    prev_area = area;
                    assert_eq!(
                        detect_dimension_preset_for_model(adapter, model_id, w, h),
                        Some((aspect, size)),
                        "preset must round-trip for {adapter:?} ({model_id}) {aspect:?} {size:?}"
                    );
                }
            }
            // Manual non-preset resolution must return None.
            assert_eq!(
                detect_dimension_preset_for_model(adapter, model_id, 1111, 777),
                None
            );
        }
        let s1 = random_valid_seed();
        let s2 = random_valid_seed();
        assert!((1..=2_147_483_647).contains(&s1));
        assert!((1..=2_147_483_647).contains(&s2));
    }
}
