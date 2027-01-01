use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use rune::{Icon, Image, ImageCache, Latest, Player, SecretInput, TextEdit, Waker};

use crate::config::{self, AppConfig, RememberedServer};
use crate::deps::{DepInstallEvent, DependencyReport};
use crate::hardware::{HardwareProfile, PreflightWarning, SystemUsageSnapshot};
use crate::hf::auth::HfAuthState;
use crate::hf::cache::{CachedModel, ModelCategory};
use crate::hf::hub::{DownloadEvent, DownloadSelection, DownloadState, HubModelResult};
use crate::hf::suggested::SuggestedTierFilter;
use crate::hf::variants::{QuantBucket, RepoManifest};
use crate::icons::{ICON_FOLDER, ICON_HELP, ICON_SETTINGS};
use crate::network::{
    DiscoveredServer, JobCoordinator, LanServerHandle, LanSetupReport, LocalNodeSnapshot,
    QueuedJobSummary, ServerInfo,
};
use crate::project::{ProjectHandle, QueuedWorkItem, SystemConfig, WorkItem};
use crate::queue::WorkItemRunState;
use crate::worker::QueueRunEvent;
use crate::workspace::{
    ConfigEditMode, ExecutionReport, ExpandedWorkItems, PreviewContent, ProjectFilesSnapshot,
    TreeNavNode, TreeSelection,
};
use crate::{DEFAULT_DRAWER_W, DEFAULT_SIZE_COL_W};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MenuTab {
    Settings,
    Projects,
    HuggingFace,
    Help,
}

impl MenuTab {
    pub(crate) const TOP: [MenuTab; 3] =
        [MenuTab::Settings, MenuTab::Projects, MenuTab::HuggingFace];

    pub(crate) fn key(self) -> &'static str {
        match self {
            MenuTab::Settings => "menu-settings",
            MenuTab::Projects => "menu-projects",
            MenuTab::HuggingFace => "menu-hf",
            MenuTab::Help => "menu-help",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            MenuTab::Settings => "Settings",
            MenuTab::Projects => "Projects",
            MenuTab::HuggingFace => "Hugging Face",
            MenuTab::Help => "Knowledge Base",
        }
    }

    pub(crate) fn icon(self) -> Option<&'static Icon> {
        match self {
            MenuTab::Settings => Some(&ICON_SETTINGS),
            MenuTab::Projects => Some(&ICON_FOLDER),
            MenuTab::HuggingFace => None,
            MenuTab::Help => Some(&ICON_HELP),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreviewMediaKind {
    Image,
    Video,
    Audio,
    Lora,
}

#[derive(Clone, Debug)]
pub(crate) struct LoraPreviewPayload {
    pub(crate) summary: Option<crate::hf::cache::SafetensorsLoraSummary>,
    pub(crate) sample_image: Option<(String, PathBuf, u64, u128)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ActiveCharacterShot {
    pub(crate) char_work_item_id: String,
    pub(crate) shot_id: String,
    pub(crate) seed: u64,
}

pub(crate) enum AppEvent {
    ConfigLoaded(Result<AppConfig, String>),
    ConfigSaved(Result<(), String>),
    HardwareDetected(HardwareProfile),
    SystemUsageUpdated(SystemUsageSnapshot),
    DepsChecked(DependencyReport),
    DepInstall(DepInstallEvent),
    ProjectOpened(Result<ProjectHandle, String>),
    ProjectCreated(Result<ProjectHandle, String>),
    ProjectDeleted {
        path: PathBuf,
        result: Result<String, String>,
    },
    ProjectSaved {
        autosave: bool,
        result: Result<String, String>,
    },
    AutosaveTick(u64),
    ProjectFilesScanned {
        project_root: PathBuf,
        snapshot: ProjectFilesSnapshot,
    },
    PromptFileLoaded {
        project_root: PathBuf,
        rel_path: String,
        result: Result<String, String>,
    },
    PromptFileSaved {
        project_root: PathBuf,
        saved_text: String,
        result: Result<String, String>,
    },
    AssetImported {
        project_root: PathBuf,
        work_item_id: Option<String>,
        is_audio: bool,
        target_folder_id: Option<String>,
        result: Result<Vec<String>, String>,
    },
    LutImported {
        project_root: PathBuf,
        work_item_id: String,
        result: Result<String, String>,
    },
    WorkItemInputArchived {
        project_root: PathBuf,
        work_item_id: String,
        is_audio: bool,
        match_path: Option<String>,
        match_output_id: Option<String>,
        blob_path: String,
    },
    FileExported(Result<PathBuf, String>),
    OutputsCleared {
        project_root: PathBuf,
        result: Result<usize, String>,
    },
    StatusMessage(String),
    FileRevealed(Result<String, String>),
    PreviewLoaded {
        project_root: PathBuf,
        rel_path: String,
        abs_path: PathBuf,
        result: Option<(u64, u128, PreviewMediaKind)>,
        lora_payload: Option<Box<LoraPreviewPayload>>,
    },
    QueueEvent {
        project_root: PathBuf,
        event: QueueRunEvent,
    },
    RemoteQueueEvent {
        project_root: PathBuf,
        runner_id: String,
        event: QueueRunEvent,
    },
    /// Emitted when a background `ItemDone` finishes persisting an `OutputRecord` to a
    /// non-active project's `project.json`, so if the user switched back to that project in
    /// the meantime its in-memory `output_history` stays synchronized without reloading.
    BackgroundOutputRecorded {
        project_root: PathBuf,
        record: Box<crate::project::OutputRecord>,
        target_folder_id: Option<String>,
        character_shot: Option<ActiveCharacterShot>,
    },
    OnDemandReferenceDescribed {
        project_root: PathBuf,
        work_item_id: String,
        input_idx: usize,
        source_hash: Option<String>,
        result: Result<String, crate::prompt_expand::ExpansionFailure>,
    },
    OnDemandPromptExpanded {
        project_root: PathBuf,
        work_item_id: String,
        source_hash: String,
        result: Result<
            crate::prompt_expand::ExpandedPromptResult,
            crate::prompt_expand::ExpansionFailure,
        >,
    },
    OnDemandAudioPromptExpanded {
        project_root: PathBuf,
        work_item_id: String,
        source_hash: String,
        result: Result<
            crate::prompt_expand::ExpandedPromptResult,
            crate::prompt_expand::ExpansionFailure,
        >,
    },
    CharacterScoringFinished {
        project_root: PathBuf,
        work_item_id: String,
        uses_gpu: bool,
        result: Result<crate::character_score::CharacterScoreReport, String>,
    },
    CharacterHeroAnalyzed {
        project_root: PathBuf,
        work_item_id: String,
        result: Result<
            crate::prompt_expand::CharacterHeroAnalysis,
            crate::prompt_expand::ExpansionFailure,
        >,
    },
    CharacterTurnaroundSplitFinished {
        project_root: PathBuf,
        work_item_id: String,
        seed: u64,
        result: Result<Vec<crate::character_score::TurnaroundSplitPanel>, String>,
    },
    CharacterShotsTailored {
        project_root: PathBuf,
        work_item_id: String,
        planned_skeleton: Option<Vec<crate::project::CharacterShotSpec>>,
        clear_stage2_candidates: bool,
        result: Result<
            Vec<crate::prompt_expand::TailoredShotPatch>,
            crate::prompt_expand::ExpansionFailure,
        >,
    },
    CharacterShotFilesImported {
        project_root: PathBuf,
        work_item_id: String,
        shot_id: String,
        result: Result<Vec<String>, String>,
    },
    CharacterFacesPolished {
        project_root: PathBuf,
        work_item_id: String,
        result: Result<crate::character_score::PolishFacesReport, String>,
    },
    StoryCharacterSynthesized {
        project_root: PathBuf,
        story_work_item_id: String,
        llm_model_id: String,
        result:
            Result<crate::project::StoryCharacterSynthesis, crate::prompt_expand::ExpansionFailure>,
    },
    StoryProseImported {
        project_root: PathBuf,
        work_item_id: String,
        result: Result<(String, String), String>,
    },
    ConceptTagReferenceImported {
        project_root: PathBuf,
        work_item_id: String,
        tag_id: String,
        result: Result<String, String>,
    },
    HfAuthUpdated(HfAuthState),
    HfSignedOut(Result<(), String>),
    HfCacheScanned(Result<Vec<CachedModel>, String>),
    HfModelDeleted(Result<String, String>),
    HfVariantDeleted {
        repo_id: String,
        variant_label: String,
        result: Result<bool, String>,
    },
    HfIncompleteCleaned {
        repo_id: String,
        result: Result<(usize, u64), String>,
    },
    HfManifestFetched {
        repo_id: String,
        result: Result<RepoManifest, String>,
    },
    HfDownload(DownloadEvent),
    LanSetupChecked(LanSetupReport),
    LanDiscoveryFinished(Vec<DiscoveredServer>),
    RemoteServerProbed {
        remembered_id: Option<String>,
        host: String,
        port: u16,
        auth_token: Option<String>,
        save_remembered: bool,
        /// `true` for periodic background auto-reconnect / health checks (no badge flicker,
        /// no manual-input clearing, and status updates only on actual state transitions).
        silent: bool,
        result: Result<ServerInfo, String>,
    },
    QueueCoordinatorUpdated(Vec<QueuedJobSummary>),
    BundleExported(Result<(PathBuf, usize), String>),
    BundleImported(Result<ProjectHandle, String>),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RemoteServerState {
    Connecting,
    Connected(Box<ServerInfo>),
    Offline(String),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RemoteMonitorTargets {
    pub(crate) remembered_servers: Vec<RememberedServer>,
    pub(crate) selected_server_id: Option<String>,
    pub(crate) discovery_port: u16,
}

/// Signals the background LAN server monitor thread to exit cleanly when dropped.
pub(crate) struct RemoteMonitorHandle {
    pub(crate) signal: Arc<(Mutex<u64>, Condvar)>,
    pub(crate) stop: Arc<AtomicBool>,
}

impl Drop for RemoteMonitorHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let (lock, cvar) = &*self.signal;
        if let Ok(mut seq) = lock.lock() {
            *seq = seq.wrapping_add(1);
            cvar.notify_all();
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum PreflightRunTarget {
    /// Immutable snapshots waiting in `project.queued_items` (drained when execution begins).
    PendingQueue(Vec<QueuedWorkItem>),
    /// Retrying failed immutable snapshots (already removed from `project.queued_items`).
    RetrySnapshots(Vec<QueuedWorkItem>),
    /// Direct live work items (e.g. right-click `Run This Item` or fallback retry).
    WorkItemIds(Vec<String>),
}

#[derive(Clone, Debug)]
pub(crate) struct PreflightPromptState {
    pub(crate) target: PreflightRunTarget,
    pub(crate) warnings: Vec<PreflightWarning>,
    pub(crate) missing_deps: bool,
    pub(crate) auto_adjust_preview: Vec<String>,
    pub(crate) has_unadjustable_critical: bool,
}

#[derive(Default)]
pub(crate) struct SimpleSystemEdits {
    pub(crate) python_bin: TextEdit,
    pub(crate) llm_server_bin: TextEdit,
}

impl SimpleSystemEdits {
    pub(crate) fn from_system(sys: &SystemConfig) -> Self {
        Self {
            python_bin: TextEdit::new(&sys.python_bin),
            llm_server_bin: TextEdit::new(&sys.local_llm.server_bin),
        }
    }

    pub(crate) fn apply_to(&self, sys: &mut SystemConfig) -> Result<(), String> {
        // Only apply fields that are actually edited via TextEdit in Simple System Config.
        // Dropdown/pill/slider fields (device, dtype, offload, quant, llm_model_id, ctx_size,
        // max_tokens, temperature, gpu_layers) mutate `project.system` directly and must not be
        // clobbered by stale TextEdits (#4).
        let py = self.python_bin.text.trim();
        if !py.is_empty() {
            sys.python_bin = py.to_owned();
        }
        let srv = self.llm_server_bin.text.trim();
        if !srv.is_empty() {
            sys.local_llm.server_bin = srv.to_owned();
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct ConceptTagEdits {
    pub(crate) id: String,
    pub(crate) trigger_token: TextEdit,
    pub(crate) visual_description: TextEdit,
    pub(crate) caption_phrase: TextEdit,
}

#[derive(Default)]
pub(crate) struct SimpleTuningEdits {
    pub(crate) seed: TextEdit,
    pub(crate) width: TextEdit,
    pub(crate) height: TextEdit,
    pub(crate) num_images: TextEdit,
    pub(crate) output_path: TextEdit,
    pub(crate) lora_triggers: Vec<TextEdit>,
    pub(crate) pp_custom_model_repo: TextEdit,
    pub(crate) pp_lut_path: TextEdit,
    pub(crate) lora_trigger_word: TextEdit,
    pub(crate) lora_class_token: TextEdit,
    pub(crate) lora_default_caption: TextEdit,
    pub(crate) lora_sample_prompt: TextEdit,
    pub(crate) char_name: TextEdit,
    pub(crate) char_trigger_word: TextEdit,
    pub(crate) char_class_token: TextEdit,
    pub(crate) char_identity_summary: TextEdit,
    pub(crate) char_removable_traits: TextEdit,
    pub(crate) char_theme_hint: TextEdit,
    pub(crate) char_negative_prompt: TextEdit,
    pub(crate) char_concept_tags: Vec<ConceptTagEdits>,
    pub(crate) story_prose: TextEdit,
    pub(crate) story_hero_prompt: TextEdit,
}

impl SimpleTuningEdits {
    pub(crate) fn from_item(item: &WorkItem) -> Self {
        Self {
            seed: TextEdit::new(item.tuning.seed.to_string()),
            width: TextEdit::new(item.tuning.width.to_string()),
            height: TextEdit::new(item.tuning.height.to_string()),
            num_images: TextEdit::new(item.tuning.num_images_per_prompt.to_string()),
            output_path: TextEdit::new(&item.output_path),
            lora_triggers: item
                .tuning
                .effective_loras()
                .iter()
                .map(|l| TextEdit::new(l.trigger_word.as_deref().unwrap_or("")))
                .collect(),
            pp_custom_model_repo: TextEdit::new(
                item.tuning
                    .post_process
                    .upscale
                    .custom_model_repo
                    .as_deref()
                    .unwrap_or(""),
            ),
            pp_lut_path: TextEdit::new(
                item.tuning
                    .post_process
                    .polish
                    .lut_path
                    .as_deref()
                    .unwrap_or(""),
            ),
            lora_trigger_word: TextEdit::new(&item.tuning.lora_train.trigger_word),
            lora_class_token: TextEdit::new(&item.tuning.lora_train.class_token),
            lora_default_caption: TextEdit::new(&item.tuning.lora_train.default_caption),
            lora_sample_prompt: TextEdit::new(&item.tuning.lora_train.sample_prompt),
            char_name: TextEdit::new(&item.tuning.character_dataset.character_name),
            char_trigger_word: TextEdit::new(&item.tuning.character_dataset.trigger_word),
            char_class_token: TextEdit::new(&item.tuning.character_dataset.class_token),
            char_identity_summary: TextEdit::new(&item.tuning.character_dataset.identity_summary),
            char_removable_traits: TextEdit::new(&item.tuning.character_dataset.removable_traits),
            char_theme_hint: TextEdit::new(&item.tuning.character_dataset.theme_hint),
            char_negative_prompt: TextEdit::new(
                item.tuning
                    .character_dataset
                    .effective_negative_prompt(item.adapter, &item.model_id),
            ),
            char_concept_tags: item
                .tuning
                .character_dataset
                .concept_tags
                .iter()
                .map(|tag| ConceptTagEdits {
                    id: tag.id.clone(),
                    trigger_token: TextEdit::new(&tag.trigger_token),
                    visual_description: TextEdit::new(&tag.visual_description),
                    caption_phrase: TextEdit::new(&tag.caption_phrase),
                })
                .collect(),
            story_prose: TextEdit::new(&item.tuning.story.prose),
            story_hero_prompt: TextEdit::new(&item.tuning.story.hero_portrait_prompt),
        }
    }

    /// Updates only text fields whose trimmed value differs from `item`, preserving cursor
    /// position, text selection, and in-progress trailing spaces on fields the user is editing.
    pub(crate) fn sync_from_item_preserving_edits(&mut self, item: &WorkItem) {
        let fresh = Self::from_item(item);
        let sync_field = |dst: &mut TextEdit, src: TextEdit| {
            if dst.text.trim() != src.text.trim() {
                *dst = src;
            }
        };
        sync_field(&mut self.seed, fresh.seed);
        sync_field(&mut self.width, fresh.width);
        sync_field(&mut self.height, fresh.height);
        sync_field(&mut self.num_images, fresh.num_images);
        sync_field(&mut self.output_path, fresh.output_path);
        if self.lora_triggers.len() != fresh.lora_triggers.len() {
            self.lora_triggers = fresh.lora_triggers;
        } else {
            for (dst, src) in self.lora_triggers.iter_mut().zip(fresh.lora_triggers) {
                sync_field(dst, src);
            }
        }
        sync_field(&mut self.pp_custom_model_repo, fresh.pp_custom_model_repo);
        sync_field(&mut self.pp_lut_path, fresh.pp_lut_path);
        sync_field(&mut self.lora_trigger_word, fresh.lora_trigger_word);
        sync_field(&mut self.lora_class_token, fresh.lora_class_token);
        sync_field(&mut self.lora_default_caption, fresh.lora_default_caption);
        sync_field(&mut self.lora_sample_prompt, fresh.lora_sample_prompt);
        sync_field(&mut self.char_name, fresh.char_name);
        sync_field(&mut self.char_trigger_word, fresh.char_trigger_word);
        sync_field(&mut self.char_class_token, fresh.char_class_token);
        sync_field(&mut self.char_identity_summary, fresh.char_identity_summary);
        sync_field(&mut self.char_removable_traits, fresh.char_removable_traits);
        sync_field(&mut self.char_theme_hint, fresh.char_theme_hint);
        sync_field(&mut self.char_negative_prompt, fresh.char_negative_prompt);
        let same_tag_ids = self.char_concept_tags.len() == fresh.char_concept_tags.len()
            && self
                .char_concept_tags
                .iter()
                .zip(fresh.char_concept_tags.iter())
                .all(|(a, b)| a.id == b.id);
        if !same_tag_ids {
            self.char_concept_tags = fresh.char_concept_tags;
        } else {
            for (dst, src) in self
                .char_concept_tags
                .iter_mut()
                .zip(fresh.char_concept_tags)
            {
                sync_field(&mut dst.trigger_token, src.trigger_token);
                sync_field(&mut dst.visual_description, src.visual_description);
                sync_field(&mut dst.caption_phrase, src.caption_phrase);
            }
        }
        if self.story_prose.text != fresh.story_prose.text {
            self.story_prose = fresh.story_prose;
        }
        if self.story_hero_prompt.text != fresh.story_hero_prompt.text {
            self.story_hero_prompt = fresh.story_hero_prompt;
        }
    }

    /// Fast allocation-free check returning `true` when all Simple Tuning text edits
    /// already match `item`, keeping `poll` idle-quiet when the user isn't typing.
    pub(crate) fn matches_item(&self, item: &WorkItem) -> bool {
        if item.kind == crate::project::WorkItemKind::CharacterDataset {
            let ch = &item.tuning.character_dataset;
            let eff_neg = ch.effective_negative_prompt(item.adapter, &item.model_id);
            let tags_match = self.char_concept_tags.len() == ch.concept_tags.len()
                && self
                    .char_concept_tags
                    .iter()
                    .zip(ch.concept_tags.iter())
                    .all(|(ed, tag)| {
                        ed.id == tag.id
                            && ed.trigger_token.text.trim() == tag.trigger_token.trim()
                            && ed.visual_description.text.trim() == tag.visual_description.trim()
                            && ed.caption_phrase.text.trim() == tag.caption_phrase.trim()
                    });
            return self.char_name.text.trim() == ch.character_name.trim()
                && self.char_trigger_word.text.trim() == ch.trigger_word.trim()
                && self.char_class_token.text.trim() == ch.class_token.trim()
                && self.char_identity_summary.text.trim() == ch.identity_summary.trim()
                && self.char_removable_traits.text.trim() == ch.removable_traits.trim()
                && self.char_theme_hint.text.trim() == ch.theme_hint.trim()
                && self.char_negative_prompt.text.trim() == eff_neg.trim()
                && tags_match;
        }
        if item.kind == crate::project::WorkItemKind::Story {
            let st = &item.tuning.story;
            return self.story_prose.text == st.prose
                && self.story_hero_prompt.text == st.hero_portrait_prompt;
        }
        let caps = item.adapter.capabilities(&item.model_id);
        if self.output_path.text.trim() != item.output_path {
            return false;
        }
        if caps.uses_seed_steps_size {
            if self.seed.text.trim().parse::<u64>().ok() != Some(item.tuning.seed)
                || self
                    .width
                    .text
                    .trim()
                    .parse::<u32>()
                    .ok()
                    .map(|v| v.max(16))
                    != Some(item.tuning.width)
                || self
                    .height
                    .text
                    .trim()
                    .parse::<u32>()
                    .ok()
                    .map(|v| v.max(16))
                    != Some(item.tuning.height)
            {
                return false;
            }
        } else if matches!(
            item.kind,
            crate::project::WorkItemKind::AudioGenerate | crate::project::WorkItemKind::LoraTrain
        ) && self.seed.text.trim().parse::<u64>().ok() != Some(item.tuning.seed)
        {
            return false;
        }
        if caps.uses_num_images
            && self
                .num_images
                .text
                .trim()
                .parse::<u32>()
                .ok()
                .map(|v| v.clamp(1, 16))
                != Some(item.tuning.num_images_per_prompt)
        {
            return false;
        }
        if caps.uses_lora_weights && !self.lora_triggers.is_empty() {
            let loras = item.tuning.effective_loras();
            for (idx, edit) in self.lora_triggers.iter().enumerate() {
                if let Some(slot) = loras.get(idx) {
                    let trimmed = edit.text.trim();
                    let next = (!trimmed.is_empty()).then_some(trimmed);
                    if slot.trigger_word.as_deref() != next {
                        return false;
                    }
                }
            }
        }
        if caps.uses_post_process {
            let repo_trimmed = self.pp_custom_model_repo.text.trim();
            let repo_next = (!repo_trimmed.is_empty()).then_some(repo_trimmed);
            if item
                .tuning
                .post_process
                .upscale
                .custom_model_repo
                .as_deref()
                != repo_next
            {
                return false;
            }
            let lut_trimmed = self.pp_lut_path.text.trim();
            let lut_next = (!lut_trimmed.is_empty()).then_some(lut_trimmed);
            if item.tuning.post_process.polish.lut_path.as_deref() != lut_next {
                return false;
            }
        }
        if caps.uses_lora_train {
            let lt = &item.tuning.lora_train;
            if self.lora_trigger_word.text.trim() != lt.trigger_word.trim()
                || self.lora_class_token.text.trim() != lt.class_token.trim()
                || self.lora_default_caption.text.trim() != lt.default_caption.trim()
                || self.lora_sample_prompt.text.trim() != lt.sample_prompt.trim()
            {
                return false;
            }
        }
        true
    }

    pub(crate) fn apply_to(&mut self, item: &mut WorkItem) -> Result<(), String> {
        // CharacterDataset renders its own 6 text fields and never exposes generic
        // seed/dimensions/output_path text inputs, so apply only its character fields.
        if item.kind == crate::project::WorkItemKind::CharacterDataset {
            item.tuning.character_dataset.character_name = self.char_name.text.trim().to_owned();
            item.tuning.character_dataset.trigger_word =
                self.char_trigger_word.text.trim().to_owned();
            item.tuning.character_dataset.class_token =
                self.char_class_token.text.trim().to_owned();
            item.tuning.character_dataset.identity_summary =
                self.char_identity_summary.text.trim().to_owned();
            item.tuning.character_dataset.removable_traits =
                self.char_removable_traits.text.trim().to_owned();
            item.tuning.character_dataset.theme_hint = self.char_theme_hint.text.trim().to_owned();
            let profile = crate::project::CharacterModelProfile::resolve(
                item.adapter,
                &item.model_id,
                item.tuning.character_dataset.domain,
            );
            if profile.supports_negative {
                let neg_trimmed = self.char_negative_prompt.text.trim();
                if neg_trimmed == profile.default_negative_prompt.trim() {
                    item.tuning.character_dataset.negative_prompt_override = None;
                } else {
                    item.tuning.character_dataset.negative_prompt_override =
                        Some(neg_trimmed.to_owned());
                }
            }
            for ed in &mut self.char_concept_tags {
                if let Some(tag) = item
                    .tuning
                    .character_dataset
                    .concept_tags
                    .iter_mut()
                    .find(|t| t.id == ed.id)
                {
                    let old_tok = tag.trigger_token.trim().to_owned();
                    let new_tok = ed.trigger_token.text.trim().to_owned();
                    let new_vis = ed.visual_description.text.trim().to_owned();
                    let mut new_cap = ed.caption_phrase.text.trim().to_owned();
                    // If the user renamed `trigger_token` and `caption_phrase` is still the
                    // auto-generated `wearing <old_tok>`, keep them in sync so LoRA captions
                    // never emit stale tokens like `wearing ohwx_item1 ohwx_shoes`.
                    if !old_tok.is_empty()
                        && !new_tok.is_empty()
                        && !old_tok.eq_ignore_ascii_case(&new_tok)
                        && (new_cap.eq_ignore_ascii_case(&format!("wearing {old_tok}"))
                            || new_cap.eq_ignore_ascii_case(&old_tok))
                    {
                        new_cap = format!("wearing {new_tok}");
                        ed.caption_phrase = TextEdit::new(&new_cap);
                    }
                    if tag.trigger_token != new_tok
                        || tag.visual_description != new_vis
                        || tag.caption_phrase != new_cap
                    {
                        tag.trigger_token = new_tok;
                        tag.visual_description = new_vis;
                        tag.caption_phrase = new_cap;
                    }
                }
            }
            item.tuning.character_dataset.sanitize();
            return Ok(());
        }
        if item.kind == crate::project::WorkItemKind::Story {
            item.tuning.story.prose = self.story_prose.text.clone();
            item.tuning.story.hero_portrait_prompt = self.story_hero_prompt.text.clone();
            item.tuning.story.sanitize();
            return Ok(());
        }
        // Only apply fields that are actually edited via TextEdit in Simple Tuning.
        // Model selection lives in the work item tree (locked here), and slider/radio/pill
        // fields mutate `item.tuning` directly via `mutate_work_item_autosave`.
        let caps = item.adapter.capabilities(&item.model_id);

        let out = self.output_path.text.trim();
        if out.is_empty() {
            return Err("Output path cannot be empty".to_owned());
        }
        item.output_path = out.to_owned();

        if caps.uses_seed_steps_size {
            item.tuning.seed = self
                .seed
                .text
                .trim()
                .parse::<u64>()
                .map_err(|_| "Seed must be a non-negative integer".to_owned())?;
            item.tuning.width = self
                .width
                .text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Width must be a positive integer".to_owned())?
                .max(16);
            item.tuning.height = self
                .height
                .text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Height must be a positive integer".to_owned())?
                .max(16);
        } else if matches!(
            item.kind,
            crate::project::WorkItemKind::AudioGenerate | crate::project::WorkItemKind::LoraTrain
        ) {
            item.tuning.seed = self
                .seed
                .text
                .trim()
                .parse::<u64>()
                .map_err(|_| "Seed must be a non-negative integer".to_owned())?;
        }

        if caps.uses_num_images {
            item.tuning.num_images_per_prompt = self
                .num_images
                .text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Num images must be a positive integer".to_owned())?
                .clamp(1, 16);
        }
        if caps.uses_lora_weights && !self.lora_triggers.is_empty() {
            let mut list = item.tuning.effective_loras();
            let mut changed = false;
            for (idx, edit) in self.lora_triggers.iter().enumerate() {
                if let Some(slot) = list.get_mut(idx) {
                    let trimmed = edit.text.trim();
                    let next = (!trimmed.is_empty()).then(|| trimmed.to_owned());
                    if slot.trigger_word != next {
                        slot.trigger_word = next;
                        changed = true;
                    }
                }
            }
            if changed {
                item.tuning.loras = list;
                item.tuning.lora_weights = None;
            }
        }
        if caps.uses_post_process {
            let repo_trimmed = self.pp_custom_model_repo.text.trim();
            item.tuning.post_process.upscale.custom_model_repo =
                (!repo_trimmed.is_empty()).then(|| repo_trimmed.to_owned());
            let lut_trimmed = self.pp_lut_path.text.trim();
            item.tuning.post_process.polish.lut_path =
                (!lut_trimmed.is_empty()).then(|| lut_trimmed.to_owned());
            item.tuning.post_process.sanitize();
            item.tuning.post_process.sync_preset_match();
        }
        if caps.uses_lora_train {
            item.tuning.lora_train.trigger_word = self.lora_trigger_word.text.trim().to_owned();
            item.tuning.lora_train.class_token = self.lora_class_token.text.trim().to_owned();
            item.tuning.lora_train.default_caption =
                self.lora_default_caption.text.trim().to_owned();
            item.tuning.lora_train.sample_prompt = self.lora_sample_prompt.text.trim().to_owned();
            item.tuning.lora_train.sanitize();
            item.tuning.steps = item.tuning.lora_train.steps;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct SimpleAudioTuningEdits {
    pub(crate) seed: TextEdit,
}

impl SimpleAudioTuningEdits {
    pub(crate) fn from_audio(audio: &crate::project::VideoAudioConfig) -> Self {
        Self {
            seed: TextEdit::new(audio.tuning.seed.to_string()),
        }
    }

    pub(crate) fn apply_to(
        &self,
        audio: &mut crate::project::VideoAudioConfig,
    ) -> Result<(), String> {
        audio.tuning.seed = self
            .seed
            .text
            .trim()
            .parse::<u64>()
            .map_err(|_| "Audio seed must be a non-negative integer".to_owned())?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ContextMenuTarget {
    WorkItem {
        work_item_id: String,
    },
    Output {
        rel_path: String,
        output_record_id: Option<String>,
        source: RenameOutputSource,
    },
    ReferenceInput {
        work_item_id: String,
        input_idx: usize,
        rel_path: Option<String>,
        is_audio: bool,
    },
    PreviewArea,
    Asset {
        rel_path: String,
        from_preview: bool,
    },
    Folder {
        section: crate::project::TreeSectionKind,
        folder_id: String,
    },
    SectionHeader {
        section: crate::project::TreeSectionKind,
    },
    HfModel {
        repo_id: String,
        cached_model: Option<Box<CachedModel>>,
    },
    ErrorReport {
        work_item_id: String,
    },
    MultiSelection {
        section: crate::project::TreeSectionKind,
        keys: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RepoManifestState {
    Loading,
    Ready(RepoManifest),
    Error(String),
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteHfVariantConfirmState {
    pub(crate) model: CachedModel,
    pub(crate) variant_label: String,
    pub(crate) files: Vec<String>,
    pub(crate) size_bytes: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteProjectConfirmState {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteWorkItemConfirmState {
    pub(crate) work_item_id: String,
    pub(crate) work_item_name: String,
    pub(crate) dependent_ids: Vec<String>,
    pub(crate) dependent_names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RenameOutputSource {
    WorkItemRow(String),
    OutputsList,
    PreviewBar,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteOutputConfirmState {
    pub(crate) rel_path: String,
    pub(crate) output_record_id: Option<String>,
    pub(crate) dont_ask_again: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteAssetConfirmState {
    pub(crate) rel_path: String,
    pub(crate) dont_ask_again: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteFolderConfirmState {
    pub(crate) section: crate::project::TreeSectionKind,
    pub(crate) folder_id: String,
    pub(crate) folder_name: String,
    pub(crate) descendant_item_count: usize,
    pub(crate) descendant_folder_count: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteUnlinkedOutputsConfirmState {
    pub(crate) scope_label: String,
    pub(crate) targets: Vec<(String, Option<String>)>,
    pub(crate) display_names: Vec<String>,
    pub(crate) total_bytes: u64,
    pub(crate) linked_kept_count: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteMultiConfirmState {
    pub(crate) section: crate::project::TreeSectionKind,
    pub(crate) keys: Vec<String>,
    pub(crate) display_names: Vec<String>,
}

/// Identifies the currently active inline rename input across Work Items, Outputs, Assets, and Folders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ActiveRenameTarget {
    WorkItem(String),
    Output {
        output_record_id: Option<String>,
        rel_path: String,
        source: RenameOutputSource,
    },
    Asset {
        rel_path: String,
        from_preview: bool,
    },
    Folder {
        section: crate::project::TreeSectionKind,
        folder_id: String,
    },
}

/// Relative drop slot within a hovered row or folder during in-app drag-and-drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DropPosition {
    Before,
    Into,
    After,
}

/// Typed drag-hover target for rendering zero-jitter insertion lines & folder/work-item drop highlights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DragHoverTarget {
    WorkItem(String),
    WorkItemRefs(String),
    WorkItemAudioRefs(String),
    AssetsSectionRoot,
    OutputsSectionRoot,
    AssetRow {
        rel_path: String,
        pos: DropPosition,
    },
    AssetFolder {
        folder_id: String,
        pos: DropPosition,
    },
    OutputRow {
        key: String,
        pos: DropPosition,
    },
    OutputFolder {
        folder_id: String,
        pos: DropPosition,
    },
    CharacterShot {
        work_item_id: String,
        shot_id: String,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct RewriteCharacterShotsConfirmState {
    pub(crate) work_item_id: String,
    pub(crate) character_name: String,
    pub(crate) theme: String,
    pub(crate) target_count: usize,
    pub(crate) plan_summary: String,
    pub(crate) existing_stage2_candidates: usize,
    pub(crate) clear_stage2_candidates: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttachCharacterShotTab {
    Outputs,
    Assets,
}

#[derive(Clone, Debug)]
pub(crate) struct AttachCharacterShotModalState {
    pub(crate) work_item_id: String,
    pub(crate) shot_id: String,
    pub(crate) shot_label: String,
    pub(crate) tab: AttachCharacterShotTab,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ExpandedShotEdits {
    pub(crate) work_item_id: String,
    pub(crate) shot_id: String,
    pub(crate) label: TextEdit,
    pub(crate) prompt_body: TextEdit,
    pub(crate) outfit_hint: TextEdit,
    pub(crate) caption_template: TextEdit,
}

#[derive(Clone, Debug)]
pub(crate) struct ModelChangeConfirmState {
    pub(crate) work_item_id: String,
    pub(crate) work_item_name: String,
    pub(crate) is_audio: bool,
    pub(crate) from_model_id: String,
    pub(crate) to_model_id: String,
    pub(crate) detected_adapter: Option<crate::project::ModelAdapter>,
    pub(crate) dont_ask_again: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct RestoreOutputModalState {
    pub(crate) record_id: String,
    pub(crate) output_name: String,
    pub(crate) make_default: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct GenerateVariationsModalState {
    pub(crate) work_item_id: String,
    pub(crate) work_item_name: String,
    pub(crate) num_images_per_prompt: u32,
    pub(crate) audio_enabled: bool,
    pub(crate) output_uses_uuid: bool,
    pub(crate) error: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct ActiveRemoteJob {
    pub(crate) runner_id: String,
    /// Server-assigned job ID (e.g. `remote-0001`), populated via `RemoteJobAssigned` once
    /// `POST /api/v1/jobs` succeeds (or immediately when re-attaching from `.ligma-remote-job.json`).
    pub(crate) server_job_id: Option<String>,
    /// Project directory this remote job belongs to (for project-switch dedup, state restore, and GC).
    pub(crate) project_root: PathBuf,
    /// Target LAN server `(host, port, auth_token)` this job was submitted to, so cancellations
    /// still reach the right server even after switching to another project.
    pub(crate) server_conn: Option<(String, u16, Option<String>)>,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) step_ids: BTreeSet<String>,
    pub(crate) completed_step_ids: BTreeSet<String>,
    /// Frozen planned steps sent to the server (protects `.provenance/` inputs from GC until done).
    pub(crate) steps: Vec<crate::queue::PlannedStep>,
    /// Per-base-work-item variation trackers when this remote job contains seed variations.
    pub(crate) variation_runs: BTreeMap<String, ActiveVariationRun>,
    /// Root-level `outputs_tree` folder ID frozen when this remote batch launched.
    pub(crate) target_output_folder_id: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WorkItemBadgeTone {
    Active,
    Muted,
    Success,
    Warning,
    Danger,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WorkItemLiveBadge {
    pub(crate) label: String,
    pub(crate) tooltip: String,
    pub(crate) tone: WorkItemBadgeTone,
    pub(crate) report_key: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct ActiveVariationRun {
    pub(crate) base_work_item_id: String,
    pub(crate) base_work_item_name: String,
    pub(crate) total: usize,
    pub(crate) completed: usize,
    pub(crate) failed: usize,
    /// Maps ephemeral variation step IDs (e.g. `<base>::var-1`) to 1-based variation index.
    pub(crate) step_indices: BTreeMap<String, usize>,
    pub(crate) completed_step_ids: BTreeSet<String>,
    pub(crate) current_variation: Option<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct ContextMenuState {
    pub(crate) target: ContextMenuTarget,
    pub(crate) x: f32,
    pub(crate) y: f32,
}

/// Typed in-app drag payload for dragging previews, outputs, assets, folders, and work items
/// onto any work item, input list, or sibling reorder/folder drop target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LigmaDragItem {
    Output {
        output_id: Option<String>,
        rel_path: String,
    },
    Asset {
        rel_path: String,
    },
    WorkItem {
        work_item_id: String,
    },
    Folder {
        section: crate::project::TreeSectionKind,
        folder_id: String,
    },
    MultiAssets {
        rel_paths: Vec<String>,
    },
    MultiOutputs {
        /// `(output_record_id, rel_path)` pairs in visual tree order.
        items: Vec<(Option<String>, String)>,
    },
}

pub(crate) const PREVIEW_LRU_CAP: usize = 24;

#[derive(Clone)]
pub(crate) struct PreviewCacheEntry {
    pub(crate) abs_path: PathBuf,
    pub(crate) bytes_len: u64,
    pub(crate) mtime_nanos: u128,
    pub(crate) image: Image,
}

type SearchReply = Result<(String, Vec<HubModelResult>), String>;

pub(crate) struct State {
    pub(crate) active_project: Option<ProjectHandle>,
    pub(crate) status_text: String,
    pub(crate) active_menu: Option<MenuTab>,
    pub(crate) window_size: (f32, f32),
    pub(crate) drawer_width: f32,
    pub(crate) workspace_split_frac: f32,
    pub(crate) main_split_w: f32,
    pub(crate) workspace_editor_split_frac: f32,
    pub(crate) workspace_panel_h: f32,
    pub(crate) preview_queue_split_frac: f32,
    pub(crate) right_panel_h: f32,
    pub(crate) work_items_collapsed: bool,
    pub(crate) assets_collapsed: bool,
    pub(crate) outputs_collapsed: bool,
    pub(crate) report_text_edit: TextEdit,
    pub(crate) hf_size_col_w: f32,
    pub(crate) config: AppConfig,
    pub(crate) config_path: PathBuf,
    pub(crate) settings_edit_mode: ConfigEditMode,
    pub(crate) settings_json_edit: TextEdit,
    pub(crate) settings_json_error: Option<String>,
    pub(crate) settings_hf_cache_edit: TextEdit,
    pub(crate) settings_autosave_interval_edit: TextEdit,
    pub(crate) new_project_modal_open: bool,
    pub(crate) new_project_error: Option<String>,
    pub(crate) clear_outputs_modal_open: bool,
    pub(crate) notice_modal: Option<(String, String)>,
    pub(crate) delete_work_item_confirm: Option<DeleteWorkItemConfirmState>,
    pub(crate) delete_asset_confirm: Option<DeleteAssetConfirmState>,
    pub(crate) delete_output_confirm: Option<DeleteOutputConfirmState>,
    pub(crate) delete_folder_confirm: Option<DeleteFolderConfirmState>,
    pub(crate) delete_multi_confirm: Option<DeleteMultiConfirmState>,
    pub(crate) delete_unlinked_outputs_confirm: Option<DeleteUnlinkedOutputsConfirmState>,
    pub(crate) rewrite_character_shots_confirm: Option<RewriteCharacterShotsConfirmState>,
    pub(crate) attach_character_shot_modal: Option<AttachCharacterShotModalState>,
    pub(crate) attach_shot_search: TextEdit,
    pub(crate) delete_project_confirm: Option<DeleteProjectConfirmState>,
    pub(crate) model_change_confirm: Option<ModelChangeConfirmState>,
    pub(crate) restore_output_modal: Option<RestoreOutputModalState>,
    pub(crate) variations_modal: Option<GenerateVariationsModalState>,
    pub(crate) variations_count_edit: TextEdit,
    pub(crate) project_new_name: TextEdit,
    pub(crate) project_new_dir: TextEdit,
    pub(crate) project_open_path: TextEdit,
    pub(crate) project_files: ProjectFilesSnapshot,
    pub(crate) project_dirty: bool,
    pub(crate) autosave_gen: u64,
    pub(crate) autosave_in_flight: bool,
    pub(crate) autosave_timer_active: bool,
    pub(crate) autosave_deadline: Option<std::time::Instant>,
    pub(crate) prompt_file_loaded_text: String,
    pub(crate) tree_selection: TreeSelection,
    pub(crate) tree_nav_focus: Option<TreeNavNode>,
    /// Multi-selected Asset keys (`rel_path`) for bulk move/drag/delete.
    pub(crate) selected_assets: BTreeSet<String>,
    /// Multi-selected Output keys (`OutputRecord::id` or untracked `rel_path`) for bulk move/drag/delete.
    pub(crate) selected_outputs: BTreeSet<String>,
    pub(crate) asset_selection_anchor: Option<String>,
    pub(crate) output_selection_anchor: Option<String>,
    /// Inline "+ New Folder..." creation state inside the Queue Output Folder dropdown.
    pub(crate) queue_new_folder_creating: bool,
    pub(crate) queue_new_folder_edit: TextEdit,
    pub(crate) queue_new_folder_error: Option<String>,
    pub(crate) expanded_items: ExpandedWorkItems,
    pub(crate) expanded_prompt_sections: BTreeSet<String>,
    pub(crate) expanded_audio_sections: BTreeSet<String>,
    pub(crate) expanded_audio_prompt_sections: BTreeSet<String>,
    pub(crate) expanded_post_process_sections: BTreeSet<String>,
    pub(crate) editor_config_mode: ConfigEditMode,
    pub(crate) open_dropdown: Option<String>,
    pub(crate) editor_text: TextEdit,
    /// Last serialized editor snapshot so background events never overwrite uncommitted JSON edits.
    pub(crate) last_synced_editor_text: String,
    pub(crate) editor_error: Option<String>,
    pub(crate) simple_sys: SimpleSystemEdits,
    pub(crate) simple_tuning: SimpleTuningEdits,
    pub(crate) simple_audio_tuning: SimpleAudioTuningEdits,
    pub(crate) active_rename: Option<ActiveRenameTarget>,
    pub(crate) rename_edit: TextEdit,
    pub(crate) drag_hover_target: Option<DragHoverTarget>,
    pub(crate) context_menu: Option<ContextMenuState>,
    pub(crate) work_item_states: BTreeMap<String, WorkItemRunState>,
    pub(crate) work_item_reports: BTreeMap<String, ExecutionReport>,
    pub(crate) hardware: Option<HardwareProfile>,
    pub(crate) system_usage: SystemUsageSnapshot,
    pub(crate) deps: DependencyReport,
    pub(crate) dep_checking: bool,
    pub(crate) dep_installing: bool,
    pub(crate) dep_install_cancel: Option<Arc<AtomicBool>>,
    pub(crate) dep_install_status: String,
    pub(crate) dep_install_logs: Vec<String>,
    pub(crate) preflight_modal: Option<PreflightPromptState>,
    pub(crate) kb_article_id: String,
    pub(crate) kb_search: TextEdit,
    pub(crate) queue_running: bool,
    pub(crate) queue_cancel: Option<Arc<AtomicBool>>,
    pub(crate) active_variation_runs: BTreeMap<String, ActiveVariationRun>,
    /// Maps active execution step IDs (`QueuedWorkItem::id`) expanded from a `CharacterDataset`
    /// item -> `ActiveCharacterShot` so completed outputs attach back automatically.
    pub(crate) active_character_shot_map: BTreeMap<String, ActiveCharacterShot>,
    /// `(project_root, work_item_id)` keys for `CharacterDataset` items that received new
    /// candidates during an active queue run and should auto-run scoring when the batch finishes.
    pub(crate) pending_character_autoscore: BTreeSet<(PathBuf, String)>,
    /// `(project_root, work_item_id)` keys currently running background character scoring.
    pub(crate) active_character_scoring: BTreeSet<(PathBuf, String)>,
    /// Optional expanded shot ID in the Character Dataset Simple form for inline prompt editing.
    pub(crate) expanded_character_shot_id: Option<String>,
    /// Inline text edits for the currently expanded shot card in Character Studio.
    pub(crate) expanded_shot_edits: Option<ExpandedShotEdits>,
    /// Expanded secondary concept tag cards (`"{work_item_id}:{tag_id}"`) in Character Studio.
    pub(crate) expanded_concept_tags: BTreeSet<String>,
    /// Whether the collapsible Model Generation Tuning card is expanded in Character Studio.
    pub(crate) char_model_tuning_expanded: bool,
    /// Tracks which candidate `output_id` is currently focused/inspected per `(work_item_id, shot_id)`
    /// so toggling `Kept` -> `Skip` keeps the row pinned instead of jumping to the last candidate.
    pub(crate) inspected_character_candidates: BTreeMap<(String, String), String>,
    /// Maps active execution step IDs (`QueuedWorkItem::id` or `::dep::`) back to their
    /// original project `WorkItem::id` for output history attribution and tree status badges.
    pub(crate) active_queue_source_map: BTreeMap<String, String>,
    /// Frozen `QueuedWorkItem` snapshots currently executing in the active batch.
    pub(crate) active_queue_snapshots: BTreeMap<String, QueuedWorkItem>,
    /// Failed `QueuedWorkItem` snapshots preserved for `Retry Failed` until retried or cleared.
    pub(crate) failed_queue_snapshots: BTreeMap<String, QueuedWorkItem>,
    /// Maps completed `QueuedWorkItem::id` -> `OutputRecord::id` within the active project so
    /// downstream queued items running in a subsequent batch can reuse earlier outputs.
    pub(crate) completed_queue_outputs: BTreeMap<String, String>,
    /// Tracks active pipelined remote LAN job runners (each with its own cancel flag & step set).
    pub(crate) active_remote_jobs: Vec<ActiveRemoteJob>,
    pub(crate) remote_runner_seq: u64,
    /// Monotonic counter stamping completion order on client-side `remote_queue` items.
    pub(crate) queue_finish_seq: u64,
    /// Pending `QueuedWorkItem::id`s waiting for an in-flight LAN upstream step to finish &
    /// download before auto-streaming to the remote server (Option 1).
    pub(crate) deferred_lan_queue_ids: BTreeSet<String>,
    pub(crate) on_demand_gpu_task: Option<String>,
    pub(crate) on_demand_gpu_cancel: Option<Arc<AtomicBool>>,
    pub(crate) active_local_job_id: Option<String>,
    /// Project directory the active local coordinator job belongs to (for project-switch restore & GC).
    pub(crate) active_local_project_root: Option<PathBuf>,
    /// Frozen planned steps for the active local job (protects `.provenance/` inputs from GC).
    pub(crate) active_local_steps: Vec<crate::queue::PlannedStep>,
    /// Root-level `outputs_tree` folder ID frozen when the active local job launched.
    pub(crate) active_local_output_folder_id: Option<String>,
    pub(crate) node_snapshot: Arc<RwLock<LocalNodeSnapshot>>,
    pub(crate) job_coordinator: Arc<JobCoordinator>,
    pub(crate) coordinator_queue: Vec<QueuedJobSummary>,
    pub(crate) remote_queue: Vec<QueuedJobSummary>,
    pub(crate) lan_server: Option<LanServerHandle>,
    pub(crate) lan_server_error: Option<String>,
    pub(crate) lan_setup: LanSetupReport,
    pub(crate) lan_initializing: bool,
    pub(crate) settings_server_port_edit: TextEdit,
    pub(crate) settings_server_name_edit: TextEdit,
    pub(crate) client_manual_addr_edit: TextEdit,
    pub(crate) client_manual_token_edit: TextEdit,
    pub(crate) lan_scanning: bool,
    pub(crate) discovered_servers: Vec<DiscoveredServer>,
    pub(crate) remote_server_states: BTreeMap<String, RemoteServerState>,
    pub(crate) remote_monitor_targets: Arc<RwLock<RemoteMonitorTargets>>,
    pub(crate) remote_monitor: RemoteMonitorHandle,
    pub(crate) image_cache: Option<ImageCache>,
    pub(crate) preview_image_lru: VecDeque<PreviewCacheEntry>,
    pub(crate) preview: PreviewContent,
    pub(crate) pending_preview_path: Option<String>,
    pub(crate) preview_zoom: f32,
    pub(crate) preview_pan: (f32, f32),
    pub(crate) preview_pan_start: (f32, f32),
    pub(crate) preview_viewport_size: (f32, f32),
    pub(crate) media_player_path: Option<String>,
    pub(crate) media_player: Option<Player>,
    pub(crate) media_player_last_mtime: u128,
    pub(crate) media_player_retry_count: u8,
    pub(crate) media_player_retry_at: Option<std::time::Instant>,
    pub(crate) media_last_non_zero_vol_pct: u8,
    pub(crate) media_scrubbing_frac: Option<f32>,
    pub(crate) media_scrub_w: f32,
    pub(crate) media_poll_accum_s: f64,
    pub(crate) hf_auth: HfAuthState,
    pub(crate) hf_oauth_cancel: Option<Arc<AtomicBool>>,
    pub(crate) hf_show_token_fallback: bool,
    pub(crate) hf_token_input: SecretInput,
    pub(crate) hf_cached_models: Vec<CachedModel>,
    pub(crate) hf_cache_loaded: bool,
    pub(crate) hf_cache_scanning: bool,
    pub(crate) hf_confirm_delete: Option<CachedModel>,
    pub(crate) hf_confirm_delete_variant: Option<DeleteHfVariantConfirmState>,
    pub(crate) hf_search_input: TextEdit,
    pub(crate) hf_search_filter: Option<ModelCategory>,
    pub(crate) hf_search_supported_only: bool,
    pub(crate) hf_search_results: Vec<HubModelResult>,
    pub(crate) hf_search_error: Option<String>,
    pub(crate) hf_search_latest: Option<Latest<SearchReply>>,
    pub(crate) hf_lora_search_input: TextEdit,
    pub(crate) hf_lora_search_adapter: Option<crate::project::ModelAdapter>,
    pub(crate) hf_lora_search_supported_only: bool,
    pub(crate) hf_lora_search_results: Vec<HubModelResult>,
    pub(crate) hf_lora_search_error: Option<String>,
    pub(crate) hf_lora_search_latest: Option<Latest<SearchReply>>,
    /// When true, the Hugging Face drawer displays the dedicated LoRAs view instead of Models.
    pub(crate) hf_loras_tab: bool,
    pub(crate) hf_suggested_filter: SuggestedTierFilter,
    pub(crate) hf_manifests: BTreeMap<String, RepoManifestState>,
    pub(crate) hf_expanded_repo: Option<String>,
    pub(crate) hf_inspected_cached_repo: Option<String>,
    pub(crate) hf_variant_bucket_filter: Option<QuantBucket>,
    pub(crate) hf_include_mmproj: bool,
    pub(crate) hf_selected_mmproj_idx: usize,
    pub(crate) hf_expanded_cached_repos: BTreeSet<String>,
    pub(crate) hf_last_download_selection: BTreeMap<String, DownloadSelection>,
    pub(crate) hf_download: DownloadState,
    pub(crate) tour_open: bool,
    pub(crate) tour_step: usize,
    pub(crate) waker: Option<Waker>,
    pub(crate) event_tx: Sender<AppEvent>,
    pub(crate) event_rx: Receiver<AppEvent>,
}

impl Default for State {
    fn default() -> Self {
        let (event_tx, event_rx) = mpsc::channel();
        let config = AppConfig::default();
        let settings_json = serde_json::to_string_pretty(&config).unwrap_or_default();
        let autosave_str = config.autosave_interval_secs.to_string();
        let server_port_str = config.server.port.to_string();
        let default_snap = LocalNodeSnapshot::default();
        let server_name_str = if config.server.server_name.is_empty() {
            default_snap.hostname.clone()
        } else {
            config.server.server_name.clone()
        };
        let node_snapshot = Arc::new(RwLock::new(default_snap));
        let job_coordinator = JobCoordinator::new(Arc::clone(&node_snapshot));
        Self {
            active_project: None,
            status_text: "Ready".to_owned(),
            active_menu: None,
            window_size: (1120.0, 720.0),
            drawer_width: DEFAULT_DRAWER_W,
            workspace_split_frac: 0.5,
            main_split_w: 800.0,
            workspace_editor_split_frac: 0.52,
            workspace_panel_h: 620.0,
            preview_queue_split_frac: 0.72,
            right_panel_h: 620.0,
            work_items_collapsed: false,
            assets_collapsed: false,
            outputs_collapsed: false,
            report_text_edit: TextEdit::default(),
            hf_size_col_w: DEFAULT_SIZE_COL_W,
            config,
            config_path: config::default_config_path(),
            settings_edit_mode: ConfigEditMode::Simple,
            settings_json_edit: TextEdit::new(&settings_json),
            settings_json_error: None,
            settings_hf_cache_edit: TextEdit::default(),
            settings_autosave_interval_edit: TextEdit::new(&autosave_str),
            new_project_modal_open: false,
            new_project_error: None,
            clear_outputs_modal_open: false,
            notice_modal: None,
            delete_work_item_confirm: None,
            delete_asset_confirm: None,
            delete_output_confirm: None,
            delete_folder_confirm: None,
            delete_multi_confirm: None,
            delete_unlinked_outputs_confirm: None,
            rewrite_character_shots_confirm: None,
            attach_character_shot_modal: None,
            attach_shot_search: TextEdit::default(),
            delete_project_confirm: None,
            model_change_confirm: None,
            restore_output_modal: None,
            variations_modal: None,
            variations_count_edit: TextEdit::new("4"),
            project_new_name: TextEdit::default(),
            project_new_dir: TextEdit::default(),
            project_open_path: TextEdit::default(),
            project_files: ProjectFilesSnapshot::default(),
            project_dirty: false,
            autosave_gen: 0,
            autosave_in_flight: false,
            autosave_timer_active: false,
            autosave_deadline: None,
            prompt_file_loaded_text: String::new(),
            tree_selection: TreeSelection::None,
            tree_nav_focus: None,
            selected_assets: BTreeSet::new(),
            selected_outputs: BTreeSet::new(),
            asset_selection_anchor: None,
            output_selection_anchor: None,
            queue_new_folder_creating: false,
            queue_new_folder_edit: TextEdit::default(),
            queue_new_folder_error: None,
            expanded_items: ExpandedWorkItems::new(),
            expanded_prompt_sections: BTreeSet::new(),
            expanded_audio_sections: BTreeSet::new(),
            expanded_audio_prompt_sections: BTreeSet::new(),
            expanded_post_process_sections: BTreeSet::from([
                "stitch".to_owned(),
                "upscale".to_owned(),
                "vfi".to_owned(),
                "encoding".to_owned(),
            ]),
            editor_config_mode: ConfigEditMode::Simple,
            open_dropdown: None,
            editor_text: TextEdit::default(),
            last_synced_editor_text: String::new(),
            editor_error: None,
            simple_sys: SimpleSystemEdits::from_system(&SystemConfig::default()),
            simple_tuning: SimpleTuningEdits::default(),
            simple_audio_tuning: SimpleAudioTuningEdits::default(),
            active_rename: None,
            rename_edit: TextEdit::default(),
            drag_hover_target: None,
            context_menu: None,
            work_item_states: BTreeMap::new(),
            work_item_reports: BTreeMap::new(),
            hardware: None,
            system_usage: SystemUsageSnapshot::default(),
            deps: DependencyReport::default(),
            dep_checking: false,
            dep_installing: false,
            dep_install_cancel: None,
            dep_install_status: String::new(),
            dep_install_logs: Vec::new(),
            preflight_modal: None,
            kb_article_id: "overview".to_owned(),
            kb_search: TextEdit::default(),
            queue_running: false,
            queue_cancel: None,
            active_variation_runs: BTreeMap::new(),
            active_character_shot_map: BTreeMap::new(),
            pending_character_autoscore: BTreeSet::new(),
            active_character_scoring: BTreeSet::new(),
            expanded_character_shot_id: None,
            expanded_shot_edits: None,
            expanded_concept_tags: BTreeSet::new(),
            char_model_tuning_expanded: false,
            inspected_character_candidates: BTreeMap::new(),
            active_queue_source_map: BTreeMap::new(),
            active_queue_snapshots: BTreeMap::new(),
            failed_queue_snapshots: BTreeMap::new(),
            completed_queue_outputs: BTreeMap::new(),
            active_remote_jobs: Vec::new(),
            remote_runner_seq: 0,
            queue_finish_seq: 0,
            deferred_lan_queue_ids: BTreeSet::new(),
            on_demand_gpu_task: None,
            on_demand_gpu_cancel: None,
            active_local_job_id: None,
            active_local_project_root: None,
            active_local_steps: Vec::new(),
            active_local_output_folder_id: None,
            node_snapshot,
            job_coordinator,
            coordinator_queue: Vec::new(),
            remote_queue: Vec::new(),
            lan_server: None,
            lan_server_error: None,
            lan_setup: LanSetupReport::default(),
            lan_initializing: false,
            settings_server_port_edit: TextEdit::new(&server_port_str),
            settings_server_name_edit: TextEdit::new(&server_name_str),
            client_manual_addr_edit: TextEdit::default(),
            client_manual_token_edit: TextEdit::default(),
            lan_scanning: false,
            discovered_servers: Vec::new(),
            remote_server_states: BTreeMap::new(),
            remote_monitor_targets: Arc::new(RwLock::new(RemoteMonitorTargets {
                remembered_servers: Vec::new(),
                selected_server_id: None,
                discovery_port: config::DEFAULT_DISCOVERY_PORT,
            })),
            remote_monitor: RemoteMonitorHandle {
                signal: Arc::new((Mutex::new(0), Condvar::new())),
                stop: Arc::new(AtomicBool::new(false)),
            },
            image_cache: None,
            preview_image_lru: VecDeque::new(),
            preview: PreviewContent::Empty,
            pending_preview_path: None,
            preview_zoom: 1.0,
            preview_pan: (0.0, 0.0),
            preview_pan_start: (0.0, 0.0),
            preview_viewport_size: (480.0, 360.0),
            media_player_path: None,
            media_player: None,
            media_player_last_mtime: 0,
            media_player_retry_count: 0,
            media_player_retry_at: None,
            media_last_non_zero_vol_pct: 100,
            media_scrubbing_frac: None,
            media_scrub_w: 180.0,
            media_poll_accum_s: 0.0,
            hf_auth: HfAuthState::SignedOut,
            hf_oauth_cancel: None,
            hf_show_token_fallback: false,
            hf_token_input: SecretInput::empty().single_line(),
            hf_cached_models: Vec::new(),
            hf_cache_loaded: false,
            hf_cache_scanning: false,
            hf_confirm_delete: None,
            hf_confirm_delete_variant: None,
            hf_search_input: TextEdit::default(),
            hf_search_filter: None,
            hf_search_supported_only: true,
            hf_search_results: Vec::new(),
            hf_search_error: None,
            hf_search_latest: None,
            hf_lora_search_input: TextEdit::default(),
            hf_lora_search_adapter: None,
            hf_lora_search_supported_only: true,
            hf_lora_search_results: Vec::new(),
            hf_lora_search_error: None,
            hf_lora_search_latest: None,
            hf_loras_tab: false,
            hf_suggested_filter: SuggestedTierFilter::None,
            hf_manifests: BTreeMap::new(),
            hf_expanded_repo: None,
            hf_inspected_cached_repo: None,
            hf_variant_bucket_filter: None,
            hf_include_mmproj: true,
            hf_selected_mmproj_idx: 0,
            hf_expanded_cached_repos: BTreeSet::new(),
            hf_last_download_selection: BTreeMap::new(),
            hf_download: DownloadState::Idle,
            tour_open: false,
            tour_step: 0,
            waker: None,
            event_tx,
            event_rx,
        }
    }
}

impl State {
    /// Returns `true` when any modal dialog or onboarding tour blocks underlying input.
    /// Single source of truth matching the top-down overlay stack in `src/ui/mod.rs`.
    pub(crate) fn has_blocking_modal(&self) -> bool {
        self.notice_modal.is_some()
            || self.delete_project_confirm.is_some()
            || self.delete_work_item_confirm.is_some()
            || self.delete_output_confirm.is_some()
            || self.delete_asset_confirm.is_some()
            || self.delete_folder_confirm.is_some()
            || self.delete_multi_confirm.is_some()
            || self.delete_unlinked_outputs_confirm.is_some()
            || self.rewrite_character_shots_confirm.is_some()
            || self.attach_character_shot_modal.is_some()
            || self.model_change_confirm.is_some()
            || self.restore_output_modal.is_some()
            || self.variations_modal.is_some()
            || self.new_project_modal_open
            || self.clear_outputs_modal_open
            || self.hf_confirm_delete.is_some()
            || self.hf_confirm_delete_variant.is_some()
            || self.preflight_modal.is_some()
            || self.tour_open
    }

    /// Dismisses the single topmost visible modal, popover, rename bar, drawer, or multi-selection
    /// in strict z-order matching `src/ui/mod.rs`. Returns `true` if something was dismissed.
    pub(crate) fn dismiss_topmost_overlay(&mut self) -> bool {
        if self.notice_modal.take().is_some()
            || self.delete_project_confirm.take().is_some()
            || self.delete_work_item_confirm.take().is_some()
            || self.delete_output_confirm.take().is_some()
            || self.delete_asset_confirm.take().is_some()
            || self.delete_folder_confirm.take().is_some()
            || self.delete_multi_confirm.take().is_some()
            || self.delete_unlinked_outputs_confirm.take().is_some()
            || self.rewrite_character_shots_confirm.take().is_some()
            || self.attach_character_shot_modal.take().is_some()
            || self.model_change_confirm.take().is_some()
            || self.restore_output_modal.take().is_some()
        {
            return true;
        }
        if self.variations_modal.is_some() {
            self.close_variations_modal();
            return true;
        }
        if self.new_project_modal_open {
            self.close_new_project_modal();
            return true;
        }
        if self.clear_outputs_modal_open {
            self.clear_outputs_modal_open = false;
            return true;
        }
        if self.hf_confirm_delete.take().is_some()
            || self.hf_confirm_delete_variant.take().is_some()
            || self.preflight_modal.take().is_some()
        {
            return true;
        }
        if self.tour_open {
            self.finish_welcome_tour();
            return true;
        }
        if self.context_menu.take().is_some() {
            return true;
        }
        if self.open_dropdown.take().is_some() {
            self.cancel_queue_new_folder();
            return true;
        }
        if self.is_renaming() {
            self.cancel_active_rename();
            return true;
        }
        if self.active_menu.take().is_some() {
            return true;
        }
        if !self.selected_assets.is_empty() || !self.selected_outputs.is_empty() {
            self.clear_multi_selection();
            return true;
        }
        false
    }
}
