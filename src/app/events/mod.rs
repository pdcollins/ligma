use rune::TextEdit;

use crate::config::RememberedServer;
use crate::deps::DepInstallEvent;
use crate::hf::auth::HfAuthState;
use crate::hf::hub::{DownloadEvent, DownloadState};
use crate::project::WorkInput;
use crate::workspace::{self, PreviewContent, TreeSelection};
use crate::{ActiveRenameTarget, AppEvent, MenuTab, PreviewMediaKind, RemoteServerState, State};

mod hf_network;
mod project;
mod studio;

impl State {
    pub(crate) fn apply_event(&mut self, event: AppEvent) -> bool {
        match event {
            // System, config, hardware, dependencies, Hugging Face & LAN networking
            e @ (AppEvent::ConfigLoaded(_)
            | AppEvent::ConfigSaved(_)
            | AppEvent::SystemUsageUpdated(_)
            | AppEvent::HardwareDetected(_)
            | AppEvent::DepsChecked(_)
            | AppEvent::DepInstall(_)
            | AppEvent::HfAuthUpdated(_)
            | AppEvent::HfSignedOut(_)
            | AppEvent::HfCacheScanned(_)
            | AppEvent::HfModelDeleted(_)
            | AppEvent::HfVariantDeleted { .. }
            | AppEvent::HfIncompleteCleaned { .. }
            | AppEvent::HfManifestFetched { .. }
            | AppEvent::HfDownload(_)
            | AppEvent::LanSetupChecked(_)
            | AppEvent::LanDiscoveryFinished(_)
            | AppEvent::RemoteServerProbed { .. }
            | AppEvent::QueueCoordinatorUpdated(_)
            | AppEvent::BundleExported(_)
            | AppEvent::BundleImported(_)) => self.apply_hf_network_event(e),

            // Project lifecycle, files, imports, outputs, queue & previews
            e @ (AppEvent::ProjectOpened(_)
            | AppEvent::ProjectCreated(_)
            | AppEvent::ProjectDeleted { .. }
            | AppEvent::ProjectSaved { .. }
            | AppEvent::AutosaveTick(_)
            | AppEvent::ProjectFilesScanned { .. }
            | AppEvent::PromptFileLoaded { .. }
            | AppEvent::PromptFileSaved { .. }
            | AppEvent::LutImported { .. }
            | AppEvent::AssetImported { .. }
            | AppEvent::FileExported(_)
            | AppEvent::WorkItemInputArchived { .. }
            | AppEvent::StatusMessage(_)
            | AppEvent::OutputsCleared { .. }
            | AppEvent::FileRevealed(_)
            | AppEvent::PreviewLoaded { .. }
            | AppEvent::QueueEvent { .. }
            | AppEvent::RemoteQueueEvent { .. }
            | AppEvent::BackgroundOutputRecorded { .. }) => self.apply_project_event(e),

            // On-demand LLM/VLM, Character Studio & Story Director
            e @ (AppEvent::OnDemandReferenceDescribed { .. }
            | AppEvent::OnDemandPromptExpanded { .. }
            | AppEvent::OnDemandAudioPromptExpanded { .. }
            | AppEvent::CharacterScoringFinished { .. }
            | AppEvent::CharacterHeroAnalyzed { .. }
            | AppEvent::CharacterTurnaroundSplitFinished { .. }
            | AppEvent::CharacterShotsTailored { .. }
            | AppEvent::CharacterShotFilesImported { .. }
            | AppEvent::CharacterFacesPolished { .. }
            | AppEvent::StoryCharacterSynthesized { .. }
            | AppEvent::StoryProseImported { .. }
            | AppEvent::ConceptTagReferenceImported { .. }) => self.apply_studio_event(e),
        }
    }
}
