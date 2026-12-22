use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::hf::auth::{self, HfAuthState, TokenSource};
use crate::hf::cache::{self, CachedModel};
use crate::hf::hub::{self, DownloadEvent, DownloadSelection, DownloadState};
use crate::hf::variants::{RepoManifest, RepoVariant};
use crate::{AppEvent, DeleteHfVariantConfirmState, RepoManifestState, State};

impl State {
    pub(crate) fn spawn_check_hf_auth(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        self.hf_auth = HfAuthState::Verifying;
        let _ = rune::task::spawn("hf-auth-check", move || {
            let store = rune::credentials::Credentials::system();
            let next = match auth::resolve_token(&store) {
                Some((token, source)) => match auth::verify_token(&token) {
                    Ok(username) => HfAuthState::SignedIn { username, source },
                    Err(err) => HfAuthState::Error(err.to_string()),
                },
                None => HfAuthState::SignedOut,
            };
            let _ = tx.send(AppEvent::HfAuthUpdated(next));
            waker();
        });
    }

    pub(crate) fn spawn_hf_oauth_login(&mut self) {
        if let Some(prev) = self.hf_oauth_cancel.take() {
            prev.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(client_id) = auth::resolve_oauth_client_id() else {
            self.hf_show_token_fallback = true;
            self.hf_auth = HfAuthState::Error(auth::HfAuthError::OAuthNotConfigured.to_string());
            self.status_text =
                "Hugging Face OAuth client_id not configured yet — use token fallback or set LIGMA_HF_OAUTH_CLIENT_ID"
                    .to_owned();
            return;
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.hf_oauth_cancel = Some(cancel.clone());
        self.hf_auth = HfAuthState::SigningIn;
        self.status_text = "Waiting for Hugging Face sign-in in your browser...".to_owned();

        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-oauth-login", move || {
            let next = match auth::run_oauth_pkce_flow(
                &client_id,
                &cancel,
                auth::open_url_in_system_browser,
            ) {
                Ok(session) => {
                    let store = rune::credentials::Credentials::system();
                    match auth::save_oauth_session(&store, &session) {
                        Ok(()) => HfAuthState::SignedIn {
                            username: session.username,
                            source: TokenSource::OAuth,
                        },
                        Err(err) => HfAuthState::Error(err.to_string()),
                    }
                }
                Err(auth::HfAuthError::Cancelled) => HfAuthState::SignedOut,
                Err(err) => HfAuthState::Error(err.to_string()),
            };
            let _ = tx.send(AppEvent::HfAuthUpdated(next));
            waker();
        });
    }

    pub(crate) fn cancel_hf_oauth_login(&mut self) {
        if let Some(cancel) = self.hf_oauth_cancel.take() {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if matches!(self.hf_auth, HfAuthState::SigningIn) {
            self.hf_auth = HfAuthState::SignedOut;
            self.status_text = "Cancelled Hugging Face sign-in".to_owned();
        }
    }

    pub(crate) fn submit_hf_login(&mut self) {
        let token = self.hf_token_input.expose_secret(|s| s.trim().to_owned());
        self.hf_token_input.clear_and_hide();
        if token.is_empty() {
            self.hf_auth = HfAuthState::Error("Enter a Hugging Face access token".to_owned());
            self.status_text = "Hugging Face: enter an access token".to_owned();
            return;
        }
        self.hf_auth = HfAuthState::Verifying;
        self.status_text = "Verifying Hugging Face token...".to_owned();
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-auth-login", move || {
            let next = match auth::verify_token(&token) {
                Ok(username) => {
                    let store = rune::credentials::Credentials::system();
                    match auth::save_token(&store, &token) {
                        Ok(()) => HfAuthState::SignedIn {
                            username,
                            source: TokenSource::Keychain,
                        },
                        Err(err) => HfAuthState::Error(err.to_string()),
                    }
                }
                Err(err) => HfAuthState::Error(err.to_string()),
            };
            let _ = tx.send(AppEvent::HfAuthUpdated(next));
            waker();
        });
    }

    pub(crate) fn spawn_hf_logout(&mut self) {
        self.hf_auth = HfAuthState::SignedOut;
        self.status_text = "Signing out of Hugging Face...".to_owned();
        let Some(waker) = self.waker.clone() else {
            self.status_text = "Signed out of Hugging Face".to_owned();
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-auth-logout", move || {
            let store = rune::credentials::Credentials::system();
            let res = auth::clear_token(&store).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfSignedOut(res));
            waker();
        });
    }

    pub(crate) fn spawn_scan_hf_cache(&mut self) {
        if self.hf_cache_scanning {
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        self.hf_cache_scanning = true;
        self.status_text = "Scanning Hugging Face cache...".to_owned();
        let hub_dir = cache::resolve_hf_hub_dir(self.config.hf_cache_dir.as_deref());
        let overrides = self.config.model_categories.clone();
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-cache-scan", move || {
            let res = cache::scan_hf_cache(&hub_dir, &overrides).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfCacheScanned(res));
            waker();
        });
    }

    pub(crate) fn sync_hf_search(&mut self) -> bool {
        if rune::is_headless() {
            return false;
        }
        let Some(latest) = &self.hf_search_latest else {
            return false;
        };
        let query = self.hf_search_input.text.trim().to_owned();
        if query.len() < 2 {
            let had_results = !self.hf_search_results.is_empty() || self.hf_search_error.is_some();
            latest.cancel();
            self.hf_search_results.clear();
            self.hf_search_error = None;
            return had_results;
        }
        latest.request_if_changed(&query, |q: String| {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            hub::search_models(&q, token.as_deref(), 40)
                .map(|res| (q, res))
                .map_err(|e| e.to_string())
        });
        false
    }

    pub(crate) fn sync_hf_lora_search(&mut self) -> bool {
        if rune::is_headless() {
            return false;
        }
        let Some(latest) = &self.hf_lora_search_latest else {
            return false;
        };
        let query = self.hf_lora_search_input.text.trim().to_owned();
        if query.len() < 2 {
            let had_results =
                !self.hf_lora_search_results.is_empty() || self.hf_lora_search_error.is_some();
            latest.cancel();
            self.hf_lora_search_results.clear();
            self.hf_lora_search_error = None;
            return had_results;
        }
        latest.request_if_changed(&query, |q: String| {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            hub::search_loras(&q, token.as_deref(), 40)
                .map(|res| (q, res))
                .map_err(|e| e.to_string())
        });
        false
    }

    pub(crate) fn open_hf_lora_browser_for_model(
        &mut self,
        adapter: crate::project::ModelAdapter,
        model_id: &str,
    ) {
        let hint = crate::models::lora_search_hint_for_model(adapter, model_id);
        self.active_menu = Some(crate::MenuTab::HuggingFace);
        self.hf_loras_tab = true;
        self.hf_lora_search_adapter = Some(adapter);
        self.hf_lora_search_input = rune::TextEdit::new(&hint);
        self.status_text = format!("Searching Hugging Face LoRAs for {hint}...");
        self.sync_hf_lora_search();
    }

    pub(crate) fn spawn_delete_hf_model(&mut self, model: CachedModel) {
        let repo_id = model.repo_id.clone();
        if matches!(&self.hf_download, DownloadState::Downloading { repo_id: r, .. } if r == &repo_id)
        {
            self.hf_confirm_delete = None;
            self.status_text = format!("Cannot delete {repo_id} while it is downloading");
            return;
        }
        self.hf_confirm_delete = None;
        self.status_text = format!("Deleting cached model {repo_id}...");
        let Some(waker) = self.waker.clone() else {
            self.hf_cached_models.retain(|m| m.repo_id != repo_id);
            self.status_text = format!("Deleted cached model: {repo_id}");
            return;
        };
        let hub_dir = cache::resolve_hf_hub_dir(self.config.hf_cache_dir.as_deref());
        let model_path = model.path;
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-cache-delete", move || {
            let res = cache::delete_cached_model(&hub_dir, &model_path)
                .map(|()| repo_id)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfModelDeleted(res));
            waker();
        });
    }

    pub(crate) fn spawn_delete_hf_variant(&mut self, req: DeleteHfVariantConfirmState) {
        let repo_id = req.model.repo_id.clone();
        if matches!(
            &self.hf_download,
            DownloadState::Downloading {
                repo_id: r,
                variant_label: dl_var,
                ..
            } if r == &repo_id && (dl_var.is_none() || dl_var.as_deref() == Some(req.variant_label.as_str()))
        ) {
            self.hf_confirm_delete_variant = None;
            self.status_text = format!(
                "Cannot delete {} from {repo_id} while it is downloading",
                req.variant_label
            );
            return;
        }
        self.hf_confirm_delete_variant = None;
        let variant_label = req.variant_label.clone();
        self.status_text = format!("Deleting {repo_id} · {variant_label}...");
        let Some(waker) = self.waker.clone() else {
            if let Some(m) = self
                .hf_cached_models
                .iter_mut()
                .find(|m| m.repo_id == repo_id)
            {
                m.gguf_variants.retain(|v| v.label != variant_label);
                m.gguf_files.retain(|f| !req.files.contains(f));
                m.cached_weight_files.retain(|f| !req.files.contains(f));
                if let Some(lora) = m.lora.as_mut() {
                    lora.weight_files.retain(|f| !req.files.contains(&f.path));
                }
                m.size_bytes = m.size_bytes.saturating_sub(req.size_bytes);
                let has_lora_weights = m.lora.as_ref().is_some_and(|l| !l.weight_files.is_empty());
                if m.gguf_variants.is_empty() && m.gguf_files.is_empty() && !has_lora_weights {
                    self.hf_cached_models.retain(|c| c.repo_id != repo_id);
                }
            }
            self.status_text = format!("Deleted cached variant: {repo_id} · {variant_label}");
            return;
        };
        let hub_dir = cache::resolve_hf_hub_dir(self.config.hf_cache_dir.as_deref());
        let model_path = req.model.path;
        let files = req.files;
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-variant-delete", move || {
            let res = cache::delete_cached_gguf_variant(&hub_dir, &model_path, &files)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfVariantDeleted {
                repo_id,
                variant_label,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn toggle_expand_hf_repo(&mut self, repo_id: String) {
        if self.hf_expanded_repo.as_deref() == Some(repo_id.as_str()) {
            self.hf_expanded_repo = None;
            return;
        }
        self.hf_expanded_repo = Some(repo_id.clone());
        self.hf_variant_bucket_filter = None;
        self.hf_include_mmproj = true;
        self.hf_selected_mmproj_idx = 0;
        self.ensure_hf_manifest_loaded(&repo_id, false);
    }

    pub(crate) fn inspect_cached_hf_repo_variants(&mut self, repo_id: String) {
        self.hf_inspected_cached_repo = Some(repo_id.clone());
        self.hf_expanded_repo = Some(repo_id.clone());
        self.hf_variant_bucket_filter = None;
        self.hf_include_mmproj = true;
        self.hf_selected_mmproj_idx = 0;
        self.ensure_hf_manifest_loaded(&repo_id, false);
    }

    pub(crate) fn ensure_hf_manifest_loaded(&mut self, repo_id: &str, force: bool) {
        if !force
            && matches!(
                self.hf_manifests.get(repo_id),
                Some(RepoManifestState::Loading | RepoManifestState::Ready(_))
            )
        {
            return;
        }
        self.hf_manifests
            .insert(repo_id.to_owned(), RepoManifestState::Loading);
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let repo = repo_id.to_owned();
        let _ = rune::task::spawn("hf-manifest-fetch", move || {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            let res = hub::fetch_repo_manifest(&repo, token.as_deref()).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfManifestFetched {
                repo_id: repo,
                result: res,
            });
            waker();
        });
    }

    /// Builds a targeted `DownloadSelection` for a chosen `RepoVariant` (attaching optional
    /// companion Vision `mmproj` and tiny root metadata files for GGUF repos).
    pub(crate) fn build_variant_download_selection(
        &self,
        manifest: &RepoManifest,
        variant: &RepoVariant,
    ) -> DownloadSelection {
        if variant.kind == crate::hf::variants::RepoVariantKind::FullRepo {
            return DownloadSelection::FullRepo;
        }
        let mut files = variant.files.clone();
        let mut total_bytes = variant.size_bytes;
        let mut label = variant.label.clone();

        if manifest.is_gguf_repo {
            if self.hf_include_mmproj
                && let Some(mm) = manifest
                    .mmproj_options
                    .get(self.hf_selected_mmproj_idx)
                    .or_else(|| manifest.mmproj_options.first())
            {
                if !files.contains(&mm.path) {
                    files.push(mm.path.clone());
                    total_bytes = total_bytes.saturating_add(mm.size_bytes);
                }
                label = format!("{label} + mmproj");
            }
            for meta in &manifest.metadata_files {
                if !files.contains(&meta.path) {
                    files.push(meta.path.clone());
                    total_bytes = total_bytes.saturating_add(meta.size_bytes);
                }
            }
        } else if manifest.is_lora_repo {
            for meta in &manifest.metadata_files {
                if !files.contains(&meta.path) {
                    files.push(meta.path.clone());
                    total_bytes = total_bytes.saturating_add(meta.size_bytes);
                }
            }
        }

        DownloadSelection::Files {
            variant_label: label,
            files,
            exclude_globs: variant.exclude_globs.clone(),
            total_bytes: Some(total_bytes),
        }
    }

    pub(crate) fn spawn_hf_download(&mut self, repo_id: String) {
        let selection = self
            .hf_last_download_selection
            .get(&repo_id)
            .cloned()
            .unwrap_or(DownloadSelection::FullRepo);
        self.spawn_hf_download_selection(repo_id, selection);
    }

    /// Safely resumes an incomplete cached model without ever blindly falling back to a full-repo
    /// download on a multi-variant / GGUF repository.
    pub(crate) fn resume_hf_download(&mut self, repo_id: String) {
        if let Some(sel) = self.hf_last_download_selection.get(&repo_id).cloned() {
            self.spawn_hf_download_selection(repo_id, sel);
            return;
        }
        if let Some(cached) = self.cached_model_for(&repo_id).cloned() {
            if let Some(sel) = cached.pending_download_selection {
                self.spawn_hf_download_selection(repo_id, sel);
                return;
            }
            if let Some(inc_var) = cached.gguf_variants.iter().find(|v| v.incomplete)
                && let Some(all_shards) =
                    crate::hf::variants::reconstruct_gguf_shard_paths(&inc_var.primary_file)
            {
                let sel = DownloadSelection::Files {
                    variant_label: inc_var.label.clone(),
                    files: all_shards,
                    exclude_globs: Vec::new(),
                    total_bytes: None,
                };
                self.spawn_hf_download_selection(repo_id, sel);
                return;
            }
            let is_gguf = repo_id.to_ascii_lowercase().contains("gguf")
                || !cached.gguf_variants.is_empty()
                || !cached.gguf_files.is_empty()
                || cached.category == crate::hf::cache::ModelCategory::LocalInference;
            if is_gguf {
                self.inspect_cached_hf_repo_variants(repo_id.clone());
                self.status_text = format!(
                    "Select which quantization of {repo_id} to resume (or clean partial blobs)"
                );
                return;
            }
        }
        self.spawn_hf_download_selection(repo_id, DownloadSelection::FullRepo);
    }

    /// Resumes a specific incomplete sharded GGUF variant by reconstructing its full shard list.
    pub(crate) fn resume_hf_gguf_variant(
        &mut self,
        repo_id: String,
        variant_label: String,
        sample_file: String,
    ) {
        if let Some(all_shards) = crate::hf::variants::reconstruct_gguf_shard_paths(&sample_file) {
            let sel = DownloadSelection::Files {
                variant_label,
                files: all_shards,
                exclude_globs: Vec::new(),
                total_bytes: None,
            };
            self.spawn_hf_download_selection(repo_id, sel);
        } else {
            self.inspect_cached_hf_repo_variants(repo_id);
        }
    }

    pub(crate) fn spawn_clean_hf_incomplete_blobs(&mut self, model: CachedModel) {
        let repo_id = model.repo_id.clone();
        if matches!(&self.hf_download, DownloadState::Downloading { repo_id: r, .. } if r == &repo_id)
        {
            self.status_text =
                format!("Cannot clean partial downloads for {repo_id} while downloading");
            return;
        }
        self.status_text = format!("Cleaning partial download blobs for {repo_id}...");
        let Some(waker) = self.waker.clone() else {
            if let Some(m) = self
                .hf_cached_models
                .iter_mut()
                .find(|m| m.repo_id == repo_id)
            {
                let freed = m.incomplete_bytes;
                let removed = m.incomplete_blob_count;
                m.size_bytes = m.size_bytes.saturating_sub(freed);
                m.incomplete_bytes = 0;
                m.incomplete_blob_count = 0;
                m.pending_download_selection = None;
                m.incomplete = m.gguf_variants.iter().any(|v| v.incomplete);
                self.status_text = format!(
                    "Cleaned {removed} partial file(s) ({}) from {repo_id}",
                    cache::format_bytes(freed)
                );
            }
            return;
        };
        let hub_dir = cache::resolve_hf_hub_dir(self.config.hf_cache_dir.as_deref());
        let model_path = model.path;
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-clean-incomplete", move || {
            let res =
                cache::clean_incomplete_blobs(&hub_dir, &model_path).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfIncompleteCleaned {
                repo_id,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn spawn_hf_download_selection(
        &mut self,
        repo_id: String,
        selection: DownloadSelection,
    ) {
        if self.hf_download.is_downloading() {
            self.status_text = "A model download is already in progress".to_owned();
            return;
        }
        self.hf_last_download_selection
            .insert(repo_id.clone(), selection.clone());

        let cancel = Arc::new(AtomicBool::new(false));
        let display = selection.display_title(&repo_id);
        let detail = format!("Downloading {display}...");
        let variant_label = selection.variant_label().map(str::to_owned);
        self.status_text = detail.clone();
        self.hf_download = DownloadState::Downloading {
            repo_id: repo_id.clone(),
            variant_label,
            detail,
            progress: Some(0.0),
            cancel: cancel.clone(),
        };

        let Some(waker) = self.waker.clone() else {
            return;
        };
        // Persist any known Hub LoRA metadata (base_model, trigger words) as a local sidecar
        // so cache scanning still identifies compatibility even if the repo has no README.md.
        let lora_sidecar: Option<cache::LoraMetaSidecar> = self
            .hf_lora_search_results
            .iter()
            .chain(self.hf_search_results.iter())
            .find(|r| r.repo_id.eq_ignore_ascii_case(&repo_id))
            .and_then(|r| r.lora.as_ref())
            .map(|l| cache::LoraMetaSidecar {
                base_models: l.base_models.clone(),
                tags: vec!["lora".to_owned()],
                trigger_words: l.trigger_words.clone(),
            });
        let tx = self.event_tx.clone();
        let override_dir = self.config.hf_cache_dir.clone();
        let _ = rune::task::spawn("hf-download", move || {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            let progress_tx = tx.clone();
            let progress_waker = waker.clone();
            let progress_repo = repo_id.clone();

            let res = hub::download_model_to_cache(
                &repo_id,
                &selection,
                override_dir.as_deref(),
                token.as_deref(),
                &cancel,
                move |msg, progress| {
                    let _ = progress_tx.send(AppEvent::HfDownload(DownloadEvent::Progress {
                        repo_id: progress_repo.clone(),
                        detail: msg,
                        progress,
                    }));
                    progress_waker();
                },
            );

            if res.is_ok()
                && let Some(sidecar) = lora_sidecar
            {
                let hf_home = hub::resolve_hf_home(override_dir.as_deref());
                cache::save_lora_meta_sidecar(&hf_home, &repo_id, &sidecar);
            }

            let ev = match res {
                Ok(()) => DownloadEvent::Done { repo_id },
                Err(hub::HubError::Cancelled) => DownloadEvent::Cancelled { repo_id },
                Err(err) => DownloadEvent::Error {
                    repo_id,
                    message: err.to_string(),
                },
            };
            let _ = tx.send(AppEvent::HfDownload(ev));
            waker();
        });
    }

    pub(crate) fn cancel_hf_download(&mut self) {
        if let Some(repo) = self.hf_download.active_repo().map(str::to_owned) {
            self.hf_download.cancel_active();
            self.status_text = format!("Cancelling download of {repo}...");
            if self.waker.is_none() {
                self.hf_download = DownloadState::Idle;
                self.status_text = format!("Cancelled download: {repo}");
            }
        }
    }

    pub(crate) fn is_model_incomplete(&self, repo_id: &str) -> bool {
        self.hf_cached_models
            .iter()
            .any(|m| m.repo_id == repo_id && m.incomplete)
    }

    pub(crate) fn cached_model_for(&self, repo_id: &str) -> Option<&CachedModel> {
        self.hf_cached_models
            .iter()
            .find(|m| m.repo_id.eq_ignore_ascii_case(repo_id))
    }

    /// Returns `(weight_cached, mmproj_missing)` for a specific `RepoVariant` in `manifest`.
    pub(crate) fn variant_cache_status(
        &self,
        manifest: &RepoManifest,
        variant: &RepoVariant,
    ) -> (bool, bool) {
        let Some(cached) = self.cached_model_for(&manifest.repo_id) else {
            return (false, false);
        };
        let weight_cached = match variant.kind {
            crate::hf::variants::RepoVariantKind::FullRepo => !cached.incomplete,
            crate::hf::variants::RepoVariantKind::Gguf
            | crate::hf::variants::RepoVariantKind::LoraFile
            | crate::hf::variants::RepoVariantKind::DiffusersProfile => {
                cached.has_all_weight_files(&variant.files)
            }
        };
        if !weight_cached {
            return (false, false);
        }
        let mmproj_missing = manifest.is_gguf_repo
            && self.hf_include_mmproj
            && manifest
                .mmproj_options
                .get(self.hf_selected_mmproj_idx)
                .or_else(|| manifest.mmproj_options.first())
                .is_some_and(|mm| !cached.mmproj_files.iter().any(|c| c.path == mm.path));
        (true, mmproj_missing)
    }
}
