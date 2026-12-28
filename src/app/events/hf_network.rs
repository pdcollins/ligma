use super::*;

impl State {
    pub(super) fn apply_hf_network_event(&mut self, event: AppEvent) -> bool {
        match event {
            AppEvent::ConfigLoaded(Ok(cfg)) => {
                let last_path = cfg.last_project_path.clone();
                let start_server = cfg.server.enabled;
                self.config = cfg;
                self.sync_settings_edits();
                self.sync_node_snapshot();
                self.sync_remote_monitor_targets();
                self.status_text = "Ready".to_owned();
                if !rune::is_headless() {
                    if !self.config.has_completed_tour {
                        self.tour_open = true;
                        self.tour_step = 0;
                    }
                    if start_server {
                        self.start_lan_server();
                    }
                    if !self.config.remembered_servers.is_empty() {
                        self.spawn_probe_all_remembered_servers();
                    }
                    if let Some(path) = last_path {
                        self.spawn_open_project(path);
                    }
                    if !self.hf_cache_loaded && !self.hf_cache_scanning {
                        self.spawn_scan_hf_cache();
                    }
                }
                true
            }
            AppEvent::ConfigLoaded(Err(err)) => {
                self.status_text = format!("Config load failed: {err}");
                true
            }
            AppEvent::ConfigSaved(Ok(())) => {
                if self.status_text == "Theme: Dark" || self.status_text == "Theme: Light" {
                    self.status_text = "Settings saved".to_owned();
                    true
                } else {
                    false
                }
            }
            AppEvent::ConfigSaved(Err(err)) => {
                self.status_text = format!("Config save failed: {err}");
                true
            }
            AppEvent::SystemUsageUpdated(usage) => {
                self.system_usage = usage;
                true
            }
            AppEvent::HardwareDetected(hw) => {
                self.hardware = Some(hw);
                self.sync_node_snapshot();
                true
            }
            AppEvent::DepsChecked(report) => {
                let was_checking_updates = self.dep_checking;
                self.dep_checking = false;
                let outdated = report.outdated_count();
                if was_checking_updates {
                    let msg = if report.has_missing_required() {
                        format!(
                            "Check complete: {} required dependency(ies) missing",
                            report.missing_required().len()
                        )
                    } else if outdated > 0 {
                        format!(
                            "Check complete: {outdated} package update(s) available — click Update Dependencies"
                        )
                    } else if report.has_missing_optional_python() {
                        "Check complete: required deps up to date (optional Python deps available)"
                            .to_owned()
                    } else {
                        "Check complete: all installed dependencies are up to date".to_owned()
                    };
                    self.dep_install_status = msg.clone();
                    self.status_text = msg;
                } else if let Some((short, _)) = report.title_bar_warning()
                    && self.status_text == "Ready"
                    && self.connected_remote_info().is_none()
                {
                    self.status_text = format!(
                        "{short} — open Settings -> Dependencies to install required packages"
                    );
                }
                self.deps = report;
                self.sync_node_snapshot();
                true
            }
            AppEvent::DepInstall(ev) => match ev {
                DepInstallEvent::Progress {
                    step,
                    total,
                    message,
                } => {
                    self.dep_install_status = format!("[{step}/{total}] {message}");
                    self.status_text = self.dep_install_status.clone();
                    true
                }
                DepInstallEvent::LogLine(line) => {
                    self.dep_install_logs.push(line);
                    if self.dep_install_logs.len() > 80 {
                        let drain = self.dep_install_logs.len() - 80;
                        self.dep_install_logs.drain(0..drain);
                    }
                    true
                }
                DepInstallEvent::Finished {
                    report,
                    ok,
                    summary,
                } => {
                    self.dep_installing = false;
                    self.dep_install_cancel = None;
                    self.deps = report;
                    self.dep_install_status = summary.clone();
                    self.status_text = if ok {
                        "Dependencies installed and verified".to_owned()
                    } else {
                        summary
                    };
                    self.sync_node_snapshot();
                    true
                }
            },
            AppEvent::HfAuthUpdated(next) => {
                match &next {
                    HfAuthState::SignedIn { username, .. } => {
                        self.hf_oauth_cancel = None;
                        self.hf_show_token_fallback = false;
                        self.status_text = format!("Hugging Face: signed in as {username}");
                        self.spawn_sync_node_hf_token();
                    }
                    HfAuthState::Error(err) => {
                        self.hf_oauth_cancel = None;
                        self.status_text = format!("Hugging Face auth error: {err}");
                    }
                    HfAuthState::SignedOut => {
                        self.hf_oauth_cancel = None;
                    }
                    HfAuthState::SigningIn | HfAuthState::Verifying => {}
                }
                self.hf_auth = next;
                true
            }
            AppEvent::HfSignedOut(Ok(())) => {
                self.hf_auth = HfAuthState::SignedOut;
                if let Ok(mut snap) = self.node_snapshot.write() {
                    snap.hf_token = None;
                }
                self.status_text = "Signed out of Hugging Face".to_owned();
                true
            }
            AppEvent::HfSignedOut(Err(err)) => {
                self.hf_auth = HfAuthState::Error(err.clone());
                self.status_text = format!("Hugging Face sign-out failed: {err}");
                true
            }
            AppEvent::HfCacheScanned(Ok(models)) => {
                let count = models.len();
                self.hf_cached_models = models;
                self.hf_cache_loaded = true;
                self.hf_cache_scanning = false;
                self.sync_node_snapshot();
                self.status_text = format!("HF cache: {count} models found");
                true
            }
            AppEvent::HfCacheScanned(Err(err)) => {
                self.hf_cache_scanning = false;
                self.status_text = format!("HF cache scan failed: {err}");
                true
            }
            AppEvent::HfModelDeleted(Ok(repo_id)) => {
                self.hf_cached_models.retain(|m| m.repo_id != repo_id);
                self.hf_expanded_cached_repos.remove(&repo_id);
                if self.hf_inspected_cached_repo.as_deref() == Some(repo_id.as_str()) {
                    self.hf_inspected_cached_repo = None;
                }
                self.status_text = format!("Deleted cached model: {repo_id}");
                self.spawn_scan_hf_cache();
                true
            }
            AppEvent::HfModelDeleted(Err(err)) => {
                self.status_text = format!("Delete model failed: {err}");
                true
            }
            AppEvent::HfVariantDeleted {
                repo_id,
                variant_label,
                result: Ok(removed_repo),
            } => {
                if removed_repo {
                    self.hf_cached_models.retain(|m| m.repo_id != repo_id);
                    self.hf_expanded_cached_repos.remove(&repo_id);
                }
                self.status_text = format!("Deleted cached variant: {repo_id} · {variant_label}");
                self.spawn_scan_hf_cache();
                true
            }
            AppEvent::HfVariantDeleted {
                repo_id,
                variant_label,
                result: Err(err),
            } => {
                self.status_text =
                    format!("Delete variant failed ({repo_id} · {variant_label}): {err}");
                true
            }
            AppEvent::HfIncompleteCleaned {
                repo_id,
                result: Ok((removed, freed)),
            } => {
                self.status_text = format!(
                    "Cleaned {removed} partial blob(s) ({}) from {repo_id}",
                    crate::hf::cache::format_bytes(freed)
                );
                self.spawn_scan_hf_cache();
                true
            }
            AppEvent::HfIncompleteCleaned {
                repo_id,
                result: Err(err),
            } => {
                self.status_text = format!("Clean partial blobs failed ({repo_id}): {err}");
                true
            }
            AppEvent::HfManifestFetched { repo_id, result } => {
                match result {
                    Ok(manifest) => {
                        let count = manifest.variants.len();
                        let total = crate::hf::cache::format_bytes(manifest.total_repo_bytes);
                        self.hf_manifests
                            .insert(repo_id.clone(), crate::RepoManifestState::Ready(manifest));
                        self.status_text =
                            format!("Inspected {repo_id}: {count} variant(s), {total} total");
                    }
                    Err(err) => {
                        self.hf_manifests.insert(
                            repo_id.clone(),
                            crate::RepoManifestState::Error(err.clone()),
                        );
                        self.status_text = format!("Failed inspecting {repo_id}: {err}");
                    }
                }
                true
            }
            AppEvent::HfDownload(ev) => match ev {
                DownloadEvent::Progress {
                    repo_id,
                    detail,
                    progress,
                } => {
                    if let DownloadState::Downloading {
                        repo_id: active,
                        detail: cur,
                        progress: cur_prog,
                        ..
                    } = &mut self.hf_download
                        && active == &repo_id
                    {
                        *cur = detail.clone();
                        if progress.is_some() {
                            *cur_prog = progress;
                        }
                    }
                    self.status_text = detail;
                    true
                }
                DownloadEvent::Done { repo_id } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Downloaded {repo_id}");
                    self.spawn_scan_hf_cache();
                    true
                }
                DownloadEvent::Cancelled { repo_id } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Cancelled download: {repo_id}");
                    true
                }
                DownloadEvent::Error { repo_id, message } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Download failed ({repo_id}): {message}");
                    true
                }
            },
            AppEvent::LanSetupChecked(report) => {
                self.lan_initializing = false;
                self.status_text = report.summary.clone();
                self.lan_setup = report;
                true
            }
            AppEvent::LanDiscoveryFinished(found) => {
                self.lan_scanning = false;
                let count = found.len();
                self.discovered_servers = found;
                self.status_text = if count == 0 {
                    "No LAN ligma servers discovered (ensure Server Mode is enabled or add host:port manually)".to_owned()
                } else {
                    format!("Discovered {count} LAN ligma server(s)")
                };
                true
            }
            AppEvent::RemoteServerProbed {
                remembered_id,
                host,
                port,
                auth_token,
                save_remembered,
                silent,
                result,
            } => match result {
                Ok(info) => {
                    let srv_id = info.server_id.clone();
                    let existing_remembered = self
                        .config
                        .remembered_servers
                        .iter()
                        .find(|s| s.id == srv_id)
                        .cloned();
                    let preserved_token = auth_token.or_else(|| {
                        existing_remembered
                            .as_ref()
                            .and_then(|s| s.auth_token.clone())
                    });
                    let remembered = RememberedServer {
                        id: srv_id.clone(),
                        name: info.server_name.clone(),
                        host,
                        port: info.port,
                        last_gpu_summary: info.hardware.summary(),
                        auth_token: preserved_token,
                    };
                    let remembered_changed = existing_remembered.as_ref() != Some(&remembered);
                    let prev_state = self.remote_server_states.get(&srv_id);
                    let was_connected = matches!(prev_state, Some(RemoteServerState::Connected(_)));
                    let info_unchanged = matches!(
                        prev_state,
                        Some(RemoteServerState::Connected(prev)) if prev.as_ref() == &info
                    );
                    if silent && info_unchanged && !remembered_changed {
                        return false;
                    }
                    if save_remembered && (!silent || remembered_changed) {
                        self.config.upsert_remembered_server(remembered.clone());
                        self.sync_remote_monitor_targets();
                        if !silent || self.active_menu != Some(MenuTab::Settings) {
                            self.sync_settings_edits();
                        }
                        self.spawn_save_config();
                    }
                    if let Some(old_id) = remembered_id.as_deref()
                        && old_id != srv_id
                    {
                        self.remote_server_states.remove(old_id);
                    }
                    self.remote_server_states
                        .insert(srv_id.clone(), RemoteServerState::Connected(Box::new(info)));
                    if !silent && remembered_id.is_none() {
                        self.client_manual_addr_edit = TextEdit::default();
                        self.client_manual_token_edit = TextEdit::default();
                    }
                    if !silent || !was_connected {
                        self.status_text =
                            format!("Connected to LAN server: {}", remembered.display_name());
                    }
                    if !was_connected
                        && self
                            .active_project
                            .as_ref()
                            .and_then(|h| h.project.system.execution_server_id.as_deref())
                            == Some(srv_id.as_str())
                    {
                        self.maybe_reattach_pending_remote_job();
                    }
                    true
                }
                Err(err) => {
                    if let Some(id) = remembered_id {
                        let was_connected = matches!(
                            self.remote_server_states.get(&id),
                            Some(RemoteServerState::Connected(_))
                        );
                        let already_same_offline = matches!(
                            self.remote_server_states.get(&id),
                            Some(RemoteServerState::Offline(prev)) if prev == &err
                        );
                        if silent && already_same_offline {
                            return false;
                        }
                        self.remote_server_states
                            .insert(id.clone(), RemoteServerState::Offline(err.clone()));
                        if !silent {
                            self.status_text = format!("Server {host}:{port} unreachable: {err}");
                        } else if was_connected {
                            let display = self
                                .config
                                .remembered_servers
                                .iter()
                                .find(|s| s.id == id)
                                .map(|s| s.display_name())
                                .unwrap_or_else(|| format!("{host}:{port}"));
                            self.status_text = format!("LAN server {display} went offline");
                        }
                        true
                    } else {
                        self.status_text = format!("Server {host}:{port} unreachable: {err}");
                        true
                    }
                }
            },
            AppEvent::QueueCoordinatorUpdated(snapshot) => {
                self.coordinator_queue = snapshot;
                true
            }
            AppEvent::BundleExported(Ok((dest, file_count))) => {
                self.status_text = format!(
                    "Exported project bundle ({file_count} asset/file(s)) to {}",
                    dest.display()
                );
                true
            }
            AppEvent::BundleExported(Err(err)) => {
                self.status_text = format!("Export bundle failed: {err}");
                true
            }
            AppEvent::BundleImported(Ok(handle)) => {
                self.activate_project(handle, "Imported bundle");
                true
            }
            AppEvent::BundleImported(Err(err)) => {
                self.status_text = format!("Import bundle failed: {err}");
                true
            }
            _ => unreachable!("non-hf/network AppEvent routed to apply_hf_network_event"),
        }
    }
}
