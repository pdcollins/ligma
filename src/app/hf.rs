use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::hf::auth::{self, HfAuthState, TokenSource};
use crate::hf::cache::{self, CachedModel};
use crate::hf::hub::{self, DownloadEvent, DownloadState};
use crate::{AppEvent, State};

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

    pub(crate) fn spawn_delete_hf_model(&mut self, model: CachedModel) {
        self.hf_confirm_delete = None;
        let repo_id = model.repo_id.clone();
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

    pub(crate) fn spawn_hf_download(&mut self, repo_id: String) {
        if self.hf_download.is_downloading() {
            self.status_text = "A model download is already in progress".to_owned();
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let detail = format!("Downloading {repo_id}...");
        self.status_text = detail.clone();
        self.hf_download = DownloadState::Downloading {
            repo_id: repo_id.clone(),
            detail,
            progress: Some(0.0),
            cancel: cancel.clone(),
        };

        let Some(waker) = self.waker.clone() else {
            return;
        };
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

    pub(crate) fn is_model_cached(&self, repo_id: &str) -> bool {
        self.hf_cached_models
            .iter()
            .any(|m| m.repo_id == repo_id && !m.incomplete)
    }

    pub(crate) fn is_model_incomplete(&self, repo_id: &str) -> bool {
        self.hf_cached_models
            .iter()
            .any(|m| m.repo_id == repo_id && m.incomplete)
    }
}
