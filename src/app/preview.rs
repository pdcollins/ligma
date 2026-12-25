use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, UNIX_EPOCH};

use rune::{Image, Player, PlayerState};

use crate::workspace::PreviewContent;
use crate::{AppEvent, PREVIEW_LRU_CAP, PreviewCacheEntry, PreviewMediaKind, State};

fn classify_preview_media(rel_path: &str) -> PreviewMediaKind {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".png")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".webp")
    {
        PreviewMediaKind::Image
    } else if lower.ends_with(".wav")
        || lower.ends_with(".mp3")
        || lower.ends_with(".flac")
        || lower.ends_with(".ogg")
        || lower.ends_with(".m4a")
        || lower.ends_with(".aiff")
        || lower.ends_with(".aac")
    {
        PreviewMediaKind::Audio
    } else if lower.ends_with(".safetensors") {
        PreviewMediaKind::Lora
    } else {
        PreviewMediaKind::Video
    }
}

impl State {
    pub(crate) fn spawn_load_prompt_file(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let project_root = handle.root.clone();
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("prompt-file-read", move || {
            let full = project_root.join(&rel_path);
            let res = std::fs::read_to_string(&full).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::PromptFileLoaded {
                project_root,
                rel_path,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn lookup_or_load_preview_image(
        &mut self,
        abs_path: &Path,
        bytes_len: u64,
        mtime_nanos: u128,
    ) -> Option<Image> {
        if let Some(pos) = self.preview_image_lru.iter().position(|e| {
            e.abs_path == abs_path && e.bytes_len == bytes_len && e.mtime_nanos == mtime_nanos
        }) && let Some(entry) = self.preview_image_lru.remove(pos)
        {
            let img = entry.image.clone();
            self.preview_image_lru.push_back(entry);
            return Some(img);
        }
        let cache = self.image_cache.as_ref()?;
        let preview_pt =
            (self.window_size.0 * (1.0 - self.workspace_split_frac)).clamp(512.0, 1400.0);
        let img = cache.file_scaled(abs_path, preview_pt, 2.0);
        self.preview_image_lru.retain(|e| e.abs_path != abs_path);
        self.preview_image_lru.push_back(PreviewCacheEntry {
            abs_path: abs_path.to_path_buf(),
            bytes_len,
            mtime_nanos,
            image: img.clone(),
        });
        while self.preview_image_lru.len() > PREVIEW_LRU_CAP {
            self.preview_image_lru.pop_front();
        }
        Some(img)
    }

    pub(crate) fn spawn_load_preview(&mut self, rel_path: String) {
        self.pending_preview_path = Some(rel_path.clone());
        if !self.config.preview_enabled {
            self.clear_media_preview();
            if !matches!(self.preview, PreviewContent::Report(_)) {
                self.preview = PreviewContent::Empty;
            }
            return;
        }
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let project_root = handle.root.clone();
        let full = handle.root.join(&rel_path);
        // Instant hot-cache display if this path was already decoded in our bounded image LRU.
        if let Some(pos) = self
            .preview_image_lru
            .iter()
            .position(|e| e.abs_path == full)
            && let Some(entry) = self.preview_image_lru.remove(pos)
        {
            let prev_rel = match &self.preview {
                PreviewContent::Image { rel_path, .. }
                | PreviewContent::Video { rel_path, .. }
                | PreviewContent::Audio { rel_path, .. } => Some(rel_path.as_str()),
                _ => None,
            };
            if prev_rel != Some(rel_path.as_str()) {
                self.reset_preview_view();
            }
            let img = entry.image.clone();
            let bytes_len = entry.bytes_len;
            self.preview_image_lru.push_back(entry);
            self.clear_media_preview();
            self.preview = PreviewContent::Image {
                rel_path: rel_path.clone(),
                image: img,
                bytes_len,
            };
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("preview-stat", move || {
            let meta = match std::fs::metadata(&full) {
                Ok(m) if m.is_file() => m,
                _ => {
                    let _ = tx.send(AppEvent::PreviewLoaded {
                        project_root,
                        rel_path,
                        abs_path: full,
                        result: None,
                        lora_payload: None,
                    });
                    waker();
                    return;
                }
            };
            let kind = classify_preview_media(&rel_path);
            let bytes_len = meta.len();
            let mtime_nanos = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let lora_payload = if kind == PreviewMediaKind::Lora {
                let summary = crate::hf::cache::read_safetensors_lora_summary(&full);
                let sample_rel_candidate = summary
                    .as_ref()
                    .and_then(|s| s.preview_image.clone())
                    .or_else(|| {
                        let stem = full.file_stem()?.to_str()?;
                        let parent_rel = Path::new(&rel_path).parent()?;
                        let fallback = parent_rel.join(format!("{stem}_preview.png"));
                        Some(fallback.to_string_lossy().replace('\\', "/"))
                    });
                let sample_image = sample_rel_candidate.and_then(|srel| {
                    let safe_rel = crate::bundle::validate_bundle_rel_path(&srel).ok()?;
                    let sabs = project_root.join(&safe_rel);
                    let smeta = std::fs::metadata(&sabs).ok()?;
                    if !smeta.is_file() {
                        return None;
                    }
                    let smtime = smeta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    Some((srel, sabs, smeta.len(), smtime))
                });
                Some(Box::new(crate::app::state::LoraPreviewPayload {
                    summary,
                    sample_image,
                }))
            } else {
                None
            };
            let _ = tx.send(AppEvent::PreviewLoaded {
                project_root,
                rel_path,
                abs_path: full,
                result: Some((bytes_len, mtime_nanos, kind)),
                lora_payload,
            });
            waker();
        });
    }

    pub(crate) fn set_preview_zoom(&mut self, zoom: f32) {
        let clamped = zoom.clamp(1.0, 6.0);
        let snapped = (clamped * 100.0).round() / 100.0;
        self.preview_zoom = snapped;
        if self.preview_zoom <= 1.005 {
            self.preview_zoom = 1.0;
            self.preview_pan = (0.0, 0.0);
        } else {
            let (px, py) = self.preview_pan;
            self.set_preview_pan(px, py);
        }
    }

    pub(crate) fn adjust_preview_zoom(&mut self, delta: f32) {
        self.set_preview_zoom(self.preview_zoom + delta);
    }

    pub(crate) fn set_preview_pan(&mut self, pan_x: f32, pan_y: f32) {
        let z = self.preview_zoom;
        if z <= 1.005 {
            self.preview_pan = (0.0, 0.0);
            return;
        }
        let max_x = ((z - 1.0) * self.preview_viewport_size.0.max(100.0) * 0.5).max(0.0);
        let max_y = ((z - 1.0) * self.preview_viewport_size.1.max(100.0) * 0.5).max(0.0);
        self.preview_pan = (pan_x.clamp(-max_x, max_x), pan_y.clamp(-max_y, max_y));
    }

    pub(crate) fn reset_preview_view(&mut self) {
        self.preview_zoom = 1.0;
        self.preview_pan = (0.0, 0.0);
        self.preview_pan_start = (0.0, 0.0);
    }

    pub(crate) fn clear_media_preview(&mut self) {
        if let Some(p) = self.media_player.take() {
            p.pause();
        }
        self.media_player_path = None;
        self.media_player_last_mtime = 0;
        self.media_player_retry_count = 0;
        self.media_player_retry_at = None;
        self.media_scrubbing_frac = None;
        self.media_poll_accum_s = 0.0;
    }

    pub(crate) fn open_native_media_preview(
        &mut self,
        rel_path: String,
        abs_path: PathBuf,
        mtime_nanos: u128,
        is_audio_only: bool,
    ) {
        let same_media = self.media_player_path.as_deref() == Some(rel_path.as_str())
            && self.media_player_last_mtime == mtime_nanos;
        // Never reuse a `Failed` player instance — transient backend or mid-write errors must
        // always allow a clean retry when re-selected or auto-retried.
        if same_media
            && self
                .media_player
                .as_ref()
                .is_some_and(|p| !matches!(p.state(), PlayerState::Failed(_)))
        {
            return;
        }
        let preserved_retry_count = if same_media {
            self.media_player_retry_count
        } else {
            0
        };
        self.clear_media_preview();
        self.media_player_retry_count = preserved_retry_count;

        let player = if is_audio_only {
            Player::audio(abs_path)
        } else {
            Player::file(abs_path)
        };
        let vol_pct = self.config.preview_audio_volume_pct.min(100);
        if vol_pct > 0 {
            self.media_last_non_zero_vol_pct = vol_pct;
        }
        let eff_muted = self.config.preview_audio_muted || vol_pct == 0;
        player.set_looping(self.config.preview_video_loop);
        player.set_volume(f32::from(vol_pct) / 100.0);
        player.set_muted(eff_muted);
        if let Some(waker) = self.waker.clone() {
            player.set_waker(waker);
        }
        if !rune::is_headless() && self.config.preview_enabled && !is_audio_only {
            player.play();
        }

        self.media_player_path = Some(rel_path);
        self.media_player_last_mtime = mtime_nanos;
        self.media_player = Some(player);
    }

    pub(crate) fn retry_current_media_preview(&mut self) {
        let rel = match &self.preview {
            PreviewContent::Video { rel_path, .. } | PreviewContent::Audio { rel_path, .. } => {
                Some(rel_path.clone())
            }
            _ => None,
        };
        if let Some(rel_path) = rel {
            self.clear_media_preview();
            self.spawn_load_preview(rel_path);
        }
    }

    pub(crate) fn toggle_media_playback(&mut self) {
        let Some(player) = self.media_player.as_ref() else {
            return;
        };
        if player.is_playing() {
            player.pause();
        } else {
            if player.state() == PlayerState::Ended {
                player.seek(0.0);
            }
            player.play();
        }
    }

    pub(crate) fn toggle_media_loop(&mut self) {
        let next = !self.config.preview_video_loop;
        self.config.preview_video_loop = next;
        if let Some(player) = self.media_player.as_ref() {
            player.set_looping(next);
        }
        self.spawn_save_config();
    }

    pub(crate) fn toggle_media_mute(&mut self) {
        let currently_muted =
            self.config.preview_audio_muted || self.config.preview_audio_volume_pct == 0;
        if currently_muted {
            self.config.preview_audio_muted = false;
            if self.config.preview_audio_volume_pct == 0 {
                self.config.preview_audio_volume_pct =
                    self.media_last_non_zero_vol_pct.clamp(10, 100);
            }
        } else {
            if self.config.preview_audio_volume_pct > 0 {
                self.media_last_non_zero_vol_pct = self.config.preview_audio_volume_pct;
            }
            self.config.preview_audio_muted = true;
        }
        self.apply_audio_settings_to_player();
        self.spawn_save_config();
    }

    pub(crate) fn set_media_volume_pct(&mut self, pct: u8) {
        let clamped = pct.min(100);
        self.config.preview_audio_volume_pct = clamped;
        if clamped > 0 {
            self.media_last_non_zero_vol_pct = clamped;
            self.config.preview_audio_muted = false;
        } else {
            self.config.preview_audio_muted = true;
        }
        self.apply_audio_settings_to_player();
    }

    pub(crate) fn apply_audio_settings_to_player(&self) {
        if let Some(player) = self.media_player.as_ref() {
            let vol = f32::from(self.config.preview_audio_volume_pct.min(100)) / 100.0;
            let muted =
                self.config.preview_audio_muted || self.config.preview_audio_volume_pct == 0;
            player.set_volume(vol);
            player.set_muted(muted);
        }
    }

    pub(crate) fn seek_media_fraction(&mut self, frac: f32, exact: bool) {
        let clamped = frac.clamp(0.0, 1.0);
        if exact {
            self.media_scrubbing_frac = None;
        } else {
            self.media_scrubbing_frac = Some(clamped);
        }
        if let Some(player) = self.media_player.as_ref()
            && let Some(dur) = player.duration()
            && dur.is_finite()
            && dur > 0.0
        {
            let target = f64::from(clamped) * dur;
            if exact {
                player.seek(target);
            } else {
                player.seek_fast(target);
            }
        }
    }

    /// Keeps `poll` idle-quiet when paused/stopped, waking ~20 Hz only while actively playing
    /// or finishing an async seek so the scrub bar and timestamp update smoothly. Also
    /// self-heals a missing player for an active video preview and performs one automatic
    /// delayed retry on transient `PlayerState::Failed` errors.
    pub(crate) fn poll_media_player(&mut self, dt: f64) -> bool {
        if !self.config.preview_enabled {
            if let Some(player) = self.media_player.as_ref()
                && player.is_playing()
            {
                player.pause();
            }
            return false;
        }

        // Self-heal any state where `PreviewContent::Video` or `Audio` is active without a matching `Player`
        // (unless headless or an async `spawn_load_preview` for that exact path is already in flight).
        if !rune::is_headless()
            && self.waker.is_some()
            && let PreviewContent::Video { rel_path, .. } | PreviewContent::Audio { rel_path, .. } =
                &self.preview
        {
            let needs_player = self.media_player.is_none()
                || self.media_player_path.as_deref() != Some(rel_path.as_str());
            let already_loading = self.pending_preview_path.as_deref() == Some(rel_path.as_str());
            if needs_player && !already_loading {
                let rel = rel_path.clone();
                self.spawn_load_preview(rel);
                return true;
            }
        }

        let Some(player) = self.media_player.as_ref() else {
            return false;
        };

        // One automatic delayed retry (~250ms) when the native media backend hits a transient
        // decode/session-allocation failure.
        if !rune::is_headless()
            && matches!(player.state(), PlayerState::Failed(_))
            && self.media_player_retry_count == 0
        {
            match self.media_player_retry_at {
                None => {
                    self.media_player_retry_at = Some(Instant::now() + Duration::from_millis(250));
                    if let Some(waker) = self.waker.clone() {
                        let _ = rune::task::spawn("media-retry-wake", move || {
                            std::thread::sleep(Duration::from_millis(260));
                            waker();
                        });
                    }
                    return false;
                }
                Some(deadline) if Instant::now() >= deadline => {
                    self.media_player_retry_count = 1;
                    self.media_player_retry_at = None;
                    if let Some(rel) = self.media_player_path.clone() {
                        self.spawn_load_preview(rel);
                        return true;
                    }
                }
                Some(_) => return false,
            }
        }

        if !player.is_playing() && !player.is_seeking() {
            self.media_poll_accum_s = 0.0;
            return false;
        }
        self.media_poll_accum_s += dt.max(0.0);
        if self.media_poll_accum_s >= 0.05 {
            self.media_poll_accum_s = 0.0;
            true
        } else {
            false
        }
    }

    pub(crate) fn open_current_preview_in_system_player(&mut self) {
        let rel = match &self.preview {
            PreviewContent::Video { rel_path, .. }
            | PreviewContent::Audio { rel_path, .. }
            | PreviewContent::Image { rel_path, .. } => Some(rel_path.clone()),
            _ => None,
        };
        if let Some(rel_path) = rel {
            self.open_media_in_system_player(rel_path);
        }
    }

    pub(crate) fn open_media_in_system_player(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let abs = handle.root.join(&rel_path);
        if !abs.is_file() {
            self.status_text = format!("File not found on disk: {rel_path}");
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("open-system-player", move || {
            let res = open_path_with_os_default(&abs);
            let _ = tx.send(AppEvent::FileRevealed(res));
            waker();
        });
    }
}

fn open_path_with_os_default(abs: &Path) -> Result<String, String> {
    #[cfg(target_os = "macos")]
    let status = std::process::Command::new("open").arg(abs).status();
    #[cfg(target_os = "linux")]
    let status = std::process::Command::new("xdg-open").arg(abs).status();
    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("rundll32.exe")
        .arg("url.dll,FileProtocolHandler")
        .arg(abs)
        .status();
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let status: std::io::Result<std::process::ExitStatus> = Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "unsupported OS",
    ));

    match status {
        Ok(s) if s.success() => Ok(format!("Opened {} in system player", abs.display())),
        Ok(s) => Err(format!("system player launcher exited with {s}")),
        Err(e) => Err(format!("failed opening system player: {e}")),
    }
}
