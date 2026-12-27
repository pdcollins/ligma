//! ligma — Local Image Generation and Media Application.
//! Native GPU-rendered Rust UI built with Rune.
//!
//! Run:      `cargo run`
//! Headless: `cargo run -- --snap target/ligma.png`

#![forbid(unsafe_code)]

mod app;
mod bundle;
mod character_score;
mod config;
mod coordinator;
mod deps;
mod docs_kb;
mod hardware;
mod hf;
mod icons;
mod models;
mod network;
mod project;
mod prompt_expand;
mod queue;
mod scenes;
mod ui;
mod worker;
mod workspace;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use rune::{AppSpec, ImageCache, Key, KeyEvent, Latest, Tx, Waker};

pub(crate) use crate::app::*;
use crate::project::ProjectHandle;

pub(crate) const TITLE_BAR_H: f32 = 36.0;
pub(crate) const STATUS_BAR_H: f32 = 26.0;
pub(crate) const MENU_RAIL_W: f32 = 48.0;
pub(crate) const DEFAULT_DRAWER_W: f32 = 304.0;
pub(crate) const MIN_DRAWER_W: f32 = 256.0;
pub(crate) const MAX_DRAWER_W: f32 = 680.0;
pub(crate) const DEFAULT_SIZE_COL_W: f32 = 66.0;
pub(crate) const MIN_SIZE_COL_W: f32 = 52.0;
pub(crate) const MAX_SIZE_COL_W: f32 = 160.0;
pub(crate) const DELETE_COL_W: f32 = 24.0;
pub(crate) const MIN_SPLIT_FRAC: f32 = 0.22;
pub(crate) const MAX_SPLIT_FRAC: f32 = 0.78;

pub(crate) fn reveal_path_in_os_file_manager(abs_path: &Path) -> Result<String, String> {
    let target = if abs_path.exists() {
        abs_path.to_path_buf()
    } else if let Some(parent) = abs_path.parent()
        && parent.exists()
    {
        parent.to_path_buf()
    } else {
        return Err(format!("Path does not exist yet: {}", abs_path.display()));
    };

    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("open");
        if target.is_file() {
            cmd.arg("-R");
        }
        cmd.arg(&target);
        let status = cmd
            .status()
            .map_err(|e| format!("failed running `open`: {e}"))?;
        if status.success() {
            return Ok(format!("Revealed {} in Finder", target.display()));
        }
        Err(format!("`open` exited with status {status}"))
    }

    #[cfg(target_os = "linux")]
    {
        if target.is_file() {
            let encoded = target
                .to_string_lossy()
                .bytes()
                .map(|b| match b {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                        (b as char).to_string()
                    }
                    _ => format!("%{b:02X}"),
                })
                .collect::<String>();
            let uri = format!("file://{encoded}");
            if let Ok(status) = std::process::Command::new("dbus-send")
                .args([
                    "--session",
                    "--dest=org.freedesktop.FileManager1",
                    "--type=method_call",
                    "/org/freedesktop/FileManager1",
                    "org.freedesktop.FileManager1.ShowItems",
                    &format!("array:string:{uri}"),
                    "string:",
                ])
                .status()
                && status.success()
            {
                return Ok(format!("Revealed {} in file manager", target.display()));
            }
        }
        let dir = if target.is_dir() {
            target.as_path()
        } else {
            target.parent().unwrap_or(target.as_path())
        };
        let status = std::process::Command::new("xdg-open")
            .arg(dir)
            .status()
            .map_err(|e| format!("failed running `xdg-open`: {e}"))?;
        if status.success() {
            return Ok(format!("Opened {} in file browser", dir.display()));
        }
        Err(format!("`xdg-open` exited with status {status}"))
    }

    #[cfg(target_os = "windows")]
    {
        let normalized = target.to_string_lossy().replace('/', "\\");
        let mut cmd = std::process::Command::new("explorer");
        if target.is_file() {
            cmd.arg(format!("/select,{normalized}"));
        } else {
            cmd.arg(&normalized);
        }
        // Windows `explorer.exe` conventionally exits with code 1 even on success.
        cmd.status()
            .map_err(|e| format!("failed running `explorer`: {e}"))?;
        Ok(format!("Revealed {normalized} in File Explorer"))
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Ok(format!("Path: {}", target.display()))
    }
}

pub(crate) fn default_projects_parent_dir(active: Option<&ProjectHandle>) -> PathBuf {
    if let Some(handle) = active
        && let Some(parent) = handle.root.parent()
    {
        return parent.to_path_buf();
    }
    if let Some(home) = crate::config::user_home_dir() {
        return home.join("Projects");
    }
    PathBuf::from(".")
}

pub(crate) fn slugify_folder_name(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

fn setup(s: &mut State, waker: Waker) {
    s.image_cache = Some(ImageCache::new(waker.clone()));
    s.hf_search_latest = Some(Latest::new(waker.clone()).debounce(Duration::from_millis(250)));
    s.hf_lora_search_latest = Some(Latest::new(waker.clone()).debounce(Duration::from_millis(250)));
    let coord_ref = Arc::clone(&s.job_coordinator);
    let tx_coord = s.event_tx.clone();
    let waker_coord = waker.clone();
    s.job_coordinator.set_notifier(move || {
        let snap = coord_ref.snapshot_queue();
        let _ = tx_coord.send(AppEvent::QueueCoordinatorUpdated(snap));
        waker_coord();
    });
    s.waker = Some(waker);
    if !rune::is_headless() {
        icons::install_app_icon();
        s.spawn_load_config();
        s.spawn_check_hf_auth();
        s.spawn_detect_hardware();
        s.spawn_check_dependencies();
        s.spawn_resource_monitor();
        s.spawn_remote_server_monitor();
    }
}

fn poll(s: &mut State, dt: f64, _tx: &mut Tx) -> bool {
    let mut changed = false;
    while let Ok(ev) = s.event_rx.try_recv() {
        if s.apply_event(ev) {
            changed = true;
        }
    }
    if s.sync_live_editor_state() {
        changed = true;
    }
    if s.poll_media_player(dt) {
        changed = true;
    }
    if s.active_menu == Some(MenuTab::HuggingFace) {
        if s.sync_hf_search() {
            changed = true;
        }
        if s.sync_hf_lora_search() {
            changed = true;
        }
    }
    if let Some(reply) = s.hf_search_latest.as_ref().and_then(Latest::take) {
        match reply {
            Ok((query, results)) => {
                let count = results.len();
                s.hf_search_results = results;
                s.hf_search_error = None;
                s.status_text = format!("HF search '{query}': {count} models");
            }
            Err(err) => {
                s.hf_search_error = Some(err.clone());
                s.status_text = format!("HF search failed: {err}");
            }
        }
        changed = true;
    }
    if let Some(reply) = s.hf_lora_search_latest.as_ref().and_then(Latest::take) {
        match reply {
            Ok((query, results)) => {
                let count = results.len();
                s.hf_lora_search_results = results;
                s.hf_lora_search_error = None;
                s.status_text = format!("HF LoRA search '{query}': {count} LoRA(s)");
            }
            Err(err) => {
                s.hf_lora_search_error = Some(err.clone());
                s.status_text = format!("HF LoRA search failed: {err}");
            }
        }
        changed = true;
    }
    changed
}

pub(crate) fn has_blocking_modal(s: &State) -> bool {
    s.notice_modal.is_some()
        || s.delete_project_confirm.is_some()
        || s.delete_work_item_confirm.is_some()
        || s.delete_output_confirm.is_some()
        || s.delete_asset_confirm.is_some()
        || s.delete_folder_confirm.is_some()
        || s.delete_multi_confirm.is_some()
        || s.delete_unlinked_outputs_confirm.is_some()
        || s.model_change_confirm.is_some()
        || s.restore_output_modal.is_some()
        || s.variations_modal.is_some()
        || s.new_project_modal_open
        || s.clear_outputs_modal_open
        || s.hf_confirm_delete.is_some()
        || s.hf_confirm_delete_variant.is_some()
        || s.preflight_modal.is_some()
        || s.tour_open
}

pub(crate) fn on_key(s: &mut State, ev: &KeyEvent, tx: &mut Tx) -> bool {
    if (ev.mods.cmd || ev.mods.ctrl)
        && matches!(&ev.key, Key::Text(ch) if ch.eq_ignore_ascii_case("s"))
    {
        if has_blocking_modal(s) {
            return true;
        }
        if s.active_menu == Some(MenuTab::Settings) {
            if s.settings_edit_mode == crate::workspace::ConfigEditMode::Advanced {
                s.apply_advanced_settings_json();
            } else {
                s.apply_simple_settings();
            }
            return true;
        }
        s.save_current_work();
        return true;
    }
    if (ev.mods.cmd || ev.mods.ctrl)
        && matches!(&ev.key, Key::Text(ch) if ch.eq_ignore_ascii_case("a"))
        && !has_blocking_modal(s)
        && tx.focused().is_none()
        && s.active_menu.is_none()
        && !s.is_renaming()
    {
        return s.select_all_in_focused_section();
    }
    if matches!(ev.key, Key::Delete | Key::Backspace)
        && !has_blocking_modal(s)
        && tx.focused().is_none()
        && s.active_menu.is_none()
        && !s.is_renaming()
    {
        if !s.selected_assets.is_empty() {
            s.request_delete_selected(crate::project::TreeSectionKind::Assets);
            return true;
        }
        if !s.selected_outputs.is_empty() {
            s.request_delete_selected(crate::project::TreeSectionKind::Outputs);
            return true;
        }
    }
    if ev.key == Key::Enter && s.is_renaming() && !has_blocking_modal(s) {
        let anchor = s.active_rename_nav_anchor();
        s.commit_active_rename();
        if !s.is_renaming()
            && let Some(node) = anchor
        {
            s.tree_nav_focus = Some(node.clone());
            if let Some((_, key)) = s.visible_tree_nodes().into_iter().find(|(n, _)| *n == node) {
                tx.focus_when_shown(key, false);
            }
        }
        return true;
    }
    if ev.key == Key::Function(2)
        && !has_blocking_modal(s)
        && s.active_menu.is_none()
        && !s.is_renaming()
    {
        return s.begin_rename_focused_tree_node_tx(tx);
    }
    if ev.key == Key::Escape {
        // Strictly matches the top-down z-order rendered in `src/ui/mod.rs`.
        if s.notice_modal.is_some() {
            s.notice_modal = None;
            return true;
        }
        if s.delete_project_confirm.is_some() {
            s.delete_project_confirm = None;
            return true;
        }
        if s.delete_work_item_confirm.is_some() {
            s.delete_work_item_confirm = None;
            return true;
        }
        if s.delete_output_confirm.is_some() {
            s.delete_output_confirm = None;
            return true;
        }
        if s.delete_asset_confirm.is_some() {
            s.delete_asset_confirm = None;
            return true;
        }
        if s.delete_folder_confirm.is_some() {
            s.delete_folder_confirm = None;
            return true;
        }
        if s.delete_multi_confirm.is_some() {
            s.delete_multi_confirm = None;
            return true;
        }
        if s.delete_unlinked_outputs_confirm.is_some() {
            s.delete_unlinked_outputs_confirm = None;
            return true;
        }
        if s.model_change_confirm.is_some() {
            s.model_change_confirm = None;
            return true;
        }
        if s.restore_output_modal.is_some() {
            s.restore_output_modal = None;
            return true;
        }
        if s.variations_modal.is_some() {
            s.close_variations_modal();
            return true;
        }
        if s.new_project_modal_open {
            s.close_new_project_modal();
            return true;
        }
        if s.clear_outputs_modal_open {
            s.clear_outputs_modal_open = false;
            return true;
        }
        if s.hf_confirm_delete.is_some() {
            s.hf_confirm_delete = None;
            return true;
        }
        if s.hf_confirm_delete_variant.is_some() {
            s.hf_confirm_delete_variant = None;
            return true;
        }
        if s.preflight_modal.is_some() {
            s.preflight_modal = None;
            return true;
        }
        if s.tour_open {
            s.finish_welcome_tour();
            return true;
        }
        if s.context_menu.is_some() {
            s.context_menu = None;
            return true;
        }
        if s.open_dropdown.is_some() {
            s.open_dropdown = None;
            s.cancel_queue_new_folder();
            return true;
        }
        if s.is_renaming() {
            s.cancel_active_rename();
            return true;
        }
        if s.active_menu.is_some() {
            s.active_menu = None;
            return true;
        }
        if !s.selected_assets.is_empty() || !s.selected_outputs.is_empty() {
            s.clear_multi_selection();
            return true;
        }
    }
    // Window-level fallback: allow arrow navigation of the workspace tree when nothing else
    // (such as a text input, modal, drawer, or dropdown) holds keyboard focus.
    tx.focused().is_none() && s.handle_workspace_tree_key(ev, tx)
}

fn main() {
    rune::set_app_id("dev.pdcollins.ligma");
    rune::run(AppSpec::<State> {
        min_size: Some((720.0, 480.0)),
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
        scenes: scenes::SCENES,
        ..AppSpec::new("ligma", (1120.0, 720.0), State::default, ui::view)
    });
}
