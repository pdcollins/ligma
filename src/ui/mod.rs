//! Top-level Rune UI shell composition and submodule wiring.

pub(crate) mod help;
pub(crate) mod hf_drawer;
pub(crate) mod modals;
pub(crate) mod preview;
pub(crate) mod projects;
pub(crate) mod settings;
pub(crate) mod widgets;
pub(crate) mod workspace;

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, Cx, Drag, El, Phase, ScrollSpec, Tx, col, el, hairline, icon, row, text,
};

use crate::hardware::HardwareProfile;
use crate::icons::ICON_APP_L;
use crate::ui::help::help_drawer_content;
use crate::ui::hf_drawer::hf_drawer_content;
use crate::ui::modals::{
    attach_character_shot_modal, clear_outputs_confirm_modal, context_menu_overlay,
    delete_asset_confirm_modal, delete_folder_confirm_modal, delete_multi_confirm_modal,
    delete_output_confirm_modal, delete_project_confirm_modal,
    delete_unlinked_outputs_confirm_modal, delete_work_item_confirm_modal,
    generate_variations_modal, hf_delete_confirm_modal, hf_delete_variant_confirm_modal,
    model_change_confirm_modal, new_project_modal, notice_modal, preflight_warning_modal,
    restore_output_modal, rewrite_character_shots_confirm_modal, welcome_tour_modal,
};
use crate::ui::preview::preview_panel_view;
use crate::ui::projects::projects_drawer_content;
use crate::ui::settings::settings_drawer_content;
use crate::ui::widgets::{panel_header, tip, vertical_divider};
use crate::ui::workspace::workspace_panel_view;
use crate::workspace::ConfigEditMode;
use crate::{
    MAX_DRAWER_W, MAX_SPLIT_FRAC, MENU_RAIL_W, MIN_DRAWER_W, MIN_SPLIT_FRAC, MenuTab,
    RemoteServerState, STATUS_BAR_H, State, TITLE_BAR_H,
};

pub(crate) fn view(s: &State, _: &mut Cx<State>) -> El {
    let dark = s.config.dark_mode;
    let tips = s.config.enable_tooltips;
    let t = tok::theme(dark);
    let sc = crate::ui::widgets::semantic_colors(dark);
    let accent = sc.accent;
    let warn_color = sc.warn;
    let danger_color = sc.danger;
    let ok_color = sc.ok;

    let mut warning_pills = row().items_center().gap(6.0);

    // Local LAN server indicator pill when Server Mode is active.
    if let Some(srv_handle) = &s.lan_server {
        let active_remote = s
            .coordinator_queue
            .iter()
            .filter(|j| j.owner.is_remote() && j.phase.is_active())
            .count();
        let pill_label = if active_remote > 0 {
            format!("LAN :{} · {} remote", srv_handle.port, active_remote)
        } else {
            format!("LAN :{}", srv_handle.port)
        };
        let lan_url = s
            .lan_setup
            .lan_ips
            .first()
            .map(|ip| format!("http://{ip}:{}", srv_handle.port))
            .unwrap_or_else(|| format!("0.0.0.0:{}", srv_handle.port));
        warning_pills = warning_pills.child(tip(
            el().key("title-lan-server-badge")
                .role("button")
                .label(pill_label.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(4.0)
                .fill(ok_color.alpha(0.18))
                .hover_fill(ok_color.alpha(0.30))
                .border(1.0, ok_color.alpha(0.45))
                .on_press(|s: &mut State| {
                    s.active_menu = Some(MenuTab::Settings);
                    s.settings_edit_mode = ConfigEditMode::Simple;
                })
                .child(text(pill_label).font(type_::MONO_CAPTION).color(ok_color)),
            tips,
            format!("Server Mode active at {lan_url} — accepting LAN client jobs alongside local runs. Click to open Settings."),
        ));
    }

    // Remote execution target badge + target-aware hardware & dependency warnings.
    let mut skip_hw_deps_warnings = false;
    if let Some((srv, st)) = s.selected_remote_server() {
        match st {
            Some(RemoteServerState::Connected(info)) => {
                let badge = format!("Server: {}", srv.display_name());
                let badge_tip = format!(
                    "Project runs remotely on {} ({}:{}) — {}. Title bar warnings and preflight checks reflect this server.",
                    srv.display_name(),
                    srv.host,
                    srv.port,
                    info.hardware.summary()
                );
                warning_pills = warning_pills.child(tip(
                    el().key("title-remote-target-badge")
                        .role("button")
                        .label(badge.clone())
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(accent.alpha(0.18))
                        .hover_fill(accent.alpha(0.30))
                        .border(1.0, accent.alpha(0.45))
                        .on_press(|s: &mut State| {
                            s.active_menu = Some(MenuTab::Settings);
                            s.settings_edit_mode = ConfigEditMode::Simple;
                        })
                        .child(text(badge).font(type_::MONO_CAPTION).color(accent)),
                    tips,
                    badge_tip,
                ));
            }
            Some(RemoteServerState::Connecting) => {
                skip_hw_deps_warnings = true;
                warning_pills = warning_pills.child(tip(
                    el().key("title-remote-connecting")
                        .px(8.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(warn_color.alpha(0.18))
                        .border(1.0, warn_color.alpha(0.45))
                        .child(
                            text(format!("Connecting: {}...", srv.display_name()))
                                .font(type_::MONO_CAPTION)
                                .color(warn_color),
                        ),
                    tips,
                    format!("Probing remote server {}:{}...", srv.host, srv.port),
                ));
            }
            _ => {
                skip_hw_deps_warnings = true;
                let badge = format!("Server Offline: {}", srv.display_name());
                let err_detail = match st {
                    Some(RemoteServerState::Offline(e)) => e.clone(),
                    _ => "not connected yet".to_owned(),
                };
                warning_pills = warning_pills.child(tip(
                    el().key("title-remote-offline-warning")
                        .role("button")
                        .label(badge.clone())
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(danger_color.alpha(0.18))
                        .hover_fill(danger_color.alpha(0.30))
                        .border(1.0, danger_color.alpha(0.45))
                        .on_press(|s: &mut State| {
                            s.active_menu = Some(MenuTab::Settings);
                            s.settings_edit_mode = ConfigEditMode::Simple;
                        })
                        .child(
                            text(format!("! {badge}"))
                                .font(type_::MONO_CAPTION)
                                .color(danger_color),
                        ),
                    tips,
                    format!(
                        "Selected execution server {} ({}:{}) is offline ({err_detail}). Click to reconnect in Settings.",
                        srv.display_name(),
                        srv.host,
                        srv.port
                    ),
                ));
            }
        }
    }

    if !skip_hw_deps_warnings {
        let remote_prefix = s
            .connected_remote_info()
            .map(|(srv, _)| format!("[{}] ", srv.display_name()))
            .unwrap_or_default();

        if let Some((badge, badge_tip)) = s
            .effective_hardware()
            .and_then(HardwareProfile::title_bar_warning)
        {
            warning_pills = warning_pills.child(tip(
                el().key("title-hw-warning")
                    .role("button")
                    .label(badge.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(danger_color.alpha(0.18))
                    .hover_fill(danger_color.alpha(0.30))
                    .border(1.0, danger_color.alpha(0.45))
                    .on_press(|s: &mut State| s.open_kb_article("hardware"))
                    .child(
                        text(format!("! {remote_prefix}{badge}"))
                            .font(type_::MONO_CAPTION)
                            .color(danger_color),
                    ),
                tips,
                format!("{remote_prefix}{badge_tip}"),
            ));
        }
        if let Some((badge, badge_tip)) = s.effective_deps().title_bar_warning() {
            warning_pills = warning_pills.child(tip(
                el().key("title-deps-warning")
                    .role("button")
                    .label(badge.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(warn_color.alpha(0.18))
                    .hover_fill(warn_color.alpha(0.30))
                    .border(1.0, warn_color.alpha(0.45))
                    .on_press(|s: &mut State| {
                        s.active_menu = Some(MenuTab::Settings);
                        s.settings_edit_mode = ConfigEditMode::Simple;
                    })
                    .child(
                        text(format!("! {remote_prefix}{badge}"))
                            .font(type_::MONO_CAPTION)
                            .color(warn_color),
                    ),
                tips,
                format!("{remote_prefix}{badge_tip}"),
            ));
        }
    }

    let title_bar = row()
        .key("title-bar")
        .w_full()
        .h(TITLE_BAR_H)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .fill(t.card)
        .child(el().w(12.0))
        .child(
            row()
                .shrink()
                .min_w(0.0)
                .items_center()
                .gap(8.0)
                .child(icon(&ICON_APP_L, 20.0).key("app-logo-icon"))
                .child(
                    text(s.title_text())
                        .key("title-bar-text")
                        .shrink()
                        .min_w(0.0)
                        .font(type_::TITLE)
                        .color(t.text)
                        .truncate(),
                ),
        )
        .child(warning_pills.shrink().min_w(0.0));

    let mut menu_bar = col()
        .key("menu-bar")
        .role("tablist")
        .w(MENU_RAIL_W)
        .h_full()
        .py(8.0)
        .gap(6.0)
        .items_center()
        .fill(t.card);

    for tab in MenuTab::TOP {
        menu_bar = menu_bar.child(menu_rail_button(
            tab,
            s.active_menu == Some(tab),
            tips,
            t,
            accent,
        ));
    }
    menu_bar = menu_bar.child(el().grow(1.0)).child(menu_rail_button(
        MenuTab::Help,
        s.active_menu == Some(MenuTab::Help),
        tips,
        t,
        accent,
    ));

    let workspace_panel = workspace_panel_view(s, t, accent);
    let preview_panel = preview_panel_view(s, t, accent);

    let main_split = row()
        .key("main-split")
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .min_h(0.0)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[2] > 1.0 {
                s.main_split_w = rect[2];
            }
        })
        .child(workspace_panel)
        .child(workspace_split_handle(t, accent))
        .child(preview_panel);

    let mut body = row()
        .key("shell-body")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(menu_bar)
        .child(vertical_divider(t.separator));

    if let Some(tab) = s.active_menu {
        body = body
            .child(menu_drawer(s, tab, t, accent))
            .child(drawer_resize_handle(t, accent));
    }

    body = body.child(main_split);

    let status_bar = row()
        .key("status-bar")
        .w_full()
        .h(STATUS_BAR_H)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .fill(t.card)
        .child(
            text(s.status_text.clone())
                .key("status-bar-text")
                .shrink()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        )
        .child(
            text(if s.project_dirty {
                "unsaved"
            } else if s.active_project.is_some() && s.config.autosave_enabled {
                "autosave on"
            } else {
                ""
            })
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary),
        );

    let mut root = col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(t.bg)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[2] > 10.0 && rect[3] > 10.0 {
                s.window_size = (rect[2], rect[3]);
            }
        })
        .child(title_bar)
        .child(hairline(t.separator))
        .child(body)
        .child(hairline(t.separator))
        .child(status_bar);

    if let Some((title, msg)) = &s.notice_modal {
        root = root.child(notice_modal(title, msg, t, accent));
    } else if let Some(confirm) = &s.delete_project_confirm {
        root = root.child(delete_project_confirm_modal(
            confirm,
            s.config.dark_mode,
            tips,
            t,
            accent,
        ));
    } else if let Some(confirm) = &s.delete_work_item_confirm {
        root = root.child(delete_work_item_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(confirm) = &s.delete_output_confirm {
        root = root.child(delete_output_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(confirm) = &s.delete_asset_confirm {
        root = root.child(delete_asset_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(confirm) = &s.delete_folder_confirm {
        root = root.child(delete_folder_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(confirm) = &s.delete_multi_confirm {
        root = root.child(delete_multi_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(confirm) = &s.delete_unlinked_outputs_confirm {
        root = root.child(delete_unlinked_outputs_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(confirm) = &s.rewrite_character_shots_confirm {
        root = root.child(rewrite_character_shots_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(modal) = &s.attach_character_shot_modal {
        root = root.child(attach_character_shot_modal(s, modal, t, accent));
    } else if let Some(confirm) = &s.model_change_confirm {
        root = root.child(model_change_confirm_modal(
            confirm,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(modal) = &s.restore_output_modal {
        root = root.child(restore_output_modal(modal, t, accent));
    } else if let Some(modal) = &s.variations_modal {
        root = root.child(generate_variations_modal(s, modal, t, accent));
    } else if s.new_project_modal_open {
        root = root.child(new_project_modal(s, t, accent));
    } else if s.clear_outputs_modal_open {
        root = root.child(clear_outputs_confirm_modal(s, t, accent));
    } else if let Some(model) = &s.hf_confirm_delete {
        root = root.child(hf_delete_confirm_modal(
            model,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(req) = &s.hf_confirm_delete_variant {
        root = root.child(hf_delete_variant_confirm_modal(
            req,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(pf) = &s.preflight_modal {
        root = root.child(preflight_warning_modal(
            pf,
            s.config.dark_mode,
            tips,
            t,
            accent,
        ));
    } else if s.tour_open {
        root = root.child(welcome_tour_modal(s, t, accent));
    } else if let Some(menu) = &s.context_menu {
        root = root.child(context_menu_overlay(s, menu, t, accent));
    }

    root
}

fn workspace_split_handle(t: Theme, accent: Color) -> El {
    el().key("workspace-split-handle")
        .label("Resize workspace and preview panels")
        .w(5.0)
        .h_full()
        .center()
        .cursor(Cursor::ResizeColumn)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.workspace_split_frac,
                Phase::Move | Phase::Up => {
                    let denom = s.main_split_w.max(200.0);
                    s.workspace_split_frac =
                        (drag.data + drag.dx / denom).clamp(MIN_SPLIT_FRAC, MAX_SPLIT_FRAC);
                }
            },
        )
        .child(el().w(1.0).h_full().fill(t.separator))
}

fn drawer_resize_handle(t: Theme, accent: Color) -> El {
    el().key("drawer-resize-handle")
        .label("Resize sidebar")
        .w(5.0)
        .h_full()
        .center()
        .cursor(Cursor::ResizeColumn)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.drawer_width,
                Phase::Move | Phase::Up => {
                    let max_w =
                        (s.window_size.0 - MENU_RAIL_W - 360.0).clamp(MIN_DRAWER_W, MAX_DRAWER_W);
                    s.drawer_width = (drag.data + drag.dx).clamp(MIN_DRAWER_W, max_w);
                }
            },
        )
        .child(el().w(1.0).h_full().fill(t.separator))
}

fn menu_rail_button(tab: MenuTab, active: bool, tips: bool, t: Theme, accent: Color) -> El {
    let icon_color = if active { accent } else { t.text_secondary };
    let glyph = match tab.icon() {
        Some(ic) => icon(ic, 18.0).color(icon_color),
        None => text("HF").font(type_::SECTION).color(icon_color),
    };
    let tooltip = match tab {
        MenuTab::Settings => {
            "Settings (theme, tooltips, autosave, hardware info, one-click dependency installer, AppConfig JSON)"
        }
        MenuTab::Projects => "Projects (create, open, save, and switch linked projects)",
        MenuTab::HuggingFace => "Hugging Face (account auth, local model cache, search & download)",
        MenuTab::Help => {
            "Knowledge Base & Documentation (models, diffusion concepts, local LLMs, hardware & settings wiki)"
        }
    };
    let mut btn = tip(
        el().key(tab.key())
            .role("tab")
            .label(tab.label())
            .a11y_selected(active)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .size(34.0, 34.0)
            .radius(radius::SM)
            .center()
            .fill(if active { t.hover } else { t.card.alpha(0.0) })
            .hover_fill(t.hover)
            .press_fill(t.press)
            .motion(motion::SNAPPY)
            .on_press(move |s: &mut State| s.toggle_menu(tab))
            .child(glyph),
        tips,
        tooltip,
    );

    if active {
        btn = btn.child(
            el().key("menu-active-indicator")
                .size(2.5, 18.0)
                .radius(1.25)
                .fill(accent)
                .absolute(0.0, 8.0),
        );
    }

    btn
}

fn menu_drawer(s: &State, tab: MenuTab, t: Theme, accent: Color) -> El {
    let content = match tab {
        MenuTab::Settings => settings_drawer_content(s, t, accent),
        MenuTab::Projects => projects_drawer_content(s, t, accent),
        MenuTab::HuggingFace => hf_drawer_content(s, t, accent),
        MenuTab::Help => help_drawer_content(s, t, accent),
    };

    let eff_drawer_w = s.drawer_width.clamp(
        MIN_DRAWER_W,
        (s.window_size.0 - MENU_RAIL_W - 360.0).clamp(MIN_DRAWER_W, MAX_DRAWER_W),
    );

    col()
        .key("menu-drawer")
        .w(eff_drawer_w)
        .h_full()
        .min_h(0.0)
        .fill(t.card)
        .child(panel_header(tab.label(), t))
        .child(hairline(t.separator))
        .child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .padding(14.0)
                .gap(12.0)
                .child(content),
        )
}
