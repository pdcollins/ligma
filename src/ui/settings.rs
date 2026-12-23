//! Settings drawer: application preferences, Client/Server LAN networking,
//! hardware detection summary, and runtime dependency installer.

use rune::tok::{self, Theme, radius, type_};
use rune::{Color, Cursor, El, ScrollSpec, Tx, col, el, hairline, row, text, text_input};

use crate::config::{QueueBehavior, RestoreBehavior};
use crate::ui::widgets::{
    field_input, mode_segmented_toggle, primary_button, secondary_button, secondary_button_tx,
    section_header_with_help, simple_field_row, simple_toggle_row, tip,
};
use crate::workspace::ConfigEditMode;
use crate::{RemoteServerState, State};

pub(crate) fn settings_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let cfg_path_str = s.config_path.display().to_string();
    let linked_count = format!("{} linked", s.config.linked_projects.len());
    let danger = tok::accent(2, s.config.dark_mode);

    let mode_header = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(
            text("APPLICATION CONFIG")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(mode_segmented_toggle(
            "settings",
            s.settings_edit_mode,
            tips,
            t,
            accent,
            |s| {
                s.settings_edit_mode = ConfigEditMode::Simple;
                s.sync_settings_edits();
            },
            |s| {
                s.settings_edit_mode = ConfigEditMode::Advanced;
                s.sync_settings_edits();
            },
        ));

    let mut root = col()
        .key("settings-drawer")
        .w_full()
        .gap(12.0)
        .child(mode_header);

    if let Some(err) = &s.settings_json_error {
        root = root.child(
            row()
                .key("settings-config-error")
                .w_full()
                .padding(8.0)
                .radius(radius::SM)
                .fill(danger.alpha(0.15))
                .child(
                    text(err.clone())
                        .grow(1.0)
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(danger)
                        .wrap(),
                ),
        );
    }

    if s.settings_edit_mode == ConfigEditMode::Advanced {
        root = root
            .child(
                text_input(&s.settings_json_edit, type_::MONO_CAPTION)
                    .key("settings-json-editor")
                    .label("Application config JSON editor")
                    .return_inserts_newline(true)
                    .w_full()
                    .min_h(260.0)
                    .padding(10.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .color(t.text)
                    .on_edit(|s: &mut State| &mut s.settings_json_edit),
            )
            .child(
                row()
                    .w_full()
                    .gap(8.0)
                    .child(
                        tip(
                            primary_button(
                                "settings-json-apply",
                                "Apply JSON",
                                accent,
                                t.knob,
                                |s: &mut State| s.apply_advanced_settings_json(),
                            ),
                            tips,
                            "Validate and save the edited AppConfig JSON",
                        )
                        .grow(1.0),
                    )
                    .child(tip(
                        secondary_button(
                            "settings-json-reload",
                            "Reset",
                            t,
                            accent,
                            |s: &mut State| s.sync_settings_edits(),
                        ),
                        tips,
                        "Discard unsaved JSON edits and reload from current config",
                    )),
            );
    } else {
        root = root
            .child(
                col()
                    .w_full()
                    .padding(10.0)
                    .gap(8.0)
                    .radius(radius::MD)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .child(
                        tip(
                            row()
                                .w_full()
                                .justify_between()
                                .items_center()
                                .gap(10.0)
                                .child(
                                    col()
                                        .shrink()
                                        .gap(2.0)
                                        .child(text("Appearance").font(type_::LABEL).color(t.text))
                                        .child(
                                            text(if s.config.dark_mode {
                                                "Dark mode"
                                            } else {
                                                "Light mode"
                                            })
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary),
                                        ),
                                )
                                .child({
                                    let on = s.config.dark_mode;
                                    let knob = el()
                                        .key("theme-knob")
                                        .size(18.0, 18.0)
                                        .radius(9.0)
                                        .fill(t.knob)
                                        .shadow(0.0, 1.0, t.shadow)
                                        .absolute(if on { 20.0 } else { 2.0 }, 2.0);
                                    el().key("theme-switch")
                                        .role("switch")
                                        .label("Dark mode")
                                        .checked(on)
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .size(40.0, 22.0)
                                        .radius(11.0)
                                        .fill(if on { accent } else { t.control_off })
                                        .hover_fill(if on {
                                            accent.mix(Color::WHITE, 0.12)
                                        } else {
                                            t.control_off.mix(t.text, 0.12)
                                        })
                                        .motion(rune::tok::motion::SNAPPY)
                                        .on_press(|s: &mut State| {
                                            s.config.dark_mode = !s.config.dark_mode;
                                            s.settings_json_edit = rune::TextEdit::new(
                                                serde_json::to_string_pretty(&s.config)
                                                    .unwrap_or_default(),
                                            );
                                            s.status_text = if s.config.dark_mode {
                                                "Theme: Dark".to_owned()
                                            } else {
                                                "Theme: Light".to_owned()
                                            };
                                            s.spawn_save_config();
                                        })
                                        .child(knob)
                                }),
                            tips,
                            "Switch between dark and light UI themes",
                        ),
                    )
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "tooltips-switch",
                        "tooltips-knob",
                        "Enable Tooltips",
                        "Show helpful hover tooltips on buttons, work item nodes, and configuration fields",
                        s.config.enable_tooltips,
                        tips,
                        t,
                        accent,
                        |s: &mut State| {
                            s.config.enable_tooltips = !s.config.enable_tooltips;
                            s.settings_json_edit = rune::TextEdit::new(
                                serde_json::to_string_pretty(&s.config).unwrap_or_default(),
                            );
                            s.status_text = if s.config.enable_tooltips {
                                "Tooltips enabled".to_owned()
                            } else {
                                "Tooltips disabled".to_owned()
                            };
                            s.spawn_save_config();
                        },
                    ))
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "autosave-switch",
                        "autosave-knob",
                        "Autosave Project",
                        "Periodically saves project.json in the background after edits",
                        s.config.autosave_enabled,
                        tips,
                        t,
                        accent,
                        |s: &mut State| {
                            s.config.autosave_enabled = !s.config.autosave_enabled;
                            s.settings_json_edit = rune::TextEdit::new(
                                serde_json::to_string_pretty(&s.config).unwrap_or_default(),
                            );
                            if s.config.autosave_enabled && s.project_dirty {
                                s.schedule_autosave();
                            }
                            s.status_text = if s.config.autosave_enabled {
                                "Autosave enabled".to_owned()
                            } else {
                                "Autosave disabled".to_owned()
                            };
                            s.spawn_save_config();
                        },
                    ))
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "settings-preview-enabled",
                        "settings-preview-enabled-knob",
                        "Enable Previews",
                        "Show image/video previews in the right-hand Preview panel (can also be toggled from the Preview bar or right-click menu)",
                        s.config.preview_enabled,
                        tips,
                        t,
                        accent,
                        |s: &mut State| s.toggle_preview_enabled(),
                    ))
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "settings-confirm-asset-del",
                        "settings-confirm-asset-del-knob",
                        "Confirm Asset Delete",
                        "Ask for confirmation before deleting an imported asset copy from the project's assets/ folder",
                        s.config.confirm_delete_asset,
                        tips,
                        t,
                        accent,
                        |s: &mut State| {
                            s.config.confirm_delete_asset = !s.config.confirm_delete_asset;
                            s.settings_json_edit = rune::TextEdit::new(
                                serde_json::to_string_pretty(&s.config).unwrap_or_default(),
                            );
                            s.spawn_save_config();
                        },
                    ))
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "settings-confirm-output-del",
                        "settings-confirm-output-del-knob",
                        "Confirm Output Delete",
                        "Ask for confirmation before permanently deleting a generated output file from disk",
                        s.config.confirm_delete_output,
                        tips,
                        t,
                        accent,
                        |s: &mut State| {
                            s.config.confirm_delete_output = !s.config.confirm_delete_output;
                            s.settings_json_edit = rune::TextEdit::new(
                                serde_json::to_string_pretty(&s.config).unwrap_or_default(),
                            );
                            s.spawn_save_config();
                        },
                    ))
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "settings-confirm-model-change",
                        "settings-confirm-model-change-knob",
                        "Confirm Model Change",
                        "Warn before changing a work item or audio model that tuning parameters will be reset to the new model's defaults",
                        s.config.confirm_model_change_reset,
                        tips,
                        t,
                        accent,
                        |s: &mut State| {
                            s.config.confirm_model_change_reset =
                                !s.config.confirm_model_change_reset;
                            s.settings_json_edit = rune::TextEdit::new(
                                serde_json::to_string_pretty(&s.config).unwrap_or_default(),
                            );
                            s.spawn_save_config();
                        },
                    ))
                    .child(hairline(t.separator))
                    .child(
                        col()
                            .w_full()
                            .gap(4.0)
                            .child(
                                text("Restore Work Items Default")
                                    .font(type_::LABEL)
                                    .color(t.text),
                            )
                            .child(
                                row()
                                    .w_full()
                                    .flex_wrap()
                                    .gap(4.0)
                                    .child(restore_behavior_pill(
                                        "settings-restore-ask",
                                        RestoreBehavior::Ask,
                                        s.config.restore_behavior == RestoreBehavior::Ask,
                                        tips,
                                        t,
                                        accent,
                                    ))
                                    .child(restore_behavior_pill(
                                        "settings-restore-chain",
                                        RestoreBehavior::EntireChain,
                                        s.config.restore_behavior == RestoreBehavior::EntireChain,
                                        tips,
                                        t,
                                        accent,
                                    ))
                                    .child(restore_behavior_pill(
                                        "settings-restore-single",
                                        RestoreBehavior::SingleItem,
                                        s.config.restore_behavior == RestoreBehavior::SingleItem,
                                        tips,
                                        t,
                                        accent,
                                    )),
                            ),
                    )
                    .child(hairline(t.separator))
                    .child(
                        col()
                            .w_full()
                            .gap(4.0)
                            .child(text("Queue Behavior").font(type_::LABEL).color(t.text))
                            .child(
                                row()
                                    .w_full()
                                    .flex_wrap()
                                    .gap(4.0)
                                    .child(queue_behavior_pill(
                                        "settings-queue-batching",
                                        QueueBehavior::Batching,
                                        s.config.queue_behavior == QueueBehavior::Batching,
                                        tips,
                                        t,
                                        accent,
                                    ))
                                    .child(queue_behavior_pill(
                                        "settings-queue-continuous",
                                        QueueBehavior::Continuous,
                                        s.config.queue_behavior == QueueBehavior::Continuous,
                                        tips,
                                        t,
                                        accent,
                                    )),
                            )
                            .child(
                                text(match s.config.queue_behavior {
                                    QueueBehavior::Batching => {
                                        "Items added while running wait for the next Run Queue (better pipeline loading & reuse)."
                                    }
                                    QueueBehavior::Continuous => {
                                        "Items added after starting auto-run next locally or stream immediately to a LAN server (pipelines are not reused across runs)."
                                    }
                                })
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                            ),
                    )
                    .child(hairline(t.separator))
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(8.0)
                            .child(
                                col()
                                    .shrink()
                                    .gap(2.0)
                                    .child(
                                        text("Welcome Tour")
                                            .font(type_::LABEL)
                                            .color(t.text),
                                    )
                                    .child(
                                        text("Walk through setup, HF login, starter model & test project")
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary)
                                            .wrap(),
                                    ),
                            )
                            .child(tip(
                                secondary_button(
                                    "settings-launch-tour",
                                    "Launch Tour",
                                    t,
                                    accent,
                                    |s: &mut State| s.open_welcome_tour(),
                                ),
                                tips,
                                "Open the interactive Welcome Tour setup wizard",
                            )),
                    ),
            )
            .child(
                col()
                    .w_full()
                    .padding(10.0)
                    .gap(8.0)
                    .radius(radius::MD)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .child(simple_field_row(
                        "settings-autosave-secs",
                        "Autosave (sec)",
                        "Seconds to wait after edits before autosaving project.json (5–3600)",
                        &s.settings_autosave_interval_edit,
                        "30",
                        tips,
                        t,
                        |s| &mut s.settings_autosave_interval_edit,
                    ))
                    .child(simple_field_row(
                        "settings-hf-cache-dir",
                        "HF Cache Dir",
                        "Optional override for Hugging Face cache folder (blank uses ~/.cache/huggingface/hub)",
                        &s.settings_hf_cache_edit,
                        "~/.cache/huggingface",
                        tips,
                        t,
                        |s| &mut s.settings_hf_cache_edit,
                    ))
                    .child(tip(
                        primary_button(
                            "settings-simple-apply",
                            "Save Settings",
                            accent,
                            t.knob,
                            |s: &mut State| s.apply_simple_settings(),
                        )
                        .w_full(),
                        tips,
                        "Apply autosave interval and HF cache directory changes to config.json",
                    )),
            )
            .child(settings_networking_section(s, t, accent));
    }

    root.child(
        col()
            .key("settings-config-info")
            .w_full()
            .padding(10.0)
            .gap(6.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(text("Config file").font(type_::LABEL).color(t.text))
            .child(
                text(cfg_path_str)
                    .key("settings-config-path")
                    .w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(hairline(t.separator))
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .child(text("Projects").font(type_::LABEL).color(t.text))
                    .child(
                        text(linked_count)
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary),
                    ),
            ),
    )
    .child(settings_hardware_and_deps_section(s, t, accent))
}

fn restore_behavior_pill(
    key: &'static str,
    behavior: RestoreBehavior,
    active: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let help = match behavior {
        RestoreBehavior::Ask => {
            "Standalone outputs restore immediately in one click; chained outputs open a dialog asking whether to restore the entire chain or a single work item"
        }
        RestoreBehavior::EntireChain => {
            "Always restore the target work item plus all upstream work items in its chain"
        }
        RestoreBehavior::SingleItem => {
            "Always restore only the single work item wired to its original input files"
        }
    };
    tip(
        el().key(key)
            .role("radio")
            .checked(active)
            .label(behavior.label())
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(7.0)
            .py(3.0)
            .radius(4.0)
            .fill(if active { accent } else { t.control_track })
            .hover_fill(if active { accent } else { t.hover })
            .on_press(move |s: &mut State| {
                s.config.restore_behavior = behavior;
                s.settings_json_edit = rune::TextEdit::new(
                    serde_json::to_string_pretty(&s.config).unwrap_or_default(),
                );
                s.status_text = format!("Restore default: {}", behavior.label());
                s.spawn_save_config();
            })
            .child(
                text(behavior.label())
                    .font(type_::MONO_CAPTION)
                    .color(if active { Color::WHITE } else { t.text }),
            ),
        tips,
        help,
    )
}

fn queue_behavior_pill(
    key: &'static str,
    behavior: QueueBehavior,
    active: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let help = match behavior {
        QueueBehavior::Batching => {
            "Default: items added while a queue is running stay queued until you click Run Queue again. More efficient because ligma can group items by model to reuse loaded pipelines and run Vision/LLM expansion once per batch."
        }
        QueueBehavior::Continuous => {
            "Continuous: items added after the queue was started automatically begin generating as soon as the active local run finishes—or immediately bundle and stream to a connected LAN server. Trade-off: pipelines are not reused across run boundaries and newly added items cannot be grouped with already-running items."
        }
    };
    tip(
        el().key(key)
            .role("radio")
            .checked(active)
            .label(behavior.label())
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(7.0)
            .py(3.0)
            .radius(4.0)
            .fill(if active { accent } else { t.control_track })
            .hover_fill(if active { accent } else { t.hover })
            .on_press(move |s: &mut State| {
                s.config.queue_behavior = behavior;
                s.settings_json_edit = rune::TextEdit::new(
                    serde_json::to_string_pretty(&s.config).unwrap_or_default(),
                );
                s.status_text = format!("Queue behavior: {}", behavior.label());
                s.spawn_save_config();
            })
            .child(
                text(behavior.label())
                    .font(type_::MONO_CAPTION)
                    .color(if active { Color::WHITE } else { t.text }),
            ),
        tips,
        help,
    )
}

fn settings_networking_section(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    // --- 1. Server Mode Card ---
    let mut server_card = col()
        .key("settings-server-card")
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(simple_toggle_row(
            "server-mode-switch",
            "server-mode-knob",
            "Enable LAN Server",
            "Exposes ligma's execution API on your local network so another computer (like a laptop) can offload jobs here. Persisted across restarts.",
            s.config.server.enabled,
            tips,
            t,
            accent,
            |s: &mut State| s.toggle_server_mode(),
        ))
        .child(simple_field_row(
            "settings-server-name",
            "Server Name",
            "Friendly name broadcast on the local network (defaults to machine hostname)",
            &s.settings_server_name_edit,
            "Desktop GPU",
            tips,
            t,
            |s| &mut s.settings_server_name_edit,
        ))
        .child(simple_field_row(
            "settings-server-port",
            "LAN Port",
            "TCP port for the LAN HTTP API (default 47820; UDP discovery uses 47821)",
            &s.settings_server_port_edit,
            "47820",
            tips,
            t,
            |s| &mut s.settings_server_port_edit,
        ))
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    tip(
                        secondary_button(
                            "server-apply-btn",
                            "Apply Port/Name",
                            t,
                            accent,
                            |s: &mut State| s.apply_server_settings(),
                        ),
                        tips,
                        "Save server name and port (restarts LAN listener if Server Mode is enabled)",
                    )
                    .grow(1.0),
                )
                .child(
                    tip(
                        primary_button(
                            "server-init-lan-btn",
                            if s.lan_initializing {
                                "Initializing..."
                            } else {
                                "Initialize LAN"
                            },
                            accent,
                            t.knob,
                            |s: &mut State| s.spawn_initialize_lan_access(),
                        ),
                        tips,
                        "Checks local LAN IP, verifies port availability, and configures OS firewall rules (ufw/firewalld) for LAN API & discovery",
                    )
                    .grow(1.0),
                ),
        );

    if !s.config.server.auth_token.trim().is_empty() {
        let tok_for_copy = s.config.server.auth_token.clone();
        server_card = server_card.child(
            row()
                .key("server-auth-token-row")
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text("LAN Access Token")
                        .shrink()
                        .min_w(0.0)
                        .font(type_::LABEL)
                        .color(t.text)
                        .truncate(),
                )
                .child(
                    row()
                        .items_center()
                        .gap(6.0)
                        .child(tip(
                            secondary_button_tx(
                                "server-copy-token-btn",
                                "Copy",
                                t,
                                accent,
                                move |s: &mut State, tx: &mut Tx| {
                                    tx.copy(tok_for_copy.clone());
                                    s.status_text =
                                        "Copied LAN access token to clipboard".to_owned();
                                },
                            ),
                            tips,
                            "Copy the LAN server bearer token to your clipboard (paste into the client's Server Access Token field)",
                        ))
                        .child(tip(
                            secondary_button(
                                "server-regen-token-btn",
                                "Regenerate",
                                t,
                                accent,
                                |s: &mut State| s.regenerate_lan_auth_token(),
                            ),
                            tips,
                            "Generate a new random bearer token (connected LAN clients will need the updated token)",
                        )),
                ),
        );
    }

    if let Some(err) = &s.lan_server_error {
        server_card = server_card.child(
            text(err.clone())
                .key("server-error-text")
                .font(type_::MONO_CAPTION)
                .color(danger_color)
                .wrap(),
        );
    } else if let Some(srv) = &s.lan_server {
        let lan_url = s
            .lan_setup
            .lan_ips
            .first()
            .map(|ip| format!("http://{ip}:{}", srv.port))
            .unwrap_or_else(|| format!("http://0.0.0.0:{}", srv.port));
        let disc_note = if srv.discovery_active {
            format!("UDP discovery :{}", srv.discovery_port)
        } else {
            "manual IP connect".to_owned()
        };
        server_card = server_card.child(
            text(format!("Listening at {lan_url} ({disc_note})"))
                .key("server-listening-text")
                .font(type_::MONO_CAPTION)
                .color(ok_color)
                .wrap(),
        );
    } else if s.config.server.enabled {
        server_card = server_card.child(
            text(format!(
                "Server mode enabled on port {} (starts automatically on launch).",
                s.config.server.port
            ))
            .font(type_::MONO_CAPTION)
            .color(ok_color)
            .wrap(),
        );
    } else {
        server_card = server_card.child(
            text("Server mode is off (toggle on to accept LAN jobs).")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    }

    if s.lan_setup.checked {
        let setup_color = if s.lan_setup.port_bindable && s.lan_setup.firewall_ready {
            t.text_secondary
        } else {
            warn_color
        };
        server_card = server_card.child(
            text(s.lan_setup.summary.clone())
                .key("server-lan-setup-summary")
                .font(type_::MONO_CAPTION)
                .color(setup_color)
                .wrap(),
        );
        if let Some(cmd) = &s.lan_setup.manual_command {
            server_card = server_card.child(
                text(cmd.clone())
                    .font(type_::MONO_CAPTION)
                    .color(warn_color)
                    .wrap(),
            );
        }
    }

    // --- 2. Remote Servers (Client Offloading) Card ---
    let mut client_card = col()
        .key("settings-client-servers-card")
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    tip(
                        primary_button(
                            "lan-scan-btn",
                            if s.lan_scanning {
                                "Scanning LAN..."
                            } else {
                                "Scan Local Network"
                            },
                            accent,
                            t.knob,
                            |s: &mut State| s.spawn_discover_lan_servers(),
                        ),
                        tips,
                        "Broadcasts a LAN discovery probe to find computers running ligma in Server Mode",
                    )
                    .grow(1.0),
                )
                .child(tip(
                    secondary_button(
                        "lan-refresh-all-btn",
                        "Refresh",
                        t,
                        accent,
                        |s: &mut State| s.spawn_probe_all_remembered_servers(),
                    ),
                    tips,
                    "Re-check status, GPU info, dependencies, and installed models on all remembered servers",
                )),
        )
        .child(
            row()
                .w_full()
                .gap(6.0)
                .items_center()
                .child(
                    tip(
                        field_input(
                            "lan-manual-addr",
                            &s.client_manual_addr_edit,
                            "host:port (e.g. 192.168.1.50:47820)",
                            t,
                        )
                        .grow(1.0)
                        .on_edit(|s: &mut State| &mut s.client_manual_addr_edit),
                        tips,
                        "Manually enter a LAN server's IP/hostname and port (useful across VLANs, VPNs, or Tailscale)",
                    ),
                )
                .child(tip(
                    secondary_button(
                        "lan-manual-connect-btn",
                        "Connect",
                        t,
                        accent,
                        |s: &mut State| s.spawn_connect_manual_server(),
                    ),
                    tips,
                    "Connect to the entered server address and save it to remembered servers",
                )),
        )
        .child(tip(
            field_input(
                "lan-manual-token",
                &s.client_manual_token_edit,
                "Server Access Token (paste from server Settings)",
                t,
            )
            .w_full()
            .on_edit(|s: &mut State| &mut s.client_manual_token_edit),
            tips,
            "Bearer token copied from the remote server under Settings -> Client / Server Networking",
        ));

    // Discovered servers from the last LAN scan.
    if !s.discovered_servers.is_empty() {
        client_card = client_card.child(hairline(t.separator)).child(
            text(format!(
                "DISCOVERED ON LAN ({})",
                s.discovered_servers.len()
            ))
            .font(type_::SECTION)
            .color(t.text_secondary),
        );
        for (idx, disc) in s.discovered_servers.iter().enumerate() {
            let already_saved = s
                .config
                .remembered_servers
                .iter()
                .any(|r| r.id == disc.beacon.server_id);
            let disc_clone = disc.clone();
            client_card = client_card.child(
                row()
                    .key(format!("lan-discovered-{idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .padding(6.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(
                        col()
                            .shrink()
                            .gap(1.0)
                            .child(
                                text(format!(
                                    "{} ({}:{})",
                                    disc.beacon.server_name, disc.host, disc.port
                                ))
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                            )
                            .child(
                                text(disc.beacon.gpu_summary.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(tip(
                        el().key(format!("lan-disc-save-{idx}"))
                            .role("button")
                            .label(format!("Save server {}", disc.beacon.server_name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(4.0)
                            .radius(4.0)
                            .fill(accent)
                            .hover_fill(accent.mix(Color::WHITE, 0.14))
                            .on_press(move |s: &mut State| {
                                s.connect_discovered_server(disc_clone.clone());
                            })
                            .child(
                                text(if already_saved { "Update" } else { "Save" })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.knob),
                            ),
                        tips,
                        "Connect and save this LAN server so projects can select it in System Config",
                    )),
            );
        }
    }

    // Remembered servers list.
    client_card = client_card.child(hairline(t.separator)).child(
        text(format!(
            "REMEMBERED SERVERS ({})",
            s.config.remembered_servers.len()
        ))
        .font(type_::SECTION)
        .color(t.text_secondary),
    );

    if s.config.remembered_servers.is_empty() {
        client_card = client_card.child(
            text("No remembered servers yet. Scan your LAN or enter a host:port above.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for (idx, srv) in s.config.remembered_servers.iter().enumerate() {
            let (status_badge, badge_color, gpu_line) = match s.remote_server_states.get(&srv.id) {
                Some(RemoteServerState::Connected(info)) => {
                    let q_running = info
                        .queue
                        .iter()
                        .filter(|j| j.phase == crate::network::JobPhase::Running)
                        .count();
                    let q_queued = info
                        .queue
                        .iter()
                        .filter(|j| j.phase == crate::network::JobPhase::Queued)
                        .count();
                    let extra = match (q_running, q_queued) {
                        (0, 0) => String::new(),
                        (r, 0) => format!(" · {r} running"),
                        (0, q) => format!(" · {q} queued"),
                        (r, q) => format!(" · {r} running, {q} queued"),
                    };
                    (
                        "ONLINE",
                        ok_color,
                        format!("{}{extra}", info.hardware.summary()),
                    )
                }
                Some(RemoteServerState::Connecting) => {
                    ("...", warn_color, "Connecting...".to_owned())
                }
                Some(RemoteServerState::Offline(_)) => (
                    "OFFLINE",
                    danger_color,
                    if srv.last_gpu_summary.is_empty() {
                        "Unreachable".to_owned()
                    } else {
                        format!("Offline · {}", srv.last_gpu_summary)
                    },
                ),
                None => (
                    "SAVED",
                    t.text_secondary,
                    if srv.last_gpu_summary.is_empty() {
                        srv.address()
                    } else {
                        srv.last_gpu_summary.clone()
                    },
                ),
            };
            let srv_probe = srv.clone();
            let srv_forget_id = srv.id.clone();

            client_card = client_card.child(
                col()
                    .key(format!("remembered-server-{idx}"))
                    .w_full()
                    .padding(8.0)
                    .gap(4.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(format!("{} ({})", srv.display_name(), srv.address()))
                                    .shrink()
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                el().px(5.0)
                                    .py(1.0)
                                    .radius(3.0)
                                    .fill(badge_color.alpha(0.18))
                                    .child(
                                        text(status_badge)
                                            .font(type_::MONO_CAPTION)
                                            .color(badge_color),
                                    ),
                            ),
                    )
                    .child(
                        text(gpu_line)
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .wrap(),
                    )
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(tip(
                                el().key(format!("remembered-server-refresh-{idx}"))
                                    .role("button")
                                    .label(format!("Reconnect {}", srv.display_name()))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.control_track)
                                    .hover_fill(t.hover)
                                    .on_press(move |s: &mut State| {
                                        s.spawn_probe_remembered_server(srv_probe.clone());
                                    })
                                    .child(
                                        text("Reconnect / Refresh")
                                            .font(type_::MONO_CAPTION)
                                            .color(accent),
                                    ),
                                tips,
                                "Fetch live GPU, dependencies, installed models, and queue status from this server",
                            ))
                            .child(tip(
                                el().key(format!("remembered-server-forget-{idx}"))
                                    .role("button")
                                    .label(format!("Forget {}", srv.display_name()))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(danger_color.alpha(0.14))
                                    .hover_fill(danger_color.alpha(0.28))
                                    .on_press(move |s: &mut State| {
                                        s.forget_remembered_server(&srv_forget_id);
                                    })
                                    .child(
                                        text("Forget")
                                            .font(type_::MONO_CAPTION)
                                            .color(danger_color),
                                    ),
                                tips,
                                "Remove this server from remembered servers (projects using it will switch back to Local Machine)",
                            )),
                    ),
            );
        }
    }

    col()
        .w_full()
        .gap(10.0)
        .child(section_header_with_help(
            "CLIENT / SERVER NETWORKING",
            "networking",
            "Open Knowledge Base: Client / Server LAN Mode, Firewall & Bundling",
            tips,
            t,
            accent,
        ))
        .child(server_card)
        .child(client_card)
}

fn settings_hardware_and_deps_section(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    let hw_card = match &s.hardware {
        Some(hw) => {
            let features = format!(
                "{} · BF16: {} · FP8: {}",
                hw.tier.label(),
                if hw.supports_bf16 { "yes" } else { "no" },
                if hw.supports_fp8 { "yes" } else { "no" },
            );
            let mut card = col()
                .key("settings-hardware-card")
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, t.card_border)
                .child(text(hw.summary()).font(type_::LABEL).color(t.text).wrap())
                .child(
                    text(features)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                );
            if let Some((warn_title, warn_tip)) = hw.title_bar_warning() {
                card = card.child(
                    text(format!("! {warn_title}: {warn_tip}"))
                        .font(type_::MONO_CAPTION)
                        .color(danger_color)
                        .wrap(),
                );
            }
            card
        }
        None => col()
            .key("settings-hardware-card")
            .w_full()
            .padding(10.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                text("Detecting GPU and system memory...")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            ),
    };

    let mut deps_card = col()
        .key("settings-deps-card")
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border);

    let outdated_count = s.deps.outdated_count();
    let install_label = if s.deps.has_missing_required() || !s.deps.checked {
        "Install Required Dependencies".to_owned()
    } else if outdated_count > 0 {
        format!("Update Dependencies ({outdated_count})")
    } else if s.deps.has_missing_optional_python() {
        "Install Optional & Update Deps".to_owned()
    } else {
        "Reinstall / Update Dependencies".to_owned()
    };

    let install_btn = if s.dep_installing {
        tip(
            secondary_button(
                "deps-cancel-btn",
                "Cancel Install",
                t,
                danger_color,
                |s: &mut State| s.cancel_install_dependencies(),
            )
            .grow(3.0)
            .min_w(206.0)
            .max_w_full(),
            tips,
            "Stop the active dependency installation process",
        )
    } else {
        tip(
            primary_button(
                "deps-install-btn",
                install_label,
                accent,
                t.knob,
                |s: &mut State| s.spawn_install_dependencies(),
            )
            .grow(3.0)
            .min_w(206.0)
            .max_w_full(),
            tips,
            "Creates/updates .venv/ and installs or upgrades PyTorch, Diffusers (git HEAD), Transformers, Accelerate, Pillow, GGUF, OpenCV, ImageIO-FFmpeg, Audio I/O, PyAV, and optional MMAudio",
        )
    };

    let check_btn = if s.dep_checking {
        el().key("deps-recheck-btn")
            .role("button")
            .label("Checking dependencies and updates")
            .aria_disabled(true)
            .grow(1.0)
            .min_w(92.0)
            .max_w_full()
            .px(10.0)
            .py(6.0)
            .radius(radius::SM)
            .clip_rounded(radius::SM)
            .center()
            .fill(t.control_track)
            .border(1.0, t.card_border)
            .opacity(0.7)
            .child(
                text("Checking...")
                    .shrink()
                    .font(type_::LABEL)
                    .color(t.text_secondary)
                    .truncate(),
            )
    } else {
        tip(
            secondary_button("deps-recheck-btn", "Check", t, accent, |s: &mut State| {
                s.spawn_check_dependencies_with_updates(true);
                s.spawn_detect_hardware();
            })
            .grow(1.0)
            .min_w(92.0)
            .max_w_full(),
            tips,
            "Rescan installed Python packages, check PyPI & git upstreams for available updates, and refresh GPU hardware",
        )
    };

    deps_card = deps_card.child(
        row()
            .w_full()
            .flex_wrap()
            .gap(6.0)
            .items_center()
            .child(install_btn)
            .child(check_btn),
    );

    if !s.dep_install_status.is_empty() {
        deps_card = deps_card.child(
            text(s.dep_install_status.clone())
                .key("deps-install-status")
                .font(type_::MONO_CAPTION)
                .color(accent)
                .wrap(),
        );
    }

    if !s.dep_install_logs.is_empty() {
        let log_body = s.dep_install_logs.join("\n");
        deps_card = deps_card.child(
            col()
                .key("deps-install-log")
                .w_full()
                .max_h(130.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(
                    text(log_body)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    if !s.deps.checked {
        deps_card = deps_card.child(
            text("Checking Python .venv, PyTorch, Diffusers, and FFmpeg...")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for dep in &s.deps.items {
            let (badge, badge_color) = if dep.installed && dep.update_available.is_some() {
                ("UPDATE", accent)
            } else if dep.installed {
                ("OK", ok_color)
            } else if dep.required {
                ("MISSING", warn_color)
            } else {
                ("OPT", t.text_secondary)
            };
            let detail_line = match &dep.update_available {
                Some(latest) if dep.installed => format!("{} -> {latest}", dep.detail),
                _ => dep.detail.clone(),
            };
            let row_tip = match &dep.update_available {
                Some(latest) if dep.installed => format!(
                    "Update available ({latest}) — click Update Dependencies above. {}",
                    dep.tooltip
                ),
                _ => dep.tooltip.to_string(),
            };
            deps_card = deps_card.child(tip(
                row()
                    .key(format!("dep-row-{}", dep.id))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(
                        col()
                            .shrink()
                            .min_w(0.0)
                            .gap(1.0)
                            .child(
                                text(dep.name.as_ref())
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(detail_line)
                                    .font(type_::MONO_CAPTION)
                                    .color(if dep.update_available.is_some() && dep.installed {
                                        accent
                                    } else {
                                        t.text_secondary
                                    })
                                    .truncate(),
                            ),
                    )
                    .child(
                        el().key(format!("dep-badge-{}", dep.id))
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(badge_color.alpha(0.16))
                            .child(text(badge).font(type_::MONO_CAPTION).color(badge_color)),
                    ),
                tips,
                row_tip,
            ));
        }
    }

    col()
        .w_full()
        .gap(10.0)
        .child(section_header_with_help(
            "SYSTEM HARDWARE",
            "hardware",
            "Open Knowledge Base: Hardware, GPUs & VRAM Guide",
            tips,
            t,
            accent,
        ))
        .child(hw_card)
        .child(section_header_with_help(
            "RUNTIME DEPENDENCIES",
            "dependencies",
            "Open Knowledge Base: Dependencies & Libraries Explained",
            tips,
            t,
            accent,
        ))
        .child(deps_card)
}
