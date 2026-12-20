//! Hugging Face drawer: keychain/env auth, Hub search, downloads, and local cache management.

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Align, Color, Cursor, Drag, El, Phase, PointerPress, Tx, col, el, hairline, row, secret_input,
    text,
};

use crate::hardware::HardwareTier;
use crate::hf::auth::HfAuthState;
use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::hf::hub::{self, DownloadState};
use crate::hf::suggested::{self, SuggestedTierFilter};
use crate::ui::widgets::{field_input, primary_button, secondary_button, tip};
use crate::{
    ContextMenuState, ContextMenuTarget, DELETE_COL_W, MAX_SIZE_COL_W, MIN_SIZE_COL_W, State,
};

pub(crate) fn hf_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let auth_card = match &s.hf_auth {
        HfAuthState::SignedIn { username, source } => col()
            .key("hf-auth-card")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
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
                                text(format!("Signed in as {username}"))
                                    .key("hf-auth-status")
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(format!("Source: {}", source.label()))
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    )
                    .child(tip(
                        secondary_button(
                            "hf-logout-btn",
                            "Sign Out",
                            t,
                            accent,
                            |s: &mut State| s.spawn_hf_logout(),
                        ),
                        tips,
                        "Remove stored Hugging Face token from OS keychain",
                    )),
            ),
        HfAuthState::SigningIn => col()
            .key("hf-auth-card")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, accent.alpha(0.6))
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
                                text("Waiting for browser sign-in...")
                                    .key("hf-auth-status")
                                    .font(type_::LABEL)
                                    .color(t.text),
                            )
                            .child(
                                text("Complete Hugging Face authorization in your browser to finish signing in.")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .wrap(),
                            ),
                    )
                    .child(tip(
                        secondary_button(
                            "hf-oauth-cancel-btn",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.cancel_hf_oauth_login(),
                        ),
                        tips,
                        "Cancel the pending Hugging Face browser sign-in",
                    )),
            ),
        HfAuthState::Verifying => col()
            .key("hf-auth-card")
            .w_full()
            .padding(10.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                text("Verifying Hugging Face credentials...")
                    .key("hf-auth-status")
                    .font(type_::BODY)
                    .color(t.text_secondary),
            ),
        HfAuthState::SignedOut | HfAuthState::Error(_) => {
            let mut card = col()
                .key("hf-auth-card")
                .w_full()
                .padding(10.0)
                .gap(8.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, t.card_border)
                .child(
                    text("Not signed in")
                        .key("hf-auth-status")
                        .font(type_::LABEL)
                        .color(t.text),
                );
            if let HfAuthState::Error(err) = &s.hf_auth {
                card = card.child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(tok::accent(2, s.config.dark_mode))
                        .wrap(),
                );
            }
            card = card
                .child(
                    text("Sign in with Hugging Face in your browser to download gated models (stored securely in your OS keychain).")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    tip(
                        primary_button(
                            "hf-oauth-signin-btn",
                            "Sign in with Hugging Face",
                            accent,
                            t.knob,
                            |s: &mut State| s.spawn_hf_oauth_login(),
                        )
                        .w_full(),
                        tips,
                        "Sign in seamlessly via Hugging Face OAuth 2.0 (PKCE) in your browser",
                    ),
                )
                .child(
                    row()
                        .w_full()
                        .flex_wrap()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().key("hf-token-fallback-toggle")
                                .role("button")
                                .label("Toggle manual Hugging Face access token entry")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .py(4.0)
                                .on_press(|s: &mut State| {
                                    s.hf_show_token_fallback = !s.hf_show_token_fallback;
                                })
                                .child(
                                    text(if s.hf_show_token_fallback {
                                        "Hide token paste ▾"
                                    } else {
                                        "Or paste token ▸"
                                    })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                                ),
                        )
                        .child(tip(
                            secondary_button(
                                "hf-create-account-btn",
                                "Create Account",
                                t,
                                accent,
                                |s: &mut State| s.open_hf_signup_in_browser(),
                            ),
                            tips,
                            "Open https://huggingface.co/join in your browser to create a free Hugging Face account",
                        )),
                );

            if s.hf_show_token_fallback {
                card = card
                    .child(
                        secret_input(&s.hf_token_input, type_::BODY)
                            .key("hf-token-input")
                            .label("Hugging Face access token")
                            .placeholder("Paste hf_... read token", t.text_secondary)
                            .w_full()
                            .px(8.0)
                            .py(6.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .color(t.text)
                            .on_secret_edit(|s: &mut State| &mut s.hf_token_input)
                            .on_submit(|s: &mut State, _tx: &mut Tx| s.submit_hf_login()),
                    )
                    .child(
                        row()
                            .w_full()
                            .flex_wrap()
                            .gap(6.0)
                            .child(
                                tip(
                                    primary_button(
                                        "hf-login-btn",
                                        "Sign In",
                                        accent,
                                        t.knob,
                                        |s: &mut State| s.submit_hf_login(),
                                    ),
                                    tips,
                                    "Verify this Hugging Face access token and store it securely in your OS keychain",
                                )
                                .grow(1.0),
                            )
                            .child(tip(
                                secondary_button(
                                    "hf-browser-signin-btn",
                                    "Create Token",
                                    t,
                                    accent,
                                    |s: &mut State| s.open_hf_signin_in_browser(),
                                ),
                                tips,
                                "Open Hugging Face in your browser to manually create a read-only access token",
                            )),
                    );
            }
            card
        }
    };

    let refresh_btn = if s.hf_cache_scanning {
        el().key("hf-cache-refresh")
            .role("button")
            .label("Scanning Hugging Face cache")
            .aria_disabled(true)
            .w(84.0)
            .h(26.0)
            .radius(radius::SM)
            .center()
            .fill(t.bg)
            .border(1.0, t.card_border)
            .opacity(0.7)
            .child(
                text("Syncing...")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
    } else {
        tip(
            secondary_button("hf-cache-refresh", "Refresh", t, accent, |s: &mut State| {
                s.spawn_scan_hf_cache()
            })
            .w(84.0)
            .h(26.0),
            tips,
            "Rescan the local Hugging Face hub cache for downloaded models and disk sizes",
        )
    };

    let mut cache_section = col().key("hf-cache-section").w_full().gap(8.0).child(
        row()
            .w_full()
            .justify_between()
            .items_center()
            .gap(8.0)
            .child(
                text("DOWNLOADED MODELS")
                    .shrink()
                    .min_w(0.0)
                    .font(type_::SECTION)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(refresh_btn),
    );
    if let Some((srv, _)) = s.selected_remote_server() {
        cache_section = cache_section.child(
            el().key("hf-remote-cache-note")
                .w_full()
                .padding(8.0)
                .radius(radius::SM)
                .fill(accent.alpha(0.10))
                .border(1.0, accent.alpha(0.35))
                .child(
                    text(format!(
                        "Note: Downloads here save to this machine's local HF cache. Jobs targeting LAN server `{}` use models installed on that server.",
                        srv.display_name()
                    ))
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
                ),
        );
    }

    for category in ModelCategory::PRIMARY {
        cache_section = cache_section.child(hf_category_group(
            category,
            &s.hf_cached_models,
            s.hf_size_col_w,
            s.config.dark_mode,
            tips,
            t,
            accent,
        ));
    }
    if s.hf_cached_models
        .iter()
        .any(|m| m.category == ModelCategory::Other)
    {
        cache_section = cache_section.child(hf_category_group(
            ModelCategory::Other,
            &s.hf_cached_models,
            s.hf_size_col_w,
            s.config.dark_mode,
            tips,
            t,
            accent,
        ));
    }

    let search_section = hf_search_section(s, t, accent);
    let suggested_section = hf_suggested_section(s, t, accent);

    col()
        .key("hf-drawer")
        .w_full()
        .gap(12.0)
        .child(
            text("AUTHENTICATION")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(auth_card)
        .child(search_section)
        .child(suggested_section)
        .child(cache_section)
}

fn hf_suggested_section(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let detected_hw = s.effective_hardware();
    let detected_tier = detected_hw.map(|hw| hw.tier);
    let auto_tip = match detected_hw {
        Some(hw) => format!(
            "Show open-weight models matching your hardware: {}",
            hw.tier.label()
        ),
        None => "Match your detected hardware tier automatically (no HF login required)".to_owned(),
    };

    let tier_bar = row()
        .key("hf-suggested-tiers")
        .w_full()
        .flex_wrap()
        .gap(4.0)
        .child(hf_suggested_pill(
            "hf-suggested-none",
            "None",
            SuggestedTierFilter::None,
            s.hf_suggested_filter == SuggestedTierFilter::None,
            tips,
            "Hide suggested models",
            t,
            accent,
        ))
        .child(hf_suggested_pill(
            "hf-suggested-auto",
            "Auto",
            SuggestedTierFilter::Auto,
            s.hf_suggested_filter == SuggestedTierFilter::Auto,
            tips,
            auto_tip,
            t,
            accent,
        ))
        .child(hf_suggested_pill(
            "hf-suggested-cpu",
            "CPU",
            SuggestedTierFilter::Tier(HardwareTier::Unsupported),
            s.hf_suggested_filter == SuggestedTierFilter::Tier(HardwareTier::Unsupported),
            tips,
            "Starter open-weight models for CPU-only systems",
            t,
            accent,
        ))
        .child(hf_suggested_pill(
            "hf-suggested-low",
            "<10G",
            SuggestedTierFilter::Tier(HardwareTier::LowVram),
            s.hf_suggested_filter == SuggestedTierFilter::Tier(HardwareTier::LowVram),
            tips,
            "Starter open-weight models for Low VRAM (<10 GB) GPUs",
            t,
            accent,
        ))
        .child(hf_suggested_pill(
            "hf-suggested-mid",
            "10–16G",
            SuggestedTierFilter::Tier(HardwareTier::MidVram),
            s.hf_suggested_filter == SuggestedTierFilter::Tier(HardwareTier::MidVram),
            tips,
            "Starter open-weight models for Mid VRAM (10–16 GB) GPUs",
            t,
            accent,
        ))
        .child(hf_suggested_pill(
            "hf-suggested-high",
            "20–24G",
            SuggestedTierFilter::Tier(HardwareTier::HighVram),
            s.hf_suggested_filter == SuggestedTierFilter::Tier(HardwareTier::HighVram),
            tips,
            "Starter open-weight models for High VRAM (20–24 GB) GPUs",
            t,
            accent,
        ))
        .child(hf_suggested_pill(
            "hf-suggested-workstation",
            "32G+",
            SuggestedTierFilter::Tier(HardwareTier::Workstation),
            s.hf_suggested_filter == SuggestedTierFilter::Tier(HardwareTier::Workstation),
            tips,
            "Starter open-weight models for Workstation (32+ GB) GPUs",
            t,
            accent,
        ));

    let mut section = col()
        .key("hf-suggested-section")
        .w_full()
        .gap(8.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text("SUGGESTED MODELS")
                        .shrink()
                        .font(type_::SECTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(
                    text("No login needed")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(tier_bar);

    let Some(active_tier) = suggested::resolve_suggested_tier(s.hf_suggested_filter, detected_tier)
    else {
        return section;
    };

    let tier_caption = match (s.hf_suggested_filter, detected_hw) {
        (SuggestedTierFilter::Auto, Some(hw)) => {
            format!("Detected: {} · {}", hw.tier.label(), hw.summary())
        }
        (SuggestedTierFilter::Auto, None) => {
            "Hardware not detected yet — showing CPU-only picks".to_owned()
        }
        _ => format!("Hardware tier: {}", active_tier.label()),
    };

    section = section.child(
        text(tier_caption)
            .key("hf-suggested-caption")
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
    );

    let models = suggested::suggested_models_for_tier(active_tier);
    let mut list = col().key("hf-suggested-list").w_full().gap(6.0);

    for (idx, item) in models.iter().enumerate() {
        let cached = s.is_model_cached(item.repo_id);
        let incomplete = s.is_model_incomplete(item.repo_id);
        let downloading_this = s.hf_download.active_repo() == Some(item.repo_id);
        let repo_for_dl = item.repo_id.to_owned();
        let repo_for_ctx = item.repo_id.to_owned();

        let right_control = if cached {
            text("Cached")
                .font(type_::MONO_CAPTION)
                .color(tok::accent(4, s.config.dark_mode))
        } else if downloading_this {
            text("Active").font(type_::MONO_CAPTION).color(accent)
        } else {
            let btn_label = if incomplete { "Resume" } else { "Get" };
            el().key(format!("hf-suggested-download-{idx}"))
                .role("button")
                .label(format!("{btn_label} {}", item.repo_id))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(10.0)
                .py(4.0)
                .radius(radius::SM)
                .center()
                .fill(accent)
                .hover_fill(accent.mix(Color::WHITE, 0.14))
                .press_fill(accent.mix(Color::BLACK, 0.14))
                .motion(motion::SNAPPY)
                .on_press(move |s: &mut State| s.spawn_hf_download(repo_for_dl.clone()))
                .child(text(btn_label).font(type_::MONO_CAPTION).color(t.knob))
        };

        let meta_text = format!(
            "{} · {} · {}",
            item.category_badge(),
            item.summary,
            item.size_hint
        );

        list = list.child(tip(
            row()
                .key(format!("hf-suggested-item-{idx}"))
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.bg)
                .border(1.0, t.card_border)
                .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                    s.open_dropdown = None;
                    s.context_menu = Some(ContextMenuState {
                        target: ContextMenuTarget::HfModel {
                            repo_id: repo_for_ctx.clone(),
                            cached_model: None,
                        },
                        x: pos.x,
                        y: pos.y,
                    });
                })
                .child(
                    col()
                        .shrink()
                        .gap(2.0)
                        .child(
                            text(item.repo_id)
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(meta_text)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                        ),
                )
                .child(right_control),
            tips,
            format!(
                "Open-weight model (no HF login required). Right-click `{}` to view on Hugging Face.",
                item.repo_id
            ),
        ));
    }

    section.child(list)
}

#[allow(clippy::too_many_arguments)]
fn hf_suggested_pill(
    key: &'static str,
    label: &'static str,
    filter: SuggestedTierFilter,
    selected: bool,
    tips: bool,
    tooltip: impl Into<String>,
    t: Theme,
    accent: Color,
) -> El {
    tip(
        el().key(key)
            .role("tab")
            .label(label)
            .a11y_selected(selected)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(8.0)
            .py(4.0)
            .radius(radius::SM)
            .fill(if selected { accent } else { t.bg })
            .hover_fill(if selected {
                accent.mix(Color::WHITE, 0.14)
            } else {
                t.hover
            })
            .press_fill(if selected {
                accent.mix(Color::BLACK, 0.14)
            } else {
                t.press
            })
            .border(1.0, if selected { accent } else { t.card_border })
            .hover_border(accent.alpha(0.65))
            .motion(motion::SNAPPY)
            .on_press(move |s: &mut State| s.hf_suggested_filter = filter)
            .child(text(label).font(type_::MONO_CAPTION).color(if selected {
                t.knob
            } else {
                t.text_secondary
            })),
        tips,
        tooltip,
    )
}

fn hf_search_section(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let actively_searching =
        !s.hf_search_input.text.trim().is_empty() || !s.hf_search_results.is_empty();

    let mut search_row = row().w_full().items_center().gap(4.0).child(
        field_input(
            "hf-search-input",
            &s.hf_search_input,
            "Search HF models...",
            t,
        )
        .grow(1.0)
        .min_w(0.0)
        .on_edit(|s: &mut State| &mut s.hf_search_input)
        .on_submit(|s: &mut State, _tx| {
            s.sync_hf_search();
        }),
    );

    if !s.hf_search_input.text.is_empty() {
        search_row = search_row.child(tip(
            el().key("hf-search-clear")
                .role("button")
                .label("Clear search")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(24.0, 24.0)
                .radius(radius::SM)
                .center()
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(|s: &mut State| s.clear_hf_search())
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Clear the search query and results",
        ));
    }

    let supported_only = s.hf_search_supported_only;
    let supported_toggle = tip(
        el().key("hf-filter-supported")
            .role("switch")
            .label("Supported models only")
            .checked(supported_only)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(7.0)
            .py(2.0)
            .radius(radius::SM)
            .fill(if supported_only {
                accent.alpha(0.2)
            } else {
                t.bg
            })
            .hover_fill(if supported_only {
                accent.alpha(0.3)
            } else {
                t.hover
            })
            .border(
                1.0,
                if supported_only {
                    accent.alpha(0.6)
                } else {
                    t.card_border
                },
            )
            .on_press(|s: &mut State| {
                s.hf_search_supported_only = !s.hf_search_supported_only;
            })
            .child(
                text(if supported_only {
                    "Supported only"
                } else {
                    "All Hub models"
                })
                .font(type_::MONO_CAPTION)
                .color(if supported_only {
                    accent
                } else {
                    t.text_secondary
                }),
            ),
        tips,
        "Filter Hub search results to models supported by ligma's adapters or llama-server GGUF. Click to toggle showing all Hub models (including custom-named fine-tunes).",
    );

    let mut section = col()
        .key("hf-search-section")
        .w_full()
        .gap(8.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text("SEARCH & DOWNLOAD")
                        .shrink()
                        .font(type_::SECTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(supported_toggle),
        )
        .child(search_row);

    if actively_searching {
        let filter_bar = row()
            .key("hf-filter-bar")
            .w_full()
            .flex_wrap()
            .gap(4.0)
            .child(hf_filter_pill(
                "hf-filter-all",
                "All",
                None,
                s.hf_search_filter.is_none(),
                tips,
                t,
                accent,
            ))
            .child(hf_filter_pill(
                "hf-filter-local",
                "Local",
                Some(ModelCategory::LocalInference),
                s.hf_search_filter == Some(ModelCategory::LocalInference),
                tips,
                t,
                accent,
            ))
            .child(hf_filter_pill(
                "hf-filter-image",
                "Image",
                Some(ModelCategory::ImageGeneration),
                s.hf_search_filter == Some(ModelCategory::ImageGeneration),
                tips,
                t,
                accent,
            ))
            .child(hf_filter_pill(
                "hf-filter-video",
                "Video",
                Some(ModelCategory::VideoGeneration),
                s.hf_search_filter == Some(ModelCategory::VideoGeneration),
                tips,
                t,
                accent,
            ))
            .child(hf_filter_pill(
                "hf-filter-audio",
                "Audio",
                Some(ModelCategory::AudioGeneration),
                s.hf_search_filter == Some(ModelCategory::AudioGeneration),
                tips,
                t,
                accent,
            ));
        section = section.child(filter_bar);
    }

    if let DownloadState::Downloading {
        detail, progress, ..
    } = &s.hf_download
    {
        let frac = progress.unwrap_or(0.0).clamp(0.0, 1.0);
        let pct_label = match progress {
            Some(p) => format!("{}%", (p.clamp(0.0, 1.0) * 100.0).round() as u32),
            None => "...".to_owned(),
        };
        let fill_grow = frac.max(0.001);
        let rem_grow = (1.0 - frac).max(0.001);

        section = section.child(
            col()
                .key("hf-download-banner")
                .w_full()
                .gap(6.0)
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.bg)
                .border(1.0, accent)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .child(
                            text(detail.clone())
                                .shrink()
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(pct_label)
                                .key("hf-download-pct")
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        )
                        .child(secondary_button(
                            "hf-download-cancel",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.cancel_hf_download(),
                        )),
                )
                .child(
                    row()
                        .key("hf-download-progress-bar")
                        .w_full()
                        .h(6.0)
                        .radius(3.0)
                        .clip_rounded(3.0)
                        .fill(t.control_track)
                        .child(
                            el().key("hf-download-progress-fill")
                                .h_full()
                                .grow(fill_grow)
                                .fill(accent)
                                .motion(motion::SNAPPY),
                        )
                        .child(el().h_full().grow(rem_grow)),
                ),
        );
    }

    if let Some(err) = &s.hf_search_error {
        section = section.child(
            text(err.clone())
                .font(type_::MONO_CAPTION)
                .color(tok::accent(2, s.config.dark_mode))
                .wrap(),
        );
    }

    let visible = hub::filter_search_results(
        &s.hf_search_results,
        s.hf_search_filter,
        s.hf_search_supported_only,
    );
    let hidden_unsupported = if s.hf_search_supported_only {
        s.hf_search_results.iter().filter(|r| !r.supported).count()
    } else {
        0
    };
    if !visible.is_empty() {
        let mut results_col = col().key("hf-search-results").w_full().gap(6.0);
        for (idx, item) in visible.iter().take(8).enumerate() {
            let cached = s.is_model_cached(&item.repo_id);
            let incomplete = s.is_model_incomplete(&item.repo_id);
            let downloading_this = s.hf_download.active_repo() == Some(item.repo_id.as_str());
            let repo_for_dl = item.repo_id.clone();

            let mut meta_text = if item.supported_categories.len() > 1 {
                item.supported_categories
                    .iter()
                    .map(|c| match c {
                        ModelCategory::VideoGeneration => "Video",
                        ModelCategory::AudioGeneration => "Audio",
                        ModelCategory::ImageGeneration => "Image",
                        ModelCategory::LocalInference => "Local",
                        ModelCategory::Other => "Other",
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            } else {
                item.category.label().to_owned()
            };
            if item.gated {
                meta_text.push_str(" · gated");
            }
            if incomplete {
                meta_text.push_str(" · incomplete");
            }
            if !item.supported {
                meta_text.push_str(" · unsupported");
            }

            let right_control = if cached {
                text("Cached")
                    .font(type_::MONO_CAPTION)
                    .color(tok::accent(4, s.config.dark_mode))
            } else if downloading_this {
                text("Active").font(type_::MONO_CAPTION).color(accent)
            } else {
                let btn_label = if incomplete { "Resume" } else { "Get" };
                el().key(format!("hf-download-{idx}"))
                    .role("button")
                    .label(format!("{btn_label} {}", item.repo_id))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(10.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .center()
                    .fill(if item.supported {
                        accent
                    } else {
                        t.control_track
                    })
                    .hover_fill(if item.supported {
                        accent.mix(Color::WHITE, 0.14)
                    } else {
                        t.hover
                    })
                    .press_fill(if item.supported {
                        accent.mix(Color::BLACK, 0.14)
                    } else {
                        t.press
                    })
                    .motion(motion::SNAPPY)
                    .on_press(move |s: &mut State| s.spawn_hf_download(repo_for_dl.clone()))
                    .child(
                        text(btn_label)
                            .font(type_::MONO_CAPTION)
                            .color(if item.supported { t.knob } else { t.text }),
                    )
            };

            let repo_for_ctx = item.repo_id.clone();
            let row_tip = if item.supported {
                format!(
                    "Right-click `{}` to open on Hugging Face in your browser",
                    item.repo_id
                )
            } else {
                format!(
                    "`{}` is not recognized as a supported ligma adapter or GGUF LLM (custom-named fine-tunes of supported architectures may still work once downloaded). Right-click to open on Hugging Face.",
                    item.repo_id
                )
            };
            results_col = results_col.child(tip(
                row()
                    .key(format!("hf-result-{idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .padding(8.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .opacity(if item.supported { 1.0 } else { 0.68 })
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::HfModel {
                                repo_id: repo_for_ctx.clone(),
                                cached_model: None,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    })
                    .child(
                        col()
                            .shrink()
                            .gap(2.0)
                            .child(
                                text(item.repo_id.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(if item.supported {
                                        t.text
                                    } else {
                                        t.text_secondary
                                    })
                                    .truncate(),
                            )
                            .child(
                                text(meta_text)
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(right_control),
                tips,
                row_tip,
            ));
        }
        section = section.child(results_col);
    } else if hidden_unsupported > 0 {
        section = section.child(
            text(format!(
                "No supported models matched ({hidden_unsupported} unsupported hidden — click 'Supported only' to view all)."
            ))
            .key("hf-search-hidden-note")
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
        );
    }

    section
}

fn hf_filter_pill(
    key: &'static str,
    label: &'static str,
    filter: Option<ModelCategory>,
    selected: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    tip(
        el().key(key)
            .role("tab")
            .label(label)
            .a11y_selected(selected)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(8.0)
            .py(4.0)
            .radius(radius::SM)
            .fill(if selected { accent } else { t.bg })
            .hover_fill(if selected {
                accent.mix(Color::WHITE, 0.14)
            } else {
                t.hover
            })
            .press_fill(if selected {
                accent.mix(Color::BLACK, 0.14)
            } else {
                t.press
            })
            .border(1.0, if selected { accent } else { t.card_border })
            .hover_border(accent.alpha(0.65))
            .motion(motion::SNAPPY)
            .on_press(move |s: &mut State| s.hf_search_filter = filter)
            .child(text(label).font(type_::MONO_CAPTION).color(if selected {
                t.knob
            } else {
                t.text_secondary
            })),
        tips,
        format!("Filter search results by {label}"),
    )
}

fn hf_category_group(
    category: ModelCategory,
    models: &[CachedModel],
    size_col_w: f32,
    dark_mode: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let items: Vec<&CachedModel> = models.iter().filter(|m| m.category == category).collect();
    let group_key = match category {
        ModelCategory::LocalInference => "hf-cat-local",
        ModelCategory::ImageGeneration => "hf-cat-image",
        ModelCategory::VideoGeneration => "hf-cat-video",
        ModelCategory::AudioGeneration => "hf-cat-audio",
        ModelCategory::Other => "hf-cat-other",
    };

    let mut card = col()
        .key(group_key)
        .w_full()
        .padding(10.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(text(category.label()).font(type_::LABEL).color(t.text))
                .child(
                    text(items.len().to_string())
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        );

    if items.is_empty() {
        card = card.child(
            text("No cached models")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    } else {
        let col_splitter = el()
            .key(format!("hf-col-resize-{group_key}"))
            .label("Resize model and size columns")
            .w(8.0)
            .h(18.0)
            .center()
            .cursor(Cursor::ResizeColumn)
            .hover_fill(accent.alpha(0.25))
            .press_fill(accent.alpha(0.45))
            .on_drag(
                |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                    Phase::Down => drag.data = s.hf_size_col_w,
                    Phase::Move | Phase::Up => {
                        s.hf_size_col_w =
                            (drag.data - drag.dx).clamp(MIN_SIZE_COL_W, MAX_SIZE_COL_W);
                    }
                },
            )
            .child(el().w(1.0).h_full().fill(t.separator));

        let header_row = row()
            .w_full()
            .items_center()
            .pb(4.0)
            .child(
                text("Model")
                    .grow(1.0)
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(col_splitter)
            .child(
                text("Size")
                    .w(size_col_w)
                    .align(Align::End)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(el().w(DELETE_COL_W).h(1.0));

        let danger = tok::accent(2, dark_mode);
        let mut table = col()
            .w_full()
            .gap(4.0)
            .child(header_row)
            .child(hairline(t.separator));

        let warn_color = tok::accent(3, dark_mode);
        for (idx, model) in items.into_iter().enumerate() {
            let model_for_del = model.clone();
            let model_for_ctx = model.clone();
            let repo_for_ctx = model.repo_id.clone();
            let repo_for_resume = model.repo_id.clone();
            let unsupported = !model.supported;
            let incomplete = model.incomplete;
            let del_tip = format!(
                "Delete `{}` from your local Hugging Face model cache (asks for confirmation first)",
                model.repo_id
            );
            let name_tip = if incomplete {
                format!(
                    "{} (Incomplete) · Download was interrupted and weight shards are missing. Click Resume to finish downloading or delete it from cache.",
                    model.repo_id
                )
            } else if unsupported {
                format!(
                    "{} (Unsupported) · Not recognized as a supported diffusion/audio adapter or GGUF LLM — kept here so you can inspect disk usage or delete it. Right-click for actions.",
                    model.repo_id
                )
            } else {
                format!(
                    "{} · Right-click to open on Hugging Face in browser or delete from cache",
                    model.repo_id
                )
            };
            let mut name_row = row()
                .grow(1.0)
                .min_w(0.0)
                .items_center()
                .gap(4.0)
                .pr(4.0)
                .opacity(if unsupported { 0.55 } else { 1.0 })
                .child(
                    text(model.repo_id.clone())
                        .shrink()
                        .font(type_::MONO_CAPTION)
                        .color(if unsupported {
                            t.text_secondary
                        } else {
                            t.text
                        })
                        .truncate(),
                );
            let eff_cats = model.effective_categories();
            let multi_cat_badge = if eff_cats.len() > 1 && !incomplete && !unsupported {
                Some(
                    eff_cats
                        .iter()
                        .map(|c| match c {
                            ModelCategory::VideoGeneration => "Vid",
                            ModelCategory::AudioGeneration => "Aud",
                            ModelCategory::ImageGeneration => "Img",
                            ModelCategory::LocalInference => "LLM",
                            ModelCategory::Other => "Other",
                        })
                        .collect::<Vec<_>>()
                        .join("+"),
                )
            } else {
                None
            };
            if incomplete {
                name_row = name_row.child(
                    el().key(format!("hf-incomplete-{group_key}-{idx}"))
                        .role("button")
                        .label(format!("Resume incomplete download for {}", model.repo_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(4.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(warn_color.alpha(0.22))
                        .hover_fill(warn_color.alpha(0.35))
                        .on_press(move |s: &mut State| {
                            s.spawn_hf_download(repo_for_resume.clone());
                        })
                        .child(
                            text("Incomplete · Resume")
                                .font(type_::MONO_CAPTION)
                                .color(warn_color),
                        ),
                );
            } else if unsupported {
                name_row = name_row.child(
                    el().key(format!("hf-unsupported-{group_key}-{idx}"))
                        .px(4.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(t.control_track)
                        .child(
                            text("Unsupported")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                );
            } else if let Some(badge) = multi_cat_badge {
                name_row = name_row.child(
                    el().key(format!("hf-multicat-{group_key}-{idx}"))
                        .px(4.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(accent.alpha(0.16))
                        .child(text(badge).font(type_::MONO_CAPTION).color(accent)),
                );
            }
            table = table.child(
                row()
                    .w_full()
                    .items_center()
                    .py(2.0)
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::HfModel {
                                repo_id: repo_for_ctx.clone(),
                                cached_model: Some(model_for_ctx.clone()),
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    })
                    .child(tip(name_row, tips, name_tip).grow(1.0).min_w(0.0))
                    .child(
                        el().w(8.0)
                            .h(16.0)
                            .center()
                            .child(el().w(1.0).h_full().fill(t.separator.alpha(0.5))),
                    )
                    .child(
                        text(cache::format_bytes(model.size_bytes))
                            .w(size_col_w)
                            .align(Align::End)
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .opacity(if unsupported { 0.55 } else { 1.0 }),
                    )
                    .child(
                        row().w(DELETE_COL_W).h(20.0).center().child(tip(
                            el().key(format!("hf-delete-{group_key}-{idx}"))
                                .role("button")
                                .label(format!("Delete {}", model.repo_id))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(20.0, 20.0)
                                .radius(radius::SM)
                                .center()
                                .hover_fill(danger.alpha(0.25))
                                .press_fill(danger.alpha(0.45))
                                .on_press(move |s: &mut State| {
                                    s.hf_confirm_delete = Some(model_for_del.clone());
                                })
                                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                            tips,
                            del_tip,
                        )),
                    ),
            );
        }

        card = card.child(table);
    }

    card
}
