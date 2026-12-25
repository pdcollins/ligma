//! Hugging Face drawer: keychain/env auth, expandable Hub search & variant inspector
//! (pre-download sizes, GGUF quant buckets, Vision mmproj, Diffusers profiles, hardware fit),
//! targeted downloads, and per-variant local cache management.

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Align, Color, Cursor, Drag, El, Phase, PointerPress, ScrollSpec, Tx, col, el, hairline, row,
    secret_input, text,
};

use crate::hardware::HardwareTier;
use crate::hf::auth::HfAuthState;
use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::hf::hub::{self, DownloadSelection, DownloadState};
use crate::hf::suggested::{self, SuggestedTierFilter};
use crate::hf::variants::{self, HardwareFit, QuantBucket, RepoManifest, RepoVariant};
use crate::ui::widgets::{field_input, primary_button, secondary_button, tip};
use crate::{
    ContextMenuState, ContextMenuTarget, DELETE_COL_W, DeleteHfVariantConfirmState, MAX_SIZE_COL_W,
    MIN_SIZE_COL_W, RepoManifestState, State,
};

fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub(crate) fn hf_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let auth_card = match &s.hf_auth {
        HfAuthState::SignedIn { username, source } => tip(
            row()
                .key("hf-auth-card")
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .px(10.0)
                .py(7.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, t.card_border)
                .child(
                    row()
                        .shrink()
                        .min_w(0.0)
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().size(7.0, 7.0)
                                .radius(3.5)
                                .fill(tok::accent(4, s.config.dark_mode)),
                        )
                        .child(
                            text(format!("Signed in as {username}"))
                                .key("hf-auth-status")
                                .shrink()
                                .min_w(0.0)
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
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
            tips,
            format!(
                "Signed in to Hugging Face as `{username}` (token source: {})",
                source.label()
            ),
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
                            .min_w(0.0)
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
            col()
                .key("hf-remote-cache-note")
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

    if let Some(inspected_repo) = s.hf_inspected_cached_repo.as_deref()
        && s.hf_expanded_repo.as_deref() == Some(inspected_repo)
    {
        cache_section = cache_section.child(
            col()
                .key("hf-inspected-cached-card")
                .w_full()
                .padding(8.0)
                .gap(8.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, accent.alpha(0.55))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(format!("Variants · {inspected_repo}"))
                                .shrink()
                                .min_w(0.0)
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            el().key("hf-inspected-cached-close")
                                .role("button")
                                .label("Close variant inspector")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(22.0, 22.0)
                                .radius(radius::SM)
                                .center()
                                .fill(t.control_track)
                                .hover_fill(t.hover)
                                .on_press(|s: &mut State| {
                                    s.hf_inspected_cached_repo = None;
                                    s.hf_expanded_repo = None;
                                })
                                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        ),
                )
                .child(hf_variant_inspector(s, inspected_repo, None, t, accent)),
        );
    }

    for category in ModelCategory::PRIMARY {
        cache_section = cache_section.child(hf_category_group(
            s,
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
            s,
            ModelCategory::Other,
            &s.hf_cached_models,
            s.hf_size_col_w,
            s.config.dark_mode,
            tips,
            t,
            accent,
        ));
    }

    let model_count = s
        .hf_cached_models
        .iter()
        .filter(|m| m.category != ModelCategory::Lora)
        .count();
    let lora_count = s
        .hf_cached_models
        .iter()
        .filter(|m| m.category == ModelCategory::Lora)
        .count();

    let tab_bar = row()
        .key("hf-section-tabs")
        .w_full()
        .padding(3.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(tip(
            el().key("hf-tab-models")
                .role("tab")
                .label("Models section")
                .a11y_selected(!s.hf_loras_tab)
                .focusable(true)
                .cursor(Cursor::Pointer)
                .grow(1.0)
                .py(5.0)
                .radius(radius::SM)
                .center()
                .fill(if !s.hf_loras_tab {
                    accent
                } else {
                    t.bg.alpha(0.0)
                })
                .hover_fill(if !s.hf_loras_tab {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .motion(motion::SNAPPY)
                .on_press(|s: &mut State| s.hf_loras_tab = false)
                .child(
                    text(format!("Models ({model_count})"))
                        .font(type_::LABEL)
                        .color(if !s.hf_loras_tab {
                            t.knob
                        } else {
                            t.text_secondary
                        }),
                ),
            tips,
            "Browse, download, and manage base diffusion, video, audio, and local LLM models",
        ))
        .child(tip(
            el().key("hf-tab-loras")
                .role("tab")
                .label("LoRAs section")
                .a11y_selected(s.hf_loras_tab)
                .focusable(true)
                .cursor(Cursor::Pointer)
                .grow(1.0)
                .py(5.0)
                .radius(radius::SM)
                .center()
                .fill(if s.hf_loras_tab {
                    accent
                } else {
                    t.bg.alpha(0.0)
                })
                .hover_fill(if s.hf_loras_tab {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .motion(motion::SNAPPY)
                .on_press(|s: &mut State| s.hf_loras_tab = true)
                .child(
                    text(format!("LoRAs ({lora_count})"))
                        .font(type_::LABEL)
                        .color(if s.hf_loras_tab {
                            t.knob
                        } else {
                            t.text_secondary
                        }),
                ),
            tips,
            "Search, inspect, download, and manage Hugging Face LoRA adapters with model compatibility badges",
        ));

    let mut drawer = col()
        .key("hf-drawer")
        .w_full()
        .gap(12.0)
        .child(
            text("AUTHENTICATION")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(auth_card)
        .child(tab_bar);

    if let Some(banner) = hf_download_banner(s, t, accent) {
        drawer = drawer.child(banner);
    }

    if s.hf_loras_tab {
        drawer = drawer.child(hf_loras_section(s, t, accent));
    } else {
        let search_section = hf_search_section(s, t, accent);
        let suggested_section = hf_suggested_section(s, t, accent);
        drawer = drawer
            .child(search_section)
            .child(suggested_section)
            .child(cache_section);
    }
    drawer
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

    let active_backend = detected_hw
        .map(|h| h.backend)
        .unwrap_or(crate::hardware::GpuBackend::Cuda);
    let models = suggested::suggested_models_for_hardware(active_tier, active_backend);
    let mut list = col().key("hf-suggested-list").w_full().gap(6.0);

    for (idx, item) in models.iter().enumerate() {
        let cached_model = s.cached_model_for(item.repo_id);
        let cached = cached_model.is_some_and(|m| !m.incomplete);
        let incomplete = cached_model.is_some_and(|m| m.incomplete);
        let downloading_this = s.hf_download.active_repo() == Some(item.repo_id);
        let expanded = s.hf_expanded_repo.as_deref() == Some(item.repo_id)
            && s.hf_inspected_cached_repo.as_deref() != Some(item.repo_id);
        let repo_for_toggle = item.repo_id.to_owned();
        let repo_for_ctx = item.repo_id.to_owned();

        let status_badge = if downloading_this {
            text("Active").font(type_::MONO_CAPTION).color(accent)
        } else if cached {
            let label = match cached_model.map(|m| m.gguf_variants.len()).unwrap_or(0) {
                n if n > 1 => format!("{n} quants"),
                1 => "Cached".to_owned(),
                _ => "Cached".to_owned(),
            };
            text(label)
                .font(type_::MONO_CAPTION)
                .color(tok::accent(4, s.config.dark_mode))
        } else if incomplete {
            text("Incomplete")
                .font(type_::MONO_CAPTION)
                .color(tok::accent(3, s.config.dark_mode))
        } else {
            text(if expanded { "Hide" } else { "Inspect" })
                .font(type_::MONO_CAPTION)
                .color(accent)
        };

        let meta_text = format!(
            "{} · {} · {}",
            item.category_badge(),
            item.summary,
            item.size_hint
        );

        let header = row()
            .key(format!("hf-suggested-toggle-{idx}"))
            .role("button")
            .label(format!("Inspect variants for {}", item.repo_id))
            .focusable(true)
            .cursor(Cursor::Pointer)
            .w_full()
            .justify_between()
            .items_center()
            .gap(6.0)
            .padding(8.0)
            .radius(radius::SM)
            .hover_fill(t.hover.alpha(0.65))
            .on_press(move |s: &mut State| {
                s.hf_inspected_cached_repo = None;
                s.toggle_expand_hf_repo(repo_for_toggle.clone());
            })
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
                row()
                    .grow(1.0)
                    .min_w(0.0)
                    .items_center()
                    .gap(6.0)
                    .child(
                        text(if expanded { "▾" } else { "▸" })
                            .font(type_::MONO_CAPTION)
                            .color(if expanded { accent } else { t.text_secondary }),
                    )
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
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
                    ),
            )
            .child(status_badge);

        let mut card = col()
            .key(format!("hf-suggested-item-{idx}"))
            .w_full()
            .radius(radius::SM)
            .fill(t.bg)
            .border(
                1.0,
                if expanded {
                    accent.alpha(0.55)
                } else {
                    t.card_border
                },
            )
            .child(tip(
                header,
                tips,
                format!(
                    "Click to inspect exact download size and select a variant for `{}` (no HF login required). Right-click to open on Hugging Face.",
                    item.repo_id
                ),
            ));

        if expanded {
            card = card
                .child(hairline(t.separator))
                .child(col().w_full().padding(8.0).child(hf_variant_inspector(
                    s,
                    item.repo_id,
                    item.preferred_quant(),
                    t,
                    accent,
                )));
        }

        list = list.child(card);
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
            "Search HF models or paste org/repo...",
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
            ))
            .child(hf_filter_pill(
                "hf-filter-postprocess",
                "Post-FX",
                Some(ModelCategory::PostProcessing),
                s.hf_search_filter == Some(ModelCategory::PostProcessing),
                tips,
                t,
                accent,
            ))
            .child(hf_filter_pill(
                "hf-filter-lora",
                "LoRA",
                Some(ModelCategory::Lora),
                s.hf_search_filter == Some(ModelCategory::Lora),
                tips,
                t,
                accent,
            ));
        section = section.child(filter_bar);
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
        let shown = visible.len().min(20);
        let summary_text = if visible.len() > shown {
            format!(
                "Showing {shown} of {} models · click to inspect variants",
                visible.len()
            )
        } else {
            format!("{shown} model(s) · click any model to inspect sizes & variants")
        };
        let mut results_col = col().key("hf-search-results").w_full().gap(6.0).child(
            text(summary_text)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );

        for (idx, item) in visible.iter().take(20).enumerate() {
            let cached_model = s.cached_model_for(&item.repo_id);
            let cached = cached_model.is_some_and(|m| !m.incomplete);
            let incomplete = cached_model.is_some_and(|m| m.incomplete);
            let downloading_this = s.hf_download.active_repo() == Some(item.repo_id.as_str());
            let expanded = s.hf_expanded_repo.as_deref() == Some(item.repo_id.as_str())
                && s.hf_inspected_cached_repo.as_deref() != Some(item.repo_id.as_str());
            let repo_for_toggle = item.repo_id.clone();

            let mut meta_text = if let Some(ref lora) = item.lora {
                format!("LoRA · {}", lora.target_label)
            } else if item.supported_categories.len() > 1 {
                item.supported_categories
                    .iter()
                    .map(|c| match c {
                        ModelCategory::VideoGeneration => "Video",
                        ModelCategory::AudioGeneration => "Audio",
                        ModelCategory::PostProcessing => "Post-FX",
                        ModelCategory::ImageGeneration => "Image",
                        ModelCategory::LocalInference => "Local",
                        ModelCategory::Lora => "LoRA",
                        ModelCategory::Other => "Other",
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            } else {
                item.category.label().to_owned()
            };
            if item.downloads > 0 {
                meta_text.push_str(&format!(" · ↓ {}", format_compact_count(item.downloads)));
            }
            if item.gated {
                meta_text.push_str(" · gated");
            }
            if incomplete {
                meta_text.push_str(" · incomplete");
            }
            if !item.supported {
                meta_text.push_str(" · unsupported");
            }

            let right_control = if downloading_this {
                text("Active").font(type_::MONO_CAPTION).color(accent)
            } else if cached {
                let q_count = cached_model.map(|m| m.gguf_variants.len()).unwrap_or(0);
                let label = if q_count > 1 {
                    format!("{q_count} quants")
                } else {
                    "Cached".to_owned()
                };
                text(label)
                    .font(type_::MONO_CAPTION)
                    .color(tok::accent(4, s.config.dark_mode))
            } else if incomplete {
                text("Incomplete")
                    .font(type_::MONO_CAPTION)
                    .color(tok::accent(3, s.config.dark_mode))
            } else {
                text(if expanded { "Hide" } else { "Variants" })
                    .font(type_::MONO_CAPTION)
                    .color(if item.supported {
                        accent
                    } else {
                        t.text_secondary
                    })
            };

            let repo_for_ctx = item.repo_id.clone();
            let row_tip = if item.supported {
                format!(
                    "Click to inspect exact file sizes and variants for `{}` before downloading. Right-click to open on Hugging Face.",
                    item.repo_id
                )
            } else {
                format!(
                    "`{}` is not recognized as a supported ligma adapter or GGUF LLM. Click to inspect files or right-click to open on Hugging Face.",
                    item.repo_id
                )
            };

            let header = row()
                .key(format!("hf-result-toggle-{idx}"))
                .role("button")
                .label(format!("Inspect variants for {}", item.repo_id))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .padding(8.0)
                .radius(radius::SM)
                .hover_fill(t.hover.alpha(0.65))
                .on_press(move |s: &mut State| {
                    s.hf_inspected_cached_repo = None;
                    s.toggle_expand_hf_repo(repo_for_toggle.clone());
                })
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
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(if expanded { "▾" } else { "▸" })
                                .font(type_::MONO_CAPTION)
                                .color(if expanded { accent } else { t.text_secondary }),
                        )
                        .child(
                            col()
                                .grow(1.0)
                                .min_w(0.0)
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
                        ),
                )
                .child(right_control);

            let mut card = col()
                .key(format!("hf-result-{idx}"))
                .w_full()
                .radius(radius::SM)
                .fill(t.bg)
                .border(
                    1.0,
                    if expanded {
                        accent.alpha(0.55)
                    } else {
                        t.card_border
                    },
                )
                .opacity(if item.supported { 1.0 } else { 0.72 })
                .child(tip(header, tips, row_tip));

            if expanded {
                card = card.child(hairline(t.separator)).child(
                    col().w_full().padding(8.0).child(hf_variant_inspector(
                        s,
                        &item.repo_id,
                        None,
                        t,
                        accent,
                    )),
                );
            }

            results_col = results_col.child(card);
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

fn hf_variant_inspector(
    s: &State,
    repo_id: &str,
    preferred_quant: Option<&str>,
    t: Theme,
    accent: Color,
) -> El {
    let tips = s.config.enable_tooltips;
    let dark = s.config.dark_mode;
    let state = s.hf_manifests.get(repo_id);

    match state {
        None | Some(RepoManifestState::Loading) => col()
            .key("hf-variant-inspector")
            .w_full()
            .py(6.0)
            .gap(4.0)
            .child(
                text("Inspecting repository files & sizes...")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            ),
        Some(RepoManifestState::Error(err)) => {
            let repo_retry = repo_id.to_owned();
            let repo_open = repo_id.to_owned();
            col()
                .key("hf-variant-inspector")
                .w_full()
                .gap(6.0)
                .child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(tok::accent(2, dark))
                        .wrap(),
                )
                .child(
                    row()
                        .w_full()
                        .flex_wrap()
                        .gap(6.0)
                        .child(
                            el().key("hf-variant-retry")
                                .role("button")
                                .label("Retry inspecting repository")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(10.0)
                                .py(4.0)
                                .radius(radius::SM)
                                .center()
                                .fill(t.card)
                                .hover_fill(t.hover)
                                .border(1.0, t.card_border)
                                .hover_border(accent.alpha(0.65))
                                .motion(motion::SNAPPY)
                                .on_press(move |s: &mut State| {
                                    s.ensure_hf_manifest_loaded(&repo_retry, true);
                                })
                                .child(text("Retry").font(type_::MONO_CAPTION).color(t.text)),
                        )
                        .child(
                            el().key("hf-variant-open-hf")
                                .role("button")
                                .label("Open repository on Hugging Face")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(10.0)
                                .py(4.0)
                                .radius(radius::SM)
                                .center()
                                .fill(t.card)
                                .hover_fill(t.hover)
                                .border(1.0, t.card_border)
                                .hover_border(accent.alpha(0.65))
                                .motion(motion::SNAPPY)
                                .on_press(move |s: &mut State| {
                                    s.open_hf_model_in_browser(&repo_open);
                                })
                                .child(text("Open on HF").font(type_::MONO_CAPTION).color(accent)),
                        ),
                )
        }
        Some(RepoManifestState::Ready(manifest)) => {
            hf_variant_inspector_ready(s, manifest, preferred_quant, tips, dark, t, accent)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn hf_variant_inspector_ready(
    s: &State,
    manifest: &RepoManifest,
    preferred_quant: Option<&str>,
    tips: bool,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    // Use local hardware profile since HF drawer downloads save to local disk.
    let local_hw = s.hardware.as_ref();
    let ok_color = tok::accent(4, dark);
    let warn_color = tok::accent(3, dark);
    let danger_color = tok::accent(2, dark);

    let selected_mmproj = if manifest.is_gguf_repo && s.hf_include_mmproj {
        manifest
            .mmproj_options
            .get(s.hf_selected_mmproj_idx)
            .or_else(|| manifest.mmproj_options.first())
    } else {
        None
    };
    let extra_mmproj_bytes = selected_mmproj.map(|m| m.size_bytes).unwrap_or(0);
    let meta_bytes = if manifest.is_gguf_repo || manifest.is_lora_repo {
        manifest.metadata_bytes()
    } else {
        0
    };

    let summary_left = if manifest.is_gguf_repo {
        format!(
            "{} variant(s) · {} full repo",
            manifest.variants.len(),
            cache::format_bytes(manifest.total_repo_bytes)
        )
    } else if manifest.is_lora_repo {
        let lora_count = manifest
            .variants
            .iter()
            .filter(|v| v.kind == variants::RepoVariantKind::LoraFile)
            .count();
        format!(
            "{lora_count} LoRA file(s) · {} total",
            cache::format_bytes(manifest.total_repo_bytes)
        )
    } else if manifest.variants.len() > 1 {
        format!(
            "{} profiles · {} full repo",
            manifest.variants.len(),
            cache::format_bytes(manifest.total_repo_bytes)
        )
    } else {
        format!(
            "{} file(s) · {}",
            manifest.total_file_count,
            cache::format_bytes(manifest.total_repo_bytes)
        )
    };

    let hw_caption = local_hw.map(|hw| {
        if hw.unified_memory {
            format!("{:.0} GB unified", hw.system_ram_gb())
        } else if hw.vram_mb > 0 {
            format!("{:.0}G VRAM / {:.0}G RAM", hw.vram_gb(), hw.system_ram_gb())
        } else {
            format!("CPU · {:.0}G RAM", hw.system_ram_gb())
        }
    });

    let mut summary_row = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            text(summary_left)
                .shrink()
                .min_w(0.0)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );
    if let Some(hw_lbl) = hw_caption {
        summary_row = summary_row.child(
            text(hw_lbl)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    }

    let mut panel = col()
        .key("hf-variant-inspector")
        .w_full()
        .gap(8.0)
        .child(summary_row);

    // Vision mmproj toggle & precision selector when companion projector files exist.
    if manifest.is_gguf_repo && !manifest.mmproj_options.is_empty() {
        let active_mm = manifest
            .mmproj_options
            .get(s.hf_selected_mmproj_idx)
            .or_else(|| manifest.mmproj_options.first())
            .unwrap();
        let mm_included = s.hf_include_mmproj;

        let mut mm_bar = col()
            .w_full()
            .gap(4.0)
            .padding(6.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(1.0, t.card_border)
            .child(tip(
                row()
                    .key("hf-mmproj-toggle")
                    .role("checkbox")
                    .checked(mm_included)
                    .label("Include Vision mmproj projector")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .on_press(|s: &mut State| s.hf_include_mmproj = !s.hf_include_mmproj)
                    .child(
                        row()
                            .shrink()
                            .min_w(0.0)
                            .items_center()
                            .gap(6.0)
                            .child(
                                el().size(14.0, 14.0)
                                    .radius(3.0)
                                    .center()
                                    .fill(if mm_included { accent } else { t.control_off })
                                    .child(
                                        text(if mm_included { "✓" } else { "" })
                                            .font(type_::MONO_CAPTION)
                                            .color(t.knob),
                                    ),
                            )
                            .child(
                                text("Include Vision mmproj")
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text)
                                    .truncate(),
                            ),
                    )
                    .child(
                        text(format!(
                            "{} · +{}",
                            active_mm.label,
                            cache::format_bytes(active_mm.size_bytes)
                        ))
                        .font(type_::MONO_CAPTION)
                        .color(if mm_included {
                            accent
                        } else {
                            t.text_secondary
                        }),
                    ),
                tips,
                "Multimodal projector required for Vision Image-to-Text (`llama-server --mmproj`). Uncheck to skip if you only need text prompt expansion.",
            ));

        if mm_included && manifest.mmproj_options.len() > 1 {
            let mut pills = row().w_full().flex_wrap().gap(4.0);
            for (m_idx, mm) in manifest.mmproj_options.iter().enumerate() {
                let sel = m_idx == s.hf_selected_mmproj_idx;
                pills = pills.child(
                    el().key(format!("hf-mmproj-opt-{m_idx}"))
                        .role("radio")
                        .checked(sel)
                        .label(format!("mmproj {}", mm.label))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(if sel { accent } else { t.control_track })
                        .hover_fill(if sel { accent } else { t.hover })
                        .on_press(move |s: &mut State| s.hf_selected_mmproj_idx = m_idx)
                        .child(
                            text(format!(
                                "{} ({})",
                                mm.label,
                                cache::format_bytes(mm.size_bytes)
                            ))
                            .font(type_::MONO_CAPTION)
                            .color(if sel {
                                t.knob
                            } else {
                                t.text_secondary
                            }),
                        ),
                );
            }
            mm_bar = mm_bar.child(pills);
        }

        panel = panel.child(mm_bar);
    }

    // Recommended variant callout for multi-variant GGUF/Diffusers repos (skip for LoRA file lists).
    let rec_idx = if manifest.variants.len() > 1 && !manifest.is_lora_repo {
        variants::recommend_variant(manifest, local_hw, extra_mmproj_bytes, preferred_quant)
    } else {
        None
    };

    if let Some(r_idx) = rec_idx
        && let Some(rec) = manifest.variants.get(r_idx)
    {
        let total_sz = rec
            .size_bytes
            .saturating_add(extra_mmproj_bytes)
            .saturating_add(meta_bytes);
        let fit = variants::estimate_hardware_fit(
            rec.size_bytes.saturating_add(extra_mmproj_bytes),
            local_hw,
        );
        let rec_btn = variant_action_button(
            s,
            manifest,
            rec,
            "hf-variant-rec-get".to_owned(),
            fit,
            dark,
            t,
            accent,
        );
        let fit_pill = hardware_fit_pill(
            fit,
            rec.size_bytes.saturating_add(extra_mmproj_bytes),
            local_hw,
            tips,
            ok_color,
            warn_color,
            danger_color,
        );

        panel = panel.child(
            row()
                .key("hf-variant-recommended")
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .padding(7.0)
                .radius(radius::SM)
                .fill(accent.alpha(0.11))
                .border(1.0, accent.alpha(0.42))
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            text(format!("★ Recommended · {}", rec.label))
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            row()
                                .items_center()
                                .gap(6.0)
                                .child(
                                    text(cache::format_bytes(total_sz))
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                )
                                .child(fit_pill),
                        ),
                )
                .child(rec_btn),
        );
    }

    // Bit-depth filter bar when a GGUF repo has many variants (> 5).
    let buckets = manifest.available_buckets();
    if manifest.is_gguf_repo && manifest.variants.len() > 5 && buckets.len() > 1 {
        let mut bucket_row = row()
            .key("hf-variant-buckets")
            .w_full()
            .flex_wrap()
            .gap(4.0)
            .child(quant_bucket_pill(
                "hf-bucket-all".to_owned(),
                "All".to_owned(),
                None,
                s.hf_variant_bucket_filter.is_none(),
                tips,
                "Show all quantization variants".to_owned(),
                t,
                accent,
            ));
        for b in buckets {
            let active = s.hf_variant_bucket_filter == Some(b);
            bucket_row = bucket_row.child(quant_bucket_pill(
                format!("hf-bucket-{}", b.short_label()),
                b.short_label().to_owned(),
                Some(b),
                active,
                tips,
                format!("Show {} quantization variants", b.label()),
                t,
                accent,
            ));
        }
        panel = panel.child(bucket_row);
    }

    // Filtered variant rows.
    let filtered: Vec<(usize, &RepoVariant)> = manifest
        .variants
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            s.hf_variant_bucket_filter
                .is_none_or(|b| v.quant_bucket == Some(b))
        })
        .collect();

    let mut list = col().key("hf-variant-list").w_full().gap(4.0);
    for (v_idx, var) in &filtered {
        let total_sz = var
            .size_bytes
            .saturating_add(extra_mmproj_bytes)
            .saturating_add(meta_bytes);
        let fit = if manifest.is_lora_repo {
            HardwareFit::Unknown
        } else {
            variants::estimate_hardware_fit(
                var.size_bytes.saturating_add(extra_mmproj_bytes),
                local_hw,
            )
        };
        let is_rec = rec_idx == Some(*v_idx);

        let mut title_line = row().w_full().items_center().gap(5.0).child(
            text(var.label.clone())
                .shrink()
                .min_w(0.0)
                .font(type_::MONO_CAPTION)
                .color(if fit == HardwareFit::TooLarge {
                    t.text_secondary
                } else {
                    t.text
                })
                .truncate(),
        );
        if is_rec {
            title_line = title_line.child(text("★").font(type_::MONO_CAPTION).color(accent));
        }

        let mut meta_line = row()
            .w_full()
            .items_center()
            .gap(6.0)
            .child(
                text(cache::format_bytes(total_sz))
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(hardware_fit_pill(
                fit,
                var.size_bytes.saturating_add(extra_mmproj_bytes),
                local_hw,
                tips,
                ok_color,
                warn_color,
                danger_color,
            ));
        if let Some(detail) = &var.detail {
            meta_line = meta_line.child(
                text(detail.clone())
                    .shrink()
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .truncate(),
            );
        }

        let action = variant_action_button(
            s,
            manifest,
            var,
            format!("hf-variant-get-{v_idx}"),
            fit,
            dark,
            t,
            accent,
        );

        let row_tooltip = format!(
            "{} · {} ({} file(s))\n{}",
            var.label,
            cache::format_bytes(total_sz),
            var.files.len(),
            fit.explain(var.size_bytes.saturating_add(extra_mmproj_bytes), local_hw)
        );

        list = list.child(tip(
            row()
                .key(format!("hf-variant-row-{v_idx}"))
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .px(7.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, t.card_border)
                .opacity(if fit == HardwareFit::TooLarge {
                    0.72
                } else {
                    1.0
                })
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(title_line)
                        .child(meta_line),
                )
                .child(action),
            tips,
            row_tooltip,
        ));
    }

    if filtered.len() > 7 {
        panel = panel.child(
            col()
                .w_full()
                .h(260.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(list),
        );
    } else {
        panel = panel.child(list);
    }

    panel
}

#[allow(clippy::too_many_arguments)]
fn variant_action_button(
    s: &State,
    manifest: &RepoManifest,
    variant: &RepoVariant,
    key: String,
    fit: HardwareFit,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let ok_color = tok::accent(4, dark);
    let downloading_this = s.hf_download.active_repo() == Some(manifest.repo_id.as_str())
        && s.hf_download
            .active_variant()
            .is_none_or(|v| v.starts_with(&variant.label));

    if downloading_this {
        return text("Active").font(type_::MONO_CAPTION).color(accent);
    }

    let (weight_cached, mmproj_missing) = s.variant_cache_status(manifest, variant);
    if weight_cached && !mmproj_missing {
        return text("Cached").font(type_::MONO_CAPTION).color(ok_color);
    }

    let repo_id = manifest.repo_id.clone();
    let selection = if weight_cached && mmproj_missing {
        // Download only the missing companion Vision mmproj file!
        let mm = manifest
            .mmproj_options
            .get(s.hf_selected_mmproj_idx)
            .or_else(|| manifest.mmproj_options.first())
            .cloned();
        if let Some(mm) = mm {
            DownloadSelection::Files {
                variant_label: format!("mmproj {}", mm.label),
                files: vec![mm.path],
                exclude_globs: Vec::new(),
                total_bytes: Some(mm.size_bytes),
            }
        } else {
            s.build_variant_download_selection(manifest, variant)
        }
    } else {
        s.build_variant_download_selection(manifest, variant)
    };

    let btn_label = if weight_cached && mmproj_missing {
        "+ mmproj"
    } else {
        "Get"
    };
    let is_too_large = fit == HardwareFit::TooLarge && !weight_cached;

    el().key(key)
        .role("button")
        .label(format!(
            "{btn_label} {} {}",
            manifest.repo_id, variant.label
        ))
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(9.0)
        .py(4.0)
        .radius(radius::SM)
        .center()
        .fill(if is_too_large {
            t.control_track
        } else {
            accent
        })
        .hover_fill(if is_too_large {
            t.hover
        } else {
            accent.mix(Color::WHITE, 0.14)
        })
        .press_fill(if is_too_large {
            t.press
        } else {
            accent.mix(Color::BLACK, 0.14)
        })
        .motion(motion::SNAPPY)
        .on_press(move |s: &mut State| {
            s.spawn_hf_download_selection(repo_id.clone(), selection.clone());
        })
        .child(
            text(btn_label)
                .font(type_::MONO_CAPTION)
                .color(if is_too_large { t.text } else { t.knob }),
        )
}

fn hardware_fit_pill(
    fit: HardwareFit,
    bytes: u64,
    hw: Option<&crate::hardware::HardwareProfile>,
    tips: bool,
    ok_color: Color,
    warn_color: Color,
    danger_color: Color,
) -> El {
    let badge = fit.badge();
    if badge.is_empty() {
        return el();
    }
    let color = match fit {
        HardwareFit::FitsVram => ok_color,
        HardwareFit::HybridGpuRam => warn_color,
        HardwareFit::TooLarge => danger_color,
        HardwareFit::Unknown => return el(),
    };
    tip(
        el().px(5.0)
            .py(1.0)
            .radius(3.0)
            .fill(color.alpha(0.18))
            .child(text(badge).font(type_::MONO_CAPTION).color(color)),
        tips,
        fit.explain(bytes, hw),
    )
}

#[allow(clippy::too_many_arguments)]
fn quant_bucket_pill(
    key: String,
    label: String,
    bucket: Option<QuantBucket>,
    selected: bool,
    tips: bool,
    tooltip: String,
    t: Theme,
    accent: Color,
) -> El {
    tip(
        el().key(key)
            .role("tab")
            .label(format!("Filter {label} variants"))
            .a11y_selected(selected)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(6.0)
            .py(2.0)
            .radius(4.0)
            .fill(if selected { accent } else { t.card })
            .hover_fill(if selected {
                accent.mix(Color::WHITE, 0.14)
            } else {
                t.hover
            })
            .border(1.0, if selected { accent } else { t.card_border })
            .on_press(move |s: &mut State| s.hf_variant_bucket_filter = bucket)
            .child(text(label).font(type_::MONO_CAPTION).color(if selected {
                t.knob
            } else {
                t.text_secondary
            })),
        tips,
        tooltip,
    )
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

#[allow(clippy::too_many_arguments)]
fn hf_category_group(
    s: &State,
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
        ModelCategory::PostProcessing => "hf-cat-postprocess",
        ModelCategory::Lora => "hf-cat-lora",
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
            let has_gguf_details = !model.gguf_variants.is_empty()
                || !model.mmproj_files.is_empty()
                || model.incomplete_bytes > 0;
            let cached_expanded =
                has_gguf_details && s.hf_expanded_cached_repos.contains(&model.repo_id);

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
            } else if has_gguf_details {
                format!(
                    "{} · Click to inspect cached quantization(s) & add/remove variants. Right-click for actions.",
                    model.repo_id
                )
            } else {
                format!(
                    "{} · Right-click to inspect variants, open on Hugging Face, or delete from cache",
                    model.repo_id
                )
            };

            let mut name_row = row()
                .grow(1.0)
                .min_w(0.0)
                .items_center()
                .gap(4.0)
                .pr(4.0)
                .opacity(if unsupported { 0.55 } else { 1.0 });

            if has_gguf_details {
                let repo_toggle = model.repo_id.clone();
                name_row = name_row.child(
                    el().key(format!("hf-cached-toggle-{group_key}-{idx}"))
                        .role("button")
                        .label(format!("Toggle cached variants for {}", model.repo_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(2.0)
                        .on_press(move |s: &mut State| {
                            if !s.hf_expanded_cached_repos.remove(&repo_toggle) {
                                s.hf_expanded_cached_repos.insert(repo_toggle.clone());
                            }
                        })
                        .child(
                            text(if cached_expanded { "▾" } else { "▸" })
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                );
            }

            name_row = name_row.child(
                text(model.repo_id.clone())
                    .shrink()
                    .min_w(0.0)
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
                            ModelCategory::PostProcessing => "Post",
                            ModelCategory::ImageGeneration => "Img",
                            ModelCategory::LocalInference => "LLM",
                            ModelCategory::Lora => "LoRA",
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
                            s.resume_hf_download(repo_for_resume.clone());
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
            } else if has_gguf_details && !cached_expanded && !model.gguf_variants.is_empty() {
                let badge = if model.gguf_variants.len() == 1 {
                    model.gguf_variants[0].label.clone()
                } else {
                    format!("{} quants", model.gguf_variants.len())
                };
                name_row = name_row.child(
                    el().px(4.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(accent.alpha(0.14))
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
                                cached_model: Some(Box::new(model_for_ctx.clone())),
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

            if cached_expanded {
                let mut sub_col = col()
                    .w_full()
                    .pl(14.0)
                    .pr(4.0)
                    .py(4.0)
                    .gap(4.0)
                    .radius(radius::SM)
                    .fill(t.card);

                for (v_idx, v) in model.gguf_variants.iter().enumerate() {
                    let req = DeleteHfVariantConfirmState {
                        model: model.clone(),
                        variant_label: v.label.clone(),
                        files: v.files.clone(),
                        size_bytes: v.size_bytes,
                    };
                    let mut left = row().grow(1.0).min_w(0.0).items_center().gap(4.0).child(
                        text(v.label.clone())
                            .shrink()
                            .min_w(0.0)
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    );
                    if v.incomplete {
                        let repo_var_resume = model.repo_id.clone();
                        let label_var_resume = v.label.clone();
                        let file_var_resume = v.primary_file.clone();
                        left = left.child(tip(
                            el().key(format!(
                                "hf-cached-variant-resume-{group_key}-{idx}-{v_idx}"
                            ))
                            .role("button")
                            .label(format!("Resume {} {}", model.repo_id, v.label))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(warn_color.alpha(0.22))
                            .hover_fill(warn_color.alpha(0.36))
                            .on_press(move |s: &mut State| {
                                s.resume_hf_gguf_variant(
                                    repo_var_resume.clone(),
                                    label_var_resume.clone(),
                                    file_var_resume.clone(),
                                );
                            })
                            .child(
                                text("missing shards · Resume")
                                    .font(type_::MONO_CAPTION)
                                    .color(warn_color),
                            ),
                            tips,
                            format!(
                                "Download only the missing shards for `{}` without pulling other variants",
                                v.label
                            ),
                        ));
                    }
                    sub_col = sub_col.child(
                        row()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(left)
                            .child(
                                text(cache::format_bytes(v.size_bytes))
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            )
                            .child(tip(
                                el().key(format!(
                                    "hf-cached-variant-del-{group_key}-{idx}-{v_idx}"
                                ))
                                .role("button")
                                .label(format!("Delete {} {}", model.repo_id, v.label))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(18.0, 18.0)
                                .radius(radius::SM)
                                .center()
                                .hover_fill(danger.alpha(0.25))
                                .on_press(move |s: &mut State| {
                                    s.hf_confirm_delete_variant = Some(req.clone());
                                })
                                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                                tips,
                                format!("Delete only the `{}` quantization from cache", v.label),
                            )),
                    );
                }

                for mm in &model.mmproj_files {
                    let mm_name = mm.path.rsplit('/').next().unwrap_or(&mm.path);
                    sub_col = sub_col.child(
                        row()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                text(format!("Vision mmproj · {mm_name}"))
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            )
                            .child(
                                text(cache::format_bytes(mm.size_bytes))
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    );
                }

                if model.incomplete_bytes > 0 {
                    let model_for_clean = model.clone();
                    let count_lbl = if model.incomplete_blob_count == 1 {
                        "1 file".to_owned()
                    } else {
                        format!("{} files", model.incomplete_blob_count)
                    };
                    sub_col = sub_col.child(
                        row()
                            .key(format!("hf-cached-incomplete-row-{group_key}-{idx}"))
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                text(format!("Partial downloads ({count_lbl})"))
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(warn_color)
                                    .truncate(),
                            )
                            .child(
                                row()
                                    .items_center()
                                    .gap(6.0)
                                    .child(
                                        text(cache::format_bytes(model.incomplete_bytes))
                                            .font(type_::MONO_CAPTION)
                                            .color(warn_color),
                                    )
                                    .child(tip(
                                        el().key(format!(
                                            "hf-cached-clean-incomplete-{group_key}-{idx}"
                                        ))
                                        .role("button")
                                        .label(format!(
                                            "Clean partial downloads for {}",
                                            model.repo_id
                                        ))
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(6.0)
                                        .py(1.0)
                                        .radius(3.0)
                                        .fill(danger.alpha(0.18))
                                        .hover_fill(danger.alpha(0.32))
                                        .on_press(move |s: &mut State| {
                                            s.spawn_clean_hf_incomplete_blobs(
                                                model_for_clean.clone(),
                                            );
                                        })
                                        .child(
                                            text("Clean")
                                                .font(type_::MONO_CAPTION)
                                                .color(danger),
                                        ),
                                        tips,
                                        "Delete temporary/orphaned `.incomplete` files in `blobs/` to reclaim disk space (completed variants and mmproj files are untouched)",
                                    )),
                            ),
                    );
                }

                let repo_add = model.repo_id.clone();
                sub_col = sub_col.child(
                    row().w_full().justify_end().pt(2.0).child(tip(
                        el().key(format!("hf-cached-add-variants-{group_key}-{idx}"))
                            .role("button")
                            .label(format!("Browse more variants for {}", model.repo_id))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(3.0)
                            .radius(radius::SM)
                            .fill(accent.alpha(0.16))
                            .hover_fill(accent.alpha(0.28))
                            .on_press(move |s: &mut State| {
                                s.inspect_cached_hf_repo_variants(repo_add.clone());
                            })
                            .child(
                                text("+ Add variant")
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                        tips,
                        format!(
                            "Inspect all available quantizations and mmproj files for `{}` on Hugging Face",
                            model.repo_id
                        ),
                    )),
                );

                table = table.child(sub_col);
            }
        }

        card = card.child(table);
    }

    card
}

fn hf_loras_section(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let dark = s.config.dark_mode;
    let ok_color = tok::accent(4, dark);
    let warn_color = tok::accent(3, dark);
    let danger = tok::accent(2, dark);
    let supported_only = s.hf_lora_search_supported_only;

    let supported_toggle = tip(
        el().key("hf-lora-filter-supported")
            .role("switch")
            .label("Supported LoRAs only")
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
                s.hf_lora_search_supported_only = !s.hf_lora_search_supported_only;
            })
            .child(
                text(if supported_only {
                    "Supported only"
                } else {
                    "All Hub LoRAs"
                })
                .font(type_::MONO_CAPTION)
                .color(if supported_only {
                    accent
                } else {
                    t.text_secondary
                }),
            ),
        tips,
        "Filter LoRA search results to adapters targeting a model supported by ligma. Toggle off to browse all Hugging Face LoRAs (unsupported ones are clearly marked).",
    );

    let mut search_row = row().w_full().items_center().gap(4.0).child(
        field_input(
            "hf-lora-search-input",
            &s.hf_lora_search_input,
            "Search HF LoRAs or paste org/repo...",
            t,
        )
        .grow(1.0)
        .min_w(0.0)
        .on_edit(|s: &mut State| &mut s.hf_lora_search_input)
        .on_submit(|s: &mut State, _tx| {
            s.sync_hf_lora_search();
        }),
    );
    if !s.hf_lora_search_input.text.is_empty() {
        search_row = search_row.child(tip(
            el().key("hf-lora-search-clear")
                .role("button")
                .label("Clear LoRA search")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(24.0, 24.0)
                .radius(radius::SM)
                .center()
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(|s: &mut State| s.clear_hf_lora_search())
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Clear the LoRA search query and results",
        ));
    }

    // Build quick model-family filter pills from cached LoRA-capable base models + current results
    // (always offering FLUX.2-klein as a quick starter pill if no base models are cached yet).
    let mut quick_adapters: Vec<(crate::project::ModelAdapter, String)> = Vec::new();
    for m in &s.hf_cached_models {
        if m.category != ModelCategory::Lora
            && m.supported
            && let Some(adapter) = m.detected_adapter
            && crate::models::adapter_supports_lora(adapter, &m.repo_id)
            && !quick_adapters.iter().any(|(a, _)| *a == adapter)
        {
            let hint = crate::models::lora_search_hint_for_model(adapter, &m.repo_id);
            quick_adapters.push((adapter, hint));
        }
    }
    if quick_adapters.is_empty() {
        quick_adapters.push((
            crate::project::ModelAdapter::Flux2KleinKv,
            "FLUX.2-klein-9B".to_owned(),
        ));
    }
    for r in &s.hf_lora_search_results {
        if let Some(adapter) = r.lora.as_ref().and_then(|l| l.target_adapter)
            && !quick_adapters.iter().any(|(a, _)| *a == adapter)
        {
            let hint = crate::models::lora_search_hint_for_model(adapter, "");
            quick_adapters.push((adapter, hint));
        }
    }
    if let Some(active_a) = s.hf_lora_search_adapter
        && !quick_adapters.iter().any(|(a, _)| *a == active_a)
    {
        let hint = crate::models::lora_search_hint_for_model(active_a, "");
        quick_adapters.push((active_a, hint));
    }

    let mut adapter_bar = row()
        .key("hf-lora-adapter-bar")
        .w_full()
        .flex_wrap()
        .gap(4.0)
        .child(tip(
            el().key("hf-lora-adapter-all")
                .role("tab")
                .label("All LoRA models")
                .a11y_selected(s.hf_lora_search_adapter.is_none())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(7.0)
                .py(3.0)
                .radius(radius::SM)
                .fill(if s.hf_lora_search_adapter.is_none() {
                    accent
                } else {
                    t.bg
                })
                .hover_fill(if s.hf_lora_search_adapter.is_none() {
                    accent.mix(Color::WHITE, 0.14)
                } else {
                    t.hover
                })
                .border(
                    1.0,
                    if s.hf_lora_search_adapter.is_none() {
                        accent
                    } else {
                        t.card_border
                    },
                )
                .on_press(|s: &mut State| s.hf_lora_search_adapter = None)
                .child(text("All").font(type_::MONO_CAPTION).color(
                    if s.hf_lora_search_adapter.is_none() {
                        t.knob
                    } else {
                        t.text_secondary
                    },
                )),
            tips,
            "Show LoRAs for all supported models",
        ));

    for (adapter, hint) in quick_adapters {
        let selected = s.hf_lora_search_adapter == Some(adapter);
        let hint_for_cb = hint.clone();
        adapter_bar = adapter_bar.child(tip(
            el().key(format!("hf-lora-adapter-{}", adapter.id()))
                .role("tab")
                .label(format!("Filter {} LoRAs", adapter.label()))
                .a11y_selected(selected)
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(7.0)
                .py(3.0)
                .radius(radius::SM)
                .fill(if selected { accent } else { t.bg })
                .hover_fill(if selected {
                    accent.mix(Color::WHITE, 0.14)
                } else {
                    t.hover
                })
                .border(1.0, if selected { accent } else { t.card_border })
                .on_press(move |s: &mut State| {
                    if s.hf_lora_search_adapter == Some(adapter) {
                        s.hf_lora_search_adapter = None;
                    } else {
                        s.hf_lora_search_adapter = Some(adapter);
                        if s.hf_lora_search_input.text.trim().is_empty() {
                            s.hf_lora_search_input = rune::TextEdit::new(&hint_for_cb);
                            s.sync_hf_lora_search();
                        }
                    }
                })
                .child(text(adapter.label()).font(type_::MONO_CAPTION).color(
                    if selected { t.knob } else { t.text_secondary },
                )),
            tips,
            format!(
                "Filter LoRAs compatible with {} (if search is empty, searches `{hint}` on Hugging Face)",
                adapter.label()
            ),
        ));
    }

    let mut section = col()
        .key("hf-loras-section")
        .w_full()
        .gap(8.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text("SEARCH & DOWNLOAD LORAS")
                        .shrink()
                        .font(type_::SECTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(supported_toggle),
        )
        .child(search_row)
        .child(adapter_bar);

    if let Some(err) = &s.hf_lora_search_error {
        section = section.child(
            text(err.clone())
                .font(type_::MONO_CAPTION)
                .color(danger)
                .wrap(),
        );
    }

    let visible = hub::filter_lora_results(
        &s.hf_lora_search_results,
        s.hf_lora_search_adapter,
        s.hf_lora_search_supported_only,
    );
    let hidden_unsupported = if s.hf_lora_search_supported_only {
        s.hf_lora_search_results
            .iter()
            .filter(|r| !r.supported)
            .count()
    } else {
        0
    };

    if !visible.is_empty() {
        let shown = visible.len().min(20);
        let summary_text = if visible.len() > shown {
            format!(
                "Showing {shown} of {} LoRAs · click to inspect files",
                visible.len()
            )
        } else {
            format!("{shown} LoRA(s) · click any LoRA to inspect .safetensors files & download")
        };
        let mut results_col = col().key("hf-lora-search-results").w_full().gap(6.0).child(
            text(summary_text)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );

        for (idx, item) in visible.iter().take(20).enumerate() {
            let cached_model = s.cached_model_for(&item.repo_id);
            let cached = cached_model.is_some_and(|m| !m.incomplete);
            let incomplete = cached_model.is_some_and(|m| m.incomplete);
            let downloading_this = s.hf_download.active_repo() == Some(item.repo_id.as_str());
            let expanded = s.hf_expanded_repo.as_deref() == Some(item.repo_id.as_str())
                && s.hf_inspected_cached_repo.as_deref() != Some(item.repo_id.as_str());
            let repo_for_toggle = item.repo_id.clone();
            let repo_for_ctx = item.repo_id.clone();

            let target_lbl = item
                .lora
                .as_ref()
                .map(|l| l.target_label.as_str())
                .unwrap_or("Unknown base");

            let support_badge = if item.supported {
                el().px(5.0)
                    .py(1.0)
                    .radius(3.0)
                    .fill(ok_color.alpha(0.18))
                    .child(
                        text(format!("Supported · {target_lbl}"))
                            .font(type_::MONO_CAPTION)
                            .color(ok_color),
                    )
            } else {
                el().px(5.0)
                    .py(1.0)
                    .radius(3.0)
                    .fill(t.control_track)
                    .child(
                        text(format!("Not supported · {target_lbl}"))
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary),
                    )
            };

            let mut meta_parts: Vec<String> = Vec::new();
            if item.downloads > 0 {
                meta_parts.push(format!("↓ {}", format_compact_count(item.downloads)));
            }
            if item.gated {
                meta_parts.push("gated".to_owned());
            }
            if let Some(trig) = item.lora.as_ref().and_then(|l| l.trigger_words.first()) {
                meta_parts.push(format!("trigger: \"{trig}\""));
            }
            let meta_line = meta_parts.join(" · ");

            let right_control = if downloading_this {
                text("Active").font(type_::MONO_CAPTION).color(accent)
            } else if cached {
                text("Cached").font(type_::MONO_CAPTION).color(ok_color)
            } else if incomplete {
                text("Incomplete")
                    .font(type_::MONO_CAPTION)
                    .color(warn_color)
            } else {
                text(if expanded { "Hide" } else { "Files" })
                    .font(type_::MONO_CAPTION)
                    .color(if item.supported {
                        accent
                    } else {
                        t.text_secondary
                    })
            };

            let row_tip = if item.supported {
                format!(
                    "`{}` — Supported LoRA for {target_lbl}. Click to inspect .safetensors files and download. Right-click to open on Hugging Face.",
                    item.repo_id
                )
            } else {
                format!(
                    "`{}` targets {target_lbl}, which is not supported for LoRA inference in ligma. Click to inspect files or right-click to open on Hugging Face.",
                    item.repo_id
                )
            };

            let mut info_col = col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0)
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
                    row()
                        .w_full()
                        .flex_wrap()
                        .items_center()
                        .gap(5.0)
                        .child(support_badge),
                );
            if !meta_line.is_empty() {
                info_col = info_col.child(
                    text(meta_line)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                );
            }

            let header = row()
                .key(format!("hf-lora-result-toggle-{idx}"))
                .role("button")
                .label(format!("Inspect LoRA files for {}", item.repo_id))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .padding(8.0)
                .radius(radius::SM)
                .hover_fill(t.hover.alpha(0.65))
                .on_press(move |s: &mut State| {
                    s.hf_inspected_cached_repo = None;
                    s.toggle_expand_hf_repo(repo_for_toggle.clone());
                })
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
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(if expanded { "▾" } else { "▸" })
                                .font(type_::MONO_CAPTION)
                                .color(if expanded { accent } else { t.text_secondary }),
                        )
                        .child(info_col),
                )
                .child(right_control);

            let mut card = col()
                .key(format!("hf-lora-result-{idx}"))
                .w_full()
                .radius(radius::SM)
                .fill(t.bg)
                .border(
                    1.0,
                    if expanded {
                        accent.alpha(0.55)
                    } else {
                        t.card_border
                    },
                )
                .opacity(if item.supported { 1.0 } else { 0.72 })
                .child(tip(header, tips, row_tip));

            if expanded {
                card = card.child(hairline(t.separator)).child(
                    col().w_full().padding(8.0).child(hf_variant_inspector(
                        s,
                        &item.repo_id,
                        None,
                        t,
                        accent,
                    )),
                );
            }

            results_col = results_col.child(card);
        }

        section = section.child(results_col);
    } else if hidden_unsupported > 0 {
        section = section.child(
            text(format!(
                "No supported LoRAs matched ({hidden_unsupported} unsupported hidden — click 'Supported only' to view all)."
            ))
            .key("hf-lora-search-hidden-note")
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
        );
    }

    // Inspected cached LoRA file browser card (when "+ Inspect files" is clicked on a cached LoRA).
    if let Some(inspected_repo) = s.hf_inspected_cached_repo.as_deref()
        && s.hf_expanded_repo.as_deref() == Some(inspected_repo)
    {
        section = section.child(
            col()
                .key("hf-inspected-cached-card")
                .w_full()
                .padding(8.0)
                .gap(8.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, accent.alpha(0.55))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(format!("LoRA Files · {inspected_repo}"))
                                .shrink()
                                .min_w(0.0)
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            el().key("hf-inspected-cached-close")
                                .role("button")
                                .label("Close LoRA file inspector")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(22.0, 22.0)
                                .radius(radius::SM)
                                .center()
                                .fill(t.control_track)
                                .hover_fill(t.hover)
                                .on_press(|s: &mut State| {
                                    s.hf_inspected_cached_repo = None;
                                    s.hf_expanded_repo = None;
                                })
                                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        ),
                )
                .child(hf_variant_inspector(s, inspected_repo, None, t, accent)),
        );
    }

    // Downloaded LoRAs table card.
    let cached_loras: Vec<&CachedModel> = s
        .hf_cached_models
        .iter()
        .filter(|m| m.category == ModelCategory::Lora)
        .collect();

    let mut lora_card = col()
        .key("hf-cat-lora")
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
                .gap(8.0)
                .child(text("Downloaded LoRAs").font(type_::LABEL).color(t.text))
                .child(
                    row()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(cached_loras.len().to_string())
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        )
                        .child(if s.hf_cache_scanning {
                            el().key("hf-lora-cache-refresh")
                                .role("button")
                                .label("Scanning Hugging Face cache")
                                .aria_disabled(true)
                                .w(74.0)
                                .h(24.0)
                                .radius(radius::SM)
                                .center()
                                .fill(t.card)
                                .border(1.0, t.card_border)
                                .opacity(0.7)
                                .child(
                                    text("Syncing...")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                )
                        } else {
                            tip(
                                secondary_button(
                                    "hf-lora-cache-refresh",
                                    "Refresh",
                                    t,
                                    accent,
                                    |s: &mut State| s.spawn_scan_hf_cache(),
                                )
                                .w(74.0)
                                .h(24.0),
                                tips,
                                "Rescan the local Hugging Face hub cache for downloaded LoRAs",
                            )
                        }),
                ),
        );
    if let Some((srv, _)) = s.selected_remote_server() {
        lora_card = lora_card.child(
            text(format!(
                "Showing local cache. Remote server {} cache is synced automatically when connected.",
                srv.display_name()
            ))
            .key("hf-lora-remote-cache-note")
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
        );
    }

    if cached_loras.is_empty() {
        lora_card = lora_card.child(
            text("No cached LoRAs — search above to download LoRA adapters for supported models")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let header_row = row()
            .w_full()
            .items_center()
            .pb(4.0)
            .child(
                text("LoRA")
                    .grow(1.0)
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(el().w(8.0).h(1.0))
            .child(
                text("Size")
                    .w(s.hf_size_col_w)
                    .align(Align::End)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(el().w(DELETE_COL_W).h(1.0));

        let mut table = col()
            .w_full()
            .gap(4.0)
            .child(header_row)
            .child(hairline(t.separator));

        for (idx, model) in cached_loras.into_iter().enumerate() {
            let model_for_del = model.clone();
            let model_for_ctx = model.clone();
            let repo_for_ctx = model.repo_id.clone();
            let repo_for_resume = model.repo_id.clone();
            let unsupported = !model.supported;
            let incomplete = model.incomplete;
            let lora_meta = model.lora.as_ref();
            let weight_count = lora_meta.map(|l| l.weight_files.len()).unwrap_or(0);
            let has_triggers = lora_meta.is_some_and(|l| !l.trigger_words.is_empty());
            let has_details = weight_count > 1 || has_triggers || model.incomplete_bytes > 0;
            let cached_expanded =
                has_details && s.hf_expanded_cached_repos.contains(&model.repo_id);

            let has_installed_base = lora_meta.is_some_and(|lm| {
                s.hf_cached_models.iter().any(|base| {
                    base.category != ModelCategory::Lora
                        && base.supported
                        && !base.incomplete
                        && base.detected_adapter.is_some_and(|a| {
                            crate::models::is_lora_compatible_with_model(lm, a, &base.repo_id)
                        })
                })
            });

            let target_label = lora_meta
                .map(|l| l.target_label.as_str())
                .unwrap_or("Unknown base");

            let name_tip = if incomplete {
                format!(
                    "{} (Incomplete) · Download was interrupted. Click Resume or delete from cache.",
                    model.repo_id
                )
            } else if unsupported {
                format!(
                    "{} (Not supported) · Targets `{target_label}`, which is not supported for LoRA inference in ligma. Kept here so you can inspect disk usage or delete it.",
                    model.repo_id
                )
            } else if has_installed_base {
                format!(
                    "{} (Supported · {target_label}) · Compatible base model installed — selectable in Simple Tuning. Right-click for actions.",
                    model.repo_id
                )
            } else {
                format!(
                    "{} (Supported · {target_label}) · Supported by ligma, but no matching cached {target_label} base model was found yet. Right-click for actions.",
                    model.repo_id
                )
            };

            let mut name_row = row()
                .grow(1.0)
                .min_w(0.0)
                .items_center()
                .gap(4.0)
                .pr(4.0)
                .opacity(if unsupported { 0.58 } else { 1.0 });

            if has_details {
                let repo_toggle = model.repo_id.clone();
                name_row = name_row.child(
                    el().key(format!("hf-cached-toggle-hf-cat-lora-{idx}"))
                        .role("button")
                        .label(format!("Toggle cached LoRA files for {}", model.repo_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(2.0)
                        .on_press(move |s: &mut State| {
                            if !s.hf_expanded_cached_repos.remove(&repo_toggle) {
                                s.hf_expanded_cached_repos.insert(repo_toggle.clone());
                            }
                        })
                        .child(
                            text(if cached_expanded { "▾" } else { "▸" })
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                );
            }

            name_row = name_row.child(
                text(model.repo_id.clone())
                    .shrink()
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(if unsupported {
                        t.text_secondary
                    } else {
                        t.text
                    })
                    .truncate(),
            );

            if incomplete {
                name_row = name_row.child(
                    el().key(format!("hf-incomplete-hf-cat-lora-{idx}"))
                        .role("button")
                        .label(format!(
                            "Resume incomplete LoRA download for {}",
                            model.repo_id
                        ))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(4.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(warn_color.alpha(0.22))
                        .hover_fill(warn_color.alpha(0.35))
                        .on_press(move |s: &mut State| {
                            s.resume_hf_download(repo_for_resume.clone());
                        })
                        .child(
                            text("Incomplete · Resume")
                                .font(type_::MONO_CAPTION)
                                .color(warn_color),
                        ),
                );
            } else if unsupported {
                name_row = name_row.child(
                    el().key(format!("hf-unsupported-hf-cat-lora-{idx}"))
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
            } else if has_installed_base {
                name_row = name_row.child(
                    el().key(format!("hf-lora-supported-{idx}"))
                        .px(4.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(ok_color.alpha(0.18))
                        .child(
                            text(format!("✓ {target_label}"))
                                .font(type_::MONO_CAPTION)
                                .color(ok_color),
                        ),
                );
            } else {
                name_row = name_row.child(
                    el().key(format!("hf-lora-supported-{idx}"))
                        .px(4.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(accent.alpha(0.14))
                        .child(
                            text(target_label.to_owned())
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        ),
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
                                cached_model: Some(Box::new(model_for_ctx.clone())),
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
                            .w(s.hf_size_col_w)
                            .align(Align::End)
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .opacity(if unsupported { 0.58 } else { 1.0 }),
                    )
                    .child(
                        row().w(DELETE_COL_W).h(20.0).center().child(tip(
                            el().key(format!("hf-delete-hf-cat-lora-{idx}"))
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
                            format!(
                                "Delete LoRA `{}` from your local Hugging Face cache",
                                model.repo_id
                            ),
                        )),
                    ),
            );

            if cached_expanded {
                let mut sub_col = col()
                    .w_full()
                    .pl(14.0)
                    .pr(4.0)
                    .py(4.0)
                    .gap(4.0)
                    .radius(radius::SM)
                    .fill(t.card);

                if let Some(lm) = lora_meta {
                    if !lm.trigger_words.is_empty() {
                        sub_col = sub_col.child(
                            text(format!("Trigger: \"{}\"", lm.trigger_words.join("\", \"")))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                        );
                    }
                    for (f_idx, wf) in lm.weight_files.iter().enumerate() {
                        let req = DeleteHfVariantConfirmState {
                            model: model.clone(),
                            variant_label: wf.path.clone(),
                            files: vec![wf.path.clone()],
                            size_bytes: wf.size_bytes,
                        };
                        sub_col = sub_col.child(
                            row()
                                .w_full()
                                .items_center()
                                .justify_between()
                                .gap(6.0)
                                .child(
                                    text(wf.path.clone())
                                        .shrink()
                                        .min_w(0.0)
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text)
                                        .truncate(),
                                )
                                .child(
                                    text(cache::format_bytes(wf.size_bytes))
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                )
                                .child(tip(
                                    el().key(format!("hf-cached-lora-file-del-{idx}-{f_idx}"))
                                        .role("button")
                                        .label(format!("Delete {} {}", model.repo_id, wf.path))
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .size(18.0, 18.0)
                                        .radius(radius::SM)
                                        .center()
                                        .hover_fill(danger.alpha(0.25))
                                        .on_press(move |s: &mut State| {
                                            s.hf_confirm_delete_variant = Some(req.clone());
                                        })
                                        .child(
                                            text("x")
                                                .font(type_::MONO_CAPTION)
                                                .color(t.text_secondary),
                                        ),
                                    tips,
                                    format!("Delete only `{}` from cache", wf.path),
                                )),
                        );
                    }
                }

                if model.incomplete_bytes > 0 {
                    let model_for_clean = model.clone();
                    sub_col = sub_col.child(
                        row()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                text(format!(
                                    "Partial downloads ({} file(s))",
                                    model.incomplete_blob_count
                                ))
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(warn_color)
                                .truncate(),
                            )
                            .child(
                                el().key(format!("hf-cached-clean-lora-{idx}"))
                                    .role("button")
                                    .label(format!("Clean partial downloads for {}", model.repo_id))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(1.0)
                                    .radius(3.0)
                                    .fill(danger.alpha(0.18))
                                    .hover_fill(danger.alpha(0.32))
                                    .on_press(move |s: &mut State| {
                                        s.spawn_clean_hf_incomplete_blobs(model_for_clean.clone());
                                    })
                                    .child(text("Clean").font(type_::MONO_CAPTION).color(danger)),
                            ),
                    );
                }

                let repo_add = model.repo_id.clone();
                sub_col = sub_col.child(
                    row().w_full().justify_end().pt(2.0).child(tip(
                        el().key(format!("hf-cached-add-lora-files-{idx}"))
                            .role("button")
                            .label(format!("Inspect all files for {}", model.repo_id))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(3.0)
                            .radius(radius::SM)
                            .fill(accent.alpha(0.16))
                            .hover_fill(accent.alpha(0.28))
                            .on_press(move |s: &mut State| {
                                s.inspect_cached_hf_repo_variants(repo_add.clone());
                            })
                            .child(
                                text("+ Inspect files")
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                        tips,
                        format!(
                            "Inspect all available .safetensors files for `{}` on Hugging Face",
                            model.repo_id
                        ),
                    )),
                );

                table = table.child(sub_col);
            }
        }

        lora_card = lora_card.child(table);
    }

    section.child(lora_card)
}

fn hf_download_banner(s: &State, t: Theme, accent: Color) -> Option<El> {
    let DownloadState::Downloading {
        detail, progress, ..
    } = &s.hf_download
    else {
        return None;
    };
    let frac = progress.unwrap_or(0.0).clamp(0.0, 1.0);
    let pct_label = match progress {
        Some(p) => format!("{}%", (p.clamp(0.0, 1.0) * 100.0).round() as u32),
        None => "...".to_owned(),
    };
    let fill_grow = frac.max(0.001);
    let rem_grow = (1.0 - frac).max(0.001);

    Some(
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
                            .min_w(0.0)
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
    )
}
