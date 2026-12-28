//! Interactive first-run welcome tour modal.

use rune::tok::{self, Theme, radius, type_};
use rune::{Color, Cursor, El, Tx, col, el, hairline, icon, row, secret_input, text};

use super::{modal_backdrop, modal_card};
use crate::State;
use crate::hf::auth::HfAuthState;
use crate::hf::cache::ModelCategory;
use crate::hf::hub::DownloadState;
use crate::icons::ICON_APP_L;
use crate::ui::widgets::{primary_button, secondary_button, tip};

pub(crate) fn welcome_tour_modal(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let step = s.tour_step.min(4);
    let step_titles = [
        "1. Welcome",
        "2. Dependencies",
        "3. Hugging Face",
        "4. Starter Model",
        "5. Test Project",
    ];

    let mut step_pills = row().w_full().gap(4.0).flex_wrap();
    for (idx, title) in step_titles.iter().enumerate() {
        let active = idx == step;
        let done = idx < step;
        step_pills = step_pills.child(
            el().key(format!("tour-step-pill-{idx}"))
                .role("button")
                .label(*title)
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(3.0)
                .radius(4.0)
                .fill(if active {
                    accent.alpha(0.22)
                } else if done {
                    ok_color.alpha(0.14)
                } else {
                    t.bg
                })
                .border(
                    1.0,
                    if active {
                        accent
                    } else if done {
                        ok_color.alpha(0.45)
                    } else {
                        t.card_border
                    },
                )
                .on_press(move |s: &mut State| {
                    s.tour_step = idx;
                })
                .child(text(*title).font(type_::MONO_CAPTION).color(if active {
                    accent
                } else if done {
                    ok_color
                } else {
                    t.text_secondary
                })),
        );
    }

    let starter_model_id = "black-forest-labs/FLUX.2-klein-4B";
    let starter_incomplete = s.is_model_incomplete(starter_model_id);
    let cached_starter_name = s
        .hf_cached_models
        .iter()
        .find(|m| !m.incomplete && m.supported && m.repo_id.eq_ignore_ascii_case(starter_model_id))
        .or_else(|| {
            s.hf_cached_models.iter().find(|m| {
                !m.incomplete
                    && m.supported
                    && m.category == ModelCategory::ImageGeneration
                    && m.repo_id.to_ascii_lowercase().contains("flux")
            })
        })
        .map(|m| m.repo_id.clone());
    let has_cached_image_model = cached_starter_name.is_some();

    let step_body = match step {
        0 => {
            let (gpu_summary, ram_summary) = if let Some(hw) = s.hardware.as_ref() {
                let gpu = if let Some(name) = hw.gpu_name.as_deref() {
                    if hw.vram_mb > 0 {
                        if hw.unified_memory {
                            format!(
                                "{name} ({:.1} GB unified memory / GMEM)",
                                hw.vram_mb as f64 / 1024.0
                            )
                        } else {
                            format!("{name} ({:.1} GB VRAM)", hw.vram_mb as f64 / 1024.0)
                        }
                    } else {
                        name.to_owned()
                    }
                } else {
                    "No dedicated GPU detected (CPU / remote LAN worker mode)".to_owned()
                };
                let ram = format!(
                    "RAM: {:.1} GB · Tier: {}",
                    hw.system_ram_mb as f64 / 1024.0,
                    hw.tier.label()
                );
                (gpu, ram)
            } else {
                (
                    "Detecting hardware...".to_owned(),
                    "RAM: probing...".to_owned(),
                )
            };
            col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Welcome to ligma")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text("Local Image Generation and Media Application — a native Rust GPU-rendered studio for local image, video, and audio generation (FLUX.3/2/1, Ideogram 4.6, Qwen-Image, Z-Image, SDXL/3.5, Wan 2.2, MiniMax-H3, LTX-2, MMAudio, MusicGen, MLX Audio), Apple Silicon MLX, Story & Character Studios, built-in LoRA training, Video Post-Processing, Vision I2T & local LLM prompt expansion, and LAN offloading.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    col()
                        .w_full()
                        .padding(10.0)
                        .gap(6.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .border(1.0, t.card_border)
                        .child(
                            text("DETECTED HARDWARE")
                                .font(type_::SECTION)
                                .color(t.text_secondary),
                        )
                        .child(
                            text(format!("GPU: {gpu_summary}"))
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .wrap(),
                        )
                        .child(
                            text(ram_summary)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                )
                .child(
                    text("This quick tour will check your Python runtime, help you optionally sign in to Hugging Face, suggest a fast lightweight starter model, and scaffold an \"Orange Cat by the Fireplace\" test project.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
        }
        1 => {
            let missing_req = s.deps.missing_required().len();
            let status_line = if missing_req == 0 {
                "All required Python & media dependencies are installed and ready.".to_owned()
            } else {
                format!(
                    "{missing_req} required dependencies are missing. Click below to set up the isolated .venv automatically."
                )
            };
            let mut c = col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Python & Runtime Dependencies")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text(status_line)
                        .font(type_::BODY)
                        .color(if missing_req == 0 {
                            ok_color
                        } else {
                            warn_color
                        })
                        .wrap(),
                );
            let mut list_box = col()
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(radius::SM)
                .fill(t.bg)
                .border(1.0, t.card_border);
            for item in s.deps.items.iter().take(6) {
                let badge_col = if item.installed { ok_color } else { warn_color };
                list_box = list_box.child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .child(text(item.name.clone()).font(type_::LABEL).color(t.text))
                        .child(
                            text(if item.installed {
                                if item.detail.is_empty() {
                                    "Installed".to_owned()
                                } else {
                                    item.detail.clone()
                                }
                            } else {
                                "Missing".to_owned()
                            })
                            .shrink()
                            .min_w(0.0)
                            .font(type_::MONO_CAPTION)
                            .color(badge_col)
                            .truncate(),
                        ),
                );
            }
            c = c.child(list_box);
            let btn_label = if s.dep_installing {
                "Installing dependencies..."
            } else if missing_req == 0 {
                "Re-check Dependencies"
            } else {
                "Install Required Dependencies"
            };
            c.child(row().w_full().gap(8.0).child(tip(
                primary_button(
                    "tour-install-deps",
                    btn_label,
                    accent,
                    t.knob,
                    |s: &mut State| {
                        if !s.dep_installing {
                            if s.deps.missing_required().is_empty() {
                                s.spawn_check_dependencies();
                            } else {
                                s.spawn_install_dependencies();
                            }
                        }
                    },
                ),
                tips,
                "Create/update the isolated .venv and install required PyTorch/diffusers packages",
            )))
        }
        2 => {
            let auth_summary = match &s.hf_auth {
                HfAuthState::SignedIn { username, .. } => {
                    format!("Signed in to Hugging Face as @{username}.")
                }
                HfAuthState::SigningIn => {
                    "Waiting for Hugging Face sign-in in your browser...".to_owned()
                }
                HfAuthState::Error(e) => format!("Auth error: {e}"),
                HfAuthState::SignedOut => {
                    "Not signed in. Open models like FLUX.2-klein-4B work without logging in, while gated models require a free Hugging Face account.".to_owned()
                }
                HfAuthState::Verifying => "Checking Hugging Face credentials...".to_owned(),
            };
            let is_signed_in = matches!(&s.hf_auth, HfAuthState::SignedIn { .. });
            let is_signing_in = matches!(&s.hf_auth, HfAuthState::SigningIn);
            let mut c = col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Hugging Face Sign In (Optional)")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text(auth_summary)
                        .font(type_::BODY)
                        .color(if is_signed_in {
                            ok_color
                        } else {
                            t.text_secondary
                        })
                        .wrap(),
                );
            if !is_signed_in {
                if is_signing_in {
                    c = c.child(secondary_button(
                        "tour-hf-oauth-cancel",
                        "Cancel Sign-In",
                        t,
                        accent,
                        |s: &mut State| s.cancel_hf_oauth_login(),
                    ));
                } else {
                    c = c
                        .child(
                            row()
                                .w_full()
                                .gap(8.0)
                                .child(tip(
                                    primary_button(
                                        "tour-hf-oauth-signin",
                                        "Sign in with Hugging Face",
                                        accent,
                                        t.knob,
                                        |s: &mut State| s.spawn_hf_oauth_login(),
                                    ),
                                    tips,
                                    "Sign in seamlessly via Hugging Face OAuth 2.0 (PKCE) in your browser",
                                ))
                                .child(tip(
                                    secondary_button(
                                        "tour-hf-create-account",
                                        "Create Free Account",
                                        t,
                                        accent,
                                        |s: &mut State| s.open_hf_signup_in_browser(),
                                    ),
                                    tips,
                                    "Create a free Hugging Face account in your browser",
                                )),
                        )
                        .child(
                            el().key("tour-hf-token-fallback-toggle")
                                .role("button")
                                .label("Toggle manual token entry")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .on_press(|s: &mut State| {
                                    s.hf_show_token_fallback = !s.hf_show_token_fallback;
                                })
                                .child(
                                    text(if s.hf_show_token_fallback {
                                        "Hide manual token entry ▾"
                                    } else {
                                        "Or paste an access token ▸"
                                    })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                                ),
                        );
                    if s.hf_show_token_fallback {
                        c = c.child(
                            row()
                                .w_full()
                                .gap(8.0)
                                .items_center()
                                .child(
                                    secret_input(&s.hf_token_input, type_::BODY)
                                        .key("tour-hf-token-input")
                                        .label("Hugging Face Access Token")
                                        .placeholder("hf_...", t.text_secondary)
                                        .grow(1.0)
                                        .min_w(160.0)
                                        .px(10.0)
                                        .py(6.0)
                                        .radius(radius::SM)
                                        .fill(t.bg)
                                        .border(1.0, t.card_border)
                                        .color(t.text)
                                        .on_secret_edit(|s: &mut State| &mut s.hf_token_input)
                                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                                            s.submit_hf_login()
                                        }),
                                )
                                .child(primary_button(
                                    "tour-hf-signin",
                                    "Sign In",
                                    accent,
                                    t.knob,
                                    |s: &mut State| s.submit_hf_login(),
                                ))
                                .child(secondary_button(
                                    "tour-hf-get-token",
                                    "Create Token",
                                    t,
                                    accent,
                                    |s: &mut State| s.open_hf_signin_in_browser(),
                                )),
                        );
                    }
                }
            }
            c
        }
        3 => {
            let dl_line = match &s.hf_download {
                DownloadState::Downloading {
                    repo_id,
                    detail,
                    progress,
                    ..
                } => {
                    let pct = progress
                        .map(|f| format!("{:.0}% — ", f * 100.0))
                        .unwrap_or_default();
                    Some(format!("Downloading {repo_id}: {pct}{detail}"))
                }
                DownloadState::Idle => None,
            };
            let mut c = col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Download a Lightweight Starter Model")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text("To run your first local image generation quickly (no LLM prompt expansion needed), we recommend FLUX.2-klein-4B — an open Apache-2.0 4-step text-to-image model.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    col()
                        .w_full()
                        .padding(10.0)
                        .gap(6.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .border(1.0, t.card_border)
                        .child(
                            text(if let Some(cached) = &cached_starter_name {
                                format!("Image model already cached: {cached}")
                            } else if starter_incomplete {
                                format!("Incomplete download detected: {starter_model_id} (resume to finish missing weights)")
                            } else {
                                format!("Recommended: {starter_model_id}")
                            })
                            .font(type_::MONO_CAPTION)
                            .color(if has_cached_image_model {
                                ok_color
                            } else if starter_incomplete {
                                warn_color
                            } else {
                                accent
                            })
                            .wrap(),
                        )
                        .child(
                            text("4 inference steps · Text-to-Image · Works out of the box without LLM expansion")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                        ),
                );
            if let Some(line) = dl_line {
                c = c.child(text(line).font(type_::MONO_CAPTION).color(accent).wrap());
            }
            if !has_cached_image_model {
                let is_running = s.hf_download.is_downloading();
                c = c.child(
                    row().w_full().gap(8.0).child(tip(
                        primary_button(
                            "tour-download-starter",
                            if is_running {
                                "Downloading..."
                            } else if starter_incomplete {
                                "Resume FLUX.2-klein-4B"
                            } else {
                                "Download FLUX.2-klein-4B"
                            },
                            accent,
                            t.knob,
                            |s: &mut State| {
                                if !s.hf_download.is_downloading() {
                                    s.spawn_hf_download(
                                        "black-forest-labs/FLUX.2-klein-4B".to_owned(),
                                    );
                                }
                            },
                        ),
                        tips,
                        "Download the lightweight open FLUX.2-klein-4B model to your local Hugging Face cache",
                    )),
                );
            }
            c
        }
        _ => {
            let model_preview = cached_starter_name.unwrap_or_else(|| starter_model_id.to_owned());
            col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Create Your First Test Project")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text("Let's create a ready-to-run starter project called \"Orange Cat by the Fireplace\" with a single queued text-to-image work item (4 steps, 1024x1024, no LLM expansion).")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    col()
                        .w_full()
                        .padding(10.0)
                        .gap(4.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .border(1.0, t.card_border)
                        .child(
                            text(format!("Model: {model_preview}"))
                                .font(type_::MONO_CAPTION)
                                .color(accent)
                                .wrap(),
                        )
                        .child(
                            text("Prompt: \"A cozy orange tabby cat curled up peacefully asleep on a soft woven rug in front of a crackling stone fireplace, warm golden firelight...\"")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                        ),
                )
                .child(
                    text("Once created, simply click Run Queue in the bottom-right Working Queue panel to generate your first image!")
                        .font(type_::BODY)
                        .color(t.text)
                        .wrap(),
                )
        }
    };

    let mut footer_right = row().gap(8.0);
    if step > 0 {
        footer_right = footer_right.child(secondary_button(
            "tour-back",
            "Back",
            t,
            accent,
            |s: &mut State| {
                s.tour_step = s.tour_step.saturating_sub(1);
            },
        ));
    }
    if step < 4 {
        footer_right = footer_right.child(primary_button(
            "tour-next",
            "Next",
            accent,
            t.knob,
            |s: &mut State| {
                s.tour_step = (s.tour_step + 1).min(4);
            },
        ));
    } else {
        footer_right = footer_right.child(primary_button(
            "tour-create-starter",
            "Create Starter Project & Finish",
            accent,
            t.knob,
            |s: &mut State| s.create_starter_cat_project(),
        ));
    }

    let dialog = modal_card("welcome-tour-modal", 560.0, accent.alpha(0.55), t)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    row()
                        .items_center()
                        .gap(8.0)
                        .child(icon(&ICON_APP_L, 22.0))
                        .child(text("ligma Welcome Tour").font(type_::TITLE).color(t.text)),
                )
                .child(
                    text(format!("Step {} of 5", step + 1))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(step_pills)
        .child(hairline(t.separator))
        .child(step_body)
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(tip(
                    secondary_button("tour-skip", "Skip Tour", t, accent, |s: &mut State| {
                        s.finish_welcome_tour()
                    }),
                    tips,
                    "Close the tour (you can relaunch it anytime from Settings)",
                ))
                .child(footer_right),
        );

    modal_backdrop("welcome-tour-backdrop", dialog)
}
