//! Minimal Rune shell for ligma (Local Image Generation and Media Application).
//! Starts from Rune's `examples/hello` pattern: single state struct, declarative view,
//! spring-animated switch, and headless verification via `--snap` / `--tree`.
//!
//! Run:     `cargo run`
//! Headless:`cargo run -- --snap target/ligma.png --scene video`

#![forbid(unsafe_code)]

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{AppSpec, Cx, El, col, el, row, text};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Mode {
    #[default]
    Image,
    Video,
}

impl Mode {
    fn title(self) -> &'static str {
        match self {
            Mode::Image => "Image (FLUX)",
            Mode::Video => "Video (WAN)",
        }
    }

    fn pipeline_note(self) -> &'static str {
        match self {
            Mode::Image => "PyTorch / diffusers · FLUX image pipeline (not wired yet)",
            Mode::Video => "PyTorch / diffusers · WAN video pipeline (not wired yet)",
        }
    }
}

#[derive(Default)]
struct State {
    mode: Mode,
    expand_prompt: bool,
    light: bool,
}

fn view(s: &State, _: &mut Cx<State>) -> El {
    let dark = !s.light;
    let t = tok::theme(dark);
    let accent = tok::accent(0, dark);

    let header = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(12.0)
        .child(
            col()
                .gap(2.0)
                .shrink()
                .child(text("ligma").font(type_::TITLE).color(t.text))
                .child(
                    text("Local Image Generation and Media Application")
                        .font(type_::LABEL)
                        .color(t.text_secondary)
                        .truncate(),
                ),
        )
        .child(status_pill("Backend: idle", t));

    let mode_bar = row()
        .key("mode-bar")
        .role("tablist")
        .gap(4.0)
        .padding(4.0)
        .radius(radius::MD)
        .fill(t.control_track)
        .child(mode_tab(
            "mode-image",
            Mode::Image,
            s.mode == Mode::Image,
            t,
            accent,
        ))
        .child(mode_tab(
            "mode-video",
            Mode::Video,
            s.mode == Mode::Video,
            t,
            accent,
        ));

    let expand_card = card(t).key("stage-prompt").child(
        row()
            .w_full()
            .justify_between()
            .items_center()
            .gap(12.0)
            .child(
                col()
                    .gap(2.0)
                    .shrink()
                    .child(
                        text("1. Prompt & expansion")
                            .font(type_::LABEL)
                            .color(t.text),
                    )
                    .child(
                        text(if s.expand_prompt {
                            "Local LLM expansion enabled (stub)"
                        } else {
                            "Direct prompt input (stub)"
                        })
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                    ),
            )
            .child(toggle_switch(
                "expand-switch",
                "expand-knob",
                "Expand prompt",
                s.expand_prompt,
                t,
                accent,
                |s: &mut State| s.expand_prompt = !s.expand_prompt,
            )),
    );

    let generation_card = stage_card(
        "stage-generation",
        "2. Generation worker",
        s.mode.pipeline_note(),
        t,
    );

    let output_card = stage_card(
        "stage-output",
        "3. Output preview",
        "Generated stills and clips will render here.",
        t,
    );

    col()
        .w_full()
        .h_full()
        .padding(24.0)
        .gap(16.0)
        .fill(t.bg)
        .child(header)
        .child(mode_bar)
        .child(expand_card)
        .child(generation_card)
        .child(output_card)
}

fn mode_tab(key: &'static str, mode: Mode, selected: bool, t: Theme, accent: rune::Color) -> El {
    el().key(key)
        .role("tab")
        .label(mode.title())
        .a11y_selected(selected)
        .focusable(true)
        .grow(1.0)
        .h(30.0)
        .center()
        .radius(radius::SM)
        .fill(if selected {
            accent
        } else {
            t.control_track.alpha(0.0)
        })
        .hover_fill(if selected { accent } else { t.hover })
        .motion(motion::SNAPPY)
        .on_press(move |s: &mut State| s.mode = mode)
        .child(text(mode.title()).font(type_::LABEL).color(if selected {
            t.knob
        } else {
            t.text_secondary
        }))
}

fn toggle_switch(
    key: &'static str,
    knob_key: &'static str,
    label: &'static str,
    on: bool,
    t: Theme,
    accent: rune::Color,
    on_press: fn(&mut State),
) -> El {
    let knob = el()
        .key(knob_key)
        .size(18.0, 18.0)
        .radius(9.0)
        .fill(t.knob)
        .absolute(if on { 18.0 } else { 2.0 }, 2.0);
    el().key(key)
        .role("switch")
        .label(label)
        .checked(on)
        .focusable(true)
        .size(38.0, 22.0)
        .radius(11.0)
        .fill(if on { accent } else { t.control_off })
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(knob)
}

fn card(t: Theme) -> El {
    col()
        .w_full()
        .padding(14.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(t.card)
        .border(1.0, t.card_border)
}

fn stage_card(key: &'static str, title: &'static str, detail: &'static str, t: Theme) -> El {
    card(t)
        .key(key)
        .child(text(title).font(type_::LABEL).color(t.text))
        .child(
            text(detail)
                .font(type_::BODY)
                .color(t.text_secondary)
                .wrap(),
        )
}

fn status_pill(label: &'static str, t: Theme) -> El {
    row()
        .key("backend-status")
        .px(10.0)
        .py(4.0)
        .radius(999.0)
        .fill(t.card)
        .border(1.0, t.card_border)
        .center_y()
        .child(
            text(label)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        )
}

fn main() {
    rune::run(AppSpec::<State> {
        min_size: Some((420.0, 340.0)),
        scenes: &[
            ("default", |_| {}),
            ("video", |s| {
                s.mode = Mode::Video;
                s.expand_prompt = true;
            }),
            ("light", |s| s.light = true),
        ],
        ..AppSpec::new("ligma", (560.0, 360.0), State::default, view)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    #[test]
    fn mode_tabs_switch_between_image_and_video() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(State::default(), view, (560.0, 360.0), env);
        rt.frame(0.0);
        assert_eq!(rt.state.mode, Mode::Image);

        let (x, y) = rt.find("mode-video").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.mode, Mode::Video);

        let (x, y) = rt.find("mode-image").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert_eq!(rt.state.mode, Mode::Image);
    }

    #[test]
    fn expand_switch_flips_and_springs_across() {
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(State::default(), view, (560.0, 360.0), env);
        rt.frame(0.0);
        let knob_x = |rt: &Runtime<State>| rt.presented("expand-knob").unwrap().0[0];
        let off = knob_x(&rt);

        let (x, y) = rt.find("expand-switch").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        for _ in 0..6 {
            rt.frame(1.0 / 60.0);
        }
        assert!(rt.state.expand_prompt);
        let mid = knob_x(&rt);
        for _ in 0..60 {
            rt.frame(1.0 / 60.0);
        }
        let on = knob_x(&rt);
        assert!(
            off < mid && mid < on,
            "the knob travels: {off} -> {mid} -> {on}"
        );
        assert!((on - off - 16.0).abs() < 0.01, "and lands 16 points over");
    }
}
