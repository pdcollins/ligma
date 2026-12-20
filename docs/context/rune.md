# Rune Cheat Sheet

Pinned: `github.com/anomalyco/rune` rev `477074258972d2fed0321a2c11b7a625d91f47d7`.
Native GPU-rendered Rust UI (`#forbid(unsafe_code)` in apps). Depend on `rune` alone.

## Dependency (`Cargo.toml`)

```toml
rune = { git = "https://github.com/anomalyco/rune", rev = "477074258972d2fed0321a2c11b7a625d91f47d7", default-features = true, features = ["native-file-dialog", "ogg-audio"] }
```

No `[patch.crates-io]` entries needed.

## Platform runtime libs

- **macOS:** Xcode Command Line Tools only (native Metal + AppKit + AVFoundation).
- **Arch Linux:** `sudo pacman -S libxkbcommon wayland` (+ optional `gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad gst-libav` for native MP4 preview).
- **Ubuntu / Debian:** `sudo apt install libxkbcommon0 libwayland-client0` (+ optional `gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav`).
- **Windows:** Visual Studio Build Tools (MSVC); native Win32 + Media Foundation.
- Headless `--snap` and `--tree` require no display server.

## Minimal app shape

```rust
use rune::tok::{self, motion, type_};
use rune::{AppSpec, Cx, El, col, el, text};

#[derive(Default)]
struct State { on: bool }

fn view(s: &State, _: &mut Cx<State>) -> El {
    let t = tok::theme(true);
    let knob = el().key("knob").size(18.0, 18.0).radius(9.0).fill(t.knob)
        .absolute(if s.on { 18.0 } else { 2.0 }, 2.0);
    let sw = el().key("switch").role("switch").label("Toggle").checked(s.on)
        .focusable(true).size(38.0, 22.0).radius(11.0)
        .fill(if s.on { tok::accent(0, true) } else { t.control_off })
        .motion(motion::SNAPPY)
        .on_press(|s: &mut State| s.on = !s.on)
        .child(knob);
    col().w_full().h_full().center().gap(16.0).fill(t.bg).child(sw)
}

fn main() {
    rune::run(AppSpec::<State> {
        scenes: &[("on", |s| s.on = true)],
        ..AppSpec::new("App", (320.0, 200.0), State::default, view)
    });
}
```

## Core execution model

- Single-thread frame pipeline: `poll` -> queued input -> commit (`view` -> flatten -> text -> `rune-layout`) -> `step_motion` -> paint (`Instance` stream) -> GPU submit.
- Handlers (`.on_press`, `.on_drag`) mutate `&mut S` between frames, then re-run `view` and retarget springs.
- Hover/press tracks retarget without re-running `view`.
- Nothing animates on frame 1. `Tx::instant()` snaps updates.
- Keep `AppSpec` literal-safe: use `..AppSpec::new(...)` to fill defaults.

## Background work & high-frequency updates

- One-off work: `rune::task::spawn`. Long-lived workers (e.g., Python subprocess): `rune::task::serve`.
- Debounced latest-wins queries: `rune::Latest<T>` (wakes `poll` with newest result).
- 60–120 Hz values without rebuilding `view`: `Live<f32>` (`El::live_opacity`, `El::live_translate`, `El::live_scale`) + `Tx::live_only()`.
- Slow startup work (spawn worker, network, indexing): kick off inside `AppSpec.setup` via `rune::task::spawn` + `Waker` (never block the first frame).
- `poll` must return `true` only when visible state changed so idle windows draw nothing.
- Modal/timed flows: `rune::machine` (`enum State` + `fn step(&mut State, Event) -> Effects<Effect>`).
- Never do blocking file I/O on the UI thread during frames/input/animation.

## Layout rules & CSS traps (READ BEFORE EDITING LAYOUT)

Defaults: `display: flex`, `position: relative`, `flex-shrink: 0`, `box-sizing: border-box`.
`col()` = column; `row()`, `el()`, `text()` = row.

1. **No default shrinking:** items overflow unless you add `.shrink()`, `.grow(g)`, or `.truncate()`.
2. **Borders take 0 pt** of layout space unless `.border_layout()` is set.
3. **Text is single-line** until `.wrap()` is set.
4. **Scrolling inside flex columns:** bound an ancestor height (`.h(..)` / `.h_full()`) and set `.min_h(0.0)` on every intermediate `col()` above `.scroll(..)`.
5. **Alignment does NOT propagate** through wrappers that stretch larger than their child.

| Method | CSS property | In `row()` / `el()` | In `col()` |
| --- | --- | --- | --- |
| `.items_center()` / `.center_y()` | `align-items: center` | Vertical | **Horizontal** |
| `.justify_center()` | `justify-content: center` | Horizontal | Vertical |
| `.center()` | both | Both | Both |
| `.self_center()` | `align-self: center` | Vertical | Horizontal |

`El::align` / `El::align_y` only affect text inside text nodes (`text()`, `rich()`, `text_input()`), never container children.

## Text input note

- `text_input(&state.body, style)` is multi-line by default, but plain `Return` submits unless `.return_inserts_newline(true)` is set.

## Identity & accessibility

- Use explicit `.key("...")` on stateful, animated, or test-targeted elements.
- Icon-only controls require `.label("...")` (or `.help("...")`).
- Use `.role("tab")`, `.role("switch")`, `.checked(bool)`, `.a11y_selected(bool)`, `.focusable(true)`.

## Headless verification CLI (always on in debug builds)

```sh
cargo run -- --list-scenes
cargo run -- --snap target/out.png --scene video --size 560x360 --scale 2
cargo run -- --tree target/tree.json --settle
cargo run -- --script demo.json --frames 24 --every 3 --strip target/strip.png
```

Script JSON facts:
- Focus before `"type"`: send `{"t": 0.1, "type": "tap", "key": "id"}` or `{"t": 0.1, "focus_key": "id"}` first (`"key"` on `"type"` is ignored).
- Primary shortcut modifier: use `"cmd": true` (maps to Cmd on macOS, Ctrl on Linux/Windows).

## Unit test pattern

```rust
let env = Env { system_dark: true, scale: 2.0 };
let mut rt = Runtime::new(State::default(), view, (560.0, 360.0), env);
rt.frame(0.0);
let (x, y) = rt.find("switch").unwrap();
rt.pointer_down(x, y);
rt.pointer_up(x, y);
rt.frame(1.0 / 60.0);
assert!(rt.state.on);
```
