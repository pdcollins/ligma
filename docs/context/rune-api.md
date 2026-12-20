# Rune API Quick Reference

Verified against `anomalyco/rune` @ `477074258972d2fed0321a2c11b7a625d91f47d7`.

## Element constructors (`rune::*`)

- `el() -> El` — generic row flex box
- `row() -> El` — horizontal flex container
- `col() -> El` — vertical flex container
- `text(s) -> El` — text node (single-line until `.wrap()`)
- `text_input(&TextEdit, TextStyle) -> El` — editable text field (`.on_edit(|s| &mut s.field)`)

## `El` layout & sizing

- `.w(f32)` / `.h(f32)` / `.size(w: f32, h: f32)`
- `.w_full()` / `.h_full()` / `.w_fit()` / `.h_fit()`
- `.min_w(f32)` / `.min_h(f32)` / `.max_w(f32)` / `.max_w_full()` / `.max_h_full()`
- `.grow(g: f32)` (`flex: g 1 0`) / `.shrink()` (`flex-shrink: 1`, `min-width: 0`)
- `.flex_wrap()` / `.gap(f32)`
- `.padding(f32)` / `.px(f32)` / `.py(f32)` / `.pt(f32)` / `.pb(f32)` / `.pl(f32)` / `.pr(f32)`
- `.center()` / `.items_center()` / `.center_y()` / `.justify_center()` / `.justify_between()` / `.self_center()`
- `.absolute(left: f32, top: f32)` / `.absolute_frac(left: f32, top: f32)`
- `.aspect_ratio(f32)` / `.aspect_fit(f32)`
- `.scroll(ScrollSpec)` / `.scroll_x(..)` / `.scroll_xy(..)` / `.sticky_top(..)`
- `.grid_columns(&[GridTrack])` / `.grid_place(col, col_span, row, row_span)`

## `El` visuals & text

- `.fill(Color)` / `.border(width: f32, c: Color)` / `.radius(f32)` / `.opacity(f32)`
- `.hover_fill(Color)` / `.press_fill(Color)` / `.hover_border(..)` / `.press_border(..)`
- `.font(TextStyle)` / `.color(Color)` / `.wrap()` / `.truncate()`
- `.align(Align)` / `.align_y(Align)` (text nodes only)
- `.backdrop_blur(impl Into<BackdropBlur>)` / `.clip_soft(f32)` / `.clip_rounded(f32)`
- `.pixels_fit(&Pixels, SurfaceFit)` / `.video(&Player, SurfaceFit)` — raster & native media surfaces (`SurfaceFit::Fit` / `Cover` / `Fill`)
- `.motion(Spring)` / `.frame_motion(Anim)` / `.press_motion(down, up)` / `.transition(Transition)`

## Native Media Playback (`rune::Player`, `rune::PlayerState`)

- `Player::file(impl Into<PathBuf>) -> Player` — hardware-accelerated MP4/MOV video+audio (`AVFoundation` on macOS, `Media Foundation` on Windows, runtime-`dlopen`'d GStreamer 1.0 on Linux); starts **muted** by default.
- `Player::audio(impl Into<PathBuf>) -> Player` — standalone audio playback (`.wav`/`.mp3`/`.flac`/`.ogg` with `ogg-audio` feature); starts **unmuted**.
- Controls: `.play()`, `.pause()`, `.seek(f64)`, `.seek_fast(f64)`, `.step(i32)`, `.set_looping(bool)`, `.set_muted(bool)`, `.set_volume(f32)` (`0.0..=1.0`), `.set_waker(Waker)`.
- Queries: `.state() -> PlayerState` (`Loading`, `Ready`, `Playing`, `Paused`, `Ended`, `Failed(String)`), `.is_playing() -> bool`, `.time() -> f64`, `.duration() -> Option<f64>`, `.has_sound() -> Option<bool>`, `.natural_size() -> Option<(u32, u32)>`.

## `El` identity, input & accessibility

- `.key(impl Into<String>)` — retained identity & headless lookup key
- `.child(El)` — append child
- `.focusable(bool)` / `.autofocus()`
- `.on_press(fn(&mut S))` / `.on_press(move |s: &mut S| ...)` / `.on_press(|s, tx| ...)`
- `.on_drag(|s, drag, tx| ...)` / `.on_key(..)` / `.on_escape(..)`
- `.on_drop_files(..)` / `.accepts_extensions(&["png", "jpg"])`
- `.role(&str)` / `.label(impl Into<String>)` / `.help(impl Into<String>)`
- `.checked(bool)` / `.a11y_selected(bool)` / `.a11y_value(impl Into<String>)` / `.a11y_hidden()`
- `.aria_disabled(bool)` / `.a11y_action(id, label, |s, tx| ...)`

## `AppSpec<S>` fields (`rune::AppSpec`)

- `AppSpec::new(title, size: (f32, f32), init: fn() -> S, view: fn(&S, &mut Cx<S>) -> El) -> Self`
- `title: Cow<'static, str>`
- `size: (f32, f32)`
- `min_size: Option<(f32, f32)>` (default `None` => 420×400)
- `scenes: &'static [(&'static str, fn(&mut S))]`
- `setup: Option<fn(&mut S, Waker)>`
- `poll: Option<fn(&mut S, f64, &mut Tx) -> bool>`
- `on_key: Option<fn(&mut S, &KeyEvent, &mut Tx) -> bool>`
- `fonts: &'static [&'static [u8]]` / `families: (&'static str, &'static str)`

## Design tokens (`rune::tok`)

- `tok::theme(dark: bool) -> Theme`
- `tok::accent(i: usize, dark: bool) -> Color` (0=blue, 1=purple, 2=pink, 3=orange, 4=green, 5=graphite)
- `Theme` fields: `bg`, `card`, `card_border`, `text`, `text_secondary`, `separator`, `control_track`, `control_off`, `indicator`, `knob`, `hover`, `press`, `shadow`, `shadow_soft`, `edge`, `knob_shadow`
- `tok::space`: `S1=4.0`, `S2=8.0`, `S3=12.0`, `S6=24.0`
- `tok::radius`: `SM=6.0`, `MD=8.0`, `LG=12.0`
- `tok::type_`: `BODY (13/400)`, `LABEL (12/500)`, `SECTION (11.5/600)`, `TITLE (13/600)`, `MONO_CAPTION (12/500)`
- `tok::motion`: `SNAPPY`, `LEAD` (`Spring::new(0.2, 0.0)`), plus `rune_motion::motion::*`

## Headless `Runtime<S>` test API

- `Runtime::new(state: S, view, size: (f32, f32), env: Env) -> Runtime<S>`
- `Env { system_dark: bool, scale: f32 }`
- `rt.frame(dt: f64)` — advance virtual clock & render frame
- `rt.find(key: &str) -> Option<(f32, f32)>` — center of keyed element
- `rt.presented(key: &str)` — presented rect `(origin, size)`
- `rt.pointer_down(x, y)` / `rt.pointer_up(x, y)`
- `rt.accessibility_json()` / `rt.accessibility_action(..)`
- `rt.state` — direct state inspection
