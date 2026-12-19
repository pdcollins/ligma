//! Vector SVG icons and OS application icon registration for ligma.

use rune::{Icon, SvgRasterOptions, encode_png_rgba8, set_app_icon, svg_rgba_with_options};

/// Full standalone SVG for the ligma "L" monogram app icon (used both in-UI and rasterized
/// to PNG for the OS window/dock/taskbar icon).
pub const APP_ICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="ligma-bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#1E1B4B"/>
      <stop offset="55%" stop-color="#312E81"/>
      <stop offset="100%" stop-color="#0F172A"/>
    </linearGradient>
    <linearGradient id="ligma-l" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="55%" stop-color="#A5B4FC"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="ligma-border" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#818CF8"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="15" fill="url(#ligma-bg)" stroke="url(#ligma-border)" stroke-width="2.5"/>
  <path d="M18 14h10.5c1.1 0 1.8.8 1.5 1.9L25.5 41h19.5c1.1 0 1.8.9 1.5 2l-2 6.2c-.2.8-1 1.3-1.8 1.3H15.8c-1.1 0-1.9-.9-1.7-2l5.8-32.7c.2-1 .9-1.8 2-1.8Z" fill="url(#ligma-l)"/>
  <path d="M46 13l1.9 5.1L53 20l-5.1 1.9L46 27l-1.9-5.1L39 20l5.1-1.9L46 13Z" fill="#38BDF8"/>
</svg>"##;

pub const ICON_APP_L: Icon = Icon::svg("ligma-app", APP_ICON_SVG);

pub const ICON_SETTINGS: Icon = Icon {
    name: "settings",
    view: 24.0,
    body: r#"<path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z"/><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z"/>"#,
};

pub const ICON_FOLDER: Icon = Icon {
    name: "folder",
    view: 24.0,
    body: r#"<path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M3 7a2 2 0 0 1 2-2h4.5l2 2.5H19a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z"/>"#,
};

pub const ICON_HELP: Icon = Icon {
    name: "help",
    view: 24.0,
    body: r#"<circle cx="12" cy="12" r="9.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M9.4 9.2a2.7 2.7 0 0 1 5.2.9c0 1.8-2.6 2.3-2.6 3.9"/><circle cx="12" cy="17.2" r="0.9" fill="currentColor"/>"#,
};

pub const ICON_EYE: Icon = Icon {
    name: "eye",
    view: 24.0,
    body: r#"<path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M2 12s3.8-6.5 10-6.5S22 12 22 12s-3.8 6.5-10 6.5S2 12 2 12Z"/><circle cx="12" cy="12" r="3" fill="none" stroke="currentColor" stroke-width="1.8"/>"#,
};

pub const ICON_EYE_OFF: Icon = Icon {
    name: "eye-off",
    view: 24.0,
    body: r#"<path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M10.6 5.7A10.6 10.6 0 0 1 12 5.5c6.2 0 10 6.5 10 6.5a18.2 18.2 0 0 1-3.2 4.1M6.6 6.6C4 8.3 2 12 2 12s3.8 6.5 10 6.5a10.4 10.4 0 0 0 4.5-1"/><path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M9.9 9.9a3 3 0 0 0 4.2 4.2"/><line x1="3" y1="3" x2="21" y2="21" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>"#,
};

pub const ICON_LANDSCAPE: Icon = Icon {
    name: "aspect-landscape",
    view: 24.0,
    body: r#"<rect x="2.5" y="6" width="19" height="12" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/>"#,
};

pub const ICON_PORTRAIT: Icon = Icon {
    name: "aspect-portrait",
    view: 24.0,
    body: r#"<rect x="6" y="2.5" width="12" height="19" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/>"#,
};

pub const ICON_SQUARE: Icon = Icon {
    name: "aspect-square",
    view: 24.0,
    body: r#"<rect x="4" y="4" width="16" height="16" rx="2" fill="none" stroke="currentColor" stroke-width="1.8"/>"#,
};

pub const ICON_REFRESH: Icon = Icon {
    name: "refresh",
    view: 24.0,
    body: r#"<path fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" d="M21 12a9 9 0 1 1-2.64-6.36L21 8"/><polyline fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" points="21 3 21 8 16 8"/>"#,
};

pub const ICON_ZOOM_IN: Icon = Icon {
    name: "zoom-in",
    view: 24.0,
    body: r#"<circle cx="11" cy="11" r="7.5" fill="none" stroke="currentColor" stroke-width="1.8"/><line x1="20.5" y1="20.5" x2="16.4" y2="16.4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><line x1="11" y1="8" x2="11" y2="14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><line x1="8" y1="11" x2="14" y2="11" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>"#,
};

pub const ICON_ZOOM_OUT: Icon = Icon {
    name: "zoom-out",
    view: 24.0,
    body: r#"<circle cx="11" cy="11" r="7.5" fill="none" stroke="currentColor" stroke-width="1.8"/><line x1="20.5" y1="20.5" x2="16.4" y2="16.4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><line x1="8" y1="11" x2="14" y2="11" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>"#,
};

pub const ICON_PLAY: Icon = Icon {
    name: "play",
    view: 24.0,
    body: r#"<polygon points="7 5 19 12 7 19 7 5" fill="currentColor" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>"#,
};

pub const ICON_PAUSE: Icon = Icon {
    name: "pause",
    view: 24.0,
    body: r#"<rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor"/><rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor"/>"#,
};

/// Rasterizes [`APP_ICON_SVG`] to a 256×256 PNG and registers it as the OS window/app icon.
pub fn install_app_icon() {
    if let Ok((w, h, rgba)) =
        svg_rgba_with_options(APP_ICON_SVG.as_bytes(), &SvgRasterOptions::new(256))
        && let Ok(png) = encode_png_rgba8(w, h, &rgba)
    {
        let _ = set_app_icon(png);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_icon_svg_rasterizes_and_encodes_png() {
        let (w, h, rgba) =
            svg_rgba_with_options(APP_ICON_SVG.as_bytes(), &SvgRasterOptions::new(128)).unwrap();
        assert_eq!((w, h), (128, 128));
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let png = encode_png_rgba8(w, h, &rgba).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}
