use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use rune::Image;

use crate::worker;
use crate::workspace::PreviewContent;
use crate::{AppEvent, PREVIEW_LRU_CAP, PreviewCacheEntry, State};

impl State {
    pub(crate) fn spawn_load_prompt_file(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("prompt-file-read", move || {
            let full = handle.root.join(&rel_path);
            let res = std::fs::read_to_string(&full).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::PromptFileLoaded {
                rel_path,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn lookup_or_load_preview_image(
        &mut self,
        abs_path: &Path,
        bytes_len: u64,
        mtime_nanos: u128,
    ) -> Option<Image> {
        if let Some(pos) = self.preview_image_lru.iter().position(|e| {
            e.abs_path == abs_path && e.bytes_len == bytes_len && e.mtime_nanos == mtime_nanos
        }) && let Some(entry) = self.preview_image_lru.remove(pos)
        {
            let img = entry.image.clone();
            self.preview_image_lru.push_back(entry);
            return Some(img);
        }
        let cache = self.image_cache.as_ref()?;
        let preview_pt =
            (self.window_size.0 * (1.0 - self.workspace_split_frac)).clamp(512.0, 1400.0);
        let img = cache.file_scaled(abs_path, preview_pt, 2.0);
        self.preview_image_lru.retain(|e| e.abs_path != abs_path);
        self.preview_image_lru.push_back(PreviewCacheEntry {
            abs_path: abs_path.to_path_buf(),
            bytes_len,
            mtime_nanos,
            image: img.clone(),
        });
        while self.preview_image_lru.len() > PREVIEW_LRU_CAP {
            self.preview_image_lru.pop_front();
        }
        Some(img)
    }

    pub(crate) fn spawn_load_preview(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let full = handle.root.join(&rel_path);
        // Instant hot-cache display if this path was already decoded in our bounded LRU.
        if let Some(pos) = self
            .preview_image_lru
            .iter()
            .position(|e| e.abs_path == full)
            && let Some(entry) = self.preview_image_lru.remove(pos)
        {
            let img = entry.image.clone();
            let bytes_len = entry.bytes_len;
            self.preview_image_lru.push_back(entry);
            self.preview = PreviewContent::Image {
                rel_path: rel_path.clone(),
                image: img,
                bytes_len,
            };
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("preview-stat", move || {
            let meta = match std::fs::metadata(&full) {
                Ok(m) if m.is_file() => m,
                _ => {
                    let _ = tx.send(AppEvent::PreviewLoaded {
                        rel_path,
                        abs_path: full,
                        result: Ok(None),
                    });
                    waker();
                    return;
                }
            };
            let lower = rel_path.to_ascii_lowercase();
            let is_image = lower.ends_with(".png")
                || lower.ends_with(".jpg")
                || lower.ends_with(".jpeg")
                || lower.ends_with(".webp");
            let bytes_len = meta.len();
            let mtime_nanos = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let _ = tx.send(AppEvent::PreviewLoaded {
                rel_path,
                abs_path: full,
                result: Ok(Some((bytes_len, mtime_nanos, is_image))),
            });
            waker();
        });
    }

    pub(crate) fn set_preview_zoom(&mut self, zoom: f32) {
        let clamped = zoom.clamp(1.0, 6.0);
        let snapped = (clamped * 100.0).round() / 100.0;
        self.preview_zoom = snapped;
        if self.preview_zoom <= 1.005 {
            self.preview_zoom = 1.0;
            self.preview_pan = (0.0, 0.0);
        } else {
            let (px, py) = self.preview_pan;
            self.set_preview_pan(px, py);
        }
    }

    pub(crate) fn adjust_preview_zoom(&mut self, delta: f32) {
        self.set_preview_zoom(self.preview_zoom + delta);
    }

    pub(crate) fn set_preview_pan(&mut self, pan_x: f32, pan_y: f32) {
        let z = self.preview_zoom;
        if z <= 1.005 {
            self.preview_pan = (0.0, 0.0);
            return;
        }
        let max_x = ((z - 1.0) * self.preview_viewport_size.0.max(100.0) * 0.5).max(0.0);
        let max_y = ((z - 1.0) * self.preview_viewport_size.1.max(100.0) * 0.5).max(0.0);
        self.preview_pan = (pan_x.clamp(-max_x, max_x), pan_y.clamp(-max_y, max_y));
    }

    pub(crate) fn reset_preview_view(&mut self) {
        self.preview_zoom = 1.0;
        self.preview_pan = (0.0, 0.0);
        self.preview_pan_start = (0.0, 0.0);
    }

    pub(crate) fn stop_video_playback_timer(&mut self) {
        if let Some(flag) = self.video_playback_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn start_video_playback_timer(&mut self) {
        self.stop_video_playback_timer();
        if rune::is_headless()
            || !self.config.preview_enabled
            || !self.video_preview_playing
            || self.video_preview_frames.len() <= 1
        {
            return;
        }
        let Some(rel_path) = self.video_preview_path.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.video_playback_cancel = Some(cancel.clone());
        let tx = self.event_tx.clone();
        let interval_ms = (1000.0 / self.video_preview_fps.clamp(1.0, 30.0)).round() as u64;
        let _ = rune::task::spawn("video-preview-ticker", move || {
            let sleep_dur = std::time::Duration::from_millis(interval_ms.max(33));
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(sleep_dur);
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if tx
                    .send(AppEvent::VideoPlaybackTick {
                        rel_path: rel_path.clone(),
                    })
                    .is_err()
                {
                    break;
                }
                waker();
            }
        });
    }

    pub(crate) fn toggle_video_playback(&mut self) {
        if self.video_preview_frames.len() <= 1 {
            return;
        }
        self.video_preview_playing = !self.video_preview_playing;
        if self.video_preview_playing {
            self.start_video_playback_timer();
        } else {
            self.stop_video_playback_timer();
        }
    }

    pub(crate) fn seek_video_frame(&mut self, idx: usize) {
        if self.video_preview_frames.is_empty() {
            return;
        }
        let next = idx.min(self.video_preview_frames.len() - 1);
        self.video_preview_frame_idx = next;
        let (w, h) = self.video_preview_dims;
        if w > 0 && h > 0 {
            self.video_preview_surface.set_shared(
                w,
                h,
                Arc::clone(&self.video_preview_frames[next]),
            );
        }
    }

    pub(crate) fn clear_video_preview(&mut self) {
        self.stop_video_playback_timer();
        self.video_preview_path = None;
        self.video_preview_frames.clear();
        self.video_preview_dims = (0, 0);
        self.video_preview_frame_idx = 0;
        self.video_preview_playing = false;
        self.video_preview_loading = false;
        self.video_preview_error = None;
    }

    pub(crate) fn spawn_decode_video_preview(&mut self, rel_path: String, abs_path: PathBuf) {
        if self.video_preview_path.as_deref() == Some(rel_path.as_str())
            && (!self.video_preview_frames.is_empty() || self.video_preview_loading)
        {
            return;
        }
        self.clear_video_preview();
        self.video_preview_path = Some(rel_path.clone());
        self.video_preview_loading = true;
        self.video_preview_fps = 10.0;

        let Some(waker) = self.waker.clone() else {
            self.video_preview_loading = false;
            return;
        };
        let tx = self.event_tx.clone();
        let python_bin = PathBuf::from(if !self.deps.python_bin_used.is_empty() {
            self.deps.python_bin_used.clone()
        } else {
            worker::resolve_python_bin("")
        });
        let _ = rune::task::spawn("video-preview-decode", move || {
            let mut decoded_w = 0u32;
            let mut decoded_h = 0u32;
            let mut frames: Vec<Arc<[u8]>> = Vec::new();

            // Primary path: ffprobe dimensions + ffmpeg raw RGBA stream directly into RAM
            // (zero disk temp files, zero async decode stutter/black frames).
            let probed_dims = std::process::Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "csv=p=0:s=x",
                ])
                .arg(&abs_path)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| {
                    let s = String::from_utf8_lossy(&o.stdout);
                    let (ws, hs) = s.trim().split_once('x')?;
                    let w: u32 = ws.trim().parse().ok()?;
                    let h: u32 = hs.trim().parse().ok()?;
                    if w > 0 && h > 0 { Some((w, h)) } else { None }
                });

            if let Some((orig_w, orig_h)) = probed_dims {
                let out_w = (orig_w.min(640) & !1).max(2);
                let out_h = (((orig_h as u64 * out_w as u64) / orig_w as u64) as u32 & !1).max(2);
                let vf = format!("fps=10,scale={out_w}:{out_h}");
                if let Ok(out) = std::process::Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&abs_path)
                    .args([
                        "-vf",
                        &vf,
                        "-frames:v",
                        "100",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgba",
                        "pipe:1",
                    ])
                    .output()
                    && out.status.success()
                {
                    let frame_bytes = (out_w as usize) * (out_h as usize) * 4;
                    if frame_bytes > 0 && out.stdout.len() >= frame_bytes {
                        let count = (out.stdout.len() / frame_bytes).min(100);
                        frames.reserve(count);
                        for i in 0..count {
                            let start = i * frame_bytes;
                            let end = start + frame_bytes;
                            frames.push(Arc::<[u8]>::from(&out.stdout[start..end]));
                        }
                        decoded_w = out_w;
                        decoded_h = out_h;
                    }
                }
            }

            if frames.is_empty() {
                // Fallback: extract raw RGBA frames via Python (imageio/PIL) if ffmpeg isn't on PATH.
                let py_exe = if python_bin.exists() {
                    python_bin
                } else {
                    PathBuf::from("python3")
                };
                let script = r#"
import struct, sys
src = sys.argv[1]
try:
    import imageio.v3 as iio
    from PIL import Image
    meta = iio.immeta(src)
    fps = float(meta.get("fps", 16.0) or 16.0)
    step = max(1, int(round(fps / 10.0)))
    out_w, out_h = 0, 0
    bufs = []
    for idx, frame in enumerate(iio.imiter(src)):
        if idx % step != 0:
            continue
        im = Image.fromarray(frame).convert("RGBA")
        if out_w == 0:
            im.thumbnail((640, 640))
            out_w, out_h = im.size
        elif im.size != (out_w, out_h):
            im = im.resize((out_w, out_h))
        bufs.append(im.tobytes())
        if len(bufs) >= 100:
            break
    if bufs and out_w > 0 and out_h > 0:
        sys.stdout.buffer.write(struct.pack("<II", out_w, out_h))
        for b in bufs:
            sys.stdout.buffer.write(b)
        sys.stdout.buffer.flush()
        sys.exit(0)
except Exception:
    pass
sys.exit(1)
"#;
                if let Ok(out) = std::process::Command::new(py_exe)
                    .args(["-c", script])
                    .arg(&abs_path)
                    .output()
                    && out.status.success()
                    && out.stdout.len() > 8
                {
                    let w = u32::from_le_bytes(out.stdout[0..4].try_into().unwrap_or([0; 4]));
                    let h = u32::from_le_bytes(out.stdout[4..8].try_into().unwrap_or([0; 4]));
                    let frame_bytes = (w as usize) * (h as usize) * 4;
                    let payload = &out.stdout[8..];
                    if w > 0 && h > 0 && frame_bytes > 0 && payload.len() >= frame_bytes {
                        let count = (payload.len() / frame_bytes).min(100);
                        frames.reserve(count);
                        for i in 0..count {
                            let start = i * frame_bytes;
                            let end = start + frame_bytes;
                            frames.push(Arc::<[u8]>::from(&payload[start..end]));
                        }
                        decoded_w = w;
                        decoded_h = h;
                    }
                }
            }

            if frames.is_empty() {
                let _ = tx.send(AppEvent::VideoFramesLoaded {
                    rel_path,
                    width: 0,
                    height: 0,
                    fps: 10.0,
                    frames: Vec::new(),
                    error: Some(
                        "Unable to decode video preview (install ffmpeg or imageio in the Python venv)."
                            .to_owned(),
                    ),
                });
            } else {
                let _ = tx.send(AppEvent::VideoFramesLoaded {
                    rel_path,
                    width: decoded_w,
                    height: decoded_h,
                    fps: 10.0,
                    frames,
                    error: None,
                });
            }
            waker();
        });
    }
}
