# AGENTS.md — ligma

Local Image Generation and Media Application. Native Rust GPU-rendered UI built with Rune (`github.com/anomalyco/rune`) orchestrating PyTorch/diffusers across 25 image, video, and audio adapters (`FLUX.3/2/1`, `Ideogram 4.6`, `Qwen-Image/Edit`, `Z-Image`, `SDXL/3.5/1.5`, `HiDream-I1`, `Wan 2.2`, `MiniMax-H3`, `LTX-2`, `HunyuanVideo`, `CogVideoX`, `MMAudio`, `HunyuanVideo-Foley`, `Stable Audio`, `AudioLDM 2`, `MusicGen`, `TangoFlux`, `Bark`, `MLX Audio`), local Vision I2T & LLM prompt expansion (`llama-server`), `.ligma-bundle` archives, and authenticated LAN client/server offloading.

## Start here (short-context LLMs)

Do not load everything at once. Read only the compact reference files you need in [`docs/context/`](docs/context/README.md):

**Playbooks & Touch-Point Checklists (read first for these tasks):**
- **Adding new model(s) (`X`, `Y`, `Z`):** [`docs/context/adding-models.md`](docs/context/adding-models.md) — exact end-to-end touch points (distilled context docs, `src/models.rs` + `src/project/work_item.rs` + `src/workspace.rs` + `src/hardware.rs` + `src/prompt_expand/` + `src/hf/`, Python worker/MLX adapter, UI/KB, README/deps/changelog).
- **Adding features, changing UI, or polishing the repo:** [`docs/context/repo-polish-checklist.md`](docs/context/repo-polish-checklist.md) — touch-point matrix, headless screenshot & `tour.gif` refresh recipe, privacy hygiene, and verification commands.

**Core UI, Rust & Worker:**
- [`docs/context/rune.md`](docs/context/rune.md) — Rune model, layout traps, centering table, headless CLI.
- [`docs/context/rune-api.md`](docs/context/rune-api.md) — Exact verified `El`/`AppSpec`/`tok`/`Runtime` signatures.
- [`docs/context/rust.md`](docs/context/rust.md) — Rust 2024 rules and cross-platform hygiene.
- [`docs/context/python-worker.md`](docs/context/python-worker.md) — Python venv, PyTorch devices (MPS/CUDA/ROCm), and JSONL stdio IPC.
- [`docs/context/apple-silicon-mlx.md`](docs/context/apple-silicon-mlx.md) — Native Apple Silicon MLX (`mflux`, `mlx-video`, `mlx-audio`, SeedVR2) & unified-memory `StagedUnload`.
- [`docs/context/huggingface.md`](docs/context/huggingface.md) — `huggingface_hub` auth, `hf` CLI, cache scanning, and `rune::credentials`.
- [`docs/context/local-llm.md`](docs/context/local-llm.md) — `llama-server` task-by-task prompt expansion & Vision I2T (`--mmproj`).

**Model Inference (`diffusers` + PyTorch):**
- [`docs/context/flux3-klein.md`](docs/context/flux3-klein.md) — `FLUX.3 Image Klein` (`Flux3DistilledModularPipeline` / `Flux3ModularPipeline` & `mflux`, 16/50 steps, up to 10 refs, `bbox` layout).
- [`docs/context/flux2-klein.md`](docs/context/flux2-klein.md) — `FLUX.2-klein-9b-kv` (`Flux2KleinKVPipeline`), 4-step KV-cache, variants, offload.
- [`docs/context/flux1-and-flux2.md`](docs/context/flux1-and-flux2.md) — `FLUX.1-dev` / `schnell` / `Kontext-dev` (`FluxPipeline` / `FluxKontextPipeline`) & `FLUX.2-dev` (`Flux2Pipeline`).
- [`docs/context/ideogram-4.6.md`](docs/context/ideogram-4.6.md) — `Ideogram-4.6-dev` (`Ideogram46Pipeline`), `reference_images=[[...]]`, group offload / 4-bit BnB, TurboTime LoRA.
- [`docs/context/qwen-image-edit.md`](docs/context/qwen-image-edit.md) — `Qwen-Image-Edit-2511-GGUF` (`QwenImageEditPlusPipeline`), `true_cfg_scale`, GGUF loading.
- [`docs/context/qwen-image.md`](docs/context/qwen-image.md) — `Qwen-Image-2.1` (`QwenImage21Pipeline`) & `Qwen-Image` / `2512` (`QwenImagePipeline`, GGUF).
- [`docs/context/stable-diffusion.md`](docs/context/stable-diffusion.md) — `SDXL`, `SD 3.5` (`Large` / `Turbo` / `Medium`), and `SD 1.5` (`StableDiffusion*Pipeline`).
- [`docs/context/z-image-and-hidream.md`](docs/context/z-image-and-hidream.md) — `Z-Image` / `Z-Image-Turbo` (`ZImagePipeline`) & `HiDream-I1` (`HiDreamImagePipeline`).
- [`docs/context/wan22.md`](docs/context/wan22.md) — `Wan 2.2` TI2V-5B / I2V-A14B (`WanImageToVideoPipeline`, FP32 `AutoencoderKLWan`, `4n+1` frames).
- [`docs/context/minimax-h3.md`](docs/context/minimax-h3.md) — `MiniMaxAI/MiniMax-H3` (`ModularPipeline`, `t2va`/`fl2va`/`ref2va`, `17n+5` frames @ 24 fps, 32 kHz stereo audio).
- [`docs/context/ltx-video.md`](docs/context/ltx-video.md) — `LTX-2` / `2.3` / `2.5` (`LTX2Pipeline` audio-video) & `LTX-Video` (`LTXPipeline`, `8n+1` frames).
- [`docs/context/hunyuan-and-cogvideo.md`](docs/context/hunyuan-and-cogvideo.md) — `HunyuanVideo-1.5` / `v1` (`HunyuanVideo15Pipeline`) & `CogVideoX` / `1.5` (`CogVideoXPipeline`).
- [`docs/context/audio-models.md`](docs/context/audio-models.md) — Audio models (`StableAudio`, `AudioLDM2`/`MusicLDM`, `MusicGen`, `MMAudio`, `HunyuanVideo-Foley`, `TangoFlux`, `Bark`) & FFmpeg video+audio muxing.
- [`docs/context/video-post-processing.md`](docs/context/video-post-processing.md) — Standalone Video Post-Processing (`video_post_process`: Spandrel SR, SeedVR2/FlashVSR VSR, RIFE v4.x, CodeFormer/GFPGAN + YuNet, deflicker, stabilization, color/LUT/grain, encoding).

**Prompt Engineering (for Local LLM Expansion & Agents):**
- [`docs/context/prompt-engineering.md`](docs/context/prompt-engineering.md) — Cross-model image prompting across all supported image adapters.
- [`docs/context/ideogram-4.6-json.md`](docs/context/ideogram-4.6-json.md) — Ideogram 4.6 T2I & edit JSON schemas (`bbox` 0–1000 grid), validator, NL→JSON system prompt.
- [`docs/context/wan22-prompting.md`](docs/context/wan22-prompting.md) — Wan 2.2 TI2V/I2V 4-layer prompt formula, negative prompts, multi-clip continuity.
- [`docs/context/minimax-h3-prompting.md`](docs/context/minimax-h3-prompting.md) — MiniMax-H3 structured schemas (`t2va`/`i2va`/`fl2va`/`l2va`/`ref2va`), alignment headers, camera/dialogue `<d>` tags, soundscape & music separation.
- [`docs/context/video-prompting.md`](docs/context/video-prompting.md) — Cross-model video prompting for MiniMax-H3, LTX-2.x (with audio cues), LTX-Video, HunyuanVideo-1.5, and CogVideoX.
- [`docs/context/audio-prompting.md`](docs/context/audio-prompting.md) — Cross-model audio prompting for Foley, ambience, music, and speech.

Overview: [`docs/architecture.md`](docs/architecture.md). Dependencies & install guide: [`docs/dependencies.md`](docs/dependencies.md). Changelog: [`CHANGELOG.md`](CHANGELOG.md).

## Commands

```sh
cargo fmt --check                                     # formatting
cargo clippy --all-targets -- -D warnings             # lint
cargo test                                            # unit tests (runs Rune Runtime headless)
cargo run                                             # launch native window
cargo run -- --list-scenes                            # list snapshot scenes
cargo run -- --snap target/ligma.png                  # render default scene headless
cargo run -- --snap target/tuning.png --scene tuning  # render named scene headless
cargo run -- --tree target/tree.json --settle         # dump element + accessibility tree
python3 -m compileall -q worker                       # Python worker syntax check
ruff check worker                                     # Python worker lint (matches CI)
python3 -m unittest discover -s worker/tests -v       # Python worker unit tests
./scripts/pre-push-check.sh                           # full local CI preflight suite
```

Linux runtime packages for windowed runs (loaded via `dlopen`): Arch `sudo pacman -S libxkbcommon wayland` (plus optional `gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad gst-libav` for native MP4 video preview); Ubuntu/Debian `sudo apt install libxkbcommon0 libwayland-client0` (plus optional `gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav`). Headless `--snap` and `--tree` require no display server.

## Rules

- Keep `unsafe` forbidden (`#![forbid(unsafe_code)]`, `[lints.rust] unsafe_code = "forbid"`).
- Pin `rune` to a single immutable `rev` in `Cargo.toml` (currently `477074258972d2fed0321a2c11b7a625d91f47d7`). Do not add `[patch.crates-io]`.
- Keep changes minimal and cross-platform (**macOS + Linux + Windows**). Gate OS-only code with `#[cfg(target_os = "...")]` and avoid unused warnings on non-host targets.
- Never block the Rune UI thread with subprocess waits, model loads, HTTP, or file I/O. Use `setup`, `rune::task::serve`, `rune::task::spawn`, or `rune::Latest` plus `Waker`.
- Keep `poll` idle-quiet: return `true` only when visible state changed.
- Check Rune layout traps before editing UI (`flex-shrink: 0` by default; `center_y()` centers horizontally in `col()`; borders take 0 pt; text is single-line until `.wrap()`; scroll containers inside `col()` need bounded parent height + `.min_h(0.0)`).
- After any UI change, verify with `cargo test` and a headless snapshot/tree check (`--snap` + `--tree`) and inspect the rendered PNG.
- Never commit secrets, local paths, personal usernames/hostnames, `.venv/`, model weights, or generated `outputs/` media.
- Follow [`docs/context/repo-polish-checklist.md`](docs/context/repo-polish-checklist.md) on every feature, UI, dependency, or workflow change (`CHANGELOG.md`, `docs/dependencies.md`, `docs/architecture.md`, `src/docs_kb.rs`, `README.md`, `docs/media/` screenshots & `tour.gif`).
- Follow [`docs/context/adding-models.md`](docs/context/adding-models.md) whenever adding support for any new model or adapter.
- Always commit completed work locally (never push unless explicitly asked) grouped cleanly by feature, bugfix, docs, or chore using Conventional Commit messages on `main` (drives automated SemVer tag & release bumping in `.github/workflows/release.yml`): `feat!:` / `BREAKING CHANGE:` → **major**, `feat:` → **minor**, `fix:` / `chore:` / `docs:` / `refactor:` → **patch** (add `[skip release]` to skip cutting a release). When follow-up review edits are requested afterwards, either add a new commit or amend the unpushed local commit depending on the scope of the change.
- **Mandatory Pre-Push Protocol (whenever the user asks to push to `main`):** Never push directly to `main` without completing both gates first:
  1. **Local pre-push suite:** Run `./scripts/pre-push-check.sh` (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, all-scenes zero-warning `--tree --settle`, `python3 -m compileall -q worker`, `ruff check worker`, and both bare-stdlib + `.venv` worker unit tests) and fix any failures.
  2. **GitHub Actions cross-OS shadow run (`ci/preflight`):** Push `HEAD` to the throwaway shadow branch (`git push -f origin HEAD:refs/heads/ci/preflight`), which triggers `.github/workflows/ci.yml` across **Ubuntu, macOS, and Windows** without touching `main` or firing `.github/workflows/release.yml`. Wait for that CI run to pass via `gh run watch` (inspecting `--log-failed` and fixing any Linux/Windows `#[cfg(target_os = ...)]` or test issues before retrying).
  3. **Promote & clean up:** Only once `ci/preflight` passes on all three OSes, push `main` (`git push origin main`) and delete the shadow branch (`git push origin --delete ci/preflight`).
- Keep `docs/context/*.md` terse and factual when updating library versions or APIs.
