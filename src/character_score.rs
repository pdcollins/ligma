//! Background CPU runner for Character Consistency scoring (`worker/character/cli.py`),
//! optional Vision LLM consistency judging, and 2x2 turnaround sheet auto-splitting.
//! Always invoke these blocking helpers off the Rune UI thread (`rune::task::spawn`).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::project::{CharacterScoringEngine, VisionLlmConfig};

#[derive(Clone, Debug, Deserialize)]
pub struct CharacterScoreEntry {
    pub output_id: String,
    #[serde(default)]
    pub identity_score: Option<f32>,
    #[serde(default)]
    pub face_detected: bool,
    #[serde(default)]
    pub face_px: u32,
    #[serde(default)]
    pub sharpness: f32,
    #[serde(default)]
    pub yaw_bucket: Option<String>,
    #[serde(default)]
    pub duplicate_of: Option<String>,
    #[serde(default)]
    pub vision_score: Option<f32>,
    #[serde(default)]
    pub vision_note: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct CharacterScoreReport {
    pub engine: String,
    pub requested_engine: CharacterScoringEngine,
    pub hero_faces_detected: usize,
    pub warnings: Vec<String>,
    pub results: Vec<CharacterScoreEntry>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TurnaroundSplitPanel {
    pub shot_id: String,
    pub rel_path: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PolishedFaceEntry {
    pub output_id: String,
    pub new_rel_path: String,
    #[serde(default)]
    pub face_px: u32,
    #[serde(default)]
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct PolishFacesReport {
    pub engine: String,
    pub polished: Vec<PolishedFaceEntry>,
    pub skipped: usize,
    pub warnings: Vec<String>,
}

#[derive(Deserialize)]
struct CliScoreRaw {
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    engine: String,
    #[serde(default)]
    hero_faces_detected: usize,
    #[serde(default)]
    warnings: Vec<String>,
    #[serde(default)]
    results: Vec<CharacterScoreEntry>,
}

#[derive(Deserialize)]
struct CliSplitRaw {
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    panels: Vec<TurnaroundSplitPanel>,
}

#[derive(Deserialize)]
struct CliPolishRaw {
    #[serde(default)]
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    engine: String,
    #[serde(default)]
    polished: Vec<PolishedFaceEntry>,
    #[serde(default)]
    skipped: usize,
    #[serde(default)]
    warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct CharacterScoreCandidateInput {
    pub output_id: String,
    pub rel_path: String,
    pub shot_id: String,
    pub is_stage1: bool,
    pub selected: bool,
}

#[derive(Serialize)]
struct CliScoreCand<'a> {
    output_id: &'a str,
    rel_path: &'a str,
    shot_id: &'a str,
    stage: &'a str,
    selected: bool,
}

#[derive(Clone, Debug)]
pub struct CharacterDedupPeerInput {
    pub output_id: String,
    pub shot_id: String,
    pub rel_path: String,
}

#[derive(Serialize)]
struct CliAnchorRef<'a> {
    output_id: &'a str,
    rel_path: &'a str,
}

#[derive(Serialize)]
struct CliDedupPeer<'a> {
    output_id: &'a str,
    shot_id: &'a str,
    rel_path: &'a str,
}

fn resolve_character_cli_script() -> Result<PathBuf, String> {
    let main_py = crate::worker::resolve_worker_script()?;
    let cli = main_py
        .parent()
        .ok_or_else(|| "invalid worker script directory".to_owned())?
        .join("character")
        .join("cli.py");
    if cli.is_file() {
        Ok(cli)
    } else {
        Err(format!("could not locate {}", cli.display()))
    }
}

fn invoke_character_cli_json(
    python_bin: &str,
    hf_hub_dir: Option<&Path>,
    hf_token: Option<&str>,
    payload: &serde_json::Value,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<String, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("character task cancelled".to_owned());
    }
    let req_bytes = serde_json::to_vec(payload)
        .map_err(|e| format!("failed serializing character CLI request: {e}"))?;
    let cli_script = resolve_character_cli_script()?;
    let mut cmd = Command::new(python_bin);
    crate::deps::configure_background_command(&mut cmd);
    cmd.arg("-u")
        .arg(&cli_script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(hub) = hf_hub_dir
        && let Some(hf_home) = hub.parent()
    {
        cmd.env("HF_HOME", hf_home);
    }
    if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
        cmd.env("HF_TOKEN", tok);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed spawning `{python_bin}` for character CLI: {e}"))?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    if let Some(mut stdin) = child.stdin.take()
        && let Err(e) = stdin.write_all(&req_bytes)
    {
        let _ = child.kill();
        let _ = child.wait();
        let _ = stdout_thread.join();
        let _ = stderr_thread.join();
        return Err(format!("failed writing character CLI stdin: {e}"));
    }
    let status = loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = stdout_thread.join();
            let _ = stderr_thread.join();
            return Err("character task cancelled".to_owned());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(40)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_thread.join();
                let _ = stderr_thread.join();
                return Err(format!("failed waiting on character CLI: {e}"));
            }
        }
    };
    let stdout_bytes = stdout_thread.join().unwrap_or_default();
    let stderr_bytes = stderr_thread.join().unwrap_or_default();
    let stdout_raw = String::from_utf8_lossy(&stdout_bytes);
    let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_owned();
    let json_line = stdout_raw
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| line.starts_with('{') && line.ends_with('}'))
        .unwrap_or_else(|| stdout_raw.trim())
        .to_owned();
    if json_line.is_empty() {
        return Err(if stderr.is_empty() {
            format!("character CLI exited with status {status}")
        } else {
            format!("character CLI failed: {stderr}")
        });
    }
    Ok(json_line)
}

/// Runs fast CPU OpenCV YuNet + SFace scoring (and optional Vision LLM fallback/override).
#[allow(clippy::too_many_arguments)]
pub fn run_character_score_blocking(
    python_bin: &str,
    project_root: &Path,
    hero_rel_paths: &[String],
    anchor_refs: &[(String, String)],
    candidates: &[CharacterScoreCandidateInput],
    dedup_peers: &[CharacterDedupPeerInput],
    engine: CharacterScoringEngine,
    vision_cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    offline: bool,
    cancel: &Arc<AtomicBool>,
) -> Result<CharacterScoreReport, String> {
    if candidates.is_empty() {
        return Ok(CharacterScoreReport {
            engine: "none".to_owned(),
            requested_engine: engine,
            ..CharacterScoreReport::default()
        });
    }

    let mut report = CharacterScoreReport {
        requested_engine: engine,
        ..CharacterScoreReport::default()
    };

    // 1. Run CPU OpenCV YuNet + SFace + dHash pass unless user forced VisionLlm-only.
    if engine != CharacterScoringEngine::VisionLlm {
        if cancel.load(Ordering::Relaxed) {
            return Err("Character scoring cancelled.".to_owned());
        }
        let cand_objs: Vec<CliScoreCand<'_>> = candidates
            .iter()
            .map(|c| CliScoreCand {
                output_id: c.output_id.as_str(),
                rel_path: c.rel_path.as_str(),
                shot_id: c.shot_id.as_str(),
                stage: if c.is_stage1 { "stage1" } else { "stage2" },
                selected: c.selected,
            })
            .collect();
        let anchor_objs: Vec<CliAnchorRef<'_>> = anchor_refs
            .iter()
            .map(|(oid, rel)| CliAnchorRef {
                output_id: oid.as_str(),
                rel_path: rel.as_str(),
            })
            .collect();
        let peer_objs: Vec<CliDedupPeer<'_>> = dedup_peers
            .iter()
            .map(|p| CliDedupPeer {
                output_id: p.output_id.as_str(),
                shot_id: p.shot_id.as_str(),
                rel_path: p.rel_path.as_str(),
            })
            .collect();
        let req = serde_json::json!({
            "op": "score",
            "project_root": project_root.to_string_lossy(),
            "hero_paths": hero_rel_paths,
            "anchor_refs": anchor_objs,
            "candidates": cand_objs,
            "dedup_peers": peer_objs,
            "offline": offline,
            "prefer_arcface": engine == CharacterScoringEngine::ArcFace,
        });
        match invoke_character_cli_json(python_bin, Some(hf_hub_dir), hf_token, &req, Some(cancel))
        {
            Ok(stdout) => {
                let parsed: CliScoreRaw = serde_json::from_str(&stdout)
                    .map_err(|e| format!("invalid JSON from character scorer: {e}"))?;
                if !parsed.ok {
                    let msg = parsed
                        .error
                        .or_else(|| parsed.warnings.first().cloned())
                        .unwrap_or_else(|| "character scoring failed".to_owned());
                    if matches!(
                        engine,
                        CharacterScoringEngine::FaceEmbedding | CharacterScoringEngine::ArcFace
                    ) {
                        return Err(msg);
                    }
                    report.warnings.push(msg);
                } else {
                    report.engine = parsed.engine;
                    report.hero_faces_detected = parsed.hero_faces_detected;
                    report.warnings.extend(parsed.warnings);
                    report.results = parsed.results;
                }
            }
            Err(err) => {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Character scoring cancelled.".to_owned());
                }
                if matches!(
                    engine,
                    CharacterScoringEngine::FaceEmbedding | CharacterScoringEngine::ArcFace
                ) {
                    return Err(err);
                }
                report.warnings.push(err);
            }
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("Character scoring cancelled.".to_owned());
    }

    // Ensure every candidate has an entry before optional Vision LLM pass.
    if report.results.is_empty() {
        report.results = candidates
            .iter()
            .map(|c| CharacterScoreEntry {
                output_id: c.output_id.clone(),
                identity_score: None,
                face_detected: false,
                face_px: 0,
                sharpness: 0.0,
                yaw_bucket: None,
                duplicate_of: None,
                vision_score: None,
                vision_note: None,
            })
            .collect();
    }

    // 2. Optional Vision LLM visual consistency judge when explicitly requested OR in Auto mode
    // when Vision LLM is configured and candidates had no face embedding match.
    let vision_ready = vision_cfg.enabled && !vision_cfg.model_id.trim().is_empty();
    let needs_vision = match engine {
        CharacterScoringEngine::VisionLlm => true,
        CharacterScoringEngine::FaceEmbedding | CharacterScoringEngine::ArcFace => false,
        CharacterScoringEngine::Auto => {
            vision_ready
                && (report.hero_faces_detected == 0
                    || report.results.iter().any(|r| r.identity_score.is_none()))
        }
    };

    if needs_vision {
        let Some(first_hero) = hero_rel_paths.first() else {
            if engine == CharacterScoringEngine::VisionLlm {
                return Err(
                    "Attach a Hero character reference image before running Vision LLM scoring."
                        .to_owned(),
                );
            }
            return Ok(report);
        };
        if !vision_ready {
            if engine == CharacterScoringEngine::VisionLlm {
                return Err(
                    "Vision LLM scoring selected, but Vision LLM is not enabled in System Config."
                        .to_owned(),
                );
            }
        } else {
            crate::bundle::validate_bundle_rel_path(first_hero)
                .map_err(|e| format!("Invalid hero reference path `{first_hero}`: {e}"))?;
            let rel_map: std::collections::HashMap<&str, &str> = candidates
                .iter()
                .map(|c| (c.output_id.as_str(), c.rel_path.as_str()))
                .collect();
            let targets: Vec<(String, PathBuf)> = report
                .results
                .iter()
                .filter(|r| {
                    engine == CharacterScoringEngine::VisionLlm || r.identity_score.is_none()
                })
                .filter_map(|r| {
                    let rel = rel_map.get(r.output_id.as_str())?;
                    if crate::bundle::validate_bundle_rel_path(rel).is_err() {
                        return None;
                    }
                    Some((r.output_id.clone(), project_root.join(rel)))
                })
                .collect();
            if !targets.is_empty() {
                match crate::prompt_expand::judge_character_consistency_batch(
                    vision_cfg,
                    hf_hub_dir,
                    hf_token,
                    &project_root.join(first_hero),
                    &targets,
                    cancel,
                ) {
                    Ok(judgments) => {
                        if report.engine.is_empty() || report.engine == "dhash_only" {
                            report.engine = "vision_llm".to_owned();
                        } else if !judgments.is_empty() {
                            report.engine = format!("{}+vision_llm", report.engine);
                        }
                        for j in judgments {
                            if let Some(slot) = report
                                .results
                                .iter_mut()
                                .find(|r| r.output_id == j.output_id)
                            {
                                slot.vision_score = Some(j.score);
                                if !j.note.is_empty() {
                                    slot.vision_note = Some(j.note);
                                }
                            }
                        }
                    }
                    Err(failure) => {
                        if engine == CharacterScoringEngine::VisionLlm
                            || cancel.load(Ordering::Relaxed)
                        {
                            return Err(failure.summary);
                        }
                        report.warnings.push(failure.summary);
                    }
                }
            }
        }
    }

    Ok(report)
}

/// Splits a Stage 1 2x2 turnaround grid PNG into 4 individual aligned anchor PNGs.
pub fn run_split_turnaround_blocking(
    python_bin: &str,
    project_root: &Path,
    sheet_rel_path: &str,
    out_dir_rel: &str,
    stem_prefix: &str,
) -> Result<Vec<TurnaroundSplitPanel>, String> {
    let req = serde_json::json!({
        "op": "split_2x2",
        "project_root": project_root.to_string_lossy(),
        "sheet_rel_path": sheet_rel_path,
        "out_dir_rel": out_dir_rel,
        "stem_prefix": stem_prefix,
    });
    let stdout = invoke_character_cli_json(python_bin, None, None, &req, None)?;
    let parsed: CliSplitRaw = serde_json::from_str(&stdout)
        .map_err(|e| format!("invalid JSON from turnaround splitter: {e}"))?;
    if !parsed.ok {
        return Err(parsed
            .error
            .unwrap_or_else(|| "turnaround sheet splitting failed".to_owned()));
    }
    let mut panels = parsed.panels;
    for p in &mut panels {
        if crate::bundle::validate_bundle_rel_path(&p.rel_path).is_ok() {
            p.size_bytes = std::fs::metadata(project_root.join(&p.rel_path))
                .map(|m| m.len())
                .unwrap_or(0);
        }
    }
    Ok(panels)
}

/// Runs small-face (< `max_face_px`) CodeFormer / GFPGAN detail polish on full-body / wide
/// character dataset candidates off-thread.
#[allow(clippy::too_many_arguments)]
pub fn run_polish_character_faces_blocking(
    python_bin: &str,
    project_root: &Path,
    candidates: &[(String, String, u32)],
    system: &crate::project::SystemConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    max_face_px: u32,
    cancel: &Arc<AtomicBool>,
) -> Result<PolishFacesReport, String> {
    if candidates.is_empty() {
        return Ok(PolishFacesReport::default());
    }
    let cand_vals: Vec<serde_json::Value> = candidates
        .iter()
        .map(|(oid, rel, px)| {
            serde_json::json!({
                "output_id": oid,
                "rel_path": rel,
                "face_px": px,
            })
        })
        .collect();
    let req = serde_json::json!({
        "op": "polish_faces",
        "project_root": project_root.to_string_lossy(),
        "candidates": cand_vals,
        "system": system,
        "max_face_px": max_face_px,
        "engine": "codeformer",
        "fidelity": 0.78,
    });
    let stdout =
        invoke_character_cli_json(python_bin, Some(hf_hub_dir), hf_token, &req, Some(cancel))?;
    let parsed: CliPolishRaw = serde_json::from_str(&stdout)
        .map_err(|e| format!("invalid JSON from small-face polisher: {e}"))?;
    if !parsed.ok {
        return Err(parsed
            .error
            .unwrap_or_else(|| "small-face polish failed".to_owned()));
    }
    let mut polished = parsed.polished;
    for entry in &mut polished {
        if crate::bundle::validate_bundle_rel_path(&entry.new_rel_path).is_ok() {
            entry.size_bytes = std::fs::metadata(project_root.join(&entry.new_rel_path))
                .map(|m| m.len())
                .unwrap_or(0);
        }
    }
    Ok(PolishFacesReport {
        engine: parsed.engine,
        polished,
        skipped: parsed.skipped,
        warnings: parsed.warnings,
    })
}
