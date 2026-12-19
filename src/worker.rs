//! Managed Python worker bridge over JSONL stdio (`worker/main.py`).
//! Always invoke `run_queue_blocking` off the Rune UI thread (`rune::task::spawn`).

use serde::Serialize;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::project::SystemConfig;
use crate::queue::{PlannedStep, ResolvedInput};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueueRunEvent {
    ItemStarted {
        work_item_id: String,
    },
    ItemStatus {
        work_item_id: String,
        message: String,
    },
    ItemProgress {
        work_item_id: String,
        step: u32,
        total: u32,
        message: String,
    },
    ItemDone {
        work_item_id: String,
        output_path: String,
        skipped: bool,
        elapsed_ms: u64,
    },
    ItemFailed {
        work_item_id: String,
        message: String,
    },
    QueueFinished {
        completed: usize,
        failed: usize,
    },
    QueueCancelled,
}

#[derive(Serialize)]
struct RunItemCommand<'a> {
    id: u64,
    op: &'static str,
    project_root: String,
    system: &'a SystemConfig,
    item: &'a crate::project::WorkItem,
    resolved_inputs: &'a [ResolvedInput],
}

/// Resolves the Python executable path from `SystemConfig`, falling back to `.venv/bin/python`
/// and then `python3`.
pub fn resolve_python_bin(configured: &str) -> String {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let p = Path::new(trimmed);
        if p.is_file() || (!trimmed.contains('/') && !trimmed.contains('\\')) {
            return trimmed.to_owned();
        }
    }
    if Path::new(".venv/bin/python").is_file() {
        return ".venv/bin/python".to_owned();
    }
    "python3".to_owned()
}

/// Resolves the path to `worker/main.py` relative to the workspace or binary location.
pub fn resolve_worker_script() -> Result<PathBuf, String> {
    let local = PathBuf::from("worker").join("main.py");
    if local.is_file() {
        return Ok(local);
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join("worker").join("main.py");
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err("could not locate worker/main.py".to_owned())
}

/// Executes `steps` sequentially inside a single managed Python worker process, streaming
/// JSONL events via `on_event` and honoring cooperative `cancel`.
pub fn run_queue_blocking<F>(
    project_root: &Path,
    system: &SystemConfig,
    steps: &[PlannedStep],
    hf_token: Option<&str>,
    hf_home: Option<&Path>,
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) where
    F: FnMut(QueueRunEvent),
{
    let script = match resolve_worker_script() {
        Ok(s) => s,
        Err(msg) => {
            if let Some(first) = steps.first() {
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id: first.item.id.clone(),
                    message: msg,
                });
            }
            on_event(QueueRunEvent::QueueFinished {
                completed: 0,
                failed: steps.len(),
            });
            return;
        }
    };

    let python_bin = resolve_python_bin(&system.python_bin);
    let mut cmd = Command::new(&python_bin);
    cmd.arg("-u")
        .arg(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());

    if !system.cuda_alloc_conf.trim().is_empty() {
        cmd.env("PYTORCH_CUDA_ALLOC_CONF", system.cuda_alloc_conf.trim());
    }
    if let Some(tok) = hf_token {
        cmd.env("HF_TOKEN", tok);
    }
    if let Some(home) = hf_home {
        cmd.env("HF_HOME", home);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            if let Some(first) = steps.first() {
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id: first.item.id.clone(),
                    message: format!("failed to spawn `{python_bin}`: {err}"),
                });
            }
            on_event(QueueRunEvent::QueueFinished {
                completed: 0,
                failed: steps.len(),
            });
            return;
        }
    };

    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        on_event(QueueRunEvent::QueueFinished {
            completed: 0,
            failed: steps.len(),
        });
        return;
    };
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        on_event(QueueRunEvent::QueueFinished {
            completed: 0,
            failed: steps.len(),
        });
        return;
    };

    let mut reader = BufReader::new(stdout);
    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut cancelled = false;

    for (idx, step) in steps.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }

        let job_id = (idx + 1) as u64;
        let item_id = step.item.id.clone();
        on_event(QueueRunEvent::ItemStarted {
            work_item_id: item_id.clone(),
        });

        let payload = RunItemCommand {
            id: job_id,
            op: "run_item",
            project_root: project_root.display().to_string(),
            system,
            item: &step.item,
            resolved_inputs: &step.resolved_inputs,
        };
        let Ok(line) = serde_json::to_string(&payload) else {
            failed += 1;
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: item_id,
                message: "failed to serialize worker command".to_owned(),
            });
            break;
        };

        if writeln!(stdin, "{line}").is_err() || stdin.flush().is_err() {
            failed += 1;
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: item_id,
                message: "worker stdin closed unexpectedly".to_owned(),
            });
            break;
        }

        let mut raw = String::new();
        let mut item_done = false;
        let mut cancel_sent = false;

        loop {
            if cancel.load(Ordering::Relaxed) && !cancel_sent {
                cancel_sent = true;
                let _ = writeln!(stdin, r#"{{"id":{job_id},"op":"cancel"}}"#);
                let _ = stdin.flush();
            }

            raw.clear();
            match reader.read_line(&mut raw) {
                Ok(0) => {
                    failed += 1;
                    on_event(QueueRunEvent::ItemFailed {
                        work_item_id: item_id.clone(),
                        message: "worker exited before completing work item".to_owned(),
                    });
                    break;
                }
                Ok(_) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                        continue;
                    };
                    let kind = val.get("event").and_then(|v| v.as_str()).unwrap_or("");
                    match kind {
                        "status" => {
                            let msg = val
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Working...")
                                .to_owned();
                            on_event(QueueRunEvent::ItemStatus {
                                work_item_id: item_id.clone(),
                                message: msg,
                            });
                        }
                        "progress" => {
                            let cur = val.get("step").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                            let tot = val.get("total").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                            let msg = val
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_owned();
                            on_event(QueueRunEvent::ItemProgress {
                                work_item_id: item_id.clone(),
                                step: cur,
                                total: tot,
                                message: msg,
                            });
                        }
                        "done" => {
                            let output_path = val
                                .get("output_path")
                                .and_then(|v| v.as_str())
                                .unwrap_or(&step.item.output_path)
                                .to_owned();
                            let skipped = val
                                .get("skipped")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            let elapsed_ms =
                                val.get("elapsed_ms").and_then(|v| v.as_u64()).unwrap_or(0);
                            completed += 1;
                            item_done = true;
                            on_event(QueueRunEvent::ItemDone {
                                work_item_id: item_id.clone(),
                                output_path,
                                skipped,
                                elapsed_ms,
                            });
                            break;
                        }
                        "cancelled" => {
                            cancelled = true;
                            break;
                        }
                        "error" => {
                            let msg = val
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("unknown worker error")
                                .to_owned();
                            failed += 1;
                            on_event(QueueRunEvent::ItemFailed {
                                work_item_id: item_id.clone(),
                                message: msg,
                            });
                            break;
                        }
                        _ => {}
                    }
                }
                Err(err) => {
                    failed += 1;
                    on_event(QueueRunEvent::ItemFailed {
                        work_item_id: item_id.clone(),
                        message: format!("failed reading worker output: {err}"),
                    });
                    break;
                }
            }
        }

        if cancelled || !item_done {
            break;
        }
    }

    let _ = writeln!(stdin, r#"{{"id":0,"op":"shutdown"}}"#);
    let _ = stdin.flush();
    drop(stdin);
    let _ = child.wait();

    if cancelled {
        on_event(QueueRunEvent::QueueCancelled);
    } else {
        on_event(QueueRunEvent::QueueFinished { completed, failed });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{InputRole, ModelAdapter, Project, WorkInput, WorkItem};
    use crate::queue::plan_execution;
    use std::fs;
    use std::sync::atomic::AtomicU64;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn runs_chained_mock_work_items_end_to_end_via_python_worker() {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ligma-worker-e2e-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut handle = Project::create(&dir, "Mock Chain").unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = false;

        let mut wi1 = WorkItem::new_image("wi-001", "Headshot");
        wi1.adapter = ModelAdapter::Mock;
        wi1.model_id = "mock/flux2".to_owned();
        wi1.tuning.steps = 2;
        wi1.tuning.width = 32;
        wi1.tuning.height = 32;
        wi1.output_path = "outputs/headshot.png".to_owned();

        let mut wi2 = WorkItem::new_image("wi-002", "Composite");
        wi2.adapter = ModelAdapter::Mock;
        wi2.model_id = "mock/flux2".to_owned();
        wi2.tuning.steps = 2;
        wi2.tuning.width = 32;
        wi2.tuning.height = 32;
        wi2.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "wi-001".to_owned(),
            role: InputRole::Reference,
        });
        wi2.output_path = "outputs/composite.png".to_owned();

        let items = vec![wi1, wi2];
        let steps = plan_execution(&items, &["wi-002".to_owned()], true).unwrap();
        assert_eq!(steps.len(), 2);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut events = Vec::new();
        run_queue_blocking(
            &dir,
            &handle.project.system,
            &steps,
            None,
            None,
            &cancel,
            |ev| events.push(ev),
        );

        assert!(dir.join("outputs/headshot.png").is_file());
        assert!(dir.join("outputs/composite.png").is_file());
        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::QueueFinished {
                completed: 2,
                failed: 0
            }
        )));

        let _ = fs::remove_dir_all(&dir);
    }
}
