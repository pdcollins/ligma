use super::*;

fn format_elapsed_short(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        let secs = ms / 1000;
        format!("{}m {}s", secs / 60, secs % 60)
    }
}

fn synthetic_fallback_item(job: &QueuedJobSummary) -> QueuedJobItemSummary {
    let state = match job.phase {
        JobPhase::Queued => WorkItemRunState::Queued,
        JobPhase::Running => WorkItemRunState::Running {
            step: job.active_step,
            total: job.active_total,
            message: job.active_message.clone(),
        },
        JobPhase::Completed => WorkItemRunState::Completed,
        JobPhase::Failed => WorkItemRunState::Failed {
            message: job.active_message.clone(),
        },
        JobPhase::Cancelled => WorkItemRunState::Cancelled,
    };
    let name = job
        .active_item_name
        .clone()
        .unwrap_or_else(|| job.project_name.clone());
    let subtitle = if job.phase.is_active() {
        format!(
            "{} · {}/{} items",
            job.project_name, job.completed_items, job.total_items
        )
    } else if job.phase == JobPhase::Completed && job.failed_items > 0 {
        format!(
            "Partial · {}/{} ({} failed)",
            job.completed_items, job.total_items, job.failed_items
        )
    } else {
        format!(
            "{} · {}/{} items",
            job.project_name, job.completed_items, job.total_items
        )
    };
    QueuedJobItemSummary {
        item_id: job.job_id.clone(),
        source_work_item_id: None,
        is_variation: false,
        name,
        kind_badge: "JOB".to_owned(),
        subtitle,
        state,
        output_path: None,
        elapsed_ms: None,
        finish_seq: 0,
        dismissed: false,
    }
}

pub(super) fn working_queue_pane(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    let active_proj_name = s
        .active_project
        .as_ref()
        .map(|h| h.project.name.as_str())
        .unwrap_or("");
    let queued_items: &[crate::project::QueuedWorkItem] = s
        .active_project
        .as_ref()
        .map(|h| h.project.queued_items.as_slice())
        .unwrap_or(&[]);
    let staged_count = queued_items.len();

    struct ActiveRow {
        is_client_remote: bool,
        job_id: String,
        batch_has_other_items: bool,
        owner_badge: String,
        owner_color: Color,
        project_name: String,
        show_project_name: bool,
        item: QueuedJobItemSummary,
    }

    struct SubmittedBatchGroup {
        is_client_remote: bool,
        job_id: String,
        owner_badge: String,
        owner_color: Color,
        project_name: String,
        show_project_name: bool,
        is_running_job: bool,
        has_running_item: bool,
        items: Vec<QueuedJobItemSummary>,
    }

    struct CompletedRow {
        owner_badge: String,
        owner_color: Color,
        project_name: String,
        show_project_name: bool,
        can_preview: bool,
        report_key: Option<String>,
        item: QueuedJobItemSummary,
        order_idx: usize,
    }

    let mut in_progress_rows: Vec<ActiveRow> = Vec::new();
    let mut submitted_groups: Vec<SubmittedBatchGroup> = Vec::new();
    let mut completed_rows: Vec<CompletedRow> = Vec::new();
    let mut covered_report_keys: BTreeSet<String> = BTreeSet::new();

    let all_jobs: Vec<(bool, &QueuedJobSummary)> = s
        .remote_queue
        .iter()
        .map(|j| (true, j))
        .chain(s.coordinator_queue.iter().map(|j| (false, j)))
        .collect();

    for (is_client_remote, job) in all_jobs {
        let owner_color = if job.owner.is_remote() {
            warn_color
        } else {
            accent
        };
        let owner_badge = job.owner.badge(is_client_remote);
        let is_incoming_remote = !is_client_remote && job.owner.is_remote();
        let show_project_name = is_incoming_remote
            || (!active_proj_name.is_empty() && job.project_name != active_proj_name);
        let can_preview_job = !is_incoming_remote
            && !active_proj_name.is_empty()
            && job.project_name == active_proj_name;

        let fallback_slice;
        let items: &[QueuedJobItemSummary] = if job.items.is_empty() {
            fallback_slice = [synthetic_fallback_item(job)];
            &fallback_slice
        } else {
            &job.items
        };

        let mut job_has_running = false;
        let mut job_queued_items: Vec<QueuedJobItemSummary> = Vec::new();
        let batch_has_other_items = items
            .iter()
            .any(|it| matches!(it.state, WorkItemRunState::Queued | WorkItemRunState::Idle));

        for item in items {
            if item.dismissed {
                continue;
            }
            match &item.state {
                WorkItemRunState::Running { .. } => {
                    job_has_running = true;
                    in_progress_rows.push(ActiveRow {
                        is_client_remote,
                        job_id: job.job_id.clone(),
                        batch_has_other_items,
                        owner_badge: owner_badge.clone(),
                        owner_color,
                        project_name: job.project_name.clone(),
                        show_project_name,
                        item: item.clone(),
                    });
                }
                WorkItemRunState::Queued | WorkItemRunState::Idle => {
                    job_queued_items.push(item.clone());
                }
                WorkItemRunState::Completed
                | WorkItemRunState::Skipped
                | WorkItemRunState::Failed { .. }
                | WorkItemRunState::Cancelled => {
                    let report_key = if matches!(item.state, WorkItemRunState::Failed { .. }) {
                        if s.work_item_reports.contains_key(&item.item_id) {
                            covered_report_keys.insert(item.item_id.clone());
                            Some(item.item_id.clone())
                        } else if let Some(src_id) = s.active_queue_source_map.get(&item.item_id)
                            && s.work_item_reports.contains_key(src_id)
                        {
                            covered_report_keys.insert(src_id.clone());
                            Some(src_id.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let order_idx = completed_rows.len();
                    completed_rows.push(CompletedRow {
                        owner_badge: owner_badge.clone(),
                        owner_color,
                        project_name: job.project_name.clone(),
                        show_project_name,
                        can_preview: can_preview_job
                            && matches!(
                                item.state,
                                WorkItemRunState::Completed | WorkItemRunState::Skipped
                            )
                            && item.output_path.is_some(),
                        report_key,
                        item: item.clone(),
                        order_idx,
                    });
                }
            }
        }

        if !job_queued_items.is_empty() {
            submitted_groups.push(SubmittedBatchGroup {
                is_client_remote,
                job_id: job.job_id.clone(),
                owner_badge,
                owner_color,
                project_name: job.project_name.clone(),
                show_project_name,
                is_running_job: job.phase == JobPhase::Running,
                has_running_item: job_has_running,
                items: job_queued_items,
            });
        }
    }

    // Any orphan error reports not represented by a failed row above still surface in COMPLETED
    // so users can always View/Export them and Clear Done cleans them up (#33).
    for (wi_id, report) in &s.work_item_reports {
        if covered_report_keys.contains(wi_id) {
            continue;
        }
        let order_idx = completed_rows.len();
        completed_rows.push(CompletedRow {
            owner_badge: "ERROR".to_owned(),
            owner_color: danger_color,
            project_name: active_proj_name.to_owned(),
            show_project_name: false,
            can_preview: false,
            report_key: Some(wi_id.clone()),
            item: QueuedJobItemSummary {
                item_id: wi_id.clone(),
                source_work_item_id: Some(wi_id.clone()),
                is_variation: false,
                name: report.work_item_name.clone(),
                kind_badge: "ERR".to_owned(),
                subtitle: report.summary.clone(),
                state: WorkItemRunState::Failed {
                    message: report.summary.clone(),
                },
                output_path: None,
                elapsed_ms: None,
                finish_seq: u64::MAX.saturating_sub(order_idx as u64),
                dismissed: false,
            },
            order_idx,
        });
    }

    // Most recently completed items first at the top of the COMPLETED section.
    completed_rows.sort_by(|a, b| {
        b.item
            .finish_seq
            .cmp(&a.item.finish_seq)
            .then_with(|| b.order_idx.cmp(&a.order_idx))
    });

    let active_count = in_progress_rows.len() + usize::from(s.on_demand_gpu_task.is_some());
    let submitted_queued_count: usize = submitted_groups.iter().map(|g| g.items.len()).sum();
    let total_queued_count = submitted_queued_count + staged_count;
    let completed_count = completed_rows.len();
    let mut done_ok_count = 0usize;
    let mut failed_rows_count = 0usize;
    let mut cancelled_rows_count = 0usize;
    for r in &completed_rows {
        match &r.item.state {
            WorkItemRunState::Failed { .. } => failed_rows_count += 1,
            WorkItemRunState::Cancelled => cancelled_rows_count += 1,
            _ => done_ok_count += 1,
        }
    }

    let has_failed_items = !s.failed_queue_snapshots.is_empty()
        || failed_rows_count > 0
        || s.work_item_states
            .values()
            .any(|st| matches!(st, WorkItemRunState::Failed { .. }));
    let has_finished = completed_count > 0
        || !s.work_item_reports.is_empty()
        || s.coordinator_queue
            .iter()
            .chain(s.remote_queue.iter())
            .any(|j| !j.phase.is_active());

    let mut count_parts: Vec<String> = Vec::new();
    if active_count > 0 {
        count_parts.push(format!("{active_count} active"));
    }
    if total_queued_count > 0 {
        count_parts.push(format!("{total_queued_count} queued"));
    }
    if done_ok_count > 0 {
        count_parts.push(format!("{done_ok_count} done"));
    }
    if failed_rows_count > 0 {
        count_parts.push(format!("{failed_rows_count} failed"));
    }
    if cancelled_rows_count > 0 {
        count_parts.push(format!("{cancelled_rows_count} cancelled"));
    }

    let header_title = if !count_parts.is_empty() {
        let joined = count_parts.join(" · ");
        if let Some(srv) = &s.lan_server
            && active_count == 0
        {
            format!("QUEUE ({joined}) · LAN :{}", srv.port)
        } else {
            format!("QUEUE ({joined})")
        }
    } else if let Some(srv) = &s.lan_server {
        format!("QUEUE · LAN :{}", srv.port)
    } else {
        "WORKING QUEUE".to_owned()
    };

    let run_btn = |label: String, tooltip: &'static str| {
        tip(
            el().key("queue-run-btn")
                .role("button")
                .label("Run queued work items")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(12.0)
                .py(6.0)
                .radius(radius::SM)
                .center()
                .fill(accent)
                .hover_fill(accent.mix(Color::WHITE, 0.14))
                .press_fill(accent.mix(Color::BLACK, 0.14))
                .motion(motion::SNAPPY)
                .on_press(|s: &mut State| s.spawn_run_queue())
                .child(text(label).font(type_::LABEL).color(t.knob)),
            tips,
            tooltip,
        )
    };

    let queue_folder_open = s.open_dropdown.as_deref() == Some("queue-output-folder");
    let queue_folder_active: Option<(String, String)> = s.active_project.as_ref().and_then(|h| {
        let fid = h.project.queue_output_folder_id.as_deref()?;
        let folder = h.project.outputs_tree.folder(fid)?;
        Some((folder.id.clone(), folder.name.clone()))
    });

    let mut header_actions = row().items_center().gap(6.0);
    if has_failed_items && !s.is_gpu_busy() {
        header_actions = header_actions.child(tip(
            secondary_button(
                "working-queue-retry-failed-btn",
                "Retry Failed",
                t,
                accent,
                |s: &mut State| s.spawn_retry_failed_work_items(),
            ),
            tips,
            "Re-run only the failed work items in this project",
        ));
    }
    if has_finished {
        header_actions = header_actions.child(tip(
            secondary_button(
                "working-queue-clear-btn",
                "Clear Done",
                t,
                accent,
                |s: &mut State| s.clear_finished_queue_and_reports(),
            ),
            tips,
            "Clear completed, failed, or cancelled items and error reports from the queue monitor",
        ));
    }
    if s.active_project.is_some() {
        let folder_label = queue_folder_active
            .as_ref()
            .map(|(_, name)| name.clone())
            .unwrap_or_else(|| "Outputs".to_owned());
        let folder_selected = queue_folder_active.is_some();
        let folder_tip = if let Some((_, name)) = &queue_folder_active {
            format!(
                "Batch outputs will be placed directly into folder '{name}'. Click to change or create a new root folder before running."
            )
        } else {
            "Choose a root-level Outputs folder (or create a new one) to receive generated outputs from the next queue run.".to_owned()
        };
        let chevron = if queue_folder_open { "▴" } else { "▾" };
        header_actions = header_actions.child(tip(
            row()
                .key("queue-output-folder-btn")
                .role("button")
                .label(format!("Queue output folder: {folder_label}"))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .items_center()
                .gap(5.0)
                .px(8.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(if queue_folder_open || folder_selected {
                    accent.alpha(0.14)
                } else {
                    t.control_track
                })
                .hover_fill(if folder_selected {
                    accent.alpha(0.22)
                } else {
                    t.hover
                })
                .border(
                    1.0,
                    if queue_folder_open || folder_selected {
                        accent.alpha(0.55)
                    } else {
                        t.card_border
                    },
                )
                .on_press(|s: &mut State| {
                    if s.open_dropdown.as_deref() == Some("queue-output-folder") {
                        s.open_dropdown = None;
                        s.cancel_queue_new_folder();
                    } else {
                        s.context_menu = None;
                        s.cancel_queue_new_folder();
                        s.open_dropdown = Some("queue-output-folder".to_owned());
                    }
                })
                .child(icon(&ICON_FOLDER, 12.0).color(if folder_selected {
                    accent
                } else {
                    t.text_secondary
                }))
                .child(
                    text(folder_label)
                        .max_w(112.0)
                        .font(type_::MONO_CAPTION)
                        .color(if folder_selected { accent } else { t.text })
                        .truncate(),
                )
                .child(
                    text(chevron)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
            tips,
            folder_tip,
        ));
    }
    if s.queue_running {
        // When targeting a LAN server, allow streaming another prepared batch right behind
        // active remote jobs without waiting for Batch 1 to finish.
        if s.can_submit_remote_batch() && staged_count > 0 {
            header_actions = header_actions.child(run_btn(
                format!("Run Queue ({staged_count})"),
                "Stream the queued items to the connected LAN server right behind active remote job(s)",
            ));
        }
        header_actions = header_actions.child(tip(
            secondary_button(
                "queue-cancel-btn",
                "Cancel",
                t,
                tok::accent(2, s.config.dark_mode),
                |s: &mut State| s.cancel_queue_run(),
            ),
            tips,
            "Stop active batch run(s) and free GPU memory",
        ));
    } else if s.on_demand_gpu_task.is_some() {
        header_actions = header_actions.child(tip(
            secondary_button(
                "queue-cancel-ondemand-btn",
                "Cancel GPU Task",
                t,
                accent,
                |s: &mut State| s.cancel_on_demand_gpu_task(),
            ),
            tips,
            "Cancel the currently running Vision LLM / Prompt Expansion GPU task",
        ));
    } else {
        let label = if staged_count > 0 {
            format!("Run Queue ({staged_count})")
        } else {
            "Run Queue".to_owned()
        };
        header_actions = header_actions.child(run_btn(
            label,
            "Run all queued work items in dependency order (Vision I2T -> Local LLM expansion -> diffusion)",
        ));
    }

    let header = row()
        .w_full()
        .flex_wrap()
        .px(12.0)
        .py(6.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .fill(t.card.alpha(0.7))
        .child(
            text(header_title)
                .shrink()
                .min_w(0.0)
                .font(type_::SECTION)
                .color(if active_count > 0 {
                    accent
                } else {
                    t.text_secondary
                })
                .truncate(),
        )
        .child(header_actions);

    let mut list = col()
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .px(12.0)
        .py(8.0)
        .gap(6.0);

    let has_any_section = active_count > 0 || total_queued_count > 0 || completed_count > 0;
    if !has_any_section {
        let empty_msg = if let Some(srv) = &s.lan_server {
            format!(
                "Listening for LAN clients on :{} — local runs, queued snapshots, and incoming remote jobs appear here.",
                srv.port
            )
        } else {
            "No active or queued items. Click + on any work item to add an immutable snapshot to the queue.".to_owned()
        };
        list = list.child(
            text(empty_msg)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let mut rendered_section = false;

        // ── SECTION 1: IN PROGRESS ───────────────────────────────────────────
        if active_count > 0 {
            rendered_section = true;
            list = list.child(
                row()
                    .key("queue-section-active")
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text(format!("IN PROGRESS ({active_count})"))
                            .font(type_::SECTION)
                            .color(accent),
                    ),
            );

            if let Some(task_label) = &s.on_demand_gpu_task {
                list = list.child(
                    row()
                        .key("working-queue-ondemand-task")
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .px(8.0)
                        .py(5.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, accent.alpha(0.55))
                        .child(
                            row()
                                .grow(1.0)
                                .min_w(0.0)
                                .items_center()
                                .gap(6.0)
                                .child(
                                    el().px(5.0)
                                        .py(1.0)
                                        .radius(3.0)
                                        .fill(accent.alpha(0.18))
                                        .child(text("LLM").font(type_::MONO_CAPTION).color(accent)),
                                )
                                .child(
                                    text(task_label.clone())
                                        .shrink()
                                        .min_w(0.0)
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text)
                                        .truncate(),
                                ),
                        ),
                );
            }

            for (idx, active) in in_progress_rows.into_iter().enumerate() {
                let (step, total, msg) = match &active.item.state {
                    WorkItemRunState::Running {
                        step,
                        total,
                        message,
                    } => (*step, *total, message.clone()),
                    _ => (0, 0, "Running...".to_owned()),
                };
                let step_part = if total > 0 {
                    let ratio = format!("{step}/{total}");
                    if msg.contains(&ratio) {
                        String::new()
                    } else {
                        format!(" ({ratio})")
                    }
                } else {
                    String::new()
                };
                let proj_prefix = if active.show_project_name {
                    format!("{} · ", active.project_name)
                } else {
                    String::new()
                };
                let status_line = if active.item.subtitle.is_empty() {
                    format!("{proj_prefix}{msg}{step_part}")
                } else {
                    format!("{proj_prefix}{msg}{step_part} · {}", active.item.subtitle)
                };

                let title_row = row()
                    .w_full()
                    .items_center()
                    .gap(5.0)
                    .child(
                        el().px(4.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(t.control_track)
                            .child(
                                text(active.item.kind_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                    )
                    .child(
                        text(active.item.name.clone())
                            .grow(1.0)
                            .min_w(0.0)
                            .font(type_::LABEL)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(
                        el().px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(active.owner_color.alpha(0.18))
                            .child(
                                text(active.owner_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(active.owner_color),
                            ),
                    );

                let mut info_col = col().grow(1.0).min_w(0.0).gap(3.0).child(title_row).child(
                    text(status_line)
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(accent)
                        .truncate(),
                );

                if total > 0 {
                    let frac = (step as f32 / total as f32).clamp(0.0, 1.0);
                    let mut bar = row()
                        .w_full()
                        .h(3.0)
                        .radius(2.0)
                        .clip_rounded(2.0)
                        .fill(t.control_track);
                    if frac > 0.001 {
                        bar = bar.child(el().grow(frac).h_full().fill(active.owner_color));
                    }
                    if frac < 0.999 {
                        bar = bar.child(el().grow(1.0 - frac).h_full());
                    }
                    info_col = info_col.child(bar);
                }

                let job_id_cancel = active.job_id.clone();
                let is_client_remote = active.is_client_remote;
                let cancel_btn = tip(
                    el().key(format!("queue-active-cancel-{idx}"))
                        .role("button")
                        .label(format!("Cancel job {}", active.job_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(if active.batch_has_other_items {
                            6.0
                        } else {
                            7.0
                        })
                        .py(if active.batch_has_other_items {
                            2.0
                        } else {
                            3.0
                        })
                        .radius(4.0)
                        .fill(danger_color.alpha(0.16))
                        .hover_fill(danger_color.alpha(0.32))
                        .on_press(move |s: &mut State| {
                            if is_client_remote {
                                if s.active_remote_jobs
                                    .iter()
                                    .any(|j| j.runner_id == job_id_cancel)
                                {
                                    s.cancel_remote_job(&job_id_cancel);
                                } else {
                                    s.cancel_queue_run();
                                }
                            } else {
                                s.job_coordinator.cancel_job(&job_id_cancel);
                                s.coordinator_queue = s.job_coordinator.snapshot_queue();
                            }
                        })
                        .child(
                            text(if active.batch_has_other_items {
                                "Stop All"
                            } else {
                                "Cancel"
                            })
                            .font(type_::MONO_CAPTION)
                            .color(danger_color),
                        ),
                    tips,
                    if active.batch_has_other_items {
                        "Cancel this entire active batch run"
                    } else {
                        "Stop this active item and free GPU/system memory"
                    },
                );

                let action_controls = if active.batch_has_other_items {
                    let kill_job_id = active.job_id.clone();
                    let kill_item_id = active.item.item_id.clone();
                    let kill_btn = tip(
                        el().key(format!("queue-active-kill-item-{idx}"))
                            .role("button")
                            .label(format!("Kill item {}", active.item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(warn_color.alpha(0.18))
                            .hover_fill(warn_color.alpha(0.34))
                            .on_press(move |s: &mut State| {
                                s.cancel_queue_item(&kill_job_id, &kill_item_id, is_client_remote);
                            })
                            .child(
                                text("Kill Item")
                                    .font(type_::MONO_CAPTION)
                                    .color(warn_color),
                            ),
                        tips,
                        "Immediately kill this in-flight item to reclaim RAM/VRAM and continue the remaining items in this batch",
                    );
                    col().items_end().gap(3.0).child(kill_btn).child(cancel_btn)
                } else {
                    cancel_btn
                };

                list = list.child(
                    row()
                        .key(format!("queue-active-item-{idx}"))
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .px(8.0)
                        .py(6.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, active.owner_color.alpha(0.60))
                        .child(info_col)
                        .child(action_controls),
                );
            }
        }

        // ── SECTION 2: QUEUED ────────────────────────────────────────────────
        if total_queued_count > 0 {
            if rendered_section {
                list = list.child(el().w_full().py(2.0).child(hairline(t.separator)));
            }
            rendered_section = true;

            let mode_badge = if s.queue_running {
                match s.config.queue_behavior {
                    QueueBehavior::Batching => Some((
                        "waits for Run Queue",
                        t.text_secondary,
                        "Batching mode (default): staged items wait until you click Run Queue again so models can be grouped for pipeline reuse. Change in Settings -> Queue Behavior.",
                    )),
                    QueueBehavior::Continuous => Some((
                        "auto-starts next",
                        accent,
                        "Continuous mode: staged items automatically start generating as soon as the current run finishes (or stream immediately to a LAN server). Note: pipelines are not reused across run boundaries.",
                    )),
                }
            } else {
                None
            };

            let mut queued_hdr = row()
                .key("queue-section-queued")
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text(format!("QUEUED ({total_queued_count})"))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                );
            // If only staged items exist while running, attach the mode badge right on the section header.
            if submitted_groups.is_empty()
                && let Some((badge_text, badge_col, badge_tip)) = mode_badge
            {
                queued_hdr = queued_hdr.child(tip(
                    el().px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(badge_col.alpha(0.14))
                        .child(text(badge_text).font(type_::MONO_CAPTION).color(badge_col)),
                    tips,
                    badge_tip,
                ));
            }
            list = list.child(queued_hdr);

            // Sub-group A: Already-submitted / in-flight items waiting inside active or queued batches.
            let mut flat_sub_idx = 0usize;
            for (g_idx, group) in submitted_groups.into_iter().enumerate() {
                let remaining = group.items.len();
                let group_label = if group.is_running_job || group.has_running_item {
                    format!("Active Run · {remaining} remaining")
                } else {
                    format!("Submitted Batch · {remaining} waiting")
                };
                let mut sub_hdr = row()
                    .key(format!("queue-submitted-group-{g_idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(
                        row()
                            .grow(1.0)
                            .min_w(0.0)
                            .items_center()
                            .gap(5.0)
                            .child(
                                el().px(5.0)
                                    .py(1.0)
                                    .radius(3.0)
                                    .fill(group.owner_color.alpha(0.16))
                                    .child(
                                        text(group.owner_badge.clone())
                                            .font(type_::MONO_CAPTION)
                                            .color(group.owner_color),
                                    ),
                            )
                            .child(
                                text(if group.show_project_name {
                                    format!("{} · {group_label}", group.project_name)
                                } else {
                                    group_label
                                })
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .truncate(),
                            ),
                    );
                if !group.has_running_item {
                    let cancel_job_id = group.job_id.clone();
                    let is_client_remote = group.is_client_remote;
                    sub_hdr = sub_hdr.child(tip(
                        el().key(format!("queue-submitted-cancel-{g_idx}"))
                            .role("button")
                            .label(format!("Cancel queued batch {}", group.job_id))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(danger_color.alpha(0.14))
                            .hover_fill(danger_color.alpha(0.28))
                            .on_press(move |s: &mut State| {
                                if is_client_remote {
                                    if s.active_remote_jobs
                                        .iter()
                                        .any(|j| j.runner_id == cancel_job_id)
                                    {
                                        s.cancel_remote_job(&cancel_job_id);
                                    } else {
                                        s.cancel_queue_run();
                                    }
                                } else {
                                    s.job_coordinator.cancel_job(&cancel_job_id);
                                    s.coordinator_queue = s.job_coordinator.snapshot_queue();
                                }
                            })
                            .child(text("Cancel").font(type_::MONO_CAPTION).color(danger_color)),
                        tips,
                        "Cancel this submitted batch before it starts",
                    ));
                }
                list = list.child(sub_hdr);

                let group_job_id_items = group.job_id.clone();
                let group_is_remote = group.is_client_remote;
                for item in group.items {
                    let idx_now = flat_sub_idx;
                    flat_sub_idx += 1;
                    let tip_text = format!(
                        "{} [{}]\n{}\nStatus: Waiting in submitted run ({})",
                        item.name, item.kind_badge, item.subtitle, group.owner_badge
                    );
                    let info = col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            row()
                                .w_full()
                                .items_center()
                                .gap(5.0)
                                .child(
                                    el().px(4.0)
                                        .py(1.0)
                                        .radius(3.0)
                                        .fill(t.control_track)
                                        .child(
                                            text(item.kind_badge.clone())
                                                .font(type_::MONO_CAPTION)
                                                .color(accent),
                                        ),
                                )
                                .child(
                                    text(item.name.clone())
                                        .shrink()
                                        .min_w(0.0)
                                        .font(type_::LABEL)
                                        .color(t.text)
                                        .truncate(),
                                ),
                        )
                        .child(
                            text(item.subtitle.clone())
                                .w_full()
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .truncate(),
                        );

                    let waiting_pill = el()
                        .px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(t.control_track)
                        .child(
                            text("Waiting")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        );

                    let skip_job_id = group_job_id_items.clone();
                    let skip_item_id = item.item_id.clone();
                    let skip_btn = tip(
                        el().key(format!("queue-submitted-item-cancel-{idx_now}"))
                            .role("button")
                            .label(format!("Cancel waiting item {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(danger_color.alpha(0.14))
                            .hover_fill(danger_color.alpha(0.30))
                            .on_press(move |s: &mut State| {
                                s.cancel_queue_item(&skip_job_id, &skip_item_id, group_is_remote);
                            })
                            .child(text("x").font(type_::MONO_CAPTION).color(danger_color)),
                        tips,
                        "Cancel this waiting item without stopping the rest of the batch",
                    );

                    list = list.child(
                        row()
                            .key(format!("queue-submitted-item-{idx_now}"))
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(8.0)
                            .px(8.0)
                            .py(5.0)
                            .radius(radius::SM)
                            .fill(t.card.alpha(0.85))
                            .border(1.0, t.card_border)
                            .child(tip(info, tips, tip_text))
                            .child(
                                row()
                                    .items_center()
                                    .gap(4.0)
                                    .child(waiting_pill)
                                    .child(skip_btn),
                            ),
                    );
                }
            }

            // Sub-group B: Staged next-batch items (`project.queued_items`, individually removable).
            if !queued_items.is_empty() {
                if submitted_queued_count > 0 {
                    list = list.child(
                        el().w_full()
                            .py(1.0)
                            .child(hairline(t.separator.alpha(0.6))),
                    );
                    let mut next_hdr = row()
                        .key("queue-pending-header")
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(format!("Next Batch ({staged_count})"))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        );
                    if let Some((badge_text, badge_col, badge_tip)) = mode_badge {
                        next_hdr = next_hdr.child(tip(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(badge_col.alpha(0.14))
                                .child(text(badge_text).font(type_::MONO_CAPTION).color(badge_col)),
                            tips,
                            badge_tip,
                        ));
                    }
                    list = list.child(next_hdr);
                }

                for (q_idx, q_item) in queued_items.iter().enumerate() {
                    let remove_id = q_item.id.clone();
                    let display_name = if let Some((v_idx, v_total)) = q_item.variation_index {
                        format!("{} (var {v_idx}/{v_total})", q_item.item.name)
                    } else {
                        q_item.item.name.clone()
                    };
                    let subtitle = q_item.item.queue_summary_subtitle();
                    let detail_tip = q_item.detail_tooltip();
                    let waiting_upstream = s
                        .deferred_lan_queue_ids
                        .contains(&q_item.id)
                        .then(|| s.in_flight_upstream_name(q_item))
                        .flatten();

                    let mut title_row = row()
                        .w_full()
                        .items_center()
                        .gap(5.0)
                        .child(
                            text(format!("#{}", q_idx + 1))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        )
                        .child(
                            el().px(4.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(t.control_track)
                                .child(
                                    text(q_item.item.badge())
                                        .font(type_::MONO_CAPTION)
                                        .color(accent),
                                ),
                        )
                        .child(
                            text(display_name)
                                .shrink()
                                .min_w(0.0)
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                        );
                    if let Some(up_name) = waiting_upstream {
                        title_row = title_row.child(tip(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(warn_color.alpha(0.16))
                                .child(
                                    text(format!("waiting for {up_name}"))
                                        .font(type_::MONO_CAPTION)
                                        .color(warn_color),
                                ),
                            tips,
                            format!(
                                "Chained to in-flight '{up_name}' — will automatically bundle and stream to the LAN server as soon as '{up_name}' finishes and downloads"
                            ),
                        ));
                    }

                    let info = col().grow(1.0).min_w(0.0).gap(2.0).child(title_row).child(
                        text(subtitle)
                            .w_full()
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .truncate(),
                    );

                    let remove_btn = tip(
                        el().key(format!("queue-pending-remove-{q_idx}"))
                            .role("button")
                            .label(format!("Remove {} from queue", q_item.item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(22.0, 22.0)
                            .radius(4.0)
                            .center()
                            .fill(t.control_track)
                            .hover_fill(danger_color.alpha(0.25))
                            .press_fill(danger_color.alpha(0.45))
                            .on_press(move |s: &mut State| s.remove_queued_item(&remove_id))
                            .child(text("-").font(type_::LABEL).color(t.text_secondary)),
                        tips,
                        "Remove this immutable snapshot from the queue",
                    );

                    let pending_row = row()
                        .key(format!("queue-pending-item-{q_idx}"))
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .px(8.0)
                        .py(5.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .child(tip(info, tips, detail_tip))
                        .child(remove_btn);
                    list = list.child(pending_row);
                }
            }
        }

        // ── SECTION 3: COMPLETED ─────────────────────────────────────────────
        if completed_count > 0 {
            if rendered_section {
                list = list.child(el().w_full().py(2.0).child(hairline(t.separator)));
            }

            let completed_section_title = if failed_rows_count == 0 && cancelled_rows_count == 0 {
                format!("COMPLETED ({completed_count})")
            } else if done_ok_count == 0 && cancelled_rows_count == 0 {
                format!("FAILED ({failed_rows_count})")
            } else if done_ok_count == 0 && failed_rows_count == 0 {
                format!("CANCELLED ({cancelled_rows_count})")
            } else {
                let mut parts = Vec::new();
                if done_ok_count > 0 {
                    parts.push(format!("COMPLETED ({done_ok_count})"));
                }
                if failed_rows_count > 0 {
                    parts.push(format!("{failed_rows_count} failed"));
                }
                if cancelled_rows_count > 0 {
                    parts.push(format!("{cancelled_rows_count} cancelled"));
                }
                parts.join(" · ")
            };

            list = list.child(
                row()
                    .key("queue-section-completed")
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(text(completed_section_title).font(type_::SECTION).color(
                        if done_ok_count == 0 && failed_rows_count > 0 {
                            danger_color
                        } else {
                            t.text_secondary
                        },
                    )),
            );

            for (c_idx, done) in completed_rows.into_iter().enumerate() {
                let (badge_label, badge_color, border_color) = match &done.item.state {
                    WorkItemRunState::Completed => ("Done", ok_color, t.card_border.alpha(0.75)),
                    WorkItemRunState::Skipped => {
                        ("Skipped", t.text_secondary, t.card_border.alpha(0.75))
                    }
                    WorkItemRunState::Failed { .. } => {
                        ("Failed", danger_color, danger_color.alpha(0.45))
                    }
                    WorkItemRunState::Cancelled => {
                        ("Cancelled", warn_color, warn_color.alpha(0.40))
                    }
                    _ => ("Done", ok_color, t.card_border.alpha(0.75)),
                };

                let detail_base = match &done.item.state {
                    WorkItemRunState::Failed { message } if !message.is_empty() => message.clone(),
                    _ => {
                        if let Some(ms) = done.item.elapsed_ms {
                            let elapsed = format_elapsed_short(ms);
                            if done.item.subtitle.is_empty() {
                                elapsed
                            } else {
                                format!("{elapsed} · {}", done.item.subtitle)
                            }
                        } else {
                            done.item.subtitle.clone()
                        }
                    }
                };
                let detail_line = if done.show_project_name {
                    if detail_base.is_empty() {
                        done.project_name.clone()
                    } else {
                        format!("{} · {detail_base}", done.project_name)
                    }
                } else {
                    detail_base
                };

                let mut title_row = row()
                    .w_full()
                    .items_center()
                    .gap(5.0)
                    .child(
                        el().px(4.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(t.control_track)
                            .child(
                                text(done.item.kind_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(badge_color),
                            ),
                    )
                    .child(
                        text(done.item.name.clone())
                            .grow(1.0)
                            .min_w(0.0)
                            .font(type_::LABEL)
                            .color(
                                if matches!(done.item.state, WorkItemRunState::Failed { .. }) {
                                    danger_color
                                } else {
                                    t.text
                                },
                            )
                            .truncate(),
                    );
                if done.show_project_name {
                    title_row = title_row.child(
                        el().px(4.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(done.owner_color.alpha(0.14))
                            .child(
                                text(done.owner_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(done.owner_color),
                            ),
                    );
                }

                let info_col = col().grow(1.0).min_w(0.0).gap(2.0).child(title_row).child(
                    text(detail_line)
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                );

                let mut right_actions = row().items_center().gap(4.0);
                if let Some(rep_key) = &done.report_key
                    && let Some(report) = s.work_item_reports.get(rep_key)
                {
                    let id_view = rep_key.clone();
                    let rep_export = report.clone();
                    right_actions = right_actions
                        .child(tip(
                            el().key(format!("queue-error-view-{c_idx}"))
                                .role("button")
                                .label("View error report")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.card)
                                .hover_fill(t.hover)
                                .border(1.0, t.card_border)
                                .on_press(move |s: &mut State| {
                                    s.show_work_item_report(&id_view);
                                })
                                .child(text("View").font(type_::MONO_CAPTION).color(t.text)),
                            tips,
                            "Open this error report in the Preview pane",
                        ))
                        .child(tip(
                            el().key(format!("queue-error-export-{c_idx}"))
                                .role("button")
                                .label("Export error report")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.card)
                                .hover_fill(t.hover)
                                .border(1.0, t.card_border)
                                .on_press(move |s: &mut State, tx: &mut Tx| {
                                    s.export_error_report(rep_export.clone(), tx);
                                })
                                .child(text("Export...").font(type_::MONO_CAPTION).color(accent)),
                            tips,
                            "Export this error report to a text file",
                        ));
                }
                right_actions = right_actions.child(
                    el().px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(badge_color.alpha(0.14))
                        .child(
                            text(badge_label)
                                .font(type_::MONO_CAPTION)
                                .color(badge_color),
                        ),
                );

                let is_viewing_report = done.report_key.as_deref().is_some_and(
                    |rk| matches!(&s.preview, PreviewContent::Report(r) if r.work_item_id == rk),
                );
                let mut completed_card = row()
                    .key(format!("queue-completed-item-{c_idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(if is_viewing_report {
                        danger_color.alpha(0.16)
                    } else if matches!(done.item.state, WorkItemRunState::Failed { .. }) {
                        danger_color.alpha(0.08)
                    } else {
                        t.card.alpha(0.60)
                    })
                    .border(1.0, border_color)
                    .child(info_col)
                    .child(right_actions);

                if done.can_preview
                    && let Some(out_path) = done.item.output_path.clone()
                {
                    let tip_msg = format!("Click to preview {out_path}");
                    completed_card = tip(
                        completed_card
                            .cursor(Cursor::Pointer)
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State| s.spawn_load_preview(out_path.clone())),
                        tips,
                        tip_msg,
                    );
                } else if let Some(rep_key) = done.report_key {
                    completed_card = completed_card.on_secondary_press(
                        move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                            s.open_dropdown = None;
                            s.context_menu = Some(ContextMenuState {
                                target: ContextMenuTarget::ErrorReport {
                                    work_item_id: rep_key.clone(),
                                },
                                x: pos.x,
                                y: pos.y,
                            });
                        },
                    );
                }
                list = list.child(completed_card);
            }
        }
    }

    let resource_bar = resource_monitor_bar(s, t, accent);

    let mut pane = col()
        .key("working-queue-bar")
        .grow(1.0 - s.preview_queue_split_frac)
        .w_full()
        .min_h(100.0)
        .fill(t.card.alpha(0.35))
        .child(header)
        .child(hairline(t.separator));

    if queue_folder_open && let Some(handle) = &s.active_project {
        let root_folders = handle.project.outputs_tree.root_folders();
        let active_fid = queue_folder_active.as_ref().map(|(id, _)| id.as_str());
        let is_root = active_fid.is_none();

        let mut opts_col = col()
            .w_full()
            .max_h(136.0)
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .gap(2.0)
            .child(
                row()
                    .key("queue-output-folder-opt-root")
                    .role("button")
                    .label("Outputs (Root)")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .justify_between()
                    .items_center()
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .fill(if is_root {
                        accent.alpha(0.14)
                    } else {
                        t.bg.alpha(0.0)
                    })
                    .hover_fill(t.hover)
                    .on_press(|s: &mut State| s.set_queue_output_folder(None))
                    .child(
                        text("Outputs (Root)")
                            .font(type_::MONO_CAPTION)
                            .color(if is_root { accent } else { t.text }),
                    )
                    .child(
                        text(if is_root { "✓" } else { "" })
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                    ),
            );

        for folder in root_folders {
            let fid = folder.id.clone();
            let is_sel = active_fid == Some(folder.id.as_str());
            opts_col = opts_col.child(
                row()
                    .key(format!("queue-output-folder-opt-{}", folder.id))
                    .role("button")
                    .label(format!("Output folder: {}", folder.name))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .fill(if is_sel {
                        accent.alpha(0.14)
                    } else {
                        t.bg.alpha(0.0)
                    })
                    .hover_fill(t.hover)
                    .on_press(move |s: &mut State| s.set_queue_output_folder(Some(fid.clone())))
                    .child(
                        row()
                            .grow(1.0)
                            .min_w(0.0)
                            .items_center()
                            .gap(5.0)
                            .child(icon(&ICON_FOLDER, 12.0).color(if is_sel {
                                accent
                            } else {
                                t.text_secondary
                            }))
                            .child(
                                text(folder.name.clone())
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(if is_sel { accent } else { t.text })
                                    .truncate(),
                            ),
                    )
                    .child(
                        text(if is_sel { "✓" } else { "" })
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                    ),
            );
        }

        let new_folder_area = if s.queue_new_folder_creating {
            let mut nf = col().w_full().gap(4.0).child(
                row()
                    .w_full()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text_input(&s.queue_new_folder_edit, type_::MONO_CAPTION)
                            .key("queue-output-new-folder-input")
                            .label("New output folder name")
                            .placeholder("New folder name...", t.text_secondary)
                            .single_line()
                            .autofocus()
                            .grow(1.0)
                            .min_w(80.0)
                            .color(t.text)
                            .padding(5.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .border(1.0, accent)
                            .on_edit(|s: &mut State| &mut s.queue_new_folder_edit)
                            .on_submit(|s: &mut State, _tx: &mut Tx| {
                                s.create_and_select_queue_output_folder();
                            }),
                    )
                    .child(
                        el().key("queue-output-new-folder-create")
                            .role("button")
                            .label("Create output folder")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(5.0)
                            .radius(4.0)
                            .fill(accent)
                            .hover_fill(accent.mix(Color::WHITE, 0.14))
                            .on_press(|s: &mut State| {
                                s.create_and_select_queue_output_folder();
                            })
                            .child(text("Create").font(type_::MONO_CAPTION).color(t.knob)),
                    )
                    .child(
                        el().key("queue-output-new-folder-cancel")
                            .role("button")
                            .label("Cancel new folder")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(5.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .hover_fill(t.hover)
                            .on_press(|s: &mut State| s.cancel_queue_new_folder())
                            .child(
                                text("Cancel")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
            );
            if let Some(err) = &s.queue_new_folder_error {
                nf = nf.child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(danger_color)
                        .wrap(),
                );
            }
            nf
        } else {
            el().key("queue-output-folder-new-btn")
                .role("button")
                .label("Create new output folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(8.0)
                .py(4.0)
                .radius(4.0)
                .hover_fill(accent.alpha(0.16))
                .on_press(|s: &mut State, tx: &mut Tx| s.begin_queue_new_folder_tx(tx))
                .child(
                    text("+ New Folder...")
                        .font(type_::MONO_CAPTION)
                        .color(accent),
                )
        };

        let dropdown_panel = col()
            .key("queue-output-folder-dropdown")
            .w_full()
            .px(10.0)
            .py(6.0)
            .gap(4.0)
            .fill(t.card)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .child(
                        text("OUTPUT DESTINATION FOLDER")
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary),
                    )
                    .child(
                        el().key("queue-output-folder-close")
                            .role("button")
                            .label("Close output folder selector")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .hover_fill(t.hover)
                            .on_press(|s: &mut State| {
                                s.open_dropdown = None;
                                s.cancel_queue_new_folder();
                            })
                            .child(
                                text("Close")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
            )
            .child(opts_col)
            .child(hairline(t.separator))
            .child(new_folder_area);

        pane = pane.child(dropdown_panel).child(hairline(t.separator));
    }

    pane.child(list)
        .child(hairline(t.separator))
        .child(resource_bar)
}
