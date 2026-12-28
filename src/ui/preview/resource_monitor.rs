use super::*;

#[allow(clippy::too_many_arguments)]
fn resource_meter_pill(
    key: &'static str,
    label: &'static str,
    label_w: f32,
    value_text: String,
    value_w: f32,
    frac: f32,
    tooltip: String,
    tips: bool,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let clamped = frac.clamp(0.0, 1.0);
    let bar_color = if clamped >= 0.90 {
        tok::accent(2, dark)
    } else if clamped >= 0.75 {
        tok::accent(3, dark)
    } else {
        accent
    };
    tip(
        row()
            .key(key)
            .items_center()
            .gap(5.0)
            .px(6.0)
            .py(2.0)
            .radius(4.0)
            .fill(t.bg.alpha(0.45))
            .border(1.0, t.card_border.alpha(0.6))
            .child(
                el().w(label_w).child(
                    text(label)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
            )
            .child(
                el().w(32.0).h(5.0).radius(2.5).fill(t.control_track).child(
                    el().w((32.0 * clamped).max(0.0))
                        .h(5.0)
                        .radius(2.5)
                        .fill(bar_color),
                ),
            )
            .child(
                el().w(value_w)
                    .justify_end()
                    .child(text(value_text).font(type_::MONO_CAPTION).color(t.text)),
            ),
        tips,
        tooltip,
    )
}

pub(super) fn resource_monitor_bar(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let dark = s.config.dark_mode;
    let u = &s.system_usage;

    let cpu_frac = (u.cpu_pct / 100.0).clamp(0.0, 1.0);
    let cpu_str = if u.sampled {
        format!("{:.0}%", u.cpu_pct)
    } else {
        "—".to_owned()
    };

    let unified_mem = s.hardware.as_ref().is_some_and(|h| h.unified_memory);
    let (ram_frac, ram_str, ram_tip) = if u.ram_total_mb > 0 {
        let used_gb = u.ram_used_mb as f32 / 1024.0;
        let total_gb = u.ram_total_mb as f32 / 1024.0;
        let ram_kind = if unified_mem {
            "Unified RAM"
        } else {
            "System RAM"
        };
        (
            (u.ram_used_mb as f32 / u.ram_total_mb as f32).clamp(0.0, 1.0),
            format!("{used_gb:.1}/{total_gb:.0}G"),
            format!("{ram_kind}: {used_gb:.1} GB used of {total_gb:.1} GB total"),
        )
    } else {
        (
            0.0,
            "—".to_owned(),
            "System RAM usage (sampling...)".to_owned(),
        )
    };

    let local_scope = if s.selected_remote_server().is_some() {
        " (Local host)"
    } else {
        ""
    };
    let row_top = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(resource_meter_pill(
            "res-cpu",
            "CPU",
            28.0,
            cpu_str,
            36.0,
            cpu_frac,
            format!("Host CPU utilization{local_scope}: {:.1}%", u.cpu_pct),
            tips,
            dark,
            t,
            accent,
        ))
        .child(resource_meter_pill(
            "res-ram",
            "RAM",
            38.0,
            ram_str,
            76.0,
            ram_frac,
            format!("{ram_tip}{local_scope}"),
            tips,
            dark,
            t,
            accent,
        ));

    let mut bar = col()
        .key("queue-resource-monitor")
        .w_full()
        .px(8.0)
        .py(4.0)
        .gap(4.0)
        .fill(t.card.alpha(0.75))
        .child(row_top);

    let has_gpu = u.gpu_util_pct.is_some();
    let has_vram = matches!((u.vram_used_mb, u.vram_total_mb), (Some(_), Some(vt)) if vt > 0);
    if has_gpu || has_vram {
        let mut row_bottom = row().w_full().justify_between().items_center().gap(6.0);
        if let Some(gpu_pct) = u.gpu_util_pct {
            row_bottom = row_bottom.child(resource_meter_pill(
                "res-gpu",
                "GPU",
                28.0,
                format!("{gpu_pct:.0}%"),
                36.0,
                gpu_pct / 100.0,
                format!("GPU compute utilization{local_scope}: {gpu_pct:.0}%"),
                tips,
                dark,
                t,
                accent,
            ));
        }
        if let (Some(v_used), Some(v_total)) = (u.vram_used_mb, u.vram_total_mb)
            && v_total > 0
        {
            let used_gb = v_used as f32 / 1024.0;
            let total_gb = v_total as f32 / 1024.0;
            let (mem_label, mem_tip) = if unified_mem {
                (
                    "GMEM",
                    format!(
                        "Unified GPU memory{local_scope}: {used_gb:.1} GB in use of {total_gb:.0} GB Metal budget"
                    ),
                )
            } else {
                (
                    "VRAM",
                    format!(
                        "GPU VRAM{local_scope}: {used_gb:.1} GB used of {total_gb:.1} GB total"
                    ),
                )
            };
            row_bottom = row_bottom.child(resource_meter_pill(
                "res-vram",
                mem_label,
                38.0,
                format!("{used_gb:.1}/{total_gb:.0}G"),
                76.0,
                (v_used as f32 / v_total as f32).clamp(0.0, 1.0),
                mem_tip,
                tips,
                dark,
                t,
                accent,
            ));
        }
        bar = bar.child(row_bottom);
    }

    if s.selected_remote_server().is_some() {
        bar = bar.child(
            text("Local machine telemetry (remote server executes queued jobs)")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );
    }

    bar
}
