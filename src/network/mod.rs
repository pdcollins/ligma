//! LAN Client/Server execution engine:
//! - Shared local + remote `JobCoordinator` (re-exported from `crate::coordinator`)
//! - Pure-Rust HTTP/1.1 LAN API server (`0.0.0.0:<port>`) + UDP LAN discovery responder
//! - LAN firewall/IP diagnostics & one-click LAN initialization helper
//! - Remote client discovery, server info polling, and streaming bundle job execution
//!
//! Always invoke blocking network calls off the Rune UI thread.

pub mod client;
pub mod lan_diag;
pub mod protocol;
pub mod server;

pub use crate::coordinator::JobCoordinator;
pub use client::{
    RemoteQueueRequest, attach_remote_job_blocking, cancel_remote_job_item, discover_lan_beacons,
    discover_lan_servers, fetch_server_info, fetch_server_info_with_timeout, parse_host_and_port,
    remote_describe_reference, remote_expand_audio_prompt, remote_expand_prompt,
    remote_synthesize_story_character, run_remote_queue_blocking,
};
pub use lan_diag::{LanSetupReport, check_lan_setup, initialize_lan_access};
pub use protocol::{
    DiscoveredServer, DiscoveryBeacon, JobOwner, JobPhase, LocalNodeSnapshot, QueuedJobItemSummary,
    QueuedJobSummary, ServerInfo, load_pending_remote_jobs,
};
pub use server::LanServerHandle;

// ---------------------------------------------------------------------------
// Integration Tests (Loopback LAN Server <-> Client End-to-End)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::JobBundleSpec;
    use crate::deps::DependencyReport;
    use crate::hardware::{GpuBackend, HardwareProfile, HardwareTier};
    use crate::network::client::download_remote_output;
    use crate::network::protocol::{
        PendingRemoteJob, load_pending_remote_job, save_pending_remote_job,
    };
    use crate::network::server::parse_range_start;
    use crate::project::{InputRole, ModelAdapter, Project, WorkInput, WorkItem};
    use crate::queue::plan_execution;
    use crate::worker::QueueRunEvent;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, RwLock};
    use std::time::Duration;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ligma-net-test-{label}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parse_host_and_port_handles_schemes_and_defaults() {
        assert_eq!(
            parse_host_and_port("192.168.1.50", 47820).unwrap(),
            ("192.168.1.50".to_owned(), 47820)
        );
        assert_eq!(
            parse_host_and_port("http://desktop.local:49000/", 47820).unwrap(),
            ("desktop.local".to_owned(), 49000)
        );
        assert!(parse_host_and_port("", 47820).is_err());
        assert!(parse_host_and_port("host:notaport", 47820).is_err());
    }

    #[test]
    fn multi_job_pending_remote_job_persistence_and_legacy_load_work() {
        use crate::network::protocol::{
            load_pending_remote_jobs, pending_remote_job_path, remove_pending_remote_job,
            upsert_pending_remote_job,
        };

        let dir = temp_dir("multi-pending");
        let make_job = |id: &str| PendingRemoteJob {
            job_id: id.to_owned(),
            server_id: "srv-1".to_owned(),
            server_name: "Desktop".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: 47820,
            auth_token: None,
            project_name: "Demo".to_owned(),
            steps: Vec::new(),
            downloaded_keys: Vec::new(),
            downloaded_local_paths: std::collections::BTreeMap::new(),
            submitted_at_unix: 100,
            target_output_folder_id: None,
        };

        // Legacy single-object JSON loads cleanly as a 1-element list.
        let legacy_json = serde_json::to_string(&make_job("remote-legacy")).unwrap();
        fs::write(pending_remote_job_path(&dir), legacy_json).unwrap();
        let loaded_legacy = load_pending_remote_jobs(&dir);
        assert_eq!(loaded_legacy.len(), 1);
        assert_eq!(loaded_legacy[0].job_id, "remote-legacy");

        // Upserting a second job preserves the first (never overwrites undownloaded jobs!).
        upsert_pending_remote_job(&dir, &make_job("remote-0002")).unwrap();
        let both = load_pending_remote_jobs(&dir);
        assert_eq!(both.len(), 2);

        // Removing only the first leaves the second intact; removing the second deletes the file.
        remove_pending_remote_job(&dir, "remote-legacy");
        let remaining = load_pending_remote_jobs(&dir);
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].job_id, "remote-0002");

        remove_pending_remote_job(&dir, "remote-0002");
        assert!(load_pending_remote_jobs(&dir).is_empty());
        assert!(!pending_remote_job_path(&dir).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loopback_server_executes_remote_mock_job_bundle_and_streams_outputs() {
        let client_dir = temp_dir("client-proj");
        let mut handle = Project::create(&client_dir, "Remote Chain".to_owned()).unwrap();
        fs::write(handle.root.join("assets/ref.png"), b"REF-PNG-PAYLOAD").unwrap();

        let mut wi1 = WorkItem::new_image("img-1", "Base Shot");
        wi1.adapter = ModelAdapter::Mock;
        wi1.model_id = "mock/image".to_owned();
        wi1.inputs.push(WorkInput::AssetFile {
            path: "assets/ref.png".to_owned(),
            role: InputRole::Reference,
        });

        let mut wi2 = WorkItem::new_image("img-2", "Refined Shot");
        wi2.adapter = ModelAdapter::Mock;
        wi2.model_id = "mock/image".to_owned();
        wi2.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::Reference,
        });

        handle.project.work_items = vec![wi1, wi2];
        handle.project.save(&handle.root).unwrap();

        // Start a real LAN server on an ephemeral OS-assigned port.
        let node = Arc::new(RwLock::new(LocalNodeSnapshot {
            server_id: "srv-test-gpu".to_owned(),
            server_name: "Desktop RTX".to_owned(),
            hostname: "desktop-gpu".to_owned(),
            port: 0,
            hardware: HardwareProfile {
                backend: GpuBackend::Cuda,
                gpu_name: Some("NVIDIA GeForce RTX 3080 Ti".to_owned()),
                vram_mb: 12_288,
                system_ram_mb: 65_536,
                compute_cap: Some((8, 6)),
                supports_bf16: true,
                supports_fp8: false,
                unified_memory: false,
                tier: HardwareTier::MidVram,
            },
            deps: DependencyReport {
                checked: true,
                venv_exists: true,
                python_bin_used: ".venv/bin/python".to_owned(),
                items: Vec::new(),
            },
            cached_models: Vec::new(),
            hf_token: None,
            hf_home: None,
            auth_token: Some("test-lan-secret-token".to_owned()),
        }));
        let coordinator = JobCoordinator::new(Arc::clone(&node));
        let mut server = LanServerHandle::start(0, 0, Arc::clone(&node), Arc::clone(&coordinator))
            .expect("start ephemeral LAN server");

        // Unauthenticated requests must be rejected (401 Unauthorized).
        assert!(fetch_server_info("127.0.0.1", server.port, None).is_err());
        assert!(fetch_server_info("127.0.0.1", server.port, Some("wrong-token")).is_err());

        // Verify /api/v1/info reports the server's RTX 3080 Ti hardware profile when authenticated.
        let info = fetch_server_info("127.0.0.1", server.port, Some("test-lan-secret-token"))
            .expect("fetch server info");
        assert_eq!(info.server_id, "srv-test-gpu");
        assert_eq!(
            info.hardware.gpu_name.as_deref(),
            Some("NVIDIA GeForce RTX 3080 Ti")
        );
        assert_eq!(info.hardware.tier, HardwareTier::MidVram);

        // Execute chained mock work items remotely from client -> server -> client outputs.
        let steps =
            plan_execution(&handle.project.work_items, &["img-2".to_owned()], true).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut done_paths = Vec::new();
        let mut finished = None;

        run_remote_queue_blocking(
            &RemoteQueueRequest {
                server_id: "srv-test-gpu",
                host: "127.0.0.1",
                port: server.port,
                auth_token: Some("test-lan-secret-token"),
                server_display_name: "Desktop RTX",
                project_root: &handle.root,
                project_name: &handle.project.name,
                system: &handle.project.system,
                steps: &steps,
                target_output_folder_id: None,
            },
            &cancel,
            |ev| match ev {
                QueueRunEvent::ItemDone { output_path, .. } => done_paths.push(output_path),
                QueueRunEvent::QueueFinished { completed, failed } => {
                    finished = Some((completed, failed));
                }
                _ => {}
            },
        );

        assert_eq!(finished, Some((2, 0)));
        assert_eq!(done_paths.len(), 2);
        for rel in &done_paths {
            let p = handle.root.join(rel);
            assert!(p.is_file(), "expected downloaded output at {}", p.display());
            assert!(fs::metadata(&p).unwrap().len() > 0);
        }

        // Verify the server's shared queue recorded the remote client job!
        let server_queue = coordinator.snapshot_queue();
        assert_eq!(server_queue.len(), 1);
        assert!(server_queue[0].owner.is_remote());
        assert_eq!(server_queue[0].phase, JobPhase::Completed);
        assert_eq!(server_queue[0].completed_items, 2);

        // Pending handle must be cleaned up after successful completion.
        assert!(load_pending_remote_job(&handle.root).is_none());

        server.stop();
        let _ = fs::remove_dir_all(&client_dir);
    }

    #[test]
    fn parse_range_start_parses_open_ended_byte_ranges() {
        assert_eq!(parse_range_start("bytes=0-"), Some(0));
        assert_eq!(parse_range_start("bytes=4096-"), Some(4096));
        assert_eq!(parse_range_start("bytes=100-200"), None);
        assert_eq!(parse_range_start("items=0-"), None);
        assert_eq!(parse_range_start("bytes=abc-"), None);
    }

    #[test]
    fn reattach_downloads_completed_job_and_resumes_partial_transfer() {
        let client_dir = temp_dir("reattach-client");
        let server_stage = temp_dir("reattach-stage");
        let mut handle = Project::create(&client_dir, "Long Video".to_owned()).unwrap();

        let mut wi = WorkItem::new_image("vid-1", "Long Render");
        wi.adapter = ModelAdapter::Mock;
        wi.model_id = "mock/image".to_owned();
        handle.project.work_items = vec![wi];
        handle.project.save(&handle.root).unwrap();

        let steps =
            plan_execution(&handle.project.work_items, &["vid-1".to_owned()], true).unwrap();

        let node = Arc::new(RwLock::new(LocalNodeSnapshot::default()));
        let coordinator = JobCoordinator::new(Arc::clone(&node));
        let mut server = LanServerHandle::start(0, 0, Arc::clone(&node), Arc::clone(&coordinator))
            .expect("start ephemeral LAN server");

        // Enqueue directly on the server and wait until it completes while the client is "offline".
        let spec = JobBundleSpec {
            project_name: handle.project.name.clone(),
            client_name: "test-client".to_owned(),
            system: handle.project.system.clone(),
            steps: steps.clone(),
        };
        let job_id = coordinator.enqueue_remote("127.0.0.1".to_owned(), server_stage.clone(), spec);
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        let mut finished_status = None;
        while std::time::Instant::now() < deadline {
            if let Some(st) = coordinator.get_remote_job_status(&job_id)
                && !st.summary.phase.is_active()
            {
                finished_status = Some(st);
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let finished_status = finished_status.expect("server job should complete");
        assert_eq!(finished_status.summary.phase, JobPhase::Completed);
        assert_eq!(finished_status.outputs.len(), 1);
        let out_meta = &finished_status.outputs[0];

        // First test Range resume directly against the server's /output endpoint:
        // pre-seed half the file into `<dest>.part` and ensure download_remote_output resumes & completes.
        let full_bytes = fs::read(server_stage.join(&out_meta.rel_path)).unwrap();
        assert!(full_bytes.len() > 8);
        let resume_dest = client_dir.join("outputs/resumed-test.png");
        fs::create_dir_all(resume_dest.parent().unwrap()).unwrap();
        let half = full_bytes.len() / 2;
        fs::write(
            client_dir.join("outputs/resumed-test.png.part"),
            &full_bytes[..half],
        )
        .unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let got_len = download_remote_output(
            "127.0.0.1",
            server.port,
            None,
            &job_id,
            &out_meta.rel_path,
            full_bytes.len() as u64,
            &resume_dest,
            &cancel,
        )
        .expect("resumed range download");
        assert_eq!(got_len as usize, full_bytes.len());
        assert_eq!(fs::read(&resume_dest).unwrap(), full_bytes);
        assert!(!client_dir.join("outputs/resumed-test.png.part").exists());

        // Now test full PendingRemoteJob persistence + re-attach recovery!
        let pending = PendingRemoteJob {
            job_id: job_id.clone(),
            server_id: "srv-test".to_owned(),
            server_name: "Desktop RTX".to_owned(),
            host: "127.0.0.1".to_owned(),
            port: server.port,
            auth_token: None,
            project_name: handle.project.name.clone(),
            steps,
            downloaded_keys: Vec::new(),
            downloaded_local_paths: std::collections::BTreeMap::new(),
            submitted_at_unix: 0,
            target_output_folder_id: None,
        };
        save_pending_remote_job(&handle.root, &pending).unwrap();
        let loaded = load_pending_remote_job(&handle.root).expect("load pending job");
        assert_eq!(loaded.job_id, job_id);

        let mut done_paths = Vec::new();
        let mut finished = None;
        attach_remote_job_blocking(loaded, &handle.root, &cancel, |ev| match ev {
            QueueRunEvent::ItemDone { output_path, .. } => done_paths.push(output_path),
            QueueRunEvent::QueueFinished { completed, failed } => {
                finished = Some((completed, failed));
            }
            _ => {}
        });

        assert_eq!(finished, Some((1, 0)));
        assert_eq!(done_paths.len(), 1);
        assert_eq!(
            fs::read(handle.root.join(&done_paths[0])).unwrap(),
            full_bytes
        );
        assert!(load_pending_remote_job(&handle.root).is_none());

        server.stop();
        let _ = fs::remove_dir_all(&client_dir);
        let _ = fs::remove_dir_all(&server_stage);
    }

    #[test]
    fn skipped_upstream_remote_item_is_not_redownloaded_and_downstream_succeeds() {
        let client_dir = temp_dir("skipped-chain");
        let mut handle = Project::create(&client_dir, "Skipped Chain".to_owned()).unwrap();
        handle.project.system.skip_existing_outputs = true;

        let mut wi1 = WorkItem::new_image("img-1", "Base Shot");
        wi1.adapter = ModelAdapter::Mock;
        wi1.model_id = "mock/image".to_owned();
        wi1.output_path = "outputs/base.png".to_owned();

        let mut wi2 = WorkItem::new_image("img-2", "Downstream Shot");
        wi2.adapter = ModelAdapter::Mock;
        wi2.model_id = "mock/image".to_owned();
        wi2.output_path = "outputs/downstream.png".to_owned();
        wi2.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::Reference,
        });

        // Simulate wi1 having already been produced at a retained versioned path (`_r2.png`).
        fs::create_dir_all(handle.root.join("outputs")).unwrap();
        let existing_rel = "outputs/base_r2.png";
        fs::write(handle.root.join(existing_rel), b"EXISTING-IMAGE-BYTES").unwrap();
        let mut produced_wi1 = wi1.clone();
        produced_wi1.output_path = existing_rel.to_owned();
        handle
            .project
            .record_output(existing_rel.to_owned(), 20, produced_wi1, Vec::new());

        handle.project.work_items = vec![wi1, wi2];
        handle.project.save(&handle.root).unwrap();

        let mut steps = crate::queue::plan_execution_with_history(
            &handle.project.work_items,
            &handle.project.output_history,
            &["img-2".to_owned()],
            true,
        )
        .unwrap();
        crate::queue::annotate_unchanged_steps(
            &handle.root,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps,
        );
        assert_eq!(
            steps[0].skip_unchanged_output.as_deref(),
            Some(existing_rel)
        );
        assert_eq!(steps[1].skip_unchanged_output, None);

        let node = Arc::new(RwLock::new(LocalNodeSnapshot::default()));
        let coordinator = JobCoordinator::new(Arc::clone(&node));
        let mut server = LanServerHandle::start(0, 0, Arc::clone(&node), Arc::clone(&coordinator))
            .expect("start ephemeral LAN server");

        let cancel = Arc::new(AtomicBool::new(false));
        let mut done_events: Vec<(String, String, bool)> = Vec::new();
        let mut finished = None;

        run_remote_queue_blocking(
            &RemoteQueueRequest {
                server_id: "srv-test",
                host: "127.0.0.1",
                port: server.port,
                auth_token: None,
                server_display_name: "Desktop RTX",
                project_root: &handle.root,
                project_name: &handle.project.name,
                system: &handle.project.system,
                steps: &steps,
                target_output_folder_id: None,
            },
            &cancel,
            |ev| match ev {
                QueueRunEvent::ItemDone {
                    work_item_id,
                    output_path,
                    skipped,
                    ..
                } => done_events.push((work_item_id, output_path, skipped)),
                QueueRunEvent::QueueFinished { completed, failed } => {
                    finished = Some((completed, failed));
                }
                _ => {}
            },
        );

        assert_eq!(finished, Some((2, 0)));
        assert_eq!(done_events.len(), 2);
        // Step 1 was skipped: kept its exact existing path and did NOT create a duplicate `_r3.png`.
        assert_eq!(
            done_events[0],
            ("img-1".to_owned(), existing_rel.to_owned(), true)
        );
        assert!(!handle.root.join("outputs/base_r3.png").exists());
        // Step 2 ran on the server using the staged `base_r2.png` and downloaded cleanly.
        assert_eq!(done_events[1].0, "img-2");
        assert!(!done_events[1].2);
        assert!(handle.root.join(&done_events[1].1).is_file());

        server.stop();
        let _ = fs::remove_dir_all(&client_dir);
    }

    #[test]
    fn monitor_auto_connects_after_delayed_server_start_and_detects_shutdown() {
        use crate::app::{AppEvent, RemoteMonitorConfig, RemoteMonitorTargets};
        use crate::config::RememberedServer;
        use std::net::TcpListener;
        use std::sync::{Condvar, Mutex, mpsc};

        // Reserve an ephemeral port on 0.0.0.0 (matching LanServerHandle::start) and drop it so
        // the server starts offline first.
        let probe_listener = TcpListener::bind(("0.0.0.0", 0)).expect("bind ephemeral port");
        let port = probe_listener.local_addr().unwrap().port();
        drop(probe_listener);

        let targets = Arc::new(RwLock::new(RemoteMonitorTargets {
            remembered_servers: vec![RememberedServer {
                id: "srv-auto-test".to_owned(),
                name: "Auto LAN Box".to_owned(),
                host: "127.0.0.1".to_owned(),
                port,
                last_gpu_summary: "RTX 4090".to_owned(),
                auth_token: Some("auto-secret".to_owned()),
            }],
            selected_server_id: Some("srv-auto-test".to_owned()),
            discovery_port: 0,
        }));
        let signal = Arc::new((Mutex::new(0u64), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<AppEvent>();
        let waker = || {};

        let cfg = RemoteMonitorConfig {
            initial_delay: Duration::ZERO,
            offline_selected_interval: Duration::from_millis(120),
            offline_other_interval: Duration::from_millis(250),
            connected_interval: Duration::from_millis(150),
            connect_timeout: Duration::from_millis(500),
            total_timeout: Duration::from_secs(1),
            beacon_after_failures: 100,
            beacon_listen_window: Duration::from_millis(100),
            beacon_cooldown: Duration::from_secs(60),
        };

        let targets_bg = Arc::clone(&targets);
        let signal_bg = Arc::clone(&signal);
        let stop_bg = Arc::clone(&stop);
        let monitor_thread = std::thread::spawn(move || {
            crate::app::run_remote_server_monitor_loop(
                targets_bg, signal_bg, stop_bg, tx, waker, cfg,
            );
        });

        // 1. Initial probe reports server offline.
        let ev1 = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("expected initial offline event");
        match ev1 {
            AppEvent::RemoteServerProbed {
                remembered_id,
                silent,
                result,
                ..
            } => {
                assert_eq!(remembered_id.as_deref(), Some("srv-auto-test"));
                assert!(silent);
                assert!(result.is_err());
            }
            _ => panic!("unexpected event before server start"),
        }

        // 2. Start the LAN server on the remembered port; monitor should auto-connect promptly.
        let snap = LocalNodeSnapshot {
            server_id: "srv-auto-test".to_owned(),
            server_name: "Auto LAN Box".to_owned(),
            auth_token: Some("auto-secret".to_owned()),
            ..LocalNodeSnapshot::default()
        };
        let node = Arc::new(RwLock::new(snap));
        let coordinator = JobCoordinator::new(Arc::clone(&node));
        let mut server =
            LanServerHandle::start(port, 0, Arc::clone(&node), Arc::clone(&coordinator))
                .expect("start delayed LAN server");

        let ev2 = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("expected auto-connect event after server start");
        match ev2 {
            AppEvent::RemoteServerProbed {
                remembered_id,
                silent,
                result,
                ..
            } => {
                assert_eq!(remembered_id.as_deref(), Some("srv-auto-test"));
                assert!(silent);
                let info = result.expect("expected Ok(ServerInfo) on auto-connect");
                assert_eq!(info.server_id, "srv-auto-test");
                assert_eq!(info.server_name, "Auto LAN Box");
            }
            _ => panic!("unexpected event after server start"),
        }

        // 3. Stop the LAN server; monitor health check detects shutdown and transitions back offline.
        server.stop();
        let ev3 = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("expected offline event after server shutdown");
        match ev3 {
            AppEvent::RemoteServerProbed {
                remembered_id,
                silent,
                result,
                ..
            } => {
                assert_eq!(remembered_id.as_deref(), Some("srv-auto-test"));
                assert!(silent);
                assert!(result.is_err());
            }
            _ => panic!("unexpected event after server shutdown"),
        }

        stop.store(true, Ordering::Relaxed);
        if let Ok(mut seq) = signal.0.lock() {
            *seq = seq.wrapping_add(1);
            signal.1.notify_all();
        }
        monitor_thread
            .join()
            .expect("monitor thread joined cleanly");
    }

    #[test]
    fn loopback_lan_variations_complete_and_stream_outputs_after_parent_deleted() {
        let client_dir = temp_dir("lan-var-del-client");
        let mut handle = Project::create(&client_dir, "LAN Variations Delete").unwrap();
        handle.project.system.python_bin = crate::worker::resolve_python_bin("");

        fs::write(client_dir.join("assets/ref.png"), b"REF-IMG-BYTES-999").unwrap();
        let blob_rel =
            crate::project::archive_work_item_input_to_provenance(&client_dir, "assets/ref.png")
                .unwrap()
                .unwrap();

        let mut wi = WorkItem::new_image("img-parent", "Hero Portrait");
        wi.adapter = ModelAdapter::Mock;
        wi.model_id = "mock/image".to_owned();
        wi.prompt = "studio portrait".to_owned();
        wi.output_path = "outputs/hero.png".to_owned();
        wi.inputs.push(WorkInput::AssetFile {
            path: blob_rel.clone(),
            role: InputRole::Reference,
        });
        handle.project.work_items.push(wi);

        let seeds = [11111u64, 22222, 33333];
        let mut steps = crate::queue::plan_variations_with_history(
            &handle.project.work_items,
            &handle.project.output_history,
            "img-parent",
            &seeds,
            None,
        )
        .expect("plan variations");
        crate::project::freeze_step_static_inputs_to_provenance(&client_dir, &mut steps);

        // Simulate user immediately deleting BOTH the asset AND the parent work item and running
        // provenance GC while `steps` is in-flight!
        let inflight_blobs = crate::project::collect_provenance_blobs_from_steps(&steps);
        fs::remove_file(client_dir.join("assets/ref.png")).unwrap();
        handle.project.work_items.clear();
        let pruned = crate::project::prune_project_provenance_blobs_with_extra(
            &client_dir,
            &handle.project,
            &inflight_blobs,
            None,
        );
        assert_eq!(pruned, 0);
        assert!(client_dir.join(&blob_rel).is_file());

        // Start loopback LAN server and stream the 3-variation bundle end-to-end.
        let node = Arc::new(RwLock::new(LocalNodeSnapshot::default()));
        let coordinator = JobCoordinator::new(Arc::clone(&node));
        let mut server = LanServerHandle::start(0, 0, Arc::clone(&node), Arc::clone(&coordinator))
            .expect("start ephemeral LAN server");

        let cancel = Arc::new(AtomicBool::new(false));
        let mut returned: Vec<(String, String, usize)> = Vec::new();
        let mut finished = None;

        run_remote_queue_blocking(
            &RemoteQueueRequest {
                server_id: "srv-var-test",
                host: "127.0.0.1",
                port: server.port,
                auth_token: None,
                server_display_name: "Desktop RTX",
                project_root: &client_dir,
                project_name: &handle.project.name,
                system: &handle.project.system,
                steps: &steps,
                target_output_folder_id: None,
            },
            &cancel,
            |ev| match ev {
                QueueRunEvent::ItemDone {
                    work_item_id,
                    output_path,
                    provenance_blobs,
                    ..
                } => returned.push((work_item_id, output_path, provenance_blobs.len())),
                QueueRunEvent::QueueFinished { completed, failed } => {
                    finished = Some((completed, failed));
                }
                _ => {}
            },
        );

        assert_eq!(finished, Some((3, 0)));
        assert_eq!(returned.len(), 3);
        for (_, rel, prov_count) in &returned {
            assert!(client_dir.join(rel).is_file());
            assert!(
                *prov_count >= 1,
                "returned variation should include preserved reference provenance blob"
            );
        }

        server.stop();
        let _ = fs::remove_dir_all(&client_dir);
    }

    #[test]
    fn bounded_line_and_llm_model_sanitization_reject_unsafe_inputs() {
        use std::io::Cursor;
        let mut line = String::new();
        let mut ok_reader = Cursor::new(b"GET /api/v1/info HTTP/1.1\r\n");
        assert!(server::read_bounded_line(&mut ok_reader, &mut line, 128).is_ok());
        assert!(line.starts_with("GET /api/v1/info"));

        let huge = vec![b'A'; 200];
        let mut bad_reader = Cursor::new(huge);
        assert!(server::read_bounded_line(&mut bad_reader, &mut line, 64).is_err());

        assert!(
            server::sanitize_untrusted_llm_model_fields(
                "unsloth/Qwen3-8B-GGUF",
                Some("Qwen3-8B-Q4_K_M.gguf"),
                Some("mmproj-F16.gguf"),
            )
            .is_ok()
        );
        assert!(server::sanitize_untrusted_llm_model_fields("/etc/passwd", None, None).is_err());
        assert!(server::sanitize_untrusted_llm_model_fields("--exec-flag", None, None).is_err());
        assert!(
            server::sanitize_untrusted_llm_model_fields("org/repo", Some("../secret.gguf"), None)
                .is_err()
        );
        assert!(
            server::sanitize_untrusted_llm_model_fields(
                "org/repo",
                None,
                Some("/abs/mmproj.gguf"),
            )
            .is_err()
        );
    }
}
