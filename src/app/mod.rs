//! Application state, background task orchestration, event reducer, and headless UI tests.

mod events;
mod execution;
mod hf;
mod networking;
mod preview;
mod queue_events;
mod state;
#[cfg(test)]
mod tests;
mod workspace;

#[cfg(test)]
pub(crate) use networking::{RemoteMonitorConfig, run_remote_server_monitor_loop};
pub(crate) use state::*;
pub(crate) use workspace::OutputCatalogMap;
