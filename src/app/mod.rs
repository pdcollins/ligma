//! Application state, background task orchestration, event reducer, and headless UI tests.

mod events;
mod execution;
mod hf;
mod networking;
mod preview;
mod state;
#[cfg(test)]
mod tests;
mod workspace;

pub(crate) use state::*;
