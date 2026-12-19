//! Owns the full lifecycle of one sidecar worker: cold start (coalesced),
//! liveness probing, stale-handle reset, idle eviction and shutdown.
//!
//! Callers borrow a [`WorkerLease`]. While a lease is alive the worker is never
//! evicted. The lock ordering between the worker slot and the activity counter
//! is internal to this module.

use std::sync::{Arc, Weak};
use std::time::Duration;

use parking_lot::Mutex;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::info;

use crate::config::ModelConfig;
use crate::inference::InferenceError;

use super::worker::{WorkerHandle, WorkerLauncher};

const IDLE_REAPER_INTERVAL: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathRequirement {
    AnyExisting,
    Directory,
}

/// The live worker plus a generation tag used to reset a stale handle without
/// clobbering a concurrent respawn.
struct WorkerSlot {
    handle: Box<dyn WorkerHandle>,
    generation: u64,
}

struct WorkerState {
    slot: Option<WorkerSlot>,
    next_generation: u64,
}

struct Activity {
    in_flight: usize,
    last_used: Instant,
}

struct Inner {
    config: ModelConfig,
    launcher: Arc<dyn WorkerLauncher>,
    path_requirement: PathRequirement,
    /// Async so cold starts coalesce: concurrent callers queue here while the
    /// first one launches. Idle eviction also takes it, which makes
    /// "check idle, then terminate" atomic against `acquire`'s relaunch path.
    worker: tokio::sync::Mutex<WorkerState>,
    activity: Mutex<Activity>,
}

pub struct WorkerSupervisor {
    inner: Arc<Inner>,
    reaper: Mutex<Option<JoinHandle<()>>>,
}

/// Proof that a worker is available. Dropping it releases the worker for idle
/// eviction and refreshes `last_used`.
pub struct WorkerLease {
    inner: Arc<Inner>,
    base_url: String,
    generation: u64,
}

impl WorkerSupervisor {
    /// Starts the idle reaper when `idle_ttl_secs` is set and non-zero and a
    /// tokio runtime is available. Defaults to [`PathRequirement::AnyExisting`].
    pub fn new(config: &ModelConfig, launcher: Arc<dyn WorkerLauncher>) -> Self {
        Self::new_with_path_requirement(config, launcher, PathRequirement::AnyExisting)
    }

    pub fn new_with_path_requirement(
        config: &ModelConfig,
        launcher: Arc<dyn WorkerLauncher>,
        path_requirement: PathRequirement,
    ) -> Self {
        let inner = Arc::new(Inner {
            config: config.clone(),
            launcher,
            path_requirement,
            worker: tokio::sync::Mutex::new(WorkerState {
                slot: None,
                next_generation: 0,
            }),
            activity: Mutex::new(Activity {
                in_flight: 0,
                last_used: Instant::now(),
            }),
        });

        let ttl_secs = config.idle_ttl_secs.unwrap_or(0);
        let reaper = if ttl_secs > 0 {
            tokio::runtime::Handle::try_current().ok().map(|runtime| {
                runtime.spawn(reaper_loop(
                    Arc::downgrade(&inner),
                    Duration::from_secs(ttl_secs),
                ))
            })
        } else {
            None
        };

        Self {
            inner,
            reaper: Mutex::new(reaper),
        }
    }

    /// Borrows a running worker, launching or relaunching it if needed.
    /// The in-flight count is taken before the launch, so a worker cannot be
    /// evicted while a caller is cold-starting or queued behind it.
    pub async fn acquire(&self) -> Result<WorkerLease, InferenceError> {
        // The lease owns the count from here on; an early return releases it.
        let mut lease = WorkerLease {
            inner: Arc::clone(&self.inner),
            base_url: String::new(),
            generation: 0,
        };
        self.inner.activity.lock().in_flight += 1;

        let (base_url, generation) = self.inner.ensure_worker().await?;
        lease.base_url = base_url;
        lease.generation = generation;
        Ok(lease)
    }

    /// Launches the worker if it is not running. Counts as use.
    pub async fn warmup(&self) -> Result<(), InferenceError> {
        self.acquire().await.map(drop)
    }

    /// Stops the worker and the idle reaper. A later `acquire` relaunches the
    /// worker but it is no longer subject to idle eviction.
    pub async fn shutdown(&self) {
        if let Some(task) = self.reaper.lock().take() {
            task.abort();
        }
        let mut state = self.inner.worker.lock().await;
        if let Some(mut slot) = state.slot.take() {
            slot.handle.terminate();
        }
    }
}

impl Drop for WorkerSupervisor {
    fn drop(&mut self) {
        if let Some(task) = self.reaper.lock().take() {
            task.abort();
        }
    }
}

impl Inner {
    /// Coalesces concurrent cold starts on the worker mutex and drops a handle
    /// that no longer answers its liveness probe before relaunching.
    async fn ensure_worker(&self) -> Result<(String, u64), InferenceError> {
        let mut state = self.worker.lock().await;

        if let Some(slot) = state.slot.as_ref() {
            if slot.handle.is_healthy().await {
                return Ok((slot.handle.base_url().to_string(), slot.generation));
            }

            info!(
                "Worker for model {} failed its liveness probe, respawning",
                self.config.id
            );
            state.slot = None;
        }

        if !self.config.path.exists() {
            return Err(InferenceError::BackendError(format!(
                "Model file not found: {:?}",
                self.config.path
            )));
        }

        if self.path_requirement == PathRequirement::Directory && !self.config.path.is_dir() {
            return Err(InferenceError::BackendError(format!(
                "Model path must be a directory: {:?}",
                self.config.path
            )));
        }

        info!(
            "Launching {} worker for model: {}",
            self.config.backend, self.config.id
        );
        let handle = self.launcher.launch(&self.config).await?;
        let base_url = handle.base_url().to_string();
        let generation = state.next_generation;
        state.next_generation += 1;
        state.slot = Some(WorkerSlot { handle, generation });
        Ok((base_url, generation))
    }

    /// Terminates the worker if nobody holds a lease and it has been idle for
    /// `ttl`. The check happens under the worker mutex: a lease taken after the
    /// check blocks in `ensure_worker` until this returns, then relaunches.
    async fn reap_if_idle(&self, ttl: Duration) {
        let mut state = self.worker.lock().await;
        if state.slot.is_none() {
            return;
        }
        {
            let activity = self.activity.lock();
            if activity.in_flight > 0 || activity.last_used.elapsed() < ttl {
                return;
            }
        }
        if let Some(mut slot) = state.slot.take() {
            slot.handle.terminate();
            info!("Stopped idle backend for model {}", self.config.id);
        }
    }
}

async fn reaper_loop(inner: Weak<Inner>, ttl: Duration) {
    loop {
        tokio::time::sleep(IDLE_REAPER_INTERVAL).await;
        let Some(inner) = inner.upgrade() else {
            break;
        };
        inner.reap_if_idle(ttl).await;
    }
}

impl WorkerLease {
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Reports that the worker looked dead (transport failure). Clears the slot
    /// only if it is still this lease's generation, so a worker that a
    /// concurrent request already respawned is left alone.
    pub async fn report_failure(&self) {
        let mut state = self.inner.worker.lock().await;
        if state.slot.as_ref().map(|slot| slot.generation) == Some(self.generation) {
            state.slot = None;
        }
    }
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        let mut activity = self.inner.activity.lock();
        activity.in_flight = activity.in_flight.saturating_sub(1);
        activity.last_used = Instant::now();
    }
}
