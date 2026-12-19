//! Behavior tests for WorkerSupervisor through its public interface, using a
//! fake launcher and a paused tokio clock (no HTTP stack, no real sleeps).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use inference_gateway::backends::gguf::{WorkerHandle, WorkerLauncher, WorkerSupervisor};
use inference_gateway::backends::BackendType;
use inference_gateway::config::{LoadPolicy, ModelConfig};
use inference_gateway::inference::{Capability, InferenceError};

struct FakeLauncher {
    launches: AtomicUsize,
    terminations: Arc<AtomicUsize>,
    flags: Mutex<Vec<Arc<AtomicBool>>>,
    launch_delay: Option<Duration>,
}

impl FakeLauncher {
    fn new(launch_delay: Option<Duration>) -> Arc<Self> {
        Arc::new(Self {
            launches: AtomicUsize::new(0),
            terminations: Arc::new(AtomicUsize::new(0)),
            flags: Mutex::new(Vec::new()),
            launch_delay,
        })
    }
    fn launches(&self) -> usize {
        self.launches.load(Ordering::SeqCst)
    }
    fn terminations(&self) -> usize {
        self.terminations.load(Ordering::SeqCst)
    }
}

struct FakeHandle {
    terminations: Arc<AtomicUsize>,
    healthy: Arc<AtomicBool>,
}

#[async_trait]
impl WorkerHandle for FakeHandle {
    fn base_url(&self) -> &str {
        "http://fake"
    }
    fn terminate(&mut self) {
        self.terminations.fetch_add(1, Ordering::SeqCst);
    }
    async fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl WorkerLauncher for FakeLauncher {
    async fn launch(&self, _config: &ModelConfig) -> Result<Box<dyn WorkerHandle>, InferenceError> {
        self.launches.fetch_add(1, Ordering::SeqCst);
        if let Some(delay) = self.launch_delay {
            tokio::time::sleep(delay).await;
        }
        let healthy = Arc::new(AtomicBool::new(true));
        self.flags.lock().unwrap().push(healthy.clone());
        Ok(Box::new(FakeHandle {
            terminations: self.terminations.clone(),
            healthy,
        }))
    }
}

fn config(idle_ttl_secs: Option<u64>) -> ModelConfig {
    // Any existing path satisfies the model-file check.
    let path = std::env::current_exe().unwrap();
    serde_json::from_value(serde_json::json!({
        "id": "m",
        "name": "m",
        "backend": BackendType::Gguf,
        "path": path,
        "capabilities": [Capability::Chat],
        "load_policy": LoadPolicy::Lazy,
        "idle_ttl_secs": idle_ttl_secs,
    }))
    .unwrap()
}

#[tokio::test(start_paused = true)]
async fn concurrent_cold_starts_launch_once() {
    let launcher = FakeLauncher::new(Some(Duration::from_millis(50)));
    let sup = Arc::new(WorkerSupervisor::new(&config(None), launcher.clone()));

    let tasks: Vec<_> = (0..5)
        .map(|_| {
            let sup = sup.clone();
            tokio::spawn(async move { sup.acquire().await.map(|l| l.base_url().to_string()) })
        })
        .collect();
    for t in tasks {
        assert_eq!(t.await.unwrap().unwrap(), "http://fake");
    }
    assert_eq!(launcher.launches(), 1);
}

#[tokio::test(start_paused = true)]
async fn idle_worker_is_evicted_then_relaunched() {
    let launcher = FakeLauncher::new(None);
    let sup = WorkerSupervisor::new(&config(Some(1)), launcher.clone());

    drop(sup.acquire().await.unwrap());
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert_eq!(launcher.terminations(), 0, "not idle long enough");

    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(launcher.terminations(), 1);

    drop(sup.acquire().await.unwrap());
    assert_eq!(launcher.launches(), 2);
}

#[tokio::test(start_paused = true)]
async fn held_lease_blocks_eviction_and_release_restarts_the_clock() {
    let launcher = FakeLauncher::new(None);
    let sup = WorkerSupervisor::new(&config(Some(1)), launcher.clone());

    let lease = sup.acquire().await.unwrap();
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(launcher.terminations(), 0, "lease must pin the worker");

    drop(lease);
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert_eq!(launcher.terminations(), 0, "TTL counts from lease release");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(launcher.terminations(), 1);
}

#[tokio::test(start_paused = true)]
async fn lease_pins_worker_during_cold_start() {
    // Launch takes longer than the TTL; the worker must not be evicted
    // between launch finishing and the lease being handed out.
    let launcher = FakeLauncher::new(Some(Duration::from_secs(3)));
    let sup = WorkerSupervisor::new(&config(Some(1)), launcher.clone());

    let lease = sup.acquire().await.unwrap();
    assert_eq!(launcher.launches(), 1);
    assert_eq!(launcher.terminations(), 0);
    drop(lease);
}

#[tokio::test(start_paused = true)]
async fn unset_or_zero_ttl_never_evicts() {
    for ttl in [None, Some(0)] {
        let launcher = FakeLauncher::new(None);
        let sup = WorkerSupervisor::new(&config(ttl), launcher.clone());
        drop(sup.acquire().await.unwrap());
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!(launcher.terminations(), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn failed_liveness_probe_respawns() {
    let launcher = FakeLauncher::new(None);
    let sup = WorkerSupervisor::new(&config(None), launcher.clone());

    drop(sup.acquire().await.unwrap());
    launcher.flags.lock().unwrap()[0].store(false, Ordering::SeqCst);

    drop(sup.acquire().await.unwrap());
    assert_eq!(launcher.launches(), 2, "dead worker must be relaunched");
    drop(sup.acquire().await.unwrap());
    assert_eq!(launcher.launches(), 2, "healthy worker is reused");
}

#[tokio::test(start_paused = true)]
async fn report_failure_resets_only_its_own_generation() {
    let launcher = FakeLauncher::new(None);
    let sup = WorkerSupervisor::new(&config(None), launcher.clone());

    let old = sup.acquire().await.unwrap();
    old.report_failure().await;
    let new = sup.acquire().await.unwrap();
    assert_eq!(launcher.launches(), 2);

    // A stale lease reporting failure must not clobber the respawned worker.
    old.report_failure().await;
    drop(sup.acquire().await.unwrap());
    assert_eq!(launcher.launches(), 2);
    drop(new);
}

#[tokio::test(start_paused = true)]
async fn shutdown_terminates_and_stops_the_reaper() {
    let launcher = FakeLauncher::new(None);
    let sup = WorkerSupervisor::new(&config(Some(1)), launcher.clone());

    drop(sup.acquire().await.unwrap());
    sup.shutdown().await;
    assert_eq!(launcher.terminations(), 1);

    drop(sup.acquire().await.unwrap());
    assert_eq!(launcher.launches(), 2);
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(launcher.terminations(), 1, "reaper must stay stopped");
}

#[tokio::test(start_paused = true)]
async fn dropping_supervisor_stops_the_reaper() {
    let launcher = FakeLauncher::new(None);
    {
        let sup = WorkerSupervisor::new(&config(Some(1)), launcher.clone());
        drop(sup.acquire().await.unwrap());
    }
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(launcher.terminations(), 0);
}
