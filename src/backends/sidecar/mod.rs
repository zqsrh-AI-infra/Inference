pub mod openai_backend;
pub mod supervisor;
pub mod worker;

pub use openai_backend::{OpenAiSidecarBackend, SidecarBackendOptions};
pub use supervisor::{PathRequirement, WorkerLease, WorkerSupervisor};
pub use worker::{ProcessWorkerHandle, SidecarCommandSpec, SidecarProcessLauncher, WorkerHandle, WorkerLauncher};
