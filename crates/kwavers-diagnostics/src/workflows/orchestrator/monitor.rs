//! Performance monitoring for clinical workflows.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Performance monitoring for clinical workflows.
#[derive(Debug)]
pub struct WorkflowPerformanceMonitor {
    pub(super) start_time: Instant,
    pub(super) stage_times: HashMap<String, Duration>,
}

impl WorkflowPerformanceMonitor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            start_time: Instant::now(),
            stage_times: HashMap::new(),
        }
    }

    pub fn start_monitoring(&mut self) {
        self.start_time = Instant::now();
        self.stage_times.clear();
    }

    pub fn record_stage(&mut self, stage: &str, duration: Duration) {
        self.stage_times.insert(stage.to_owned(), duration);
    }

    #[must_use]
    pub fn get_stage_times(&self) -> HashMap<String, Duration> {
        self.stage_times.clone()
    }

    #[must_use]
    pub fn get_total_time(&self) -> Duration {
        self.start_time.elapsed()
    }

    /// No device counter is attached. Zero would imply a measurement.
    #[must_use]
    pub fn get_gpu_utilization(&self) -> Option<f64> {
        None
    }

    /// No scoped memory sampler is attached.
    #[must_use]
    pub fn get_memory_usage(&self) -> Option<f64> {
        None
    }
}

impl Default for WorkflowPerformanceMonitor {
    fn default() -> Self {
        Self::new()
    }
}

#[test]
fn stages_are_independent_and_restart_clears_the_run() {
    let mut m = WorkflowPerformanceMonitor::new();
    m.record_stage("first", Duration::from_millis(7));
    m.record_stage("second", Duration::from_millis(3));
    assert_eq!(m.get_stage_times()["second"], Duration::from_millis(3));
    assert_eq!(m.get_gpu_utilization(), None);
    assert_eq!(m.get_memory_usage(), None);
    m.start_monitoring();
    assert!(m.get_stage_times().is_empty());
    assert_eq!(m.get_memory_usage(), None);
}
