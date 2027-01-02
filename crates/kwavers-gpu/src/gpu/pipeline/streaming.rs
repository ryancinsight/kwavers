use kwavers_core::error::{KwaversError, KwaversResult, SystemError};
use leto::Array4 as LetoArray4;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};
use rand::Rng;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{RealtimeImagingPipeline, StreamingConfig, StreamingDataSource};

impl StreamingDataSource {
    /// New.
    pub fn new(config: StreamingConfig) -> Self {
        Self {
            config,
            generation_thread: None,
            stop_signal: Arc::new(AtomicBool::new(false)),
        }
    }
    /// Start streaming.
    ///
    /// Stops and joins any previously running generation thread before spawning
    /// a new one, and resets the stop flag so streaming can be restarted cleanly.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if `config.frame_rate` is not
    ///   finite and positive, or produces a frame interval that cannot be
    ///   represented as a [`Duration`].
    /// - Propagates any error returned when stopping an existing thread.
    pub fn start_streaming(
        &mut self,
        pipeline: Arc<Mutex<RealtimeImagingPipeline>>,
    ) -> KwaversResult<()> {
        let frame_interval = frame_interval_from_rate(self.config.frame_rate)?;
        self.stop_streaming()?;
        self.stop_signal.store(false, Ordering::Release);

        let config = self.config.clone();
        let stop_signal = Arc::clone(&self.stop_signal);

        let handle = std::thread::spawn(move || loop {
            let start_time = Instant::now();

            if stop_signal.load(Ordering::Acquire) {
                break;
            }

            let rf_data = Self::generate_rf_frame(&config);

            {
                let mut pipeline_lock = pipeline.lock().unwrap_or_else(|e| e.into_inner());
                if let Err(err) = pipeline_lock.submit_rf_data(rf_data) {
                    log::warn!(
                        "StreamingDataSource '{}' failed to submit RF frame: {err}",
                        config.source_id
                    );
                }
            }

            let elapsed = start_time.elapsed();
            if elapsed < frame_interval {
                sleep_until_stopped(&stop_signal, frame_interval.saturating_sub(elapsed));
            }
        });

        self.generation_thread = Some(handle);
        Ok(())
    }
    /// Stop streaming.
    /// # Errors
    /// - Returns `KwaversError::System` if the generation thread panicked.
    pub fn stop_streaming(&mut self) -> KwaversResult<()> {
        self.stop_signal.store(true, Ordering::Release);

        if let Some(handle) = self.generation_thread.take() {
            handle.join().map_err(|_| {
                KwaversError::System(SystemError::InvalidOperation {
                    operation: "stop_streaming".to_string(),
                    reason: "Streaming generation thread panicked".to_string(),
                })
            })?;
        }

        Ok(())
    }

    fn generate_rf_frame(config: &StreamingConfig) -> LetoArray4<f32> {
        let (n_tx, n_rx, n_samples, n_frames) = config.frame_size;
        let mut rf_data = LetoArray4::zeros([n_tx, n_rx, n_samples, n_frames]);
        let rx_frame_len = n_samples * n_frames;

        // `rf_data` is freshly allocated above via `LetoArray4::zeros`, which is
        // always C-contiguous, so this is never the non-contiguous fallback path.
        if let Some(values) = rf_data.as_slice_mut() {
            for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
                values,
                rx_frame_len,
                |tx_rx, rx_slice| {
                    let tx = tx_rx / n_rx;
                    let rx = tx_rx % n_rx;
                    fill_rf_rx_slice(config, tx, rx, n_samples, n_frames, rx_slice);
                },
            );
        }

        rf_data
    }
}

fn fill_rf_rx_slice(
    config: &StreamingConfig,
    tx: usize,
    rx: usize,
    n_samples: usize,
    n_frames: usize,
    rx_slice: &mut [f32],
) {
    let mut rng = rand::thread_rng();
    let delay = (tx + rx) as f64 * 1e-7;

    for sample in 0..n_samples {
        let time = sample as f64 * 1e-8;

        let signal = config.signal_amplitude
            * (-0.5 * ((time - delay) * 5e7).powi(2)).exp()
            * ((time - delay) * 3e7).cos();

        for frame in 0..n_frames {
            let noise = config.noise_level * rng.gen::<f64>();
            rx_slice[sample * n_frames + frame] = (signal + noise) as f32;
        }
    }
}

impl Drop for StreamingDataSource {
    fn drop(&mut self) {
        if let Err(err) = self.stop_streaming() {
            log::warn!(
                "StreamingDataSource '{}' encountered an error while stopping on drop: {err}",
                self.config.source_id
            );
        }
    }
}

fn frame_interval_from_rate(frame_rate: f64) -> KwaversResult<Duration> {
    if !frame_rate.is_finite() || frame_rate <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Streaming frame_rate must be finite and positive, got {frame_rate}"
        )));
    }
    let interval_secs = 1.0 / frame_rate;
    if !interval_secs.is_finite() {
        return Err(KwaversError::InvalidInput(format!(
            "Streaming frame_rate {frame_rate} produces a non-finite frame interval"
        )));
    }
    Duration::try_from_secs_f64(interval_secs).map_err(|err| {
        KwaversError::InvalidInput(format!(
            "Streaming frame_rate {frame_rate} produces an invalid frame interval ({interval_secs} s): {err}"
        ))
    })
}

fn sleep_until_stopped(stop_signal: &AtomicBool, total: Duration) {
    const MAX_SLEEP_SLICE: Duration = Duration::from_millis(10);
    let start = Instant::now();
    loop {
        if stop_signal.load(Ordering::Acquire) {
            return;
        }
        let elapsed = start.elapsed();
        if elapsed >= total {
            return;
        }
        std::thread::sleep(total.saturating_sub(elapsed).min(MAX_SLEEP_SLICE));
    }
}
