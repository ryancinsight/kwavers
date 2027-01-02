use super::*;
use leto::Array4 as LetoArray4;

#[test]
fn test_pipeline_creation() {
    let config = RealtimePipelineConfig {
        target_fps: 30.0,
        max_latency_ms: 33.0,
        buffer_size: 10,
        gpu_accelerated: false,
        adaptive_processing: true,
        streaming_mode: false,
    };

    let _pipeline = RealtimeImagingPipeline::new(config).unwrap();
}

#[test]
fn test_pipeline_start_stop() {
    let config = RealtimePipelineConfig {
        target_fps: 10.0,
        max_latency_ms: 100.0,
        buffer_size: 5,
        gpu_accelerated: false,
        adaptive_processing: false,
        streaming_mode: false,
    };

    let mut pipeline = RealtimeImagingPipeline::new(config).unwrap();

    pipeline.start().unwrap();
    assert_eq!(pipeline.state(), PipelineState::Running);

    pipeline.stop().unwrap();
    assert_eq!(pipeline.state(), PipelineState::Stopped);
}

#[test]
fn test_data_submission() {
    let config = RealtimePipelineConfig {
        target_fps: 10.0,
        max_latency_ms: 100.0,
        buffer_size: 5,
        gpu_accelerated: false,
        adaptive_processing: false,
        streaming_mode: false,
    };

    let mut pipeline = RealtimeImagingPipeline::new(config).unwrap();
    pipeline.start().unwrap();

    let rf_data = LetoArray4::from_elem([4, 32, 1024, 1], 1.0);
    pipeline.submit_rf_data(rf_data).unwrap();

    pipeline.stop().unwrap();
}

#[test]
fn test_frame_processing() {
    let config = RealtimePipelineConfig {
        target_fps: 10.0,
        max_latency_ms: 100.0,
        buffer_size: 5,
        gpu_accelerated: false,
        adaptive_processing: false,
        streaming_mode: false,
    };

    let mut pipeline = RealtimeImagingPipeline::new(config).unwrap();
    pipeline.start().unwrap();

    let rf_data = LetoArray4::from_elem([2, 16, 512, 1], 1.0);
    pipeline.submit_rf_data(rf_data).unwrap();
    pipeline.process_pipeline().unwrap();

    let processed = pipeline.get_processed_frame();

    let frame = processed.unwrap();
    assert_eq!(frame.shape(), [16, 512, 1]);
    assert!(frame.iter().all(|&value| (0.0..=1.0).contains(&value)));

    pipeline.stop().unwrap();
}

#[test]
fn test_streaming_data_source() {
    let stream_cfg = StreamingConfig {
        frame_rate: 50.0,
        frame_size: (2, 8, 128, 1),
        noise_level: 0.05,
        signal_amplitude: 1.0,
        source_id: "test".to_string(),
        sample_rate: 40_000_000.0,
    };

    let mut data_source = StreamingDataSource::new(stream_cfg);

    let mut pipeline = RealtimeImagingPipeline::new(RealtimePipelineConfig {
        target_fps: 60.0,
        max_latency_ms: 50.0,
        buffer_size: 8,
        gpu_accelerated: false,
        adaptive_processing: false,
        streaming_mode: true,
    })
    .unwrap();

    pipeline.start().unwrap();
    let pipeline_arc = std::sync::Arc::new(std::sync::Mutex::new(pipeline));
    data_source
        .start_streaming(std::sync::Arc::clone(&pipeline_arc))
        .unwrap();

    std::thread::sleep(std::time::Duration::from_millis(100));

    data_source.stop_streaming().unwrap();
    let mut pipeline_lock = pipeline_arc.lock().unwrap_or_else(|e| e.into_inner());
    let (input_util, _output_util) = pipeline_lock.buffer_utilization();
    assert!(input_util > 0.0);

    pipeline_lock.stop().unwrap();
}

fn make_streaming_test_pipeline(
    buffer_size: usize,
    started: bool,
) -> Arc<Mutex<RealtimeImagingPipeline>> {
    let mut pipeline = RealtimeImagingPipeline::new(RealtimePipelineConfig {
        target_fps: 60.0,
        max_latency_ms: 50.0,
        buffer_size,
        gpu_accelerated: false,
        adaptive_processing: false,
        streaming_mode: true,
    })
    .unwrap();
    if started {
        pipeline.start().unwrap();
    }
    Arc::new(Mutex::new(pipeline))
}

fn make_streaming_config(frame_rate: f64) -> StreamingConfig {
    StreamingConfig {
        frame_rate,
        frame_size: (1, 2, 16, 1),
        noise_level: 0.01,
        signal_amplitude: 1.0,
        source_id: "test-stream".to_string(),
        sample_rate: 40_000_000.0,
    }
}

fn wait_for_queued_frame(pipeline: &Arc<Mutex<RealtimeImagingPipeline>>) -> f64 {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let (input_util, _) = pipeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .buffer_utilization();
        if input_util > 0.0 {
            return input_util;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for streamed frame"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn test_streaming_rejects_invalid_frame_rates() {
    let pipeline = make_streaming_test_pipeline(4, true);
    let invalid_rates = [
        0.0,
        -0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE * 0.5,
        1e-300,
    ];

    for rate in invalid_rates {
        let mut source = StreamingDataSource::new(make_streaming_config(rate));
        let err = source
            .start_streaming(Arc::clone(&pipeline))
            .expect_err(&format!("expected error for frame_rate={rate}"));
        assert!(
            matches!(err, kwavers_core::error::KwaversError::InvalidInput(_)),
            "unexpected error variant for frame_rate={rate}: {err:?}"
        );
        assert!(source.generation_thread.is_none());
        assert_eq!(Arc::strong_count(&pipeline), 1);
    }
}

#[test]
fn test_streaming_double_start_replaces_prior_thread() {
    let pipeline = make_streaming_test_pipeline(8, true);
    let mut source = StreamingDataSource::new(make_streaming_config(100.0));

    source.start_streaming(Arc::clone(&pipeline)).unwrap();
    assert_eq!(Arc::strong_count(&pipeline), 2);
    assert!(wait_for_queued_frame(&pipeline) > 0.0);

    // Starting again must join the first thread before spawning the replacement.
    source.start_streaming(Arc::clone(&pipeline)).unwrap();
    assert_eq!(Arc::strong_count(&pipeline), 2);

    source.stop_streaming().unwrap();
    assert_eq!(Arc::strong_count(&pipeline), 1);
}

#[test]
fn test_streaming_stop_then_restart_resumes_generation() {
    let pipeline = make_streaming_test_pipeline(8, true);
    let mut source = StreamingDataSource::new(make_streaming_config(100.0));

    source.start_streaming(Arc::clone(&pipeline)).unwrap();
    assert!(wait_for_queued_frame(&pipeline) > 0.0);
    source.stop_streaming().unwrap();
    assert_eq!(Arc::strong_count(&pipeline), 1);

    // Drain queued frames so the second run must produce new frames.
    {
        let mut locked = pipeline.lock().unwrap_or_else(|e| e.into_inner());
        locked.stop().unwrap();
        locked.start().unwrap();
        assert_eq!(locked.buffer_utilization().0, 0.0);
    }

    source.start_streaming(Arc::clone(&pipeline)).unwrap();
    assert!(wait_for_queued_frame(&pipeline) > 0.0);
    source.stop_streaming().unwrap();
    assert_eq!(Arc::strong_count(&pipeline), 1);
}

#[test]
fn test_streaming_drop_stops_and_joins_worker_thread() {
    let pipeline = make_streaming_test_pipeline(8, true);
    {
        let mut source = StreamingDataSource::new(make_streaming_config(100.0));
        source.start_streaming(Arc::clone(&pipeline)).unwrap();
        assert!(wait_for_queued_frame(&pipeline) > 0.0);
        assert_eq!(Arc::strong_count(&pipeline), 2);
    }
    // Worker thread held the only cloned Arc; strong_count == 1 proves Drop joined it.
    assert_eq!(Arc::strong_count(&pipeline), 1);
}

#[test]
fn test_streaming_handles_stopped_pipeline_submit_errors_cleanly() {
    let pipeline = make_streaming_test_pipeline(4, false);
    let mut source = StreamingDataSource::new(make_streaming_config(100.0));

    source.start_streaming(Arc::clone(&pipeline)).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(30));
    source.stop_streaming().unwrap();
    assert_eq!(Arc::strong_count(&pipeline), 1);
}
