// domain/sensor/recorder/mod.rs

pub mod complex;
pub mod config;
pub mod events;
pub mod fields;
pub mod pressure_statistics;
pub mod simple;
pub mod statistics;
pub mod storage;
pub mod traits;
pub mod velocity_statistics;

pub use complex::Recorder;
pub use config::{
    RecorderChannel, RecorderConfig, RecordingChannels, RecordingMode, RecordingState,
};
pub use fields::{SensorRecordField, SensorRecordSpec};
pub use pressure_statistics::{PressureFieldStatistics, SampledStatistics};
pub use simple::SensorRecorder;
pub use statistics::RecorderStatistics;
pub use traits::RecorderTrait;
pub use velocity_statistics::{
    interpolate_staggered_to_collocated, interpolate_staggered_to_collocated_linear,
    interpolate_staggered_to_collocated_spectral, PartialSampledVelocityStats,
    SampledVelocityStats, VelocityComponentStats,
};
