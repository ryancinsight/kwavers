use criterion::{criterion_group, criterion_main, Criterion};
use kwavers_grid::Grid;
use kwavers_solver::inverse::reconstruction::photoacoustic::{
    IterativeAlgorithm, PhotoacousticAlgorithm, PhotoacousticReconstructor,
    ReconstructionPhotoacousticConfig,
};
use kwavers_solver::reconstruction::{ReconstructionConfig, Reconstructor};
use leto::Array2;

fn art_reconstruction_benchmark(c: &mut Criterion) {
    // The time-of-flight system is dense (rows = samples × sensors):
    // 6400 × 512 keeps it at ~26 MB instead of ~1.7 GB for 32³ voxels.
    let grid_size = [16, 16, 2]; // 512 voxels
    let n_sensors = 64;

    // Sensor-major record `[n_sensors, n_time]`, as the `Reconstructor` trait takes.
    let sensor_data = Array2::zeros((n_sensors, 100)); // 100 samples
    let sensor_positions: Vec<[f64; 3]> = (0..n_sensors)
        .map(|i| [i as f64 * 0.001, 0.0, 0.0])
        .collect();

    // Create ART config
    let config = ReconstructionPhotoacousticConfig {
        algorithm: PhotoacousticAlgorithm::Iterative {
            algorithm: IterativeAlgorithm::ART,
            iterations: 5,
            relaxation_factor: 1.0,
        },
        sensor_positions: sensor_positions.clone(),
        grid_size,
        grid_spacing: [1e-3, 1e-3, 1e-3],
        sound_speed: 1500.0,
        sampling_frequency: 10e6,
        envelope_detection: false,
        bandpass_filter: None,
        regularization_parameter: 0.0,
    };

    let reconstructor = PhotoacousticReconstructor::new(config);
    let grid = Grid::new(grid_size[0], grid_size[1], grid_size[2], 1e-3, 1e-3, 1e-3)
        .expect("bench grid is valid");
    let recon_config = ReconstructionConfig::default();

    // Time the reconstruction, not an input-validation error path.
    reconstructor
        .reconstruct(&sensor_data, &sensor_positions, &grid, &recon_config)
        .expect("ART bench record matches the sensors");

    c.bench_function("art_reconstruction", |b| {
        b.iter(|| reconstructor.reconstruct(&sensor_data, &sensor_positions, &grid, &recon_config))
    });
}

criterion_group!(benches, art_reconstruction_benchmark);
criterion_main!(benches);
