use criterion::{criterion_group, criterion_main, Criterion};
use kwavers_solver::inverse::reconstruction::photoacoustic::{
    IterativeAlgorithm, PhotoacousticAlgorithm, PhotoacousticReconstructor,
    ReconstructionPhotoacousticConfig,
};
use leto::Array2;

fn osem_reconstruction_benchmark(c: &mut Criterion) {
    // The time-of-flight system is dense (rows = samples × sensors):
    // 6400 × 512 keeps it at ~26 MB.
    let grid_size = [16, 16, 2]; // 512 voxels
    let n_sensors = 64;

    // Time-major record `[n_time, n_sensors]`, as `iterative_reconstruction` takes.
    let sensor_data = Array2::zeros((100, n_sensors)); // 100 samples
    let sensor_positions: Vec<[f64; 3]> = (0..n_sensors)
        .map(|i| [i as f64 * 0.001, 0.0, 0.0])
        .collect();

    // Create OSEM config
    let config = ReconstructionPhotoacousticConfig {
        algorithm: PhotoacousticAlgorithm::Iterative {
            algorithm: IterativeAlgorithm::OSEM { subsets: 4 },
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

    // Time the reconstruction, not an input-validation error path.
    reconstructor
        .iterative_reconstruction(sensor_data.view(), &sensor_positions, grid_size)
        .expect("OSEM bench record matches the sensors");

    c.bench_function("osem_reconstruction", |b| {
        b.iter(|| {
            reconstructor.iterative_reconstruction(sensor_data.view(), &sensor_positions, grid_size)
        })
    });
}

criterion_group!(benches, osem_reconstruction_benchmark);
criterion_main!(benches);
