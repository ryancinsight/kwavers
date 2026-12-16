//! Separate accelerator qualification: no adapter skip counts as success.

#![cfg(feature = "gpu")]

use kwavers_gpu::backend::provider::GpuProviderBackend;
use kwavers_gpu::gpu::{GpuThermalAcousticConfig, GpuThermalAcousticSolver};
use leto::Array3;

const SHAPE: [usize; 3] = [11, 5, 10];
// Both the x+ and z+ neighbors cross a dispatch workgroup boundary.
const CENTER: [usize; 3] = [7, 1, 7];

fn fixture() -> GpuThermalAcousticConfig {
    GpuThermalAcousticConfig {
        nx: 11,
        ny: 5,
        nz: 10,
        dx: 1e-3,
        dy: 2e-3,
        dz: 4e-3,
        dt: 1e-7,
        c_ref: 1500.0,
        rho_ref: 1000.0,
        dc_dT: 0.0,
        drho_dT: 0.0,
        T_ref: 0.0,
        T_arterial: 0.0,
        alpha_thermal: 0.0,
        alpha_ac: 0.0,
        w_b: 0.0,
        Q_met: 0.0,
        ..Default::default()
    }
}

fn neighbor(axis: usize, offset: usize) -> [usize; 3] {
    let mut index = CENTER;
    index[axis] = index[axis] + offset - 1;
    index
}

fn assert_field(actual: &Array3<f32>, expected: &Array3<f64>, abs_tol: f64) {
    assert_eq!(actual.shape(), expected.shape());
    for (position, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (f64::from(a) - e).abs() <= abs_tol,
            "flat index {position}: got {a:e}, expected {e:e}"
        );
    }
}

#[test]
#[ignore = "requires a GPU device"]
fn localized_temperature_diffuses_along_public_axes() {
    let config = GpuThermalAcousticConfig {
        alpha_thermal: 0.01,
        ..fixture()
    };
    let solver = GpuThermalAcousticSolver::new(config.into()).expect("GPU required");
    let gpu = solver.provider().hephaestus_device();
    let zero = Array3::zeros(SHAPE);
    let mut initial = zero.clone();
    initial[CENTER] = 1.0;
    use aequitas::systems::si::quantities::ThermodynamicTemperature;
    let absolute = Array3::from_shape_vec(
        SHAPE,
        initial
            .as_slice()
            .unwrap()
            .iter()
            .map(|&c| ThermodynamicTemperature::from_base(273.15 + f64::from(c)))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    solver
        .buffers()
        .upload_fields(gpu.queue(), &zero, &zero, &zero, &zero, &absolute)
        .unwrap();
    let (_, _, uploaded) = pollster::block_on(
        solver
            .buffers()
            .download_fields_celsius(gpu.device(), gpu.queue()),
    )
    .unwrap();
    assert_eq!(uploaded.as_slice(), initial.as_slice());
    let (_, _, back) =
        pollster::block_on(solver.buffers().download_fields(gpu.device(), gpu.queue())).unwrap();
    assert_eq!(back.as_slice(), absolute.as_slice());

    solver.step().unwrap();
    let (p, ux, t) = pollster::block_on(
        solver
            .buffers()
            .download_fields_celsius(gpu.device(), gpu.queue()),
    )
    .unwrap();
    assert!(p.iter().chain(ux.iter()).all(|&value| value == 0.0));

    // Euler's single interior impulse diffuses only to its six face neighbors.
    let mut expected = Array3::zeros(SHAPE);
    expected[CENTER] = 1.0;
    let alpha_dt = f64::from(config.alpha_thermal) * f64::from(config.dt);
    for (axis, h) in [config.dx, config.dy, config.dz].into_iter().enumerate() {
        let increment = alpha_dt / f64::from(h).powi(2);
        expected[neighbor(axis, 0)] = increment;
        expected[neighbor(axis, 2)] = increment;
        expected[CENTER] -= 2.0 * increment;
    }
    assert_field(&t, &expected, 2e-7);
    let total: f64 = t.iter().copied().map(f64::from).sum();
    assert!((total - 1.0).abs() < 2e-7, "total: {total}");
}

#[test]
#[ignore = "requires a GPU device"]
fn pressure_and_velocity_share_public_axes() {
    let config = fixture();
    let solver = GpuThermalAcousticSolver::new(config.into()).expect("GPU required");
    let gpu = solver.provider().hephaestus_device();
    let zero = Array3::zeros(SHAPE);
    let peak = 1e6_f32;
    let mut initial = zero.clone();
    initial[CENTER] = peak;
    solver
        .buffers()
        .upload_fields_celsius(gpu.queue(), &initial, &zero, &zero, &zero, &zero)
        .unwrap();

    // Pressure initially has zero divergence; backward gradients produce
    // velocity impulses at the center and the positive neighbor on each axis.
    solver.step().unwrap();
    let (p1, ux, t1) = pollster::block_on(
        solver
            .buffers()
            .download_fields_celsius(gpu.device(), gpu.queue()),
    )
    .unwrap();
    assert_eq!(p1.as_slice(), initial.as_slice());
    assert!(t1.iter().all(|&value| value == 0.0));
    let mut ux_expected = Array3::zeros(SHAPE);
    let dt = f64::from(config.dt);
    let vx = dt * f64::from(peak) / (f64::from(config.rho_ref) * f64::from(config.dx));
    ux_expected[CENTER] = -vx;
    ux_expected[neighbor(0, 2)] = vx;
    assert_field(&ux, &ux_expected, 2e-8);

    // The next pressure step observes divergence from all three velocity
    // components, including Y and Z, which the public readback does not expose.
    solver.step().unwrap();
    let (p2, _, t2) = pollster::block_on(
        solver
            .buffers()
            .download_fields_celsius(gpu.device(), gpu.queue()),
    )
    .unwrap();
    assert!(t2.iter().all(|&value| value == 0.0));
    let mut p_expected = Array3::zeros(SHAPE);
    p_expected[CENTER] = f64::from(peak);
    for (axis, h) in [config.dx, config.dy, config.dz].into_iter().enumerate() {
        let increment = f64::from(peak) * (f64::from(config.c_ref) * dt / f64::from(h)).powi(2);
        p_expected[neighbor(axis, 0)] = increment;
        p_expected[neighbor(axis, 2)] = increment;
        p_expected[CENTER] -= 2.0 * increment;
    }
    assert_field(&p2, &p_expected, 0.125);
}
