//! GPU PSTD versus CPU PSTD differential tests: finite pressure bursts.
//!
//! Each case injects one identical finite pressure burst into both providers
//! and compares the same per-step sensor trace. The CPU path is an
//! independent f64 PSTD execution; the GPU path uses the public
//! provider-owned API. The shared harness lives in `parity/harness.rs`; the
//! x-velocity burst case lives in `pstd_velocity_parity.rs`.

#![cfg(feature = "gpu")]

#[path = "parity/harness.rs"]
mod harness;

use harness::{
    max_abs, max_abs_field, max_field_rel_err, max_rel_err, run_cpu_gpu_traces, run_cpu_pstd,
    PowerLaw, LOSSLESS,
};
use kwavers_gpu::pstd_gpu::{
    run_gpu_pstd, run_gpu_pstd_with_outputs, GpuPstdRunConfig, PstdOutputRequest,
};
use kwavers_grid::Grid;
use kwavers_medium::{heterogeneous::HeterogeneousMedium, HomogeneousMedium};
use kwavers_solver::forward::pstd::config::PowerLawDispersion;
use kwavers_source::{GridSource, SourceMode};
use leto::{Array2, Array3};

/// Construct the shared finite pressure burst used by both PSTD providers.
fn point_pressure_burst(n: usize, nt: usize, source: [usize; 3]) -> GridSource {
    point_pressure_burst_shape([n, n, n], nt, source)
}

fn point_pressure_burst_shape(shape: [usize; 3], nt: usize, source: [usize; 3]) -> GridSource {
    let mut p_mask = Array3::<f64>::zeros(shape);
    p_mask[[source[0], source[1], source[2]]] = 1.0;
    let mut p_signal = Array2::<f64>::zeros((1, nt));
    p_signal[[0, 1]] = 1.0;
    GridSource {
        p_mask: Some(p_mask),
        p_signal: Some(p_signal),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    }
}

/// A non-power-of-two Cartesian grid exercises Hephaestus Bluestein plans
/// through the complete PSTD time step and agrees with the independent f64
/// Apollo/Leto CPU path.
///
/// The largest Bluestein convolution here has length 16. Bounding each
/// forward/inverse axis pair by 2,000 single-precision roundings gives
/// `gamma_2000 < 1.2e-4`; the `1e-3` relative threshold leaves margin for
/// single-precision local field updates without absorbing a structural error.
#[test]
#[ignore = "requires a GPU device; run on the scheduled self-hosted GPU parity job"]
fn pstd_cpu_gpu_parity_bluestein_shape() {
    let shape = [7, 4, 3];
    let nt = 3;
    let dx = 1.0e-3;
    let c0 = 1_500.0;
    let rho0 = 1_000.0;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).expect("valid grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let source = [3, 2, 1];
    let grid_source = point_pressure_burst_shape(shape, nt, source);
    let mut sensor_mask = Array3::from_elem(shape, false);
    sensor_mask[[source[0], source[1], source[2]]] = true;

    let gpu = run_gpu_pstd_with_outputs(
        &grid,
        &medium,
        &grid_source,
        &sensor_mask,
        GpuPstdRunConfig {
            time_steps: nt,
            dt,
            nonlinear: false,
            alpha_coeff_db: 0.0,
            alpha_power: 1.0,
            power_law_dispersion: PowerLawDispersion::Causal,
            cpml: None,
            pml_inside: false,
        },
        PstdOutputRequest::with_final_fields(),
    )
    .expect("Hephaestus executes a non-power-of-two PSTD grid");
    let gpu_fields = gpu
        .final_fields
        .expect("field comparison requests final GPU state");
    let cpu = run_cpu_pstd(&grid, &medium, &grid_source, source, nt, dt, LOSSLESS);

    let pressure_error = max_field_rel_err(&cpu.pressure, &gpu_fields.pressure);
    let trace_error = max_rel_err(
        &cpu.trace,
        &gpu.sensor_data
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>(),
    );
    assert!(
        pressure_error < 1e-3 && trace_error < 1e-3,
        "Bluestein-shape GPU/CPU mismatch: field={pressure_error:.2e}, trace={trace_error:.2e}"
    );
}

/// Delegated (medium-supplied) absorption validates the configured exponent
/// only where a voxel falls back to it: a medium whose absorbing voxels all
/// use their own exponent leaves an unused configured `y = 1` alone, so GPU
/// dispatch accepts it and the solve runs (KW-PSTD-UNIT-EXPONENT-BACKENDS).
#[test]
#[ignore = "requires a GPU device; run on the scheduled self-hosted GPU parity job"]
fn delegated_absorption_accepts_an_unused_configured_unit_exponent() {
    let shape = [8, 8, 8];
    let nt = 4;
    let dx = 1.0e-3;
    let c0 = 1_500.0;
    let rho0 = 1_000.0;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).expect("valid grid");
    let mut medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    medium
        .set_acoustic_properties(0.5, 1.5, 0.0)
        .expect("absorbing medium");
    let source = [4, 4, 4];
    let grid_source = point_pressure_burst_shape(shape, nt, source);
    let mut sensor_mask = Array3::from_elem(shape, false);
    sensor_mask[[source[0], source[1], source[2]]] = true;

    let trace = run_gpu_pstd(
        &grid,
        &medium,
        &grid_source,
        &sensor_mask,
        GpuPstdRunConfig {
            time_steps: nt,
            dt,
            nonlinear: false,
            alpha_coeff_db: 0.0,
            alpha_power: 1.0,
            power_law_dispersion: PowerLawDispersion::Causal,
            cpml: None,
            pml_inside: false,
        },
    )
    .expect("dispatch accepts an unused configured y = 1");
    let trace: Vec<f64> = trace.iter().copied().collect();
    assert_eq!(trace.len(), nt);
    assert!(trace.iter().all(|value| value.is_finite()));
}

/// ...while a voxel that falls back to the configured exponent validates it:
/// an absorbing medium whose exponents are all unset delegates every voxel to
/// the configured `y = 1`, so dispatch rejects it before device acquisition
/// and the case runs without a device.
#[test]
fn delegated_absorption_rejects_a_fallback_unit_exponent() {
    let shape = [8, 8, 8];
    let nt = 4;
    let dx = 1.0e-3;
    let c0 = 1_500.0;
    let rho0 = 1_000.0;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).expect("valid grid");
    let mut medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    medium
        .set_acoustic_properties(0.5, 0.0, 0.0)
        .expect("absorbing medium with an unset exponent");
    let source = [4, 4, 4];
    let grid_source = point_pressure_burst_shape(shape, nt, source);
    let mut sensor_mask = Array3::from_elem(shape, false);
    sensor_mask[[source[0], source[1], source[2]]] = true;

    let error = run_gpu_pstd(
        &grid,
        &medium,
        &grid_source,
        &sensor_mask,
        GpuPstdRunConfig {
            time_steps: nt,
            dt,
            nonlinear: false,
            alpha_coeff_db: 0.0,
            alpha_power: 1.0,
            power_law_dispersion: PowerLawDispersion::Causal,
            cpml: None,
            pml_inside: false,
        },
    )
    .expect_err("dispatch rejects the fallback y = 1");
    assert!(
        error.to_string().contains("must not equal 1.0"),
        "unexpected dispatch error: {error}"
    );
}

/// The complete filtered source field agrees before its first propagation
/// update.  This verifies the full three-axis complex FFT and cosine source
/// correction rather than only the source-cell value.
#[test]
#[ignore = "requires a GPU device; kept out of headless CI and run on the scheduled self-hosted CUDA job (gpu-parity.yml) via `--run-ignored ignored-only`. Re-enable trigger: a GPU runner is wired into CI"]
fn pstd_cpu_gpu_additive_source_filter_contract() {
    let n = 64usize;
    let dx = 1e-3_f64;
    let c0 = 1500.0_f64;
    let rho0 = 1000.0_f64;
    let nt = 2usize;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(n, n, n, dx, dx, dx).expect("valid grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let source = [n / 2, n / 2, n / 2];
    let grid_source = point_pressure_burst(n, nt, source);
    let mut sensor_mask = Array3::from_elem((n, n, n), false);
    sensor_mask[[source[0], source[1], source[2]]] = true;
    let gpu_output = run_gpu_pstd_with_outputs(
        &grid,
        &medium,
        &grid_source,
        &sensor_mask,
        GpuPstdRunConfig {
            time_steps: nt,
            dt,
            nonlinear: false,
            alpha_coeff_db: 0.0,
            alpha_power: 1.0,
            power_law_dispersion: PowerLawDispersion::Causal,
            cpml: None,
            pml_inside: false,
        },
        PstdOutputRequest::with_final_fields(),
    )
    .expect("GPU PSTD source-filter output");
    let gpu_pressure = &gpu_output
        .final_fields
        .expect("source-filter contract requires final fields")
        .pressure;
    let cpu_output = run_cpu_pstd(&grid, &medium, &grid_source, source, nt, dt, LOSSLESS);

    assert_eq!(cpu_output.pressure.len(), gpu_pressure.len());
    let rel_err = max_field_rel_err(&cpu_output.pressure, gpu_pressure);
    assert!(
        rel_err < 1e-4,
        "GPU/CPU additive source-filter contract failed: max_rel_err = {rel_err:.2e}, CPU max |p| = {:.2e}, GPU max |p| = {:.2e}",
        max_abs(&cpu_output.pressure),
        max_abs_field(gpu_pressure),
    );
}

/// The linear additive-source conversion and first leapfrog updates agree before a
/// long integration can amplify any spectral-stability defect.  A 64-point
/// radix-2 transform has six stages per axis; three forward/inverse transforms
/// and the local updates contribute fewer than 1_000 f32 roundings.  Higham's
/// `gamma_1000 < 6e-5` therefore leaves the `1e-4` relative bound for the
/// independent f64 CPU reference.
#[test]
#[ignore = "requires a GPU device; kept out of headless CI and run on the scheduled self-hosted CUDA job (gpu-parity.yml) via `--run-ignored ignored-only`. Re-enable trigger: a GPU runner is wired into CI"]
fn pstd_cpu_gpu_source_and_early_leapfrog_contract() {
    let n = 64usize;
    let dx = 1e-3_f64;
    let c0 = 1500.0_f64;
    let rho0 = 1000.0_f64;
    let nt = 3usize;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(n, n, n, dx, dx, dx).expect("valid grid");
    let mut medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    medium.set_nonlinearity(0.0);
    let source = [n / 2, n / 2, n / 2];
    let grid_source = point_pressure_burst(n, nt, source);
    let mut sensor_mask = Array3::from_elem((n, n, n), false);
    sensor_mask[[source[0], source[1], source[2]]] = true;
    let gpu_output = run_gpu_pstd_with_outputs(
        &grid,
        &medium,
        &grid_source,
        &sensor_mask,
        GpuPstdRunConfig {
            time_steps: nt,
            dt,
            nonlinear: false,
            alpha_coeff_db: 0.0,
            alpha_power: 1.0,
            power_law_dispersion: PowerLawDispersion::Causal,
            cpml: None,
            pml_inside: false,
        },
        PstdOutputRequest::with_final_fields(),
    )
    .expect("GPU PSTD early-leapfrog output");
    let gpu_trace = gpu_output
        .sensor_data
        .iter()
        .copied()
        .map(f64::from)
        .collect::<Vec<_>>();
    let gpu_fields = gpu_output
        .final_fields
        .expect("early-leapfrog contract requires final fields");
    let cpu_output = run_cpu_pstd(&grid, &medium, &grid_source, source, nt, dt, LOSSLESS);
    let velocity_x_err = max_field_rel_err(&cpu_output.velocity_x, &gpu_fields.velocity_x);
    let velocity_y_err = max_field_rel_err(&cpu_output.velocity_y, &gpu_fields.velocity_y);
    let velocity_z_err = max_field_rel_err(&cpu_output.velocity_z, &gpu_fields.velocity_z);
    assert!(
        velocity_x_err < 1e-4 && velocity_y_err < 1e-4 && velocity_z_err < 1e-4,
        "GPU/CPU first-propagation velocity contract failed: max_rel_err ux={velocity_x_err:.2e}, uy={velocity_y_err:.2e}, uz={velocity_z_err:.2e}"
    );
    let cpu_trace = cpu_output.trace;

    assert_eq!(cpu_trace.len(), nt);
    assert_eq!(gpu_trace.len(), nt);
    let rel_err = max_rel_err(&cpu_trace, &gpu_trace);
    assert!(
        rel_err < 1e-4,
        "GPU/CPU PSTD source and early leapfrog contract failed: max_rel_err = {rel_err:.2e}, CPU trace = {cpu_trace:?}, GPU trace = {gpu_trace:?}, GPU max |p| = {:.2e}, max |ux| = {:.2e}, max |uy| = {:.2e}, max |uz| = {:.2e}",
        max_abs_field(&gpu_fields.pressure),
        max_abs_field(&gpu_fields.velocity_x),
        max_abs_field(&gpu_fields.velocity_y),
        max_abs_field(&gpu_fields.velocity_z),
    );
}

/// CPU and GPU execute the same finite additive pressure burst and sample the
/// same sensor after each of 100 PSTD steps on a 64³ homogeneous water medium.
///
/// For the 128-point case, three seven-stage radix-2 transforms with at most
/// ten scalar roundings per butterfly plus six local physics operations give
/// at most 216 f32 roundings per step. Higham's `γ_(100×216) < 1.3e-3` bound
/// leaves the `2e-3` assertion margin for the independently scheduled provider
/// reductions without masking a real drift.
#[test]
#[ignore = "requires a GPU device; kept out of headless CI and run on the scheduled self-hosted CUDA job (gpu-parity.yml) via `--run-ignored ignored-only`. Re-enable trigger: a GPU runner is wired into CI"]
fn pstd_cpu_gpu_parity_homogeneous() {
    let n = 64usize;
    let dx = 1e-3_f64;
    let c0 = 1500.0_f64;
    let rho0 = 1000.0_f64;
    let nt = 100usize;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(n, n, n, dx, dx, dx).expect("valid grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let source = [n / 2 - 4, n / 2, n / 2];
    let sensor = [n / 2 + 4, n / 2, n / 2];
    let grid_source = point_pressure_burst(n, nt, source);
    let (cpu_trace, gpu_trace) =
        run_cpu_gpu_traces(&grid, &medium, &grid_source, sensor, nt, dt, LOSSLESS);

    assert_eq!(cpu_trace.len(), nt);
    assert_eq!(gpu_trace.len(), nt);
    let rel_err = max_rel_err(&cpu_trace, &gpu_trace);
    let cpu_peak = max_abs(&cpu_trace);
    let gpu_peak = max_abs(&gpu_trace);
    assert!(
        rel_err < 2e-3,
        "64³ GPU/CPU PSTD trace parity failed: max_rel_err = {rel_err:.2e}, CPU peak = {cpu_peak:.2e}, GPU peak = {gpu_peak:.2e} (threshold 2e-3)"
    );
}

/// The same finite burst crosses a two-region 128³ medium. Both providers use
/// the same per-voxel density and sound-speed fields and sample one trace.
#[test]
#[ignore = "requires a GPU device; kept out of headless CI and run on the scheduled self-hosted CUDA job (gpu-parity.yml) via `--run-ignored ignored-only`. Re-enable trigger: a GPU runner is wired into CI"]
fn pstd_cpu_gpu_parity_heterogeneous() {
    let n = 128usize;
    let dx = 5e-4_f64;
    let c0 = 1500.0_f64;
    let rho0 = 1000.0_f64;
    let nt = 100usize;
    let dt = 0.3 * dx / c0;
    let mut sound_speed = Array3::from_elem((n, n, n), c0);
    let mut density = Array3::from_elem((n, n, n), rho0);
    for i in n / 2..n {
        for j in 0..n {
            for k in 0..n {
                sound_speed[[i, j, k]] = 1560.0;
                density[[i, j, k]] = 1050.0;
            }
        }
    }
    let grid = Grid::new(n, n, n, dx, dx, dx).expect("valid grid");
    let mut medium = HeterogeneousMedium::new(n, n, n, true);
    medium.sound_speed = sound_speed;
    medium.density = density;
    let source = [n / 2 - 8, n / 2, n / 2];
    let sensor = [n / 2 + 8, n / 2, n / 2];
    let grid_source = point_pressure_burst(n, nt, source);
    let (cpu_trace, gpu_trace) =
        run_cpu_gpu_traces(&grid, &medium, &grid_source, sensor, nt, dt, LOSSLESS);

    assert_eq!(cpu_trace.len(), nt);
    assert_eq!(gpu_trace.len(), nt);
    let rel_err = max_rel_err(&cpu_trace, &gpu_trace);
    let cpu_peak = max_abs(&cpu_trace);
    let gpu_peak = max_abs(&gpu_trace);
    assert!(
        rel_err < 2e-3,
        "128³ heterogeneous GPU/CPU PSTD trace parity failed: max_rel_err = {rel_err:.2e}, CPU peak = {cpu_peak:.2e}, GPU peak = {gpu_peak:.2e} (threshold 2e-3)"
    );
}

/// `y = 1` without dispersion (`τ = −2 α₀`, `η = 0`), which the causal form
/// rejects. Absorption doubles the per-step spectral work, so half the
/// homogeneous case's steps keep its `γ_(100×216) < 1.3e-3` bound and `2e-3`
/// threshold. 5 dB/(MHz·cm) costs the 0.75 MHz Nyquist content about 3 dB
/// over the 8-cell path, far beyond that threshold.
#[test]
#[ignore = "requires a GPU device; kept out of headless CI and run on the scheduled self-hosted CUDA job (gpu-parity.yml) via `--run-ignored ignored-only`. Re-enable trigger: a GPU runner is wired into CI"]
fn pstd_cpu_gpu_parity_unit_exponent_without_dispersion() {
    let n = 64usize;
    let dx = 1e-3_f64;
    let nt = 50usize;
    let dt = 0.3 * dx / 1500.0;
    let grid = Grid::new(n, n, n, dx, dx, dx).expect("valid grid");
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let source = [n / 2 - 4, n / 2, n / 2];
    let sensor = [n / 2 + 4, n / 2, n / 2];
    let grid_source = point_pressure_burst(n, nt, source);
    let absorbing = PowerLaw {
        coefficient: 5.0,
        exponent: 1.0,
        dispersion: PowerLawDispersion::Omitted,
    };
    let (cpu_trace, gpu_trace) =
        run_cpu_gpu_traces(&grid, &medium, &grid_source, sensor, nt, dt, absorbing);
    let lossless = run_cpu_pstd(&grid, &medium, &grid_source, sensor, nt, dt, LOSSLESS).trace;

    assert!(
        max_rel_err(&lossless, &cpu_trace) > 2e-2,
        "the absorbing trace must differ from the lossless one"
    );
    let rel_err = max_rel_err(&cpu_trace, &gpu_trace);
    assert!(
        rel_err < 2e-3,
        "y = 1 no-dispersion GPU/CPU PSTD trace parity failed: max_rel_err = {rel_err:.2e} (threshold 2e-3)"
    );
}

#[test]
#[ignore = "requires a GPU device on the GPU parity runner"]
fn pstd_cpu_gpu_parity_cpml_small_grid() {
    let shape = [16, 16, 16];
    let nt = 64;
    let dx = 1.0e-3;
    let c0 = 1_500.0;
    let rho0 = 1_000.0;
    let dt = 0.3 * dx / c0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).expect("valid grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let source = [8, 8, 8];
    let grid_source = point_pressure_burst_shape(shape, nt, source);
    let mut sensor_mask = Array3::from_elem(shape, false);
    sensor_mask[[source[0], source[1], source[2]]] = true;

    use kwavers_boundary::cpml::CPMLConfig;
    use kwavers_solver::forward::pstd::config::BoundaryConfig;
    for cfg in [
        CPMLConfig::default(),
        CPMLConfig::with_thickness(4).with_alpha(2.0),
    ] {
        let gpu = run_gpu_pstd_with_outputs(
            &grid,
            &medium,
            &grid_source,
            &sensor_mask,
            GpuPstdRunConfig {
                time_steps: nt,
                dt,
                nonlinear: false,
                alpha_coeff_db: 0.0,
                alpha_power: 1.0,
                power_law_dispersion: PowerLawDispersion::Causal,
                cpml: Some(cfg.clone()),
                pml_inside: true,
            },
            PstdOutputRequest::with_final_fields(),
        )
        .expect("GPU CPML run");
        let gpu_fields = gpu
            .final_fields
            .expect("field comparison requests final GPU state");
        let cpu = harness::run_cpu_with_boundary(
            &grid,
            &medium,
            &grid_source,
            source,
            nt,
            dt,
            LOSSLESS,
            BoundaryConfig::CPML(cfg),
        );
        assert_eq!(gpu.sensor_data.len(), nt);
        assert_eq!(gpu_fields.pressure.len(), cpu.pressure.len());
        assert!(cpu
            .trace
            .iter()
            .chain(cpu.pressure.iter())
            .all(|x| x.is_finite()));
        assert!(gpu.sensor_data.iter().all(|x| x.is_finite()));
        assert!(gpu_fields.pressure.iter().all(|x| x.is_finite()));
        assert!(max_abs(&cpu.trace) > 0.0);

        let pressure_error = max_field_rel_err(&cpu.pressure, &gpu_fields.pressure);
        let trace_error = max_rel_err(
            &cpu.trace,
            &gpu.sensor_data
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>(),
        );
        assert!(
            pressure_error < 1e-3 && trace_error < 1e-3,
            "CPML GPU/CPU mismatch: field={pressure_error:.2e}, trace={trace_error:.2e}"
        );
    }
}

/// Non-cubic grid with different density jumps on all three axes. Compare
/// full velocity components rather than relying on a weak pressure-only trace.
#[test]
#[ignore = "requires a GPU device; runs in PR software Vulkan and hardware parity"]
fn pstd_cpu_gpu_parity_staggered_density_xyz() {
    let shape = [16, 12, 8];
    let nt = 12;
    let dx = 1.0e-3;
    let c0 = 1500.0;
    let dt = 0.2 * dx / c0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).expect("valid grid");
    let mut medium = HeterogeneousMedium::new(shape[0], shape[1], shape[2], true);
    medium.sound_speed = Array3::from_elem(shape, c0);
    medium.density = Array3::from_shape_fn(shape, |[i, j, k]| {
        1000.0
            + if i >= 8 { 500.0 } else { 0.0 }
            + if j >= 6 { 300.0 } else { 0.0 }
            + if k >= 4 { 200.0 } else { 0.0 }
    });
    let source = [7, 5, 3];
    let signal = point_pressure_burst_shape(shape, nt, source);
    let mut sensor_mask = Array3::from_elem(shape, false);
    sensor_mask[source] = true;
    let gpu = run_gpu_pstd_with_outputs(
        &grid,
        &medium,
        &signal,
        &sensor_mask,
        GpuPstdRunConfig {
            time_steps: nt,
            dt,
            nonlinear: false,
            alpha_coeff_db: 0.0,
            alpha_power: 1.0,
            power_law_dispersion: PowerLawDispersion::Causal,
            cpml: None,
            pml_inside: false,
        },
        PstdOutputRequest::with_final_fields(),
    )
    .expect("GPU heterogeneous PSTD run");
    let gpu_fields = gpu.final_fields.expect("requested final fields");
    let cpu = run_cpu_pstd(&grid, &medium, &signal, source, nt, dt, LOSSLESS);
    // CI supplies a live independent reference generated by k-wave-python.
    // The standalone differential test remains runnable without Python.
    if let Some(path) = std::env::var_os("KWAVERS_KWAVE_DENSITY_REFERENCE") {
        let reference: Vec<f64> = std::fs::read_to_string(path)
            .expect("read independent k-Wave reference")
            .split_whitespace()
            .map(|value| value.parse().expect("parse k-Wave pressure"))
            .collect();
        assert_eq!(reference.len(), cpu.pressure.len());
        assert!(reference.iter().all(|v| v.is_finite()));
        assert!(max_abs(&reference) > 0.0);
        for (name, candidate) in [
            ("CPU", cpu.pressure.clone()),
            (
                "GPU",
                gpu_fields
                    .pressure
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect(),
            ),
        ] {
            let norm_squared = reference.iter().map(|v| v * v).sum::<f64>();
            let error_squared = reference
                .iter()
                .zip(&candidate)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>();
            let l2 = (error_squared / norm_squared).sqrt();
            let linf = max_rel_err(&reference, &candidate);
            eprintln!("{name} vs live heterogeneous k-Wave: L2={l2:.6e}, Linf={linf:.6e}");
            assert!(
                l2 < 1e-3 && linf < 1e-3,
                "{name} vs k-Wave L2={l2:e}, Linf={linf:e}"
            );
        }
    }
    for (name, want, got) in [
        ("pressure", &cpu.pressure, &gpu_fields.pressure),
        ("ux", &cpu.velocity_x, &gpu_fields.velocity_x),
        ("uy", &cpu.velocity_y, &gpu_fields.velocity_y),
        ("uz", &cpu.velocity_z, &gpu_fields.velocity_z),
    ] {
        assert_eq!(want.len(), got.len());
        assert!(max_abs(want) > 0.0);
        assert!(want.iter().all(|v| v.is_finite()));
        assert!(got.iter().all(|v| v.is_finite()));
        let error = max_field_rel_err(want, got);
        eprintln!("heterogeneous xyz {name}: relative max error {error:.6e}");
        assert!(error < 1e-3, "{name} relative field error {error:.6e}");
    }
}
