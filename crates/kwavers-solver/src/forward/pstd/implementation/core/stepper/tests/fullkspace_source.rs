//! FullKSpace additive pressure-source amplitude.
//!
//! The additive paths the solver exposes are:
//!
//! * `GridSource` [`SourceMode::Additive`] — mass source, then the k-space
//!   source correction `source_kappa = cos(c|k|Δt/2)`.
//! * `GridSource` [`SourceMode::AdditiveNoCorrection`] — the same mass source
//!   without that correction (k-Wave `additive-no-correction`).
//! * a dynamic `Arc<dyn Source>` pressure source — always
//!   [`SourceInjectionMode::Additive`]; PSTD does not use `Boundary`. There is
//!   no separate no-correction variant on this trait.
//!
//! `SourceMode::Dirichlet` replaces the field and is not an additive mass source.
//!
//! The oracle is StandardPSTD on the same grid, drive, and mode. StandardPSTD
//! is the k-Wave first-order scheme; its source-cell amplitude is pinned by
//! `test_nyquist_not_zeroed_propagation_amplitude`. The comparison window ends
//! before a periodic image of the source can reach the receiver. FullKSpace
//! CPML absorption is a separate defect and is not under test, so these runs
//! use `BoundaryConfig::None`.
//!
//! The caller passes the raw waveform in pascals. No `N c₀²` pre-scale.

use crate::forward::pstd::config::{BoundaryConfig, KSpaceMethod, PSTDConfig};
use crate::forward::pstd::implementation::core::orchestrator::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_signal::SineWave;
use kwavers_source::{GridSource, PointSource, SourceMode};
use leto::{Array2, Array3};
use std::f64::consts::TAU;
use std::sync::Arc;

/// CFL number `c Δt / Δx`. Travel across `n` cells takes `n / CFL` steps.
const CFL: f64 = 0.3;
const FREQUENCY_HZ: f64 = 1.0e6;
/// Direct-arrival peak agreement. On these grids the two schemes match to a
/// few times 10⁻¹⁴; 10⁻⁹ leaves rounding room and is six orders of magnitude
/// inside the old grid-source defect of about 10⁻⁶.
const PEAK_RATIO_TOLERANCE: f64 = 1e-9;
/// Shape agreement on the direct arrival, before any periodic image.
const CORRELATION_FLOOR: f64 = 1.0 - 1e-9;
/// 1-D corrected plane wave against the 1 Pa drive. The measured steady peak
/// is 0.999583 Pa (the source-κ residual); 5×10⁻⁴ is just outside that.
const PLANE_WAVE_DRIVE_TOLERANCE: f64 = 5e-4;

#[derive(Clone, Copy)]
struct Layout {
    label: &'static str,
    nx: usize,
    ny: usize,
    nz: usize,
    ppw: f64,
    separation: usize,
}

const PLANE_1D: Layout = Layout {
    label: "1d-plane",
    nx: 96,
    ny: 1,
    nz: 1,
    ppw: 8.0,
    separation: 24,
};
const POINT_2D: Layout = Layout {
    label: "2d-point",
    nx: 48,
    ny: 1,
    nz: 48,
    ppw: 6.0,
    separation: 8,
};
const POINT_3D: Layout = Layout {
    label: "3d-point",
    nx: 24,
    ny: 24,
    nz: 24,
    ppw: 4.0,
    separation: 5,
};

fn steps_to_travel(cells: usize) -> usize {
    (cells as f64 / CFL).ceil() as usize
}

fn period_steps(ppw: f64) -> usize {
    (ppw / CFL).round() as usize
}

struct Window {
    arrival: usize,
    image: usize,
    period: usize,
}

fn window_for(layout: Layout) -> Window {
    let arrival = steps_to_travel(layout.separation);
    let image = steps_to_travel(layout.nx - layout.separation);
    let period = period_steps(layout.ppw);
    assert!(
        image > arrival + period + 4,
        "{}: periodic image arrives before the direct wave has passed",
        layout.label
    );
    Window {
        arrival,
        image,
        period,
    }
}

fn spacing(ppw: f64) -> f64 {
    SOUND_SPEED_WATER_SIM / FREQUENCY_HZ / ppw
}

fn hann_cycle(t: f64) -> f64 {
    if (0.0..1.0 / FREQUENCY_HZ).contains(&t) {
        (TAU * FREQUENCY_HZ * t).sin() * (0.5 - 0.5 * (TAU * FREQUENCY_HZ * t).cos())
    } else {
        0.0
    }
}

fn sine(t: f64) -> f64 {
    (TAU * FREQUENCY_HZ * t).sin()
}

#[derive(Clone, Copy)]
enum Drive {
    /// One-cycle Hann burst, raw pascals.
    Pulse,
    /// Continuous sine, raw pascals.
    Continuous,
}

fn grid_source(
    layout: Layout,
    steps: usize,
    dt: f64,
    mode: SourceMode,
    drive: Drive,
) -> GridSource {
    let mut mask = Array3::<f64>::zeros((layout.nx, layout.ny, layout.nz));
    mask[[layout.nx / 2, layout.ny / 2, layout.nz / 2]] = 1.0;
    let mut signal = Array2::<f64>::zeros((1, steps));
    for step in 0..steps {
        let t = step as f64 * dt;
        signal[[0, step]] = match drive {
            Drive::Pulse => hann_cycle(t),
            Drive::Continuous => sine(t),
        };
    }
    GridSource {
        p_mask: Some(mask),
        p_signal: Some(signal),
        p_mode: mode,
        ..GridSource::new_empty()
    }
}

fn trace(
    method: KSpaceMethod,
    layout: Layout,
    mode: SourceMode,
    drive: Drive,
    steps: usize,
) -> Vec<f64> {
    let dx = spacing(layout.ppw);
    let dt = CFL * dx / SOUND_SPEED_WATER_SIM;
    let grid = Grid::new(layout.nx, layout.ny, layout.nz, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let source = grid_source(layout, steps, dt, mode, drive);
    let config = PSTDConfig {
        dt,
        nt: steps,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        kspace_method: method,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();
    let receiver = (
        layout.nx / 2 + layout.separation,
        layout.ny / 2,
        layout.nz / 2,
    );
    let mut samples = Vec::with_capacity(steps);
    for _ in 0..steps {
        solver.step_forward().unwrap();
        samples.push(solver.pressure_field()[[receiver.0, receiver.1, receiver.2]]);
    }
    samples
}

fn peak(samples: &[f64]) -> f64 {
    samples
        .iter()
        .fold(0.0_f64, |max, sample| max.max(sample.abs()))
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    let dot: f64 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    let left_norm = left.iter().map(|a| a * a).sum::<f64>().sqrt();
    let right_norm = right.iter().map(|b| b * b).sum::<f64>().sqrt();
    dot / (left_norm * right_norm)
}

fn compare_window(
    label: &str,
    full: &[f64],
    standard: &[f64],
    start: usize,
    end: usize,
    require_correlation: bool,
) -> Result<(), String> {
    let full = &full[start..end];
    let standard = &standard[start..end];
    let full_peak = peak(full);
    let standard_peak = peak(standard);
    let ratio = full_peak / standard_peak;
    let corr = correlation(full, standard);
    let mut problems = Vec::new();
    if standard_peak < 1.0e-4 {
        problems.push(format!(
            "StandardPSTD direct-arrival peak {standard_peak:.3e} is silent in [{start}, {end})"
        ));
    }
    if !ratio.is_finite() || (ratio - 1.0).abs() > PEAK_RATIO_TOLERANCE {
        problems.push(format!(
            "peak ratio {ratio:.6e} outside ±{PEAK_RATIO_TOLERANCE} (FullKSpace {full_peak:.6e}, StandardPSTD {standard_peak:.6e})"
        ));
    }
    if require_correlation && !(corr.is_finite() && corr >= CORRELATION_FLOOR) {
        problems.push(format!("correlation {corr:.4} below {CORRELATION_FLOOR}"));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{label}: {} | peaks full={full_peak:.6e} standard={standard_peak:.6e} ratio={ratio:.6e} corr={corr:.6}",
            problems.join("; ")
        ))
    }
}

fn check_layout(
    layout: Layout,
    mode: SourceMode,
    drive: Drive,
    require_correlation: bool,
) -> Result<(), String> {
    let geometry = window_for(layout);
    let steps = match drive {
        Drive::Pulse => (geometry.arrival + geometry.period + 4).min(geometry.image - 2),
        Drive::Continuous => geometry.image - 2,
    };
    let full = trace(KSpaceMethod::FullKSpace, layout, mode, drive, steps);
    let standard = trace(KSpaceMethod::StandardPSTD, layout, mode, drive, steps);
    let (start, end) = match drive {
        Drive::Pulse => (
            geometry.arrival.saturating_sub(2),
            (geometry.arrival + geometry.period + 4).min(geometry.image - 2),
        ),
        Drive::Continuous => (geometry.arrival + geometry.period, geometry.image - 2),
    };
    let label = format!(
        "{} {:?} {:?}",
        layout.label,
        mode,
        match drive {
            Drive::Pulse => "pulse",
            Drive::Continuous => "cw",
        }
    );
    compare_window(&label, &full, &standard, start, end, require_correlation)
}

fn assert_all(results: impl IntoIterator<Item = Result<(), String>>) {
    let failures: Vec<String> = results.into_iter().filter_map(Result::err).collect();
    assert!(
        failures.is_empty(),
        "FullKSpace additive source diverged from StandardPSTD:\n{}",
        failures.join("\n")
    );
}

#[test]
fn fullkspace_additive_pulse_matches_standard_pstd() {
    let mut results = Vec::new();
    for layout in [PLANE_1D, POINT_2D, POINT_3D] {
        for mode in [SourceMode::Additive, SourceMode::AdditiveNoCorrection] {
            results.push(check_layout(layout, mode, Drive::Pulse, true));
        }
    }
    assert_all(results);
}

#[test]
fn fullkspace_additive_cw_matches_standard_pstd() {
    let mut results = Vec::new();
    for layout in [PLANE_1D, POINT_2D] {
        for mode in [SourceMode::Additive, SourceMode::AdditiveNoCorrection] {
            results.push(check_layout(layout, mode, Drive::Continuous, true));
        }
    }
    assert_all(results);
}

/// A 1-D additive plane wave radiates at the drive amplitude.
///
/// k-Wave's `2·Δt/(N·c₀·Δx)` scale is chosen so a plane source of 1 Pa
/// produces a 1 Pa wave (the factor 2 supplies both directions). On this
/// grid StandardPSTD's corrected steady peak is 0.999583 Pa.
#[test]
fn fullkspace_cw_plane_wave_steady_amplitude_matches_drive() {
    let layout = PLANE_1D;
    let geometry = window_for(layout);
    let steps = geometry.image - 2;
    let samples = trace(
        KSpaceMethod::FullKSpace,
        layout,
        SourceMode::Additive,
        Drive::Continuous,
        steps,
    );
    let start = geometry.arrival + geometry.period;
    let end = geometry.image - 2;
    let amplitude = peak(&samples[start..end]);
    let error = (amplitude - 1.0).abs();
    assert!(
        error <= PLANE_WAVE_DRIVE_TOLERANCE,
        "1D CW steady amplitude {amplitude:.6e} Pa for a 1 Pa drive; |error| {error:.3e} exceeds {PLANE_WAVE_DRIVE_TOLERANCE}"
    );
}

#[test]
fn fullkspace_dynamic_point_source_matches_standard_pstd() {
    let layout = PLANE_1D;
    let geometry = window_for(layout);
    let steps = geometry.image - 2;
    let dx = spacing(layout.ppw);
    let dt = CFL * dx / SOUND_SPEED_WATER_SIM;
    let run = |method| {
        let grid = Grid::new(layout.nx, layout.ny, layout.nz, dx, dx, dx).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.0,
            0.0,
            &grid,
        );
        let config = PSTDConfig {
            dt,
            nt: steps,
            boundary: BoundaryConfig::None,
            smooth_sources: false,
            kspace_method: method,
            ..PSTDConfig::default()
        };
        let source_index = layout.nx / 2;
        let position = ((source_index as f64 + 0.5) * dx, 0.5 * dx, 0.5 * dx);
        let source = PointSource::new(position, Arc::new(SineWave::new(FREQUENCY_HZ, 1.0, 0.0)));
        let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
        solver.add_source_arc(Arc::new(source)).unwrap();
        let receiver_x = source_index + layout.separation;
        let mut samples = Vec::with_capacity(steps);
        for _ in 0..steps {
            solver.step_forward().unwrap();
            samples.push(solver.pressure_field()[[receiver_x, 0, 0]]);
        }
        samples
    };
    let full = run(KSpaceMethod::FullKSpace);
    let standard = run(KSpaceMethod::StandardPSTD);
    let start = geometry.arrival + geometry.period;
    let end = geometry.image - 2;
    assert_all([compare_window(
        "1d-plane dynamic PointSource cw",
        &full,
        &standard,
        start,
        end,
        true,
    )]);
}

/// Same grid shape, two time steps, as a fresh restart.
///
/// `ρ_src ∝ Δt` and `source_kappa = cos(c|k|Δt/2)` both change with `Δt`.
/// The second run calls [`PSTDSolver::restart_fullkspace`] before assigning
/// `Δt₂`, so it is a new initial-value problem and must match a solver built
/// at `Δt₂`. It is not a continuation of the first wave.
#[test]
fn fullkspace_same_solver_dt_change_matches_a_fresh_solver() {
    const NX: usize = 48;
    const STEPS: usize = 24;
    let dx = 2.0e-4;
    let dt1 = 0.2 * dx / SOUND_SPEED_WATER_SIM;
    let dt2 = 2.0 * dt1;

    let mut signal = Array2::<f64>::zeros((1, STEPS));
    for step in 0..STEPS {
        signal[[0, step]] = (TAU * step as f64 / 16.0).sin();
    }
    let mut mask = Array3::<f64>::zeros((NX, 1, 1));
    mask[[NX / 2, 0, 0]] = 1.0;

    let build = |dt: f64| {
        let grid = Grid::new(NX, 1, 1, dx, dx, dx).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.0,
            0.0,
            &grid,
        );
        let source = GridSource {
            p_mask: Some(mask.clone()),
            p_signal: Some(signal.clone()),
            p_mode: SourceMode::Additive,
            ..GridSource::new_empty()
        };
        let config = PSTDConfig {
            dt,
            nt: STEPS,
            boundary: BoundaryConfig::None,
            smooth_sources: false,
            kspace_method: KSpaceMethod::FullKSpace,
            ..PSTDConfig::default()
        };
        PSTDSolver::new(config, grid, &medium, source).unwrap()
    };
    let run = |solver: &mut PSTDSolver| {
        for _ in 0..STEPS {
            solver.step_forward().unwrap();
        }
        solver.pressure_field().iter().copied().collect::<Vec<_>>()
    };

    let mut reused = build(dt1);
    let first_run = run(&mut reused);
    let history = reused
        .kspace_operators
        .as_ref()
        .unwrap()
        .mass_source_pressure
        .iter()
        .fold(0.0_f64, |max, value| max.max(value.abs()));
    assert!(
        history > 0.0,
        "the first run must leave a p_eq history, got {history}"
    );

    reused.restart_fullkspace();
    reused.config.dt = dt2;
    let second_run = run(&mut reused);

    let mut fresh = build(dt2);
    let fresh_run = run(&mut fresh);

    let mut worst = 0.0_f64;
    for (left, right) in second_run.iter().zip(&fresh_run) {
        worst = worst.max((left - right).abs());
    }
    let mut spacing_effect = 0.0_f64;
    for (left, right) in first_run.iter().zip(&fresh_run) {
        spacing_effect = spacing_effect.max((left - right).abs());
    }
    assert!(
        spacing_effect > 1.0e-3,
        "Δt₁ and Δt₂ must not produce the same field (effect {spacing_effect:.3e}); a shape-only cache would hide the time step"
    );
    assert!(
        worst <= 1.0e-9,
        "same solver after Δt {dt1:.3e} → {dt2:.3e} differs from a fresh Δt₂ solver by {worst:.3e}"
    );
}

fn field_bits(field: &leto::Array3<f64>) -> Vec<u64> {
    field.iter().map(|value| value.to_bits()).collect()
}

/// A `config.dt` change while a wave or the clock is live is rejected, and the
/// rejection does not touch pressure, velocity, `p_eq`, or the clock.
#[test]
fn fullkspace_live_dt_change_is_rejected_without_touching_state() {
    const NX: usize = 32;
    const STEPS: usize = 8;
    let dx = 2.0e-4;
    let dt1 = 0.2 * dx / SOUND_SPEED_WATER_SIM;
    let dt2 = 2.0 * dt1;
    let grid = Grid::new(NX, 1, 1, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let mut mask = Array3::<f64>::zeros((NX, 1, 1));
    mask[[NX / 2, 0, 0]] = 1.0;
    let mut signal = Array2::<f64>::zeros((1, STEPS));
    signal[[0, 1]] = 1.0;
    let source = GridSource {
        p_mask: Some(mask),
        p_signal: Some(signal),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    };
    let config = PSTDConfig {
        dt: dt1,
        nt: STEPS,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        kspace_method: KSpaceMethod::FullKSpace,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();
    for _ in 0..STEPS {
        solver.step_forward().unwrap();
    }

    let clock = solver.time_step_index;
    let pressure = field_bits(&solver.fields.p);
    let velocity = (
        field_bits(&solver.fields.ux),
        field_bits(&solver.fields.uy),
        field_bits(&solver.fields.uz),
    );
    let history = field_bits(
        &solver
            .kspace_operators
            .as_ref()
            .unwrap()
            .mass_source_pressure,
    );
    let built_dt = solver.fullkspace_source_dt.to_bits();

    solver.config.dt = dt2;
    let error = solver
        .step_forward()
        .expect_err("a live timestep change must be rejected");

    assert!(
        error.to_string().contains("restart"),
        "rejection must name the restart contract, got {error}"
    );
    assert_eq!(solver.time_step_index, clock);
    assert_eq!(solver.fullkspace_source_dt.to_bits(), built_dt);
    assert_eq!(field_bits(&solver.fields.p), pressure);
    assert_eq!(field_bits(&solver.fields.ux), velocity.0);
    assert_eq!(field_bits(&solver.fields.uy), velocity.1);
    assert_eq!(field_bits(&solver.fields.uz), velocity.2);
    assert_eq!(
        field_bits(
            &solver
                .kspace_operators
                .as_ref()
                .unwrap()
                .mass_source_pressure
        ),
        history
    );
}

/// Pressure sources are sampled by the pressure pass only. The velocity pass
/// must not call `amplitude` again.
#[test]
fn fullkspace_dynamic_pressure_source_is_sampled_once_per_step() {
    use kwavers_signal::{NullSignal, Signal};
    use kwavers_source::Source;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CountingSource {
        calls: std::sync::Arc<AtomicUsize>,
        signal: NullSignal,
    }

    impl Source for CountingSource {
        fn create_mask(&self, grid: &Grid) -> Array3<f64> {
            let mut mask = grid.array_zeros();
            mask[[grid.nx / 2, 0, 0]] = 1.0;
            mask
        }

        fn amplitude(&self, _t: f64) -> f64 {
            self.calls.fetch_add(1, Ordering::SeqCst);
            1.0
        }

        fn positions(&self) -> Vec<(f64, f64, f64)> {
            Vec::new()
        }

        fn signal(&self) -> &dyn Signal {
            &self.signal
        }
    }

    let dx = 2.0e-4;
    let dt = 0.2 * dx / SOUND_SPEED_WATER_SIM;
    let grid = Grid::new(24, 1, 1, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let config = PSTDConfig {
        dt,
        nt: 4,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        kspace_method: KSpaceMethod::FullKSpace,
        ..PSTDConfig::default()
    };
    let calls = std::sync::Arc::new(AtomicUsize::new(0));
    let source = CountingSource {
        calls: std::sync::Arc::clone(&calls),
        signal: NullSignal::new(),
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
    solver.add_source_arc(std::sync::Arc::new(source)).unwrap();
    const STEPS: usize = 3;
    for _ in 0..STEPS {
        solver.step_forward().unwrap();
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        STEPS,
        "each step may evaluate a dynamic pressure source once"
    );
}

/// Source-free mode at a pressure zero crossing, with a nonzero derivative.
///
/// Phase `π/2` is pressure 0. Advancing that phase by `θ = 0.2` gives
/// `cos(π/2 + θ) = −sin(θ) ≈ −0.19866933` times the mode shape. The
/// zero-velocity first step would instead return 0, because it has no `pⁿ⁻¹`.
#[test]
fn fullkspace_fourier_mode_at_zero_crossing_keeps_its_derivative() {
    let (nx, ny, nz) = (16usize, 4, 8);
    let dx = 1.0e-3;
    let c0 = SOUND_SPEED_WATER_SIM;
    let kx = TAU / (nx as f64 * dx);
    let theta = 0.2;
    let dt = theta / (c0 * kx);
    let grid = Grid::new(nx, ny, nz, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(DENSITY_WATER_NOMINAL, c0, 0.0, 0.0, &grid);
    let config = PSTDConfig {
        dt,
        nt: 1,
        boundary: BoundaryConfig::None,
        smooth_sources: false,
        kspace_method: KSpaceMethod::FullKSpace,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
    let sine = theta.sin();
    let mut previous = Array3::<f64>::zeros((nx, ny, nz));
    for i in 0..nx {
        let mode = (kx * i as f64 * dx).cos();
        for j in 0..ny {
            for k in 0..nz {
                previous[[i, j, k]] = sine * mode;
            }
        }
    }
    solver.seed_fullkspace_previous_pressure(previous);
    solver.step_forward().unwrap();
    let mut worst = 0.0_f64;
    for i in 0..nx {
        let expected = -sine * (kx * i as f64 * dx).cos();
        for j in 0..ny {
            for k in 0..nz {
                worst = worst.max((solver.pressure_field()[[i, j, k]] - expected).abs());
            }
        }
    }
    let at_crest = solver.pressure_field()[[0, 0, 0]];
    assert!(
        worst < 1.0e-9,
        "zero-crossing advance by {theta}: worst {worst:.3e}, crest {at_crest:.10}, expected {:.10}",
        -sine
    );
    assert!(
        (at_crest + sine).abs() < 1.0e-9,
        "crest must be -sin({theta}) = {sine:.10} with a minus, got {at_crest:.10}"
    );
}
