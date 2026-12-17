//! KZK plugin adapter tests: physical source amplitude (#1431), source
//! frequency and transverse spacing mapping (#1795), source-plane placement.

use super::*;
use crate::plugin::test_support::{make_context, null_plugin_fields, NullBoundary};
use crate::plugin::Plugin;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::constants::{DENSITY_WATER, SOUND_SPEED_WATER};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use leto::Array4;

fn small_grid() -> Grid {
    // Axial-elongated: grid.nx (therapy axial) > grid.ny so the KZK
    // parabolic angle check (atan(KZK_nx·dx / (2·KZK_nz·dz))) passes.
    // KZK_nx = grid.ny = 16, KZK_nz = grid.nx = 32 → atan(16/64) ≈ 14°.
    Grid::new(32, 16, 16, 1e-3, 1e-3, 1e-3).expect("grid")
}

fn water(grid: &Grid) -> HomogeneousMedium {
    HomogeneousMedium::new(DENSITY_WATER, SOUND_SPEED_WATER, 0.0, 0.0, grid)
}

/// Plane-wave absorption oracle: lossless medium preserves finite,
/// positive amplitude through the propagation.
#[test]
fn plane_wave_absorption_oracle() {
    let grid = small_grid();
    let mut medium = water(&grid);
    medium
        .set_acoustic_properties(0.0, 1.0, 5.0)
        .expect("set_acoustic_properties");

    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    // Uniform plane wave of 1 Pa.
    let mut fields = Array4::<f64>::zeros((1, grid.nx, grid.ny, grid.nz));
    for ix in 0..grid.nx {
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                fields[[0, ix, iy, iz]] = 1.0;
            }
        }
    }

    let extra = null_plugin_fields(&grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    let dt = 1.0e-7;

    // First update triggers full propagation and writes the first slice.
    plugin
        .update(&mut fields, &grid, &medium, dt, 0.0, &mut ctx)
        .expect("update");

    // The initial slice must be finite and positive.
    let p000 = fields[[0, 0, 0, 0]];
    assert!(
        p000.is_finite() && p000 > 0.0,
        "lossless plane-wave: p(0,0,0) must be finite positive, got {p000}"
    );
}

/// Plugin must evolve the field: a centred pulse in lossless water
/// changes after update steps.
#[test]
fn plugin_evolves_real_field() {
    let grid = small_grid();
    let medium = water(&grid);
    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    let mut fields = Array4::<f64>::zeros((1, grid.nx, grid.ny, grid.nz));
    fields[[0, 8, 8, 8]] = 1.0e5;
    let before = fields.clone();

    let extra = null_plugin_fields(&grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    let dt = 5.0e-8;

    for step in 0..5 {
        plugin
            .update(&mut fields, &grid, &medium, dt, step as f64 * dt, &mut ctx)
            .expect("update");
    }

    assert!(
        fields.iter().all(|v| v.is_finite()),
        "field must remain finite (stable step)"
    );
    let max_change = fields
        .iter()
        .zip(before.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_change > 0.0,
        "plugin must evolve the field (real computation); max change = {max_change} Pa"
    );
}

/// Focused beam: Gaussian source propagates and produces non-zero
/// on-axis amplitude at the midpoint.
#[test]
fn focused_beam_amplitude() {
    let grid = Grid::new(32, 16, 16, 0.5e-3, 0.5e-3, 0.5e-3).expect("grid");
    let medium = water(&grid);
    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    let mut fields = Array4::<f64>::zeros((1, grid.nx, grid.ny, grid.nz));
    // Gaussian source centred on the transverse plane (iy, iz).
    let cy = grid.ny as f64 / 2.0;
    let cz = grid.nz as f64 / 2.0;
    let sigma = grid.ny as f64 / 4.0;
    for ix in 0..grid.nx {
        for iy in 0..grid.ny {
            for iz in 0..grid.nz {
                let r2 = ((iy as f64 - cy).powi(2) + (iz as f64 - cz).powi(2)) / (sigma * sigma);
                fields[[0, ix, iy, iz]] = (-r2).exp();
            }
        }
    }

    let extra = null_plugin_fields(&grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    let dt = 5.0e-8;

    // Run through all z-slices (grid.nx = therapy axial = KZK nz).
    for step in 0..grid.nx {
        plugin
            .update(&mut fields, &grid, &medium, dt, step as f64 * dt, &mut ctx)
            .expect("update");
    }

    // All written values must be finite.
    assert!(
        fields.iter().all(|v| v.is_finite()),
        "focused beam: field must remain finite"
    );

    // The on-axis centre point should have non-zero amplitude.
    let mid_y = grid.ny / 2;
    let mid_z = grid.nz / 2;
    let mid_x = grid.nx / 2;
    let p_centre = fields[[0, mid_x, mid_y, mid_z]];
    assert!(
        p_centre.abs() > 0.0,
        "focused beam: on-axis pressure must be non-zero, got {p_centre}"
    );
}

fn uniform_fields(grid: &Grid, amplitude: f64) -> Array4<f64> {
    Array4::<f64>::from_elem((1, grid.nx, grid.ny, grid.nz), amplitude)
}

fn lossless_water(grid: &Grid, b_over_a: f64) -> HomogeneousMedium {
    let mut medium = water(grid);
    medium
        .set_acoustic_properties(0.0, 1.0, b_over_a)
        .expect("set_acoustic_properties");
    medium
}

fn run_plugin(plugin: &mut KzkPlugin, fields: &mut Array4<f64>, grid: &Grid, medium: &dyn Medium) {
    let extra = null_plugin_fields(grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    plugin
        .update(fields, grid, medium, 1.0e-7, 0.0, &mut ctx)
        .expect("update");
}

/// #1431 regression: a 1 MPa plane-wave source is marched at 1 MPa, so the
/// source-plane RMS written back is p₀/√2 in pascals (not the 0.707 of a
/// peak-normalised 1 Pa source).
#[test]
fn source_plane_is_marched_at_physical_amplitude() {
    let grid = small_grid();
    let medium = lossless_water(&grid, 5.0);
    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    let p0 = 1.0e6;
    let mut fields = uniform_fields(&grid, p0);
    run_plugin(&mut plugin, &mut fields, &grid, &medium);

    let expected = p0 / 2.0_f64.sqrt();
    let written = fields[[0, 0, grid.ny / 2, grid.nz / 2]];
    assert!(
        (written - expected).abs() / expected < 1e-9,
        "source-plane RMS {written} Pa, expected {expected} Pa"
    );
}

/// #1431: with the physical amplitude the nonlinear term is live. A lossless
/// 1 MPa, 1 MHz plane wave in water (B/A = 5, β = 3.5) marched 79 mm reaches
/// σ = z/x̄ ≈ 0.52 with x̄ = ρ₀c₀³/(βωp₀) ≈ 0.15 m; its harmonics must follow
/// the Fubini solution Bₙ = 2Jₙ(nσ)/(nσ) (Hamilton & Blackstock 1998 §4.3.2;
/// Aanonsen et al. 1984 eq. 6–7).
#[test]
fn plane_wave_harmonics_follow_fubini() {
    use crate::forward::nonlinear::kzk::{HarmonicConfig, HarmonicTracker};
    use kwavers_physics::analytical::wave::fubini_harmonic_amplitude;

    let grid = Grid::new(80, 8, 8, 1e-3, 1e-3, 1e-3).expect("grid");
    let b_over_a = 5.0;
    let medium = lossless_water(&grid, b_over_a);
    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    let p0 = 1.0e6;
    let mut fields = uniform_fields(&grid, p0);
    run_plugin(&mut plugin, &mut fields, &grid, &medium);

    let config = plugin.config.clone().expect("config");
    let solver = plugin.solver.as_ref().expect("solver");
    let signal = leto::Array1::from_shape_vec([config.nt], solver.get_time_signal(4, 4))
        .expect("signal length");
    let tracker = HarmonicTracker::new(HarmonicConfig {
        frequency: config.frequency,
        sampling_rate: 1.0 / config.dt,
        max_harmonic: 3,
        b_a: b_over_a,
        ..HarmonicConfig::default()
    });
    let analysis = tracker.analyze_harmonics(&signal).expect("analysis");

    let z = (grid.nx - 1) as f64 * config.dz;
    let beta = 1.0 + b_over_a / 2.0;
    let x_bar = config.rho0 * config.c0.powi(3) / (beta * TWO_PI * config.frequency * p0);
    let sigma = z / x_bar;
    assert!(sigma > 0.5 && sigma < 0.55, "σ = {sigma}");
    for (n, tol) in [(1_u32, 0.005), (2, 0.01), (3, 0.01)] {
        let expected = fubini_harmonic_amplitude(n, sigma) * p0;
        let got = analysis.amplitudes[n as usize - 1];
        assert!(
            (got - expected).abs() / expected < tol,
            "harmonic {n}: {got:.4e} Pa vs Fubini {expected:.4e} Pa at σ = {sigma:.3}"
        );
    }
}

/// #1795: the source frequency sets the carrier, the one-period window and
/// the Nyquist bound; it defaults to the medium's reference frequency.
#[test]
fn source_frequency_is_threaded_into_config() {
    let grid = small_grid();
    let medium = lossless_water(&grid, 5.0);

    let mut default_plugin = KzkPlugin::new();
    default_plugin
        .initialize(&grid, &medium)
        .expect("initialize");
    let default_config = default_plugin.config.clone().expect("config");
    let f_ref = kwavers_medium::CoreMedium::reference_frequency(&medium).into_base();
    assert_eq!(default_config.frequency, f_ref);
    assert!((default_config.nt as f64 * default_config.dt * f_ref - 1.0).abs() < 1e-12);

    let f0 = 2.5e6;
    let mut plugin = KzkPlugin::new().with_source_frequency(Frequency::from_base(f0));
    plugin.initialize(&grid, &medium).expect("initialize");
    let config = plugin.config.clone().expect("config");
    assert_eq!(config.frequency, f0);
    assert!((config.nt as f64 * config.dt * f0 - 1.0).abs() < 1e-12);
    assert!(config.dt <= 1.0 / (200.0 * f0));
}

/// #1795: KZKConfig has one transverse spacing, so a grid with dy ≠ dz is
/// rejected instead of marching the z axis with dy.
#[test]
fn anisotropic_transverse_grid_is_rejected() {
    let grid = Grid::new(32, 16, 16, 1e-3, 1e-3, 2e-3).expect("grid");
    let medium = water(&grid);
    let mut plugin = KzkPlugin::new();
    let err = plugin
        .initialize(&grid, &medium)
        .expect_err("dy != dz must be rejected");
    assert!(
        err.to_string().contains("equal transverse spacings"),
        "{err}"
    );
}

/// Source-plane placement: a plane-wave source at therapy x = 10 is KZK
/// plane 0, so plane k is written back at x = 10 + k and the planes upstream
/// of the source are left untouched. A weak (10 Pa) lossless plane wave
/// stays linear, so every downstream plane holds p₀/√2.
#[test]
fn source_away_from_x0_is_written_back_downstream_of_it() {
    let grid = small_grid();
    let medium = lossless_water(&grid, 5.0);
    let mut plugin = KzkPlugin::new();
    plugin.initialize(&grid, &medium).expect("initialize");

    let source_x = 10;
    let p0 = 10.0;
    let mut fields = Array4::<f64>::zeros((1, grid.nx, grid.ny, grid.nz));
    for iy in 0..grid.ny {
        for iz in 0..grid.nz {
            fields[[0, source_x, iy, iz]] = p0;
        }
    }

    let extra = null_plugin_fields(&grid);
    let mut boundary = NullBoundary;
    let mut ctx = make_context(&extra, &mut boundary);
    for step in 0..grid.nx {
        plugin
            .update(
                &mut fields,
                &grid,
                &medium,
                1.0e-7,
                step as f64 * 1.0e-7,
                &mut ctx,
            )
            .expect("update");
    }

    let (cy, cz) = (grid.ny / 2, grid.nz / 2);
    for ix in 0..source_x {
        assert_eq!(
            fields[[0, ix, cy, cz]],
            0.0,
            "plane x = {ix} lies upstream of the source and must be untouched"
        );
    }
    let expected = p0 / 2.0_f64.sqrt();
    for ix in source_x..grid.nx {
        let written = fields[[0, ix, cy, cz]];
        assert!(
            (written - expected).abs() / expected < 1e-6,
            "plane x = {ix}: RMS {written} Pa, expected {expected} Pa"
        );
    }
}

/// A non-finite or non-positive source frequency is rejected at initialize.
#[test]
fn invalid_source_frequency_is_rejected() {
    let grid = small_grid();
    let medium = water(&grid);
    for f in [0.0, -1.0e6, f64::NAN, f64::INFINITY] {
        let mut plugin = KzkPlugin::new().with_source_frequency(Frequency::from_base(f));
        let err = plugin
            .initialize(&grid, &medium)
            .expect_err("invalid frequency must be rejected");
        assert!(err.to_string().contains("finite and positive"), "{err}");
    }
}
