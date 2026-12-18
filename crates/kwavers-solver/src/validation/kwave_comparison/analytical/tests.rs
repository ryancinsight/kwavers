use std::f64::consts::PI;

use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_grid::Grid;

use super::{GaussianBeam, KwaveAnalyticalPlaneWave, KwaveErrorMetrics, SphericalWave};

#[test]
fn test_plane_wave_creation() {
    let wave =
        KwaveAnalyticalPlaneWave::new(1e5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, [1.0, 0.0, 0.0], 0.0)
            .unwrap();
    assert_eq!(wave.amplitude, 1e5);
    assert_eq!(wave.frequency, MHZ_TO_HZ);
    assert!((wave.wavelength() - 1.5e-3).abs() < 1e-10);
}

#[test]
fn test_plane_wave_direction_normalization() {
    let wave =
        KwaveAnalyticalPlaneWave::new(1e5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, [3.0, 4.0, 0.0], 0.0)
            .unwrap();
    let norm =
        (wave.direction[0].powi(2) + wave.direction[1].powi(2) + wave.direction[2].powi(2)).sqrt();
    assert!((norm - 1.0).abs() < 1e-10);
}

#[test]
fn test_plane_wave_pressure_temporal_periodicity() {
    let wave =
        KwaveAnalyticalPlaneWave::new(1e5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, [1.0, 0.0, 0.0], 0.0)
            .unwrap();
    let period = 1.0 / wave.frequency;
    let p1 = wave.pressure(0.0, 0.0, 0.0, 0.0);
    let p2 = wave.pressure(0.0, 0.0, 0.0, period);
    let relative_error = (p1 - p2).abs() / wave.amplitude.max(1e-12);
    assert!(
        relative_error < 1e-12,
        "Temporal periodicity violated: p(t=0)={}, p(t=T)={}, relative_error={}",
        p1,
        p2,
        relative_error
    );
}

#[test]
fn test_gaussian_beam_paraxial_check() {
    assert!(GaussianBeam::new(1e5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, 1e-3, 0.0).is_err());
    assert!(GaussianBeam::new(1e5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, 5e-3, 0.0).is_ok());
}

#[test]
fn test_gaussian_beam_rayleigh_range() {
    let beam = GaussianBeam::new(1e5, 2.0 * MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, 5e-3, 0.0).unwrap();
    let wavelength = beam.sound_speed / beam.frequency;
    let z_r = PI * beam.waist_radius.powi(2) / wavelength;
    assert!((beam.rayleigh_range() - z_r).abs() < 1e-10);
}

#[test]
fn test_gaussian_beam_width_at_rayleigh() {
    let beam = GaussianBeam::new(1e5, 2.0 * MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, 5e-3, 0.0).unwrap();
    let z_r = beam.rayleigh_range();
    let w_at_zr = beam.beam_width(z_r);
    assert!((w_at_zr / beam.waist_radius - 2.0f64.sqrt()).abs() < 1e-10);
}

#[test]
fn test_spherical_wave_geometric_spreading() {
    let wave =
        SphericalWave::new(1e3, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, [0.0, 0.0, 0.0], 0.0).unwrap();
    let r1 = 0.01;
    let r2 = 0.02;
    let p1 = wave.pressure(r1, 0.0, 0.0, 0.0);
    let p2 = wave.pressure(r2, 0.0, 0.0, 0.0);
    let ratio = (p1 * r1).abs() / (p2 * r2).abs();
    assert!((ratio - 1.0).abs() < 0.1);
}

#[test]
fn test_error_metrics_perfect_match() {
    let grid = Grid::new(32, 32, 32, 1e-3, 1e-3, 1e-3).unwrap();
    let wave =
        KwaveAnalyticalPlaneWave::new(1e5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, [1.0, 0.0, 0.0], 0.0)
            .unwrap();
    let field1 = wave.pressure_field(&grid, 0.0);
    let field2 = wave.pressure_field(&grid, 0.0);
    let metrics = KwaveErrorMetrics::compute(field1.view(), field2.view());
    assert!(metrics.l2_error < 1e-10);
    assert!(metrics.linf_error < 1e-10);
    assert!(metrics.phase_error < 1e-10);
    assert!((metrics.correlation - 1.0).abs() < 1e-10);
    assert!(metrics.meets_acceptance_criteria());
}

#[test]
fn test_error_metrics_phase_shifted() {
    let grid = Grid::new(32, 32, 32, 1e-3, 1e-3, 1e-3).unwrap();
    let wave1 =
        KwaveAnalyticalPlaneWave::new(1e5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, [1.0, 0.0, 0.0], 0.0)
            .unwrap();
    let wave2 = KwaveAnalyticalPlaneWave::new(
        1e5,
        MHZ_TO_HZ,
        SOUND_SPEED_WATER_SIM,
        [1.0, 0.0, 0.0],
        PI / 4.0,
    )
    .unwrap();
    let field1 = wave1.pressure_field(&grid, 0.0);
    let field2 = wave2.pressure_field(&grid, 0.0);
    let metrics = KwaveErrorMetrics::compute(field1.view(), field2.view());
    assert!(metrics.phase_error > 0.1);
    assert!(!metrics.meets_acceptance_criteria());
}

/// 1 MHz in water with w₀ = 5 mm (z_R ≈ 52.4 mm), waist at z = 10 mm: the
/// configuration of #1882's oracle.
fn reference_beam() -> GaussianBeam {
    GaussianBeam::new(1.0, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM, 5e-3, 10e-3).unwrap()
}

/// Complex field `u = A e^{iφ}` from two real snapshots:
/// `p(0) = A sin φ` and `p(T/4) = −A cos φ`.
fn complex_field(beam: &GaussianBeam, x: f64, y: f64, z: f64) -> (f64, f64) {
    let quarter = 0.25 / beam.frequency;
    (
        -beam.pressure(x, y, z, quarter),
        beam.pressure(x, y, z, 0.0),
    )
}

/// **Regression (#1882): the reference solves the paraxial wave equation.**
///
/// With the Gouy phase added and no curvature term the envelope
/// `a = u·e^{−ikz}` left a relative residual of 2.29 at (2, 1, z_R) mm; the
/// textbook beam leaves ~1e-6 (finite differences).
#[test]
fn gaussian_beam_satisfies_the_paraxial_equation_off_the_waist() {
    let beam = reference_beam();
    let k = beam.paraxial().wave_number();
    let z_r = beam.rayleigh_range();
    let envelope = |x: f64, y: f64, z: f64| {
        let (re, im) = complex_field(&beam, x, y, z);
        let (c, s) = (
            (k * (z - beam.focal_z)).cos(),
            (k * (z - beam.focal_z)).sin(),
        );
        (re * c + im * s, im * c - re * s)
    };
    for z_rel in [0.5 * z_r, z_r, 2.0 * z_r] {
        let (x, y, z) = (2e-3, 1e-3, beam.focal_z + z_rel);
        let h = 2e-5;
        let a = envelope(x, y, z);
        let second = |dx: f64, dy: f64| {
            let (p, m) = (envelope(x + dx, y + dy, z), envelope(x - dx, y - dy, z));
            (
                (p.0 - 2.0 * a.0 + m.0) / (h * h),
                (p.1 - 2.0 * a.1 + m.1) / (h * h),
            )
        };
        let (lx, ly) = (second(h, 0.0), second(0.0, h));
        let lap = (lx.0 + ly.0, lx.1 + ly.1);
        let (zp, zm) = (envelope(x, y, z + h), envelope(x, y, z - h));
        let dz = ((zp.0 - zm.0) / (2.0 * h), (zp.1 - zm.1) / (2.0 * h));
        // ∇⊥²a + 2ik·∂a/∂z, with 2ik·(dz.0 + i dz.1) = (−2k dz.1, 2k dz.0).
        let residual = (lap.0 - 2.0 * k * dz.1, lap.1 + 2.0 * k * dz.0);
        let relative = residual.0.hypot(residual.1) / lap.0.hypot(lap.1);
        assert!(
            relative < 1e-3,
            "z = {z_rel:.3e}: relative residual {relative:.3e}"
        );
    }
}

/// The on-axis phase lags `kz` by the Gouy phase: at `z = z_R` the field is
/// `(1/√2)·sin(k z_R − ωt − π/4)`.
#[test]
fn gaussian_beam_gouy_phase_is_a_lag() {
    let beam = reference_beam();
    let z_r = beam.rayleigh_range();
    let k = beam.paraxial().wave_number();
    let (re, im) = complex_field(&beam, 0.0, 0.0, beam.focal_z + z_r);
    let expected = k * z_r - std::f64::consts::FRAC_PI_4;
    let (er, ei) = (expected.cos(), expected.sin());
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    assert!((re - scale * er).abs() < 1e-9 && (im - scale * ei).abs() < 1e-9);
}

/// The validation reference and `GaussianSource` (fixed in #1274) are one
/// beam: the source's mask with phase offset −π/2 is `pressure(·, t = 0)`.
#[test]
fn gaussian_beam_matches_gaussian_source() {
    use kwavers_source::{GaussianConfig, GaussianSource, Source};
    use std::sync::Arc;
    let beam = reference_beam();
    let source = GaussianSource::new(
        GaussianConfig {
            focal_point: (0.0, 0.0, beam.focal_z),
            waist_radius: beam.waist_radius,
            wavelength: beam.sound_speed / beam.frequency,
            direction: (0.0, 0.0, 1.0),
            phase: -std::f64::consts::FRAC_PI_2,
            ..GaussianConfig::default()
        },
        Arc::new(kwavers_signal::NullSignal::new()),
    );
    let grid = Grid::new(4, 4, 4, 2e-3, 2e-3, 2e-2).unwrap();
    let mask = source.create_mask(&grid);
    for ((i, j, k), &value) in (0..4)
        .flat_map(|i| (0..4).flat_map(move |j| (0..4).map(move |k| (i, j, k))))
        .zip(mask.iter())
    {
        let (x, y, z) = grid.coords(i, j, k);
        let reference = beam.pressure(x, y, z, 0.0);
        assert!(
            (value - reference).abs() < 1e-12,
            "[{i}, {j}, {k}]: {value} vs {reference}"
        );
    }
}
