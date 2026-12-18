//! PSTD phase speed of a Gaussian pulse between two sensors (#1883).
//!
//! Formerly `test_gaussian_beam_phase_accuracy`: it had no beam (the pulse is
//! constant across y), ran inside the default 20-cell C-PML with the pulse
//! and both sensors in the layers, and took the integer correlation lag, so
//! any speed from 0.952c to 1.046c passed. Here the line is periodic with no
//! boundary layer, the lag is refined to a sub-step by a parabola through the
//! correlation peak, and the bound is 0.1 % against a true lag of 106.67
//! steps (integer quantisation alone was 0.31 %; the refined lag is within
//! 3e-6 of it).

use super::eigenmode::{seeded_solver, C0};

const N: usize = 64;
const CELLS_PER_WAVELENGTH: f64 = 16.0;
const CFL: f64 = 0.3;
const PULSE_CENTRE: usize = 12;
const SENSOR_1: usize = 24;
const SENSOR_2: usize = 56;

/// Sensor records of a unit Gaussian pulse of width λ/4 (4 cells), and the
/// true lag. The pulse starts three widths before sensor 1, so both records
/// hold it whole, and it is wrapped onto the periodic line so the initial
/// state has no seam.
fn records(speed_scale: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let wavelength = C0 / kwavers_core::constants::numerical::MHZ_TO_HZ;
    let dx = wavelength / CELLS_PER_WAVELENGTH;
    let dt = CFL * dx / C0;
    let width = 0.25 * wavelength;
    let (centre, length) = (PULSE_CENTRE as f64 * dx, N as f64 * dx);
    let mut solver = seeded_solver(N, dx, dt, speed_scale, |x| {
        let offset = (x - centre + 0.5 * length).rem_euclid(length) - 0.5 * length;
        (-(offset / width).powi(2)).exp()
    });
    // The centre travels 56 cells, three widths past sensor 2 and far short
    // of wrapping round to sensor 1.
    let steps = (56.0 / CFL) as usize;
    let (mut first, mut second) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
    for _ in 0..steps {
        solver.step_forward().unwrap();
        first.push(solver.fields.p[[SENSOR_1, 0, 0]]);
        second.push(solver.fields.p[[SENSOR_2, 0, 0]]);
    }
    let lag = (SENSOR_2 - SENSOR_1) as f64 / CFL;
    (first, second, lag)
}

/// Lag of the cross-correlation peak, refined by the vertex of the parabola
/// through the peak and its neighbours.
fn correlation_lag(first: &[f64], second: &[f64]) -> f64 {
    let correlation = |lag: usize| -> f64 {
        first[..first.len() - lag]
            .iter()
            .zip(&second[lag..])
            .map(|(a, b)| a * b)
            .sum()
    };
    let values: Vec<f64> = (0..first.len()).map(correlation).collect();
    let peak = (1..values.len() - 1)
        .max_by(|&a, &b| values[a].total_cmp(&values[b]))
        .unwrap();
    let (l, c, r) = (values[peak - 1], values[peak], values[peak + 1]);
    peak as f64 + 0.5 * (l - r) / (l - 2.0 * c + r)
}

#[test]
fn test_gaussian_pulse_phase_speed() {
    let (first, second, true_lag) = records(1.0);
    let lag = correlation_lag(&first, &second);
    let speed_error = (true_lag / lag - 1.0).abs();
    assert!(
        speed_error < 1e-3,
        "phase speed error {:.3} % (lag {lag:.3} vs {true_lag:.3})",
        100.0 * speed_error
    );
    // The pulse arrives at sensor 2 whole: lossless, no boundary layer, and
    // the time sampling misses the crest by at most 0.15 cells
    // (`1 − e^{−(0.15/4)²}` ≈ 1.4e-3).
    let peak = second.iter().fold(0.0_f64, |m, &p| m.max(p));
    assert!((peak - 1.0).abs() < 2e-3, "peak at sensor 2: {peak}");
}

/// A 1 % sound-speed error moves the lag past the bound.
#[test]
fn pulse_check_detects_a_one_percent_speed_error() {
    for scale in [0.99, 1.01] {
        let (first, second, true_lag) = records(scale);
        let lag = correlation_lag(&first, &second);
        let speed_error = (true_lag / lag - 1.0).abs();
        assert!(speed_error > 1e-3, "c × {scale}: {speed_error:.3e}");
    }
}
