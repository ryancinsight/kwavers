//! End-to-end PAID field-design scenarios (kwavers #1856), following
//! Schoen Jr, Gu & Emelianov, arXiv:2612.23400: the Gaussian-target
//! design-space trends of Fig. 2 and a curved (arc) push target in
//! the configuration class of §4.2, both on the paper's L7-4 array.
//!
//! These tests fail to compile on the tree before this change: the
//! `paid` module does not exist there.
//!
//! The `println!` output carries the scenario scores reported with
//! the change (run with `--nocapture`), hence the allow.
#![allow(clippy::print_stdout)]

use aequitas::systems::si::quantities::{Frequency, Length, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond};
use kwavers_transducer::transducers::phased_array::paid::{
    attainability, attainability_field, effort_amplitude, focal_superposition_initial_guess,
    synthesize_paid, PaidArraySpec, PaidFieldGrid, PaidParameters, PaidSpectrum,
    PropagationOperator,
};

/// L7-4 per Table 1 of the paper: 128 elements, 298 µm pitch,
/// `f_c` = 5.2 MHz; design frequency set per test.
fn l7_4(frequency_hz: f64) -> PaidArraySpec {
    PaidArraySpec {
        element_count: 128,
        pitch: Length::from_unit::<Meter>(298e-6),
        element_width: Length::from_unit::<Meter>(298e-6),
        sub_elements: 15,
        frequency: Frequency::from_unit::<Hertz>(frequency_hz),
        sound_speed: Velocity::from_unit::<MeterPerSecond>(1500.0),
    }
}

fn grid(x0: f64, z0: f64, spacing: f64, nx: usize, nz: usize) -> PaidFieldGrid {
    PaidFieldGrid {
        origin_x: Length::from_unit::<Meter>(x0),
        origin_z: Length::from_unit::<Meter>(z0),
        spacing: Length::from_unit::<Meter>(spacing),
        nx,
        nz,
    }
}

/// Fig. 2 design-space behaviour (§4.1 of the paper). The paper's
/// claims are paired-point comparisons, not monotone laws: cases
/// A/B share attainability but differ substantially in effort
/// because B leans on higher-order modes with small singular
/// values, and in cases C/D the elongated target C has higher
/// attainability than the compact focal spot D at comparable
/// effort. The assertions below are the counterparts of those two
/// claims for circular Gaussian targets at theta = 0 (the paper's
/// elliptical targets' minor-axis width is given only in the
/// figure, not the text, so circles are the text-reproducible
/// case): the compact 1-lambda spot is less attainable than the
/// 5-lambda target, and its effort is concentrated in the weak
/// modes (sigma_n < sigma_max / 10), as in Fig. 2(d).
#[test]
fn gaussian_targets_follow_the_paper_design_trends() {
    let spec = l7_4(5.0e6);
    let design_grid = grid(-12e-3, 13e-3, 250e-6, 97, 97);
    let op = PropagationOperator::build(&spec, &design_grid).expect("operator");
    let spectrum = PaidSpectrum::compute(&op).expect("spectrum");
    let lambda = 1500.0 / 5.0e6;
    let points = design_grid.points();
    let gaussian = |sigma: f64| -> Vec<f64> {
        points
            .iter()
            .map(|p| {
                let dx = p[0] / sigma;
                let dz = (p[1] - 25e-3) / sigma;
                (-0.5 * (dx * dx + dz * dz)).exp()
            })
            .collect()
    };
    // Weak-mode share of the effort of the attainability-phased
    // target, via the per-mode contributions of Fig. 2(d).
    let weak_share = |amplitude: &[f64]| -> f64 {
        let phased = attainability_field(&op, &spectrum, amplitude).expect("phased target");
        let contributions = spectrum.effort_contributions(&op, &phased);
        let sigmas = spectrum.singular_values();
        let threshold = sigmas[0] / 10.0;
        let weak: f64 = contributions
            .iter()
            .zip(sigmas)
            .filter(|(_, sigma)| **sigma < threshold)
            .map(|(c, _)| c)
            .sum();
        let total: f64 = contributions.iter().sum();
        weak / total
    };
    let narrow = gaussian(lambda);
    let wide = gaussian(5.0 * lambda);
    let eta_narrow = attainability(&op, &spectrum, &narrow).expect("eta narrow");
    let eta_wide = attainability(&op, &spectrum, &wide).expect("eta wide");
    let effort_narrow = effort_amplitude(&op, &spectrum, &narrow).expect("E narrow");
    let effort_wide = effort_amplitude(&op, &spectrum, &wide).expect("E wide");
    let share_narrow = weak_share(&narrow);
    let share_wide = weak_share(&wide);
    println!(
        "Fig.2-class Gaussians @5 MHz, depth 25 mm: \
         eta(1 lambda) = {eta_narrow:.6}, eta(5 lambda) = {eta_wide:.6}, \
         E(1 lambda) = {effort_narrow:.6e}, E(5 lambda) = {effort_wide:.6e}, \
         weak-mode effort share = {share_narrow:.4} (1 lambda) vs {share_wide:.4} (5 lambda), \
         retained modes = {}",
        spectrum.retained_modes()
    );
    assert!(
        eta_wide > eta_narrow,
        "compact spot must be less attainable (paper cases C/D): {eta_wide} vs {eta_narrow}"
    );
    assert!(effort_narrow.is_finite() && effort_narrow > 0.0);
    assert!(effort_wide.is_finite() && effort_wide > 0.0);
    assert!(
        share_narrow > share_wide,
        "narrow target's effort must lean harder on weak modes (paper Fig. 2(d)): \
         {share_narrow} vs {share_wide}"
    );
    assert!(eta_narrow > 0.0 && eta_wide < 1.0);
}

/// Curved-push design in the §4.2 configuration class: L7-4 at its
/// 5.2 MHz centre frequency, an arc target of radius 11 mm spanning
/// 120 degrees (inside the paper's R = 7.5–15 mm, Theta = 90–150 deg
/// sweep), centre of curvature at (0, 35 mm) — the shear-wave focus
/// of the design. The target band's half-width is one wavelength,
/// the push's own diffraction scale (the paper draws its targets as
/// bands; no width is stated in the text). Scores the target with
/// eta/E and synthesizes the drives with the paper's Algorithm 1
/// and Table S-1.1 parameters, with the iteration cap reduced from
/// the paper's 10^4 to 2000 for test runtime (the stopping
/// tolerance is unchanged; a separate 10^4-iteration run is reported
/// in the deliverable and also did not meet the tolerance).
#[test]
fn curved_push_target_design_scores() {
    let spec = l7_4(5.2e6);
    let design_grid = grid(-20e-3, 4e-3, 250e-6, 161, 161);
    let op = PropagationOperator::build(&spec, &design_grid).expect("operator");
    let spectrum = PaidSpectrum::compute(&op).expect("spectrum");

    let radius = 11e-3;
    let centre = [0.0, 35e-3];
    let half_angle = 60.0_f64.to_radians();
    let lambda = 1500.0 / 5.2e6;
    let distance_to_arc = |p: [f64; 2]| -> f64 {
        let d = [p[0] - centre[0], p[1] - centre[1]];
        let radial = (d[0] * d[0] + d[1] * d[1]).sqrt();
        // Angle from the downward vertical (toward the array).
        let angle = d[0].atan2(-d[1]);
        if angle.abs() <= half_angle {
            (radial - radius).abs()
        } else {
            let end_sign = angle.signum();
            let end = [
                centre[0] + radius * (end_sign * half_angle).sin(),
                centre[1] - radius * (end_sign * half_angle).cos(),
            ];
            ((p[0] - end[0]).powi(2) + (p[1] - end[1]).powi(2)).sqrt()
        }
    };
    let points = design_grid.points();
    let amplitude: Vec<f64> = points
        .iter()
        .map(|p| {
            if distance_to_arc(*p) <= lambda {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let on_target = amplitude.iter().filter(|a| **a > 0.0).count();
    assert!(on_target > 0, "arc target must cover grid points");

    let eta = attainability(&op, &spectrum, &amplitude).expect("eta");
    let effort = effort_amplitude(&op, &spectrum, &amplitude).expect("effort");
    assert!(eta > 0.0 && eta < 1.0, "eta = {eta}");
    assert!(effort.is_finite() && effort > 0.0, "effort = {effort}");

    // Centerline = the arc itself, sampled at the paper's 400 um.
    let arc_length = radius * 2.0 * half_angle;
    let samples = (arc_length / 400e-6).ceil() as usize;
    let centerline: Vec<[f64; 2]> = (0..=samples)
        .map(|i| {
            let theta = -half_angle + 2.0 * half_angle * (i as f64 / samples as f64);
            [
                centre[0] + radius * theta.sin(),
                centre[1] - radius * theta.cos(),
            ]
        })
        .collect();
    let weights = vec![1.0; centerline.len()];
    let guess = focal_superposition_initial_guess(&spec, &centerline, &weights, 1.0)
        .expect("initial guess");

    let mut params = PaidParameters::paper();
    params.max_iterations = 2000;
    let design = synthesize_paid(&op, &amplitude, &guess, &params).expect("design");

    // The quantity Algorithm 1 provably decreases is the S-1.6
    // objective (recomputed here independently, with each field's
    // own current phase) — not the raw amplitude residual, which the
    // objective's w_bg-weighted complex residual and uniformity term
    // do not minimize. Assert the objective decrease and report both
    // residuals.
    let objective_initial = paid_objective(&op, &amplitude, &guess, &guess);
    let objective_final = paid_objective(&op, &amplitude, &design.drives, &guess);
    let guess_residual = amplitude_residual(&op, &amplitude, &guess);
    let magnitudes: Vec<f64> = design.drives.iter().map(|u| u.norm()).collect();
    let peak = magnitudes.iter().copied().fold(0.0_f64, f64::max);
    let mean = magnitudes.iter().sum::<f64>() / magnitudes.len() as f64;
    println!(
        "Curved push (R = 11 mm, Theta = 120 deg, L7-4 @ 5.2 MHz): \
         on-target points = {on_target}, eta = {eta:.6}, E = {effort:.6e}, \
         retained modes = {}, S-1.6 objective = {objective_initial:.6e} -> {objective_final:.6e}, \
         initial amplitude residual = {guess_residual:.6}, \
         design amplitude residual = {:.6}, iterations = {}, converged = {}, \
         peak |u| = {peak:.6e}, mean |u| = {mean:.6e}",
        spectrum.retained_modes(),
        design.amplitude_residual,
        design.iterations,
        design.converged,
    );
    assert!(design.drives.iter().all(|u| u.norm().is_finite()));
    assert!(
        objective_final < objective_initial,
        "S-1.6 objective must decrease: {objective_initial} -> {objective_final}"
    );
}

/// Relative amplitude residual `|| |H u| - a_t || / ||a_t||`.
fn amplitude_residual(
    op: &PropagationOperator,
    amplitude: &[f64],
    drives: &[eunomia::Complex<f64>],
) -> f64 {
    let field = op.field(drives);
    let target_norm: f64 = amplitude.iter().map(|a| a * a).sum::<f64>().sqrt();
    field
        .iter()
        .zip(amplitude)
        .map(|(p, a)| {
            let d = p.norm() - a;
            d * d
        })
        .sum::<f64>()
        .sqrt()
        / target_norm
}

/// The S-1.6 objective at drives `u`, with the target phase taken
/// from the field `H u` itself (Eq. S-1.5) and the Table S-1.1
/// weights — an independent recomputation used to check the
/// synthesis.
fn paid_objective(
    op: &PropagationOperator,
    amplitude: &[f64],
    drives: &[eunomia::Complex<f64>],
    initial: &[eunomia::Complex<f64>],
) -> f64 {
    let params = PaidParameters::paper();
    let field = op.field(drives);
    let phased: Vec<eunomia::Complex<f64>> = field
        .iter()
        .zip(amplitude)
        .map(|(p, a)| {
            let phase = p.arg();
            eunomia::Complex::new(a * phase.cos(), a * phase.sin())
        })
        .collect();
    let on: Vec<usize> = (0..amplitude.len())
        .filter(|&m| amplitude[m] > 0.0)
        .collect();
    let mut total = 0.0;
    for m in 0..amplitude.len() {
        let w = if amplitude[m] > 0.0 {
            1.0
        } else {
            params.background_weight
        };
        total += w * (field[m] - phased[m]).norm_sqr();
    }
    if !on.is_empty() {
        let mean_field: eunomia::Complex<f64> =
            on.iter().map(|&m| field[m]).sum::<eunomia::Complex<f64>>() / on.len() as f64;
        let mean_target: eunomia::Complex<f64> =
            on.iter().map(|&m| phased[m]).sum::<eunomia::Complex<f64>>() / on.len() as f64;
        for &m in &on {
            total += params.lambda_var
                * ((field[m] - mean_field) - (phased[m] - mean_target)).norm_sqr();
        }
    }
    let mut du = 0.0;
    for n in 0..drives.len() {
        let mut row = drives[n] * 2.0;
        if n > 0 {
            row -= drives[n - 1];
        }
        if n + 1 < drives.len() {
            row -= drives[n + 1];
        }
        du += (drives[n].conj() * row).re;
    }
    total
        + params.lambda_smooth * du
        + params.lambda_init
            * drives
                .iter()
                .zip(initial)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
}
