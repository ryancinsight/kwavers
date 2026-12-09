use super::{splat_gain, splat_lambda, SplatCalibrationContext, SplatCoefficients, SplatMaterial};
use kwavers_grid::operators::DenseTable;

/// Grid wavenumber vector at frequency `f` along unit direction `n`,
/// at the **physical** wavenumber (see module docs).
pub(super) fn theta_at(
    ctx: &SplatCalibrationContext,
    material: &SplatMaterial,
    f: f64,
    n: &[f64],
) -> Vec<f64> {
    let ppw = ctx.ppw_at(material.sound_speed, f);
    let k = 2.0 * std::f64::consts::PI / ppw;
    n.iter().map(|ni| k * ni).collect()
}

/// Design direction of the two-coefficient solve: 22.5° in 2D (paper
/// §4.4); the body diagonal in 3D (the paper does not state a 3D
/// design direction — Stage 3 assumption, recorded in the replica
/// report).
pub(super) fn design_direction(dimension: usize) -> Vec<f64> {
    match dimension {
        2 => {
            let a = std::f64::consts::PI / 8.0;
            vec![a.cos(), a.sin()]
        }
        _ => vec![1.0 / 3.0_f64.sqrt(); 3],
    }
}

/// Angular sampling for the band × angle fits and scoring: the full
/// quadrant in 2D, the full octant in 3D (the paper's measures).
pub(super) fn sample_directions(dimension: usize, n: usize) -> DenseTable {
    let mut out = DenseTable::zeros(0, dimension);
    if dimension == 2 {
        for i in 0..n {
            let a = (i as f64) / ((n - 1) as f64) * std::f64::consts::FRAC_PI_2;
            out.push_row(&[a.cos(), a.sin()])
                .expect("invariant: 2D direction rows match the table width");
        }
    } else {
        for i in 0..n {
            for j in 0..n {
                let th = (i as f64) / ((n - 1) as f64) * std::f64::consts::FRAC_PI_2;
                let ph = (j as f64) / ((n - 1) as f64) * std::f64::consts::FRAC_PI_2;
                out.push_row(&[th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()])
                    .expect("invariant: 3D direction rows match the table width");
            }
        }
        // symmetry-special directions
        let s2 = 1.0 / 2.0_f64.sqrt();
        let s3 = 1.0 / 3.0_f64.sqrt();
        for row in [[1.0, 0.0, 0.0], [s2, s2, 0.0], [s3, s3, s3]] {
            out.push_row(&row)
                .expect("invariant: special rows match the table width");
        }
    }
    out
}

/// Frequency samples across the band (geometric ladder, endpoints
/// included).
pub(super) fn sample_frequencies(ctx: &SplatCalibrationContext, n: usize) -> Vec<f64> {
    let ratio = (ctx.band_max_hz / ctx.band_min_hz).ln();
    (0..n)
        .map(|i| ctx.band_min_hz * (ratio * (i as f64) / ((n - 1) as f64)).exp())
        .collect()
}

/// Relative `α` error of a gain value at one sample:
/// `ln G / (2 ln T) − 1`, with `ln T = −(−ln T)`.
pub(super) fn rel_error(gain: f64, minus_ln_t: f64) -> f64 {
    gain.ln() / (-2.0 * minus_ln_t) - 1.0
}

/// The raw two-coefficient solve (paper Eq. (26)): match `G = T²` at
/// the two band edges along the design direction. No regime guard —
/// [`calibrate_splat`] applies the guard; this unchecked form exists
/// so the stability ceiling itself (the `Ã(y)` crossing) can be
/// evaluated and tested.
#[must_use]
pub fn splat_two_coefficient_unchecked(
    ctx: &SplatCalibrationContext,
    material: &SplatMaterial,
) -> (f64, f64) {
    let n = design_direction(ctx.dimension);
    let th_lo = theta_at(ctx, material, ctx.band_min_hz, &n);
    let th_hi = theta_at(ctx, material, ctx.band_max_hz, &n);
    let l_lo = splat_lambda(&th_lo);
    let l_hi = splat_lambda(&th_hi);
    let t2_lo = (-2.0 * material.minus_ln_t(ctx, ctx.band_min_hz)).exp();
    let t2_hi = (-2.0 * material.minus_ln_t(ctx, ctx.band_max_hz)).exp();
    // [1 L_lo; 1 L_hi] [Ã; a2] = [T²_lo; T²_hi]
    let a2 = (t2_hi - t2_lo) / (l_hi - l_lo);
    let a_tilde = t2_lo - a2 * l_lo;
    (a_tilde, a2)
}

/// Worst relative `α` error of a coefficient set over the band at
/// one direction.
pub(super) fn worst_error_at_direction(
    ctx: &SplatCalibrationContext,
    material: &SplatMaterial,
    coeffs: &SplatCoefficients,
    n: &[f64],
    n_freq: usize,
) -> f64 {
    let mut worst = 0.0f64;
    for f in sample_frequencies(ctx, n_freq) {
        let th = theta_at(ctx, material, f, n);
        let e = rel_error(splat_gain(coeffs, &th), material.minus_ln_t(ctx, f)).abs();
        if e > worst {
            worst = e;
        }
    }
    worst
}

/// Worst relative `α` error over band × angle (the B2 measure).
#[must_use]
pub fn splat_worst_in_band_error(
    ctx: &SplatCalibrationContext,
    material: &SplatMaterial,
    coeffs: &SplatCoefficients,
) -> f64 {
    let mut worst = 0.0f64;
    let dirs = sample_directions(ctx.dimension, 25);
    for n in dirs.iter_rows() {
        let e = worst_error_at_direction(ctx, material, coeffs, n, 41);
        if e > worst {
            worst = e;
        }
    }
    worst
}
