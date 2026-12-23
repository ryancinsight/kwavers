use super::sample::{
    design_direction, rel_error, sample_directions, sample_frequencies, theta_at,
    worst_error_at_direction,
};
use super::{
    splat_lambda, splat_lambda_d, splat_two_coefficient_unchecked, splat_worst_in_band_error,
    SplatCalibrationContext, SplatCoefficients, SplatMaterial, SplatVariant,
};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::operators::DenseTable;
use kwavers_math::numerics::dense_solve::solve_in_place;

/// Assemble the fit samples for a basis of `k` columns
/// (columns: 1, Λ, Λ², Λ_d — truncated to the variant's set).
fn fit_samples(
    ctx: &SplatCalibrationContext,
    material: &SplatMaterial,
    columns: &[usize],
) -> Vec<(Vec<f64>, f64)> {
    let mut out = Vec::new();
    for f in sample_frequencies(ctx, 25) {
        let m = material.minus_ln_t(ctx, f);
        let dirs = sample_directions(ctx.dimension, 13);
        for n in dirs.iter_rows() {
            let th = theta_at(ctx, material, f, n);
            let lam = splat_lambda(&th);
            let full = [1.0, lam, lam * lam, splat_lambda_d(&th)];
            out.push((columns.iter().map(|&c| full[c]).collect(), m));
        }
    }
    out
}

/// Solve a small dense least-squares system, reusing the workspace's
/// single Gaussian-elimination routine. Returns `None` when the system
/// is not square or is (numerically) singular.
fn solve_dense(a: &mut DenseTable, b: &mut [f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if a.rows() != n || a.cols() != n {
        return None;
    }
    solve_in_place(a.as_mut_slice(), b, n, "SPLAT least-squares system").ok()?;
    Some(b.to_vec())
}

/// Weighted least squares of `G` against `T²` in the relative-error
/// metric: rows scaled by `1 / (2·m·T²)` so the residual approximates
/// the relative `α` error.
fn weighted_ls(samples: &[(Vec<f64>, f64)], weights: &[f64]) -> Option<Vec<f64>> {
    let k = samples[0].0.len();
    let mut ata = DenseTable::zeros(k, k);
    let mut atb = vec![0.0; k];
    for (idx, (basis, m)) in samples.iter().enumerate() {
        let t2 = (-2.0 * m).exp();
        let inv_denom = 1.0 / (2.0 * m * t2);
        let w = weights[idx] * inv_denom * inv_denom;
        for i in 0..k {
            atb[i] += w * basis[i] * t2;
            for j in 0..k {
                ata.add(i, j, w * basis[i] * basis[j]);
            }
        }
    }
    solve_dense(&mut ata, &mut atb)
}

/// Chebyshev-style fit of the relative `α` error over the samples:
/// Gauss–Newton on the exact log error with Lawson reweighting,
/// seeded from the weighted least-squares solution and keeping the
/// best-scoring iterate. Deterministic; no external solver.
fn minimax_fit(samples: &[(Vec<f64>, f64)], k: usize) -> Option<Vec<f64>> {
    let n = samples.len();
    let mut weights = vec![1.0; n];
    let mut x = weighted_ls(samples, &weights)?;
    let score = |x: &[f64]| -> f64 {
        samples
            .iter()
            .map(|(basis, m)| {
                let g: f64 = basis.iter().zip(x).map(|(b, xi)| b * xi).sum();
                if g > 0.0 {
                    rel_error(g, *m).abs()
                } else {
                    f64::INFINITY
                }
            })
            .fold(0.0, f64::max)
    };
    let mut best = x.clone();
    let mut best_score = score(&x);
    for _ in 0..60 {
        // Lawson weights from the current errors.
        let errs: Vec<f64> = samples
            .iter()
            .map(|(basis, m)| {
                let g: f64 = basis.iter().zip(&x).map(|(b, xi)| b * xi).sum();
                if g > 0.0 {
                    rel_error(g, *m).abs()
                } else {
                    1.0
                }
            })
            .collect();
        let emax = errs.iter().copied().fold(0.0, f64::max);
        if emax <= 0.0 {
            break;
        }
        for (w, e) in weights.iter_mut().zip(&errs) {
            *w *= 0.25 + e / emax;
        }
        let wsum: f64 = weights.iter().sum();
        for w in weights.iter_mut() {
            *w *= (n as f64) / wsum;
        }
        // Gauss–Newton step on e_i(x) = ln(b_i·x) / (−2 m_i) − 1,
        // de_i/dx = b_i / (G_i · (−2 m_i)).
        let mut ata = DenseTable::zeros(k, k);
        let mut atb = vec![0.0; k];
        for (idx, (basis, m)) in samples.iter().enumerate() {
            let g: f64 = basis.iter().zip(&x).map(|(b, xi)| b * xi).sum();
            if g <= 0.0 {
                continue;
            }
            let e = rel_error(g, *m);
            let denom = g * (-2.0 * m);
            let w = weights[idx];
            for i in 0..k {
                let ji = basis[i] / denom;
                atb[i] -= w * ji * e;
                for j in 0..k {
                    ata.add(i, j, w * ji * (basis[j] / denom));
                }
            }
        }
        let Some(delta) = solve_dense(&mut ata, &mut atb) else {
            break;
        };
        // Damped update: keep the step inside the positive-gain cone.
        let mut step = 1.0;
        let mut improved = false;
        while step > 1e-3 {
            let cand: Vec<f64> = x.iter().zip(&delta).map(|(xi, d)| xi + step * d).collect();
            let s = score(&cand);
            if s < best_score {
                best = cand.clone();
                best_score = s;
                x = cand;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            // Accept the least-squares reweight as the next seed.
            match weighted_ls(samples, &weights) {
                Some(nx) => {
                    let s = score(&nx);
                    if s < best_score {
                        best = nx.clone();
                        best_score = s;
                    }
                    x = nx;
                }
                None => break,
            }
        }
    }
    Some(best)
}

/// Brillouin-zone samples for the four-coefficient `G ∈ [0, 1]`
/// constraint: full grids of θ vectors (Λ, Λ_d evaluated directly).
pub(super) fn brillouin_samples(dimension: usize, n: usize) -> Vec<[f64; 4]> {
    let mut out = Vec::new();
    let axis: Vec<f64> = (0..n)
        .map(|i| std::f64::consts::PI * (i as f64) / ((n - 1) as f64))
        .collect();
    if dimension == 2 {
        for &t0 in &axis {
            for &t1 in &axis {
                let th = [t0, t1];
                let lam = splat_lambda(&th);
                out.push([1.0, lam, lam * lam, splat_lambda_d(&th)]);
            }
        }
    } else {
        for &t0 in &axis {
            for &t1 in &axis {
                for &t2 in &axis {
                    let th = [t0, t1, t2];
                    let lam = splat_lambda(&th);
                    out.push([1.0, lam, lam * lam, splat_lambda_d(&th)]);
                }
            }
        }
    }
    out
}

/// Fit the constrained four-coefficient form: minimax over
/// band × angle, with `G ∈ [0, 1]` over the Brillouin zone enforced
/// by penalty rows at violating samples, iterated.
fn four_coefficient_fit(
    ctx: &SplatCalibrationContext,
    material: &SplatMaterial,
) -> KwaversResult<SplatCoefficients> {
    let columns = [0usize, 1, 2, 3];
    let samples = fit_samples(ctx, material, &columns);
    let sample_refs: Vec<(Vec<f64>, f64)> = samples;
    let mut x = minimax_fit(&sample_refs, 4).ok_or_else(|| {
        KwaversError::InvalidInput("SPLAT four-coefficient fit failed to converge".to_owned())
    })?;
    let bz = brillouin_samples(ctx.dimension, 17);
    for _ in 0..8 {
        let violations: Vec<[f64; 4]> = bz
            .iter()
            .filter(|row| {
                let g: f64 = row.iter().zip(&x).map(|(b, xi)| b * xi).sum();
                !(0.0..=1.0).contains(&g)
            })
            .copied()
            .collect();
        if violations.is_empty() {
            break;
        }
        // Penalty rows: pull violating G values back to the nearest
        // bound, weighted heavily in a plain LS sense, mixed with a
        // re-run of the minimax fit biased by those rows appended as
        // near-exact constraints is overkill; instead do a projected
        // correction: solve LS on (band samples at T²) + (violation
        // rows at clamped targets) and keep it only if the band score
        // does not degrade beyond the paper bound path — the loop
        // re-scores via the caller's final verification.
        let mut ata = DenseTable::zeros(4, 4);
        let mut atb = vec![0.0; 4];
        for (basis, m) in &sample_refs {
            let t2 = (-2.0 * m).exp();
            for i in 0..4 {
                atb[i] += basis[i] * t2;
                for j in 0..4 {
                    ata.add(i, j, basis[i] * basis[j]);
                }
            }
        }
        let w = 50.0 * (sample_refs.len() as f64);
        for row in &violations {
            let g: f64 = row.iter().zip(&x).map(|(b, xi)| b * xi).sum();
            let target = g.clamp(0.0, 1.0);
            for i in 0..4 {
                atb[i] += w * row[i] * target;
                for j in 0..4 {
                    ata.add(i, j, w * row[i] * row[j]);
                }
            }
        }
        let Some(nx) = solve_dense(&mut ata, &mut atb) else {
            break;
        };
        x = nx;
    }
    // Final verification of the constraint over the zone.
    let worst_violation = bz
        .iter()
        .map(|row| {
            let g: f64 = row.iter().zip(&x).map(|(b, xi)| b * xi).sum();
            if g < 0.0 {
                -g
            } else if g > 1.0 {
                g - 1.0
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max);
    if worst_violation > 1e-9 {
        return Err(KwaversError::InvalidInput(format!(
            "SPLAT four-coefficient fit could not hold G in [0, 1] over the \
             Brillouin zone (worst violation {worst_violation:e}); the \
             operating point is outside the validated regime"
        )));
    }
    let mut coeffs = SplatCoefficients {
        a_tilde: x[0],
        a2: x[1],
        a4: x[2],
        a_d2: x[3],
        variant: SplatVariant::FourCoefficient,
        worst_in_band_rel_error: 0.0,
    };
    coeffs.worst_in_band_rel_error = splat_worst_in_band_error(ctx, material, &coeffs);
    Ok(coeffs)
}

/// Calibrate a SPLAT filter for one material under one context.
///
/// # Errors
/// - The context fails [`SplatCalibrationContext::validate`]
///   (including the one-octave band limit).
/// - `TwoCoefficient` (or an `Auto` resolution through it) whose
///   `Ã ≥ 1`: the {1, Λ} stability ceiling at this operating point.
/// - `FourCoefficient` when the band top is finer than 3.5 ppw
///   (a₄ above-band growth regime), or when the constrained fit
///   cannot hold `G ∈ [0, 1]` over the Brillouin zone.
/// - Non-positive sound speed, negative `α₀`, or non-finite inputs.
pub fn calibrate_splat(
    ctx: &SplatCalibrationContext,
    material: &SplatMaterial,
    variant: SplatVariant,
) -> KwaversResult<SplatCoefficients> {
    ctx.validate()?;
    if !material.sound_speed.is_finite()
        || material.sound_speed <= 0.0
        || !material.alpha0_np_per_m_at_1mhz.is_finite()
        || material.alpha0_np_per_m_at_1mhz < 0.0
        || !material.y.is_finite()
        || material.y < 0.0
    {
        return Err(KwaversError::InvalidInput(
            "SPLAT material requires c > 0, alpha0 >= 0, y >= 0, all finite".to_owned(),
        ));
    }
    if material.alpha0_np_per_m_at_1mhz == 0.0 {
        // A lossless material's filter is exactly the identity; the
        // fit itself is singular there (every target log-decay is 0).
        return Ok(SplatCoefficients {
            a_tilde: 1.0,
            a2: 0.0,
            a4: 0.0,
            a_d2: 0.0,
            variant: match variant {
                SplatVariant::Auto => SplatVariant::ThreeCoefficient,
                v => v,
            },
            worst_in_band_rel_error: 0.0,
        });
    }
    let resolved = match variant {
        SplatVariant::Auto => {
            let (a_tilde, _) = splat_two_coefficient_unchecked(ctx, material);
            if a_tilde >= 1.0 {
                SplatVariant::FourCoefficient
            } else {
                SplatVariant::ThreeCoefficient
            }
        }
        v => v,
    };
    match resolved {
        SplatVariant::TwoCoefficient => {
            let (a_tilde, a2) = splat_two_coefficient_unchecked(ctx, material);
            if a_tilde >= 1.0 {
                return Err(KwaversError::InvalidInput(format!(
                    "SPLAT {{1, Lambda}} fit is unstable at this operating \
                     point: A_tilde = {a_tilde} >= 1 (gain at zero frequency; \
                     the {{1, Lambda}} ceiling is y ~ 1.70 at a 3-ppw band \
                     top) — use the constrained four-coefficient fit"
                )));
            }
            let mut coeffs = SplatCoefficients {
                a_tilde,
                a2,
                a4: 0.0,
                a_d2: 0.0,
                variant: resolved,
                worst_in_band_rel_error: 0.0,
            };
            let n = design_direction(ctx.dimension);
            coeffs.worst_in_band_rel_error =
                worst_error_at_direction(ctx, material, &coeffs, &n, 81);
            Ok(coeffs)
        }
        SplatVariant::ThreeCoefficient => {
            let samples = fit_samples(ctx, material, &[0, 1, 3]);
            let x = minimax_fit(&samples, 3).ok_or_else(|| {
                KwaversError::InvalidInput(
                    "SPLAT three-coefficient fit failed to converge".to_owned(),
                )
            })?;
            let mut coeffs = SplatCoefficients {
                a_tilde: x[0],
                a2: x[1],
                a4: 0.0,
                a_d2: x[2],
                variant: resolved,
                worst_in_band_rel_error: 0.0,
            };
            coeffs.worst_in_band_rel_error = splat_worst_in_band_error(ctx, material, &coeffs);
            Ok(coeffs)
        }
        SplatVariant::FourCoefficient => {
            let ppw_top = ctx.ppw_at(material.sound_speed, ctx.band_max_hz);
            if ppw_top > 3.5 {
                return Err(KwaversError::InvalidInput(format!(
                    "SPLAT a4-bearing fits are refused when the band top is \
                     finer than 3.5 ppw (band-top ppw here: {ppw_top:.2}); \
                     a positive a4 makes G > 1 above the band in that regime"
                )));
            }
            four_coefficient_fit(ctx, material)
        }
        SplatVariant::Auto => unreachable!("Auto resolved above"),
    }
}
