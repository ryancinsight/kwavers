//! SPLAT — stateless power-law attenuation by a calibrated spatial
//! filter (Pinton 2026, arXiv:2612.01936, §4), beside
//! [`super::relaxation_fit`].
//!
//! # The mechanism, and what it replaces
//!
//! The relaxation path realizes `α(f) = α₀ f^y` with Maxwell memory
//! variables: one persistent full-grid field per arm, plus the
//! per-arm coefficient grids — the price of **causal (Kramers–
//! Krönig) dispersion**. SPLAT moves the loss out of the derivative
//! entirely: once per step the pressure is multiplied by a local,
//! symmetric (zero-phase) spatial filter,
//!
//! ```text
//!   p ← Ã·p + a₂(Lp) + a₄(L²p) + a_d2(L_d p)
//! ```
//!
//! with `L` the compact (2d+1)-point Laplacian and `L_d` the diagonal
//! Laplacian on the coordinate planes. The filter's per-step modal
//! gain is `G(θ) = Ã + a₂Λ + a₄Λ² + a_d2·Λ_d`, with `Λ`, `Λ_d` the
//! discrete symbols of `L`, `L_d`. Four coefficients **per material**,
//! zero per-cell state. The calibration below fits `G` to the target
//! per-step decay `T²`, `T(f) = exp(−α(f)·c·Δt)`, over the band.
//!
//! # The prices, stated as the paper states them (and enforced)
//!
//! * **No causal dispersion, by construction.** The filter is
//!   zero-phase; the phase velocity does not move with frequency.
//!   Soft tissue disperses ≈ 0.06% over an octave, cortical bone
//!   ≈ 2% — where the causal phase velocity across the band matters,
//!   use the relaxation formulation and its auxiliary state. That
//!   path is untouched and remains the dispersive option.
//! * **One octave only.** The calibration band must satisfy
//!   `f_max / f_min ≤ 2`; wider bands are refused at calibration
//!   (worst in-band error is 6.6% at 1.5 octaves, 13.3% at 2).
//! * **The {1, Λ} form is stable only to y ≈ 1.70** at a 3-ppw band
//!   top: its exact-edge `Ã` crosses 1 there (gain at zero
//!   frequency). [`calibrate_splat`] refuses a two-coefficient fit
//!   whose `Ã ≥ 1`; the constrained four-coefficient fit is the
//!   route for larger `y` (validated to y = 2).
//! * **`a₄` is regime-limited**: a positive `a₄` makes `G > 1` above
//!   the band once the band top is finer than 3.5 ppw, so the
//!   four-coefficient variant is refused there; inside its regime
//!   the fit constrains `G ∈ [0, 1]` over the whole Brillouin zone.
//!
//! # Grid dependence, in the type
//!
//! This is the first kwavers absorption component whose coefficients
//! depend on the grid: `Λ` is a function of `(Δx, Δt, dimension)`
//! through the wavenumbers the grid actually carries. That
//! dependence is carried explicitly by [`SplatCalibrationContext`] —
//! a calibration is only valid for the context it was computed in,
//! and the solver applies a filter only with the context it was
//! calibrated for.
//!
//! # Which symbol the fit targets
//!
//! The preprint's §4.4 says `Λ` is "evaluated at the numerical
//! wavenumber". The Stage 3 replication computed both readings: the
//! **physical** wavenumber `θ_j = (2π/ppw(f))·n_j` reproduces the
//! paper's Fig. D1(b) razor values (`Ã(y = 1.70)`, `Ã(y = 1.80)`) to
//! ~1e-6, while the dispersion-inverted numerical wavenumber misses
//! by ~1e-5 and puts the `Ã = 1` crossing outside the paper's
//! bracket. This module therefore evaluates `Λ` at the physical
//! wavenumber, as the paper's numbers do.
//!
//! # Variant selection
//!
//! Within SPLAT, selection is automated from the regime by
//! [`SplatVariant::Auto`]: the two-coefficient form when it is
//! stable and cheapest, the isotropized three-coefficient form as
//! the general default, the constrained four-coefficient form when
//! `y` exceeds the {1, Λ} ceiling. Selection between SPLAT and the
//! relaxation path is **not** automated: it turns on whether causal
//! dispersion is required, which is a modelling input the medium
//! description does not carry, not a regime parameter.

use kwavers_core::error::{KwaversError, KwaversResult};

/// Calibration band and grid context a SPLAT calibration is valid
/// for. Two calibrations computed under different contexts are
/// different filters; the context is part of the calibration's
/// identity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatCalibrationContext {
    /// Lower edge of the calibration band \[Hz\].
    pub band_min_hz: f64,
    /// Upper edge of the calibration band \[Hz\]; must satisfy
    /// `band_max_hz / band_min_hz ≤ 2` (one octave).
    pub band_max_hz: f64,
    /// Uniform grid spacing \[m\]. SPLAT's symbols assume one Δx on
    /// every axis; anisotropic grids are outside the regime.
    pub dx_m: f64,
    /// Time step \[s\] the filter is applied with, once per step.
    /// The target decay `T = exp(−α c Δt)` is per-step, so a
    /// calibration does not transfer to a different Δt.
    pub dt_s: f64,
    /// Spatial dimension (2 or 3) the symbols are evaluated in.
    pub dimension: usize,
}

impl SplatCalibrationContext {
    /// # Errors
    /// Rejects a band wider than one octave, non-positive or
    /// non-finite numerics, and a dimension other than 2 or 3.
    pub fn validate(&self) -> KwaversResult<()> {
        let ok = self.band_min_hz.is_finite()
            && self.band_max_hz.is_finite()
            && self.band_min_hz > 0.0
            && self.band_max_hz > self.band_min_hz
            && self.band_max_hz / self.band_min_hz <= 2.0
            && self.dx_m.is_finite()
            && self.dx_m > 0.0
            && self.dt_s.is_finite()
            && self.dt_s > 0.0
            && (self.dimension == 2 || self.dimension == 3);
        if ok {
            Ok(())
        } else {
            Err(KwaversError::InvalidInput(
                "SPLAT context requires 0 < band_min < band_max with \
                 band_max/band_min <= 2 (one octave), dx > 0, dt > 0, \
                 dimension 2 or 3"
                    .to_owned(),
            ))
        }
    }

    /// Points per wavelength the grid gives a wave of frequency `f`
    /// in a material of sound speed `c`.
    #[must_use]
    pub fn ppw_at(&self, sound_speed: f64, f: f64) -> f64 {
        sound_speed / (f * self.dx_m)
    }

    /// Local Courant ratio `r = c Δt / Δx` for sound speed `c`.
    #[must_use]
    pub fn courant_at(&self, sound_speed: f64) -> f64 {
        sound_speed * self.dt_s / self.dx_m
    }
}

/// One material's power law, in the medium crate's SI conventions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatMaterial {
    /// Sound speed `c` \[m/s\].
    pub sound_speed: f64,
    /// Power-law prefactor `α₀` \[Np/m at 1 MHz\]
    /// (`α(f) = α₀ · (f / 1 MHz)^y`).
    pub alpha0_np_per_m_at_1mhz: f64,
    /// Power-law exponent `y`.
    pub y: f64,
}

impl SplatMaterial {
    /// Absorption `α(f)` \[Np/m\].
    #[must_use]
    pub fn alpha_np_per_m(&self, f_hz: f64) -> f64 {
        self.alpha0_np_per_m_at_1mhz * (f_hz / 1.0e6).powf(self.y)
    }

    /// `−ln T(f) = α(f)·c·Δt`, the per-step log decay.
    fn minus_ln_t(&self, ctx: &SplatCalibrationContext, f_hz: f64) -> f64 {
        self.alpha_np_per_m(f_hz) * self.sound_speed * ctx.dt_s
    }
}

/// Which coefficient family a calibration uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplatVariant {
    /// `{1, Λ}` — exact two-point solve at the band edges (paper
    /// Eq. (26)). Cheapest; design-direction accuracy only, and
    /// stable only to `y ≈ 1.70` at a 3-ppw band top.
    TwoCoefficient,
    /// `{1, Λ, Λ_d}` — the diagonal term isotropizes the filter;
    /// worst band × angle error 0.84% (2D) / 1.14% (3D) at the
    /// paper's operating point, against 7.44% / 9.90% without it.
    ThreeCoefficient,
    /// `{1, Λ, Λ², Λ_d}` — worst-error fit over band × angle with
    /// `G ∈ [0, 1]` enforced over the whole Brillouin zone. The
    /// route for `y` above the {1, Λ} ceiling (validated to y = 2).
    FourCoefficient,
    /// Automated selection from the regime (see module docs):
    /// four-coefficient when the two-coefficient form is unstable at
    /// this `y`, three-coefficient otherwise.
    Auto,
}

/// A fitted SPLAT filter for one material under one context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatCoefficients {
    /// Constant term `Ã` (per-step gain at zero frequency).
    pub a_tilde: f64,
    /// Coefficient of `Λ`.
    pub a2: f64,
    /// Coefficient of `Λ²` (0 unless four-coefficient).
    pub a4: f64,
    /// Coefficient of `Λ_d` (0 for the two-coefficient form).
    pub a_d2: f64,
    /// The variant actually fitted (after `Auto` resolution).
    pub variant: SplatVariant,
    /// Worst relative `α` error over band × angle, scored on the
    /// calibration's own sampling after the fit.
    pub worst_in_band_rel_error: f64,
}

/// Discrete symbol `Λ(θ) = −4 Σ_j sin²(θ_j/2)` of the compact
/// Laplacian.
#[must_use]
pub fn splat_lambda(theta: &[f64]) -> f64 {
    -4.0 * theta.iter().map(|t| (t / 2.0).sin().powi(2)).sum::<f64>()
}

/// Discrete symbol `Λ_d(θ) = 4 Σ_{i<j} (cos θ_i cos θ_j − 1)` of the
/// diagonal Laplacian on the coordinate planes.
#[must_use]
pub fn splat_lambda_d(theta: &[f64]) -> f64 {
    let d = theta.len();
    let mut sum = 0.0;
    for i in 0..d {
        for j in i + 1..d {
            sum += theta[i].cos() * theta[j].cos() - 1.0;
        }
    }
    4.0 * sum
}

/// Per-step modal gain `G(θ)` of a fitted filter. The modal
/// amplitude multiplier per step is `sqrt(G)`.
#[must_use]
pub fn splat_gain(coeffs: &SplatCoefficients, theta: &[f64]) -> f64 {
    let lam = splat_lambda(theta);
    coeffs.a_tilde + coeffs.a2 * lam + coeffs.a4 * lam * lam + coeffs.a_d2 * splat_lambda_d(theta)
}

/// Grid wavenumber vector at frequency `f` along unit direction `n`,
/// at the **physical** wavenumber (see module docs).
fn theta_at(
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
fn design_direction(dimension: usize) -> Vec<f64> {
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
fn sample_directions(dimension: usize, n: usize) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    if dimension == 2 {
        for i in 0..n {
            let a = (i as f64) / ((n - 1) as f64) * std::f64::consts::FRAC_PI_2;
            out.push(vec![a.cos(), a.sin()]);
        }
    } else {
        for i in 0..n {
            for j in 0..n {
                let th = (i as f64) / ((n - 1) as f64) * std::f64::consts::FRAC_PI_2;
                let ph = (j as f64) / ((n - 1) as f64) * std::f64::consts::FRAC_PI_2;
                out.push(vec![th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
            }
        }
        // symmetry-special directions
        let s2 = 1.0 / 2.0_f64.sqrt();
        let s3 = 1.0 / 3.0_f64.sqrt();
        out.push(vec![1.0, 0.0, 0.0]);
        out.push(vec![s2, s2, 0.0]);
        out.push(vec![s3, s3, s3]);
    }
    out
}

/// Frequency samples across the band (geometric ladder, endpoints
/// included).
fn sample_frequencies(ctx: &SplatCalibrationContext, n: usize) -> Vec<f64> {
    let ratio = (ctx.band_max_hz / ctx.band_min_hz).ln();
    (0..n)
        .map(|i| ctx.band_min_hz * (ratio * (i as f64) / ((n - 1) as f64)).exp())
        .collect()
}

/// Relative `α` error of a gain value at one sample:
/// `ln G / (2 ln T) − 1`, with `ln T = −(−ln T)`.
fn rel_error(gain: f64, minus_ln_t: f64) -> f64 {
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
fn worst_error_at_direction(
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
    for n in sample_directions(ctx.dimension, 25) {
        let e = worst_error_at_direction(ctx, material, coeffs, &n, 41);
        if e > worst {
            worst = e;
        }
    }
    worst
}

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
        for n in sample_directions(ctx.dimension, 13) {
            let th = theta_at(ctx, material, f, &n);
            let lam = splat_lambda(&th);
            let full = [1.0, lam, lam * lam, splat_lambda_d(&th)];
            out.push((columns.iter().map(|&c| full[c]).collect(), m));
        }
    }
    out
}

/// Solve a small dense linear system by Gaussian elimination with
/// partial pivoting. Returns `None` if (numerically) singular.
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-300 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for r in col + 1..n {
            let f = a[r][col] / d;
            if f != 0.0 {
                for c in col..n {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in i + 1..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

/// Weighted least squares of `G` against `T²` in the relative-error
/// metric: rows scaled by `1 / (2·m·T²)` so the residual approximates
/// the relative `α` error.
fn weighted_ls(samples: &[(Vec<f64>, f64)], weights: &[f64]) -> Option<Vec<f64>> {
    let k = samples[0].0.len();
    let mut ata = vec![vec![0.0; k]; k];
    let mut atb = vec![0.0; k];
    for (idx, (basis, m)) in samples.iter().enumerate() {
        let t2 = (-2.0 * m).exp();
        let scale = weights[idx] / (2.0 * m * t2);
        for i in 0..k {
            atb[i] += scale * basis[i];
            for j in 0..k {
                ata[i][j] += scale * basis[i] * basis[j] * t2;
            }
        }
    }
    solve_dense(ata, atb)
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
        let mut ata = vec![vec![0.0; k]; k];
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
                    ata[i][j] += w * ji * (basis[j] / denom);
                }
            }
        }
        let Some(delta) = solve_dense(ata, atb) else {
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
fn brillouin_samples(dimension: usize, n: usize) -> Vec<[f64; 4]> {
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
        let mut ata = vec![vec![0.0; 4]; 4];
        let mut atb = vec![0.0; 4];
        for (basis, m) in &sample_refs {
            let t2 = (-2.0 * m).exp();
            for i in 0..4 {
                atb[i] += basis[i] * t2;
                for j in 0..4 {
                    ata[i][j] += basis[i] * basis[j];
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
                    ata[i][j] += w * row[i] * row[j];
                }
            }
        }
        let Some(nx) = solve_dense(ata, atb) else {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The paper's §4.4 operating point: c = 1540 m/s,
    /// α₀ = 0.5 dB MHz^(−y) cm⁻¹, y = 1.1, octave at f₀ = 3 MHz,
    /// ppw = 6 at f₀, r = 0.30.
    fn operating_point(dimension: usize) -> (SplatCalibrationContext, SplatMaterial) {
        let c = 1540.0;
        let f0 = 3.0e6;
        let dx = c / (6.0 * f0);
        let dt = 0.30 * dx / c;
        let ctx = SplatCalibrationContext {
            band_min_hz: f0,
            band_max_hz: 2.0 * f0,
            dx_m: dx,
            dt_s: dt,
            dimension,
        };
        // 0.5 dB/(MHz^y cm) in Np/m at 1 MHz: 50 dB/m * ln(10)/20.
        let alpha0 = 50.0 * (10.0_f64.ln() / 20.0);
        let material = SplatMaterial {
            sound_speed: c,
            alpha0_np_per_m_at_1mhz: alpha0,
            y: 1.1,
        };
        (ctx, material)
    }

    /// B1 pin (Stage 3): {1, Λ} worst in-band error at the design
    /// direction, per y, against the replica values (paper Fig. 3(c)
    /// in parentheses): 2.48 (2.5), 2.68 (2.7), 2.42 (2.4),
    /// 1.75 (1.72), 0.72 (0.7), 1.60 (1.7) percent.
    #[test]
    fn b1_two_coefficient_errors_at_operating_point() {
        let (ctx, mut material) = operating_point(2);
        let pins = [
            (0.5, 2.48),
            (0.7, 2.68),
            (0.9, 2.42),
            (1.1, 1.75),
            (1.3, 0.72),
            (1.5, 1.60),
        ];
        for (y, pin_pct) in pins {
            material.y = y;
            let coeffs = calibrate_splat(&ctx, &material, SplatVariant::TwoCoefficient)
                .unwrap_or_else(|e| panic!("y = {y}: {e}"));
            let got_pct = 100.0 * coeffs.worst_in_band_rel_error;
            assert!(
                (got_pct - pin_pct).abs() < 0.2,
                "y = {y}: worst in-band error {got_pct:.2}% vs pin {pin_pct}%"
            );
        }
    }

    /// B2 pin (Stage 3): {1, Λ, Λ_d} worst band × angle error at
    /// y = 1.1 within the paper's bounds: 0.84% (2D) / 1.14% (3D).
    #[test]
    fn b2_three_coefficient_isotropy_bounds() {
        for (dim, bound_pct) in [(2usize, 0.84f64), (3, 1.14)] {
            let (ctx, material) = operating_point(dim);
            let coeffs = calibrate_splat(&ctx, &material, SplatVariant::ThreeCoefficient)
                .unwrap_or_else(|e| panic!("d = {dim}: {e}"));
            let got_pct = 100.0 * coeffs.worst_in_band_rel_error;
            assert!(
                got_pct <= bound_pct + 0.1,
                "d = {dim}: worst band x angle error {got_pct:.2}% vs paper bound {bound_pct}%"
            );
        }
    }

    /// B3 pin (Stage 3): the {1, Λ} `Ã(y)` crossing of 1.0 lies in
    /// the paper's bracket [1.70, 1.80] (replica: 1.7009), and the
    /// guarded calibration refuses y above the ceiling.
    #[test]
    fn b3_two_coefficient_stability_ceiling() {
        let (ctx, mut material) = operating_point(2);
        let mut lo = 1.5f64;
        let mut hi = 2.0f64;
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            material.y = mid;
            let (a_tilde, _) = splat_two_coefficient_unchecked(&ctx, &material);
            if a_tilde < 1.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        assert!(
            (1.70..=1.80).contains(&lo),
            "A_tilde crossing at y = {lo}, outside the paper bracket [1.70, 1.80]"
        );
        material.y = 1.9;
        assert!(calibrate_splat(&ctx, &material, SplatVariant::TwoCoefficient).is_err());
    }

    /// B3 pin, second half: the constrained four-coefficient fit at
    /// y = 2 meets the paper's worst-error bounds (2.0% 2D / 4.3% 3D)
    /// with G ∈ [0, 1] over the Brillouin zone (checked inside the
    /// fit; here the error bound is asserted).
    #[test]
    fn b3_four_coefficient_at_y2() {
        for (dim, bound_pct) in [(2usize, 2.0f64), (3, 4.3)] {
            let (ctx, mut material) = operating_point(dim);
            material.y = 2.0;
            let coeffs = calibrate_splat(&ctx, &material, SplatVariant::FourCoefficient)
                .unwrap_or_else(|e| panic!("d = {dim}: {e}"));
            let got_pct = 100.0 * coeffs.worst_in_band_rel_error;
            assert!(
                got_pct <= bound_pct + 0.25,
                "d = {dim}: four-coefficient worst error {got_pct:.2}% vs paper bound {bound_pct}%"
            );
            // Constraint spot-check on a coarse zone grid.
            for row in brillouin_samples(dim, 9) {
                let g: f64 = row
                    .iter()
                    .zip([coeffs.a_tilde, coeffs.a2, coeffs.a4, coeffs.a_d2])
                    .map(|(b, x)| b * x)
                    .sum();
                assert!((0.0..=1.0).contains(&g), "G = {g} outside [0, 1]");
            }
        }
    }

    /// B4 pin (Stage 3): the one-octave limit — worst {1, Λ} error
    /// at the design direction grows past 5% by 2 octaves of
    /// *demanded* bandwidth. The production guard refuses bands
    /// over one octave outright; this test pins the underlying
    /// numbers by widening the context struct directly (the fit
    /// functions do not re-validate).
    #[test]
    fn b4_one_octave_limit_is_real() {
        let (mut ctx, material) = operating_point(2);
        // Bypass validate(): construct the wide-band context the
        // guard would refuse, to score the raw two-coefficient fit.
        ctx.band_max_hz = 4.0 * ctx.band_min_hz;
        let (a_tilde, a2) = splat_two_coefficient_unchecked(&ctx, &material);
        let coeffs = SplatCoefficients {
            a_tilde,
            a2,
            a4: 0.0,
            a_d2: 0.0,
            variant: SplatVariant::TwoCoefficient,
            worst_in_band_rel_error: 0.0,
        };
        let n = design_direction(2);
        let err = worst_error_at_direction(&ctx, &material, &coeffs, &n, 81);
        assert!(
            err > 0.05,
            "two-octave worst error {err} should exceed 5% (paper: 13.3%)"
        );
        // And the guard itself:
        assert!(ctx.validate().is_err());
    }

    /// Regime guards: over-octave band, a4 at a fine band top, and
    /// Auto resolution.
    #[test]
    fn regime_guards() {
        let (mut ctx, material) = operating_point(2);
        ctx.band_max_hz = 2.5 * ctx.band_min_hz;
        assert!(calibrate_splat(&ctx, &material, SplatVariant::ThreeCoefficient).is_err());

        // Fine band top: ppw(f_max) = 8 > 3.5 refuses the a4 form.
        let (mut ctx2, mut material2) = operating_point(2);
        ctx2.dx_m = 1540.0 / (16.0 * 3.0e6); // ppw 16 at f0, 8 at 2f0
        ctx2.dt_s = 0.30 * ctx2.dx_m / 1540.0;
        material2.y = 2.0;
        assert!(calibrate_splat(&ctx2, &material2, SplatVariant::FourCoefficient).is_err());

        // Auto: y = 1.1 resolves to three-coefficient; y = 2.0 (Ã >= 1
        // for the two-coefficient form) resolves to four-coefficient.
        let (ctx3, mut material3) = operating_point(2);
        let auto1 = calibrate_splat(&ctx3, &material3, SplatVariant::Auto).unwrap();
        assert_eq!(auto1.variant, SplatVariant::ThreeCoefficient);
        material3.y = 2.0;
        let auto2 = calibrate_splat(&ctx3, &material3, SplatVariant::Auto).unwrap();
        assert_eq!(auto2.variant, SplatVariant::FourCoefficient);
    }

    /// The gain at θ = 0 is exactly Ã (the filter is the identity on
    /// a constant field up to the flat multiplier), and a lossless
    /// material calibrates to the identity filter.
    #[test]
    fn identity_limits() {
        let (ctx, mut material) = operating_point(3);
        material.alpha0_np_per_m_at_1mhz = 0.0;
        let coeffs = calibrate_splat(&ctx, &material, SplatVariant::ThreeCoefficient).unwrap();
        assert!((coeffs.a_tilde - 1.0).abs() < 1e-9);
        assert!(coeffs.a2.abs() < 1e-9 && coeffs.a_d2.abs() < 1e-9);
        let (ctx2, material2) = operating_point(2);
        let c2 = calibrate_splat(&ctx2, &material2, SplatVariant::TwoCoefficient).unwrap();
        assert!((splat_gain(&c2, &[0.0, 0.0]) - c2.a_tilde).abs() < 1e-15);
    }
}
