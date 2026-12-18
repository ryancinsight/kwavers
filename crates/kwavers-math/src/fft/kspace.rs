//! K-space operations for spectral methods
//!
//! This module handles wavenumber calculations for pseudospectral methods.

use kwavers_core::constants::numerical::TWO_PI;
use leto::{Array1, Array3};
use moirai_parallel::{for_each_unit_task_mut_with, Adaptive};

/// K-space calculator for spectral methods
#[derive(Debug)]
pub struct KSpaceCalculator;

impl KSpaceCalculator {
    /// Generate k-space wavenumbers for one dimension
    ///
    /// # Panics
    ///
    /// Panics if the frequency vector returned by Apollo cannot be represented
    /// with the requested one-dimensional shape. Apollo returns one value per
    /// requested sample, so this indicates a violated upstream shape contract.
    #[must_use]
    pub fn generate_k_vector(n: usize, dx: f64) -> Array1<f64> {
        let _freqs = apollo::fftfreq(n, dx);
        let _n = _freqs.len();
        Array1::from_vec([_n], _freqs)
            .expect("k-space length")
            .mapv(|cycles_per_unit| TWO_PI * cycles_per_unit)
    }

    /// [`Self::generate_k_vector`] laid out as an `(n, 1, 1)` array, ready to
    /// broadcast along one axis of a 3-D spectral operator.
    ///
    /// Bins follow NumPy/Apollo `fftfreq` ordering: `k[i] = i·dk` for
    /// `i ≤ (n−1)/2` and `(i−n)·dk` otherwise, with `dk = 2π/(n·dx)`. For odd
    /// `n` the top positive bin `(n−1)/2` therefore stays below Nyquist with
    /// a positive sign (kwavers#1814); for even `n` bin `n/2` is `−π/dx`.
    #[must_use]
    pub fn generate_k_axis(n: usize, dx: f64) -> Array3<f64> {
        let k = Self::generate_k_vector(n, dx);
        Array3::from_shape_fn([n, 1, 1], |[i, _, _]| k[i])
    }
}

/// Build a 1-D vector of signed wavenumbers using the **positive-Nyquist**
/// convention.
///
/// For each index `i` in `0..n`:
/// - `i ≤ n/2`: wavenumber = `+i · dk`  (zero and positive frequencies)
/// - `i > n/2`: wavenumber = `(i − n) · dk`  (negative frequencies)
///
/// where `dk = 2π / (n · d)`.
///
/// This convention maps the Nyquist bin `n/2` to the **positive** Nyquist
/// frequency `+π/d`, matching the physics convention used throughout the
/// kwavers spectral solvers.  It differs from `Apollo::fftfreq` (and NumPy
/// `fftfreq`) which map `n/2` to the negative Nyquist for even-length arrays.
///
/// # Note
///
/// `KSpaceCalculator::generate_k_vector` uses the Apollo / NumPy (negative-
/// at-Nyquist) convention and is **not** the same as this function.
#[inline]
#[must_use]
pub fn wavenumber_vec_positive_nyquist(n: usize, d: f64) -> Vec<f64> {
    use eunomia::F64;

    // Counts convert through the conversion module that owns them:
    // `from_count` is exact below 2^53 and rounds to nearest, ties to even,
    // above it -- the same mapping the `as` casts performed. The negative
    // branch negates the exact magnitude instead of routing through a signed
    // index type, so no `usize -> isize` conversion exists at all; negation
    // commutes with the scaling multiplication exactly.
    let dk = TWO_PI / (F64::from_count(n).0 * d);
    (0..n)
        .map(|i| {
            if i <= n / 2 {
                F64::from_count(i).0 * dk
            } else {
                -(F64::from_count(n - i).0 * dk)
            }
        })
        .collect()
}

/// DFT bin holding the physical wavenumber `k` (rad/m) on an `n`-point axis of
/// spacing `d` (m): the inverse of [`wavenumber_vec_positive_nyquist`].
///
/// The signed bin is `m = round(k·n·d / 2π)`, wrapped into FFT order
/// (`m mod n`). The spacing is load-bearing: the same `k` lands in different
/// bins on grids of different pitch. Returns `None` for a wavenumber beyond
/// the Nyquist wavenumber `π/d` (it would alias into an unrelated bin), for
/// `n = 0`, or for a non-positive or non-finite spacing.
#[must_use]
pub fn wavenumber_bin_positive_nyquist(k: f64, n: usize, d: f64) -> Option<usize> {
    if n == 0 || !(d.is_finite() && d > 0.0) || !k.is_finite() {
        return None;
    }
    let signed = (k * n as f64 * d / TWO_PI).round();
    if signed.abs() > (n / 2) as f64 {
        return None;
    }
    Some((signed as i64).rem_euclid(n as i64) as usize)
}

/// Largest wavenumber magnitude `k_max = ‖(k_x,max, k_y,max, k_z,max)‖` on a
/// grid of `shape` cells with `spacing`, in the positive-Nyquist convention of
/// [`wavenumber_vec_positive_nyquist`] that the κ operators are built from.
///
/// An even axis contributes `π/d`, an odd axis `(n − 1)/n · π/d`, and a
/// singleton axis only `k = 0`: it carries no modes.
#[must_use]
pub fn kspace_max_wavenumber(shape: [usize; 3], spacing: [f64; 3]) -> f64 {
    shape
        .into_iter()
        .zip(spacing)
        .map(|(n, d)| {
            let k = wavenumber_vec_positive_nyquist(n, d)
                .into_iter()
                .fold(0.0_f64, |m, k| m.max(k.abs()));
            k * k
        })
        .sum::<f64>()
        .sqrt()
}

/// Largest stable leapfrog step of the κ-corrected spectral operator in a
/// lossless medium: [`kspace_time_step_limit_with`] for [`Lossless`].
///
/// With `κ = sinc(c_ref·Δt·|k|/2)` multiplying both spectral derivatives
/// (Treeby & Cox 2010, J. Biomed. Opt. 15(2) 021314, Eq. 11), a mode in a
/// medium of speed `c` advances with `ω·Δt = 2·(c/c_ref)·sin(c_ref·Δt·|k|/2)`.
/// It stays inside the leapfrog edge `ω·Δt ≤ 2` for every `Δt` when
/// `c_max ≤ c_ref`, and otherwise needs
///
/// `Δt ≤ 2/(c_ref·k_max)·asin(c_ref/c_max)`,
///
/// the bound of k-Wave's `checkStability.m`. `reference_speed = 0` is the
/// uncorrected operator `κ = 1` (Fourier PSTD, Liu 1997, Microw. Opt.
/// Technol. Lett. 15(3) 158), the `c_ref → 0` limit `2/(c_max·k_max)`.
/// Returns `f64::INFINITY` when no step is unstable.
#[must_use]
pub fn kspace_time_step_limit(reference_speed: f64, max_speed: f64, max_wavenumber: f64) -> f64 {
    kspace_time_step_limit_with(&Lossless, reference_speed, max_speed, max_wavenumber)
}

/// Loss model of the κ-corrected first-order leapfrog, seen at its fastest
/// mode `|k| = k_max`: the largest stable value of that mode's normalised
/// step `s = κ·c_max·k_max·Δt`, for the operator's `κ` at `k_max`.
///
/// [`kspace_time_step_limit_with`] is generic over it, so each model gets its
/// own monomorphised bound.
pub trait KSpaceLoss {
    /// `Some(s)` when the edge does not depend on `κ`, which gives the bound
    /// in closed form.
    const FIXED_EDGE: Option<f64> = None;

    /// Largest stable `κ·c_max·k_max·Δt` of the top mode when `κ` there is
    /// `kappa` (`1` for the uncorrected operator).
    fn edge(&self, kappa: f64, max_speed: f64) -> f64;
}

/// A lossless medium: the leapfrog edge `ω·Δt ≤ 2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Lossless;

impl KSpaceLoss for Lossless {
    const FIXED_EDGE: Option<f64> = Some(2.0);

    fn edge(&self, _kappa: f64, _max_speed: f64) -> f64 {
        2.0
    }
}

/// Power-law absorption and dispersion in k-Wave's equation of state
/// `p = c²(ρ + τ·∇^(y−2)(ρ₀∇·u) − η·∇^(y−1)ρ)` (Treeby & Cox 2010, J. Acoust.
/// Soc. Am. 127(5) 2741, Eqs. 19–21), evaluated at the top mode `k_max`.
///
/// It keeps the two folds k-Wave's `checkStability.m` takes over the medium,
/// `min τ·k_max^(y−1)` and `min η·k_max^(y−1)`, each per cell, so a
/// per-voxel exponent `y` is folded with its own power; for one exponent this
/// is k-Wave's `min(τ)·k_max^(y−1)` and `min(η)·k_max^(y−1)` exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerLawLoss {
    /// `min τ·k_max^(y−1)` \[s/m]; `τ = −2α₀c₀^(y−1)` is negative.
    absorption: f64,
    /// `min η·k_max^(y−1)` (dimensionless); `η = 2α₀c₀^y·tan(πy/2)`.
    dispersion: f64,
}

impl PowerLawLoss {
    /// Fold the per-cell `(τ, η, y)` of a power-law medium at `max_wavenumber`.
    ///
    /// Returns `None` when no cell absorbs or disperses (every `τ` and `η` is
    /// zero): that medium is [`Lossless`], whose `c_ref ≥ c_max` bound is
    /// infinite, as in k-Wave, rather than the `α → 0` limit of this model.
    #[must_use]
    pub fn fold<I>(cells: I, max_wavenumber: f64) -> Option<Self>
    where
        I: IntoIterator<Item = (f64, f64, f64)>,
    {
        // `f64::min` would drop a NaN; keep it so the bound refuses it.
        let least = |a: f64, b: f64| {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        };
        cells
            .into_iter()
            .filter(|&(tau, eta, _)| tau != 0.0 || eta != 0.0)
            .map(|(tau, eta, power)| {
                let scale = max_wavenumber.powf(power - 1.0);
                (tau * scale, eta * scale)
            })
            .reduce(|(a0, d0), (a1, d1)| (least(a0, a1), least(d0, d1)))
            .map(|(absorption, dispersion)| Self {
                absorption,
                dispersion,
            })
    }
}

impl KSpaceLoss for PowerLawLoss {
    /// k-Wave `checkStability.m`, absorbing branch: with
    /// `A = c_max·min(τ)·k_max^(y−1)` and `B = 1 − min(η)·k_max^(y−1)`,
    /// `κ·c_max·k_max·Δt ≤ (A·κ + √(A²κ² + 4B))/B`. A non-positive `B`
    /// (dispersion swamping the stiffness, `y < 1` only) has no stable step.
    fn edge(&self, kappa: f64, max_speed: f64) -> f64 {
        let a = max_speed * self.absorption * kappa;
        let b = 1.0 - self.dispersion;
        if b > 0.0 {
            (a + a.mul_add(a, 4.0 * b).sqrt()) / b
        } else if b.is_nan() {
            f64::NAN
        } else {
            0.0
        }
    }
}

/// Largest stable step of the κ-corrected first-order leapfrog, with
/// reference speed `c_ref = reference_speed` (`0` for `κ = 1`), sampled
/// maximum speed `c_max` and largest wavenumber `k_max`, for the loss model
/// `loss`.
///
/// With `x = c_ref·k_max·Δt/2` the top mode's `κ = sin x/x` and its step is
/// `s = κ·c_max·k_max·Δt = 2·(c_max/c_ref)·sin x`; the bound is the smallest
/// `Δt` at which `s` reaches [`KSpaceLoss::edge`]. k-Wave's `checkStability.m`
/// finds it by fixed-point iteration from the `κ = 1` estimate; here the first
/// root on `0 < x ≤ π/2` is bracketed and bisected, which needs no convergence
/// tolerance (past `π/2` the step falls while the edge rises, so a root there
/// cannot be the first). Returns `f64::INFINITY` when no step reaches the
/// edge, and `0` when the model has no stable step or is not finite.
#[must_use]
pub fn kspace_time_step_limit_with<L: KSpaceLoss>(
    loss: &L,
    reference_speed: f64,
    max_speed: f64,
    max_wavenumber: f64,
) -> f64 {
    if max_wavenumber == 0.0 || max_speed <= 0.0 {
        return f64::INFINITY;
    }
    if let Some(edge) = L::FIXED_EDGE {
        // `s = 2·(c_max/c_ref)·sin x` reaches `edge` at
        // `sin x = (edge/2)·c_ref/c_max`.
        let ratio = 0.5 * edge * reference_speed / max_speed;
        return if ratio >= 1.0 {
            f64::INFINITY
        } else if reference_speed <= 0.0 {
            edge / (max_speed * max_wavenumber)
        } else {
            2.0 / (reference_speed * max_wavenumber) * ratio.asin()
        };
    }
    let uncorrected = loss.edge(1.0, max_speed);
    if !(uncorrected.is_finite() && uncorrected > 0.0) {
        return 0.0;
    }
    if reference_speed <= 0.0 {
        return uncorrected / (max_speed * max_wavenumber);
    }
    let speed_ratio = max_speed / reference_speed;
    let excess = |x: f64| 2.0 * speed_ratio * x.sin() - loss.edge(x.sin() / x, max_speed);
    const SAMPLES: u32 = 512;
    let half_pi = std::f64::consts::FRAC_PI_2;
    let mut lo = 0.0_f64;
    let Some(mut hi) = (1..=SAMPLES)
        .map(|n| half_pi * f64::from(n) / f64::from(SAMPLES))
        .find(|&x| {
            let crossed = excess(x) >= 0.0;
            if !crossed {
                lo = x;
            }
            crossed
        })
    else {
        return f64::INFINITY;
    };
    // `excess(lo) < 0 ≤ excess(hi)`; 64 halvings reach the spacing of f64.
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if excess(mid) >= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    2.0 * lo / (reference_speed * max_wavenumber)
}

impl KSpaceCalculator {
    /// Generate 3D k-squared array for Laplacian operations
    ///
    /// # Panics
    ///
    /// Panics if one of the generated vectors or the newly allocated output
    /// cannot be viewed as contiguous storage. These arrays are created as
    /// dense owned buffers, so this indicates a violated storage invariant.
    ///
    #[must_use]
    pub fn generate_k_squared(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f64,
        dy: f64,
        dz: f64,
    ) -> Array3<f64> {
        let kx = Self::generate_k_vector(nx, dx);
        let ky = Self::generate_k_vector(ny, dy);
        let kz = Self::generate_k_vector(nz, dz);

        let mut k_squared = Array3::zeros([nx, ny, nz]);

        let kx_s = kx.as_slice().expect("kx contiguous");
        let ky_s = ky.as_slice().expect("ky contiguous");
        let kz_s = kz.as_slice().expect("kz contiguous");
        let values = k_squared
            .as_slice_mut()
            .expect("newly allocated k-squared field is contiguous");
        let plane_len = ny * nz;
        // One unit writes one wavenumber; the three k vectors it reads are
        // shared and small, so the width comes from the output byte.
        for_each_unit_task_mut_with::<Adaptive, _, _, _, _>(
            values,
            1,
            core::mem::size_of::<f64>(),
            || (),
            |(), first, run| {
                for (offset, val) in run.iter_mut().enumerate() {
                    let linear = first + offset;
                    let i = linear / plane_len;
                    let rem = linear % plane_len;
                    let j = rem / nz;
                    let k = rem % nz;
                    *val = kz_s[k].mul_add(kz_s[k], kx_s[i].mul_add(kx_s[i], ky_s[j] * ky_s[j]));
                }
            },
        );

        k_squared
    }

    /// Calculate k-space correction factor for heterogeneous media
    #[must_use]
    pub fn kspace_correction_factor(kx: f64, ky: f64, kz: f64, dx: f64, dy: f64, dz: f64) -> f64 {
        let sinc_x = if kx.abs() > 1e-10 {
            let x = kx * dx / 2.0;
            x.sin() / x
        } else {
            1.0
        };

        let sinc_y = if ky.abs() > 1e-10 {
            let x = ky * dy / 2.0;
            x.sin() / x
        } else {
            1.0
        };

        let sinc_z = if kz.abs() > 1e-10 {
            let x = kz * dz / 2.0;
            x.sin() / x
        } else {
            1.0
        };

        sinc_x * sinc_y * sinc_z
    }
}

#[cfg(test)]
mod tests;
