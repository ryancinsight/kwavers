//! K-space operations for spectral methods
//!
//! This module handles wavenumber calculations for pseudospectral methods.

use kwavers_core::constants::numerical::TWO_PI;
use leto::{Array1, Array3};
use moirai_parallel::{for_each_unit_task_mut_with, Adaptive};
use std::f64::consts::PI;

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

/// Largest stable leapfrog step of the κ-corrected spectral operator.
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
    if max_speed <= reference_speed || max_wavenumber == 0.0 || max_speed <= 0.0 {
        f64::INFINITY
    } else if reference_speed <= 0.0 {
        2.0 / (max_speed * max_wavenumber)
    } else {
        2.0 / (reference_speed * max_wavenumber) * (reference_speed / max_speed).asin()
    }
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

    /// Calculate maximum stable k-space value
    #[must_use]
    pub fn max_k_stable(dx: f64, dy: f64, dz: f64) -> f64 {
        let kx_max = PI / dx;
        let ky_max = PI / dy;
        let kz_max = PI / dz;
        kz_max
            .mul_add(kz_max, ky_max.mul_add(ky_max, kx_max.powi(2)))
            .sqrt()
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
mod tests {
    use super::KSpaceCalculator;

    #[test]
    fn wavenumber_bin_inverts_positive_nyquist_axis_and_scales_with_spacing() {
        use super::{wavenumber_bin_positive_nyquist, wavenumber_vec_positive_nyquist, TWO_PI};
        for (n, d) in [(64, 1.0e-4), (63, 2.5e-4), (8, 0.3)] {
            for (bin, k) in wavenumber_vec_positive_nyquist(n, d)
                .into_iter()
                .enumerate()
            {
                assert_eq!(wavenumber_bin_positive_nyquist(k, n, d), Some(bin));
            }
        }
        // 1 MHz in water on a 0.1 mm, 64-point axis: k/2pi = 666.7 cycles/m,
        // bin round(666.7 * 64 * 1e-4) = 4, and -k lands in bin 60.
        let k = TWO_PI * 1.0e6 / 1500.0;
        assert_eq!(wavenumber_bin_positive_nyquist(k, 64, 1.0e-4), Some(4));
        assert_eq!(wavenumber_bin_positive_nyquist(-k, 64, 1.0e-4), Some(60));
        // Beyond Nyquist is refused rather than wrapped.
        assert_eq!(wavenumber_bin_positive_nyquist(k, 64, 1.0e-2), None);
        assert_eq!(wavenumber_bin_positive_nyquist(k, 64, 0.0), None);
    }

    #[test]
    fn every_wavenumber_is_the_sum_of_its_axis_squares() {
        // 32768 cells is several unit tasks wide at one output byte each, and
        // past the policy's parallel floor.
        const N: usize = 32;
        let (dx, dy, dz) = (1.0e-3, 2.0e-3, 5.0e-4);

        let k_squared = KSpaceCalculator::generate_k_squared(N, N, N, dx, dy, dz);
        let kx = KSpaceCalculator::generate_k_vector(N, dx);
        let ky = KSpaceCalculator::generate_k_vector(N, dy);
        let kz = KSpaceCalculator::generate_k_vector(N, dz);

        assert_eq!(k_squared.shape(), [N, N, N]);
        for i in 0..N {
            for j in 0..N {
                for k in 0..N {
                    let expected = kz[k].mul_add(kz[k], kx[i].mul_add(kx[i], ky[j] * ky[j]));
                    assert_eq!(
                        k_squared[[i, j, k]].to_bits(),
                        expected.to_bits(),
                        "k_squared[{i}, {j}, {k}]"
                    );
                }
            }
        }
    }

    #[test]
    fn max_wavenumber_counts_only_modes_the_grid_carries() {
        use super::kspace_max_wavenumber;
        use std::f64::consts::PI;
        let (dx, dy) = (1.0e-3, 2.0e-3);
        // Even x: π/dx. Odd y (9): 4/9 · 2π/dy. Singleton z: nothing.
        let k = kspace_max_wavenumber([8, 9, 1], [dx, dy, 5.0e-4]);
        let expected = (PI / dx).hypot(8.0 / 9.0 * PI / dy);
        assert!(
            (k - expected).abs() <= 1e-12 * expected,
            "{k} vs {expected}"
        );
    }

    #[test]
    fn time_step_limit_is_k_waves_bound() {
        use super::kspace_time_step_limit;
        let k_max = 3.0_f64.sqrt() * std::f64::consts::PI / 1.0e-3;
        let (c_ref, c_max) = (1500.0, 2500.0);
        let bound = kspace_time_step_limit(c_ref, c_max, k_max);
        assert_eq!(bound, 2.0 / (c_ref * k_max) * (c_ref / c_max).asin());
        // At the bound the fastest mode sits on the leapfrog edge ω·Δt = 2.
        let edge = 2.0 * c_max / c_ref * (0.5 * c_ref * bound * k_max).sin();
        assert!((edge - 2.0).abs() < 1e-12, "ω·Δt = {edge}");
        // c_max ≤ c_ref: unconditionally stable.
        assert_eq!(kspace_time_step_limit(c_max, c_max, k_max), f64::INFINITY);
        // κ = 1 (c_ref = 0) is the Fourier-PSTD limit and the c_ref → 0 limit.
        let fourier = kspace_time_step_limit(0.0, c_max, k_max);
        assert_eq!(fourier, 2.0 / (c_max * k_max));
        let tiny = kspace_time_step_limit(1.0e-6, c_max, k_max);
        assert!((tiny - fourier).abs() <= 1e-9 * fourier);
    }

    /// Odd `n` keeps the top positive bin `(n−1)/2` at `+(n−1)/2·dk` and its
    /// conjugate at `−(n−1)/2·dk`, matching NumPy `fftfreq` (kwavers#1814).
    #[test]
    fn k_axis_is_antisymmetric_for_odd_extents() {
        let (n, dx) = (9_usize, 1.0e-3);
        let dk = std::f64::consts::TAU / (n as f64 * dx);
        let k = KSpaceCalculator::generate_k_axis(n, dx);
        assert_eq!(k.shape(), [n, 1, 1]);
        for i in 0..n {
            let signed = if i <= (n - 1) / 2 {
                i as f64
            } else {
                i as f64 - n as f64
            };
            assert!(
                (k[[i, 0, 0]] - signed * dk).abs() <= 1e-9 * dk,
                "k[{i}] = {}, expected {}",
                k[[i, 0, 0]],
                signed * dk
            );
        }
        for i in 1..n {
            assert!(
                (k[[i, 0, 0]] + k[[n - i, 0, 0]]).abs() <= 1e-9 * dk,
                "k[{i}] + k[n-{i}]"
            );
        }
    }
}
